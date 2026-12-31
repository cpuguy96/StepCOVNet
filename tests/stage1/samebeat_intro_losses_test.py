from __future__ import annotations

import json
import math
import pathlib
import random

import numpy as np
import pytest
import torch

from stepcovnet.slot48 import dataset_cache
from stepcovnet.stage1 import (
    config,
    constants,
    datasets,
    losses,
    teacher_cache_io,
    timing_losses,
)
from stepcovnet.stage1.datasets import prefetch
from stepcovnet.stage1.models.baselines import itgpt as models
from stepcovnet.stage1.trainers import drumless_aug, loss_step, model_builder, step_exec


def _make_stems_transient(
    batch_size: int,
    n_beats: int,
    n_frames: int = 48,
    dim: int = 88,
    *,
    drum_rms: float = 0.5,
) -> torch.Tensor:
    tr = torch.full((batch_size, n_beats, n_frames, dim), 0.2, dtype=torch.float32)
    drum_rms_ch = 32 if dim == 56 else 48
    tr[:, :, :, drum_rms_ch] = drum_rms
    return tr


def _make_dummy_chart(
    source_name: str,
    song_key: str,
    n_beats: int = 8,
) -> dataset_cache.DdclChart:
    return dataset_cache.DdclChart(
        song_key=song_key,
        difficulty="challenge",
        meter=10,
        beat_audio=np.zeros((n_beats, 48, 8), dtype=np.float32),
        stream=np.zeros((n_beats, 2), dtype=np.float32),
        slots=np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32),
        memlen=0,
        source_name=source_name,
    )


def _make_tiny_exp(
    *,
    samebeat_kl: float = 0.0,
    micro_neg: float = 1.0,
    intro_pos: float = 1.0,
    intro_neg: float = 1.0,
    intro_max_beats: int = 16,
    stems_dropout: float = 0.0,
) -> config.ItgptExperimentConfig:
    return config.ItgptExperimentConfig(
        dataset=config.ItgptDatasetConfig(
            training_index_path="dummy.json",
            audio_feature_type="mert",
            n_frames_per_beat=48,
            max_beats=64,
            transient_cache_suffix=".spectral48_44k.npy",
            stems_cache_suffix=".stems48_44k.npy",
            accomp_hpss_cache_suffix=".accomp_hpss48.npy",
        ),
        model=config.ItgptModelConfig(
            model_arch="conformer",
            d_model=16,
            n_heads=2,
            n_enc_layers=1,
            cnn_hidden=4,
            use_transient_stream=True,
            transient_dim=88,
        ),
        run=config.ItgptRunConfig(
            epoch=1,
            samebeat_subdiv_kl_weight=samebeat_kl,
            micro_neighbor_neg_weight=micro_neg,
            intro_drumless_pos_weight=intro_pos,
            intro_uncharted_neg_weight=intro_neg,
            intro_max_beats=intro_max_beats,
            stems_drum_dropout_prob=stems_dropout,
        ),
    )


class TestSamebeatSubdivKlLoss:
    def test_zero_when_no_active_beats(self) -> None:
        logits = torch.randn((2, 6, constants.N_SLOTS), requires_grad=True)
        targets = torch.zeros_like(logits)
        mask = torch.ones((2, 6))
        out = timing_losses.compute_samebeat_subdiv_kl_loss(logits, targets, mask)
        assert float(out.item()) == 0.0
        out.backward()
        assert logits.grad is not None
        assert torch.all(torch.isfinite(logits.grad))
        assert float(logits.grad.abs().sum().item()) == 0.0

    def test_prefers_correct_subdivision_and_ignores_padded_beats(self) -> None:
        targets = torch.zeros((2, 4, constants.N_SLOTS))
        targets[0, 0, 12] = 1.0  # 16th off
        targets[0, 1, 8] = 1.0  # 24th triplet
        targets[0, 1, 16] = 1.0
        targets[1, 3, 24] = 1.0  # padded beat -> ignored
        mask = torch.tensor([[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 0.0]])

        good = torch.full((2, 4, constants.N_SLOTS), -3.0)
        good[0, 0, 12] = 6.0
        good[0, 1, 8] = 6.0
        good[0, 1, 16] = 6.0
        bad = good.clone()
        bad[0, 0, 12] = -3.0
        bad[0, 0, 15] = 6.0  # wrong sameBeat swung16

        loss_good = losses.compute_samebeat_subdiv_kl_loss(good, targets, mask)
        loss_bad = losses.compute_samebeat_subdiv_kl_loss(bad, targets, mask)
        assert float(loss_good.item()) < 0.05
        assert float(loss_bad.item()) > float(loss_good.item()) + 3.0

        # Mutating padded beat logits must have zero effect on loss.
        bad_pad = good.clone()
        bad_pad[1, 3, :] = 10.0
        loss_pad = timing_losses.compute_samebeat_subdiv_kl_loss(bad_pad, targets, mask)
        assert torch.allclose(loss_good, loss_pad, atol=1e-7)

    def test_fullgraph_compile_and_micro_neighbor_25(self) -> None:
        torch.manual_seed(0)
        crit = models.ItgptPlacementLoss(micro_neighbor_neg_weight=2.5)

        def _fn(z: torch.Tensor, y: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
            return crit(z, y, m) + 0.15 * timing_losses.compute_samebeat_subdiv_kl_loss(
                z, y, m
            )

        compiled = torch.compile(_fn, backend="aot_eager", fullgraph=True)
        z_eager = torch.randn((2, 8, constants.N_SLOTS), requires_grad=True)
        z_comp = z_eager.detach().clone().requires_grad_(True)
        y = torch.zeros((2, 8, constants.N_SLOTS))
        y[0, 2, 12] = 1.0
        y[1, 5, 8] = 1.0
        m = torch.ones((2, 8))

        l_eager = _fn(z_eager, y, m)
        l_comp = compiled(z_comp, y, m)
        l_eager.backward()
        l_comp.backward()
        assert torch.allclose(l_eager, l_comp, atol=1e-5, rtol=1e-5)
        assert z_eager.grad is not None and z_comp.grad is not None
        assert torch.all(torch.isfinite(z_comp.grad))
        assert torch.allclose(z_eager.grad, z_comp.grad, atol=1e-5, rtol=1e-5)


class TestComputeIntroDrumlessSlotWeights:
    @pytest.mark.parametrize("dim", [56, 84, 88])
    def test_low_drum_pos_and_uncharted_neg_weights(self, dim: int) -> None:
        tr = _make_stems_transient(2, 11, 48, dim, drum_rms=0.8)
        drum_rms_ch = 32 if dim == 56 else 48
        # Song 0: valid beats 0..8 (9 beats); sorted=[0.05,0.1,0.1,0.2,0.8,0.8,0.8,0.8,0.9] -> median=0.8
        tr[0, 0, :, drum_rms_ch] = 0.1  # uncharted intro -> neg_w=1.5
        tr[0, 1, :, drum_rms_ch] = 0.1  # uncharted intro -> neg_w=1.5
        tr[0, 2, :, drum_rms_ch] = 0.2  # first note + low drum -> pos_w=1.8, neg_w=1.0
        tr[0, 3, :, drum_rms_ch] = 0.9  # loud drum intro -> pos_w=1.0, neg_w=1.0
        tr[0, 5, :, drum_rms_ch] = 0.05  # beat >= max_beats(4) -> both 1.0
        tr[0, 9, :, drum_rms_ch] = 0.01  # padded -> both 1.0
        tr[0, 10, :, drum_rms_ch] = 0.01  # padded -> both 1.0

        # Song 1: all constant drum_rms=0.8 -> none strictly < median
        slots = torch.zeros((2, 11, constants.N_SLOTS))
        slots[0, 2, 0] = 1.0
        slots[1, 0, 0] = 1.0
        mask = torch.tensor(
            [
                [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
                [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            ]
        )

        pos_w, neg_w = drumless_aug.compute_intro_drumless_slot_weights(
            {"transient": tr},
            slots,
            mask,
            pos_weight=1.8,
            uncharted_neg_weight=1.5,
            max_beats=4,
        )
        assert pos_w is not None and neg_w is not None
        assert pos_w.shape == (2, 11, 1)
        assert neg_w.shape == (2, 11, 1)
        assert math.isclose(float(pos_w[0, 0, 0].item()), 1.8, rel_tol=1e-5)
        assert math.isclose(float(pos_w[0, 2, 0].item()), 1.8, rel_tol=1e-5)
        assert math.isclose(float(pos_w[0, 3, 0].item()), 1.0, rel_tol=1e-5)
        assert math.isclose(float(pos_w[0, 5, 0].item()), 1.0, rel_tol=1e-5)
        assert math.isclose(float(pos_w[0, 9, 0].item()), 1.0, rel_tol=1e-5)
        assert math.isclose(float(pos_w[1, :, 0].max().item()), 1.0, rel_tol=1e-5)

        assert math.isclose(float(neg_w[0, 0, 0].item()), 1.5, rel_tol=1e-5)
        assert math.isclose(float(neg_w[0, 1, 0].item()), 1.5, rel_tol=1e-5)
        assert math.isclose(float(neg_w[0, 2, 0].item()), 1.0, rel_tol=1e-5)
        assert math.isclose(float(neg_w[1, 0, 0].item()), 1.0, rel_tol=1e-5)

    def test_disabled_empty_missing_stems_and_validation(self) -> None:
        slots = torch.zeros((2, 6, constants.N_SLOTS))
        mask = torch.ones((2, 6))
        assert drumless_aug.compute_intro_drumless_slot_weights(
            {}, slots, mask, pos_weight=1.0, uncharted_neg_weight=1.0, max_beats=16
        ) == (None, None)
        assert drumless_aug.compute_intro_drumless_slot_weights(
            {}, slots, mask, pos_weight=1.8, uncharted_neg_weight=1.5, max_beats=0
        ) == (None, None)
        assert drumless_aug.compute_intro_drumless_slot_weights(
            {},
            torch.zeros((0, 6, constants.N_SLOTS)),
            torch.zeros((0, 6)),
            pos_weight=1.8,
            uncharted_neg_weight=1.5,
        ) == (None, None)
        # Missing stems48 skips pos_w cleanly while still returning neg_w.
        p_w, n_w = drumless_aug.compute_intro_drumless_slot_weights(
            {"transient": torch.zeros((2, 6, 48, 32))},
            slots,
            mask,
            pos_weight=1.8,
            uncharted_neg_weight=1.5,
            max_beats=4,
        )
        assert p_w is None
        assert n_w is not None

        # pos_weight-only and neg_weight-only branches.
        tr_ok = _make_stems_transient(2, 6, 48, 88, drum_rms=0.8)
        tr_ok[0, 0, :, 48] = 0.1
        p_only, n_none = drumless_aug.compute_intro_drumless_slot_weights(
            {"transient": tr_ok},
            slots,
            mask,
            pos_weight=1.8,
            uncharted_neg_weight=1.0,
            max_beats=4,
        )
        assert p_only is not None and n_none is None
        p_none, n_only = drumless_aug.compute_intro_drumless_slot_weights(
            {"transient": tr_ok},
            slots,
            mask,
            pos_weight=1.0,
            uncharted_neg_weight=1.5,
            max_beats=4,
        )
        assert p_none is None and n_only is not None

        with pytest.raises(ValueError, match="intro_drumless_pos_weight"):
            drumless_aug.compute_intro_drumless_slot_weights(
                {}, slots, mask, pos_weight=0.5
            )
        with pytest.raises(ValueError, match="intro_uncharted_neg_weight"):
            drumless_aug.compute_intro_drumless_slot_weights(
                {}, slots, mask, uncharted_neg_weight=float("nan")
            )
        with pytest.raises(ValueError, match="intro_max_beats"):
            drumless_aug.compute_intro_drumless_slot_weights(
                {}, slots, mask, max_beats=-1
            )

    def test_fullgraph_compile_and_criterion_effect(self) -> None:
        tr = _make_stems_transient(2, 8, 48, 88, drum_rms=0.8)
        tr[0, 0, :, 48] = 0.1
        tr[0, 1, :, 48] = 0.1
        slots = torch.zeros((2, 8, constants.N_SLOTS))
        slots[0, 1, 0] = 1.0
        mask = torch.ones((2, 8))
        logits = torch.zeros((2, 8, constants.N_SLOTS), requires_grad=True)
        crit = models.ItgptPlacementLoss()

        def _fn(
            z: torch.Tensor,
            t: torch.Tensor,
            y: torch.Tensor,
            m: torch.Tensor,
        ) -> torch.Tensor:
            pw, nw = drumless_aug.compute_intro_drumless_slot_weights(
                {"transient": t},
                y,
                m,
                pos_weight=1.8,
                uncharted_neg_weight=1.5,
                max_beats=4,
            )
            return crit(z, y, m, intro_pos_weight=pw, intro_neg_weight=nw)

        compiled = torch.compile(_fn, backend="aot_eager", fullgraph=True)
        base_loss = crit(logits, slots, mask)
        eager_loss = _fn(logits, tr, slots, mask)
        comp_loss = compiled(logits, tr, slots, mask)
        assert float(eager_loss.item()) > float(base_loss.item())
        assert torch.allclose(eager_loss, comp_loss, atol=1e-5, rtol=1e-5)
        comp_loss.backward()
        assert logits.grad is not None and torch.all(torch.isfinite(logits.grad))


class TestSourceMaxWeightCaps:
    def test_caps_dominant_corpus_and_preserves_relative_ratios(self) -> None:
        charts = (
            [_make_dummy_chart("final_data", f"fd/{i}") for i in range(2)]
            + [_make_dummy_chart("multigenre", f"mg/{i}") for i in range(2)]
            + [_make_dummy_chart("multigenre_v2", f"mv2/{i}") for i in range(6)]
        )
        base = np.array([1.0, 3.0, 2.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 1.0])
        capped = prefetch.apply_source_max_weight_caps(
            charts, base, {"multigenre_v2": 0.30}
        )
        assert math.isclose(capped.sum(), base.sum(), rel_tol=1e-9)
        mv2_share = capped[4:].sum() / capped.sum()
        fd_share = capped[:2].sum() / capped.sum()
        mg_share = capped[2:4].sum() / capped.sum()
        assert math.isclose(mv2_share, 0.30, rel_tol=1e-9)
        assert math.isclose(fd_share, 0.35, rel_tol=1e-9)
        assert math.isclose(mg_share, 0.35, rel_tol=1e-9)
        # Within-corpus ratios preserved identically.
        assert math.isclose(capped[1] / capped[0], 3.0, rel_tol=1e-9)
        assert math.isclose(capped[5] / capped[4], 2.0, rel_tol=1e-9)

    def test_iterative_waterfilling_and_noop_cases(self) -> None:
        charts = (
            [_make_dummy_chart("a", f"a/{i}") for i in range(5)]
            + [_make_dummy_chart("b", f"b/{i}") for i in range(4)]
            + [_make_dummy_chart("c", f"c/{i}") for i in range(1)]
        )
        # Under empty caps -> uniform weights returned unchanged.
        noop = datasets.apply_source_max_weight_caps(charts, None, {})
        assert np.allclose(noop, np.ones(10))
        # Capping 'a' to 0.40 pushes 'b' from 0.40 -> 0.48 > 0.45, so second pass caps 'b'.
        out = prefetch.apply_source_max_weight_caps(
            charts, None, {"a": 0.40, "b": 0.45}
        )
        assert math.isclose(out[:5].sum() / out.sum(), 0.40, rel_tol=1e-9)
        assert math.isclose(out[5:9].sum() / out.sum(), 0.45, rel_tol=1e-9)
        assert math.isclose(out[9:].sum() / out.sum(), 0.15, rel_tol=1e-9)

        # Already below cap + absent key -> untouched.
        under = prefetch.apply_source_max_weight_caps(
            charts, None, {"c": 0.50, "missing": 0.10}
        )
        assert np.allclose(under, np.ones(10))

        # Exact partition caps summing to 1.0 terminate cleanly with zero free mass.
        exact = prefetch.apply_source_max_weight_caps(
            charts, None, {"a": 0.50, "b": 0.40, "c": 0.10}
        )
        assert np.allclose(exact, np.ones(10))
        exact_tight = prefetch.apply_source_max_weight_caps(
            charts[:9], None, {"a": 0.50, "b": 0.50}
        )
        assert math.isclose(exact_tight[:5].sum() / exact_tight.sum(), 0.50)
        assert math.isclose(exact_tight[5:].sum() / exact_tight.sum(), 0.50)

    def test_validation_errors(self) -> None:
        charts = [_make_dummy_chart("a", "a/0"), _make_dummy_chart("b", "b/0")]
        with pytest.raises(ValueError, match="non-empty"):
            prefetch.apply_source_max_weight_caps([], None, {"a": 0.5})
        with pytest.raises(ValueError, match="base_weights must be 1D"):
            prefetch.apply_source_max_weight_caps(charts, np.ones((2, 1)), {"a": 0.5})
        with pytest.raises(ValueError, match="finite and non-negative"):
            prefetch.apply_source_max_weight_caps(charts, np.array([-1.0, 1.0]), {})
        with pytest.raises(ValueError, match="positive sum"):
            prefetch.apply_source_max_weight_caps(charts, np.zeros(2), {})
        with pytest.raises(ValueError, match="non-empty key"):
            prefetch.apply_source_max_weight_caps(charts, None, {"a": 0.0})
        with pytest.raises(ValueError, match="non-empty key"):
            prefetch.apply_source_max_weight_caps(
                charts,
                None,
                {"a": True},  # type: ignore[dict-item]
            )
        with pytest.raises(ValueError, match="Infeasible"):
            prefetch.apply_source_max_weight_caps(charts, None, {"a": 0.3, "b": 0.3})
        with pytest.raises(ValueError, match="Infeasible"):
            prefetch.apply_source_max_weight_caps(
                charts, np.array([1.0, 0.0]), {"a": 0.5}
            )


class TestConfigAndBatchLossIntegration:
    def test_config_validation_and_default_off_exact_parity(self) -> None:
        with pytest.raises(ValueError, match="mapping"):
            config.ItgptDatasetConfig(
                training_index_path="x.json",
                source_max_weight_frac=["mv2"],  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="source_max_weight_frac"):
            config.ItgptDatasetConfig(
                training_index_path="x.json",
                source_max_weight_frac={"mv2": 1.5},
            )
        with pytest.raises(ValueError, match="non-empty strings"):
            config.ItgptDatasetConfig(
                training_index_path="x.json",
                source_max_weight_frac={"  ": 0.3},
            )
        with pytest.raises(ValueError, match="float in"):
            config.ItgptDatasetConfig(
                training_index_path="x.json",
                source_max_weight_frac={"mv2": True},  # type: ignore[dict-item]
            )
        with pytest.raises(ValueError, match="samebeat_subdiv_kl_weight"):
            config.ItgptRunConfig(samebeat_subdiv_kl_weight=-0.1)
        with pytest.raises(ValueError, match="samebeat_subdiv_kl_weight"):
            config.ItgptRunConfig(samebeat_subdiv_kl_weight=float("inf"))
        with pytest.raises(ValueError, match="intro_drumless_pos_weight"):
            config.ItgptRunConfig(intro_drumless_pos_weight=0.9)
        with pytest.raises(ValueError, match="finite"):
            config.ItgptRunConfig(intro_drumless_pos_weight=float("nan"))
        with pytest.raises(ValueError, match="intro_max_beats"):
            config.ItgptRunConfig(intro_max_beats=-2)

        exp_off = _make_tiny_exp()
        exp_on = _make_tiny_exp(
            samebeat_kl=0.15,
            micro_neg=2.5,
            intro_pos=1.8,
            intro_neg=1.5,
            intro_max_beats=4,
            stems_dropout=1.0,
        )
        torch.manual_seed(7)
        mdl = model_builder.build_model(exp_off, feature_dim=16)
        mdl.eval()

        def _eval_batch(
            exp: config.ItgptExperimentConfig,
            *,
            training: bool,
            mark_dynamic: bool = False,
        ) -> torch.Tensor:
            flags = loss_step.compute_loss_flags(exp)
            crit = models.ItgptPlacementLoss(
                micro_neighbor_neg_weight=exp.run.micro_neighbor_neg_weight
            )
            bufs = loss_step.build_criterion_buffers(crit, mdl)
            callables = loss_step.build_step_callables(
                mdl,
                crit,
                flags,
                target_device=torch.device("cpu"),
                eval_model=mdl,
                forward_logits_fn=mdl.forward_logits,
                forward_aux_fn=mdl.forward_with_aux,
                forward_hold_fn=None,
                buffers=bufs,
            )
            tr = _make_stems_transient(2, 8, 48, 88, drum_rms=0.8)
            tr[0, 0, :, 48] = 0.1
            tr[0, 1, :, 48] = 0.1
            inputs = {
                "audio": torch.zeros((2, 8, 48, 16)),
                "bpm": torch.full((2, 1), 120.0),
                "difficulty": torch.full((2, 1), 10.0),
                "mask": torch.ones((2, 8)),
                "transient": tr,
            }
            slots = torch.zeros((2, 8, constants.N_SLOTS))
            slots[0, 1, 12] = 1.0
            mask = torch.ones((2, 8))
            return step_exec.compute_batch_loss(
                inputs=inputs,
                slots=slots,
                mask=mask,
                hold_slots=None,
                teacher_probs=None,
                teacher_mask=None,
                flags=flags,
                callables=callables,
                buffers=bufs,
                target_device=torch.device("cpu"),
                is_tpu=False,
                amp_dtype=None,
                self_cond_rng=random.Random(0),
                forward_and_loss_holder=[None],
                training=training,
                mark_dynamic_inputs=mark_dynamic,
            )

        loss_off = _eval_batch(exp_off, training=True)
        loss_eval_on = _eval_batch(exp_on, training=False)
        loss_train_on = _eval_batch(exp_on, training=True, mark_dynamic=False)
        loss_train_on_dyn = _eval_batch(exp_on, training=True, mark_dynamic=True)
        assert torch.equal(loss_train_on, loss_train_on_dyn)
        assert float(loss_train_on.item()) > float(loss_off.item())
        assert float(loss_eval_on.item()) > float(loss_off.item())  # samebeat KL active

        # Verify zero-weight samebeat_kl + default intro weights match baseline exactly.
        exp_default_explicit = _make_tiny_exp(
            samebeat_kl=0.0,
            micro_neg=1.0,
            intro_pos=1.0,
            intro_neg=1.0,
            intro_max_beats=16,
        )
        assert torch.equal(loss_off, _eval_batch(exp_default_explicit, training=True))

    def test_canary_config_loads_and_matches_requirements(self) -> None:
        cfg_path = pathlib.Path(
            "configs/stage1/s1_unet_deltanet_omar_muq_256d8l_44k_hpss88_"
            "kdv11_samebeat_intro_mv2_l4.json"
        )
        exp = config.ItgptExperimentConfig.from_json(cfg_path)
        assert exp.dataset.source_max_weight_frac == {"multigenre_v2": 0.3}
        assert exp.dataset.n_frames_per_beat == 48
        assert exp.run.steps_per_epoch == 1400
        assert exp.run.kd_loss_weight == 0.3
        assert exp.run.kd_temperature == 1.5
        assert exp.run.micro_neighbor_neg_weight == 2.5
        assert exp.run.samebeat_subdiv_kl_weight == 0.15
        assert exp.run.intro_drumless_pos_weight == 1.8
        assert exp.run.intro_uncharted_neg_weight == 1.5
        assert exp.run.intro_max_beats == 16
        assert exp.model.beat_grid_jitter_max_frames == 0
        assert exp.model.self_cond_prob == 0.5
        assert exp.model.hold_active_head is False

    def test_teacher_kdv11_44k_manifest_is_valid_50_50(self) -> None:
        manifest_path = pathlib.Path("configs/stage1/teacher_kdv11_44k_mv2.json")
        groups, _ = teacher_cache_io.load_groups_manifest(manifest_path)
        assert len(groups) == 3
        padexp_w = 0.0
        mg_w = 0.0
        total_ckpts = 0
        for grp in groups:
            assert pathlib.Path(grp.config_path).is_file()
            cfg = config.ItgptExperimentConfig.from_json(grp.config_path)
            assert cfg.dataset.n_frames_per_beat == 48
            assert "44k" in cfg.dataset.transient_cache_suffix
            assert "44k" in cfg.dataset.stems_cache_suffix
            assert grp.checkpoint_weights is not None
            cw_sum = sum(grp.checkpoint_weights)
            for ckpt, cw in zip(grp.checkpoints, grp.checkpoint_weights, strict=True):
                eff = grp.weight * (cw / cw_sum)
                if "padexp" in ckpt:
                    padexp_w += eff
                else:
                    assert "multigenre" in ckpt
                    mg_w += eff
                total_ckpts += 1
        assert total_ckpts == 8
        assert math.isclose(padexp_w, 0.50, rel_tol=1e-9)
        assert math.isclose(mg_w, 0.50, rel_tol=1e-9)

    def test_kdv11_and_tpu_stage1_configs_build_model(self) -> None:
        stage1_dir = pathlib.Path(__file__).resolve().parents[2] / "configs" / "stage1"
        cfg_paths = sorted(
            set(stage1_dir.glob("*kdv11*.json")) | set(stage1_dir.glob("*tpu*.json"))
        )
        built = 0
        for cfg_path in cfg_paths:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
            if "model" not in raw:
                continue
            exp = config.ItgptExperimentConfig.from_dict(raw)
            model = model_builder.build_model(exp)
            assert model is not None
            built += 1
        assert built >= 2
