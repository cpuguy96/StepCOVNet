"""Tests for PR #18: RSI perf telemetry, fuse_rdrop_batch DDCL parity, ddcl_steps_per_chart."""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import pathlib
import tempfile
import time
import unittest
from typing import Any, Literal
from unittest import mock

import numpy as np
import torch

from stepcovnet import runtime
from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.dataset_prep import training_index
from stepcovnet.selection import (
    config,
    constants,
    datasets,
    evaluation,
    gla_model,
    hold_state,
    losses,
    models,
    trainers,
)


def _arrow_code(row: str) -> int:
    return int(row, 4)


def _write_tiny_mert_dataset(
    root: pathlib.Path,
    *,
    n_steps: int = 20,
    mert_dim: int = 16,
) -> pathlib.Path:
    """Create a tiny train/val MERT dataset for PR #18 unit tests."""
    corpus_root = root / "corpus"
    bundle = "pr18_pack"
    patterns = (
        ("1000", "0100", "0010", "0001", "2000", "0100", "3000", "1001"),
        ("0001", "0010", "0100", "1000", "0020", "1000", "0030", "0110"),
    )
    specs: tuple[tuple[str, Literal["train", "val"]], ...] = (
        ("song_tr0", "train"),
        ("song_tr1", "train"),
        ("song_val0", "val"),
    )
    entries: list[training_index.TrainingIndexEntry] = []
    for idx_i, (song_id, split) in enumerate(specs):
        song_dir = corpus_root / bundle / song_id
        song_dir.mkdir(parents=True, exist_ok=True)
        (song_dir / f"{song_id}.ogg").write_bytes(b"")
        pat = patterns[idx_i % len(patterns)]
        rows = [pat[i % len(pat)] for i in range(n_steps)]
        times = [0.25 * (i + 1) for i in range(n_steps)]
        codes = [_arrow_code(r) for r in rows]

        chart = prep_models.ParsedChart(
            summary=prep_models.ChartSummary(
                stepstype="dance-single",
                difficulty="hard",
                difficulty_kind="standard",
                meter=8,
                chart_name="",
                credit="",
                num_steps=n_steps,
            ),
            times_sec=times,
            arrow_rows=rows,
            column_codes=codes,
        )
        pack = prep_models.ParsedSongPack(
            schema_version=prep_constants.SCHEMA_VERSION,
            normalized_bundle=bundle,
            normalized_id=song_id,
            source_pack_relpath=f"{bundle}/{song_id}",
            source_simfile=f"{song_id}.sm",
            metadata=prep_models.SimfileMetadata(
                title=song_id,
                artist="test",
                subtitle="",
                music_filename=f"{song_id}.ogg",
                offset_sec=0.0,
                initial_bpm=120.0,
                bpm_segments=[prep_models.BpmSegment(start_beat=0.0, bpm=120.0)],
                selectable=True,
            ),
            charts=[chart],
            default_chart_index=0,
            available_charts=[],
            audio_filename=f"{song_id}.ogg",
            audio_source="music_tag",
            audio_resolved_relpath=f"{bundle}/{song_id}/{song_id}.ogg",
            warnings=[],
        )
        with (song_dir / f"{song_id}.chart.json").open("w", encoding="utf-8") as fh:
            json.dump(pack.as_dict(), fh)

        rng = np.random.default_rng(900 + idx_i)
        np.save(
            song_dir / f"{song_id}.mert.npy",
            rng.normal(size=(900, mert_dim)).astype(np.float32),
        )
        entries.append(
            training_index.TrainingIndexEntry(
                split=split,
                normalized_bundle=bundle,
                normalized_id=song_id,
                chart_index=0,
                output_relpath=f"{bundle}/{song_id}",
                chart_relpath=f"{bundle}/{song_id}/{song_id}.chart.json",
                audio_relpath=f"{bundle}/{song_id}/{song_id}.ogg",
                difficulty="hard",
                meter=8,
                num_steps=n_steps,
            )
        )
    idx = training_index.TrainingIndex(
        schema_version=prep_constants.SCHEMA_VERSION,
        output_dir=str(corpus_root),
        split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
        split_seed=42,
        val_fraction=0.33,
        created_at="2026-12-01T00:00:00Z",
        counts=training_index.TrainingIndexCounts(
            songs={"train": 2, "val": 1},
            rows={"train": 2, "val": 1},
        ),
        entries=entries,
    )
    idx_path = corpus_root / "training_index.json"
    with idx_path.open("w", encoding="utf-8") as fh:
        json.dump(dataclasses.asdict(idx), fh)
    return idx_path


class PerfRsiAndDdclSpeedupTest(unittest.TestCase):
    """Tests for PR #18 perf telemetry, ddcl_steps_per_chart, and fused R-Drop."""

    def test_ddcl_steps_per_chart_config_and_expand_teacher_probs_parity(self) -> None:
        """Verify ddcl_steps_per_chart validation, grouped sampling, and K4 parity."""
        ds_def = config.SelectionDatasetConfig(training_index_path="unused.json")
        self.assertEqual(ds_def.ddcl_steps_per_chart, 1)
        with self.assertRaises(ValueError):
            config.SelectionDatasetConfig(
                training_index_path="unused.json", ddcl_steps_per_chart=0
            )

        # Verify _expand_teacher_probs matches dense mirror_class_distribution <= 1e-6.
        rng = np.random.default_rng(12)
        prob_sub = rng.uniform(0.001, 0.03, size=(7, 64)).astype(np.float16)
        idx_sub = np.stack(
            [
                rng.choice(constants.N_ARROW_CLASSES, size=64, replace=False)
                for _ in range(7)
            ]
        ).astype(np.uint8)
        for m in constants.MIRROR_MODES:
            got = datasets._expand_teacher_probs(prob_sub, idx_sub, mirror_mode=m)
            base_m0 = datasets._expand_teacher_probs(prob_sub, idx_sub, mirror_mode=0)
            ref = hold_state.mirror_class_distribution(base_m0, m)
            np.testing.assert_allclose(got, ref, atol=1e-6, rtol=1e-6)
            np.testing.assert_allclose(got.sum(axis=-1), np.ones((7,)), atol=1e-5)

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_tiny_mert_dataset(root, n_steps=20, mert_dim=16)
            ds1 = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                audio_feature_type=constants.AUDIO_TYPE_MERT,
                audio_radius=2,
                context_len=16,
                ddcl_audio_steps=4,
                ddcl_steps_per_chart=1,
                batch_size=14,
                use_hold_state_input=True,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
                use_motif_input=True,
                motif_version=3,
                motif_top_k=4,
                use_future_rhythm_lookahead=True,
            )
            ds4 = dataclasses.replace(ds1, ddcl_steps_per_chart=4)
            loaded = datasets.load_selection_split(ds1, split="train")
            weights = datasets.chart_sampling_weights(loaded)
            datasets.precompute_selection_aux(
                loaded, ds1, include_ddcl_mert_pooled=True
            )
            kd_entries = {
                (ch.song_key, ch.difficulty): datasets.TeacherChartDistribution(
                    n_steps=ch.n_steps,
                    probs=np.full((ch.n_steps, 16), 1.0 / 16.0, dtype=np.float16),
                    top_k_indices=np.tile(
                        np.arange(16, dtype=np.uint8), (ch.n_steps, 1)
                    ),
                )
                for ch in loaded
            }
            tb = datasets.TeacherKdBundle(charts=kd_entries, top_k=16, temperature=1.25)
            batch4 = datasets.sample_ddcl_batch(
                loaded,
                ds4,
                np.random.default_rng(7),
                batch_size=14,
                chart_weights=weights,
                include_future_rhythm=True,
                teacher_bundle=tb,
                include_motif_v3=True,
                mtp_horizons=2,
            )
            self.assertEqual(batch4["prev_tokens"].shape, (14, 16))
            self.assertEqual(batch4["aux"].shape, (14, 16, ds4.aux_dim))
            self.assertEqual(batch4["targets"].shape, (14,))
            self.assertEqual(batch4["future_targets"].shape, (14, 2))
            self.assertEqual(batch4["teacher_probs"].shape, (14, 256))
            self.assertTrue(np.isfinite(batch4["aux"]).all())
            self.assertTrue(np.isfinite(batch4["teacher_probs"]).all())

    def test_ddcl_fuse_rdrop_batch_parity_with_causal_mem_and_mtp2(self) -> None:
        """Verify fuse_rdrop_batch=True == False on DdclSelectionModel+CausalMem+MTP2."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_tiny_mert_dataset(root, n_steps=18, mert_dim=16)
            ds_cfg = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                audio_feature_type=constants.AUDIO_TYPE_MERT,
                audio_radius=2,
                ddcl_audio_steps=4,
                ddcl_steps_per_chart=4,
                context_len=16,
                batch_size=4,
                mirror_augment=True,
                mirror_modes=(0, 1, 2, 3),
                use_hold_state_input=True,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
                use_motif_input=True,
                motif_version=3,
                motif_top_k=4,
                use_future_rhythm_lookahead=True,
            )
            mc_cfg = config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                lstm_units=32,
                lstm_layers=2,
                lstm_dropout=0.0,
                fc_dims=(48, 32),
                fc_dropout=0.0,
                mert_dim=16,
                ddcl_mert_hidden_dim=16,
                use_ddcl_future_rhythm=True,
                use_ddcl_target_aux_skip=True,
                ddcl_target_aux_skip_dim=16,
                use_motif_v3_attention=True,
                use_motif_v3_pointer_copy=True,
                motif_v3_dim=16,
                use_biaudio_encoder=True,
                biaudio_layers=1,
                use_causal_song_memory=True,
                causal_song_memory_dim=16,
                mtp_horizons=2,
            )
            losses_seen: dict[bool, tuple[float, float]] = {}
            weights_seen: dict[bool, list[tuple[str, torch.Tensor]]] = {}
            for fused in (False, True):
                out_dir = root / f"run_fused_{int(fused)}"
                exp = config.SelectionExperimentConfig(
                    dataset=ds_cfg,
                    model=mc_cfg,
                    run=config.SelectionRunConfig(
                        epoch=1,
                        steps_per_epoch=2,
                        eval_every_epochs=1,
                        rdrop_kl_weight=0.5,
                        k4_rdrop=True,
                        fuse_rdrop_batch=fused,
                        mtp_loss_weight=0.2,
                        mixed_precision=False,
                        seed=42,
                        model_output_dir=str(out_dir),
                    ),
                )
                with contextlib.redirect_stdout(io.StringIO()):
                    summary = trainers.train_selection(
                        exp, device="cpu", precision="fp32"
                    )
                self.assertTrue(np.isfinite(summary["best_val_loss"]))
                losses_seen[fused] = (
                    float(summary["best_val_loss"]),
                    float(summary["best_val_acc"]),
                )
                mdl, _, _ = models.load_selection_checkpoint(
                    out_dir / "best.pt", device="cpu"
                )
                weights_seen[fused] = [
                    (name, p.detach().clone()) for name, p in mdl.named_parameters()
                ]
            self.assertAlmostEqual(
                losses_seen[False][0], losses_seen[True][0], places=5
            )
            self.assertAlmostEqual(
                losses_seen[False][1], losses_seen[True][1], places=6
            )
            for (name, p_un), (_, p_fu) in zip(
                weights_seen[False], weights_seen[True], strict=True
            ):
                # Softmax key-projection biases have zero mathematical gradient;
                # AdamW can amplify ~1e-8 float32 rounding across batch layouts.
                tol = 2.5e-3 if name.endswith("k_proj.bias") else 1e-4
                torch.testing.assert_close(p_un, p_fu, atol=tol, rtol=1e-3)

    def test_trainer_telemetry_data_gpu_val_and_perf_warnings(self) -> None:
        """Verify data=/gpu=/val= telemetry and [PERF WARNING] triggers."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_tiny_mert_dataset(root, n_steps=16, mert_dim=16)
            ds_cfg = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                audio_feature_type=constants.AUDIO_TYPE_MERT,
                audio_radius=2,
                ddcl_audio_steps=4,
                ddcl_steps_per_chart=4,
                context_len=16,
                batch_size=4,
            )
            mc_cfg = config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                lstm_units=16,
                lstm_layers=1,
                lstm_dropout=0.0,
                fc_dims=(32, 16),
                fc_dropout=0.0,
                mert_dim=16,
                ddcl_mert_hidden_dim=16,
            )
            # 1. rdrop_kl_weight > 0 and fuse_rdrop_batch=False -> R-Drop PERF WARNING.
            buf_unfused = io.StringIO()
            exp_unfused = config.SelectionExperimentConfig(
                dataset=ds_cfg,
                model=mc_cfg,
                run=config.SelectionRunConfig(
                    epoch=2,
                    steps_per_epoch=2,
                    eval_every_epochs=2,
                    rdrop_kl_weight=0.5,
                    fuse_rdrop_batch=False,
                    mixed_precision=False,
                    model_output_dir=str(root / "unfused_warn"),
                ),
            )
            with contextlib.redirect_stdout(buf_unfused):
                trainers.train_selection(exp_unfused, device="cpu", precision="fp32")
            out1 = buf_unfused.getvalue()
            self.assertIn("[PERF WARNING]", out1)
            self.assertIn("fuse_rdrop_batch=False", out1)
            self.assertIn("[ep 001/002]", out1)
            self.assertIn("[ep 002/002]", out1)
            for line in out1.splitlines():
                if line.startswith("[ep "):
                    self.assertIn("data=", line)
                    self.assertIn("gpu=", line)
                    self.assertIn("val=", line)

            # 2. Simulated >30% data stall with train_step_s >= 5s -> stall PERF WARNING.
            # Epoch 1 (steps_per_epoch=1): perf_counter calls:
            # t0=0.0, t_wait0=0.0, data_end=4.0, t_gpu0=4.0, gpu_end=6.0, t_wait0=6.0,
            # t_sync0=6.0, sync_end=6.0, t_val0=6.0, val_end=7.0, elapsed=7.0
            fake_clock = iter([0.0, 0.0, 4.0, 4.0, 6.0, 6.0, 6.0, 6.0, 6.0, 7.0, 7.0])
            last_t = [7.0]

            def _fake_perf() -> float:
                try:
                    last_t[0] = next(fake_clock)
                except StopIteration:
                    last_t[0] += 0.1
                return last_t[0]

            buf_stall = io.StringIO()
            exp_fused = config.SelectionExperimentConfig(
                dataset=ds_cfg,
                model=mc_cfg,
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=1,
                    eval_every_epochs=1,
                    rdrop_kl_weight=0.5,
                    fuse_rdrop_batch=True,
                    mixed_precision=False,
                    model_output_dir=str(root / "stall_warn"),
                ),
            )
            with (
                mock.patch.object(
                    trainers.time, "perf_counter", side_effect=_fake_perf
                ),
                contextlib.redirect_stdout(buf_stall),
            ):
                trainers.train_selection(exp_fused, device="cpu", precision="fp32")
            out2 = buf_stall.getvalue()
            self.assertNotIn("fuse_rdrop_batch=False", out2)
            self.assertIn("[PERF WARNING] epoch 1: CPU data stall", out2)
            self.assertIn("data=4.0s gpu=2.0s val=1.0s", out2)

    def test_wave6b_d12_fast_configs_validate_and_build(self) -> None:
        """Verify Wave-6b D12 fast 2nd-seed configs validate & enable PR #18 speedups."""
        repo_root = pathlib.Path(__file__).resolve().parents[2]
        cfg_dir = repo_root / "configs" / "selection"
        specs = (
            (
                "ddcl_mert_allpad_xxl_768u_ctx256_s10_causalmem_motifv3plus_futrhythm_biaudio_k4rdrop_mtp2_ema_kdv4_s42_cos52.json",
                42,
                256,
            ),
            (
                "ddcl_mert_allpad_xl_ctx160_s10_causalmem_motifv3plus_futrhythm_biaudio_k4rdrop_mtp2_ema_kdv4_s123_cos48.json",
                123,
                160,
            ),
        )
        for fname, exp_seed, exp_ctx in specs:
            p = cfg_dir / fname
            self.assertTrue(p.is_file(), f"Missing {p}")
            exp = config.SelectionExperimentConfig.from_json(p)
            self.assertEqual(exp.model.model_type, constants.MODEL_TYPE_DDCL)
            self.assertTrue(exp.model.use_causal_song_memory)
            self.assertEqual(exp.model.mtp_horizons, 2)
            self.assertEqual(exp.dataset.context_len, exp_ctx)
            self.assertEqual(exp.dataset.ddcl_steps_per_chart, 4)
            self.assertTrue(exp.run.fuse_rdrop_batch)
            self.assertEqual(exp.run.seed, exp_seed)
            self.assertEqual(
                exp.run.kd_teacher_logits_path,
                "data/allpad_kd_teacher_v4/allpad_w5_k4_top64.npz",
            )
            self.assertAlmostEqual(exp.run.kd_temperature, 1.25)
            self.assertAlmostEqual(exp.run.kd_kl_weight, 0.65)
            self.assertEqual(pathlib.Path(exp.run.model_output_dir).name, p.stem)
            mdl = models.build_selection_model(exp)
            self.assertIsInstance(mdl, models.DdclSelectionModel)

    def test_pr22_tpu_sync_cadence_adamw_foreach_and_step_tail(self) -> None:
        """Verify PR #22 TPU sync cadence, AdamW foreach, and compiled step tail."""
        default_run = config.SelectionRunConfig()
        self.assertEqual(default_run.tpu_sync_every_steps, 1)
        self.assertFalse(default_run.tpu_compile_step_tail)
        with self.assertRaises(ValueError):
            config.SelectionRunConfig(tpu_sync_every_steps=0)

        self.assertEqual(
            [
                i
                for i in range(1, 11)
                if trainers._should_tpu_sync_step(
                    i, steps_per_epoch=10, sync_every_steps=4
                )
            ],
            [4, 8, 10],
        )

        # AdamW tries foreach=True on tpu and falls back cleanly on RuntimeError.
        tiny = torch.nn.Linear(4, 4)
        fake_tpu = mock.MagicMock(spec=torch.device)
        fake_tpu.type = "tpu"
        recorded_kwargs: list[dict[str, object]] = []

        class _FakeAdamWSuccess:
            def __init__(
                self,
                params: object,
                *,
                lr: float = 1e-3,
                weight_decay: float = 0.0,
                foreach: bool | None = None,
            ) -> None:
                _ = params, lr, weight_decay
                recorded_kwargs.append({"foreach": foreach})

        with mock.patch("torch.optim.AdamW", new=_FakeAdamWSuccess):
            trainers._build_adamw_optimizer(tiny, default_run, fake_tpu)
            self.assertEqual(recorded_kwargs, [{"foreach": True}])

        fb_kwargs: list[dict[str, object]] = []

        class _FakeAdamWFallback:
            def __init__(
                self,
                params: object,
                *,
                lr: float = 1e-3,
                weight_decay: float = 0.0,
                foreach: bool | None = None,
            ) -> None:
                _ = params, lr, weight_decay
                if foreach is not None:
                    fb_kwargs.append({"foreach": foreach})
                    raise RuntimeError("no foreach")
                fb_kwargs.append({})

        with mock.patch("torch.optim.AdamW", new=_FakeAdamWFallback):
            trainers._build_adamw_optimizer(tiny, default_run, fake_tpu)
            self.assertEqual(fb_kwargs, [{"foreach": True}, {}])

        # _compile_step_tail_fn uses backend="tpu" and falls back cleanly on failure.
        def _id(x: torch.Tensor) -> torch.Tensor:
            return x

        with mock.patch("torch.compile", return_value="compiled_fn") as mock_comp:
            out_fn = trainers._compile_step_tail_fn(_id, fake_tpu, enable=True)
            self.assertEqual(out_fn, "compiled_fn")
            self.assertEqual(mock_comp.call_args.kwargs.get("backend"), "tpu")
        with mock.patch("torch.compile", side_effect=RuntimeError("compile fail")):
            self.assertIs(
                trainers._compile_step_tail_fn(_id, fake_tpu, enable=True), _id
            )

        # Loss tail + RDrop tail match reference math within <= 1e-6.
        torch.manual_seed(13)
        logits1 = torch.randn(2, 6, constants.N_ARROW_CLASSES, requires_grad=True)
        logits2 = torch.randn(2, 6, constants.N_ARROW_CLASSES, requires_grad=True)
        targets = torch.randint(0, constants.N_ARROW_CLASSES, (2, 6))
        teacher_p = torch.softmax(torch.randn(2, 6, constants.N_ARROW_CLASSES), dim=-1)
        cls_perm = torch.tensor(constants.MIRROR_TABLES[1], dtype=torch.long)

        t_loss, s0_loss = trainers._compute_loss_tail_impl(
            logits1,
            targets,
            future_logits=None,
            future_targets_t=None,
            horizon_weights=None,
            vq_loss=None,
            label_smoothing=0.05,
            polyloss_eps=0.5,
            logit_bias_t=None,
            panel_aux_w=0.15,
            note_kind_aux_w=0.2,
            note_kind_class_weights=(1.0, 1.5, 1.5, 1.0, 1.0),
            kd_w=0.65,
            teacher_probs_t=teacher_p,
            kd_temperature=1.25,
        )
        kl_term = trainers._compute_rdrop_tail_impl(
            logits1, logits2, targets, cls_perm, 0.5
        )
        ref_t, ref_s0 = losses.compute_selection_loss(
            logits1, targets, label_smoothing=0.05, polyloss_eps=0.5
        )
        ref_t = (
            ref_t
            + 0.15 * losses.selection_panel_marginal_ce(logits1, targets)
            + 0.2
            * losses.selection_note_kind_marginal_ce(
                logits1, targets, class_weights=(1.0, 1.5, 1.5, 1.0, 1.0)
            )
            + 0.65
            * losses.selection_kd_kl(logits1, teacher_p, targets, temperature=1.25)
        )
        ref_kl = 0.5 * losses.selection_rdrop_kl(
            logits1, logits2[..., cls_perm], targets
        )
        self.assertLessEqual(float((t_loss - ref_t).abs().item()), 1e-6)
        self.assertLessEqual(float((s0_loss - ref_s0).abs().item()), 1e-6)
        self.assertLessEqual(float((kl_term - ref_kl).abs().item()), 1e-6)

        # E2E cadence in train_selection with mocked TPU: 3 steps, sync every 2 -> 2 mark_step calls.
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_tiny_mert_dataset(root, n_steps=10)
            out_dir = root / "tpu_cadence"
            exp = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(idx_path),
                    data_root=str(idx_path.parent),
                    audio_feature_type=constants.AUDIO_TYPE_NONE,
                    context_len=8,
                    mirror_augment=False,
                    mirror_modes=(0,),
                    batch_size=2,
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDC,
                    lstm_units=16,
                    lstm_layers=1,
                    fc_dims=(16, 16),
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=3,
                    eval_every_epochs=1,
                    use_ema=True,
                    mixed_precision=False,
                    eval_precision="fp32",
                    tpu_sync_every_steps=2,
                    tpu_compile_step_tail=True,
                    note_kind_aux_loss_weight=0.2,
                    model_output_dir=str(out_dir),
                ),
            )
            call_order: list[str] = []
            orig_get_tables = losses._get_note_kind_tables

            def _track_tables(
                dev: torch.device,
            ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
                call_order.append("prewarm")
                return orig_get_tables(dev)

            def _track_tail_comp(fn: object, _d: torch.device, **_kw: object) -> object:
                call_order.append("compile_tail")
                return fn

            with (
                mock.patch.object(
                    losses, "_get_note_kind_tables", side_effect=_track_tables
                ),
                mock.patch.object(trainers.runtime, "is_tpu_device", return_value=True),
                mock.patch.object(trainers.runtime, "synchronize"),
                mock.patch.object(trainers.runtime, "mark_step") as mock_mark,
                mock.patch.object(
                    trainers.runtime,
                    "compile_for_device",
                    side_effect=lambda m, _d, **_kw: m,
                ),
                mock.patch.object(
                    trainers,
                    "_compile_step_tail_fn",
                    side_effect=_track_tail_comp,
                ) as mock_tail_comp,
            ):
                trainers.train_selection(exp, device="cpu", precision="fp32")
            self.assertEqual(mock_mark.call_count, 2)
            self.assertTrue(mock_tail_comp.call_args.kwargs.get("enable"))
            self.assertGreaterEqual(len(call_order), 2)
            self.assertEqual(call_order[0], "prewarm")
            self.assertIn("compile_tail", call_order)

            # _get_note_kind_tables caches concrete device strings too ("tpu" -> "tpu:0").
            fake_tbl = torch.zeros(256, dtype=torch.long)

            class _AliasDev:
                def __str__(self) -> str:
                    return "tpu"

            with mock.patch.dict(losses._NOTE_KIND_DEVICE_CACHE, {}, clear=True):
                with mock.patch("torch.as_tensor", return_value=fake_tbl):
                    res_pair = losses._get_note_kind_tables(_AliasDev())  # type: ignore[arg-type]
                self.assertIs(losses._NOTE_KIND_DEVICE_CACHE["tpu"], res_pair)
                self.assertIs(losses._NOTE_KIND_DEVICE_CACHE["cpu"], res_pair)

            # ProphetNet horizons > 1 skips compiled loss tail (dynamic h_weights)
            # while still compiling rdrop_tail_fn.
            exp_mtp = dataclasses.replace(
                exp,
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_ITGPT,
                    d_model=16,
                    n_heads=2,
                    n_audio_layers=1,
                    n_pre_cross_layers=1,
                    n_cross_layers=1,
                    n_post_cross_layers=1,
                    prophetnet_horizons=2,
                ),
                run=dataclasses.replace(
                    exp.run,
                    use_ema=False,
                    ema_decay=0.0,
                    model_output_dir=str(root / "out_mtp"),
                ),
            )
            with (
                mock.patch.object(trainers.runtime, "is_tpu_device", return_value=True),
                mock.patch.object(trainers.runtime, "synchronize"),
                mock.patch.object(trainers.runtime, "mark_step"),
                mock.patch.object(
                    trainers.runtime,
                    "compile_for_device",
                    side_effect=lambda m, _d, **_kw: m,
                ),
                mock.patch.object(
                    trainers,
                    "_compile_step_tail_fn",
                    side_effect=lambda fn, _d, **_kw: fn,
                ) as mock_mtp_comp,
            ):
                trainers.train_selection(exp_mtp, device="cpu", precision="fp32")
            enables = [c.kwargs.get("enable") for c in mock_mtp_comp.call_args_list]
            self.assertEqual(enables, [False, True])

    def test_pr23_mert_attack_sustain_prepool_gla_bf16_and_compile_model(self) -> None:
        """Verify PR #23 11->2 MERT pooling parity, GLA bf16/fp16 scan, & compile_model."""
        # 1) SelectionRunConfig.compile_model round-trip and eager fallback.
        default_run = config.SelectionRunConfig()
        self.assertFalse(default_run.compile_model)
        rt_run = config.SelectionRunConfig.from_dict({"compile_model": True})
        self.assertTrue(rt_run.compile_model)
        self.assertTrue(rt_run.as_dict()["compile_model"])

        # 2) GLA chunked vs recurrent parity and finiteness in bf16 + fp16 + causality <= 1e-6.
        torch.manual_seed(23)
        gla = gla_model.ChunkedGatedLinearAttention(
            d_model=32, n_heads=4, chunk_size=8, dropout=0.0
        ).train()
        x = torch.randn(2, 19, 32, requires_grad=True)
        vm = torch.ones((2, 19), dtype=torch.bool)
        vm[1, 14:] = False

        for amp_dt in (torch.bfloat16, torch.float16):
            gla.eval()
            with torch.no_grad(), torch.autocast(device_type="cpu", dtype=amp_dt):
                y_chunk = gla(x, valid_mask=vm)
                y_rec = gla.forward_recurrent(x, valid_mask=vm)
            self.assertTrue(torch.isfinite(y_chunk).all())
            self.assertTrue(torch.isfinite(y_rec).all())
            torch.testing.assert_close(
                y_chunk.float(), y_rec.float(), atol=5e-2, rtol=5e-2
            )
            gla.train()
            x_tr = x.detach().clone().requires_grad_(True)
            with torch.autocast(device_type="cpu", dtype=amp_dt):
                loss = gla(x_tr, valid_mask=vm).float().sum()
            loss.backward()
            assert x_tr.grad is not None
            self.assertTrue(torch.isfinite(x_tr.grad).all())

        # Strict <= 1e-6 causality on GLA.
        gla.eval()
        x_mut = x.detach().clone()
        x_mut[:, 9:] = torch.randn(2, 10, 32)
        with torch.no_grad():
            y0 = gla(x, valid_mask=vm)
            ym = gla(x_mut, valid_mask=vm)
        self.assertLessEqual(float((ym[:, :9] - y0[:, :9]).abs().max().item()), 1e-6)

        # 3) Exact win_len=11 vs pre-pooled win_len=2 parity across all 3 seq families.
        ds_cfg = config.SelectionDatasetConfig(
            training_index_path="unused.json",
            audio_feature_type=constants.AUDIO_TYPE_MERT,
            audio_radius=5,
            context_len=12,
        )
        b, seq_len, mert_d = 2, 12, 16
        raw_audio = torch.randn(b, seq_len, 11, mert_d, dtype=torch.float32)
        mid = 11 // 2
        pooled_audio = torch.stack(
            [
                raw_audio[:, :, : mid + 1, :].mean(dim=2),
                raw_audio[:, :, mid:, :].mean(dim=2),
            ],
            dim=2,
        )
        prev_t = torch.randint(0, constants.N_ARROW_CLASSES, (b, seq_len))
        prev_t[:, 0] = constants.START_TOKEN_ID
        aux_t = torch.randn(b, seq_len, ds_cfg.aux_dim)

        for mtype in (
            constants.MODEL_TYPE_ITGPT,
            constants.MODEL_TYPE_GLA,
            constants.MODEL_TYPE_K4_GLA,
        ):
            torch.manual_seed(71)
            mc = config.SelectionModelConfig(
                model_type=mtype,
                d_model=64,
                n_heads=4,
                n_layers=2,
                n_pre_cross_layers=1,
                n_cross_layers=1,
                n_post_cross_layers=1,
                n_audio_layers=1,
                gla_chunk_size=8,
                gla_local_window=8,
                gla_local_every=2,
                mert_dim=mert_d,
                use_rvq=False,
                use_mert_attack_sustain=True,
                dropout_rate=0.0,
                audio_dropout=0.0,
            )
            mdl = models.build_selection_model(
                config.SelectionExperimentConfig(
                    dataset=ds_cfg, model=mc, run=default_run
                )
            ).eval()
            with torch.no_grad():
                out_raw = mdl(prev_t, aux_t, step_audio=raw_audio)["logits"]
                out_pool = mdl(prev_t, aux_t, step_audio=pooled_audio)["logits"]
            torch.testing.assert_close(out_pool, out_raw, atol=1e-5, rtol=1e-5)

            with torch.no_grad():
                out_raw_16 = mdl(prev_t, aux_t, step_audio=raw_audio.half().float())[
                    "logits"
                ]
                out_pool_16 = mdl(
                    prev_t, aux_t, step_audio=pooled_audio.half().float()
                )["logits"]
            torch.testing.assert_close(out_pool_16, out_raw_16, atol=2e-3, rtol=2e-3)

        # 4) sample_sequence_batch, eval, & train_selection compile fallback e2e check.
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_tiny_mert_dataset(root, n_steps=10, mert_dim=16)
            ds_mert = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(idx_path.parent),
                audio_feature_type=constants.AUDIO_TYPE_MERT,
                audio_radius=5,
                context_len=8,
                mirror_augment=False,
                mirror_modes=(0,),
                batch_size=2,
            )
            mc_k4 = config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_K4_GLA,
                d_model=64,
                n_heads=4,
                n_layers=2,
                n_audio_layers=1,
                gla_chunk_size=8,
                gla_local_window=8,
                gla_local_every=2,
                mert_dim=16,
                use_rvq=False,
                use_mert_attack_sustain=True,
                dropout_rate=0.0,
                audio_dropout=0.0,
            )
            tr_charts = datasets.load_selection_split(ds_mert, split="train")
            seq_batch = datasets.sample_sequence_batch(
                tr_charts,
                ds_mert,
                np.random.default_rng(7),
                pool_step_mert=True,
            )
            self.assertEqual(seq_batch["step_audio"].shape[2:], (2, 16))
            cached_as = tr_charts[0].get_step_mert_attack_sustain(radius=5)
            self.assertEqual(cached_as.shape[1:], (2, 16))

            exp = config.SelectionExperimentConfig(
                dataset=ds_mert,
                model=mc_k4,
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=1,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    eval_precision="fp32",
                    compile_model=True,
                    model_output_dir=str(root / "k4_compile_fb"),
                ),
            )
            with mock.patch.object(
                trainers.runtime,
                "compile_for_device",
                side_effect=RuntimeError("mock compile fail"),
            ) as mock_comp:
                trainers.train_selection(exp, device="cpu", precision="fp32")
            self.assertTrue(mock_comp.call_args.kwargs.get("enable"))

            reloaded, _, _ = models.load_selection_checkpoint(
                root / "k4_compile_fb" / "best.pt", device="cpu"
            )
            val_charts = datasets.load_selection_split(ds_mert, split="val")
            rep_pooled = evaluation.evaluate_selection_charts(
                reloaded, val_charts, exp, device=torch.device("cpu")
            )
            with mock.patch.object(
                evaluation, "_should_pool_seq_mert", return_value=False
            ):
                rep_raw = evaluation.evaluate_selection_charts(
                    reloaded, val_charts, exp, device=torch.device("cpu")
                )
            self.assertAlmostEqual(
                float(rep_pooled["micro"]["loss"]),
                float(rep_raw["micro"]["loss"]),
                places=5,
            )

    def test_pr25_rdrop_dedup_audio_parity_causality_and_tpu_flags(self) -> None:
        """Verify PR #25 B->2B R-Drop audio/BiAudio dedup across ITGPT/GLA/K4-GLA."""
        ds_cfg = config.SelectionDatasetConfig(
            training_index_path="unused.json",
            audio_feature_type=constants.AUDIO_TYPE_MERT,
            audio_radius=5,
            context_len=12,
            use_hold_state_input=True,
            use_panel_recency_input=True,
            use_foot_stance_input=True,
            use_motif_input=True,
            motif_version=3,
            use_motif_v3_rhythm_context=True,
            use_sustain_to_next_input=True,
            use_future_rhythm_lookahead=True,
        )
        b, seq_len, mert_d, k_cap = 2, 12, 16, 4
        mirror = trainers._K4BatchMirror(ds_cfg, torch.device("cpu"))
        prev0 = torch.randint(0, constants.N_ARROW_CLASSES, (b, seq_len))
        prev0[:, 0] = constants.START_TOKEN_ID
        aux0 = torch.randn(b, seq_len, ds_cfg.aux_dim)
        prev1 = mirror.tok_perms[1][prev0]
        aux1 = mirror.mirror_aux(aux0, 1)
        prev_cat = torch.cat([prev0, prev1], dim=0)
        aux_cat = torch.cat([aux0, aux1], dim=0)
        vm_cat = torch.ones((2 * b, seq_len), dtype=torch.bool)
        vm_cat[1, 10:] = False
        vm_cat[3, 10:] = False
        step_aud_b = torch.randn(b, seq_len, 2, mert_d)
        step_aud_2b = torch.cat([step_aud_b, step_aud_b], dim=0)

        cf0 = torch.randn(b, seq_len, k_cap, constants.MOTIF_V3_CAND_PLUS_DIM)
        cf0[..., 0] = 1.0
        mir_tbl = torch.tensor(constants.MIRROR_TABLES, dtype=torch.long)
        base_c = torch.randint(0, constants.N_ARROW_CLASSES, (b, seq_len, k_cap))
        ct0 = mir_tbl[:, base_c].permute(1, 2, 3, 0).contiguous()
        cands1 = mirror.mirror_motif_cands(
            {"motif_cand_feats": cf0, "motif_cand_targets": ct0}, 1
        )
        cf_cat = torch.cat([cf0, cands1["motif_cand_feats"]], dim=0)
        ct_cat = torch.cat([ct0, cands1["motif_cand_targets"]], dim=0)
        cv_cat = torch.ones((2 * b, seq_len, k_cap), dtype=torch.bool)

        for mtype in (
            constants.MODEL_TYPE_ITGPT,
            constants.MODEL_TYPE_GLA,
            constants.MODEL_TYPE_K4_GLA,
        ):
            torch.manual_seed(95)
            mc = config.SelectionModelConfig(
                model_type=mtype,
                d_model=64,
                n_heads=4,
                n_layers=2,
                n_pre_cross_layers=1,
                n_cross_layers=1,
                n_post_cross_layers=1,
                n_audio_layers=1,
                gla_chunk_size=8,
                gla_local_window=8,
                gla_local_every=2,
                mert_dim=mert_d,
                use_rvq=False,
                use_mert_attack_sustain=True,
                use_biaudio_encoder=True,
                biaudio_layers=1,
                use_causal_song_memory=True,
                causal_song_memory_dim=16,
                use_motif_v3_attention=True,
                use_motif_v3_pointer_copy=True,
                motif_v3_dim=16,
                dropout_rate=0.0,
                audio_dropout=0.0,
            )
            mdl = models.build_selection_model(
                config.SelectionExperimentConfig(
                    dataset=ds_cfg, model=mc, run=config.SelectionRunConfig()
                )
            ).eval()

            with torch.no_grad():
                out_ref = mdl(
                    prev_cat,
                    aux_cat,
                    step_audio=step_aud_2b,
                    valid_mask=vm_cat,
                    motif_cand_feats=cf_cat,
                    motif_cand_targets=ct_cat,
                    motif_cand_valid=cv_cat,
                    rdrop_dedup_audio=False,
                )
                aud_call_bs: list[int] = []
                bi_call_bs: list[int] = []
                orig_aud = mdl.encode_audio_context
                orig_bi = mdl.encode_biaudio_context

                def _spy_aud(
                    sa: torch.Tensor,
                    ax: torch.Tensor,
                    _rec: list[int] = aud_call_bs,
                    _fn: object = orig_aud,
                    **kw: object,
                ) -> object:
                    _rec.append(int(sa.shape[0]))
                    return _fn(sa, ax, **kw)  # type: ignore[operator]

                def _spy_bi(
                    ax: torch.Tensor,
                    _rec: list[int] = bi_call_bs,
                    _fn: object = orig_bi,
                    **kw: object,
                ) -> object:
                    _rec.append(int(ax.shape[0]))
                    return _fn(ax, **kw)  # type: ignore[operator]

                with (
                    mock.patch.object(
                        mdl, "encode_audio_context", side_effect=_spy_aud
                    ),
                    mock.patch.object(
                        mdl, "encode_biaudio_context", side_effect=_spy_bi
                    ),
                ):
                    out_dedup = mdl(
                        prev_cat,
                        aux_cat,
                        step_audio=step_aud_b,
                        valid_mask=vm_cat,
                        motif_cand_feats=cf_cat,
                        motif_cand_targets=ct_cat,
                        motif_cand_valid=cv_cat,
                        rdrop_dedup_audio=True,
                    )
            self.assertEqual(aud_call_bs, [b])
            self.assertEqual(bi_call_bs, [b])
            torch.testing.assert_close(
                out_dedup["logits"], out_ref["logits"], atol=1e-5, rtol=1e-5
            )
            torch.testing.assert_close(
                out_dedup["vq_loss"], out_ref["vq_loss"], atol=1e-5, rtol=1e-5
            )

            # Causality <= 1e-6 under rdrop_dedup_audio=True.
            prev_mut = prev_cat.clone()
            prev_mut[:, 6:] = torch.randint(
                0, constants.N_ARROW_CLASSES, (2 * b, seq_len - 6)
            )
            step_aux_mut = aux_cat.clone()
            non_aud = [
                i for i in range(ds_cfg.aux_dim) if i not in ds_cfg.audio_aux_indices
            ]
            step_aux_mut[:, 6:, non_aud] = torch.randn(2 * b, seq_len - 6, len(non_aud))
            with torch.no_grad():
                out_mut = mdl(
                    prev_mut,
                    aux_cat,
                    step_aux=step_aux_mut,
                    step_audio=step_aud_b,
                    valid_mask=vm_cat,
                    motif_cand_feats=cf_cat,
                    motif_cand_targets=ct_cat,
                    motif_cand_valid=cv_cat,
                    rdrop_dedup_audio=True,
                )
            self.assertLessEqual(
                float(
                    (out_mut["logits"][:, :6] - out_dedup["logits"][:, :6])
                    .abs()
                    .max()
                    .item()
                ),
                1e-6,
            )

            # Independent decoder dropout between halves + finite encoder grads in train().
            mc_tr = dataclasses.replace(mc, dropout_rate=0.3, audio_dropout=0.3)
            mdl_tr = models.build_selection_model(
                config.SelectionExperimentConfig(
                    dataset=ds_cfg, model=mc_tr, run=config.SelectionRunConfig()
                )
            ).train()
            same_prev = torch.cat([prev0, prev0], dim=0)
            same_aux = torch.cat([aux0, aux0], dim=0)
            out_tr = mdl_tr(
                same_prev,
                same_aux,
                step_audio=step_aud_b,
                rdrop_dedup_audio=True,
            )
            self.assertGreater(
                float((out_tr["logits"][:b] - out_tr["logits"][b:]).abs().max().item()),
                1e-4,
            )
            out_tr["logits"].sum().backward()
            assert mdl_tr.audio_encoder is not None
            assert mdl_tr.biaudio_encoder is not None
            self.assertTrue(
                any(
                    p.grad is not None and torch.isfinite(p.grad).all()
                    for p in mdl_tr.audio_encoder.parameters()
                )
            )
            self.assertTrue(
                any(
                    p.grad is not None and torch.isfinite(p.grad).all()
                    for p in mdl_tr.biaudio_encoder.parameters()
                )
            )

        # E2E train_selection w/ mocked TPU + tpu_sync_every_steps=8, tpu_compile_step_tail=True, compile_model=True
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_tiny_mert_dataset(root, n_steps=10, mert_dim=16)
            ds_mert = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(idx_path.parent),
                audio_feature_type=constants.AUDIO_TYPE_MERT,
                audio_radius=5,
                context_len=8,
                mirror_augment=True,
                mirror_modes=(0,),
                batch_size=2,
            )
            for mtype, k4_rd in (
                (constants.MODEL_TYPE_K4_GLA, False),
                (constants.MODEL_TYPE_ITGPT, True),
            ):
                exp = config.SelectionExperimentConfig(
                    dataset=ds_mert,
                    model=config.SelectionModelConfig(
                        model_type=mtype,
                        d_model=64,
                        n_heads=4,
                        n_layers=2,
                        n_pre_cross_layers=1,
                        n_cross_layers=1,
                        n_post_cross_layers=1,
                        n_audio_layers=1,
                        gla_chunk_size=8,
                        gla_local_window=8,
                        gla_local_every=2,
                        mert_dim=16,
                        use_rvq=False,
                        use_mert_attack_sustain=True,
                        use_biaudio_encoder=True,
                        biaudio_layers=1,
                        dropout_rate=0.0,
                        audio_dropout=0.0,
                    ),
                    run=config.SelectionRunConfig(
                        epoch=1,
                        steps_per_epoch=2,
                        eval_every_epochs=1,
                        rdrop_kl_weight=0.5,
                        k4_rdrop=k4_rd,
                        fuse_rdrop_batch=True,
                        mixed_precision=False,
                        eval_precision="fp32",
                        tpu_sync_every_steps=8,
                        tpu_compile_step_tail=True,
                        compile_model=True,
                        model_output_dir=str(root / f"pr25_{mtype}"),
                    ),
                )
                with (
                    mock.patch.object(
                        trainers.runtime, "is_tpu_device", return_value=True
                    ),
                    mock.patch.object(trainers.runtime, "synchronize"),
                    mock.patch.object(trainers.runtime, "mark_step"),
                    mock.patch.object(
                        trainers.runtime,
                        "compile_for_device",
                        side_effect=lambda m, _d, **_kw: m,
                    ),
                    mock.patch.object(
                        trainers,
                        "_compile_step_tail_fn",
                        side_effect=lambda fn, _d, **_kw: fn,
                    ),
                ):
                    summary = trainers.train_selection(
                        exp, device="cpu", precision="fp32"
                    )
                self.assertTrue(np.isfinite(summary["best_val_loss"]))


class Pr24DdclMultiTargetTest(unittest.TestCase):
    """Tests for PR #24 DDCL trailing-K multi-target supervision."""

    def test_pr24_config_and_multi_target_batch_parity_and_padding(self) -> None:
        """Verify ddcl_target_steps validation, padding near step 0, and K=1 parity."""
        ds_def = config.SelectionDatasetConfig(training_index_path="unused.json")
        self.assertEqual(ds_def.ddcl_target_steps, 1)
        with self.assertRaises(ValueError):
            config.SelectionDatasetConfig(
                training_index_path="unused.json", ddcl_target_steps=0
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_tiny_mert_dataset(root, n_steps=18, mert_dim=16)
            ds1 = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                audio_feature_type=constants.AUDIO_TYPE_MERT,
                audio_radius=2,
                ddcl_audio_steps=4,
                context_len=16,
                ddcl_steps_per_chart=1,
                ddcl_target_steps=1,
                batch_size=6,
                mirror_augment=True,
                mirror_modes=(0, 1, 2, 3),
                use_hold_state_input=True,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
                use_motif_input=True,
                motif_version=3,
                motif_top_k=4,
                use_future_rhythm_lookahead=True,
            )
            ds4 = dataclasses.replace(ds1, ddcl_target_steps=4)
            loaded = datasets.load_selection_split(ds1, split="train")
            weights = datasets.chart_sampling_weights(loaded)
            datasets.precompute_selection_aux(
                loaded, ds1, include_ddcl_mert_pooled=True
            )
            kd_entries = {
                (ch.song_key, ch.difficulty): datasets.TeacherChartDistribution(
                    n_steps=ch.n_steps,
                    probs=np.full((ch.n_steps, 16), 1.0 / 16.0, dtype=np.float16),
                    top_k_indices=np.tile(
                        np.arange(16, dtype=np.uint8), (ch.n_steps, 1)
                    ),
                )
                for ch in loaded
            }
            tb = datasets.TeacherKdBundle(charts=kd_entries, top_k=16, temperature=1.25)

            batch1 = datasets.sample_ddcl_batch(
                loaded,
                ds1,
                np.random.default_rng(123),
                batch_size=6,
                chart_weights=weights,
                include_future_rhythm=True,
                teacher_bundle=tb,
                include_motif_v3=True,
                mtp_horizons=2,
            )
            batch4 = datasets.sample_ddcl_batch(
                loaded,
                ds4,
                np.random.default_rng(123),
                batch_size=6,
                chart_weights=weights,
                include_future_rhythm=True,
                teacher_bundle=tb,
                include_motif_v3=True,
                mtp_horizons=2,
            )
            self.assertEqual(batch4["prev_tokens"].shape, (6, 16))
            self.assertEqual(batch4["aux"].shape, (6, 16, ds4.aux_dim))
            self.assertEqual(batch4["targets"].shape, (6, 4))
            self.assertEqual(batch4["future_targets"].shape, (6, 4, 2))
            self.assertEqual(batch4["past_audio"].shape, (6, 4, 4, 2, 16))
            self.assertEqual(batch4["future_audio"].shape, (6, 4, 4, 2, 16))
            self.assertEqual(batch4["future_rhythm"].shape, (6, 4, 4, 3))
            self.assertEqual(batch4["teacher_probs"].shape, (6, 4, 256))
            self.assertEqual(batch4["motif_cand_feats"].shape[:2], (6, 4))

            np.testing.assert_array_equal(batch4["prev_tokens"], batch1["prev_tokens"])
            np.testing.assert_allclose(batch4["aux"], batch1["aux"], atol=1e-6)
            np.testing.assert_array_equal(batch4["targets"][:, -1], batch1["targets"])
            np.testing.assert_array_equal(
                batch4["future_targets"][:, -1], batch1["future_targets"]
            )
            np.testing.assert_allclose(
                batch4["past_audio"][:, -1], batch1["past_audio"], atol=1e-6
            )
            np.testing.assert_allclose(
                batch4["future_audio"][:, -1], batch1["future_audio"], atol=1e-6
            )
            np.testing.assert_allclose(
                batch4["future_rhythm"][:, -1], batch1["future_rhythm"], atol=1e-6
            )
            np.testing.assert_allclose(
                batch4["teacher_probs"][:, -1], batch1["teacher_probs"], atol=1e-6
            )
            np.testing.assert_allclose(
                batch4["motif_cand_feats"][:, -1],
                batch1["motif_cand_feats"],
                atol=1e-6,
            )

            # Explicit early-step padding verification at anchor t_end=1 with K=4:
            # slots [-3, -2, -1, 0] correspond to t=[-2, -1, 0, 1], so first two are -100.
            pad_buf: dict[str, np.ndarray] = {}
            datasets._fill_ddcl_multi_target_examples(
                loaded[0],
                np.array([1], dtype=np.int64),
                ds4,
                out_bufs=pad_buf,
                offset=0,
                total_rows=1,
                k_tgt=4,
                include_future_rhythm=True,
                teacher_bundle=tb,
                use_v3=True,
                eff_v3_k=4,
                cand_slots=4,
                cand_dim=config.effective_motif_v3_cand_dim(ds4),
                mtp_horizons=2,
            )
            self.assertTrue((pad_buf["targets"][0, :2] == -100).all())
            self.assertTrue((pad_buf["targets"][0, 2:] >= 0).all())
            self.assertTrue((pad_buf["future_targets"][0, :2] == -100).all())
            self.assertTrue(np.all(pad_buf["past_audio"][0, :2] == 0))
            self.assertTrue(np.all(pad_buf["future_audio"][0, :2] == 0))
            self.assertTrue(np.all(pad_buf["future_rhythm"][0, :2] == 0))
            self.assertTrue(np.all(pad_buf["teacher_probs"][0, :2] == 0))
            self.assertTrue(np.all(pad_buf["motif_cand_feats"][0, :2] == 0))
            self.assertFalse(np.any(pad_buf["motif_cand_valid"][0, :2]))

    def test_pr24_model_forward_parity_and_prefix_causality(self) -> None:
        """Verify forward(..., K)[:, -1] == forward(..., 1) <= 1e-5 and prefix causality."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_tiny_mert_dataset(root, n_steps=20, mert_dim=16)
            ds1 = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                audio_feature_type=constants.AUDIO_TYPE_MERT,
                audio_radius=2,
                ddcl_audio_steps=4,
                context_len=16,
                ddcl_target_steps=1,
                batch_size=3,
                mirror_augment=False,
                use_hold_state_input=True,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
                use_motif_input=True,
                motif_version=3,
                motif_top_k=4,
                use_future_rhythm_lookahead=True,
            )
            ds4 = dataclasses.replace(ds1, ddcl_target_steps=4)
            loaded = datasets.load_selection_split(ds1, split="train")
            datasets.precompute_selection_aux(
                loaded, ds1, include_ddcl_mert_pooled=True
            )
            mc = config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                lstm_units=24,
                lstm_layers=1,
                mert_dim=16,
                ddcl_mert_hidden_dim=16,
                fc_dims=(24, 24),
                use_ddcl_future_rhythm=True,
                use_ddcl_target_aux_skip=True,
                ddcl_target_aux_skip_dim=16,
                use_biaudio_encoder=True,
                biaudio_layers=1,
                use_causal_song_memory=True,
                causal_song_memory_dim=24,
                use_k4_equivariant_head=True,
                use_motif_v3_attention=True,
                use_motif_v3_pointer_copy=True,
                motif_v3_dim=16,
                mtp_horizons=2,
            )
            exp = config.SelectionExperimentConfig(
                dataset=ds4,
                model=mc,
                run=config.SelectionRunConfig(mixed_precision=False),
            )
            torch.manual_seed(7)
            model = models.build_selection_model(exp)
            self.assertIsInstance(model, models.DdclSelectionModel)
            model.eval()

            # Direct FullSongCausalMemoryHead query_last_n parity check.
            assert model.causal_song_memory_head is not None
            mem = model.causal_song_memory_head
            torch.manual_seed(9)
            h_mem_in = torch.randn(2, 10, 24)
            aud_mem_in = torch.randn(2, 10, mem.audio_rhythm_dim)
            toks_mem = torch.randint(0, constants.N_ARROW_CLASSES, (2, 10))
            with torch.no_grad():
                h_full, d_full, _ = mem(h_mem_in, aud_mem_in, toks_mem)
                h_qn, d_qn, _ = mem(h_mem_in, aud_mem_in, toks_mem, query_last_n=4)
            self.assertLessEqual(
                float((h_qn - h_full[:, -4:, :]).abs().max().item()), 1e-6
            )
            self.assertLessEqual(
                float((d_qn - d_full[:, -4:, :]).abs().max().item()), 1e-6
            )

            batch1 = datasets.sample_ddcl_batch(
                loaded,
                ds1,
                np.random.default_rng(42),
                batch_size=3,
                include_future_rhythm=True,
                include_motif_v3=True,
                mtp_horizons=2,
            )
            batch4 = datasets.sample_ddcl_batch(
                loaded,
                ds4,
                np.random.default_rng(42),
                batch_size=3,
                include_future_rhythm=True,
                include_motif_v3=True,
                mtp_horizons=2,
            )
            with torch.no_grad():
                out1 = model(
                    torch.from_numpy(batch1["prev_tokens"]),
                    torch.from_numpy(batch1["aux"]),
                    past_audio=torch.from_numpy(batch1["past_audio"]),
                    future_audio=torch.from_numpy(batch1["future_audio"]),
                    future_rhythm=torch.from_numpy(batch1["future_rhythm"]),
                    motif_cand_feats=torch.from_numpy(batch1["motif_cand_feats"]),
                    motif_cand_targets=torch.from_numpy(batch1["motif_cand_targets"]),
                    motif_cand_valid=torch.from_numpy(batch1["motif_cand_valid"]),
                    return_future=True,
                )
                out4 = model(
                    torch.from_numpy(batch4["prev_tokens"]),
                    torch.from_numpy(batch4["aux"]),
                    past_audio=torch.from_numpy(batch4["past_audio"]),
                    future_audio=torch.from_numpy(batch4["future_audio"]),
                    future_rhythm=torch.from_numpy(batch4["future_rhythm"]),
                    motif_cand_feats=torch.from_numpy(batch4["motif_cand_feats"]),
                    motif_cand_targets=torch.from_numpy(batch4["motif_cand_targets"]),
                    motif_cand_valid=torch.from_numpy(batch4["motif_cand_valid"]),
                    return_future=True,
                    target_steps=4,
                )
            self.assertEqual(out4["logits"].shape, (3, 4, constants.N_ARROW_CLASSES))
            self.assertLessEqual(
                float((out4["logits"][:, -1, :] - out1["logits"]).abs().max().item()),
                1e-5,
            )
            for fl4, fl1 in zip(
                out4["future_logits"], out1["future_logits"], strict=True
            ):
                self.assertEqual(fl4.shape, (3, 4, constants.N_ARROW_CLASSES))
                self.assertLessEqual(
                    float((fl4[:, -1, :] - fl1).abs().max().item()), 1e-5
                )

            # Arrow prefix causality check with BiAudio active: mutating prev_tokens[:, -1]
            # must not alter logits[:, :3, :] (zeros <= 1e-6).
            prev_mut = torch.from_numpy(batch4["prev_tokens"]).clone()
            prev_mut[:, -1] = (prev_mut[:, -1] + 7) % constants.N_ARROW_CLASSES
            with torch.no_grad():
                out4_mut = model(
                    prev_mut,
                    torch.from_numpy(batch4["aux"]),
                    past_audio=torch.from_numpy(batch4["past_audio"]),
                    future_audio=torch.from_numpy(batch4["future_audio"]),
                    future_rhythm=torch.from_numpy(batch4["future_rhythm"]),
                    motif_cand_feats=torch.from_numpy(batch4["motif_cand_feats"]),
                    motif_cand_targets=torch.from_numpy(batch4["motif_cand_targets"]),
                    motif_cand_valid=torch.from_numpy(batch4["motif_cand_valid"]),
                    return_future=True,
                )
            self.assertLessEqual(
                float(
                    (out4_mut["logits"][:, :3, :] - out4["logits"][:, :3, :])
                    .abs()
                    .max()
                    .item()
                ),
                1e-6,
            )

            # Strict full-input prefix causality check without BiAudio: mutating last slot
            # across all tensors leaves slots [:3] unchanged (<= 1e-6).
            exp_causal = dataclasses.replace(
                exp, model=dataclasses.replace(mc, use_biaudio_encoder=False)
            )
            torch.manual_seed(11)
            m_causal = models.build_selection_model(exp_causal)
            m_causal.eval()
            aux_mut = torch.from_numpy(batch4["aux"]).clone()
            aux_mut[:, -1, :] += 2.5
            pa_mut = torch.from_numpy(batch4["past_audio"]).clone()
            pa_mut[:, -1] += 1.0
            fa_mut = torch.from_numpy(batch4["future_audio"]).clone()
            fa_mut[:, -1] += 1.0
            fr_mut = torch.from_numpy(batch4["future_rhythm"]).clone()
            fr_mut[:, -1] += 1.0
            cf_mut = torch.from_numpy(batch4["motif_cand_feats"]).clone()
            cf_mut[:, -1] += 1.0
            with torch.no_grad():
                base_c = m_causal(
                    torch.from_numpy(batch4["prev_tokens"]),
                    torch.from_numpy(batch4["aux"]),
                    past_audio=torch.from_numpy(batch4["past_audio"]),
                    future_audio=torch.from_numpy(batch4["future_audio"]),
                    future_rhythm=torch.from_numpy(batch4["future_rhythm"]),
                    motif_cand_feats=torch.from_numpy(batch4["motif_cand_feats"]),
                    motif_cand_targets=torch.from_numpy(batch4["motif_cand_targets"]),
                    motif_cand_valid=torch.from_numpy(batch4["motif_cand_valid"]),
                )
                mut_c = m_causal(
                    prev_mut,
                    aux_mut,
                    past_audio=pa_mut,
                    future_audio=fa_mut,
                    future_rhythm=fr_mut,
                    motif_cand_feats=cf_mut,
                    motif_cand_targets=torch.from_numpy(batch4["motif_cand_targets"]),
                    motif_cand_valid=torch.from_numpy(batch4["motif_cand_valid"]),
                )
            self.assertLessEqual(
                float(
                    (mut_c["logits"][:, :3, :] - base_c["logits"][:, :3, :])
                    .abs()
                    .max()
                    .item()
                ),
                1e-6,
            )

    def test_pr24_losses_and_e2e_k4_rdrop_kd_mtp2_training(self) -> None:
        """Verify 3D DDCL MTP loss alignment and E2E K4-RDrop + KD + MTP-2 train step."""
        torch.manual_seed(5)
        b, k, h = 2, 4, 2
        logits = torch.randn(b, k, constants.N_ARROW_CLASSES)
        fut_logits = [torch.randn(b, k, constants.N_ARROW_CLASSES) for _ in range(h)]
        targets = torch.randint(0, constants.N_ARROW_CLASSES, (b, k))
        targets[0, 0] = -100
        fut_targets = torch.randint(0, constants.N_ARROW_CLASSES, (b, k, h))
        fut_targets[0, 0, :] = -100
        fut_targets[1, -1, 1] = -100
        w = [1.0, 0.25, 0.25]

        tot_3d, s0_3d = losses.compute_selection_loss(
            logits,
            targets,
            future_logits=fut_logits,
            future_targets=fut_targets,
            horizon_weights=w,
            label_smoothing=0.05,
            polyloss_eps=0.5,
        )
        tot_2d, s0_2d = losses.compute_selection_loss(
            logits.view(b * k, -1),
            targets.view(b * k),
            future_logits=[fl.view(b * k, -1) for fl in fut_logits],
            future_targets=fut_targets.view(b * k, h),
            horizon_weights=w,
            label_smoothing=0.05,
            polyloss_eps=0.5,
        )
        self.assertLessEqual(float((tot_3d - tot_2d).abs().item()), 1e-6)
        self.assertLessEqual(float((s0_3d - s0_2d).abs().item()), 1e-6)

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_tiny_mert_dataset(root, n_steps=20, mert_dim=16)
            ds_cfg = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                audio_feature_type=constants.AUDIO_TYPE_MERT,
                audio_radius=2,
                ddcl_audio_steps=4,
                ddcl_steps_per_chart=2,
                ddcl_target_steps=4,
                context_len=16,
                batch_size=3,
                mirror_augment=True,
                mirror_modes=(0, 1, 2, 3),
                use_hold_state_input=True,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
                use_motif_input=True,
                motif_version=3,
                motif_top_k=4,
                use_future_rhythm_lookahead=True,
            )
            loaded = datasets.load_selection_split(ds_cfg, split="train")
            tb = datasets.TeacherKdBundle(
                charts={
                    (ch.song_key, ch.difficulty): datasets.TeacherChartDistribution(
                        n_steps=ch.n_steps,
                        probs=np.full((ch.n_steps, 16), 1.0 / 16.0, dtype=np.float16),
                        top_k_indices=np.tile(
                            np.arange(16, dtype=np.uint8), (ch.n_steps, 1)
                        ),
                    )
                    for ch in loaded
                },
                top_k=16,
                temperature=1.25,
            )
            out_dir = root / "pr24_e2e"
            exp = config.SelectionExperimentConfig(
                dataset=ds_cfg,
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDCL,
                    lstm_units=16,
                    lstm_layers=1,
                    mert_dim=16,
                    ddcl_mert_hidden_dim=12,
                    fc_dims=(16, 16),
                    use_ddcl_future_rhythm=True,
                    use_ddcl_target_aux_skip=True,
                    ddcl_target_aux_skip_dim=12,
                    use_biaudio_encoder=True,
                    biaudio_layers=1,
                    use_causal_song_memory=True,
                    causal_song_memory_dim=16,
                    use_k4_equivariant_head=True,
                    use_motif_v3_attention=True,
                    use_motif_v3_pointer_copy=True,
                    motif_v3_dim=12,
                    mtp_horizons=2,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    use_ema=True,
                    mixed_precision=False,
                    eval_precision="fp32",
                    rdrop_kl_weight=0.5,
                    k4_rdrop=True,
                    fuse_rdrop_batch=True,
                    mtp_loss_weight=0.5,
                    panel_aux_loss_weight=0.1,
                    note_kind_aux_loss_weight=0.1,
                    kd_teacher_logits_path="mock_kd.npz",
                    kd_kl_weight=0.4,
                    kd_temperature=1.25,
                    model_output_dir=str(out_dir),
                ),
            )
            with (
                mock.patch.object(
                    trainers.datasets, "load_teacher_kd_bundle", return_value=tb
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                summary = trainers.train_selection(exp, device="cpu", precision="fp32")
            self.assertTrue(np.isfinite(summary["best_val_loss"]))
            self.assertTrue((out_dir / "best.pt").exists())

    def test_pr24_multi_target_throughput_speedup(self) -> None:
        """Benchmark DDCL K=8 multi-target vs K=1 single-target ms/target on CPU."""
        torch.manual_seed(3)
        ctx = 32
        k_tgt = 8
        total_targets = 32
        ds_cfg = config.SelectionDatasetConfig(
            training_index_path="unused.json",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            context_len=ctx,
            ddcl_target_steps=k_tgt,
        )
        mc = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_DDCL,
            lstm_units=48,
            lstm_layers=2,
            fc_dims=(48, 48),
            use_biaudio_encoder=True,
            biaudio_layers=2,
            use_causal_song_memory=True,
            causal_song_memory_dim=48,
        )
        model = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_cfg,
                model=mc,
                run=config.SelectionRunConfig(mixed_precision=False),
            )
        )
        model.train()

        prev1 = torch.randint(0, constants.N_ARROW_CLASSES, (total_targets, ctx))
        aux1 = torch.randn(total_targets, ctx, ds_cfg.aux_dim)
        tgt1 = torch.randint(0, constants.N_ARROW_CLASSES, (total_targets,))

        b_k = total_targets // k_tgt
        prevk = prev1[:b_k]
        auxk = aux1[:b_k]
        tgtk = tgt1[:total_targets].view(b_k, k_tgt)

        # Warmup
        for _ in range(2):
            losses.selection_cross_entropy(
                model(prev1, aux1)["logits"], tgt1
            ).backward()
            losses.selection_cross_entropy(
                model(prevk, auxk, target_steps=k_tgt)["logits"], tgtk
            ).backward()
        model.zero_grad(set_to_none=True)

        n_iters = 5
        t0 = time.perf_counter()
        for _ in range(n_iters):
            model.zero_grad(set_to_none=True)
            loss = losses.selection_cross_entropy(model(prev1, aux1)["logits"], tgt1)
            loss.backward()
        k1_ms = (time.perf_counter() - t0) * 1000.0 / float(n_iters * total_targets)

        t1 = time.perf_counter()
        for _ in range(n_iters):
            model.zero_grad(set_to_none=True)
            loss = losses.selection_cross_entropy(
                model(prevk, auxk, target_steps=k_tgt)["logits"], tgtk
            )
            loss.backward()
        kk_ms = (time.perf_counter() - t1) * 1000.0 / float(n_iters * total_targets)

        self.assertLess(kk_ms, k1_ms)

    def test_wave8_d13_configs_validate_and_build(self) -> None:
        """Verify Wave-8 D13b-XXL & D13b-XL configs validate & build with K=8."""
        repo_root = pathlib.Path(__file__).resolve().parents[2]
        cfg_dir = repo_root / "configs" / "selection"
        specs = (
            (
                "ddcl_mert_allpad_xxl_768u_ctx256_s10_t8_causalmem_motifv3plus_futrhythm_biaudio_k4rdrop_mtp2_ema_kdv5_s42_cos56.json",
                256,
                8.5e-4,
                56,
            ),
            (
                "ddcl_mert_allpad_xl_ctx160_s10_t8_causalmem_motifv3plus_futrhythm_biaudio_k4rdrop_mtp2_ema_kdv5_s42_cos52.json",
                160,
                9e-4,
                52,
            ),
        )
        for fname, exp_ctx, exp_lr, exp_ep in specs:
            p = cfg_dir / fname
            self.assertTrue(p.is_file(), f"Missing {p}")
            exp = config.SelectionExperimentConfig.from_json(p)
            self.assertEqual(exp.model.model_type, constants.MODEL_TYPE_DDCL)
            self.assertEqual(exp.dataset.context_len, exp_ctx)
            self.assertEqual(exp.dataset.batch_size, 32)
            self.assertEqual(exp.dataset.ddcl_target_steps, 8)
            self.assertEqual(exp.dataset.ddcl_steps_per_chart, 2)
            self.assertEqual(exp.run.epoch, exp_ep)
            self.assertEqual(exp.run.steps_per_epoch, 250)
            self.assertEqual(exp.run.warmup_epochs, 4)
            self.assertEqual(exp.run.eval_every_epochs, 4)
            self.assertAlmostEqual(exp.run.learning_rate, exp_lr)
            self.assertTrue(exp.run.fuse_rdrop_batch)
            self.assertTrue(exp.run.compile_model)
            self.assertEqual(exp.run.early_stopping_min_epochs, 20)
            self.assertEqual(exp.run.early_stopping_patience, 4)
            self.assertEqual(pathlib.Path(exp.run.model_output_dir).name, p.stem)
            mdl = models.build_selection_model(exp)
            self.assertIsInstance(mdl, models.DdclSelectionModel)

    def test_wave9_structural_kdv5_configs_validate_and_smoke(self) -> None:
        """Verify all 5 Wave-9 structural KDv5 configs validate, build, & run fwd+bwd."""
        repo_root = pathlib.Path(__file__).resolve().parents[2]
        cfg_dir = repo_root / "configs" / "selection"
        specs = (
            (
                "ddcl_mert_allpad_xxl_1024u_ctx320_s12_t8_causalmem_motifv3plus_futrhythm_biaudio_k4rdrop_mtp2_ema_kdv5_s123_cos56.json",
                constants.MODEL_TYPE_DDCL,
                123,
            ),
            (
                "ddcl_mert_allpad_xl_ctx256_s12_t8_k4eq_causalmem_motifv3plus_futrhythm_biaudio_k4rdrop_mtp2_ema_kdv5_s123_cos52.json",
                constants.MODEL_TYPE_DDCL,
                123,
            ),
            (
                "gla_mert_allpad_256d_9l_ctx256_motifv3plus_futrhythm_causalmem_biaudio_k4rdrop_ema_kdv5_s42_bs24_cos40.json",
                constants.MODEL_TYPE_GLA,
                42,
            ),
            (
                "itgpt_mert_allpad_deep10l_mtp2_ctx256_motifv3plus_futrhythm_causalmem_biaudio_k4rdrop_ema_kdv5_s42_bs24_s180_cos32.json",
                constants.MODEL_TYPE_ITGPT,
                42,
            ),
            (
                "ddc_mert_allpad_1024u_3l_ctx256_mertbn64_biaudio_causalmem_motifv3plus_futrhythm_k4rdrop_mtp2_ema_kdv5_s42_cos32.json",
                constants.MODEL_TYPE_DDC,
                42,
            ),
        )
        loaded_exps: dict[str, config.SelectionExperimentConfig] = {}
        for fname, exp_mtype, exp_seed in specs:
            p = cfg_dir / fname
            self.assertTrue(p.is_file(), f"Missing {p}")
            exp = config.SelectionExperimentConfig.from_json(p)
            self.assertEqual(exp.model.model_type, exp_mtype)
            self.assertEqual(
                exp.run.kd_teacher_logits_path,
                "data/allpad_kd_teacher_v5/allpad_w6_k4_top64.npz",
            )
            self.assertTrue(exp.run.compile_model)
            self.assertTrue(exp.run.fuse_rdrop_batch)
            self.assertEqual(exp.run.seed, exp_seed)
            self.assertEqual(pathlib.Path(exp.run.model_output_dir).name, p.stem)
            mdl = models.build_selection_model(exp)
            self.assertIsNotNone(mdl)
            loaded_exps[fname] = exp

        # Spot-check key Wave-9 structural differences.
        e_xxl = loaded_exps[specs[0][0]]
        self.assertEqual(e_xxl.model.lstm_units, 1024)
        self.assertEqual(e_xxl.model.fc_dims, (896, 448))
        self.assertEqual(e_xxl.dataset.context_len, 320)
        self.assertEqual(e_xxl.dataset.ddcl_audio_steps, 12)
        self.assertAlmostEqual(e_xxl.run.learning_rate, 7e-4)

        e_k4eq = loaded_exps[specs[1][0]]
        self.assertEqual(e_k4eq.dataset.context_len, 256)
        self.assertEqual(e_k4eq.dataset.ddcl_audio_steps, 12)
        self.assertTrue(e_k4eq.model.use_k4_equivariant_head)

        e_i10 = loaded_exps[specs[3][0]]
        self.assertEqual(e_i10.model.n_pre_cross_layers, 5)
        self.assertEqual(e_i10.model.n_cross_layers, 3)
        self.assertEqual(e_i10.model.n_post_cross_layers, 2)
        self.assertEqual(e_i10.model.prophetnet_horizons, 2)
        self.assertAlmostEqual(e_i10.dataset.motif_min_sim, 0.75)
        self.assertEqual(e_i10.dataset.batch_size, 24)
        self.assertEqual(e_i10.run.steps_per_epoch, 180)
        self.assertAlmostEqual(e_i10.run.learning_rate, 3.8e-4)

        e_c12 = loaded_exps[specs[4][0]]
        self.assertEqual(e_c12.dataset.lazy_audio_cache_size, 64)
        self.assertEqual(e_c12.run.eval_every_epochs, 4)
        self.assertEqual(e_c12.run.early_stopping_patience, 4)

        # Tiny CPU forward+backward loss smoke passes across all 5 structural setups
        # (including ItgptSelectionModel prophetnet_horizons=2 + trainers._forward_step_loss).
        torch.manual_seed(17)
        b, seq_len, mert_dim = 2, 10, 16
        for fname, exp in loaded_exps.items():
            tiny_ds = dataclasses.replace(
                exp.dataset,
                context_len=seq_len,
                ddcl_audio_steps=4,
                ddcl_target_steps=4,
                batch_size=b,
                motif_top_k=4,
            )
            cand_dim = config.effective_motif_v3_cand_dim(tiny_ds)
            cand_slots = 4 + (
                constants.MOTIF_V3_PREV_CONT_SLOTS
                if tiny_ds.use_motif_v3_prev_cont
                else 0
            )
            tiny_mc = dataclasses.replace(
                exp.model,
                lstm_units=16,
                lstm_layers=1,
                fc_dims=(16, 16),
                ddcl_target_aux_skip_dim=12,
                ddcl_mert_hidden_dim=12,
                d_model=16,
                n_heads=4,
                n_audio_layers=1,
                n_pre_cross_layers=1,
                n_cross_layers=1,
                n_post_cross_layers=1,
                n_layers=3,
                gla_chunk_size=4,
                gla_local_window=4,
                itgpt_aux_head_skip_dim=12,
                ddc_aux_head_skip_dim=12,
                ddc_step_mert_bottleneck_dim=12,
                biaudio_dim=16,
                biaudio_layers=1,
                causal_song_memory_dim=16,
                motif_v3_dim=12,
                mert_dim=mert_dim,
            )
            tiny_exp = config.SelectionExperimentConfig(
                dataset=tiny_ds,
                model=tiny_mc,
                run=dataclasses.replace(exp.run, mixed_precision=False),
            )
            mdl = models.build_selection_model(tiny_exp)
            mdl.train()
            prev_t = torch.randint(0, constants.N_ARROW_CLASSES, (b, seq_len))
            aux_t = torch.randn(b, seq_len, tiny_ds.aux_dim)

            if tiny_mc.model_type == constants.MODEL_TYPE_DDCL:
                k_t = tiny_ds.ddcl_target_steps
                pa = torch.randn(b, k_t, tiny_ds.ddcl_audio_steps, 2, mert_dim)
                fa = torch.randn(b, k_t, tiny_ds.ddcl_audio_steps, 2, mert_dim)
                fr = torch.randn(
                    b, k_t, tiny_ds.ddcl_audio_steps, constants.DDCL_FUTURE_RHYTHM_DIM
                )
                cf = torch.randn(b, k_t, cand_slots, cand_dim)
                ct = torch.randint(0, 4, (b, k_t, cand_slots, 4))
                cv = torch.ones(b, k_t, cand_slots, dtype=torch.bool)
                tgt = torch.randint(0, constants.N_ARROW_CLASSES, (b, k_t))
                ft = torch.randint(
                    0, constants.N_ARROW_CLASSES, (b, k_t, tiny_mc.mtp_horizons)
                )
                out = mdl(
                    prev_t,
                    aux_t,
                    past_audio=pa,
                    future_audio=fa,
                    future_rhythm=fr,
                    motif_cand_feats=cf,
                    motif_cand_targets=ct,
                    motif_cand_valid=cv,
                    return_future=True,
                    target_steps=k_t,
                )
                loss, _ = losses.compute_selection_loss(
                    out["logits"],
                    tgt,
                    future_logits=out.get("future_logits"),
                    future_targets=ft,
                    horizon_weights=[1.0, 0.1, 0.1],
                )
            elif tiny_mc.model_type == constants.MODEL_TYPE_ITGPT:
                # Exercise trainers._forward_step_loss w/ prophetnet_horizons=2 + rdrop_dedup_audio.
                aud_half = torch.randn(b, seq_len, 2, mert_dim)
                prev_cat = torch.cat([prev_t, prev_t], dim=0)
                aux_cat = torch.cat([aux_t, aux_t], dim=0)
                tgt_cat = torch.randint(0, constants.N_ARROW_CLASSES, (2 * b, seq_len))
                valid_cat = torch.ones(2 * b, seq_len, dtype=torch.bool)
                cf_cat = torch.randn(2 * b, seq_len, cand_slots, cand_dim)
                ct_cat = torch.randint(0, 4, (2 * b, seq_len, cand_slots, 4))
                cv_cat = torch.ones(2 * b, seq_len, cand_slots, dtype=torch.bool)
                logits, loss, _ = trainers._forward_step_loss(
                    mdl,
                    is_ddcl=False,
                    is_itgpt=True,
                    prev_t=prev_cat,
                    aux_t=aux_cat,
                    step_aux_t=aux_cat,
                    targets_t=tgt_cat,
                    ddcl_kwargs={},
                    valid_t=valid_cat,
                    aud_t=aud_half,
                    teacher_probs_t=None,
                    motif_cand_kwargs={
                        "motif_cand_feats": cf_cat,
                        "motif_cand_targets": ct_cat,
                        "motif_cand_valid": cv_cat,
                    },
                    mc_cfg=tiny_mc,
                    run_cfg=tiny_exp.run,
                    global_step=1,
                    total_opt_steps=10,
                    rdrop_dedup_audio=True,
                )
                self.assertEqual(
                    logits.shape, (2 * b, seq_len, constants.N_ARROW_CLASSES)
                )
            elif tiny_mc.model_type == constants.MODEL_TYPE_GLA:
                aud_t = torch.randn(b, seq_len, 2, mert_dim)
                valid_m = torch.ones(b, seq_len, dtype=torch.bool)
                cf = torch.randn(b, seq_len, cand_slots, cand_dim)
                ct = torch.randint(0, 4, (b, seq_len, cand_slots, 4))
                cv = torch.ones(b, seq_len, cand_slots, dtype=torch.bool)
                tgt = torch.randint(0, constants.N_ARROW_CLASSES, (b, seq_len))
                out = mdl(
                    prev_t,
                    aux_t,
                    step_audio=aud_t,
                    valid_mask=valid_m,
                    motif_cand_feats=cf,
                    motif_cand_targets=ct,
                    motif_cand_valid=cv,
                )
                loss, _ = losses.compute_selection_loss(out["logits"], tgt)
            else:
                aud_t = torch.randn(b, seq_len, 2, mert_dim)
                valid_m = torch.ones(b, seq_len, dtype=torch.bool)
                cf = torch.randn(b, seq_len, cand_slots, cand_dim)
                ct = torch.randint(0, 4, (b, seq_len, cand_slots, 4))
                cv = torch.ones(b, seq_len, cand_slots, dtype=torch.bool)
                tgt = torch.randint(0, constants.N_ARROW_CLASSES, (b, seq_len))
                _, loss, _ = trainers._forward_step_loss(
                    mdl,
                    is_ddcl=False,
                    is_itgpt=False,
                    prev_t=prev_t,
                    aux_t=aux_t,
                    step_aux_t=aux_t,
                    targets_t=tgt,
                    ddcl_kwargs={},
                    valid_t=valid_m,
                    aud_t=aud_t,
                    teacher_probs_t=None,
                    motif_cand_kwargs={
                        "motif_cand_feats": cf,
                        "motif_cand_targets": ct,
                        "motif_cand_valid": cv,
                    },
                    mc_cfg=tiny_mc,
                    run_cfg=tiny_exp.run,
                    global_step=1,
                    total_opt_steps=10,
                )

            self.assertTrue(torch.isfinite(loss), f"Non-finite loss for {fname}")
            mdl.zero_grad(set_to_none=True)
            loss.backward()
            has_grad = any(
                p.grad is not None and torch.isfinite(p.grad).all()
                for p in mdl.parameters()
            )
            self.assertTrue(has_grad, f"Missing/non-finite grads for {fname}")

    def test_pr26_dual_ema_val_parity_and_shared_ddcl_gather(self) -> None:
        """Verify PR #26 bit-exact raw+EMA parity, 50% DDCL gather reduction, and CUDA bs."""
        self.assertEqual(
            evaluation._resolve_ddcl_eval_batch_size(torch.device("cuda"), None), 1024
        )
        self.assertEqual(
            evaluation._resolve_ddcl_eval_batch_size(torch.device("cpu"), None), 128
        )
        self.assertEqual(
            evaluation._resolve_ddcl_eval_batch_size(torch.device("cuda"), 256), 256
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_tiny_mert_dataset(root, n_steps=20, mert_dim=16)
            ds_ddcl = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                audio_feature_type=constants.AUDIO_TYPE_MERT,
                audio_radius=2,
                ddcl_audio_steps=4,
                context_len=12,
                batch_size=4,
                mirror_augment=False,
                use_hold_state_input=True,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
                use_motif_input=True,
                motif_version=3,
                motif_top_k=4,
                use_future_rhythm_lookahead=True,
            )
            mc_ddcl = config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                lstm_units=16,
                lstm_layers=1,
                mert_dim=16,
                ddcl_mert_hidden_dim=16,
                fc_dims=(16, 16),
                use_ddcl_future_rhythm=True,
                use_biaudio_encoder=True,
                biaudio_layers=1,
                use_causal_song_memory=True,
                causal_song_memory_dim=16,
                use_k4_equivariant_head=True,
                use_motif_v3_attention=True,
                use_motif_v3_pointer_copy=True,
                motif_v3_dim=16,
                mtp_horizons=2,
            )
            val_charts = datasets.load_selection_split(ds_ddcl, split="val")
            datasets.precompute_selection_aux(
                val_charts, ds_ddcl, include_ddcl_mert_pooled=True
            )
            exp_ddcl = config.SelectionExperimentConfig(
                dataset=ds_ddcl,
                model=mc_ddcl,
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    ema_decay=0.5,
                    eval_ema_from_epoch=1,
                    mixed_precision=False,
                    model_output_dir=str(root / "out_ddcl"),
                    seed=17,
                ),
            )
            torch.manual_seed(17)
            mdl = models.build_selection_model(exp_ddcl)
            ema = runtime.ModelEMA(mdl, momentum=0.5)
            with torch.no_grad():
                for p in mdl.parameters():
                    p.add_(0.05)
            ema.update(mdl)
            with torch.no_grad():
                for p in mdl.parameters():
                    p.sub_(0.03)
            raw_param_snapshot = [p.detach().clone() for p in mdl.parameters()]

            # Separate baseline passes vs shared evaluate_selection_charts_with_ema
            # while counting build_ddcl_step_examples invocations.
            call_count = 0
            orig_build = datasets.build_ddcl_step_examples

            def _counting_build(*args: Any, **kwargs: Any) -> dict[str, np.ndarray]:
                nonlocal call_count
                call_count += 1
                return orig_build(*args, **kwargs)

            cpu_dev = torch.device("cpu")
            with mock.patch.object(
                datasets, "build_ddcl_step_examples", side_effect=_counting_build
            ):
                sep_raw = evaluation.evaluate_selection_charts(
                    mdl, val_charts, exp_ddcl, device=cpu_dev, seed=17, precision="fp32"
                )
                with ema.average_parameters(mdl):
                    sep_ema = evaluation.evaluate_selection_charts(
                        mdl,
                        val_charts,
                        exp_ddcl,
                        device=cpu_dev,
                        seed=17,
                        precision="fp32",
                    )
                sep_calls = call_count
                call_count = 0
                sh_raw, sh_ema = evaluation.evaluate_selection_charts_with_ema(
                    mdl,
                    val_charts,
                    exp_ddcl,
                    ema=ema,
                    ema_target_model=mdl,
                    device=cpu_dev,
                    seed=17,
                    precision="fp32",
                )
                shared_calls = call_count

            self.assertGreater(sep_calls, 0)
            self.assertEqual(shared_calls * 2, sep_calls)
            for snap, cur in zip(raw_param_snapshot, mdl.parameters(), strict=True):
                self.assertEqual(float((cur.detach() - snap).abs().max()), 0.0)
            for got, want in ((sh_raw, sep_raw), (sh_ema, sep_ema)):
                for key, w_val in want["micro"].items():
                    self.assertAlmostEqual(
                        float(got["micro"][key]), float(w_val), delta=1e-6
                    )
                for key, w_val in want["macro"].items():
                    self.assertAlmostEqual(
                        float(got["macro"][key]), float(w_val), delta=1e-6
                    )

            # Verify ITGPT/DDC paths (covering both batched_pairs <= ctx and single_pairs > ctx)
            # also maintain atol=1e-6 parity.
            for mtype, ctx_len in (
                (constants.MODEL_TYPE_DDC, 12),
                (constants.MODEL_TYPE_ITGPT, 8),
            ):
                ds_seq = dataclasses.replace(ds_ddcl, context_len=ctx_len)
                mc_seq = (
                    config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_DDC,
                        lstm_units=16,
                        lstm_layers=1,
                        mert_dim=16,
                        use_ddc_step_mert=True,
                        ddc_step_mert_bottleneck_dim=8,
                    )
                    if mtype == constants.MODEL_TYPE_DDC
                    else config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_ITGPT,
                        d_model=16,
                        n_heads=2,
                        n_pre_cross_layers=1,
                        n_cross_layers=1,
                        n_post_cross_layers=1,
                        mert_dim=16,
                    )
                )
                exp_seq = config.SelectionExperimentConfig(
                    dataset=ds_seq,
                    model=mc_seq,
                    run=config.SelectionRunConfig(mixed_precision=False, seed=19),
                )
                torch.manual_seed(19)
                m_seq = models.build_selection_model(exp_seq)
                e_seq = runtime.ModelEMA(m_seq, momentum=0.5)
                with torch.no_grad():
                    for p in m_seq.parameters():
                        p.add_(0.04)
                e_seq.update(m_seq)
                with torch.no_grad():
                    for p in m_seq.parameters():
                        p.sub_(0.02)
                s_raw = evaluation.evaluate_selection_charts(
                    m_seq,
                    val_charts,
                    exp_seq,
                    device=cpu_dev,
                    seed=19,
                    precision="fp32",
                )
                with e_seq.average_parameters(m_seq):
                    s_ema = evaluation.evaluate_selection_charts(
                        m_seq,
                        val_charts,
                        exp_seq,
                        device=cpu_dev,
                        seed=19,
                        precision="fp32",
                    )
                c_raw, c_ema = evaluation.evaluate_selection_charts_with_ema(
                    m_seq,
                    val_charts,
                    exp_seq,
                    ema=e_seq,
                    device=cpu_dev,
                    seed=19,
                    precision="fp32",
                )
                self.assertAlmostEqual(
                    float(c_raw["micro"]["loss"]),
                    float(s_raw["micro"]["loss"]),
                    delta=1e-6,
                )
                self.assertAlmostEqual(
                    float(c_ema["micro"]["loss"]),
                    float(s_ema["micro"]["loss"]),
                    delta=1e-6,
                )

            # Verify train_selection end-to-end dual-EMA validation works cleanly.
            with contextlib.redirect_stdout(io.StringIO()):
                summary = trainers.train_selection(
                    exp_ddcl, device="cpu", precision="fp32"
                )
            self.assertTrue(np.isfinite(summary["best_val_loss"]))
            self.assertTrue(np.isfinite(summary["best_ema_val_loss"]))
            self.assertTrue((root / "out_ddcl" / "best.pt").exists())
            self.assertTrue((root / "out_ddcl" / "best_ema.pt").exists())


if __name__ == "__main__":
    unittest.main()
