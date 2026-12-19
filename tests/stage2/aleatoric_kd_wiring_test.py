from __future__ import annotations

import math
import pathlib
import tempfile
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from stepcovnet.e2e_eval import ood_firewall
from stepcovnet.stage2 import (
    aleatoric_kd,
    config,
    constants,
    datasets,
    trainers,
    trainers_loss_tail,
    trainers_setup,
    trainers_step,
)


def _make_toy_chart(
    n_steps: int = 8,
    *,
    song_key: str = "final_data/toy_song",
    difficulty: str = "Hard",
    bpm: float = 120.0,
) -> datasets.SelectionChart:
    rng = np.random.default_rng(17)
    beats = np.arange(n_steps, dtype=np.float64) * 0.5
    times = beats * (60.0 / bpm)
    codes = rng.integers(0, constants.N_ARROW_CLASSES, size=(n_steps,), dtype=np.int64)
    return datasets.SelectionChart(
        song_key=song_key,
        difficulty=difficulty,
        meter=8,
        bpm=bpm,
        density=2.0,
        times_sec=times,
        beats=beats,
        arrow_codes=codes,
        delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((n_steps,), dtype=np.float32),
        hold_states=np.zeros((n_steps, constants.N_PANELS), dtype=np.float32),
        audio_path="",
        panel_recency=np.ones((n_steps, constants.N_PANELS), dtype=np.float32),
    )


def _make_synthetic_phase3_bundle(
    charts: list[datasets.SelectionChart],
    *,
    top_k: int = 16,
    n_teachers: int = 8,
    jsd_val: float = 0.2,
    ent_val: float = 1.2,
    source_manifests: tuple[str, ...] = ("data/final_data/training_index_clean.json",),
) -> aleatoric_kd.Phase3DistillBundle:
    rng = np.random.default_rng(23)
    entries: dict[tuple[str, str], aleatoric_kd.Phase3ChartDistillEntry] = {}
    for ch in charts:
        logits = rng.normal(size=(ch.n_steps, constants.N_ARROW_CLASSES)).astype(
            np.float32
        )
        probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
        probs /= probs.sum(axis=-1, keepdims=True)
        idx_u8, pr_f16 = aleatoric_kd.pack_sparse_teacher_probs(probs, top_k=top_k)
        entries[(ch.song_key, ch.difficulty.strip().lower())] = (
            aleatoric_kd.Phase3ChartDistillEntry(
                n_steps=ch.n_steps,
                top_k_indices=idx_u8,
                top_k_probs=pr_f16,
                jsd=np.full((ch.n_steps,), jsd_val, dtype=np.float16),
                entropy=np.full((ch.n_steps,), ent_val, dtype=np.float16),
            )
        )
    return aleatoric_kd.Phase3DistillBundle(
        charts=entries,
        top_k=top_k,
        n_classes=constants.N_ARROW_CLASSES,
        n_teachers=n_teachers,
        jsd_p95=math.log(n_teachers),
        entropy_p95=math.log(constants.N_ARROW_CLASSES),
        source_manifests=source_manifests,
    )


class _ToySeqModel(nn.Module):
    def __init__(self, aux_dim: int, n_classes: int = constants.N_ARROW_CLASSES):
        super().__init__()
        self.tok = nn.Embedding(constants.VOCAB_SIZE, 16)
        self.aux_proj = nn.Linear(aux_dim, 16)
        self.drop = nn.Dropout(0.0)
        self.head = nn.Linear(16, n_classes)

    def forward(
        self, prev_tokens: torch.Tensor, aux: torch.Tensor, **_kwargs: Any
    ) -> dict[str, torch.Tensor]:
        h = self.drop(self.tok(prev_tokens) + self.aux_proj(aux))
        return {"logits": self.head(h)}


def test_run_config_aleatoric_kd_defaults_and_validation() -> None:
    cfg = config.SelectionRunConfig()
    assert cfg.use_aleatoric_kd is False
    assert cfg.aleatoric_kd_w_min == 0.35
    assert cfg.aleatoric_kd_w_base == 0.65
    assert cfg.aleatoric_kd_w_max == 0.80
    assert cfg.aleatoric_kd_gt_anchor_min == 0.50

    with pytest.raises(ValueError, match="mutually exclusive"):
        config.SelectionRunConfig(use_aleatoric_kd=True, kd_kl_weight=0.5)
    with pytest.raises(ValueError, match="aleatoric_kd_w_min"):
        config.SelectionRunConfig(
            aleatoric_kd_w_min=0.9, aleatoric_kd_w_base=0.65, aleatoric_kd_w_max=0.8
        )
    with pytest.raises(ValueError, match="aleatoric_kd_t_min"):
        config.SelectionRunConfig(aleatoric_kd_t_min=2.5, aleatoric_kd_t_max=1.5)
    with pytest.raises(ValueError, match="aleatoric_kd_w_tot_drop"):
        config.SelectionRunConfig(aleatoric_kd_w_tot_drop=1.0)
    with pytest.raises(ValueError, match="aleatoric_kd_gt_anchor_min"):
        config.SelectionRunConfig(aleatoric_kd_gt_anchor_min=1.0)


def test_bit_exact_off_mode_parity() -> None:
    torch.manual_seed(5)
    logits = torch.randn(2, 6, constants.N_ARROW_CLASSES)
    targets = torch.randint(0, constants.N_ARROW_CLASSES, (2, 6))
    targets[1, -2:] = -100

    base_loss, base_ce = trainers_loss_tail.compute_loss_tail(
        logits,
        targets,
        future_logits=None,
        future_targets_t=None,
        horizon_weights=None,
        vq_loss=None,
        label_smoothing=0.0,
        polyloss_eps=0.5,
        logit_bias_t=None,
        panel_aux_w=0.15,
        note_kind_aux_w=0.2,
        note_kind_class_weights=(1.0, 1.6, 1.6, 1.0, 1.0),
        kd_w=0.0,
        teacher_probs_t=None,
        kd_temperature=1.5,
    )
    off_loss, off_ce = trainers_loss_tail.compute_loss_tail(
        logits,
        targets,
        future_logits=None,
        future_targets_t=None,
        horizon_weights=None,
        vq_loss=None,
        label_smoothing=0.0,
        polyloss_eps=0.5,
        logit_bias_t=None,
        panel_aux_w=0.15,
        note_kind_aux_w=0.2,
        note_kind_class_weights=(1.0, 1.6, 1.6, 1.0, 1.0),
        kd_w=0.0,
        teacher_probs_t=None,
        kd_temperature=1.5,
        aleatoric_batch=None,
        aleatoric_opts=None,
    )
    assert torch.equal(base_loss, off_loss)
    assert torch.equal(base_ce, off_ce)

    logits_cat = torch.randn(4, 6, constants.N_ARROW_CLASSES)
    targets_cat = torch.cat([targets, targets], dim=0)
    f_base, f_ce_base = trainers_loss_tail.compute_fused_rdrop_loss_tail(
        logits_cat,
        targets_cat,
        targets,
        None,
        0.5,
        future_logits=None,
        future_targets_t=None,
        horizon_weights=None,
        vq_loss=None,
        label_smoothing=0.0,
        polyloss_eps=0.5,
        logit_bias_t=None,
        panel_aux_w=0.15,
        note_kind_aux_w=0.2,
        note_kind_class_weights=None,
        kd_w=0.0,
        teacher_probs_t=None,
        kd_temperature=1.5,
    )
    f_off, f_ce_off = trainers_loss_tail.compute_fused_rdrop_loss_tail(
        logits_cat,
        targets_cat,
        targets,
        None,
        0.5,
        future_logits=None,
        future_targets_t=None,
        horizon_weights=None,
        vq_loss=None,
        label_smoothing=0.0,
        polyloss_eps=0.5,
        logit_bias_t=None,
        panel_aux_w=0.15,
        note_kind_aux_w=0.2,
        note_kind_class_weights=None,
        kd_w=0.0,
        teacher_probs_t=None,
        kd_temperature=1.5,
        aleatoric_batch=None,
        aleatoric_opts=None,
    )
    assert torch.equal(f_base, f_off)
    assert torch.equal(f_ce_base, f_ce_off)

    ch = _make_toy_chart(8)
    ds_cfg = config.SelectionDatasetConfig(
        training_index_path="unused.json",
        audio_feature_type=constants.AUDIO_TYPE_NONE,
        context_len=6,
        batch_size=2,
        mirror_augment=False,
    )
    batch_off = datasets.sample_sequence_batch(
        [ch], ds_cfg, np.random.default_rng(1), include_step_audio=False
    )
    assert "teacher_top_k_indices" not in batch_off
    assert "teacher_jsd" not in batch_off


def test_load_validated_phase3_bundle_and_firewall() -> None:
    ch = _make_toy_chart(6)
    off_cfg = config.SelectionRunConfig(use_aleatoric_kd=False)
    assert trainers_setup.load_validated_phase3_bundle([ch], off_cfg) is None

    with pytest.raises(ValueError, match="sequence models only"):
        trainers_setup.load_validated_phase3_bundle(
            [ch],
            config.SelectionRunConfig(
                use_aleatoric_kd=True, kd_teacher_logits_path="x.npz"
            ),
            is_ddcl=True,
        )
    with pytest.raises(ValueError, match="must be non-empty"):
        trainers_setup.load_validated_phase3_bundle(
            [ch], config.SelectionRunConfig(use_aleatoric_kd=True)
        )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = pathlib.Path(tmp)
        bundle_p = tmp_p / "id_p3.npz"
        syn = _make_synthetic_phase3_bundle([ch])
        entry = syn.get(ch.song_key, ch.difficulty)
        assert entry is not None
        aleatoric_kd.write_phase3_distill_bundle(
            bundle_p,
            [
                (
                    ch.song_key,
                    ch.difficulty,
                    entry.top_k_indices,
                    entry.top_k_probs,
                    entry.jsd,
                    entry.entropy,
                )
            ],
            top_k=16,
            n_teachers=8,
            jsd_p95=0.5,
            entropy_p95=2.0,
            source_manifests=("data/final_data/training_index_clean.json",),
        )
        ok_cfg = config.SelectionRunConfig(
            use_aleatoric_kd=True, kd_teacher_logits_path=str(bundle_p)
        )
        loaded = trainers_setup.load_validated_phase3_bundle([ch], ok_cfg)
        assert loaded is not None and loaded.n_teachers == 8 and loaded.top_k == 16

        bad_len_ch = _make_toy_chart(5)
        with pytest.raises(ValueError, match="step count mismatch"):
            trainers_setup.load_validated_phase3_bundle([bad_len_ch], ok_cfg)

        ood_cfg = config.SelectionRunConfig(
            use_aleatoric_kd=True, kd_teacher_logits_path="data/cute/p3.npz"
        )
        with pytest.raises(ood_firewall.BlindOODFirewallError):
            trainers_setup.load_validated_phase3_bundle([ch], ood_cfg)

        bad_src_p = tmp_p / "bad_src_p3.npz"
        aleatoric_kd.write_phase3_distill_bundle(
            bad_src_p,
            [
                (
                    ch.song_key,
                    ch.difficulty,
                    entry.top_k_indices,
                    entry.top_k_probs,
                    entry.jsd,
                    entry.entropy,
                )
            ],
            source_manifests=("data/ood_multigenre/training_index_clean.json",),
        )
        with pytest.raises(ood_firewall.BlindOODFirewallError):
            trainers_setup.load_validated_phase3_bundle(
                [ch],
                config.SelectionRunConfig(
                    use_aleatoric_kd=True, kd_teacher_logits_path=str(bad_src_p)
                ),
            )

        # Stripped source_manifests still caught via chart bundle prefix.
        bad_key_p = tmp_p / "bad_key_p3.npz"
        aleatoric_kd.write_phase3_distill_bundle(
            bad_key_p,
            [
                (
                    "cute/hidden_song",
                    ch.difficulty,
                    entry.top_k_indices,
                    entry.top_k_probs,
                    entry.jsd,
                    entry.entropy,
                )
            ],
            source_manifests=(),
        )
        with pytest.raises(ood_firewall.BlindOODFirewallError):
            trainers_setup.load_validated_phase3_bundle(
                [ch],
                config.SelectionRunConfig(
                    use_aleatoric_kd=True, kd_teacher_logits_path=str(bad_key_p)
                ),
            )

        # Malformed per-entry shape must raise ValueError.
        bad_shape_p = tmp_p / "bad_shape_p3.npz"
        aleatoric_kd.write_phase3_distill_bundle(
            bad_shape_p,
            [
                (
                    ch.song_key,
                    ch.difficulty,
                    entry.top_k_indices,
                    entry.top_k_probs,
                    entry.jsd[:-1],
                    entry.entropy,
                )
            ],
            top_k=16,
            source_manifests=("data/final_data/training_index_clean.json",),
        )
        with pytest.raises(ValueError, match="shape mismatch"):
            trainers_setup.load_validated_phase3_bundle(
                [ch],
                config.SelectionRunConfig(
                    use_aleatoric_kd=True, kd_teacher_logits_path=str(bad_shape_p)
                ),
            )


def test_sequence_batch_phase3_slicing_mirror_and_no_octave_aug() -> None:
    ch = _make_toy_chart(6)
    bundle = _make_synthetic_phase3_bundle([ch], top_k=16)
    entry = bundle.get(ch.song_key, ch.difficulty)
    assert entry is not None

    ds_cfg = config.SelectionDatasetConfig(
        training_index_path="unused.json",
        audio_feature_type=constants.AUDIO_TYPE_NONE,
        context_len=8,
        batch_size=4,
        mirror_augment=True,
        mirror_modes=(0, 1, 2, 3),
        tempo_octave_aug_prob=1.0,
    )
    batch_m0 = datasets.sample_sequence_batch(
        [ch],
        config.SelectionDatasetConfig(
            training_index_path="unused.json",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            context_len=8,
            batch_size=1,
            mirror_augment=False,
            tempo_octave_aug_prob=1.0,
        ),
        np.random.default_rng(0),
        include_step_audio=False,
        phase3_bundle=bundle,
    )
    assert batch_m0["teacher_top_k_indices"].dtype == np.uint8
    assert batch_m0["teacher_top_k_probs"].dtype == np.float16
    assert batch_m0["teacher_jsd"].dtype == np.float16
    assert batch_m0["teacher_entropy"].dtype == np.float16
    assert np.array_equal(batch_m0["teacher_top_k_indices"][0, :6], entry.top_k_indices)
    assert np.all(batch_m0["teacher_top_k_indices"][0, 6:] == 0)
    assert np.all(batch_m0["teacher_jsd"][0, 6:] == 0.0)

    # Verify Klein-4 mirroring across all non-identity modes.
    for mode in (1, 2, 3):
        m_cfg = config.SelectionDatasetConfig(
            training_index_path="unused.json",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            context_len=8,
            batch_size=1,
            mirror_augment=True,
            mirror_modes=(mode,),
            tempo_octave_aug_prob=1.0,
        )
        bm = datasets.sample_sequence_batch(
            [ch],
            m_cfg,
            np.random.default_rng(0),
            include_step_audio=False,
            phase3_bundle=bundle,
        )
        expected_idx = aleatoric_kd.apply_k4_mirror_sparse_indices_np(
            entry.top_k_indices, mode
        )
        assert np.array_equal(bm["teacher_top_k_indices"][0, :6], expected_idx)
        assert np.array_equal(bm["teacher_jsd"][0, :6], entry.jsd)
        # tempo_octave_aug must be disabled when phase3_bundle is active.
        assert np.allclose(bm["aux"][0, :6, 0], ch.delta_beat_prev)

    # Confirm non-zero octave aug actually modifies aux when phase3_bundle is None.
    batch_no_p3 = datasets.sample_sequence_batch(
        [ch],
        config.SelectionDatasetConfig(
            training_index_path="unused.json",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            context_len=8,
            batch_size=1,
            mirror_augment=False,
            tempo_octave_aug_prob=1.0,
        ),
        np.random.default_rng(0),
        include_step_audio=False,
        phase3_bundle=None,
    )
    assert not np.allclose(batch_no_p3["aux"][0, :6, 0], ch.delta_beat_prev)
    assert ds_cfg.tempo_octave_aug_prob == 1.0


@pytest.mark.parametrize("fuse_rdrop", [False, True])
def test_active_aleatoric_kd_step_gradients_and_no_double_count(
    fuse_rdrop: bool,
) -> None:
    torch.manual_seed(13)
    ch = _make_toy_chart(8)
    bundle = _make_synthetic_phase3_bundle([ch], top_k=16, jsd_val=0.15, ent_val=2.0)
    ds_cfg = config.SelectionDatasetConfig(
        training_index_path="unused.json",
        audio_feature_type=constants.AUDIO_TYPE_NONE,
        context_len=6,
        batch_size=2,
        mirror_augment=False,
    )
    raw = datasets.sample_sequence_batch(
        [ch],
        ds_cfg,
        np.random.default_rng(4),
        include_step_audio=False,
        phase3_bundle=bundle,
    )
    prev_t = torch.from_numpy(raw["prev_tokens"])
    aux_t = torch.from_numpy(raw["aux"])
    targets_t = torch.from_numpy(raw["targets"])
    targets_t[1, -2:] = -100
    a_batch = {
        "idx": torch.from_numpy(raw["teacher_top_k_indices"]),
        "prob": torch.from_numpy(raw["teacher_top_k_probs"]),
        "jsd": torch.from_numpy(raw["teacher_jsd"]),
        "ent": torch.from_numpy(raw["teacher_entropy"]),
    }
    run_cfg = config.SelectionRunConfig(
        use_aleatoric_kd=True,
        kd_kl_weight=0.0,
        polyloss_eps=0.5,
        rdrop_kl_weight=0.5 if fuse_rdrop else 0.0,
        k4_rdrop=fuse_rdrop,
        fuse_rdrop_batch=fuse_rdrop,
        panel_aux_loss_weight=0.0,
        note_kind_aux_loss_weight=0.0,
    )
    mc_cfg = config.SelectionModelConfig(model_type=constants.MODEL_TYPE_K4_DELTANET)
    a_opts = {
        "config": trainers_setup.build_aleatoric_kd_config(run_cfg),
        "n_teachers": bundle.n_teachers,
        "jsd_scale": bundle.jsd_p95,
        "entropy_scale": bundle.entropy_p95,
    }
    model = _ToySeqModel(ds_cfg.aux_dim)
    k4_mirror = (
        trainers_step.K4BatchMirror(ds_cfg, torch.device("cpu")) if fuse_rdrop else None
    )

    total_loss, step0_loss = trainers_step.compute_batch_losses(
        model,
        is_ddcl=False,
        is_itgpt=False,
        prev_t=prev_t,
        aux_t=aux_t,
        step_aux_t=aux_t,
        targets_t=targets_t,
        ddcl_kwargs={},
        valid_t=None,
        aud_t=None,
        teacher_probs_t=None,
        motif_cand_kwargs={},
        future_targets_t=None,
        logit_bias_t=None,
        mc_cfg=mc_cfg,
        run_cfg=run_cfg,
        global_step=0,
        total_opt_steps=10,
        loss_tail_fn=trainers_loss_tail.compute_loss_tail,
        rdrop_tail_fn=trainers_loss_tail.compute_rdrop_tail,
        rdrop_w=float(run_cfg.rdrop_kl_weight),
        k4_mirror=k4_mirror,
        rdrop_rng=np.random.default_rng(9),
        fused_rdrop_tail_fn=trainers_loss_tail.compute_fused_rdrop_loss_tail,
        aleatoric_batch=a_batch,
        aleatoric_opts=a_opts,
    )
    assert torch.isfinite(total_loss) and torch.isfinite(step0_loss)
    if not fuse_rdrop:
        # Must match aleatoric_kd_loss exactly (zero double-counted CE).
        logits = model(prev_t, aux_t)["logits"]
        dense_p = aleatoric_kd.unpack_sparse_teacher_probs_torch(
            a_batch["idx"], a_batch["prob"], n_classes=constants.N_ARROW_CLASSES
        )
        direct = aleatoric_kd.aleatoric_kd_loss(
            logits,
            dense_p,
            targets_t,
            jsd=a_batch["jsd"],
            teacher_entropy=a_batch["ent"],
            n_teachers=bundle.n_teachers,
            jsd_scale=bundle.jsd_p95,
            entropy_scale=bundle.entropy_p95,
            config=a_opts["config"],
        )
        assert torch.isclose(total_loss, direct["loss"], atol=1e-6)
        assert torch.isclose(step0_loss, direct["gt_loss"], atol=1e-6)

        # Varying JSD must change total_loss.
        hi_jsd_batch = {**a_batch, "jsd": torch.full_like(a_batch["jsd"], 2.0)}
        hi_loss, _ = trainers_loss_tail.compute_loss_tail(
            logits.detach(),
            targets_t,
            future_logits=None,
            future_targets_t=None,
            horizon_weights=None,
            vq_loss=None,
            label_smoothing=0.0,
            polyloss_eps=0.5,
            logit_bias_t=None,
            panel_aux_w=0.0,
            note_kind_aux_w=0.0,
            note_kind_class_weights=None,
            kd_w=0.0,
            teacher_probs_t=None,
            kd_temperature=1.5,
            aleatoric_batch=hi_jsd_batch,
            aleatoric_opts=a_opts,
        )
        assert not torch.isclose(total_loss.detach(), hi_loss)

    total_loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert any(float(g.abs().sum()) > 0.0 for g in grads if g is not None)


def test_aleatoric_loss_tail_aot_eager_fullgraph_compile() -> None:
    torch.manual_seed(3)
    bsz, seq, n_cls, top_k = 2, 6, constants.N_ARROW_CLASSES, 16
    logits = torch.randn(bsz, seq, n_cls, requires_grad=True)
    targets = torch.randint(0, n_cls, (bsz, seq))
    targets[1, -1] = -100
    idx = torch.randint(0, n_cls, (bsz, seq, top_k), dtype=torch.uint8)
    prob = torch.full((bsz, seq, top_k), 1.0 / float(top_k), dtype=torch.float16)
    jsd = torch.full((bsz, seq), 0.2, dtype=torch.float16)
    ent = torch.full((bsz, seq), 1.5, dtype=torch.float16)
    cfg = aleatoric_kd.AleatoricKdConfig()

    def _fn(
        l_t: torch.Tensor,
        t_t: torch.Tensor,
        i_t: torch.Tensor,
        p_t: torch.Tensor,
        j_t: torch.Tensor,
        e_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return trainers_loss_tail._compute_aleatoric_loss_tail(
            l_t,
            t_t,
            {"idx": i_t, "prob": p_t, "jsd": j_t, "ent": e_t},
            {
                "config": cfg,
                "n_teachers": 8,
                "jsd_scale": math.log(8.0),
                "entropy_scale": math.log(float(n_cls)),
            },
            logit_bias_t=None,
            future_logits=None,
            future_targets_t=None,
            horizon_weights=None,
            vq_loss=None,
            label_smoothing=0.0,
            polyloss_eps=0.5,
        )

    compiled = torch.compile(_fn, backend="aot_eager", fullgraph=True)
    try:
        ref_loss, ref_ce = _fn(logits, targets, idx, prob, jsd, ent)
        c_loss, c_ce = compiled(logits, targets, idx, prob, jsd, ent)
        assert torch.allclose(ref_loss, c_loss, atol=1e-5)
        assert torch.allclose(ref_ce, c_ce, atol=1e-5)
        c_loss.backward()
        assert logits.grad is not None and torch.isfinite(logits.grad).all()
        assert torch.allclose(logits.grad[1, -1], torch.zeros_like(logits.grad[1, -1]))
    finally:
        torch.compiler.reset()


def test_partial_and_unmatched_phase3_rows_fall_back_to_pure_gt() -> None:
    torch.manual_seed(29)
    bsz, seq, n_cls, top_k = 2, 5, constants.N_ARROW_CLASSES, 16
    logits = torch.randn(bsz, seq, n_cls, requires_grad=True)
    targets = torch.randint(0, n_cls, (bsz, seq))
    targets[1, -1] = -100
    idx = torch.randint(0, n_cls, (bsz, seq, top_k), dtype=torch.uint8)
    prob = torch.zeros((bsz, seq, top_k), dtype=torch.float16)
    # Row 0 matched (valid teacher probs), row 1 unmatched (all-zero sparse rows).
    prob[0] = 1.0 / float(top_k)
    jsd = torch.full((bsz, seq), 0.2, dtype=torch.float16)
    ent = torch.full((bsz, seq), 1.5, dtype=torch.float16)
    cfg = aleatoric_kd.AleatoricKdConfig(polyloss_eps=0.5, label_smoothing=0.0)
    opts = {
        "config": cfg,
        "n_teachers": 8,
        "jsd_scale": math.log(8.0),
        "entropy_scale": math.log(float(n_cls)),
    }

    mixed_loss, mixed_ce = trainers_loss_tail.compute_loss_tail(
        logits,
        targets,
        future_logits=None,
        future_targets_t=None,
        horizon_weights=None,
        vq_loss=None,
        label_smoothing=0.0,
        polyloss_eps=0.5,
        logit_bias_t=None,
        panel_aux_w=0.0,
        note_kind_aux_w=0.0,
        note_kind_class_weights=None,
        kd_w=0.0,
        teacher_probs_t=None,
        kd_temperature=1.5,
        aleatoric_batch={"idx": idx, "prob": prob, "jsd": jsd, "ent": ent},
        aleatoric_opts=opts,
    )
    # Manual reference: row 0 via aleatoric_kd_loss (5 valid), row 1 via pure PolyLoss (4 valid).
    d0 = aleatoric_kd.unpack_sparse_teacher_probs_torch(
        idx[0:1], prob[0:1], n_classes=n_cls
    )
    kd_row0 = aleatoric_kd.aleatoric_kd_loss(
        logits[0:1],
        d0,
        targets[0:1],
        jsd=jsd[0:1],
        teacher_entropy=ent[0:1],
        n_teachers=8,
        jsd_scale=opts["jsd_scale"],
        entropy_scale=opts["entropy_scale"],
        config=cfg,
    )
    lp1 = torch.log_softmax(logits[1:2].float(), dim=-1)
    safe_t1 = torch.where(
        targets[1:2] >= 0, targets[1:2], torch.zeros_like(targets[1:2])
    )
    lp_t1 = lp1.gather(-1, safe_t1.unsqueeze(-1)).squeeze(-1)
    gt_row1_step = -lp_t1 + 0.5 * (1.0 - lp_t1.exp())
    gt_row1_sum = (gt_row1_step * (targets[1:2] >= 0).float()).sum()
    expected_loss = (kd_row0["loss"] * 5.0 + gt_row1_sum) / 9.0
    expected_ce = (kd_row0["gt_loss"] * 5.0 + gt_row1_sum) / 9.0
    assert torch.isclose(mixed_loss, expected_loss, atol=1e-5)
    assert torch.isclose(mixed_ce, expected_ce, atol=1e-5)

    # All-unmatched batch must equal pure PolyLoss/CE with zero bogus uniform KL.
    zero_prob = torch.zeros_like(prob)
    unm_loss, unm_ce = trainers_loss_tail.compute_loss_tail(
        logits.detach(),
        targets,
        future_logits=None,
        future_targets_t=None,
        horizon_weights=None,
        vq_loss=None,
        label_smoothing=0.0,
        polyloss_eps=0.5,
        logit_bias_t=None,
        panel_aux_w=0.0,
        note_kind_aux_w=0.0,
        note_kind_class_weights=None,
        kd_w=0.0,
        teacher_probs_t=None,
        kd_temperature=1.5,
        aleatoric_batch={"idx": idx, "prob": zero_prob, "jsd": jsd, "ent": ent},
        aleatoric_opts=opts,
    )
    lp_all = torch.log_softmax(logits.detach().float(), dim=-1)
    safe_all = torch.where(targets >= 0, targets, torch.zeros_like(targets))
    lp_tgt_all = lp_all.gather(-1, safe_all.unsqueeze(-1)).squeeze(-1)
    valid_all = (targets >= 0).float()
    pure_gt = (
        (-lp_tgt_all + 0.5 * (1.0 - lp_tgt_all.exp())) * valid_all
    ).sum() / valid_all.sum()
    assert torch.isclose(unm_loss, pure_gt, atol=1e-6)
    assert torch.isclose(unm_ce, pure_gt, atol=1e-6)
    mixed_loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert torch.allclose(logits.grad[1, -1], torch.zeros_like(logits.grad[1, -1]))


def test_fused_vs_nonfused_k4_rdrop_aleatoric_parity() -> None:
    torch.manual_seed(41)
    ch = _make_toy_chart(8)
    bundle = _make_synthetic_phase3_bundle([ch], top_k=16, jsd_val=0.15, ent_val=2.0)
    ds_cfg = config.SelectionDatasetConfig(
        training_index_path="unused.json",
        audio_feature_type=constants.AUDIO_TYPE_NONE,
        context_len=6,
        batch_size=2,
        mirror_augment=False,
    )
    raw = datasets.sample_sequence_batch(
        [ch],
        ds_cfg,
        np.random.default_rng(6),
        include_step_audio=False,
        phase3_bundle=bundle,
    )
    prev_t = torch.from_numpy(raw["prev_tokens"])
    aux_t = torch.from_numpy(raw["aux"])
    targets_t = torch.from_numpy(raw["targets"])
    a_batch = {
        "idx": torch.from_numpy(raw["teacher_top_k_indices"]),
        "prob": torch.from_numpy(raw["teacher_top_k_probs"]),
        "jsd": torch.from_numpy(raw["teacher_jsd"]),
        "ent": torch.from_numpy(raw["teacher_entropy"]),
    }
    mc_cfg = config.SelectionModelConfig(model_type=constants.MODEL_TYPE_K4_DELTANET)
    model = _ToySeqModel(ds_cfg.aux_dim)
    k4_mirror = trainers_step.K4BatchMirror(ds_cfg, torch.device("cpu"))
    results: list[tuple[torch.Tensor, torch.Tensor]] = []
    for fuse in (False, True):
        r_cfg = config.SelectionRunConfig(
            use_aleatoric_kd=True,
            kd_kl_weight=0.0,
            polyloss_eps=0.5,
            rdrop_kl_weight=0.5,
            k4_rdrop=True,
            fuse_rdrop_batch=fuse,
            panel_aux_loss_weight=0.0,
            note_kind_aux_loss_weight=0.0,
        )
        a_opts = {
            "config": trainers_setup.build_aleatoric_kd_config(r_cfg),
            "n_teachers": bundle.n_teachers,
            "jsd_scale": bundle.jsd_p95,
            "entropy_scale": bundle.entropy_p95,
        }
        results.append(
            trainers_step.compute_batch_losses(
                model,
                is_ddcl=False,
                is_itgpt=False,
                prev_t=prev_t,
                aux_t=aux_t,
                step_aux_t=aux_t,
                targets_t=targets_t,
                ddcl_kwargs={},
                valid_t=None,
                aud_t=None,
                teacher_probs_t=None,
                motif_cand_kwargs={},
                future_targets_t=None,
                logit_bias_t=None,
                mc_cfg=mc_cfg,
                run_cfg=r_cfg,
                global_step=0,
                total_opt_steps=10,
                loss_tail_fn=trainers_loss_tail.compute_loss_tail,
                rdrop_tail_fn=trainers_loss_tail.compute_rdrop_tail,
                rdrop_w=0.5,
                k4_mirror=k4_mirror,
                rdrop_rng=np.random.default_rng(99),
                fused_rdrop_tail_fn=trainers_loss_tail.compute_fused_rdrop_loss_tail,
                aleatoric_batch=a_batch,
                aleatoric_opts=a_opts,
            )
        )
    assert torch.allclose(results[0][0], results[1][0], atol=1e-5)
    assert torch.allclose(results[0][1], results[1][1], atol=1e-5)


def test_train_selection_aleatoric_kd_export_surface() -> None:
    assert hasattr(trainers, "load_validated_phase3_bundle")
    assert hasattr(trainers, "build_aleatoric_kd_config")
    assert "load_validated_phase3_bundle" in trainers.__all__
    assert "build_aleatoric_kd_config" in trainers.__all__
