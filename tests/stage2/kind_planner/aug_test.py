from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch

from stepcovnet.stage2.kind_planner import aug as kpa
from stepcovnet.stage2.kind_planner import features as kpf
from stepcovnet.stage2.kind_planner import train_cli as cli


def _make_rhythm(n: int, dt_prev_s: float = 0.5, dt_next_s: float = 0.5) -> np.ndarray:
    r = np.zeros((n, kpf.RHYTHM_FEATURE_DIM), dtype=np.float32)
    r[:, kpa.COL_DT_PREV_B] = 1.0 / kpa.DT_BEAT_CLIP
    r[:, kpa.COL_DT_NEXT_B] = 1.0 / kpa.DT_BEAT_CLIP
    r[:, kpa.COL_LOG_DT_PREV_B] = np.log1p(1.0 * kpa.DT_BEAT_LOG_SCALE) / kpa.DT_LOG_DIV
    r[:, kpa.COL_LOG_DT_NEXT_B] = np.log1p(1.0 * kpa.DT_BEAT_LOG_SCALE) / kpa.DT_LOG_DIV
    r[:, kpa.COL_LOG_DT_PREV_S] = (
        np.log1p(dt_prev_s * kpa.DT_SEC_LOG_SCALE) / kpa.DT_LOG_DIV
    )
    r[:, kpa.COL_LOG_DT_NEXT_S] = (
        np.log1p(dt_next_s * kpa.DT_SEC_LOG_SCALE) / kpa.DT_LOG_DIV
    )
    r[:, kpa.COL_COS_BAR_PHASE] = 0.0
    return r


def _make_pool(n: int = 6, with_stems: bool = True):
    rhythm = _make_rhythm(n)
    muq = np.ones((n, kpf.MUQ_POOLED_DIM), dtype=np.float16)
    stems = (
        np.full((n, kpf.STEMS_POOLED_DIM), 2.0, dtype=np.float16)
        if with_stems
        else None
    )
    kind = np.array([0, 1, 2, 0, 0, 0][:n], dtype=np.int64)
    hact = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0][:n], dtype=np.float32)
    is_jmp = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0][:n], dtype=np.float32)
    meta = SimpleNamespace(offset=0, length=n, suite="allpad")
    return SimpleNamespace(
        charts=[meta],
        rhythm=rhythm,
        muq_unique=muq,
        muq_row_idx=np.arange(n, dtype=np.int64),
        stems=stems,
        kind=kind,
        hold_active=hact,
        is_jump=is_jmp,
    )


def test_validate_s2a_aug_params() -> None:
    kpa.validate_s2a_aug_params(
        s1_grid_drop_prob=0.0,
        s1_grid_insert_prob=0.0,
        s1_dt_jitter_sec=0.0,
        stream_entry_jump_weight=0.0,
        downbeat_jump_weight=0.0,
    )
    for bad in (-0.1, 1.0, float("nan")):
        with pytest.raises(ValueError, match="s1_grid_drop_prob"):
            kpa.validate_s2a_aug_params(
                s1_grid_drop_prob=bad,
                s1_grid_insert_prob=0.0,
                s1_dt_jitter_sec=0.0,
                stream_entry_jump_weight=0.0,
                downbeat_jump_weight=0.0,
            )
    with pytest.raises(ValueError, match="s1_grid_insert_prob"):
        kpa.validate_s2a_aug_params(
            s1_grid_drop_prob=0.0,
            s1_grid_insert_prob=1.0,
            s1_dt_jitter_sec=0.0,
            stream_entry_jump_weight=0.0,
            downbeat_jump_weight=0.0,
        )
    with pytest.raises(ValueError, match="s1_dt_jitter_sec"):
        kpa.validate_s2a_aug_params(
            s1_grid_drop_prob=0.0,
            s1_grid_insert_prob=0.0,
            s1_dt_jitter_sec=-0.01,
            stream_entry_jump_weight=0.0,
            downbeat_jump_weight=0.0,
        )
    with pytest.raises(ValueError, match="stream_entry_jump_weight"):
        kpa.validate_s2a_aug_params(
            s1_grid_drop_prob=0.0,
            s1_grid_insert_prob=0.0,
            s1_dt_jitter_sec=0.0,
            stream_entry_jump_weight=-1.0,
            downbeat_jump_weight=0.0,
        )
    with pytest.raises(ValueError, match="downbeat_jump_weight"):
        kpa.validate_s2a_aug_params(
            s1_grid_drop_prob=0.0,
            s1_grid_insert_prob=0.0,
            s1_dt_jitter_sec=0.0,
            stream_entry_jump_weight=0.0,
            downbeat_jump_weight=float("inf"),
        )


def test_apply_s1_grid_augmentation_behaviors() -> None:
    pool = _make_pool(6, with_stems=True)
    rng = np.random.default_rng(7)
    # Default 0.0 -> exact identity
    out = kpa.apply_s1_grid_augmentation(
        pool.rhythm,
        pool.muq_unique,
        pool.kind,
        pool.hold_active,
        pool.is_jump,
        stems=pool.stems,
        max_len=16,
        rng=rng,
    )
    assert out[0] is pool.rhythm

    # Drop protects hold_start(1), hold_end(2), jump(is_jmp=1)
    r_d, m_d, k_d, h_d, j_d, s_d = kpa.apply_s1_grid_augmentation(
        pool.rhythm,
        pool.muq_unique,
        pool.kind,
        pool.hold_active,
        pool.is_jump,
        stems=pool.stems,
        max_len=16,
        rng=np.random.default_rng(1),
        drop_prob=0.999999,
    )
    assert k_d.tolist() == [1, 2, 0]  # only hold_start, hold_end, and jump survived
    assert h_d[0] == 1.0
    assert j_d[2] == 1.0
    assert s_d is not None and s_d.shape[0] == 3
    assert m_d.shape[0] == 3 and r_d.shape[0] == 3

    # All-eligible chart still keeps index 0; stems=None path
    all_taps_k = np.zeros((4,), dtype=np.int64)
    all_zero = np.zeros((4,), dtype=np.float32)
    r_keep, _, k_keep, _, _, s_none = kpa.apply_s1_grid_augmentation(
        _make_rhythm(4),
        pool.muq_unique[:4],
        all_taps_k,
        all_zero,
        all_zero,
        stems=None,
        max_len=16,
        rng=np.random.default_rng(2),
        drop_prob=0.999999,
    )
    assert k_keep.shape[0] >= 1 and r_keep.shape[0] == k_keep.shape[0]
    assert s_none is None

    # Tiny drop_prob triggers no-drop branch
    r_nd, _, _, _, _, _ = kpa.apply_s1_grid_augmentation(
        _make_rhythm(4),
        pool.muq_unique[:4],
        all_taps_k,
        all_zero,
        all_zero,
        stems=None,
        max_len=16,
        rng=np.random.default_rng(3),
        drop_prob=1e-9,
    )
    assert r_nd.shape[0] == 4

    # Insert respects max_len budget, skips active-hold gaps (cur_h[src] > 0), and normalizes phases
    r_phase = pool.rhythm[:4].copy()
    r_phase[:, kpa.COL_LOG_DT_PREV_B] = (
        np.log1p(12.0 * kpa.DT_BEAT_LOG_SCALE) / kpa.DT_LOG_DIV
    )
    r_phase[:, kpa.COL_LOG_DT_NEXT_B] = (
        np.log1p(12.0 * kpa.DT_BEAT_LOG_SCALE) / kpa.DT_LOG_DIV
    )
    r_phase[0, kpa.COL_SIN_BEAT_PHASE] = 0.0
    r_phase[0, kpa.COL_COS_BEAT_PHASE] = 1.0
    r_phase[1, kpa.COL_SIN_BEAT_PHASE] = 1.0
    r_phase[1, kpa.COL_COS_BEAT_PHASE] = 0.0
    r_phase[2, kpa.COL_SIN_BAR_PHASE] = 1.0
    r_phase[2, kpa.COL_COS_BAR_PHASE] = 0.0
    r_phase[3, kpa.COL_SIN_BAR_PHASE] = -1.0
    r_phase[3, kpa.COL_COS_BAR_PHASE] = 0.0
    r_i, _, k_i, h_i, j_i, s_i = kpa.apply_s1_grid_augmentation(
        r_phase,
        pool.muq_unique[:4],
        pool.kind[:4],
        pool.hold_active[:4],  # index 1 has hact=1.0 -> gap 1->2 skipped
        pool.is_jump[:4],
        stems=pool.stems[:4],
        max_len=8,
        rng=np.random.default_rng(4),
        insert_prob=0.999999,
    )
    assert r_i.shape[0] == 6
    assert s_i is not None and s_i.shape[0] == 6
    left_b = float(
        np.expm1(r_i[0, kpa.COL_LOG_DT_NEXT_B] * kpa.DT_LOG_DIV) / kpa.DT_BEAT_LOG_SCALE
    )
    right_b = float(
        np.expm1(r_i[1, kpa.COL_LOG_DT_NEXT_B] * kpa.DT_LOG_DIV) / kpa.DT_BEAT_LOG_SCALE
    )
    assert left_b + right_b == pytest.approx(12.0, rel=1e-4)
    assert int(k_i[1]) == 0 and h_i[1] == 0.0 and j_i[1] == 0.0
    assert np.hypot(
        r_i[1, kpa.COL_SIN_BEAT_PHASE], r_i[1, kpa.COL_COS_BEAT_PHASE]
    ) == pytest.approx(1.0)
    r_cap, _, _, _, _, _ = kpa.apply_s1_grid_augmentation(
        r_phase,
        pool.muq_unique[:4],
        pool.kind[:4],
        pool.hold_active[:4],
        pool.is_jump[:4],
        stems=pool.stems[:4],
        max_len=5,
        rng=np.random.default_rng(4),
        insert_prob=0.999999,
    )
    assert r_cap.shape[0] == 5

    # Insert with stems=None and no-insert branch
    r_ni, _, _, _, _, s_ni = kpa.apply_s1_grid_augmentation(
        pool.rhythm[:4],
        pool.muq_unique[:4],
        pool.kind[:4],
        pool.hold_active[:4],
        pool.is_jump[:4],
        stems=None,
        max_len=8,
        rng=np.random.default_rng(5),
        insert_prob=1e-9,
    )
    assert r_ni.shape[0] == 4 and s_ni is None

    # Insert with stems=None inserting one step
    r_i2, _, _, _, _, s_i2 = kpa.apply_s1_grid_augmentation(
        pool.rhythm[:4],
        pool.muq_unique[:4],
        pool.kind[:4],
        pool.hold_active[:4],
        pool.is_jump[:4],
        stems=None,
        max_len=8,
        rng=np.random.default_rng(6),
        insert_prob=0.999999,
    )
    assert r_i2.shape[0] > 4 and s_i2 is None

    # DT jitter modifies cols 0..5 cleanly AND keeps dt_next[i] == dt_prev[i+1] symmetric
    r_orig = _make_rhythm(5, dt_prev_s=0.4, dt_next_s=0.4)
    r_jit, _, _, _, _, _ = kpa.apply_s1_grid_augmentation(
        r_orig,
        pool.muq_unique[:5],
        pool.kind[:5],
        pool.hold_active[:5],
        pool.is_jump[:5],
        stems=None,
        max_len=8,
        rng=np.random.default_rng(8),
        dt_jitter_sec=0.05,
    )
    assert not np.allclose(
        r_jit[:, kpa.COL_LOG_DT_PREV_S], r_orig[:, kpa.COL_LOG_DT_PREV_S]
    )
    np.testing.assert_allclose(
        r_jit[:-1, kpa.COL_LOG_DT_NEXT_S], r_jit[1:, kpa.COL_LOG_DT_PREV_S], atol=1e-6
    )
    assert np.all(r_jit[:, kpa.COL_DT_PREV_B] >= 0.0)


def test_collate_charts_aug_and_default_parity() -> None:
    pool = cast(Any, _make_pool(6, with_stems=True))
    b_def = cli._collate_charts(
        pool, [0], use_stems48=True, training=True, rng=np.random.default_rng(0)
    )
    b_eval = cli._collate_charts(
        pool,
        [0],
        use_stems48=True,
        training=False,
        rng=np.random.default_rng(0),
        s1_grid_drop_prob=0.9,
    )
    torch.testing.assert_close(b_def["rhythm"], b_eval["rhythm"])
    torch.testing.assert_close(b_def["kind"], b_eval["kind"])

    b_aug = cli._collate_charts(
        pool,
        [0],
        use_stems48=True,
        training=True,
        rng=np.random.default_rng(0),
        s1_grid_drop_prob=0.999999,
    )
    assert int(b_aug["valid_mask"].sum().item()) == 3
    assert b_aug["stems"].shape[0] == 1


def test_jump_context_weights_and_batch_loss_both_paths() -> None:
    r_np = _make_rhythm(4, dt_prev_s=0.45, dt_next_s=0.12)
    # Token 0: downbeat jump; Token 1: stream-entry jump; Token 2: non-jump downbeat; Token 3: interior jump
    r_np[0, kpa.COL_COS_BAR_PHASE] = 1.0
    r_np[0, kpa.COL_LOG_DT_PREV_S] = (
        np.log1p(0.12 * kpa.DT_SEC_LOG_SCALE) / kpa.DT_LOG_DIV
    )
    r_np[2, kpa.COL_COS_BAR_PHASE] = 1.0
    r_np[3, kpa.COL_LOG_DT_PREV_S] = (
        np.log1p(0.12 * kpa.DT_SEC_LOG_SCALE) / kpa.DT_LOG_DIV
    )
    rhythm = torch.from_numpy(r_np)[None]
    is_jmp = torch.tensor([[1.0, 1.0, 0.0, 1.0]], dtype=torch.float32)

    w = kpa.compute_jump_context_weights(
        rhythm,
        is_jmp,
        stream_entry_jump_weight=3.0,
        downbeat_jump_weight=2.0,
    )
    torch.testing.assert_close(w, torch.tensor([[3.0, 4.0, 1.0, 1.0]]))

    class _DummyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scale = torch.nn.Parameter(torch.ones(1))

        def forward(self, r, m, valid_mask=None, stems=None):
            del m, valid_mask, stems
            bsz, seq_len, _ = r.shape
            k = torch.zeros((bsz, seq_len, 4), dtype=torch.float32)
            k[:, 0, 0] = 3.0 * self.scale
            h = torch.zeros((bsz, seq_len), dtype=torch.float32) * self.scale
            j = torch.zeros((bsz, seq_len), dtype=torch.float32)
            j[:, 1] = -3.0 * self.scale
            return {
                "kind_logits": k,
                "hold_active_logits": h,
                "is_jump_logits": j,
            }

    batch = {
        "rhythm": rhythm,
        "muq": torch.zeros((1, 4, kpf.MUQ_POOLED_DIM), dtype=torch.float16),
        "kind": torch.tensor([[3, 3, 0, 3]], dtype=torch.int64),
        "hold_active": torch.zeros((1, 4), dtype=torch.float32),
        "is_jump": is_jmp,
        "valid_mask": torch.ones((1, 4), dtype=torch.bool),
    }
    model = _DummyModel()
    for rdrop_w in (0.0, 0.3):
        l_base, ce_base = cli._compute_batch_loss(
            model,
            batch,
            device=torch.device("cpu"),
            use_stems48=False,
            amp_dtype=torch.float32,
            rdrop_weight=rdrop_w,
            hact_weight=0.4,
            jump_weight=0.5,
        )
        l_w, ce_w = cli._compute_batch_loss(
            model,
            batch,
            device=torch.device("cpu"),
            use_stems48=False,
            amp_dtype=torch.float32,
            rdrop_weight=rdrop_w,
            hact_weight=0.4,
            jump_weight=0.5,
            stream_entry_jump_weight=3.0,
            downbeat_jump_weight=2.0,
        )
        assert float(ce_w.item()) > float(ce_base.item())
        assert float(l_w.item()) > float(l_base.item())


def test_build_parser_exposes_stage2a_aug_defaults_and_validation() -> None:
    parser = cli.build_parser()
    args = parser.parse_args(["--output_dir", "out"])
    assert args.s1_grid_drop_prob == 0.0
    assert args.s1_grid_insert_prob == 0.0
    assert args.s1_dt_jitter_sec == 0.0
    assert args.stream_entry_jump_weight == 0.0
    assert args.downbeat_jump_weight == 0.0

    with pytest.raises(ValueError, match="s1_grid_drop_prob"):
        cli.main(["--output_dir", "out", "--s1_grid_drop_prob", "1.5"])


def test_weighted_masked_mean_ignores_masked_entries_and_handles_empty() -> None:
    vals = torch.tensor([[2.0, 6.0, 100.0]], dtype=torch.float32)
    weights = torch.tensor([[1.0, 3.0, 10.0]], dtype=torch.float32)
    mask = torch.tensor([[True, True, False]])
    torch.testing.assert_close(
        kpa.weighted_masked_mean(vals, weights, mask), torch.tensor(5.0)
    )
    torch.testing.assert_close(
        kpa.weighted_masked_mean(vals, weights, torch.zeros_like(mask)),
        torch.tensor(0.0),
    )
