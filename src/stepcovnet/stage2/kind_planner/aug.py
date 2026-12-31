"""Stage-2A training augmentations (#12 S1-jittered grid) and jump loss weights (#13)."""

from __future__ import annotations

import math

import numpy as np
import torch

from stepcovnet.stage2.kind_planner import features as kp_feat

# Exact rhythm feature column indices from kind_planner_features.py:
COL_DT_PREV_B: int = 0
COL_DT_NEXT_B: int = 1
COL_LOG_DT_PREV_B: int = 2
COL_LOG_DT_NEXT_B: int = 3
COL_LOG_DT_PREV_S: int = 4
COL_LOG_DT_NEXT_S: int = 5
COL_BEAT_PHASE: int = 6
COL_SIN_BEAT_PHASE: int = 7
COL_COS_BEAT_PHASE: int = 8
COL_SIN_BAR_PHASE: int = 9
COL_COS_BAR_PHASE: int = 10
COL_SIN_PHRASE_PHASE: int = 11
COL_COS_PHRASE_PHASE: int = 12
_PHASE_PAIRS: tuple[tuple[int, int], ...] = (
    (COL_SIN_BEAT_PHASE, COL_COS_BEAT_PHASE),
    (COL_SIN_BAR_PHASE, COL_COS_BAR_PHASE),
    (COL_SIN_PHRASE_PHASE, COL_COS_PHRASE_PHASE),
)
TWO_PI: float = 2.0 * math.pi

DT_BEAT_CLIP: float = 8.0
DT_BEAT_LOG_SCALE: float = 4.0
DT_SEC_LOG_SCALE: float = 10.0
DT_LOG_DIV: float = 4.0

DOWNBEAT_COS_THRESHOLD: float = 0.875
STREAM_ENTRY_PREV_MIN_SEC: float = 0.30
STREAM_ENTRY_NEXT_MAX_SEC: float = 0.20
HALF_SCALE: float = 0.5
INSERT_FRAC_LOW: float = 0.35
INSERT_FRAC_HIGH: float = 0.65
MIN_EPS: float = 1e-6
WEIGHT_CLAMP_MIN: float = 1.0


def validate_s2a_aug_params(
    *,
    s1_grid_drop_prob: float,
    s1_grid_insert_prob: float,
    s1_dt_jitter_sec: float,
    stream_entry_jump_weight: float,
    downbeat_jump_weight: float,
) -> None:
    """Validate Stage-2A #12 grid augmentation and #13 jump loss weight knobs."""
    for name, val in (
        ("s1_grid_drop_prob", s1_grid_drop_prob),
        ("s1_grid_insert_prob", s1_grid_insert_prob),
    ):
        fval = float(val)
        if not math.isfinite(fval) or not (0.0 <= fval < 1.0):
            raise ValueError(f"{name} must be finite and in [0.0, 1.0), got {val!r}")
    for name, val in (
        ("s1_dt_jitter_sec", s1_dt_jitter_sec),
        ("stream_entry_jump_weight", stream_entry_jump_weight),
        ("downbeat_jump_weight", downbeat_jump_weight),
    ):
        fval = float(val)
        if not math.isfinite(fval) or fval < 0.0:
            raise ValueError(f"{name} must be finite and >= 0.0, got {val!r}")


def _decode_dt_sec(col_val: np.ndarray) -> np.ndarray:
    return np.maximum(np.expm1(col_val * DT_LOG_DIV), 0.0) / DT_SEC_LOG_SCALE


def _encode_dt_sec(dt_s: np.ndarray) -> np.ndarray:
    return np.log1p(np.maximum(dt_s, 0.0) * DT_SEC_LOG_SCALE) / DT_LOG_DIV


def _decode_dt_beat(col_val: np.ndarray) -> np.ndarray:
    """Decode unclipped beat-delta from log rhythm columns 2/3."""
    return np.maximum(np.expm1(col_val * DT_LOG_DIV), 0.0) / DT_BEAT_LOG_SCALE


def _normalize_interpolated_phases_batch(rows: np.ndarray) -> None:
    """Project averaged ``(M, F)`` cyclic (sin, cos) phase cols onto the unit circle."""
    for sin_col, cos_col in _PHASE_PAIRS:
        s_val = rows[:, sin_col]
        c_val = rows[:, cos_col]
        norm = np.hypot(s_val, c_val)
        good = norm > MIN_EPS
        safe_norm = np.where(good, norm, 1.0)
        rows[:, sin_col] = np.where(good, s_val / safe_norm, s_val)
        rows[:, cos_col] = np.where(good, c_val / safe_norm, c_val)
    angle = np.arctan2(rows[:, COL_SIN_BEAT_PHASE], rows[:, COL_COS_BEAT_PHASE])
    rows[:, COL_BEAT_PHASE] = (angle / TWO_PI) % 1.0


def _encode_dt_beat(dt_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    clamped = np.maximum(dt_b, 0.0)
    lin = np.clip(clamped, 0.0, DT_BEAT_CLIP) / DT_BEAT_CLIP
    logged = np.log1p(clamped * DT_BEAT_LOG_SCALE) / DT_LOG_DIV
    return lin, logged


def _write_dt_cols(
    rhythm: np.ndarray,
    dt_prev_b: np.ndarray,
    dt_next_b: np.ndarray,
    dt_prev_s: np.ndarray,
    dt_next_s: np.ndarray,
) -> None:
    lin_p, log_p = _encode_dt_beat(dt_prev_b)
    lin_n, log_n = _encode_dt_beat(dt_next_b)
    rhythm[:, COL_DT_PREV_B] = lin_p
    rhythm[:, COL_DT_NEXT_B] = lin_n
    rhythm[:, COL_LOG_DT_PREV_B] = log_p
    rhythm[:, COL_LOG_DT_NEXT_B] = log_n
    rhythm[:, COL_LOG_DT_PREV_S] = _encode_dt_sec(dt_prev_s)
    rhythm[:, COL_LOG_DT_NEXT_S] = _encode_dt_sec(dt_next_s)


def validate_hold_loss_weights(
    *,
    hold_start_weight: float = 1.0,
    hold_end_weight: float = 1.0,
    hold_active_weight: float = 1.0,
) -> None:
    """Validate Stage-2A hold-transition boundary loss weights (finite, >= 0.0)."""
    for name, val in (
        ("hold_start_weight", hold_start_weight),
        ("hold_end_weight", hold_end_weight),
        ("hold_active_weight", hold_active_weight),
    ):
        fval = float(val)
        if not math.isfinite(fval) or fval < 0.0:
            raise ValueError(f"{name} must be finite and >= 0.0, got {val!r}")


def _apply_s1_grid_aug_core(
    rhythm: np.ndarray,
    muq: np.ndarray,
    kind: np.ndarray,
    hact: np.ndarray,
    is_jmp: np.ndarray,
    *,
    stems: np.ndarray | None,
    max_len: int,
    rng: np.random.Generator,
    drop_prob: float = 0.0,
    insert_prob: float = 0.0,
    dt_jitter_sec: float = 0.0,
    kd_values: np.ndarray | None = None,
    kd_valid: np.ndarray | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
]:
    """Core grid augmentation helper keeping optional soft-KD targets aligned."""
    n = int(rhythm.shape[0])
    if n == 0 or (drop_prob <= 0.0 and insert_prob <= 0.0 and dt_jitter_sec <= 0.0):
        return rhythm, muq, kind, hact, is_jmp, stems, kd_values, kd_valid

    cur_r = np.array(rhythm, dtype=np.float32, copy=True)
    cur_m = muq
    cur_k = np.asarray(kind, dtype=np.int64)
    cur_h = np.asarray(hact, dtype=np.float32)
    cur_j = np.asarray(is_jmp, dtype=np.float32)
    cur_s = stems
    cur_kd = kd_values
    cur_kdv = kd_valid

    if drop_prob > 0.0 and n > 1:
        eligible = (cur_k == 0) & (cur_h <= 0.0) & (cur_j <= 0.0)
        drop_mask = eligible & (rng.random(n) < float(drop_prob))
        if bool(np.all(drop_mask)):
            drop_mask[0] = False
        if bool(np.any(drop_mask)):
            dt_prev_b = _decode_dt_beat(cur_r[:, COL_LOG_DT_PREV_B])
            dt_next_b = _decode_dt_beat(cur_r[:, COL_LOG_DT_NEXT_B])
            dt_prev_s = _decode_dt_sec(cur_r[:, COL_LOG_DT_PREV_S])
            dt_next_s = _decode_dt_sec(cur_r[:, COL_LOG_DT_NEXT_S])
            keep_idx = np.flatnonzero(~drop_mask)
            cur_r = cur_r[keep_idx]
            cur_m = cur_m[keep_idx]
            cur_k = cur_k[keep_idx]
            cur_h = cur_h[keep_idx]
            cur_j = cur_j[keep_idx]
            if cur_s is not None:
                cur_s = cur_s[keep_idx]
            if cur_kd is not None:
                cur_kd = cur_kd[keep_idx]
            if cur_kdv is not None:
                cur_kdv = cur_kdv[keep_idx]
            new_n = int(keep_idx.shape[0])
            new_pb = np.empty(new_n, dtype=np.float32)
            new_nb = np.empty(new_n, dtype=np.float32)
            new_ps = np.empty(new_n, dtype=np.float32)
            new_ns = np.empty(new_n, dtype=np.float32)
            new_pb[0] = dt_prev_b[keep_idx[0]]
            new_ps[0] = dt_prev_s[keep_idx[0]]
            new_nb[-1] = dt_next_b[keep_idx[-1]]
            new_ns[-1] = dt_next_s[keep_idx[-1]]
            if new_n > 1:
                cs_b = np.empty(n + 1, dtype=np.float64)
                cs_b[0] = 0.0
                np.cumsum(dt_next_b, out=cs_b[1:])
                cs_s = np.empty(n + 1, dtype=np.float64)
                cs_s[0] = 0.0
                np.cumsum(dt_next_s, out=cs_s[1:])
                gaps_b = (cs_b[keep_idx[1:]] - cs_b[keep_idx[:-1]]).astype(np.float32)
                gaps_s = (cs_s[keep_idx[1:]] - cs_s[keep_idx[:-1]]).astype(np.float32)
                new_nb[:-1] = gaps_b
                new_pb[1:] = gaps_b
                new_ns[:-1] = gaps_s
                new_ps[1:] = gaps_s
            _write_dt_cols(cur_r, new_pb, new_nb, new_ps, new_ns)

    n = int(cur_r.shape[0])
    if insert_prob > 0.0 and n > 1 and n < max_len:
        budget = max_len - n
        ins_pos = np.flatnonzero(
            (cur_h[:-1] <= 0.0) & (rng.random(n - 1) < float(insert_prob))
        )
        if ins_pos.size > budget:
            ins_pos = ins_pos[:budget]
        if ins_pos.size > 0:
            n_ins = int(ins_pos.size)
            new_n = n + n_ins
            shift = np.zeros(n, dtype=np.int64)
            shift[ins_pos + 1] = 1
            src_dst = np.arange(n, dtype=np.int64) + np.cumsum(shift)
            ins_dst = src_dst[ins_pos] + 1

            r_out = np.empty((new_n, cur_r.shape[1]), dtype=cur_r.dtype)
            m_out = np.empty((new_n, cur_m.shape[1]), dtype=cur_m.dtype)
            k_out = np.empty((new_n,), dtype=cur_k.dtype)
            h_out = np.empty((new_n,), dtype=cur_h.dtype)
            j_out = np.empty((new_n,), dtype=cur_j.dtype)
            r_out[src_dst] = cur_r
            m_out[src_dst] = cur_m
            k_out[src_dst] = cur_k
            h_out[src_dst] = cur_h
            j_out[src_dst] = cur_j
            r_ins = HALF_SCALE * (cur_r[ins_pos] + cur_r[ins_pos + 1])
            _normalize_interpolated_phases_batch(r_ins)
            r_out[ins_dst] = r_ins
            m_out[ins_dst] = cur_m[ins_pos]
            k_out[ins_dst] = 0
            h_out[ins_dst] = 0.0
            j_out[ins_dst] = 0.0
            if cur_s is not None:
                s_out: np.ndarray | None = np.empty(
                    (new_n, cur_s.shape[1]), dtype=cur_s.dtype
                )
                s_out[src_dst] = cur_s
                s_out[ins_dst] = cur_s[ins_pos]
            else:
                s_out = None
            if cur_kd is not None:
                kd_out: np.ndarray | None = np.zeros(
                    (new_n, cur_kd.shape[1]), dtype=cur_kd.dtype
                )
                kd_out[src_dst] = cur_kd
            else:
                kd_out = None
            if cur_kdv is not None:
                kdv_out: np.ndarray | None = np.zeros((new_n,), dtype=np.bool_)
                kdv_out[src_dst] = cur_kdv
            else:
                kdv_out = None

            dt_pb = _decode_dt_beat(cur_r[:, COL_LOG_DT_PREV_B])
            dt_nb = _decode_dt_beat(cur_r[:, COL_LOG_DT_NEXT_B])
            dt_ps = _decode_dt_sec(cur_r[:, COL_LOG_DT_PREV_S])
            dt_ns = _decode_dt_sec(cur_r[:, COL_LOG_DT_NEXT_S])
            out_pb = np.empty(new_n, dtype=np.float32)
            out_nb = np.empty(new_n, dtype=np.float32)
            out_ps = np.empty(new_n, dtype=np.float32)
            out_ns = np.empty(new_n, dtype=np.float32)
            out_pb[src_dst] = dt_pb
            out_nb[src_dst] = dt_nb
            out_ps[src_dst] = dt_ps
            out_ns[src_dst] = dt_ns
            frac = rng.uniform(INSERT_FRAC_LOW, INSERT_FRAC_HIGH, size=n_ins).astype(
                np.float32
            )
            gap_b = dt_nb[ins_pos]
            gap_s = dt_ns[ins_pos]
            left_b = gap_b * frac
            right_b = gap_b * (1.0 - frac)
            left_s = gap_s * frac
            right_s = gap_s * (1.0 - frac)
            out_nb[src_dst[ins_pos]] = left_b
            out_ns[src_dst[ins_pos]] = left_s
            out_pb[ins_dst] = left_b
            out_nb[ins_dst] = right_b
            out_ps[ins_dst] = left_s
            out_ns[ins_dst] = right_s
            out_pb[src_dst[ins_pos + 1]] = right_b
            out_ps[src_dst[ins_pos + 1]] = right_s
            _write_dt_cols(r_out, out_pb, out_nb, out_ps, out_ns)
            cur_r, cur_m, cur_k, cur_h, cur_j, cur_s, cur_kd, cur_kdv = (
                r_out,
                m_out,
                k_out,
                h_out,
                j_out,
                s_out,
                kd_out,
                kdv_out,
            )

    if dt_jitter_sec > 0.0:
        dt_pb = _decode_dt_beat(cur_r[:, COL_LOG_DT_PREV_B])
        dt_nb = _decode_dt_beat(cur_r[:, COL_LOG_DT_NEXT_B])
        dt_ps = _decode_dt_sec(cur_r[:, COL_LOG_DT_PREV_S])
        dt_ns = _decode_dt_sec(cur_r[:, COL_LOG_DT_NEXT_S])
        gap_noise = rng.normal(
            0.0, float(dt_jitter_sec), size=cur_r.shape[0] + 1
        ).astype(np.float32)
        j_prev = gap_noise[:-1]
        j_next = gap_noise[1:]
        new_ps = np.maximum(dt_ps + j_prev, 0.0)
        new_ns = np.maximum(dt_ns + j_next, 0.0)
        scale_p = np.where(dt_ps > MIN_EPS, new_ps / np.maximum(dt_ps, MIN_EPS), 1.0)
        scale_n = np.where(dt_ns > MIN_EPS, new_ns / np.maximum(dt_ns, MIN_EPS), 1.0)
        new_pb = np.maximum(dt_pb * scale_p, 0.0)
        new_nb = np.maximum(dt_nb * scale_n, 0.0)
        _write_dt_cols(cur_r, new_pb, new_nb, new_ps, new_ns)

    if cur_r.shape[1] >= kp_feat.RHYTHM_PACK_INVARIANT_FEATURE_DIM:
        dt_nb = _decode_dt_beat(cur_r[:, COL_LOG_DT_NEXT_B])
        log_bpm_norm = float(cur_r[0, kp_feat.RHYTHM_FEATURE_DIM])
        dt_inner = dt_nb[:-1] if cur_r.shape[0] > 1 else np.zeros(0, dtype=np.float32)
        cur_r[
            :, kp_feat.RHYTHM_FEATURE_DIM : kp_feat.RHYTHM_PACK_INVARIANT_FEATURE_DIM
        ] = kp_feat.extract_pack_invariant_from_dt_beats(
            dt_inner, n_steps=int(cur_r.shape[0]), log_bpm_norm=log_bpm_norm
        )

    return cur_r, cur_m, cur_k, cur_h, cur_j, cur_s, cur_kd, cur_kdv


def apply_s1_grid_augmentation(
    rhythm: np.ndarray,
    muq: np.ndarray,
    kind: np.ndarray,
    hact: np.ndarray,
    is_jmp: np.ndarray,
    *,
    stems: np.ndarray | None,
    max_len: int,
    rng: np.random.Generator,
    drop_prob: float = 0.0,
    insert_prob: float = 0.0,
    dt_jitter_sec: float = 0.0,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None
]:
    """Apply Stage-1-jittered onset grid augmentation (#12) to one chart sequence.

    Drops only pure non-hold, non-jump tap steps (``kind == 0``, ``hact == 0``,
    ``is_jmp == 0``), optionally inserts synthetic FP tap steps within ``max_len``,
    and jitters ``dt`` features while keeping beat/sec columns consistent.
    """
    out_r, out_m, out_k, out_h, out_j, out_s, _kd, _kdv = _apply_s1_grid_aug_core(
        rhythm,
        muq,
        kind,
        hact,
        is_jmp,
        stems=stems,
        max_len=max_len,
        rng=rng,
        drop_prob=drop_prob,
        insert_prob=insert_prob,
        dt_jitter_sec=dt_jitter_sec,
    )
    return out_r, out_m, out_k, out_h, out_j, out_s


def apply_s1_grid_aug_with_kd(
    rhythm: np.ndarray,
    muq: np.ndarray,
    kind: np.ndarray,
    hact: np.ndarray,
    is_jmp: np.ndarray,
    *,
    stems: np.ndarray | None,
    kd_values: np.ndarray,
    kd_valid: np.ndarray,
    max_len: int,
    rng: np.random.Generator,
    drop_prob: float = 0.0,
    insert_prob: float = 0.0,
    dt_jitter_sec: float = 0.0,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray,
    np.ndarray,
]:
    """Apply S1-jittered grid augmentation while marking synthetic rows invalid for KD."""
    out_r, out_m, out_k, out_h, out_j, out_s, out_kd, out_kdv = _apply_s1_grid_aug_core(
        rhythm,
        muq,
        kind,
        hact,
        is_jmp,
        stems=stems,
        max_len=max_len,
        rng=rng,
        drop_prob=drop_prob,
        insert_prob=insert_prob,
        dt_jitter_sec=dt_jitter_sec,
        kd_values=kd_values,
        kd_valid=kd_valid,
    )
    assert out_kd is not None and out_kdv is not None
    return out_r, out_m, out_k, out_h, out_j, out_s, out_kd, out_kdv


def compute_jump_context_weights(
    rhythm: torch.Tensor,
    is_jump: torch.Tensor,
    *,
    stream_entry_jump_weight: float,
    downbeat_jump_weight: float,
) -> torch.Tensor:
    """Compute per-token loss weights upweighting downbeat and stream-entry jumps (#13).

    Args:
        rhythm: Float tensor of shape ``(B, T, F)``.
        is_jump: Float binary tensor of shape ``(B, T)`` marking jump tokens.
        stream_entry_jump_weight: Additive weight for jumps entering fast streams.
        downbeat_jump_weight: Additive weight for jumps on musical downbeats.

    Returns:
        Float tensor of shape ``(B, T)`` with weights ``>= 1.0``.
    """
    r_f = rhythm.float()
    jmp_mask = (is_jump > HALF_SCALE).to(dtype=torch.float32)
    is_downbeat = (r_f[..., COL_COS_BAR_PHASE] >= DOWNBEAT_COS_THRESHOLD).to(
        dtype=torch.float32
    )
    dt_prev_s = (
        torch.expm1(r_f[..., COL_LOG_DT_PREV_S] * DT_LOG_DIV).clamp_min(0.0)
        / DT_SEC_LOG_SCALE
    )
    dt_next_s = (
        torch.expm1(r_f[..., COL_LOG_DT_NEXT_S] * DT_LOG_DIV).clamp_min(0.0)
        / DT_SEC_LOG_SCALE
    )
    is_stream_entry = (
        (dt_prev_s >= STREAM_ENTRY_PREV_MIN_SEC)
        & (dt_next_s <= STREAM_ENTRY_NEXT_MAX_SEC)
    ).to(dtype=torch.float32)
    bonus = (
        float(downbeat_jump_weight) * is_downbeat
        + float(stream_entry_jump_weight) * is_stream_entry
    )
    return 1.0 + jmp_mask * bonus


def compute_hold_boundary_weights(
    kind: torch.Tensor,
    hold_active: torch.Tensor,
    *,
    hold_start_weight: float = 1.0,
    hold_end_weight: float = 1.0,
    hold_active_weight: float = 1.0,
) -> torch.Tensor:
    """Compute per-token hold-transition boundary weights (precedence hs > he > ha > 1).

    Args:
        kind: Int tensor ``(B, T)`` with ``2=hold_start``, ``3=hold_end``.
        hold_active: Float binary tensor ``(B, T)`` marking active hold intervals.
        hold_start_weight: Loss weight for ``hold_start`` tokens.
        hold_end_weight: Loss weight for ``hold_end`` tokens.
        hold_active_weight: Loss weight for interior/active hold tokens.

    Returns:
        Float32 tensor ``(B, T)`` with per-token weights.
    """
    ones = torch.ones_like(hold_active, dtype=torch.float32)
    hs_w = torch.full_like(ones, float(hold_start_weight))
    he_w = torch.full_like(ones, float(hold_end_weight))
    ha_w = torch.full_like(ones, float(hold_active_weight))
    weights = torch.where(hold_active.float() > HALF_SCALE, ha_w, ones)
    weights = torch.where(kind == 3, he_w, weights)
    weights = torch.where(kind == 2, hs_w, weights)
    return weights


def weighted_masked_mean(
    values: torch.Tensor,
    weights: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Return weighted mean of ``values`` over ``mask`` tokens."""
    m_f = mask.to(dtype=values.dtype)
    w_m = weights.to(dtype=values.dtype) * m_f
    denom = w_m.sum().clamp_min(WEIGHT_CLAMP_MIN)
    return (values * w_m).sum() / denom


__all__ = [
    "COL_COS_BAR_PHASE",
    "COL_DT_NEXT_B",
    "COL_DT_PREV_B",
    "COL_LOG_DT_NEXT_B",
    "COL_LOG_DT_NEXT_S",
    "COL_LOG_DT_PREV_B",
    "COL_LOG_DT_PREV_S",
    "DOWNBEAT_COS_THRESHOLD",
    "STREAM_ENTRY_NEXT_MAX_SEC",
    "STREAM_ENTRY_PREV_MIN_SEC",
    "apply_s1_grid_aug_with_kd",
    "apply_s1_grid_augmentation",
    "compute_hold_boundary_weights",
    "compute_jump_context_weights",
    "validate_hold_loss_weights",
    "validate_s2a_aug_params",
    "weighted_masked_mean",
]
