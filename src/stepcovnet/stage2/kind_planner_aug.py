"""Stage-2A training augmentations (#12 S1-jittered grid) and jump loss weights (#13)."""

from __future__ import annotations

import math

import numpy as np
import torch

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


def _normalize_interpolated_phases(row: np.ndarray) -> None:
    """Project averaged (sin, cos) cyclic phase columns back onto the unit circle."""
    for sin_col, cos_col in _PHASE_PAIRS:
        s_val = float(row[sin_col])
        c_val = float(row[cos_col])
        norm = math.hypot(s_val, c_val)
        if norm > MIN_EPS:
            row[sin_col] = s_val / norm
            row[cos_col] = c_val / norm
    angle = math.atan2(float(row[COL_SIN_BEAT_PHASE]), float(row[COL_COS_BEAT_PHASE]))
    row[COL_BEAT_PHASE] = (angle / TWO_PI) % 1.0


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
    n = int(rhythm.shape[0])
    if n == 0 or (drop_prob <= 0.0 and insert_prob <= 0.0 and dt_jitter_sec <= 0.0):
        return rhythm, muq, kind, hact, is_jmp, stems

    cur_r = np.array(rhythm, dtype=np.float32, copy=True)
    cur_m = np.array(muq, copy=True)
    cur_k = np.array(kind, dtype=np.int64, copy=True)
    cur_h = np.array(hact, dtype=np.float32, copy=True)
    cur_j = np.array(is_jmp, dtype=np.float32, copy=True)
    cur_s = np.array(stems, copy=True) if stems is not None else None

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
            new_n = int(keep_idx.shape[0])
            new_pb = np.empty(new_n, dtype=np.float32)
            new_nb = np.empty(new_n, dtype=np.float32)
            new_ps = np.empty(new_n, dtype=np.float32)
            new_ns = np.empty(new_n, dtype=np.float32)
            new_pb[0] = dt_prev_b[keep_idx[0]]
            new_ps[0] = dt_prev_s[keep_idx[0]]
            new_nb[-1] = dt_next_b[keep_idx[-1]]
            new_ns[-1] = dt_next_s[keep_idx[-1]]
            for out_i in range(new_n - 1):
                a, b = int(keep_idx[out_i]), int(keep_idx[out_i + 1])
                gap_b = float(np.sum(dt_next_b[a:b]))
                gap_s = float(np.sum(dt_next_s[a:b]))
                new_nb[out_i] = gap_b
                new_pb[out_i + 1] = gap_b
                new_ns[out_i] = gap_s
                new_ps[out_i + 1] = gap_s
            _write_dt_cols(cur_r, new_pb, new_nb, new_ps, new_ns)

    n = int(cur_r.shape[0])
    if insert_prob > 0.0 and n > 1 and n < max_len:
        budget = max_len - n
        ins_gaps = np.flatnonzero(
            (cur_h[:-1] <= 0.0) & (rng.random(n - 1) < float(insert_prob))
        )
        if ins_gaps.size > budget:
            ins_gaps = ins_gaps[:budget]
        if ins_gaps.size > 0:
            ins_set = set(ins_gaps.tolist())
            new_n = n + len(ins_set)
            r_out = np.empty((new_n, cur_r.shape[1]), dtype=cur_r.dtype)
            m_out = np.empty((new_n, cur_m.shape[1]), dtype=cur_m.dtype)
            k_out = np.empty((new_n,), dtype=cur_k.dtype)
            h_out = np.empty((new_n,), dtype=cur_h.dtype)
            j_out = np.empty((new_n,), dtype=cur_j.dtype)
            s_out = (
                np.empty((new_n, cur_s.shape[1]), dtype=cur_s.dtype)
                if cur_s is not None
                else None
            )
            dt_pb = _decode_dt_beat(cur_r[:, COL_LOG_DT_PREV_B])
            dt_nb = _decode_dt_beat(cur_r[:, COL_LOG_DT_NEXT_B])
            dt_ps = _decode_dt_sec(cur_r[:, COL_LOG_DT_PREV_S])
            dt_ns = _decode_dt_sec(cur_r[:, COL_LOG_DT_NEXT_S])
            out_pb = np.empty(new_n, dtype=np.float32)
            out_nb = np.empty(new_n, dtype=np.float32)
            out_ps = np.empty(new_n, dtype=np.float32)
            out_ns = np.empty(new_n, dtype=np.float32)

            dst = 0
            for src in range(n):
                r_out[dst] = cur_r[src]
                m_out[dst] = cur_m[src]
                k_out[dst] = cur_k[src]
                h_out[dst] = cur_h[src]
                j_out[dst] = cur_j[src]
                if s_out is not None and cur_s is not None:
                    s_out[dst] = cur_s[src]
                out_pb[dst] = dt_pb[src]
                out_nb[dst] = dt_nb[src]
                out_ps[dst] = dt_ps[src]
                out_ns[dst] = dt_ns[src]
                if src in ins_set:
                    frac = float(rng.uniform(INSERT_FRAC_LOW, INSERT_FRAC_HIGH))
                    gap_b = float(dt_nb[src])
                    gap_s = float(dt_ns[src])
                    left_b, right_b = gap_b * frac, gap_b * (1.0 - frac)
                    left_s, right_s = gap_s * frac, gap_s * (1.0 - frac)
                    out_nb[dst] = left_b
                    out_ns[dst] = left_s
                    dst += 1
                    r_out[dst] = HALF_SCALE * (cur_r[src] + cur_r[src + 1])
                    _normalize_interpolated_phases(r_out[dst])
                    m_out[dst] = cur_m[src]
                    k_out[dst] = 0
                    h_out[dst] = 0.0
                    j_out[dst] = 0.0
                    if s_out is not None and cur_s is not None:
                        s_out[dst] = cur_s[src]
                    out_pb[dst] = left_b
                    out_nb[dst] = right_b
                    out_ps[dst] = left_s
                    out_ns[dst] = right_s
                    dt_pb[src + 1] = right_b
                    dt_ps[src + 1] = right_s
                dst += 1
            _write_dt_cols(r_out, out_pb, out_nb, out_ps, out_ns)
            cur_r, cur_m, cur_k, cur_h, cur_j, cur_s = (
                r_out,
                m_out,
                k_out,
                h_out,
                j_out,
                s_out,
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

    return cur_r, cur_m, cur_k, cur_h, cur_j, cur_s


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
    "apply_s1_grid_augmentation",
    "compute_jump_context_weights",
    "validate_s2a_aug_params",
    "weighted_masked_mean",
]
