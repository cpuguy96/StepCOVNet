"""Train & evaluate Stage-2A Bidirectional Full-Song Note-Kind Planner."""

from __future__ import annotations

import argparse
import collections.abc as cabc
import concurrent.futures
import copy
import dataclasses
import json
import math
import os
import pathlib
import random
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as fn

from stepcovnet.core import hold_duration
from stepcovnet.stage2 import config as s2_cfg
from stepcovnet.stage2 import kind_planner as kp
from stepcovnet.stage2 import trainers_compile
from stepcovnet.stage2.datasets import loader as s2_loader
from stepcovnet.stage2.kind_planner import aug as kpa
from stepcovnet.stage2.kind_planner import backbones
from stepcovnet.stage2.kind_planner import features as kpf
from stepcovnet.stage2.kind_planner import training_extras as kpe
from stepcovnet.stage2.models import factory as s2_factory

DEFAULT_BASE_CONFIG = "configs/stage2/k4_deltanet_muq_512d12l_hdur_phase3_aleatoric_kd_jumpdrop_multigenre_l4.json"
_LOW_VRAM_THRESHOLD_GIB = 10.0
_LOW_VRAM_MAX_MICRO_BATCH_SIZE = 4
_LOW_VRAM_MAX_RDROP_MICRO_BATCH_SIZE = 2
_CONSTRAINED_RAM_SHARD_BYTES = 2_500_000_000
_CONSTRAINED_RAM_COMPILE_THREADS = 4
DEFAULT_EVAL_BATCH_SIZE = 16
MAX_BATCHED_EVAL_LEN = 4096


def _resolve_length_aware_micro_bs(
    base_micro_bs: int,
    bsz_now: int,
    seq_len: int,
) -> int:
    """Scale micro-batch size up on shorter length buckets at constant token budget.

    Args:
        base_micro_bs: Worst-case (``seq_len == 2048``) micro-batch size cap.
        bsz_now: Actual number of charts in the current batch.
        seq_len: Padded sequence length of the current batch.

    Returns:
        Effective micro-batch size ``<= bsz_now`` preserving ``B * T`` VRAM budget.
    """
    eff_base = max(1, int(base_micro_bs))
    bsz = max(1, int(bsz_now))
    if eff_base >= bsz:
        return bsz
    if int(seq_len) <= 512:
        return min(bsz, eff_base * 4)
    if int(seq_len) <= 1024:
        return min(bsz, eff_base * 2)
    return min(bsz, eff_base)


def _resolve_eval_chunk_bs(
    eff_bs: int,
    max_seq_len: int,
    vram_gib: float | None,
) -> int:
    """Cap batched eval chunk size by ``B * T^2`` attention-mask budget per VRAM tier.

    Args:
        eff_bs: Requested maximum evaluation batch size.
        max_seq_len: Padded sequence length of the candidate chunk.
        vram_gib: Total CUDA device memory in GiB (or ``None`` on CPU).

    Returns:
        Bounded chunk batch size ``>= 1`` keeping attention-mask memory well
        within device VRAM across 8 GiB, 12-16 GiB, and >=24 GiB GPUs.
    """
    bs = max(1, int(eff_bs))
    if vram_gib is None or bs == 1:
        return bs
    t = max(1, int(max_seq_len))
    if vram_gib <= _LOW_VRAM_THRESHOLD_GIB:
        max_attn_sq = 2 * 1024 * 1024
    elif vram_gib <= 20.0:
        max_attn_sq = 8 * 1024 * 1024
    else:
        max_attn_sq = 32 * 1024 * 1024
    return max(1, min(bs, max_attn_sq // (t * t)))


def _read_muq_slice(pool: kpf.Stage2AChartPool, start: int, end: int) -> np.ndarray:
    """Read chart MuQ rows via a single contiguous memmap span when clustered.

    Args:
        pool: Stage-2A chart pool holding ``muq_unique`` and ``muq_row_idx``.
        start: Inclusive chart step offset in the pool.
        end: Exclusive chart step offset in the pool.

    Returns:
        Array of shape ``(end - start, MUQ_POOLED_DIM)`` matching ``pool.muq_unique``.
    """
    row_idx = np.asarray(pool.muq_row_idx[start:end])
    if row_idx.size == 0:
        return np.asarray(pool.muq_unique[row_idx])
    if isinstance(pool.muq_unique, np.memmap):
        lo = int(row_idx.min())
        hi = int(row_idx.max())
        if (hi - lo + 1) <= max(4 * int(row_idx.size), 256):
            # Materialize the contiguous memmap span once into RAM so the OS
            # performs sequential readahead before in-RAM indexing.
            sub = np.array(pool.muq_unique[lo : hi + 1], copy=True)
            return sub[row_idx - lo]
    return np.asarray(pool.muq_unique[row_idx])


def _estimate_pool_bytes(
    pool: kpf.Stage2AChartPool,
    *,
    use_stems48: bool,
    use_accomp_hpss48: bool = False,
    use_spectral48_44k: bool = False,
) -> int:
    """Return total byte footprint of active feature arrays in ``pool``."""
    total = (
        int(pool.rhythm.nbytes)
        + int(pool.muq_unique.nbytes)
        + int(pool.muq_row_idx.nbytes)
        + int(pool.kind.nbytes)
        + int(pool.hold_active.nbytes)
        + int(pool.is_jump.nbytes)
    )
    if use_stems48:
        total += int(pool.stems.nbytes)
    if use_accomp_hpss48 and pool.accomp_hpss is not None:
        total += int(pool.accomp_hpss.nbytes)
    if use_spectral48_44k and pool.spectral is not None:
        total += int(pool.spectral.nbytes)
    return total


@dataclasses.dataclass(frozen=True)
class _BatchLossNorms:
    """Effective-batch loss denominators for exact gradient accumulation parity."""

    valid_count: float
    kind_valid_count: float
    chart_count: float
    kind_weight_sum: float
    valid_weight_sum: float
    ha_weight_sum: float = 0.0
    hold_dur_valid_count: float = 1.0
    kd_valid_count: float = 1.0


def _resolve_grad_accum(
    batch_size: int,
    grad_accum: int,
    device: torch.device,
    *,
    rdrop_weight: float = 0.0,
) -> tuple[int, int]:
    """Return ``(resolved_grad_accum, micro_batch_size)`` with <=10 GiB VRAM cap."""
    eff_bs = int(batch_size)
    accum = int(grad_accum)
    if eff_bs < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size!r}")
    if accum < 1:
        raise ValueError(f"grad_accum must be >= 1, got {grad_accum!r}")
    micro_bs = math.ceil(eff_bs / accum)
    max_micro = (
        _LOW_VRAM_MAX_RDROP_MICRO_BATCH_SIZE
        if float(rdrop_weight) > 0.0
        else _LOW_VRAM_MAX_MICRO_BATCH_SIZE
    )
    if device.type == "cuda" and micro_bs > max_micro:
        vram_gib = float(torch.cuda.get_device_properties(device).total_memory) / float(
            1024**3
        )
        if vram_gib <= _LOW_VRAM_THRESHOLD_GIB:
            new_accum = math.ceil(eff_bs / max_micro)
            new_micro_bs = math.ceil(eff_bs / new_accum)
            print(
                f"[stage2a] VRAM auto-cap: gpu_vram={vram_gib:.1f}GiB<="
                f"{_LOW_VRAM_THRESHOLD_GIB:.1f}GiB rdrop_weight={float(rdrop_weight):g}, "
                f"raising grad_accum {accum} -> {new_accum} "
                f"(micro_bs={micro_bs} -> {new_micro_bs}, effective_bs={eff_bs})",
                flush=True,
            )
            return new_accum, new_micro_bs
    return accum, micro_bs


def _has_hold_boundary_weights(
    hold_start_weight: float,
    hold_end_weight: float,
    hold_active_weight: float,
) -> bool:
    return (
        float(hold_start_weight) != 1.0
        or float(hold_end_weight) != 1.0
        or float(hold_active_weight) != 1.0
    )


def _prepare_batch_loss_norms(
    batch: dict[str, torch.Tensor],
    *,
    stream_entry_jump_weight: float,
    downbeat_jump_weight: float,
    hold_start_weight: float = 1.0,
    hold_end_weight: float = 1.0,
    hold_active_weight: float = 1.0,
) -> tuple[_BatchLossNorms, torch.Tensor | None]:
    """Return effective-batch loss denominators and optional token weights."""
    valid = batch["valid_mask"]
    kind_valid = batch["kind"] >= 0
    valid_count = max(float(valid.sum().item()), 1.0)
    kind_valid_count = max(float(kind_valid.sum().item()), 1.0)
    chart_count = max(float(valid.shape[0]), 1.0)
    hold_dur_valid_count = (
        max(float((batch["hold_dur"] >= 0).sum().item()), 1.0)
        if "hold_dur" in batch
        else 1.0
    )
    kd_valid_count = (
        max(float((batch["kd_valid"] & valid).sum().item()), 1.0)
        if "kd_valid" in batch
        else 1.0
    )

    jump_w: torch.Tensor | None = None
    if float(stream_entry_jump_weight) > 0.0 or float(downbeat_jump_weight) > 0.0:
        jump_w = kpa.compute_jump_context_weights(
            batch["rhythm"],
            batch["is_jump"],
            stream_entry_jump_weight=stream_entry_jump_weight,
            downbeat_jump_weight=downbeat_jump_weight,
        )
    hold_w: torch.Tensor | None = None
    if _has_hold_boundary_weights(
        hold_start_weight, hold_end_weight, hold_active_weight
    ):
        hold_w = kpa.compute_hold_boundary_weights(
            batch["kind"],
            batch["hold_active"],
            hold_start_weight=hold_start_weight,
            hold_end_weight=hold_end_weight,
            hold_active_weight=hold_active_weight,
        )

    if jump_w is not None and hold_w is not None:
        tok_w: torch.Tensor | None = jump_w * hold_w
    elif jump_w is not None:
        tok_w = jump_w
    else:
        tok_w = hold_w

    kind_w_sum = (
        max(float((tok_w * kind_valid.to(dtype=torch.float32)).sum().item()), 1.0)
        if tok_w is not None
        else kind_valid_count
    )
    valid_w_sum = (
        max(float((jump_w * valid.to(dtype=torch.float32)).sum().item()), 1.0)
        if jump_w is not None
        else valid_count
    )
    ha_w_sum = (
        max(float((hold_w * valid.to(dtype=torch.float32)).sum().item()), 1.0)
        if hold_w is not None
        else valid_count
    )
    return (
        _BatchLossNorms(
            valid_count=valid_count,
            kind_valid_count=kind_valid_count,
            chart_count=chart_count,
            kind_weight_sum=kind_w_sum,
            valid_weight_sum=valid_w_sum,
            ha_weight_sum=ha_w_sum,
            hold_dur_valid_count=hold_dur_valid_count,
            kd_valid_count=kd_valid_count,
        ),
        tok_w,
    )


def _weighted_masked_sum_norm(
    values: torch.Tensor,
    weights: torch.Tensor,
    mask: torch.Tensor,
    denom: float,
) -> torch.Tensor:
    m_f = mask.to(dtype=values.dtype)
    w_m = weights.to(dtype=values.dtype) * m_f
    return (values * w_m).sum() / denom


def _snap_bucket(raw_max: int, max_len: int) -> int:
    for bucket in (128, 256, 384, 512, 768, 1024, 1536):
        if raw_max <= bucket:
            return bucket
    return max_len


def _collate_charts(
    pool: kpf.Stage2AChartPool,
    indices: list[int],
    *,
    use_stems48: bool,
    use_accomp_hpss48: bool = False,
    use_spectral48_44k: bool = False,
    max_len: int = 2048,
    training: bool = False,
    rng: np.random.Generator | None = None,
    s1_grid_drop_prob: float = 0.0,
    s1_grid_insert_prob: float = 0.0,
    s1_dt_jitter_sec: float = 0.0,
    include_hold_dur: bool = False,
    kd_targets: kpe.TeacherKDTargets | None = None,
) -> dict[str, torch.Tensor]:
    lengths = [min(pool.charts[i].length, max_len) for i in indices]
    bsz = len(indices)
    t_pad = _snap_bucket(max(lengths), max_len)
    do_aug = (
        training
        and rng is not None
        and (
            float(s1_grid_drop_prob) > 0.0
            or float(s1_grid_insert_prob) > 0.0
            or float(s1_dt_jitter_sec) > 0.0
        )
    )

    r_dim = int(pool.rhythm.shape[1])
    rhythm = np.zeros((bsz, t_pad, r_dim), dtype=np.float32)
    muq = np.zeros((bsz, t_pad, kpf.MUQ_POOLED_DIM), dtype=np.float16)
    stems = (
        np.zeros((bsz, t_pad, kpf.STEMS_POOLED_DIM), dtype=np.float16)
        if use_stems48
        else None
    )
    accomp_hpss = (
        np.zeros((bsz, t_pad, kpf.ACCOMP_HPSS_POOLED_DIM), dtype=np.float16)
        if use_accomp_hpss48
        else None
    )
    spectral = (
        np.zeros((bsz, t_pad, kpf.SPECTRAL48_44K_POOLED_DIM), dtype=np.float16)
        if use_spectral48_44k
        else None
    )
    if use_accomp_hpss48 and pool.accomp_hpss is None:
        raise ValueError("Pool is missing accomp_hpss.npy for use_accomp_hpss48=True")
    if use_spectral48_44k and pool.spectral is None:
        raise ValueError("Pool is missing spectral.npy for use_spectral48_44k=True")
    kind = np.full((bsz, t_pad), -100, dtype=np.int64)
    hact = np.zeros((bsz, t_pad), dtype=np.float32)
    is_jmp = np.zeros((bsz, t_pad), dtype=np.float32)
    valid = np.zeros((bsz, t_pad), dtype=np.bool_)
    hold_dur = np.full((bsz, t_pad), -100, dtype=np.int64) if include_hold_dur else None
    kd_vals = (
        np.zeros((bsz, t_pad, int(kd_targets.values.shape[1])), dtype=np.float32)
        if kd_targets is not None
        else None
    )
    kd_val_mask = (
        np.zeros((bsz, t_pad), dtype=np.bool_) if kd_targets is not None else None
    )

    for row_i, idx in enumerate(indices):
        meta = pool.charts[idx]
        n = meta.length
        if n > max_len:
            start_rel = (
                int(rng.integers(0, n - max_len + 1))
                if (training and rng is not None)
                else 0
            )
            ln = max_len
        else:
            start_rel, ln = 0, n
        s, e = meta.offset + start_rel, meta.offset + start_rel + ln
        r_row = pool.rhythm[s:e]
        m_row = _read_muq_slice(pool, s, e)
        s_row = pool.stems[s:e] if stems is not None else None
        h_feat_row = (
            pool.accomp_hpss[s:e]
            if (accomp_hpss is not None and pool.accomp_hpss is not None)
            else None
        )
        sp_feat_row = (
            pool.spectral[s:e]
            if (spectral is not None and pool.spectral is not None)
            else None
        )
        k_row = pool.kind[s:e]
        h_row = pool.hold_active[s:e]
        j_row = pool.is_jump[s:e]
        kd_r: np.ndarray | None = (
            kd_targets.values[s:e] if kd_targets is not None else None
        )
        kdv_r: np.ndarray | None = (
            kd_targets.valid_mask[s:e] if kd_targets is not None else None
        )
        if do_aug and rng is not None:
            # Pack auxiliary slot48 tensors so drop/insert masks stay 100% aligned.
            extra_parts: list[np.ndarray] = []
            if s_row is not None:
                extra_parts.append(s_row)
            if h_feat_row is not None:
                extra_parts.append(h_feat_row)
            if sp_feat_row is not None:
                extra_parts.append(sp_feat_row)
            packed_aux = (
                np.concatenate(extra_parts, axis=1)
                if len(extra_parts) > 1
                else (extra_parts[0] if extra_parts else None)
            )
            if kd_r is not None and kdv_r is not None:
                r_row, m_row, k_row, h_row, j_row, packed_aux, kd_r, kdv_r = (
                    kpa.apply_s1_grid_aug_with_kd(
                        r_row,
                        m_row,
                        k_row,
                        h_row,
                        j_row,
                        stems=packed_aux,
                        kd_values=kd_r,
                        kd_valid=kdv_r,
                        max_len=t_pad,
                        rng=rng,
                        drop_prob=s1_grid_drop_prob,
                        insert_prob=s1_grid_insert_prob,
                        dt_jitter_sec=s1_dt_jitter_sec,
                    )
                )
            else:
                r_row, m_row, k_row, h_row, j_row, packed_aux = (
                    kpa.apply_s1_grid_augmentation(
                        r_row,
                        m_row,
                        k_row,
                        h_row,
                        j_row,
                        stems=packed_aux,
                        max_len=t_pad,
                        rng=rng,
                        drop_prob=s1_grid_drop_prob,
                        insert_prob=s1_grid_insert_prob,
                        dt_jitter_sec=s1_dt_jitter_sec,
                    )
                )
            if packed_aux is not None:
                cursor_c = 0
                if s_row is not None:
                    w = int(s_row.shape[1])
                    s_row = packed_aux[:, cursor_c : cursor_c + w]
                    cursor_c += w
                if h_feat_row is not None:
                    w = int(h_feat_row.shape[1])
                    h_feat_row = packed_aux[:, cursor_c : cursor_c + w]
                    cursor_c += w
                if sp_feat_row is not None:
                    w = int(sp_feat_row.shape[1])
                    sp_feat_row = packed_aux[:, cursor_c : cursor_c + w]
            ln = int(r_row.shape[0])
        rhythm[row_i, :ln] = r_row
        muq[row_i, :ln] = m_row
        if stems is not None and s_row is not None:
            stems[row_i, :ln] = s_row
        if accomp_hpss is not None and h_feat_row is not None:
            accomp_hpss[row_i, :ln] = h_feat_row
        if spectral is not None and sp_feat_row is not None:
            spectral[row_i, :ln] = sp_feat_row
        kind[row_i, :ln] = k_row
        hact[row_i, :ln] = h_row
        is_jmp[row_i, :ln] = j_row
        valid[row_i, :ln] = True
        if hold_dur is not None:
            hold_dur[row_i, :ln] = kpe.compute_hold_dur_targets_from_kind_and_rhythm(
                k_row, r_row, hold_active=h_row
            )
        if (
            kd_vals is not None
            and kd_val_mask is not None
            and kd_r is not None
            and kdv_r is not None
        ):
            kd_vals[row_i, :ln] = kd_r
            kd_val_mask[row_i, :ln] = kdv_r

    out = {
        "rhythm": torch.from_numpy(rhythm),
        "muq": torch.from_numpy(muq),
        "kind": torch.from_numpy(kind),
        "hold_active": torch.from_numpy(hact),
        "is_jump": torch.from_numpy(is_jmp),
        "valid_mask": torch.from_numpy(valid),
    }
    if stems is not None:
        out["stems"] = torch.from_numpy(stems)
    if accomp_hpss is not None:
        out["accomp_hpss"] = torch.from_numpy(accomp_hpss)
    if spectral is not None:
        out["spectral"] = torch.from_numpy(spectral)
    if hold_dur is not None:
        out["hold_dur"] = torch.from_numpy(hold_dur)
    if kd_vals is not None and kd_val_mask is not None:
        out["kd_targets"] = torch.from_numpy(kd_vals)
        out["kd_valid"] = torch.from_numpy(kd_val_mask)
    return out


def _safe_pearson(preds: list[float], targets: list[float]) -> float:
    if len(preds) < 2:
        return 0.0
    a = np.asarray(preds, dtype=np.float64)
    b = np.asarray(targets, dtype=np.float64)
    sa = float(np.std(a))
    sb = float(np.std(b))
    if sa < 1e-12 or sb < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _build_eval_groups(
    pool: kpf.Stage2AChartPool,
    *,
    eval_batch_size: int,
    max_batched_len: int,
    vram_gib: float | None,
) -> list[list[int]]:
    """Group evaluation chart indices by length within the VRAM attention-mask budget.

    Args:
        pool: Stage-2A chart pool to evaluate.
        eval_batch_size: Requested maximum charts per eval batch.
        max_batched_len: Charts longer than this are evaluated singly.
        vram_gib: Total CUDA device memory in GiB (or ``None`` on CPU).

    Returns:
        List of index groups whose ``B * T^2`` fits within device VRAM.
    """
    eff_bs = max(1, int(eval_batch_size))
    max_len_b = max(1, int(max_batched_len))
    n_charts = len(pool.charts)
    if eff_bs == 1 or n_charts <= 1:
        return [[i] for i in range(n_charts)]
    short_idxs = sorted(
        (i for i in range(n_charts) if pool.charts[i].length <= max_len_b),
        key=lambda i: pool.charts[i].length,
    )
    long_idxs = [i for i in range(n_charts) if pool.charts[i].length > max_len_b]
    eval_groups: list[list[int]] = []
    cursor = 0
    while cursor < len(short_idxs):
        first_len = pool.charts[short_idxs[cursor]].length
        chunk_bs = _resolve_eval_chunk_bs(eff_bs, first_len, vram_gib)
        grp = short_idxs[cursor : cursor + chunk_bs]
        if vram_gib is not None and len(grp) > 1:
            while len(grp) > 1:
                grp_max = pool.charts[grp[-1]].length
                cap = _resolve_eval_chunk_bs(eff_bs, grp_max, vram_gib)
                if len(grp) <= cap:
                    break
                grp.pop()
        eval_groups.append(grp)
        cursor += len(grp)
    eval_groups.extend([[i] for i in long_idxs])
    return eval_groups


def _query_cuda_vram_gib(device: torch.device) -> float | None:
    """Return total CUDA device memory in GiB, or ``None`` for non-CUDA devices."""
    if device.type == "cuda" and torch.cuda.is_available():
        return float(torch.cuda.get_device_properties(device).total_memory) / float(
            1024**3
        )
    return None


@torch.no_grad()
def evaluate_pool(
    model: nn.Module,
    pool: kpf.Stage2AChartPool,
    *,
    device: torch.device,
    use_stems48: bool,
    use_accomp_hpss48: bool = False,
    use_spectral48_44k: bool = False,
    amp_dtype: torch.dtype,
    w_hold_active: float = 0.5,
    hold_start_bias: float = 0.0,
    jump_bias: float = 0.0,
    eval_batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
    max_batched_len: int = MAX_BATCHED_EVAL_LEN,
) -> dict[str, dict[str, float]]:
    """Evaluate full-song raw argmax and Viterbi-legal decoded predictions by suite.

    Args:
        model: Stage-2A planner model to evaluate in ``eval()`` mode.
        pool: Evaluation chart pool.
        device: Torch execution device.
        use_stems48: Whether to feed ``stems`` sidecar features.
        use_accomp_hpss48: Whether to feed ``accomp_hpss`` sidecar features.
        use_spectral48_44k: Whether to feed ``spectral`` sidecar features.
        amp_dtype: Autocast dtype when running on CUDA.
        w_hold_active: Hold-active weight forwarded to Viterbi decoding.
        hold_start_bias: Hold-start logit bias forwarded to Viterbi decoding.
        jump_bias: Jump logit bias forwarded to Viterbi decoding.
        eval_batch_size: Maximum charts per batched forward pass (auto-capped on
            ``<= 10 GiB`` CUDA GPUs for long sequences).
        max_batched_len: Maximum chart step length eligible for multi-chart batching.

    Returns:
        Mapping from suite name (``"all"``, ``"allpad"``, ``"id_mg"``, ...) to metric
        dictionaries.
    """
    model.eval()
    by_suite: dict[str, dict[str, list[np.ndarray]]] = {}
    nll_sum = {"all": 0.0, "allpad": 0.0, "id_mg": 0.0}
    n_tok = {"all": 0, "allpad": 0, "id_mg": 0}
    cr_pred_jmp: dict[str, list[float]] = {}
    cr_gt_jmp: dict[str, list[float]] = {}
    cr_pred_hs: dict[str, list[float]] = {}
    cr_gt_hs: dict[str, list[float]] = {}

    vram_gib = _query_cuda_vram_gib(device)
    eval_groups = _build_eval_groups(
        pool,
        eval_batch_size=eval_batch_size,
        max_batched_len=max_batched_len,
        vram_gib=vram_gib,
    )

    r_dim = int(pool.rhythm.shape[1])
    for group in eval_groups:
        bsz = len(group)
        lengths = [pool.charts[idx].length for idx in group]
        t_pad = max(lengths) if lengths else 0
        if t_pad <= 0:
            continue
        rhythm_np = np.zeros((bsz, t_pad, r_dim), dtype=np.float32)
        muq_np = np.zeros((bsz, t_pad, kpf.MUQ_POOLED_DIM), dtype=np.float16)
        stems_np = (
            np.zeros((bsz, t_pad, kpf.STEMS_POOLED_DIM), dtype=np.float16)
            if use_stems48
            else None
        )
        hpss_np = (
            np.zeros((bsz, t_pad, kpf.ACCOMP_HPSS_POOLED_DIM), dtype=np.float16)
            if (use_accomp_hpss48 and pool.accomp_hpss is not None)
            else None
        )
        spec_np = (
            np.zeros((bsz, t_pad, kpf.SPECTRAL48_44K_POOLED_DIM), dtype=np.float16)
            if (use_spectral48_44k and pool.spectral is not None)
            else None
        )
        valid_np = np.zeros((bsz, t_pad), dtype=np.bool_)
        for row_i, idx in enumerate(group):
            meta = pool.charts[idx]
            n, off = meta.length, meta.offset
            rhythm_np[row_i, :n] = pool.rhythm[off : off + n]
            muq_np[row_i, :n] = _read_muq_slice(pool, off, off + n)
            if stems_np is not None:
                stems_np[row_i, :n] = pool.stems[off : off + n]
            if hpss_np is not None and pool.accomp_hpss is not None:
                hpss_np[row_i, :n] = pool.accomp_hpss[off : off + n]
            if spec_np is not None and pool.spectral is not None:
                spec_np[row_i, :n] = pool.spectral[off : off + n]
            valid_np[row_i, :n] = True

        rhythm = torch.from_numpy(rhythm_np).to(device)
        feat_dtype = amp_dtype if rhythm.is_cuda else rhythm.dtype
        muq = torch.from_numpy(muq_np).to(device).to(dtype=feat_dtype)
        stems = (
            torch.from_numpy(stems_np).to(device).to(dtype=feat_dtype)
            if stems_np is not None
            else None
        )
        accomp_hpss = (
            torch.from_numpy(hpss_np).to(device).to(dtype=feat_dtype)
            if hpss_np is not None
            else None
        )
        spectral = (
            torch.from_numpy(spec_np).to(device).to(dtype=feat_dtype)
            if spec_np is not None
            else None
        )
        valid = torch.from_numpy(valid_np).to(device)

        with torch.amp.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"
        ):
            out = model(
                rhythm,
                muq,
                valid_mask=valid,
                stems=stems,
                accomp_hpss=accomp_hpss,
                spectral=spectral,
            )
        k_logits_b = out["kind_logits"].float().cpu().numpy()
        ha_logits_b = out["hold_active_logits"].float().cpu().numpy()
        cr_probs_b = (
            torch.sigmoid(out["chart_rate_logits"].float()).cpu().numpy()
            if "chart_rate_logits" in out
            else None
        )

        for row_i, idx in enumerate(group):
            meta = pool.charts[idx]
            n, off = meta.length, meta.offset
            if n <= 0:
                continue
            k_logits = k_logits_b[row_i, :n]
            ha_logits = ha_logits_b[row_i, :n]
            gt_k = np.array(pool.kind[off : off + n], dtype=np.int64, copy=True)
            gt_jmp = np.array(pool.is_jump[off : off + n], dtype=bool, copy=True)
            cr_probs = cr_probs_b[row_i] if cr_probs_b is not None else None
            gt_j_rate = float(np.mean(gt_jmp)) if n > 0 else 0.0
            gt_hs_rate = float(np.mean(gt_k == 2)) if n > 0 else 0.0

            ce = float(
                fn.cross_entropy(
                    torch.from_numpy(k_logits),
                    torch.from_numpy(gt_k),
                    ignore_index=-100,
                    reduction="sum",
                ).item()
            )
            n_valid_k = int(np.sum(gt_k >= 0))
            for sk in ("all", meta.suite):
                nll_sum[sk] = nll_sum.get(sk, 0.0) + ce
                n_tok[sk] = n_tok.get(sk, 0) + n_valid_k
                bucket = by_suite.setdefault(
                    sk, {"raw": [], "vit": [], "gt": [], "gt_jmp": []}
                )
                bucket["raw"].append(np.argmax(k_logits, axis=-1))
                bucket["vit"].append(
                    kp.viterbi_decode_note_kinds(
                        k_logits,
                        ha_logits,
                        w_hold_active=w_hold_active,
                        hold_start_bias=hold_start_bias,
                        jump_bias=jump_bias,
                    )
                )
                bucket["gt"].append(gt_k)
                bucket["gt_jmp"].append(gt_jmp)
                if cr_probs is not None:
                    cr_pred_jmp.setdefault(sk, []).append(float(cr_probs[0]))
                    cr_gt_jmp.setdefault(sk, []).append(gt_j_rate)
                    cr_pred_hs.setdefault(sk, []).append(float(cr_probs[1]))
                    cr_gt_hs.setdefault(sk, []).append(gt_hs_rate)

    results: dict[str, dict[str, float]] = {}
    for sk, b in by_suite.items():
        m_vit = kp.evaluate_note_kind_predictions(
            b["vit"], b["gt"], gt_is_jump_list=b["gt_jmp"]
        )
        m_raw = kp.evaluate_note_kind_predictions(
            b["raw"], b["gt"], gt_is_jump_list=b["gt_jmp"]
        )
        m_vit["nll"] = nll_sum[sk] / max(n_tok[sk], 1)
        m_vit["raw_kind_acc"] = m_raw["kind_acc"]
        m_vit["raw_hold_f1"] = m_raw["hold_start_f1"]
        m_vit["raw_illegal_he"] = m_raw["illegal_he"]
        if sk in cr_pred_jmp:
            m_vit["chart_jmp_rate_mae"] = float(
                np.mean(np.abs(np.asarray(cr_pred_jmp[sk]) - np.asarray(cr_gt_jmp[sk])))
            )
            m_vit["chart_hs_rate_mae"] = float(
                np.mean(np.abs(np.asarray(cr_pred_hs[sk]) - np.asarray(cr_gt_hs[sk])))
            )
            m_vit["chart_jmp_rate_r"] = _safe_pearson(cr_pred_jmp[sk], cr_gt_jmp[sk])
            m_vit["chart_hs_rate_r"] = _safe_pearson(cr_pred_hs[sk], cr_gt_hs[sk])
        results[sk] = m_vit
    return results


def _build_length_sorted_batches(
    pool: kpf.Stage2AChartPool,
    batch_size: int,
    rng: np.random.Generator,
    *,
    max_shard_bytes: int = 0,
    pool_bytes: int = 0,
    sample_weights: np.ndarray | None = None,
) -> list[list[int]]:
    """Build length-sorted training batches, sharding IID by song when mmap-bound.

    Args:
        pool: Stage-2A chart pool.
        batch_size: Target charts per batch.
        rng: NumPy RNG for length jitter and shuffling.
        max_shard_bytes: Optional per-shard page-cache budget in bytes (``0``
            disables sharding and sorts globally).
        pool_bytes: Estimated total active byte footprint of ``pool``.
        sample_weights: Optional per-chart sampling weights for balanced corpora.

    Returns:
        Shuffled list of chart-index batches.
    """
    n = len(pool)
    active_indices = (
        kpe.sample_weighted_chart_indices(sample_weights, rng).tolist()
        if sample_weights is not None
        else list(range(n))
    )
    if max_shard_bytes > 0 and pool_bytes > max_shard_bytes and n > batch_size:
        by_song: dict[str, list[int]] = {}
        for idx in active_indices:
            by_song.setdefault(pool.charts[idx].audio_path, []).append(idx)
        song_keys = list(by_song.keys())
        n_shards = max(1, math.ceil(pool_bytes / max_shard_bytes))
        if n_shards > 1 and len(song_keys) >= n_shards:
            rng.shuffle(song_keys)
            shard_songs = math.ceil(len(song_keys) / n_shards)
            batches: list[list[int]] = []
            for s_i in range(0, len(song_keys), shard_songs):
                c_idxs = [
                    ci
                    for sk in song_keys[s_i : s_i + shard_songs]
                    for ci in by_song[sk]
                ]
                keys = np.array(
                    [
                        pool.charts[i].length + float(rng.uniform(-64.0, 64.0))
                        for i in c_idxs
                    ],
                    dtype=np.float64,
                )
                order = [c_idxs[j] for j in np.argsort(keys)]
                shard_batches = [
                    order[j : j + batch_size] for j in range(0, len(order), batch_size)
                ]
                rng.shuffle(shard_batches)
                batches.extend(shard_batches)
            return batches

    keys = np.array(
        [
            pool.charts[i].length + float(rng.uniform(-64.0, 64.0))
            for i in active_indices
        ],
        dtype=np.float64,
    )
    order = [active_indices[j] for j in np.argsort(keys).tolist()]
    batches = [order[i : i + batch_size] for i in range(0, n, batch_size)]
    rng.shuffle(batches)
    return batches


def _compute_chart_rate_loss(
    chart_rate_logits: torch.Tensor,
    is_jmp: torch.Tensor,
    kind: torch.Tensor,
    valid: torch.Tensor,
    *,
    chart_count: float,
) -> torch.Tensor:
    v_f = valid.to(dtype=torch.float32)
    denom = v_f.sum(dim=1).clamp_min(1.0)
    tgt_jmp = (is_jmp.float() * v_f).sum(dim=1) / denom
    kv_f = (kind >= 0).to(dtype=torch.float32)
    k_denom = kv_f.sum(dim=1).clamp_min(1.0)
    tgt_hs = ((kind == 2).to(dtype=torch.float32) * kv_f).sum(dim=1) / k_denom
    targets = torch.stack([tgt_jmp, tgt_hs], dim=1)
    return fn.binary_cross_entropy_with_logits(
        chart_rate_logits.float(), targets, reduction="sum"
    ) / (2.0 * chart_count)


def _compute_batch_loss(
    train_step_model: Any,
    batch: dict[str, torch.Tensor],
    *,
    device: torch.device,
    use_stems48: bool,
    use_accomp_hpss48: bool = False,
    use_spectral48_44k: bool = False,
    amp_dtype: torch.dtype,
    rdrop_weight: float,
    hact_weight: float,
    jump_weight: float,
    chart_rate_weight: float = 0.0,
    stream_entry_jump_weight: float = 0.0,
    downbeat_jump_weight: float = 0.0,
    hold_start_weight: float = 1.0,
    hold_end_weight: float = 1.0,
    hold_active_weight: float = 1.0,
    kd_loss_weight: float = 0.0,
    kd_temperature: float = 1.0,
    kd_teacher_is_logits: bool = False,
    hold_dur_loss_weight: float = 0.0,
    use_style_film: bool = False,
    loss_norms: _BatchLossNorms | None = None,
    tok_w_override: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    has_jump_w = (
        float(stream_entry_jump_weight) > 0.0 or float(downbeat_jump_weight) > 0.0
    )
    has_hold_w = _has_hold_boundary_weights(
        hold_start_weight, hold_end_weight, hold_active_weight
    )
    if loss_norms is None:
        norms, tok_w_cpu = _prepare_batch_loss_norms(
            batch,
            stream_entry_jump_weight=stream_entry_jump_weight,
            downbeat_jump_weight=downbeat_jump_weight,
            hold_start_weight=hold_start_weight,
            hold_end_weight=hold_end_weight,
            hold_active_weight=hold_active_weight,
        )
    else:
        norms = loss_norms
        tok_w_cpu = tok_w_override
    rhythm = batch["rhythm"].to(device, non_blocking=True)
    feat_dtype = amp_dtype if rhythm.is_cuda else rhythm.dtype
    muq = batch["muq"].to(device, non_blocking=True).to(dtype=feat_dtype)
    stems = (
        batch["stems"].to(device, non_blocking=True).to(dtype=feat_dtype)
        if use_stems48
        else None
    )
    accomp_hpss = (
        batch["accomp_hpss"].to(device, non_blocking=True).to(dtype=feat_dtype)
        if use_accomp_hpss48
        else None
    )
    spectral = (
        batch["spectral"].to(device, non_blocking=True).to(dtype=feat_dtype)
        if use_spectral48_44k
        else None
    )
    kind = batch["kind"].to(device, non_blocking=True)
    hact = batch["hold_active"].to(device, non_blocking=True)
    is_jmp = batch["is_jump"].to(device, non_blocking=True)
    valid = batch["valid_mask"].to(device, non_blocking=True)
    tok_w = (
        tok_w_cpu.to(device, dtype=torch.float32, non_blocking=True)
        if tok_w_cpu is not None
        else None
    )
    jump_w: torch.Tensor | None = None
    if has_jump_w:
        jump_w = (
            tok_w
            if not has_hold_w
            else kpa.compute_jump_context_weights(
                rhythm,
                is_jmp,
                stream_entry_jump_weight=stream_entry_jump_weight,
                downbeat_jump_weight=downbeat_jump_weight,
            )
        )
    hold_w: torch.Tensor | None = None
    if has_hold_w:
        hold_w = (
            tok_w
            if not has_jump_w
            else kpa.compute_hold_boundary_weights(
                kind,
                hact,
                hold_start_weight=hold_start_weight,
                hold_end_weight=hold_end_weight,
                hold_active_weight=hold_active_weight,
            )
        )
    ha_denom = norms.ha_weight_sum if norms.ha_weight_sum > 0.0 else norms.valid_count
    kind_valid = kind >= 0
    hold_dur_t = (
        batch["hold_dur"].to(device, non_blocking=True)
        if (hold_dur_loss_weight > 0.0 and "hold_dur" in batch)
        else None
    )
    kd_tgt_t = (
        batch["kd_targets"].to(device, non_blocking=True)
        if (kd_loss_weight > 0.0 and "kd_targets" in batch)
        else None
    )
    kd_mask_t = (
        batch["kd_valid"].to(device, non_blocking=True) & valid
        if (kd_loss_weight > 0.0 and "kd_valid" in batch)
        else None
    )
    style_cond = (
        backbones.compute_batch_style_cond(kind, is_jmp, valid)
        if use_style_film
        else None
    )

    with torch.amp.autocast(
        device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"
    ):
        if rdrop_weight > 0.0:
            s2 = torch.cat([stems, stems], dim=0) if stems is not None else None
            hp2 = (
                torch.cat([accomp_hpss, accomp_hpss], dim=0)
                if accomp_hpss is not None
                else None
            )
            sp2 = (
                torch.cat([spectral, spectral], dim=0) if spectral is not None else None
            )
            extra_fwd_kw: dict[str, Any] = {}
            if use_accomp_hpss48:
                extra_fwd_kw["accomp_hpss"] = hp2
            if use_spectral48_44k:
                extra_fwd_kw["spectral"] = sp2
            if style_cond is not None:
                extra_fwd_kw["style_cond"] = torch.cat([style_cond, style_cond], dim=0)
            out2 = train_step_model(
                torch.cat([rhythm, rhythm], dim=0),
                torch.cat([muq, muq], dim=0),
                valid_mask=torch.cat([valid, valid], dim=0),
                stems=s2,
                **extra_fwd_kw,
            )
            k1, k2 = out2["kind_logits"].chunk(2, dim=0)
            h1, h2 = out2["hold_active_logits"].chunk(2, dim=0)
            j1, j2 = out2["is_jump_logits"].chunk(2, dim=0)
            if tok_w is not None:
                ce1 = fn.cross_entropy(
                    k1.reshape(-1, 4),
                    kind.reshape(-1),
                    ignore_index=-100,
                    reduction="none",
                ).reshape_as(kind)
                ce2 = fn.cross_entropy(
                    k2.reshape(-1, 4),
                    kind.reshape(-1),
                    ignore_index=-100,
                    reduction="none",
                ).reshape_as(kind)
                ce = 0.5 * (
                    _weighted_masked_sum_norm(
                        ce1, tok_w, kind_valid, norms.kind_weight_sum
                    )
                    + _weighted_masked_sum_norm(
                        ce2, tok_w, kind_valid, norms.kind_weight_sum
                    )
                )
            else:
                ce = (
                    0.5
                    * (
                        fn.cross_entropy(
                            k1.reshape(-1, 4),
                            kind.reshape(-1),
                            ignore_index=-100,
                            reduction="sum",
                        )
                        + fn.cross_entropy(
                            k2.reshape(-1, 4),
                            kind.reshape(-1),
                            ignore_index=-100,
                            reduction="sum",
                        )
                    )
                    / norms.kind_valid_count
                )
            if jump_w is not None:
                j_l1 = fn.binary_cross_entropy_with_logits(j1, is_jmp, reduction="none")
                j_l2 = fn.binary_cross_entropy_with_logits(j2, is_jmp, reduction="none")
                jmp_loss = 0.5 * (
                    _weighted_masked_sum_norm(
                        j_l1, jump_w, valid, norms.valid_weight_sum
                    )
                    + _weighted_masked_sum_norm(
                        j_l2, jump_w, valid, norms.valid_weight_sum
                    )
                )
            else:
                jmp_loss = (
                    0.5
                    * (
                        fn.binary_cross_entropy_with_logits(
                            j1[valid], is_jmp[valid], reduction="sum"
                        )
                        + fn.binary_cross_entropy_with_logits(
                            j2[valid], is_jmp[valid], reduction="sum"
                        )
                    )
                    / norms.valid_count
                )
            if hold_w is not None:
                h_l1 = fn.binary_cross_entropy_with_logits(h1, hact, reduction="none")
                h_l2 = fn.binary_cross_entropy_with_logits(h2, hact, reduction="none")
                ha_loss = 0.5 * (
                    _weighted_masked_sum_norm(h_l1, hold_w, valid, ha_denom)
                    + _weighted_masked_sum_norm(h_l2, hold_w, valid, ha_denom)
                )
            else:
                ha_loss = (
                    0.5
                    * (
                        fn.binary_cross_entropy_with_logits(
                            h1[valid], hact[valid], reduction="sum"
                        )
                        + fn.binary_cross_entropy_with_logits(
                            h2[valid], hact[valid], reduction="sum"
                        )
                    )
                    / norms.valid_count
                )
            lp1, lp2 = (
                fn.log_softmax(k1.float(), dim=-1),
                fn.log_softmax(k2.float(), dim=-1),
            )
            kl = 0.5 * (
                fn.kl_div(lp1, lp2.exp(), reduction="none").sum(dim=-1)
                + fn.kl_div(lp2, lp1.exp(), reduction="none").sum(dim=-1)
            )
            loss = (
                ce
                + rdrop_weight * (kl[valid].sum() / norms.valid_count)
                + hact_weight * ha_loss
                + jump_weight * jmp_loss
            )
            if chart_rate_weight > 0.0 and "chart_rate_logits" in out2:
                cr1, cr2 = out2["chart_rate_logits"].chunk(2, dim=0)
                cr_loss = 0.5 * (
                    _compute_chart_rate_loss(
                        cr1, is_jmp, kind, valid, chart_count=norms.chart_count
                    )
                    + _compute_chart_rate_loss(
                        cr2, is_jmp, kind, valid, chart_count=norms.chart_count
                    )
                )
                loss = loss + chart_rate_weight * cr_loss
            if hold_dur_t is not None and "hold_dur_logits" in out2:
                hd1, hd2 = out2["hold_dur_logits"].chunk(2, dim=0)
                n_b = int(hd1.shape[-1])
                hd_loss = (
                    0.5
                    * (
                        fn.cross_entropy(
                            hd1.reshape(-1, n_b),
                            hold_dur_t.reshape(-1),
                            ignore_index=-100,
                            reduction="sum",
                        )
                        + fn.cross_entropy(
                            hd2.reshape(-1, n_b),
                            hold_dur_t.reshape(-1),
                            ignore_index=-100,
                            reduction="sum",
                        )
                    )
                    / norms.hold_dur_valid_count
                )
                loss = loss + hold_dur_loss_weight * hd_loss
            if kd_tgt_t is not None and kd_mask_t is not None:
                kd_loss = 0.5 * (
                    kpe.compute_kd_kl_loss(
                        k1,
                        kd_tgt_t,
                        kd_mask_t,
                        temperature=kd_temperature,
                        teacher_is_logits=kd_teacher_is_logits,
                        denom=norms.kd_valid_count,
                    )
                    + kpe.compute_kd_kl_loss(
                        k2,
                        kd_tgt_t,
                        kd_mask_t,
                        temperature=kd_temperature,
                        teacher_is_logits=kd_teacher_is_logits,
                        denom=norms.kd_valid_count,
                    )
                )
                loss = loss + kd_loss_weight * kd_loss
        else:
            extra_fwd_kw = {}
            if use_accomp_hpss48:
                extra_fwd_kw["accomp_hpss"] = accomp_hpss
            if use_spectral48_44k:
                extra_fwd_kw["spectral"] = spectral
            if style_cond is not None:
                extra_fwd_kw["style_cond"] = style_cond
            out = train_step_model(
                rhythm,
                muq,
                valid_mask=valid,
                stems=stems,
                **extra_fwd_kw,
            )
            if tok_w is not None:
                ce_tok = fn.cross_entropy(
                    out["kind_logits"].reshape(-1, 4),
                    kind.reshape(-1),
                    ignore_index=-100,
                    reduction="none",
                ).reshape_as(kind)
                ce = _weighted_masked_sum_norm(
                    ce_tok, tok_w, kind_valid, norms.kind_weight_sum
                )
            else:
                ce = (
                    fn.cross_entropy(
                        out["kind_logits"].reshape(-1, 4),
                        kind.reshape(-1),
                        ignore_index=-100,
                        reduction="sum",
                    )
                    / norms.kind_valid_count
                )
            if jump_w is not None:
                j_tok = fn.binary_cross_entropy_with_logits(
                    out["is_jump_logits"], is_jmp, reduction="none"
                )
                jmp_loss = _weighted_masked_sum_norm(
                    j_tok, jump_w, valid, norms.valid_weight_sum
                )
            else:
                jmp_loss = (
                    fn.binary_cross_entropy_with_logits(
                        out["is_jump_logits"][valid], is_jmp[valid], reduction="sum"
                    )
                    / norms.valid_count
                )
            if hold_w is not None:
                h_tok = fn.binary_cross_entropy_with_logits(
                    out["hold_active_logits"], hact, reduction="none"
                )
                ha_loss = _weighted_masked_sum_norm(h_tok, hold_w, valid, ha_denom)
            else:
                ha_loss = (
                    fn.binary_cross_entropy_with_logits(
                        out["hold_active_logits"][valid], hact[valid], reduction="sum"
                    )
                    / norms.valid_count
                )
            loss = ce + hact_weight * ha_loss + jump_weight * jmp_loss
            if chart_rate_weight > 0.0 and "chart_rate_logits" in out:
                loss = loss + chart_rate_weight * _compute_chart_rate_loss(
                    out["chart_rate_logits"],
                    is_jmp,
                    kind,
                    valid,
                    chart_count=norms.chart_count,
                )
            if hold_dur_t is not None and "hold_dur_logits" in out:
                hd_logits = out["hold_dur_logits"]
                n_b = int(hd_logits.shape[-1])
                hd_loss = (
                    fn.cross_entropy(
                        hd_logits.reshape(-1, n_b),
                        hold_dur_t.reshape(-1),
                        ignore_index=-100,
                        reduction="sum",
                    )
                    / norms.hold_dur_valid_count
                )
                loss = loss + hold_dur_loss_weight * hd_loss
            if kd_tgt_t is not None and kd_mask_t is not None:
                loss = loss + kd_loss_weight * kpe.compute_kd_kl_loss(
                    out["kind_logits"],
                    kd_tgt_t,
                    kd_mask_t,
                    temperature=kd_temperature,
                    teacher_is_logits=kd_teacher_is_logits,
                    denom=norms.kd_valid_count,
                )
    return loss, ce


def _maybe_preload_train_pool(
    pool: kpf.Stage2AChartPool,
    use_stems48: bool,
    *,
    use_accomp_hpss48: bool = False,
    use_spectral48_44k: bool = False,
    pool_bytes: int = 0,
) -> bool:
    """Return True if ``pool`` was preloaded into RAM with ``>= 8 GiB`` headroom."""
    try:
        mem_avail_gb = 0.0
        with pathlib.Path("/proc/meminfo").open(encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    mem_avail_gb = float(line.split()[1]) / (1024.0 * 1024.0)
                    break
        pool_gb = float(pool_bytes) / float(1024**3) if pool_bytes > 0 else 0.0
        min_needed_gb = max(20.0, pool_gb + 8.0)
        if mem_avail_gb >= min_needed_gb:
            t_ram = time.perf_counter()
            pool.rhythm = np.array(pool.rhythm, copy=True)
            pool.muq_unique = np.array(pool.muq_unique, copy=True)
            pool.muq_row_idx = np.array(pool.muq_row_idx, copy=True)
            if use_stems48:
                pool.stems = np.array(pool.stems, copy=True)
            if use_accomp_hpss48 and pool.accomp_hpss is not None:
                pool.accomp_hpss = np.array(pool.accomp_hpss, copy=True)
            if use_spectral48_44k and pool.spectral is not None:
                pool.spectral = np.array(pool.spectral, copy=True)
            print(
                f"[stage2a] preloaded train pool into RAM ({mem_avail_gb:.1f} GiB avail, "
                f"{time.perf_counter() - t_ram:.1f}s)",
                flush=True,
            )
            return True
    except OSError:
        pass
    return False


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for Stage-2A Note-Kind Planner training."""
    parser = argparse.ArgumentParser(
        description="Train Stage-2A Bidirectional Note-Kind Planner."
    )
    parser.add_argument(
        "--config",
        default="",
        help="Stage-2 dataset config JSON (sets --base_config) or planner JSON.",
    )
    parser.add_argument("--base_config", default=DEFAULT_BASE_CONFIG)
    parser.add_argument(
        "--pool_dir",
        default=str(pathlib.Path.home() / ".cache/stepcovnet/stage2a_pool"),
    )
    parser.add_argument(
        "--output_dir", "--model_output_dir", dest="output_dir", required=True
    )
    parser.add_argument("--use_stems48", action="store_true")
    parser.add_argument("--use_accomp_hpss48", action="store_true")
    parser.add_argument("--use_spectral48_44k", action="store_true")
    parser.add_argument("--use_chart_rate_head", action="store_true")
    parser.add_argument("--drop_raw_meter", action="store_true")
    parser.add_argument("--use_pack_invariant_rhythm", action="store_true")
    parser.add_argument("--causal", action="store_true")
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--n_layers", type=int, default=6)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--audio_dropout", type=float, default=0.25)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument(
        "--grad_accum",
        type=int,
        default=1,
        help="Microbatches per effective batch step (auto-raised on <=10 GiB CUDA).",
    )
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--weight_decay", type=float, default=0.02)
    parser.add_argument("--warmup_epochs", type=int, default=2)
    parser.add_argument(
        "--early_stopping_patience",
        "--early_stop_patience",
        dest="early_stopping_patience",
        type=int,
        default=0,
        help="Stop after N post-warmup epochs without val_nll improvement (0 disables).",
    )
    parser.add_argument(
        "--early_stopping_min_delta",
        "--early_stop_min_delta",
        dest="early_stopping_min_delta",
        type=float,
        default=5e-4,
        help="Minimum val_nll drop required to reset early-stopping patience.",
    )
    parser.add_argument(
        "--early_stopping_min_epochs",
        "--early_stop_min_epochs",
        dest="early_stopping_min_epochs",
        type=int,
        default=0,
        help="Minimum completed epochs before early stopping may trigger (0 disables).",
    )
    parser.add_argument("--rdrop_weight", type=float, default=0.3)
    parser.add_argument("--hact_weight", type=float, default=0.4)
    parser.add_argument("--jump_weight", type=float, default=0.2)
    parser.add_argument("--chart_rate_weight", type=float, default=0.0)
    parser.add_argument("--s1_grid_drop_prob", type=float, default=0.0)
    parser.add_argument("--s1_grid_insert_prob", type=float, default=0.0)
    parser.add_argument("--s1_dt_jitter_sec", type=float, default=0.0)
    parser.add_argument("--stream_entry_jump_weight", type=float, default=0.0)
    parser.add_argument("--downbeat_jump_weight", type=float, default=0.0)
    parser.add_argument(
        "--arch",
        default="conformer",
        choices=backbones.SUPPORTED_ARCHS,
        help="Sequence backbone family ('conformer' or 'bi_deltanet').",
    )
    parser.add_argument(
        "--source_max_weight_frac",
        default="",
        help="Optional JSON mapping of corpus name to max sampling weight fraction.",
    )
    parser.add_argument("--kd_teacher_probs_path", default="")
    parser.add_argument("--kd_loss_weight", type=float, default=0.0)
    parser.add_argument("--kd_temperature", type=float, default=1.0)
    parser.add_argument("--hold_start_weight", type=float, default=1.0)
    parser.add_argument("--hold_end_weight", type=float, default=1.0)
    parser.add_argument("--hold_active_weight", type=float, default=1.0)
    parser.add_argument("--use_style_film", action="store_true")
    parser.add_argument("--style_cond_dropout_prob", type=float, default=0.0)
    parser.add_argument("--use_hold_dur_head", action="store_true")
    parser.add_argument("--hold_dur_loss_weight", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--compile", action="store_true")
    return parser


def main(argv: cabc.Sequence[str] | None = None) -> int:
    """Train and evaluate Stage-2A Bidirectional Note-Kind Planner."""
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", default="")
    pre_args, _ = pre_parser.parse_known_args(argv)
    parser = build_parser()
    if pre_args.config:
        cfg_blob = json.loads(pathlib.Path(pre_args.config).read_text(encoding="utf-8"))
        if "dataset" in cfg_blob and "model" in cfg_blob:
            parser.set_defaults(base_config=pre_args.config)
        else:
            key_aliases = {
                "early_stop_patience": "early_stopping_patience",
                "early_stop_min_delta": "early_stopping_min_delta",
                "early_stop_min_epochs": "early_stopping_min_epochs",
            }
            valid_dests = {act.dest for act in parser._actions}
            overrides: dict[str, Any] = {}
            for k, v in cfg_blob.items():
                key_s = str(k)
                target_k = key_aliases.get(key_s, key_s)
                if target_k in valid_dests:
                    overrides[target_k] = v
            parser.set_defaults(**overrides)
    args = parser.parse_args(argv)
    kpa.validate_s2a_aug_params(
        s1_grid_drop_prob=float(args.s1_grid_drop_prob),
        s1_grid_insert_prob=float(args.s1_grid_insert_prob),
        s1_dt_jitter_sec=float(args.s1_dt_jitter_sec),
        stream_entry_jump_weight=float(args.stream_entry_jump_weight),
        downbeat_jump_weight=float(args.downbeat_jump_weight),
    )
    kpa.validate_hold_loss_weights(
        hold_start_weight=float(args.hold_start_weight),
        hold_end_weight=float(args.hold_end_weight),
        hold_active_weight=float(args.hold_active_weight),
    )
    arch = backbones.validate_arch(str(args.arch))
    style_drop_p = backbones.validate_style_cond_dropout_prob(
        float(args.style_cond_dropout_prob)
    )
    if arch == "bi_deltanet" and bool(args.causal):
        raise ValueError("arch='bi_deltanet' requires causal=False")
    source_caps = kpe.parse_source_max_weight_frac_arg(args.source_max_weight_frac)
    kpe.validate_kd_params(
        kd_teacher_probs_path=str(args.kd_teacher_probs_path),
        kd_loss_weight=float(args.kd_loss_weight),
        kd_temperature=float(args.kd_temperature),
    )
    hold_dur_w = float(args.hold_dur_loss_weight)
    if not math.isfinite(hold_dur_w) or hold_dur_w < 0.0:
        raise ValueError(
            "hold_dur_loss_weight must be finite and >= 0.0, "
            f"got {args.hold_dur_loss_weight!r}"
        )
    chart_rate_w = float(args.chart_rate_weight)
    if not math.isfinite(chart_rate_w) or chart_rate_w < 0.0:
        raise ValueError(
            f"chart_rate_weight must be finite and >= 0.0, got {args.chart_rate_weight!r}"
        )
    early_stop_patience = int(args.early_stopping_patience)
    if early_stop_patience < 0:
        raise ValueError(
            "early_stopping_patience must be >= 0, "
            f"got {args.early_stopping_patience!r}"
        )
    early_stop_min_delta = float(args.early_stopping_min_delta)
    if not math.isfinite(early_stop_min_delta) or early_stop_min_delta < 0.0:
        raise ValueError(
            "early_stopping_min_delta must be finite and >= 0.0, "
            f"got {args.early_stopping_min_delta!r}"
        )
    early_stop_min_epochs = int(args.early_stopping_min_epochs)
    if early_stop_min_epochs < 0:
        raise ValueError(
            "early_stopping_min_epochs must be >= 0, "
            f"got {args.early_stopping_min_epochs!r}"
        )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    grad_accum, micro_bs = _resolve_grad_accum(
        args.batch_size,
        args.grad_accum,
        device,
        rdrop_weight=float(args.rdrop_weight),
    )
    args.grad_accum = grad_accum
    cc_major = torch.cuda.get_device_capability(0)[0] if device.type == "cuda" else 0
    amp_dtype = (
        torch.bfloat16 if (device.type == "cuda" and cc_major >= 8) else torch.float16
    )

    exp_cfg = s2_cfg.SelectionExperimentConfig.from_dict(
        json.loads(pathlib.Path(args.base_config).read_text(encoding="utf-8"))
    )
    t0 = time.perf_counter()
    train_charts = s2_loader.load_selection_split(exp_cfg.dataset, split="train")
    val_charts = s2_loader.load_selection_split(exp_cfg.dataset, split="val")
    full_ap_ds = copy.deepcopy(exp_cfg.dataset)
    full_ap_ds.extra_sources = (
        (
            "data/literature_fraxtil_orig/training_index_standard.json",
            "data/literature_fraxtil_orig",
        ),
    )
    full_ap_ds.exclude_normalized_ids = ()
    val_allpad_104 = s2_loader.load_selection_split(full_ap_ds, split="val")

    use_hpss = bool(args.use_accomp_hpss48)
    use_spec = bool(args.use_spectral48_44k)
    drop_meter = bool(args.drop_raw_meter)
    use_pack_inv = bool(args.use_pack_invariant_rhythm)
    use_chart_rate = bool(args.use_chart_rate_head)
    use_style_film = bool(args.use_style_film or style_drop_p > 0.0)
    use_hold_dur = bool(args.use_hold_dur_head or hold_dur_w > 0.0)
    kd_loss_w = float(args.kd_loss_weight)
    kd_temp = float(args.kd_temperature)

    pool_extra_kw: dict[str, Any] = {}
    if use_hpss or use_spec or drop_meter or use_pack_inv:
        pool_extra_kw = {
            "include_accomp_hpss48": use_hpss,
            "include_spectral48_44k": use_spec,
            "drop_raw_meter": drop_meter,
            "use_pack_invariant_rhythm": use_pack_inv,
        }
    train_pool = kpf.build_or_load_chart_pool(
        train_charts,
        cache_root=args.pool_dir,
        split_tag="train_mg_clean",
        **pool_extra_kw,
    )
    kd_targets: kpe.TeacherKDTargets | None = None
    if kd_loss_w > 0.0:
        kd_targets = kpe.load_kd_teacher_targets(
            args.kd_teacher_probs_path,
            expected_steps=int(train_pool.kind.shape[0]),
            pool_charts=train_pool.charts,
        )
    sample_weights: np.ndarray | None = (
        kpe.compute_source_max_weight_caps(train_pool.charts, source_caps)
        if source_caps
        else None
    )
    train_pool_bytes = _estimate_pool_bytes(
        train_pool,
        use_stems48=bool(args.use_stems48),
        use_accomp_hpss48=use_hpss,
        use_spectral48_44k=use_spec,
    )
    pool_preloaded = _maybe_preload_train_pool(
        train_pool,
        bool(args.use_stems48),
        use_accomp_hpss48=use_hpss,
        use_spectral48_44k=use_spec,
        pool_bytes=train_pool_bytes,
    )
    shard_budget_bytes = 0 if pool_preloaded else _CONSTRAINED_RAM_SHARD_BYTES
    val_pool = kpf.build_or_load_chart_pool(
        val_charts,
        cache_root=args.pool_dir,
        split_tag="val_228v",
        **pool_extra_kw,
    )
    val_ap104_pool = kpf.build_or_load_chart_pool(
        val_allpad_104,
        cache_root=args.pool_dir,
        split_tag="val_allpad_104",
        **pool_extra_kw,
    )
    print(
        f"[stage2a] pools ready in {time.perf_counter() - t0:.1f}s: "
        f"train={len(train_pool)} val_228v={len(val_pool)} val_allpad104={len(val_ap104_pool)}",
        flush=True,
    )

    model_cfg = kp.KindPlannerConfig(
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dropout=args.dropout,
        audio_dropout=args.audio_dropout,
        use_stems48=bool(args.use_stems48),
        use_accomp_hpss48=use_hpss,
        use_spectral48_44k=use_spec,
        use_chart_rate_head=use_chart_rate,
        drop_raw_meter=drop_meter,
        use_pack_invariant_rhythm=use_pack_inv,
        rhythm_dim=kpf.rhythm_feature_dim(use_pack_inv),
        causal=bool(args.causal),
        arch=arch,
        use_style_film=use_style_film,
        style_cond_dropout_prob=style_drop_p,
        use_hold_dur_head=use_hold_dur,
        hold_dur_num_buckets=hold_duration.HOLD_DUR_NUM_BUCKETS,
    )
    model = kp.BidirectionalNoteKindPlanner(model_cfg).to(device)
    ema_model = copy.deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())
    gpu_name = (
        torch.cuda.get_device_name(0).replace(" ", "_")
        if device.type == "cuda"
        else "cpu"
    )
    arch_tag = (
        "causal_conformer"
        if (arch == "conformer" and args.causal)
        else ("bi_conformer" if arch == "conformer" else arch)
    )
    print(
        f"[stage2a] model={arch_tag} stems48={args.use_stems48} hpss48={use_hpss} "
        f"spec48={use_spec} nometer={drop_meter} packinv={use_pack_inv} "
        f"ratehead={use_chart_rate} style_film={use_style_film} "
        f"hdur={use_hold_dur} kd_w={kd_loss_w:g} params={n_params:,} "
        f"d={args.d_model} L={args.n_layers} device={device} amp={amp_dtype}",
        flush=True,
    )
    if args.compile and device.type == "cuda" and not pool_preloaded:
        inductor_cfg: Any = torch._inductor
        inductor_cfg.config.compile_threads = min(
            _CONSTRAINED_RAM_COMPILE_THREADS,
            max(1, int(os.cpu_count() or 1)),
        )
    if args.compile and device.type == "cuda":
        trainers_compile.prewarm_deltanet_fla_for_compile(
            model, device, amp_dtype=amp_dtype
        )
        train_step_model: Any = torch.compile(model, dynamic=True)
    else:
        train_step_model = model

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.98),
    )
    scaler = torch.amp.GradScaler(
        device.type, enabled=(device.type == "cuda" and amp_dtype == torch.float16)
    )

    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(
        json.dumps(
            {"args": vars(args), "model_cfg": dataclasses.asdict(model_cfg)}, indent=2
        )
        + "\n",
        encoding="utf-8",
    )

    rng = np.random.default_rng(args.seed)
    steps_per_ep = len(
        _build_length_sorted_batches(
            train_pool,
            args.batch_size,
            np.random.default_rng(args.seed),
            max_shard_bytes=shard_budget_bytes,
            pool_bytes=train_pool_bytes,
        )
    )
    total_steps = max(1, steps_per_ep * args.epochs)
    warmup_steps = steps_per_ep * args.warmup_epochs
    global_step = 0
    best_val_nll = float("inf")
    best_val_nll_ep = 0
    best_val_kind = 0.0
    es_best_nll = float("inf")
    es_bad_epochs = 0
    stopped_epoch = int(args.epochs)
    early_stopped = False

    print(
        f"[perf-meta] stage=stage2a device={device.type} gpu_name={gpu_name} "
        f"amp={'bf16' if amp_dtype == torch.bfloat16 else 'fp16'} "
        f"compile={str(bool(args.compile)).lower()} batch_size={args.batch_size} "
        f"grad_accum={grad_accum} micro_bs={micro_bs} "
        f"steps_per_epoch={steps_per_ep} params={n_params}",
        flush=True,
    )

    def _fetch_batch(b_idx: list[int], seed_i: int) -> dict[str, torch.Tensor]:
        out_b = _collate_charts(
            train_pool,
            b_idx,
            use_stems48=bool(args.use_stems48),
            use_accomp_hpss48=use_hpss,
            use_spectral48_44k=use_spec,
            training=True,
            rng=np.random.default_rng(seed_i),
            s1_grid_drop_prob=float(args.s1_grid_drop_prob),
            s1_grid_insert_prob=float(args.s1_grid_insert_prob),
            s1_dt_jitter_sec=float(args.s1_dt_jitter_sec),
            include_hold_dur=bool(hold_dur_w > 0.0),
            kd_targets=kd_targets,
        )
        if device.type == "cuda" and pool_preloaded:
            out_b = {k: v.pin_memory() for k, v in out_b.items()}
        return out_b

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        batches = _build_length_sorted_batches(
            train_pool,
            args.batch_size,
            rng,
            max_shard_bytes=shard_budget_bytes,
            pool_bytes=train_pool_bytes,
            sample_weights=sample_weights,
        )
        model.train()
        data_s = 0.0
        loss_sum_t = torch.zeros((), device=device, dtype=torch.float32)
        n_batches = 0
        lr_now = float(args.lr)
        batch_seeds = rng.integers(0, 2**31 - 1, size=len(batches)).tolist()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as prefetch_ex:
            fut_queue = [
                prefetch_ex.submit(_fetch_batch, batches[i], batch_seeds[i])
                for i in range(min(6, len(batches)))
            ]
            next_submit = len(fut_queue)
            for _ in range(len(batches)):
                t_d0 = time.perf_counter()
                batch = fut_queue.pop(0).result()
                if next_submit < len(batches):
                    fut_queue.append(
                        prefetch_ex.submit(
                            _fetch_batch, batches[next_submit], batch_seeds[next_submit]
                        )
                    )
                    next_submit += 1
                data_s += time.perf_counter() - t_d0

                global_step += 1
                if global_step <= warmup_steps:
                    lr_now = args.lr * (global_step / max(warmup_steps, 1))
                else:
                    prog = min(
                        1.0,
                        max(
                            0.0,
                            (global_step - warmup_steps)
                            / max(total_steps - warmup_steps, 1),
                        ),
                    )
                    lr_now = 5e-6 + 0.5 * (args.lr - 5e-6) * (
                        1.0 + math.cos(math.pi * prog)
                    )
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now

                optimizer.zero_grad(set_to_none=True)
                loss_norms, tok_w_all = _prepare_batch_loss_norms(
                    batch,
                    stream_entry_jump_weight=float(args.stream_entry_jump_weight),
                    downbeat_jump_weight=float(args.downbeat_jump_weight),
                    hold_start_weight=float(args.hold_start_weight),
                    hold_end_weight=float(args.hold_end_weight),
                    hold_active_weight=float(args.hold_active_weight),
                )
                bsz_now = int(batch["valid_mask"].shape[0])
                seq_len_now = int(batch["valid_mask"].shape[1])
                eff_micro_bs = _resolve_length_aware_micro_bs(
                    micro_bs, bsz_now, seq_len_now
                )
                batch_ce = torch.zeros((), device=device, dtype=torch.float32)
                for m_start in range(0, bsz_now, eff_micro_bs):
                    m_end = min(m_start + eff_micro_bs, bsz_now)
                    micro_batch = (
                        batch
                        if (m_start == 0 and m_end == bsz_now)
                        else {k: v[m_start:m_end] for k, v in batch.items()}
                    )
                    micro_tok_w = (
                        tok_w_all[m_start:m_end] if tok_w_all is not None else None
                    )
                    loss, ce = _compute_batch_loss(
                        train_step_model,
                        micro_batch,
                        device=device,
                        use_stems48=bool(args.use_stems48),
                        use_accomp_hpss48=use_hpss,
                        use_spectral48_44k=use_spec,
                        amp_dtype=amp_dtype,
                        rdrop_weight=float(args.rdrop_weight),
                        hact_weight=float(args.hact_weight),
                        jump_weight=float(args.jump_weight),
                        chart_rate_weight=float(args.chart_rate_weight),
                        stream_entry_jump_weight=float(args.stream_entry_jump_weight),
                        downbeat_jump_weight=float(args.downbeat_jump_weight),
                        hold_start_weight=float(args.hold_start_weight),
                        hold_end_weight=float(args.hold_end_weight),
                        hold_active_weight=float(args.hold_active_weight),
                        kd_loss_weight=kd_loss_w,
                        kd_temperature=kd_temp,
                        kd_teacher_is_logits=(
                            bool(kd_targets.is_logits)
                            if kd_targets is not None
                            else False
                        ),
                        hold_dur_loss_weight=hold_dur_w,
                        use_style_film=use_style_film,
                        loss_norms=loss_norms,
                        tok_w_override=micro_tok_w,
                    )
                    scaler.scale(loss).backward()
                    batch_ce.add_(ce.detach())
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()

                with torch.no_grad():
                    for p_ema, p_cur in zip(
                        ema_model.parameters(), model.parameters(), strict=True
                    ):
                        p_ema.mul_(0.992).add_(p_cur, alpha=0.008)
                loss_sum_t.add_(batch_ce)
                n_batches += 1

        if device.type == "cuda":
            torch.cuda.synchronize()
        gpu_s = max(0.0, (time.perf_counter() - ep_t0) - data_s)
        loss_sum = float(loss_sum_t.item())
        t_v0 = time.perf_counter()
        val_m = evaluate_pool(
            ema_model,
            val_pool,
            device=device,
            use_stems48=bool(args.use_stems48),
            use_accomp_hpss48=use_hpss,
            use_spectral48_44k=use_spec,
            amp_dtype=amp_dtype,
        )
        val_s = time.perf_counter() - t_v0
        ep_s = time.perf_counter() - ep_t0
        v_all, v_ap, v_mg = val_m["all"], val_m["allpad"], val_m["id_mg"]
        print(
            f"[ep {ep:03d}/{args.epochs:03d}] tr_ce={loss_sum / max(n_batches, 1):.4f} "
            f"val_nll={v_all['nll']:.4f} kind={v_all['kind_acc']:.4f} "
            f"ap_kind={v_ap['kind_acc']:.4f} ap_hf1={v_ap['hold_start_f1']:.4f} ap_jf1={v_ap['jump_f1']:.4f} "
            f"mg_kind={v_mg['kind_acc']:.4f} mg_hf1={v_mg['hold_start_f1']:.4f} mg_jf1={v_mg['jump_f1']:.4f} "
            f"lr={lr_now:.2e} ({ep_s:.1f}s data={data_s:.1f}s gpu={gpu_s:.1f}s val={val_s:.1f}s)",
            flush=True,
        )
        if ep == 2:
            print(
                f"[perf-steady] ep=2 gpu_s={gpu_s:.2f} steps={n_batches} "
                f"ms_per_step={1000.0 * gpu_s / max(n_batches, 1):.1f} "
                f"samples_per_s={len(train_pool) / max(gpu_s, 1e-6):.1f}",
                flush=True,
            )
        payload = {
            "model_state_dict": ema_model.state_dict(),
            "model_cfg": dataclasses.asdict(model_cfg),
            "epoch": ep,
        }
        cur_nll = float(v_all["nll"])
        if cur_nll < best_val_nll:
            best_val_nll = cur_nll
            best_val_nll_ep = ep
            s2_factory.atomic_torch_save(payload, out_dir / "best_ema.pt")
        if v_all["kind_acc"] > best_val_kind:
            best_val_kind = v_all["kind_acc"]
            s2_factory.atomic_torch_save(payload, out_dir / "best_kind_ema.pt")
        if early_stop_patience > 0:
            if cur_nll < es_best_nll - early_stop_min_delta:
                es_best_nll = cur_nll
                es_bad_epochs = 0
            elif ep > int(args.warmup_epochs):
                es_bad_epochs += 1
                if ep >= early_stop_min_epochs and es_bad_epochs >= early_stop_patience:
                    stopped_epoch = ep
                    early_stopped = True
                    print(
                        f"[early-stop] stopping at ep {ep:03d}/{args.epochs:03d} "
                        f"(patience={early_stop_patience} min_delta={early_stop_min_delta:g}) "
                        f"best_ep={best_val_nll_ep} best_val_nll={best_val_nll:.4f}",
                        flush=True,
                    )
                    break

    ckpt = torch.load(out_dir / "best_ema.pt", map_location=device, weights_only=True)
    ema_model.load_state_dict(ckpt["model_state_dict"])
    final_228v = evaluate_pool(
        ema_model,
        val_pool,
        device=device,
        use_stems48=bool(args.use_stems48),
        use_accomp_hpss48=use_hpss,
        use_spectral48_44k=use_spec,
        amp_dtype=amp_dtype,
    )
    final_ap104 = evaluate_pool(
        ema_model,
        val_ap104_pool,
        device=device,
        use_stems48=bool(args.use_stems48),
        use_accomp_hpss48=use_hpss,
        use_spectral48_44k=use_spec,
        amp_dtype=amp_dtype,
    )
    summary = {
        "best_epoch": int(ckpt["epoch"]),
        "best_val_nll": best_val_nll,
        "best_val_kind": best_val_kind,
        "stopped_epoch": stopped_epoch,
        "early_stopped": early_stopped,
        "final_228v": final_228v,
        "final_allpad_104": final_ap104["all"],
        "final_id_mg_134": final_228v["id_mg"],
    }
    (out_dir / "val_metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[stage2a DONE] best_ep={ckpt['epoch']} | "
        f"AllPAD(40/104): Kind={final_ap104['all']['kind_acc']:.4f} HF1={final_ap104['all']['hold_start_f1']:.4f} "
        f"HEF1={final_ap104['all']['hold_end_f1']:.4f} JF1={final_ap104['all']['jump_f1']:.4f} | "
        f"ID_MG(29/134): Kind={final_228v['id_mg']['kind_acc']:.4f} HF1={final_228v['id_mg']['hold_start_f1']:.4f} "
        f"HEF1={final_228v['id_mg']['hold_end_f1']:.4f} JF1={final_228v['id_mg']['jump_f1']:.4f}",
        flush=True,
    )
    return 0


__all__ = ["DEFAULT_BASE_CONFIG", "build_parser", "evaluate_pool", "main"]
