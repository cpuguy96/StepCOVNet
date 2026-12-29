"""Train & evaluate Stage-2A Bidirectional Full-Song Note-Kind Planner."""

from __future__ import annotations

import argparse
import collections.abc as cabc
import concurrent.futures
import copy
import dataclasses
import json
import math
import pathlib
import random
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as fn

from stepcovnet.stage2 import config as s2_cfg
from stepcovnet.stage2 import kind_planner as kp
from stepcovnet.stage2.datasets import loader as s2_loader
from stepcovnet.stage2.kind_planner import aug as kpa
from stepcovnet.stage2.kind_planner import features as kpf

DEFAULT_BASE_CONFIG = "configs/stage2/k4_deltanet_muq_512d12l_hdur_phase3_aleatoric_kd_jumpdrop_multigenre_l4.json"
_LOW_VRAM_THRESHOLD_GIB = 10.0
_LOW_VRAM_MAX_MICRO_BATCH_SIZE = 4
_LOW_VRAM_MAX_RDROP_MICRO_BATCH_SIZE = 2


@dataclasses.dataclass(frozen=True)
class _BatchLossNorms:
    """Effective-batch loss denominators for exact gradient accumulation parity."""

    valid_count: float
    kind_valid_count: float
    chart_count: float
    kind_weight_sum: float
    valid_weight_sum: float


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


def _prepare_batch_loss_norms(
    batch: dict[str, torch.Tensor],
    *,
    stream_entry_jump_weight: float,
    downbeat_jump_weight: float,
) -> tuple[_BatchLossNorms, torch.Tensor | None]:
    """Return effective-batch loss denominators and optional jump token weights."""
    valid = batch["valid_mask"]
    kind_valid = batch["kind"] >= 0
    valid_count = max(float(valid.sum().item()), 1.0)
    kind_valid_count = max(float(kind_valid.sum().item()), 1.0)
    chart_count = max(float(valid.shape[0]), 1.0)
    if float(stream_entry_jump_weight) > 0.0 or float(downbeat_jump_weight) > 0.0:
        tok_w = kpa.compute_jump_context_weights(
            batch["rhythm"],
            batch["is_jump"],
            stream_entry_jump_weight=stream_entry_jump_weight,
            downbeat_jump_weight=downbeat_jump_weight,
        )
        kind_w_sum = max(
            float((tok_w * kind_valid.to(dtype=torch.float32)).sum().item()), 1.0
        )
        valid_w_sum = max(
            float((tok_w * valid.to(dtype=torch.float32)).sum().item()), 1.0
        )
        return (
            _BatchLossNorms(
                valid_count=valid_count,
                kind_valid_count=kind_valid_count,
                chart_count=chart_count,
                kind_weight_sum=kind_w_sum,
                valid_weight_sum=valid_w_sum,
            ),
            tok_w,
        )
    return (
        _BatchLossNorms(
            valid_count=valid_count,
            kind_valid_count=kind_valid_count,
            chart_count=chart_count,
            kind_weight_sum=kind_valid_count,
            valid_weight_sum=valid_count,
        ),
        None,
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
        m_row = pool.muq_unique[pool.muq_row_idx[s:e]]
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
) -> dict[str, dict[str, float]]:
    """Evaluate full-song raw argmax and Viterbi-legal decoded predictions by suite."""
    model.eval()
    by_suite: dict[str, dict[str, list[np.ndarray]]] = {}
    nll_sum = {"all": 0.0, "allpad": 0.0, "id_mg": 0.0}
    n_tok = {"all": 0, "allpad": 0, "id_mg": 0}
    cr_pred_jmp: dict[str, list[float]] = {}
    cr_gt_jmp: dict[str, list[float]] = {}
    cr_pred_hs: dict[str, list[float]] = {}
    cr_gt_hs: dict[str, list[float]] = {}

    for meta in pool.charts:
        n, off = meta.length, meta.offset
        rhythm = torch.from_numpy(np.array(pool.rhythm[off : off + n], copy=True))[
            None
        ].to(device)
        m_rows = pool.muq_row_idx[off : off + n]
        muq = torch.from_numpy(np.array(pool.muq_unique[m_rows], copy=True))[None].to(
            device
        )
        stems = (
            torch.from_numpy(np.array(pool.stems[off : off + n], copy=True))[None].to(
                device
            )
            if use_stems48
            else None
        )
        accomp_hpss = (
            torch.from_numpy(np.array(pool.accomp_hpss[off : off + n], copy=True))[
                None
            ].to(device)
            if (use_accomp_hpss48 and pool.accomp_hpss is not None)
            else None
        )
        spectral = (
            torch.from_numpy(np.array(pool.spectral[off : off + n], copy=True))[
                None
            ].to(device)
            if (use_spectral48_44k and pool.spectral is not None)
            else None
        )
        valid = torch.ones((1, n), dtype=torch.bool, device=device)

        with torch.amp.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"
        ):
            out = model(
                rhythm,
                muq.to(rhythm.dtype),
                valid_mask=valid,
                stems=stems.to(rhythm.dtype) if stems is not None else None,
                accomp_hpss=(
                    accomp_hpss.to(rhythm.dtype) if accomp_hpss is not None else None
                ),
                spectral=spectral.to(rhythm.dtype) if spectral is not None else None,
            )
        k_logits = out["kind_logits"][0].float().cpu().numpy()
        ha_logits = out["hold_active_logits"][0].float().cpu().numpy()
        gt_k = np.array(pool.kind[off : off + n], dtype=np.int64, copy=True)
        gt_jmp = np.array(pool.is_jump[off : off + n], dtype=bool, copy=True)
        cr_probs = (
            torch.sigmoid(out["chart_rate_logits"][0].float()).cpu().numpy()
            if "chart_rate_logits" in out
            else None
        )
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
) -> list[list[int]]:
    n = len(pool)
    keys = np.array(
        [pool.charts[i].length + float(rng.uniform(-64.0, 64.0)) for i in range(n)],
        dtype=np.float64,
    )
    order = np.argsort(keys).tolist()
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
    loss_norms: _BatchLossNorms | None = None,
    tok_w_override: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if loss_norms is None:
        norms, tok_w_cpu = _prepare_batch_loss_norms(
            batch,
            stream_entry_jump_weight=stream_entry_jump_weight,
            downbeat_jump_weight=downbeat_jump_weight,
        )
    else:
        norms = loss_norms
        tok_w_cpu = tok_w_override
    rhythm = batch["rhythm"].to(device, non_blocking=True)
    muq = batch["muq"].to(device, dtype=rhythm.dtype, non_blocking=True)
    stems = (
        batch["stems"].to(device, dtype=rhythm.dtype, non_blocking=True)
        if use_stems48
        else None
    )
    accomp_hpss = (
        batch["accomp_hpss"].to(device, dtype=rhythm.dtype, non_blocking=True)
        if use_accomp_hpss48
        else None
    )
    spectral = (
        batch["spectral"].to(device, dtype=rhythm.dtype, non_blocking=True)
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
    kind_valid = kind >= 0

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
            if use_accomp_hpss48 or use_spectral48_44k:
                extra_fwd_kw: dict[str, Any] = {}
                if use_accomp_hpss48:
                    extra_fwd_kw["accomp_hpss"] = hp2
                if use_spectral48_44k:
                    extra_fwd_kw["spectral"] = sp2
                out2 = train_step_model(
                    torch.cat([rhythm, rhythm], dim=0),
                    torch.cat([muq, muq], dim=0),
                    valid_mask=torch.cat([valid, valid], dim=0),
                    stems=s2,
                    **extra_fwd_kw,
                )
            else:
                out2 = train_step_model(
                    torch.cat([rhythm, rhythm], dim=0),
                    torch.cat([muq, muq], dim=0),
                    valid_mask=torch.cat([valid, valid], dim=0),
                    stems=s2,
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
                j_l1 = fn.binary_cross_entropy_with_logits(j1, is_jmp, reduction="none")
                j_l2 = fn.binary_cross_entropy_with_logits(j2, is_jmp, reduction="none")
                jmp_loss = 0.5 * (
                    _weighted_masked_sum_norm(
                        j_l1, tok_w, valid, norms.valid_weight_sum
                    )
                    + _weighted_masked_sum_norm(
                        j_l2, tok_w, valid, norms.valid_weight_sum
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
            lp1, lp2 = (
                fn.log_softmax(k1.float(), dim=-1),
                fn.log_softmax(k2.float(), dim=-1),
            )
            kl = 0.5 * (
                fn.kl_div(lp1, lp2.exp(), reduction="none").sum(dim=-1)
                + fn.kl_div(lp2, lp1.exp(), reduction="none").sum(dim=-1)
            )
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
        else:
            if use_accomp_hpss48 or use_spectral48_44k:
                extra_fwd_kw = {}
                if use_accomp_hpss48:
                    extra_fwd_kw["accomp_hpss"] = accomp_hpss
                if use_spectral48_44k:
                    extra_fwd_kw["spectral"] = spectral
                out = train_step_model(
                    rhythm,
                    muq,
                    valid_mask=valid,
                    stems=stems,
                    **extra_fwd_kw,
                )
            else:
                out = train_step_model(rhythm, muq, valid_mask=valid, stems=stems)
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
                j_tok = fn.binary_cross_entropy_with_logits(
                    out["is_jump_logits"], is_jmp, reduction="none"
                )
                jmp_loss = _weighted_masked_sum_norm(
                    j_tok, tok_w, valid, norms.valid_weight_sum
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
                jmp_loss = (
                    fn.binary_cross_entropy_with_logits(
                        out["is_jump_logits"][valid], is_jmp[valid], reduction="sum"
                    )
                    / norms.valid_count
                )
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
    return loss, ce


def _maybe_preload_train_pool(
    pool: kpf.Stage2AChartPool,
    use_stems48: bool,
    *,
    use_accomp_hpss48: bool = False,
    use_spectral48_44k: bool = False,
) -> None:
    try:
        mem_avail_gb = 0.0
        with pathlib.Path("/proc/meminfo").open(encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    mem_avail_gb = float(line.split()[1]) / (1024.0 * 1024.0)
                    break
        if mem_avail_gb >= 20.0:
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
    except OSError:
        pass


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
    _maybe_preload_train_pool(
        train_pool,
        bool(args.use_stems48),
        use_accomp_hpss48=use_hpss,
        use_spectral48_44k=use_spec,
    )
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
    )
    model = kp.BidirectionalNoteKindPlanner(model_cfg).to(device)
    ema_model = copy.deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())
    gpu_name = (
        torch.cuda.get_device_name(0).replace(" ", "_")
        if device.type == "cuda"
        else "cpu"
    )
    arch_tag = "causal_conformer" if args.causal else "bi_conformer"
    print(
        f"[stage2a] model={arch_tag} stems48={args.use_stems48} hpss48={use_hpss} "
        f"spec48={use_spec} nometer={drop_meter} packinv={use_pack_inv} "
        f"ratehead={use_chart_rate} params={n_params:,} "
        f"d={args.d_model} L={args.n_layers} device={device} amp={amp_dtype}",
        flush=True,
    )
    train_step_model: Any = (
        torch.compile(model, dynamic=True)
        if (args.compile and device.type == "cuda")
        else model
    )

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
    steps_per_ep = math.ceil(len(train_pool) / args.batch_size)
    total_steps = steps_per_ep * args.epochs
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
        )
        if device.type == "cuda":
            out_b = {k: v.pin_memory() for k, v in out_b.items()}
        return out_b

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        batches = _build_length_sorted_batches(train_pool, args.batch_size, rng)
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
                    prog = (global_step - warmup_steps) / max(
                        total_steps - warmup_steps, 1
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
                )
                bsz_now = int(batch["valid_mask"].shape[0])
                batch_ce = torch.zeros((), device=device, dtype=torch.float32)
                for m_start in range(0, bsz_now, micro_bs):
                    m_end = min(m_start + micro_bs, bsz_now)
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
            torch.save(payload, out_dir / "best_ema.pt")
        if v_all["kind_acc"] > best_val_kind:
            best_val_kind = v_all["kind_acc"]
            torch.save(payload, out_dir / "best_kind_ema.pt")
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
