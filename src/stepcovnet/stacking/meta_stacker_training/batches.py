"""Host and GPU padded mini-batch packing for meta-stacker training/validation."""

from __future__ import annotations

import collections.abc
from typing import Any

import numpy as np
import torch

from stepcovnet.selection import constants

__all__ = [
    "item_to_device_tensors",
    "pack_gpu_batches",
    "pack_meta_stacker_batches",
    "pack_val_batches",
]


def pack_meta_stacker_batches(
    items: collections.abc.Sequence[dict[str, Any]],
    *,
    top_k: int,
    f_cand: int,
    f_step: int,
    eff_bs: int,
    device: torch.device,
) -> list[tuple[torch.Tensor, ...]]:
    """Pack length-sorted chart items into padded mini-batch tensor tuples.

    Args:
        items: Sequence of per-chart feature/target dictionaries.
        top_k: Candidate slate size ``K``.
        f_cand: Candidate feature dimension.
        f_step: Step feature dimension.
        eff_bs: Mini-batch size in charts.
        device: Target PyTorch device.

    Returns:
        List of 8-tuples ``(base_k, cand, step, valid, base_full, top_idx, tgt, tw)``.
    """
    tr_sorted = sorted(items, key=lambda it: int(it["targets"].shape[0]))
    batches = [tr_sorted[i : i + eff_bs] for i in range(0, len(tr_sorted), eff_bs)]
    prebuilt: list[tuple[torch.Tensor, ...]] = []
    for grp in batches:
        bsz = len(grp)
        t_max = max(int(it["targets"].shape[0]) for it in grp)
        b_base_k = np.zeros((bsz, t_max, top_k), dtype=np.float32)
        b_cand = np.zeros((bsz, t_max, top_k, f_cand), dtype=np.float32)
        b_step = np.zeros((bsz, t_max, f_step), dtype=np.float32)
        b_valid = np.ones((bsz, t_max, top_k), dtype=bool)
        b_base_full = np.zeros(
            (bsz, t_max, constants.N_ARROW_CLASSES), dtype=np.float32
        )
        b_top_idx = np.zeros((bsz, t_max, top_k), dtype=np.int64)
        b_tgt = np.full((bsz, t_max), -100, dtype=np.int64)
        b_tw = np.ones((bsz, t_max), dtype=np.float32)
        for r_i, it in enumerate(grp):
            ln = int(it["targets"].shape[0])
            b_base_k[r_i, :ln] = it["base_lp_topk"]
            b_cand[r_i, :ln] = it["cand_xf"]
            b_step[r_i, :ln] = it["step_xf"]
            b_valid[r_i, :ln] = it["cand_valid"]
            b_base_full[r_i, :ln] = it["base_lp_full"]
            b_top_idx[r_i, :ln] = it["top_idx"]
            b_tgt[r_i, :ln] = it["targets"]
            if "traj_weights" in it:
                b_tw[r_i, :ln] = it["traj_weights"]
        prebuilt.append(
            (
                torch.from_numpy(b_base_k).to(device),
                torch.from_numpy(b_cand).to(device),
                torch.from_numpy(b_step).to(device),
                torch.from_numpy(b_valid).to(device),
                torch.from_numpy(b_base_full).to(device),
                torch.from_numpy(b_top_idx).to(device),
                torch.from_numpy(b_tgt).to(device),
                torch.from_numpy(b_tw).to(device),
            )
        )
    return prebuilt


def pack_gpu_batches(
    gpu_items: collections.abc.Sequence[dict[str, torch.Tensor]],
    *,
    top_k: int,
    f_cand: int,
    f_step: int,
    eff_bs: int,
    device: torch.device,
) -> list[tuple[torch.Tensor, ...]]:
    """Pack pre-staged ``device`` chart tensor dicts into padded mini-batch tuples."""
    tr_sorted = sorted(gpu_items, key=lambda it: int(it["targets"].shape[0]))
    batches = [tr_sorted[i : i + eff_bs] for i in range(0, len(tr_sorted), eff_bs)]
    prebuilt: list[tuple[torch.Tensor, ...]] = []
    for grp in batches:
        bsz = len(grp)
        t_max = max(int(it["targets"].shape[0]) for it in grp)
        b_base_k = torch.zeros((bsz, t_max, top_k), dtype=torch.float32, device=device)
        b_cand = torch.zeros(
            (bsz, t_max, top_k, f_cand), dtype=torch.float32, device=device
        )
        b_step = torch.zeros((bsz, t_max, f_step), dtype=torch.float32, device=device)
        b_valid = torch.ones((bsz, t_max, top_k), dtype=torch.bool, device=device)
        b_base_full = torch.zeros(
            (bsz, t_max, constants.N_ARROW_CLASSES), dtype=torch.float32, device=device
        )
        b_top_idx = torch.zeros((bsz, t_max, top_k), dtype=torch.int64, device=device)
        b_tgt = torch.full((bsz, t_max), -100, dtype=torch.int64, device=device)
        b_tw = torch.ones((bsz, t_max), dtype=torch.float32, device=device)
        for r_i, it in enumerate(grp):
            ln = int(it["targets"].shape[0])
            if ln == 0:
                continue
            b_base_k[r_i, :ln] = it["base_lp_topk"]
            b_cand[r_i, :ln] = it["cand_xf"]
            b_step[r_i, :ln] = it["step_xf"]
            b_valid[r_i, :ln] = it["cand_valid"]
            b_base_full[r_i, :ln] = it["base_lp_full"]
            b_top_idx[r_i, :ln] = it["top_idx"]
            b_tgt[r_i, :ln] = it["targets"]
            b_tw[r_i, :ln] = it["traj_weights"]
        prebuilt.append(
            (b_base_k, b_cand, b_step, b_valid, b_base_full, b_top_idx, b_tgt, b_tw)
        )
    return prebuilt


def item_to_device_tensors(
    it: dict[str, Any],
    *,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Transfer a NumPy chart feature dict onto ``device`` once for reuse."""
    ln = int(it["targets"].shape[0])
    tw_arr = (
        np.asarray(it["traj_weights"], dtype=np.float32)
        if "traj_weights" in it
        else np.ones((ln,), dtype=np.float32)
    )
    return {
        "base_lp_topk": torch.from_numpy(
            np.asarray(it["base_lp_topk"], dtype=np.float32)
        ).to(device),
        "cand_xf": torch.from_numpy(np.asarray(it["cand_xf"], dtype=np.float32)).to(
            device
        ),
        "step_xf": torch.from_numpy(np.asarray(it["step_xf"], dtype=np.float32)).to(
            device
        ),
        "cand_valid": torch.from_numpy(np.asarray(it["cand_valid"], dtype=bool)).to(
            device
        ),
        "base_lp_full": torch.from_numpy(
            np.asarray(it["base_lp_full"], dtype=np.float32)
        ).to(device),
        "top_idx": torch.from_numpy(np.asarray(it["top_idx"], dtype=np.int64)).to(
            device
        ),
        "targets": torch.from_numpy(np.asarray(it["targets"], dtype=np.int64)).to(
            device
        ),
        "traj_weights": torch.from_numpy(tw_arr).to(device),
    }


def pack_val_batches(
    val_items: collections.abc.Sequence[dict[str, Any]],
    *,
    top_k: int,
    f_cand: int,
    f_step: int,
    device: torch.device,
) -> list[
    tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        list[tuple[int, int]],
    ]
]:
    """Pre-pack validation charts onto ``device`` for batched causal evaluation."""
    if not val_items:
        return []
    val_bs = max(1, min(16, len(val_items)))
    indexed = sorted(
        enumerate(val_items),
        key=lambda pair: int(pair[1]["targets"].shape[0]),
    )
    out: list[
        tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            list[tuple[int, int]],
        ]
    ] = []
    for i in range(0, len(indexed), val_bs):
        grp = indexed[i : i + val_bs]
        bsz = len(grp)
        t_max = max(int(it["targets"].shape[0]) for _, it in grp)
        b_base_k = np.zeros((bsz, t_max, top_k), dtype=np.float32)
        b_cand = np.zeros((bsz, t_max, top_k, f_cand), dtype=np.float32)
        b_step = np.zeros((bsz, t_max, f_step), dtype=np.float32)
        b_valid = np.ones((bsz, t_max, top_k), dtype=bool)
        b_base_full = np.zeros(
            (bsz, t_max, constants.N_ARROW_CLASSES), dtype=np.float32
        )
        b_top_idx = np.zeros((bsz, t_max, top_k), dtype=np.int64)
        meta: list[tuple[int, int]] = []
        for r_i, (orig_idx, it) in enumerate(grp):
            ln = int(it["targets"].shape[0])
            meta.append((orig_idx, ln))
            if ln == 0:
                continue
            b_base_k[r_i, :ln] = it["base_lp_topk"]
            b_cand[r_i, :ln] = it["cand_xf"]
            b_step[r_i, :ln] = it["step_xf"]
            b_valid[r_i, :ln] = it["cand_valid"]
            b_base_full[r_i, :ln] = it["base_lp_full"]
            b_top_idx[r_i, :ln] = it["top_idx"]
        out.append(
            (
                torch.from_numpy(b_base_k).to(device),
                torch.from_numpy(b_cand).to(device),
                torch.from_numpy(b_step).to(device),
                torch.from_numpy(b_valid).to(device),
                torch.from_numpy(b_base_full).to(device),
                torch.from_numpy(b_top_idx).to(device),
                meta,
            )
        )
    return out
