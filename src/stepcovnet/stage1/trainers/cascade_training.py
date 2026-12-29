"""Training-time parent chart pairing and exposure-robust cascade batching (W2-A)."""

from __future__ import annotations

import concurrent.futures
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch.utils import data

from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import constants
from stepcovnet.stage1.datasets import random_dataset
from stepcovnet.stage1.models.families import cascade_head

_DIFFICULTY_RANK: dict[str, int] = {
    "beginner": 0,
    "easy": 1,
    "medium": 2,
    "hard": 3,
    "challenge": 4,
}
_MIN_PARENT_DENSITY_DELTA = 1e-4


def _chart_empirical_density(chart: ddcl_datasets.DdclChart) -> float:
    """Return pack-invariant mean steps per beat for ``chart``."""
    n_beats = max(1, int(chart.n_beats))
    return float(np.sum(chart.slots)) / float(n_beats)


def build_parent_chart_index(
    charts: Sequence[ddcl_datasets.DdclChart],
) -> list[int | None]:
    """Pair each chart with its same-song immediate next-harder GT parent chart.

    Groups charts strictly by ``chart.song_key`` and orders them by pack-invariant
    empirical step density (with standard difficulty rank and meter as stable
    tie-breakers only). The hardest chart in each song (or any single-chart song)
    maps to ``None`` so top-difficulty charts train in independent mode.

    Args:
        charts: Sequence of loaded training charts.

    Returns:
        List of length ``len(charts)`` mapping each chart index to its parent
        chart index in ``charts``, or ``None`` if no harder same-song parent exists.
    """
    parent_indices: list[int | None] = [None] * len(charts)
    by_song: dict[str, list[int]] = {}
    for idx, chart in enumerate(charts):
        by_song.setdefault(str(chart.song_key), []).append(idx)

    for song_indices in by_song.values():
        if len(song_indices) <= 1:
            continue
        meta = [
            (
                _chart_empirical_density(charts[i]),
                _DIFFICULTY_RANK.get(str(charts[i].difficulty).strip().lower(), -1),
                int(charts[i].meter),
                i,
            )
            for i in song_indices
        ]
        meta.sort()
        n_song = len(meta)
        for pos in range(n_song - 1):
            dens_c, rank_c, _, idx_c = meta[pos]
            chosen_parent: int | None = None
            for cand_pos in range(pos + 1, n_song):
                dens_p, rank_p, _, idx_p = meta[cand_pos]
                if dens_p > dens_c + _MIN_PARENT_DENSITY_DELTA:
                    chosen_parent = idx_p
                    break
                if chosen_parent is None and rank_p > rank_c:
                    chosen_parent = idx_p
            parent_indices[idx_c] = chosen_parent
    return parent_indices


class CascadePairedChartDataset(random_dataset.ItgptRandomChartDataset):
    """Randomized Stage-1 chart dataset attaching same-song GT parent charts.

    Inherits length-bucketing, song-locality working-set prefetching, pinned
    audio ring buffers, and KD/hold/offset target packing from
    :class:`ItgptRandomChartDataset`, and attaches ``inputs["parent_probs"]``,
    ``inputs["parent_density"]``, and ``inputs["has_parent"]`` per batch row
    without triggering extra audio loads.
    """

    def __init__(
        self,
        charts: list[ddcl_datasets.DdclChart],
        **kwargs: Any,
    ) -> None:
        super().__init__(charts, **kwargs)
        self._parent_indices = build_parent_chart_index(self.charts)

    def _pack_indices(
        self,
        indices: Sequence[int],
        *,
        padded_beats: int | None = None,
        copy_executor: concurrent.futures.ThreadPoolExecutor | None = None,
    ) -> tuple[Any, ...]:
        packed = super()._pack_indices(
            indices,
            padded_beats=padded_beats,
            copy_executor=copy_executor,
        )
        inputs: dict[str, torch.Tensor] = packed[0]
        slots: torch.Tensor = packed[1]
        batch_size = int(slots.shape[0])
        padded = int(slots.shape[1])

        parent_slots = np.zeros(
            (batch_size, padded, constants.N_SLOTS), dtype=np.float32
        )
        parent_density = np.zeros((batch_size, 1), dtype=np.float32)
        has_parent = np.zeros((batch_size, 1), dtype=np.float32)
        for row_idx, chart_idx in enumerate(indices):
            p_idx = self._parent_indices[chart_idx]
            if p_idx is None:
                continue
            p_chart = self.charts[p_idx]
            usable = min(
                int(self.charts[chart_idx].n_beats),
                int(p_chart.n_beats),
                padded,
            )
            if usable > 0:
                parent_slots[row_idx, :usable] = p_chart.slots[:usable]
                parent_density[row_idx, 0] = float(
                    np.sum(p_chart.slots[:usable])
                ) / float(usable)
                has_parent[row_idx, 0] = 1.0

        inputs["parent_probs"] = torch.from_numpy(parent_slots)
        inputs["parent_density"] = torch.from_numpy(parent_density)
        inputs["has_parent"] = torch.from_numpy(has_parent)
        return packed


def build_cascade_dataloader(
    charts: list[ddcl_datasets.DdclChart],
    *,
    pin_memory: bool = False,
    num_workers: int = 0,
    **dataset_kwargs: Any,
) -> data.DataLoader:
    """Build a PyTorch DataLoader wrapping :class:`CascadePairedChartDataset`."""
    workers = int(num_workers)
    if workers < 0:
        raise ValueError(f"num_workers must be >= 0, got {num_workers}")
    dataset = CascadePairedChartDataset(charts, **dataset_kwargs)
    if workers > 0:
        return data.DataLoader(
            dataset,
            batch_size=None,
            num_workers=workers,
            pin_memory=pin_memory,
            persistent_workers=True,
            prefetch_factor=2,
        )
    return data.DataLoader(
        dataset,
        batch_size=None,
        num_workers=0,
        pin_memory=pin_memory,
    )


def prepare_cascade_batch_inputs(
    inputs: dict[str, torch.Tensor],
    mask: torch.Tensor,
    *,
    mask_dropout_prob: float,
    none_prob: float,
    fp_noise_prob: float,
    soft_jitter_prob: float,
    training: bool,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Corrupt teacher-forced ``parent_probs`` for exposure robustness during training."""
    if not training or "parent_probs" not in inputs:
        return inputs
    parent_slots = inputs["parent_probs"]
    has_parent = inputs.get("has_parent")
    if has_parent is None:
        has_parent = torch.ones(
            (int(parent_slots.shape[0]), 1),
            dtype=torch.float32,
            device=parent_slots.device,
        )
    noisy_parent, eff_has_parent = cascade_head.corrupt_parent_probs_for_training(
        parent_slots,
        has_parent,
        mask,
        mask_dropout_prob=mask_dropout_prob,
        none_prob=none_prob,
        fp_noise_prob=fp_noise_prob,
        soft_jitter_prob=soft_jitter_prob,
        generator=generator,
    )
    return {
        **inputs,
        "parent_probs": noisy_parent,
        "has_parent": eff_has_parent,
    }


__all__ = [
    "CascadePairedChartDataset",
    "build_cascade_dataloader",
    "build_parent_chart_index",
    "prepare_cascade_batch_inputs",
]
