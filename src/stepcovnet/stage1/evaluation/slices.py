"""Subdivision, position, meter, and pack error slice breakdowns."""

from __future__ import annotations

import typing

import numpy as np
import torch
from torch import nn

from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import constants
from stepcovnet.stage1.evaluation import predict, types


def evaluate_slot48_slices(
    model: nn.Module | types.SlotPredictor,
    charts: list[ddcl_datasets.DdclChart],
    *,
    threshold: float = constants.THRESHOLD_05,
    max_beats: int = constants.MAX_BEATS,
    device: torch.device | None = None,
    amp_dtype: torch.dtype | None = None,
    none_predictions: typing.Sequence[np.ndarray] | None = None,
    batch_size: int = 1,
) -> dict[str, object]:
    """Compute pooled ``M-slot48`` breakdowns by subdivision, pack, meter, and position.

    Args:
        model: PyTorch ITGPT placement model or :class:`SlotPredictor`.
        charts: Loaded beat-grid charts.
        threshold: Binary decision cutoff (default ``0.5``).
        max_beats: Pad cap used at train time.
        device: Optional inference device.
        amp_dtype: Optional autocast dtype (default fp32).
        none_predictions: Optional precomputed uncorrupted predictions aligned
            with ``charts``.
        batch_size: Maximum charts per length-bucketed batch for ``nn.Module``.

    Returns:
        JSON-serializable dictionary with ``overall``, ``by_subdivision``,
        ``by_position``, ``by_meter``, and ``by_pack`` metrics.

    Raises:
        ValueError: If ``charts`` is empty, any chart exceeds ``max_beats``, or
            ``none_predictions`` length mismatches ``charts``.
    """
    types.validate_eval_charts(
        charts, max_beats=max_beats, none_predictions=none_predictions
    )
    if none_predictions is not None:
        preds = [np.asarray(arr, dtype=np.float32) for arr in none_predictions]
    else:
        preds, _, _ = predict.predict_charts_slots_and_holds(
            model,
            charts,
            max_beats=max_beats,
            device=device,
            amp_dtype=amp_dtype,
            batch_size=batch_size,
        )

    subdiv_slots = types.subdivision_slot_map()
    overall = [0, 0, 0]
    by_subdiv: dict[str, list[int]] = {}
    by_pos: dict[str, list[int]] = {}
    by_meter: dict[str, list[int]] = {}
    by_pack: dict[str, list[int]] = {}

    for chart, pred in zip(charts, preds, strict=True):
        tgt = chart.slots
        c_all = types.counts_at_threshold(pred, tgt, threshold)
        overall[0] += c_all.true_positives
        overall[1] += c_all.false_positives
        overall[2] += c_all.false_negatives

        for name, cols in subdiv_slots.items():
            types.add_counts(
                by_subdiv,
                name,
                types.counts_at_threshold(pred[:, cols], tgt[:, cols], threshold),
            )

        n_beats = int(tgt.shape[0])
        intro_end = max(1, int(0.10 * n_beats))
        outro_start = max(intro_end, int(0.90 * n_beats))
        types.add_counts(
            by_pos,
            "intro_0_10",
            types.counts_at_threshold(pred[:intro_end], tgt[:intro_end], threshold),
        )
        if outro_start > intro_end:
            types.add_counts(
                by_pos,
                "body_10_90",
                types.counts_at_threshold(
                    pred[intro_end:outro_start],
                    tgt[intro_end:outro_start],
                    threshold,
                ),
            )
        if outro_start < n_beats:
            types.add_counts(
                by_pos,
                "outro_90_100",
                types.counts_at_threshold(
                    pred[outro_start:], tgt[outro_start:], threshold
                ),
            )

        types.add_counts(by_meter, types.meter_bucket(int(chart.meter)), c_all)
        pack = (
            chart.song_key.split("/", 1)[0] if "/" in chart.song_key else chart.song_key
        )
        types.add_counts(by_pack, pack, c_all)

    return {
        "metric": "M-slot48_slices",
        "threshold": float(threshold),
        "n_charts": len(charts),
        "n_beats": sum(int(c.n_beats) for c in charts),
        "overall": types.slice_metrics_dict(
            types.Slot48Counts(overall[0], overall[1], overall[2])
        ),
        "by_subdivision": types.finalize_slice_metrics(
            by_subdiv, types.SUBDIVISION_ORDER
        ),
        "by_position": types.finalize_slice_metrics(by_pos, types.POSITION_SLICE_ORDER),
        "by_meter": types.finalize_slice_metrics(by_meter, types.METER_BUCKET_ORDER),
        "by_pack": types.finalize_slice_metrics(by_pack),
    }


__all__ = ["evaluate_slot48_slices"]
