"""Zero-training slot decoding strategies and LOSO subdivision evaluation."""

from __future__ import annotations

import typing

import numpy as np
import torch
from torch import nn

from stepcovnet import timing_match
from stepcovnet.ddc import peak_pick
from stepcovnet.ddcl import datasets as ddcl_datasets
from stepcovnet.ddcl import slots as ddcl_slots
from stepcovnet.itgpt import constants
from stepcovnet.itgpt.evaluation import predict, types


def decode_topk_slots(
    scores: np.ndarray,
    target_count: int,
    *,
    min_score: float | None = None,
    max_score: float | None = None,
) -> np.ndarray:
    """Select the ``target_count`` highest-scoring slots as binary predictions.

    Args:
        scores: Per-slot scores ``(n_beats, 48)`` (probabilities or adjusted
            log-odds).
        target_count: Exact number of slots to activate (clamped to
            ``[0, scores.size]``).
        min_score: Optional floor: never activate slots strictly below this
            score even if ``target_count`` is not reached.
        max_score: Optional ceiling: always activate slots at or above this
            score even if ``target_count`` is exceeded.

    Returns:
        Binary float32 array of shape ``scores.shape``.
    """
    arr = np.asarray(scores, dtype=np.float64)
    out = np.zeros(arr.shape, dtype=np.float32)
    flat = arr.ravel()
    k = max(0, min(int(target_count), int(flat.size)))
    if k > 0:
        if k >= flat.size:
            mask = np.ones(flat.shape, dtype=bool)
        else:
            cutoff = float(np.partition(flat, flat.size - k)[flat.size - k])
            greater = flat > cutoff
            n_greater = int(greater.sum())
            mask = greater.copy()
            rem = k - n_greater
            if rem > 0:
                ties = np.flatnonzero(flat == cutoff)
                mask[ties[:rem]] = True
        if min_score is not None:
            mask = np.logical_and(mask, flat >= float(min_score))
        if max_score is not None:
            mask = np.logical_or(mask, flat >= float(max_score))
        out.ravel()[mask] = 1.0
    elif max_score is not None:
        out.ravel()[flat >= float(max_score)] = 1.0
    return out


def safe_logit(probs: np.ndarray) -> np.ndarray:
    """Map probabilities in ``[0, 1]`` to numerically stable float64 logits."""
    clipped = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


def fit_subdivision_thresholds(
    preds: list[np.ndarray],
    targets: list[np.ndarray],
    subdiv_slots: dict[str, list[int]],
    thresholds: tuple[float, ...],
) -> dict[str, float]:
    """Choose the F1-maximizing threshold independently for each subdivision."""
    pred_all = np.concatenate(preds, axis=0)
    tgt_all = np.concatenate(targets, axis=0)
    best_thr: dict[str, float] = {}
    for name, cols in subdiv_slots.items():
        p_col = pred_all[:, cols]
        t_col = tgt_all[:, cols]
        if int((t_col >= 0.5).sum()) == 0:
            best_thr[name] = constants.THRESHOLD_05
            continue
        best_t = constants.THRESHOLD_05
        best_f1 = types.counts_at_threshold(p_col, t_col, best_t).f_score
        for thr in thresholds:
            score = types.counts_at_threshold(p_col, t_col, thr).f_score
            if score > best_f1:
                best_f1 = score
                best_t = float(thr)
        best_thr[name] = best_t
    return best_thr


def score_binary_predictions(
    charts: list[ddcl_datasets.DdclChart],
    bin_preds: list[np.ndarray],
    subdiv_slots: dict[str, list[int]],
    *,
    tolerance_sec: float = timing_match.DEFAULT_TOLERANCE_SEC,
) -> dict[str, object]:
    """Score pooled slot F1, ±20 ms event F1, and subdivision/meter slices."""
    overall = [0, 0, 0]
    by_subdiv: dict[str, list[int]] = {}
    by_meter: dict[str, list[int]] = {}
    by_pack: dict[str, list[int]] = {}
    event_tp = 0
    event_fp = 0
    event_fn = 0
    total_pred = 0
    total_ref = 0

    for chart, pred_bin in zip(charts, bin_preds, strict=True):
        tgt = chart.slots
        c_all = types.counts_at_threshold(pred_bin, tgt, 0.5)
        overall[0] += c_all.true_positives
        overall[1] += c_all.false_positives
        overall[2] += c_all.false_negatives
        for name, cols in subdiv_slots.items():
            types.add_counts(
                by_subdiv,
                name,
                types.counts_at_threshold(pred_bin[:, cols], tgt[:, cols], 0.5),
            )
        types.add_counts(by_meter, types.meter_bucket(int(chart.meter)), c_all)
        pack = (
            chart.song_key.split("/", 1)[0] if "/" in chart.song_key else chart.song_key
        )
        types.add_counts(by_pack, pack, c_all)

        ref_times = np.asarray(chart.gt_times_sec, dtype=np.float64)
        timing = chart.effective_timing_segments
        pred_times = (
            ddcl_slots.occupied_center_times(
                pred_bin,
                chart.offset_sec,
                timing,
                threshold=0.5,
            )
            if timing
            else np.empty((0,), dtype=np.float64)
        )
        ev_counts = peak_pick.match_onsets(
            pred_times,
            ref_times,
            tolerance_sec=tolerance_sec,
        )
        event_tp += ev_counts.true_positives
        event_fp += ev_counts.false_positives
        event_fn += ev_counts.false_negatives
        total_pred += int(pred_times.size)
        total_ref += int(ref_times.size)

    overall_dict = types.slice_metrics_dict(
        types.Slot48Counts(overall[0], overall[1], overall[2])
    )
    overall_dict["micro_event_f1"] = peak_pick.OnsetMatchCounts(
        true_positives=event_tp,
        false_positives=event_fp,
        false_negatives=event_fn,
    ).f_score
    overall_dict["density_ratio"] = (
        float(total_pred) / float(total_ref) if total_ref > 0 else 0.0
    )
    return {
        "overall": overall_dict,
        "by_subdivision": types.finalize_slice_metrics(
            by_subdiv, types.SUBDIVISION_ORDER
        ),
        "by_meter": types.finalize_slice_metrics(by_meter, types.METER_BUCKET_ORDER),
        "by_pack": types.finalize_slice_metrics(by_pack),
    }


def evaluate_decoding_strategies(
    model: nn.Module | types.SlotPredictor,
    charts: list[ddcl_datasets.DdclChart],
    *,
    max_beats: int = constants.MAX_BEATS,
    thresholds: tuple[float, ...] = types.DEFAULT_THRESHOLDS,
    tolerance_sec: float = timing_match.DEFAULT_TOLERANCE_SEC,
    device: torch.device | None = None,
    amp_dtype: torch.dtype | None = None,
    none_predictions: typing.Sequence[np.ndarray] | None = None,
    batch_size: int = 1,
) -> dict[str, object]:
    """Compare zero-training decoding strategies with leakage-free LOSO CV.

    Evaluates five decoding methods on the exact same model probability outputs:
    ``fixed_05`` (baseline 0.5 cutoff), ``topk_density`` (exact per-chart
    target step count ``K = round(steps_per_beat * n_beats)``),
    ``topk_clamped`` (top-``K`` bounded to probabilities in ``[0.15, 0.85]``),
    ``loso_subdiv`` (leave-one-song-out per-subdivision thresholds), and
    ``loso_subdiv_topk`` (LOSO log-odds subdivision calibration + top-``K``).

    Args:
        model: Trained PyTorch placement model or :class:`SlotPredictor`.
        charts: Loaded validation charts.
        max_beats: Pad cap used at train time.
        thresholds: Candidate threshold grid for LOSO subdivision calibration.
        tolerance_sec: Time match window for ±20 ms ``micro_event_f1``.
        device: Optional inference device.
        amp_dtype: Optional autocast dtype (default fp32).
        none_predictions: Optional precomputed predictions aligned with
            ``charts``.
        batch_size: Maximum charts per length-bucketed batch for ``nn.Module``.

    Returns:
        JSON-serializable comparison dictionary keyed by decoding strategy.

    Raises:
        ValueError: If ``charts`` is empty, any chart exceeds ``max_beats``, or
            ``none_predictions`` length mismatches ``charts``.
    """
    types.validate_eval_charts(
        charts, max_beats=max_beats, none_predictions=none_predictions
    )
    subdiv_slots = types.subdivision_slot_map()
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
    targets = [chart.slots for chart in charts]
    target_counts = [int(round(float(chart.slots.sum()))) for chart in charts]

    fixed_bins = [(p >= constants.THRESHOLD_05).astype(np.float32) for p in preds]
    topk_bins = [
        decode_topk_slots(p, k) for p, k in zip(preds, target_counts, strict=True)
    ]
    topk_clamped_bins = [
        decode_topk_slots(p, k, min_score=0.15, max_score=0.85)
        for p, k in zip(preds, target_counts, strict=True)
    ]

    song_keys = [chart.song_key for chart in charts]
    unique_songs = sorted(set(song_keys))
    loso_subdiv_bins: list[np.ndarray] = [
        np.zeros_like(p, dtype=np.float32) for p in preds
    ]
    loso_subdiv_topk_bins: list[np.ndarray] = [
        np.zeros_like(p, dtype=np.float32) for p in preds
    ]
    fold_thresholds: dict[str, list[float]] = {k: [] for k in subdiv_slots}

    for held_song in unique_songs:
        train_idx = [i for i, key in enumerate(song_keys) if key != held_song]
        eval_idx = [i for i, key in enumerate(song_keys) if key == held_song]
        if train_idx:
            sub_thr = fit_subdivision_thresholds(
                [preds[i] for i in train_idx],
                [targets[i] for i in train_idx],
                subdiv_slots,
                thresholds,
            )
        else:
            sub_thr = dict.fromkeys(subdiv_slots, constants.THRESHOLD_05)
        for name, val in sub_thr.items():
            fold_thresholds[name].append(float(val))
        thr_vec = np.full(
            (constants.N_SLOTS,), constants.THRESHOLD_05, dtype=np.float64
        )
        for name, cols in subdiv_slots.items():
            thr_vec[cols] = float(sub_thr[name])
        thr_logits = safe_logit(thr_vec)
        for i in eval_idx:
            loso_subdiv_bins[i] = (preds[i] >= thr_vec[None, :]).astype(np.float32)
            adjusted_scores = safe_logit(preds[i]) - thr_logits[None, :]
            loso_subdiv_topk_bins[i] = decode_topk_slots(
                adjusted_scores, target_counts[i]
            )

    mean_subdiv_thr = {
        name: float(np.mean(vals)) if vals else constants.THRESHOLD_05
        for name, vals in fold_thresholds.items()
    }
    return {
        "metric": "M-slot48_decoding_strategies",
        "n_charts": len(charts),
        "n_songs": len(unique_songs),
        "n_beats": sum(int(c.n_beats) for c in charts),
        "loso_mean_subdiv_thresholds": mean_subdiv_thr,
        "strategies": {
            "fixed_05": score_binary_predictions(
                charts, fixed_bins, subdiv_slots, tolerance_sec=tolerance_sec
            ),
            "topk_density": score_binary_predictions(
                charts, topk_bins, subdiv_slots, tolerance_sec=tolerance_sec
            ),
            "topk_clamped": score_binary_predictions(
                charts, topk_clamped_bins, subdiv_slots, tolerance_sec=tolerance_sec
            ),
            "loso_subdiv": score_binary_predictions(
                charts, loso_subdiv_bins, subdiv_slots, tolerance_sec=tolerance_sec
            ),
            "loso_subdiv_topk": score_binary_predictions(
                charts, loso_subdiv_topk_bins, subdiv_slots, tolerance_sec=tolerance_sec
            ),
        },
    }


__all__ = [
    "decode_topk_slots",
    "evaluate_decoding_strategies",
    "fit_subdivision_thresholds",
    "safe_logit",
    "score_binary_predictions",
]
