"""Blending, active-slot calibration, and parity verification for Stage-1 KD."""

from __future__ import annotations

import dataclasses
import pathlib
from collections.abc import Sequence

import numpy as np

from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.slot48 import eval as slot48_eval
from stepcovnet.stage1.trainers import teacher as teacher_loader

VALID_BLEND_MODES: tuple[str, ...] = ("probs", "logits")
_LOGIT_EPS = 1e-5
_CAL_LOGIT_EPS = 1e-6

__all__ = [
    "ActiveSlotCalibrationResult",
    "VALID_BLEND_MODES",
    "accumulate_weighted_probs",
    "blend_cross_family_logits",
    "blend_per_chart_probs",
    "calibrate_active_slots_probs",
    "finalize_blended_probs",
    "resolve_blend_weights",
    "verify_cached_bundle_parity",
]


@dataclasses.dataclass(frozen=True)
class ActiveSlotCalibrationResult:
    """Result of train-only active-slot logit-bias calibration.

    Attributes:
        calibrated_probs: Calibrated ``float32`` per-chart probability arrays.
        logit_bias: Logit shift applied exclusively to slots ``> active_threshold``.
        active_threshold: Cutoff separating active slots from untouched slots.
        n_active_slots: Total count of active slots across all charts.
        n_inactive_slots: Total count of untouched inactive slots.
        inactive_slot_max_abs_diff: Max absolute difference on inactive slots.
        uncalibrated_f1: Pooled ``M-slot48`` F1 at ``0.5`` before calibration.
        uncalibrated_precision: Pooled precision at ``0.5`` before calibration.
        uncalibrated_recall: Pooled recall at ``0.5`` before calibration.
        calibrated_f1: Pooled ``M-slot48`` F1 at ``0.5`` after calibration.
        calibrated_precision: Pooled precision at ``0.5`` after calibration.
        calibrated_recall: Pooled recall at ``0.5`` after calibration.
    """

    calibrated_probs: list[np.ndarray]
    logit_bias: float
    active_threshold: float
    n_active_slots: int
    n_inactive_slots: int
    inactive_slot_max_abs_diff: float
    uncalibrated_f1: float
    uncalibrated_precision: float
    uncalibrated_recall: float
    calibrated_f1: float
    calibrated_precision: float
    calibrated_recall: float


def resolve_blend_weights(
    n_models: int,
    raw_weights: Sequence[float] | None,
    *,
    label: str = "--checkpoints",
) -> list[float]:
    """Validate and normalize non-negative ensemble blend weights.

    Args:
        n_models: Number of checkpoints, groups, or bundles.
        raw_weights: Optional sequence of non-negative weights (defaults to
            uniform ``1 / n_models``).
        label: Source label used in length-mismatch error messages.

    Returns:
        Normalized weights summing to ``1.0``.

    Raises:
        ValueError: If ``n_models < 1``, length mismatches, any weight is
            negative or non-finite, or the weight sum is not positive.
    """
    if n_models < 1:
        raise ValueError(f"n_models must be >= 1, got {n_models}")
    if raw_weights is None:
        return [1.0 / float(n_models)] * n_models
    weights = [float(w) for w in raw_weights]
    if len(weights) != n_models:
        raise ValueError(
            f"--weights count ({len(weights)}) must match {label} ({n_models})"
        )
    if any(w < 0.0 or not np.isfinite(w) for w in weights):
        raise ValueError(f"Weights must be finite and non-negative, got {weights}")
    total = float(sum(weights))
    if total <= 0.0:
        raise ValueError(f"Weight sum must be positive, got {total}")
    return [w / total for w in weights]


def accumulate_weighted_probs(
    accum: list[np.ndarray] | None,
    chart_probs: Sequence[np.ndarray],
    weight: float,
    *,
    blend_mode: str = "probs",
) -> list[np.ndarray]:
    """Accumulate one weighted model or bundle into ``float64`` chart buffers.

    Args:
        accum: Existing per-chart accumulator list, or ``None`` to initialize.
        chart_probs: Per-chart probability arrays for one model/bundle.
        weight: Normalized non-negative blend weight for this contributor.
        blend_mode: ``"probs"`` or ``"logits"``.

    Returns:
        Updated per-chart ``float64`` accumulator list.

    Raises:
        ValueError: If ``chart_probs`` is empty, lengths mismatch, shapes
            mismatch, or ``blend_mode`` is invalid.
    """
    if blend_mode not in VALID_BLEND_MODES:
        raise ValueError(
            f"blend_mode must be one of {VALID_BLEND_MODES}, got {blend_mode!r}"
        )
    if not chart_probs:
        raise ValueError("chart_probs must be non-empty")
    if accum is None:
        out = [np.zeros_like(np.asarray(arr, dtype=np.float64)) for arr in chart_probs]
    else:
        if len(chart_probs) != len(accum):
            raise ValueError(
                f"Contributor chart count ({len(chart_probs)}) != {len(accum)}"
            )
        out = accum

    w = float(weight)
    if w <= 0.0:
        return out
    for idx, (buf, raw_arr) in enumerate(zip(out, chart_probs, strict=True)):
        arr = np.asarray(raw_arr, dtype=np.float64)
        if arr.shape != buf.shape:
            raise ValueError(
                f"Chart {idx} shape mismatch during blend: "
                f"{arr.shape} != expected {buf.shape}"
            )
        if blend_mode == "probs":
            buf += w * arr
        else:
            clipped = np.clip(arr, _LOGIT_EPS, 1.0 - _LOGIT_EPS)
            buf += w * np.log(clipped / (1.0 - clipped))
    return out


def finalize_blended_probs(
    accum: Sequence[np.ndarray],
    *,
    blend_mode: str = "probs",
) -> list[np.ndarray]:
    """Convert ``float64`` accumulators into ``float32`` probability arrays.

    Args:
        accum: Accumulated per-chart weighted sum (probs or logits).
        blend_mode: ``"probs"`` or ``"logits"``.

    Returns:
        List of ``float32`` per-chart probability arrays clipped to ``[0, 1]``.

    Raises:
        ValueError: If ``accum`` is empty or ``blend_mode`` is invalid.
    """
    if not accum:
        raise ValueError("accum must be non-empty")
    if blend_mode not in VALID_BLEND_MODES:
        raise ValueError(
            f"blend_mode must be one of {VALID_BLEND_MODES}, got {blend_mode!r}"
        )
    blended: list[np.ndarray] = []
    for buf in accum:
        if blend_mode == "probs":
            blended.append(np.clip(buf, 0.0, 1.0).astype(np.float32))
        else:
            clipped = np.clip(buf, -60.0, 60.0)
            probs = 1.0 / (1.0 + np.exp(-clipped))
            blended.append(probs.astype(np.float32))
    return blended


def blend_per_chart_probs(
    per_model_probs: Sequence[Sequence[np.ndarray]],
    weights: Sequence[float],
    *,
    blend_mode: str = "probs",
) -> list[np.ndarray]:
    """Blend per-chart slot probabilities across models in prob or logit space.

    Args:
        per_model_probs: Outer sequence over models; each element is a list of
            per-chart ``(n_beats, 48)`` probability arrays.
        weights: Normalized non-negative model weights summing to 1.
        blend_mode: ``"probs"`` or ``"logits"``.

    Returns:
        List of blended ``float32`` per-chart probability arrays ``(n_beats, 48)``.

    Raises:
        ValueError: If inputs are empty, lengths mismatch, or ``blend_mode``
            is invalid.
    """
    if not per_model_probs:
        raise ValueError("per_model_probs must be non-empty")
    if len(per_model_probs) != len(weights):
        raise ValueError(
            f"per_model_probs ({len(per_model_probs)}) and weights ({len(weights)}) "
            "must have matching lengths"
        )
    if blend_mode not in VALID_BLEND_MODES:
        raise ValueError(
            f"blend_mode must be one of {VALID_BLEND_MODES}, got {blend_mode!r}"
        )
    n_charts = len(per_model_probs[0])
    for idx, probs_list in enumerate(per_model_probs[1:], start=1):
        if len(probs_list) != n_charts:
            raise ValueError(
                f"Model {idx} chart count ({len(probs_list)}) != {n_charts}"
            )

    accum: list[np.ndarray] | None = None
    for probs_list, w in zip(per_model_probs, weights, strict=True):
        accum = accumulate_weighted_probs(
            accum, probs_list, float(w), blend_mode=blend_mode
        )
    assert accum is not None
    return finalize_blended_probs(accum, blend_mode=blend_mode)


def blend_cross_family_logits(
    base_probs: Sequence[np.ndarray],
    aux_probs: Sequence[np.ndarray],
    *,
    aux_weight: float = 0.5,
    beat_aux_weights: Sequence[np.ndarray | None] | None = None,
) -> list[np.ndarray]:
    """Blend cross-family teacher probabilities in logit space with optional per-beat weights.

    Designed for distilling stronger melodic/drumless teacher families (e.g.
    ``UNet-DeltaNet`` / ``Conformer``) into ``Axial2D`` students without
    altering existing uniform ``kdv10`` or ``mg_clean_jit0`` caches.

    Args:
        base_probs: Per-chart ``(n_beats, 48)`` base teacher probabilities.
        aux_probs: Per-chart ``(n_beats, 48)`` auxiliary cross-family teacher
            probabilities (e.g. ``UNet/Conformer`` blend).
        aux_weight: Default scalar blend weight ``alpha in [0.0, 1.0]`` given
            to ``aux_probs`` when ``beat_aux_weights`` is ``None`` (or entry is
            ``None``).
        beat_aux_weights: Optional per-chart arrays of shape ``(n_beats,)`` or
            ``(n_beats, 1)`` with values in ``[0.0, 1.0]`` overriding
            ``aux_weight`` per beat (e.g. higher weight on audible intro or
            drumless melodic beats).

    Returns:
        List of blended ``float32`` per-chart probability arrays ``(n_beats, 48)``.

    Raises:
        ValueError: If inputs are empty, lengths/shapes mismatch, weights fall
            outside ``[0.0, 1.0]``, or any array contains non-finite values.
    """
    if not base_probs:
        raise ValueError("base_probs must be non-empty")
    if len(base_probs) != len(aux_probs):
        raise ValueError(
            f"base_probs ({len(base_probs)}) and aux_probs ({len(aux_probs)}) "
            "must have matching lengths"
        )
    if beat_aux_weights is not None and len(beat_aux_weights) != len(base_probs):
        raise ValueError(
            f"beat_aux_weights ({len(beat_aux_weights)}) must match "
            f"base_probs ({len(base_probs)})"
        )
    default_w = float(aux_weight)
    if not np.isfinite(default_w) or not (0.0 <= default_w <= 1.0):
        raise ValueError(f"aux_weight must be finite in [0.0, 1.0], got {aux_weight!r}")

    blended: list[np.ndarray] = []
    for idx, (raw_base, raw_aux) in enumerate(zip(base_probs, aux_probs, strict=True)):
        base_arr = np.asarray(raw_base, dtype=np.float64)
        aux_arr = np.asarray(raw_aux, dtype=np.float64)
        if base_arr.shape != aux_arr.shape:
            raise ValueError(
                f"Chart {idx} shape mismatch: base={base_arr.shape} != aux={aux_arr.shape}"
            )
        if not np.all(np.isfinite(base_arr)) or not np.all(np.isfinite(aux_arr)):
            raise ValueError(f"Chart {idx} contains non-finite teacher probabilities")
        raw_bw = None if beat_aux_weights is None else beat_aux_weights[idx]
        if raw_bw is None:
            alpha: float | np.ndarray = default_w
        else:
            bw = np.asarray(raw_bw, dtype=np.float64)
            if bw.ndim == 1:
                if bw.shape[0] != base_arr.shape[0]:
                    raise ValueError(
                        f"Chart {idx} beat_aux_weights length ({bw.shape[0]}) != "
                        f"n_beats ({base_arr.shape[0]})"
                    )
                alpha = bw[:, None]
            elif bw.ndim == 2 and bw.shape == (base_arr.shape[0], 1):
                alpha = bw
            else:
                raise ValueError(
                    f"Chart {idx} beat_aux_weights must have shape "
                    f"({base_arr.shape[0]},) or ({base_arr.shape[0]}, 1), got {bw.shape}"
                )
            if not np.all(np.isfinite(alpha)) or np.any((alpha < 0.0) | (alpha > 1.0)):
                raise ValueError(
                    f"Chart {idx} beat_aux_weights must be finite in [0.0, 1.0]"
                )
        base_c = np.clip(base_arr, _LOGIT_EPS, 1.0 - _LOGIT_EPS)
        aux_c = np.clip(aux_arr, _LOGIT_EPS, 1.0 - _LOGIT_EPS)
        base_logit = np.log(base_c / (1.0 - base_c))
        aux_logit = np.log(aux_c / (1.0 - aux_c))
        mixed = np.clip(
            (1.0 - alpha) * base_logit + alpha * aux_logit,
            -60.0,
            60.0,
        )
        probs = 1.0 / (1.0 + np.exp(-mixed))
        blended.append(probs.astype(np.float32))
    return blended


def _precision_recall(counts: slot48_eval.Slot48Counts) -> tuple[float, float]:
    tp = int(counts.true_positives)
    fp = int(counts.false_positives)
    fn = int(counts.false_negatives)
    precision = float(tp / max(1, tp + fp))
    recall = float(tp / max(1, tp + fn))
    return precision, recall


def calibrate_active_slots_probs(
    probs_list: Sequence[np.ndarray],
    charts: Sequence[ddcl_datasets.DdclChart],
    *,
    active_threshold: float = 1e-4,
) -> ActiveSlotCalibrationResult:
    """Shift active-slot logits so train ``P ≈ R`` at ``0.5`` leaving inactive slots untouched.

    Args:
        probs_list: Per-chart ``float32`` probability arrays ``(n_beats, 48)``.
        charts: Ground-truth charts aligned with ``probs_list``.
        active_threshold: Cutoff defining active slots (``p > active_threshold``).

    Returns:
        :class:`ActiveSlotCalibrationResult` with calibrated probabilities and
        before/after metrics.

    Raises:
        ValueError: If inputs are empty, lengths/shapes mismatch, or
            ``active_threshold`` is outside ``(0, 0.5)``.
    """
    if not probs_list or len(probs_list) != len(charts):
        raise ValueError(
            "probs_list and charts must be non-empty and have equal length"
        )
    thr = float(active_threshold)
    if not (0.0 < thr < 0.5) or not np.isfinite(thr):
        raise ValueError(
            f"active_threshold must be in (0, 0.5), got {active_threshold}"
        )

    pred_parts: list[np.ndarray] = []
    tgt_parts: list[np.ndarray] = []
    lengths: list[int] = []
    for chart, raw_arr in zip(charts, probs_list, strict=True):
        arr = np.asarray(raw_arr, dtype=np.float32)
        n_b = int(min(chart.n_beats, arr.shape[0]))
        pred_parts.append(arr[:n_b])
        tgt_parts.append(np.asarray(chart.slots[:n_b], dtype=np.float32))
        lengths.append(n_b)

    pred_flat = np.concatenate(pred_parts, axis=0)
    tgt_flat = np.concatenate(tgt_parts, axis=0)
    raw_counts = slot48_eval.counts_at_threshold(pred_flat, tgt_flat, 0.5)
    raw_p, raw_r = _precision_recall(raw_counts)

    active_mask = pred_flat > thr
    n_active = int(np.count_nonzero(active_mask))
    n_inactive = int(pred_flat.size - n_active)
    total_gt_pos = int(np.count_nonzero(tgt_flat >= 0.5))

    logit_bias = 0.0
    if n_active > 0 and total_gt_pos > 0:
        p_act = np.clip(
            pred_flat[active_mask].astype(np.float64),
            _CAL_LOGIT_EPS,
            1.0 - _CAL_LOGIT_EPS,
        )
        logits_act = np.log(p_act / (1.0 - p_act))
        if total_gt_pos >= n_active:
            logit_bias = float(np.clip(-float(np.min(logits_act)) + 1e-4, 0.0, 12.0))
        else:
            k_idx = n_active - total_gt_pos
            v_hi = float(np.partition(logits_act, k_idx)[k_idx])
            v_lo = float(np.partition(logits_act, k_idx - 1)[k_idx - 1])
            if v_hi > v_lo:
                logit_bias = float(-0.5 * (v_hi + v_lo))
            else:
                tgt_act = tgt_flat[active_mask] >= 0.5
                best_gap = float("inf")
                best_f1 = -1.0
                for cand in (-v_hi - 1e-7, -v_hi + 1e-7):
                    pred_act = (logits_act + cand) >= 0.0
                    tp = int(np.count_nonzero(pred_act & tgt_act))
                    n_pred = int(np.count_nonzero(pred_act))
                    prec = float(tp / max(1, n_pred))
                    rec = float(tp / max(1, total_gt_pos))
                    gap = abs(prec - rec)
                    f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0.0 else 0.0
                    if (gap < best_gap) or (gap == best_gap and f1 > best_f1):
                        best_gap = gap
                        best_f1 = f1
                        logit_bias = float(cand)

    cal_flat = pred_flat.copy()
    if n_active > 0 and logit_bias != 0.0:
        p_act = np.clip(
            pred_flat[active_mask].astype(np.float64),
            _CAL_LOGIT_EPS,
            1.0 - _CAL_LOGIT_EPS,
        )
        shifted = np.clip(np.log(p_act / (1.0 - p_act)) + logit_bias, -60.0, 60.0)
        cal_flat[active_mask] = (1.0 / (1.0 + np.exp(-shifted))).astype(np.float32)

    inactive_diff = (
        float(np.max(np.abs(cal_flat[~active_mask] - pred_flat[~active_mask])))
        if n_inactive > 0
        else 0.0
    )
    cal_counts = slot48_eval.counts_at_threshold(cal_flat, tgt_flat, 0.5)
    cal_p, cal_r = _precision_recall(cal_counts)

    calibrated_probs: list[np.ndarray] = []
    offset = 0
    for n_b in lengths:
        calibrated_probs.append(cal_flat[offset : offset + n_b].copy())
        offset += n_b

    return ActiveSlotCalibrationResult(
        calibrated_probs=calibrated_probs,
        logit_bias=float(logit_bias),
        active_threshold=thr,
        n_active_slots=n_active,
        n_inactive_slots=n_inactive,
        inactive_slot_max_abs_diff=inactive_diff,
        uncalibrated_f1=float(raw_counts.f_score),
        uncalibrated_precision=raw_p,
        uncalibrated_recall=raw_r,
        calibrated_f1=float(cal_counts.f_score),
        calibrated_precision=cal_p,
        calibrated_recall=cal_r,
    )


def verify_cached_bundle_parity(
    bundle_path: str | pathlib.Path,
    charts: Sequence[ddcl_datasets.DdclChart],
    expected_probs: Sequence[np.ndarray],
    *,
    reference_npz_path: str | pathlib.Path | None = None,
    pre_calibration_probs: Sequence[np.ndarray] | None = None,
    active_threshold: float = 1e-4,
) -> dict[str, object]:
    """Verify round-trip bundle alignment and optional reference parity stats.

    Args:
        bundle_path: Saved teacher ``.npz`` path.
        charts: Split charts aligned with ``expected_probs``.
        expected_probs: Blended ``float32`` predictions before fp16 save.
        reference_npz_path: Optional reference ``.npz`` bundle (e.g.
            ``val_probs_best_slot_f1.npz``) to measure per-chart parity against.
        pre_calibration_probs: Optional pre-calibration predictions used to
            verify saved inactive slots have zero modification on disk.
        active_threshold: Active-slot threshold used when checking inactive
            slot preservation.

    Returns:
        Dictionary of round-trip alignment, slot-F1, and optional reference
        parity metrics.

    Raises:
        ValueError: If any chart fails round-trip alignment or shape parity.
    """
    bundle = teacher_loader.load_teacher_probs_bundle(bundle_path)
    aligned, matched = teacher_loader.align_teacher_probs_to_charts(charts, bundle)
    if matched != len(charts):
        raise ValueError(
            f"Saved bundle matched {matched}/{len(charts)} charts; duplicate or "
            "missing (song_key, difficulty, meter) keys detected."
        )

    max_quant_err = 0.0
    inactive_max_err = 0.0
    pred_parts: list[np.ndarray] = []
    tgt_parts: list[np.ndarray] = []
    total_beats = 0
    for idx, (chart, cached_arr, raw_arr) in enumerate(
        zip(charts, aligned, expected_probs, strict=True)
    ):
        if cached_arr is None:
            raise ValueError(f"Missing aligned chart {chart.song_key}")
        n_b = int(min(chart.n_beats, raw_arr.shape[0]))
        if cached_arr.shape != (n_b, raw_arr.shape[1]):
            raise ValueError(
                f"Shape mismatch for {chart.song_key}: "
                f"cached={cached_arr.shape} vs expected={(n_b, raw_arr.shape[1])}"
            )
        diff = float(np.max(np.abs(cached_arr.astype(np.float32) - raw_arr[:n_b])))
        if diff > max_quant_err:
            max_quant_err = diff
        if pre_calibration_probs is not None:
            pre_arr = np.asarray(pre_calibration_probs[idx][:n_b], dtype=np.float32)
            inactive_mask = pre_arr <= float(active_threshold)
            if np.any(inactive_mask):
                pre_fp16 = pre_arr.astype(np.float16)
                inact_diff = float(
                    np.max(
                        np.abs(
                            cached_arr[inactive_mask].astype(np.float32)
                            - pre_fp16[inactive_mask].astype(np.float32)
                        )
                    )
                )
                if inact_diff > inactive_max_err:
                    inactive_max_err = inact_diff
        pred_parts.append(cached_arr.astype(np.float32))
        tgt_parts.append(np.asarray(chart.slots[:n_b], dtype=np.float32))
        total_beats += n_b

    pred_flat = np.concatenate(pred_parts, axis=0)
    tgt_flat = np.concatenate(tgt_parts, axis=0)
    counts = slot48_eval.counts_at_threshold(pred_flat, tgt_flat, 0.5)
    precision, recall = _precision_recall(counts)
    summary: dict[str, object] = {
        "n_charts": len(charts),
        "matched_charts": matched,
        "total_beats": total_beats,
        "fp16_roundtrip_max_abs_diff": max_quant_err,
        "mean_pred_prob": float(np.mean(pred_flat)),
        "mean_target_density": float(np.sum(tgt_flat) / max(1, total_beats)),
        "slot_f1_at_05": float(counts.f_score),
        "slot_precision_at_05": precision,
        "slot_recall_at_05": recall,
    }
    if pre_calibration_probs is not None:
        summary["inactive_slot_max_abs_diff"] = inactive_max_err

    if reference_npz_path is not None and str(reference_npz_path).strip():
        ref_bundle = teacher_loader.load_teacher_probs_bundle(reference_npz_path)
        ref_aligned, ref_matched = teacher_loader.align_teacher_probs_to_charts(
            charts, ref_bundle
        )
        per_chart_mae: list[float] = []
        per_chart_max: list[float] = []
        for pred_arr, ref_arr in zip(aligned, ref_aligned, strict=True):
            if pred_arr is None or ref_arr is None:
                continue
            n_b = int(min(pred_arr.shape[0], ref_arr.shape[0]))
            delta = np.abs(
                pred_arr[:n_b].astype(np.float32) - ref_arr[:n_b].astype(np.float32)
            )
            per_chart_mae.append(float(np.mean(delta)))
            per_chart_max.append(float(np.max(delta)))
        summary["reference_verify"] = {
            "path": str(reference_npz_path),
            "matched_charts": ref_matched,
            "mean_chart_mae": float(np.mean(per_chart_mae)) if per_chart_mae else None,
            "max_chart_mae": float(np.max(per_chart_mae)) if per_chart_mae else None,
            "max_abs_diff": float(np.max(per_chart_max)) if per_chart_max else None,
        }
    return summary
