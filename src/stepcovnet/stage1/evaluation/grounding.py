"""Audio-corruption grounding ablation evaluation for ITGPT placement."""

from __future__ import annotations

import typing

import numpy as np
import torch
from torch import nn

from stepcovnet.core import peak_pick, timing_match
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.slot48 import eval as slot48_eval
from stepcovnet.slot48 import slots as ddcl_slots
from stepcovnet.stage1 import constants
from stepcovnet.stage1.evaluation import predict, types


def _corrupt_chart_for_grounding(
    chart: ddcl_datasets.DdclChart,
    idx: int,
    kind: str,
    *,
    seed: int,
    per_chart_zero_spec: dict[int, tuple[tuple[int, ...], np.dtype[typing.Any]]],
) -> ddcl_datasets.DdclChart:
    """Corrupt one chart and reuse its exact ``(shape[1:], dtype)`` on ``zeros``.

    Because ``CORRUPTION_KINDS`` evaluates ``shuffle`` before ``zeros``, recording
    each chart's observed trailing audio shape and dtype during ``shuffle`` lets
    lazy charts allocate ``zeros`` with zero redundant disk/SSD reads and zero
    cross-chart shape/dtype assumptions.
    """
    if kind == "zeros":
        spec = per_chart_zero_spec.get(idx)
        if spec is not None:
            return types.corrupt_chart_audio(
                chart,
                kind,
                seed=seed,
                zero_audio_shape_tail=spec[0],
                zero_audio_dtype=spec[1],
            )
    corrupted = types.corrupt_chart_audio(chart, kind, seed=seed)
    if kind == "shuffle":
        audio = corrupted.beat_audio
        if audio.ndim >= 2:
            per_chart_zero_spec[idx] = (
                tuple(int(d) for d in audio.shape[1:]),
                audio.dtype,
            )
    return corrupted


def evaluate_audio_grounding(
    model: nn.Module | types.SlotPredictor,
    charts: list[ddcl_datasets.DdclChart],
    *,
    threshold: float = constants.THRESHOLD_05,
    thresholds: tuple[float, ...] = types.DEFAULT_THRESHOLDS,
    tolerance_sec: float = timing_match.DEFAULT_TOLERANCE_SEC,
    max_beats: int = constants.MAX_BEATS,
    seed: int = types.DEFAULT_GROUNDING_SEED,
    device: torch.device | None = None,
    amp_dtype: torch.dtype | None = None,
    batch_size: int = 1,
    none_predictions: typing.Sequence[np.ndarray] | None = None,
    beat_vocab_blend_weight: float = 0.0,
    beat_vocab_temp: float = 1.0,
    beat_hmm_alpha: float = 0.0,
    beat_hmm_gamma: float = 0.15,
    beat_hmm_params: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    beat_hmm_gamma_min: float | None = None,
    beat_hmm_gamma_max: float | None = None,
    beat_card_weight: float = 0.0,
    self_cond_passes: int = 1,
    self_cond_mask_ratio: float = 0.0,
    self_cond_blend: float = 1.0,
) -> types.AudioGroundingReport:
    """Run ``none``, ``shuffle``, and ``zeros`` beat-audio grounding checks.

    Args:
        model: PyTorch ITGPT placement model or :class:`SlotPredictor`.
        charts: Loaded beat-grid charts with BPM segments and onset times.
        threshold: Occupancy cutoff for slot F1, decoded timing, and flip rates.
        thresholds: Sweep for ``slot_f1_max``.
        tolerance_sec: Match window in seconds.
        max_beats: Pad cap used at train time.
        seed: Base RNG seed for shuffling and null baselines.
        device: Optional inference device.
        amp_dtype: Optional autocast dtype (default fp32).
        batch_size: Maximum charts scored per length-bucketed forward batch for
            ``nn.Module`` models (controls both the full-split ``none`` pass
            when ``none_predictions`` is None and bounded ``O(batch_size)``
            corrupted chunks for ``shuffle``/``zeros``; default ``1`` keeps
            ``O(1)`` streaming, and values ``<= 0`` clamp to ``1``).
        none_predictions: Optional precomputed uncorrupted predictions aligned
            with ``charts`` to avoid a redundant forward pass.
        beat_vocab_blend_weight: Optional decode-time beat-vocab log-odds blend
            weight applied uniformly across ``none``, ``shuffle``, and ``zeros``.
        beat_vocab_temp: Positive softmax temperature for beat-vocab blending.
        beat_hmm_alpha: Optional Soft Forward-Backward HMM marginal blend weight
            in ``[0, 1]`` (``0.0`` disables).
        beat_hmm_gamma: Non-negative transition prior weight for HMM decoding.
        beat_hmm_params: Optional ``(vocab_patterns, log_uni, log_trans)`` mined
            from the training split (required when ``beat_hmm_alpha > 0.0``).
        beat_hmm_gamma_min: Optional lower dynamic HMM transition exponent bound.
        beat_hmm_gamma_max: Optional upper dynamic HMM transition exponent bound.
        beat_card_weight: Non-negative log-emission weight on
            ``log_softmax(beat_card_logits)`` inside HMM decoding (``0.0``
            disables).
        self_cond_passes: Number of eval refinement passes (``1`` = baseline).
        self_cond_mask_ratio: Fraction in ``[0, 1)`` of highest-entropy beats
            masked between iterative refinement passes.
        self_cond_blend: Logit blend weight in ``[0, 1]`` between Pass-1 and
            Pass-K logits.

    Returns:
        :class:`AudioGroundingReport` across all corruption modes.

    Raises:
        ValueError: If ``charts`` is empty, any chart exceeds ``max_beats``, or
            ``none_predictions`` length does not match ``charts``.
    """
    types.validate_eval_charts(
        charts, max_beats=max_beats, none_predictions=none_predictions
    )
    sc_passes, sc_mask_ratio, sc_blend = predict.resolve_self_cond_args(
        self_cond_passes, self_cond_mask_ratio, self_cond_blend
    )
    chunk_size = max(1, int(batch_size))
    per_chart_zero_spec: dict[int, tuple[tuple[int, ...], np.dtype[typing.Any]]] = {}
    needs_aux_predict = bool(
        float(beat_vocab_blend_weight) > 0.0
        or float(beat_hmm_alpha) > 0.0
        or sc_passes > 1
    )
    use_module_predict = bool(needs_aux_predict or isinstance(model, nn.Module))
    preds_by_kind: dict[str, list[np.ndarray]] = {}
    if use_module_predict:
        for kind in types.CORRUPTION_KINDS:
            if kind == "none" and none_predictions is not None:
                preds_by_kind[kind] = [
                    np.asarray(arr, dtype=np.float32) for arr in none_predictions
                ]
            elif kind == "none":
                pred_all, _, _ = predict.predict_charts_slots_and_holds(
                    model,
                    charts,
                    max_beats=max_beats,
                    batch_size=chunk_size,
                    device=device,
                    amp_dtype=amp_dtype,
                    beat_vocab_blend_weight=beat_vocab_blend_weight,
                    beat_vocab_temp=beat_vocab_temp,
                    beat_hmm_alpha=beat_hmm_alpha,
                    beat_hmm_gamma=beat_hmm_gamma,
                    beat_hmm_params=beat_hmm_params,
                    beat_hmm_gamma_min=beat_hmm_gamma_min,
                    beat_hmm_gamma_max=beat_hmm_gamma_max,
                    beat_card_weight=beat_card_weight,
                    self_cond_passes=sc_passes,
                    self_cond_mask_ratio=sc_mask_ratio,
                    self_cond_blend=sc_blend,
                )
                preds_by_kind[kind] = pred_all
            else:
                kind_preds: list[np.ndarray] = []
                for start in range(0, len(charts), chunk_size):
                    corrupted_chunk = [
                        _corrupt_chart_for_grounding(
                            charts[idx],
                            idx,
                            kind,
                            seed=seed + idx,
                            per_chart_zero_spec=per_chart_zero_spec,
                        )
                        for idx in range(start, min(len(charts), start + chunk_size))
                    ]
                    pred_chunk, _, _ = predict.predict_charts_slots_and_holds(
                        model,
                        corrupted_chunk,
                        max_beats=max_beats,
                        batch_size=chunk_size,
                        device=device,
                        amp_dtype=amp_dtype,
                        beat_vocab_blend_weight=beat_vocab_blend_weight,
                        beat_vocab_temp=beat_vocab_temp,
                        beat_hmm_alpha=beat_hmm_alpha,
                        beat_hmm_gamma=beat_hmm_gamma,
                        beat_hmm_params=beat_hmm_params,
                        beat_hmm_gamma_min=beat_hmm_gamma_min,
                        beat_hmm_gamma_max=beat_hmm_gamma_max,
                        beat_card_weight=beat_card_weight,
                        self_cond_passes=sc_passes,
                        self_cond_mask_ratio=sc_mask_ratio,
                        self_cond_blend=sc_blend,
                    )
                    kind_preds.extend(pred_chunk)
                preds_by_kind[kind] = kind_preds
    else:
        predictor = predict.as_predictor(model, device=device, amp_dtype=amp_dtype)
        for kind in types.CORRUPTION_KINDS:
            if kind == "none" and none_predictions is not None:
                preds_by_kind[kind] = [
                    np.asarray(arr, dtype=np.float32) for arr in none_predictions
                ]
            else:
                preds_by_kind[kind] = [
                    predict.predict_chart_slots(
                        predictor,
                        _corrupt_chart_for_grounding(
                            chart,
                            idx,
                            kind,
                            seed=seed + idx,
                            per_chart_zero_spec=per_chart_zero_spec,
                        ),
                        max_beats=max_beats,
                    )
                    for idx, chart in enumerate(charts)
                ]

    tgt_all = np.concatenate([chart.slots for chart in charts], axis=0)
    rng_null = np.random.default_rng(seed)
    null_pred = types.shuffle_slot_null(tgt_all, rng_null)
    null_counts = types.counts_at_threshold(null_pred, tgt_all, threshold)

    baseline_preds = preds_by_kind["none"]
    conditions: dict[str, types.AudioGroundingConditionReport] = {}
    for kind in types.CORRUPTION_KINDS:
        kind_preds = preds_by_kind[kind]
        pred_all = np.concatenate(kind_preds, axis=0)
        slot_counts, best_f1, best_thr = slot48_eval.sweep_slot_counts(
            pred_all,
            tgt_all,
            threshold=float(threshold),
            thresholds=thresholds,
        )

        event_tp = 0
        event_fp = 0
        event_fn = 0
        total_pred = 0
        total_ref = 0
        tm_matched = 0
        for chart, pred_slots in zip(charts, kind_preds, strict=True):
            ref_times = np.asarray(chart.gt_times_sec, dtype=np.float64)
            timing = chart.effective_timing_segments
            pred_times = (
                ddcl_slots.occupied_center_times(
                    pred_slots,
                    chart.offset_sec,
                    timing,
                    threshold=threshold,
                )
                if timing
                else np.empty((0,), dtype=np.float64)
            )
            counts = peak_pick.match_onsets(
                pred_times,
                ref_times,
                tolerance_sec=tolerance_sec,
            )
            event_tp += counts.true_positives
            event_fp += counts.false_positives
            event_fn += counts.false_negatives
            n_tm_matched, _ = timing_match.timing_match_counts_numpy(
                pred_times,
                ref_times,
                tolerance_sec=tolerance_sec,
            )
            tm_matched += n_tm_matched
            total_pred += int(pred_times.size)
            total_ref += int(ref_times.size)

        micro_event_f1 = peak_pick.OnsetMatchCounts(
            true_positives=event_tp,
            false_positives=event_fp,
            false_negatives=event_fn,
        ).f_score
        micro_tm = timing_match.micro_timing_match_rate(
            tm_matched,
            total_ref,
            total_pred,
        )
        mean_abs_delta, flip_rate, jaccard_dist = types.prediction_shift_stats(
            baseline_preds,
            kind_preds,
            threshold=threshold,
        )
        conditions[kind] = types.AudioGroundingConditionReport(
            corruption=kind,
            slot_f1_at_05=slot_counts.f_score,
            slot_f1_max=best_f1,
            slot_best_threshold=best_thr,
            slot_null_f1_at_05=null_counts.f_score,
            slot_skill_f1_at_05=slot_counts.f_score - null_counts.f_score,
            slot_tp=slot_counts.true_positives,
            slot_fp=slot_counts.false_positives,
            slot_fn=slot_counts.false_negatives,
            micro_event_f1=micro_event_f1,
            micro_timing_match=micro_tm,
            n_pred=total_pred,
            n_ref=total_ref,
            mean_abs_prob_delta=mean_abs_delta,
            slot_flip_rate=flip_rate,
            occupied_jaccard_distance=jaccard_dist,
        )

    none_cond = conditions["none"]
    return types.AudioGroundingReport(
        threshold=float(threshold),
        tolerance_sec=float(tolerance_sec),
        n_charts=len(charts),
        n_beats=int(tgt_all.shape[0]),
        conditions=conditions,
        slot_f1_drop_shuffle=none_cond.slot_f1_at_05
        - conditions["shuffle"].slot_f1_at_05,
        slot_f1_drop_zeros=none_cond.slot_f1_at_05 - conditions["zeros"].slot_f1_at_05,
        event_f1_drop_shuffle=none_cond.micro_event_f1
        - conditions["shuffle"].micro_event_f1,
        event_f1_drop_zeros=none_cond.micro_event_f1
        - conditions["zeros"].micro_event_f1,
    )


__all__ = ["evaluate_audio_grounding"]
