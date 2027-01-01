"""``M-slot48`` scoring, hold-event evaluation, and NPZ persistence."""

from __future__ import annotations

import os
import pathlib
import tempfile
import typing

import numpy as np
import torch
from torch import nn

from stepcovnet import runtime
from stepcovnet.core import hold_duration
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.slot48 import eval as slot48_eval
from stepcovnet.stage1 import constants, datasets
from stepcovnet.stage1.evaluation import forward, predict, shared_prefix, types


def _is_cascade_model(model: object) -> bool:
    """Return True when ``model`` exposes W2-A top-down cascade hooks."""
    unwrapped = getattr(model, "_orig_mod", model)
    return bool(
        isinstance(unwrapped, nn.Module)
        and getattr(unwrapped, "use_hierarchical_cascade", False)
        and getattr(unwrapped, "cascade_head", None) is not None
        and callable(getattr(unwrapped, "encode_audio_prefix", None))
        and callable(getattr(unwrapped, "forward_from_audio_prefix", None))
    )


def _order_group_cascade_indices(
    group_charts: typing.Sequence[ddcl_datasets.DdclChart],
) -> tuple[list[int], list[int]]:
    """Split a song group into top-down cascade order and independent probes."""
    main_meta: list[tuple[float, int, int]] = []
    probe_indices: list[int] = []
    for idx, chart in enumerate(group_charts):
        if str(chart.difficulty).endswith("__riff"):
            probe_indices.append(idx)
            continue
        usable = max(1, int(chart.n_beats))
        target_dens = float(np.sum(chart.slots[:usable])) / float(usable)
        main_meta.append((-target_dens, -int(chart.meter), idx))
    main_meta.sort()
    return [idx for _, _, idx in main_meta], probe_indices


def _predict_cascade_eval_charts(
    model: nn.Module,
    charts: typing.Sequence[ddcl_datasets.DdclChart],
    *,
    max_beats: int,
    difficulty_source: str | None = None,
    device: torch.device | None = None,
    amp_dtype: torch.dtype | None = None,
    include_hold_probs: bool = False,
    out_aux: dict[str, list[np.ndarray]] | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray] | None, list[np.ndarray] | None]:
    """Run top-down predicted-parent cascade scoring grouped by ``song_key``."""
    unwrapped = getattr(model, "_orig_mod", model)
    diff_src = (
        str(difficulty_source)
        if difficulty_source is not None
        else forward.difficulty_source(unwrapped)
    )
    has_hold = bool(
        include_hold_probs and bool(getattr(unwrapped, "hold_event_head", False))
    )
    want_jump = bool(
        out_aux is not None and bool(getattr(unwrapped, "jump_event_head", False))
    )
    if device is not None:
        target_device = runtime.resolve_device(device)
    else:
        first_param = next(unwrapped.parameters(), None)
        target_device = (
            first_param.device if first_param is not None else torch.device("cpu")
        )

    n_charts = len(charts)
    onset_out: list[np.ndarray | None] = [None] * n_charts
    hs_out: list[np.ndarray | None] = [None] * n_charts
    he_out: list[np.ndarray | None] = [None] * n_charts
    jump_out: list[np.ndarray | None] = [None] * n_charts

    by_song: dict[str, list[int]] = {}
    for idx, chart in enumerate(charts):
        by_song.setdefault(str(chart.song_key), []).append(idx)

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for group_indices in by_song.values():
                group_charts = [charts[i] for i in group_indices]
                c_ref = max(group_charts, key=lambda c: int(c.n_beats))
                padded_len = datasets.pad_length(int(c_ref.n_beats), max_beats)
                inputs_1, _, mask_1 = datasets.pack_charts_tensors(
                    [c_ref],
                    max_beats=max_beats,
                    padded_beats=padded_len,
                    difficulty_source=diff_src,
                )
                tensor_inputs_1 = forward.prepare_eval_tensor_inputs(
                    inputs_1, target_device, amp_dtype
                )
                del inputs_1
                max_real = int(mask_1[0].sum().item())
                with runtime.autocast_context(target_device, amp_dtype):
                    prefix = typing.cast(typing.Any, unwrapped).encode_audio_prefix(
                        tensor_inputs_1
                    )
                del tensor_inputs_1
                audio_nz_1 = typing.cast(torch.Tensor, prefix["audio_nonzero"])
                beat_mask_1 = typing.cast(torch.Tensor, prefix["beat_mask"])
                active_gate_1 = (
                    (beat_mask_1.to(dtype=torch.bool) & audio_nz_1.to(dtype=torch.bool))
                    .to(dtype=torch.float32)
                    .unsqueeze(-1)
                )
                bpm_all, diff_all, _ = shared_prefix.pack_scalar_cond_tensors(
                    group_charts,
                    padded_len=padded_len,
                    diff_src=diff_src,
                    device=target_device,
                )
                main_order, probe_order = _order_group_cascade_indices(group_charts)

                cur_parent_probs: torch.Tensor | None = None
                cur_parent_density: torch.Tensor | None = None
                for is_probe, order in ((False, main_order), (True, probe_order)):
                    for local_idx in order:
                        p_probs = None if is_probe else cur_parent_probs
                        p_dens = None if is_probe else cur_parent_density
                        with runtime.autocast_context(target_device, amp_dtype):
                            logits, aux = typing.cast(
                                typing.Any, unwrapped
                            ).forward_from_audio_prefix(
                                prefix,
                                bpm=bpm_all[local_idx : local_idx + 1],
                                difficulty=diff_all[local_idx : local_idx + 1],
                                parent_probs=p_probs,
                                parent_density=p_dens,
                            )
                        extra_buf: dict[str, np.ndarray] = {}
                        probs_np, hs_np, he_np, _, _, _, _ = (
                            shared_prefix.decode_logits_and_aux_to_numpy(
                                logits,
                                aux,
                                audio_nz_mask=audio_nz_1,
                                has_hold=has_hold,
                                want_trans_probs=False,
                                want_subslot_offsets=False,
                                want_card_logits=False,
                                want_hold_dur_logits=False,
                                want_jump_probs=want_jump,
                                extra_aux_out=extra_buf,
                                blend_w=0.0,
                                blend_temp=1.0,
                                vocab_patterns=None,
                            )
                        )
                        n_real_i = min(int(group_charts[local_idx].n_beats), max_real)
                        global_idx = group_indices[local_idx]
                        onset_out[global_idx] = probs_np[0, :n_real_i]
                        if has_hold:
                            assert hs_np is not None and he_np is not None
                            hs_out[global_idx] = hs_np[0, :n_real_i]
                            he_out[global_idx] = he_np[0, :n_real_i]
                        if want_jump and "jump_probs" in extra_buf:
                            jump_out[global_idx] = extra_buf["jump_probs"][0, :n_real_i]
                        if not is_probe:
                            cur_parent_probs = (
                                torch.sigmoid(logits.float()) * active_gate_1
                            ).detach()
                            cur_parent_density = diff_all[local_idx : local_idx + 1]
                del prefix
    finally:
        if was_training:
            model.train()

    final_onset = [typing.cast(np.ndarray, arr) for arr in onset_out]
    final_hs = [typing.cast(np.ndarray, arr) for arr in hs_out] if has_hold else None
    final_he = [typing.cast(np.ndarray, arr) for arr in he_out] if has_hold else None
    if out_aux is not None and want_jump:
        out_aux["jump_probs"] = [typing.cast(np.ndarray, arr) for arr in jump_out]
    return final_onset, final_hs, final_he


def _predict_eval_charts(
    model: nn.Module | types.SlotPredictor,
    charts: list[ddcl_datasets.DdclChart],
    *,
    max_beats: int,
    difficulty_source: str | None = None,
    device: torch.device | None = None,
    amp_dtype: torch.dtype | None = None,
    batch_size: int = 1,
    pad_buckets: typing.Sequence[int] | None = None,
    include_hold_probs: bool = False,
    hold_forward_fn: typing.Callable[
        [dict[str, torch.Tensor]],
        tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None],
    ]
    | None = None,
    out_aux: dict[str, list[np.ndarray]] | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray] | None, list[np.ndarray] | None]:
    """Dispatch eval prediction through top-down cascade when supported."""
    if _is_cascade_model(model):
        return _predict_cascade_eval_charts(
            typing.cast(nn.Module, model),
            charts,
            max_beats=max_beats,
            difficulty_source=difficulty_source,
            device=device,
            amp_dtype=amp_dtype,
            include_hold_probs=include_hold_probs,
            out_aux=out_aux,
        )
    return predict.predict_charts_slots_and_holds(
        model,
        charts,
        max_beats=max_beats,
        difficulty_source=difficulty_source,
        device=device,
        amp_dtype=amp_dtype,
        batch_size=batch_size,
        pad_buckets=pad_buckets,
        include_hold_probs=include_hold_probs,
        hold_forward_fn=hold_forward_fn,
        out_aux=out_aux,
    )


_AUROC_DIRECT_SORT_MAX = 65536
_AUROC_CHUNK_ELEMS = 1 << 20
_AUROC_SORT_LARGE_MIN_MINORITY = 1024


def _binary_auroc_argsort(
    s: np.ndarray, y: np.ndarray, n_pos: int, n_neg: int
) -> float:
    """Compute exact tie-aware Mann-Whitney U AUROC via full argsort."""
    order = np.argsort(s, kind="quicksort")
    s_sorted = s[order]
    y_sorted = y[order]
    is_diff = np.empty(s_sorted.size, dtype=np.bool_)
    is_diff[0] = True
    is_diff[1:] = s_sorted[1:] != s_sorted[:-1]
    starts = np.flatnonzero(is_diff)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = s_sorted.size
    midranks = 0.5 * (starts.astype(np.float64) + ends.astype(np.float64) + 1.0)
    pos_counts = np.add.reduceat(y_sorted.astype(np.int64), starts)
    rank_sum_pos = float(np.dot(midranks, pos_counts))
    u_pos = rank_sum_pos - 0.5 * float(n_pos * (n_pos + 1))
    return float(u_pos / float(n_pos * n_neg))


def _binary_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Compute exact tie-aware Mann-Whitney U AUROC (``NaN`` if single-class).

    For large imbalanced arrays (e.g. hold-event scoring over ``~18M`` slots),
    sorts only the minority class and accumulates ranks over chunked majority
    slices, skipping values strictly outside ``[min(minority), max(minority)]``.
    """
    y = np.asarray(labels, dtype=np.bool_).reshape(-1)
    s = np.asarray(scores).reshape(-1)
    n_pos = int(np.count_nonzero(y))
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    if y.size <= _AUROC_DIRECT_SORT_MAX:
        return _binary_auroc_argsort(s, y, n_pos, n_neg)
    pos_is_small = n_pos <= n_neg
    small = np.sort(s[y] if pos_is_small else s[~y])
    large = s[~y] if pos_is_small else s[y]
    s_min = small[0]
    s_max = small[-1]
    if np.isnan(s_max) or np.isnan(s_min):
        return _binary_auroc_argsort(s, y, n_pos, n_neg)
    n_small = int(small.size)
    if n_small >= _AUROC_SORT_LARGE_MIN_MINORITY:
        # When minority exceeds _AUROC_SORT_LARGE_MIN_MINORITY (e.g. ~45k hold
        # events vs 15M slots), sorting the majority once (SIMD) and running
        # O(n_small log n_large) searches avoids ~30M scalar binary searches.
        large_sorted = np.sort(large)
        n_nan = (
            int(np.count_nonzero(np.isnan(large_sorted)))
            if np.isnan(large_sorted[-1])
            else 0
        )
        valid_large = (
            large_sorted[: large_sorted.size - n_nan] if n_nan else large_sorted
        )
        lo = np.searchsorted(valid_large, small, side="left")
        hi = np.searchsorted(valid_large, small, side="right")
        ties = hi - lo
        if pos_is_small:
            u_pos = float(np.sum(lo, dtype=np.int64)) + 0.5 * float(
                np.sum(ties, dtype=np.int64)
            )
        else:
            n_valid = int(valid_large.size)
            u_pos = (
                float(n_nan * n_small)
                + float(np.sum(n_valid - hi, dtype=np.int64))
                + 0.5 * float(np.sum(ties, dtype=np.int64))
            )
        return float(u_pos / float(n_pos * n_neg))
    n_above = 0
    sum_ranks = 0.0
    for start in range(0, large.size, _AUROC_CHUNK_ELEMS):
        part = large[start : start + _AUROC_CHUNK_ELEMS]
        above = (part > s_max) | np.isnan(part)
        n_above += int(np.count_nonzero(above))
        mid_mask = (part >= s_min) & (~above)
        if np.any(mid_mask):
            mid = part[mid_mask]
            lo = np.searchsorted(small, mid, side="left")
            hi = np.searchsorted(small, mid, side="right")
            sum_ranks += float(np.sum(lo, dtype=np.int64) + np.sum(hi, dtype=np.int64))
    if pos_is_small:
        u_pos = float(n_pos * n_neg) - (float(n_above * n_pos) + 0.5 * sum_ranks)
    else:
        u_pos = float(n_above * n_small) + 0.5 * sum_ranks
    return float(u_pos / float(n_pos * n_neg))


def score_hold_event_predictions(
    hs_preds: typing.Sequence[np.ndarray],
    he_preds: typing.Sequence[np.ndarray],
    charts: typing.Sequence[ddcl_datasets.DdclChart],
    *,
    threshold: float = constants.THRESHOLD_05,
    hold_dur_preds: typing.Sequence[np.ndarray] | None = None,
    jump_preds: typing.Sequence[np.ndarray] | None = None,
) -> dict[str, float]:
    """Compute pooled ``hold_start`` / ``hold_end`` F1, AUROC, and hold-dur metrics."""
    hs_tgts: list[np.ndarray] = []
    he_tgts: list[np.ndarray] = []
    active_tgts: list[np.ndarray] = []
    jump_tgts: list[np.ndarray] = []
    slot_tgts: list[np.ndarray] = []
    hdur_tgts: list[np.ndarray] = []
    for pred, chart in zip(hs_preds, charts, strict=True):
        n_beats = int(pred.shape[0])
        hs_tgts.append(
            chart.hold_start_slots[:n_beats]
            if chart.hold_start_slots is not None
            else np.zeros((n_beats, constants.N_SLOTS), dtype=np.uint8)
        )
        he_tgts.append(
            chart.hold_end_slots[:n_beats]
            if chart.hold_end_slots is not None
            else np.zeros((n_beats, constants.N_SLOTS), dtype=np.uint8)
        )
        active_slots = getattr(chart, "active_hold_slots", None)
        active_tgts.append(
            active_slots[:n_beats]
            if active_slots is not None
            else np.zeros((n_beats, constants.N_SLOTS), dtype=np.uint8)
        )
        jump_slots = getattr(chart, "jump_slots", None)
        jump_tgts.append(
            jump_slots[:n_beats]
            if jump_slots is not None
            else np.zeros((n_beats, constants.N_SLOTS), dtype=np.uint8)
        )
        slot_tgts.append(chart.slots[:n_beats])
        if hold_dur_preds is not None:
            hd = getattr(chart, "hold_dur_slots", None)
            hdur_tgts.append(
                hd[:n_beats]
                if hd is not None
                else np.full((n_beats, constants.N_SLOTS), -100, dtype=np.int8)
            )
    hs_arr = np.concatenate(hs_preds, axis=0)
    hs_tgt_arr = np.concatenate(hs_tgts, axis=0)
    he_arr = np.concatenate(he_preds, axis=0)
    he_tgt_arr = np.concatenate(he_tgts, axis=0)
    active_arr = np.concatenate(active_tgts, axis=0)
    jump_arr = np.concatenate(jump_tgts, axis=0)
    slot_arr = np.concatenate(slot_tgts, axis=0)
    hs_counts, hs_f1_max, hs_best_th = slot48_eval.sweep_slot_counts(
        hs_arr, hs_tgt_arr, threshold=threshold, thresholds=types.DEFAULT_THRESHOLDS
    )
    he_counts, he_f1_max, he_best_th = slot48_eval.sweep_slot_counts(
        he_arr, he_tgt_arr, threshold=threshold, thresholds=types.DEFAULT_THRESHOLDS
    )
    hs_pred = hs_counts.true_positives + hs_counts.false_positives
    hs_ref = hs_counts.true_positives + hs_counts.false_negatives
    he_pred = he_counts.true_positives + he_counts.false_positives
    he_ref = he_counts.true_positives + he_counts.false_negatives

    hs_pos_mask = hs_tgt_arr > 0.5
    he_pos_mask = he_tgt_arr > 0.5
    jump_mask = jump_arr > 0.5
    tap_mask = (slot_arr > 0.5) & (~hs_pos_mask) & (~jump_mask)
    active_or_end_mask = (active_arr > 0.5) | he_pos_mask
    jh_mask = hs_pos_mask | jump_mask

    metrics: dict[str, float] = {
        "hold_start_f1": hs_counts.f_score,
        "hold_start_f1_max": hs_f1_max,
        "hold_start_best_threshold": hs_best_th,
        "hold_start_precision": (
            float(hs_counts.true_positives) / float(hs_pred) if hs_pred > 0 else 0.0
        ),
        "hold_start_recall": (
            float(hs_counts.true_positives) / float(hs_ref) if hs_ref > 0 else 0.0
        ),
        "hold_start_tp": float(hs_counts.true_positives),
        "hold_start_fp": float(hs_counts.false_positives),
        "hold_start_fn": float(hs_counts.false_negatives),
        "hold_start_auroc": _binary_auroc(hs_arr, hs_pos_mask),
        "hold_end_f1": he_counts.f_score,
        "hold_end_f1_max": he_f1_max,
        "hold_end_best_threshold": he_best_th,
        "hold_end_precision": (
            float(he_counts.true_positives) / float(he_pred) if he_pred > 0 else 0.0
        ),
        "hold_end_recall": (
            float(he_counts.true_positives) / float(he_ref) if he_ref > 0 else 0.0
        ),
        "hold_end_tp": float(he_counts.true_positives),
        "hold_end_fp": float(he_counts.false_positives),
        "hold_end_fn": float(he_counts.false_negatives),
        "hold_end_auroc": _binary_auroc(he_arr, he_pos_mask),
        "hold_end_active_auroc": _binary_auroc(
            he_arr[active_or_end_mask], he_pos_mask[active_or_end_mask]
        )
        if np.any(active_or_end_mask)
        else float("nan"),
        "jump_vs_hold_start_auroc": _binary_auroc(hs_arr[jh_mask], hs_pos_mask[jh_mask])
        if np.any(jh_mask)
        else float("nan"),
        "hold_prob_mean_on_hs": (
            float(np.mean(hs_arr[hs_pos_mask])) if np.any(hs_pos_mask) else float("nan")
        ),
        "hold_prob_mean_on_jump": (
            float(np.mean(hs_arr[jump_mask])) if np.any(jump_mask) else float("nan")
        ),
        "hold_prob_mean_on_tap": (
            float(np.mean(hs_arr[tap_mask])) if np.any(tap_mask) else float("nan")
        ),
    }
    if hold_dur_preds is not None and hdur_tgts:
        hd_logits = np.concatenate(hold_dur_preds, axis=0).astype(np.float64)
        hd_tgt = np.concatenate(hdur_tgts, axis=0).astype(np.int64)
        valid_hd = hd_tgt >= 0
        if np.any(valid_hd):
            v_logits = hd_logits[valid_hd]
            v_tgt = hd_tgt[valid_hd]
            pred_cls = np.argmax(v_logits, axis=-1)
            metrics["hold_dur_top1_acc"] = float(np.mean(pred_cls == v_tgt))
            shifted = v_logits - np.max(v_logits, axis=-1, keepdims=True)
            exp_l = np.exp(shifted)
            probs = exp_l / np.sum(exp_l, axis=-1, keepdims=True)
            centers = np.asarray(hold_duration.HOLD_DUR_CENTERS_BEATS, dtype=np.float64)
            pred_beats = probs @ centers
            tgt_beats = centers[v_tgt]
            metrics["hold_dur_mae_beats"] = float(
                np.mean(np.abs(pred_beats - tgt_beats))
            )
    if jump_preds is not None:
        jmp_pred_arr = np.concatenate(jump_preds, axis=0)
        jmp_counts, jmp_f1_max, jmp_best_th = slot48_eval.sweep_slot_counts(
            jmp_pred_arr,
            jump_arr,
            threshold=threshold,
            thresholds=types.DEFAULT_THRESHOLDS,
        )
        onset_mask = slot_arr > 0.5
        metrics["jump_f1"] = jmp_counts.f_score
        metrics["jump_f1_max"] = jmp_f1_max
        metrics["jump_best_threshold"] = jmp_best_th
        metrics["jump_auroc"] = _binary_auroc(jmp_pred_arr, jump_mask)
        metrics["jump_on_onset_auroc"] = (
            _binary_auroc(jmp_pred_arr[onset_mask], jump_mask[onset_mask])
            if np.any(onset_mask)
            else float("nan")
        )
    return metrics


def evaluate_slot48(
    model: nn.Module | types.SlotPredictor,
    charts: list[ddcl_datasets.DdclChart],
    *,
    seed: int = 42,
    max_beats: int = constants.MAX_BEATS,
    device: torch.device | None = None,
    amp_dtype: torch.dtype | None = None,
    batch_size: int = 1,
    pad_buckets: typing.Sequence[int] | None = None,
    none_predictions: typing.Sequence[np.ndarray] | None = None,
) -> types.Slot48EvalReport:
    """Pool ``M-slot48`` over full-chart ITGPT predictions.

    Args:
        model: Trained PyTorch placement model or :class:`SlotPredictor`.
        charts: Loaded val charts.
        seed: Null-shuffle seed.
        max_beats: Pad cap used at train time.
        device: Optional inference device.
        amp_dtype: Optional autocast dtype (default ``None`` / fp32).
        batch_size: Maximum charts per length-bucketed batch for ``nn.Module``.
        pad_buckets: Optional static pad bucket lengths.
        none_predictions: Optional precomputed predictions aligned with
            ``charts``.

    Returns:
        Pooled :class:`Slot48EvalReport`.

    Raises:
        ValueError: If ``charts`` is empty or ``none_predictions`` length
            mismatches ``charts``.
    """
    types.validate_eval_charts(charts, none_predictions=none_predictions)
    if none_predictions is not None:
        pred_parts = [np.asarray(arr, dtype=np.float32) for arr in none_predictions]
    else:
        pred_parts, _, _ = _predict_eval_charts(
            model,
            charts,
            max_beats=max_beats,
            device=device,
            amp_dtype=amp_dtype,
            batch_size=batch_size,
            pad_buckets=pad_buckets,
            include_hold_probs=False,
        )
    tgt_parts = [
        chart.slots[: int(pred.shape[0])]
        for chart, pred in zip(charts, pred_parts, strict=True)
    ]
    return slot48_eval.score_slot48_predictions(
        pred_parts,
        tgt_parts,
        seed=seed,
        threshold_primary=constants.THRESHOLD_05,
        thresholds=types.DEFAULT_THRESHOLDS,
        citation="omalley2026itgpt",
        published_f1_at_05=constants.PUBLISHED_F1_AT_05_EXPANDED,
        published_f1_max=constants.PUBLISHED_F1_MAX_EXPANDED,
    )


def evaluate_slot48_and_holds(
    model: nn.Module,
    charts: list[ddcl_datasets.DdclChart],
    *,
    seed: int = 42,
    max_beats: int = constants.MAX_BEATS,
    difficulty_source: str | None = None,
    device: torch.device | None = None,
    amp_dtype: torch.dtype | None = None,
    threshold: float = constants.THRESHOLD_05,
    batch_size: int = 1,
    pad_buckets: typing.Sequence[int] | None = None,
    hold_forward_fn: typing.Callable[
        [dict[str, torch.Tensor]],
        tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None],
    ]
    | None = None,
) -> tuple[types.Slot48EvalReport, dict[str, float]]:
    """Evaluate ``M-slot48`` and hold-event metrics in a single forward pass.

    Args:
        model: Placement model (uses ``forward_with_hold_probs`` once when
            ``hold_event_head=True``).
        charts: Non-empty evaluation charts.
        seed: Null-shuffle seed.
        max_beats: Pad cap used at train time.
        difficulty_source: Optional override for chart difficulty conditioning.
        device: Inference device override.
        amp_dtype: Optional autocast dtype.
        threshold: Probability cutoff for hold-event metrics.
        batch_size: Maximum charts per length-bucketed forward pass.
        pad_buckets: Optional static pad bucket lengths.
        hold_forward_fn: Optional compiled ``forward_with_hold_probs`` callable.

    Returns:
        Tuple ``(slot48_report, hold_metrics)`` where ``hold_metrics`` is
        ``{}`` when ``hold_event_head`` is disabled.

    Raises:
        ValueError: If ``charts`` is empty.
    """
    types.validate_eval_charts(charts)
    unwrapped = getattr(model, "_orig_mod", model)
    pred_aux: dict[str, list[np.ndarray]] | None = (
        {}
        if (
            getattr(unwrapped, "use_hold_duration_head", False)
            or getattr(unwrapped, "hold_dur_head", None) is not None
            or getattr(unwrapped, "jump_event_head", False)
        )
        else None
    )
    pred_parts, hs_preds, he_preds = _predict_eval_charts(
        model,
        charts,
        max_beats=max_beats,
        difficulty_source=difficulty_source,
        device=device,
        amp_dtype=amp_dtype,
        batch_size=batch_size,
        pad_buckets=pad_buckets,
        include_hold_probs=True,
        hold_forward_fn=hold_forward_fn,
        out_aux=pred_aux,
    )
    tgt_parts = [
        chart.slots[: int(pred.shape[0])]
        for chart, pred in zip(charts, pred_parts, strict=True)
    ]
    slot_report = slot48_eval.score_slot48_predictions(
        pred_parts,
        tgt_parts,
        seed=seed,
        threshold_primary=constants.THRESHOLD_05,
        thresholds=types.DEFAULT_THRESHOLDS,
        citation="omalley2026itgpt",
        published_f1_at_05=constants.PUBLISHED_F1_AT_05_EXPANDED,
        published_f1_max=constants.PUBLISHED_F1_MAX_EXPANDED,
    )
    hdur_preds = pred_aux.get("hold_dur_logits") if pred_aux is not None else None
    jump_preds = pred_aux.get("jump_probs") if pred_aux is not None else None
    hold_metrics = (
        score_hold_event_predictions(
            hs_preds,
            he_preds,
            charts,
            threshold=threshold,
            hold_dur_preds=hdur_preds,
            jump_preds=jump_preds,
        )
        if hs_preds is not None and he_preds is not None
        else {}
    )
    return slot_report, hold_metrics


def evaluate_hold_event_slots(
    model: nn.Module,
    charts: list[ddcl_datasets.DdclChart],
    *,
    max_beats: int = constants.MAX_BEATS,
    difficulty_source: str | None = None,
    device: torch.device | None = None,
    amp_dtype: torch.dtype | None = None,
    threshold: float = constants.THRESHOLD_05,
    batch_size: int = 1,
    pad_buckets: typing.Sequence[int] | None = None,
) -> dict[str, float]:
    """Evaluate 48-slot precision/recall/F1 for ``hold_start`` and ``hold_end``.

    Args:
        model: Placement model (returns ``{}`` if ``hold_event_head`` is False).
        charts: Evaluation charts.
        max_beats: Pad cap used at train time.
        difficulty_source: Optional override for chart difficulty conditioning.
        device: Inference device override.
        amp_dtype: Optional autocast dtype.
        threshold: Probability cutoff (default ``0.5``).
        batch_size: Maximum charts per length-bucketed forward pass.
        pad_buckets: Optional static pad bucket lengths.

    Returns:
        Dictionary with ``hold_start_{f1,precision,recall,tp,fp,fn}`` and
        ``hold_end_{f1,precision,recall,tp,fp,fn}``, or ``{}`` when disabled.
    """
    if not charts:
        return {}
    _, hs_preds, he_preds = _predict_eval_charts(
        model,
        charts,
        max_beats=max_beats,
        difficulty_source=difficulty_source,
        device=device,
        amp_dtype=amp_dtype,
        batch_size=batch_size,
        pad_buckets=pad_buckets,
        include_hold_probs=True,
    )
    if hs_preds is None or he_preds is None:
        return {}
    return score_hold_event_predictions(hs_preds, he_preds, charts, threshold=threshold)


def save_val_probs_npz(
    path: str | os.PathLike[str],
    charts: typing.Sequence[ddcl_datasets.DdclChart],
    onset_probs: typing.Sequence[np.ndarray],
    *,
    hold_start_probs: typing.Sequence[np.ndarray] | None = None,
    hold_end_probs: typing.Sequence[np.ndarray] | None = None,
    beat_transition_probs: typing.Sequence[np.ndarray] | None = None,
    jump_probs: typing.Sequence[np.ndarray] | None = None,
) -> pathlib.Path:
    """Save compact float16 per-chart probabilities and metadata to ``.npz``.

    Stores concatenated per-beat arrays ``(total_beats, 48)`` alongside
    per-chart metadata (``n_beats``, ``chart_offsets``, ``song_keys``,
    ``difficulties``, ``meters``, ``target_density``) and optional
    ``beat_transition_probs`` ``(total_beats,)`` so ``np.load(...,
    allow_pickle=False)`` loads cleanly without pickled object arrays.

    Args:
        path: Output ``.npz`` file path.
        charts: Evaluated charts aligned with ``onset_probs``.
        onset_probs: Per-chart slot probabilities ``(n_beats_i, 48)``.
        hold_start_probs: Optional per-chart hold-start probabilities.
        hold_end_probs: Optional per-chart hold-end probabilities.
        beat_transition_probs: Optional per-chart repeat-pattern probabilities
            ``(n_beats_i,)`` (from ``sigmoid(beat_transition_logits)``).

    Returns:
        Written :class:`pathlib.Path`.

    Raises:
        ValueError: If ``charts`` is empty or sequence lengths mismatch.
    """
    types.validate_eval_charts(charts, none_predictions=onset_probs)
    if hold_start_probs is not None and len(hold_start_probs) != len(charts):
        raise ValueError(
            f"hold_start_probs length ({len(hold_start_probs)}) != charts length ({len(charts)})"
        )
    if hold_end_probs is not None and len(hold_end_probs) != len(charts):
        raise ValueError(
            f"hold_end_probs length ({len(hold_end_probs)}) != charts length ({len(charts)})"
        )
    if beat_transition_probs is not None and len(beat_transition_probs) != len(charts):
        raise ValueError(
            f"beat_transition_probs length ({len(beat_transition_probs)}) != "
            f"charts length ({len(charts)})"
        )

    n_beats_arr = np.asarray(
        [
            int(min(chart.n_beats, prob.shape[0]))
            for chart, prob in zip(charts, onset_probs, strict=True)
        ],
        dtype=np.int32,
    )
    chart_offsets = np.zeros(len(charts) + 1, dtype=np.int64)
    np.cumsum(n_beats_arr, out=chart_offsets[1:])
    onset_cat = np.concatenate(
        [
            np.asarray(prob[:n_b], dtype=np.float16)
            for prob, n_b in zip(onset_probs, n_beats_arr, strict=True)
        ],
        axis=0,
    )
    targets_cat = np.concatenate(
        [
            np.asarray(chart.slots[:n_b], dtype=np.float16)
            for chart, n_b in zip(charts, n_beats_arr, strict=True)
        ],
        axis=0,
    )
    target_density = np.asarray(
        [
            float(np.sum(chart.slots[:n_b])) / float(max(1, int(n_b)))
            for chart, n_b in zip(charts, n_beats_arr, strict=True)
        ],
        dtype=np.float32,
    )
    payload: dict[str, np.ndarray] = {
        "onset_probs": onset_cat,
        "targets": targets_cat,
        "song_keys": np.asarray([chart.song_key for chart in charts]),
        "difficulties": np.asarray([chart.difficulty for chart in charts]),
        "meters": np.asarray([int(chart.meter) for chart in charts], dtype=np.int32),
        "n_beats": n_beats_arr,
        "chart_offsets": chart_offsets,
        "target_density": target_density,
    }
    if hold_start_probs is not None:
        payload["hold_start_probs"] = np.concatenate(
            [
                np.asarray(prob[:n_b], dtype=np.float16)
                for prob, n_b in zip(hold_start_probs, n_beats_arr, strict=True)
            ],
            axis=0,
        )
    if hold_end_probs is not None:
        payload["hold_end_probs"] = np.concatenate(
            [
                np.asarray(prob[:n_b], dtype=np.float16)
                for prob, n_b in zip(hold_end_probs, n_beats_arr, strict=True)
            ],
            axis=0,
        )
    if beat_transition_probs is not None:
        payload["beat_transition_probs"] = np.concatenate(
            [
                np.asarray(prob[:n_b], dtype=np.float16).reshape(int(n_b))
                for prob, n_b in zip(beat_transition_probs, n_beats_arr, strict=True)
            ],
            axis=0,
        )
    if jump_probs is not None:
        if len(jump_probs) != len(charts):
            raise ValueError(
                f"jump_probs length ({len(jump_probs)}) != charts length ({len(charts)})"
            )
        payload["jump_probs"] = np.concatenate(
            [
                np.asarray(prob[:n_b], dtype=np.float16)
                for prob, n_b in zip(jump_probs, n_beats_arr, strict=True)
            ],
            axis=0,
        )
    out_path = pathlib.Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=out_path.parent,
        prefix=f".{out_path.stem}.",
        suffix=".tmp.npz",
        delete=False,
    ) as handle:
        tmp_path = pathlib.Path(handle.name)
    try:
        with tmp_path.open("wb") as handle:
            typing.cast(typing.Any, np.savez_compressed)(handle, **payload)
            handle.flush()
        tmp_path.replace(out_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return out_path


def report_as_dict(
    report: types.Slot48EvalReport, *, weights: str
) -> dict[str, object]:
    """Serialize a report with ITGPT Table 2 citations.

    Args:
        report: Pooled ``M-slot48`` scores.
        weights: Checkpoint label (``last``, ``best``, ``best_slot_f1``, ``eval``).

    Returns:
        JSON-serializable mapping.
    """
    return slot48_eval.report_as_dict(
        report,
        weights=weights,
        citation="omalley2026itgpt",
        published_f1_at_05=constants.PUBLISHED_F1_AT_05_EXPANDED,
        published_f1_max=constants.PUBLISHED_F1_MAX_EXPANDED,
    )


__all__ = [
    "evaluate_hold_event_slots",
    "evaluate_slot48",
    "evaluate_slot48_and_holds",
    "report_as_dict",
    "save_val_probs_npz",
    "score_hold_event_predictions",
]
