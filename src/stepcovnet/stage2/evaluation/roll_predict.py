"""Parallel post-decode roll (``4``) probability scoring and row conversion."""

from __future__ import annotations

import gc
import json
import pathlib
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch import nn

from stepcovnet import runtime
from stepcovnet.stage2 import config, constants, datasets, hold_state, models
from stepcovnet.stage2.evaluation import eval_common, itgpt_eval

DEFAULT_ROLL_THRESHOLD = 0.5


def model_has_roll_head(model: nn.Module) -> bool:
    """Return True when ``model`` (or its wrapped ``_orig_mod``) has a ``roll_head``."""
    raw = getattr(model, "_orig_mod", model)
    return getattr(raw, "roll_head", None) is not None


def _rebuild_decoded_chart(
    chart: datasets.SelectionChart,
    codes: np.ndarray,
    ds: config.SelectionDatasetConfig,
) -> datasets.SelectionChart:
    """Construct a lightweight SelectionChart copy reflecting decoded ``codes``."""
    codes_arr = np.asarray(codes, dtype=np.int64).reshape(-1)
    h_states = hold_state.compute_causal_hold_states(codes_arr)
    recency = hold_state.compute_causal_panel_recency(codes_arr, chart.beats)
    f_stance = (
        hold_state.compute_causal_foot_stance(codes_arr, chart.beats, chart.times_sec)
        if ds.use_foot_stance_input
        else None
    )
    return datasets.SelectionChart(
        song_key=chart.song_key,
        difficulty=chart.difficulty,
        meter=chart.meter,
        bpm=chart.bpm,
        density=chart.density,
        times_sec=chart.times_sec,
        beats=chart.beats,
        arrow_codes=codes_arr,
        delta_beat_prev=chart.delta_beat_prev,
        delta_beat_next=chart.delta_beat_next,
        beat_phase=chart.beat_phase,
        hold_states=h_states,
        audio_path=chart.audio_path,
        panel_recency=recency,
        foot_stance=f_stance,
        s1_hold_start_probs=chart.s1_hold_start_probs,
        s1_hold_end_probs=chart.s1_hold_end_probs,
        s1_slot_probs=chart.s1_slot_probs,
        motif_prior_alpha=chart.motif_prior_alpha,
        motif_prior_min_sim=chart.motif_prior_min_sim,
        _song_audio_loader=chart._song_audio_loader,
    )


def _predict_single_model_roll_probs(
    model: nn.Module,
    chart: datasets.SelectionChart,
    experiment: config.SelectionExperimentConfig,
    codes: np.ndarray,
    *,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    full_left_context: bool = False,
) -> np.ndarray | None:
    """Run one parallel sliding-window pass and return ``(N, 4)`` sigmoid roll probs."""
    n = int(codes.shape[0])
    if n == 0 or not model_has_roll_head(model):
        return None
    ds = experiment.dataset
    mc = experiment.model
    dec_chart = _rebuild_decoded_chart(chart, codes, ds)
    prev_seq = dec_chart.get_mirrored_prev_tokens(0)
    aux_seq = datasets.build_aux_features(dec_chart, ds, mirror_mode=0)

    aud_seq: np.ndarray | None = None
    if ds.audio_feature_type != constants.AUDIO_TYPE_NONE:
        aud_seq = eval_common.gather_itgpt_step_audio(
            dec_chart,
            ds,
            mc=mc,
            audio_corruption=constants.GROUNDING_NONE,
            corruption_seed=0,
        )

    use_v3 = bool(ds.use_motif_input and ds.motif_version >= 3)
    cf_seq: np.ndarray | None = None
    ct_seq: np.ndarray | None = None
    cv_seq: np.ndarray | None = None
    if use_v3:
        cf_seq, ct_seq, cv_seq = dec_chart.get_motif_v3_candidates(ds, mirror_mode=0)

    ctx = max(1, int(ds.context_len))
    windows = itgpt_eval.compute_itgpt_sliding_windows(
        n, ctx, full_left_context=full_left_context
    )
    out_probs = np.zeros((n, constants.N_PANELS), dtype=np.float32)

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for w_start, w_end, write_from in windows:
                prev_t = torch.from_numpy(
                    np.array(prev_seq[w_start:w_end], copy=True)[None, :]
                ).to(device)
                aux_t = torch.from_numpy(
                    np.array(aux_seq[w_start:w_end], copy=True)[None, :, :]
                ).to(device)
                call_kw: dict[str, Any] = {
                    "step_aux": aux_t,
                    "return_future": False,
                }
                if aud_seq is not None:
                    call_kw["step_audio"] = eval_common.to_audio_tensor(
                        aud_seq[w_start:w_end][None, ...], device, amp_dtype
                    )
                if cf_seq is not None and ct_seq is not None and cv_seq is not None:
                    call_kw["motif_cand_feats"] = torch.from_numpy(
                        np.array(cf_seq[w_start:w_end], copy=True)[None, ...]
                    ).to(device)
                    call_kw["motif_cand_targets"] = torch.from_numpy(
                        np.array(ct_seq[w_start:w_end], copy=True)[None, ...]
                    ).to(device)
                    call_kw["motif_cand_valid"] = torch.from_numpy(
                        np.array(cv_seq[w_start:w_end], copy=True)[None, ...]
                    ).to(device)
                with runtime.autocast_context(device, amp_dtype):
                    out = model(prev_t, aux_t, **call_kw)
                roll_logits = out.get("roll_logits")
                if roll_logits is None:
                    return None
                probs_w = torch.sigmoid(roll_logits[0].float()).detach().cpu().numpy()
                out_probs[w_start + write_from : w_end] = probs_w[write_from:]
    finally:
        if was_training:
            model.train()
    return out_probs


def predict_chart_roll_probs(
    loaded_models: Sequence[tuple[nn.Module, config.SelectionExperimentConfig]],
    charts: Sequence[datasets.SelectionChart],
    weights: Sequence[float],
    codes: np.ndarray,
    *,
    device: torch.device,
    precision: str | None = "auto",
    full_left_context: bool = False,
) -> np.ndarray | None:
    """Compute weighted ``(N, 4)`` roll probabilities across roll-capable members.

    Fast-returns ``None`` when no member has ``roll_head`` or when ``codes``
    contains zero sustain starts (digit ``2``).
    """
    codes_arr = np.asarray(codes, dtype=np.int64).reshape(-1)
    if codes_arr.size == 0:
        return None
    if not np.any(constants.ARROW_TO_DIGITS[np.clip(codes_arr, 0, 255)] == 2):
        return None
    roll_indices = [
        idx for idx, (mdl, _exp) in enumerate(loaded_models) if model_has_roll_head(mdl)
    ]
    if not roll_indices:
        return None

    amp_dtype = eval_common.resolve_eval_amp_dtype(device, precision)
    acc = np.zeros((codes_arr.size, constants.N_PANELS), dtype=np.float32)
    w_sum = 0.0
    for idx in roll_indices:
        mdl, exp = loaded_models[idx]
        w = max(0.0, float(weights[idx]))
        probs_m = _predict_single_model_roll_probs(
            mdl,
            charts[idx],
            exp,
            codes_arr,
            device=device,
            amp_dtype=amp_dtype,
            full_left_context=full_left_context,
        )
        if probs_m is None:
            continue
        eff_w = w if w > 0.0 else 1.0
        acc += eff_w * probs_m
        w_sum += eff_w
    if w_sum <= 0.0:
        return None
    return acc / w_sum


def apply_rolls_to_arrow_rows(
    arrow_rows: Sequence[str],
    roll_probs: np.ndarray | None,
    *,
    threshold: float = DEFAULT_ROLL_THRESHOLD,
) -> list[str]:
    """Promote sustain-head ``'2'`` characters to roll-head ``'4'`` using ``roll_probs``.

    Only panels that already hold ``'2'`` are eligible; taps (``'1'``),
    tails (``'3'``), and blanks (``'0'``) are never modified. Passing
    ``roll_probs=None`` or ``threshold > 1.0`` returns ``list(arrow_rows)``.
    """
    rows = [str(r) for r in arrow_rows]
    thr = float(threshold)
    if roll_probs is None or thr > 1.0 or not rows:
        return rows
    probs = np.asarray(roll_probs, dtype=np.float32)
    if probs.shape != (len(rows), constants.N_PANELS):
        raise ValueError(
            f"roll_probs shape {probs.shape} does not match ({len(rows)}, {constants.N_PANELS})"
        )
    out: list[str] = []
    for t_idx, row in enumerate(rows):
        if "2" not in row:
            out.append(row)
            continue
        chars = list(row)
        for p_idx in range(constants.N_PANELS):
            if chars[p_idx] == "2" and float(probs[t_idx, p_idx]) >= thr:
                chars[p_idx] = "4"
        out.append("".join(chars))
    return out


DEFAULT_ROLL_CALIBRATION_THRESHOLDS: tuple[float, ...] = tuple(
    round(0.20 + 0.05 * i, 2) for i in range(15)
)


def _binary_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute exact step-wise average precision (PR-AUC) in pure NumPy."""
    n_pos = int(np.sum(y_true > 0.5))
    if n_pos == 0 or y_true.size == 0:
        return float("nan")
    order = np.argsort(-y_score, kind="mergesort")
    yt = (y_true[order] > 0.5).astype(np.float64)
    tp = np.cumsum(yt)
    ranks = np.arange(1, yt.size + 1, dtype=np.float64)
    prec = tp / ranks
    return float(np.sum(prec * yt) / float(n_pos))


def _binary_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute exact tie-aware Mann-Whitney ROC-AUC in pure NumPy."""
    pos_mask = y_true > 0.5
    n_pos = int(np.sum(pos_mask))
    n_neg = int(y_true.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    sorted_pos = pos_mask[order]
    ranks = np.empty(sorted_scores.size, dtype=np.float64)
    i = 0
    n = int(sorted_scores.size)
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (float(i + 1) + float(j))
        ranks[i:j] = avg_rank
        i = j
    rank_sum_pos = float(np.sum(ranks[sorted_pos]))
    return float((rank_sum_pos - 0.5 * n_pos * (n_pos + 1)) / (n_pos * n_neg))


def compute_roll_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    thresholds: Sequence[float] = DEFAULT_ROLL_CALIBRATION_THRESHOLDS,
) -> dict[str, Any]:
    """Compute PR-AUC, ROC-AUC, BCE, and threshold sweep for sustain-head rolls."""
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64).reshape(-1), 1e-7, 1.0 - 1e-7)
    n_total = int(yt.size)
    n_pos = int(np.sum(yt > 0.5))
    bce = (
        float(-np.mean(yt * np.log(yp) + (1.0 - yt) * np.log(1.0 - yp)))
        if n_total > 0
        else float("nan")
    )
    sweep: list[dict[str, float]] = []
    best_entry: dict[str, float] | None = None
    for thr in thresholds:
        t_val = float(thr)
        pred = yp >= t_val
        tp = int(np.sum(pred & (yt > 0.5)))
        fp = int(np.sum(pred & (yt <= 0.5)))
        fn = int(np.sum((~pred) & (yt > 0.5)))
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        pred_rate = float(np.mean(pred)) if n_total > 0 else 0.0
        entry = {
            "threshold": t_val,
            "f1": f1,
            "precision": prec,
            "recall": rec,
            "pred_rate": pred_rate,
        }
        sweep.append(entry)
        if best_entry is None or f1 > best_entry["f1"]:
            best_entry = entry

    at_half = next(
        (e for e in sweep if abs(e["threshold"] - 0.5) < 1e-9),
        best_entry
        or {
            "threshold": 0.5,
            "f1": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "pred_rate": 0.0,
        },
    )
    best = best_entry or at_half
    return {
        "n_sustain_panels": n_total,
        "n_roll_panels": n_pos,
        "roll_rate": float(n_pos / n_total) if n_total > 0 else 0.0,
        "bce": bce,
        "pr_auc": _binary_pr_auc(yt, yp),
        "roc_auc": _binary_roc_auc(yt, yp),
        "best_threshold": float(best["threshold"]),
        "best_f1": float(best["f1"]),
        "best_precision": float(best["precision"]),
        "best_recall": float(best["recall"]),
        "at_0_5": at_half,
        "thresholds": sweep,
    }


def evaluate_roll_head(
    model: nn.Module,
    charts: Sequence[datasets.SelectionChart],
    experiment: config.SelectionExperimentConfig,
    *,
    device: torch.device,
    precision: str | None = "auto",
    thresholds: Sequence[float] = DEFAULT_ROLL_CALIBRATION_THRESHOLDS,
    full_left_context: bool = False,
) -> dict[str, Any] | None:
    """Evaluate a checkpoint's ``roll_head`` over sustain-head panels on ``charts``."""
    if not model_has_roll_head(model):
        return None
    y_true_parts: list[np.ndarray] = []
    y_prob_parts: list[np.ndarray] = []
    for ch in charts:
        if ch.n_steps == 0:
            continue
        digits = constants.ARROW_TO_DIGITS[np.clip(ch.arrow_codes, 0, 255)]
        sustain_mask = digits == 2
        if not np.any(sustain_mask):
            continue
        probs = predict_chart_roll_probs(
            [(model, experiment)],
            [ch],
            [1.0],
            ch.arrow_codes,
            device=device,
            precision=precision,
            full_left_context=full_left_context,
        )
        if probs is None:
            continue
        r_true = (
            ch.roll_targets
            if ch.roll_targets is not None
            else np.zeros((ch.n_steps, constants.N_PANELS), dtype=np.float32)
        )
        y_true_parts.append(r_true[sustain_mask])
        y_prob_parts.append(probs[sustain_mask])
    if not y_true_parts:
        return compute_roll_metrics(
            np.zeros((0,), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            thresholds=thresholds,
        )
    return compute_roll_metrics(
        np.concatenate(y_true_parts, axis=0),
        np.concatenate(y_prob_parts, axis=0),
        thresholds=thresholds,
    )


def evaluate_roll_head_ensemble(
    checkpoint_paths: Sequence[str | pathlib.Path],
    weights: Sequence[float] | None = None,
    *,
    split: str = "val",
    device: str | torch.device = "auto",
    precision: str | None = "auto",
    max_charts: int | None = None,
    thresholds: Sequence[float] = DEFAULT_ROLL_CALIBRATION_THRESHOLDS,
) -> dict[str, Any]:
    """Evaluate and calibrate a weighted multi-checkpoint roll-head ensemble.

    Loads each roll-capable checkpoint sequentially so arbitrarily large
    ensembles fit comfortably inside a single GPU, skipping members trained
    without ``use_roll_head``.
    """
    paths = [pathlib.Path(p) for p in checkpoint_paths]
    if not paths:
        raise ValueError("checkpoint_paths must not be empty")
    raw_weights = (
        [float(w) for w in weights]
        if weights is not None
        else [1.0 / float(len(paths))] * len(paths)
    )
    if len(raw_weights) != len(paths):
        raise ValueError(
            f"weights length {len(raw_weights)} != checkpoints length {len(paths)}"
        )

    dev = (
        device
        if isinstance(device, torch.device)
        else torch.device(runtime.resolve_device(str(device)))
    )
    y_true_ref: np.ndarray | None = None
    member_reports: list[dict[str, Any]] = []
    member_probs: list[np.ndarray] = []
    member_weights: list[float] = []
    n_charts_eval = 0

    for ckpt_path, raw_w in zip(paths, raw_weights, strict=True):
        mdl, exp, _meta = models.load_selection_checkpoint(ckpt_path, device=dev)
        try:
            if not model_has_roll_head(mdl):
                continue
            ds_cfg = exp.dataset
            ds_cfg.lazy_audio_cache_size = max(
                1, min(int(ds_cfg.lazy_audio_cache_size), 64)
            )
            charts = datasets.load_selection_split(ds_cfg, split=split)
            if max_charts is not None:
                charts = charts[: int(max_charts)]
            n_charts_eval = len(charts)

            y_true_parts: list[np.ndarray] = []
            y_prob_parts: list[np.ndarray] = []
            for ch in charts:
                if ch.n_steps == 0:
                    continue
                digits = constants.ARROW_TO_DIGITS[np.clip(ch.arrow_codes, 0, 255)]
                sustain_mask = digits == 2
                if not np.any(sustain_mask):
                    continue
                probs = predict_chart_roll_probs(
                    [(mdl, exp)],
                    [ch],
                    [1.0],
                    ch.arrow_codes,
                    device=dev,
                    precision=precision,
                )
                if probs is None:
                    continue
                r_true = (
                    ch.roll_targets
                    if ch.roll_targets is not None
                    else np.zeros((ch.n_steps, constants.N_PANELS), dtype=np.float32)
                )
                y_true_parts.append(r_true[sustain_mask])
                y_prob_parts.append(probs[sustain_mask])
            y_true_m = (
                np.concatenate(y_true_parts, axis=0).astype(np.float64)
                if y_true_parts
                else np.zeros((0,), dtype=np.float64)
            )
            y_prob_m = (
                np.concatenate(y_prob_parts, axis=0).astype(np.float64)
                if y_prob_parts
                else np.zeros((0,), dtype=np.float64)
            )
            if y_true_ref is None:
                y_true_ref = y_true_m
            elif y_true_m.shape != y_true_ref.shape:
                raise ValueError(
                    f"Roll target count mismatch for {ckpt_path}: "
                    f"{y_true_m.shape} != {y_true_ref.shape}"
                )
            eff_w = max(0.0, float(raw_w)) or 1.0
            solo = compute_roll_metrics(y_true_m, y_prob_m, thresholds=thresholds)
            member_reports.append(
                {
                    "checkpoint": str(ckpt_path),
                    "model_type": exp.model.model_type,
                    "raw_weight": float(raw_w),
                    "effective_weight": eff_w,
                    "metrics": solo,
                }
            )
            member_probs.append(y_prob_m)
            member_weights.append(eff_w)
        finally:
            del mdl
            gc.collect()
            if dev.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

    if not member_probs or y_true_ref is None:
        return {
            "split": split,
            "n_charts": n_charts_eval,
            "n_roll_members": 0,
            "members": [],
            "ensemble": None,
        }

    w_arr = np.asarray(member_weights, dtype=np.float64)
    w_norm = w_arr / float(np.sum(w_arr))
    for rep, wn in zip(member_reports, w_norm, strict=True):
        rep["normalized_weight"] = float(wn)

    blend_prob = np.zeros_like(member_probs[0], dtype=np.float64)
    for wn, probs_m in zip(w_norm, member_probs, strict=True):
        blend_prob += float(wn) * probs_m

    return {
        "split": split,
        "n_charts": n_charts_eval,
        "n_roll_members": len(member_reports),
        "members": member_reports,
        "ensemble": compute_roll_metrics(y_true_ref, blend_prob, thresholds=thresholds),
    }


def run_roll_head_ensemble_cli(
    checkpoint_paths: Sequence[str | pathlib.Path],
    *,
    weights: Sequence[float] | None = None,
    split: str = "val",
    device: str | torch.device = "auto",
    max_charts: int | None = None,
    output_json: str = "",
) -> dict[str, Any]:
    """Run roll-head ensemble evaluation, print summary, and write optional JSON."""
    roll_report = evaluate_roll_head_ensemble(
        checkpoint_paths,
        weights=weights,
        split=split,
        device=device,
        max_charts=max_charts,
    )
    print(
        f"[selection roll ensemble] split={roll_report['split']} "
        f"charts={roll_report['n_charts']} "
        f"roll_members={roll_report['n_roll_members']}",
        flush=True,
    )
    for mem in roll_report["members"]:
        mm = mem["metrics"]
        print(
            f"  MEMBER w={mem['normalized_weight']:.3f} ({mem['model_type']}): "
            f"PR-AUC={mm['pr_auc']:.4f} ROC-AUC={mm['roc_auc']:.4f} "
            f"bce={mm['bce']:.4f} best_thr={mm['best_threshold']:.2f} "
            f"F1={mm['best_f1']:.4f} | {mem['checkpoint']}",
            flush=True,
        )
    ens = roll_report.get("ensemble")
    if ens is not None:
        at5 = ens["at_0_5"]
        print(
            f"  ENSEMBLE: sustains={ens['n_sustain_panels']} "
            f"rolls={ens['n_roll_panels']} ({100.0 * ens['roll_rate']:.2f}%) "
            f"PR-AUC={ens['pr_auc']:.4f} ROC-AUC={ens['roc_auc']:.4f} "
            f"bce={ens['bce']:.4f} | best_thr={ens['best_threshold']:.2f} "
            f"F1={ens['best_f1']:.4f} (P={ens['best_precision']:.4f} "
            f"R={ens['best_recall']:.4f}) | @0.50 F1={at5['f1']:.4f} "
            f"(P={at5['precision']:.4f} R={at5['recall']:.4f} "
            f"rate={100.0 * at5['pred_rate']:.2f}%)",
            flush=True,
        )
    if output_json:
        out_path = pathlib.Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as handle:
            json.dump(roll_report, handle, indent=2)
            handle.write("\n")
    return roll_report


__all__ = [
    "DEFAULT_ROLL_CALIBRATION_THRESHOLDS",
    "DEFAULT_ROLL_THRESHOLD",
    "apply_rolls_to_arrow_rows",
    "compute_roll_metrics",
    "evaluate_roll_head",
    "evaluate_roll_head_ensemble",
    "model_has_roll_head",
    "predict_chart_roll_probs",
    "run_roll_head_ensemble_cli",
]
