"""Corpus resolution, subset scoring, and breakdown builders for selection evaluation."""

from __future__ import annotations

import math
import pathlib
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from stepcovnet.core import metrics
from stepcovnet.dataset_prep import training_index
from stepcovnet.selection import (
    config,
    constants,
    datasets,
    evaluation,
    hold_state,
)


def safe_ratio(num: float, denom: float) -> float:
    return float(num / denom) if denom > 0.0 else 0.0


def corpus_label_for_root(root_path: pathlib.Path) -> str:
    """Map a source data_root path cleanly to a stable corpus key."""
    name = root_path.name.strip()
    low = name.lower()
    if "fraxtil" in low:
        return "fraxtil"
    if name == "final_data":
        return "final_data"
    return name or "primary"


def resolve_chart_corpora(
    charts: Sequence[datasets.SelectionChart],
    dataset_config: config.SelectionDatasetConfig,
) -> list[str]:
    """Resolve the source corpus key for each chart in ``charts``."""
    primary_root = (
        pathlib.Path(dataset_config.data_root)
        if dataset_config.data_root
        else training_index.resolve_output_dir(
            training_index.load_training_index(
                pathlib.Path(dataset_config.training_index_path)
            ),
            pathlib.Path(dataset_config.training_index_path),
        )
    )
    source_roots: list[tuple[str, str]] = [
        (
            str(primary_root).replace("\\", "/").rstrip("/") + "/",
            corpus_label_for_root(primary_root),
        )
    ]
    for _, extra_root in dataset_config.extra_sources:
        er_p = pathlib.Path(extra_root)
        source_roots.append(
            (
                str(er_p).replace("\\", "/").rstrip("/") + "/",
                corpus_label_for_root(er_p),
            )
        )
    # Match longest prefix first so nested source directories match unambiguously.
    source_roots_sorted = sorted(
        source_roots, key=lambda item: len(item[0]), reverse=True
    )
    primary_label = corpus_label_for_root(primary_root)

    corpora: list[str] = []
    for ch in charts:
        ap = str(ch.audio_path).replace("\\", "/")
        matched: str | None = None
        if ap:
            for prefix, label in source_roots_sorted:
                if ap.startswith(prefix) or f"/{prefix}" in ap:
                    matched = label
                    break
        if matched is None:
            matched = "fraxtil" if "fraxtil" in ch.song_key.lower() else primary_label
        corpora.append(matched)
    return corpora


def score_teacher_forced_subset(
    sub_charts: Sequence[datasets.SelectionChart],
    sub_logits: Sequence[np.ndarray],
    *,
    audio_corruption: str,
) -> dict[str, Any]:
    """Compute exact teacher-forced report dictionary on a corpus chart subset."""
    totals = {
        "n_steps": 0.0,
        "loss_sum": 0.0,
        "top1_hits": 0.0,
        "top2_hits": 0.0,
        "top3_hits": 0.0,
        "top5_hits": 0.0,
        "n_hold": 0.0,
        "hold_hits": 0.0,
        "n_step": 0.0,
        "step_hits": 0.0,
        "n_hold_start": 0.0,
        "hold_start_hits": 0.0,
        "n_hold_end": 0.0,
        "hold_end_hits": 0.0,
        "n_single": 0.0,
        "single_hits": 0.0,
        "n_jump": 0.0,
        "jump_hits": 0.0,
        "tf_violations": 0.0,
    }
    macro_lists: dict[str, list[float]] = {
        "loss": [],
        "top1_acc": [],
        "top2_acc": [],
        "top3_acc": [],
        "top5_acc": [],
        "hold_acc": [],
        "step_acc": [],
        "tf_hard_validity": [],
    }
    by_diff: dict[str, dict[str, float]] = {}
    dist_metric = metrics.ArrowDistributionMatchMetric(ignore_class=-1)
    kind_metric = metrics.ArrowNoteKindDistributionMetric(ignore_class=-1)

    for ch, lg in zip(sub_charts, sub_logits, strict=True):
        evaluation._accumulate_chart_eval_metrics(
            ch, lg, totals, macro_lists, by_diff, dist_metric, kind_metric
        )

    micro_loss = safe_ratio(totals["loss_sum"], totals["n_steps"])
    macro_loss = float(np.mean(macro_lists["loss"])) if macro_lists["loss"] else 0.0
    micro = {
        "n_charts": len(sub_charts),
        "n_steps": int(totals["n_steps"]),
        "loss": micro_loss,
        "ppl": float(math.exp(min(micro_loss, 20.0))),
        "top1_acc": safe_ratio(totals["top1_hits"], totals["n_steps"]),
        "top2_acc": safe_ratio(totals["top2_hits"], totals["n_steps"]),
        "top3_acc": safe_ratio(totals["top3_hits"], totals["n_steps"]),
        "top5_acc": safe_ratio(totals["top5_hits"], totals["n_steps"]),
        "step_acc": safe_ratio(totals["step_hits"], totals["n_step"]),
        "hold_acc": safe_ratio(totals["hold_hits"], totals["n_hold"]),
        "hold_start_acc": safe_ratio(totals["hold_start_hits"], totals["n_hold_start"]),
        "hold_end_acc": safe_ratio(totals["hold_end_hits"], totals["n_hold_end"]),
        "single_acc": safe_ratio(totals["single_hits"], totals["n_single"]),
        "jump_acc": safe_ratio(totals["jump_hits"], totals["n_jump"]),
        "n_hold": int(totals["n_hold"]),
        "n_hold_start": int(totals["n_hold_start"]),
        "n_hold_end": int(totals["n_hold_end"]),
        "n_step": int(totals["n_step"]),
        "n_jump": int(totals["n_jump"]),
        "tf_violations": int(totals["tf_violations"]),
        "tf_hard_validity": float(
            np.clip(
                1.0 - totals["tf_violations"] / max(1.0, 4.0 * totals["n_steps"]),
                0.0,
                1.0,
            )
        ),
        "arrow_dist_match": dist_metric.result(),
        "note_kind_dist_match": kind_metric.result(),
    }
    macro = {
        "loss": macro_loss,
        "ppl": float(math.exp(min(macro_loss, 20.0))),
        "top1_acc": float(np.mean(macro_lists["top1_acc"]))
        if macro_lists["top1_acc"]
        else 0.0,
        "top2_acc": float(np.mean(macro_lists["top2_acc"]))
        if macro_lists["top2_acc"]
        else 0.0,
        "top3_acc": float(np.mean(macro_lists["top3_acc"]))
        if macro_lists["top3_acc"]
        else 0.0,
        "top5_acc": float(np.mean(macro_lists["top5_acc"]))
        if macro_lists["top5_acc"]
        else 0.0,
        "step_acc": float(np.mean(macro_lists["step_acc"]))
        if macro_lists["step_acc"]
        else 0.0,
        "hold_acc": float(np.mean(macro_lists["hold_acc"]))
        if macro_lists["hold_acc"]
        else 0.0,
        "tf_hard_validity": float(np.mean(macro_lists["tf_hard_validity"]))
        if macro_lists["tf_hard_validity"]
        else 1.0,
    }
    diff_summary: dict[str, dict[str, float]] = {}
    for diff_name, vals in sorted(by_diff.items()):
        diff_summary[diff_name] = {
            "n_charts": int(vals["n_charts"]),
            "n_steps": int(vals["n_steps"]),
            "loss": safe_ratio(vals["loss_sum"], vals["n_steps"]),
            "top1_acc": safe_ratio(vals["top1_hits"], vals["n_steps"]),
            "hold_acc": safe_ratio(vals["hold_hits"], vals["n_hold"]),
        }
    return {
        "audio_corruption": audio_corruption,
        "micro": micro,
        "macro": macro,
        "by_difficulty": diff_summary,
    }


def score_freerun_subset(
    sub_charts: Sequence[datasets.SelectionChart],
    sub_codes: Sequence[np.ndarray],
    *,
    enforce_validity: bool,
) -> dict[str, float]:
    """Compute exact free-run report dictionary on a corpus chart subset."""
    dist_metric = metrics.ArrowDistributionMatchMetric(ignore_class=-1)
    kind_metric = metrics.ArrowNoteKindDistributionMetric(ignore_class=-1)
    total_steps = 0.0
    total_violations = 0.0
    pred_erg_list: list[dict[str, float]] = []
    gt_erg_list: list[dict[str, float]] = []

    for chart, pred_codes in zip(sub_charts, sub_codes, strict=True):
        if pred_codes.size == 0:
            continue
        one_hot = np.zeros(
            (1, pred_codes.size, constants.N_ARROW_CLASSES), dtype=np.float32
        )
        one_hot[0, np.arange(pred_codes.size), pred_codes] = 1.0
        dist_metric.update_state(chart.arrow_codes[np.newaxis, :], one_hot)
        kind_metric.update_state(chart.arrow_codes[np.newaxis, :], one_hot)

        pred_erg = hold_state.compute_sequence_ergonomics(
            pred_codes, chart.delta_beat_prev
        )
        gt_erg = hold_state.compute_sequence_ergonomics(
            chart.arrow_codes, chart.delta_beat_prev
        )
        total_steps += pred_erg["n_steps"]
        total_violations += pred_erg["n_violations"]
        pred_erg_list.append(pred_erg)
        gt_erg_list.append(gt_erg)

    def _mean(items: list[dict[str, float]], key: str) -> float:
        return float(np.mean([d[key] for d in items])) if items else 0.0

    return {
        "n_charts": float(len(pred_erg_list)),
        "n_steps": total_steps,
        "enforce_validity": float(enforce_validity),
        "hard_validity": float(
            np.clip(1.0 - total_violations / max(1.0, 4.0 * total_steps), 0.0, 1.0)
        ),
        "n_violations": total_violations,
        "arrow_dist_match": dist_metric.result(),
        "note_kind_dist_match": kind_metric.result(),
        "pred_hold_start_rate": _mean(pred_erg_list, "hold_start_rate"),
        "gt_hold_start_rate": _mean(gt_erg_list, "hold_start_rate"),
        "pred_jump_rate": _mean(pred_erg_list, "jump_rate"),
        "gt_jump_rate": _mean(gt_erg_list, "jump_rate"),
        "pred_repeat_rate": _mean(pred_erg_list, "same_panel_repeat_rate"),
        "gt_repeat_rate": _mean(gt_erg_list, "same_panel_repeat_rate"),
        "pred_fast_jack_rate": _mean(pred_erg_list, "fast_jack_rate"),
        "gt_fast_jack_rate": _mean(gt_erg_list, "fast_jack_rate"),
        "pred_panel_entropy": _mean(pred_erg_list, "panel_entropy"),
        "gt_panel_entropy": _mean(gt_erg_list, "panel_entropy"),
    }


def run_and_capture_teacher_logits(
    charts: Sequence[datasets.SelectionChart],
    fn: Callable[[], dict[str, Any]],
) -> tuple[dict[str, Any], list[np.ndarray]]:
    """Run teacher-forced eval once and capture aligned ``(N, 256)`` logits per chart."""
    captured: dict[int, np.ndarray] = {}
    orig_acc = evaluation._accumulate_chart_eval_metrics

    def _capturing_acc(
        chart: datasets.SelectionChart,
        logits: np.ndarray,
        totals: dict[str, float],
        macro_lists: dict[str, list[float]],
        by_diff: dict[str, dict[str, float]],
        dist_metric: metrics.ArrowDistributionMatchMetric,
        kind_metric: metrics.ArrowNoteKindDistributionMetric,
    ) -> None:
        captured[id(chart)] = logits
        orig_acc(chart, logits, totals, macro_lists, by_diff, dist_metric, kind_metric)

    evaluation._accumulate_chart_eval_metrics = _capturing_acc
    try:
        res = fn()
    finally:
        evaluation._accumulate_chart_eval_metrics = orig_acc

    aligned = [
        captured.get(id(ch), np.zeros((0, constants.N_ARROW_CLASSES), dtype=np.float32))
        for ch in charts
    ]
    return res, aligned


def run_and_capture_freerun_codes(
    fn: Callable[[], dict[str, float]],
) -> tuple[dict[str, float], list[np.ndarray]]:
    """Run free-run eval once and capture aligned generated codes per chart."""
    captured_codes: list[np.ndarray] = []
    orig_gen = evaluation.generate_charts_autoregressive_batched

    def _capturing_gen(*args: Any, **kwargs: Any) -> list[np.ndarray]:
        codes = orig_gen(*args, **kwargs)
        captured_codes.extend(codes)
        return codes

    evaluation.generate_charts_autoregressive_batched = _capturing_gen
    try:
        res = fn()
    finally:
        evaluation.generate_charts_autoregressive_batched = orig_gen

    return res, captured_codes


def build_corpus_breakdown(
    charts: Sequence[datasets.SelectionChart],
    corpora: Sequence[str],
    *,
    grounding_logits: dict[str, list[np.ndarray]] | None = None,
    eval_logits: list[np.ndarray] | None = None,
    k4_logits: list[np.ndarray] | None = None,
    freerun_unconstrained_codes: list[np.ndarray] | None = None,
    freerun_constrained_codes: list[np.ndarray] | None = None,
) -> dict[str, dict[str, Any]]:
    """Slice captured per-chart evaluation outputs into per-corpus report dicts."""
    grouped_idx: dict[str, list[int]] = {}
    for idx, label in enumerate(corpora):
        grouped_idx.setdefault(label, []).append(idx)

    breakdown: dict[str, dict[str, Any]] = {}
    for corpus_name, indices in grouped_idx.items():
        sub_charts = [charts[i] for i in indices]
        c_rep: dict[str, Any] = {}
        if grounding_logits is not None:
            modes = {
                mode: score_teacher_forced_subset(
                    sub_charts,
                    [grounding_logits[mode][i] for i in indices],
                    audio_corruption=mode,
                )
                for mode in constants.VALID_GROUNDING_MODES
            }
            base = modes[constants.GROUNDING_NONE]["micro"]
            shuf = modes[constants.GROUNDING_SHUFFLE]["micro"]
            zeros = modes[constants.GROUNDING_ZEROS]["micro"]
            c_rep["eval"] = modes[constants.GROUNDING_NONE]
            c_rep["grounding"] = {
                "modes": modes,
                "deltas": {
                    "top1_drop_shuffle": shuf["top1_acc"] - base["top1_acc"],
                    "hold_acc_drop_shuffle": shuf["hold_acc"] - base["hold_acc"],
                    "step_acc_drop_shuffle": shuf["step_acc"] - base["step_acc"],
                    "loss_delta_shuffle": shuf["loss"] - base["loss"],
                    "top1_drop_zeros": zeros["top1_acc"] - base["top1_acc"],
                    "hold_acc_drop_zeros": zeros["hold_acc"] - base["hold_acc"],
                    "step_acc_drop_zeros": zeros["step_acc"] - base["step_acc"],
                    "loss_delta_zeros": zeros["loss"] - base["loss"],
                },
            }
        elif eval_logits is not None:
            c_rep["eval"] = score_teacher_forced_subset(
                sub_charts,
                [eval_logits[i] for i in indices],
                audio_corruption=constants.GROUNDING_NONE,
            )

        if k4_logits is not None:
            c_rep["k4_tta"] = score_teacher_forced_subset(
                sub_charts,
                [k4_logits[i] for i in indices],
                audio_corruption=constants.GROUNDING_NONE,
            )

        if freerun_unconstrained_codes is not None:
            c_rep["freerun_unconstrained"] = score_freerun_subset(
                sub_charts,
                [freerun_unconstrained_codes[i] for i in indices],
                enforce_validity=False,
            )
        if freerun_constrained_codes is not None:
            c_rep["freerun_constrained"] = score_freerun_subset(
                sub_charts,
                [freerun_constrained_codes[i] for i in indices],
                enforce_validity=True,
            )
        breakdown[corpus_name] = c_rep
    return breakdown


__all__ = [
    "build_corpus_breakdown",
    "corpus_label_for_root",
    "resolve_chart_corpora",
    "run_and_capture_freerun_codes",
    "run_and_capture_teacher_logits",
    "safe_ratio",
    "score_freerun_subset",
    "score_teacher_forced_subset",
]
