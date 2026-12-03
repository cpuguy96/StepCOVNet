"""CLI entrypoint: ``python -m stepcovnet.selection.eval``."""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import pathlib
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch

from stepcovnet import metrics, runtime
from stepcovnet.dataset_prep import training_index
from stepcovnet.selection import (
    config,
    constants,
    datasets,
    evaluation,
    gla_model,
    hold_state,
    models,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a Stage-2 step selection checkpoint on M-sel-acc, "
            "audio grounding (shuffle/zeros), and free-run validity."
        ),
    )
    parser.add_argument(
        "--checkpoint",
        default="",
        help="Path to selection .pt file (required unless --checkpoints is given).",
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        default=None,
        help=(
            "Optional sequence of selection .pt files to evaluate on a single "
            "dataset load (byte-identical state_dicts skip duplicate inference)."
        ),
    )
    parser.add_argument(
        "--config",
        default="",
        help="Optional JSON config override (defaults to config embedded in checkpoint).",
    )
    parser.add_argument("--split", default="val", choices=("train", "val"))
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--precision",
        default=None,
        choices=("auto", "fp32", "bf16", "fp16"),
        help="Optional eval inference precision ('auto' enables bf16/fp16 on CUDA).",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        default=False,
        help=(
            "Compile loaded model(s) on CUDA via torch.compile(dynamic=True) "
            "(falls back cleanly to eager on error)."
        ),
    )
    parser.add_argument(
        "--freerun_batch_size",
        type=int,
        default=32,
        help="Mini-batch size for multi-chart autoregressive free-run evaluation.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--diagnose_grounding",
        action="store_true",
        help="Run none/shuffle/zeros audio-grounding diagnostics.",
    )
    parser.add_argument(
        "--diagnose_freerun",
        action="store_true",
        help="Run free-running autoregressive generation validity/ergonomics eval.",
    )
    parser.add_argument(
        "--freerun_greedy",
        action="store_true",
        default=False,
        help="Use greedy argmax in free-run eval instead of nucleus p=0.9.",
    )
    parser.add_argument(
        "--freerun_rep_penalty",
        type=float,
        default=1.07,
        help="ITGPT n-gram repetition penalty base for free-run (1.0 disables).",
    )
    parser.add_argument(
        "--k4_tta",
        action="store_true",
        default=False,
        help="Also evaluate 4-way Klein-4 equivariant TTA averaging on teacher-forced predictions.",
    )
    parser.add_argument(
        "--k4_tta_blend_mode",
        default="probs",
        choices=evaluation.VALID_ENSEMBLE_BLEND_MODES,
        help="Blend mode across the 4 Klein-4 views when --k4_tta is set.",
    )
    parser.add_argument(
        "--k4_tta_keep_step0",
        action="store_true",
        default=False,
        help="Preserve canonical m=0 logits at step t=0 when --k4_tta is set.",
    )
    parser.add_argument(
        "--corpus_breakdown",
        action="store_true",
        default=False,
        help=(
            "Slice single-pass results by source corpus (e.g. final_data vs "
            "fraxtil) under report['corpus_breakdown'] with zero extra inference."
        ),
    )
    parser.add_argument(
        "--output_json", default="", help="Optional path to save report."
    )
    parser.add_argument(
        "--output_dir",
        default="",
        help=(
            "Optional directory to write per-checkpoint JSON reports when using "
            "--checkpoints (or single --checkpoint)."
        ),
    )
    return parser


def _safe_ratio(num: float, denom: float) -> float:
    return float(num / denom) if denom > 0.0 else 0.0


def _corpus_label_for_root(root_path: pathlib.Path) -> str:
    """Map a source data_root path cleanly to a stable corpus key."""
    name = root_path.name.strip()
    low = name.lower()
    if "fraxtil" in low:
        return "fraxtil"
    if name == "final_data":
        return "final_data"
    return name or "primary"


def _resolve_chart_corpora(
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
            _corpus_label_for_root(primary_root),
        )
    ]
    for _, extra_root in dataset_config.extra_sources:
        er_p = pathlib.Path(extra_root)
        source_roots.append(
            (
                str(er_p).replace("\\", "/").rstrip("/") + "/",
                _corpus_label_for_root(er_p),
            )
        )
    # Match longest prefix first so nested source directories match unambiguously.
    source_roots_sorted = sorted(
        source_roots, key=lambda item: len(item[0]), reverse=True
    )
    primary_label = _corpus_label_for_root(primary_root)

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


def _score_teacher_forced_subset(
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

    micro_loss = _safe_ratio(totals["loss_sum"], totals["n_steps"])
    macro_loss = float(np.mean(macro_lists["loss"])) if macro_lists["loss"] else 0.0
    micro = {
        "n_charts": len(sub_charts),
        "n_steps": int(totals["n_steps"]),
        "loss": micro_loss,
        "ppl": float(math.exp(min(micro_loss, 20.0))),
        "top1_acc": _safe_ratio(totals["top1_hits"], totals["n_steps"]),
        "top2_acc": _safe_ratio(totals["top2_hits"], totals["n_steps"]),
        "top3_acc": _safe_ratio(totals["top3_hits"], totals["n_steps"]),
        "top5_acc": _safe_ratio(totals["top5_hits"], totals["n_steps"]),
        "step_acc": _safe_ratio(totals["step_hits"], totals["n_step"]),
        "hold_acc": _safe_ratio(totals["hold_hits"], totals["n_hold"]),
        "hold_start_acc": _safe_ratio(
            totals["hold_start_hits"], totals["n_hold_start"]
        ),
        "hold_end_acc": _safe_ratio(totals["hold_end_hits"], totals["n_hold_end"]),
        "single_acc": _safe_ratio(totals["single_hits"], totals["n_single"]),
        "jump_acc": _safe_ratio(totals["jump_hits"], totals["n_jump"]),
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
            "loss": _safe_ratio(vals["loss_sum"], vals["n_steps"]),
            "top1_acc": _safe_ratio(vals["top1_hits"], vals["n_steps"]),
            "hold_acc": _safe_ratio(vals["hold_hits"], vals["n_hold"]),
        }
    return {
        "audio_corruption": audio_corruption,
        "micro": micro,
        "macro": macro,
        "by_difficulty": diff_summary,
    }


def _score_freerun_subset(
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


def _run_and_capture_teacher_logits(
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


def _run_and_capture_freerun_codes(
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


def _build_corpus_breakdown(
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
                mode: _score_teacher_forced_subset(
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
            c_rep["eval"] = _score_teacher_forced_subset(
                sub_charts,
                [eval_logits[i] for i in indices],
                audio_corruption=constants.GROUNDING_NONE,
            )

        if k4_logits is not None:
            c_rep["k4_tta"] = _score_teacher_forced_subset(
                sub_charts,
                [k4_logits[i] for i in indices],
                audio_corruption=constants.GROUNDING_NONE,
            )

        if freerun_unconstrained_codes is not None:
            c_rep["freerun_unconstrained"] = _score_freerun_subset(
                sub_charts,
                [freerun_unconstrained_codes[i] for i in indices],
                enforce_validity=False,
            )
        if freerun_constrained_codes is not None:
            c_rep["freerun_constrained"] = _score_freerun_subset(
                sub_charts,
                [freerun_constrained_codes[i] for i in indices],
                enforce_validity=True,
            )
        breakdown[corpus_name] = c_rep
    return breakdown


def _state_dict_fingerprint(state_dict: dict[str, torch.Tensor]) -> str:
    """Compute SHA-256 fingerprint over sorted state_dict keys, shapes, dtypes, and bytes."""
    h = hashlib.sha256()
    for key in sorted(state_dict.keys()):
        t = state_dict[key].detach().cpu().contiguous()
        h.update(f"{key}|{tuple(t.shape)}|{t.dtype}\n".encode())
        # Flatten before uint8 view so 0-D scalar tensors/buffers hash cleanly.
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _maybe_compile_eval_model(
    model: torch.nn.Module,
    device: torch.device,
    *,
    enable: bool,
) -> torch.nn.Module:
    """Compile ``model`` for CUDA evaluation via ``dynamic=True`` with eager fallback."""
    if not enable or device.type != "cuda":
        return model
    if isinstance(
        model, (gla_model.GlaHybridSelectionModel, gla_model.K4StreamGlaSelectionModel)
    ):
        print(
            "[selection eval] Skipping dynamic torch.compile for GLA model on CUDA "
            "(avoids n_chunks unroll recompiles; using eager).",
            flush=True,
        )
        return model
    try:
        return runtime.compile_for_device(model, device, enable=True, dynamic=True)
    except (RuntimeError, TypeError) as exc:
        print(
            f"[WARN] eval torch.compile failed on {device}; "
            f"falling back to eager ({exc})",
            flush=True,
        )
        return model


def _evaluate_loaded_model(
    model: torch.nn.Module,
    charts: Sequence[datasets.SelectionChart],
    experiment: config.SelectionExperimentConfig,
    *,
    checkpoint_label: str,
    checkpoint_extra: dict[str, Any],
    split: str,
    device: torch.device,
    seed: int,
    precision: str | None,
    diagnose_grounding: bool,
    diagnose_freerun: bool,
    freerun_batch_size: int,
    freerun_greedy: bool,
    freerun_rep_penalty: float,
    k4_tta: bool,
    k4_tta_blend_mode: str,
    k4_tta_keep_step0: bool,
    corpus_breakdown: bool,
    corpora: Sequence[str] | None = None,
    freerun_model: torch.nn.Module | None = None,
) -> dict[str, Any]:
    """Run requested eval passes once on ``model`` + ``charts``."""
    report: dict[str, Any] = {
        "checkpoint": checkpoint_label,
        "model_type": experiment.model.model_type,
        "audio_feature_type": experiment.dataset.audio_feature_type,
        "split": split,
        "checkpoint_extra": checkpoint_extra,
    }

    eval_logits: list[np.ndarray] | None = None
    grounding_logits: dict[str, list[np.ndarray]] | None = None
    k4_logits: list[np.ndarray] | None = None
    fr_unc_codes: list[np.ndarray] | None = None
    fr_con_codes: list[np.ndarray] | None = None

    is_exact_k4 = experiment.model.model_type in constants.EXACT_K4_MODEL_TYPES
    eff_ddcl_target_steps = evaluation.resolve_effective_ddcl_target_steps(
        0, experiment, device
    )

    def _run_grounding(
        precomputed_none: dict[str, Any] | None = None,
        precomputed_none_logits: list[np.ndarray] | None = None,
    ) -> dict[str, Any]:
        nonlocal grounding_logits
        if not corpus_breakdown:
            return evaluation.diagnose_selection_grounding(
                model,
                charts,
                experiment,
                device=device,
                seed=seed,
                precision=precision,
                precomputed_none=precomputed_none,
                ddcl_target_steps=eff_ddcl_target_steps,
            )
        grounding_logits = {}
        if precomputed_none_logits is not None:
            grounding_logits[constants.GROUNDING_NONE] = precomputed_none_logits
        orig_eval_charts = evaluation.evaluate_selection_charts

        def _capturing_eval_charts(*args: Any, **kwargs: Any) -> dict[str, Any]:
            mode = str(kwargs.get("audio_corruption", constants.GROUNDING_NONE))
            res, aligned = _run_and_capture_teacher_logits(
                charts, lambda: orig_eval_charts(*args, **kwargs)
            )
            assert grounding_logits is not None
            grounding_logits[mode] = aligned
            return res

        evaluation.evaluate_selection_charts = _capturing_eval_charts
        try:
            return evaluation.diagnose_selection_grounding(
                model,
                charts,
                experiment,
                device=device,
                seed=seed,
                precision=precision,
                precomputed_none=precomputed_none,
                ddcl_target_steps=eff_ddcl_target_steps,
            )
        finally:
            evaluation.evaluate_selection_charts = orig_eval_charts

    if k4_tta and not is_exact_k4:
        k4_rep, m0_rep, cap_k4, cap_m0 = evaluation.evaluate_selection_charts_k4_and_m0(
            model,
            charts,
            experiment,
            device=device,
            seed=seed,
            k4_tta_blend_mode=k4_tta_blend_mode,
            k4_tta_keep_step0=bool(k4_tta_keep_step0),
            precision=precision,
            capture_logits=corpus_breakdown,
            ddcl_target_steps=eff_ddcl_target_steps,
        )
        report["eval"] = m0_rep
        report["k4_tta"] = k4_rep
        eval_logits = cap_m0
        k4_logits = cap_k4
        if diagnose_grounding:
            report["grounding"] = _run_grounding(
                precomputed_none=m0_rep,
                precomputed_none_logits=cap_m0,
            )
    else:
        if diagnose_grounding:
            grounding = _run_grounding()
            report["eval"] = grounding["modes"][constants.GROUNDING_NONE]
            report["grounding"] = grounding
        elif corpus_breakdown:
            report["eval"], eval_logits = _run_and_capture_teacher_logits(
                charts,
                lambda: evaluation.evaluate_selection_charts(
                    model,
                    charts,
                    experiment,
                    device=device,
                    seed=seed,
                    precision=precision,
                    ddcl_target_steps=eff_ddcl_target_steps,
                ),
            )
        else:
            report["eval"] = evaluation.evaluate_selection_charts(
                model,
                charts,
                experiment,
                device=device,
                seed=seed,
                precision=precision,
                ddcl_target_steps=eff_ddcl_target_steps,
            )

        if k4_tta:
            # Exact K4-equivariant families produce identical outputs across all 4 mirrors.
            report["k4_tta"] = copy.deepcopy(report["eval"])
            if corpus_breakdown:
                k4_logits = (
                    grounding_logits[constants.GROUNDING_NONE]
                    if grounding_logits is not None
                    else eval_logits
                )

    fr_model = freerun_model if freerun_model is not None else model
    if diagnose_freerun:
        if corpus_breakdown:
            report["freerun_unconstrained"], fr_unc_codes = (
                _run_and_capture_freerun_codes(
                    lambda: evaluation.evaluate_freerun_charts(
                        fr_model,
                        charts,
                        experiment,
                        device=device,
                        batch_size=freerun_batch_size,
                        greedy=freerun_greedy,
                        enforce_validity=False,
                        repetition_penalty_base=freerun_rep_penalty,
                        seed=seed,
                        precision=precision,
                    )
                )
            )
            report["freerun_constrained"], fr_con_codes = (
                _run_and_capture_freerun_codes(
                    lambda: evaluation.evaluate_freerun_charts(
                        fr_model,
                        charts,
                        experiment,
                        device=device,
                        batch_size=freerun_batch_size,
                        greedy=freerun_greedy,
                        enforce_validity=True,
                        repetition_penalty_base=freerun_rep_penalty,
                        seed=seed,
                        precision=precision,
                    )
                )
            )
        else:
            report["freerun_unconstrained"] = evaluation.evaluate_freerun_charts(
                fr_model,
                charts,
                experiment,
                device=device,
                batch_size=freerun_batch_size,
                greedy=freerun_greedy,
                enforce_validity=False,
                repetition_penalty_base=freerun_rep_penalty,
                seed=seed,
                precision=precision,
            )
            report["freerun_constrained"] = evaluation.evaluate_freerun_charts(
                fr_model,
                charts,
                experiment,
                device=device,
                batch_size=freerun_batch_size,
                greedy=freerun_greedy,
                enforce_validity=True,
                repetition_penalty_base=freerun_rep_penalty,
                seed=seed,
                precision=precision,
            )

    if corpus_breakdown:
        resolved_corpora = (
            list(corpora)
            if corpora is not None
            else _resolve_chart_corpora(charts, experiment.dataset)
        )
        report["corpus_breakdown"] = _build_corpus_breakdown(
            charts,
            resolved_corpora,
            grounding_logits=grounding_logits,
            eval_logits=eval_logits,
            k4_logits=k4_logits,
            freerun_unconstrained_codes=fr_unc_codes,
            freerun_constrained_codes=fr_con_codes,
        )

    return report


def _print_eval_report(
    report: dict[str, Any],
    *,
    k4_tta_blend_mode: str,
) -> None:
    """Print concise teacher-forced, K4-TTA, grounding, free-run, and corpus lines."""
    micro = report["eval"]["micro"]
    macro = report["eval"]["macro"]
    prefix = (
        f"[selection eval:{pathlib.Path(report['checkpoint']).name}] "
        if "aliased_from" in report or report.get("_multi")
        else "[selection eval] "
    )
    print(
        f"{prefix}{report['model_type']} ({report['audio_feature_type']}) "
        f"split={report['split']} charts={micro['n_charts']} steps={micro['n_steps']}\n"
        f"  MICRO: loss={micro['loss']:.4f} ppl={micro['ppl']:.3f} "
        f"top1={micro['top1_acc']:.4f} top2={micro['top2_acc']:.4f} "
        f"top3={micro['top3_acc']:.4f} top5={micro['top5_acc']:.4f} "
        f"step={micro['step_acc']:.4f} hold={micro['hold_acc']:.4f} "
        f"(start={micro['hold_start_acc']:.4f} end={micro['hold_end_acc']:.4f}) "
        f"single={micro['single_acc']:.4f} jump={micro['jump_acc']:.4f} "
        f"tf_val={micro['tf_hard_validity']:.4f} ({micro['tf_violations']} viol)\n"
        f"  MACRO: loss={macro['loss']:.4f} ppl={macro['ppl']:.3f} "
        f"top1={macro['top1_acc']:.4f} top2={macro['top2_acc']:.4f} "
        f"top3={macro['top3_acc']:.4f} step={macro['step_acc']:.4f} "
        f"hold={macro['hold_acc']:.4f}",
        flush=True,
    )
    if "k4_tta" in report:
        km = report["k4_tta"]["micro"]
        kM = report["k4_tta"]["macro"]
        print(
            f"[selection eval K4-TTA] blend={k4_tta_blend_mode} "
            f"MICRO: loss={km['loss']:.4f} ({km['loss'] - micro['loss']:+.4f}) "
            f"ppl={km['ppl']:.3f} top1={km['top1_acc']:.4f} "
            f"({km['top1_acc'] - micro['top1_acc']:+.4f}) "
            f"hold={km['hold_acc']:.4f} jump={km['jump_acc']:.4f} | "
            f"MACRO: loss={kM['loss']:.4f} top1={kM['top1_acc']:.4f} hold={kM['hold_acc']:.4f}",
            flush=True,
        )
    if "grounding" in report:
        d = report["grounding"]["deltas"]
        print(
            f"  GROUNDING: shuffle top1={d['top1_drop_shuffle']:+.4f} "
            f"hold={d['hold_acc_drop_shuffle']:+.4f} loss={d['loss_delta_shuffle']:+.4f} | "
            f"zeros top1={d['top1_drop_zeros']:+.4f} "
            f"hold={d['hold_acc_drop_zeros']:+.4f} loss={d['loss_delta_zeros']:+.4f}",
            flush=True,
        )
    if "freerun_unconstrained" in report:
        fu = report["freerun_unconstrained"]
        fc = report["freerun_constrained"]
        print(
            f"  FREERUN unconstrained: val={fu['hard_validity']:.4f} "
            f"({int(fu['n_violations'])} viol) dist={fu['arrow_dist_match']:.4f} "
            f"kind={fu['note_kind_dist_match']:.4f} "
            f"jack={fu['pred_fast_jack_rate']:.4f} (gt {fu['gt_fast_jack_rate']:.4f})\n"
            f"  FREERUN constrained:   val={fc['hard_validity']:.4f} "
            f"({int(fc['n_violations'])} viol) dist={fc['arrow_dist_match']:.4f} "
            f"kind={fc['note_kind_dist_match']:.4f} "
            f"jack={fc['pred_fast_jack_rate']:.4f} (gt {fc['gt_fast_jack_rate']:.4f})",
            flush=True,
        )
    if "corpus_breakdown" in report:
        for corpus_name, c_rep in report["corpus_breakdown"].items():
            cm = c_rep["eval"]["micro"]
            cM = c_rep["eval"]["macro"]
            parts = [
                f"  CORPUS[{corpus_name}] charts={cm['n_charts']} steps={cm['n_steps']} "
                f"loss={cm['loss']:.4f} top1={cm['top1_acc']:.4f} "
                f"macro={cM['top1_acc']:.4f} hold={cm['hold_acc']:.4f}"
            ]
            if "k4_tta" in c_rep:
                ck = c_rep["k4_tta"]["micro"]
                parts.append(f"K4={ck['loss']:.4f}/{ck['top1_acc']:.4f}")
            if "grounding" in c_rep:
                cd = c_rep["grounding"]["deltas"]
                parts.append(
                    f"shuf={cd['top1_drop_shuffle']:+.4f}/{cd['hold_acc_drop_shuffle']:+.4f}"
                )
            if "freerun_constrained" in c_rep:
                cf = c_rep["freerun_constrained"]
                parts.append(
                    f"FRc={cf['hard_validity']:.4f}({int(cf['n_violations'])}v)"
                )
            print(" | ".join(parts), flush=True)


def _output_json_paths_for_checkpoints(
    ckpt_list: Sequence[str], output_dir: pathlib.Path
) -> list[pathlib.Path]:
    """Build unique ``.json`` filenames inside ``output_dir`` for ``ckpt_list``."""
    stems = [pathlib.Path(p).stem for p in ckpt_list]
    if len(set(stems)) == len(stems):
        return [output_dir / f"{s}.json" for s in stems]
    return [output_dir / f"{idx}_{s}.json" for idx, s in enumerate(stems)]


def main(argv: list[str] | None = None) -> int:
    """Run Stage-2 step selection evaluation and print a structured report.

    Args:
        argv: Optional CLI argument list.

    Returns:
        Process exit code.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.checkpoints:
        ckpt_list = [str(p) for p in args.checkpoints]
        if args.checkpoint and str(args.checkpoint) not in ckpt_list:
            ckpt_list.insert(0, str(args.checkpoint))
        multi_mode = True
    elif args.checkpoint:
        ckpt_list = [str(args.checkpoint)]
        multi_mode = False
    else:
        parser.error("one of --checkpoint or --checkpoints is required")
        return 2

    device = runtime.resolve_device(args.device)
    override_exp = (
        config.SelectionExperimentConfig.from_json(args.config) if args.config else None
    )

    if not multi_mode:
        model, ckpt_exp, extra = models.load_selection_checkpoint(
            ckpt_list[0], device=device
        )
        experiment = override_exp if override_exp is not None else ckpt_exp
        charts = datasets.load_selection_split(experiment.dataset, split=args.split)
        eval_model = _maybe_compile_eval_model(model, device, enable=bool(args.compile))
        report = _evaluate_loaded_model(
            eval_model,
            charts,
            experiment,
            checkpoint_label=ckpt_list[0],
            checkpoint_extra=extra,
            split=args.split,
            device=device,
            seed=args.seed,
            precision=args.precision,
            diagnose_grounding=bool(args.diagnose_grounding),
            diagnose_freerun=bool(args.diagnose_freerun),
            freerun_batch_size=args.freerun_batch_size,
            freerun_greedy=bool(args.freerun_greedy),
            freerun_rep_penalty=args.freerun_rep_penalty,
            k4_tta=bool(args.k4_tta),
            k4_tta_blend_mode=args.k4_tta_blend_mode,
            k4_tta_keep_step0=bool(args.k4_tta_keep_step0),
            corpus_breakdown=bool(args.corpus_breakdown),
            freerun_model=model,
        )
        _print_eval_report(report, k4_tta_blend_mode=args.k4_tta_blend_mode)
        if args.output_json:
            out_path = pathlib.Path(args.output_json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("w", encoding="utf-8") as handle:
                json.dump(report, handle, indent=2)
                handle.write("\n")
        if args.output_dir:
            out_dir = pathlib.Path(args.output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            out_file = _output_json_paths_for_checkpoints(ckpt_list, out_dir)[0]
            with out_file.open("w", encoding="utf-8") as handle:
                json.dump(report, handle, indent=2)
                handle.write("\n")
        return 0

    charts: list[datasets.SelectionChart] | None = None
    cached_ds_dict: dict[str, Any] | None = None
    corpora: list[str] | None = None
    seen_reports: dict[tuple[str, str], tuple[str, dict[str, Any]]] = {}
    all_reports: dict[str, dict[str, Any]] = {}
    out_dir_paths: list[pathlib.Path] | None = None
    if args.output_dir:
        out_dir = pathlib.Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_dir_paths = _output_json_paths_for_checkpoints(ckpt_list, out_dir)

    active_model: torch.nn.Module | None = None
    active_eval_model: torch.nn.Module | None = None
    active_exp_fp: str | None = None

    try:
        for idx, ckpt_path in enumerate(ckpt_list):
            model, ckpt_exp, extra = models.load_selection_checkpoint(
                ckpt_path, device="cpu"
            )
            experiment = override_exp if override_exp is not None else ckpt_exp
            ds_dict = experiment.dataset.as_dict()
            if charts is None or cached_ds_dict != ds_dict:
                charts = datasets.load_selection_split(
                    experiment.dataset, split=args.split
                )
                cached_ds_dict = ds_dict
                corpora = (
                    _resolve_chart_corpora(charts, experiment.dataset)
                    if args.corpus_breakdown
                    else None
                )

            sd_fp = _state_dict_fingerprint(model.state_dict())
            exp_fp = hashlib.sha256(
                json.dumps(experiment.as_dict(), sort_keys=True).encode()
            ).hexdigest()
            dedup_key = (sd_fp, exp_fp)
            if dedup_key in seen_reports:
                src_ckpt, src_report = seen_reports[dedup_key]
                del model
                report = copy.deepcopy(src_report)
                report["checkpoint"] = ckpt_path
                report["checkpoint_extra"] = extra
                report["aliased_from"] = src_ckpt
                print(
                    f"[selection eval] alias {ckpt_path} == {src_ckpt} "
                    f"(identical state_dict, skipped inference)",
                    flush=True,
                )
            else:
                if (
                    device.type != "tpu"
                    and active_exp_fp == exp_fp
                    and active_model is not None
                    and active_eval_model is not None
                ):
                    active_model.load_state_dict(model.state_dict(), strict=True)
                    active_model.eval()
                    del model
                else:
                    if active_eval_model is not None or active_model is not None:
                        del active_eval_model, active_model
                        active_eval_model = None
                        active_model = None
                        active_exp_fp = None
                        if device.type != "cpu" or len(ckpt_list) >= 8:
                            gc.collect()
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                    runtime.prepare_model_for_tpu(model, device)
                    model.to(device)
                    model.eval()
                    active_eval_model = _maybe_compile_eval_model(
                        model, device, enable=bool(args.compile)
                    )
                    active_model = model
                    active_exp_fp = exp_fp
                report = _evaluate_loaded_model(
                    active_eval_model,
                    charts,
                    experiment,
                    checkpoint_label=ckpt_path,
                    checkpoint_extra=extra,
                    split=args.split,
                    device=device,
                    seed=args.seed,
                    precision=args.precision,
                    diagnose_grounding=bool(args.diagnose_grounding),
                    diagnose_freerun=bool(args.diagnose_freerun),
                    freerun_batch_size=args.freerun_batch_size,
                    freerun_greedy=bool(args.freerun_greedy),
                    freerun_rep_penalty=args.freerun_rep_penalty,
                    k4_tta=bool(args.k4_tta),
                    k4_tta_blend_mode=args.k4_tta_blend_mode,
                    k4_tta_keep_step0=bool(args.k4_tta_keep_step0),
                    corpus_breakdown=bool(args.corpus_breakdown),
                    corpora=corpora,
                    freerun_model=active_model,
                )
                if device.type == "tpu":
                    del active_eval_model, active_model
                    active_eval_model = None
                    active_model = None
                    active_exp_fp = None
                    gc.collect()
                seen_reports[dedup_key] = (ckpt_path, report)

            _print_eval_report(
                {**report, "_multi": True}, k4_tta_blend_mode=args.k4_tta_blend_mode
            )
            all_reports[ckpt_path] = report
            if out_dir_paths is not None:
                with out_dir_paths[idx].open("w", encoding="utf-8") as handle:
                    json.dump(report, handle, indent=2)
                    handle.write("\n")
    finally:
        if active_eval_model is not None or active_model is not None:
            del active_eval_model, active_model
            if device.type != "cpu" or len(ckpt_list) >= 8:
                gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    if args.output_json:
        out_path = pathlib.Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "split": args.split,
            "checkpoints": ckpt_list,
            "reports": all_reports,
        }
        with out_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
