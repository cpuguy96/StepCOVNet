#!/usr/bin/env python
"""Run zero-training ensemble, checkpoint soup, LOSO section/meter threshold, and TTA checks."""

from __future__ import annotations

import argparse
import gc
import json
import pathlib
import typing
from collections.abc import Sequence

from stepcovnet.core import wsl_gpu

wsl_gpu.bootstrap_gpu_script("scripts/diagnose_zero_training.py")

import numpy as np
import torch

from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import config, datasets, evaluation, trainers, zero_training


def _build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for zero-training diagnostics.

    Returns:
        Configured argument parser.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate zero-training checkpoint soups, ensembles, LOSO "
            "section/meter thresholds, and frame-shift TTA on val charts."
        )
    )
    parser.add_argument("--config", required=True, help="Experiment config JSON.")
    parser.add_argument(
        "--models",
        action="append",
        default=[],
        help="Named checkpoint spec name=path (repeatable).",
    )
    parser.add_argument(
        "--soup",
        action="append",
        default=[],
        help="Named checkpoint soup spec name=path1,path2,... (repeatable).",
    )
    parser.add_argument(
        "--ensemble",
        action="append",
        default=[],
        help="Named ensemble spec name=modelA+modelB[+...] (repeatable).",
    )
    parser.add_argument(
        "--tta_shifts",
        default="-1,1",
        help="Comma-separated frame shifts (0 always included) for top model TTA.",
    )
    parser.add_argument("--output", required=True, help="Output summary JSON path.")
    return parser


def _parse_kv(spec: str) -> tuple[str, str]:
    """Parse ``name=value`` specification.

    Args:
        spec: Key-value string formatted as ``name=value``.

    Returns:
        Pair ``(name, value)`` with surrounding whitespace stripped.

    Raises:
        ValueError: If ``=`` is missing or either side is empty.
    """
    if "=" not in spec:
        raise ValueError(f"Expected name=value spec, got {spec!r}")
    name, value = spec.split("=", 1)
    name = name.strip()
    value = value.strip()
    if not name or not value:
        raise ValueError(f"Empty name or value in spec {spec!r}")
    return name, value


def _section_f1_summary(
    charts: Sequence[ddcl_datasets.DdclChart],
    bin_preds: Sequence[np.ndarray],
) -> dict[str, dict[str, float | int]]:
    """Compute pooled intro/body/outro precision, recall, F1, and counts.

    Args:
        charts: Sequence of validation charts.
        bin_preds: Corresponding binarized ``(n_beats, 48)`` predictions.

    Returns:
        Mapping from section name (``intro``, ``body``, ``outro``) to metrics.
    """
    acc = {"intro": [0, 0, 0], "body": [0, 0, 0], "outro": [0, 0, 0]}
    names = ("intro", "body", "outro")
    for chart, pred in zip(charts, bin_preds, strict=True):
        pb = np.asarray(pred) >= 0.5
        tb = np.asarray(chart.slots) >= 0.5
        sec_idx = zero_training.section_index(chart.n_beats)
        for sid, sname in enumerate(names):
            mask = sec_idx == sid
            if not np.any(mask):
                continue
            ps = pb[mask]
            ts = tb[mask]
            acc[sname][0] += int(np.logical_and(ps, ts).sum())
            acc[sname][1] += int(np.logical_and(ps, ~ts).sum())
            acc[sname][2] += int(np.logical_and(~ps, ts).sum())
    out: dict[str, dict[str, float | int]] = {}
    for sname in names:
        tp, fp, fn = acc[sname]
        denom_f1 = 2 * tp + fp + fn
        n_pred = tp + fp
        n_ref = tp + fn
        out[sname] = {
            "f1": float(2 * tp) / float(denom_f1) if denom_f1 > 0 else 0.0,
            "precision": float(tp) / float(n_pred) if n_pred > 0 else 0.0,
            "recall": float(tp) / float(n_ref) if n_ref > 0 else 0.0,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }
    return out


def _score_candidate(
    charts: Sequence[ddcl_datasets.DdclChart],
    probs: Sequence[np.ndarray],
    subdiv_slots: dict[str, list[int]],
) -> dict[str, object]:
    """Score fixed-0.5, max-F1/tau, +/-20 ms evF1, sections, and LOSO groups.

    Args:
        charts: Sequence of validation charts.
        probs: Predicted ``(n_beats, 48)`` probability arrays.
        subdiv_slots: Mapping of subdivision names to slot indices.

    Returns:
        Dictionary of fixed-threshold and LOSO-calibrated evaluation metrics.
    """
    fixed_bins = [(np.asarray(p) >= 0.5).astype(np.float32) for p in probs]
    fixed_res = evaluation.score_binary_predictions(
        list(charts), fixed_bins, subdiv_slots
    )

    best_f1 = -1.0
    best_tau = 0.5
    for thr in evaluation.DEFAULT_THRESHOLDS:
        tp = fp = fn = 0
        for chart, p in zip(charts, probs, strict=True):
            c = evaluation.counts_at_threshold(p, chart.slots, float(thr))
            tp += c.true_positives
            fp += c.false_positives
            fn += c.false_negatives
        denom = 2 * tp + fp + fn
        f1 = float(2 * tp) / float(denom) if denom > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_tau = float(thr)

    loso_section_bins = zero_training.fit_loso_group_thresholds(
        charts, probs, zero_training.group_section
    )
    loso_section_res = evaluation.score_binary_predictions(
        list(charts), loso_section_bins, subdiv_slots
    )

    loso_meter_bins = zero_training.fit_loso_group_thresholds(
        charts, probs, zero_training.group_meter_bucket
    )
    loso_meter_res = evaluation.score_binary_predictions(
        list(charts), loso_meter_bins, subdiv_slots
    )

    loso_sm_bins = zero_training.fit_loso_group_thresholds(
        charts, probs, zero_training.group_section_by_meter
    )
    loso_sm_res = evaluation.score_binary_predictions(
        list(charts), loso_sm_bins, subdiv_slots
    )

    overall: dict[str, typing.Any] = dict(fixed_res["overall"])  # type: ignore[arg-type]
    return {
        "f1_at_05": float(overall["f1"]),
        "f1_max": float(best_f1),
        "best_threshold": float(best_tau),
        "micro_event_f1": float(overall["micro_event_f1"]),
        "errors": int(overall["errors"]),
        "tp": int(overall["tp"]),
        "fp": int(overall["fp"]),
        "fn": int(overall["fn"]),
        "n_pred": int(overall["n_pred"]),
        "n_ref": int(overall["n_ref"]),
        "sections": _section_f1_summary(charts, fixed_bins),
        "loso_section": {
            "f1": float(loso_section_res["overall"]["f1"]),  # type: ignore[index]
            "evF1": float(loso_section_res["overall"]["micro_event_f1"]),  # type: ignore[index]
            "errors": int(loso_section_res["overall"]["errors"]),  # type: ignore[index]
            "sections": _section_f1_summary(charts, loso_section_bins),
        },
        "loso_meter": {
            "f1": float(loso_meter_res["overall"]["f1"]),  # type: ignore[index]
            "evF1": float(loso_meter_res["overall"]["micro_event_f1"]),  # type: ignore[index]
            "errors": int(loso_meter_res["overall"]["errors"]),  # type: ignore[index]
        },
        "loso_section_meter": {
            "f1": float(loso_sm_res["overall"]["f1"]),  # type: ignore[index]
            "evF1": float(loso_sm_res["overall"]["micro_event_f1"]),  # type: ignore[index]
            "errors": int(loso_sm_res["overall"]["errors"]),  # type: ignore[index]
            "sections": _section_f1_summary(charts, loso_sm_bins),
        },
    }


def _predict_all(
    model: torch.nn.Module,
    charts: Sequence[ddcl_datasets.DdclChart],
    *,
    max_beats: int,
) -> list[np.ndarray]:
    """Predict slot probability arrays for every chart sequentially.

    Args:
        model: Loaded ITGPT placement model in eval mode.
        charts: Sequence of validation charts.
        max_beats: Pad cap used during inference.

    Returns:
        List of ``(n_beats, 48)`` probability arrays.
    """
    return [
        evaluation.predict_chart_slots(model, chart, max_beats=max_beats)
        for chart in charts
    ]


def main(argv: list[str] | None = None) -> int:
    """Execute zero-training diagnostics and write structured JSON output.

    Args:
        argv: Optional CLI argument list.

    Returns:
        Process exit code.

    Raises:
        ValueError: If an ensemble references an undefined model name.
    """
    args = _build_parser().parse_args(argv)
    wsl_gpu.guard_pytorch_gpu_job(__file__)
    experiment = config.ItgptExperimentConfig.from_json(args.config)
    charts = datasets.load_split_charts(experiment.dataset, "val")
    max_beats = int(experiment.dataset.max_beats)
    subdiv_slots = evaluation.subdivision_slot_map()

    model_specs = [_parse_kv(s) for s in args.models]
    soup_specs = [
        (name, [p.strip() for p in val.split(",") if p.strip()])
        for name, val in (_parse_kv(s) for s in args.soup)
    ]
    ens_specs = [
        (name, [m.strip() for m in val.split("+") if m.strip()])
        for name, val in (_parse_kv(s) for s in args.ensemble)
    ]

    cached_probs: dict[str, list[np.ndarray]] = {}
    results: dict[str, dict[str, object]] = {}

    model_paths: dict[str, str] = {}
    for name, path in model_specs:
        model_paths[name] = path
        model = trainers.load_placement_model(path)
        cached_probs[name] = _predict_all(model, charts, max_beats=max_beats)
        results[name] = _score_candidate(charts, cached_probs[name], subdiv_slots)
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    for name, paths in soup_specs:
        model = zero_training.soup_model(paths)
        cached_probs[name] = _predict_all(model, charts, max_beats=max_beats)
        results[name] = _score_candidate(charts, cached_probs[name], subdiv_slots)
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    for name, members in ens_specs:
        missing = [m for m in members if m not in cached_probs]
        if missing:
            raise ValueError(f"Ensemble {name!r} references unknown models: {missing}")
        member_probs = [cached_probs[m] for m in members]
        for mode in ("prob", "logit"):
            key = f"{name}[{mode}]"
            ens_probs = zero_training.ensemble_probs(member_probs, mode=mode)
            results[key] = _score_candidate(charts, ens_probs, subdiv_slots)

    tta_summary: dict[str, object] = {}
    if model_specs:
        top_name = max(
            (name for name, _ in model_specs),
            key=lambda n: float(results[n]["f1_at_05"]),  # type: ignore[arg-type]
        )
        shifts = sorted(
            {0, *(int(s.strip()) for s in args.tta_shifts.split(",") if s.strip())}
        )
        top_model = trainers.load_placement_model(model_paths[top_name])
        shifted_lists: list[list[np.ndarray]] = []
        for k in shifts:
            if k == 0:
                shifted_lists.append(cached_probs[top_name])
            else:
                shifted_charts = [
                    zero_training.shift_mert_frames(chart, k) for chart in charts
                ]
                shifted_lists.append(
                    _predict_all(top_model, shifted_charts, max_beats=max_beats)
                )
        del top_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        tta_probs = zero_training.ensemble_probs(shifted_lists, mode="prob")
        tta_key = f"{top_name}_tta({'/'.join(str(s) for s in shifts)})"
        results[tta_key] = _score_candidate(charts, tta_probs, subdiv_slots)
        tta_summary = {"base_model": top_name, "shifts": shifts, "result_key": tta_key}

    payload = {
        "config": args.config,
        "n_charts": len(charts),
        "n_beats": sum(c.n_beats for c in charts),
        "tta": tta_summary,
        "results": results,
    }
    out_file = pathlib.Path(args.output)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
