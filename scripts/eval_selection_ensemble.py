#!/usr/bin/env python3
"""Evaluate weighted probability or logit ensembles of Stage-2 selection checkpoints.

Supports homogeneous (multi-seed) and heterogeneous (e.g. DDCL-MERT + ITGPT-MERT)
ensembles across teacher-forced metrics, constrained free-run generation, and
2-foot DDR/ITG playability diagnostics.

Usage:
    python scripts/eval_selection_ensemble.py \\
        --checkpoints ckpt_a.pt ckpt_b.pt --weights 0.5 0.5 --output_json ens.json
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch import nn

from stepcovnet import metrics, runtime, wsl_gpu

wsl_gpu.bootstrap_gpu_script("scripts/eval_selection_ensemble.py")

from stepcovnet.selection import (  # noqa: E402
    config,
    constants,
    datasets,
    evaluation,
    hold_state,
    models,
    playability,
)

VALID_BLEND_MODES = evaluation.VALID_ENSEMBLE_BLEND_MODES
_normalize_weights = evaluation.normalize_ensemble_weights
blend_logits = evaluation.blend_selection_logits
_EnsembleMemberState = evaluation._EnsembleMemberState
_init_member_state = evaluation._init_ensemble_member_state
_step_member_logits = evaluation._step_ensemble_member_logits
generate_chart_ensemble_autoregressive = (
    evaluation.generate_chart_ensemble_autoregressive
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a weighted ensemble of Stage-2 selection checkpoints on "
            "teacher-forced accuracy, constrained free-run validity, and playability."
        ),
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        required=True,
        help="Two or more Stage-2 selection .pt checkpoints.",
    )
    parser.add_argument(
        "--weights",
        nargs="+",
        type=float,
        default=None,
        help="Optional positive ensemble weights matching --checkpoints.",
    )
    parser.add_argument(
        "--blend_mode",
        default="probs",
        choices=VALID_BLEND_MODES,
        help="Combine per-model probabilities ('probs') or raw logits ('logits').",
    )
    parser.add_argument("--split", default="val", choices=("train", "val"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max_charts",
        type=int,
        default=None,
        help="Optional cap on evaluated charts for quick smoke checks.",
    )
    parser.add_argument(
        "--skip_freerun",
        action="store_true",
        default=False,
        help="Skip constrained free-run and playability evaluation.",
    )
    parser.add_argument(
        "--freerun_greedy",
        action="store_true",
        default=False,
        help="Use greedy argmax in constrained free-run instead of nucleus p=0.9.",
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
        help="Also evaluate 4-way Klein-4 equivariant TTA averaging across ensemble members.",
    )
    parser.add_argument(
        "--oof_meta_router",
        action="store_true",
        default=False,
        help=(
            "Also evaluate a song-grouped OOF linear soft meta-router over "
            "per-step rhythm/uncertainty features (requires >= 2 unique songs)."
        ),
    )
    parser.add_argument(
        "--meta_router_folds",
        type=int,
        default=5,
        help="Number of song-grouped cross-validation folds for --oof_meta_router.",
    )
    parser.add_argument(
        "--meta_router_l2",
        type=float,
        default=0.01,
        help="L2 weight penalty on linear meta-router weights.",
    )
    parser.add_argument(
        "--output_json",
        default="",
        help="Optional path to write the ensemble report JSON.",
    )
    return parser


def _dataset_cache_key(
    ds_cfg: config.SelectionDatasetConfig, split: str
) -> tuple[Any, ...]:
    """Build hashable key identifying identical split-loading configurations.

    Args:
        ds_cfg: Dataset config specifying index path, audio type, and filters.
        split: Dataset split name.

    Returns:
        Hashable tuple for deduplicating split loads across models.
    """
    return (
        split,
        ds_cfg.training_index_path,
        ds_cfg.data_root,
        ds_cfg.audio_feature_type,
        ds_cfg.mert_features_dir,
        ds_cfg.mert_file_suffix,
        ds_cfg.include_bundles,
        ds_cfg.exclude_bundles,
        ds_cfg.exclude_difficulties,
        ds_cfg.exclude_normalized_ids,
        ds_cfg.max_train_songs,
        ds_cfg.max_val_songs,
    )


def _load_charts_for_models(
    experiments: Sequence[config.SelectionExperimentConfig],
    *,
    split: str,
    max_charts: int | None = None,
) -> list[list[datasets.SelectionChart]]:
    """Load split charts for each model, deduplicating matching dataset configs.

    Args:
        experiments: Loaded experiment configs for each ensemble checkpoint.
        split: Split name (``"train"`` or ``"val"``).
        max_charts: Optional cap on number of charts evaluated.

    Returns:
        List where entry ``i`` is the chart list for model ``i``.

    Raises:
        ValueError: If models yield different chart counts or mismatched targets.
    """
    cache: dict[tuple[Any, ...], list[datasets.SelectionChart]] = {}
    charts_by_model: list[list[datasets.SelectionChart]] = []
    for exp in experiments:
        key = _dataset_cache_key(exp.dataset, split)
        if key not in cache:
            loaded = datasets.load_selection_split(exp.dataset, split=split)
            if max_charts is not None and max_charts > 0:
                loaded = loaded[: int(max_charts)]
            cache[key] = loaded
        charts_by_model.append(cache[key])

    n_charts = len(charts_by_model[0])
    ref_charts = charts_by_model[0]
    for m_idx, m_charts in enumerate(charts_by_model[1:], start=1):
        if len(m_charts) != n_charts:
            raise ValueError(
                f"Checkpoint {m_idx} loaded {len(m_charts)} charts vs "
                f"checkpoint 0's {n_charts}"
            )
        for c_idx, (c_ref, c_cur) in enumerate(zip(ref_charts, m_charts, strict=True)):
            if c_ref.n_steps != c_cur.n_steps or not np.array_equal(
                c_ref.arrow_codes, c_cur.arrow_codes
            ):
                raise ValueError(
                    f"Chart mismatch at index {c_idx} between checkpoint 0 "
                    f"({c_ref.song_key}) and checkpoint {m_idx} ({c_cur.song_key})"
                )
    return charts_by_model


def _score_chart_logits_sequence(
    ref_charts: Sequence[datasets.SelectionChart],
    logits_per_chart: Sequence[np.ndarray],
) -> dict[str, Any]:
    """Aggregate teacher-forced micro, macro, and per-difficulty metrics."""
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

    for ref_chart, ens_logits in zip(ref_charts, logits_per_chart, strict=True):
        if ref_chart.n_steps == 0:
            continue
        scores = evaluation.score_chart_logits(ens_logits, ref_chart.arrow_codes)
        if scores["n_steps"] <= 0.0:
            continue
        for k in totals:
            totals[k] += scores[k]
        for k in macro_lists:
            val = scores[k]
            if not math.isnan(val):
                macro_lists[k].append(val)

        diff = ref_chart.difficulty
        d_acc = by_diff.setdefault(
            diff,
            {
                "n_charts": 0.0,
                "n_steps": 0.0,
                "loss_sum": 0.0,
                "top1_hits": 0.0,
                "n_hold": 0.0,
                "hold_hits": 0.0,
            },
        )
        d_acc["n_charts"] += 1.0
        d_acc["n_steps"] += scores["n_steps"]
        d_acc["loss_sum"] += scores["loss_sum"]
        d_acc["top1_hits"] += scores["top1_hits"]
        d_acc["n_hold"] += scores["n_hold"]
        d_acc["hold_hits"] += scores["hold_hits"]

        yt = ref_chart.arrow_codes[np.newaxis, :]
        yp = ens_logits[np.newaxis, :, :]
        dist_metric.update_state(yt, yp)
        kind_metric.update_state(yt, yp)

    def _safe_ratio(num: float, denom: float) -> float:
        return float(num / denom) if denom > 0.0 else 0.0

    micro_loss = _safe_ratio(totals["loss_sum"], totals["n_steps"])
    macro_loss = float(np.mean(macro_lists["loss"])) if macro_lists["loss"] else 0.0
    micro = {
        "n_charts": len(ref_charts),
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
    return {"micro": micro, "macro": macro, "by_difficulty": diff_summary}


def _logits_to_probs(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    x = x - np.max(x, axis=-1, keepdims=True)
    exp_x = np.exp(x)
    return (exp_x / np.sum(exp_x, axis=-1, keepdims=True)).astype(np.float32)


def _build_meta_router_features(
    chart: datasets.SelectionChart,
    per_model_probs: Sequence[np.ndarray],
) -> np.ndarray:
    """Build label-free per-step rhythm and per-model uncertainty features."""
    n = chart.n_steps
    phase_rad = 2.0 * math.pi * chart.beat_phase.astype(np.float32)
    cols: list[np.ndarray] = [
        np.log1p(np.maximum(0.0, chart.delta_beat_prev)).astype(np.float32),
        np.log1p(np.maximum(0.0, chart.delta_beat_next)).astype(np.float32),
        np.sin(phase_rad),
        np.cos(phase_rad),
        np.full((n,), min(float(chart.meter), 30.0) / 30.0, dtype=np.float32),
        np.full((n,), min(float(chart.bpm), 400.0) / 400.0, dtype=np.float32),
        np.full((n,), min(float(chart.density), 8.0) / 8.0, dtype=np.float32),
    ]
    inv_log_c = 1.0 / math.log(float(constants.N_ARROW_CLASSES))
    for probs in per_model_probs:
        p = np.clip(probs, 1e-12, 1.0)
        cols.append(np.max(p, axis=-1).astype(np.float32))
        ent = (-np.sum(p * np.log(p), axis=-1) * inv_log_c).astype(np.float32)
        cols.append(ent)
    return np.stack(cols, axis=-1).astype(np.float32, copy=False)


def _fit_fold_linear_meta_router(
    x_tr_np: np.ndarray,
    y_tr_np: np.ndarray,
    prior_bias: torch.Tensor,
    l2_reg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit one fold's L-BFGS softmax linear meta-router on standardized features."""
    x_tr = torch.from_numpy(x_tr_np)
    y_tr = torch.from_numpy(y_tr_np).clamp(min=1e-12)
    n_models = int(y_tr.shape[1])
    w = torch.zeros((x_tr.shape[1], n_models), dtype=torch.float32, requires_grad=True)
    b = prior_bias.clone().detach().requires_grad_(True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=40, line_search_fn="strong_wolfe")
    l2_val = float(l2_reg)

    def _closure() -> torch.Tensor:
        opt.zero_grad()
        gate = torch.softmax(x_tr @ w + b, dim=-1)
        mix = torch.sum(gate * y_tr, dim=-1).clamp(min=1e-12)
        nll = -torch.log(mix).mean()
        loss = nll + l2_val * torch.mean(w * w)
        loss.backward()
        return loss

    opt.step(_closure)
    return w.detach().numpy(), b.detach().numpy()


def evaluate_oof_meta_router(
    ref_charts: Sequence[datasets.SelectionChart],
    per_chart_model_logits: Sequence[Sequence[np.ndarray]],
    prior_weights: Sequence[float],
    *,
    n_folds: int = 5,
    l2_reg: float = 0.01,
) -> dict[str, Any]:
    """Evaluate a song-grouped OOF linear soft meta-router over model logits.

    Strictly groups folds by ``chart.song_key`` with zero song overlap between
    train and validation folds, standardizes features on train-fold statistics
    only, and fits a regularized softmax linear gate initialized at
    ``log(prior_weights)``.

    Args:
        ref_charts: Reference charts aligned with ``per_chart_model_logits``.
        per_chart_model_logits: Per-chart sequence of ``(N, 256)`` logits per model.
        prior_weights: Normalized static ensemble weights used as gate bias init.
        n_folds: Target number of song-grouped folds (capped to unique songs).
        l2_reg: L2 regularization weight on linear gate coefficients.

    Returns:
        Report dict with ``micro``, ``macro``, ``by_difficulty``, ``n_folds``,
        ``n_songs``, and ``l2_reg``.

    Raises:
        ValueError: If fewer than 2 unique songs exist or inputs are mismatched.
    """
    if len(ref_charts) != len(per_chart_model_logits):
        raise ValueError("ref_charts and per_chart_model_logits lengths must match")
    unique_songs = sorted({c.song_key for c in ref_charts if c.n_steps > 0})
    if len(unique_songs) < 2:
        raise ValueError(
            f"OOF meta-router requires >= 2 unique songs, got {len(unique_songs)}"
        )
    eff_folds = max(2, min(int(n_folds), len(unique_songs)))
    song_to_fold = {sk: idx % eff_folds for idx, sk in enumerate(unique_songs)}

    n_models = len(prior_weights)
    prior_bias = torch.log(
        torch.tensor(prior_weights, dtype=torch.float32).clamp(min=1e-6)
    )
    chart_probs: list[list[np.ndarray]] = []
    chart_feats: list[np.ndarray] = []
    chart_tgt_probs: list[np.ndarray] = []
    for ch, m_logits in zip(ref_charts, per_chart_model_logits, strict=True):
        if ch.n_steps == 0:
            chart_probs.append([])
            chart_feats.append(np.zeros((0, 7 + 2 * n_models), dtype=np.float32))
            chart_tgt_probs.append(np.zeros((0, n_models), dtype=np.float32))
            continue
        p_list = [_logits_to_probs(arr) for arr in m_logits]
        chart_probs.append(p_list)
        chart_feats.append(_build_meta_router_features(ch, p_list))
        step_idx = np.arange(ch.n_steps, dtype=np.int64)
        tgt_p = np.stack([p[step_idx, ch.arrow_codes] for p in p_list], axis=-1).astype(
            np.float32
        )
        chart_tgt_probs.append(tgt_p)

    oof_logits: list[np.ndarray] = [
        np.zeros((ch.n_steps, constants.N_ARROW_CLASSES), dtype=np.float32)
        for ch in ref_charts
    ]
    for fold_idx in range(eff_folds):
        tr_idx = [
            i
            for i, ch in enumerate(ref_charts)
            if ch.n_steps > 0 and song_to_fold[ch.song_key] != fold_idx
        ]
        va_idx = [
            i
            for i, ch in enumerate(ref_charts)
            if ch.n_steps > 0 and song_to_fold[ch.song_key] == fold_idx
        ]
        x_tr_np = np.concatenate([chart_feats[i] for i in tr_idx], axis=0)
        y_tr_np = np.concatenate([chart_tgt_probs[i] for i in tr_idx], axis=0)
        mean = x_tr_np.mean(axis=0, keepdims=True)
        std = np.maximum(x_tr_np.std(axis=0, keepdims=True), 1e-6)
        w_np, b_np = _fit_fold_linear_meta_router(
            (x_tr_np - mean) / std, y_tr_np, prior_bias, l2_reg
        )
        for ci in va_idx:
            x_va = (chart_feats[ci] - mean) / std
            logits_g = x_va @ w_np + b_np
            logits_g -= np.max(logits_g, axis=-1, keepdims=True)
            exp_g = np.exp(logits_g)
            gate_va = exp_g / np.sum(exp_g, axis=-1, keepdims=True)
            stacked_p = np.stack(chart_probs[ci], axis=1)  # (N, M, 256)
            blended_p = np.sum(gate_va[:, :, np.newaxis] * stacked_p, axis=1)
            oof_logits[ci] = np.log(np.clip(blended_p, 1e-12, None)).astype(np.float32)

    report = _score_chart_logits_sequence(ref_charts, oof_logits)
    report["n_folds"] = eff_folds
    report["n_songs"] = len(unique_songs)
    report["l2_reg"] = float(l2_reg)
    return report


def _collect_ensemble_chart_logits(
    loaded_models: Sequence[tuple[nn.Module, config.SelectionExperimentConfig]],
    charts_by_model: Sequence[Sequence[datasets.SelectionChart]],
    *,
    blend_mode: str,
    device: torch.device,
    k4_tta: bool = False,
) -> list[list[np.ndarray]]:
    """Run per-chart inference across all ensemble members."""
    ref_charts = charts_by_model[0]
    collected: list[list[np.ndarray]] = []
    for c_idx, ref_chart in enumerate(ref_charts):
        if ref_chart.n_steps == 0:
            collected.append([])
            continue
        collected.append(
            [
                (
                    evaluation.predict_chart_logits_k4_tta(
                        mdl,
                        charts_by_model[m_idx][c_idx],
                        exp,
                        device=device,
                        blend_mode=blend_mode,
                    )
                    if k4_tta
                    else evaluation.predict_chart_logits(
                        mdl,
                        charts_by_model[m_idx][c_idx],
                        exp,
                        device=device,
                    )
                )
                for m_idx, (mdl, exp) in enumerate(loaded_models)
            ]
        )
    return collected


def evaluate_teacher_forced_ensemble(
    loaded_models: Sequence[tuple[nn.Module, config.SelectionExperimentConfig]],
    charts_by_model: Sequence[Sequence[datasets.SelectionChart]],
    weights: Sequence[float],
    *,
    blend_mode: str = "probs",
    device: torch.device,
    k4_tta: bool = False,
) -> dict[str, Any]:
    """Evaluate weighted teacher-forced ensemble predictions across charts.

    Args:
        loaded_models: Sequence of ``(model, experiment_config)`` pairs.
        charts_by_model: Per-model aligned chart lists.
        weights: Normalized weights summing to 1.0.
        blend_mode: ``"probs"`` or ``"logits"``.
        device: Compute device.
        k4_tta: When True, apply 4-way Klein-4 equivariant TTA averaging per
            member via :func:`evaluation.predict_chart_logits_k4_tta`.

    Returns:
        Dictionary with ``micro``, ``macro``, and ``by_difficulty`` metrics.
    """
    ref_charts = charts_by_model[0]
    per_chart_logits = _collect_ensemble_chart_logits(
        loaded_models,
        charts_by_model,
        blend_mode=blend_mode,
        device=device,
        k4_tta=k4_tta,
    )
    blended = [
        (
            blend_logits(m_logits, weights, mode=blend_mode)
            if m_logits
            else np.zeros((0, constants.N_ARROW_CLASSES), dtype=np.float32)
        )
        for m_logits in per_chart_logits
    ]
    return _score_chart_logits_sequence(ref_charts, blended)


def evaluate_freerun_ensemble(
    loaded_models: Sequence[tuple[nn.Module, config.SelectionExperimentConfig]],
    charts_by_model: Sequence[Sequence[datasets.SelectionChart]],
    weights: Sequence[float],
    *,
    blend_mode: str = "probs",
    device: torch.device,
    greedy: bool = False,
    temperature: float = 1.0,
    top_p: float = 0.9,
    enforce_validity: bool = True,
    repetition_penalty_base: float = 1.07,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate constrained free-run validity, ergonomics, and playability.

    Args:
        loaded_models: Sequence of ``(model, experiment_config)`` pairs.
        charts_by_model: Per-model aligned chart lists.
        weights: Normalized model weights summing to 1.0.
        blend_mode: ``"probs"`` or ``"logits"``.
        device: Compute device.
        greedy: Argmax vs nucleus sampling.
        temperature: Sampling temperature.
        top_p: Nucleus threshold.
        enforce_validity: Apply 4-panel hold-state validity mask.
        repetition_penalty_base: N-gram repetition penalty base.
        seed: Base RNG seed.

    Returns:
        Free-run report including validity, distribution match, ergonomics, and
        aggregated ``playability`` metrics.
    """
    dist_metric = metrics.ArrowDistributionMatchMetric(ignore_class=-1)
    kind_metric = metrics.ArrowNoteKindDistributionMetric(ignore_class=-1)
    total_steps = 0.0
    total_violations = 0.0
    pred_erg_list: list[dict[str, float]] = []
    gt_erg_list: list[dict[str, float]] = []
    choreo_list: list[dict[str, float | int]] = []
    gt_choreo_list: list[dict[str, float | int]] = []
    confusion_totals: dict[str, int] = {
        "n_steps": 0,
        "exact_match": 0,
    }
    hold_dur_counts = {
        "n_completed_holds": 0,
        "n_unterminated_holds": 0,
        "n_nested_holds": 0,
        "n_unmatched_releases": 0,
    }

    ref_charts = charts_by_model[0]
    for c_idx, ref_chart in enumerate(ref_charts):
        variants = [m_charts[c_idx] for m_charts in charts_by_model]
        pred_codes = generate_chart_ensemble_autoregressive(
            loaded_models,
            variants,
            weights,
            blend_mode=blend_mode,
            device=device,
            greedy=greedy,
            temperature=temperature,
            top_p=top_p,
            enforce_validity=enforce_validity,
            repetition_penalty_base=repetition_penalty_base,
            seed=int(seed) + c_idx,
        )
        if pred_codes.size == 0:
            continue
        one_hot = np.zeros(
            (1, pred_codes.size, constants.N_ARROW_CLASSES), dtype=np.float32
        )
        one_hot[0, np.arange(pred_codes.size), pred_codes] = 1.0
        dist_metric.update_state(ref_chart.arrow_codes[np.newaxis, :], one_hot)
        kind_metric.update_state(ref_chart.arrow_codes[np.newaxis, :], one_hot)

        pred_erg = hold_state.compute_sequence_ergonomics(
            pred_codes, ref_chart.delta_beat_prev
        )
        gt_erg = hold_state.compute_sequence_ergonomics(
            ref_chart.arrow_codes, ref_chart.delta_beat_prev
        )
        total_steps += pred_erg["n_steps"]
        total_violations += pred_erg["n_violations"]
        pred_erg_list.append(pred_erg)
        gt_erg_list.append(gt_erg)

        play = playability.analyze_playability(
            pred_codes,
            ref_chart.arrow_codes,
            beats=ref_chart.beats,
            times=ref_chart.times_sec,
        )
        choreo_list.append(play["choreography"])
        gt_choreo_list.append(play["gt_choreography"])
        for k in hold_dur_counts:
            hold_dur_counts[k] += int(play["hold_durations"][k])
        confusion_totals["n_steps"] += int(play["confusion"]["n_steps"])
        confusion_totals["exact_match"] += int(play["confusion"]["exact_match"])

    def _mean(items: Sequence[dict[str, Any]], key: str) -> float:
        return float(np.mean([float(d[key]) for d in items])) if items else 0.0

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
        "playability": {
            "pred_doublestep_rate": _mean(choreo_list, "doublestep_rate"),
            "gt_doublestep_rate": _mean(gt_choreo_list, "doublestep_rate"),
            "pred_footswitch_rate": _mean(choreo_list, "footswitch_rate"),
            "gt_footswitch_rate": _mean(gt_choreo_list, "footswitch_rate"),
            "pred_crossover_rate": _mean(choreo_list, "crossover_rate"),
            "gt_crossover_rate": _mean(gt_choreo_list, "crossover_rate"),
            "pred_candle_rate": _mean(choreo_list, "candle_rate"),
            "gt_candle_rate": _mean(gt_choreo_list, "candle_rate"),
            "pred_hand_rate": _mean(choreo_list, "hand_rate"),
            "gt_hand_rate": _mean(gt_choreo_list, "hand_rate"),
            "hold_durations": hold_dur_counts,
            "freerun_exact_match_rate": (
                float(confusion_totals["exact_match"])
                / float(confusion_totals["n_steps"])
                if confusion_totals["n_steps"] > 0
                else 0.0
            ),
        },
    }


def evaluate_selection_ensemble(
    checkpoint_paths: Sequence[str | pathlib.Path],
    *,
    weights: Sequence[float] | None = None,
    blend_mode: str = "probs",
    split: str = "val",
    device: str | torch.device = "auto",
    seed: int = 42,
    max_charts: int | None = None,
    include_freerun: bool = True,
    freerun_greedy: bool = False,
    freerun_rep_penalty: float = 1.07,
    k4_tta: bool = False,
    oof_meta_router: bool = False,
    meta_router_folds: int = 5,
    meta_router_l2: float = 0.01,
) -> dict[str, Any]:
    """Load checkpoints and run teacher-forced + free-run ensemble evaluation.

    Args:
        checkpoint_paths: Paths to Stage-2 selection ``.pt`` checkpoints.
        weights: Optional member weights matching ``checkpoint_paths``.
        blend_mode: ``"probs"`` or ``"logits"``.
        split: Dataset split (``"train"`` or ``"val"``).
        device: Compute device.
        seed: Random seed for free-run sampling.
        max_charts: Optional cap on evaluated charts.
        include_freerun: Run constrained free-run + playability analysis.
        freerun_greedy: Use greedy argmax during free-run.
        freerun_rep_penalty: ITGPT repetition penalty base during free-run.
        k4_tta: When True, also compute 4-way Klein-4 equivariant TTA ensemble
            metrics under ``report["k4_tta"]``.
        oof_meta_router: When True, also evaluate a song-grouped OOF linear
            soft meta-router under ``report["oof_meta_router"]`` (and
            ``report["k4_tta_oof_meta_router"]`` when ``k4_tta=True``).
        meta_router_folds: Number of song-grouped folds for OOF meta-router.
        meta_router_l2: L2 regularization penalty for OOF meta-router.

    Returns:
        Nested evaluation report dictionary.
    """
    norm_weights = _normalize_weights(len(checkpoint_paths), weights)
    target_device = (
        runtime.resolve_device(device) if isinstance(device, str) else device
    )
    loaded = [
        models.load_selection_checkpoint(p, device=target_device)[:2]
        for p in checkpoint_paths
    ]
    charts_by_model = _load_charts_for_models(
        [exp for _, exp in loaded],
        split=split,
        max_charts=max_charts,
    )
    ref_charts = charts_by_model[0]
    if oof_meta_router:
        raw_logits = _collect_ensemble_chart_logits(
            loaded,
            charts_by_model,
            blend_mode=blend_mode,
            device=target_device,
            k4_tta=False,
        )
        blended_static = [
            (
                blend_logits(m_logits, norm_weights, mode=blend_mode)
                if m_logits
                else np.zeros((0, constants.N_ARROW_CLASSES), dtype=np.float32)
            )
            for m_logits in raw_logits
        ]
        tf_report = _score_chart_logits_sequence(ref_charts, blended_static)
    else:
        raw_logits = []
        tf_report = evaluate_teacher_forced_ensemble(
            loaded,
            charts_by_model,
            norm_weights,
            blend_mode=blend_mode,
            device=target_device,
        )
    report: dict[str, Any] = {
        "checkpoints": [str(p) for p in checkpoint_paths],
        "weights": list(norm_weights),
        "blend_mode": blend_mode,
        "split": split,
        "model_types": [exp.model.model_type for _, exp in loaded],
        "eval": tf_report,
    }
    if oof_meta_router:
        report["oof_meta_router"] = evaluate_oof_meta_router(
            ref_charts,
            raw_logits,
            norm_weights,
            n_folds=meta_router_folds,
            l2_reg=meta_router_l2,
        )
    if k4_tta:
        if oof_meta_router:
            k4_raw_logits = _collect_ensemble_chart_logits(
                loaded,
                charts_by_model,
                blend_mode=blend_mode,
                device=target_device,
                k4_tta=True,
            )
            blended_k4 = [
                (
                    blend_logits(m_logits, norm_weights, mode=blend_mode)
                    if m_logits
                    else np.zeros((0, constants.N_ARROW_CLASSES), dtype=np.float32)
                )
                for m_logits in k4_raw_logits
            ]
            report["k4_tta"] = _score_chart_logits_sequence(ref_charts, blended_k4)
            report["k4_tta_oof_meta_router"] = evaluate_oof_meta_router(
                ref_charts,
                k4_raw_logits,
                norm_weights,
                n_folds=meta_router_folds,
                l2_reg=meta_router_l2,
            )
        else:
            report["k4_tta"] = evaluate_teacher_forced_ensemble(
                loaded,
                charts_by_model,
                norm_weights,
                blend_mode=blend_mode,
                device=target_device,
                k4_tta=True,
            )
    if include_freerun:
        report["freerun_constrained"] = evaluate_freerun_ensemble(
            loaded,
            charts_by_model,
            norm_weights,
            blend_mode=blend_mode,
            device=target_device,
            greedy=freerun_greedy,
            enforce_validity=True,
            repetition_penalty_base=freerun_rep_penalty,
            seed=seed,
        )
    return report


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Stage-2 selection ensemble evaluation.

    Args:
        argv: Optional CLI argument list.

    Returns:
        Process exit code.
    """
    args = _build_parser().parse_args(argv)
    report = evaluate_selection_ensemble(
        args.checkpoints,
        weights=args.weights,
        blend_mode=args.blend_mode,
        split=args.split,
        device=args.device,
        seed=args.seed,
        max_charts=args.max_charts,
        include_freerun=not args.skip_freerun,
        freerun_greedy=args.freerun_greedy,
        freerun_rep_penalty=args.freerun_rep_penalty,
        k4_tta=bool(args.k4_tta),
        oof_meta_router=bool(args.oof_meta_router),
        meta_router_folds=args.meta_router_folds,
        meta_router_l2=args.meta_router_l2,
    )
    micro = report["eval"]["micro"]
    macro = report["eval"]["macro"]
    print(
        f"[selection ensemble] models={report['model_types']} "
        f"blend={report['blend_mode']} weights={[round(w, 3) for w in report['weights']]} "
        f"split={report['split']} charts={micro['n_charts']} steps={micro['n_steps']}\n"
        f"  MICRO: loss={micro['loss']:.4f} ppl={micro['ppl']:.3f} "
        f"top1={micro['top1_acc']:.4f} top2={micro['top2_acc']:.4f} "
        f"hold={micro['hold_acc']:.4f} jump={micro['jump_acc']:.4f} "
        f"dist={micro['arrow_dist_match']:.4f}\n"
        f"  MACRO: loss={macro['loss']:.4f} top1={macro['top1_acc']:.4f} "
        f"hold={macro['hold_acc']:.4f}",
        flush=True,
    )
    if "k4_tta" in report:
        km = report["k4_tta"]["micro"]
        k_macro = report["k4_tta"]["macro"]
        print(
            f"  K4-TTA MICRO: loss={km['loss']:.4f} ({km['loss'] - micro['loss']:+.4f}) "
            f"ppl={km['ppl']:.3f} top1={km['top1_acc']:.4f} "
            f"({km['top1_acc'] - micro['top1_acc']:+.4f}) "
            f"top2={km['top2_acc']:.4f} hold={km['hold_acc']:.4f} "
            f"jump={km['jump_acc']:.4f} dist={km['arrow_dist_match']:.4f}\n"
            f"  K4-TTA MACRO: loss={k_macro['loss']:.4f} top1={k_macro['top1_acc']:.4f} "
            f"hold={k_macro['hold_acc']:.4f}",
            flush=True,
        )
    for label, key, base_m in (
        ("OOF META-ROUTER", "oof_meta_router", micro),
        (
            "K4-TTA OOF META-ROUTER",
            "k4_tta_oof_meta_router",
            report.get("k4_tta", {}).get("micro", micro),
        ),
    ):
        if key in report:
            rm = report[key]["micro"]
            rM = report[key]["macro"]
            print(
                f"  {label} ({report[key]['n_folds']}f/{report[key]['n_songs']}songs): "
                f"loss={rm['loss']:.4f} ({rm['loss'] - base_m['loss']:+.4f}) "
                f"top1={rm['top1_acc']:.4f} ({rm['top1_acc'] - base_m['top1_acc']:+.4f}) "
                f"hold={rm['hold_acc']:.4f} | MACRO loss={rM['loss']:.4f} "
                f"top1={rM['top1_acc']:.4f}",
                flush=True,
            )
    if "freerun_constrained" in report:
        fc = report["freerun_constrained"]
        pl = fc["playability"]
        print(
            f"  FREERUN constrained: val={fc['hard_validity']:.4f} "
            f"({int(fc['n_violations'])} viol) dist={fc['arrow_dist_match']:.4f} "
            f"kind={fc['note_kind_dist_match']:.4f} "
            f"doublestep={pl['pred_doublestep_rate']:.4f} "
            f"footswitch={pl['pred_footswitch_rate']:.4f} "
            f"crossover={pl['pred_crossover_rate']:.4f}",
            flush=True,
        )
    if args.output_json:
        out_path = pathlib.Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
            handle.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
