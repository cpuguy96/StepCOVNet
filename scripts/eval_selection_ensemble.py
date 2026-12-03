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
import contextlib
import dataclasses
import gc
import hashlib
import json
import math
import os
import pathlib
from collections.abc import Callable, Sequence
from typing import Any, cast

import numpy as np
import torch
from torch import nn

try:
    from scipy import optimize as scipy_optimize
except ImportError:  # pragma: no cover - optional dependency guard
    scipy_optimize = None  # type: ignore[assignment]
try:
    from sklearn.ensemble import HistGradientBoostingRegressor
except ImportError:  # pragma: no cover - optional dependency guard
    HistGradientBoostingRegressor = None  # type: ignore[assignment,misc]
try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover - optional dependency guard
    threadpool_limits = None  # type: ignore[assignment]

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
from stepcovnet.selection import (  # noqa: E402
    eval as selection_eval,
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
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help=(
            "Maximum chart/view sequences batched per forward pass for DDC and "
            "ITGPT teacher-forced / logit-caching inference (1 disables batching)."
        ),
    )
    parser.add_argument(
        "--ddcl_batch_size",
        type=int,
        default=512,
        help="Step-row batch size for flattened DDCL inference (default 512).",
    )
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
        "--k4_tta_keep_step0",
        action="store_true",
        default=False,
        help="Preserve canonical m=0 identity logits at step t=0 when --k4_tta is set.",
    )
    parser.add_argument(
        "--k4_tta_only",
        action="store_true",
        default=False,
        help=(
            "When --k4_tta is set, skip single-view eval and single-view "
            "OOF meta-router solves."
        ),
    )
    parser.add_argument(
        "--logits_cache_dir",
        default="",
        help=(
            "Optional directory for caching per-model chart logits (.npz) across "
            "runs (keyed by ckpt path/mtime/size, split, charts, and TTA settings)."
        ),
    )
    parser.add_argument(
        "--cache_logits_only",
        action="store_true",
        default=False,
        help=(
            "Requires --logits_cache_dir: populate missing per-model .npz logit "
            "caches across --checkpoints one-by-one and exit without running OOF "
            "meta-router or ensemble blending."
        ),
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
        "--meta_router_rich_features",
        action="store_true",
        default=False,
        help=(
            "Use causal Klein-4 invariant rich features (agreement, pairwise "
            "cos/KL, note-kind marginals, accent, motif v2/v3, sustain-to-next, "
            "foot stance, step progress) in --oof_meta_router."
        ),
    )
    parser.add_argument(
        "--meta_router_temp_scale",
        action="store_true",
        default=False,
        help=(
            "Fit per-model scalar temperatures 1/T_m strictly inside each train "
            "fold before blending in --oof_meta_router."
        ),
    )
    parser.add_argument(
        "--meta_router_hybrid",
        action="store_true",
        default=False,
        help=(
            "Blend uncalibrated prob + calibrated logp scalar meta-routers via "
            "inner song-grouped CV (alpha_logp, T_ens) inside each outer fold."
        ),
    )
    parser.add_argument(
        "--meta_router_mlp",
        action="store_true",
        default=False,
        help=(
            "Extend the linear meta-router head with a regularized zero-init "
            "residual 2-layer GELU+Dropout MLP and inner song-grouped CV scaling."
        ),
    )
    parser.add_argument(
        "--meta_router_mlp_hidden",
        type=int,
        default=32,
        help="Hidden width of the residual MLP meta-router branch.",
    )
    parser.add_argument(
        "--meta_router_mlp_dropout",
        type=float,
        default=0.25,
        help="Dropout probability inside the residual MLP meta-router branch.",
    )
    parser.add_argument(
        "--meta_router_note_kind",
        action="store_true",
        default=False,
        help=(
            "Fit a 5-way Note-Kind-Factored gate (single_tap, jump_or_hand, "
            "hold_start, hold_end, empty) in --oof_meta_router."
        ),
    )
    parser.add_argument(
        "--meta_router_cal_prob",
        action="store_true",
        default=False,
        help=(
            "Fit strictly fold-isolated per-model temperatures T_m^* before "
            "arithmetic probability routing in --oof_meta_router / "
            "--meta_router_hybrid."
        ),
    )
    parser.add_argument(
        "--meta_router_prob_temp_alpha",
        type=float,
        default=0.0,
        help=(
            "Fractional damping alpha in [0, 1] on per-model temperatures before "
            "arithmetic prob routing: T_eff = 1 + alpha * (T_m^* - 1). "
            "Default 0.0 leaves probs uncalibrated unless --meta_router_cal_prob "
            "is set (which defaults alpha=1.0)."
        ),
    )
    parser.add_argument(
        "--meta_router_slsqp_prior",
        action="store_true",
        default=False,
        help=(
            "Initialize each OOF meta-router fold bias from a fold-local simplex "
            "SLSQP NLL fit over tr_idx instead of uniform 1/M weights."
        ),
    )
    parser.add_argument(
        "--meta_router_bias_l2",
        type=float,
        default=0.0,
        help=(
            "L2 penalty anchoring OOF meta-router gate bias b toward prior_bias "
            "(default: 0.0)."
        ),
    )
    parser.add_argument(
        "--meta_router_hierarchical_families",
        action="store_true",
        default=False,
        help=(
            "Route OOF meta-router over fold-local SLSQP-collapsed model family "
            "mixtures instead of all M raw models (avoids O(M^2) rich features)."
        ),
    )
    parser.add_argument(
        "--meta_router_hier_blend",
        type=float,
        default=1.0,
        help=(
            "Mixture weight in [0, 1] on the hierarchical family router when "
            "--meta_router_hierarchical_families is enabled (1.0 = pure family router)."
        ),
    )
    parser.add_argument(
        "--apply_valid_action_mask",
        action="store_true",
        default=False,
        help=(
            "Mask StepMania hold-illegal arrow classes to zero mass via causal "
            "hold_state.valid_action_mask on ensemble outputs."
        ),
    )
    parser.add_argument(
        "--knn_cache_lam",
        type=float,
        default=0.0,
        help=(
            "Causal within-song continuous kNN-LM interpolation weight in [0, 1] "
            "over earlier steps j < t (0.0 disables)."
        ),
    )
    parser.add_argument(
        "--knn_k",
        type=int,
        default=16,
        help="Number of top causal neighbors retrieved when --knn_cache_lam > 0.",
    )
    parser.add_argument(
        "--knn_temp",
        type=float,
        default=0.05,
        help="Cosine similarity softmax temperature for causal kNN retrieval.",
    )
    parser.add_argument(
        "--oof_temperature",
        action="store_true",
        default=False,
        help=(
            "Apply song-grouped OOF scalar logit temperature scaling (fitted "
            "strictly on OOF training folds) to ensemble predictions."
        ),
    )
    parser.add_argument(
        "--oof_causal_song_cal",
        action="store_true",
        default=False,
        help=(
            "Also report strictly causal online 2nd-order Newton per-song "
            "calibration (over 0..t-1 steps only; teacher-forced/OOF eval only, "
            "never free-run) alongside the base OOF report."
        ),
    )
    parser.add_argument(
        "--top16_cand_stacker",
        default="none",
        choices=("none", "lin", "mlp", "blend", "hgb", "blend_hgb"),
        help=(
            "Optional Stage-2 OOF Top-16 candidate-space residual stacker "
            "('none', 'lin', 'mlp', 'blend' = 0.35*lin + 0.65*3-seed mlp, "
            "'hgb' = 2nd-order Softmax Newton HistGradientBoostingRegressor, "
            "or 'blend_hgb' = 0.80*blend + 0.20*hgb) "
            "trained strictly within song folds."
        ),
    )
    parser.add_argument(
        "--top16_cand_v3",
        action="store_true",
        default=False,
        help=(
            "Extend --top16_cand_stacker with causal CandV3 features "
            "(note_kind x family logp stats, causal chart-so-far hold/jump rates, "
            "and K4-orbit sibling logp margins)."
        ),
    )
    parser.add_argument(
        "--top16_cand_mlp_hidden",
        type=int,
        default=32,
        help=(
            "Hidden width for the MLP branch of --top16_cand_stacker "
            "(default: 32; 48 or 64 recommended with --top16_cand_mlp_cosine)."
        ),
    )
    parser.add_argument(
        "--cand_weighted_family_feats",
        "--top16_cand_weighted_family_feats",
        dest="cand_weighted_family_feats",
        action="store_true",
        default=False,
        help=(
            "When --top16_cand_v3 is enabled, compute per-family candidate logp "
            "summaries inside each outer fold using fold-local SLSQP weights "
            "fitted strictly on training-fold ground truth."
        ),
    )
    parser.add_argument(
        "--top16_cand_mlp_epochs",
        type=int,
        default=12,
        help=(
            "Training epochs per fold/seed for --top16_cand_stacker neural branches "
            "(default: 12; 16 recommended with --top16_cand_mlp_cosine)."
        ),
    )
    parser.add_argument(
        "--top16_cand_mlp_cosine",
        action="store_true",
        default=False,
        help=(
            "Enable CosineAnnealingLR (eta_min=3e-4) and weight_decay=0.02 in "
            "--top16_cand_stacker neural branches."
        ),
    )
    parser.add_argument(
        "--top16_cand_hgb_mode",
        default="newton_raw",
        choices=("newton_raw", "sqrth_cal", "grad_cal", "dual_cal"),
        help=(
            "HGB stacker mode for --top16_cand_stacker='hgb'/'blend_hgb': "
            "'newton_raw' (legacy weighted 2nd-order Newton), 'sqrth_cal' (fast "
            "unweighted sqrt-Hessian target + 2-fold inner (alpha, beta) cal), "
            "'grad_cal' (fast unweighted gradient target + inner cal), or "
            "'dual_cal' (0.43*sqrth_cal + 0.57*grad_cal log-prob pool)."
        ),
    )
    parser.add_argument(
        "--top16_cand_hgb_weight",
        type=float,
        default=0.20,
        help=(
            "HGB mixture weight in [0, 1] when --top16_cand_stacker='blend_hgb' "
            "(default: 0.20)."
        ),
    )
    parser.add_argument(
        "--top16_cand_hgb_geo",
        action="store_true",
        default=False,
        help=(
            "Use geometric log-prob pooling instead of arithmetic prob pooling "
            "when mixing blend and HGB in --top16_cand_stacker='blend_hgb'."
        ),
    )
    parser.add_argument(
        "--top16_cand_regime_feats",
        action="store_true",
        default=False,
        help=(
            "Append 3 causal step-regime scalars (chart_progress, normalized "
            "base_entropy, and top1_top2_margin) to --top16_cand_stacker features."
        ),
    )
    parser.add_argument(
        "--top16_cand_slsqp_heads",
        action="store_true",
        default=False,
        help=(
            "Blend multi-head --top16_cand_stacker OOF predictions (lin, mlp, "
            "and HGB sub-heads) using strictly fold-local outer training-fold "
            "SLSQP weights instead of fixed mixture constants."
        ),
    )
    parser.add_argument(
        "--top16_cand_seq_neural",
        action="store_true",
        default=False,
        help=(
            "Fit a strictly causal 2-layer chart-sequence GRU Top-16 residual "
            "meta-stacker inside song-grouped OOF folds and blend it fold-locally "
            "with Stage-1 (and active cand stacker) predictions via SLSQP."
        ),
    )
    parser.add_argument(
        "--top16_cand_seq_epochs",
        type=int,
        default=30,
        help="Training epochs per fold for --top16_cand_seq_neural.",
    )
    parser.add_argument(
        "--top16_cand_seq_dim",
        type=int,
        default=64,
        help="Hidden sequence dimension for --top16_cand_seq_neural.",
    )
    parser.add_argument(
        "--top16_cand_seq_device",
        default="auto",
        help="Device ('auto', 'cpu', or 'cuda') for --top16_cand_seq_neural.",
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


def _resolve_chart_corpora_safe(
    ref_charts: Sequence[datasets.SelectionChart],
    dataset_config: config.SelectionDatasetConfig | None,
) -> list[str] | None:
    """Resolve source corpus labels without failing on synthetic paths."""
    if dataset_config is None:
        return None
    idx_path = str(dataset_config.training_index_path or "").strip()
    if str(dataset_config.data_root or "").strip() or (
        idx_path and pathlib.Path(idx_path).is_file()
    ):
        return selection_eval._resolve_chart_corpora(ref_charts, dataset_config)
    corpora: list[str] = []
    for ch in ref_charts:
        ap = str(ch.audio_path).replace("\\", "/").lower()
        sk = ch.song_key.lower()
        if "fraxtil" in ap or "fraxtil" in sk:
            corpora.append("fraxtil")
        elif "final_data" in ap or "final_data" in sk:
            corpora.append("final_data")
        else:
            corpora.append("primary")
    return corpora


def _score_chart_logits_sequence(
    ref_charts: Sequence[datasets.SelectionChart],
    logits_per_chart: Sequence[np.ndarray],
    *,
    dataset_config: config.SelectionDatasetConfig | None = None,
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
    out_report: dict[str, Any] = {
        "micro": micro,
        "macro": macro,
        "by_difficulty": diff_summary,
    }
    corpora = _resolve_chart_corpora_safe(ref_charts, dataset_config)
    if corpora is not None and (
        len(set(corpora)) > 1 or any(c in ("final_data", "fraxtil") for c in corpora)
    ):
        by_corpus: dict[str, dict[str, Any]] = {}
        for corp_label in sorted(set(corpora)):
            sub_charts = [
                ch
                for ch, c_lbl in zip(ref_charts, corpora, strict=True)
                if c_lbl == corp_label
            ]
            sub_logits = [
                lg
                for lg, c_lbl in zip(logits_per_chart, corpora, strict=True)
                if c_lbl == corp_label
            ]
            sub_rep = _score_chart_logits_sequence(
                sub_charts, sub_logits, dataset_config=None
            )
            by_corpus[corp_label] = {
                "micro": sub_rep["micro"],
                "macro": sub_rep["macro"],
            }
        out_report["by_corpus"] = by_corpus
    return out_report


def _logits_to_probs(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    x = x - np.max(x, axis=-1, keepdims=True)
    exp_x = np.exp(x)
    return (exp_x / np.sum(exp_x, axis=-1, keepdims=True)).astype(np.float32)


def _logits_to_log_probs(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    x = x - np.max(x, axis=-1, keepdims=True)
    lse = np.log(np.sum(np.exp(x), axis=-1, keepdims=True))
    return (x - lse).astype(np.float32)


def _fit_temperature_scalar(logits: np.ndarray, targets: np.ndarray) -> float:
    """Fit scalar temperature T in [0.5, 2.5] minimizing NLL on train logits."""
    if targets.size == 0:
        return 1.0
    z = np.asarray(logits, dtype=np.float32)
    idx = np.arange(targets.shape[0], dtype=np.int64)
    best_t = 1.0
    best_nll = float("inf")
    for temp in np.linspace(0.50, 2.50, 101):
        scaled = z / float(temp)
        m = np.max(scaled, axis=-1, keepdims=True)
        lse = m[:, 0] + np.log(np.sum(np.exp(scaled - m), axis=-1))
        nll = float(np.mean(lse - scaled[idx, targets]))
        if nll < best_nll:
            best_nll = nll
            best_t = float(temp)
    lo = max(0.50, best_t - 0.03)
    hi = min(2.50, best_t + 0.03)
    for temp in np.linspace(lo, hi, 31):
        scaled = z / float(temp)
        m = np.max(scaled, axis=-1, keepdims=True)
        lse = m[:, 0] + np.log(np.sum(np.exp(scaled - m), axis=-1))
        nll = float(np.mean(lse - scaled[idx, targets]))
        if nll < best_nll:
            best_nll = nll
            best_t = float(temp)
    return float(best_t)


def _build_rich_meta_router_cols(
    chart: datasets.SelectionChart,
    per_model_probs: Sequence[np.ndarray],
    dataset_config: config.SelectionDatasetConfig | None = None,
) -> list[np.ndarray]:
    """Build causal Klein-4 invariant rich step features for the OOF meta-router."""
    n = chart.n_steps
    n_models = max(1, len(per_model_probs))
    cols: list[np.ndarray] = []
    inv_log_c = 1.0 / math.log(float(constants.N_ARROW_CLASSES))
    argmaxes: list[np.ndarray] = []

    for probs in per_model_probs:
        p = np.clip(probs, 1e-9, 1.0)
        ent = (-np.sum(p * np.log(p), axis=-1) * inv_log_c).astype(np.float32)
        part2 = np.partition(probs, -2, axis=-1)[:, -2:]
        top1_p = part2[:, 1].astype(np.float32)
        top2_p = part2[:, 0].astype(np.float32)
        margin = (top1_p - top2_p).astype(np.float32)
        cols.extend([top1_p, top2_p, margin, ent])
        for kind_i in range(constants.N_NOTE_KINDS):
            cols.append(
                probs[:, constants.NOTE_KIND_CLASS_INDICES[kind_i]]
                .sum(axis=-1)
                .astype(np.float32)
            )
        argmaxes.append(probs.argmax(axis=-1))

    am_stack = np.stack(argmaxes, axis=-1)
    n_unique = np.array([len(set(row)) for row in am_stack], dtype=np.float32) / float(
        n_models
    )
    cols.append(n_unique)
    for k in range(len(per_model_probs)):
        agree = (am_stack == am_stack[:, k : k + 1]).sum(axis=-1).astype(
            np.float32
        ) / float(n_models)
        cols.append(agree)
    for i in range(len(per_model_probs)):
        pi = np.clip(per_model_probs[i], 1e-7, 1.0)
        ni = np.linalg.norm(pi, axis=-1) + 1e-9
        for j in range(i + 1, len(per_model_probs)):
            pj = np.clip(per_model_probs[j], 1e-7, 1.0)
            nj = np.linalg.norm(pj, axis=-1) + 1e-9
            cos_ij = (np.sum(pi * pj, axis=-1) / (ni * nj)).astype(np.float32)
            kl_ij = 0.5 * (
                np.sum(pi * (np.log(pi) - np.log(pj)), axis=-1)
                + np.sum(pj * (np.log(pj) - np.log(pi)), axis=-1)
            )
            cols.extend([cos_ij, np.clip(kl_ij, 0.0, 10.0).astype(np.float32)])

    hs = chart.hold_states.astype(np.float32)
    n_held = (hs > 0).sum(axis=-1).astype(np.float32) / 4.0
    any_held = (n_held > 0).astype(np.float32)
    pr = (
        chart.panel_recency
        if chart.panel_recency is not None
        else hold_state.compute_causal_panel_recency(chart.arrow_codes, chart.beats)
    ).astype(np.float32)
    cols.extend(
        [
            chart.delta_beat_prev.astype(np.float32),
            chart.delta_beat_next.astype(np.float32),
            chart.beat_phase.astype(np.float32),
            np.full((n,), min(float(chart.meter), 30.0) / 30.0, dtype=np.float32),
            np.full((n,), min(float(chart.bpm), 400.0) / 400.0, dtype=np.float32),
            np.full((n,), min(float(chart.density), 8.0) / 8.0, dtype=np.float32),
            n_held,
            any_held,
            pr.min(axis=-1),
            pr.max(axis=-1),
            pr.mean(axis=-1),
            pr.std(axis=-1),
        ]
    )

    eff_ds = (
        dataset_config
        if dataset_config is not None
        else config.SelectionDatasetConfig(training_index_path="")
    )
    eff_radius = int(eff_ds.audio_radius)
    accent = chart.get_mert_accent_features(radius=eff_radius)
    for col_i in range(accent.shape[1]):
        cols.append(accent[:, col_i].astype(np.float32))

    v2_ds = dataclasses.replace(
        eff_ds, use_motif_input=True, motif_version=max(2, int(eff_ds.motif_version))
    )
    aux_m0 = datasets.build_aux_features(chart, v2_ds, mirror_mode=0)
    msl = v2_ds.motif_slice
    assert msl is not None
    mf = aux_m0[:, msl[0] : msl[1]]
    cols.extend(
        [
            mf[:, 0],
            mf[:, 1],
            mf[:, 2],
            mf[:, 35:39].max(axis=-1),
            mf[:, 39],
            mf[:, 42],
            mf[:, 43],
            mf[:, 45],
            mf[:, 46],
            mf[:, 47],
            mf[:, 80:84].sum(axis=-1),
        ]
    )

    susnext = chart.get_sustain_to_next_features(radius=eff_radius)
    for col_i in range(susnext.shape[1]):
        cols.append(susnext[:, col_i].astype(np.float32))

    v3_ds = dataclasses.replace(
        eff_ds, use_motif_input=True, motif_version=max(3, int(eff_ds.motif_version))
    )
    cand_feats, _, cand_valid = chart.get_motif_v3_candidates(v3_ds, mirror_mode=0)
    k_tot = max(1, int(cand_valid.shape[1]))
    valid_cnt = cand_valid.sum(axis=1).astype(np.float32)
    sims = np.where(cand_valid, cand_feats[:, :, 1], 0.0)
    cols.extend(
        [
            (valid_cnt / float(k_tot)).astype(np.float32),
            sims.max(axis=1).astype(np.float32),
            (sims.sum(axis=1) / np.maximum(1.0, valid_cnt)).astype(np.float32),
        ]
    )

    fs = hold_state.compute_causal_foot_stance(chart.arrow_codes, chart.beats).astype(
        np.float32
    )
    step_pos = np.arange(n, dtype=np.float32)
    cols.extend(
        [
            (fs[:, 8] + fs[:, 9]).astype(np.float32),
            (fs[:, 10:14].sum(axis=-1) / 2.0).astype(np.float32),
            (step_pos / max(1.0, float(n - 1))).astype(np.float32),
            (step_pos == 0.0).astype(np.float32),
        ]
    )
    return cols


def _build_meta_router_features(
    chart: datasets.SelectionChart,
    per_model_probs: Sequence[np.ndarray],
    *,
    rich_features: bool = False,
    dataset_config: config.SelectionDatasetConfig | None = None,
) -> np.ndarray:
    """Build label-free per-step rhythm and per-model uncertainty features."""
    if rich_features:
        cols = _build_rich_meta_router_cols(
            chart, per_model_probs, dataset_config=dataset_config
        )
        return np.stack(cols, axis=-1).astype(np.float32, copy=False)

    n = chart.n_steps
    phase_rad = 2.0 * math.pi * chart.beat_phase.astype(np.float32)
    cols = [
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


def _fit_fold_slsqp_weights(y_prob_tr: np.ndarray) -> np.ndarray:
    """Fit non-negative simplex weights minimizing target NLL on ``y_prob_tr``."""
    m_cnt = int(y_prob_tr.shape[1])
    if m_cnt <= 1:
        return np.ones((max(1, m_cnt),), dtype=np.float32)
    yp = np.asarray(y_prob_tr, dtype=np.float64)
    x0 = np.full(m_cnt, 1.0 / float(m_cnt), dtype=np.float64)
    if scipy_optimize is not None:

        def _obj(w_vec: np.ndarray) -> tuple[float, np.ndarray]:
            mix = np.clip(yp @ w_vec, 1e-12, None)
            loss = float(-np.log(mix).mean())
            grad = -(yp / mix[:, None]).mean(axis=0)
            return loss, grad

        res = scipy_optimize.minimize(
            _obj,
            x0,
            jac=True,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * m_cnt,
            constraints=[{"type": "eq", "fun": lambda w: float(w.sum() - 1.0)}],
            options={"maxiter": 200, "ftol": 1e-9},
        )
        w_out = np.maximum(np.asarray(res.x, dtype=np.float64), 0.0)
        tot = float(w_out.sum())
        if tot > 1e-12 and np.all(np.isfinite(w_out)):
            return (w_out / tot).astype(np.float32)

    yp_t = torch.from_numpy(np.clip(yp, 1e-12, 1.0).astype(np.float32))
    z = torch.zeros((m_cnt,), dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([z], lr=1.0, max_iter=60, line_search_fn="strong_wolfe")

    def _clos() -> torch.Tensor:
        opt.zero_grad()
        w_s = torch.softmax(z, dim=-1)
        mix = torch.matmul(yp_t, w_s).clamp(min=1e-12)
        loss = -torch.log(mix).mean()
        loss.backward()
        return loss

    opt.step(_clos)
    with torch.no_grad():
        return torch.softmax(z, dim=-1).numpy().astype(np.float32)


def _bias_anchor_penalty(
    b: torch.Tensor, prior_anchor: torch.Tensor, bias_l2_reg: float
) -> torch.Tensor | float:
    """Return L2 anchor penalty ``bias_l2_reg * sum((b - prior_anchor)^2)``."""
    eff = float(bias_l2_reg)
    if eff <= 0.0:
        return 0.0
    return eff * torch.sum((b - prior_anchor) ** 2)


def _fit_fold_linear_meta_router(
    x_tr_np: np.ndarray,
    y_tr_np: np.ndarray,
    prior_bias: torch.Tensor,
    l2_reg: float,
    *,
    use_sum_l2: bool = False,
    bias_l2_reg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit one fold's L-BFGS softmax linear meta-router on standardized features."""
    x_tr = torch.from_numpy(x_tr_np)
    y_tr = torch.from_numpy(y_tr_np).clamp(min=1e-12)
    n_models = int(y_tr.shape[1])
    w = torch.zeros((x_tr.shape[1], n_models), dtype=torch.float32, requires_grad=True)
    prior_anchor = prior_bias.detach()
    b = prior_anchor.clone().requires_grad_(True)
    opt = torch.optim.LBFGS(
        [w, b], lr=1.0, max_iter=80 if use_sum_l2 else 40, line_search_fn="strong_wolfe"
    )
    l2_val = float(l2_reg)

    def _closure() -> torch.Tensor:
        opt.zero_grad()
        gate = torch.softmax(x_tr @ w + b, dim=-1)
        mix = torch.sum(gate * y_tr, dim=-1).clamp(min=1e-12)
        nll = -torch.log(mix).mean()
        reg_term = torch.sum(w * w) if use_sum_l2 else torch.mean(w * w)
        loss = (
            nll + l2_val * reg_term + _bias_anchor_penalty(b, prior_anchor, bias_l2_reg)
        )
        loss.backward()
        return loss

    opt.step(_closure)
    return w.detach().numpy(), b.detach().numpy()


def _fit_fold_logp_linear_meta_router(
    x_tr_np: np.ndarray,
    logp_tr_np: np.ndarray,
    targets_np: np.ndarray,
    prior_bias: torch.Tensor,
    l2_reg: float,
    *,
    bias_l2_reg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit one fold's L-BFGS softmax linear gate blending per-model log-probs."""
    x_tr = torch.from_numpy(x_tr_np)
    lt = torch.from_numpy(logp_tr_np)
    yt = torch.from_numpy(targets_np).to(torch.long)
    n_models = int(lt.shape[1])
    w = torch.zeros((x_tr.shape[1], n_models), dtype=torch.float32, requires_grad=True)
    prior_anchor = prior_bias.detach()
    b = prior_anchor.clone().requires_grad_(True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=80, line_search_fn="strong_wolfe")
    l2_val = float(l2_reg)

    def _closure() -> torch.Tensor:
        opt.zero_grad()
        gate = torch.softmax(x_tr @ w + b, dim=-1)
        mixed_logits = torch.einsum("nk,nkc->nc", gate, lt)
        nll = torch.nn.functional.cross_entropy(mixed_logits, yt)
        loss = (
            nll
            + l2_val * torch.sum(w * w)
            + _bias_anchor_penalty(b, prior_anchor, bias_l2_reg)
        )
        loss.backward()
        return loss

    opt.step(_closure)
    return w.detach().numpy(), b.detach().numpy()


class _ResidualMlpMetaRouter(nn.Module):
    """Zero-init 2-layer residual MLP added onto a linear meta-router head."""

    def __init__(
        self,
        w_lin: np.ndarray,
        b_lin: np.ndarray,
        hidden_dim: int = 32,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        in_dim, n_models = int(w_lin.shape[0]), int(w_lin.shape[1])
        h_dim = max(4, int(hidden_dim))
        self.register_buffer("w_lin", torch.from_numpy(w_lin.astype(np.float32)))
        self.register_buffer("b_lin", torch.from_numpy(b_lin.astype(np.float32)))
        self.fc1 = nn.Linear(in_dim, h_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(float(max(0.0, min(0.9, dropout))))
        self.fc2 = nn.Linear(h_dim, n_models)
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def linear_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Compute convex linear gate logits ``x @ W + b``."""
        w_buf = self.w_lin
        b_buf = self.b_lin
        assert isinstance(w_buf, torch.Tensor) and isinstance(b_buf, torch.Tensor)
        return x @ w_buf + b_buf

    def residual_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Compute residual MLP logits ``W2(Dropout(GELU(W1 * x + b1)))``."""
        return self.fc2(self.drop(self.act(self.fc1(x))))

    def forward(self, x: torch.Tensor, residual_scale: float = 1.0) -> torch.Tensor:
        """Compute gate logits ``W * x + b + residual_scale * MLP(x)``."""
        lin = self.linear_logits(x)
        if residual_scale == 0.0:
            return lin
        return lin + float(residual_scale) * self.residual_logits(x)


@dataclasses.dataclass
class _FoldGateModel:
    """Linear + optional residual MLP (+ note-kind) meta-router for one fold."""

    w: np.ndarray
    b: np.ndarray
    mlp: _ResidualMlpMetaRouter | None = None
    residual_scale: float = 0.0
    theta_nk: np.ndarray | None = None
    nk_bias: np.ndarray | None = None


_MLP_RESIDUAL_SCALES: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0)


def _softmax_np(logits_g: np.ndarray) -> np.ndarray:
    """Numerically stable softmax along the last axis returning float32."""
    shifted = logits_g - np.max(logits_g, axis=-1, keepdims=True)
    exp_g = np.exp(shifted)
    return (exp_g / np.sum(exp_g, axis=-1, keepdims=True)).astype(np.float32)


def _predict_gate_weights(
    x_mat: np.ndarray, w_np: np.ndarray, b_np: np.ndarray
) -> np.ndarray:
    """Evaluate per-step softmax gate weights ``softmax(x @ W + b)``."""
    return _softmax_np(x_mat @ w_np + b_np)


def _predict_fold_gate_logits(
    x_mat: np.ndarray, gate_model: _FoldGateModel
) -> np.ndarray:
    """Evaluate raw per-step gate logits ``W * x + b (+ s * MLP(x))``."""
    if gate_model.mlp is None or gate_model.residual_scale == 0.0:
        return (x_mat @ gate_model.w + gate_model.b).astype(np.float32)
    gate_model.mlp.eval()
    with torch.no_grad():
        x_t = torch.from_numpy(np.asarray(x_mat, dtype=np.float32))
        return (
            gate_model.mlp(x_t, residual_scale=gate_model.residual_scale)
            .numpy()
            .astype(np.float32)
        )


def _predict_fold_gate_weights(
    x_mat: np.ndarray, gate_model: _FoldGateModel
) -> np.ndarray:
    """Evaluate per-step softmax gate weights for linear or residual-MLP gate."""
    return _softmax_np(_predict_fold_gate_logits(x_mat, gate_model))


def _collect_fold_note_kind_prob_stats(
    ref_charts: Sequence[datasets.SelectionChart],
    per_chart_model_logits: Sequence[Sequence[np.ndarray]],
    chart_uncal_probs: Sequence[Sequence[np.ndarray]],
    tr_idx: Sequence[int],
    temps: Sequence[float] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gather ``(y_prob[N,M], y_kind[N], kind_mass[N,M,5])`` across training charts."""
    y_prob_parts: list[np.ndarray] = []
    y_kind_parts: list[np.ndarray] = []
    kind_mass_parts: list[np.ndarray] = []
    for ci in tr_idx:
        ch = ref_charts[ci]
        n = ch.n_steps
        probs_list = (
            [
                _logits_to_probs(logits / t_val)
                for logits, t_val in zip(per_chart_model_logits[ci], temps, strict=True)
            ]
            if temps is not None
            else chart_uncal_probs[ci]
        )
        m_cnt = len(probs_list)
        y_cls = ch.arrow_codes
        y_kind = constants.ARROW_TO_NOTE_KIND[y_cls]
        y_prob_c = np.empty((n, m_cnt), dtype=np.float32)
        kind_mass_c = np.empty((n, m_cnt, constants.N_NOTE_KINDS), dtype=np.float32)
        step_idx = np.arange(n)
        for m_i, p_m in enumerate(probs_list):
            y_prob_c[:, m_i] = p_m[step_idx, y_cls]
            for k_i, cls_tup in enumerate(constants.NOTE_KIND_CLASS_INDICES):
                kind_mass_c[:, m_i, k_i] = p_m[:, cls_tup].sum(axis=-1)
        y_prob_parts.append(y_prob_c)
        y_kind_parts.append(y_kind.astype(np.int64))
        kind_mass_parts.append(kind_mass_c)
    return (
        np.concatenate(y_prob_parts, axis=0),
        np.concatenate(y_kind_parts, axis=0),
        np.concatenate(kind_mass_parts, axis=0),
    )


def _fit_fold_prob_note_kind_meta_router(
    x_tr_np: np.ndarray,
    y_tr_np: np.ndarray,
    y_kind_np: np.ndarray,
    kind_mass_np: np.ndarray,
    prior_bias: torch.Tensor,
    l2_reg: float,
    *,
    use_sum_l2: bool = False,
    bias_l2_reg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit 5-way soft Note-Kind-Factored prob-mixture softmax gate via L-BFGS."""
    _ = y_kind_np
    x_tr = torch.from_numpy(x_tr_np)
    y_tr = torch.from_numpy(y_tr_np).clamp(min=1e-12)
    q_nk = torch.from_numpy(kind_mass_np.mean(axis=1)).clamp(min=0.0)
    q_nk = q_nk / q_nk.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    n_models = int(y_tr.shape[1])
    w = torch.zeros((x_tr.shape[1], n_models), dtype=torch.float32, requires_grad=True)
    prior_anchor = prior_bias.detach()
    b = prior_anchor.clone().requires_grad_(True)
    theta_nk = torch.zeros(
        (constants.N_NOTE_KINDS, n_models), dtype=torch.float32, requires_grad=True
    )
    opt = torch.optim.LBFGS(
        [w, b, theta_nk], lr=1.0, max_iter=80, line_search_fn="strong_wolfe"
    )
    l2_val = float(l2_reg)

    def _closure() -> torch.Tensor:
        opt.zero_grad()
        gate_km = torch.softmax(
            (x_tr @ w + b).unsqueeze(1) + theta_nk.unsqueeze(0), dim=-1
        )
        gate_t = torch.sum(q_nk.unsqueeze(-1) * gate_km, dim=1)
        mix = torch.sum(gate_t * y_tr, dim=-1).clamp(min=1e-12)
        nll = -torch.log(mix).mean()
        reg_w = torch.sum(w * w) if use_sum_l2 else torch.mean(w * w)
        reg_nk = 0.05 * torch.mean(theta_nk * theta_nk)
        loss = (
            nll
            + l2_val * (reg_w + reg_nk)
            + _bias_anchor_penalty(b, prior_anchor, bias_l2_reg)
        )
        loss.backward()
        return loss

    opt.step(_closure)
    return w.detach().numpy(), b.detach().numpy(), theta_nk.detach().numpy()


def _fit_fold_logp_note_kind_meta_router(
    x_tr_np: np.ndarray,
    logp_tr_np: np.ndarray,
    targets_np: np.ndarray,
    prior_bias: torch.Tensor,
    l2_reg: float,
    *,
    bias_l2_reg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit 5-way Note-Kind-Factored log-prob softmax gate + kind bias via L-BFGS."""
    x_tr = torch.from_numpy(x_tr_np)
    lt = torch.from_numpy(logp_tr_np)
    yt = torch.from_numpy(targets_np).to(torch.long)
    n_rows, n_models = int(lt.shape[0]), int(lt.shape[1])
    w = torch.zeros((x_tr.shape[1], n_models), dtype=torch.float32, requires_grad=True)
    prior_anchor = prior_bias.detach()
    b = prior_anchor.clone().requires_grad_(True)
    theta_nk = torch.zeros(
        (constants.N_NOTE_KINDS, n_models), dtype=torch.float32, requires_grad=True
    )
    nk_bias = torch.zeros(
        (constants.N_NOTE_KINDS,), dtype=torch.float32, requires_grad=True
    )
    kind_cols = [
        torch.tensor(cls_tup, dtype=torch.long)
        for cls_tup in constants.NOTE_KIND_CLASS_INDICES
    ]
    opt = torch.optim.LBFGS(
        [w, b, theta_nk, nk_bias], lr=1.0, max_iter=80, line_search_fn="strong_wolfe"
    )
    l2_val = float(l2_reg)

    def _closure() -> torch.Tensor:
        opt.zero_grad()
        gate_km = torch.softmax(
            (x_tr @ w + b).unsqueeze(1) + theta_nk.unsqueeze(0), dim=-1
        )
        parts: list[tuple[torch.Tensor, torch.Tensor]] = []
        for k_i, cls_idx in enumerate(kind_cols):
            part = torch.bmm(
                gate_km[:, k_i, :].unsqueeze(1), lt[:, :, cls_idx]
            ).squeeze(1)
            parts.append((cls_idx, part + nk_bias[k_i]))
        mixed_logits = lt.new_empty((n_rows, constants.N_ARROW_CLASSES))
        for cls_idx, part in parts:
            mixed_logits[:, cls_idx] = part
        nll = torch.nn.functional.cross_entropy(mixed_logits, yt)
        reg = (
            torch.sum(w * w)
            + 0.1 * torch.mean(theta_nk * theta_nk)
            + 0.05 * torch.mean(nk_bias * nk_bias)
        )
        loss = nll + l2_val * reg + _bias_anchor_penalty(b, prior_anchor, bias_l2_reg)
        loss.backward()
        return loss

    opt.step(_closure)
    return (
        w.detach().numpy(),
        b.detach().numpy(),
        theta_nk.detach().numpy(),
        nk_bias.detach().numpy(),
    )


def _apply_fold_gate_to_chart(
    x_va: np.ndarray,
    gate_model: _FoldGateModel,
    model_logits: Sequence[np.ndarray],
    uncal_probs: Sequence[np.ndarray],
    *,
    blend_mode: str,
    temps: Sequence[float] | None,
) -> np.ndarray:
    """Evaluate ``_FoldGateModel`` (scalar or 5-way note-kind) on one chart."""
    n_models = len(model_logits)
    eff_temps = temps if temps is not None else [1.0] * n_models
    if gate_model.theta_nk is None:
        gate_va = _predict_fold_gate_weights(x_va, gate_model)
        if blend_mode == "logits":
            stacked_l = np.stack(
                [
                    _logits_to_log_probs(model_logits[m_i] / eff_temps[m_i])
                    for m_i in range(n_models)
                ],
                axis=1,
            )
            return np.sum(gate_va[:, :, np.newaxis] * stacked_l, axis=1).astype(
                np.float32
            )
        va_probs = (
            [
                _logits_to_probs(model_logits[m_i] / eff_temps[m_i])
                for m_i in range(n_models)
            ]
            if temps is not None
            else uncal_probs
        )
        stacked_p = np.stack(va_probs, axis=1)
        blended_p = np.sum(gate_va[:, :, np.newaxis] * stacked_p, axis=1)
        return np.log(np.clip(blended_p, 1e-12, None)).astype(np.float32)

    base_logits = _predict_fold_gate_logits(x_va, gate_model)
    gate_km = _softmax_np(
        base_logits[:, np.newaxis, :] + gate_model.theta_nk[np.newaxis, :, :]
    )
    if blend_mode == "logits":
        stacked_l = np.stack(
            [
                _logits_to_log_probs(model_logits[m_i] / eff_temps[m_i])
                for m_i in range(n_models)
            ],
            axis=1,
        )
        out = np.empty((x_va.shape[0], constants.N_ARROW_CLASSES), dtype=np.float32)
        for k_i, cls_tup in enumerate(constants.NOTE_KIND_CLASS_INDICES):
            cls_idx = np.asarray(cls_tup, dtype=np.int64)
            mix_k = np.sum(
                gate_km[:, k_i, :, np.newaxis] * stacked_l[:, :, cls_idx], axis=1
            )
            if gate_model.nk_bias is not None:
                mix_k = mix_k + float(gate_model.nk_bias[k_i])
            out[:, cls_idx] = mix_k
        return out

    va_probs = (
        [
            _logits_to_probs(model_logits[m_i] / eff_temps[m_i])
            for m_i in range(n_models)
        ]
        if temps is not None
        else uncal_probs
    )
    stacked_p = np.stack(va_probs, axis=1)
    mean_p = np.mean(stacked_p, axis=1)
    q_nk = np.empty((x_va.shape[0], constants.N_NOTE_KINDS), dtype=np.float32)
    for k_i, cls_tup in enumerate(constants.NOTE_KIND_CLASS_INDICES):
        q_nk[:, k_i] = mean_p[:, cls_tup].sum(axis=-1)
    q_nk /= np.maximum(q_nk.sum(axis=-1, keepdims=True), 1e-12)
    gate_va = np.sum(q_nk[:, :, np.newaxis] * gate_km, axis=1)
    blended_p = np.sum(gate_va[:, :, np.newaxis] * stacked_p, axis=1)
    return np.log(np.clip(blended_p, 1e-12, None)).astype(np.float32)


def _apply_chart_valid_action_mask(
    chart: datasets.SelectionChart, probs: np.ndarray
) -> np.ndarray:
    """Zero illegal hold-state transitions via ``hold_state.valid_action_mask``."""
    n = chart.n_steps
    if n == 0:
        return probs
    legal = np.empty((n, constants.N_ARROW_CLASSES), dtype=bool)
    for t in range(n):
        legal[t] = hold_state.valid_action_mask(
            chart.hold_states[t], is_last_step=(t == n - 1)
        )
    masked = np.where(legal, probs, 0.0).astype(np.float32)
    row_sums = masked.sum(axis=-1, keepdims=True)
    safe_probs = np.where(
        row_sums > 1e-12,
        masked / np.maximum(row_sums, 1e-12),
        probs,
    )
    return safe_probs.astype(np.float32)


def _compute_chart_causal_knn_probs(
    chart: datasets.SelectionChart,
    feature_chart: datasets.SelectionChart,
    base_probs: np.ndarray,
    *,
    dataset_config: config.SelectionDatasetConfig | None = None,
    knn_k: int = 16,
    knn_temp: float = 0.05,
) -> np.ndarray:
    """Compute strictly causal within-song kNN arrow distribution over ``j < t``."""
    n = chart.n_steps
    if n <= 1:
        return base_probs.copy()
    eff_ds = (
        dataset_config
        if dataset_config is not None
        else config.SelectionDatasetConfig(training_index_path="")
    )
    eff_radius = int(eff_ds.audio_radius)
    acc = feature_chart.get_mert_accent_features(radius=eff_radius).astype(np.float32)
    s2n = feature_chart.get_sustain_to_next_features(radius=eff_radius).astype(
        np.float32
    )
    phase = 2.0 * np.pi * feature_chart.beat_phase.astype(np.float32)
    rhy = np.stack(
        [
            np.log1p(np.maximum(0.0, feature_chart.delta_beat_prev)),
            np.log1p(np.maximum(0.0, feature_chart.delta_beat_next)),
            np.sin(phase),
            np.cos(phase),
        ],
        axis=-1,
    ).astype(np.float32)
    hs = chart.hold_states.astype(np.float32)
    fs = (
        chart.foot_stance
        if chart.foot_stance is not None
        else hold_state.compute_causal_foot_stance(
            chart.arrow_codes, chart.beats, chart.times_sec
        )
    ).astype(np.float32)
    keys = np.concatenate([0.5 * acc, 0.5 * s2n, rhy, hs, fs], axis=-1)
    keys_n = keys / (np.linalg.norm(keys, axis=-1, keepdims=True) + 1e-6)
    sim = keys_n @ keys_n.T  # (N, N)

    k_max = max(1, int(knn_k))
    temp_val = max(1e-4, float(knn_temp))
    p_knn = np.empty_like(base_probs)
    p_knn[0] = base_probs[0]
    for t in range(1, n):
        row_s = sim[t, :t]
        if t > k_max:
            top_j = np.argpartition(-row_s, k_max - 1)[:k_max]
        else:
            top_j = np.arange(t)
        scaled = row_s[top_j] / temp_val
        w_top = np.exp(scaled - float(np.max(scaled)))
        w_top /= float(np.sum(w_top))
        dist = np.zeros((constants.N_ARROW_CLASSES,), dtype=np.float32)
        np.add.at(dist, chart.arrow_codes[top_j], w_top)
        p_knn[t] = dist
    return p_knn


def _postproc_chart_logits_sequence(
    ref_charts: Sequence[datasets.SelectionChart],
    logits_seq: Sequence[np.ndarray],
    *,
    apply_valid_action_mask: bool = False,
    knn_cache_lam: float = 0.0,
    knn_k: int = 16,
    knn_temp: float = 0.05,
    feature_charts: Sequence[datasets.SelectionChart] | None = None,
    dataset_config: config.SelectionDatasetConfig | None = None,
) -> list[np.ndarray]:
    """Apply optional causal kNN-LM blending and/or valid-action hold masking."""
    lam = float(knn_cache_lam)
    if not apply_valid_action_mask and lam <= 0.0:
        return list(logits_seq)
    f_charts = ref_charts if feature_charts is None else feature_charts
    out: list[np.ndarray] = []
    for ch, f_ch, logits in zip(ref_charts, f_charts, logits_seq, strict=True):
        if ch.n_steps == 0:
            out.append(logits)
            continue
        p = _logits_to_probs(logits)
        if lam > 0.0:
            p_knn = _compute_chart_causal_knn_probs(
                ch,
                f_ch,
                p,
                dataset_config=dataset_config,
                knn_k=knn_k,
                knn_temp=knn_temp,
            )
            if ch.n_steps > 1:
                p_mix = p.copy()
                p_mix[1:] = (1.0 - lam) * p[1:] + lam * p_knn[1:]
                p = p_mix
        if apply_valid_action_mask:
            p = _apply_chart_valid_action_mask(ch, p)
        out.append(np.log(np.clip(p, 1e-12, 1.0)).astype(np.float32))
    return out


def _apply_oof_temperature_scaling(
    ref_charts: Sequence[datasets.SelectionChart],
    chart_logits: Sequence[np.ndarray],
    *,
    n_folds: int = 5,
) -> tuple[list[np.ndarray], list[float]]:
    """Scale chart logits by song-grouped OOF temperatures fitted on train folds."""
    unique_songs = sorted({c.song_key for c in ref_charts if c.n_steps > 0})
    if len(unique_songs) < 2:
        raise ValueError(
            f"oof_temperature requires >= 2 unique songs, got {len(unique_songs)}"
        )
    eff_folds = max(2, min(int(n_folds), len(unique_songs)))
    song_to_fold = {sk: idx % eff_folds for idx, sk in enumerate(unique_songs)}
    scaled: list[np.ndarray] = [
        np.zeros((ch.n_steps, constants.N_ARROW_CLASSES), dtype=np.float32)
        for ch in ref_charts
    ]
    fold_temps: list[float] = []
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
        tr_logits = np.concatenate([chart_logits[i] for i in tr_idx], axis=0)
        tr_targets = np.concatenate([ref_charts[i].arrow_codes for i in tr_idx], axis=0)
        t_val = _fit_temperature_scalar(tr_logits, tr_targets)
        fold_temps.append(round(t_val, 4))
        for ci in va_idx:
            scaled[ci] = (chart_logits[ci] / t_val).astype(np.float32)
    return scaled, fold_temps


def _mean_ce_chunked(
    logits_mat: np.ndarray, targets_arr: np.ndarray, chunk_size: int = 8192
) -> float:
    """Compute exact mean cross-entropy without large ``(N, 256)`` temporaries."""
    n_rows = int(logits_mat.shape[0])
    if n_rows == 0:
        return 0.0
    tot_loss = 0.0
    for start in range(0, n_rows, int(chunk_size)):
        end = min(n_rows, start + int(chunk_size))
        sc = logits_mat[start:end]
        m = np.max(sc, axis=-1, keepdims=True)
        lse = m[:, 0] + np.log(np.sum(np.exp(sc - m), axis=-1))
        idx = np.arange(end - start, dtype=np.int64)
        tot_loss += float(np.sum(lse - sc[idx, targets_arr[start:end]]))
    return tot_loss / float(n_rows)


def _apply_oof_causal_song_cal(
    ref_charts: Sequence[datasets.SelectionChart],
    logits_seq: Sequence[np.ndarray],
    *,
    n_folds: int = 5,
    lam_b_grid: Sequence[float] = (80.0, 120.0, 180.0, 250.0),
    lam_nk_grid: Sequence[float] = (15.0, 40.0, 80.0, 1e9),
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Apply strictly causal (0..t-1) per-song 2nd-order Newton calibration OOF.

    Uses only ground-truth arrow codes strictly before step ``t`` (``0..t-1``) to
    compute inverse-temperature ``beta_t`` and 5-class note-kind logit biases
    ``delta_{t,k}``, selecting damping lambdas strictly inside song-grouped CV
    folds. Strictly for teacher-forced / OOF evaluation (never free-run).
    """
    unique_songs = sorted({c.song_key for c in ref_charts if c.n_steps > 0})
    if len(unique_songs) < 2:
        raise ValueError(
            f"oof_causal_song_cal requires >= 2 unique songs, got {len(unique_songs)}"
        )
    eff_folds = max(2, min(int(n_folds), len(unique_songs)))
    song_to_fold = {sk: idx % eff_folds for idx, sk in enumerate(unique_songs)}
    kind_of_cls = np.asarray(constants.ARROW_TO_NOTE_KIND, dtype=np.int64)
    nk_eye = np.eye(constants.N_NOTE_KINDS, dtype=np.float32)
    nk_oh_cls = nk_eye[kind_of_cls]

    lp_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    fold_parts: list[np.ndarray] = []
    cum_gb_parts: list[np.ndarray] = []
    cum_hb_parts: list[np.ndarray] = []
    cum_gnk_parts: list[np.ndarray] = []
    cum_hnk_parts: list[np.ndarray] = []

    for ch, arr in zip(ref_charts, logits_seq, strict=True):
        n = ch.n_steps
        if n == 0:
            continue
        p = _logits_to_probs(arr)
        lp = np.log(np.clip(p, 1e-12, 1.0)).astype(np.float32)
        y = ch.arrow_codes.astype(np.int64)
        nll = -lp[np.arange(n, dtype=np.int64), y]
        ent = -np.sum(p * lp, axis=-1)
        grad_b = nll - ent
        hess_b = np.sum(p * ((-lp - ent[:, None]) ** 2), axis=-1)
        p_nk = p @ nk_oh_cls
        grad_nk = p_nk - nk_oh_cls[y]
        hess_nk = p_nk * (1.0 - p_nk)

        c_gb = np.zeros((n,), dtype=np.float32)
        c_hb = np.zeros((n,), dtype=np.float32)
        c_gnk = np.zeros((n, constants.N_NOTE_KINDS), dtype=np.float32)
        c_hnk = np.zeros((n, constants.N_NOTE_KINDS), dtype=np.float32)
        if n > 1:
            c_gb[1:] = np.cumsum(grad_b[:-1], dtype=np.float32)
            c_hb[1:] = np.cumsum(hess_b[:-1], dtype=np.float32)
            c_gnk[1:] = np.cumsum(grad_nk[:-1], axis=0, dtype=np.float32)
            c_hnk[1:] = np.cumsum(hess_nk[:-1], axis=0, dtype=np.float32)

        lp_parts.append(lp)
        y_parts.append(y)
        fold_parts.append(np.full(n, song_to_fold[ch.song_key], dtype=np.int64))
        cum_gb_parts.append(c_gb)
        cum_hb_parts.append(c_hb)
        cum_gnk_parts.append(c_gnk)
        cum_hnk_parts.append(c_hnk)

    lp_all = np.concatenate(lp_parts, axis=0)
    y_all = np.concatenate(y_parts, axis=0)
    fold_all = np.concatenate(fold_parts, axis=0)
    gb_all = np.concatenate(cum_gb_parts, axis=0)
    hb_all = np.concatenate(cum_hb_parts, axis=0)
    gnk_all = np.concatenate(cum_gnk_parts, axis=0)
    hnk_all = np.concatenate(cum_hnk_parts, axis=0)

    out_all = np.empty_like(lp_all)
    chosen_b: list[float] = []
    chosen_nk: list[float] = []

    for fold_idx in range(eff_folds):
        tr = fold_all != fold_idx
        va = fold_all == fold_idx
        lp_tr = lp_all[tr]
        y_tr = y_all[tr]
        gb_tr, hb_tr = gb_all[tr], hb_all[tr]
        best_lb = float(lam_b_grid[0])
        best_loss = float("inf")
        for lb in lam_b_grid:
            b_tr = np.clip(1.0 - gb_tr / (float(lb) + hb_tr), 0.70, 1.35)[:, None]
            loss_b = _mean_ce_chunked(lp_tr * b_tr, y_tr)
            if loss_b < best_loss:
                best_loss = loss_b
                best_lb = float(lb)
        chosen_b.append(best_lb)

        b_tr_best = np.clip(1.0 - gb_tr / (best_lb + hb_tr), 0.70, 1.35)[:, None]
        base_tr = lp_tr * b_tr_best
        gnk_tr, hnk_tr = gnk_all[tr], hnk_all[tr]
        best_lnk = float(lam_nk_grid[-1])
        best_nk_loss = float("inf")
        for lnk in lam_nk_grid:
            dnk = np.clip(-gnk_tr / (float(lnk) + hnk_tr), -0.8, 0.8)
            loss_nk = _mean_ce_chunked(base_tr + dnk[:, kind_of_cls], y_tr)
            if loss_nk < best_nk_loss:
                best_nk_loss = loss_nk
                best_lnk = float(lnk)
        chosen_nk.append(best_lnk)

        b_va = np.clip(1.0 - gb_all[va] / (best_lb + hb_all[va]), 0.70, 1.35)[:, None]
        dnk_va = np.clip(-gnk_all[va] / (best_lnk + hnk_all[va]), -0.8, 0.8)
        out_all[va] = (lp_all[va] * b_va + dnk_va[:, kind_of_cls]).astype(np.float32)

    out_charts: list[np.ndarray] = []
    off = 0
    for ch in ref_charts:
        n = ch.n_steps
        if n == 0:
            out_charts.append(
                np.zeros((0, constants.N_ARROW_CLASSES), dtype=np.float32)
            )
            continue
        out_charts.append(out_all[off : off + n])
        off += n
    return out_charts, {"chosen_lam_b": chosen_b, "chosen_lam_nk": chosen_nk}


VALID_CAND_STACKER_MODES: tuple[str, ...] = (
    "none",
    "lin",
    "mlp",
    "blend",
    "hgb",
    "blend_hgb",
)
VALID_CAND_HGB_MODES: tuple[str, ...] = (
    "newton_raw",
    "sqrth_cal",
    "grad_cal",
    "dual_cal",
)


class _CandTopKStacker(nn.Module):
    """Zero-init candidate-space residual scorer ``alpha * base_lp + delta(xf)``."""

    def __init__(
        self, feat_dim: int, *, use_mlp: bool = False, mlp_hidden: int = 32
    ) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, dtype=torch.float32))
        self.lin = nn.Linear(int(feat_dim), 1, bias=False)
        nn.init.zeros_(self.lin.weight)
        self.mlp: nn.Sequential | None = None
        if use_mlp:
            eff_hidden = max(1, int(mlp_hidden))
            out_lin = nn.Linear(eff_hidden, 1)
            mlp = nn.Sequential(
                nn.Linear(int(feat_dim), eff_hidden),
                nn.GELU(),
                nn.Dropout(0.25),
                out_lin,
            )
            nn.init.zeros_(out_lin.weight)
            nn.init.zeros_(out_lin.bias)
            self.mlp = mlp

    def residual_delta(self, xf: torch.Tensor) -> torch.Tensor:
        """Compute residual score delta ``(B, K)`` excluding ``alpha * base_lp``."""
        delta = self.lin(xf).squeeze(-1)
        if self.mlp is not None:
            delta = delta + 0.5 * self.mlp(xf).squeeze(-1)
        return delta

    def forward(self, base_lp: torch.Tensor, xf: torch.Tensor) -> torch.Tensor:
        """Score Top-K candidates ``alpha * base_lp + residual_delta(xf)``."""
        return self.alpha * base_lp + self.residual_delta(xf)


def _compute_cand_v3_family_slice(
    top_m_logp: np.ndarray,
    top_m_kind_lp: np.ndarray,
    top_lp_base: np.ndarray,
    cand_nk: np.ndarray,
    fam_groups: Sequence[Sequence[int]],
    model_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Compute the 18-column CandV3 per-family log-probability feature slice."""
    if model_weights is None:
        fam_lp = np.stack(
            [top_m_logp[:, :, idxs].mean(axis=-1) for idxs in fam_groups], axis=-1
        )
        fam_kind_lp = np.stack(
            [top_m_kind_lp[:, :, idxs].mean(axis=-1) for idxs in fam_groups],
            axis=-1,
        )
    else:
        fam_lp_parts: list[np.ndarray] = []
        fam_kind_parts: list[np.ndarray] = []
        for idxs in fam_groups:
            w_g = np.asarray(model_weights[idxs], dtype=np.float64)
            s_g = float(w_g.sum())
            u_g = (
                (w_g / s_g).astype(np.float32)
                if s_g > 1e-9
                else np.full((len(idxs),), 1.0 / float(len(idxs)), dtype=np.float32)
            )
            fam_lp_parts.append(top_m_logp[:, :, idxs] @ u_g)
            fam_kind_parts.append(top_m_kind_lp[:, :, idxs] @ u_g)
        fam_lp = np.stack(fam_lp_parts, axis=-1)
        fam_kind_lp = np.stack(fam_kind_parts, axis=-1)

    fam_mean_diff = fam_lp.mean(axis=-1) - top_lp_base
    fam_max_diff = fam_lp.max(axis=-1) - top_lp_base
    fam_std_lp = fam_lp.std(axis=-1)
    cols: list[np.ndarray] = []
    for ki in range(4):
        nk_mask = (cand_nk == ki).astype(np.float32)
        cols.append((nk_mask * fam_mean_diff)[:, :, None])
        cols.append((nk_mask * fam_max_diff)[:, :, None])
        cols.append((nk_mask * fam_std_lp)[:, :, None])
    cols.extend(
        [
            fam_mean_diff[:, :, None],
            fam_max_diff[:, :, None],
            fam_std_lp[:, :, None],
            fam_kind_lp.mean(axis=-1)[:, :, None],
            fam_kind_lp.max(axis=-1)[:, :, None],
            fam_kind_lp.std(axis=-1)[:, :, None],
        ]
    )
    return np.concatenate(cols, axis=-1).astype(np.float32)


def _build_top16_cand_features(
    ref_charts: Sequence[datasets.SelectionChart],
    base_logits_list: Sequence[np.ndarray],
    per_chart_model_logits: Sequence[Sequence[np.ndarray]],
    *,
    feature_charts: Sequence[datasets.SelectionChart] | None = None,
    dataset_config: config.SelectionDatasetConfig | None = None,
    top_k: int = 16,
    knn_k: int = 16,
    knn_temp: float = 0.05,
    cand_v3: bool = False,
    cand_regime_feats: bool = False,
    model_families: Sequence[str] | None = None,
    collect_family_ctx_out: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly causal ``(N_total, K, F)`` Top-K v2/v3 candidate features."""
    k_val = max(2, min(int(top_k), constants.N_ARROW_CLASSES))
    kind_of_cls = np.asarray(constants.ARROW_TO_NOTE_KIND, dtype=np.int64)
    k4_tbl = constants.MIRROR_TABLES
    k4_orbit_id = np.min(k4_tbl, axis=0)
    f_charts = ref_charts if feature_charts is None else feature_charts
    eff_ds = (
        dataset_config
        if dataset_config is not None
        else config.SelectionDatasetConfig(
            training_index_path="",
            use_motif_v3_prev_cont=True,
        )
    )
    eff_radius = int(eff_ds.audio_radius)
    eff_fb_lag = (
        float(eff_ds.motif_fallback_min_lag_beats)
        if eff_ds.motif_fallback_min_lag_beats > 0.0
        else None
    )

    feat_parts: list[np.ndarray] = []
    idx_parts: list[np.ndarray] = []
    base_lp_parts: list[np.ndarray] = []
    gt_k_parts: list[np.ndarray] = []
    has_gt_parts: list[np.ndarray] = []
    want_fam_ctx = collect_family_ctx_out is not None and cand_v3
    ctx_logp_parts: list[np.ndarray] = []
    ctx_kind_lp_parts: list[np.ndarray] = []
    ctx_base_lp_parts: list[np.ndarray] = []
    ctx_nk_parts: list[np.ndarray] = []
    ctx_gt_prob_parts: list[np.ndarray] = []
    ctx_fam_groups: list[list[int]] | None = None
    fam_col_start = -1
    fam_col_end = -1

    for ch, f_ch, base_l, m_logits in zip(
        ref_charts, f_charts, base_logits_list, per_chart_model_logits, strict=True
    ):
        n = ch.n_steps
        if n == 0:
            continue
        base_probs_all = _logits_to_probs(base_l)
        base_lp_all = np.log(np.clip(base_probs_all, 1e-9, 1.0)).astype(np.float32)
        top_idx = np.argpartition(-base_lp_all, k_val, axis=-1)[:, :k_val]
        row_idx = np.arange(n)[:, None]
        top_lp_raw = base_lp_all[row_idx, top_idx]
        ord_k = np.argsort(-top_lp_raw, axis=-1)
        top_idx = top_idx[row_idx, ord_k].astype(np.int64)
        top_lp_base = top_lp_raw[row_idx, ord_k].astype(np.float32)

        in_topk = top_idx == ch.arrow_codes[:, None]
        has_gt = in_topk.any(axis=-1)
        gt_k = np.argmax(in_topk, axis=-1).astype(np.int64)

        cand_nk = kind_of_cls[top_idx]
        m_cnt = len(m_logits)
        top_m_logp = np.empty((n, k_val, m_cnt), dtype=np.float32)
        top_m_prob = np.empty((n, k_val, m_cnt), dtype=np.float32)
        top_m_kind_lp = (
            np.empty((n, k_val, m_cnt), dtype=np.float32) if cand_v3 else None
        )
        m_argmax_cls = np.empty((n, m_cnt), dtype=np.int64) if cand_v3 else None
        gt_probs_c = np.empty((n, m_cnt), dtype=np.float32) if want_fam_ctx else None
        step_arange = np.arange(n) if want_fam_ctx else None
        for m_i, arr_m in enumerate(m_logits):
            pm = _logits_to_probs(arr_m)
            lpm = np.log(np.clip(pm, 1e-9, 1.0))
            top_m_prob[:, :, m_i] = pm[row_idx, top_idx]
            top_m_logp[:, :, m_i] = lpm[row_idx, top_idx]
            if gt_probs_c is not None and step_arange is not None:
                gt_probs_c[:, m_i] = pm[step_arange, ch.arrow_codes]
            if top_m_kind_lp is not None and m_argmax_cls is not None:
                m_argmax_cls[:, m_i] = np.argmax(pm, axis=-1)
                kind_mass_m = np.empty((n, constants.N_NOTE_KINDS), dtype=np.float32)
                for k_i, cls_tup in enumerate(constants.NOTE_KIND_CLASS_INDICES):
                    kind_mass_m[:, k_i] = pm[:, cls_tup].sum(axis=-1)
                kind_lp_m = np.log(np.clip(kind_mass_m, 1e-9, 1.0))
                top_m_kind_lp[:, :, m_i] = kind_lp_m[row_idx, cand_nk]

        m_argmax_k = np.argmax(top_m_logp, axis=1)  # (N, M)
        frac_top1 = np.mean(
            m_argmax_k[:, None, :] == np.arange(k_val)[None, :, None],
            axis=-1,
            keepdims=True,
        ).astype(np.float32)
        t1_cls = top_idx[:, 0:1]
        prev_tok = np.zeros((n,), dtype=np.int64)
        is_first = np.zeros((n,), dtype=np.float32)
        is_first[0] = 1.0
        if n > 1:
            prev_tok[1:] = ch.arrow_codes[:-1]
        not_first = is_first[:, None] < 0.5
        prev_lr = ((prev_tok == 64) | (prev_tok == 1))[:, None] & not_first
        prev_du = ((prev_tok == 16) | (prev_tok == 4))[:, None] & not_first
        cand_l = top_idx == 64
        cand_d = top_idx == 16
        cand_u = top_idx == 4
        cand_r = top_idx == 1
        cand_lr = cand_l | cand_r
        cand_du = cand_d | cand_u
        dt_prev = np.log1p(np.maximum(0.0, ch.delta_beat_prev)).astype(np.float32)
        dt_next = np.log1p(np.maximum(0.0, ch.delta_beat_next)).astype(np.float32)

        fs = (
            ch.foot_stance
            if ch.foot_stance is not None
            else hold_state.compute_causal_foot_stance(
                ch.arrow_codes, ch.beats, ch.times_sec
            )
        ).astype(np.float32)
        acc = f_ch.get_mert_accent_features(radius=eff_radius).astype(np.float32)
        s2n = f_ch.get_sustain_to_next_features(radius=eff_radius).astype(np.float32)

        m_idx = f_ch.get_motif_index(
            min_lag_beats=eff_ds.motif_min_lag_beats,
            min_sim=eff_ds.motif_min_sim,
            top_k=eff_ds.active_motif_top_k,
            fallback_min_lag_beats=eff_fb_lag,
        )
        no_motif_match = (m_idx.match_idx < 0) | (
            m_idx.match_sim < float(eff_ds.motif_min_sim)
        )

        cf, ct, cv = f_ch.get_motif_v3_candidates(eff_ds, mirror_mode=0)
        cand_in_mv3 = np.zeros((n, k_val), dtype=np.float32)
        cand_mv3_sim = np.zeros((n, k_val), dtype=np.float32)
        cand_in_mv3_k0 = np.zeros((n, k_val), dtype=np.float32)
        cand_in_mv3_cont = np.zeros((n, k_val), dtype=np.float32)
        if ct.shape[1] > 0:
            match_4d = (top_idx[:, :, None, None] == ct[:, None, :, :]) & cv[
                :, None, :, None
            ]
            cand_in_mv3 = match_4d.any(axis=(2, 3)).astype(np.float32)
            sims_km = np.where(cv, cf[:, :, 1], 0.0)
            cand_mv3_sim = (
                np.where(match_4d.any(axis=3), sims_km[:, None, :], 0.0)
                .max(axis=2)
                .astype(np.float32)
            )
            cand_in_mv3_k0 = match_4d[:, :, 0, :].any(axis=-1).astype(np.float32)
            if ct.shape[1] > 2:
                cand_in_mv3_cont = (
                    match_4d[:, :, -2:, :].any(axis=(2, 3)).astype(np.float32)
                )

        p_knn_c = _compute_chart_causal_knn_probs(
            ch,
            f_ch,
            base_probs_all,
            dataset_config=eff_ds,
            knn_k=knn_k,
            knn_temp=knn_temp,
        )
        p_knn_c = _apply_chart_valid_action_mask(ch, p_knn_c)
        knn_cand_p = p_knn_c[row_idx, top_idx]

        digits_cand = constants.ARROW_TO_DIGITS[top_idx]  # (N, K, 4)
        cand_active = (digits_cand == 1) | (digits_cand == 2)  # (N, K, 4)
        same_l_panel = (
            (cand_active & (fs[:, None, 3:7] > 0.5)).any(axis=-1).astype(np.float32)
        )
        same_r_panel = (
            (cand_active & (fs[:, None, 7:11] > 0.5)).any(axis=-1).astype(np.float32)
        )
        last_l = fs[:, 0:1]
        last_r = fs[:, 1:2]

        cols = [
            top_lp_base[:, :, None],
            top_m_logp - top_lp_base[:, :, None],
            top_m_prob,
            top_m_logp.std(axis=-1, keepdims=True),
            top_m_logp.max(axis=-1, keepdims=True) - top_lp_base[:, :, None],
            frac_top1,
            *[(cand_nk == ki).astype(np.float32)[:, :, None] for ki in range(4)],
            *[
                (k4_tbl[m, t1_cls] == top_idx).astype(np.float32)[:, :, None]
                for m in (1, 2, 3)
            ],
            (prev_lr & cand_du).astype(np.float32)[:, :, None],
            (prev_du & cand_lr).astype(np.float32)[:, :, None],
            ((top_idx == prev_tok[:, None]) & not_first).astype(np.float32)[:, :, None],
            ((cand_nk == 1) * dt_prev[:, None]).astype(np.float32)[:, :, None],
            ((cand_nk == 2) * dt_next[:, None]).astype(np.float32)[:, :, None],
            # v2 candidate features (+22 columns): MotifV3+, foot_stance, s2n/accent, kNN.
            cand_in_mv3[:, :, None],
            cand_mv3_sim[:, :, None],
            cand_in_mv3_k0[:, :, None],
            cand_in_mv3_cont[:, :, None],
            (last_l * cand_l.astype(np.float32))[:, :, None],
            (last_r * cand_r.astype(np.float32))[:, :, None],
            (last_l * cand_r.astype(np.float32))[:, :, None],
            (last_r * cand_l.astype(np.float32))[:, :, None],
            same_l_panel[:, :, None],
            same_r_panel[:, :, None],
            (last_l * same_l_panel)[:, :, None],
            (last_r * same_r_panel)[:, :, None],
            (cand_du.astype(np.float32) * fs[:, 12:13])[:, :, None],
            ((cand_nk == 1).astype(np.float32) * fs[:, 13:14])[:, :, None],
            ((cand_nk == 2).astype(np.float32) * fs[:, 14:15])[:, :, None],
            ((cand_nk == 2).astype(np.float32) * s2n[:, 0:1])[:, :, None],
            ((cand_nk == 2).astype(np.float32) * s2n[:, 1:2])[:, :, None],
            ((cand_nk == 2).astype(np.float32) * s2n[:, 5:6])[:, :, None],
            ((cand_nk == 2).astype(np.float32) * acc[:, 2:3])[:, :, None],
            ((cand_nk == 1).astype(np.float32) * s2n[:, 0:1])[:, :, None],
            np.log1p(knn_cand_p * 10.0)[:, :, None],
            (no_motif_match[:, None] * knn_cand_p)[:, :, None],
        ]
        if cand_v3:
            assert top_m_kind_lp is not None
            if model_families is not None and len(model_families) == m_cnt:
                fam_map: dict[str, list[int]] = {}
                for m_i, fam_name in enumerate(model_families):
                    fam_key = str(fam_name).strip().lower()
                    fam_map.setdefault(fam_key, []).append(m_i)
                fam_groups = list(fam_map.values())
            else:
                fam_groups = [[m_i] for m_i in range(m_cnt)]

            fam_slice = _compute_cand_v3_family_slice(
                top_m_logp,
                top_m_kind_lp,
                top_lp_base,
                cand_nk,
                fam_groups,
                model_weights=None,
            )
            if fam_col_start < 0:
                fam_col_start = int(sum(c.shape[-1] for c in cols))
                fam_col_end = fam_col_start + int(fam_slice.shape[-1])
            if want_fam_ctx and gt_probs_c is not None:
                ctx_fam_groups = fam_groups
                ctx_logp_parts.append(top_m_logp)
                ctx_kind_lp_parts.append(top_m_kind_lp)
                ctx_base_lp_parts.append(top_lp_base)
                ctx_nk_parts.append(cand_nk)
                ctx_gt_prob_parts.append(gt_probs_c)

            gt_nk = kind_of_cls[ch.arrow_codes]
            step_denom = np.maximum(np.arange(n, dtype=np.float32), 1.0)
            hist_hs_rate = np.zeros((n,), dtype=np.float32)
            hist_jmp_rate = np.zeros((n,), dtype=np.float32)
            if n > 1:
                hist_hs_rate[1:] = (
                    np.cumsum(gt_nk[:-1] == 2, dtype=np.float32) / step_denom[1:]
                )
                hist_jmp_rate[1:] = (
                    np.cumsum(gt_nk[:-1] == 1, dtype=np.float32) / step_denom[1:]
                )

            sib_idx = np.stack([k4_tbl[m, top_idx] for m in (1, 2, 3)], axis=-1)
            step_bc = np.arange(n, dtype=np.int64)[:, None, None]
            sib_lps = base_lp_all[step_bc, sib_idx]
            distinct_sib = sib_idx != top_idx[:, :, None]
            has_sib = distinct_sib.any(axis=-1)
            best_sib_lp = np.where(
                has_sib,
                np.where(distinct_sib, sib_lps, -30.0).max(axis=-1),
                top_lp_base,
            )
            k4_sib_margin = np.where(has_sib, top_lp_base - best_sib_lp, 0.0).astype(
                np.float32
            )
            k4_is_leader = ((top_lp_base >= best_sib_lp) & has_sib).astype(np.float32)

            all_orbit_idx = np.concatenate([top_idx[:, :, None], sib_idx], axis=-1)
            uniq_mask = np.ones_like(all_orbit_idx, dtype=bool)
            for j_col in range(1, 4):
                uniq_mask[:, :, j_col] = np.all(
                    all_orbit_idx[:, :, :j_col]
                    != all_orbit_idx[:, :, j_col : j_col + 1],
                    axis=-1,
                )
            orbit_lps = base_lp_all[step_bc, all_orbit_idx]
            orbit_lps_masked = np.where(uniq_mask, orbit_lps, -1e9)
            m_orb = orbit_lps_masked.max(axis=-1, keepdims=True)
            orbit_lse = (
                m_orb[:, :, 0]
                + np.log(np.sum(np.exp(orbit_lps_masked - m_orb), axis=-1))
            ).astype(np.float32)
            k4_orbit_excess = (orbit_lse - top_lp_base).astype(np.float32)
            gap_from_top1 = (top_lp_base - top_lp_base[:, 0:1]).astype(np.float32)
            assert m_argmax_cls is not None
            cand_orbit = k4_orbit_id[top_idx]
            m_orbit = k4_orbit_id[m_argmax_cls]
            k4_model_orbit_agree = np.mean(
                cand_orbit[:, :, None] == m_orbit[:, None, :], axis=-1
            ).astype(np.float32)
            k4_orbit_vs_top1_gap = (k4_model_orbit_agree - frac_top1[:, :, 0]).astype(
                np.float32
            )

            v3_cols: list[np.ndarray] = [fam_slice]
            for ki in range(4):
                nk_mask = (cand_nk == ki).astype(np.float32)
                v3_cols.append((hist_hs_rate[:, None] * nk_mask)[:, :, None])
                v3_cols.append((hist_jmp_rate[:, None] * nk_mask)[:, :, None])
            v3_cols.extend(
                [
                    k4_sib_margin[:, :, None],
                    k4_orbit_excess[:, :, None],
                    k4_is_leader[:, :, None],
                    gap_from_top1[:, :, None],
                    k4_model_orbit_agree[:, :, None],
                    k4_orbit_vs_top1_gap[:, :, None],
                ]
            )
            cols.extend(v3_cols)

        if cand_regime_feats:
            chart_progress = (
                np.linspace(0.0, 1.0, n, dtype=np.float32)
                if n > 1
                else np.zeros((1,), dtype=np.float32)
            )
            base_entropy = (
                -np.sum(
                    base_probs_all * np.log(np.clip(base_probs_all, 1e-12, 1.0)),
                    axis=-1,
                )
                / math.log(constants.N_ARROW_CLASSES)
            ).astype(np.float32)
            top1_top2_margin = (top_lp_base[:, 0] - top_lp_base[:, 1]).astype(
                np.float32
            )
            cols.extend(
                [
                    np.broadcast_to(chart_progress[:, None, None], (n, k_val, 1)),
                    np.broadcast_to(base_entropy[:, None, None], (n, k_val, 1)),
                    np.broadcast_to(top1_top2_margin[:, None, None], (n, k_val, 1)),
                ]
            )

        feat_parts.append(np.concatenate(cols, axis=-1).astype(np.float32))
        idx_parts.append(top_idx)
        base_lp_parts.append(base_lp_all)
        gt_k_parts.append(gt_k)
        has_gt_parts.append(has_gt)

    if want_fam_ctx and collect_family_ctx_out is not None and ctx_logp_parts:
        collect_family_ctx_out["top_m_logp"] = np.concatenate(ctx_logp_parts, axis=0)
        collect_family_ctx_out["top_m_kind_lp"] = np.concatenate(
            ctx_kind_lp_parts, axis=0
        )
        collect_family_ctx_out["top_lp_base"] = np.concatenate(
            ctx_base_lp_parts, axis=0
        )
        collect_family_ctx_out["cand_nk"] = np.concatenate(ctx_nk_parts, axis=0)
        collect_family_ctx_out["gt_probs"] = np.concatenate(ctx_gt_prob_parts, axis=0)
        collect_family_ctx_out["fam_groups"] = ctx_fam_groups
        collect_family_ctx_out["fam_col_start"] = fam_col_start
        collect_family_ctx_out["fam_col_end"] = fam_col_end

    return (
        np.concatenate(feat_parts, axis=0),
        np.concatenate(idx_parts, axis=0),
        np.concatenate(base_lp_parts, axis=0),
        np.concatenate(gt_k_parts, axis=0),
        np.concatenate(has_gt_parts, axis=0),
    )


def _score_cand_stacker_variant_oof(
    x_cand: np.ndarray,
    top_idx: np.ndarray,
    base_lp_all: np.ndarray,
    gt_k: np.ndarray,
    has_gt: np.ndarray,
    fold_of_step: np.ndarray,
    eff_folds: int,
    *,
    use_mlp: bool,
    seeds: Sequence[int],
    mlp_hidden: int = 32,
    epochs: int = 12,
    use_cosine: bool = False,
    weight_decay: float | None = None,
    fold_x_fn: Callable[[int, np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Train song-grouped OOF Top-K candidate stacker (optionally multi-seed)."""
    n_tot, k_val, f_dim = x_cand.shape
    out_lp_all = base_lp_all.copy()
    eff_epochs = max(1, int(epochs))
    eff_wd = (
        (0.02 if use_cosine else 1e-2) if weight_decay is None else float(weight_decay)
    )

    for fold_idx in range(eff_folds):
        tr_idx = np.flatnonzero((fold_of_step != fold_idx) & has_gt)
        va_idx = np.flatnonzero(fold_of_step == fold_idx)
        if len(tr_idx) == 0 or len(va_idx) == 0:
            continue
        x_tr_fold = fold_x_fn(fold_idx, tr_idx) if fold_x_fn is not None else None
        x_va_fold = fold_x_fn(fold_idx, va_idx) if fold_x_fn is not None else None
        x_tr_feats = (
            x_tr_fold[:, :, 1:] if x_tr_fold is not None else x_cand[tr_idx, :, 1:]
        )
        x_va_feats = (
            x_va_fold[:, :, 1:] if x_va_fold is not None else x_cand[va_idx, :, 1:]
        )
        mu = x_tr_feats.mean(axis=(0, 1), keepdims=True)
        sd = np.maximum(x_tr_feats.std(axis=(0, 1), keepdims=True), 1e-5)

        delta_sum = np.zeros((len(va_idx), k_val), dtype=np.float32)
        alpha_sum = 0.0
        xf_va = torch.from_numpy(((x_va_feats - mu) / sd).astype(np.float32))
        gt_tr_fold = gt_k[tr_idx] if x_tr_fold is not None else None

        for sd_i in seeds:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(sd_i) + fold_idx * 50)
                mdl = _CandTopKStacker(
                    f_dim - 1, use_mlp=use_mlp, mlp_hidden=int(mlp_hidden)
                )
                opt = torch.optim.AdamW(mdl.parameters(), lr=3e-3, weight_decay=eff_wd)
                sched = (
                    torch.optim.lr_scheduler.CosineAnnealingLR(
                        opt, T_max=eff_epochs, eta_min=3e-4
                    )
                    if use_cosine
                    else None
                )
                mdl.train()
                for ep in range(eff_epochs):
                    rng_ep = np.random.default_rng(int(sd_i) + fold_idx * 50 + ep)
                    if x_tr_fold is not None and gt_tr_fold is not None:
                        perm_loc = rng_ep.permutation(len(tr_idx))
                        for s in range(0, len(perm_loc), 2048):
                            bi_loc = perm_loc[s : s + 2048]
                            b_lp = torch.from_numpy(x_tr_fold[bi_loc, :, 0])
                            xf = torch.from_numpy(
                                ((x_tr_fold[bi_loc, :, 1:] - mu) / sd).astype(
                                    np.float32
                                )
                            )
                            yb = torch.from_numpy(gt_tr_fold[bi_loc])
                            opt.zero_grad()
                            loss = torch.nn.functional.cross_entropy(mdl(b_lp, xf), yb)
                            loss.backward()
                            opt.step()
                    else:
                        perm = rng_ep.permutation(tr_idx)
                        for s in range(0, len(perm), 2048):
                            bi = perm[s : s + 2048]
                            b_lp = torch.from_numpy(x_cand[bi, :, 0])
                            xf = torch.from_numpy(
                                ((x_cand[bi, :, 1:] - mu) / sd).astype(np.float32)
                            )
                            yb = torch.from_numpy(gt_k[bi])
                            opt.zero_grad()
                            loss = torch.nn.functional.cross_entropy(mdl(b_lp, xf), yb)
                            loss.backward()
                            opt.step()
                    if sched is not None:
                        sched.step()

                mdl.eval()
                with torch.no_grad():
                    delta_sum += mdl.residual_delta(xf_va).numpy()
                    alpha_sum += float(mdl.alpha.item())

        delta_va = delta_sum / float(len(seeds))
        alpha_f = alpha_sum / float(len(seeds))
        lp_t = torch.from_numpy((base_lp_all[va_idx] * alpha_f).copy())
        lp_t.scatter_add_(
            1, torch.from_numpy(top_idx[va_idx]), torch.from_numpy(delta_va)
        )
        out_lp_all[va_idx] = lp_t.numpy()

    assert out_lp_all.shape[0] == n_tot
    return out_lp_all


def _score_cand_stacker_hgb_oof(
    x_cand: np.ndarray,
    top_idx: np.ndarray,
    base_lp_all: np.ndarray,
    gt_k: np.ndarray,
    has_gt: np.ndarray,
    fold_of_step: np.ndarray,
    eff_folds: int,
    *,
    seed: int = 42,
    n_rounds: int = 4,
    step_lr: float = 0.25,
    max_iter: int = 45,
    fold_x_fn: Callable[[int, np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Train 2nd-order Softmax Newton HGBR Top-K residual stacker inside folds."""
    if HistGradientBoostingRegressor is None:
        raise ImportError(
            "top16_cand_stacker='hgb'/'blend_hgb' requires optional scikit-learn "
            "(HistGradientBoostingRegressor), which is not installed."
        )
    n_tot, k_val, f_dim = x_cand.shape
    out_lp_all = base_lp_all.copy()

    for fold_idx in range(eff_folds):
        tr_idx = np.flatnonzero((fold_of_step != fold_idx) & has_gt)
        va_idx = np.flatnonzero(fold_of_step == fold_idx)
        if len(tr_idx) == 0 or len(va_idx) == 0:
            continue

        x_tr_src = (
            fold_x_fn(fold_idx, tr_idx) if fold_x_fn is not None else x_cand[tr_idx]
        )
        x_va_src = (
            fold_x_fn(fold_idx, va_idx) if fold_x_fn is not None else x_cand[va_idx]
        )
        y_oh = np.zeros((len(tr_idx), k_val), dtype=np.float32)
        y_oh[np.arange(len(tr_idx)), gt_k[tr_idx]] = 1.0
        f_tr = np.array(x_tr_src[:, :, 0], dtype=np.float32, copy=True)
        f_va_delta = np.zeros((len(va_idx), k_val), dtype=np.float32)

        x_tr_flat = np.ascontiguousarray(x_tr_src, dtype=np.float32).reshape(-1, f_dim)
        x_va_flat = np.ascontiguousarray(x_va_src, dtype=np.float32).reshape(-1, f_dim)
        eff_min_leaf = max(8, min(250, int(x_tr_flat.shape[0]) // 32))

        tp_ctx = (
            threadpool_limits(limits=1)
            if threadpool_limits is not None
            else contextlib.nullcontext()
        )
        with tp_ctx:
            for round_idx in range(max(1, int(n_rounds))):
                m_tr = f_tr.max(axis=1, keepdims=True)
                e_tr = np.exp(f_tr - m_tr)
                p_tr = e_tr / np.maximum(e_tr.sum(axis=1, keepdims=True), 1e-12)
                grad = (y_oh - p_tr).reshape(-1)
                hess = np.clip((p_tr * (1.0 - p_tr)).reshape(-1), 1e-3, 0.25)
                z_target = np.clip(grad / hess, -8.0, 8.0)

                reg = HistGradientBoostingRegressor(
                    loss="squared_error",
                    max_iter=int(max_iter),
                    learning_rate=0.08,
                    max_leaf_nodes=31,
                    min_samples_leaf=eff_min_leaf,
                    l2_regularization=25.0,
                    early_stopping=cast(Any, False),
                    random_state=int(seed) + fold_idx * 50 + round_idx,
                )
                reg.fit(x_tr_flat, z_target, sample_weight=hess)
                upd_tr = (
                    (float(step_lr) * reg.predict(x_tr_flat))
                    .reshape(len(tr_idx), k_val)
                    .astype(np.float32)
                )
                upd_va = (
                    (float(step_lr) * reg.predict(x_va_flat))
                    .reshape(len(va_idx), k_val)
                    .astype(np.float32)
                )
                upd_tr -= upd_tr.mean(axis=1, keepdims=True)
                upd_va -= upd_va.mean(axis=1, keepdims=True)
                f_tr += upd_tr
                f_va_delta += upd_va
                del reg, upd_tr, upd_va

        lp_t = torch.from_numpy(base_lp_all[va_idx].copy())
        lp_t.scatter_add_(
            1, torch.from_numpy(top_idx[va_idx]), torch.from_numpy(f_va_delta)
        )
        out_lp_all[va_idx] = lp_t.numpy()
        del x_tr_flat, x_va_flat, y_oh, f_tr, f_va_delta, lp_t
        if n_tot >= 4096:
            gc.collect()

    assert out_lp_all.shape[0] == n_tot
    return out_lp_all


def _fit_cand_hgb_fast_delta(
    x_tr: np.ndarray,
    base_tr: np.ndarray,
    gt_tr: np.ndarray,
    x_va: np.ndarray,
    *,
    target_mode: str,
    n_rounds: int,
    step_lr: float,
    max_iter: int,
    learning_rate: float,
    max_leaf_nodes: int,
    min_samples_leaf: int,
    l2_regularization: float,
    max_features: float,
    seed: int,
) -> np.ndarray:
    """Fit unweighted HGBR residual rounds (avoids slow weighted binning)."""
    assert HistGradientBoostingRegressor is not None
    n_tr, k_val, f_sub = x_tr.shape
    n_va = int(x_va.shape[0])
    x_tr_flat = np.ascontiguousarray(x_tr.reshape(-1, f_sub), dtype=np.float32)
    x_va_flat = np.ascontiguousarray(x_va.reshape(-1, f_sub), dtype=np.float32)

    f_tr = base_tr.astype(np.float64, copy=True)
    f_va_delta = np.zeros((n_va, k_val), dtype=np.float64)
    row_tr = np.arange(n_tr)
    eff_min_leaf = max(8, min(int(min_samples_leaf), max(8, x_tr_flat.shape[0] // 32)))

    _omp_env = os.environ.get("OMP_NUM_THREADS", "").strip()
    _omp_cap = int(_omp_env) if _omp_env.isdigit() and int(_omp_env) > 0 else 4
    _hgb_threads = 1 if x_tr_flat.shape[0] < 4096 else min(4, _omp_cap)
    tp_ctx = (
        threadpool_limits(limits=_hgb_threads)
        if threadpool_limits is not None
        else contextlib.nullcontext()
    )
    with tp_ctx:
        for r in range(max(1, int(n_rounds))):
            m_tr = f_tr.max(axis=1, keepdims=True)
            e_tr = np.exp(f_tr - m_tr)
            p_tr = e_tr / np.maximum(e_tr.sum(axis=1, keepdims=True), 1e-12)
            grad = p_tr.copy()
            grad[row_tr, gt_tr] -= 1.0
            if target_mode == "sqrth_012":
                denom = np.maximum(np.sqrt(p_tr * (1.0 - p_tr)), 0.12)
                target = np.clip(-grad / denom, -6.0, 6.0).reshape(-1)
            elif target_mode == "grad":
                target = (-grad).reshape(-1)
            else:
                raise ValueError(f"Unknown fast HGB target_mode: {target_mode!r}")

            reg = HistGradientBoostingRegressor(
                loss="squared_error",
                max_iter=int(max_iter),
                learning_rate=float(learning_rate),
                max_leaf_nodes=int(max_leaf_nodes),
                min_samples_leaf=eff_min_leaf,
                l2_regularization=float(l2_regularization),
                max_features=float(max_features),
                early_stopping=cast(Any, False),
                random_state=int(seed) + r * 31,
            )
            reg.fit(x_tr_flat, target)
            d_tr = reg.predict(x_tr_flat).reshape(n_tr, k_val)
            d_tr -= d_tr.mean(axis=-1, keepdims=True)
            f_tr += float(step_lr) * d_tr

            d_va = reg.predict(x_va_flat).reshape(n_va, k_val)
            d_va -= d_va.mean(axis=-1, keepdims=True)
            f_va_delta += float(step_lr) * d_va
            del reg, d_tr, d_va
    return f_va_delta.astype(np.float32)


def _fit_cand_ab_lbfgs(
    base_cal: np.ndarray,
    delta_cal: np.ndarray,
    y_cal: np.ndarray,
) -> tuple[float, float]:
    """Fit ``(alpha, beta)`` shrinkage scalars minimizing Top-K cross-entropy."""
    b_t = torch.from_numpy(base_cal)
    d_t = torch.from_numpy(delta_cal)
    y_t = torch.from_numpy(y_cal)
    ab = torch.tensor([1.0, 0.8], dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([ab], lr=0.5, max_iter=30)

    def _clos() -> torch.Tensor:
        opt.zero_grad()
        logits = ab[0].clamp(0.5, 2.0) * b_t + ab[1].clamp(0.0, 3.0) * d_t
        loss = torch.nn.functional.cross_entropy(logits, y_t)
        loss.backward()
        return loss

    opt.step(_clos)
    return float(ab[0].clamp(0.5, 2.0).item()), float(ab[1].clamp(0.0, 3.0).item())


def _fit_single_cal_hgb_oof(
    x_cand: np.ndarray,
    top_idx: np.ndarray,
    base_lp_all: np.ndarray,
    gt_k: np.ndarray,
    has_gt: np.ndarray,
    fold_of_step: np.ndarray,
    song_of_step: np.ndarray,
    eff_folds: int,
    *,
    target_mode: str,
    n_rounds: int,
    step_lr: float,
    l2_regularization: float,
    max_features: float,
    seed: int,
    max_iter: int = 45,
    fold_x_fn: Callable[[int, np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Fit one fast unweighted HGB variant with 2-fold inner (alpha, beta) cal."""
    n_tot = int(x_cand.shape[0])
    base_top_lp = x_cand[:, :, 0].astype(np.float32)
    xf_raw = (
        np.ascontiguousarray(x_cand, dtype=np.float32) if fold_x_fn is None else None
    )
    out_lp_all = base_lp_all.copy()

    for fold_idx in range(eff_folds):
        tr_m = (fold_of_step != fold_idx) & has_gt
        va_m = fold_of_step == fold_idx
        if not np.any(tr_m) or not np.any(va_m):
            continue

        tr_pos = np.flatnonzero(tr_m)
        va_pos = np.flatnonzero(va_m)
        x_tr_fold = (
            np.ascontiguousarray(fold_x_fn(fold_idx, tr_pos), dtype=np.float32)
            if fold_x_fn is not None
            else (xf_raw[tr_pos] if xf_raw is not None else x_cand[tr_pos])
        )
        x_va_fold = (
            np.ascontiguousarray(fold_x_fn(fold_idx, va_pos), dtype=np.float32)
            if fold_x_fn is not None
            else (xf_raw[va_pos] if xf_raw is not None else x_cand[va_pos])
        )

        tr_songs = np.unique(song_of_step[tr_pos])
        alpha_best = 1.0
        beta_best = 1.0
        if len(tr_songs) >= 2:
            even_songs = tr_songs[::2]
            is_even_tr = np.isin(song_of_step[tr_pos], even_songs)
            in_a = np.flatnonzero(is_even_tr)
            in_b = np.flatnonzero(~is_even_tr)
            if len(in_a) > 0 and len(in_b) > 0:
                hgb_kw = {
                    "target_mode": target_mode,
                    "n_rounds": n_rounds,
                    "step_lr": step_lr,
                    "max_iter": int(max_iter),
                    "learning_rate": 0.08,
                    "max_leaf_nodes": 31,
                    "min_samples_leaf": 200,
                    "l2_regularization": l2_regularization,
                    "max_features": max_features,
                }
                base_tr = base_top_lp[tr_pos]
                gt_tr = gt_k[tr_pos]
                d_b = _fit_cand_hgb_fast_delta(
                    x_tr_fold[in_a],
                    base_tr[in_a],
                    gt_tr[in_a],
                    x_tr_fold[in_b],
                    seed=int(seed) + fold_idx * 1009,
                    **hgb_kw,
                )
                d_a = _fit_cand_hgb_fast_delta(
                    x_tr_fold[in_b],
                    base_tr[in_b],
                    gt_tr[in_b],
                    x_tr_fold[in_a],
                    seed=int(seed) + fold_idx * 1009 + 500,
                    **hgb_kw,
                )
                alpha_best, beta_best = _fit_cand_ab_lbfgs(
                    np.concatenate([base_tr[in_b], base_tr[in_a]], axis=0),
                    np.concatenate([d_b, d_a], axis=0),
                    np.concatenate([gt_tr[in_b], gt_tr[in_a]], axis=0),
                )

        d_va = _fit_cand_hgb_fast_delta(
            x_tr_fold,
            base_top_lp[tr_pos],
            gt_k[tr_pos],
            x_va_fold,
            target_mode=target_mode,
            n_rounds=n_rounds,
            step_lr=step_lr,
            max_iter=int(max_iter),
            learning_rate=0.08,
            max_leaf_nodes=31,
            min_samples_leaf=200,
            l2_regularization=l2_regularization,
            max_features=max_features,
            seed=int(seed) + fold_idx * 1009,
        )
        lp_t = torch.from_numpy((base_lp_all[va_pos] * alpha_best).copy())
        lp_t.scatter_add_(
            1,
            torch.from_numpy(top_idx[va_pos]),
            torch.from_numpy((beta_best * d_va).astype(np.float32)),
        )
        out_lp_all[va_pos] = lp_t.numpy()
        del d_va, lp_t, x_tr_fold, x_va_fold
        if n_tot >= 4096:
            gc.collect()

    assert out_lp_all.shape[0] == n_tot
    return out_lp_all


def _score_cand_stacker_hgb_cal_heads_oof(
    x_cand: np.ndarray,
    top_idx: np.ndarray,
    base_lp_all: np.ndarray,
    gt_k: np.ndarray,
    has_gt: np.ndarray,
    fold_of_step: np.ndarray,
    song_of_step: np.ndarray,
    eff_folds: int,
    *,
    hgb_mode: str = "sqrth_cal",
    seed: int = 42,
    n_rounds: int = 5,
    max_iter: int = 45,
    fold_x_fn: Callable[[int, np.ndarray], np.ndarray] | None = None,
) -> list[np.ndarray]:
    """Return calibrated HGB component logit arrays inside folds."""
    if HistGradientBoostingRegressor is None:
        raise ImportError(
            "top16_cand_stacker='hgb'/'blend_hgb' requires optional scikit-learn "
            "(HistGradientBoostingRegressor), which is not installed."
        )
    eff_mode = str(hgb_mode).strip().lower()
    if eff_mode not in VALID_CAND_HGB_MODES or eff_mode == "newton_raw":
        raise ValueError(
            f"hgb_mode must be one of ('sqrth_cal', 'grad_cal', 'dual_cal'), "
            f"got {hgb_mode!r}"
        )

    def _run_sq() -> np.ndarray:
        return _fit_single_cal_hgb_oof(
            x_cand,
            top_idx,
            base_lp_all,
            gt_k,
            has_gt,
            fold_of_step,
            song_of_step,
            eff_folds,
            target_mode="sqrth_012",
            n_rounds=int(n_rounds),
            step_lr=0.45,
            l2_regularization=40.0,
            max_features=0.65,
            seed=seed,
            max_iter=int(max_iter),
            fold_x_fn=fold_x_fn,
        )

    def _run_gr() -> np.ndarray:
        return _fit_single_cal_hgb_oof(
            x_cand,
            top_idx,
            base_lp_all,
            gt_k,
            has_gt,
            fold_of_step,
            song_of_step,
            eff_folds,
            target_mode="grad",
            n_rounds=int(n_rounds),
            step_lr=0.80,
            l2_regularization=25.0,
            max_features=1.0,
            seed=seed,
            max_iter=int(max_iter),
            fold_x_fn=fold_x_fn,
        )

    if eff_mode == "sqrth_cal":
        return [_run_sq()]
    if eff_mode == "grad_cal":
        return [_run_gr()]
    return [_run_sq(), _run_gr()]


def _score_cand_stacker_hgb_cal_oof(
    x_cand: np.ndarray,
    top_idx: np.ndarray,
    base_lp_all: np.ndarray,
    gt_k: np.ndarray,
    has_gt: np.ndarray,
    fold_of_step: np.ndarray,
    song_of_step: np.ndarray,
    eff_folds: int,
    *,
    hgb_mode: str = "sqrth_cal",
    seed: int = 42,
    n_rounds: int = 5,
    max_iter: int = 45,
    fold_x_fn: Callable[[int, np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Train fast unweighted calibrated HGB Top-K residual stacker inside folds."""
    heads = _score_cand_stacker_hgb_cal_heads_oof(
        x_cand,
        top_idx,
        base_lp_all,
        gt_k,
        has_gt,
        fold_of_step,
        song_of_step,
        eff_folds,
        hgb_mode=hgb_mode,
        seed=seed,
        n_rounds=n_rounds,
        max_iter=max_iter,
        fold_x_fn=fold_x_fn,
    )
    if len(heads) == 1:
        return heads[0]
    lp_sq = _logits_to_log_probs(heads[0])
    lp_gr = _logits_to_log_probs(heads[1])
    return (0.43 * lp_sq + 0.57 * lp_gr).astype(np.float32)


def _build_cand_seq_step_context(
    ref_charts: Sequence[datasets.SelectionChart],
    x_cand: np.ndarray,
    per_chart_model_logits: Sequence[Sequence[np.ndarray]],
    *,
    model_families: Sequence[str] | None = None,
) -> np.ndarray:
    """Build strictly causal step-level context features for sequence stacking.

    Each step row ``t`` depends solely on step ``t`` ensemble predictions and
    candidate statistics (never inspecting steps ``> t``).
    """
    n_tot, k_val, _ = x_cand.shape
    top_lp = x_cand[:, :, 0]
    top_lp_shift = top_lp - np.max(top_lp, axis=-1, keepdims=True)
    top_w = np.exp(top_lp_shift)
    top_w /= np.maximum(top_w.sum(axis=-1, keepdims=True), 1e-12)

    cand_xf = x_cand[:, :, 1:]
    pool_mean = np.sum(top_w[:, :, None] * cand_xf, axis=1)
    pool_var = np.sum(
        top_w[:, :, None] * (cand_xf - pool_mean[:, None, :]) ** 2, axis=1
    )
    pool_std = np.sqrt(np.maximum(pool_var, 0.0) + 1e-6)

    top1_top2_margin = (top_lp[:, 0] - top_lp[:, 1]).astype(np.float32)
    top5_idx = min(4, k_val - 1)
    top1_top5_margin = (top_lp[:, 0] - top_lp[:, top5_idx]).astype(np.float32)
    topk_mass = np.clip(np.exp(top_lp).sum(axis=-1), 0.0, 1.0).astype(np.float32)

    inv_log_c = 1.0 / math.log(float(constants.N_ARROW_CLASSES))
    fam_groups: list[list[int]] = []
    if model_families:
        by_fam: dict[str, list[int]] = {}
        for m_i, fam in enumerate(model_families):
            by_fam.setdefault(str(fam).strip().lower() or "model", []).append(m_i)
        if len(by_fam) >= 2:
            fam_groups = [idxs for idxs in by_fam.values() if idxs]

    chart_scalars: list[np.ndarray] = []
    for ch, m_logits in zip(ref_charts, per_chart_model_logits, strict=True):
        n = ch.n_steps
        if n == 0:
            continue
        progress = (
            np.linspace(0.0, 1.0, n, dtype=np.float32)
            if n > 1
            else np.zeros((1,), dtype=np.float32)
        )
        m_probs = np.stack([_logits_to_probs(arr_m) for arr_m in m_logits], axis=1)
        m_probs_clip = np.clip(m_probs, 1e-9, 1.0)
        m_ent = -np.sum(m_probs_clip * np.log(m_probs_clip), axis=-1) * inv_log_c
        ent_mean = m_ent.mean(axis=1).astype(np.float32)
        ent_std = m_ent.std(axis=1).astype(np.float32)
        mean_p = np.clip(m_probs.mean(axis=1), 1e-9, 1.0)
        mix_ent = (-np.sum(mean_p * np.log(mean_p), axis=-1) * inv_log_c).astype(
            np.float32
        )
        js_div = np.maximum(mix_ent - ent_mean, 0.0).astype(np.float32)
        argmax_m = np.argmax(m_probs, axis=-1)
        ens_top1 = np.argmax(mean_p, axis=-1)[:, None]
        top1_agree = np.mean(argmax_m == ens_top1, axis=1).astype(np.float32)
        if fam_groups:
            fam_p_list = [m_probs[:, grp, :].mean(axis=1) for grp in fam_groups]
            fam_stack = np.stack(fam_p_list, axis=1)
            row_idx = np.arange(n)
            fam_top1_p = fam_stack[row_idx, :, ens_top1[:, 0]]
            fam_spread = fam_top1_p.std(axis=1).astype(np.float32)
        else:
            fam_spread = np.zeros((n,), dtype=np.float32)
        chart_scalars.append(
            np.stack(
                [
                    progress,
                    mix_ent,
                    ent_mean,
                    ent_std,
                    js_div,
                    top1_agree,
                    fam_spread,
                ],
                axis=-1,
            ).astype(np.float32)
        )

    scalar_arr = (
        np.concatenate(chart_scalars, axis=0)
        if chart_scalars
        else np.zeros((0, 7), dtype=np.float32)
    )
    assert scalar_arr.shape[0] == n_tot
    return np.concatenate(
        [
            scalar_arr,
            top1_top2_margin[:, None],
            top1_top5_margin[:, None],
            topk_mass[:, None],
            pool_mean.astype(np.float32),
            pool_std.astype(np.float32),
        ],
        axis=-1,
    ).astype(np.float32)


class _SeqCandResidualNet(nn.Module):
    """Strictly causal chart-sequence Top-K residual meta-stacker."""

    def __init__(
        self,
        n_cand_feats: int,
        n_step_feats: int,
        *,
        seq_dim: int = 64,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        d = max(8, int(seq_dim))
        cand_hid = max(16, d // 2)
        self.cand_in = nn.Sequential(
            nn.Linear(int(n_cand_feats), cand_hid),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )
        self.step_proj = nn.Sequential(
            nn.Linear(int(n_step_feats) + cand_hid, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )
        self.seq_gru = nn.GRU(
            d,
            d,
            num_layers=2,
            batch_first=True,
            dropout=float(dropout),
            bidirectional=False,
        )
        self.seq_norm = nn.LayerNorm(d)
        self.head = nn.Sequential(
            nn.Linear(cand_hid + d, d),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(d, 1),
        )
        last_linear = self.head[-1]
        assert isinstance(last_linear, nn.Linear)
        nn.init.zeros_(last_linear.weight)
        nn.init.zeros_(last_linear.bias)
        self.alpha = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

    def residual_delta(
        self,
        base_lp: torch.Tensor,
        cand_xf: torch.Tensor,
        step_xf: torch.Tensor,
        cand_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute strictly causal Top-K logit residual deltas ``(B, T, K)``."""
        cand_emb = self.cand_in(cand_xf)
        if cand_valid_mask is not None:
            row_has_valid = cand_valid_mask.any(dim=-1, keepdim=True)
            eff_mask = torch.where(row_has_valid, cand_valid_mask, True)
            masked_base = base_lp.masked_fill(~eff_mask, -1e9)
        else:
            eff_mask = None
            masked_base = base_lp
        p_k = torch.softmax(masked_base, dim=-1)
        cand_pool = torch.sum(p_k.unsqueeze(-1) * cand_emb, dim=-2)
        step_in = self.step_proj(torch.cat([step_xf, cand_pool], dim=-1))
        seq_out, _ = self.seq_gru(step_in)
        h = self.seq_norm(step_in + seq_out)
        h_exp = h.unsqueeze(-2).expand(-1, -1, cand_emb.shape[-2], -1)
        delta_z = self.head(torch.cat([cand_emb, h_exp], dim=-1)).squeeze(-1)
        if eff_mask is not None:
            delta_z = delta_z.masked_fill(~eff_mask, 0.0)
        return delta_z

    def forward(
        self,
        base_lp: torch.Tensor,
        cand_xf: torch.Tensor,
        step_xf: torch.Tensor,
        cand_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return calibrated Top-K logits ``(B, T, K)`` respecting causal history."""
        delta_z = self.residual_delta(
            base_lp, cand_xf, step_xf, cand_valid_mask=cand_valid_mask
        )
        logits = self.alpha * base_lp + delta_z
        if cand_valid_mask is not None:
            row_has_valid = cand_valid_mask.any(dim=-1, keepdim=True)
            eff_mask = torch.where(row_has_valid, cand_valid_mask, True)
            logits = logits.masked_fill(~eff_mask, -1e9)
        return logits


def _score_cand_seq_neural_oof(
    ref_charts: Sequence[datasets.SelectionChart],
    x_cand: np.ndarray,
    step_ctx: np.ndarray,
    top_idx: np.ndarray,
    base_lp_all: np.ndarray,
    gt_k: np.ndarray,
    has_gt: np.ndarray,
    fold_of_step: np.ndarray,
    eff_folds: int,
    *,
    cand_valid_all: np.ndarray | None = None,
    seed: int = 42,
    epochs: int = 30,
    seq_dim: int = 64,
    seq_device: str | torch.device = "auto",
    fold_x_fn: Callable[[int, np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Train strictly causal chart-sequence Top-K residual net inside song folds."""
    n_tot, k_val, f_dim = x_cand.shape
    n_cand_feats = f_dim - 1
    n_step_feats = int(step_ctx.shape[1])
    eff_epochs = max(1, int(epochs))
    target_device = (
        runtime.resolve_device(seq_device)
        if isinstance(seq_device, str)
        else seq_device
    )

    chart_slices: list[tuple[int, int, int]] = []
    off = 0
    for ch in ref_charts:
        n = ch.n_steps
        if n == 0:
            continue
        chart_slices.append((off, off + n, int(fold_of_step[off])))
        off += n
    assert off == n_tot

    out_lp_all = base_lp_all.copy()
    batch_charts = 8

    for fold_idx in range(eff_folds):
        tr_charts = [
            (c_i, s0, s1)
            for c_i, (s0, s1, c_fold) in enumerate(chart_slices)
            if c_fold != fold_idx
        ]
        va_charts = [
            (c_i, s0, s1)
            for c_i, (s0, s1, c_fold) in enumerate(chart_slices)
            if c_fold == fold_idx
        ]
        tr_step_idx = np.flatnonzero((fold_of_step != fold_idx) & has_gt)
        tr_all_idx = np.flatnonzero(fold_of_step != fold_idx)
        if not tr_charts or not va_charts or len(tr_step_idx) == 0:
            continue

        if fold_x_fn is not None:
            x_tr_cand_all = fold_x_fn(fold_idx, tr_all_idx)
            cand_tr_feats = x_tr_cand_all[has_gt[tr_all_idx], :, 1:]
            va_all_idx = np.flatnonzero(fold_of_step == fold_idx)
            x_va_cand_all = fold_x_fn(fold_idx, va_all_idx)
            cand_all_fold = np.empty_like(x_cand)
            cand_all_fold[tr_all_idx] = x_tr_cand_all
            cand_all_fold[va_all_idx] = x_va_cand_all
        else:
            cand_all_fold = x_cand
            cand_tr_feats = x_cand[tr_step_idx, :, 1:]

        mu_xf = cand_tr_feats.mean(axis=(0, 1), keepdims=True).astype(np.float32)
        sd_xf = np.maximum(cand_tr_feats.std(axis=(0, 1), keepdims=True), 1e-5).astype(
            np.float32
        )
        step_tr_vals = step_ctx[tr_all_idx]
        mu_sc = step_tr_vals.mean(axis=0, keepdims=True).astype(np.float32)
        sd_sc = np.maximum(step_tr_vals.std(axis=0, keepdims=True), 1e-5).astype(
            np.float32
        )

        # Sort train charts once by length so mini-batches have minimal right padding.
        tr_sorted = sorted(tr_charts, key=lambda item: item[2] - item[1])
        eff_batch = max(1, min(batch_charts, len(tr_sorted) // 4))
        chart_batches = [
            tr_sorted[pos : pos + eff_batch]
            for pos in range(0, len(tr_sorted), eff_batch)
        ]

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed) + fold_idx * 50)
            mdl = _SeqCandResidualNet(
                n_cand_feats,
                n_step_feats,
                seq_dim=int(seq_dim),
                dropout=0.3,
            ).to(target_device)
            opt = torch.optim.AdamW(mdl.parameters(), lr=3e-3, weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=eff_epochs, eta_min=3e-4
            )
            mdl.train()
            prebuilt_batches: list[
                tuple[
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor | None,
                ]
                | None
            ] = []
            for b_list in chart_batches:
                bsz = len(b_list)
                t_max = max(s1 - s0 for _, s0, s1 in b_list)
                b_base = np.zeros((bsz, t_max, k_val), dtype=np.float32)
                b_cand = np.zeros((bsz, t_max, k_val, n_cand_feats), dtype=np.float32)
                b_step = np.zeros((bsz, t_max, n_step_feats), dtype=np.float32)
                b_tgt = np.full((bsz, t_max), -100, dtype=np.int64)
                b_valid = (
                    np.ones((bsz, t_max, k_val), dtype=bool)
                    if cand_valid_all is not None
                    else None
                )
                for r_i, (_, s0, s1) in enumerate(b_list):
                    ln = s1 - s0
                    b_base[r_i, :ln] = cand_all_fold[s0:s1, :, 0]
                    b_cand[r_i, :ln] = (cand_all_fold[s0:s1, :, 1:] - mu_xf) / sd_xf
                    b_step[r_i, :ln] = (step_ctx[s0:s1] - mu_sc) / sd_sc
                    row_tgt = np.where(has_gt[s0:s1], gt_k[s0:s1], -100)
                    b_tgt[r_i, :ln] = row_tgt
                    if b_valid is not None and cand_valid_all is not None:
                        b_valid[r_i, :ln] = cand_valid_all[s0:s1]
                b_tgt_t = torch.from_numpy(b_tgt)
                if not torch.any(b_tgt_t != -100):
                    prebuilt_batches.append(None)
                    continue
                prebuilt_batches.append(
                    (
                        torch.from_numpy(b_base),
                        torch.from_numpy(b_cand),
                        torch.from_numpy(b_step),
                        b_tgt_t,
                        torch.from_numpy(b_valid) if b_valid is not None else None,
                    )
                )

            for ep in range(eff_epochs):
                rng_ep = np.random.default_rng(int(seed) + fold_idx * 50 + ep)
                b_order = rng_ep.permutation(len(prebuilt_batches))
                for b_idx in b_order:
                    batch_t = prebuilt_batches[int(b_idx)]
                    if batch_t is None:
                        continue
                    b_base_t, b_cand_t, b_step_t, b_tgt_t, b_valid_t = batch_t
                    t_base = b_base_t.to(target_device)
                    t_cand = b_cand_t.to(target_device)
                    t_step = b_step_t.to(target_device)
                    t_tgt = b_tgt_t.to(target_device)
                    t_valid = (
                        b_valid_t.to(target_device) if b_valid_t is not None else None
                    )
                    opt.zero_grad()
                    logits = mdl(t_base, t_cand, t_step, cand_valid_mask=t_valid)
                    loss = torch.nn.functional.cross_entropy(
                        logits.reshape(-1, k_val),
                        t_tgt.reshape(-1),
                        ignore_index=-100,
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                    opt.step()
                sched.step()
            del prebuilt_batches

            mdl.eval()
            alpha_f = float(mdl.alpha.item())
            with torch.no_grad():
                for _, s0, s1 in va_charts:
                    t_base_c = torch.from_numpy(
                        cand_all_fold[s0:s1, :, 0][None, :, :]
                    ).to(target_device)
                    t_cand_c = torch.from_numpy(
                        ((cand_all_fold[s0:s1, :, 1:] - mu_xf) / sd_xf)[None, :, :, :]
                    ).to(target_device)
                    t_step_c = torch.from_numpy(
                        ((step_ctx[s0:s1] - mu_sc) / sd_sc)[None, :, :]
                    ).to(target_device)
                    t_valid_c = (
                        torch.from_numpy(cand_valid_all[s0:s1][None, :, :]).to(
                            target_device
                        )
                        if cand_valid_all is not None
                        else None
                    )
                    delta_va = (
                        mdl.residual_delta(
                            t_base_c,
                            t_cand_c,
                            t_step_c,
                            cand_valid_mask=t_valid_c,
                        )[0]
                        .cpu()
                        .numpy()
                        .astype(np.float32)
                    )
                    lp_t = torch.from_numpy((base_lp_all[s0:s1] * alpha_f).copy())
                    lp_t.scatter_add_(
                        1, torch.from_numpy(top_idx[s0:s1]), torch.from_numpy(delta_va)
                    )
                    out_lp_all[s0:s1] = lp_t.numpy()

    assert out_lp_all.shape[0] == n_tot
    return out_lp_all


def _blend_oof_cand_heads_slsqp(
    head_logits_list: Sequence[np.ndarray],
    gt_arrows: np.ndarray,
    fold_of_step: np.ndarray,
    eff_folds: int,
) -> np.ndarray:
    """Blend multiple OOF candidate head logit arrays via strictly fold-local SLSQP."""
    if len(head_logits_list) == 1:
        return head_logits_list[0]
    n_tot = int(gt_arrows.shape[0])
    n_heads = len(head_logits_list)
    row_idx = np.arange(n_tot)
    gt_probs_mat = np.empty((n_tot, n_heads), dtype=np.float32)
    for h_i, lp in enumerate(head_logits_list):
        lp_max = lp.max(axis=-1, keepdims=True)
        lse = lp_max[:, 0] + np.log(np.maximum(np.exp(lp - lp_max).sum(axis=-1), 1e-12))
        gt_probs_mat[:, h_i] = np.exp(lp[row_idx, gt_arrows] - lse)

    out_lp_all = np.empty_like(head_logits_list[0])
    for fold_idx in range(eff_folds):
        tr_m = fold_of_step != fold_idx
        va_m = fold_of_step == fold_idx
        if not np.any(va_m):
            continue
        if np.any(tr_m):
            w_fold = _fit_fold_slsqp_weights(gt_probs_mat[tr_m])
        else:
            w_fold = np.full((n_heads,), 1.0 / float(n_heads), dtype=np.float32)
        p_mix = np.zeros(
            (int(np.count_nonzero(va_m)), constants.N_ARROW_CLASSES), dtype=np.float32
        )
        for h_i, lp in enumerate(head_logits_list):
            w_h = float(w_fold[h_i])
            if w_h > 0.0:
                p_mix += w_h * _logits_to_probs(lp[va_m])
        out_lp_all[va_m] = np.log(np.clip(p_mix, 1e-12, 1.0)).astype(np.float32)
    return out_lp_all


def _apply_oof_top16_cand_stacker(
    ref_charts: Sequence[datasets.SelectionChart],
    base_logits_list: Sequence[np.ndarray],
    per_chart_model_logits: Sequence[Sequence[np.ndarray]],
    *,
    mode: str = "lin",
    n_folds: int = 5,
    top_k: int = 16,
    apply_valid_action_mask: bool = False,
    seed: int = 42,
    feature_charts: Sequence[datasets.SelectionChart] | None = None,
    dataset_config: config.SelectionDatasetConfig | None = None,
    cand_v3: bool = False,
    cand_weighted_family_feats: bool = False,
    cand_regime_feats: bool = False,
    cand_slsqp_heads: bool = False,
    model_families: Sequence[str] | None = None,
    cand_mlp_hidden: int = 32,
    cand_mlp_epochs: int = 12,
    cand_mlp_cosine: bool = False,
    cand_mlp_weight_decay: float | None = None,
    cand_hgb_mode: str = "newton_raw",
    cand_hgb_weight: float = 0.20,
    cand_hgb_geo: bool = False,
    cand_hgb_n_rounds: int | None = None,
    cand_hgb_max_iter: int | None = None,
    cand_seq_neural: bool = False,
    cand_seq_epochs: int = 30,
    cand_seq_dim: int = 64,
    cand_seq_device: str | torch.device = "auto",
) -> list[np.ndarray]:
    """Fit and apply song-grouped OOF Top-16 candidate-space residual stacker."""
    eff_mode = str(mode).strip().lower()
    if eff_mode == "none" and not cand_seq_neural:
        return list(base_logits_list)
    if eff_mode not in VALID_CAND_STACKER_MODES:
        raise ValueError(
            f"top16_cand_stacker must be in {VALID_CAND_STACKER_MODES}, got {mode!r}"
        )
    if cand_seq_neural and (int(cand_seq_epochs) < 1 or int(cand_seq_dim) < 1):
        raise ValueError("cand_seq_epochs and cand_seq_dim must be >= 1")
    eff_hgb_mode = str(cand_hgb_mode).strip().lower()
    if eff_hgb_mode not in VALID_CAND_HGB_MODES:
        raise ValueError(
            f"top16_cand_hgb_mode must be in {VALID_CAND_HGB_MODES}, "
            f"got {cand_hgb_mode!r}"
        )
    if not 0.0 <= float(cand_hgb_weight) <= 1.0:
        raise ValueError(
            f"top16_cand_hgb_weight must be in [0, 1], got {cand_hgb_weight}"
        )
    unique_songs = sorted({c.song_key for c in ref_charts if c.n_steps > 0})
    if len(unique_songs) < 2:
        raise ValueError(
            f"top16_cand_stacker requires >= 2 unique songs, got {len(unique_songs)}"
        )

    eff_folds = max(2, min(int(n_folds), len(unique_songs)))
    song_to_fold = {sk: idx % eff_folds for idx, sk in enumerate(unique_songs)}
    song_to_int = {sk: idx for idx, sk in enumerate(unique_songs)}
    chart_steps = [c.n_steps for c in ref_charts]
    if sum(chart_steps) == 0:
        return list(base_logits_list)

    fold_of_step = np.concatenate(
        [
            np.full(c.n_steps, song_to_fold[c.song_key], dtype=np.int64)
            for c in ref_charts
            if c.n_steps > 0
        ]
    )
    song_of_step = np.concatenate(
        [
            np.full(c.n_steps, song_to_int[c.song_key], dtype=np.int64)
            for c in ref_charts
            if c.n_steps > 0
        ]
    )
    use_w_fam = bool(cand_weighted_family_feats and cand_v3)
    fam_ctx: dict[str, Any] = {}
    x_cand, top_idx, base_lp_all, gt_k, has_gt = _build_top16_cand_features(
        ref_charts,
        base_logits_list,
        per_chart_model_logits,
        feature_charts=feature_charts,
        dataset_config=dataset_config,
        top_k=top_k,
        cand_v3=cand_v3,
        cand_regime_feats=cand_regime_feats,
        model_families=model_families,
        collect_family_ctx_out=fam_ctx if use_w_fam else None,
    )
    fold_x_fn: Callable[[int, np.ndarray], np.ndarray] | None = None
    if use_w_fam and fam_ctx:
        gt_probs_all: np.ndarray = fam_ctx["gt_probs"]
        ctx_logp: np.ndarray = fam_ctx["top_m_logp"]
        ctx_kind_lp: np.ndarray = fam_ctx["top_m_kind_lp"]
        ctx_base_lp: np.ndarray = fam_ctx["top_lp_base"]
        ctx_nk: np.ndarray = fam_ctx["cand_nk"]
        ctx_fam_groups: list[list[int]] = fam_ctx["fam_groups"]
        f_col0 = int(fam_ctx["fam_col_start"])
        f_col1 = int(fam_ctx["fam_col_end"])
        fold_w_list = [
            (
                _fit_fold_slsqp_weights(gt_probs_all[fold_of_step != f_idx])
                if np.any(fold_of_step != f_idx)
                else np.ones((gt_probs_all.shape[1],), dtype=np.float32)
                / max(1, gt_probs_all.shape[1])
            )
            for f_idx in range(eff_folds)
        ]

        def _fold_x_weighted(fold_idx: int, step_indices: np.ndarray) -> np.ndarray:
            x_sub = np.array(x_cand[step_indices], dtype=np.float32, copy=True)
            x_sub[:, :, f_col0:f_col1] = _compute_cand_v3_family_slice(
                ctx_logp[step_indices],
                ctx_kind_lp[step_indices],
                ctx_base_lp[step_indices],
                ctx_nk[step_indices],
                ctx_fam_groups,
                model_weights=fold_w_list[fold_idx],
            )
            return x_sub

        fold_x_fn = _fold_x_weighted

    n_tot = int(x_cand.shape[0])
    base_seed = int(seed)
    mlp_seeds = (base_seed, base_seed + 24, base_seed + 125)

    def _run_neural_variant(use_mlp: bool, seeds: Sequence[int]) -> np.ndarray:
        return _score_cand_stacker_variant_oof(
            x_cand,
            top_idx,
            base_lp_all,
            gt_k,
            has_gt,
            fold_of_step,
            eff_folds,
            use_mlp=use_mlp,
            seeds=seeds,
            mlp_hidden=cand_mlp_hidden,
            epochs=cand_mlp_epochs,
            use_cosine=cand_mlp_cosine,
            weight_decay=cand_mlp_weight_decay,
            fold_x_fn=fold_x_fn,
        )

    def _run_hgb_variant() -> np.ndarray:
        if eff_hgb_mode == "newton_raw":
            return _score_cand_stacker_hgb_oof(
                x_cand,
                top_idx,
                base_lp_all,
                gt_k,
                has_gt,
                fold_of_step,
                eff_folds,
                seed=base_seed,
                n_rounds=4 if cand_hgb_n_rounds is None else int(cand_hgb_n_rounds),
                max_iter=45 if cand_hgb_max_iter is None else int(cand_hgb_max_iter),
                fold_x_fn=fold_x_fn,
            )
        return _score_cand_stacker_hgb_cal_oof(
            x_cand,
            top_idx,
            base_lp_all,
            gt_k,
            has_gt,
            fold_of_step,
            song_of_step,
            eff_folds,
            hgb_mode=eff_hgb_mode,
            seed=base_seed,
            n_rounds=5 if cand_hgb_n_rounds is None else int(cand_hgb_n_rounds),
            max_iter=45 if cand_hgb_max_iter is None else int(cand_hgb_max_iter),
            fold_x_fn=fold_x_fn,
        )

    def _run_hgb_heads() -> list[np.ndarray]:
        if eff_hgb_mode == "newton_raw":
            return [
                _score_cand_stacker_hgb_oof(
                    x_cand,
                    top_idx,
                    base_lp_all,
                    gt_k,
                    has_gt,
                    fold_of_step,
                    eff_folds,
                    seed=base_seed,
                    n_rounds=4 if cand_hgb_n_rounds is None else int(cand_hgb_n_rounds),
                    max_iter=45
                    if cand_hgb_max_iter is None
                    else int(cand_hgb_max_iter),
                    fold_x_fn=fold_x_fn,
                )
            ]
        return _score_cand_stacker_hgb_cal_heads_oof(
            x_cand,
            top_idx,
            base_lp_all,
            gt_k,
            has_gt,
            fold_of_step,
            song_of_step,
            eff_folds,
            hgb_mode=eff_hgb_mode,
            seed=base_seed,
            n_rounds=5 if cand_hgb_n_rounds is None else int(cand_hgb_n_rounds),
            max_iter=45 if cand_hgb_max_iter is None else int(cand_hgb_max_iter),
            fold_x_fn=fold_x_fn,
        )

    if eff_mode == "none":
        out_lp_all = base_lp_all.copy()
    elif eff_mode == "lin":
        out_lp_all = _run_neural_variant(False, (base_seed,))
    elif eff_mode == "mlp":
        out_lp_all = _run_neural_variant(True, mlp_seeds)
    elif eff_mode == "hgb":
        if cand_slsqp_heads and eff_hgb_mode == "dual_cal":
            gt_arrows_all = np.concatenate(
                [ch.arrow_codes for ch in ref_charts if ch.n_steps > 0]
            )
            out_lp_all = _blend_oof_cand_heads_slsqp(
                _run_hgb_heads(), gt_arrows_all, fold_of_step, eff_folds
            )
        else:
            out_lp_all = _run_hgb_variant()
    elif eff_mode == "blend":
        lp_lin = _run_neural_variant(False, (base_seed,))
        lp_mlp = _run_neural_variant(True, mlp_seeds)
        if cand_slsqp_heads:
            gt_arrows_all = np.concatenate(
                [ch.arrow_codes for ch in ref_charts if ch.n_steps > 0]
            )
            out_lp_all = _blend_oof_cand_heads_slsqp(
                [lp_lin, lp_mlp], gt_arrows_all, fold_of_step, eff_folds
            )
        else:
            p_blend = 0.35 * _logits_to_probs(lp_lin) + 0.65 * _logits_to_probs(lp_mlp)
            out_lp_all = np.log(np.clip(p_blend, 1e-12, 1.0)).astype(np.float32)
    else:
        lp_lin = _run_neural_variant(False, (base_seed,))
        lp_mlp = _run_neural_variant(True, mlp_seeds)
        if cand_slsqp_heads:
            gt_arrows_all = np.concatenate(
                [ch.arrow_codes for ch in ref_charts if ch.n_steps > 0]
            )
            hgb_heads = _run_hgb_heads()
            out_lp_all = _blend_oof_cand_heads_slsqp(
                [lp_lin, lp_mlp, *hgb_heads], gt_arrows_all, fold_of_step, eff_folds
            )
            del lp_lin, lp_mlp, hgb_heads
        else:
            lp_hgb = _run_hgb_variant()
            p_blend = 0.35 * _logits_to_probs(lp_lin) + 0.65 * _logits_to_probs(lp_mlp)
            w_h = float(cand_hgb_weight)
            if cand_hgb_geo:
                lp_blend_norm = np.log(np.clip(p_blend, 1e-12, 1.0)).astype(np.float32)
                out_lp_all = (
                    (1.0 - w_h) * lp_blend_norm + w_h * _logits_to_log_probs(lp_hgb)
                ).astype(np.float32)
                del lp_blend_norm
            else:
                p_mix = (1.0 - w_h) * p_blend + w_h * _logits_to_probs(lp_hgb)
                out_lp_all = np.log(np.clip(p_mix, 1e-12, 1.0)).astype(np.float32)
                del p_mix
            del lp_lin, lp_mlp, lp_hgb, p_blend

    if cand_seq_neural:
        cand_valid_all: np.ndarray | None = None
        if apply_valid_action_mask:
            valid_parts: list[np.ndarray] = []
            v_off = 0
            k_top = int(top_idx.shape[1])
            for ch in ref_charts:
                n = ch.n_steps
                if n == 0:
                    continue
                legal_k = np.empty((n, k_top), dtype=bool)
                for t_i in range(n):
                    legal_t = hold_state.valid_action_mask(
                        ch.hold_states[t_i], is_last_step=(t_i == n - 1)
                    )
                    legal_k[t_i] = legal_t[top_idx[v_off + t_i]]
                valid_parts.append(legal_k)
                v_off += n
            assert v_off == n_tot
            cand_valid_all = np.concatenate(valid_parts, axis=0)
        step_ctx = _build_cand_seq_step_context(
            ref_charts,
            x_cand,
            per_chart_model_logits,
            model_families=model_families,
        )
        lp_seq_neural = _score_cand_seq_neural_oof(
            ref_charts,
            x_cand,
            step_ctx,
            top_idx,
            base_lp_all,
            gt_k,
            has_gt,
            fold_of_step,
            eff_folds,
            cand_valid_all=cand_valid_all,
            seed=base_seed + 131,
            epochs=int(cand_seq_epochs),
            seq_dim=int(cand_seq_dim),
            seq_device=cand_seq_device,
            fold_x_fn=fold_x_fn,
        )
        gt_arrows_all = np.concatenate(
            [ch.arrow_codes for ch in ref_charts if ch.n_steps > 0]
        )
        head_lps = (
            [base_lp_all, lp_seq_neural]
            if eff_mode == "none"
            else [base_lp_all, out_lp_all, lp_seq_neural]
        )
        out_lp_all = _blend_oof_cand_heads_slsqp(
            head_lps, gt_arrows_all, fold_of_step, eff_folds
        )
        del lp_seq_neural, step_ctx

    out_charts: list[np.ndarray] = []
    off = 0
    for ch in ref_charts:
        n = ch.n_steps
        if n == 0:
            out_charts.append(
                np.zeros((0, constants.N_ARROW_CLASSES), dtype=np.float32)
            )
            continue
        logits_c = out_lp_all[off : off + n]
        if apply_valid_action_mask:
            p_c = _apply_chart_valid_action_mask(ch, _logits_to_probs(logits_c))
            logits_c = np.log(np.clip(p_c, 1e-12, 1.0)).astype(np.float32)
        out_charts.append(logits_c)
        off += n
    assert off == n_tot
    return out_charts


def _fit_residual_mlp_module(
    x_tr_np: np.ndarray,
    w_lin: np.ndarray,
    b_lin: np.ndarray,
    *,
    y_tr_np: np.ndarray | None = None,
    logp_tr_np: np.ndarray | None = None,
    targets_np: np.ndarray | None = None,
    hidden_dim: int = 32,
    dropout: float = 0.25,
    l2_reg: float = 0.01,
    epochs: int = 60,
    seed: int = 42,
) -> _ResidualMlpMetaRouter:
    """Fit regularized zero-init residual 2-layer MLP on top of ``(w_lin, b_lin)``."""
    x_tr = torch.from_numpy(np.asarray(x_tr_np, dtype=np.float32))
    is_logp = logp_tr_np is not None
    y_t = (
        torch.from_numpy(np.asarray(y_tr_np, dtype=np.float32)).clamp(min=1e-12)
        if y_tr_np is not None
        else None
    )
    lt = (
        torch.from_numpy(np.asarray(logp_tr_np, dtype=np.float32))
        if logp_tr_np is not None
        else None
    )
    yt = (
        torch.from_numpy(np.asarray(targets_np, dtype=np.int64))
        if targets_np is not None
        else None
    )

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        mlp = _ResidualMlpMetaRouter(
            w_lin, b_lin, hidden_dim=hidden_dim, dropout=dropout
        )
        with torch.no_grad():
            lin_logits = mlp.linear_logits(x_tr)
        mlp.train()
        opt = torch.optim.AdamW(mlp.parameters(), lr=0.02, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, int(epochs)), eta_min=1e-3
        )
        eff_l2 = max(1e-4, float(l2_reg))
        for _ in range(max(1, int(epochs))):
            opt.zero_grad()
            gate = torch.softmax(lin_logits + mlp.residual_logits(x_tr), dim=-1)
            if is_logp:
                assert lt is not None and yt is not None
                mixed_logits = torch.einsum("nk,nkc->nc", gate, lt)
                nll = torch.nn.functional.cross_entropy(mixed_logits, yt)
            else:
                assert y_t is not None
                mix = torch.sum(gate * y_t, dim=-1).clamp(min=1e-12)
                nll = -torch.log(mix).mean()
            reg = eff_l2 * (mlp.fc1.weight.pow(2).mean() + mlp.fc2.weight.pow(2).mean())
            loss = nll + reg
            loss.backward()
            opt.step()
            sched.step()
    mlp.eval()
    return mlp


def _select_mlp_residual_scale_inner_cv(
    *,
    ref_charts: Sequence[datasets.SelectionChart],
    per_chart_model_logits: Sequence[Sequence[np.ndarray]],
    chart_uncal_probs: Sequence[Sequence[np.ndarray]],
    chart_feats: Sequence[np.ndarray],
    tr_idx: Sequence[int],
    prior_bias: torch.Tensor,
    l2_reg: float,
    use_sum_l2: bool,
    blend_mode: str,
    temp_scale: bool,
    mlp_hidden_dim: int,
    mlp_dropout: float,
    seed: int = 42,
    bias_l2_reg: float = 0.0,
) -> float:
    """Select residual MLP scale in ``(0.0, 0.25, 0.5, 1.0)`` by inner song CV."""
    tr_songs = sorted({ref_charts[i].song_key for i in tr_idx})
    if len(tr_songs) < 2:
        return 1.0

    in_folds = min(3, len(tr_songs))
    song_to_fold = {sk: idx % in_folds for idx, sk in enumerate(tr_songs)}
    n_models = int(prior_bias.shape[0])
    oof_lin: list[torch.Tensor] = []
    oof_res: list[torch.Tensor] = []
    oof_y_prob: list[np.ndarray] = []
    oof_logp: list[np.ndarray] = []
    oof_targets: list[np.ndarray] = []

    for in_f in range(in_folds):
        in_tr = [i for i in tr_idx if song_to_fold[ref_charts[i].song_key] != in_f]
        in_va = [i for i in tr_idx if song_to_fold[ref_charts[i].song_key] == in_f]
        if not in_tr or not in_va:
            continue
        in_temps = (
            _fit_fold_temperatures(ref_charts, per_chart_model_logits, in_tr, n_models)
            if (blend_mode == "logits" or temp_scale)
            else [1.0] * n_models
        )
        x_in = np.concatenate([chart_feats[i] for i in in_tr], axis=0)
        mean_in = x_in.mean(axis=0, keepdims=True)
        std_in = np.maximum(x_in.std(axis=0, keepdims=True), 1e-6)
        x_in_s = (x_in - mean_in) / std_in

        if blend_mode == "logits":
            in_logp = _collect_fold_logp_inputs(per_chart_model_logits, in_tr, in_temps)
            in_tgt = np.concatenate([ref_charts[i].arrow_codes for i in in_tr], axis=0)
            w_in, b_in = _fit_fold_logp_linear_meta_router(
                x_in_s, in_logp, in_tgt, prior_bias, l2_reg, bias_l2_reg=bias_l2_reg
            )
            mlp_in = _fit_residual_mlp_module(
                x_in_s,
                w_in,
                b_in,
                logp_tr_np=in_logp,
                targets_np=in_tgt,
                hidden_dim=mlp_hidden_dim,
                dropout=mlp_dropout,
                l2_reg=l2_reg,
                epochs=45,
                seed=seed + in_f,
            )
            oof_logp.append(
                _collect_fold_logp_inputs(per_chart_model_logits, in_va, in_temps)
            )
            oof_targets.append(
                np.concatenate([ref_charts[i].arrow_codes for i in in_va], axis=0)
            )
        else:
            in_yp = _collect_fold_prob_targets(
                ref_charts,
                per_chart_model_logits,
                chart_uncal_probs,
                in_tr,
                in_temps if temp_scale else None,
            )
            w_in, b_in = _fit_fold_linear_meta_router(
                x_in_s,
                in_yp,
                prior_bias,
                l2_reg,
                use_sum_l2=use_sum_l2,
                bias_l2_reg=bias_l2_reg,
            )
            mlp_in = _fit_residual_mlp_module(
                x_in_s,
                w_in,
                b_in,
                y_tr_np=in_yp,
                hidden_dim=mlp_hidden_dim,
                dropout=mlp_dropout,
                l2_reg=l2_reg,
                epochs=45,
                seed=seed + in_f,
            )
            oof_y_prob.append(
                _collect_fold_prob_targets(
                    ref_charts,
                    per_chart_model_logits,
                    chart_uncal_probs,
                    in_va,
                    in_temps if temp_scale else None,
                )
            )

        x_va_s = np.concatenate(
            [(chart_feats[i] - mean_in) / std_in for i in in_va], axis=0
        )
        with torch.no_grad():
            xt_va = torch.from_numpy(x_va_s.astype(np.float32))
            oof_lin.append(mlp_in.linear_logits(xt_va))
            oof_res.append(mlp_in.residual_logits(xt_va))

    if not oof_lin:
        return 1.0
    lin_all = torch.cat(oof_lin, dim=0)
    res_all = torch.cat(oof_res, dim=0)
    best_scale = 0.0
    best_nll = float("inf")
    with torch.no_grad():
        if blend_mode == "logits":
            lt_all = torch.from_numpy(np.concatenate(oof_logp, axis=0))
            yt_all = torch.from_numpy(np.concatenate(oof_targets, axis=0)).to(
                torch.long
            )
            for s in _MLP_RESIDUAL_SCALES:
                gate = torch.softmax(lin_all + float(s) * res_all, dim=-1)
                mixed = torch.einsum("nk,nkc->nc", gate, lt_all)
                nll = float(torch.nn.functional.cross_entropy(mixed, yt_all).item())
                if nll < best_nll - 1e-9:
                    best_nll = nll
                    best_scale = float(s)
        else:
            yp_all = torch.from_numpy(np.concatenate(oof_y_prob, axis=0)).clamp(
                min=1e-12
            )
            for s in _MLP_RESIDUAL_SCALES:
                gate = torch.softmax(lin_all + float(s) * res_all, dim=-1)
                mix = torch.sum(gate * yp_all, dim=-1).clamp(min=1e-12)
                nll = float((-torch.log(mix).mean()).item())
                if nll < best_nll - 1e-9:
                    best_nll = nll
                    best_scale = float(s)
    return best_scale


def _fit_fold_temperatures(
    ref_charts: Sequence[datasets.SelectionChart],
    per_chart_model_logits: Sequence[Sequence[np.ndarray]],
    tr_idx: Sequence[int],
    n_models: int,
) -> list[float]:
    """Fit per-model scalar temperatures strictly on ``tr_idx`` steps."""
    tr_targets = np.concatenate([ref_charts[i].arrow_codes for i in tr_idx], axis=0)
    return [
        _fit_temperature_scalar(
            np.concatenate([per_chart_model_logits[i][m_i] for i in tr_idx], axis=0),
            tr_targets,
        )
        for m_i in range(n_models)
    ]


def _collect_fold_prob_targets(
    ref_charts: Sequence[datasets.SelectionChart],
    per_chart_model_logits: Sequence[Sequence[np.ndarray]],
    chart_uncal_probs: Sequence[Sequence[np.ndarray]],
    tr_idx: Sequence[int],
    temps: Sequence[float] | None,
) -> np.ndarray:
    """Collect target-class model probabilities ``(N_tr, M)`` across ``tr_idx``."""
    rows: list[np.ndarray] = []
    for i in tr_idx:
        step_idx = np.arange(ref_charts[i].n_steps, dtype=np.int64)
        codes = ref_charts[i].arrow_codes
        p_chart = (
            [
                _logits_to_probs(per_chart_model_logits[i][m_i] / temps[m_i])
                for m_i in range(len(temps))
            ]
            if temps is not None
            else chart_uncal_probs[i]
        )
        rows.append(
            np.stack([p[step_idx, codes] for p in p_chart], axis=-1).astype(np.float32)
        )
    return np.concatenate(rows, axis=0)


def _collect_fold_logp_inputs(
    per_chart_model_logits: Sequence[Sequence[np.ndarray]],
    tr_idx: Sequence[int],
    temps: Sequence[float],
) -> np.ndarray:
    """Collect temperature-scaled log-probs ``(N_tr, M, 256)`` across ``tr_idx``."""
    return np.concatenate(
        [
            np.stack(
                [
                    _logits_to_log_probs(per_chart_model_logits[i][m_i] / temps[m_i])
                    for m_i in range(len(temps))
                ],
                axis=1,
            )
            for i in tr_idx
        ],
        axis=0,
    )


def _fit_hybrid_alpha_t(
    p_prob_tr: np.ndarray,
    p_logp_tr: np.ndarray,
    y_tr: np.ndarray,
) -> tuple[float, float]:
    """Grid-search ``(alpha_logp in [0, 1], T_ens in [0.85, 1.15])`` on NLL."""
    lp1 = torch.from_numpy(np.log(np.clip(p_prob_tr, 1e-12, 1.0)).astype(np.float32))
    lp2 = torch.from_numpy(np.log(np.clip(p_logp_tr, 1e-12, 1.0)).astype(np.float32))
    yt = torch.from_numpy(y_tr.astype(np.int64))
    best_nll = float("inf")
    best_a, best_t = 0.0, 1.0
    with torch.no_grad():
        for a in np.linspace(0.0, 1.0, 11):
            a_f = float(a)
            mix_lp = lp1 if a_f == 0.0 else (1.0 - a_f) * lp1 + a_f * lp2
            for t in np.linspace(0.86, 1.14, 15):
                t_f = float(t)
                nll = float(torch.nn.functional.cross_entropy(mix_lp / t_f, yt).item())
                if nll < best_nll:
                    best_nll = nll
                    best_a, best_t = a_f, t_f
        fine_a = np.clip(np.linspace(best_a - 0.1, best_a + 0.1, 9), 0.0, 1.0)
        fine_t = np.clip(np.linspace(best_t - 0.02, best_t + 0.02, 9), 0.85, 1.15)
        for a in fine_a:
            a_f = float(a)
            mix_lp = lp1 if a_f == 0.0 else (1.0 - a_f) * lp1 + a_f * lp2
            for t in fine_t:
                t_f = float(t)
                nll = float(torch.nn.functional.cross_entropy(mix_lp / t_f, yt).item())
                if nll < best_nll:
                    best_nll = nll
                    best_a, best_t = a_f, t_f
    return best_a, best_t


def _fit_fold_gate_model(
    *,
    ref_charts: Sequence[datasets.SelectionChart],
    per_chart_model_logits: Sequence[Sequence[np.ndarray]],
    chart_uncal_probs: Sequence[Sequence[np.ndarray]],
    chart_feats: Sequence[np.ndarray],
    tr_idx: Sequence[int],
    x_tr_scaled: np.ndarray,
    prior_bias: torch.Tensor,
    l2_reg: float,
    use_sum_l2: bool,
    blend_mode: str,
    temp_scale: bool,
    temps: Sequence[float],
    use_mlp: bool = False,
    mlp_hidden_dim: int = 32,
    mlp_dropout: float = 0.25,
    mlp_residual_scale: float | None = None,
    seed: int = 42,
    note_kind: bool = False,
    tr_targets: np.ndarray | None = None,
    y_tr_prob: np.ndarray | None = None,
    tr_logp: np.ndarray | None = None,
    bias_l2_reg: float = 0.0,
) -> _FoldGateModel:
    """Fit one fold's linear or zero-init residual-MLP meta-router gate."""
    theta_nk: np.ndarray | None = None
    nk_bias: np.ndarray | None = None
    if blend_mode == "logits":
        logp_arr = (
            _collect_fold_logp_inputs(per_chart_model_logits, tr_idx, temps)
            if tr_logp is None
            else tr_logp
        )
        tgt_arr = (
            np.concatenate([ref_charts[i].arrow_codes for i in tr_idx], axis=0)
            if tr_targets is None
            else tr_targets
        )
        if note_kind:
            w_np, b_np, theta_nk, nk_bias = _fit_fold_logp_note_kind_meta_router(
                x_tr_scaled,
                logp_arr,
                tgt_arr,
                prior_bias,
                l2_reg,
                bias_l2_reg=bias_l2_reg,
            )
        else:
            w_np, b_np = _fit_fold_logp_linear_meta_router(
                x_tr_scaled,
                logp_arr,
                tgt_arr,
                prior_bias,
                l2_reg,
                bias_l2_reg=bias_l2_reg,
            )
        y_arr: np.ndarray | None = None
    else:
        y_arr = (
            _collect_fold_prob_targets(
                ref_charts,
                per_chart_model_logits,
                chart_uncal_probs,
                tr_idx,
                temps if temp_scale else None,
            )
            if y_tr_prob is None
            else y_tr_prob
        )
        if note_kind:
            _, y_kind_arr, kind_mass_arr = _collect_fold_note_kind_prob_stats(
                ref_charts,
                per_chart_model_logits,
                chart_uncal_probs,
                tr_idx,
                temps if temp_scale else None,
            )
            w_np, b_np, theta_nk = _fit_fold_prob_note_kind_meta_router(
                x_tr_scaled,
                y_arr,
                y_kind_arr,
                kind_mass_arr,
                prior_bias,
                l2_reg,
                use_sum_l2=use_sum_l2,
                bias_l2_reg=bias_l2_reg,
            )
        else:
            w_np, b_np = _fit_fold_linear_meta_router(
                x_tr_scaled,
                y_arr,
                prior_bias,
                l2_reg,
                use_sum_l2=use_sum_l2,
                bias_l2_reg=bias_l2_reg,
            )
        logp_arr = None
        tgt_arr = None

    if not use_mlp:
        return _FoldGateModel(
            w=w_np,
            b=b_np,
            mlp=None,
            residual_scale=0.0,
            theta_nk=theta_nk,
            nk_bias=nk_bias,
        )

    res_scale = (
        float(mlp_residual_scale)
        if mlp_residual_scale is not None
        else _select_mlp_residual_scale_inner_cv(
            ref_charts=ref_charts,
            per_chart_model_logits=per_chart_model_logits,
            chart_uncal_probs=chart_uncal_probs,
            chart_feats=chart_feats,
            tr_idx=tr_idx,
            prior_bias=prior_bias,
            l2_reg=l2_reg,
            use_sum_l2=use_sum_l2,
            blend_mode=blend_mode,
            temp_scale=temp_scale,
            mlp_hidden_dim=mlp_hidden_dim,
            mlp_dropout=mlp_dropout,
            seed=seed,
            bias_l2_reg=bias_l2_reg,
        )
    )
    if res_scale == 0.0:
        return _FoldGateModel(
            w=w_np,
            b=b_np,
            mlp=None,
            residual_scale=0.0,
            theta_nk=theta_nk,
            nk_bias=nk_bias,
        )

    mlp = _fit_residual_mlp_module(
        x_tr_scaled,
        w_np,
        b_np,
        y_tr_np=y_arr,
        logp_tr_np=logp_arr,
        targets_np=tgt_arr,
        hidden_dim=mlp_hidden_dim,
        dropout=mlp_dropout,
        l2_reg=l2_reg,
        epochs=60,
        seed=seed,
    )
    return _FoldGateModel(
        w=w_np,
        b=b_np,
        mlp=mlp,
        residual_scale=res_scale,
        theta_nk=theta_nk,
        nk_bias=nk_bias,
    )


def _eval_hybrid_meta_router_fold(
    ref_charts: Sequence[datasets.SelectionChart],
    per_chart_model_logits: Sequence[Sequence[np.ndarray]],
    chart_uncal_probs: Sequence[Sequence[np.ndarray]],
    chart_feats: Sequence[np.ndarray],
    tr_idx: Sequence[int],
    va_idx: Sequence[int],
    prior_bias: torch.Tensor,
    l2_reg: float,
    rich_features: bool,
    *,
    mlp: bool = False,
    mlp_hidden_dim: int = 32,
    mlp_dropout: float = 0.25,
    mlp_residual_scale: float | None = None,
    seed: int = 42,
    note_kind: bool = False,
    prob_temp_alpha: float = 0.0,
    bias_l2_reg: float = 0.0,
) -> tuple[dict[int, np.ndarray], list[float], dict[str, float]]:
    """Run one outer fold of Hybrid Prob + Calibrated-LogP + inner-CV T_ens."""
    n_models = int(prior_bias.shape[0])
    temps = _fit_fold_temperatures(ref_charts, per_chart_model_logits, tr_idx, n_models)
    eff_prob_alpha = float(prob_temp_alpha)
    prob_temps = (
        [1.0 + eff_prob_alpha * (float(t_m) - 1.0) for t_m in temps]
        if eff_prob_alpha > 0.0
        else None
    )

    x_tr_np = np.concatenate([chart_feats[i] for i in tr_idx], axis=0)
    mean = x_tr_np.mean(axis=0, keepdims=True)
    std = np.maximum(x_tr_np.std(axis=0, keepdims=True), 1e-6)
    x_tr_scaled = (x_tr_np - mean) / std
    tr_targets = np.concatenate([ref_charts[i].arrow_codes for i in tr_idx], axis=0)

    y_tr_prob = _collect_fold_prob_targets(
        ref_charts, per_chart_model_logits, chart_uncal_probs, tr_idx, prob_temps
    )
    gate_model_p = _fit_fold_gate_model(
        ref_charts=ref_charts,
        per_chart_model_logits=per_chart_model_logits,
        chart_uncal_probs=chart_uncal_probs,
        chart_feats=chart_feats,
        tr_idx=tr_idx,
        x_tr_scaled=x_tr_scaled,
        prior_bias=prior_bias,
        l2_reg=l2_reg,
        use_sum_l2=bool(rich_features),
        blend_mode="probs",
        temp_scale=prob_temps is not None,
        temps=prob_temps if prob_temps is not None else [1.0] * n_models,
        use_mlp=mlp,
        mlp_hidden_dim=mlp_hidden_dim,
        mlp_dropout=mlp_dropout,
        mlp_residual_scale=mlp_residual_scale,
        seed=seed,
        note_kind=note_kind,
        y_tr_prob=y_tr_prob,
        bias_l2_reg=bias_l2_reg,
    )
    tr_logp = _collect_fold_logp_inputs(per_chart_model_logits, tr_idx, temps)
    gate_model_l = _fit_fold_gate_model(
        ref_charts=ref_charts,
        per_chart_model_logits=per_chart_model_logits,
        chart_uncal_probs=chart_uncal_probs,
        chart_feats=chart_feats,
        tr_idx=tr_idx,
        x_tr_scaled=x_tr_scaled,
        prior_bias=prior_bias,
        l2_reg=l2_reg,
        use_sum_l2=bool(rich_features),
        blend_mode="logits",
        temp_scale=True,
        temps=temps,
        use_mlp=mlp,
        mlp_hidden_dim=mlp_hidden_dim,
        mlp_dropout=mlp_dropout,
        mlp_residual_scale=mlp_residual_scale,
        seed=seed + 100,
        note_kind=note_kind,
        tr_targets=tr_targets,
        tr_logp=tr_logp,
        bias_l2_reg=bias_l2_reg,
    )

    tr_songs = sorted({ref_charts[i].song_key for i in tr_idx})
    in_prob_by_chart: dict[int, np.ndarray] = {}
    in_logp_by_chart: dict[int, np.ndarray] = {}
    if len(tr_songs) >= 2:
        in_folds = min(4, len(tr_songs))
        in_song_to_fold = {sk: idx % in_folds for idx, sk in enumerate(tr_songs)}
        for in_f in range(in_folds):
            in_tr = [
                i for i in tr_idx if in_song_to_fold[ref_charts[i].song_key] != in_f
            ]
            in_va = [
                i for i in tr_idx if in_song_to_fold[ref_charts[i].song_key] == in_f
            ]
            in_temps = _fit_fold_temperatures(
                ref_charts, per_chart_model_logits, in_tr, n_models
            )
            in_x = np.concatenate([chart_feats[i] for i in in_tr], axis=0)
            in_mean = in_x.mean(axis=0, keepdims=True)
            in_std = np.maximum(in_x.std(axis=0, keepdims=True), 1e-6)
            in_x_scaled = (in_x - in_mean) / in_std
            in_targets = np.concatenate(
                [ref_charts[i].arrow_codes for i in in_tr], axis=0
            )
            in_prob_temps = (
                [1.0 + eff_prob_alpha * (float(t_m) - 1.0) for t_m in in_temps]
                if eff_prob_alpha > 0.0
                else None
            )
            in_y_prob = _collect_fold_prob_targets(
                ref_charts,
                per_chart_model_logits,
                chart_uncal_probs,
                in_tr,
                in_prob_temps,
            )
            in_gate_p = _fit_fold_gate_model(
                ref_charts=ref_charts,
                per_chart_model_logits=per_chart_model_logits,
                chart_uncal_probs=chart_uncal_probs,
                chart_feats=chart_feats,
                tr_idx=in_tr,
                x_tr_scaled=in_x_scaled,
                prior_bias=prior_bias,
                l2_reg=l2_reg,
                use_sum_l2=bool(rich_features),
                blend_mode="probs",
                temp_scale=in_prob_temps is not None,
                temps=in_prob_temps if in_prob_temps is not None else [1.0] * n_models,
                use_mlp=mlp,
                mlp_hidden_dim=mlp_hidden_dim,
                mlp_dropout=mlp_dropout,
                mlp_residual_scale=(
                    gate_model_p.residual_scale
                    if mlp_residual_scale is None
                    else mlp_residual_scale
                ),
                seed=seed + in_f + 1,
                note_kind=note_kind,
                y_tr_prob=in_y_prob,
                bias_l2_reg=bias_l2_reg,
            )
            in_logp = _collect_fold_logp_inputs(per_chart_model_logits, in_tr, in_temps)
            in_gate_l = _fit_fold_gate_model(
                ref_charts=ref_charts,
                per_chart_model_logits=per_chart_model_logits,
                chart_uncal_probs=chart_uncal_probs,
                chart_feats=chart_feats,
                tr_idx=in_tr,
                x_tr_scaled=in_x_scaled,
                prior_bias=prior_bias,
                l2_reg=l2_reg,
                use_sum_l2=bool(rich_features),
                blend_mode="logits",
                temp_scale=True,
                temps=in_temps,
                use_mlp=mlp,
                mlp_hidden_dim=mlp_hidden_dim,
                mlp_dropout=mlp_dropout,
                mlp_residual_scale=(
                    gate_model_l.residual_scale
                    if mlp_residual_scale is None
                    else mlp_residual_scale
                ),
                seed=seed + in_f + 101,
                note_kind=note_kind,
                tr_targets=in_targets,
                tr_logp=in_logp,
                bias_l2_reg=bias_l2_reg,
            )
            for ci in in_va:
                xv = (chart_feats[ci] - in_mean) / in_std
                lp_p_c = _apply_fold_gate_to_chart(
                    xv,
                    in_gate_p,
                    per_chart_model_logits[ci],
                    chart_uncal_probs[ci],
                    blend_mode="probs",
                    temps=in_prob_temps,
                )
                lp_l_c = _apply_fold_gate_to_chart(
                    xv,
                    in_gate_l,
                    per_chart_model_logits[ci],
                    chart_uncal_probs[ci],
                    blend_mode="logits",
                    temps=in_temps,
                )
                in_prob_by_chart[ci] = _logits_to_probs(lp_p_c)
                in_logp_by_chart[ci] = _logits_to_probs(lp_l_c)
    else:
        for ci in tr_idx:
            xv = (chart_feats[ci] - mean) / std
            lp_p_c = _apply_fold_gate_to_chart(
                xv,
                gate_model_p,
                per_chart_model_logits[ci],
                chart_uncal_probs[ci],
                blend_mode="probs",
                temps=prob_temps,
            )
            lp_l_c = _apply_fold_gate_to_chart(
                xv,
                gate_model_l,
                per_chart_model_logits[ci],
                chart_uncal_probs[ci],
                blend_mode="logits",
                temps=temps,
            )
            in_prob_by_chart[ci] = _logits_to_probs(lp_p_c)
            in_logp_by_chart[ci] = _logits_to_probs(lp_l_c)

    in_prob_all = np.concatenate([in_prob_by_chart[i] for i in tr_idx], axis=0)
    in_logp_all = np.concatenate([in_logp_by_chart[i] for i in tr_idx], axis=0)
    alpha_logp, t_ens = _fit_hybrid_alpha_t(in_prob_all, in_logp_all, tr_targets)

    va_out: dict[int, np.ndarray] = {}
    for ci in va_idx:
        x_va = (chart_feats[ci] - mean) / std
        lp_p = _apply_fold_gate_to_chart(
            x_va,
            gate_model_p,
            per_chart_model_logits[ci],
            chart_uncal_probs[ci],
            blend_mode="probs",
            temps=prob_temps,
        )
        lp_l = _logits_to_log_probs(
            _apply_fold_gate_to_chart(
                x_va,
                gate_model_l,
                per_chart_model_logits[ci],
                chart_uncal_probs[ci],
                blend_mode="logits",
                temps=temps,
            )
        )
        va_out[ci] = (((1.0 - alpha_logp) * lp_p + alpha_logp * lp_l) / t_ens).astype(
            np.float32
        )

    hybrid_meta: dict[str, float] = {
        "alpha_logp": round(alpha_logp, 4),
        "t_ens": round(t_ens, 4),
    }
    if mlp:
        hybrid_meta["mlp_scale_prob"] = round(gate_model_p.residual_scale, 4)
        hybrid_meta["mlp_scale_logp"] = round(gate_model_l.residual_scale, 4)
    return (
        va_out,
        [round(t_val, 4) for t_val in temps],
        hybrid_meta,
    )


def _eval_single_oof_fold(
    *,
    ref_charts: Sequence[datasets.SelectionChart],
    per_chart_model_logits: Sequence[Sequence[np.ndarray]],
    chart_uncal_probs: Sequence[Sequence[np.ndarray]],
    chart_feats: Sequence[np.ndarray],
    tr_idx: Sequence[int],
    va_idx: Sequence[int],
    prior_bias: torch.Tensor,
    l2_reg: float,
    bias_l2_reg: float,
    slsqp_prior: bool,
    blend_mode: str,
    rich_features: bool,
    temp_scale: bool,
    hybrid: bool,
    mlp: bool,
    mlp_hidden_dim: int,
    mlp_dropout: float,
    mlp_residual_scale: float | None,
    seed: int,
    note_kind: bool,
    eff_prob_alpha: float,
    oof_temperature: bool,
) -> tuple[
    dict[int, np.ndarray],
    list[float],
    dict[str, float] | None,
    float | None,
    float | None,
]:
    """Run one song-grouped outer fold for direct or family-collapsed meta-routing."""
    n_models = int(prior_bias.shape[0])
    if slsqp_prior and n_models > 1:
        y_tr_uncal = _collect_fold_prob_targets(
            ref_charts, per_chart_model_logits, chart_uncal_probs, tr_idx, None
        )
        w_fold = _fit_fold_slsqp_weights(y_tr_uncal)
        eff_prior_bias = torch.log(
            torch.tensor(w_fold, dtype=torch.float32).clamp(min=1e-4)
        )
    else:
        eff_prior_bias = prior_bias

    if hybrid:
        va_out, f_temps, h_par = _eval_hybrid_meta_router_fold(
            ref_charts,
            per_chart_model_logits,
            chart_uncal_probs,
            chart_feats,
            tr_idx,
            va_idx,
            eff_prior_bias,
            l2_reg,
            rich_features,
            mlp=mlp,
            mlp_hidden_dim=mlp_hidden_dim,
            mlp_dropout=mlp_dropout,
            mlp_residual_scale=mlp_residual_scale,
            seed=seed,
            note_kind=note_kind,
            prob_temp_alpha=eff_prob_alpha,
            bias_l2_reg=bias_l2_reg,
        )
        return va_out, f_temps, h_par, None, None

    eff_temp_scale = bool(
        temp_scale or (eff_prob_alpha > 0.0 and blend_mode == "probs")
    )
    if eff_temp_scale:
        raw_temps = _fit_fold_temperatures(
            ref_charts, per_chart_model_logits, tr_idx, n_models
        )
        if blend_mode == "probs" and eff_prob_alpha > 0.0 and not temp_scale:
            temps = [1.0 + eff_prob_alpha * (float(t_m) - 1.0) for t_m in raw_temps]
        else:
            temps = raw_temps
        f_temps = [round(t_val, 4) for t_val in temps]
    else:
        temps = [1.0] * n_models
        f_temps = []

    x_tr_np = np.concatenate([chart_feats[i] for i in tr_idx], axis=0)
    mean = x_tr_np.mean(axis=0, keepdims=True)
    std = np.maximum(x_tr_np.std(axis=0, keepdims=True), 1e-6)
    x_tr_scaled = (x_tr_np - mean) / std

    gate_model = _fit_fold_gate_model(
        ref_charts=ref_charts,
        per_chart_model_logits=per_chart_model_logits,
        chart_uncal_probs=chart_uncal_probs,
        chart_feats=chart_feats,
        tr_idx=tr_idx,
        x_tr_scaled=x_tr_scaled,
        prior_bias=eff_prior_bias,
        l2_reg=l2_reg,
        use_sum_l2=bool(rich_features),
        blend_mode=blend_mode,
        temp_scale=eff_temp_scale,
        temps=temps,
        use_mlp=mlp,
        mlp_hidden_dim=mlp_hidden_dim,
        mlp_dropout=mlp_dropout,
        mlp_residual_scale=mlp_residual_scale,
        seed=seed,
        note_kind=note_kind,
        bias_l2_reg=bias_l2_reg,
    )
    f_mlp_scale = round(gate_model.residual_scale, 4) if mlp else None

    eff_gate_temps = temps if (eff_temp_scale or blend_mode == "logits") else None
    t_out = 1.0
    f_oof_temp: float | None = None
    if oof_temperature:
        tr_raw_logits = np.concatenate(
            [
                _apply_fold_gate_to_chart(
                    (chart_feats[ci] - mean) / std,
                    gate_model,
                    per_chart_model_logits[ci],
                    chart_uncal_probs[ci],
                    blend_mode=blend_mode,
                    temps=eff_gate_temps,
                )
                for ci in tr_idx
            ],
            axis=0,
        )
        tr_targets_arr = np.concatenate(
            [ref_charts[ci].arrow_codes for ci in tr_idx], axis=0
        )
        t_out = _fit_temperature_scalar(tr_raw_logits, tr_targets_arr)
        f_oof_temp = round(t_out, 4)

    va_out = {}
    for ci in va_idx:
        ci_logits = _apply_fold_gate_to_chart(
            (chart_feats[ci] - mean) / std,
            gate_model,
            per_chart_model_logits[ci],
            chart_uncal_probs[ci],
            blend_mode=blend_mode,
            temps=eff_gate_temps,
        )
        va_out[ci] = (
            (ci_logits / t_out).astype(np.float32) if oof_temperature else ci_logits
        )
    return va_out, f_temps, None, f_mlp_scale, f_oof_temp


def _build_hierarchical_family_fold_inputs(
    *,
    ref_charts: Sequence[datasets.SelectionChart],
    f_charts: Sequence[datasets.SelectionChart],
    per_chart_model_logits: Sequence[Sequence[np.ndarray]],
    chart_uncal_probs: Sequence[Sequence[np.ndarray]],
    tr_idx: Sequence[int],
    va_idx: Sequence[int],
    fam_names: Sequence[str],
    fam_groups: Sequence[Sequence[int]],
    prior_weights: Sequence[float],
    collapse_mode: str,
    rich_features: bool,
    dataset_config: config.SelectionDatasetConfig | None,
) -> tuple[
    list[list[np.ndarray]],
    list[list[np.ndarray]],
    list[np.ndarray],
    torch.Tensor,
    dict[str, list[float]],
]:
    """Fit fold-local intra-family SLSQP weights and collapse M models to F families."""
    w_fam_map: dict[str, list[float]] = {}
    w_fam_vecs: list[list[float]] = []
    for fam_name, grp in zip(fam_names, fam_groups, strict=True):
        if len(grp) <= 1:
            w_arr = np.ones((len(grp),), dtype=np.float32)
        else:
            rows_f = []
            for ci in tr_idx:
                ch = ref_charts[ci]
                r_idx = np.arange(ch.n_steps)
                cols_f = [
                    chart_uncal_probs[ci][m_i][r_idx, ch.arrow_codes] for m_i in grp
                ]
                rows_f.append(np.stack(cols_f, axis=1).astype(np.float32))
            w_arr = _fit_fold_slsqp_weights(np.concatenate(rows_f, axis=0))
        w_list = [float(x) for x in w_arr]
        w_fam_vecs.append(w_list)
        w_fam_map[str(fam_name)] = [round(x, 6) for x in w_list]

    n_all = len(ref_charts)
    fam_logits: list[list[np.ndarray]] = [[] for _ in range(n_all)]
    fam_probs: list[list[np.ndarray]] = [[] for _ in range(n_all)]
    fam_feats: list[np.ndarray] = [
        np.zeros((0, 0), dtype=np.float32) for _ in range(n_all)
    ]
    active_indices = list(tr_idx) + list(va_idx)
    for ci in active_indices:
        m_logits_ci = per_chart_model_logits[ci]
        f_logs = [
            blend_logits(
                [m_logits_ci[m_i] for m_i in grp],
                w_list,
                mode=collapse_mode,
            )
            for grp, w_list in zip(fam_groups, w_fam_vecs, strict=True)
        ]
        f_probs = [_logits_to_probs(arr) for arr in f_logs]
        fam_logits[ci] = f_logs
        fam_probs[ci] = f_probs
        fam_feats[ci] = _build_meta_router_features(
            f_charts[ci],
            f_probs,
            rich_features=rich_features,
            dataset_config=dataset_config,
        )

    fam_prior_w = [
        max(1e-6, sum(float(prior_weights[m_i]) for m_i in grp)) for grp in fam_groups
    ]
    fam_prior_bias = torch.log(torch.tensor(fam_prior_w, dtype=torch.float32))
    return fam_logits, fam_probs, fam_feats, fam_prior_bias, w_fam_map


def evaluate_oof_meta_router(
    ref_charts: Sequence[datasets.SelectionChart],
    per_chart_model_logits: Sequence[Sequence[np.ndarray]],
    prior_weights: Sequence[float],
    *,
    n_folds: int = 5,
    l2_reg: float = 0.01,
    blend_mode: str = "probs",
    rich_features: bool = False,
    temp_scale: bool = False,
    hybrid: bool = False,
    mlp: bool = False,
    mlp_hidden_dim: int = 32,
    mlp_dropout: float = 0.25,
    mlp_residual_scale: float | None = None,
    seed: int = 42,
    feature_charts: Sequence[datasets.SelectionChart] | None = None,
    dataset_config: config.SelectionDatasetConfig | None = None,
    note_kind: bool = False,
    cal_prob: bool = False,
    prob_temp_alpha: float = 0.0,
    apply_valid_action_mask: bool = False,
    knn_cache_lam: float = 0.0,
    knn_k: int = 16,
    knn_temp: float = 0.05,
    oof_temperature: bool = False,
    oof_causal_song_cal: bool = False,
    top16_cand_stacker: str = "none",
    top16_cand_v3: bool = False,
    cand_weighted_family_feats: bool = False,
    top16_cand_mlp_hidden: int = 32,
    top16_cand_mlp_epochs: int = 12,
    top16_cand_mlp_cosine: bool = False,
    top16_cand_hgb_mode: str = "newton_raw",
    top16_cand_hgb_weight: float = 0.20,
    top16_cand_hgb_geo: bool = False,
    top16_cand_regime_feats: bool = False,
    top16_cand_slsqp_heads: bool = False,
    top16_cand_seq_neural: bool = False,
    top16_cand_seq_epochs: int = 30,
    top16_cand_seq_dim: int = 64,
    top16_cand_seq_device: str = "auto",
    model_families: Sequence[str] | None = None,
    slsqp_prior: bool = False,
    bias_l2_reg: float = 0.0,
    hierarchical_families: bool = False,
    hier_blend: float = 1.0,
) -> dict[str, Any]:
    """Evaluate a song-grouped OOF soft meta-router over model logits.

    Strictly groups folds by ``chart.song_key`` with zero song overlap between
    train and validation folds, standardizes features on train-fold statistics
    only, optionally fits per-model scalar temperatures ``1/T_m`` on train-fold
    logits only, and fits a regularized softmax linear gate initialized at
    ``log(prior_weights)``. When ``mlp=True``, extends the linear gate with a
    zero-init-output regularized residual 2-layer MLP tuned via inner song CV.
    When ``hybrid=True``, combines the uncalibrated ``probs`` router and
    calibrated ``logp`` router with inner song-grouped CV tuning of
    ``(alpha_logp, T_ens)``.

    Args:
        ref_charts: Reference charts aligned with ``per_chart_model_logits``.
        per_chart_model_logits: Per-chart sequence of ``(N, 256)`` logits per model.
        prior_weights: Normalized static ensemble weights used as gate bias init.
        n_folds: Target number of song-grouped folds (capped to unique songs).
        l2_reg: L2 regularization weight on linear/MLP gate coefficients.
        blend_mode: ``"probs"`` (arithmetic probability mix) or ``"logits"``
            (geometric log-probability mix).
        rich_features: Use extended causal Klein-4 invariant step features.
        temp_scale: Fit per-model temperature scalars ``T_m`` strictly inside
            each training fold before computing blended probs/log-probs.
        hybrid: Blend uncalibrated ``probs`` + calibrated ``logp`` routers via
            inner song-grouped CV ``(alpha_logp, T_ens)``.
        mlp: Extend linear gating head with a zero-init regularized residual
            2-layer GELU+Dropout MLP.
        mlp_hidden_dim: Hidden layer width of the residual MLP branch.
        mlp_dropout: Dropout rate inside the residual MLP branch.
        mlp_residual_scale: Optional fixed residual scaling factor (``0.0``
            gives exact linear parity; ``None`` selects via inner song CV).
        seed: Deterministic seed used for residual MLP training.
        feature_charts: Optional aligned charts carrying cached audio/motif
            data when computing ``rich_features``.
        dataset_config: Optional dataset config for ``rich_features`` radii and
            motif parameters.

    Returns:
        Report dict with ``micro``, ``macro``, ``by_difficulty``, ``n_folds``,
        ``n_songs``, ``l2_reg``, ``blend_mode``, ``rich_features``,
        ``temp_scale``, ``hybrid``, ``mlp``, and optional fold diagnostics.

    Raises:
        ValueError: If fewer than 2 unique songs exist, ``blend_mode`` is
            invalid, or inputs are mismatched.
    """
    if blend_mode not in VALID_BLEND_MODES:
        raise ValueError(
            f"blend_mode must be one of {VALID_BLEND_MODES}, got {blend_mode!r}"
        )
    if not 0.0 <= float(prob_temp_alpha) <= 1.0:
        raise ValueError(f"prob_temp_alpha must be in [0, 1], got {prob_temp_alpha}")
    if float(bias_l2_reg) < 0.0:
        raise ValueError(f"bias_l2_reg must be >= 0, got {bias_l2_reg}")
    if not 0.0 <= float(hier_blend) <= 1.0:
        raise ValueError(f"hier_blend must be in [0, 1], got {hier_blend}")
    eff_prob_alpha = float(prob_temp_alpha)
    if cal_prob and eff_prob_alpha == 0.0:
        eff_prob_alpha = 1.0
    if len(ref_charts) != len(per_chart_model_logits):
        raise ValueError("ref_charts and per_chart_model_logits lengths must match")
    f_charts = ref_charts if feature_charts is None else feature_charts
    if len(f_charts) != len(ref_charts):
        raise ValueError("feature_charts and ref_charts lengths must match")
    unique_songs = sorted({c.song_key for c in ref_charts if c.n_steps > 0})
    if len(unique_songs) < 2:
        raise ValueError(
            f"OOF meta-router requires >= 2 unique songs, got {len(unique_songs)}"
        )
    eff_folds = max(2, min(int(n_folds), len(unique_songs)))
    song_to_fold = {sk: idx % eff_folds for idx, sk in enumerate(unique_songs)}

    n_models = len(prior_weights)
    fam_names: list[str] = []
    fam_groups: list[list[int]] = []
    eff_hier = False
    if hierarchical_families:
        if model_families is None or len(model_families) != n_models:
            raise ValueError(
                "meta_router_hierarchical_families requires model_families matching prior_weights length"
            )
        fam_names = sorted({str(f) for f in model_families})
        fam_groups = [
            [i for i, f in enumerate(model_families) if str(f) == fn]
            for fn in fam_names
        ]
        eff_hier = len(fam_names) >= 2 and float(hier_blend) > 0.0

    need_direct = (not eff_hier) or (float(hier_blend) < 1.0 - 1e-6)
    prior_bias = torch.log(
        torch.tensor(prior_weights, dtype=torch.float32).clamp(min=1e-6)
    )
    chart_uncal_probs: list[list[np.ndarray]] = []
    chart_feats: list[np.ndarray] = []
    for ch, f_ch, m_logits in zip(
        ref_charts, f_charts, per_chart_model_logits, strict=True
    ):
        if ch.n_steps == 0:
            chart_uncal_probs.append([])
            chart_feats.append(np.zeros((0, 0), dtype=np.float32))
            continue
        p_list = [_logits_to_probs(arr) for arr in m_logits]
        chart_uncal_probs.append(p_list)
        if need_direct:
            chart_feats.append(
                _build_meta_router_features(
                    f_ch,
                    p_list,
                    rich_features=rich_features,
                    dataset_config=dataset_config,
                )
            )
        else:
            chart_feats.append(np.zeros((0, 0), dtype=np.float32))

    oof_logits: list[np.ndarray] = [
        np.zeros((ch.n_steps, constants.N_ARROW_CLASSES), dtype=np.float32)
        for ch in ref_charts
    ]
    fold_temps: list[list[float]] = []
    hybrid_params: list[dict[str, float]] = []
    fold_mlp_scales: list[float] = []
    fold_oof_temps: list[float] = []
    fold_family_weights: list[dict[str, list[float]]] = []
    eff_collapse_mode = "logits" if (blend_mode == "logits" and not hybrid) else "probs"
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
        va_direct: dict[int, np.ndarray] | None = None
        if need_direct:
            va_direct, f_temps, h_par, f_mlp_s, f_oof_t = _eval_single_oof_fold(
                ref_charts=ref_charts,
                per_chart_model_logits=per_chart_model_logits,
                chart_uncal_probs=chart_uncal_probs,
                chart_feats=chart_feats,
                tr_idx=tr_idx,
                va_idx=va_idx,
                prior_bias=prior_bias,
                l2_reg=l2_reg,
                bias_l2_reg=bias_l2_reg,
                slsqp_prior=slsqp_prior,
                blend_mode=blend_mode,
                rich_features=rich_features,
                temp_scale=temp_scale,
                hybrid=hybrid,
                mlp=mlp,
                mlp_hidden_dim=mlp_hidden_dim,
                mlp_dropout=mlp_dropout,
                mlp_residual_scale=mlp_residual_scale,
                seed=int(seed) + fold_idx * 17,
                note_kind=note_kind,
                eff_prob_alpha=eff_prob_alpha,
                oof_temperature=oof_temperature,
            )
            if not eff_hier:
                if f_temps:
                    fold_temps.append(f_temps)
                if h_par is not None:
                    hybrid_params.append(h_par)
                if f_mlp_s is not None:
                    fold_mlp_scales.append(f_mlp_s)
                if f_oof_t is not None:
                    fold_oof_temps.append(f_oof_t)

        va_hier: dict[int, np.ndarray] | None = None
        if eff_hier:
            fam_logits, fam_probs, fam_feats, fam_prior, w_fam_map = (
                _build_hierarchical_family_fold_inputs(
                    ref_charts=ref_charts,
                    f_charts=f_charts,
                    per_chart_model_logits=per_chart_model_logits,
                    chart_uncal_probs=chart_uncal_probs,
                    tr_idx=tr_idx,
                    va_idx=va_idx,
                    fam_names=fam_names,
                    fam_groups=fam_groups,
                    prior_weights=prior_weights,
                    collapse_mode=eff_collapse_mode,
                    rich_features=rich_features,
                    dataset_config=dataset_config,
                )
            )
            fold_family_weights.append(w_fam_map)
            va_hier, h_temps, h_hpar, h_mlp_s, h_oof_t = _eval_single_oof_fold(
                ref_charts=ref_charts,
                per_chart_model_logits=fam_logits,
                chart_uncal_probs=fam_probs,
                chart_feats=fam_feats,
                tr_idx=tr_idx,
                va_idx=va_idx,
                prior_bias=fam_prior,
                l2_reg=l2_reg,
                bias_l2_reg=bias_l2_reg,
                slsqp_prior=slsqp_prior,
                blend_mode=blend_mode,
                rich_features=rich_features,
                temp_scale=temp_scale,
                hybrid=hybrid,
                mlp=mlp,
                mlp_hidden_dim=mlp_hidden_dim,
                mlp_dropout=mlp_dropout,
                mlp_residual_scale=mlp_residual_scale,
                seed=int(seed) + fold_idx * 17 + 7,
                note_kind=note_kind,
                eff_prob_alpha=eff_prob_alpha,
                oof_temperature=oof_temperature,
            )
            if h_temps:
                fold_temps.append(h_temps)
            if h_hpar is not None:
                hybrid_params.append(h_hpar)
            if h_mlp_s is not None:
                fold_mlp_scales.append(h_mlp_s)
            if h_oof_t is not None:
                fold_oof_temps.append(h_oof_t)

        eff_hb = float(hier_blend)
        for ci in va_idx:
            if va_hier is not None and va_direct is not None:
                if eff_collapse_mode == "logits":
                    oof_logits[ci] = (
                        (1.0 - eff_hb) * _logits_to_log_probs(va_direct[ci])
                        + eff_hb * _logits_to_log_probs(va_hier[ci])
                    ).astype(np.float32)
                else:
                    p_mix = (1.0 - eff_hb) * _logits_to_probs(
                        va_direct[ci]
                    ) + eff_hb * _logits_to_probs(va_hier[ci])
                    oof_logits[ci] = np.log(np.clip(p_mix, 1e-12, 1.0)).astype(
                        np.float32
                    )
            elif va_hier is not None:
                oof_logits[ci] = va_hier[ci]
            else:
                assert va_direct is not None
                oof_logits[ci] = va_direct[ci]

    oof_logits = _postproc_chart_logits_sequence(
        ref_charts,
        oof_logits,
        apply_valid_action_mask=apply_valid_action_mask,
        knn_cache_lam=knn_cache_lam,
        knn_k=knn_k,
        knn_temp=knn_temp,
        feature_charts=f_charts,
        dataset_config=dataset_config,
    )
    if str(top16_cand_stacker).strip().lower() != "none" or top16_cand_seq_neural:
        oof_logits = _apply_oof_top16_cand_stacker(
            ref_charts,
            oof_logits,
            per_chart_model_logits,
            mode=top16_cand_stacker,
            n_folds=eff_folds,
            apply_valid_action_mask=apply_valid_action_mask,
            seed=int(seed) + 77,
            feature_charts=f_charts,
            dataset_config=dataset_config,
            cand_v3=bool(top16_cand_v3),
            cand_weighted_family_feats=bool(cand_weighted_family_feats),
            cand_regime_feats=bool(top16_cand_regime_feats),
            cand_slsqp_heads=bool(top16_cand_slsqp_heads),
            model_families=model_families,
            cand_mlp_hidden=int(top16_cand_mlp_hidden),
            cand_mlp_epochs=int(top16_cand_mlp_epochs),
            cand_mlp_cosine=bool(top16_cand_mlp_cosine),
            cand_hgb_mode=top16_cand_hgb_mode,
            cand_hgb_weight=float(top16_cand_hgb_weight),
            cand_hgb_geo=bool(top16_cand_hgb_geo),
            cand_seq_neural=bool(top16_cand_seq_neural),
            cand_seq_epochs=int(top16_cand_seq_epochs),
            cand_seq_dim=int(top16_cand_seq_dim),
            cand_seq_device=top16_cand_seq_device,
        )
    report = _score_chart_logits_sequence(
        ref_charts, oof_logits, dataset_config=dataset_config
    )
    report["n_folds"] = eff_folds
    report["n_songs"] = len(unique_songs)
    report["l2_reg"] = float(l2_reg)
    report["blend_mode"] = "hybrid" if hybrid else blend_mode
    report["rich_features"] = bool(rich_features)
    report["temp_scale"] = bool(temp_scale)
    report["hybrid"] = bool(hybrid)
    report["mlp"] = bool(mlp)
    report["note_kind"] = bool(note_kind)
    report["cal_prob"] = bool(eff_prob_alpha > 0.0)
    report["prob_temp_alpha"] = float(eff_prob_alpha)
    report["top16_cand_stacker"] = str(top16_cand_stacker).strip().lower()
    report["top16_cand_v3"] = bool(top16_cand_v3)
    report["cand_weighted_family_feats"] = bool(cand_weighted_family_feats)
    report["top16_cand_mlp_hidden"] = int(top16_cand_mlp_hidden)
    report["top16_cand_mlp_epochs"] = int(top16_cand_mlp_epochs)
    report["top16_cand_mlp_cosine"] = bool(top16_cand_mlp_cosine)
    report["top16_cand_hgb_mode"] = str(top16_cand_hgb_mode).strip().lower()
    report["top16_cand_hgb_weight"] = float(top16_cand_hgb_weight)
    report["top16_cand_hgb_geo"] = bool(top16_cand_hgb_geo)
    report["top16_cand_regime_feats"] = bool(top16_cand_regime_feats)
    report["top16_cand_slsqp_heads"] = bool(top16_cand_slsqp_heads)
    report["top16_cand_seq_neural"] = bool(top16_cand_seq_neural)
    report["top16_cand_seq_epochs"] = int(top16_cand_seq_epochs)
    report["top16_cand_seq_dim"] = int(top16_cand_seq_dim)
    report["slsqp_prior"] = bool(slsqp_prior)
    report["bias_l2_reg"] = float(bias_l2_reg)
    report["hierarchical_families"] = bool(eff_hier)
    report["hier_blend"] = float(hier_blend)
    if eff_hier:
        report["family_names"] = fam_names
        report["fold_family_weights"] = fold_family_weights
    report["oof_causal_song_cal"] = bool(oof_causal_song_cal)
    if oof_causal_song_cal:
        cal_logits, cal_meta = _apply_oof_causal_song_cal(
            ref_charts, oof_logits, n_folds=eff_folds
        )
        cal_rep = _score_chart_logits_sequence(
            ref_charts, cal_logits, dataset_config=dataset_config
        )
        cal_rep.update(cal_meta)
        report["causal_song_cal"] = cal_rep
    if oof_temperature and not hybrid:
        report["fold_oof_temperatures"] = fold_oof_temps
    if mlp:
        report["mlp_hidden_dim"] = int(mlp_hidden_dim)
        report["mlp_dropout"] = float(mlp_dropout)
        if not hybrid:
            report["fold_mlp_residual_scales"] = fold_mlp_scales
    if temp_scale or hybrid or (eff_prob_alpha > 0.0 and blend_mode == "probs"):
        report["fold_temperatures"] = fold_temps
    if hybrid:
        report["hybrid_inner_cv_params"] = hybrid_params
    return report


def _pick_rich_feature_source(
    experiments: Sequence[config.SelectionExperimentConfig],
    charts_by_model: Sequence[Sequence[datasets.SelectionChart]],
) -> tuple[Sequence[datasets.SelectionChart], config.SelectionDatasetConfig]:
    """Select the richest MERT/motif dataset config and its aligned chart list."""
    best_idx = 0
    best_score = (-1, -1, -1)
    for idx, exp in enumerate(experiments):
        ds = exp.dataset
        score = (
            1 if ds.audio_feature_type == constants.AUDIO_TYPE_MERT else 0,
            1 if ds.use_motif_input else 0,
            int(ds.motif_version),
        )
        if score > best_score:
            best_score = score
            best_idx = idx
    return charts_by_model[best_idx], experiments[best_idx].dataset


def _peek_checkpoint_experiment(
    ckpt_path: str | pathlib.Path,
) -> config.SelectionExperimentConfig:
    """Read ``SelectionExperimentConfig`` from a checkpoint without keeping weights."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    exp = config.SelectionExperimentConfig.from_dict(ckpt["experiment"])
    del ckpt
    return exp


def _chart_keys_signature(charts: Sequence[datasets.SelectionChart]) -> str:
    """Compute a deterministic hash over chart keys and step counts."""
    h = hashlib.sha256()
    for ch in charts:
        h.update(f"{ch.song_key}|{ch.difficulty}|{ch.n_steps}\n".encode())
    return h.hexdigest()[:16]


def _model_logits_cache_path(
    cache_dir: pathlib.Path,
    ckpt_path: str | pathlib.Path,
    *,
    split: str,
    chart_keys_sig: str,
    k4_tta: bool,
    k4_tta_keep_step0: bool,
    blend_mode: str,
) -> pathlib.Path:
    """Build deterministic ``.npz`` cache path for one model's split logits."""
    resolved = pathlib.Path(ckpt_path).resolve()
    st = resolved.stat()
    payload = (
        f"{resolved}|{st.st_mtime_ns}|{st.st_size}|{split}|{chart_keys_sig}|"
        f"{bool(k4_tta)}|{bool(k4_tta_keep_step0) if k4_tta else False}|"
        f"{blend_mode if k4_tta else 'single'}"
    )
    digest = hashlib.sha256(payload.encode()).hexdigest()[:24]
    mode_tag = f"k4_{blend_mode}" if k4_tta else "single"
    return cache_dir / f"{resolved.parent.name}_{resolved.stem}_{mode_tag}_{digest}.npz"


def _try_load_cached_model_logits(
    cache_path: pathlib.Path,
    ref_charts: Sequence[datasets.SelectionChart],
) -> list[np.ndarray] | None:
    """Load cached per-chart logits when shapes match ``ref_charts``."""
    if not cache_path.is_file():
        return None
    try:
        with np.load(cache_path) as data:
            if len(data.files) != len(ref_charts):
                return None
            out: list[np.ndarray] = []
            for idx, ch in enumerate(ref_charts):
                key = f"c{idx}"
                if key not in data:
                    return None
                arr = np.asarray(data[key], dtype=np.float32)
                if arr.shape != (ch.n_steps, constants.N_ARROW_CLASSES):
                    return None
                out.append(arr)
            return out
    except (OSError, ValueError):
        return None


def _save_cached_model_logits(
    cache_path: pathlib.Path,
    per_chart_logits: Sequence[np.ndarray],
) -> None:
    """Persist per-chart float32 logits to ``cache_path`` atomically."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(".tmp.npz")
    arrays = {
        f"c{i}": np.asarray(arr, dtype=np.float32)
        for i, arr in enumerate(per_chart_logits)
    }
    np.savez(tmp_path, **cast(dict[str, Any], arrays))
    tmp_path.replace(cache_path)


def _collect_single_model_chart_logits(
    mdl: nn.Module,
    exp: config.SelectionExperimentConfig,
    charts: Sequence[datasets.SelectionChart],
    *,
    blend_mode: str,
    device: torch.device,
    k4_tta: bool = False,
    k4_tta_keep_step0: bool = False,
    return_single_view: bool = False,
    eval_chart_batch_size: int = 16,
    ddcl_batch_size: int = 512,
) -> tuple[list[np.ndarray] | None, list[np.ndarray] | None]:
    """Evaluate one model across ``charts`` using batched inference, reusing ``m=0`` in K4-TTA."""
    params = list(mdl.parameters())
    orig_device = params[0].device if params else device
    moved = orig_device != device
    if moved:
        mdl.to(device)

    single_out: list[np.ndarray] | None = None
    k4_out: list[np.ndarray] | None = None

    eff_ddcl_target_steps = evaluation.resolve_effective_ddcl_target_steps(
        0, exp, device
    )
    try:
        with torch.inference_mode():
            if k4_tta and return_single_view:
                single_out, k4_out = (
                    evaluation.predict_charts_logits_single_and_k4_batched(
                        mdl,
                        charts,
                        exp,
                        device=device,
                        blend_mode=blend_mode,
                        k4_tta_keep_step0=k4_tta_keep_step0,
                        eval_chart_batch_size=eval_chart_batch_size,
                        ddcl_batch_size=ddcl_batch_size,
                        ddcl_target_steps=eff_ddcl_target_steps,
                    )
                )
            elif k4_tta:
                k4_out = evaluation.predict_charts_logits_batched(
                    mdl,
                    charts,
                    exp,
                    device=device,
                    k4_tta=True,
                    blend_mode=blend_mode,
                    k4_tta_keep_step0=k4_tta_keep_step0,
                    eval_chart_batch_size=eval_chart_batch_size,
                    ddcl_batch_size=ddcl_batch_size,
                    ddcl_target_steps=eff_ddcl_target_steps,
                )
            else:
                single_out = evaluation.predict_charts_logits_batched(
                    mdl,
                    charts,
                    exp,
                    device=device,
                    k4_tta=False,
                    eval_chart_batch_size=eval_chart_batch_size,
                    ddcl_batch_size=ddcl_batch_size,
                    ddcl_target_steps=eff_ddcl_target_steps,
                )
    finally:
        if moved:
            mdl.to(orig_device)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return single_out, k4_out


def _transpose_model_major_logits(
    per_model_logits: Sequence[Sequence[np.ndarray]],
    n_charts: int,
) -> list[list[np.ndarray]]:
    """Transpose ``[m_idx][c_idx]`` logits into chart-major ``[c_idx][m_idx]``."""
    return [
        (
            [m_logits[c_idx] for m_logits in per_model_logits]
            if per_model_logits[0][c_idx].shape[0] > 0
            else []
        )
        for c_idx in range(n_charts)
    ]


def _collect_ensemble_chart_logits(
    loaded_models: Sequence[tuple[nn.Module, config.SelectionExperimentConfig]],
    charts_by_model: Sequence[Sequence[datasets.SelectionChart]],
    *,
    blend_mode: str,
    device: torch.device,
    k4_tta: bool = False,
    k4_tta_keep_step0: bool = False,
    eval_chart_batch_size: int = 16,
    ddcl_batch_size: int = 512,
) -> list[list[np.ndarray]]:
    """Run model-major per-chart inference across all ensemble members."""
    n_charts = len(charts_by_model[0])
    per_model: list[list[np.ndarray]] = []
    for m_idx, (mdl, exp) in enumerate(loaded_models):
        single_out, k4_out = _collect_single_model_chart_logits(
            mdl,
            exp,
            charts_by_model[m_idx],
            blend_mode=blend_mode,
            device=device,
            k4_tta=k4_tta,
            k4_tta_keep_step0=k4_tta_keep_step0,
            return_single_view=not k4_tta,
            eval_chart_batch_size=eval_chart_batch_size,
            ddcl_batch_size=ddcl_batch_size,
        )
        selected = k4_out if k4_tta else single_out
        assert selected is not None
        per_model.append(selected)
    return _transpose_model_major_logits(per_model, n_charts)


def evaluate_teacher_forced_ensemble(
    loaded_models: Sequence[tuple[nn.Module, config.SelectionExperimentConfig]],
    charts_by_model: Sequence[Sequence[datasets.SelectionChart]],
    weights: Sequence[float],
    *,
    blend_mode: str = "probs",
    device: torch.device,
    k4_tta: bool = False,
    k4_tta_keep_step0: bool = False,
    eval_chart_batch_size: int = 16,
    ddcl_batch_size: int = 512,
) -> dict[str, Any]:
    """Evaluate weighted teacher-forced ensemble predictions across charts.

    Args:
        loaded_models: Sequence of ``(model, experiment_config)`` pairs.
        charts_by_model: Per-model aligned chart lists.
        weights: Normalized weights summing to 1.0.
        blend_mode: ``"probs"`` or ``"logits"``.
        device: Compute device.
        k4_tta: When True, apply 4-way Klein-4 equivariant TTA averaging per
            member via batched inference.
        k4_tta_keep_step0: Preserve canonical ``m=0`` logits at ``t=0`` when
            ``k4_tta=True``.
        eval_chart_batch_size: Chart/view batch size for batched DDC/ITGPT inference.
        ddcl_batch_size: Step-row batch size for flattened DDCL inference.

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
        k4_tta_keep_step0=k4_tta_keep_step0,
        eval_chart_batch_size=eval_chart_batch_size,
        ddcl_batch_size=ddcl_batch_size,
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
    k4_tta_keep_step0: bool = False,
    k4_tta_only: bool = False,
    logits_cache_dir: str | pathlib.Path = "",
    cache_logits_only: bool = False,
    oof_meta_router: bool = False,
    meta_router_folds: int = 5,
    meta_router_l2: float = 0.01,
    meta_router_rich_features: bool = False,
    meta_router_temp_scale: bool = False,
    meta_router_hybrid: bool = False,
    meta_router_mlp: bool = False,
    meta_router_mlp_hidden: int = 32,
    meta_router_mlp_dropout: float = 0.25,
    meta_router_mlp_residual_scale: float | None = None,
    meta_router_note_kind: bool = False,
    meta_router_cal_prob: bool = False,
    meta_router_prob_temp_alpha: float = 0.0,
    meta_router_slsqp_prior: bool = False,
    meta_router_bias_l2: float = 0.0,
    meta_router_hierarchical_families: bool = False,
    meta_router_hier_blend: float = 1.0,
    apply_valid_action_mask: bool = False,
    knn_cache_lam: float = 0.0,
    knn_k: int = 16,
    knn_temp: float = 0.05,
    oof_temperature: bool = False,
    oof_causal_song_cal: bool = False,
    top16_cand_stacker: str = "none",
    top16_cand_v3: bool = False,
    cand_weighted_family_feats: bool = False,
    top16_cand_mlp_hidden: int = 32,
    top16_cand_mlp_epochs: int = 12,
    top16_cand_mlp_cosine: bool = False,
    top16_cand_hgb_mode: str = "newton_raw",
    top16_cand_hgb_weight: float = 0.20,
    top16_cand_hgb_geo: bool = False,
    top16_cand_regime_feats: bool = False,
    top16_cand_slsqp_heads: bool = False,
    top16_cand_seq_neural: bool = False,
    top16_cand_seq_epochs: int = 30,
    top16_cand_seq_dim: int = 64,
    top16_cand_seq_device: str = "auto",
    eval_chart_batch_size: int = 16,
    ddcl_batch_size: int = 512,
) -> dict[str, Any]:
    """Load checkpoints and run teacher-forced + free-run ensemble evaluation.

    Uses model-major inference (1 model on ``device`` at a time) and reuses the
    ``m=0`` identity forward pass when both single-view and ``k4_tta=True``
    metrics are requested. When ``include_freerun=False``, checkpoints are
    streamed and freed one by one to keep host RAM and GPU VRAM minimal.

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
        k4_tta_keep_step0: Preserve canonical ``m=0`` logits at ``t=0`` when
            ``k4_tta=True``.
        k4_tta_only: When ``k4_tta=True``, skip single-view ``eval`` and
            single-view ``oof_meta_router`` solves.
        logits_cache_dir: Optional directory for caching per-model chart logits
            (``.npz``) keyed by checkpoint fingerprint, split, charts, and TTA.
        cache_logits_only: When True (requires ``logits_cache_dir``), populate
            missing per-model ``.npz`` caches one by one and return early without
            running OOF meta-router or ensemble blending.
        oof_meta_router: When True, also evaluate a song-grouped OOF linear
            soft meta-router under ``report["oof_meta_router"]`` (and
            ``report["k4_tta_oof_meta_router"]`` when ``k4_tta=True``).
        meta_router_folds: Number of song-grouped folds for OOF meta-router.
        meta_router_l2: L2 regularization penalty for OOF meta-router.
        meta_router_rich_features: Use causal Klein-4 invariant rich step
            features in OOF meta-router.
        meta_router_temp_scale: Fit per-model temperature scalars ``1/T_m``
            inside each train fold before OOF meta-router blending.
        meta_router_hybrid: Blend uncalibrated ``probs`` and calibrated ``logp``
            meta-routers with inner song-grouped CV ``(alpha_logp, T_ens)``.
        meta_router_mlp: Extend linear gating head with a regularized zero-init
            residual 2-layer GELU+Dropout MLP.
        meta_router_mlp_hidden: Hidden width for the residual MLP branch.
        meta_router_mlp_dropout: Dropout probability for the residual MLP branch.
        meta_router_mlp_residual_scale: Optional fixed residual MLP scale
            (``0.0`` gives exact linear parity; ``None`` uses inner song CV).

    Returns:
        Nested evaluation report dictionary.

    Raises:
        ValueError: If ``cache_logits_only=True`` without ``logits_cache_dir``.
    """
    cache_root = (
        pathlib.Path(logits_cache_dir) if str(logits_cache_dir).strip() else None
    )
    if cache_logits_only and cache_root is None:
        raise ValueError("cache_logits_only requires non-empty logits_cache_dir")
    if not 0.0 <= float(knn_cache_lam) <= 1.0:
        raise ValueError(f"knn_cache_lam must be in [0, 1], got {knn_cache_lam}")
    if not 0.0 <= float(meta_router_prob_temp_alpha) <= 1.0:
        raise ValueError(
            "meta_router_prob_temp_alpha must be in [0, 1], "
            f"got {meta_router_prob_temp_alpha}"
        )
    if float(meta_router_bias_l2) < 0.0:
        raise ValueError(f"meta_router_bias_l2 must be >= 0, got {meta_router_bias_l2}")
    if not 0.0 <= float(meta_router_hier_blend) <= 1.0:
        raise ValueError(
            f"meta_router_hier_blend must be in [0, 1], got {meta_router_hier_blend}"
        )
    if int(knn_k) < 1:
        raise ValueError(f"knn_k must be >= 1, got {knn_k}")
    if float(knn_temp) <= 0.0:
        raise ValueError(f"knn_temp must be > 0, got {knn_temp}")
    eff_cand_stacker = str(top16_cand_stacker).strip().lower()
    if eff_cand_stacker not in VALID_CAND_STACKER_MODES:
        raise ValueError(
            f"top16_cand_stacker must be in {VALID_CAND_STACKER_MODES}, "
            f"got {top16_cand_stacker!r}"
        )
    eff_cand_hgb_mode = str(top16_cand_hgb_mode).strip().lower()
    if eff_cand_hgb_mode not in VALID_CAND_HGB_MODES:
        raise ValueError(
            f"top16_cand_hgb_mode must be in {VALID_CAND_HGB_MODES}, "
            f"got {top16_cand_hgb_mode!r}"
        )
    if not 0.0 <= float(top16_cand_hgb_weight) <= 1.0:
        raise ValueError(
            f"top16_cand_hgb_weight must be in [0, 1], got {top16_cand_hgb_weight}"
        )
    if int(top16_cand_mlp_hidden) < 1 or int(top16_cand_mlp_epochs) < 1:
        raise ValueError("top16_cand_mlp_hidden and top16_cand_mlp_epochs must be >= 1")
    if int(top16_cand_seq_epochs) < 1 or int(top16_cand_seq_dim) < 1:
        raise ValueError("top16_cand_seq_epochs and top16_cand_seq_dim must be >= 1")

    norm_weights = _normalize_weights(len(checkpoint_paths), weights)
    target_device = (
        runtime.resolve_device(device) if isinstance(device, str) else device
    )
    eff_freerun = bool(include_freerun and not cache_logits_only)
    loaded: list[tuple[nn.Module, config.SelectionExperimentConfig]] | None = None
    if eff_freerun:
        loaded = [
            models.load_selection_checkpoint(p, device="cpu")[:2]
            for p in checkpoint_paths
        ]
        experiments = [exp for _, exp in loaded]
    else:
        experiments = [_peek_checkpoint_experiment(p) for p in checkpoint_paths]

    charts_by_model = _load_charts_for_models(
        experiments,
        split=split,
        max_charts=max_charts,
    )
    ref_charts = charts_by_model[0]
    n_charts = len(ref_charts)
    feature_charts: Sequence[datasets.SelectionChart] | None = None
    feature_ds_cfg: config.SelectionDatasetConfig | None = None
    if (not cache_logits_only) and (
        (oof_meta_router and meta_router_rich_features)
        or float(knn_cache_lam) > 0.0
        or eff_cand_stacker != "none"
        or bool(top16_cand_seq_neural)
    ):
        feature_charts, feature_ds_cfg = _pick_rich_feature_source(
            experiments, charts_by_model
        )
    corpus_ds_cfg = (
        feature_ds_cfg if feature_ds_cfg is not None else experiments[0].dataset
    )

    eff_k4_only = bool(k4_tta and k4_tta_only)
    need_single = not eff_k4_only
    need_k4 = bool(k4_tta)
    chart_sig = _chart_keys_signature(ref_charts) if cache_root is not None else ""

    per_model_single: list[list[np.ndarray]] = []
    per_model_k4: list[list[np.ndarray]] = []
    cache_written = 0
    cache_hits = 0

    for m_idx, ckpt_path in enumerate(checkpoint_paths):
        exp_m = experiments[m_idx]
        charts_m = charts_by_model[m_idx]
        s_path = (
            _model_logits_cache_path(
                cache_root,
                ckpt_path,
                split=split,
                chart_keys_sig=chart_sig,
                k4_tta=False,
                k4_tta_keep_step0=False,
                blend_mode=blend_mode,
            )
            if (cache_root is not None and need_single)
            else None
        )
        k4_path = (
            _model_logits_cache_path(
                cache_root,
                ckpt_path,
                split=split,
                chart_keys_sig=chart_sig,
                k4_tta=True,
                k4_tta_keep_step0=k4_tta_keep_step0,
                blend_mode=blend_mode,
            )
            if (cache_root is not None and need_k4)
            else None
        )
        s_logits = (
            _try_load_cached_model_logits(s_path, ref_charts)
            if s_path is not None
            else None
        )
        k4_logits = (
            _try_load_cached_model_logits(k4_path, ref_charts)
            if k4_path is not None
            else None
        )
        if s_logits is not None:
            cache_hits += 1
        if k4_logits is not None:
            cache_hits += 1

        miss_single = need_single and s_logits is None
        miss_k4 = need_k4 and k4_logits is None
        if miss_single or miss_k4:
            if loaded is not None:
                mdl_m = loaded[m_idx][0]
            else:
                mdl_m, exp_m, _ = models.load_selection_checkpoint(
                    ckpt_path, device=target_device
                )
            comp_single, comp_k4 = _collect_single_model_chart_logits(
                mdl_m,
                exp_m,
                charts_m,
                blend_mode=blend_mode,
                device=target_device,
                k4_tta=miss_k4,
                k4_tta_keep_step0=k4_tta_keep_step0,
                return_single_view=miss_single,
                eval_chart_batch_size=eval_chart_batch_size,
                ddcl_batch_size=ddcl_batch_size,
            )
            if loaded is None:
                del mdl_m
                if target_device.type != "cpu" or len(charts_m) >= 16:
                    gc.collect()
                if target_device.type == "cuda":
                    torch.cuda.empty_cache()

            if miss_single:
                assert comp_single is not None
                s_logits = comp_single
                if s_path is not None:
                    _save_cached_model_logits(s_path, s_logits)
                    cache_written += 1
            if miss_k4:
                assert comp_k4 is not None
                k4_logits = comp_k4
                if k4_path is not None:
                    _save_cached_model_logits(k4_path, k4_logits)
                    cache_written += 1

        if not cache_logits_only:
            if need_single:
                assert s_logits is not None
                per_model_single.append(s_logits)
            if need_k4:
                assert k4_logits is not None
                per_model_k4.append(k4_logits)

    report: dict[str, Any] = {
        "checkpoints": [str(p) for p in checkpoint_paths],
        "weights": list(norm_weights),
        "blend_mode": blend_mode,
        "split": split,
        "model_types": [exp.model.model_type for exp in experiments],
    }
    if cache_logits_only:
        report["cache_logits_only"] = True
        report["logits_cache_dir"] = str(cache_root)
        report["n_charts"] = n_charts
        report["n_cached_written"] = cache_written
        report["n_cached_hits"] = cache_hits
        return report

    if need_single:
        raw_logits = _transpose_model_major_logits(per_model_single, n_charts)
        blended_static = [
            (
                blend_logits(m_logits, norm_weights, mode=blend_mode)
                if m_logits
                else np.zeros((0, constants.N_ARROW_CLASSES), dtype=np.float32)
            )
            for m_logits in raw_logits
        ]
        if oof_temperature:
            blended_static, static_oof_temps = _apply_oof_temperature_scaling(
                ref_charts, blended_static, n_folds=meta_router_folds
            )
        else:
            static_oof_temps = []
        blended_static = _postproc_chart_logits_sequence(
            ref_charts,
            blended_static,
            apply_valid_action_mask=apply_valid_action_mask,
            knn_cache_lam=knn_cache_lam,
            knn_k=knn_k,
            knn_temp=knn_temp,
            feature_charts=feature_charts,
            dataset_config=feature_ds_cfg,
        )
        if eff_cand_stacker != "none" or bool(top16_cand_seq_neural):
            blended_static = _apply_oof_top16_cand_stacker(
                ref_charts,
                blended_static,
                raw_logits,
                mode=eff_cand_stacker,
                n_folds=meta_router_folds,
                apply_valid_action_mask=apply_valid_action_mask,
                seed=seed,
                feature_charts=feature_charts,
                dataset_config=feature_ds_cfg,
                cand_v3=bool(top16_cand_v3),
                cand_weighted_family_feats=bool(cand_weighted_family_feats),
                cand_regime_feats=bool(top16_cand_regime_feats),
                cand_slsqp_heads=bool(top16_cand_slsqp_heads),
                model_families=report["model_types"],
                cand_mlp_hidden=int(top16_cand_mlp_hidden),
                cand_mlp_epochs=int(top16_cand_mlp_epochs),
                cand_mlp_cosine=bool(top16_cand_mlp_cosine),
                cand_hgb_mode=eff_cand_hgb_mode,
                cand_hgb_weight=float(top16_cand_hgb_weight),
                cand_hgb_geo=bool(top16_cand_hgb_geo),
                cand_seq_neural=bool(top16_cand_seq_neural),
                cand_seq_epochs=int(top16_cand_seq_epochs),
                cand_seq_dim=int(top16_cand_seq_dim),
                cand_seq_device=top16_cand_seq_device,
            )
        report["eval"] = _score_chart_logits_sequence(
            ref_charts, blended_static, dataset_config=corpus_ds_cfg
        )
        if oof_temperature:
            report["eval"]["fold_oof_temperatures"] = static_oof_temps
        if (
            oof_causal_song_cal
            and len({c.song_key for c in ref_charts if c.n_steps > 0}) >= 2
        ):
            s_cal_logits, s_cal_meta = _apply_oof_causal_song_cal(
                ref_charts, blended_static, n_folds=meta_router_folds
            )
            s_cal_rep = _score_chart_logits_sequence(
                ref_charts, s_cal_logits, dataset_config=corpus_ds_cfg
            )
            s_cal_rep.update(s_cal_meta)
            report["eval"]["causal_song_cal"] = s_cal_rep
        if oof_meta_router:
            report["oof_meta_router"] = evaluate_oof_meta_router(
                ref_charts,
                raw_logits,
                norm_weights,
                n_folds=meta_router_folds,
                l2_reg=meta_router_l2,
                blend_mode=blend_mode,
                rich_features=meta_router_rich_features,
                temp_scale=meta_router_temp_scale,
                hybrid=meta_router_hybrid,
                mlp=meta_router_mlp,
                mlp_hidden_dim=meta_router_mlp_hidden,
                mlp_dropout=meta_router_mlp_dropout,
                mlp_residual_scale=meta_router_mlp_residual_scale,
                seed=seed,
                feature_charts=feature_charts,
                dataset_config=(
                    feature_ds_cfg if feature_ds_cfg is not None else corpus_ds_cfg
                ),
                note_kind=meta_router_note_kind,
                cal_prob=meta_router_cal_prob,
                prob_temp_alpha=meta_router_prob_temp_alpha,
                apply_valid_action_mask=apply_valid_action_mask,
                knn_cache_lam=knn_cache_lam,
                knn_k=knn_k,
                knn_temp=knn_temp,
                oof_temperature=oof_temperature,
                oof_causal_song_cal=oof_causal_song_cal,
                top16_cand_stacker=eff_cand_stacker,
                top16_cand_v3=bool(top16_cand_v3),
                cand_weighted_family_feats=bool(cand_weighted_family_feats),
                top16_cand_mlp_hidden=int(top16_cand_mlp_hidden),
                top16_cand_mlp_epochs=int(top16_cand_mlp_epochs),
                top16_cand_mlp_cosine=bool(top16_cand_mlp_cosine),
                top16_cand_hgb_mode=eff_cand_hgb_mode,
                top16_cand_hgb_weight=float(top16_cand_hgb_weight),
                top16_cand_hgb_geo=bool(top16_cand_hgb_geo),
                top16_cand_regime_feats=bool(top16_cand_regime_feats),
                top16_cand_slsqp_heads=bool(top16_cand_slsqp_heads),
                top16_cand_seq_neural=bool(top16_cand_seq_neural),
                top16_cand_seq_epochs=int(top16_cand_seq_epochs),
                top16_cand_seq_dim=int(top16_cand_seq_dim),
                top16_cand_seq_device=top16_cand_seq_device,
                model_families=report["model_types"],
                slsqp_prior=bool(meta_router_slsqp_prior),
                bias_l2_reg=float(meta_router_bias_l2),
                hierarchical_families=bool(meta_router_hierarchical_families),
                hier_blend=float(meta_router_hier_blend),
            )

    if need_k4:
        k4_raw_logits = _transpose_model_major_logits(per_model_k4, n_charts)
        blended_k4 = [
            (
                blend_logits(m_logits, norm_weights, mode=blend_mode)
                if m_logits
                else np.zeros((0, constants.N_ARROW_CLASSES), dtype=np.float32)
            )
            for m_logits in k4_raw_logits
        ]
        if oof_temperature:
            blended_k4, k4_oof_temps = _apply_oof_temperature_scaling(
                ref_charts, blended_k4, n_folds=meta_router_folds
            )
        else:
            k4_oof_temps = []
        blended_k4 = _postproc_chart_logits_sequence(
            ref_charts,
            blended_k4,
            apply_valid_action_mask=apply_valid_action_mask,
            knn_cache_lam=knn_cache_lam,
            knn_k=knn_k,
            knn_temp=knn_temp,
            feature_charts=feature_charts,
            dataset_config=feature_ds_cfg,
        )
        if eff_cand_stacker != "none" or bool(top16_cand_seq_neural):
            blended_k4 = _apply_oof_top16_cand_stacker(
                ref_charts,
                blended_k4,
                k4_raw_logits,
                mode=eff_cand_stacker,
                n_folds=meta_router_folds,
                apply_valid_action_mask=apply_valid_action_mask,
                seed=seed,
                feature_charts=feature_charts,
                dataset_config=feature_ds_cfg,
                cand_v3=bool(top16_cand_v3),
                cand_weighted_family_feats=bool(cand_weighted_family_feats),
                cand_regime_feats=bool(top16_cand_regime_feats),
                cand_slsqp_heads=bool(top16_cand_slsqp_heads),
                model_families=report["model_types"],
                cand_mlp_hidden=int(top16_cand_mlp_hidden),
                cand_mlp_epochs=int(top16_cand_mlp_epochs),
                cand_mlp_cosine=bool(top16_cand_mlp_cosine),
                cand_hgb_mode=eff_cand_hgb_mode,
                cand_hgb_weight=float(top16_cand_hgb_weight),
                cand_hgb_geo=bool(top16_cand_hgb_geo),
                cand_seq_neural=bool(top16_cand_seq_neural),
                cand_seq_epochs=int(top16_cand_seq_epochs),
                cand_seq_dim=int(top16_cand_seq_dim),
                cand_seq_device=top16_cand_seq_device,
            )
        report["k4_tta"] = _score_chart_logits_sequence(
            ref_charts, blended_k4, dataset_config=corpus_ds_cfg
        )
        if oof_temperature:
            report["k4_tta"]["fold_oof_temperatures"] = k4_oof_temps
        if (
            oof_causal_song_cal
            and len({c.song_key for c in ref_charts if c.n_steps > 0}) >= 2
        ):
            k_cal_logits, k_cal_meta = _apply_oof_causal_song_cal(
                ref_charts, blended_k4, n_folds=meta_router_folds
            )
            k_cal_rep = _score_chart_logits_sequence(
                ref_charts, k_cal_logits, dataset_config=corpus_ds_cfg
            )
            k_cal_rep.update(k_cal_meta)
            report["k4_tta"]["causal_song_cal"] = k_cal_rep
        if oof_meta_router:
            report["k4_tta_oof_meta_router"] = evaluate_oof_meta_router(
                ref_charts,
                k4_raw_logits,
                norm_weights,
                n_folds=meta_router_folds,
                l2_reg=meta_router_l2,
                blend_mode=blend_mode,
                rich_features=meta_router_rich_features,
                temp_scale=meta_router_temp_scale,
                hybrid=meta_router_hybrid,
                mlp=meta_router_mlp,
                mlp_hidden_dim=meta_router_mlp_hidden,
                mlp_dropout=meta_router_mlp_dropout,
                mlp_residual_scale=meta_router_mlp_residual_scale,
                seed=seed,
                feature_charts=feature_charts,
                dataset_config=(
                    feature_ds_cfg if feature_ds_cfg is not None else corpus_ds_cfg
                ),
                note_kind=meta_router_note_kind,
                cal_prob=meta_router_cal_prob,
                prob_temp_alpha=meta_router_prob_temp_alpha,
                apply_valid_action_mask=apply_valid_action_mask,
                knn_cache_lam=knn_cache_lam,
                knn_k=knn_k,
                knn_temp=knn_temp,
                oof_temperature=oof_temperature,
                oof_causal_song_cal=oof_causal_song_cal,
                top16_cand_stacker=eff_cand_stacker,
                top16_cand_v3=bool(top16_cand_v3),
                cand_weighted_family_feats=bool(cand_weighted_family_feats),
                top16_cand_mlp_hidden=int(top16_cand_mlp_hidden),
                top16_cand_mlp_epochs=int(top16_cand_mlp_epochs),
                top16_cand_mlp_cosine=bool(top16_cand_mlp_cosine),
                top16_cand_hgb_mode=eff_cand_hgb_mode,
                top16_cand_hgb_weight=float(top16_cand_hgb_weight),
                top16_cand_hgb_geo=bool(top16_cand_hgb_geo),
                top16_cand_regime_feats=bool(top16_cand_regime_feats),
                top16_cand_slsqp_heads=bool(top16_cand_slsqp_heads),
                top16_cand_seq_neural=bool(top16_cand_seq_neural),
                top16_cand_seq_epochs=int(top16_cand_seq_epochs),
                top16_cand_seq_dim=int(top16_cand_seq_dim),
                top16_cand_seq_device=top16_cand_seq_device,
                model_families=report["model_types"],
                slsqp_prior=bool(meta_router_slsqp_prior),
                bias_l2_reg=float(meta_router_bias_l2),
                hierarchical_families=bool(meta_router_hierarchical_families),
                hier_blend=float(meta_router_hier_blend),
            )

    if eff_freerun:
        assert loaded is not None
        for mdl_m, _ in loaded:
            mdl_m.to(target_device)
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


def _print_corpus_breakdown(prefix: str, block: dict[str, Any]) -> None:
    """Print optional 49v/45v (final_data/fraxtil) corpus breakdown line."""
    by_corpus = block.get("by_corpus")
    if not by_corpus:
        return
    parts: list[str] = []
    for corp_name, corp_vals in sorted(by_corpus.items()):
        tag = (
            "final_data(49v)"
            if corp_name == "final_data"
            else ("fraxtil(45v)" if corp_name == "fraxtil" else corp_name)
        )
        cm = corp_vals["micro"]
        cM = corp_vals["macro"]
        parts.append(
            f"{tag}[n={cm['n_charts']}]: "
            f"loss={cm['loss']:.4f} ppl={cm['ppl']:.3f} "
            f"top1={cm['top1_acc']:.4f} macro_top1={cM['top1_acc']:.4f} "
            f"hold={cm['hold_acc']:.4f} jump={cm['jump_acc']:.4f}"
        )
    print(f"{prefix}BY_CORPUS: {' | '.join(parts)}", flush=True)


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
        k4_tta_keep_step0=bool(args.k4_tta_keep_step0),
        k4_tta_only=bool(args.k4_tta_only),
        logits_cache_dir=args.logits_cache_dir,
        cache_logits_only=bool(args.cache_logits_only),
        oof_meta_router=bool(args.oof_meta_router),
        meta_router_folds=args.meta_router_folds,
        meta_router_l2=args.meta_router_l2,
        meta_router_rich_features=bool(args.meta_router_rich_features),
        meta_router_temp_scale=bool(args.meta_router_temp_scale),
        meta_router_hybrid=bool(args.meta_router_hybrid),
        meta_router_mlp=bool(args.meta_router_mlp),
        meta_router_mlp_hidden=args.meta_router_mlp_hidden,
        meta_router_mlp_dropout=args.meta_router_mlp_dropout,
        meta_router_note_kind=bool(args.meta_router_note_kind),
        meta_router_cal_prob=bool(args.meta_router_cal_prob),
        meta_router_prob_temp_alpha=args.meta_router_prob_temp_alpha,
        meta_router_slsqp_prior=bool(args.meta_router_slsqp_prior),
        meta_router_bias_l2=args.meta_router_bias_l2,
        meta_router_hierarchical_families=bool(args.meta_router_hierarchical_families),
        meta_router_hier_blend=args.meta_router_hier_blend,
        apply_valid_action_mask=bool(args.apply_valid_action_mask),
        knn_cache_lam=args.knn_cache_lam,
        knn_k=args.knn_k,
        knn_temp=args.knn_temp,
        oof_temperature=bool(args.oof_temperature),
        oof_causal_song_cal=bool(args.oof_causal_song_cal),
        top16_cand_stacker=args.top16_cand_stacker,
        top16_cand_v3=bool(args.top16_cand_v3),
        cand_weighted_family_feats=bool(args.cand_weighted_family_feats),
        top16_cand_mlp_hidden=args.top16_cand_mlp_hidden,
        top16_cand_mlp_epochs=args.top16_cand_mlp_epochs,
        top16_cand_mlp_cosine=bool(args.top16_cand_mlp_cosine),
        top16_cand_hgb_mode=args.top16_cand_hgb_mode,
        top16_cand_hgb_weight=args.top16_cand_hgb_weight,
        top16_cand_hgb_geo=bool(args.top16_cand_hgb_geo),
        top16_cand_regime_feats=bool(args.top16_cand_regime_feats),
        top16_cand_slsqp_heads=bool(args.top16_cand_slsqp_heads),
        top16_cand_seq_neural=bool(args.top16_cand_seq_neural),
        top16_cand_seq_epochs=args.top16_cand_seq_epochs,
        top16_cand_seq_dim=args.top16_cand_seq_dim,
        top16_cand_seq_device=args.top16_cand_seq_device,
        eval_chart_batch_size=args.batch_size,
        ddcl_batch_size=args.ddcl_batch_size,
    )
    if report.get("cache_logits_only"):
        print(
            f"[selection ensemble] cache_logits_only dir={report['logits_cache_dir']} "
            f"split={report['split']} charts={report['n_charts']} "
            f"written={report['n_cached_written']} hits={report['n_cached_hits']}",
            flush=True,
        )
        if args.output_json:
            out_path = pathlib.Path(args.output_json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("w", encoding="utf-8") as handle:
                json.dump(report, handle, indent=2)
                handle.write("\n")
        return 0
    summary_src = report.get("eval", report.get("k4_tta", {}))
    summary_micro = summary_src.get("micro", {"n_charts": 0, "n_steps": 0})
    print(
        f"[selection ensemble] models={report['model_types']} "
        f"blend={report['blend_mode']} weights={[round(w, 3) for w in report['weights']]} "
        f"split={report['split']} charts={summary_micro['n_charts']} "
        f"steps={summary_micro['n_steps']}",
        flush=True,
    )
    if "eval" in report:
        micro = report["eval"]["micro"]
        macro = report["eval"]["macro"]
        print(
            f"  MICRO: loss={micro['loss']:.4f} ppl={micro['ppl']:.3f} "
            f"top1={micro['top1_acc']:.4f} top2={micro['top2_acc']:.4f} "
            f"hold={micro['hold_acc']:.4f} jump={micro['jump_acc']:.4f} "
            f"dist={micro['arrow_dist_match']:.4f}\n"
            f"  MACRO: loss={macro['loss']:.4f} top1={macro['top1_acc']:.4f} "
            f"hold={macro['hold_acc']:.4f}",
            flush=True,
        )
        _print_corpus_breakdown("    ", report["eval"])
        if "causal_song_cal" in report["eval"]:
            cm = report["eval"]["causal_song_cal"]["micro"]
            print(
                f"    +CAUSAL_SONG_CAL: loss={cm['loss']:.4f} "
                f"({cm['loss'] - micro['loss']:+.4f}) "
                f"top1={cm['top1_acc']:.4f} ({cm['top1_acc'] - micro['top1_acc']:+.4f}) "
                f"hold={cm['hold_acc']:.4f}",
                flush=True,
            )
            _print_corpus_breakdown("      ", report["eval"]["causal_song_cal"])
    if "k4_tta" in report:
        km = report["k4_tta"]["micro"]
        k_macro = report["k4_tta"]["macro"]
        if "eval" in report:
            base_k = report["eval"]["micro"]
            loss_delta = f" ({km['loss'] - base_k['loss']:+.4f})"
            t1_delta = f" ({km['top1_acc'] - base_k['top1_acc']:+.4f})"
        else:
            loss_delta = ""
            t1_delta = ""
        print(
            f"  K4-TTA MICRO: loss={km['loss']:.4f}{loss_delta} "
            f"ppl={km['ppl']:.3f} top1={km['top1_acc']:.4f}{t1_delta} "
            f"top2={km['top2_acc']:.4f} hold={km['hold_acc']:.4f} "
            f"jump={km['jump_acc']:.4f} dist={km['arrow_dist_match']:.4f}\n"
            f"  K4-TTA MACRO: loss={k_macro['loss']:.4f} top1={k_macro['top1_acc']:.4f} "
            f"hold={k_macro['hold_acc']:.4f}",
            flush=True,
        )
        _print_corpus_breakdown("    ", report["k4_tta"])
        if "causal_song_cal" in report["k4_tta"]:
            cm = report["k4_tta"]["causal_song_cal"]["micro"]
            print(
                f"    +CAUSAL_SONG_CAL: loss={cm['loss']:.4f} "
                f"({cm['loss'] - km['loss']:+.4f}) "
                f"top1={cm['top1_acc']:.4f} ({cm['top1_acc'] - km['top1_acc']:+.4f}) "
                f"hold={cm['hold_acc']:.4f}",
                flush=True,
            )
            _print_corpus_breakdown("      ", report["k4_tta"]["causal_song_cal"])
    fallback_m = report.get("eval", report.get("k4_tta", {})).get(
        "micro", summary_micro
    )
    for label, key, base_m in (
        ("OOF META-ROUTER", "oof_meta_router", fallback_m),
        (
            "K4-TTA OOF META-ROUTER",
            "k4_tta_oof_meta_router",
            report.get("k4_tta", {}).get("micro", fallback_m),
        ),
    ):
        if key in report:
            rm = report[key]["micro"]
            rM = report[key]["macro"]
            tags = []
            if report[key].get("rich_features"):
                tags.append("rich")
            if report[key].get("hybrid"):
                tags.append("hybrid")
            elif report[key].get("temp_scale"):
                tags.append("T")
            if report[key].get("cal_prob"):
                tags.append("cal_prob")
            if report[key].get("mlp"):
                tags.append("mlp")
            if report[key].get("top16_cand_stacker", "none") != "none":
                tags.append(str(report[key]["top16_cand_stacker"]))
            if report[key].get("top16_cand_seq_neural"):
                tags.append("seq_neural")
            tag_str = f" [{'+'.join(tags)}]" if tags else ""
            print(
                f"  {label}{tag_str} ({report[key]['n_folds']}f/"
                f"{report[key]['n_songs']}songs): "
                f"loss={rm['loss']:.4f} ({rm['loss'] - base_m['loss']:+.4f}) "
                f"top1={rm['top1_acc']:.4f} ({rm['top1_acc'] - base_m['top1_acc']:+.4f}) "
                f"hold={rm['hold_acc']:.4f} | MACRO loss={rM['loss']:.4f} "
                f"top1={rM['top1_acc']:.4f}",
                flush=True,
            )
            _print_corpus_breakdown("    ", report[key])
            if "causal_song_cal" in report[key]:
                cm = report[key]["causal_song_cal"]["micro"]
                print(
                    f"    +CAUSAL_SONG_CAL: loss={cm['loss']:.4f} "
                    f"({cm['loss'] - rm['loss']:+.4f}) "
                    f"top1={cm['top1_acc']:.4f} "
                    f"({cm['top1_acc'] - rm['top1_acc']:+.4f}) "
                    f"hold={cm['hold_acc']:.4f}",
                    flush=True,
                )
                _print_corpus_breakdown("      ", report[key]["causal_song_cal"])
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
