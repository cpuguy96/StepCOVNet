"""Shared constants, logit scoring, temperature fitting, and chart loading for selection ensembles."""

from __future__ import annotations

import math
import pathlib
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

try:
    from scipy import optimize as scipy_optimize
except ImportError:  # pragma: no cover - optional dependency guard
    scipy_optimize = None  # type: ignore[assignment]
from stepcovnet import runtime
from stepcovnet.core import metrics
from stepcovnet.stage2 import config, datasets, evaluation
from stepcovnet.stage2 import eval as selection_eval


def resolve_facade_hook(name: str, default: Any) -> Any:
    """Resolve ``name`` on the ensemble facades when patched in tests."""
    return runtime.facade.resolve_facade_hook(
        (
            "scripts.eval_selection_ensemble",
            "eval_selection_ensemble",
            "stepcovnet.stacking.ensemble",
        ),
        name,
        default,
    )


VALID_BLEND_MODES = evaluation.VALID_ENSEMBLE_BLEND_MODES


normalize_weights = evaluation.normalize_ensemble_weights


blend_logits = evaluation.blend_selection_logits


def dataset_cache_key(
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
        ds_cfg.extra_sources,
        ds_cfg.audio_feature_type,
        ds_cfg.audio_cache_dtype,
        ds_cfg.mert_features_dir,
        ds_cfg.mert_file_suffix,
        ds_cfg.secondary_mert_file_suffix,
        ds_cfg.include_bundles,
        ds_cfg.exclude_bundles,
        ds_cfg.exclude_difficulties,
        ds_cfg.exclude_normalized_ids,
        ds_cfg.max_train_songs,
        ds_cfg.max_val_songs,
    )


def load_charts_for_models(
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
        key = dataset_cache_key(exp.dataset, split)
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


def resolve_chart_corpora_safe(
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
        return selection_eval.resolve_chart_corpora(ref_charts, dataset_config)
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


def score_chart_logits_sequence(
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
    corpora = resolve_chart_corpora_safe(ref_charts, dataset_config)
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
            sub_rep = score_chart_logits_sequence(
                sub_charts, sub_logits, dataset_config=None
            )
            by_corpus[corp_label] = {
                "micro": sub_rep["micro"],
                "macro": sub_rep["macro"],
            }
        out_report["by_corpus"] = by_corpus
    return out_report


def logits_to_probs(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    x = x - np.max(x, axis=-1, keepdims=True)
    exp_x = np.exp(x)
    return (exp_x / np.sum(exp_x, axis=-1, keepdims=True)).astype(np.float32)


def logits_to_log_probs(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    x = x - np.max(x, axis=-1, keepdims=True)
    lse = np.log(np.sum(np.exp(x), axis=-1, keepdims=True))
    return (x - lse).astype(np.float32)


def _eval_temp_grid_nll(
    z: np.ndarray,
    targets: np.ndarray,
    temps: np.ndarray,
    chunk_size: int = 8192,
) -> np.ndarray:
    """Evaluate exact mean NLL across ``temps`` in L3-sized row chunks."""
    n_rows = int(targets.shape[0])
    totals = np.zeros((temps.shape[0],), dtype=np.float64)
    for start in range(0, n_rows, chunk_size):
        end = min(n_rows, start + chunk_size)
        z_c = z[start:end]
        m_c = np.max(z_c, axis=-1, keepdims=True)
        diff_c = z_c - m_c
        idx_c = np.arange(end - start, dtype=np.int64)
        delta_m_tgt = m_c[:, 0] - z_c[idx_c, targets[start:end]]
        for t_i, temp in enumerate(temps):
            t_f = float(temp)
            lse_diff = np.log(np.sum(np.exp(diff_c / t_f), axis=-1))
            totals[t_i] += float(np.sum(lse_diff + delta_m_tgt / t_f))
    return totals / float(n_rows)


def fit_temperature_scalar(logits: np.ndarray, targets: np.ndarray) -> float:
    """Fit scalar temperature T in [0.5, 2.5] minimizing NLL on train logits."""
    if targets.size == 0:
        return 1.0
    z = np.asarray(logits, dtype=np.float32)
    coarse_temps = np.linspace(0.50, 2.50, 101)
    coarse_nlls = _eval_temp_grid_nll(z, targets, coarse_temps)
    best_t = float(coarse_temps[int(np.argmin(coarse_nlls))])
    lo = max(0.50, best_t - 0.03)
    hi = min(2.50, best_t + 0.03)
    fine_temps = np.linspace(lo, hi, 31)
    fine_nlls = _eval_temp_grid_nll(z, targets, fine_temps)
    best_fine_idx = int(np.argmin(fine_nlls))
    if float(fine_nlls[best_fine_idx]) < float(np.min(coarse_nlls)):
        best_t = float(fine_temps[best_fine_idx])
    return float(best_t)


def bias_anchor_penalty(
    b: torch.Tensor, prior_anchor: torch.Tensor, bias_l2_reg: float
) -> torch.Tensor | float:
    """Return L2 anchor penalty ``bias_l2_reg * sum((b - prior_anchor)^2)``."""
    eff = float(bias_l2_reg)
    if eff <= 0.0:
        return 0.0
    return eff * torch.sum((b - prior_anchor) ** 2)


MLP_RESIDUAL_SCALES: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0)


def softmax_np(logits_g: np.ndarray) -> np.ndarray:
    """Numerically stable softmax along the last axis returning float32."""
    shifted = logits_g - np.max(logits_g, axis=-1, keepdims=True)
    exp_g = np.exp(shifted)
    return (exp_g / np.sum(exp_g, axis=-1, keepdims=True)).astype(np.float32)


def mean_ce_chunked(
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

__all__ = [
    "resolve_facade_hook",
    "VALID_BLEND_MODES",
    "normalize_weights",
    "blend_logits",
    "dataset_cache_key",
    "load_charts_for_models",
    "resolve_chart_corpora_safe",
    "score_chart_logits_sequence",
    "logits_to_probs",
    "logits_to_log_probs",
    "fit_temperature_scalar",
    "bias_anchor_penalty",
    "MLP_RESIDUAL_SCALES",
    "softmax_np",
    "mean_ce_chunked",
    "VALID_CAND_STACKER_MODES",
    "VALID_CAND_HGB_MODES",
]
