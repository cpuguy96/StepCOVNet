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
import dataclasses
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
    motif,
    playability,
)

VALID_BLEND_MODES: tuple[str, ...] = ("probs", "logits")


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
        "--output_json",
        default="",
        help="Optional path to write the ensemble report JSON.",
    )
    return parser


def _normalize_weights(
    n_models: int, weights: Sequence[float] | None
) -> tuple[float, ...]:
    """Validate and normalize ensemble weights so they sum to 1.0.

    Args:
        n_models: Number of ensemble members.
        weights: Optional sequence of non-negative weights.

    Returns:
        Normalized tuple of floats summing to 1.0.

    Raises:
        ValueError: If ``n_models < 1``, lengths mismatch, or weights sum ``<= 0``.
    """
    if n_models < 1:
        raise ValueError(f"Expected at least 1 model, got {n_models}")
    if weights is None:
        return tuple(1.0 / float(n_models) for _ in range(n_models))
    if len(weights) != n_models:
        raise ValueError(
            f"weights length ({len(weights)}) must match checkpoints ({n_models})"
        )
    vals = [float(w) for w in weights]
    if any(w < 0.0 or not math.isfinite(w) for w in vals):
        raise ValueError(f"weights must be finite non-negative, got {vals!r}")
    total = sum(vals)
    if total <= 0.0:
        raise ValueError(f"weights must have positive sum, got {vals!r}")
    return tuple(w / total for w in vals)


def blend_logits(
    logits_list: Sequence[np.ndarray],
    weights: Sequence[float],
    *,
    mode: str = "probs",
) -> np.ndarray:
    """Blend ``(..., 256)`` logit arrays across models via probs or logits.

    Args:
        logits_list: Per-model float32 logit arrays of identical shape.
        weights: Normalized model weights summing to 1.0.
        mode: ``"probs"`` (weighted softmax average converted to log-probs) or
            ``"logits"`` (weighted linear combination of raw logits).

    Returns:
        Blended float32 logit array matching ``logits_list[0].shape``.

    Raises:
        ValueError: If ``mode`` is invalid or inputs are empty/mismatched.
    """
    if not logits_list or len(logits_list) != len(weights):
        raise ValueError("logits_list and weights must be non-empty of equal length")
    if mode not in VALID_BLEND_MODES:
        raise ValueError(f"mode must be in {VALID_BLEND_MODES}, got {mode!r}")

    if mode == "logits":
        blended = np.zeros_like(logits_list[0], dtype=np.float64)
        for arr, w in zip(logits_list, weights, strict=True):
            blended += float(w) * np.asarray(arr, dtype=np.float64)
        return blended.astype(np.float32)

    blended_probs = np.zeros_like(logits_list[0], dtype=np.float64)
    for arr, w in zip(logits_list, weights, strict=True):
        x = np.asarray(arr, dtype=np.float64)
        x_max = np.max(x, axis=-1, keepdims=True)
        exp_x = np.exp(x - x_max)
        probs = exp_x / np.sum(exp_x, axis=-1, keepdims=True)
        blended_probs += float(w) * probs
    return np.log(np.clip(blended_probs, 1e-12, None)).astype(np.float32)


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


def evaluate_teacher_forced_ensemble(
    loaded_models: Sequence[tuple[nn.Module, config.SelectionExperimentConfig]],
    charts_by_model: Sequence[Sequence[datasets.SelectionChart]],
    weights: Sequence[float],
    *,
    blend_mode: str = "probs",
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate weighted teacher-forced ensemble predictions across charts.

    Args:
        loaded_models: Sequence of ``(model, experiment_config)`` pairs.
        charts_by_model: Per-model aligned chart lists.
        weights: Normalized weights summing to 1.0.
        blend_mode: ``"probs"`` or ``"logits"``.
        device: Compute device.

    Returns:
        Dictionary with ``micro``, ``macro``, and ``by_difficulty`` metrics.
    """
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

    ref_charts = charts_by_model[0]
    for c_idx, ref_chart in enumerate(ref_charts):
        if ref_chart.n_steps == 0:
            continue
        per_model_logits = [
            evaluation.predict_chart_logits(
                mdl,
                charts_by_model[m_idx][c_idx],
                exp,
                device=device,
            )
            for m_idx, (mdl, exp) in enumerate(loaded_models)
        ]
        ens_logits = blend_logits(per_model_logits, weights, mode=blend_mode)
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


@dataclasses.dataclass
class _EnsembleMemberState:
    """Per-model decoding state during step-by-step autoregressive ensemble gen.

    Attributes:
        model: Selection model in eval mode.
        experiment: Matching experiment config.
        chart: Model-aligned :class:`SelectionChart`.
        aux_base: Precomputed non-causal auxiliary matrix ``(N, aux_dim)``.
        aux_hist: Causal step-by-step auxiliary matrix ``(N, aux_dim)``.
        step_audio_full: Optional pre-gathered step audio windows.
        pre_audio_ctx: Optional pre-encoded ITGPT audio context tensor.
        motif_idx: Optional precomputed causal phrase-MERT motif index.
        ddc_hidden: Optional incremental LSTM state for DDC models.
    """

    model: nn.Module
    experiment: config.SelectionExperimentConfig
    chart: datasets.SelectionChart
    aux_base: np.ndarray
    aux_hist: np.ndarray
    step_audio_full: np.ndarray | None
    pre_audio_ctx: torch.Tensor | None
    motif_idx: motif.CausalMotifIndex | None = None
    ddc_hidden: tuple[torch.Tensor, torch.Tensor] | None = None


def _init_member_state(
    model: nn.Module,
    experiment: config.SelectionExperimentConfig,
    chart: datasets.SelectionChart,
    *,
    device: torch.device,
) -> _EnsembleMemberState:
    """Prepare precomputed audio/aux buffers for one ensemble member on ``chart``.

    Args:
        model: Selection model.
        experiment: Experiment config for ``model``.
        chart: Aligned chart for ``model``.
        device: Compute device.

    Returns:
        Initialized :class:`_EnsembleMemberState`.
    """
    model.eval()
    ds = experiment.dataset
    mc = experiment.model
    n = chart.n_steps
    aux_base = datasets.build_aux_features(chart, ds, mirror_mode=0)
    step_audio_full: np.ndarray | None = None
    if ds.audio_feature_type != constants.AUDIO_TYPE_NONE:
        song_audio = chart.load_song_audio()
        assert song_audio is not None
        step_audio_full = datasets.gather_step_audio_windows(
            song_audio, chart.times_sec, radius=ds.audio_radius
        )
    pre_audio_ctx: torch.Tensor | None = None
    if (
        mc.model_type == constants.MODEL_TYPE_ITGPT
        and step_audio_full is not None
        and n <= int(ds.context_len)
        and isinstance(model, models.ItgptSelectionModel)
    ):
        with torch.no_grad():
            pre_audio_ctx, _ = model.encode_audio_context(
                torch.from_numpy(step_audio_full[np.newaxis]).to(device).float(),
                torch.from_numpy(aux_base[np.newaxis]).to(device),
            )
    motif_idx = (
        chart.get_motif_index(
            min_lag_beats=ds.motif_min_lag_beats,
            min_sim=ds.motif_min_sim,
            top_k=ds.active_motif_top_k,
            fallback_min_lag_beats=ds.active_motif_fallback_min_lag_beats,
        )
        if ds.use_motif_input
        else None
    )
    return _EnsembleMemberState(
        model=model,
        experiment=experiment,
        chart=chart,
        aux_base=aux_base,
        aux_hist=np.zeros((n, ds.aux_dim), dtype=np.float32),
        step_audio_full=step_audio_full,
        pre_audio_ctx=pre_audio_ctx,
        motif_idx=motif_idx,
    )


@torch.no_grad()
def _step_member_logits(
    state: _EnsembleMemberState,
    t_idx: int,
    *,
    generated: Sequence[int],
    holding: np.ndarray,
    last_active_beat: np.ndarray,
    has_active: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Run one causal step for an ensemble member and return ``(256,)`` logits.

    Args:
        state: Member decoding state.
        t_idx: Current step index.
        generated: Previously emitted arrow codes.
        holding: Current 4-panel binary hold-state vector.
        last_active_beat: Beat timestamps of each panel's last active press.
        has_active: Boolean mask of panels active prior to ``t_idx``.
        device: Compute device.

    Returns:
        Float32 array of raw step logits of shape ``(256,)``.
    """
    ds = state.experiment.dataset
    mc = state.experiment.model
    n = state.chart.n_steps

    row = state.aux_base[t_idx].copy()
    if ds.hold_state_slice is not None:
        h_lo, h_hi = ds.hold_state_slice
        row[h_lo:h_hi] = holding
    if ds.panel_recency_slice is not None:
        r_lo, r_hi = ds.panel_recency_slice
        row[r_lo:r_hi] = hold_state.panel_recency_features(
            last_active_beat, has_active, float(state.chart.beats[t_idx])
        )
    if ds.motif_slice is not None and state.motif_idx is not None:
        m_lo, m_hi = ds.motif_slice
        row[m_lo:m_hi] = motif.motif_features_for_step(
            t_idx,
            generated,
            state.motif_idx,
            min_sim=ds.motif_min_sim,
            version=ds.motif_version,
        )
    state.aux_hist[t_idx] = row

    if mc.model_type == constants.MODEL_TYPE_DDC:
        prev_tok = constants.START_TOKEN_ID if t_idx == 0 else int(generated[-1])
        prev_t = torch.tensor([[prev_tok]], dtype=torch.long, device=device)
        aux_t = torch.from_numpy(row[np.newaxis, np.newaxis, :]).to(device)
        out = state.model(prev_t, aux_t, hidden=state.ddc_hidden)
        state.ddc_hidden = out["hidden"]
        return out["logits"][0, 0].detach().cpu().numpy()

    ctx = int(ds.context_len)
    seq_in = [constants.START_TOKEN_ID, *generated]
    if mc.model_type == constants.MODEL_TYPE_DDCL:
        k_steps = int(ds.ddcl_audio_steps)
        prev_win = np.full((1, ctx), constants.BLANK_TOKEN_ID, dtype=np.int64)
        aux_win = np.zeros((1, ctx, ds.aux_dim), dtype=np.float32)
        src_start = max(0, t_idx - ctx + 1)
        length = t_idx - src_start + 1
        prev_win[0, ctx - length :] = seq_in[src_start : t_idx + 1]
        aux_win[0, ctx - length :] = state.aux_hist[src_start : t_idx + 1]
        kwargs: dict[str, Any] = {}
        if state.step_audio_full is not None:
            tail_shape = state.step_audio_full.shape[1:]
            past_a = np.zeros(
                (1, k_steps, *tail_shape), dtype=state.step_audio_full.dtype
            )
            fut_a = np.zeros(
                (1, k_steps, *tail_shape), dtype=state.step_audio_full.dtype
            )
            p_start = max(0, t_idx - k_steps + 1)
            p_len = t_idx - p_start + 1
            past_a[0, k_steps - p_len :] = state.step_audio_full[p_start : t_idx + 1]
            f_end = min(n - 1, t_idx + k_steps - 1)
            f_len = f_end - t_idx + 1
            fut_a[0, k_steps - f_len :] = state.step_audio_full[t_idx : f_end + 1][::-1]
            kwargs["past_audio"] = torch.from_numpy(past_a).to(device).float()
            kwargs["future_audio"] = torch.from_numpy(fut_a).to(device).float()
        if mc.use_ddcl_future_rhythm:
            fut_r = datasets.build_ddcl_future_rhythm(
                state.chart, np.array([t_idx], dtype=np.int64), k_steps
            )
            kwargs["future_rhythm"] = torch.from_numpy(fut_r).to(device)
        out = state.model(
            torch.from_numpy(prev_win).to(device),
            torch.from_numpy(aux_win).to(device),
            **kwargs,
        )
        return out["logits"][0].detach().cpu().numpy()

    start = max(0, t_idx - ctx + 1)
    prev_slice = np.asarray(seq_in[start : t_idx + 1], dtype=np.int64)[np.newaxis, :]
    aux_slice = state.aux_hist[start : t_idx + 1][np.newaxis, :, :]
    prev_t = torch.from_numpy(prev_slice).to(device)
    aux_t = torch.from_numpy(aux_slice).to(device)
    if state.pre_audio_ctx is not None:
        out = state.model(
            prev_t,
            aux_t,
            audio_ctx=state.pre_audio_ctx,
            return_future=False,
        )
    else:
        aud_t = (
            torch.from_numpy(state.step_audio_full[start : t_idx + 1][np.newaxis])
            .to(device)
            .float()
            if state.step_audio_full is not None
            else None
        )
        out = state.model(prev_t, aux_t, step_audio=aud_t, return_future=False)
    return out["logits"][0, -1].detach().cpu().numpy()


@torch.no_grad()
def generate_chart_ensemble_autoregressive(
    loaded_models: Sequence[tuple[nn.Module, config.SelectionExperimentConfig]],
    chart_variants: Sequence[datasets.SelectionChart],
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
) -> np.ndarray:
    """Autoregressively decode one chart with a weighted multi-model ensemble.

    Args:
        loaded_models: Sequence of ``(model, experiment_config)`` pairs.
        chart_variants: Aligned :class:`SelectionChart` instances per model.
        weights: Normalized model weights summing to 1.0.
        blend_mode: ``"probs"`` or ``"logits"``.
        device: Compute device.
        greedy: Argmax when True; nucleus sampling otherwise.
        temperature: Sampling temperature when ``greedy=False``.
        top_p: Nucleus threshold when ``greedy=False``.
        enforce_validity: Enforce 4-panel StepMania hold-state validity mask.
        repetition_penalty_base: N-gram repetition penalty base.
        seed: Sampling RNG seed.

    Returns:
        Generated int64 arrow codes of shape ``(N,)``.
    """
    ref_chart = chart_variants[0]
    n = ref_chart.n_steps
    if n == 0:
        return np.zeros(0, dtype=np.int64)

    states = [
        _init_member_state(mdl, exp, ch, device=device)
        for (mdl, exp), ch in zip(loaded_models, chart_variants, strict=True)
    ]
    rng = np.random.default_rng(int(seed))
    generated: list[int] = []
    holding = np.zeros((constants.N_PANELS,), dtype=np.float32)
    last_active_beat = np.zeros((constants.N_PANELS,), dtype=np.float64)
    has_active = np.zeros((constants.N_PANELS,), dtype=bool)

    for t in range(n):
        step_logits = [
            _step_member_logits(
                st,
                t,
                generated=generated,
                holding=holding,
                last_active_beat=last_active_beat,
                has_active=has_active,
                device=device,
            )
            for st in states
        ]
        ens_logits = blend_logits(step_logits, weights, mode=blend_mode)
        logits_v = evaluation._apply_itgpt_repetition_penalty(
            ens_logits, generated, base=repetition_penalty_base
        )
        if enforce_validity:
            legal = hold_state.valid_action_mask(holding, is_last_step=(t == n - 1))
            logits_v = np.where(legal, logits_v, -1e9)
        code = evaluation._sample_from_logits(
            logits_v, rng, greedy=greedy, temperature=temperature, top_p=top_p
        )
        generated.append(code)
        holding = hold_state.update_hold_state(holding, code)
        last_active_beat, has_active = hold_state.update_panel_recency_state(
            last_active_beat, has_active, code, float(ref_chart.beats[t])
        )
    return np.asarray(generated, dtype=np.int64)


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
