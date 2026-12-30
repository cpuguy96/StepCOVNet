"""Selection dataset evaluation, EMA comparison, and audio-grounding diagnostics."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch import nn

from stepcovnet import runtime
from stepcovnet.core import metrics
from stepcovnet.stage2 import config, constants, datasets
from stepcovnet.stage2.evaluation import batch_dispatch, eval_common


class SelectionEvalAccumulator:
    """Accumulator for per-chart micro, macro, difficulty, and distribution stats."""

    def __init__(self, n_charts: int, audio_corruption: str) -> None:
        self.n_charts = int(n_charts)
        self.audio_corruption = audio_corruption
        self.totals: dict[str, float] = {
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
        self.macro_lists: dict[str, list[float]] = {
            "loss": [],
            "top1_acc": [],
            "top2_acc": [],
            "top3_acc": [],
            "top5_acc": [],
            "hold_acc": [],
            "step_acc": [],
            "tf_hard_validity": [],
        }
        self.by_diff: dict[str, dict[str, float]] = {}
        self.dist_metric = metrics.ArrowDistributionMatchMetric(ignore_class=-1)
        self.kind_metric = metrics.ArrowNoteKindDistributionMetric(ignore_class=-1)

    def add_chart(
        self,
        _c_idx: int,
        chart: datasets.SelectionChart,
        final_logits: np.ndarray,
        _m0_logits: np.ndarray,
    ) -> None:
        """Record metrics for one evaluated chart."""
        eval_common.resolve_facade_hook(
            "_accumulate_chart_eval_metrics",
            batch_dispatch.accumulate_chart_eval_metrics,
        )(
            chart,
            final_logits,
            self.totals,
            self.macro_lists,
            self.by_diff,
            self.dist_metric,
            self.kind_metric,
        )

    def finalize(self) -> dict[str, Any]:
        """Return nested evaluation report dictionary."""
        totals = self.totals
        macro_lists = self.macro_lists
        micro_loss = eval_common.safe_ratio(totals["loss_sum"], totals["n_steps"])
        macro_loss = float(np.mean(macro_lists["loss"])) if macro_lists["loss"] else 0.0
        micro = {
            "n_charts": self.n_charts,
            "n_steps": int(totals["n_steps"]),
            "loss": micro_loss,
            "ppl": float(math.exp(min(micro_loss, 20.0))),
            "top1_acc": eval_common.safe_ratio(totals["top1_hits"], totals["n_steps"]),
            "top2_acc": eval_common.safe_ratio(totals["top2_hits"], totals["n_steps"]),
            "top3_acc": eval_common.safe_ratio(totals["top3_hits"], totals["n_steps"]),
            "top5_acc": eval_common.safe_ratio(totals["top5_hits"], totals["n_steps"]),
            "step_acc": eval_common.safe_ratio(totals["step_hits"], totals["n_step"]),
            "hold_acc": eval_common.safe_ratio(totals["hold_hits"], totals["n_hold"]),
            "hold_start_acc": eval_common.safe_ratio(
                totals["hold_start_hits"], totals["n_hold_start"]
            ),
            "hold_end_acc": eval_common.safe_ratio(
                totals["hold_end_hits"], totals["n_hold_end"]
            ),
            "single_acc": eval_common.safe_ratio(
                totals["single_hits"], totals["n_single"]
            ),
            "jump_acc": eval_common.safe_ratio(totals["jump_hits"], totals["n_jump"]),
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
            "arrow_dist_match": self.dist_metric.result(),
            "note_kind_dist_match": self.kind_metric.result(),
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
        for diff_name, vals in sorted(self.by_diff.items()):
            diff_summary[diff_name] = {
                "n_charts": int(vals["n_charts"]),
                "n_steps": int(vals["n_steps"]),
                "loss": eval_common.safe_ratio(vals["loss_sum"], vals["n_steps"]),
                "top1_acc": eval_common.safe_ratio(vals["top1_hits"], vals["n_steps"]),
                "hold_acc": eval_common.safe_ratio(vals["hold_hits"], vals["n_hold"]),
            }
        return {
            "audio_corruption": self.audio_corruption,
            "micro": micro,
            "macro": macro,
            "by_difficulty": diff_summary,
        }


@torch.inference_mode()
def evaluate_selection_charts(
    model: nn.Module,
    charts: Sequence[datasets.SelectionChart],
    experiment: config.SelectionExperimentConfig,
    *,
    device: torch.device,
    audio_corruption: str = constants.GROUNDING_NONE,
    seed: int = 42,
    k4_tta: bool = False,
    k4_tta_blend_mode: str = "probs",
    k4_tta_keep_step0: bool = False,
    precision: str | None = None,
    eval_chart_batch_size: int = 16,
    tpu_itgpt_window_batch_size: int = 32,
    ddcl_target_steps: int = 1,
    full_left_context: bool = False,
) -> dict[str, Any]:
    """Evaluate a step selection model across ``charts`` on ``M-sel-acc`` + validity.

    Reports both **micro** (step-pooled) and **macro** (chart-averaged) metrics
    matching DDCL Table 2 and ITGPT Table 4, plus hold-start/hold-end splits,
    per-difficulty breakdowns, distribution JSD match, and teacher-forced hard
    validity.

    Args:
        model: Selection model to evaluate.
        charts: Validation charts.
        experiment: Experiment config matching ``model``.
        device: Compute device.
        audio_corruption: ``"none"``, ``"shuffle"``, or ``"zeros"``.
        seed: Base seed for deterministic per-chart ``"shuffle"``.
        k4_tta: When True, average predictions across all 4 Klein-4 mirror
            symmetries via :func:`predict_chart_logits_k4_tta`.
        k4_tta_blend_mode: Blend mode (``"probs"`` or ``"logits"``) used when
            ``k4_tta=True``.
        k4_tta_keep_step0: When True, keep canonical ``m=0`` logits at ``t=0``
            when ``k4_tta=True``.
        precision: Optional inference precision (``"fp32"``, ``"bf16"``,
            ``"fp16"``, ``"auto"``).
        eval_chart_batch_size: Maximum chart/view sequences batched per forward
            pass on CUDA/CPU for ``DDC`` and short ``ITGPT`` (``<= context_len``)
            charts (``1`` disables multi-chart batching). On TPU for ``ITGPT``,
            values ``> 1`` pack sliding windows across charts into static
            ``(tpu_itgpt_window_batch_size, context_len)`` passes; for ``DDCL``,
            values ``> 1`` pack steps into flat ``1024``-step chunks on CUDA
            (``128`` on TPU/CPU).
        tpu_itgpt_window_batch_size: Static TPU batch size for batched ITGPT
            sliding-window evaluation (default ``32``).
        ddcl_target_steps: Number of trailing steps scored per DDCL window
            (default ``1``).
        full_left_context: When True, advance ITGPT sliding windows without
            overwriting earlier high-context step logits.

    Returns:
        Nested evaluation report dictionary.
    """
    acc = SelectionEvalAccumulator(len(charts), audio_corruption)
    eval_common.resolve_facade_hook(
        "_dispatch_charts_logits_batched", batch_dispatch.dispatch_charts_logits_batched
    )(
        model,
        charts,
        experiment,
        device=device,
        audio_corruption=audio_corruption,
        seed=seed,
        k4_tta=k4_tta,
        k4_tta_blend_mode=k4_tta_blend_mode,
        k4_tta_keep_step0=k4_tta_keep_step0,
        precision=precision,
        eval_chart_batch_size=eval_chart_batch_size,
        ddcl_batch_size=None,
        tpu_itgpt_window_batch_size=tpu_itgpt_window_batch_size,
        on_chart_logits=acc.add_chart,
        ddcl_target_steps=ddcl_target_steps,
        full_left_context=full_left_context,
    )
    return acc.finalize()


@torch.inference_mode()
def evaluate_selection_charts_k4_and_m0(
    model: nn.Module,
    charts: Sequence[datasets.SelectionChart],
    experiment: config.SelectionExperimentConfig,
    *,
    device: torch.device,
    audio_corruption: str = constants.GROUNDING_NONE,
    seed: int = 42,
    k4_tta_blend_mode: str = "probs",
    k4_tta_keep_step0: bool = False,
    precision: str | None = None,
    eval_chart_batch_size: int = 16,
    tpu_itgpt_window_batch_size: int = 32,
    capture_logits: bool = False,
    ddcl_target_steps: int = 1,
    full_left_context: bool = False,
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    list[np.ndarray] | None,
    list[np.ndarray] | None,
]:
    """Evaluate 4-way K4-TTA and canonical ``m=0`` metrics in a single batched pass.

    Reuses the ``m=0`` logits computed inside K4-TTA rather than running a
    separate ``k4_tta=False`` pass over ``charts``.

    Args:
        model: Selection model to evaluate.
        charts: Validation charts.
        experiment: Experiment config matching ``model``.
        device: Compute device.
        audio_corruption: ``"none"``, ``"shuffle"``, or ``"zeros"``.
        seed: Base seed for deterministic per-chart ``"shuffle"``.
        k4_tta_blend_mode: Blend mode (``"probs"`` or ``"logits"``).
        k4_tta_keep_step0: When True, keep canonical ``m=0`` logits at ``t=0``.
        precision: Optional inference precision.
        eval_chart_batch_size: Chart/view batch size budget.
        tpu_itgpt_window_batch_size: Static TPU ITGPT window batch size.
        capture_logits: When True, also return aligned per-chart ``(k4, m0)``
            logit arrays for corpus breakdown slicing.
        ddcl_target_steps: Number of trailing steps scored per DDCL window.
        full_left_context: When True, advance ITGPT sliding windows without
            overwriting earlier high-context step logits.

    Returns:
        Tuple ``(k4_report, m0_report, k4_logits, m0_logits)``.
    """
    k4_acc = SelectionEvalAccumulator(len(charts), audio_corruption)
    m0_acc = SelectionEvalAccumulator(len(charts), audio_corruption)
    k4_logits: list[np.ndarray] | None = (
        [np.zeros((0, constants.N_ARROW_CLASSES), dtype=np.float32)] * len(charts)
        if capture_logits
        else None
    )
    m0_logits: list[np.ndarray] | None = (
        [np.zeros((0, constants.N_ARROW_CLASSES), dtype=np.float32)] * len(charts)
        if capture_logits
        else None
    )

    def _on_chart(
        c_idx: int,
        chart: datasets.SelectionChart,
        final_lg: np.ndarray,
        m0_lg: np.ndarray,
    ) -> None:
        k4_acc.add_chart(c_idx, chart, final_lg, m0_lg)
        m0_acc.add_chart(c_idx, chart, m0_lg, m0_lg)
        if k4_logits is not None and m0_logits is not None:
            k4_logits[c_idx] = final_lg
            m0_logits[c_idx] = m0_lg

    eval_common.resolve_facade_hook(
        "_dispatch_charts_logits_batched", batch_dispatch.dispatch_charts_logits_batched
    )(
        model,
        charts,
        experiment,
        device=device,
        audio_corruption=audio_corruption,
        seed=seed,
        k4_tta=True,
        k4_tta_blend_mode=k4_tta_blend_mode,
        k4_tta_keep_step0=k4_tta_keep_step0,
        precision=precision,
        eval_chart_batch_size=eval_chart_batch_size,
        ddcl_batch_size=None,
        tpu_itgpt_window_batch_size=tpu_itgpt_window_batch_size,
        on_chart_logits=_on_chart,
        ddcl_target_steps=ddcl_target_steps,
        full_left_context=full_left_context,
    )
    return k4_acc.finalize(), m0_acc.finalize(), k4_logits, m0_logits


@torch.inference_mode()
def evaluate_selection_charts_with_ema(
    model: nn.Module,
    charts: Sequence[datasets.SelectionChart],
    experiment: config.SelectionExperimentConfig,
    *,
    ema: runtime.ModelEMA,
    ema_target_model: nn.Module | None = None,
    device: torch.device,
    audio_corruption: str = constants.GROUNDING_NONE,
    seed: int = 42,
    k4_tta: bool = False,
    k4_tta_blend_mode: str = "probs",
    k4_tta_keep_step0: bool = False,
    precision: str | None = None,
    eval_chart_batch_size: int = 16,
    tpu_itgpt_window_batch_size: int = 32,
    ddcl_target_steps: int = 1,
    full_left_context: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate both live and EMA weights while sharing device-resident batches.

    Eliminates duplicate ``datasets.build_ddcl_step_examples`` CPU gathers and
    H2D copies on CUDA/CPU dual-EMA validation epochs while guaranteeing
    bit-exact parity against separate :func:`evaluate_selection_charts` calls.
    On TPU devices, runs sequential compiled passes with explicit device sync.

    Args:
        model: Evaluation model (raw ``nn.Module`` or compiled wrapper).
        charts: Validation charts.
        experiment: Matching experiment config.
        ema: Exponential moving average tracker containing ``shadow`` tensors.
        ema_target_model: Underlying uncompiled ``nn.Module`` owning parameters
            tracked by ``ema`` (defaults to ``model._orig_mod`` or ``model``).
        device: Compute device.
        audio_corruption: ``"none"``, ``"shuffle"``, or ``"zeros"``.
        seed: Base seed for deterministic per-chart ``"shuffle"``.
        k4_tta: Enable 4-way Klein-4 TTA averaging.
        k4_tta_blend_mode: Blend mode when ``k4_tta=True``.
        k4_tta_keep_step0: Preserve canonical ``m=0`` logits at ``t=0``.
        precision: Optional inference precision.
        eval_chart_batch_size: Chart/view batch size budget.
        tpu_itgpt_window_batch_size: Static TPU ITGPT window batch size.
        ddcl_target_steps: Number of trailing steps scored per DDCL window.
        full_left_context: When True, advance ITGPT sliding windows without
            overwriting earlier high-context step logits.

    Returns:
        Tuple ``(raw_report, ema_report)`` identical in structure to
        :func:`evaluate_selection_charts`.
    """
    target_mod = (
        ema_target_model
        if ema_target_model is not None
        else getattr(model, "_orig_mod", model)
    )
    if runtime.is_tpu_device(device):
        raw_report = eval_common.resolve_facade_hook(
            "evaluate_selection_charts", evaluate_selection_charts
        )(
            model,
            charts,
            experiment,
            device=device,
            audio_corruption=audio_corruption,
            seed=seed,
            k4_tta=k4_tta,
            k4_tta_blend_mode=k4_tta_blend_mode,
            k4_tta_keep_step0=k4_tta_keep_step0,
            precision=precision,
            eval_chart_batch_size=eval_chart_batch_size,
            tpu_itgpt_window_batch_size=tpu_itgpt_window_batch_size,
            full_left_context=full_left_context,
        )
        with ema.average_parameters(target_mod):
            runtime.synchronize(device)
            ema_report = eval_common.resolve_facade_hook(
                "evaluate_selection_charts", evaluate_selection_charts
            )(
                model,
                charts,
                experiment,
                device=device,
                audio_corruption=audio_corruption,
                seed=seed,
                k4_tta=k4_tta,
                k4_tta_blend_mode=k4_tta_blend_mode,
                k4_tta_keep_step0=k4_tta_keep_step0,
                precision=precision,
                eval_chart_batch_size=eval_chart_batch_size,
                tpu_itgpt_window_batch_size=tpu_itgpt_window_batch_size,
                full_left_context=full_left_context,
            )
        return raw_report, ema_report

    raw_acc = SelectionEvalAccumulator(len(charts), audio_corruption)
    ema_acc = SelectionEvalAccumulator(len(charts), audio_corruption)
    swapper = eval_common.EmaParamSwapper(target_mod, ema)
    try:
        eval_common.resolve_facade_hook(
            "_dispatch_charts_logits_batched",
            batch_dispatch.dispatch_charts_logits_batched,
        )(
            model,
            charts,
            experiment,
            device=device,
            audio_corruption=audio_corruption,
            seed=seed,
            k4_tta=k4_tta,
            k4_tta_blend_mode=k4_tta_blend_mode,
            k4_tta_keep_step0=k4_tta_keep_step0,
            precision=precision,
            eval_chart_batch_size=eval_chart_batch_size,
            ddcl_batch_size=None,
            tpu_itgpt_window_batch_size=tpu_itgpt_window_batch_size,
            on_chart_logits=raw_acc.add_chart,
            ema_swapper=swapper,
            on_ema_chart_logits=ema_acc.add_chart,
            ddcl_target_steps=ddcl_target_steps,
            full_left_context=full_left_context,
        )
    finally:
        swapper.release()
    return raw_acc.finalize(), ema_acc.finalize()


def diagnose_selection_grounding(
    model: nn.Module,
    charts: Sequence[datasets.SelectionChart],
    experiment: config.SelectionExperimentConfig,
    *,
    device: torch.device,
    seed: int = 42,
    precision: str | None = None,
    precomputed_none: dict[str, Any] | None = None,
    ddcl_target_steps: int = 1,
    full_left_context: bool = False,
) -> dict[str, Any]:
    """Run ``M-grounding`` (``none``, ``shuffle``, ``zeros``) on step selection.

    Args:
        model: Selection model to diagnose.
        charts: Evaluation charts.
        experiment: Matching experiment config.
        device: Compute device.
        seed: Deterministic seed for ``"shuffle"``.
        precision: Optional inference precision (``"fp32"``, ``"bf16"``,
            ``"fp16"``, ``"auto"``).
        precomputed_none: Optional precomputed uncorrupted ``"none"`` report to
            reuse instead of re-evaluating clean validation logits.
        ddcl_target_steps: Number of trailing steps scored per DDCL window.
        full_left_context: When True, advance ITGPT sliding windows without
            overwriting earlier high-context step logits.

    Returns:
        Dictionary containing full reports for each mode plus ``none - corrupt``
        accuracy drops and loss increases.
    """
    reports = {
        mode: (
            precomputed_none
            if (mode == constants.GROUNDING_NONE and precomputed_none is not None)
            else eval_common.resolve_facade_hook(
                "evaluate_selection_charts", evaluate_selection_charts
            )(
                model,
                charts,
                experiment,
                device=device,
                audio_corruption=mode,
                seed=seed,
                precision=precision,
                ddcl_target_steps=ddcl_target_steps,
                full_left_context=full_left_context,
            )
        )
        for mode in constants.VALID_GROUNDING_MODES
    }
    base = reports[constants.GROUNDING_NONE]["micro"]
    shuf = reports[constants.GROUNDING_SHUFFLE]["micro"]
    zeros = reports[constants.GROUNDING_ZEROS]["micro"]
    return {
        "modes": reports,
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


__all__ = [
    "SelectionEvalAccumulator",
    "evaluate_selection_charts",
    "evaluate_selection_charts_k4_and_m0",
    "evaluate_selection_charts_with_ema",
    "diagnose_selection_grounding",
]
