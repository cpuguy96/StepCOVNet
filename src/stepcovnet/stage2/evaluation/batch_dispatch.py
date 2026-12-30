"""Batched multi-chart logit dispatch and selection accuracy accumulation."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
import torch
from torch import nn

from stepcovnet import runtime
from stepcovnet.core import metrics
from stepcovnet.stage2 import config, constants, datasets
from stepcovnet.stage2.evaluation import (
    chart_eval,
    ddcl_eval_dispatch,
    eval_common,
    itgpt_eval,
    sampling,
)


def accumulate_chart_eval_metrics(
    chart: datasets.SelectionChart,
    logits: np.ndarray,
    totals: dict[str, float],
    macro_lists: dict[str, list[float]],
    by_diff: dict[str, dict[str, float]],
    dist_metric: metrics.ArrowDistributionMatchMetric,
    kind_metric: metrics.ArrowNoteKindDistributionMetric,
) -> None:
    """Update micro/macro/difficulty/distribution accumulators for one chart."""
    scores = chart_eval.score_chart_logits(logits, chart.arrow_codes)
    if scores["n_steps"] <= 0.0:
        return
    for k in totals:
        totals[k] += scores[k]
    for k in macro_lists:
        val = scores[k]
        if not math.isnan(val):
            macro_lists[k].append(val)

    d_acc = by_diff.setdefault(
        chart.difficulty,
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

    yt = chart.arrow_codes[np.newaxis, :]
    yp = logits[np.newaxis, :, :]
    dist_metric.update_state(yt, yp)
    kind_metric.update_state(yt, yp)


def emit_single_pair_logits(
    eval_model: nn.Module,
    single_pairs: Sequence[tuple[int, datasets.SelectionChart]],
    experiment: config.SelectionExperimentConfig,
    *,
    device: torch.device,
    audio_corruption: str,
    seed: int,
    k4_tta: bool,
    k4_tta_blend_mode: str,
    k4_tta_keep_step0: bool,
    precision: str | None,
    ddcl_batch_size: int | None,
    tpu_itgpt_window_batch_size: int,
    on_chart_logits: Callable[
        [int, datasets.SelectionChart, np.ndarray, np.ndarray], None
    ],
    full_left_context: bool = False,
) -> None:
    """Evaluate single-chart fallback pairs and emit logits via callback."""
    for c_idx, chart in single_pairs:
        if k4_tta:
            final_logits, m0_logits = chart_eval.predict_chart_logits_k4_with_m0(
                eval_model,
                chart,
                experiment,
                device=device,
                blend_mode=k4_tta_blend_mode,
                audio_corruption=audio_corruption,
                corruption_seed=int(seed) + c_idx,
                ddcl_batch_size=ddcl_batch_size,
                keep_step0=k4_tta_keep_step0,
                precision=precision,
                tpu_itgpt_window_batch_size=tpu_itgpt_window_batch_size,
                full_left_context=full_left_context,
            )
            on_chart_logits(c_idx, chart, final_logits, m0_logits)
        else:
            logits = chart_eval.predict_chart_logits(
                eval_model,
                chart,
                experiment,
                device=device,
                audio_corruption=audio_corruption,
                corruption_seed=int(seed) + c_idx,
                ddcl_batch_size=ddcl_batch_size,
                precision=precision,
                tpu_itgpt_window_batch_size=tpu_itgpt_window_batch_size,
                full_left_context=full_left_context,
            )
            on_chart_logits(c_idx, chart, logits, logits)


def dispatch_charts_logits_batched(
    model: nn.Module,
    charts: Sequence[datasets.SelectionChart],
    experiment: config.SelectionExperimentConfig,
    *,
    device: torch.device,
    audio_corruption: str,
    seed: int,
    k4_tta: bool,
    k4_tta_blend_mode: str,
    k4_tta_keep_step0: bool,
    precision: str | None,
    eval_chart_batch_size: int,
    ddcl_batch_size: int | None,
    tpu_itgpt_window_batch_size: int,
    on_chart_logits: Callable[
        [int, datasets.SelectionChart, np.ndarray, np.ndarray], None
    ],
    ema_swapper: eval_common.EmaParamSwapper | None = None,
    on_ema_chart_logits: Callable[
        [int, datasets.SelectionChart, np.ndarray, np.ndarray], None
    ]
    | None = None,
    ddcl_target_steps: int = 1,
    full_left_context: bool = False,
) -> None:
    """Evaluate ``charts`` in batches and stream ``(idx, chart, final, m0)`` logits."""
    if not charts:
        return
    if k4_tta and k4_tta_blend_mode not in sampling.VALID_ENSEMBLE_BLEND_MODES:
        raise ValueError(
            f"blend_mode must be in {sampling.VALID_ENSEMBLE_BLEND_MODES}, "
            f"got {k4_tta_blend_mode!r}"
        )

    eval_model = model
    use_tpu = runtime.is_tpu_device(device)
    if (
        use_tpu
        and experiment.model.model_type
        in (*sampling.SEQ_ATTN_MODEL_TYPES, *constants.DDCL_MODEL_TYPES)
        and not hasattr(model, "_orig_mod")
    ):
        eval_model = runtime.compile_for_device(model, device)
    has_dual_ema = ema_swapper is not None and on_ema_chart_logits is not None
    if use_tpu and has_dual_ema:
        raise ValueError("Shared dual-EMA batching is not supported on TPU devices")

    mc = experiment.model
    ds = experiment.dataset
    ctx = int(ds.context_len)
    eff_bs = max(1, int(eval_chart_batch_size))
    exact_k4_dedup = bool(k4_tta) and (mc.model_type in constants.EXACT_K4_MODEL_TYPES)
    eff_k4_tta = bool(k4_tta) and not exact_k4_dedup
    eval_amp = eval_common.resolve_facade_hook(
        "_resolve_eval_amp_dtype", eval_common.resolve_eval_amp_dtype
    )(device, precision)

    non_empty: list[tuple[int, datasets.SelectionChart]] = []
    for c_idx, chart in enumerate(charts):
        if int(chart.n_steps) == 0:
            empty = np.zeros((0, constants.N_ARROW_CLASSES), dtype=np.float32)
            on_chart_logits(c_idx, chart, empty, empty.copy())
            if on_ema_chart_logits is not None:
                on_ema_chart_logits(c_idx, chart, empty.copy(), empty.copy())
        else:
            non_empty.append((c_idx, chart))
    if not non_empty:
        return

    emit_live_logits = on_chart_logits
    emit_ema_logits = on_ema_chart_logits
    if exact_k4_dedup:

        def _wrap_exact_k4_cb(
            cb: Callable[[int, datasets.SelectionChart, np.ndarray, np.ndarray], None],
        ) -> Callable[[int, datasets.SelectionChart, np.ndarray, np.ndarray], None]:
            def _wrapped(
                c_idx: int,
                chart: datasets.SelectionChart,
                final_lg: np.ndarray,
                m0_lg: np.ndarray,
            ) -> None:
                norm_lg = sampling.blend_selection_logits(
                    [final_lg],
                    sampling.normalize_ensemble_weights(1, None),
                    mode=k4_tta_blend_mode,
                )
                if k4_tta_keep_step0 and norm_lg.shape[0] > 0:
                    norm_lg = norm_lg.copy()
                    norm_lg[0] = m0_lg[0]
                cb(c_idx, chart, norm_lg, m0_lg)

            return _wrapped

        emit_live_logits = _wrap_exact_k4_cb(on_chart_logits)
        if on_ema_chart_logits is not None:
            emit_ema_logits = _wrap_exact_k4_cb(on_ema_chart_logits)

    if mc.model_type in constants.DDCL_MODEL_TYPES and eff_bs > 1:
        eval_common.resolve_facade_hook(
            "_dispatch_ddcl_charts_flattened",
            ddcl_eval_dispatch.dispatch_ddcl_charts_flattened,
        )(
            eval_model,
            non_empty,
            experiment,
            device=device,
            audio_corruption=audio_corruption,
            seed=seed,
            k4_tta=eff_k4_tta,
            k4_tta_blend_mode=k4_tta_blend_mode,
            k4_tta_keep_step0=k4_tta_keep_step0,
            eval_amp=eval_amp,
            use_tpu=use_tpu,
            ddcl_batch_size=ddcl_batch_size,
            on_chart_logits=emit_live_logits,
            ema_swapper=ema_swapper if has_dual_ema else None,
            on_ema_chart_logits=emit_ema_logits if has_dual_ema else None,
            ddcl_target_steps=ddcl_target_steps,
        )
        return

    if use_tpu and mc.model_type in sampling.SEQ_ATTN_MODEL_TYPES and eff_bs > 1:
        eval_common.resolve_facade_hook(
            "_dispatch_itgpt_charts_window_batched",
            itgpt_eval.dispatch_itgpt_charts_window_batched,
        )(
            eval_model,
            non_empty,
            experiment,
            device=device,
            audio_corruption=audio_corruption,
            seed=seed,
            k4_tta=eff_k4_tta,
            k4_tta_blend_mode=k4_tta_blend_mode,
            k4_tta_keep_step0=k4_tta_keep_step0,
            eval_amp=eval_amp,
            window_batch_size=tpu_itgpt_window_batch_size,
            pad_to_ctx=True,
            on_chart_logits=emit_live_logits,
            full_left_context=full_left_context,
        )
        return

    can_batch = (
        (not use_tpu)
        and eff_bs > 1
        and mc.model_type in (constants.MODEL_TYPE_DDC, *sampling.SEQ_ATTN_MODEL_TYPES)
    )
    batched_pairs: list[tuple[int, datasets.SelectionChart]] = []
    single_pairs: list[tuple[int, datasets.SelectionChart]] = []
    for c_idx, chart in non_empty:
        n = int(chart.n_steps)
        if can_batch and (mc.model_type == constants.MODEL_TYPE_DDC or n <= ctx):
            batched_pairs.append((c_idx, chart))
        else:
            single_pairs.append((c_idx, chart))

    if batched_pairs:
        m_cnt = len(constants.MIRROR_MODES) if eff_k4_tta else 1
        chunk_bs = max(1, eff_bs // m_cnt)
        batched_pairs.sort(key=lambda item: (int(item[1].n_steps), item[0]))
        for start in range(0, len(batched_pairs), chunk_bs):
            chunk = batched_pairs[start : start + chunk_bs]
            raw_res, ema_res = chart_eval.predict_selection_chart_batch(
                eval_model,
                chunk,
                experiment,
                device=device,
                audio_corruption=audio_corruption,
                seed=seed,
                k4_tta=eff_k4_tta,
                k4_tta_blend_mode=k4_tta_blend_mode,
                k4_tta_keep_step0=k4_tta_keep_step0,
                eval_amp=eval_amp,
                ema_swapper=ema_swapper if has_dual_ema else None,
            )
            for orig_idx, chart, final_logits, m0_logits in raw_res:
                emit_live_logits(orig_idx, chart, final_logits, m0_logits)
            if ema_res is not None and emit_ema_logits is not None:
                for orig_idx, chart, final_logits, m0_logits in ema_res:
                    emit_ema_logits(orig_idx, chart, final_logits, m0_logits)

    if single_pairs:
        if can_batch and mc.model_type in sampling.SEQ_ATTN_MODEL_TYPES:
            eval_common.resolve_facade_hook(
                "_dispatch_itgpt_charts_window_batched",
                itgpt_eval.dispatch_itgpt_charts_window_batched,
            )(
                eval_model,
                single_pairs,
                experiment,
                device=device,
                audio_corruption=audio_corruption,
                seed=seed,
                k4_tta=eff_k4_tta,
                k4_tta_blend_mode=k4_tta_blend_mode,
                k4_tta_keep_step0=k4_tta_keep_step0,
                eval_amp=eval_amp,
                window_batch_size=eff_bs,
                pad_to_ctx=False,
                on_chart_logits=emit_live_logits,
                full_left_context=full_left_context,
            )
            if has_dual_ema:
                assert ema_swapper is not None and emit_ema_logits is not None
                with ema_swapper:
                    eval_common.resolve_facade_hook(
                        "_dispatch_itgpt_charts_window_batched",
                        itgpt_eval.dispatch_itgpt_charts_window_batched,
                    )(
                        eval_model,
                        single_pairs,
                        experiment,
                        device=device,
                        audio_corruption=audio_corruption,
                        seed=seed,
                        k4_tta=eff_k4_tta,
                        k4_tta_blend_mode=k4_tta_blend_mode,
                        k4_tta_keep_step0=k4_tta_keep_step0,
                        eval_amp=eval_amp,
                        window_batch_size=eff_bs,
                        pad_to_ctx=False,
                        on_chart_logits=emit_ema_logits,
                        full_left_context=full_left_context,
                    )
        else:
            eval_common.resolve_facade_hook(
                "_emit_single_pair_logits", emit_single_pair_logits
            )(
                eval_model,
                single_pairs,
                experiment,
                device=device,
                audio_corruption=audio_corruption,
                seed=seed,
                k4_tta=eff_k4_tta,
                k4_tta_blend_mode=k4_tta_blend_mode,
                k4_tta_keep_step0=k4_tta_keep_step0,
                precision=precision,
                ddcl_batch_size=ddcl_batch_size,
                tpu_itgpt_window_batch_size=tpu_itgpt_window_batch_size,
                on_chart_logits=emit_live_logits,
                full_left_context=full_left_context,
            )
            if has_dual_ema:
                assert ema_swapper is not None and emit_ema_logits is not None
                with ema_swapper:
                    eval_common.resolve_facade_hook(
                        "_emit_single_pair_logits", emit_single_pair_logits
                    )(
                        eval_model,
                        single_pairs,
                        experiment,
                        device=device,
                        audio_corruption=audio_corruption,
                        seed=seed,
                        k4_tta=eff_k4_tta,
                        k4_tta_blend_mode=k4_tta_blend_mode,
                        k4_tta_keep_step0=k4_tta_keep_step0,
                        precision=precision,
                        ddcl_batch_size=ddcl_batch_size,
                        tpu_itgpt_window_batch_size=tpu_itgpt_window_batch_size,
                        on_chart_logits=emit_ema_logits,
                        full_left_context=full_left_context,
                    )


@torch.inference_mode()
def predict_charts_logits_batched(
    model: nn.Module,
    charts: Sequence[datasets.SelectionChart],
    experiment: config.SelectionExperimentConfig,
    *,
    device: torch.device,
    k4_tta: bool = False,
    blend_mode: str = "probs",
    k4_tta_keep_step0: bool = False,
    eval_chart_batch_size: int = 16,
    ddcl_batch_size: int | None = None,
    precision: str | None = None,
    audio_corruption: str = constants.GROUNDING_NONE,
    seed: int = 42,
    tpu_itgpt_window_batch_size: int = 32,
    ddcl_target_steps: int = 1,
    full_left_context: bool = False,
) -> list[np.ndarray]:
    """Run batched teacher-forced inference across ``charts`` returning ordered logits.

    Uses the unified batched engines: right-padded multi-chart batches for
    ``DDC`` and short ``ITGPT`` charts, flattened step-row batches for
    ``DDCL``, and multi-chart sliding-window batches for long ``ITGPT`` charts
    (and static TPU windows). Restores exact original ``charts`` ordering.

    Args:
        model: Selection model in eval mode.
        charts: Sequence of charts to score.
        experiment: Matching experiment configuration.
        device: Compute device.
        k4_tta: Enable 4-way Klein-4 equivariant TTA averaging per chart.
        blend_mode: ``"probs"`` (default) or ``"logits"`` for K4-TTA blending.
        k4_tta_keep_step0: Preserve canonical ``m=0`` logits at step ``t=0``.
        eval_chart_batch_size: Chart/view batch budget for DDC/ITGPT
            (``1`` disables multi-chart batching).
        ddcl_batch_size: Step-row batch budget for flattened DDCL inference
            (``None`` resolves to ``1024`` on CUDA, ``128`` on TPU/CPU).
        precision: Optional inference precision (``"fp32"``, ``"bf16"``,
            ``"fp16"``, ``"auto"``).
        audio_corruption: ``"none"``, ``"shuffle"``, or ``"zeros"``.
        seed: Base seed for deterministic per-chart ``"shuffle"``.
        tpu_itgpt_window_batch_size: Static TPU ITGPT window batch size.
        ddcl_target_steps: Number of trailing steps scored per DDCL window
            (default ``1``; set ``> 1`` on non-TPU for multi-target speedup).
        full_left_context: When True, advance ITGPT sliding windows without
            overwriting earlier high-context step logits.

    Returns:
        List of float32 arrays, one ``(chart.n_steps, 256)`` array per chart
        in ``charts``.
    """
    outputs: list[np.ndarray | None] = [None] * len(charts)

    def _collect(
        c_idx: int,
        _chart: datasets.SelectionChart,
        final_logits: np.ndarray,
        _m0_logits: np.ndarray,
    ) -> None:
        outputs[c_idx] = final_logits

    eval_common.resolve_facade_hook(
        "_dispatch_charts_logits_batched", dispatch_charts_logits_batched
    )(
        model,
        charts,
        experiment,
        device=device,
        audio_corruption=audio_corruption,
        seed=seed,
        k4_tta=k4_tta,
        k4_tta_blend_mode=blend_mode,
        k4_tta_keep_step0=k4_tta_keep_step0,
        precision=precision,
        eval_chart_batch_size=eval_chart_batch_size,
        ddcl_batch_size=ddcl_batch_size,
        tpu_itgpt_window_batch_size=tpu_itgpt_window_batch_size,
        on_chart_logits=_collect,
        ddcl_target_steps=ddcl_target_steps,
        full_left_context=full_left_context,
    )
    resolved: list[np.ndarray] = []
    for arr in outputs:
        assert arr is not None
        resolved.append(arr)
    return resolved


@torch.inference_mode()
def predict_charts_logits_single_and_k4_batched(
    model: nn.Module,
    charts: Sequence[datasets.SelectionChart],
    experiment: config.SelectionExperimentConfig,
    *,
    device: torch.device,
    blend_mode: str = "probs",
    k4_tta_keep_step0: bool = False,
    eval_chart_batch_size: int = 16,
    ddcl_batch_size: int | None = None,
    precision: str | None = None,
    audio_corruption: str = constants.GROUNDING_NONE,
    seed: int = 42,
    tpu_itgpt_window_batch_size: int = 32,
    ddcl_target_steps: int = 1,
    full_left_context: bool = False,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Return both canonical ``m=0`` and K4-TTA logits in one batched pass.

    Reuses the ``m=0`` view evaluated during K4-TTA inference so callers needing
    both single-view and K4-TTA logits avoid running ``m=0`` twice.
    """
    single_out: list[np.ndarray | None] = [None] * len(charts)
    k4_out: list[np.ndarray | None] = [None] * len(charts)

    def _collect(
        c_idx: int,
        _chart: datasets.SelectionChart,
        final_logits: np.ndarray,
        m0_logits: np.ndarray,
    ) -> None:
        k4_out[c_idx] = final_logits
        single_out[c_idx] = m0_logits

    eval_common.resolve_facade_hook(
        "_dispatch_charts_logits_batched", dispatch_charts_logits_batched
    )(
        model,
        charts,
        experiment,
        device=device,
        audio_corruption=audio_corruption,
        seed=seed,
        k4_tta=True,
        k4_tta_blend_mode=blend_mode,
        k4_tta_keep_step0=k4_tta_keep_step0,
        precision=precision,
        eval_chart_batch_size=eval_chart_batch_size,
        ddcl_batch_size=ddcl_batch_size,
        tpu_itgpt_window_batch_size=tpu_itgpt_window_batch_size,
        on_chart_logits=_collect,
        ddcl_target_steps=ddcl_target_steps,
        full_left_context=full_left_context,
    )
    resolved_single: list[np.ndarray] = []
    resolved_k4: list[np.ndarray] = []
    for s_arr, k_arr in zip(single_out, k4_out, strict=True):
        assert s_arr is not None and k_arr is not None
        resolved_single.append(s_arr)
        resolved_k4.append(k_arr)
    return resolved_single, resolved_k4


__all__ = [
    "accumulate_chart_eval_metrics",
    "emit_single_pair_logits",
    "dispatch_charts_logits_batched",
    "predict_charts_logits_batched",
    "predict_charts_logits_single_and_k4_batched",
]
