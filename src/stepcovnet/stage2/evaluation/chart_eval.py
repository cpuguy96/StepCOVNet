"""Single-chart logit prediction, K=4 TTA decoding, and chart scoring."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet import runtime
from stepcovnet.core import metrics
from stepcovnet.stage2 import config, constants, datasets, hold_state
from stepcovnet.stage2.evaluation import (
    ddcl_eval_chunks,
    eval_common,
    itgpt_eval,
    sampling,
)


@torch.inference_mode()
def predict_chart_logits(
    model: nn.Module,
    chart: datasets.SelectionChart,
    experiment: config.SelectionExperimentConfig,
    *,
    device: torch.device,
    mirror_mode: int = 0,
    audio_corruption: str = constants.GROUNDING_NONE,
    corruption_seed: int = 0,
    ddcl_batch_size: int | None = None,
    precision: str | None = None,
    itgpt_window_batch_size: int = 16,
    tpu_itgpt_window_batch_size: int = 32,
    full_left_context: bool = False,
) -> np.ndarray:
    """Run teacher-forced inference on one chart, returning ``(N, 256)`` float32 logits.

    Args:
        model: Selection model in eval mode.
        chart: Target chart.
        experiment: Matching experiment configuration.
        device: Compute device.
        mirror_mode: Optional Klein-4 mirror symmetry in ``0..3`` applied to
            chart arrows and panel-sensitive aux features before inference.
            Returned logits are aligned with the mirrored arrow classes.
        audio_corruption: ``"none"``, ``"shuffle"``, or ``"zeros"``.
        corruption_seed: Deterministic seed for ``"shuffle"`` corruption.
        ddcl_batch_size: Step batch size for DDCL per-step evaluation
            (``None`` resolves to ``1024`` on CUDA, ``128`` on TPU/CPU).
        precision: Optional inference precision (``"fp32"``, ``"bf16"``,
            ``"fp16"``, ``"auto"``). ``None`` defaults to ``bf16`` on TPU and
            ``fp32`` elsewhere.
        itgpt_window_batch_size: Maximum sliding windows batched per ITGPT pass.
        tpu_itgpt_window_batch_size: Static TPU ITGPT window batch size
            (default ``32``).
        full_left_context: When True, advance ITGPT sliding windows without
            overwriting earlier high-context step logits.

    Returns:
        Float32 array of shape ``(chart.n_steps, 256)``.

    Raises:
        ValueError: If ``mirror_mode`` is not in ``constants.MIRROR_MODES``.
    """
    mode_m = int(mirror_mode)
    if mode_m not in constants.MIRROR_MODES:
        raise ValueError(
            f"mirror_mode must be in {constants.MIRROR_MODES}, got {mirror_mode}"
        )
    model.eval()
    ds = experiment.dataset
    mc = experiment.model
    n = chart.n_steps
    if n == 0:
        return np.zeros((0, constants.N_ARROW_CLASSES), dtype=np.float32)

    use_tpu = runtime.is_tpu_device(device)
    eval_amp = eval_common.resolve_facade_hook(
        "_resolve_eval_amp_dtype", eval_common.resolve_eval_amp_dtype
    )(device, precision)
    include_motif_v3 = config.uses_motif_v3(ds, mc)
    motif_v3_k = config.effective_motif_top_k(ds, mc)

    if mc.model_type in constants.DDCL_MODEL_TYPES:
        all_logits = np.zeros((n, constants.N_ARROW_CLASSES), dtype=np.float32)
        bs = eval_common.resolve_ddcl_eval_batch_size(
            device, ddcl_batch_size, model_config=mc
        )
        for start in range(0, n, bs):
            end = min(n, start + bs)
            actual_len = end - start
            step_idx = np.arange(start, end, dtype=np.int64)
            if use_tpu and actual_len < bs:
                step_idx = np.pad(step_idx, (0, bs - actual_len), mode="edge")
            batch = datasets.build_ddcl_step_examples(
                chart,
                step_idx,
                ds,
                mirror_mode=mode_m,
                audio_corruption=audio_corruption,
                corruption_seed=corruption_seed,
                include_future_rhythm=mc.use_ddcl_future_rhythm,
                include_motif_v3=include_motif_v3,
                motif_v3_top_k=motif_v3_k,
            )
            all_logits[start:end] = ddcl_eval_chunks.run_ddcl_step_batch(
                model, batch, device, eval_amp
            )[:actual_len]
        return all_logits

    codes_m = chart.get_mirrored_arrow_codes(mode_m)
    prev_seq = np.empty((n,), dtype=np.int64)
    prev_seq[0] = constants.START_TOKEN_ID
    if n > 1:
        prev_seq[1:] = codes_m[:-1]
    aux_seq = datasets.build_aux_features(
        chart,
        ds,
        mirror_mode=mode_m,
        audio_corruption=audio_corruption,
        corruption_seed=corruption_seed,
    )
    cand_feats_full: np.ndarray | None = None
    cand_targets_full: np.ndarray | None = None
    cand_valid_full: np.ndarray | None = None
    if include_motif_v3:
        cand_feats_full, cand_targets_full, cand_valid_full = (
            chart.get_motif_v3_candidates(
                ds,
                mirror_mode=mode_m,
                top_k=motif_v3_k,
                audio_corruption=audio_corruption,
                corruption_seed=corruption_seed,
            )
        )

    if mc.model_type == constants.MODEL_TYPE_DDC:
        prev_t = torch.from_numpy(prev_seq[np.newaxis, :]).to(device)
        aux_t = torch.from_numpy(aux_seq[np.newaxis, :, :]).to(device)
        ddc_kw: dict[str, torch.Tensor] = {}
        if mc.use_ddc_step_mert and ds.audio_feature_type == constants.AUDIO_TYPE_MERT:
            step_mert_full = chart.get_ddcl_mert_pooled(
                radius=ds.audio_radius,
                audio_corruption=audio_corruption,
                corruption_seed=corruption_seed,
            )
            ddc_kw["step_audio"] = eval_common.to_audio_tensor(
                step_mert_full[np.newaxis], device, eval_amp
            )
        if (
            cand_feats_full is not None
            and cand_targets_full is not None
            and cand_valid_full is not None
        ):
            ddc_kw["motif_cand_feats"] = torch.from_numpy(
                cand_feats_full[np.newaxis]
            ).to(device)
            ddc_kw["motif_cand_targets"] = torch.from_numpy(
                cand_targets_full[np.newaxis]
            ).to(device)
            ddc_kw["motif_cand_valid"] = torch.from_numpy(
                cand_valid_full[np.newaxis]
            ).to(device)
        with runtime.autocast_context(device, eval_amp):
            out = model(prev_t, aux_t, **ddc_kw)
        return out["logits"][0].float().detach().cpu().numpy()

    step_audio_full = eval_common.gather_itgpt_step_audio(
        chart,
        ds,
        mc=mc,
        audio_corruption=audio_corruption,
        corruption_seed=corruption_seed,
    )
    return itgpt_eval.predict_itgpt_chart_batch(
        model,
        prev_seq[np.newaxis, :],
        aux_seq[np.newaxis, :, :],
        step_audio_full,
        ctx=int(ds.context_len),
        device=device,
        pad_to_ctx=use_tpu,
        amp_dtype=eval_amp,
        cand_feats_seqs=(
            cand_feats_full[np.newaxis] if cand_feats_full is not None else None
        ),
        cand_targets_seqs=(
            cand_targets_full[np.newaxis] if cand_targets_full is not None else None
        ),
        cand_valid_seqs=(
            cand_valid_full[np.newaxis] if cand_valid_full is not None else None
        ),
        window_batch_size=itgpt_window_batch_size,
        tpu_window_batch_size=tpu_itgpt_window_batch_size,
        full_left_context=full_left_context,
    )[0]


def predict_chart_logits_k4_with_m0(
    model: nn.Module,
    chart: datasets.SelectionChart,
    experiment: config.SelectionExperimentConfig,
    *,
    device: torch.device,
    blend_mode: str = "probs",
    mirror_modes: Sequence[int] = constants.MIRROR_MODES,
    audio_corruption: str = constants.GROUNDING_NONE,
    corruption_seed: int = 0,
    ddcl_batch_size: int | None = None,
    keep_step0: bool = False,
    precision: str | None = None,
    itgpt_window_batch_size: int = 16,
    tpu_itgpt_window_batch_size: int = 32,
    full_left_context: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Run K4-TTA on one chart and return ``(blended_logits, canonical_m0_logits)``."""
    modes = tuple(int(m) for m in mirror_modes)
    if not modes:
        raise ValueError("mirror_modes must be non-empty")
    for m in modes:
        if m not in constants.MIRROR_MODES:
            raise ValueError(
                f"mirror_mode must be in {constants.MIRROR_MODES}, got {m}"
            )
    if chart.n_steps == 0:
        empty = np.zeros((0, constants.N_ARROW_CLASSES), dtype=np.float32)
        return empty, empty.copy()

    use_tpu = runtime.is_tpu_device(device)
    resolved_ddcl_bs = eval_common.resolve_ddcl_eval_batch_size(
        device, ddcl_batch_size, model_config=experiment.model
    )
    if len(modes) == 1 or (
        use_tpu and experiment.model.model_type not in sampling.SEQ_ATTN_MODEL_TYPES
    ):
        unmirrored = [
            hold_state.mirror_class_distribution(
                predict_chart_logits(
                    model,
                    chart,
                    experiment,
                    device=device,
                    mirror_mode=m,
                    audio_corruption=audio_corruption,
                    corruption_seed=corruption_seed,
                    ddcl_batch_size=resolved_ddcl_bs,
                    precision=precision,
                    itgpt_window_batch_size=itgpt_window_batch_size,
                    tpu_itgpt_window_batch_size=tpu_itgpt_window_batch_size,
                    full_left_context=full_left_context,
                ),
                m,
            )
            for m in modes
        ]
    else:
        model.eval()
        ds = experiment.dataset
        mc = experiment.model
        n = chart.n_steps
        m_cnt = len(modes)
        eval_amp = eval_common.resolve_facade_hook(
            "_resolve_eval_amp_dtype", eval_common.resolve_eval_amp_dtype
        )(device, precision)
        include_motif_v3 = config.uses_motif_v3(ds, mc)
        motif_v3_k = config.effective_motif_top_k(ds, mc)

        if mc.model_type in constants.DDCL_MODEL_TYPES:
            step_bs = max(1, resolved_ddcl_bs // m_cnt)
            mode_logits = np.zeros(
                (m_cnt, n, constants.N_ARROW_CLASSES), dtype=np.float32
            )
            for start in range(0, n, step_bs):
                end = min(n, start + step_bs)
                actual_len = end - start
                step_idx = np.arange(start, end, dtype=np.int64)
                per_mode = [
                    datasets.build_ddcl_step_examples(
                        chart,
                        step_idx,
                        ds,
                        mirror_mode=m,
                        audio_corruption=audio_corruption,
                        corruption_seed=corruption_seed,
                        include_future_rhythm=mc.use_ddcl_future_rhythm,
                        include_motif_v3=include_motif_v3,
                        motif_v3_top_k=motif_v3_k,
                    )
                    for m in modes
                ]
                merged_batch = {
                    k: np.concatenate([b[k] for b in per_mode], axis=0)
                    for k in per_mode[0]
                }
                chunk_out = ddcl_eval_chunks.run_ddcl_step_batch(
                    model, merged_batch, device, eval_amp
                ).reshape(m_cnt, actual_len, constants.N_ARROW_CLASSES)
                mode_logits[:, start:end] = chunk_out
        else:
            prev_seqs = np.empty((m_cnt, n), dtype=np.int64)
            prev_seqs[:, 0] = constants.START_TOKEN_ID
            aux_list: list[np.ndarray] = []
            cf_list: list[np.ndarray] = []
            ct_list: list[np.ndarray] = []
            cv_list: list[np.ndarray] = []
            for i, m in enumerate(modes):
                codes_m = chart.get_mirrored_arrow_codes(m)
                if n > 1:
                    prev_seqs[i, 1:] = codes_m[:-1]
                aux_list.append(
                    datasets.build_aux_features(
                        chart,
                        ds,
                        mirror_mode=m,
                        audio_corruption=audio_corruption,
                        corruption_seed=corruption_seed,
                    )
                )
                if include_motif_v3:
                    cf, ct, cv = chart.get_motif_v3_candidates(
                        ds,
                        mirror_mode=m,
                        top_k=motif_v3_k,
                        audio_corruption=audio_corruption,
                        corruption_seed=corruption_seed,
                    )
                    cf_list.append(cf)
                    ct_list.append(ct)
                    cv_list.append(cv)
            aux_seqs = np.stack(aux_list, axis=0)
            cf_seqs = np.stack(cf_list, axis=0) if include_motif_v3 else None
            ct_seqs = np.stack(ct_list, axis=0) if include_motif_v3 else None
            cv_seqs = np.stack(cv_list, axis=0) if include_motif_v3 else None

            if mc.model_type == constants.MODEL_TYPE_DDC:
                ddc_kw: dict[str, torch.Tensor] = {}
                if (
                    mc.use_ddc_step_mert
                    and ds.audio_feature_type == constants.AUDIO_TYPE_MERT
                ):
                    step_mert_full = chart.get_ddcl_mert_pooled(
                        radius=ds.audio_radius,
                        audio_corruption=audio_corruption,
                        corruption_seed=corruption_seed,
                    )
                    mert_b = np.broadcast_to(
                        step_mert_full[np.newaxis], (m_cnt, *step_mert_full.shape)
                    )
                    ddc_kw["step_audio"] = eval_common.to_audio_tensor(
                        mert_b, device, eval_amp
                    )
                if cf_seqs is not None and ct_seqs is not None and cv_seqs is not None:
                    ddc_kw["motif_cand_feats"] = torch.from_numpy(cf_seqs).to(device)
                    ddc_kw["motif_cand_targets"] = torch.from_numpy(ct_seqs).to(device)
                    ddc_kw["motif_cand_valid"] = torch.from_numpy(cv_seqs).to(device)
                with runtime.autocast_context(device, eval_amp):
                    out = model(
                        torch.from_numpy(prev_seqs).to(device),
                        torch.from_numpy(aux_seqs).to(device),
                        **ddc_kw,
                    )
                mode_logits = out["logits"].float().detach().cpu().numpy()
            else:
                step_audio_full = eval_common.gather_itgpt_step_audio(
                    chart,
                    ds,
                    mc=mc,
                    audio_corruption=audio_corruption,
                    corruption_seed=corruption_seed,
                )
                mode_logits = itgpt_eval.predict_itgpt_chart_batch(
                    model,
                    prev_seqs,
                    aux_seqs,
                    step_audio_full,
                    ctx=int(ds.context_len),
                    device=device,
                    pad_to_ctx=use_tpu,
                    amp_dtype=eval_amp,
                    cand_feats_seqs=cf_seqs,
                    cand_targets_seqs=ct_seqs,
                    cand_valid_seqs=cv_seqs,
                    window_batch_size=itgpt_window_batch_size,
                    tpu_window_batch_size=tpu_itgpt_window_batch_size,
                    full_left_context=full_left_context,
                )

        unmirrored = [
            hold_state.mirror_class_distribution(mode_logits[i], m)
            for i, m in enumerate(modes)
        ]

    id_idx = modes.index(0) if 0 in modes else 0
    m0_logits = unmirrored[id_idx]
    if len(unmirrored) == 1:
        return m0_logits, m0_logits
    weights = sampling.normalize_ensemble_weights(len(unmirrored), None)
    blended = sampling.blend_selection_logits(unmirrored, weights, mode=blend_mode)
    if keep_step0 and blended.shape[0] > 0:
        blended = blended.copy()
        blended[0] = m0_logits[0]
    return blended, m0_logits


@torch.inference_mode()
def predict_chart_logits_k4_tta(
    model: nn.Module,
    chart: datasets.SelectionChart,
    experiment: config.SelectionExperimentConfig,
    *,
    device: torch.device,
    blend_mode: str = "probs",
    mirror_modes: Sequence[int] = constants.MIRROR_MODES,
    audio_corruption: str = constants.GROUNDING_NONE,
    corruption_seed: int = 0,
    ddcl_batch_size: int | None = None,
    keep_step0: bool = False,
    precision: str | None = None,
    itgpt_window_batch_size: int = 16,
    tpu_itgpt_window_batch_size: int = 32,
    full_left_context: bool = False,
) -> np.ndarray:
    """Run 4-way Klein-4 equivariant TTA averaging on one chart.

    Evaluates ``predict_chart_logits`` across each mirror mode ``m``, maps the
    predicted class axis back to canonical orientation via
    :func:`hold_state.mirror_class_distribution`, and averages across modes via
    :func:`blend_selection_logits`.

    Args:
        model: Selection model in eval mode.
        chart: Target chart.
        experiment: Matching experiment configuration.
        device: Compute device.
        blend_mode: ``"probs"`` (default) or ``"logits"``.
        mirror_modes: Klein-4 symmetry modes averaged (default ``(0, 1, 2, 3)``).
        audio_corruption: ``"none"``, ``"shuffle"``, or ``"zeros"``.
        corruption_seed: Deterministic seed for ``"shuffle"`` corruption.
        ddcl_batch_size: Step batch size for DDCL per-step evaluation
            (``None`` resolves to ``1024`` on CUDA, ``128`` on TPU/CPU).
        keep_step0: When True, preserve the canonical ``m=0`` identity logits at
            step ``t=0`` instead of averaging across K4 symmetries (retains the
            unmirrored opening-arrow prior).
        precision: Optional inference precision (``"fp32"``, ``"bf16"``,
            ``"fp16"``, ``"auto"``).
        itgpt_window_batch_size: Maximum sliding windows batched per ITGPT pass.
        tpu_itgpt_window_batch_size: Static TPU ITGPT window batch size
            (default ``32``).
        full_left_context: When True, advance ITGPT sliding windows without
            overwriting earlier high-context step logits.

    Returns:
        Canonical float32 array of shape ``(chart.n_steps, 256)``.

    Raises:
        ValueError: If ``mirror_modes`` is empty or contains invalid modes.
    """
    blended, _ = predict_chart_logits_k4_with_m0(
        model,
        chart,
        experiment,
        device=device,
        blend_mode=blend_mode,
        mirror_modes=mirror_modes,
        audio_corruption=audio_corruption,
        corruption_seed=corruption_seed,
        ddcl_batch_size=ddcl_batch_size,
        keep_step0=keep_step0,
        precision=precision,
        itgpt_window_batch_size=itgpt_window_batch_size,
        tpu_itgpt_window_batch_size=tpu_itgpt_window_batch_size,
        full_left_context=full_left_context,
    )
    return blended


def score_chart_logits(
    logits: np.ndarray,
    targets: np.ndarray,
) -> dict[str, float]:
    """Compute teacher-forced selection metrics on one chart's ``(N, 256)`` logits.

    Args:
        logits: Predicted float32 logits ``(N, 256)``.
        targets: Ground-truth int64 arrow codes ``(N,)`` in ``0..255``.

    Returns:
        Dictionary with loss, top-1/2/3/5 accuracy, step/hold/hold-start/
        hold-end/single/jump accuracy, counts, and teacher-forced hard validity.
    """
    n = int(targets.shape[0])
    if n == 0:
        return {"n_steps": 0.0}

    logits_t = torch.from_numpy(np.asarray(logits, dtype=np.float32))
    targets_t = torch.from_numpy(np.asarray(targets, dtype=np.int64))
    per_step_ce = nn_func.cross_entropy(logits_t, targets_t, reduction="none").numpy()
    loss_sum = float(per_step_ce.sum())

    topk_vals = torch.topk(logits_t, k=5, dim=-1).indices.numpy()  # (N, 5)
    t_col = targets[:, np.newaxis]
    top1_hits = topk_vals[:, 0] == targets
    top2_hits = np.any(topk_vals[:, :2] == t_col, axis=-1)
    top3_hits = np.any(topk_vals[:, :3] == t_col, axis=-1)
    top5_hits = np.any(topk_vals[:, :5] == t_col, axis=-1)

    hold_mask = constants.IS_HOLD_CLASS[targets]
    step_mask = constants.IS_STEP_CLASS[targets]
    hold_start_mask = constants.IS_HOLD_START_CLASS[targets]
    hold_end_mask = constants.IS_HOLD_END_CLASS[targets]
    single_mask = constants.IS_SINGLE_TAP_CLASS[targets]
    jump_mask = constants.IS_JUMP_CLASS[targets]

    pred_codes = topk_vals[:, 0]
    violations, _hold_ends, _examples = metrics.compute_chart_validity_violations(
        pred_codes
    )

    return {
        "n_steps": float(n),
        "loss_sum": loss_sum,
        "loss": loss_sum / float(n),
        "top1_hits": float(top1_hits.sum()),
        "top2_hits": float(top2_hits.sum()),
        "top3_hits": float(top3_hits.sum()),
        "top5_hits": float(top5_hits.sum()),
        "top1_acc": float(top1_hits.mean()),
        "top2_acc": float(top2_hits.mean()),
        "top3_acc": float(top3_hits.mean()),
        "top5_acc": float(top5_hits.mean()),
        "n_hold": float(hold_mask.sum()),
        "hold_hits": float(top1_hits[hold_mask].sum()),
        "hold_acc": float(top1_hits[hold_mask].mean())
        if np.any(hold_mask)
        else float("nan"),
        "n_step": float(step_mask.sum()),
        "step_hits": float(top1_hits[step_mask].sum()),
        "step_acc": float(top1_hits[step_mask].mean())
        if np.any(step_mask)
        else float("nan"),
        "n_hold_start": float(hold_start_mask.sum()),
        "hold_start_hits": float(top1_hits[hold_start_mask].sum()),
        "n_hold_end": float(hold_end_mask.sum()),
        "hold_end_hits": float(top1_hits[hold_end_mask].sum()),
        "n_single": float(single_mask.sum()),
        "single_hits": float(top1_hits[single_mask].sum()),
        "n_jump": float(jump_mask.sum()),
        "jump_hits": float(top1_hits[jump_mask].sum()),
        "tf_violations": float(violations),
        "tf_hard_validity": float(
            np.clip(1.0 - violations / max(1.0, 4.0 * n), 0.0, 1.0)
        ),
    }


def decode_chunk_chart_logits(
    all_logits: np.ndarray,
    chunk: Sequence[tuple[int, datasets.SelectionChart]],
    modes: tuple[int, ...],
    *,
    k4_tta: bool,
    k4_tta_blend_mode: str,
    k4_tta_keep_step0: bool,
) -> list[tuple[int, datasets.SelectionChart, np.ndarray, np.ndarray]]:
    """Slice padded sequence batch logits back into per-chart finalized outputs."""
    m_cnt = len(modes)
    results: list[tuple[int, datasets.SelectionChart, np.ndarray, np.ndarray]] = []
    for c_i, (orig_idx, chart) in enumerate(chunk):
        n = int(chart.n_steps)
        mode_arr = all_logits[c_i * m_cnt : (c_i + 1) * m_cnt, :n]
        final_logits = eval_common.finalize_mode_logits(
            mode_arr,
            modes,
            k4_tta=k4_tta,
            k4_tta_blend_mode=k4_tta_blend_mode,
            k4_tta_keep_step0=k4_tta_keep_step0,
        )
        results.append((orig_idx, chart, final_logits, mode_arr[0]))
    return results


def predict_selection_chart_batch(
    eval_model: nn.Module,
    chunk: Sequence[tuple[int, datasets.SelectionChart]],
    experiment: config.SelectionExperimentConfig,
    *,
    device: torch.device,
    audio_corruption: str,
    seed: int,
    k4_tta: bool,
    k4_tta_blend_mode: str,
    k4_tta_keep_step0: bool,
    eval_amp: torch.dtype | None,
    ema_swapper: eval_common.EmaParamSwapper | None = None,
) -> tuple[
    list[tuple[int, datasets.SelectionChart, np.ndarray, np.ndarray]],
    list[tuple[int, datasets.SelectionChart, np.ndarray, np.ndarray]] | None,
]:
    """Run right-padded batched teacher-forced inference on DDC or short ITGPT charts.

    Returns ``(raw_results, ema_results_or_none)`` where each item holds
    ``(orig_idx, chart, final_logits, canonical_m0_logits)``.
    """
    modes: tuple[int, ...] = constants.MIRROR_MODES if k4_tta else (0,)
    m_cnt = len(modes)
    ds = experiment.dataset
    mc = experiment.model
    is_ddc = mc.model_type == constants.MODEL_TYPE_DDC
    include_motif_v3 = config.uses_motif_v3(ds, mc)
    motif_v3_k = config.effective_motif_top_k(ds, mc)

    max_n = max(int(chart.n_steps) for _, chart in chunk)
    b_tot = len(chunk) * m_cnt
    prev_pad = np.full((b_tot, max_n), constants.START_TOKEN_ID, dtype=np.int64)
    aux_pad = np.zeros((b_tot, max_n, ds.aux_dim), dtype=np.float32)
    valid_pad = np.zeros((b_tot, max_n), dtype=bool)
    aud_pad: np.ndarray | None = None
    cf_pad: np.ndarray | None = None
    ct_pad: np.ndarray | None = None
    cv_pad: np.ndarray | None = None

    for c_i, (orig_idx, chart) in enumerate(chunk):
        n = int(chart.n_steps)
        c_seed = int(seed) + int(orig_idx)
        aud_full = (
            chart.get_ddcl_mert_pooled(
                radius=ds.audio_radius,
                audio_corruption=audio_corruption,
                corruption_seed=c_seed,
            )
            if (
                is_ddc
                and mc.use_ddc_step_mert
                and ds.audio_feature_type == constants.AUDIO_TYPE_MERT
            )
            else (
                None
                if is_ddc
                else eval_common.gather_itgpt_step_audio(
                    chart,
                    ds,
                    mc=mc,
                    audio_corruption=audio_corruption,
                    corruption_seed=c_seed,
                )
            )
        )
        if aud_full is not None and aud_pad is None:
            aud_pad = np.zeros(
                (b_tot, max_n, *aud_full.shape[1:]), dtype=aud_full.dtype
            )
        for m_i, mode_m in enumerate(modes):
            row = c_i * m_cnt + m_i
            valid_pad[row, :n] = True
            codes_m = chart.get_mirrored_arrow_codes(mode_m)
            if n > 1:
                prev_pad[row, 1:n] = codes_m[:-1]
            aux_pad[row, :n] = datasets.build_aux_features(
                chart,
                ds,
                mirror_mode=mode_m,
                audio_corruption=audio_corruption,
                corruption_seed=c_seed,
            )
            if aud_full is not None and aud_pad is not None:
                aud_pad[row, :n] = aud_full
            if include_motif_v3:
                cf, ct, cv = chart.get_motif_v3_candidates(
                    ds,
                    mirror_mode=mode_m,
                    top_k=motif_v3_k,
                    audio_corruption=audio_corruption,
                    corruption_seed=c_seed,
                )
                if cf_pad is None:
                    cf_pad = np.zeros((b_tot, max_n, *cf.shape[1:]), dtype=cf.dtype)
                    ct_pad = np.zeros((b_tot, max_n, *ct.shape[1:]), dtype=ct.dtype)
                    cv_pad = np.zeros((b_tot, max_n, *cv.shape[1:]), dtype=bool)
                assert cf_pad is not None and ct_pad is not None and cv_pad is not None
                cf_pad[row, :n] = cf
                ct_pad[row, :n] = ct
                cv_pad[row, :n] = cv

    prev_t = torch.from_numpy(prev_pad).to(device)
    aux_t = torch.from_numpy(aux_pad).to(device)
    valid_t = torch.from_numpy(valid_pad).to(device)
    extra_kw: dict[str, Any] = {"valid_mask": valid_t}
    if not is_ddc:
        extra_kw["audio_valid_mask"] = valid_t
        extra_kw["return_future"] = False
    if aud_pad is not None:
        extra_kw["step_audio"] = eval_common.to_audio_tensor(aud_pad, device, eval_amp)
    if cf_pad is not None and ct_pad is not None and cv_pad is not None:
        extra_kw["motif_cand_feats"] = torch.from_numpy(cf_pad).to(device)
        extra_kw["motif_cand_targets"] = torch.from_numpy(ct_pad).to(device)
        extra_kw["motif_cand_valid"] = torch.from_numpy(cv_pad).to(device)

    eval_model.eval()
    with runtime.autocast_context(device, eval_amp):
        out = eval_model(prev_t, aux_t, **extra_kw)
    all_logits = out["logits"].float().detach().cpu().numpy()
    raw_results = decode_chunk_chart_logits(
        all_logits,
        chunk,
        modes,
        k4_tta=k4_tta,
        k4_tta_blend_mode=k4_tta_blend_mode,
        k4_tta_keep_step0=k4_tta_keep_step0,
    )
    ema_results: (
        list[tuple[int, datasets.SelectionChart, np.ndarray, np.ndarray]] | None
    ) = None
    if ema_swapper is not None:
        with ema_swapper, runtime.autocast_context(device, eval_amp):
            ema_out = eval_model(prev_t, aux_t, **extra_kw)
        ema_logits = ema_out["logits"].float().detach().cpu().numpy()
        ema_results = decode_chunk_chart_logits(
            ema_logits,
            chunk,
            modes,
            k4_tta=k4_tta,
            k4_tta_blend_mode=k4_tta_blend_mode,
            k4_tta_keep_step0=k4_tta_keep_step0,
        )
    return raw_results, ema_results


__all__ = [
    "predict_chart_logits",
    "predict_chart_logits_k4_with_m0",
    "predict_chart_logits_k4_tta",
    "score_chart_logits",
    "decode_chunk_chart_logits",
    "predict_selection_chart_batch",
]
