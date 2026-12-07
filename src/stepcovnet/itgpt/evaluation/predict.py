"""Batched length-bucketed onset and hold-event prediction helpers."""

from __future__ import annotations

import inspect
import typing

import numpy as np
import torch
from torch import nn

from stepcovnet import runtime
from stepcovnet.ddcl import datasets as ddcl_datasets
from stepcovnet.itgpt import arch_families, beat_hmm, constants, datasets, losses
from stepcovnet.itgpt.evaluation import types


def as_predictor(
    model: nn.Module | types.SlotPredictor,
    *,
    device: torch.device | None = None,
    amp_dtype: torch.dtype | None = None,
) -> types.SlotPredictor:
    """Wrap a PyTorch ``nn.Module`` in :class:`TorchSlotPredictor` if needed.

    Args:
        model: PyTorch model or an existing :class:`SlotPredictor`.
        device: Optional inference device.
        amp_dtype: Optional inference autocast dtype.

    Returns:
        Object satisfying :class:`SlotPredictor`.
    """
    if isinstance(model, nn.Module):
        return types.TorchSlotPredictor(model, device=device, amp_dtype=amp_dtype)
    return model


def difficulty_source(model: nn.Module | types.SlotPredictor) -> str:
    """Resolve ``difficulty_source`` from a model or predictor wrapper.

    Args:
        model: PyTorch model or :class:`SlotPredictor`.

    Returns:
        Configured ``difficulty_source`` (defaults to ``"meter"``).
    """
    unwrapped = getattr(model, "model", model)
    unwrapped = getattr(unwrapped, "_orig_mod", unwrapped)
    return str(
        getattr(unwrapped, "difficulty_source", constants.DIFFICULTY_SOURCE_METER)
    )


_resolve_difficulty_source = difficulty_source


def prepare_eval_tensor_inputs(
    inputs_t: dict[str, torch.Tensor],
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> dict[str, torch.Tensor]:
    """Move packed CPU input tensors to ``device`` and cast ``audio`` on-device."""
    non_blocking = device.type == "cuda"
    target_audio_dtype = amp_dtype if amp_dtype is not None else torch.float32
    tensor_inputs: dict[str, torch.Tensor] = {}
    for key, val in inputs_t.items():
        moved = val.to(device=device, non_blocking=non_blocking)
        desired = target_audio_dtype if key == "audio" else torch.float32
        if moved.dtype != desired:
            moved = moved.to(dtype=desired)
        tensor_inputs[key] = moved
    return tensor_inputs


def predict_chart_slots(
    model: nn.Module | types.SlotPredictor,
    chart: ddcl_datasets.DdclChart,
    *,
    max_beats: int | None = None,
    pad_buckets: typing.Sequence[int] | None = None,
    device: torch.device | None = None,
    amp_dtype: torch.dtype | None = None,
) -> np.ndarray:
    """Return slot probabilities for one chart (true beats only).

    Args:
        model: PyTorch ITGPT placement model or :class:`SlotPredictor`.
        chart: Loaded beat-grid chart.
        max_beats: Optional pad cap used at train time. Defaults to the
            chart's chunk-aligned length.
        pad_buckets: Optional static pad bucket lengths.
        device: Optional inference device.
        amp_dtype: Optional autocast dtype (default fp32 for eval parity).

    Returns:
        Probabilities ``(n_beats, 48)``.
    """
    predictor = as_predictor(model, device=device, amp_dtype=amp_dtype)
    diff_source = difficulty_source(predictor)
    cap = (
        max(datasets.pad_length(chart.n_beats, chart.n_beats), constants.CHUNK_ALIGN)
        if max_beats is None
        else max(int(max_beats), constants.CHUNK_ALIGN)
    )
    inputs, _, mask = datasets.pack_chart(
        chart, max_beats=cap, difficulty_source=diff_source, pad_buckets=pad_buckets
    )
    pred = np.asarray(predictor.predict(inputs, verbose=0), dtype=np.float32)
    if pred.ndim == 2:
        pred = pred[None, ...]
    n_beats = int(mask[0].sum())
    return pred[0, :n_beats]


def resolve_self_cond_args(
    self_cond_passes: int,
    self_cond_mask_ratio: float,
    self_cond_blend: float,
) -> tuple[int, float, float]:
    """Validate iterative eval-time MaskGIT refinement hyperparameters."""
    passes = int(self_cond_passes)
    mask_ratio = float(self_cond_mask_ratio)
    cond_blend = float(self_cond_blend)
    if passes < 1:
        raise ValueError(f"self_cond_passes must be >= 1, got {self_cond_passes}")
    if not 0.0 <= mask_ratio < 1.0:
        raise ValueError(
            f"self_cond_mask_ratio must be in [0, 1), got {self_cond_mask_ratio}"
        )
    if not 0.0 <= cond_blend <= 1.0:
        raise ValueError(f"self_cond_blend must be in [0, 1], got {self_cond_blend}")
    return passes, mask_ratio, cond_blend


def supports_draft_probs(fn: object) -> bool:
    """Return True if ``fn`` accepts a ``draft_probs`` keyword argument."""
    if not callable(fn):
        return False
    sig = inspect.signature(fn)
    return "draft_probs" in sig.parameters or any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()
    )


def supports_subslot_offset(model: object) -> bool:
    """Return True if ``model`` exposes a ``subslot_offset_head``."""
    unwrapped = getattr(model, "_orig_mod", model)
    if not isinstance(unwrapped, nn.Module):
        return False
    return bool(getattr(unwrapped, "subslot_offset_head", False)) or (
        getattr(unwrapped, "offset_head", None) is not None
    )


def forward_aux_with_self_cond(
    forward_aux_fn: typing.Callable[..., typing.Any],
    tensor_inputs: dict[str, torch.Tensor],
    *,
    passes: int,
    mask_ratio: float,
    cond_blend: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
    """Run baseline (passes=1) or iterative MaskGIT refinement via ``draft_probs``."""
    if passes <= 1:
        return typing.cast(
            tuple[torch.Tensor, dict[str, torch.Tensor] | None],
            forward_aux_fn(tensor_inputs),
        )
    audio_t = tensor_inputs["audio"]
    zero_draft = torch.zeros(
        (int(audio_t.shape[0]), int(audio_t.shape[1]), constants.N_SLOTS),
        dtype=torch.float32,
        device=audio_t.device,
    )
    logits_1, aux = typing.cast(
        tuple[torch.Tensor, dict[str, torch.Tensor] | None],
        forward_aux_fn(tensor_inputs, draft_probs=zero_draft),
    )
    logits_curr = logits_1
    for step_idx in range(1, passes):
        step_mask_ratio = (
            mask_ratio * float(passes - step_idx) / float(passes - 1)
            if mask_ratio > 0.0
            else 0.0
        )
        draft_probs, _ = (
            arch_families.BaseStage1PlacementModel.build_self_cond_draft_probs(
                logits_curr,
                tensor_inputs,
                dropout_p=0.0,
                mask_top_ratio=step_mask_ratio,
            )
        )
        logits_curr, aux = typing.cast(
            tuple[torch.Tensor, dict[str, torch.Tensor] | None],
            forward_aux_fn(tensor_inputs, draft_probs=draft_probs),
        )
    if cond_blend < 1.0:
        final_logits = (
            1.0 - cond_blend
        ) * logits_1.float() + cond_blend * logits_curr.float()
    else:
        final_logits = logits_curr
    return final_logits, aux


def _score_bucket_chunk(
    model: nn.Module,
    chunk_charts: typing.Sequence[ddcl_datasets.DdclChart],
    *,
    max_beats: int,
    padded_len: int,
    diff_src: str,
    target_device: torch.device,
    amp_dtype: torch.dtype | None,
    need_aux: bool,
    forward_aux_fn: typing.Callable[..., typing.Any] | None,
    has_hold: bool,
    resolved_hold_fn: typing.Callable[..., typing.Any] | None,
    want_trans_probs: bool,
    want_subslot_offsets: bool,
    blend_w: float,
    blend_temp: float,
    vocab_patterns: torch.Tensor | None,
    sc_passes: int,
    sc_mask_ratio: float,
    sc_blend: float,
) -> tuple[
    torch.Tensor,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
]:
    """Pack, transfer, and forward a single length-bucket chunk on ``target_device``."""
    inputs_t, _, mask_t = datasets.pack_charts_tensors(
        chunk_charts,
        max_beats=max_beats,
        padded_beats=padded_len,
        difficulty_source=diff_src,
    )
    tensor_inputs = prepare_eval_tensor_inputs(inputs_t, target_device, amp_dtype)
    with runtime.autocast_context(target_device, amp_dtype):
        trans_probs_t: torch.Tensor | None = None
        subslot_t: torch.Tensor | None = None
        if need_aux and callable(forward_aux_fn):
            logits, aux = forward_aux_with_self_cond(
                forward_aux_fn,
                tensor_inputs,
                passes=sc_passes,
                mask_ratio=sc_mask_ratio,
                cond_blend=sc_blend,
            )
            if blend_w > 0.0 and isinstance(vocab_patterns, torch.Tensor):
                if aux is None or "beat_vocab_logits" not in aux:
                    raise ValueError(
                        "beat_vocab_blend_weight > 0 requires model "
                        "with beat_vocab_logits output"
                    )
                blended_logits = losses.apply_beat_vocab_decode_blend(
                    logits,
                    aux["beat_vocab_logits"],
                    vocab_patterns,
                    tensor_inputs["audio"],
                    blend_weight=blend_w,
                    vocab_temp=blend_temp,
                )
                probs = torch.sigmoid(blended_logits)
            else:
                probs = torch.sigmoid(logits)
            hs_probs = (
                torch.sigmoid(aux["hold_start_logits"])
                if has_hold and aux is not None and "hold_start_logits" in aux
                else None
            )
            he_probs = (
                torch.sigmoid(aux["hold_end_logits"])
                if has_hold and aux is not None and "hold_end_logits" in aux
                else None
            )
            if want_trans_probs and aux is not None and "beat_transition_logits" in aux:
                audio_t = tensor_inputs["audio"]
                audio_nz_t = (
                    audio_t.abs().amax(dim=tuple(range(2, audio_t.ndim))) > 0
                ).to(dtype=torch.float32)
                trans_probs_t = (
                    torch.sigmoid(aux["beat_transition_logits"]) * audio_nz_t
                )
            if want_subslot_offsets and aux is not None and "subslot_offset" in aux:
                subslot_t = torch.clamp(aux["subslot_offset"].float(), -0.5, 0.5)
        elif has_hold and resolved_hold_fn is not None:
            probs, hs_probs, he_probs = typing.cast(
                tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None],
                resolved_hold_fn(tensor_inputs),
            )
        else:
            probs = model(tensor_inputs)
            hs_probs = None
            he_probs = None

    probs_np = probs.detach().float().cpu().numpy()
    hs_np = hs_probs.detach().float().cpu().numpy() if hs_probs is not None else None
    he_np = he_probs.detach().float().cpu().numpy() if he_probs is not None else None
    trans_np = (
        trans_probs_t.detach().float().cpu().numpy()
        if trans_probs_t is not None
        else None
    )
    subslot_np = (
        subslot_t.detach().float().cpu().numpy() if subslot_t is not None else None
    )
    return mask_t, probs_np, hs_np, he_np, trans_np, subslot_np


def predict_charts_slots_and_holds(
    model: nn.Module | types.SlotPredictor,
    charts: typing.Sequence[ddcl_datasets.DdclChart],
    *,
    max_beats: int = constants.MAX_BEATS,
    difficulty_source: str | None = None,
    device: torch.device | None = None,
    amp_dtype: torch.dtype | None = None,
    batch_size: int = 1,
    pad_buckets: typing.Sequence[int] | None = None,
    include_hold_probs: bool = False,
    hold_forward_fn: typing.Callable[
        [dict[str, torch.Tensor]],
        tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None],
    ]
    | None = None,
    beat_vocab_blend_weight: float = 0.0,
    beat_vocab_temp: float = 1.0,
    beat_hmm_alpha: float = 0.0,
    beat_hmm_gamma: float = 0.15,
    beat_hmm_params: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    beat_hmm_gamma_min: float | None = None,
    beat_hmm_gamma_max: float | None = None,
    self_cond_passes: int = 1,
    self_cond_mask_ratio: float = 0.0,
    self_cond_blend: float = 1.0,
    out_aux: dict[str, list[np.ndarray]] | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray] | None, list[np.ndarray] | None]:
    """Run single-pass or iterative length-bucketed inference for onset/hold probs.

    Args:
        model: PyTorch placement model (raw or compiled) or :class:`SlotPredictor`.
        charts: Charts to score.
        max_beats: Pad cap used at train time.
        difficulty_source: Optional override for chart difficulty conditioning.
        device: Optional inference device override.
        amp_dtype: Optional autocast dtype.
        batch_size: Maximum charts per length-bucketed forward pass for
            ``nn.Module`` models (non-module ``SlotPredictor`` falls back to 1).
        pad_buckets: Optional static pad bucket lengths (e.g. for TPU).
        include_hold_probs: When True and the model supports ``hold_event_head``,
            invoke ``forward_with_hold_probs`` once to collect onset,
            ``hold_start``, and ``hold_end`` probabilities together.
        hold_forward_fn: Optional compiled ``forward_with_hold_probs`` callable.
        beat_vocab_blend_weight: Optional decode-time beat-vocab log-odds blend
            weight (``0.0`` disables and leaves standard eval unchanged).
        beat_vocab_temp: Positive softmax temperature used when
            ``beat_vocab_blend_weight > 0.0``.
        beat_hmm_alpha: Optional Soft Forward-Backward HMM marginal blend weight
            in ``[0, 1]`` (``0.0`` disables).
        beat_hmm_gamma: Non-negative transition prior weight for HMM decoding.
        beat_hmm_params: Optional ``(vocab_patterns, log_uni, log_trans)`` mined
            from the training split (required when ``beat_hmm_alpha > 0.0``).
        beat_hmm_gamma_min: Optional lower dynamic HMM transition exponent bound.
        beat_hmm_gamma_max: Optional upper dynamic HMM transition exponent bound.
        self_cond_passes: Number of eval refinement passes (default ``1`` preserves
            exact baseline behavior; ``>= 2`` passes audio-gated ``draft_probs``
            iteratively to ``forward_with_aux``).
        self_cond_mask_ratio: Fraction in ``[0, 1)`` of highest-entropy active
            beats masked out between iterative passes (``0.0`` keeps all active).
        self_cond_blend: Logit blend weight in ``[0, 1]`` between Pass-1 logits
            and final Pass-K logits (default ``1.0`` uses Pass-K logits directly).
        out_aux: Optional dictionary populated in-place with auxiliary per-chart
            lists (``"beat_transition_probs"`` and/or ``"subslot_offset"`` when
            emitted by the model).

    Returns:
        Tuple ``(onset_preds, hold_start_preds, hold_end_preds)`` aligned with
        ``charts`` (with hold lists set to ``None`` when unavailable or
        ``include_hold_probs=False``).

    Raises:
        ValueError: If decoding hyperparameters or model capabilities are invalid.
    """
    blend_w = float(beat_vocab_blend_weight)
    blend_temp = float(beat_vocab_temp)
    if blend_temp <= 0.0:
        raise ValueError(f"beat_vocab_temp must be > 0, got {beat_vocab_temp}")
    hmm_alpha = float(beat_hmm_alpha)
    hmm_gamma = float(beat_hmm_gamma)
    if not 0.0 <= hmm_alpha <= 1.0:
        raise ValueError(f"beat_hmm_alpha must be in [0, 1], got {beat_hmm_alpha}")
    if hmm_gamma < 0.0:
        raise ValueError(f"beat_hmm_gamma must be >= 0, got {beat_hmm_gamma}")
    beat_hmm.resolve_gamma_bounds(beat_hmm_gamma_min, beat_hmm_gamma_max)
    if hmm_alpha > 0.0 and beat_hmm_params is None:
        raise ValueError(
            "beat_hmm_params (mined strictly from train split) must be provided "
            "when beat_hmm_alpha > 0"
        )
    sc_passes, sc_mask_ratio, sc_blend = resolve_self_cond_args(
        self_cond_passes, self_cond_mask_ratio, self_cond_blend
    )
    if not charts:
        return [], None, None
    if not isinstance(model, nn.Module):
        if blend_w > 0.0:
            raise ValueError(
                "beat_vocab_blend_weight > 0 requires an nn.Module placement model"
            )
        if sc_passes > 1:
            raise ValueError(
                "self_cond_passes >= 2 requires an nn.Module placement model"
            )
        predictor = as_predictor(model, device=device, amp_dtype=amp_dtype)
        preds = [
            predict_chart_slots(
                predictor,
                chart,
                max_beats=max_beats,
                pad_buckets=pad_buckets,
            )
            for chart in charts
        ]
        return preds, None, None

    unwrapped = getattr(model, "_orig_mod", model)
    diff_src = (
        str(difficulty_source)
        if difficulty_source is not None
        else _resolve_difficulty_source(model)
    )
    resolved_hold_fn = (
        hold_forward_fn
        if hold_forward_fn is not None
        else getattr(unwrapped, "forward_with_hold_probs", None)
    )
    has_hold = bool(
        include_hold_probs
        and bool(getattr(unwrapped, "hold_event_head", False))
        and callable(resolved_hold_fn)
    )
    has_trans_head = bool(getattr(unwrapped, "beat_transition_head", False))
    need_dyn_hmm = bool(
        hmm_alpha > 0.0
        and beat_hmm_gamma_min is not None
        and beat_hmm_gamma_max is not None
        and has_trans_head
    )
    want_trans_aux = bool(has_trans_head and (need_dyn_hmm or out_aux is not None))
    has_subslot_head = supports_subslot_offset(unwrapped)
    want_subslot_aux = bool(has_subslot_head and out_aux is not None)
    need_aux = bool(
        blend_w > 0.0 or want_trans_aux or want_subslot_aux or sc_passes > 1
    )
    forward_aux_fn = getattr(unwrapped, "forward_with_aux", None) if need_aux else None
    vocab_patterns = (
        getattr(unwrapped, "beat_vocab_patterns", None) if blend_w > 0.0 else None
    )
    if sc_passes > 1 and not supports_draft_probs(forward_aux_fn):
        raise ValueError(
            "self_cond_passes >= 2 requires a model with forward_with_aux(..., draft_probs=...)"
        )
    if blend_w > 0.0 and (
        not callable(forward_aux_fn) or not isinstance(vocab_patterns, torch.Tensor)
    ):
        raise ValueError(
            "beat_vocab_blend_weight > 0 requires a model with beat_vocab_size > 0 "
            "and forward_with_aux"
        )
    if device is not None:
        target_device = runtime.resolve_device(device)
    else:
        first_param = next(unwrapped.parameters(), None)
        target_device = (
            first_param.device if first_param is not None else torch.device("cpu")
        )

    eff_bs = max(1, int(batch_size))
    buckets: dict[tuple[int, bool], list[int]] = {}
    for idx, chart in enumerate(charts):
        padded = datasets.pad_length(chart.n_beats, max_beats, pad_buckets=pad_buckets)
        has_act = chart.beat_activations is not None
        buckets.setdefault((padded, has_act), []).append(idx)

    n_charts = len(charts)
    onset_out: list[np.ndarray | None] = [None] * n_charts
    hs_out: list[np.ndarray | None] | None = (
        typing.cast(list[np.ndarray | None], [None] * n_charts) if has_hold else None
    )
    he_out: list[np.ndarray | None] | None = (
        typing.cast(list[np.ndarray | None], [None] * n_charts) if has_hold else None
    )
    trans_out: list[np.ndarray | None] | None = (
        typing.cast(list[np.ndarray | None], [None] * n_charts)
        if want_trans_aux and callable(forward_aux_fn)
        else None
    )
    subslot_out: list[np.ndarray | None] | None = (
        typing.cast(list[np.ndarray | None], [None] * n_charts)
        if want_subslot_aux and callable(forward_aux_fn)
        else None
    )

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for (padded_len, _has_act), bucket_indices in sorted(
                buckets.items(), key=lambda kv: kv[0], reverse=True
            ):
                for start in range(0, len(bucket_indices), eff_bs):
                    chunk_indices = bucket_indices[start : start + eff_bs]
                    chunk_charts = [charts[i] for i in chunk_indices]
                    mask_t, probs_np, hs_np, he_np, trans_np, subslot_np = (
                        _score_bucket_chunk(
                            model,
                            chunk_charts,
                            max_beats=max_beats,
                            padded_len=padded_len,
                            diff_src=diff_src,
                            target_device=target_device,
                            amp_dtype=amp_dtype,
                            need_aux=need_aux,
                            forward_aux_fn=forward_aux_fn,
                            has_hold=has_hold,
                            resolved_hold_fn=resolved_hold_fn,
                            want_trans_probs=trans_out is not None,
                            want_subslot_offsets=subslot_out is not None,
                            blend_w=blend_w,
                            blend_temp=blend_temp,
                            vocab_patterns=vocab_patterns,
                            sc_passes=sc_passes,
                            sc_mask_ratio=sc_mask_ratio,
                            sc_blend=sc_blend,
                        )
                    )
                    if hs_np is None or he_np is None:
                        hs_out = None
                        he_out = None
                    if trans_np is None:
                        trans_out = None
                    if subslot_np is None:
                        subslot_out = None
                    for row_idx, chart_idx in enumerate(chunk_indices):
                        n_real = int(mask_t[row_idx].sum().item())
                        onset_out[chart_idx] = probs_np[row_idx, :n_real]
                        if hs_out is not None and hs_np is not None:
                            hs_out[chart_idx] = hs_np[row_idx, :n_real]
                        if he_out is not None and he_np is not None:
                            he_out[chart_idx] = he_np[row_idx, :n_real]
                        if trans_out is not None and trans_np is not None:
                            trans_out[chart_idx] = trans_np[row_idx, :n_real]
                        if subslot_out is not None and subslot_np is not None:
                            subslot_out[chart_idx] = subslot_np[row_idx, :n_real]
    finally:
        if was_training:
            model.train()

    final_onset = [typing.cast(np.ndarray, arr) for arr in onset_out]
    final_trans = (
        [typing.cast(np.ndarray, arr) for arr in trans_out]
        if trans_out is not None and all(arr is not None for arr in trans_out)
        else None
    )
    final_subslot = (
        [typing.cast(np.ndarray, arr) for arr in subslot_out]
        if subslot_out is not None and all(arr is not None for arr in subslot_out)
        else None
    )
    if out_aux is not None:
        if final_trans is not None:
            out_aux["beat_transition_probs"] = final_trans
        if final_subslot is not None:
            out_aux["subslot_offset"] = final_subslot
    if hmm_alpha > 0.0 and beat_hmm_params is not None:
        final_onset = beat_hmm.blend_chart_prob_predictions(
            charts,
            final_onset,
            *beat_hmm_params,
            gamma=hmm_gamma,
            alpha=hmm_alpha,
            same_pattern_probs=final_trans,
            gamma_min=beat_hmm_gamma_min,
            gamma_max=beat_hmm_gamma_max,
        )
    final_hs = (
        [typing.cast(np.ndarray, arr) for arr in hs_out] if hs_out is not None else None
    )
    final_he = (
        [typing.cast(np.ndarray, arr) for arr in he_out] if he_out is not None else None
    )
    return final_onset, final_hs, final_he


__all__ = [
    "as_predictor",
    "difficulty_source",
    "forward_aux_with_self_cond",
    "predict_chart_slots",
    "predict_charts_slots_and_holds",
    "prepare_eval_tensor_inputs",
    "resolve_self_cond_args",
    "supports_draft_probs",
    "supports_subslot_offset",
]
