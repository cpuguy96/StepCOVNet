"""``M-slot48`` evaluation and audio-grounding for PyTorch ITGPT."""

from __future__ import annotations

import dataclasses
import inspect
import os
import pathlib
import typing

import numpy as np
import torch
from torch import nn

from stepcovnet import runtime, slot48_eval, timing_match
from stepcovnet.ddc import peak_pick
from stepcovnet.ddcl import datasets as ddcl_datasets
from stepcovnet.ddcl import slots as ddcl_slots
from stepcovnet.itgpt import arch_families, beat_hmm, constants, datasets, losses

CORRUPTION_KINDS = slot48_eval.CORRUPTION_KINDS
DEFAULT_GROUNDING_SEED = slot48_eval.DEFAULT_GROUNDING_SEED
DEFAULT_THRESHOLDS = slot48_eval.DEFAULT_THRESHOLDS
Slot48Counts = slot48_eval.Slot48Counts
Slot48EvalReport = slot48_eval.Slot48EvalReport
SlotPredictor = slot48_eval.SlotPredictor
corrupt_chart_audio = slot48_eval.corrupt_chart_audio
counts_at_threshold = slot48_eval.counts_at_threshold
shuffle_slot_null = slot48_eval.shuffle_slot_null
_prediction_shift_stats = slot48_eval.prediction_shift_stats


@dataclasses.dataclass(frozen=True)
class AudioGroundingConditionReport:
    """Slot, decoded ±20 ms, and prediction-shift metrics for one corruption mode.

    Attributes:
        corruption: Corruption kind from :data:`CORRUPTION_KINDS`.
        slot_f1_at_05: Micro ``M-slot48`` F1 at ``threshold``.
        slot_f1_max: Best micro ``M-slot48`` F1 over the threshold sweep.
        slot_best_threshold: Threshold achieving ``slot_f1_max``.
        slot_null_f1_at_05: Beat-shuffled GT ``M-slot48`` F1 at ``threshold``.
        slot_skill_f1_at_05: Raw ``slot_f1_at_05 - slot_null_f1_at_05``.
        slot_tp: Pooled slot true positives at ``threshold``.
        slot_fp: Pooled slot false positives at ``threshold``.
        slot_fn: Pooled slot false negatives at ``threshold``.
        micro_event_f1: ±20 ms event F1 of decoded slot centers vs GT onsets.
        micro_timing_match: Rank-indexed ``timing_match`` of decoded slot centers.
        n_pred: Pooled decoded onset count at ``threshold``.
        n_ref: Pooled ground-truth onset count.
        mean_abs_prob_delta: Mean ``|p_corrupt - p_none|`` across all beat slots.
        slot_flip_rate: Fraction of binary slot decisions changed vs ``none``.
        occupied_jaccard_distance: ``1 - IoU`` of occupied slots vs ``none``.
    """

    corruption: str
    slot_f1_at_05: float
    slot_f1_max: float
    slot_best_threshold: float
    slot_null_f1_at_05: float
    slot_skill_f1_at_05: float
    slot_tp: int
    slot_fp: int
    slot_fn: int
    micro_event_f1: float
    micro_timing_match: float
    n_pred: int
    n_ref: int
    mean_abs_prob_delta: float
    slot_flip_rate: float
    occupied_jaccard_distance: float

    def as_dict(self) -> dict[str, float | int | str]:
        """Serialize grounding condition metrics for JSON.

        Returns:
            JSON-serializable mapping.
        """
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class AudioGroundingReport:
    """Audio-corruption grounding report across ``none``, ``shuffle``, ``zeros``.

    Attributes:
        threshold: Occupancy cutoff applied to slot probabilities.
        tolerance_sec: Time match window in seconds.
        n_charts: Charts evaluated.
        n_beats: Pooled integer beats across ``n_charts``.
        conditions: Mapping from corruption kind to its condition report.
        slot_f1_drop_shuffle: ``none.slot_f1_at_05 - shuffle.slot_f1_at_05``.
        slot_f1_drop_zeros: ``none.slot_f1_at_05 - zeros.slot_f1_at_05``.
        event_f1_drop_shuffle: ``none.micro_event_f1 - shuffle.micro_event_f1``.
        event_f1_drop_zeros: ``none.micro_event_f1 - zeros.micro_event_f1``.
    """

    threshold: float
    tolerance_sec: float
    n_charts: int
    n_beats: int
    conditions: dict[str, AudioGroundingConditionReport]
    slot_f1_drop_shuffle: float
    slot_f1_drop_zeros: float
    event_f1_drop_shuffle: float
    event_f1_drop_zeros: float

    def as_dict(self) -> dict[str, object]:
        """Serialize full audio-grounding report for JSON.

        Returns:
            JSON-serializable mapping.
        """
        return {
            "metric": "audio_grounding_ablation",
            "threshold": self.threshold,
            "tolerance_sec": self.tolerance_sec,
            "n_charts": self.n_charts,
            "n_beats": self.n_beats,
            "slot_f1_drop_shuffle": self.slot_f1_drop_shuffle,
            "slot_f1_drop_zeros": self.slot_f1_drop_zeros,
            "event_f1_drop_shuffle": self.event_f1_drop_shuffle,
            "event_f1_drop_zeros": self.event_f1_drop_zeros,
            "conditions": {
                name: cond.as_dict() for name, cond in self.conditions.items()
            },
        }


class TorchSlotPredictor:
    """Adapter exposing a PyTorch model via :class:`SlotPredictor`.

    Args:
        model: PyTorch ITGPT placement model returning slot probabilities.
        device: Target compute device. Defaults to the model's parameter device.
        amp_dtype: Optional autocast dtype during inference (``None`` for fp32).
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        device: torch.device | None = None,
        amp_dtype: torch.dtype | None = None,
    ) -> None:
        self.model = model
        if device is None:
            first_param = next(model.parameters(), None)
            self.device = (
                first_param.device if first_param is not None else torch.device("cpu")
            )
        else:
            self.device = device
        self.amp_dtype = amp_dtype

    @torch.no_grad()
    def predict(self, inputs: object, verbose: int = 0) -> np.ndarray:
        """Run inference in eval mode and return float32 NumPy probabilities.

        Args:
            inputs: Dictionary of NumPy arrays (``audio``, ``bpm``, ``difficulty``).
            verbose: Unused compatibility verbosity parameter.

        Returns:
            Float32 NumPy array of shape ``(batch, beats, 48)``.

        Raises:
            TypeError: If ``inputs`` is not a dict of array-like objects.
        """
        del verbose
        if not isinstance(inputs, dict):
            raise TypeError(
                f"Expected dict of NumPy inputs, got {type(inputs).__name__}"
            )
        was_training = self.model.training
        self.model.eval()
        try:
            target_audio_dtype = (
                self.amp_dtype if self.amp_dtype is not None else torch.float32
            )
            non_blocking = self.device.type == "cuda"
            tensor_inputs: dict[str, torch.Tensor] = {}
            for key, val in inputs.items():
                k = str(key)
                raw_t = (
                    torch.from_numpy(val)
                    if isinstance(val, np.ndarray)
                    else torch.as_tensor(val)
                )
                moved = raw_t.to(device=self.device, non_blocking=non_blocking)
                desired = target_audio_dtype if k == "audio" else torch.float32
                if moved.dtype != desired:
                    moved = moved.to(dtype=desired)
                tensor_inputs[k] = moved
            with runtime.autocast_context(self.device, self.amp_dtype):
                probs = self.model(tensor_inputs)
            return probs.detach().float().cpu().numpy()
        finally:
            if was_training:
                self.model.train()


def _as_predictor(
    model: nn.Module | SlotPredictor,
    *,
    device: torch.device | None = None,
    amp_dtype: torch.dtype | None = None,
) -> SlotPredictor:
    """Wrap a PyTorch ``nn.Module`` in :class:`TorchSlotPredictor` if needed.

    Args:
        model: PyTorch model or an existing :class:`SlotPredictor`.
        device: Optional inference device.
        amp_dtype: Optional inference autocast dtype.

    Returns:
        Object satisfying :class:`SlotPredictor`.
    """
    if isinstance(model, nn.Module):
        return TorchSlotPredictor(model, device=device, amp_dtype=amp_dtype)
    return model


def _difficulty_source(model: nn.Module | SlotPredictor) -> str:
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


def _prepare_eval_tensor_inputs(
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
    model: nn.Module | SlotPredictor,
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
    predictor = _as_predictor(model, device=device, amp_dtype=amp_dtype)
    diff_source = _difficulty_source(predictor)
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


def _resolve_self_cond_args(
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


def _supports_draft_probs(fn: object) -> bool:
    """Return True if ``fn`` accepts a ``draft_probs`` keyword argument."""
    if not callable(fn):
        return False
    sig = inspect.signature(fn)
    return "draft_probs" in sig.parameters or any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()
    )


def _forward_aux_with_self_cond(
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
            arch_families._BaseStage1PlacementModel.build_self_cond_draft_probs(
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


def predict_charts_slots_and_holds(
    model: nn.Module | SlotPredictor,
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
        beat_hmm_gamma_min: Optional lower dynamic HMM transition exponent bound
            used with ``sigmoid(beat_transition_logits)`` when available.
        beat_hmm_gamma_max: Optional upper dynamic HMM transition exponent bound
            used with ``sigmoid(beat_transition_logits)`` when available.
        self_cond_passes: Number of eval refinement passes (default ``1`` preserves
            exact baseline behavior; ``>= 2`` passes audio-gated ``draft_probs``
            iteratively to ``forward_with_aux``).
        self_cond_mask_ratio: Fraction in ``[0, 1)`` of highest-entropy active
            beats masked out between iterative passes (``0.0`` keeps all active).
        self_cond_blend: Logit blend weight in ``[0, 1]`` between Pass-1 logits
            and final Pass-K logits (default ``1.0`` uses Pass-K logits directly).
        out_aux: Optional dictionary populated in-place with auxiliary per-chart
            lists (currently ``"beat_transition_probs"`` when emitted).

    Returns:
        Tuple ``(onset_preds, hold_start_preds, hold_end_preds)`` aligned with
        ``charts`` (with hold lists set to ``None`` when unavailable or
        ``include_hold_probs=False``).

    Raises:
        ValueError: If ``beat_vocab_temp <= 0.0``, ``beat_vocab_blend_weight > 0.0``
            without a compatible ``beat_vocab_size > 0`` model,
            ``beat_hmm_alpha > 0.0`` without valid ``beat_hmm_params``,
            ``beat_hmm_gamma_min``/``beat_hmm_gamma_max`` bounds are invalid, or
            iterative ``self_cond_*`` settings are invalid/unsupported.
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
    sc_passes, sc_mask_ratio, sc_blend = _resolve_self_cond_args(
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
        predictor = _as_predictor(model, device=device, amp_dtype=amp_dtype)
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
        else _difficulty_source(model)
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
    need_aux = bool(blend_w > 0.0 or want_trans_aux or sc_passes > 1)
    forward_aux_fn = getattr(unwrapped, "forward_with_aux", None) if need_aux else None
    vocab_patterns = (
        getattr(unwrapped, "beat_vocab_patterns", None) if blend_w > 0.0 else None
    )
    if sc_passes > 1 and not _supports_draft_probs(forward_aux_fn):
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
    hs_out: list[np.ndarray | None] | None = None
    he_out: list[np.ndarray | None] | None = None
    if has_hold:
        hs_list: list[np.ndarray | None] = [None] * n_charts
        he_list: list[np.ndarray | None] = [None] * n_charts
        hs_out = hs_list
        he_out = he_list
    trans_out: list[np.ndarray | None] | None = None
    if want_trans_aux and callable(forward_aux_fn):
        trans_list: list[np.ndarray | None] = [None] * n_charts
        trans_out = trans_list

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            # Score largest padded-length buckets first to warm peak allocator/compile caches.
            for (padded_len, _has_act), bucket_indices in sorted(
                buckets.items(), key=lambda kv: kv[0], reverse=True
            ):
                for start in range(0, len(bucket_indices), eff_bs):
                    chunk_indices = bucket_indices[start : start + eff_bs]
                    chunk_charts = [charts[i] for i in chunk_indices]
                    inputs_t, _, mask_t = datasets.pack_charts_tensors(
                        chunk_charts,
                        max_beats=max_beats,
                        padded_beats=padded_len,
                        difficulty_source=diff_src,
                    )
                    tensor_inputs = _prepare_eval_tensor_inputs(
                        inputs_t, target_device, amp_dtype
                    )
                    with runtime.autocast_context(target_device, amp_dtype):
                        trans_probs_t: torch.Tensor | None = None
                        if need_aux and callable(forward_aux_fn):
                            logits, aux = _forward_aux_with_self_cond(
                                forward_aux_fn,
                                tensor_inputs,
                                passes=sc_passes,
                                mask_ratio=sc_mask_ratio,
                                cond_blend=sc_blend,
                            )
                            if blend_w > 0.0 and isinstance(
                                vocab_patterns, torch.Tensor
                            ):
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
                                if has_hold
                                and aux is not None
                                and "hold_start_logits" in aux
                                else None
                            )
                            he_probs = (
                                torch.sigmoid(aux["hold_end_logits"])
                                if has_hold
                                and aux is not None
                                and "hold_end_logits" in aux
                                else None
                            )
                            if (
                                trans_out is not None
                                and aux is not None
                                and "beat_transition_logits" in aux
                            ):
                                audio_t = tensor_inputs["audio"]
                                audio_nz_t = (
                                    audio_t.abs().amax(
                                        dim=tuple(range(2, audio_t.ndim))
                                    )
                                    > 0
                                ).to(dtype=torch.float32)
                                trans_probs_t = (
                                    torch.sigmoid(aux["beat_transition_logits"])
                                    * audio_nz_t
                                )
                        elif has_hold and resolved_hold_fn is not None:
                            probs, hs_probs, he_probs = typing.cast(
                                tuple[
                                    torch.Tensor,
                                    torch.Tensor | None,
                                    torch.Tensor | None,
                                ],
                                resolved_hold_fn(tensor_inputs),
                            )
                        else:
                            probs = model(tensor_inputs)
                            hs_probs = None
                            he_probs = None

                    probs_np = probs.detach().float().cpu().numpy()
                    hs_np = (
                        hs_probs.detach().float().cpu().numpy()
                        if hs_probs is not None
                        else None
                    )
                    he_np = (
                        he_probs.detach().float().cpu().numpy()
                        if he_probs is not None
                        else None
                    )
                    trans_np = (
                        trans_probs_t.detach().float().cpu().numpy()
                        if trans_probs_t is not None
                        else None
                    )
                    if hs_np is None or he_np is None:
                        hs_out = None
                        he_out = None
                    if trans_np is None:
                        trans_out = None
                    for row_idx, chart_idx in enumerate(chunk_indices):
                        n_real = int(mask_t[row_idx].sum().item())
                        onset_out[chart_idx] = probs_np[row_idx, :n_real]
                        if hs_out is not None and hs_np is not None:
                            hs_out[chart_idx] = hs_np[row_idx, :n_real]
                        if he_out is not None and he_np is not None:
                            he_out[chart_idx] = he_np[row_idx, :n_real]
                        if trans_out is not None and trans_np is not None:
                            trans_out[chart_idx] = trans_np[row_idx, :n_real]
    finally:
        if was_training:
            model.train()

    final_onset = [typing.cast(np.ndarray, arr) for arr in onset_out]
    final_trans = (
        [typing.cast(np.ndarray, arr) for arr in trans_out]
        if trans_out is not None and all(arr is not None for arr in trans_out)
        else None
    )
    if out_aux is not None and final_trans is not None:
        out_aux["beat_transition_probs"] = final_trans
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


def _score_hold_event_predictions(
    hs_preds: typing.Sequence[np.ndarray],
    he_preds: typing.Sequence[np.ndarray],
    charts: typing.Sequence[ddcl_datasets.DdclChart],
    *,
    threshold: float = constants.THRESHOLD_05,
) -> dict[str, float]:
    """Compute pooled ``hold_start`` / ``hold_end`` precision/recall/F1 metrics."""
    hs_tgts: list[np.ndarray] = []
    he_tgts: list[np.ndarray] = []
    for pred, chart in zip(hs_preds, charts, strict=True):
        n_beats = int(pred.shape[0])
        hs_tgts.append(
            chart.hold_start_slots[:n_beats]
            if chart.hold_start_slots is not None
            else np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32)
        )
        he_tgts.append(
            chart.hold_end_slots[:n_beats]
            if chart.hold_end_slots is not None
            else np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32)
        )
    hs_arr = np.concatenate(hs_preds, axis=0)
    hs_tgt_arr = np.concatenate(hs_tgts, axis=0)
    he_arr = np.concatenate(he_preds, axis=0)
    he_tgt_arr = np.concatenate(he_tgts, axis=0)
    hs_counts = counts_at_threshold(hs_arr, hs_tgt_arr, threshold)
    he_counts = counts_at_threshold(he_arr, he_tgt_arr, threshold)

    def _best_f1(preds: np.ndarray, targets: np.ndarray) -> tuple[float, float]:
        best_f1 = -1.0
        best_th = float(threshold)
        for th in DEFAULT_THRESHOLDS:
            th_f = float(th)
            f1 = counts_at_threshold(preds, targets, th_f).f_score
            if f1 > best_f1:
                best_f1 = f1
                best_th = th_f
        return max(best_f1, 0.0), best_th

    hs_f1_max, hs_best_th = _best_f1(hs_arr, hs_tgt_arr)
    he_f1_max, he_best_th = _best_f1(he_arr, he_tgt_arr)
    hs_pred = hs_counts.true_positives + hs_counts.false_positives
    hs_ref = hs_counts.true_positives + hs_counts.false_negatives
    he_pred = he_counts.true_positives + he_counts.false_positives
    he_ref = he_counts.true_positives + he_counts.false_negatives
    return {
        "hold_start_f1": hs_counts.f_score,
        "hold_start_f1_max": hs_f1_max,
        "hold_start_best_threshold": hs_best_th,
        "hold_start_precision": (
            float(hs_counts.true_positives) / float(hs_pred) if hs_pred > 0 else 0.0
        ),
        "hold_start_recall": (
            float(hs_counts.true_positives) / float(hs_ref) if hs_ref > 0 else 0.0
        ),
        "hold_start_tp": float(hs_counts.true_positives),
        "hold_start_fp": float(hs_counts.false_positives),
        "hold_start_fn": float(hs_counts.false_negatives),
        "hold_end_f1": he_counts.f_score,
        "hold_end_f1_max": he_f1_max,
        "hold_end_best_threshold": he_best_th,
        "hold_end_precision": (
            float(he_counts.true_positives) / float(he_pred) if he_pred > 0 else 0.0
        ),
        "hold_end_recall": (
            float(he_counts.true_positives) / float(he_ref) if he_ref > 0 else 0.0
        ),
        "hold_end_tp": float(he_counts.true_positives),
        "hold_end_fp": float(he_counts.false_positives),
        "hold_end_fn": float(he_counts.false_negatives),
    }


def evaluate_slot48(
    model: nn.Module | SlotPredictor,
    charts: list[ddcl_datasets.DdclChart],
    *,
    seed: int = 42,
    max_beats: int = constants.MAX_BEATS,
    device: torch.device | None = None,
    amp_dtype: torch.dtype | None = None,
    batch_size: int = 1,
    pad_buckets: typing.Sequence[int] | None = None,
    none_predictions: typing.Sequence[np.ndarray] | None = None,
) -> Slot48EvalReport:
    """Pool ``M-slot48`` over full-chart ITGPT predictions.

    Args:
        model: Trained PyTorch placement model or :class:`SlotPredictor`.
        charts: Loaded val charts.
        seed: Null-shuffle seed.
        max_beats: Pad cap used at train time.
        device: Optional inference device.
        amp_dtype: Optional autocast dtype (default ``None`` / fp32).
        batch_size: Maximum charts per length-bucketed batch for ``nn.Module``.
        pad_buckets: Optional static pad bucket lengths.
        none_predictions: Optional precomputed predictions aligned with
            ``charts``.

    Returns:
        Pooled :class:`Slot48EvalReport`.

    Raises:
        ValueError: If ``charts`` is empty or ``none_predictions`` length
            mismatches ``charts``.
    """
    if not charts:
        raise ValueError("charts must be non-empty")
    if none_predictions is not None and len(none_predictions) != len(charts):
        raise ValueError(
            f"none_predictions length ({len(none_predictions)}) != "
            f"charts length ({len(charts)})"
        )
    if none_predictions is not None:
        pred_parts = [np.asarray(arr, dtype=np.float32) for arr in none_predictions]
    else:
        pred_parts, _, _ = predict_charts_slots_and_holds(
            model,
            charts,
            max_beats=max_beats,
            device=device,
            amp_dtype=amp_dtype,
            batch_size=batch_size,
            pad_buckets=pad_buckets,
            include_hold_probs=False,
        )
    tgt_parts = [
        chart.slots[: int(pred.shape[0])]
        for chart, pred in zip(charts, pred_parts, strict=True)
    ]
    return slot48_eval.score_slot48_predictions(
        pred_parts,
        tgt_parts,
        seed=seed,
        threshold_primary=constants.THRESHOLD_05,
        thresholds=DEFAULT_THRESHOLDS,
        citation="omalley2026itgpt",
        published_f1_at_05=constants.PUBLISHED_F1_AT_05_EXPANDED,
        published_f1_max=constants.PUBLISHED_F1_MAX_EXPANDED,
    )


def evaluate_slot48_and_holds(
    model: nn.Module,
    charts: list[ddcl_datasets.DdclChart],
    *,
    seed: int = 42,
    max_beats: int = constants.MAX_BEATS,
    difficulty_source: str | None = None,
    device: torch.device | None = None,
    amp_dtype: torch.dtype | None = None,
    threshold: float = constants.THRESHOLD_05,
    batch_size: int = 1,
    pad_buckets: typing.Sequence[int] | None = None,
    hold_forward_fn: typing.Callable[
        [dict[str, torch.Tensor]],
        tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None],
    ]
    | None = None,
) -> tuple[Slot48EvalReport, dict[str, float]]:
    """Evaluate ``M-slot48`` and hold-event metrics in a single forward pass.

    Args:
        model: Placement model (uses ``forward_with_hold_probs`` once when
            ``hold_event_head=True``).
        charts: Non-empty evaluation charts.
        seed: Null-shuffle seed.
        max_beats: Pad cap used at train time.
        difficulty_source: Optional override for chart difficulty conditioning.
        device: Inference device override.
        amp_dtype: Optional autocast dtype.
        threshold: Probability cutoff for hold-event metrics.
        batch_size: Maximum charts per length-bucketed forward pass.
        pad_buckets: Optional static pad bucket lengths.
        hold_forward_fn: Optional compiled ``forward_with_hold_probs`` callable.

    Returns:
        Tuple ``(slot48_report, hold_metrics)`` where ``hold_metrics`` is
        ``{}`` when ``hold_event_head`` is disabled.

    Raises:
        ValueError: If ``charts`` is empty.
    """
    if not charts:
        raise ValueError("charts must be non-empty")
    pred_parts, hs_preds, he_preds = predict_charts_slots_and_holds(
        model,
        charts,
        max_beats=max_beats,
        difficulty_source=difficulty_source,
        device=device,
        amp_dtype=amp_dtype,
        batch_size=batch_size,
        pad_buckets=pad_buckets,
        include_hold_probs=True,
        hold_forward_fn=hold_forward_fn,
    )
    tgt_parts = [
        chart.slots[: int(pred.shape[0])]
        for chart, pred in zip(charts, pred_parts, strict=True)
    ]
    slot_report = slot48_eval.score_slot48_predictions(
        pred_parts,
        tgt_parts,
        seed=seed,
        threshold_primary=constants.THRESHOLD_05,
        thresholds=DEFAULT_THRESHOLDS,
        citation="omalley2026itgpt",
        published_f1_at_05=constants.PUBLISHED_F1_AT_05_EXPANDED,
        published_f1_max=constants.PUBLISHED_F1_MAX_EXPANDED,
    )
    hold_metrics = (
        _score_hold_event_predictions(hs_preds, he_preds, charts, threshold=threshold)
        if hs_preds is not None and he_preds is not None
        else {}
    )
    return slot_report, hold_metrics


def evaluate_hold_event_slots(
    model: nn.Module,
    charts: list[ddcl_datasets.DdclChart],
    *,
    max_beats: int = constants.MAX_BEATS,
    difficulty_source: str | None = None,
    device: torch.device | None = None,
    amp_dtype: torch.dtype | None = None,
    threshold: float = constants.THRESHOLD_05,
    batch_size: int = 1,
    pad_buckets: typing.Sequence[int] | None = None,
) -> dict[str, float]:
    """Evaluate 48-slot precision/recall/F1 for ``hold_start`` and ``hold_end``.

    Args:
        model: Placement model (returns ``{}`` if ``hold_event_head`` is False).
        charts: Evaluation charts.
        max_beats: Pad cap used at train time.
        difficulty_source: Optional override for chart difficulty conditioning.
        device: Inference device override.
        amp_dtype: Optional autocast dtype.
        threshold: Probability cutoff (default ``0.5``).
        batch_size: Maximum charts per length-bucketed forward pass.
        pad_buckets: Optional static pad bucket lengths.

    Returns:
        Dictionary with ``hold_start_{f1,precision,recall,tp,fp,fn}`` and
        ``hold_end_{f1,precision,recall,tp,fp,fn}``, or ``{}`` when disabled.
    """
    if not charts:
        return {}
    _, hs_preds, he_preds = predict_charts_slots_and_holds(
        model,
        charts,
        max_beats=max_beats,
        difficulty_source=difficulty_source,
        device=device,
        amp_dtype=amp_dtype,
        batch_size=batch_size,
        pad_buckets=pad_buckets,
        include_hold_probs=True,
    )
    if hs_preds is None or he_preds is None:
        return {}
    return _score_hold_event_predictions(
        hs_preds, he_preds, charts, threshold=threshold
    )


def save_val_probs_npz(
    path: str | os.PathLike[str],
    charts: typing.Sequence[ddcl_datasets.DdclChart],
    onset_probs: typing.Sequence[np.ndarray],
    *,
    hold_start_probs: typing.Sequence[np.ndarray] | None = None,
    hold_end_probs: typing.Sequence[np.ndarray] | None = None,
    beat_transition_probs: typing.Sequence[np.ndarray] | None = None,
) -> pathlib.Path:
    """Save compact float16 per-chart probabilities and metadata to ``.npz``.

    Stores concatenated per-beat arrays ``(total_beats, 48)`` alongside
    per-chart metadata (``n_beats``, ``chart_offsets``, ``song_keys``,
    ``difficulties``, ``meters``, ``target_density``) and optional
    ``beat_transition_probs`` ``(total_beats,)`` so ``np.load(...,
    allow_pickle=False)`` loads cleanly without pickled object arrays.

    Args:
        path: Output ``.npz`` file path.
        charts: Evaluated charts aligned with ``onset_probs``.
        onset_probs: Per-chart slot probabilities ``(n_beats_i, 48)``.
        hold_start_probs: Optional per-chart hold-start probabilities.
        hold_end_probs: Optional per-chart hold-end probabilities.
        beat_transition_probs: Optional per-chart repeat-pattern probabilities
            ``(n_beats_i,)`` (from ``sigmoid(beat_transition_logits)``).

    Returns:
        Written :class:`pathlib.Path`.

    Raises:
        ValueError: If ``charts`` is empty or sequence lengths mismatch.
    """
    if not charts:
        raise ValueError("charts must be non-empty")
    if len(onset_probs) != len(charts):
        raise ValueError(
            f"onset_probs length ({len(onset_probs)}) != charts length ({len(charts)})"
        )
    if hold_start_probs is not None and len(hold_start_probs) != len(charts):
        raise ValueError(
            f"hold_start_probs length ({len(hold_start_probs)}) != charts length ({len(charts)})"
        )
    if hold_end_probs is not None and len(hold_end_probs) != len(charts):
        raise ValueError(
            f"hold_end_probs length ({len(hold_end_probs)}) != charts length ({len(charts)})"
        )
    if beat_transition_probs is not None and len(beat_transition_probs) != len(charts):
        raise ValueError(
            f"beat_transition_probs length ({len(beat_transition_probs)}) != "
            f"charts length ({len(charts)})"
        )

    n_beats_arr = np.asarray(
        [
            int(min(chart.n_beats, prob.shape[0]))
            for chart, prob in zip(charts, onset_probs, strict=True)
        ],
        dtype=np.int32,
    )
    chart_offsets = np.zeros(len(charts) + 1, dtype=np.int64)
    np.cumsum(n_beats_arr, out=chart_offsets[1:])
    onset_cat = np.concatenate(
        [
            np.asarray(prob[:n_b], dtype=np.float16)
            for prob, n_b in zip(onset_probs, n_beats_arr, strict=True)
        ],
        axis=0,
    )
    targets_cat = np.concatenate(
        [
            np.asarray(chart.slots[:n_b], dtype=np.float16)
            for chart, n_b in zip(charts, n_beats_arr, strict=True)
        ],
        axis=0,
    )
    target_density = np.asarray(
        [
            float(np.sum(chart.slots[:n_b])) / float(max(1, int(n_b)))
            for chart, n_b in zip(charts, n_beats_arr, strict=True)
        ],
        dtype=np.float32,
    )
    payload: dict[str, np.ndarray] = {
        "onset_probs": onset_cat,
        "targets": targets_cat,
        "song_keys": np.asarray([chart.song_key for chart in charts]),
        "difficulties": np.asarray([chart.difficulty for chart in charts]),
        "meters": np.asarray([int(chart.meter) for chart in charts], dtype=np.int32),
        "n_beats": n_beats_arr,
        "chart_offsets": chart_offsets,
        "target_density": target_density,
    }
    if hold_start_probs is not None:
        payload["hold_start_probs"] = np.concatenate(
            [
                np.asarray(prob[:n_b], dtype=np.float16)
                for prob, n_b in zip(hold_start_probs, n_beats_arr, strict=True)
            ],
            axis=0,
        )
    if hold_end_probs is not None:
        payload["hold_end_probs"] = np.concatenate(
            [
                np.asarray(prob[:n_b], dtype=np.float16)
                for prob, n_b in zip(hold_end_probs, n_beats_arr, strict=True)
            ],
            axis=0,
        )
    if beat_transition_probs is not None:
        payload["beat_transition_probs"] = np.concatenate(
            [
                np.asarray(prob[:n_b], dtype=np.float16).reshape(int(n_b))
                for prob, n_b in zip(beat_transition_probs, n_beats_arr, strict=True)
            ],
            axis=0,
        )
    out_path = pathlib.Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    typing.cast(typing.Any, np.savez_compressed)(out_path, **payload)
    return out_path


def report_as_dict(report: Slot48EvalReport, *, weights: str) -> dict[str, object]:
    """Serialize a report with ITGPT Table 2 citations.

    Args:
        report: Pooled ``M-slot48`` scores.
        weights: Checkpoint label (``last``, ``best``, ``best_slot_f1``, ``eval``).

    Returns:
        JSON-serializable mapping.
    """
    return slot48_eval.report_as_dict(
        report,
        weights=weights,
        citation="omalley2026itgpt",
        published_f1_at_05=constants.PUBLISHED_F1_AT_05_EXPANDED,
        published_f1_max=constants.PUBLISHED_F1_MAX_EXPANDED,
    )


def evaluate_audio_grounding(
    model: nn.Module | SlotPredictor,
    charts: list[ddcl_datasets.DdclChart],
    *,
    threshold: float = constants.THRESHOLD_05,
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
    tolerance_sec: float = timing_match.DEFAULT_TOLERANCE_SEC,
    max_beats: int = constants.MAX_BEATS,
    seed: int = DEFAULT_GROUNDING_SEED,
    device: torch.device | None = None,
    amp_dtype: torch.dtype | None = None,
    none_predictions: typing.Sequence[np.ndarray] | None = None,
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
) -> AudioGroundingReport:
    """Run ``none``, ``shuffle``, and ``zeros`` beat-audio grounding checks.

    Args:
        model: PyTorch ITGPT placement model or :class:`SlotPredictor`.
        charts: Loaded beat-grid charts with BPM segments and onset times.
        threshold: Occupancy cutoff for slot F1, decoded timing, and flip rates.
        thresholds: Sweep for ``slot_f1_max``.
        tolerance_sec: Match window in seconds.
        max_beats: Pad cap used at train time.
        seed: Base RNG seed for shuffling and null baselines.
        device: Optional inference device.
        amp_dtype: Optional autocast dtype (default fp32).
        none_predictions: Optional precomputed uncorrupted predictions aligned
            with ``charts`` to avoid a redundant forward pass.
        beat_vocab_blend_weight: Optional decode-time beat-vocab log-odds blend
            weight applied uniformly across ``none``, ``shuffle``, and ``zeros``.
        beat_vocab_temp: Positive softmax temperature for beat-vocab blending.
        beat_hmm_alpha: Optional Soft Forward-Backward HMM marginal blend weight
            in ``[0, 1]`` (``0.0`` disables).
        beat_hmm_gamma: Non-negative transition prior weight for HMM decoding.
        beat_hmm_params: Optional ``(vocab_patterns, log_uni, log_trans)`` mined
            from the training split (required when ``beat_hmm_alpha > 0.0``).
        beat_hmm_gamma_min: Optional lower dynamic HMM transition exponent bound.
        beat_hmm_gamma_max: Optional upper dynamic HMM transition exponent bound.
        self_cond_passes: Number of eval refinement passes (``1`` = baseline).
        self_cond_mask_ratio: Fraction in ``[0, 1)`` of highest-entropy beats
            masked between iterative refinement passes.
        self_cond_blend: Logit blend weight in ``[0, 1]`` between Pass-1 and
            Pass-K logits.

    Returns:
        :class:`AudioGroundingReport` across all corruption modes.

    Raises:
        ValueError: If ``charts`` is empty, any chart exceeds ``max_beats``, or
            ``none_predictions`` length does not match ``charts``.
    """
    if not charts:
        raise ValueError("charts must be non-empty")
    if none_predictions is not None and len(none_predictions) != len(charts):
        raise ValueError(
            f"none_predictions length ({len(none_predictions)}) != "
            f"charts length ({len(charts)})"
        )
    for chart in charts:
        if chart.n_beats > max_beats:
            raise ValueError(
                f"chart {chart.song_key} has {chart.n_beats} beats > "
                f"max_beats={max_beats}"
            )
    sc_passes, sc_mask_ratio, sc_blend = _resolve_self_cond_args(
        self_cond_passes, self_cond_mask_ratio, self_cond_blend
    )
    preds_by_kind: dict[str, list[np.ndarray]] = {}
    if (
        float(beat_vocab_blend_weight) > 0.0
        or float(beat_hmm_alpha) > 0.0
        or sc_passes > 1
    ):
        for kind in CORRUPTION_KINDS:
            if kind == "none" and none_predictions is not None:
                preds_by_kind[kind] = [
                    np.asarray(arr, dtype=np.float32) for arr in none_predictions
                ]
            else:
                corrupted = [
                    corrupt_chart_audio(chart, kind, seed=seed + idx)
                    for idx, chart in enumerate(charts)
                ]
                preds_by_kind[kind], _, _ = predict_charts_slots_and_holds(
                    model,
                    corrupted,
                    max_beats=max_beats,
                    device=device,
                    amp_dtype=amp_dtype,
                    beat_vocab_blend_weight=beat_vocab_blend_weight,
                    beat_vocab_temp=beat_vocab_temp,
                    beat_hmm_alpha=beat_hmm_alpha,
                    beat_hmm_gamma=beat_hmm_gamma,
                    beat_hmm_params=beat_hmm_params,
                    beat_hmm_gamma_min=beat_hmm_gamma_min,
                    beat_hmm_gamma_max=beat_hmm_gamma_max,
                    self_cond_passes=sc_passes,
                    self_cond_mask_ratio=sc_mask_ratio,
                    self_cond_blend=sc_blend,
                )
    else:
        predictor = _as_predictor(model, device=device, amp_dtype=amp_dtype)
        for kind in CORRUPTION_KINDS:
            if kind == "none" and none_predictions is not None:
                preds_by_kind[kind] = [
                    np.asarray(arr, dtype=np.float32) for arr in none_predictions
                ]
            else:
                preds_by_kind[kind] = [
                    predict_chart_slots(
                        predictor,
                        corrupt_chart_audio(chart, kind, seed=seed + idx),
                        max_beats=max_beats,
                    )
                    for idx, chart in enumerate(charts)
                ]

    tgt_all = np.concatenate([chart.slots for chart in charts], axis=0)
    rng_null = np.random.default_rng(seed)
    null_pred = shuffle_slot_null(tgt_all, rng_null)
    null_counts = counts_at_threshold(null_pred, tgt_all, threshold)

    baseline_preds = preds_by_kind["none"]
    conditions: dict[str, AudioGroundingConditionReport] = {}
    for kind in CORRUPTION_KINDS:
        kind_preds = preds_by_kind[kind]
        pred_all = np.concatenate(kind_preds, axis=0)
        slot_counts, best_f1, best_thr = slot48_eval.sweep_slot_counts(
            pred_all,
            tgt_all,
            threshold=float(threshold),
            thresholds=thresholds,
        )

        event_tp = 0
        event_fp = 0
        event_fn = 0
        total_pred = 0
        total_ref = 0
        tm_matched = 0
        for chart, pred_slots in zip(charts, kind_preds, strict=True):
            ref_times = np.asarray(chart.gt_times_sec, dtype=np.float64)
            pred_times = (
                ddcl_slots.occupied_center_times(
                    pred_slots,
                    chart.offset_sec,
                    chart.bpm_segments,
                    threshold=threshold,
                )
                if chart.bpm_segments
                else np.empty((0,), dtype=np.float64)
            )
            counts = peak_pick.match_onsets(
                pred_times,
                ref_times,
                tolerance_sec=tolerance_sec,
            )
            event_tp += counts.true_positives
            event_fp += counts.false_positives
            event_fn += counts.false_negatives
            n_tm_matched, _ = timing_match.timing_match_counts_numpy(
                pred_times,
                ref_times,
                tolerance_sec=tolerance_sec,
            )
            tm_matched += n_tm_matched
            total_pred += int(pred_times.size)
            total_ref += int(ref_times.size)

        micro_event_f1 = peak_pick.OnsetMatchCounts(
            true_positives=event_tp,
            false_positives=event_fp,
            false_negatives=event_fn,
        ).f_score
        micro_tm = timing_match.micro_timing_match_rate(
            tm_matched,
            total_ref,
            total_pred,
        )
        mean_abs_delta, flip_rate, jaccard_dist = _prediction_shift_stats(
            baseline_preds,
            kind_preds,
            threshold=threshold,
        )
        conditions[kind] = AudioGroundingConditionReport(
            corruption=kind,
            slot_f1_at_05=slot_counts.f_score,
            slot_f1_max=best_f1,
            slot_best_threshold=best_thr,
            slot_null_f1_at_05=null_counts.f_score,
            slot_skill_f1_at_05=slot_counts.f_score - null_counts.f_score,
            slot_tp=slot_counts.true_positives,
            slot_fp=slot_counts.false_positives,
            slot_fn=slot_counts.false_negatives,
            micro_event_f1=micro_event_f1,
            micro_timing_match=micro_tm,
            n_pred=total_pred,
            n_ref=total_ref,
            mean_abs_prob_delta=mean_abs_delta,
            slot_flip_rate=flip_rate,
            occupied_jaccard_distance=jaccard_dist,
        )

    none_cond = conditions["none"]
    return AudioGroundingReport(
        threshold=float(threshold),
        tolerance_sec=float(tolerance_sec),
        n_charts=len(charts),
        n_beats=int(tgt_all.shape[0]),
        conditions=conditions,
        slot_f1_drop_shuffle=none_cond.slot_f1_at_05
        - conditions["shuffle"].slot_f1_at_05,
        slot_f1_drop_zeros=none_cond.slot_f1_at_05 - conditions["zeros"].slot_f1_at_05,
        event_f1_drop_shuffle=none_cond.micro_event_f1
        - conditions["shuffle"].micro_event_f1,
        event_f1_drop_zeros=none_cond.micro_event_f1
        - conditions["zeros"].micro_event_f1,
    )


def _slice_metrics_dict(counts: Slot48Counts) -> dict[str, object]:
    """Convert pooled counts into a compact slice metrics dictionary.

    Args:
        counts: Pooled :class:`Slot48Counts` for one slice.

    Returns:
        JSON-serializable metrics with precision, recall, F1, and counts.
    """
    n_pred = counts.true_positives + counts.false_positives
    n_ref = counts.true_positives + counts.false_negatives
    precision = float(counts.true_positives) / float(n_pred) if n_pred > 0 else 0.0
    recall = float(counts.true_positives) / float(n_ref) if n_ref > 0 else 0.0
    return {
        "f1": counts.f_score,
        "precision": precision,
        "recall": recall,
        "tp": counts.true_positives,
        "fp": counts.false_positives,
        "fn": counts.false_negatives,
        "errors": counts.false_positives + counts.false_negatives,
        "n_pred": n_pred,
        "n_ref": n_ref,
    }


def _meter_bucket(meter: int) -> str:
    """Map an integer chart meter into the canonical reporting bucket.

    Args:
        meter: Chart ``#METER`` integer.

    Returns:
        Bucket label (``<=8``, ``9-10``, ``11-12``, or ``13+``).
    """
    if meter <= 8:
        return "<=8"
    if meter <= 10:
        return "9-10"
    if meter <= 12:
        return "11-12"
    return "13+"


def _add_counts(
    bucket: dict[str, list[int]],
    key: str,
    counts: Slot48Counts,
) -> None:
    """Accumulate TP/FP/FN totals into a named slice bucket.

    Args:
        bucket: Mutable mapping of slice key to ``[tp, fp, fn]``.
        key: Slice label.
        counts: Counts to add.
    """
    acc = bucket.setdefault(key, [0, 0, 0])
    acc[0] += counts.true_positives
    acc[1] += counts.false_positives
    acc[2] += counts.false_negatives


def evaluate_slot48_slices(
    model: nn.Module | SlotPredictor,
    charts: list[ddcl_datasets.DdclChart],
    *,
    threshold: float = constants.THRESHOLD_05,
    max_beats: int = constants.MAX_BEATS,
    device: torch.device | None = None,
    amp_dtype: torch.dtype | None = None,
    none_predictions: typing.Sequence[np.ndarray] | None = None,
    batch_size: int = 1,
) -> dict[str, object]:
    """Compute pooled ``M-slot48`` breakdowns by subdivision, pack, meter, and position.

    Args:
        model: PyTorch ITGPT placement model or :class:`SlotPredictor`.
        charts: Loaded beat-grid charts.
        threshold: Binary decision cutoff (default ``0.5``).
        max_beats: Pad cap used at train time.
        device: Optional inference device.
        amp_dtype: Optional autocast dtype (default fp32).
        none_predictions: Optional precomputed uncorrupted predictions aligned
            with ``charts``.
        batch_size: Maximum charts per length-bucketed batch for ``nn.Module``.

    Returns:
        JSON-serializable dictionary with ``overall``, ``by_subdivision``,
        ``by_position``, ``by_meter``, and ``by_pack`` metrics.

    Raises:
        ValueError: If ``charts`` is empty, any chart exceeds ``max_beats``, or
            ``none_predictions`` length mismatches ``charts``.
    """
    if not charts:
        raise ValueError("charts must be non-empty")
    if none_predictions is not None and len(none_predictions) != len(charts):
        raise ValueError(
            f"none_predictions length ({len(none_predictions)}) != "
            f"charts length ({len(charts)})"
        )
    for chart in charts:
        if chart.n_beats > max_beats:
            raise ValueError(
                f"chart {chart.song_key} has {chart.n_beats} beats > "
                f"max_beats={max_beats}"
            )
    if none_predictions is not None:
        preds = [np.asarray(arr, dtype=np.float32) for arr in none_predictions]
    else:
        preds, _, _ = predict_charts_slots_and_holds(
            model,
            charts,
            max_beats=max_beats,
            device=device,
            amp_dtype=amp_dtype,
            batch_size=batch_size,
        )

    subdiv_slots: dict[str, list[int]] = {
        "quarter": [0],
        "8th": [24],
        "16th_off": [12, 36],
        "24th": [8, 16, 32, 40],
    }
    covered = {idx for cols in subdiv_slots.values() for idx in cols}
    subdiv_slots["other"] = [idx for idx in range(48) if idx not in covered]

    overall = [0, 0, 0]
    by_subdiv: dict[str, list[int]] = {}
    by_pos: dict[str, list[int]] = {}
    by_meter: dict[str, list[int]] = {}
    by_pack: dict[str, list[int]] = {}

    for chart, pred in zip(charts, preds, strict=True):
        tgt = chart.slots
        c_all = counts_at_threshold(pred, tgt, threshold)
        overall[0] += c_all.true_positives
        overall[1] += c_all.false_positives
        overall[2] += c_all.false_negatives

        for name, cols in subdiv_slots.items():
            _add_counts(
                by_subdiv,
                name,
                counts_at_threshold(pred[:, cols], tgt[:, cols], threshold),
            )

        n_beats = int(tgt.shape[0])
        intro_end = max(1, int(0.10 * n_beats))
        outro_start = max(intro_end, int(0.90 * n_beats))
        _add_counts(
            by_pos,
            "intro_0_10",
            counts_at_threshold(pred[:intro_end], tgt[:intro_end], threshold),
        )
        if outro_start > intro_end:
            _add_counts(
                by_pos,
                "body_10_90",
                counts_at_threshold(
                    pred[intro_end:outro_start],
                    tgt[intro_end:outro_start],
                    threshold,
                ),
            )
        if outro_start < n_beats:
            _add_counts(
                by_pos,
                "outro_90_100",
                counts_at_threshold(pred[outro_start:], tgt[outro_start:], threshold),
            )

        _add_counts(by_meter, _meter_bucket(int(chart.meter)), c_all)
        pack = (
            chart.song_key.split("/", 1)[0] if "/" in chart.song_key else chart.song_key
        )
        _add_counts(by_pack, pack, c_all)

    def _finalize(
        raw: dict[str, list[int]], order: tuple[str, ...] | None = None
    ) -> dict[str, dict[str, object]]:
        keys = (
            [k for k in order if k in raw] if order is not None else sorted(raw.keys())
        )
        return {
            k: _slice_metrics_dict(Slot48Counts(raw[k][0], raw[k][1], raw[k][2]))
            for k in keys
        }

    return {
        "metric": "M-slot48_slices",
        "threshold": float(threshold),
        "n_charts": len(charts),
        "n_beats": sum(int(c.n_beats) for c in charts),
        "overall": _slice_metrics_dict(
            Slot48Counts(overall[0], overall[1], overall[2])
        ),
        "by_subdivision": _finalize(
            by_subdiv, ("quarter", "8th", "16th_off", "24th", "other")
        ),
        "by_position": _finalize(by_pos, ("intro_0_10", "body_10_90", "outro_90_100")),
        "by_meter": _finalize(by_meter, ("<=8", "9-10", "11-12", "13+")),
        "by_pack": _finalize(by_pack),
    }


def _subdivision_slot_map() -> dict[str, list[int]]:
    """Return canonical 48-slot column indices grouped by rhythmic subdivision."""
    subdiv_slots: dict[str, list[int]] = {
        "quarter": [0],
        "8th": [24],
        "16th_off": [12, 36],
        "24th": [8, 16, 32, 40],
    }
    covered = {idx for cols in subdiv_slots.values() for idx in cols}
    subdiv_slots["other"] = [
        idx for idx in range(constants.N_SLOTS) if idx not in covered
    ]
    return subdiv_slots


def decode_topk_slots(
    scores: np.ndarray,
    target_count: int,
    *,
    min_score: float | None = None,
    max_score: float | None = None,
) -> np.ndarray:
    """Select the ``target_count`` highest-scoring slots as binary predictions.

    Args:
        scores: Per-slot scores ``(n_beats, 48)`` (probabilities or adjusted
            log-odds).
        target_count: Exact number of slots to activate (clamped to
            ``[0, scores.size]``).
        min_score: Optional floor: never activate slots strictly below this
            score even if ``target_count`` is not reached.
        max_score: Optional ceiling: always activate slots at or above this
            score even if ``target_count`` is exceeded.

    Returns:
        Binary float32 array of shape ``scores.shape``.
    """
    arr = np.asarray(scores, dtype=np.float64)
    out = np.zeros(arr.shape, dtype=np.float32)
    flat = arr.ravel()
    k = max(0, min(int(target_count), int(flat.size)))
    if k > 0:
        if k >= flat.size:
            mask = np.ones(flat.shape, dtype=bool)
        else:
            cutoff = float(np.partition(flat, flat.size - k)[flat.size - k])
            greater = flat > cutoff
            n_greater = int(greater.sum())
            mask = greater.copy()
            rem = k - n_greater
            if rem > 0:
                ties = np.flatnonzero(flat == cutoff)
                mask[ties[:rem]] = True
        if min_score is not None:
            mask = np.logical_and(mask, flat >= float(min_score))
        if max_score is not None:
            mask = np.logical_or(mask, flat >= float(max_score))
        out.ravel()[mask] = 1.0
    elif max_score is not None:
        out.ravel()[flat >= float(max_score)] = 1.0
    return out


def _safe_logit(probs: np.ndarray) -> np.ndarray:
    """Map probabilities in ``[0, 1]`` to numerically stable float64 logits."""
    clipped = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


def _fit_subdivision_thresholds(
    preds: list[np.ndarray],
    targets: list[np.ndarray],
    subdiv_slots: dict[str, list[int]],
    thresholds: tuple[float, ...],
) -> dict[str, float]:
    """Choose the F1-maximizing threshold independently for each subdivision."""
    pred_all = np.concatenate(preds, axis=0)
    tgt_all = np.concatenate(targets, axis=0)
    best_thr: dict[str, float] = {}
    for name, cols in subdiv_slots.items():
        p_col = pred_all[:, cols]
        t_col = tgt_all[:, cols]
        if int((t_col >= 0.5).sum()) == 0:
            best_thr[name] = constants.THRESHOLD_05
            continue
        best_t = constants.THRESHOLD_05
        best_f1 = counts_at_threshold(p_col, t_col, best_t).f_score
        for thr in thresholds:
            score = counts_at_threshold(p_col, t_col, thr).f_score
            if score > best_f1:
                best_f1 = score
                best_t = float(thr)
        best_thr[name] = best_t
    return best_thr


def _score_binary_predictions(
    charts: list[ddcl_datasets.DdclChart],
    bin_preds: list[np.ndarray],
    subdiv_slots: dict[str, list[int]],
    *,
    tolerance_sec: float = timing_match.DEFAULT_TOLERANCE_SEC,
) -> dict[str, object]:
    """Score pooled slot F1, ±20 ms event F1, and subdivision/meter slices."""
    overall = [0, 0, 0]
    by_subdiv: dict[str, list[int]] = {}
    by_meter: dict[str, list[int]] = {}
    by_pack: dict[str, list[int]] = {}
    event_tp = 0
    event_fp = 0
    event_fn = 0
    total_pred = 0
    total_ref = 0

    for chart, pred_bin in zip(charts, bin_preds, strict=True):
        tgt = chart.slots
        c_all = counts_at_threshold(pred_bin, tgt, 0.5)
        overall[0] += c_all.true_positives
        overall[1] += c_all.false_positives
        overall[2] += c_all.false_negatives
        for name, cols in subdiv_slots.items():
            _add_counts(
                by_subdiv,
                name,
                counts_at_threshold(pred_bin[:, cols], tgt[:, cols], 0.5),
            )
        _add_counts(by_meter, _meter_bucket(int(chart.meter)), c_all)
        pack = (
            chart.song_key.split("/", 1)[0] if "/" in chart.song_key else chart.song_key
        )
        _add_counts(by_pack, pack, c_all)

        ref_times = np.asarray(chart.gt_times_sec, dtype=np.float64)
        pred_times = (
            ddcl_slots.occupied_center_times(
                pred_bin,
                chart.offset_sec,
                chart.bpm_segments,
                threshold=0.5,
            )
            if chart.bpm_segments
            else np.empty((0,), dtype=np.float64)
        )
        ev_counts = peak_pick.match_onsets(
            pred_times,
            ref_times,
            tolerance_sec=tolerance_sec,
        )
        event_tp += ev_counts.true_positives
        event_fp += ev_counts.false_positives
        event_fn += ev_counts.false_negatives
        total_pred += int(pred_times.size)
        total_ref += int(ref_times.size)

    def _finalize(
        raw: dict[str, list[int]], order: tuple[str, ...] | None = None
    ) -> dict[str, dict[str, object]]:
        keys = (
            [k for k in order if k in raw] if order is not None else sorted(raw.keys())
        )
        return {
            k: _slice_metrics_dict(Slot48Counts(raw[k][0], raw[k][1], raw[k][2]))
            for k in keys
        }

    overall_dict = _slice_metrics_dict(Slot48Counts(overall[0], overall[1], overall[2]))
    overall_dict["micro_event_f1"] = peak_pick.OnsetMatchCounts(
        true_positives=event_tp,
        false_positives=event_fp,
        false_negatives=event_fn,
    ).f_score
    overall_dict["density_ratio"] = (
        float(total_pred) / float(total_ref) if total_ref > 0 else 0.0
    )
    return {
        "overall": overall_dict,
        "by_subdivision": _finalize(
            by_subdiv, ("quarter", "8th", "16th_off", "24th", "other")
        ),
        "by_meter": _finalize(by_meter, ("<=8", "9-10", "11-12", "13+")),
        "by_pack": _finalize(by_pack),
    }


def evaluate_decoding_strategies(
    model: nn.Module | SlotPredictor,
    charts: list[ddcl_datasets.DdclChart],
    *,
    max_beats: int = constants.MAX_BEATS,
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
    tolerance_sec: float = timing_match.DEFAULT_TOLERANCE_SEC,
    device: torch.device | None = None,
    amp_dtype: torch.dtype | None = None,
    none_predictions: typing.Sequence[np.ndarray] | None = None,
    batch_size: int = 1,
) -> dict[str, object]:
    """Compare zero-training decoding strategies with leakage-free LOSO CV.

    Evaluates five decoding methods on the exact same model probability outputs:
    ``fixed_05`` (baseline 0.5 cutoff), ``topk_density`` (exact per-chart
    target step count ``K = round(steps_per_beat * n_beats)``),
    ``topk_clamped`` (top-``K`` bounded to probabilities in ``[0.15, 0.85]``),
    ``loso_subdiv`` (leave-one-song-out per-subdivision thresholds), and
    ``loso_subdiv_topk`` (LOSO log-odds subdivision calibration + top-``K``).

    Args:
        model: Trained PyTorch placement model or :class:`SlotPredictor`.
        charts: Loaded validation charts.
        max_beats: Pad cap used at train time.
        thresholds: Candidate threshold grid for LOSO subdivision calibration.
        tolerance_sec: Time match window for ±20 ms ``micro_event_f1``.
        device: Optional inference device.
        amp_dtype: Optional autocast dtype (default fp32).
        none_predictions: Optional precomputed predictions aligned with
            ``charts``.
        batch_size: Maximum charts per length-bucketed batch for ``nn.Module``.

    Returns:
        JSON-serializable comparison dictionary keyed by decoding strategy.

    Raises:
        ValueError: If ``charts`` is empty, any chart exceeds ``max_beats``, or
            ``none_predictions`` length mismatches ``charts``.
    """
    if not charts:
        raise ValueError("charts must be non-empty")
    if none_predictions is not None and len(none_predictions) != len(charts):
        raise ValueError(
            f"none_predictions length ({len(none_predictions)}) != "
            f"charts length ({len(charts)})"
        )
    for chart in charts:
        if chart.n_beats > max_beats:
            raise ValueError(
                f"chart {chart.song_key} has {chart.n_beats} beats > "
                f"max_beats={max_beats}"
            )
    subdiv_slots = _subdivision_slot_map()
    if none_predictions is not None:
        preds = [np.asarray(arr, dtype=np.float32) for arr in none_predictions]
    else:
        preds, _, _ = predict_charts_slots_and_holds(
            model,
            charts,
            max_beats=max_beats,
            device=device,
            amp_dtype=amp_dtype,
            batch_size=batch_size,
        )
    targets = [chart.slots for chart in charts]
    target_counts = [int(round(float(chart.slots.sum()))) for chart in charts]

    fixed_bins = [(p >= constants.THRESHOLD_05).astype(np.float32) for p in preds]
    topk_bins = [
        decode_topk_slots(p, k) for p, k in zip(preds, target_counts, strict=True)
    ]
    topk_clamped_bins = [
        decode_topk_slots(p, k, min_score=0.15, max_score=0.85)
        for p, k in zip(preds, target_counts, strict=True)
    ]

    song_keys = [chart.song_key for chart in charts]
    unique_songs = sorted(set(song_keys))
    loso_subdiv_bins: list[np.ndarray] = [
        np.zeros_like(p, dtype=np.float32) for p in preds
    ]
    loso_subdiv_topk_bins: list[np.ndarray] = [
        np.zeros_like(p, dtype=np.float32) for p in preds
    ]
    fold_thresholds: dict[str, list[float]] = {k: [] for k in subdiv_slots}

    for held_song in unique_songs:
        train_idx = [i for i, key in enumerate(song_keys) if key != held_song]
        eval_idx = [i for i, key in enumerate(song_keys) if key == held_song]
        if train_idx:
            sub_thr = _fit_subdivision_thresholds(
                [preds[i] for i in train_idx],
                [targets[i] for i in train_idx],
                subdiv_slots,
                thresholds,
            )
        else:
            sub_thr = dict.fromkeys(subdiv_slots, constants.THRESHOLD_05)
        for name, val in sub_thr.items():
            fold_thresholds[name].append(float(val))
        thr_vec = np.full(
            (constants.N_SLOTS,), constants.THRESHOLD_05, dtype=np.float64
        )
        for name, cols in subdiv_slots.items():
            thr_vec[cols] = float(sub_thr[name])
        thr_logits = _safe_logit(thr_vec)
        for i in eval_idx:
            loso_subdiv_bins[i] = (preds[i] >= thr_vec[None, :]).astype(np.float32)
            adjusted_scores = _safe_logit(preds[i]) - thr_logits[None, :]
            loso_subdiv_topk_bins[i] = decode_topk_slots(
                adjusted_scores, target_counts[i]
            )

    mean_subdiv_thr = {
        name: float(np.mean(vals)) if vals else constants.THRESHOLD_05
        for name, vals in fold_thresholds.items()
    }
    return {
        "metric": "M-slot48_decoding_strategies",
        "n_charts": len(charts),
        "n_songs": len(unique_songs),
        "n_beats": sum(int(c.n_beats) for c in charts),
        "loso_mean_subdiv_thresholds": mean_subdiv_thr,
        "strategies": {
            "fixed_05": _score_binary_predictions(
                charts, fixed_bins, subdiv_slots, tolerance_sec=tolerance_sec
            ),
            "topk_density": _score_binary_predictions(
                charts, topk_bins, subdiv_slots, tolerance_sec=tolerance_sec
            ),
            "topk_clamped": _score_binary_predictions(
                charts, topk_clamped_bins, subdiv_slots, tolerance_sec=tolerance_sec
            ),
            "loso_subdiv": _score_binary_predictions(
                charts, loso_subdiv_bins, subdiv_slots, tolerance_sec=tolerance_sec
            ),
            "loso_subdiv_topk": _score_binary_predictions(
                charts, loso_subdiv_topk_bins, subdiv_slots, tolerance_sec=tolerance_sec
            ),
        },
    }
