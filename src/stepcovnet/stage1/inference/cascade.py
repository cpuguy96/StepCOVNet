"""Top-down hierarchical subset cascade pack inference reusing 1 shared audio prefix."""

from __future__ import annotations

import collections.abc
import typing

import numpy as np
import torch
from torch import nn

from stepcovnet import runtime
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import beat_hmm, constants, datasets
from stepcovnet.stage1.evaluation import forward, shared_prefix


def model_supports_hierarchical_cascade(model: object) -> bool:
    """Return True if ``model`` enables W2-A top-down hierarchical cascade."""
    unwrapped = getattr(model, "_orig_mod", model)
    if not isinstance(unwrapped, nn.Module):
        return False
    return bool(
        getattr(unwrapped, "use_hierarchical_cascade", False)
        and getattr(unwrapped, "cascade_head", None) is not None
        and callable(getattr(unwrapped, "encode_audio_prefix", None))
        and callable(getattr(unwrapped, "forward_from_audio_prefix", None))
    )


def order_cascade_preset_indices(
    group_charts: collections.abc.Sequence[ddcl_datasets.DdclChart],
) -> tuple[list[int], list[int]]:
    """Split preset indices into top-down cascade chain and independent probes.

    Main difficulty presets are ordered top-down by descending target density
    (``Challenge -> Hard -> Medium -> Easy -> Beginner``) with descending meter
    and original index as stable tie-breakers. Any auxiliary ``__riff`` probe
    presets run independently on the same cached audio prefix.
    """
    main_meta: list[tuple[float, int, int]] = []
    probe_indices: list[int] = []
    for idx, chart in enumerate(group_charts):
        if str(chart.difficulty).endswith("__riff"):
            probe_indices.append(idx)
            continue
        usable = max(1, int(chart.n_beats))
        target_dens = float(np.sum(chart.slots[:usable])) / float(usable)
        main_meta.append((-target_dens, -int(chart.meter), idx))
    main_meta.sort()
    return [idx for _, _, idx in main_meta], probe_indices


def _score_cascade_step(
    unwrapped: nn.Module,
    prefix: dict[str, torch.Tensor | None],
    *,
    bpm_i: torch.Tensor,
    diff_i: torch.Tensor,
    parent_probs: torch.Tensor | None,
    parent_density: torch.Tensor | None,
    audio_nz_1: torch.Tensor,
    active_gate_1: torch.Tensor,
    n_real: int,
    target_device: torch.device,
    amp_dtype: torch.dtype | None,
    has_hold: bool,
    want_trans: bool,
    want_subslot: bool,
    want_card: bool,
    want_jump: bool,
    blend_w: float,
    blend_temp: float,
    vocab_patterns: torch.Tensor | None,
) -> tuple[
    np.ndarray,
    dict[str, np.ndarray],
    torch.Tensor,
    torch.Tensor,
]:
    """Run one conditioned suffix step over a cached ``B=1`` Tier-1 audio prefix."""
    with runtime.autocast_context(target_device, amp_dtype):
        logits, aux = typing.cast(typing.Any, unwrapped).forward_from_audio_prefix(
            prefix,
            bpm=bpm_i,
            difficulty=diff_i,
            parent_probs=parent_probs,
            parent_density=parent_density,
        )
    extra_buf: dict[str, np.ndarray] = {}
    probs_np, hs_np, he_np, trans_np, subslot_np, card_np, _ = (
        shared_prefix.decode_logits_and_aux_to_numpy(
            logits,
            aux,
            audio_nz_mask=audio_nz_1,
            has_hold=has_hold,
            want_trans_probs=want_trans,
            want_subslot_offsets=want_subslot,
            want_card_logits=want_card,
            want_hold_dur_logits=False,
            want_jump_probs=want_jump,
            extra_aux_out=extra_buf,
            blend_w=blend_w,
            blend_temp=blend_temp,
            vocab_patterns=vocab_patterns,
        )
    )
    aux_slices: dict[str, np.ndarray] = {}
    for key, arr in (
        ("hs", hs_np),
        ("he", he_np),
        ("beat_transition_probs", trans_np),
        ("subslot_offset", subslot_np),
        ("beat_card_logits", card_np),
        ("jump_probs", extra_buf.get("jump_probs")),
    ):
        if arr is not None:
            aux_slices[key] = arr[0, :n_real]
    next_parent_probs = (torch.sigmoid(logits.float()) * active_gate_1).detach()
    return probs_np[0, :n_real], aux_slices, next_parent_probs, diff_i


def _finalize_optional_list(
    items: list[np.ndarray | None] | None,
) -> list[np.ndarray] | None:
    """Return a concrete list when all slots are populated, else ``None``."""
    if items is None or any(arr is None for arr in items):
        return None
    return [typing.cast(np.ndarray, arr) for arr in items]


def predict_cascade_charts_slots_and_holds(
    model: nn.Module,
    charts: collections.abc.Sequence[ddcl_datasets.DdclChart],
    *,
    n_presets: int,
    max_beats: int = constants.MAX_BEATS,
    device: torch.device | None = None,
    amp_dtype: torch.dtype | None = None,
    include_hold_probs: bool = False,
    beat_vocab_blend_weight: float = 0.0,
    beat_vocab_temp: float = 1.0,
    beat_hmm_alpha: float = 0.0,
    beat_hmm_gamma: float = 0.15,
    beat_hmm_params: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    beat_card_weight: float = 0.0,
    out_aux: dict[str, list[np.ndarray]] | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray] | None, list[np.ndarray] | None]:
    """Run top-down ``Chal -> Hard -> Med -> Easy -> Beg`` inference over 1 shared prefix.

    Each contiguous ``n_presets`` block in ``charts`` (one ``(phase, delta)`` TTA
    view of a song) encodes its Tier-1 audio prefix **once** at ``B=1`` and steps
    top-down from the densest preset (``parent_probs=None``) through every easier
    preset conditioning on the previous preset's predicted probabilities and
    density, fitting comfortably inside ``<=8 GiB`` VRAM with zero extra encoder
    passes.

    Args:
        model: Cascade-enabled Stage-1 placement model.
        charts: Flat sequence of TTA-expanded pack charts with length divisible
            by ``n_presets``.
        n_presets: Number of presets per ``(phase, delta)`` audio view.
        max_beats: Pad cap used at train time.
        device: Optional inference device override.
        amp_dtype: Optional autocast dtype.
        include_hold_probs: Collect ``hold_start`` / ``hold_end`` probabilities.
        beat_vocab_blend_weight: Optional beat-vocab log-odds decode blend.
        beat_vocab_temp: Beat-vocab softmax temperature.
        beat_hmm_alpha: Optional Soft Forward-Backward HMM marginal blend.
        beat_hmm_gamma: HMM transition prior weight.
        beat_hmm_params: Optional ``(vocab_patterns, log_uni, log_trans)`` tuple.
        beat_card_weight: Optional cardinality log-emission weight inside HMM.
        out_aux: Optional mutable dict populated with per-chart auxiliary arrays.

    Returns:
        Tuple ``(onset_preds, hold_start_preds, hold_end_preds)`` aligned with
        ``charts``.

    Raises:
        ValueError: If ``n_presets < 1``, ``len(charts)`` is not divisible by
            ``n_presets``, or ``model`` does not support hierarchical cascade.
    """
    if int(n_presets) < 1:
        raise ValueError(f"n_presets must be >= 1, got {n_presets}")
    n_charts = len(charts)
    if n_charts == 0:
        return [], None, None
    if n_charts % int(n_presets) != 0:
        raise ValueError(
            f"len(charts) ({n_charts}) must be divisible by n_presets ({n_presets})"
        )
    if not model_supports_hierarchical_cascade(model):
        raise ValueError(
            "predict_cascade_charts_slots_and_holds requires a model with "
            "use_hierarchical_cascade=True and shared prefix hooks"
        )

    unwrapped = getattr(model, "_orig_mod", model)
    diff_src = forward.difficulty_source(unwrapped)
    has_hold = bool(
        include_hold_probs and bool(getattr(unwrapped, "hold_event_head", False))
    )
    want_trans = bool(
        out_aux is not None and bool(getattr(unwrapped, "beat_transition_head", False))
    )
    want_subslot = bool(
        out_aux is not None and forward.supports_subslot_offset(unwrapped)
    )
    want_card = bool(
        (
            out_aux is not None
            or (float(beat_hmm_alpha) > 0.0 and beat_card_weight > 0.0)
        )
        and forward.supports_beat_card(unwrapped)
    )
    want_jump = bool(
        out_aux is not None and bool(getattr(unwrapped, "jump_event_head", False))
    )
    vocab_patterns = (
        getattr(unwrapped, "beat_vocab_patterns", None)
        if float(beat_vocab_blend_weight) > 0.0
        else None
    )
    if device is not None:
        target_device = runtime.resolve_device(device)
    else:
        first_param = next(unwrapped.parameters(), None)
        target_device = (
            first_param.device if first_param is not None else torch.device("cpu")
        )

    onset_out: list[np.ndarray | None] = [None] * n_charts
    aux_buckets: dict[str, list[np.ndarray | None]] = {}
    for bucket_key, enabled in (
        ("hs", has_hold),
        ("he", has_hold),
        ("beat_transition_probs", want_trans),
        ("subslot_offset", want_subslot),
        ("beat_card_logits", want_card),
        ("jump_probs", want_jump),
    ):
        if enabled:
            aux_buckets[bucket_key] = [None] * n_charts

    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for group_start in range(0, n_charts, int(n_presets)):
                group_charts = charts[group_start : group_start + int(n_presets)]
                c0 = group_charts[0]
                padded_len = datasets.pad_length(c0.n_beats, max_beats)
                inputs_1, _, mask_1 = datasets.pack_charts_tensors(
                    [c0],
                    max_beats=max_beats,
                    padded_beats=padded_len,
                    difficulty_source=diff_src,
                )
                tensor_inputs_1 = forward.prepare_eval_tensor_inputs(
                    inputs_1, target_device, amp_dtype
                )
                del inputs_1
                n_real = int(mask_1[0].sum().item())
                with runtime.autocast_context(target_device, amp_dtype):
                    prefix = typing.cast(typing.Any, unwrapped).encode_audio_prefix(
                        tensor_inputs_1
                    )
                del tensor_inputs_1
                audio_nz_1 = typing.cast(torch.Tensor, prefix["audio_nonzero"])
                beat_mask_1 = typing.cast(torch.Tensor, prefix["beat_mask"])
                active_gate_1 = (
                    (beat_mask_1.to(dtype=torch.bool) & audio_nz_1.to(dtype=torch.bool))
                    .to(dtype=torch.float32)
                    .unsqueeze(-1)
                )
                bpm_all, diff_all, _ = shared_prefix.pack_scalar_cond_tensors(
                    group_charts,
                    padded_len=padded_len,
                    diff_src=diff_src,
                    device=target_device,
                )
                main_order, probe_order = order_cascade_preset_indices(group_charts)

                cur_parent_probs: torch.Tensor | None = None
                cur_parent_density: torch.Tensor | None = None
                for local_idx in main_order:
                    onset_slice, aux_slices, cur_parent_probs, cur_parent_density = (
                        _score_cascade_step(
                            unwrapped,
                            prefix,
                            bpm_i=bpm_all[local_idx : local_idx + 1],
                            diff_i=diff_all[local_idx : local_idx + 1],
                            parent_probs=cur_parent_probs,
                            parent_density=cur_parent_density,
                            audio_nz_1=audio_nz_1,
                            active_gate_1=active_gate_1,
                            n_real=n_real,
                            target_device=target_device,
                            amp_dtype=amp_dtype,
                            has_hold=has_hold,
                            want_trans=want_trans,
                            want_subslot=want_subslot,
                            want_card=want_card,
                            want_jump=want_jump,
                            blend_w=float(beat_vocab_blend_weight),
                            blend_temp=float(beat_vocab_temp),
                            vocab_patterns=vocab_patterns,
                        )
                    )
                    global_idx = group_start + local_idx
                    onset_out[global_idx] = onset_slice
                    for bucket_key, arr in aux_slices.items():
                        aux_buckets[bucket_key][global_idx] = arr

                for probe_idx in probe_order:
                    onset_slice, aux_slices, _, _ = _score_cascade_step(
                        unwrapped,
                        prefix,
                        bpm_i=bpm_all[probe_idx : probe_idx + 1],
                        diff_i=diff_all[probe_idx : probe_idx + 1],
                        parent_probs=None,
                        parent_density=None,
                        audio_nz_1=audio_nz_1,
                        active_gate_1=active_gate_1,
                        n_real=n_real,
                        target_device=target_device,
                        amp_dtype=amp_dtype,
                        has_hold=has_hold,
                        want_trans=want_trans,
                        want_subslot=want_subslot,
                        want_card=want_card,
                        want_jump=want_jump,
                        blend_w=float(beat_vocab_blend_weight),
                        blend_temp=float(beat_vocab_temp),
                        vocab_patterns=vocab_patterns,
                    )
                    global_idx = group_start + probe_idx
                    onset_out[global_idx] = onset_slice
                    for bucket_key, arr in aux_slices.items():
                        aux_buckets[bucket_key][global_idx] = arr
                del prefix
    finally:
        if was_training:
            model.train()

    final_onset = [typing.cast(np.ndarray, arr) for arr in onset_out]
    final_trans = _finalize_optional_list(aux_buckets.get("beat_transition_probs"))
    final_subslot = _finalize_optional_list(aux_buckets.get("subslot_offset"))
    final_card = _finalize_optional_list(aux_buckets.get("beat_card_logits"))
    final_jump = _finalize_optional_list(aux_buckets.get("jump_probs"))
    if out_aux is not None:
        for aux_key, aux_list in (
            ("beat_transition_probs", final_trans),
            ("subslot_offset", final_subslot),
            ("beat_card_logits", final_card),
            ("jump_probs", final_jump),
        ):
            if aux_list is not None:
                out_aux[aux_key] = aux_list
    if float(beat_hmm_alpha) > 0.0 and beat_hmm_params is not None:
        final_onset = beat_hmm.blend_chart_prob_predictions(
            charts,
            final_onset,
            *beat_hmm_params,
            gamma=float(beat_hmm_gamma),
            alpha=float(beat_hmm_alpha),
            same_pattern_probs=final_trans,
            beat_card_logits=final_card,
            beat_card_weight=float(beat_card_weight),
        )
    return (
        final_onset,
        _finalize_optional_list(aux_buckets.get("hs")),
        _finalize_optional_list(aux_buckets.get("he")),
    )


__all__ = [
    "model_supports_hierarchical_cascade",
    "order_cascade_preset_indices",
    "predict_cascade_charts_slots_and_holds",
]
