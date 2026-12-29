"""Stage-1 ensemble member input preparation, batching, and weight pooling."""

from __future__ import annotations

import collections.abc
from typing import Any

import numpy as np
import torch

from stepcovnet.stage1 import constants as itgpt_constants
from stepcovnet.stage1 import evaluation as itgpt_eval
from stepcovnet.stage1.inference import audio_cache, cascade, decoding, loaders
from stepcovnet.stage1.models.families import axial2d

__all__ = [
    "hold_end_pool_member_flags",
    "make_shared_inputs_cache",
    "predict_member_presets",
    "prepare_member_inputs",
    "resolve_ensemble_hmm_params",
    "resolve_ensemble_intro_weights",
    "resolve_ensemble_jump_weights",
    "resolve_ensemble_member_weights",
    "resolve_member_struct_bar",
    "subslot_offset_pool_member_flags",
    "vocab_blend_member_flags",
]


_CONSTRAINED_PACK_VRAM_BYTES = 10 * 1024**3
_CONSTRAINED_PACK_BEAT_BUDGET = 1024
# Axial2D runs 24x sub-beat local-window attention (T * 24 tokens), reserving
# ~5.5 GiB on a single ~700-beat Tri-SSL song; cap tighter on <=10 GiB GPUs to
# prevent WDDM VRAM paging stalls on multi-difficulty packs.
_CONSTRAINED_AXIAL2D_PACK_BEAT_BUDGET = 384


class _SingleEntryInputsCache(dict[tuple[Any, ...], Any]):
    """Bounded 1-entry GPU tensor cache that evicts prior signatures on miss."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__()
        if args or kwargs:
            self.update(*args, **kwargs)

    def __setitem__(self, key: tuple[Any, ...], value: Any) -> None:
        if key not in self and self:
            self.clear()
        super().__setitem__(key, value)

    def setdefault(self, key: tuple[Any, ...], default: Any = None) -> Any:
        if key in self:
            return self[key]
        self[key] = default
        return default

    def update(self, *args: Any, **kwargs: Any) -> None:
        other: dict[Any, Any] = dict(*args, **kwargs)
        for key, value in other.items():
            self[key] = value

    def __ior__(self, other: Any) -> _SingleEntryInputsCache:
        self.update(other)
        return self

    def copy(self) -> _SingleEntryInputsCache:
        return _SingleEntryInputsCache(self)


def make_shared_inputs_cache(
    device: torch.device,
    *,
    total_vram_bytes: int | None = None,
) -> dict[tuple[Any, ...], Any]:
    """Return a shared Stage-1 prefix input cache bounded on ``<=10 GiB`` CUDA GPUs."""
    if device.type != "cuda":
        return {}
    vram_bytes = total_vram_bytes
    if vram_bytes is None:
        try:
            vram_bytes = int(torch.cuda.get_device_properties(device).total_memory)
        except Exception:
            return _SingleEntryInputsCache()
    if vram_bytes <= _CONSTRAINED_PACK_VRAM_BYTES:
        return _SingleEntryInputsCache()
    return {}


def _resolve_pack_inference_batch_size(
    n_charts: int,
    target_len: int,
    device: torch.device,
    *,
    member_model: Any | None = None,
    total_vram_bytes: int | None = None,
) -> int:
    """Cap Stage-1 pack batch size on <=10 GiB CUDA GPUs to avoid WDDM VRAM paging."""
    n = max(1, int(n_charts))
    if n <= 1 or device.type != "cuda":
        return n
    vram_bytes = total_vram_bytes
    if vram_bytes is None:
        try:
            vram_bytes = int(torch.cuda.get_device_properties(device).total_memory)
        except Exception:
            return n
    if vram_bytes > _CONSTRAINED_PACK_VRAM_BYTES:
        return n
    unwrapped = getattr(member_model, "_orig_mod", member_model)
    budget = (
        _CONSTRAINED_AXIAL2D_PACK_BEAT_BUDGET
        if isinstance(unwrapped, axial2d.Stage1Axial2DNet)
        else _CONSTRAINED_PACK_BEAT_BUDGET
    )
    beats = max(1, int(target_len))
    if n * beats <= budget:
        return n
    return max(1, min(n, budget // beats))


DEFAULT_S1_INTRO_BRIDGE_MAX_BEATS: int = 16
_INTRO_BRIDGE_TRIGGER_PROB: float = 0.72
_INTRO_BRIDGE_ACTIVE_PROB: float = 0.50


def _resolve_intro_splice_lengths(
    base_probs: list[np.ndarray],
    pre_probs: list[np.ndarray],
    *,
    base_splice: int,
    max_bridge_beats: int = DEFAULT_S1_INTRO_BRIDGE_MAX_BEATS,
) -> list[int]:
    """Compute per-preset intro splice lengths, bridging mid-intro ``K=0`` holes.

    When ``pre_probs`` already fired high-confidence notes (``>= 0.72``) inside
    ``[:base_splice]`` (clearing both ``champion`` ``0.65`` and ``fast`` ``0.70``
    intro thresholds) while the unpadded ``base_probs`` pass is still completely
    dark (``max < 0.50``) immediately past ``base_splice``, extends the
    bar-aligned splice boundary up to ``base_splice + max_bridge_beats`` until
    ``base_probs`` wakes up. Charts whose ``K=0`` pass is already awake at
    ``base_splice``—or whose intro has no high-confidence notes—stay at exact
    ``base_splice`` (100% bit-exact body with ``K=0``).
    """
    out: list[int] = []
    extra_cap = max(0, int(max_bridge_beats))
    for base_arr, pre_arr in zip(base_probs, pre_probs, strict=True):
        n = min(int(base_arr.shape[0]), int(pre_arr.shape[0]))
        k = min(max(0, int(base_splice)), n)
        if (
            k > 0
            and k < n
            and extra_cap > 0
            and float(np.max(pre_arr[:k])) >= _INTRO_BRIDGE_TRIGGER_PROB
        ):
            cap = min(n, k + extra_cap)
            while k < cap:
                bar_end = min(cap, k + 4)
                pre_bar = pre_arr[k:bar_end]
                base_bar = base_arr[k:bar_end]
                if (
                    float(np.max(pre_bar)) >= _INTRO_BRIDGE_ACTIVE_PROB
                    and float(np.max(base_bar)) < _INTRO_BRIDGE_ACTIVE_PROB
                ):
                    k = bar_end
                else:
                    break
        out.append(k)
    return out


def _splice_intro_list(
    base_list: list[np.ndarray],
    pre_list: list[np.ndarray],
    splice_lens: collections.abc.Sequence[int],
) -> list[np.ndarray]:
    """Copy ``[:k]`` from ``pre_list`` onto copies of ``base_list``."""
    lens = [int(x) for x in splice_lens]
    if not any(k > 0 for k in lens):
        return base_list
    out: list[np.ndarray] = []
    for base_arr, pre_arr, req_k in zip(base_list, pre_list, lens, strict=True):
        merged = np.array(base_arr, copy=True)
        k = min(max(0, req_k), int(merged.shape[0]), int(pre_arr.shape[0]))
        merged[:k] = pre_arr[:k]
        out.append(merged)
    return out


def _splice_intro_prefix(
    base_list: list[np.ndarray] | None,
    pre_list: list[np.ndarray] | None,
    splice_lens: collections.abc.Sequence[int],
) -> list[np.ndarray] | None:
    """Copy ``[:k]`` from ``pre_list`` onto copies of ``base_list`` when both exist."""
    if base_list is None or pre_list is None:
        return base_list
    return _splice_intro_list(base_list, pre_list, splice_lens)


def predict_member_presets(
    member_model: Any,
    *,
    song_key: str,
    preset_specs: collections.abc.Sequence[tuple[str, int, np.ndarray, np.ndarray]],
    member_mert: np.ndarray,
    member_transient: np.ndarray | None,
    member_beat_act: np.ndarray | None = None,
    member_struct_bar: np.ndarray | None = None,
    max_beats: int | None,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    out_hold_probs: Any,
    scale: float,
    s1_shift_tta: bool,
    s1_bar_phase_tta: bool,
    s1_intro_preroll_beats: int = decoding.DEFAULT_S1_INTRO_PREROLL_BEATS,
    s1_intro_splice_beats: int = decoding.DEFAULT_S1_INTRO_THRESHOLD_BEATS,
    blend_w: float,
    hmm_alpha: float,
    beat_hmm_params: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    use_pack_batch_for_module: bool,
    card_w: float = 0.0,
    want_subslot_flag: bool = True,
    force_subslot_offset: bool = False,
    want_card_flag: bool = False,
    want_trans_flag: bool = False,
    want_jump_flag: bool = False,
    run_member_hmm: bool = True,
    run_member_vocab_blend: bool = True,
    out_hmm_aux: dict[str, list[np.ndarray]] | None = None,
    precomputed_base: (
        tuple[
            list[np.ndarray],
            list[np.ndarray] | None,
            list[np.ndarray] | None,
            list[np.ndarray] | None,
        ]
        | None
    ) = None,
    shared_inputs_cache: (
        dict[
            tuple[Any, ...],
            tuple[dict[str, torch.Tensor], torch.Tensor, tuple[Any, ...]],
        ]
        | None
    ) = None,
) -> tuple[
    list[np.ndarray],
    list[np.ndarray] | None,
    list[np.ndarray] | None,
    list[np.ndarray] | None,
]:
    """Run Stage-1 onset/hold/subslot prediction for one model across presets & TTA."""
    n_beats = int(member_mert.shape[0])
    n_presets = len(preset_specs)
    preroll = decoding.validate_s1_intro_preroll_beats(s1_intro_preroll_beats)
    eff_preroll = preroll if n_beats > 0 else 0
    effective_max_beats = int(
        max_beats
        if max_beats is not None
        else getattr(member_model, "max_beats", itgpt_constants.MAX_BEATS)
    )
    target_len = min(n_beats, effective_max_beats)
    want_hold = (
        out_hold_probs is not None
        and isinstance(member_model, torch.nn.Module)
        and loaders.onset_model_supports_hold_probs(member_model)
    )
    want_subslot = (
        want_subslot_flag
        and (scale > 0.0 or force_subslot_offset)
        and isinstance(member_model, torch.nn.Module)
        and loaders.onset_model_supports_subslot_offset(member_model)
    )
    want_card = (
        want_card_flag
        and card_w > 0.0
        and isinstance(member_model, torch.nn.Module)
        and loaders.onset_model_supports_beat_card(member_model)
    )
    unwrapped_member = getattr(member_model, "_orig_mod", member_model)
    want_trans = (
        want_trans_flag
        and isinstance(member_model, torch.nn.Module)
        and bool(getattr(unwrapped_member, "beat_transition_head", False))
    )
    want_jump = (
        want_jump_flag
        and isinstance(member_model, torch.nn.Module)
        and loaders.onset_model_supports_jump_probs(member_model)
    )
    base_phases: tuple[int, ...] = (0, 1, 2, 3) if s1_bar_phase_tta else (0,)
    deltas: tuple[int, ...] = (-1, 0, 1) if s1_shift_tta else (0,)
    slot_shift, tr_shift = (
        decoding.shift_tta_steps(member_mert, member_transient)
        if s1_shift_tta
        else (0, 1)
    )
    act_shift = (
        decoding.intra_beat_shift_scale(member_beat_act, int(member_mert.shape[1]))
        if s1_shift_tta
        else 1
    )

    def _run_for_phases(
        phases: tuple[int, ...],
        *,
        preserve_dummy_density: bool,
        phase_max_beats: int,
        phase_batch_len: int,
        force_batched: bool,
        hmm_aux_target: dict[str, list[np.ndarray]] | None,
    ) -> tuple[
        list[np.ndarray],
        list[np.ndarray] | None,
        list[np.ndarray] | None,
        list[np.ndarray] | None,
    ]:
        aux_out: dict[str, list[np.ndarray]] | None = (
            {} if (want_subslot or want_card or want_trans or want_jump) else None
        )
        charts = decoding.build_tta_charts(
            song_key=song_key,
            preset_specs=preset_specs,
            member_mert=member_mert,
            member_transient=member_transient,
            member_beat_act=member_beat_act,
            member_struct_bar=member_struct_bar,
            phases=phases,
            deltas=deltas,
            tr_shift=tr_shift,
            act_shift=act_shift,
            preserve_dummy_density=preserve_dummy_density,
        )
        use_cascade_pack = bool(
            n_presets > 1 and cascade.model_supports_hierarchical_cascade(member_model)
        )
        need_batched = bool(
            use_cascade_pack
            or s1_shift_tta
            or s1_bar_phase_tta
            or force_batched
            or want_hold
            or want_subslot
            or want_card
            or want_trans
            or want_jump
            or blend_w > 0.0
            or hmm_alpha > 0.0
            or (use_pack_batch_for_module and isinstance(member_model, torch.nn.Module))
        )
        if not need_batched:
            slot_kw: dict[str, Any] = {
                "max_beats": phase_max_beats,
                "device": device,
            }
            if amp_dtype is not None:
                slot_kw["amp_dtype"] = amp_dtype
            return (
                [
                    itgpt_eval.predict_chart_slots(
                        member_model,
                        sc,
                        **slot_kw,
                    )
                    for sc in charts
                ],
                None,
                None,
                None,
            )

        predict_kw: dict[str, Any] = {
            "max_beats": phase_max_beats,
            "device": device,
            "batch_size": _resolve_pack_inference_batch_size(
                len(charts),
                phase_batch_len,
                device,
                member_model=unwrapped_member,
            ),
            "include_hold_probs": want_hold,
            "out_aux": aux_out,
        }
        if shared_inputs_cache is not None:
            predict_kw["shared_inputs_cache"] = shared_inputs_cache
        if amp_dtype is not None:
            predict_kw["amp_dtype"] = amp_dtype
        if blend_w > 0.0 and run_member_vocab_blend:
            predict_kw["beat_vocab_blend_weight"] = blend_w
        if hmm_alpha > 0.0 and run_member_hmm:
            predict_kw["beat_hmm_alpha"] = hmm_alpha
            resolved_hmm_params = (
                beat_hmm_params
                if beat_hmm_params is not None
                else getattr(unwrapped_member, "beat_hmm_params", None)
            )
            if resolved_hmm_params is not None:
                predict_kw["beat_hmm_params"] = resolved_hmm_params
            if card_w > 0.0:
                predict_kw["beat_card_weight"] = card_w

        if use_cascade_pack:
            cascade_kw: dict[str, Any] = {
                key: val
                for key, val in predict_kw.items()
                if key not in ("batch_size", "shared_inputs_cache")
            }
            cascade_kw["n_presets"] = n_presets
            probs_batch, hs_batch, he_batch = (
                cascade.predict_cascade_charts_slots_and_holds(
                    member_model,
                    charts,
                    **cascade_kw,
                )
            )
        else:
            probs_batch, hs_batch, he_batch = itgpt_eval.predict_charts_slots_and_holds(
                member_model,
                charts,
                **predict_kw,
            )
        if hmm_aux_target is not None and aux_out is not None:
            if want_card and "beat_card_logits" in aux_out:
                reduced_card = decoding.reduce_tta_outputs(
                    aux_out["beat_card_logits"],
                    n_presets=n_presets,
                    phases=phases,
                    deltas=deltas,
                    slot_shift=slot_shift,
                    target_len=target_len,
                    shift_slots=False,
                )
                if reduced_card is not None:
                    hmm_aux_target["beat_card_logits"] = reduced_card
            if want_trans and "beat_transition_probs" in aux_out:
                reduced_trans = decoding.reduce_tta_outputs(
                    aux_out["beat_transition_probs"],
                    n_presets=n_presets,
                    phases=phases,
                    deltas=deltas,
                    slot_shift=slot_shift,
                    target_len=target_len,
                    shift_slots=False,
                )
                if reduced_trans is not None:
                    hmm_aux_target["beat_transition_probs"] = reduced_trans
            if want_jump and "jump_probs" in aux_out:
                reduced_jump = decoding.reduce_tta_outputs(
                    aux_out["jump_probs"],
                    n_presets=n_presets,
                    phases=phases,
                    deltas=deltas,
                    slot_shift=slot_shift,
                    target_len=target_len,
                )
                if reduced_jump is not None:
                    hmm_aux_target["jump_probs"] = reduced_jump
        off_batch = (
            aux_out.get("subslot_offset")
            if (aux_out is not None and want_subslot)
            else None
        )
        return (
            decoding.reduce_tta_outputs(
                probs_batch,
                n_presets=n_presets,
                phases=phases,
                deltas=deltas,
                slot_shift=slot_shift,
                target_len=target_len,
            )
            or [],
            decoding.reduce_tta_outputs(
                hs_batch,
                n_presets=n_presets,
                phases=phases,
                deltas=deltas,
                slot_shift=slot_shift,
                target_len=target_len,
            ),
            decoding.reduce_tta_outputs(
                he_batch,
                n_presets=n_presets,
                phases=phases,
                deltas=deltas,
                slot_shift=slot_shift,
                target_len=target_len,
            ),
            decoding.reduce_tta_outputs(
                off_batch,
                n_presets=n_presets,
                phases=phases,
                deltas=deltas,
                slot_shift=slot_shift,
                target_len=target_len,
            ),
        )

    if precomputed_base is not None:
        base_probs, base_hs, base_he, base_off = precomputed_base
    else:
        base_probs, base_hs, base_he, base_off = _run_for_phases(
            base_phases,
            preserve_dummy_density=False,
            phase_max_beats=effective_max_beats,
            phase_batch_len=target_len,
            force_batched=False,
            hmm_aux_target=out_hmm_aux,
        )
    splice_len = min(target_len, max(0, int(s1_intro_splice_beats)))
    if eff_preroll <= 0 or splice_len <= 0:
        return base_probs, base_hs, base_he, base_off

    preroll_phases: tuple[int, ...] = tuple(k + eff_preroll for k in base_phases)
    max_phase = max(preroll_phases)
    pre_aux: dict[str, list[np.ndarray]] | None = (
        {} if out_hmm_aux is not None else None
    )
    pre_probs, pre_hs, pre_he, pre_off = _run_for_phases(
        preroll_phases,
        preserve_dummy_density=True,
        phase_max_beats=effective_max_beats + max_phase,
        phase_batch_len=target_len + max_phase,
        force_batched=True,
        hmm_aux_target=pre_aux,
    )
    splice_lens = _resolve_intro_splice_lengths(
        base_probs, pre_probs, base_splice=splice_len
    )
    if out_hmm_aux is not None and pre_aux is not None:
        for aux_key, pre_vals in pre_aux.items():
            base_vals = out_hmm_aux.get(aux_key)
            if base_vals is None:
                continue
            out_hmm_aux[aux_key] = _splice_intro_list(base_vals, pre_vals, splice_lens)
    return (
        _splice_intro_list(base_probs, pre_probs, splice_lens),
        _splice_intro_prefix(base_hs, pre_hs, splice_lens),
        _splice_intro_prefix(base_he, pre_he, splice_lens),
        _splice_intro_prefix(base_off, pre_off, splice_lens),
    )


def _resolve_member_beat_mert(
    member: Any,
    *,
    default_mert_cache_suffix: str,
    aligned_by_suffix_nf: collections.abc.Mapping[tuple[str, int], np.ndarray],
    aligned_by_nf: collections.abc.Mapping[int, np.ndarray],
    fallback_beat_mert: np.ndarray,
    member_nf: int,
) -> np.ndarray:
    """Look up precomputed beat-aligned features by composite SSL key and frame count."""
    cache_key = audio_cache.resolve_member_ssl_cache_key(
        member, default_mert_cache_suffix
    )
    return aligned_by_suffix_nf.get(
        (cache_key, member_nf),
        aligned_by_nf.get(member_nf, fallback_beat_mert),
    )


def resolve_ensemble_member_weights(
    itgpt_model: loaders.OnsetEnsembleModelWrapper,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Validate and return ``(weights, hold_weights)`` for an onset ensemble."""
    n_models = len(itgpt_model.models)
    if n_models == 0 or n_models != len(itgpt_model.weights):
        raise ValueError(
            "OnsetEnsembleModelWrapper must have matching non-empty models and weights"
        )
    hold_weights = itgpt_model.hold_weights
    if hold_weights is None:
        return itgpt_model.weights, itgpt_model.weights
    if len(hold_weights) != n_models:
        raise ValueError(
            "OnsetEnsembleModelWrapper must have matching models and hold_weights"
        )
    return itgpt_model.weights, tuple(float(w) for w in hold_weights)


def resolve_ensemble_intro_weights(
    itgpt_model: loaders.OnsetEnsembleModelWrapper,
) -> tuple[float, ...] | None:
    """Validate and return optional intro-region pooling weights (``b < intro_beats``)."""
    intro_weights = itgpt_model.intro_weights
    if intro_weights is None or int(itgpt_model.intro_beats) <= 0:
        return None
    n_models = len(itgpt_model.models)
    if len(intro_weights) != n_models:
        raise ValueError(
            "OnsetEnsembleModelWrapper must have matching models and intro_weights"
        )
    return loaders.normalize_onset_weights(
        n_models, intro_weights, label="onset_intro_weights"
    )


def resolve_ensemble_jump_weights(
    itgpt_model: loaders.OnsetEnsembleModelWrapper,
) -> tuple[float, ...]:
    """Validate and return per-member jump-head pooling weights for an ensemble."""
    n_models = len(itgpt_model.models)
    jump_weights = itgpt_model.jump_weights
    if jump_weights is None:
        return tuple(
            float(w) if loaders.onset_model_supports_jump_probs(m) else 0.0
            for m, w in zip(itgpt_model.models, itgpt_model.weights, strict=True)
        )
    if len(jump_weights) != n_models:
        raise ValueError(
            "OnsetEnsembleModelWrapper must have matching models and jump_weights"
        )
    return tuple(
        float(jw) if loaders.onset_model_supports_jump_probs(m) else 0.0
        for m, jw in zip(itgpt_model.models, jump_weights, strict=True)
    )


def hold_end_pool_member_flags(
    models: collections.abc.Sequence[Any],
    hold_weights: collections.abc.Sequence[float],
) -> tuple[bool, ...]:
    """Return per-member flags selecting which members pool ``hold_end_probs``.

    Eligible members have ``hold_weight > 0`` and
    ``hold_event_end_active_loss_weight > 0``. When any eligible member also has
    ``hold_event_end_active_neg_weight > 1.0`` (balanced negatives), only those
    members pool; otherwise all eligible members pool (backward compatible).
    """
    eligible = tuple(
        float(hw) > 0.0 and loaders.resolve_member_hold_end_active_loss_weight(m) > 0.0
        for m, hw in zip(models, hold_weights, strict=True)
    )
    balanced = tuple(
        ok and loaders.resolve_member_hold_end_active_neg_weight(m) > 1.0
        for m, ok in zip(models, eligible, strict=True)
    )
    return balanced if any(balanced) else eligible


def subslot_offset_pool_member_flags(
    models: collections.abc.Sequence[Any],
    weights: collections.abc.Sequence[float],
) -> tuple[bool, ...]:
    """Return per-member flags selecting which members pool ``subslot_offset``.

    Eligible members have ``weight > 0`` and expose ``offset_head``. When any
    eligible member was trained with ``subslot_offset_loss_weight > 0.0``, only
    those trained members pool; otherwise all eligible members pool for
    backward compatibility with legacy synthetic tests lacking metadata.
    """
    eligible = tuple(
        float(w) > 0.0 and loaders.onset_model_supports_subslot_offset(m)
        for m, w in zip(models, weights, strict=True)
    )
    trained = tuple(
        ok and loaders.resolve_member_subslot_offset_loss_weight(m) > 0.0
        for m, ok in zip(models, eligible, strict=True)
    )
    return trained if any(trained) else eligible


def vocab_blend_member_flags(
    models: collections.abc.Sequence[Any],
    weights: collections.abc.Sequence[float],
) -> tuple[bool, ...]:
    """Return per-member flags enabling beat-vocab blending only on vocab-capable members."""
    capable = tuple(
        float(w) > 0.0
        and isinstance(
            getattr(getattr(m, "_orig_mod", m), "beat_vocab_patterns", None),
            torch.Tensor,
        )
        and callable(getattr(getattr(m, "_orig_mod", m), "forward_with_aux", None))
        for m, w in zip(models, weights, strict=True)
    )
    if any(capable):
        return capable
    return tuple(True for _ in models)


def resolve_ensemble_hmm_params(
    models: collections.abc.Sequence[Any],
    explicit_params: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Return ``explicit_params`` or the first member ``beat_hmm_params``."""
    if explicit_params is not None:
        return explicit_params
    for member in models:
        unwrapped = getattr(member, "_orig_mod", member)
        params = getattr(unwrapped, "beat_hmm_params", None)
        if params is not None:
            return params
    return None


def resolve_member_struct_bar(
    member: Any,
    beat_struct_bar: np.ndarray | None,
) -> np.ndarray | None:
    """Return ``beat_struct_bar`` iff ``member`` enables ``use_struct_bar``."""
    return beat_struct_bar if audio_cache.single_needs_struct_bar(member) else None


def resolve_member_transient(
    member: Any,
    *,
    beat_transient: np.ndarray | None,
    beat_transient_56: np.ndarray | None = None,
    beat_transient_48: np.ndarray | None = None,
    beat_transient_84: np.ndarray | None = None,
    beat_transient_88: np.ndarray | None = None,
    beat_transient_92: np.ndarray | None = None,
) -> np.ndarray | None:
    """Select the matching 22.05 kHz (32/56) or 44.1 kHz (48/84/88/92) transient tensor."""
    if audio_cache.single_needs_superflux48_transient(member):
        return beat_transient_92
    if audio_cache.single_needs_accomp_hpss48_transient(member):
        return beat_transient_88
    if audio_cache.single_needs_stems48_44k_transient(member):
        return beat_transient_84
    if audio_cache.single_needs_spectral48_44k_transient(member):
        return beat_transient_48
    if audio_cache.single_needs_stems48_transient(member):
        return beat_transient_56
    if audio_cache.single_needs_spectral48_transient(member):
        return beat_transient
    return None


def prepare_member_inputs(
    member: Any,
    *,
    default_mert_cache_suffix: str,
    aligned_by_suffix_nf: collections.abc.Mapping[tuple[str, int], np.ndarray],
    aligned_by_nf: collections.abc.Mapping[int, np.ndarray],
    fallback_beat_mert: np.ndarray,
    beat_transient: np.ndarray | None,
    beat_transient_56: np.ndarray | None = None,
    beat_transient_48: np.ndarray | None = None,
    beat_transient_84: np.ndarray | None = None,
    beat_transient_88: np.ndarray | None = None,
    beat_transient_92: np.ndarray | None = None,
    aligned_act_by_nf: collections.abc.Mapping[int, np.ndarray],
    fallback_beat_act: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Resolve per-member SSL, transient, and Beat This! activation inputs."""
    member_nf = int(
        getattr(member, "n_frames_per_beat", int(fallback_beat_mert.shape[1]))
    )
    member_mert = _resolve_member_beat_mert(
        member,
        default_mert_cache_suffix=default_mert_cache_suffix,
        aligned_by_suffix_nf=aligned_by_suffix_nf,
        aligned_by_nf=aligned_by_nf,
        fallback_beat_mert=fallback_beat_mert,
        member_nf=member_nf,
    )
    member_transient = resolve_member_transient(
        member,
        beat_transient=beat_transient,
        beat_transient_56=beat_transient_56,
        beat_transient_48=beat_transient_48,
        beat_transient_84=beat_transient_84,
        beat_transient_88=beat_transient_88,
        beat_transient_92=beat_transient_92,
    )
    member_beat_act = (
        aligned_act_by_nf.get(member_nf, fallback_beat_act)
        if audio_cache.single_needs_beat_this_activations(member)
        else None
    )
    return member_mert, member_transient, member_beat_act


def subset_onset_model_for_aux_only(
    onset_model: Any,
    *,
    want_holds: bool = False,
    want_hold_ends: bool = False,
    want_jumps: bool = False,
) -> Any:
    """Return a zero-copy sub-ensemble containing only members contributing to requested aux priors.

    Used when Stage-1 onset times are already known (e.g. ``oracle_onsets`` or an onset
    cache hit) and Stage-1 is invoked solely to sample ``hold_probs``, ``hold_end_probs``,
    and/or ``jump_probs``. Skipping zero-weight members avoids redundant SSL extraction
    and forward passes while keeping aggregated auxiliary probabilities bit-exact.
    """
    if not isinstance(onset_model, loaders.OnsetEnsembleModelWrapper):
        return onset_model
    if not (want_holds or want_hold_ends or want_jumps):
        return onset_model
    ens_weights, ens_hold_weights = resolve_ensemble_member_weights(onset_model)
    ens_jump_weights = resolve_ensemble_jump_weights(onset_model)
    he_flags = (
        hold_end_pool_member_flags(onset_model.models, ens_hold_weights)
        if want_hold_ends
        else (False,) * len(onset_model.models)
    )
    keep = [
        idx
        for idx in range(len(onset_model.models))
        if (want_holds and float(ens_hold_weights[idx]) > 0.0)
        or (want_hold_ends and he_flags[idx])
        or (want_jumps and float(ens_jump_weights[idx]) > 0.0)
    ]
    if not keep or len(keep) == len(onset_model.models):
        return onset_model
    sub_models = tuple(onset_model.models[i] for i in keep)
    raw_w = [float(ens_weights[i]) for i in keep]
    w_sum = sum(raw_w)
    sub_weights = (
        tuple(w / w_sum for w in raw_w)
        if w_sum > 0.0
        else tuple(1.0 / len(keep) for _ in keep)
    )
    sub_hold_weights = tuple(float(ens_hold_weights[i]) for i in keep)
    sub_jump_weights = (
        tuple(float(ens_jump_weights[i]) for i in keep)
        if (want_jumps or onset_model.jump_weights is not None)
        else None
    )
    sub_paths = (
        tuple(onset_model.checkpoint_paths[i] for i in keep)
        if onset_model.checkpoint_paths is not None
        and len(onset_model.checkpoint_paths) == len(onset_model.models)
        else None
    )
    return loaders.OnsetEnsembleModelWrapper(
        models=sub_models,
        weights=sub_weights,
        hold_weights=sub_hold_weights,
        jump_weights=sub_jump_weights,
        beat_hmm_params=onset_model.beat_hmm_params,
        checkpoint_paths=sub_paths,
    )
