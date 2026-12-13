"""Batched length-bucketed onset and hold-event prediction helpers."""

from __future__ import annotations

import concurrent.futures
import inspect
import typing

import numpy as np
import torch
from torch import nn

from stepcovnet import runtime
from stepcovnet.itgpt import arch_families, beat_hmm, constants, datasets, losses
from stepcovnet.itgpt.evaluation import types
from stepcovnet.slot48 import dataset_cache as ddcl_dataset_cache
from stepcovnet.slot48 import datasets as ddcl_datasets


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
    """Cast inputs to target dtypes and move to ``device`` without GPU fp32 spikes.

    Transfers equal-or-smaller dtypes (e.g. ``float16 -> bfloat16``) directly
    over PCIe and casts on GPU to avoid slow single-threaded CPU casts; narrows
    larger dtypes (e.g. ``float32 -> float16/bfloat16``) on CPU first to halve
    PCIe traffic and peak GPU memory.
    """
    non_blocking = device.type == "cuda"
    target_audio_dtype = amp_dtype if amp_dtype is not None else torch.float32
    tensor_inputs: dict[str, torch.Tensor] = {}
    for key, val in inputs_t.items():
        desired = target_audio_dtype if key in ("audio", "transient") else torch.float32
        if val.dtype == desired:
            tensor_inputs[key] = val.to(device=device, non_blocking=non_blocking)
        elif device.type == "cuda" and val.element_size() <= desired.itemsize:
            tensor_inputs[key] = val.to(device=device, non_blocking=non_blocking).to(
                dtype=desired
            )
        else:
            tensor_inputs[key] = val.to(dtype=desired).to(
                device=device, non_blocking=non_blocking
            )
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


def supports_beat_card(model: object) -> bool:
    """Return True if ``model`` exposes a ``card_head`` cardinality head."""
    unwrapped = getattr(model, "_orig_mod", model)
    if not isinstance(unwrapped, nn.Module):
        return False
    return bool(getattr(unwrapped, "beat_cardinality_head", False)) or (
        getattr(unwrapped, "card_head", None) is not None
    )


def forward_aux_with_self_cond(
    forward_aux_fn: typing.Callable[..., typing.Any],
    tensor_inputs: dict[str, torch.Tensor],
    *,
    passes: int,
    mask_ratio: float,
    cond_blend: float,
    audio_nonzero: torch.Tensor | None = None,
    n_beats: int | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
    """Run baseline (passes=1) or iterative MaskGIT refinement via ``draft_probs``."""
    if passes <= 1:
        return typing.cast(
            tuple[torch.Tensor, dict[str, torch.Tensor] | None],
            forward_aux_fn(tensor_inputs),
        )
    ref_t = tensor_inputs.get("audio")
    if ref_t is not None:
        batch_size = int(ref_t.shape[0])
        seq_len = int(ref_t.shape[1])
        dev = ref_t.device
    else:
        assert audio_nonzero is not None and n_beats is not None
        batch_size = int(audio_nonzero.shape[0])
        seq_len = int(n_beats)
        dev = audio_nonzero.device
    zero_draft = torch.zeros(
        (batch_size, seq_len, constants.N_SLOTS),
        dtype=torch.float32,
        device=dev,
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
                audio_nonzero=audio_nonzero,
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


def _warm_eval_charts(
    charts: typing.Sequence[ddcl_datasets.DdclChart],
    *,
    protected_keys: frozenset[str] = frozenset(),
) -> None:
    """Warm upcoming validation song charts in a background lookahead thread."""
    for chart in charts:
        cache, _, ssd_path, source_paths = ddcl_dataset_cache.extract_lazy_chart_meta(
            chart
        )
        if ssd_path is not None and ssd_path.is_file():
            ddcl_dataset_cache.advise_file_willneed(ssd_path)
        else:
            for path in source_paths:
                ddcl_dataset_cache.advise_file_willneed(path)
        if cache is not None and protected_keys:
            cache.prioritize_keys(protected_keys)
        arr = chart.beat_audio
        ddcl_dataset_cache.warm_mmap_array(arr)


def _select_eval_prefetch_charts(
    charts: typing.Sequence[ddcl_datasets.DdclChart],
    curr_indices: typing.Sequence[int],
    next_indices: typing.Sequence[int],
) -> tuple[frozenset[str], list[ddcl_datasets.DdclChart]]:
    """Select next-block representative charts safe to warm without LRU eviction."""
    curr_keys: set[str] = set()
    for idx in curr_indices:
        _, pk, _, _ = ddcl_dataset_cache.extract_lazy_chart_meta(charts[idx])
        curr_keys.add(pk)
    next_reps: dict[
        str, tuple[ddcl_datasets.DdclChart, ddcl_dataset_cache.LazyMertBeatCache | None]
    ] = {}
    for idx in next_indices:
        ch = charts[idx]
        ch_cache, pk, ssd_path, _ = ddcl_dataset_cache.extract_lazy_chart_meta(ch)
        if ssd_path is not None and ssd_path.is_file():
            ddcl_dataset_cache.advise_file_willneed(ssd_path)
        if pk in curr_keys:
            continue
        prev = next_reps.get(pk)
        if prev is None or ch.n_beats > prev[0].n_beats:
            next_reps[pk] = (ch, ch_cache)
    to_warm: list[ddcl_datasets.DdclChart] = []
    for ch, ch_cache in next_reps.values():
        if ch_cache is None:
            continue
        if len(curr_keys) + len(to_warm) >= min(ch_cache.max_songs, len(curr_keys) + 4):
            break
        to_warm.append(ch)
    return frozenset(curr_keys), to_warm


def _is_lazy_chart(chart: ddcl_datasets.DdclChart) -> bool:
    """Return True when ``chart`` defers ``beat_audio`` loading via lazy loader."""
    try:
        loader = object.__getattribute__(chart, "_beat_audio_loader")
        raw_audio = object.__getattribute__(chart, "beat_audio")
    except AttributeError:
        return False
    return (
        loader is not None and isinstance(raw_audio, np.ndarray) and raw_audio.size == 0
    )


def _chart_audio_identity(chart: ddcl_datasets.DdclChart) -> tuple[typing.Any, ...]:
    """Return an audio identity key without triggering lazy SSD loads."""
    if _is_lazy_chart(chart):
        loader = object.__getattribute__(chart, "_beat_audio_loader")
        defaults = getattr(loader, "__defaults__", None)
        if defaults:
            return ("lazy", id(defaults[0]))
        return ("lazy_song", chart.song_key, round(float(chart.offset_sec), 6))
    return ("eager", id(chart.beat_audio))


def _same_audio_buffer(a: np.ndarray, b: np.ndarray) -> bool:
    """Return True when ``a`` and ``b`` point to identical NumPy buffer memory."""
    if a is b:
        return True
    if a.shape != b.shape or a.strides != b.strides or a.dtype != b.dtype:
        return False
    return int(a.__array_interface__["data"][0]) == int(
        b.__array_interface__["data"][0]
    )


def _same_optional_buffer(a: np.ndarray | None, b: np.ndarray | None) -> bool:
    """Return True when two optional NumPy arrays reference identical memory."""
    if a is b:
        return True
    if a is None or b is None:
        return False
    return _same_audio_buffer(a, b)


def _array_buffer_identity(arr: np.ndarray | None) -> tuple[typing.Any, ...] | None:
    """Return a buffer-address identity key invariant across identical NumPy views."""
    if arr is None:
        return None
    return (
        int(arr.__array_interface__["data"][0]),
        arr.shape,
        arr.strides,
        str(arr.dtype),
    )


def _charts_share_audio_inputs(
    charts: typing.Sequence[ddcl_datasets.DdclChart],
) -> bool:
    """Return True if all charts in ``charts`` point to identical audio sidecars."""
    if len(charts) <= 1:
        return False
    c0 = charts[0]
    n_b = int(c0.n_beats)
    ref_audio = c0.beat_audio
    ref_tr = getattr(c0, "transient_features", None)
    ref_act = c0.beat_activations
    return all(
        c.song_key == c0.song_key
        and int(c.n_beats) == n_b
        and _same_audio_buffer(c.beat_audio, ref_audio)
        and _same_optional_buffer(getattr(c, "transient_features", None), ref_tr)
        and _same_optional_buffer(c.beat_activations, ref_act)
        for c in charts[1:]
    )


def _can_share_song_audio_prefix(
    model: nn.Module,
    chunk_charts: typing.Sequence[ddcl_datasets.DdclChart],
    *,
    forward_aux_fn: typing.Callable[..., typing.Any] | None,
    has_hold: bool,
    resolved_hold_fn: typing.Callable[..., typing.Any] | None,
    sc_passes: int,
) -> bool:
    """Return True when ``chunk_charts`` can share a single B=1 audio prefix pass."""
    if len(chunk_charts) <= 1 or not _charts_share_audio_inputs(chunk_charts):
        return False
    unwrapped = getattr(model, "_orig_mod", model)
    if model is not unwrapped:
        return False
    encode_fn = getattr(unwrapped, "encode_audio_prefix", None)
    suffix_fn = getattr(unwrapped, "forward_from_audio_prefix", None)
    if not (callable(encode_fn) and callable(suffix_fn)):
        return False
    unwrapped_dict = getattr(unwrapped, "__dict__", {})
    if (
        "forward_with_aux" in unwrapped_dict
        or "forward_with_hold_probs" in unwrapped_dict
    ):
        return False
    if forward_aux_fn not in (None, getattr(unwrapped, "forward_with_aux", None)):
        return False
    if has_hold and resolved_hold_fn != getattr(
        unwrapped, "forward_with_hold_probs", None
    ):
        return False
    return sc_passes <= 1 or supports_draft_probs(suffix_fn)


def _pack_scalar_cond_tensors(
    charts: typing.Sequence[ddcl_datasets.DdclChart],
    *,
    padded_len: int,
    diff_src: str,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Pack per-chart ``(bpm, difficulty)`` scalar tensors without copying audio."""
    batch_size = len(charts)
    bpm_np = np.zeros((batch_size, 1), dtype=np.float32)
    diff_np = np.zeros((batch_size, 1), dtype=np.float32)
    for idx, chart in enumerate(charts):
        usable = min(chart.n_beats, padded_len)
        if usable > 0:
            bpm_np[idx, 0] = float(np.median(chart.stream[:usable, 1]))
        if diff_src == constants.DIFFICULTY_SOURCE_DENSITY:
            diff_np[idx, 0] = float(np.sum(chart.slots[:usable])) / float(
                max(1, usable)
            )
        else:
            diff_np[idx, 0] = float(chart.meter)
    same_bpm = batch_size <= 1 or bool(np.all(bpm_np == bpm_np[0]))
    non_blocking = device.type == "cuda"
    return (
        torch.from_numpy(bpm_np).to(device=device, non_blocking=non_blocking),
        torch.from_numpy(diff_np).to(device=device, non_blocking=non_blocking),
        same_bpm,
    )


def _decode_logits_and_aux_to_numpy(
    logits: torch.Tensor,
    aux: dict[str, torch.Tensor] | None,
    *,
    audio_nz_mask: torch.Tensor,
    has_hold: bool,
    want_trans_probs: bool,
    want_subslot_offsets: bool,
    want_card_logits: bool,
    want_hold_dur_logits: bool = False,
    blend_w: float,
    blend_temp: float,
    vocab_patterns: torch.Tensor | None,
) -> tuple[
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
]:
    """Convert raw slot logits + aux dict into detached NumPy arrays."""
    if blend_w > 0.0 and isinstance(vocab_patterns, torch.Tensor):
        if aux is None or "beat_vocab_logits" not in aux:
            raise ValueError(
                "beat_vocab_blend_weight > 0 requires model "
                "with beat_vocab_logits output"
            )
        audio_gate = audio_nz_mask.to(dtype=torch.float32).unsqueeze(-1)
        blended_logits = losses.apply_beat_vocab_decode_blend(
            logits,
            aux["beat_vocab_logits"],
            vocab_patterns,
            audio_gate,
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
    trans_probs_t = (
        torch.sigmoid(aux["beat_transition_logits"])
        * audio_nz_mask.to(dtype=torch.float32)
        if want_trans_probs and aux is not None and "beat_transition_logits" in aux
        else None
    )
    subslot_t = (
        torch.clamp(aux["subslot_offset"].float(), -0.5, 0.5)
        if want_subslot_offsets and aux is not None and "subslot_offset" in aux
        else None
    )
    card_t = (
        aux["beat_card_logits"].float()
        if want_card_logits and aux is not None and "beat_card_logits" in aux
        else None
    )
    hdur_t = (
        aux["hold_dur_logits"].float()
        if want_hold_dur_logits and aux is not None and "hold_dur_logits" in aux
        else None
    )
    return (
        probs.detach().float().cpu().numpy(),
        hs_probs.detach().float().cpu().numpy() if hs_probs is not None else None,
        he_probs.detach().float().cpu().numpy() if he_probs is not None else None,
        trans_probs_t.detach().float().cpu().numpy()
        if trans_probs_t is not None
        else None,
        subslot_t.detach().float().cpu().numpy() if subslot_t is not None else None,
        card_t.detach().float().cpu().numpy() if card_t is not None else None,
        hdur_t.detach().float().cpu().numpy() if hdur_t is not None else None,
    )


def _score_shared_prefix_charts(
    model: nn.Module,
    sub_charts: typing.Sequence[ddcl_datasets.DdclChart],
    *,
    max_beats: int,
    padded_len: int,
    diff_src: str,
    target_device: torch.device,
    amp_dtype: torch.dtype | None,
    has_hold: bool,
    want_trans_probs: bool,
    want_subslot_offsets: bool,
    want_card_logits: bool,
    want_hold_dur_logits: bool,
    blend_w: float,
    blend_temp: float,
    vocab_patterns: torch.Tensor | None,
    sc_passes: int,
    sc_mask_ratio: float,
    sc_blend: float,
    suffix_chunk_bs: int,
    shared_inputs_cache: (
        dict[
            tuple[typing.Any, ...],
            tuple[dict[str, torch.Tensor], torch.Tensor, tuple[typing.Any, ...]],
        ]
        | None
    ) = None,
) -> typing.Iterator[
    tuple[
        int,
        int,
        torch.Tensor,
        np.ndarray,
        np.ndarray | None,
        np.ndarray | None,
        np.ndarray | None,
        np.ndarray | None,
        np.ndarray | None,
        np.ndarray | None,
    ]
]:
    """Encode audio prefix once at ``B=1`` and yield decoded suffix slices."""
    c0 = sub_charts[0]
    cache_key: tuple[typing.Any, ...] | None = None
    if shared_inputs_cache is not None and not _is_lazy_chart(c0):
        tr = getattr(c0, "transient_features", None)
        ba = c0.beat_activations
        cache_key = (
            int(c0.n_beats),
            int(max_beats),
            int(padded_len),
            _array_buffer_identity(c0.beat_audio),
            _array_buffer_identity(tr),
            _array_buffer_identity(ba),
            str(target_device),
            str(amp_dtype),
        )
    cached_entry = (
        shared_inputs_cache.get(cache_key)
        if shared_inputs_cache is not None and cache_key is not None
        else None
    )
    if cached_entry is not None:
        tensor_inputs_1, mask_1, _pinned_refs = cached_entry
    else:
        inputs_1, _, mask_1 = datasets.pack_charts_tensors(
            [c0],
            max_beats=max_beats,
            padded_beats=padded_len,
            difficulty_source=diff_src,
        )
        tensor_inputs_1 = prepare_eval_tensor_inputs(inputs_1, target_device, amp_dtype)
        del inputs_1
        if shared_inputs_cache is not None and cache_key is not None:
            tr = getattr(c0, "transient_features", None)
            ba = c0.beat_activations
            # Keep strong references to source NumPy buffers while cached so
            # ephemeral TTA arrays cannot be freed and suffer an id() ABA collision.
            shared_inputs_cache[cache_key] = (
                tensor_inputs_1,
                mask_1,
                (c0.beat_audio, tr, ba),
            )
    with runtime.autocast_context(target_device, amp_dtype):
        prefix = typing.cast(typing.Any, model).encode_audio_prefix(tensor_inputs_1)
    if cached_entry is None and shared_inputs_cache is None:
        del tensor_inputs_1
    audio_nz_1 = typing.cast(torch.Tensor, prefix["audio_nonzero"])
    beat_mask_1 = prefix.get("beat_mask")

    for start in range(0, len(sub_charts), suffix_chunk_bs):
        end = min(len(sub_charts), start + suffix_chunk_bs)
        chunk_charts = sub_charts[start:end]
        bpm_t, diff_t, same_bpm = _pack_scalar_cond_tensors(
            chunk_charts,
            padded_len=padded_len,
            diff_src=diff_src,
            device=target_device,
        )
        prefix["_shared_bpm"] = same_bpm
        audio_nz_b = audio_nz_1.expand(len(chunk_charts), -1)
        bm_b = (
            beat_mask_1.expand(len(chunk_charts), -1)
            if isinstance(beat_mask_1, torch.Tensor)
            else None
        )

        def _prefix_aux_fn(
            cond_inputs: dict[str, torch.Tensor],
            *,
            draft_probs: torch.Tensor | None = None,
            bpm_cur: torch.Tensor = bpm_t,
            diff_cur: torch.Tensor = diff_t,
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
            del cond_inputs
            return typing.cast(typing.Any, model).forward_from_audio_prefix(
                prefix,
                bpm=bpm_cur,
                difficulty=diff_cur,
                draft_probs=draft_probs,
            )

        with runtime.autocast_context(target_device, amp_dtype):
            if sc_passes > 1:
                cond_stub = {"beat_mask": bm_b} if bm_b is not None else {}
                logits, aux = forward_aux_with_self_cond(
                    _prefix_aux_fn,
                    cond_stub,
                    passes=sc_passes,
                    mask_ratio=sc_mask_ratio,
                    cond_blend=sc_blend,
                    audio_nonzero=audio_nz_b,
                    n_beats=int(audio_nz_b.shape[1]),
                )
            else:
                logits, aux = _prefix_aux_fn({})
        probs_np, hs_np, he_np, trans_np, subslot_np, card_np, hdur_np = (
            _decode_logits_and_aux_to_numpy(
                logits,
                aux,
                audio_nz_mask=audio_nz_b,
                has_hold=has_hold,
                want_trans_probs=want_trans_probs,
                want_subslot_offsets=want_subslot_offsets,
                want_card_logits=want_card_logits,
                want_hold_dur_logits=want_hold_dur_logits,
                blend_w=blend_w,
                blend_temp=blend_temp,
                vocab_patterns=vocab_patterns,
            )
        )
        del logits, aux
        yield (
            start,
            end,
            mask_1.expand(len(chunk_charts), -1),
            probs_np,
            hs_np,
            he_np,
            trans_np,
            subslot_np,
            card_np,
            hdur_np,
        )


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
    want_card_logits: bool,
    want_hold_dur_logits: bool,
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
    np.ndarray | None,
    np.ndarray | None,
]:
    """Pack, transfer, and forward a single length-bucket chunk on ``target_device``."""
    if _can_share_song_audio_prefix(
        model,
        chunk_charts,
        forward_aux_fn=forward_aux_fn,
        has_hold=has_hold,
        resolved_hold_fn=resolved_hold_fn,
        sc_passes=sc_passes,
    ):
        inputs_1, _, mask_1 = datasets.pack_charts_tensors(
            [chunk_charts[0]],
            max_beats=max_beats,
            padded_beats=padded_len,
            difficulty_source=diff_src,
        )
        tensor_inputs_1 = prepare_eval_tensor_inputs(inputs_1, target_device, amp_dtype)
        del inputs_1
        bpm_t, diff_t, same_bpm = _pack_scalar_cond_tensors(
            chunk_charts,
            padded_len=padded_len,
            diff_src=diff_src,
            device=target_device,
        )
        with runtime.autocast_context(target_device, amp_dtype):
            prefix = typing.cast(typing.Any, model).encode_audio_prefix(tensor_inputs_1)
            prefix["_shared_bpm"] = same_bpm
            del tensor_inputs_1
            audio_nz_1 = typing.cast(torch.Tensor, prefix["audio_nonzero"])
            audio_nz_b = audio_nz_1.expand(len(chunk_charts), -1)
            beat_mask_1 = prefix.get("beat_mask")
            bm_b = (
                beat_mask_1.expand(len(chunk_charts), -1)
                if isinstance(beat_mask_1, torch.Tensor)
                else None
            )

            def _prefix_aux_fn(
                cond_inputs: dict[str, torch.Tensor],
                *,
                draft_probs: torch.Tensor | None = None,
            ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
                del cond_inputs
                return typing.cast(typing.Any, model).forward_from_audio_prefix(
                    prefix,
                    bpm=bpm_t,
                    difficulty=diff_t,
                    draft_probs=draft_probs,
                )

            if sc_passes > 1:
                cond_stub = {"beat_mask": bm_b} if bm_b is not None else {}
                logits, aux = forward_aux_with_self_cond(
                    _prefix_aux_fn,
                    cond_stub,
                    passes=sc_passes,
                    mask_ratio=sc_mask_ratio,
                    cond_blend=sc_blend,
                    audio_nonzero=audio_nz_b,
                    n_beats=int(audio_nz_b.shape[1]),
                )
            else:
                logits, aux = _prefix_aux_fn({})
        probs_np, hs_np, he_np, trans_np, subslot_np, card_np, hdur_np = (
            _decode_logits_and_aux_to_numpy(
                logits,
                aux,
                audio_nz_mask=audio_nz_b,
                has_hold=has_hold,
                want_trans_probs=want_trans_probs,
                want_subslot_offsets=want_subslot_offsets,
                want_card_logits=want_card_logits,
                want_hold_dur_logits=want_hold_dur_logits,
                blend_w=blend_w,
                blend_temp=blend_temp,
                vocab_patterns=vocab_patterns,
            )
        )
        return (
            mask_1.expand(len(chunk_charts), -1),
            probs_np,
            hs_np,
            he_np,
            trans_np,
            subslot_np,
            card_np,
            hdur_np,
        )

    inputs_t, _, mask_t = datasets.pack_charts_tensors(
        chunk_charts,
        max_beats=max_beats,
        padded_beats=padded_len,
        difficulty_source=diff_src,
    )
    tensor_inputs = prepare_eval_tensor_inputs(inputs_t, target_device, amp_dtype)
    del inputs_t
    with runtime.autocast_context(target_device, amp_dtype):
        if need_aux and callable(forward_aux_fn):
            logits, aux = forward_aux_with_self_cond(
                forward_aux_fn,
                tensor_inputs,
                passes=sc_passes,
                mask_ratio=sc_mask_ratio,
                cond_blend=sc_blend,
            )
            audio_t = tensor_inputs["audio"]
            audio_nz_t = audio_t.abs().amax(dim=tuple(range(2, audio_t.ndim))) > 0
            probs_np, hs_np, he_np, trans_np, subslot_np, card_np, hdur_np = (
                _decode_logits_and_aux_to_numpy(
                    logits,
                    aux,
                    audio_nz_mask=audio_nz_t,
                    has_hold=has_hold,
                    want_trans_probs=want_trans_probs,
                    want_subslot_offsets=want_subslot_offsets,
                    want_card_logits=want_card_logits,
                    want_hold_dur_logits=want_hold_dur_logits,
                    blend_w=blend_w,
                    blend_temp=blend_temp,
                    vocab_patterns=vocab_patterns,
                )
            )
            return (
                mask_t,
                probs_np,
                hs_np,
                he_np,
                trans_np,
                subslot_np,
                card_np,
                hdur_np,
            )
        if has_hold and resolved_hold_fn is not None:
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
    return mask_t, probs_np, hs_np, he_np, None, None, None, None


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
    beat_card_weight: float = 0.0,
    self_cond_passes: int = 1,
    self_cond_mask_ratio: float = 0.0,
    self_cond_blend: float = 1.0,
    out_aux: dict[str, list[np.ndarray]] | None = None,
    shared_inputs_cache: (
        dict[
            tuple[typing.Any, ...],
            tuple[dict[str, torch.Tensor], torch.Tensor, tuple[typing.Any, ...]],
        ]
        | None
    ) = None,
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
        beat_card_weight: Non-negative log-emission weight on
            ``log_softmax(beat_card_logits)`` inside HMM decoding (``0.0``
            disables).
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
    card_w = beat_hmm.validate_beat_card_weight(beat_card_weight)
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
    has_card_head = supports_beat_card(unwrapped)
    want_card_aux = bool(
        has_card_head and ((hmm_alpha > 0.0 and card_w > 0.0) or out_aux is not None)
    )
    has_hold_dur_head = bool(
        getattr(unwrapped, "use_hold_duration_head", False)
        or getattr(unwrapped, "hold_dur_head", None) is not None
    )
    want_hold_dur_aux = bool(has_hold_dur_head and out_aux is not None)
    need_aux = bool(
        blend_w > 0.0
        or want_trans_aux
        or want_subslot_aux
        or want_card_aux
        or want_hold_dur_aux
        or sc_passes > 1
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
    n_charts = len(charts)
    n_unique_songs = len({chart.song_key for chart in charts})
    host_ram_gib = (
        runtime.get_system_ram_gib() if target_device.type == "cuda" else None
    )
    if any(_is_lazy_chart(chart) for chart in charts) and target_device.type != "xla":
        song_groups: dict[str, list[int]] = {}
        for idx, chart in enumerate(charts):
            song_groups.setdefault(chart.song_key, []).append(idx)
        song_lists = list(song_groups.values())
        if target_device.type == "cuda":
            lazy_block_songs = (
                max(1, min(eff_bs, 4))
                if host_ram_gib is None or host_ram_gib >= 24.0
                else max(1, min(eff_bs, 2))
            )
        else:
            lazy_block_songs = 16
        index_blocks = [
            [
                idx
                for group in song_lists[start : start + lazy_block_songs]
                for idx in group
            ]
            for start in range(0, len(song_lists), lazy_block_songs)
        ]
    else:
        index_blocks = [list(range(n_charts))]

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
    card_out: list[np.ndarray | None] | None = (
        typing.cast(list[np.ndarray | None], [None] * n_charts)
        if want_card_aux and callable(forward_aux_fn)
        else None
    )
    hdur_out: list[np.ndarray | None] | None = (
        typing.cast(list[np.ndarray | None], [None] * n_charts)
        if want_hold_dur_aux and callable(forward_aux_fn)
        else None
    )

    was_training = model.training
    model.eval()
    has_lazy_blocks = (
        len(index_blocks) > 1
        and target_device.type != "xla"
        and any(_is_lazy_chart(chart) for chart in charts)
    )
    eval_executor: concurrent.futures.ThreadPoolExecutor | None = (
        concurrent.futures.ThreadPoolExecutor(
            max_workers=2 if target_device.type == "cuda" else 1,
            thread_name_prefix="itgpt-eval-prefetch",
        )
        if has_lazy_blocks
        else None
    )
    pending_prefetch: concurrent.futures.Future[None] | None = None
    try:
        with torch.inference_mode():
            for block_idx, block_chart_indices in enumerate(index_blocks):
                if pending_prefetch is not None:
                    pending_prefetch.result()
                    pending_prefetch = None
                if eval_executor is not None and block_idx + 1 < len(index_blocks):
                    protected_keys, next_warm_charts = _select_eval_prefetch_charts(
                        charts,
                        block_chart_indices,
                        index_blocks[block_idx + 1],
                    )
                    if next_warm_charts:
                        pending_prefetch = eval_executor.submit(
                            _warm_eval_charts,
                            next_warm_charts,
                            protected_keys=protected_keys,
                        )
                buckets: dict[tuple[int, bool], list[int]] = {}
                for idx in block_chart_indices:
                    chart = charts[idx]
                    padded = datasets.pad_length(
                        chart.n_beats, max_beats, pad_buckets=pad_buckets
                    )
                    has_act = chart.beat_activations is not None
                    buckets.setdefault((padded, has_act), []).append(idx)
                for (padded_len, _has_act), bucket_indices in sorted(
                    buckets.items(), key=lambda kv: kv[0], reverse=True
                ):
                    if target_device.type == "cuda" and len(bucket_indices) > 1:
                        audio_groups: dict[tuple[typing.Any, ...], list[int]] = {}
                        for chart_i in bucket_indices:
                            ch = charts[chart_i]
                            ak = (
                                int(ch.n_beats),
                                _chart_audio_identity(ch),
                                _array_buffer_identity(
                                    getattr(ch, "transient_features", None)
                                ),
                                _array_buffer_identity(ch.beat_activations),
                            )
                            audio_groups.setdefault(ak, []).append(chart_i)
                        shared_groups = [
                            grp for grp in audio_groups.values() if len(grp) > 1
                        ]
                        singleton_indices = [
                            grp[0] for grp in audio_groups.values() if len(grp) == 1
                        ]
                        sub_batches = shared_groups
                        if singleton_indices:
                            sub_batches.append(singleton_indices)
                    else:
                        sub_batches = [bucket_indices]

                    for sub_indices in sub_batches:
                        sub_charts_all = [charts[i] for i in sub_indices]
                        shares_prefix = _can_share_song_audio_prefix(
                            model,
                            sub_charts_all,
                            forward_aux_fn=forward_aux_fn,
                            has_hold=has_hold,
                            resolved_hold_fn=resolved_hold_fn,
                            sc_passes=sc_passes,
                        )

                        def _store_slice(
                            chunk_indices: list[int],
                            mask_t: torch.Tensor,
                            probs_np: np.ndarray,
                            hs_np: np.ndarray | None,
                            he_np: np.ndarray | None,
                            trans_np: np.ndarray | None,
                            subslot_np: np.ndarray | None,
                            card_np: np.ndarray | None,
                            hdur_np: np.ndarray | None = None,
                        ) -> None:
                            nonlocal \
                                hs_out, \
                                he_out, \
                                trans_out, \
                                subslot_out, \
                                card_out, \
                                hdur_out
                            if hs_np is None or he_np is None:
                                hs_out = None
                                he_out = None
                            if trans_np is None:
                                trans_out = None
                            if subslot_np is None:
                                subslot_out = None
                            if card_np is None:
                                card_out = None
                            if hdur_np is None:
                                hdur_out = None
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
                                    subslot_out[chart_idx] = subslot_np[
                                        row_idx, :n_real
                                    ]
                                if card_out is not None and card_np is not None:
                                    card_out[chart_idx] = card_np[row_idx, :n_real]
                                if hdur_out is not None and hdur_np is not None:
                                    hdur_out[chart_idx] = hdur_np[row_idx, :n_real]

                        if shares_prefix:
                            suffix_bs = (
                                max(1, min(eff_bs, 2560 // padded_len))
                                if target_device.type == "cuda" and padded_len >= 512
                                else eff_bs
                            )
                            for (
                                s_start,
                                s_end,
                                mask_t,
                                probs_np,
                                hs_np,
                                he_np,
                                trans_np,
                                subslot_np,
                                card_np,
                                hdur_np,
                            ) in _score_shared_prefix_charts(
                                model,
                                sub_charts_all,
                                max_beats=max_beats,
                                padded_len=padded_len,
                                diff_src=diff_src,
                                target_device=target_device,
                                amp_dtype=amp_dtype,
                                has_hold=has_hold,
                                want_trans_probs=trans_out is not None,
                                want_subslot_offsets=subslot_out is not None,
                                want_card_logits=card_out is not None,
                                want_hold_dur_logits=hdur_out is not None,
                                blend_w=blend_w,
                                blend_temp=blend_temp,
                                vocab_patterns=vocab_patterns,
                                sc_passes=sc_passes,
                                sc_mask_ratio=sc_mask_ratio,
                                sc_blend=sc_blend,
                                suffix_chunk_bs=suffix_bs,
                                shared_inputs_cache=shared_inputs_cache,
                            ):
                                _store_slice(
                                    sub_indices[s_start:s_end],
                                    mask_t,
                                    probs_np,
                                    hs_np,
                                    he_np,
                                    trans_np,
                                    subslot_np,
                                    card_np,
                                    hdur_np,
                                )
                            continue

                        if target_device.type == "cuda" and padded_len >= 512:
                            chunk_bs = max(1, min(eff_bs, 1024 // padded_len))
                        else:
                            chunk_bs = eff_bs
                        for start in range(0, len(sub_indices), chunk_bs):
                            chunk_indices = sub_indices[start : start + chunk_bs]
                            chunk_charts = [charts[i] for i in chunk_indices]
                            (
                                mask_t,
                                probs_np,
                                hs_np,
                                he_np,
                                trans_np,
                                subslot_np,
                                card_np,
                                hdur_np,
                            ) = _score_bucket_chunk(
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
                                want_card_logits=card_out is not None,
                                want_hold_dur_logits=hdur_out is not None,
                                blend_w=blend_w,
                                blend_temp=blend_temp,
                                vocab_patterns=vocab_patterns,
                                sc_passes=sc_passes,
                                sc_mask_ratio=sc_mask_ratio,
                                sc_blend=sc_blend,
                            )
                            _store_slice(
                                chunk_indices,
                                mask_t,
                                probs_np,
                                hs_np,
                                he_np,
                                trans_np,
                                subslot_np,
                                card_np,
                                hdur_np,
                            )
                if target_device.type != "xla" and not (
                    target_device.type == "cuda"
                    and n_unique_songs <= 64
                    and (host_ram_gib is None or host_ram_gib >= 24.0)
                ):
                    ddcl_dataset_cache.advise_charts_dontneed(
                        [charts[i] for i in block_chart_indices]
                    )
    finally:
        if pending_prefetch is not None:
            pending_prefetch.cancel()
        if eval_executor is not None:
            eval_executor.shutdown(wait=True, cancel_futures=True)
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
    final_card = (
        [typing.cast(np.ndarray, arr) for arr in card_out]
        if card_out is not None and all(arr is not None for arr in card_out)
        else None
    )
    final_hdur = (
        [typing.cast(np.ndarray, arr) for arr in hdur_out]
        if hdur_out is not None and all(arr is not None for arr in hdur_out)
        else None
    )
    if out_aux is not None:
        if final_trans is not None:
            out_aux["beat_transition_probs"] = final_trans
        if final_subslot is not None:
            out_aux["subslot_offset"] = final_subslot
        if final_card is not None:
            out_aux["beat_card_logits"] = final_card
        if final_hdur is not None:
            out_aux["hold_dur_logits"] = final_hdur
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
            beat_card_logits=final_card,
            beat_card_weight=card_w,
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
    "supports_beat_card",
    "supports_draft_probs",
    "supports_subslot_offset",
]
