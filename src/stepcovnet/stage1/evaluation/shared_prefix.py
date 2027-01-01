"""Shared-prefix audio reuse, length-bucket chunk scoring, and eval prefetching."""

from __future__ import annotations

import pathlib
import typing

import numpy as np
import torch
from torch import nn

from stepcovnet import runtime
from stepcovnet.slot48 import dataset_cache as ddcl_dataset_cache
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import constants, datasets, losses
from stepcovnet.stage1.evaluation import forward, song_cache

SongEvalTensorCache = song_cache.SongEvalTensorCache

__all__ = [
    "SongEvalTensorCache",
    "array_buffer_identity",
    "can_share_song_audio_prefix",
    "chart_audio_identity",
    "decode_logits_and_aux_to_numpy",
    "pack_scalar_cond_tensors",
    "score_bucket_chunk",
    "score_shared_prefix_charts",
    "select_eval_prefetch_charts",
    "warm_eval_charts",
]


def warm_eval_charts(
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


def select_eval_prefetch_charts(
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
        str,
        tuple[
            ddcl_datasets.DdclChart,
            ddcl_dataset_cache.LazyMertBeatCache | None,
            pathlib.Path | None,
        ],
    ] = {}
    for idx in next_indices:
        ch = charts[idx]
        ch_cache, pk, ssd_path, _ = ddcl_dataset_cache.extract_lazy_chart_meta(ch)
        if pk in curr_keys:
            continue
        prev = next_reps.get(pk)
        if prev is None or ch.n_beats > prev[0].n_beats:
            next_reps[pk] = (ch, ch_cache, ssd_path)
    to_warm: list[ddcl_datasets.DdclChart] = []
    advised_paths: set[pathlib.Path] = set()
    for ch, ch_cache, ssd_path in next_reps.values():
        if ch_cache is None:
            continue
        if len(curr_keys) + len(to_warm) >= ch_cache.max_songs:
            break
        if ssd_path is not None and ssd_path not in advised_paths:
            advised_paths.add(ssd_path)
            if ssd_path.is_file():
                ddcl_dataset_cache.advise_file_willneed(ssd_path)
        to_warm.append(ch)
    return frozenset(curr_keys), to_warm


def chart_audio_identity(chart: ddcl_datasets.DdclChart) -> tuple[typing.Any, ...]:
    """Return an audio identity key without triggering lazy SSD loads."""
    return song_cache.chart_audio_identity(chart)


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


def array_buffer_identity(arr: np.ndarray | None) -> tuple[typing.Any, ...] | None:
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
    c0 = charts[0]
    n_b = int(c0.n_beats)
    ref_audio = c0.beat_audio
    ref_tr = getattr(c0, "transient_features", None)
    ref_act = c0.beat_activations
    ref_sb = getattr(c0, "struct_bar", None)
    return all(
        c.song_key == c0.song_key
        # Require exact n_beats match: song_progress normalizes by (n_beats - 1)
        # and cross-beat Conv1d frontends leak tail beats across differing lengths.
        # (global_style_refiner runs in the suffix, so it already gets per-chart masks.)
        and int(c.n_beats) == n_b
        and _same_audio_buffer(c.beat_audio, ref_audio)
        and _same_optional_buffer(getattr(c, "transient_features", None), ref_tr)
        and _same_optional_buffer(c.beat_activations, ref_act)
        and _same_optional_buffer(getattr(c, "struct_bar", None), ref_sb)
        for c in charts[1:]
    )


def can_share_song_audio_prefix(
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
    return sc_passes <= 1 or forward.supports_draft_probs(suffix_fn)


def pack_scalar_cond_tensors(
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


def decode_logits_and_aux_to_numpy(
    logits: torch.Tensor,
    aux: dict[str, torch.Tensor] | None,
    *,
    audio_nz_mask: torch.Tensor,
    has_hold: bool,
    want_trans_probs: bool,
    want_subslot_offsets: bool,
    want_card_logits: bool,
    want_hold_dur_logits: bool = False,
    want_jump_probs: bool = False,
    extra_aux_out: dict[str, np.ndarray] | None = None,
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
    if (
        want_jump_probs
        and extra_aux_out is not None
        and aux is not None
        and "jump_logits" in aux
    ):
        extra_aux_out["jump_probs"] = (
            torch.sigmoid(aux["jump_logits"].float()).detach().cpu().numpy()
        )
    if (
        hs_probs is not None
        and he_probs is not None
        and probs.shape == hs_probs.shape == he_probs.shape
    ):
        stacked_np = (
            torch.stack(
                (
                    probs.detach().float(),
                    hs_probs.detach().float(),
                    he_probs.detach().float(),
                ),
                dim=0,
            )
            .cpu()
            .numpy()
        )
        probs_np = stacked_np[0].copy()
        hs_np: np.ndarray | None = stacked_np[1].copy()
        he_np: np.ndarray | None = stacked_np[2].copy()
    else:
        probs_np = probs.detach().float().cpu().numpy()
        hs_np = (
            hs_probs.detach().float().cpu().numpy() if hs_probs is not None else None
        )
        he_np = (
            he_probs.detach().float().cpu().numpy() if he_probs is not None else None
        )
    return (
        probs_np,
        hs_np,
        he_np,
        trans_probs_t.detach().float().cpu().numpy()
        if trans_probs_t is not None
        else None,
        subslot_t.detach().float().cpu().numpy() if subslot_t is not None else None,
        card_t.detach().float().cpu().numpy() if card_t is not None else None,
        hdur_t.detach().float().cpu().numpy() if hdur_t is not None else None,
    )


def score_shared_prefix_charts(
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
    want_jump_probs: bool = False,
    extra_aux_out: dict[str, np.ndarray] | None = None,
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
    song_tensor_cache: SongEvalTensorCache | None = None,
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
    if (
        shared_inputs_cache is not None
        and not datasets.is_lazy_chart(c0)
        and not ddcl_dataset_cache.is_lazy_transient_chart(c0)
    ):
        tr = getattr(c0, "transient_features", None)
        ba = c0.beat_activations
        sb = getattr(c0, "struct_bar", None)
        cache_key = (
            int(c0.n_beats),
            int(max_beats),
            int(padded_len),
            array_buffer_identity(c0.beat_audio),
            array_buffer_identity(tr),
            array_buffer_identity(ba),
            array_buffer_identity(sb),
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
        reused = (
            song_tensor_cache.pack_single_chart_inputs(
                c0, padded_len=padded_len, diff_src=diff_src
            )
            if song_tensor_cache is not None
            else None
        )
        if reused is not None:
            tensor_inputs_1, mask_1 = reused
        else:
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
            if shared_inputs_cache is not None and cache_key is not None:
                tr = getattr(c0, "transient_features", None)
                ba = c0.beat_activations
                sb = getattr(c0, "struct_bar", None)
                # Keep strong references to source NumPy buffers while cached so
                # ephemeral TTA arrays cannot be freed and suffer an id() ABA collision.
                shared_inputs_cache[cache_key] = (
                    tensor_inputs_1,
                    mask_1,
                    (c0.beat_audio, tr, ba, sb),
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
        bpm_t, diff_t, same_bpm = pack_scalar_cond_tensors(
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
                logits, aux = forward.forward_aux_with_self_cond(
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
            decode_logits_and_aux_to_numpy(
                logits,
                aux,
                audio_nz_mask=audio_nz_b,
                has_hold=has_hold,
                want_trans_probs=want_trans_probs,
                want_subslot_offsets=want_subslot_offsets,
                want_card_logits=want_card_logits,
                want_hold_dur_logits=want_hold_dur_logits,
                want_jump_probs=want_jump_probs,
                extra_aux_out=extra_aux_out,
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


def score_bucket_chunk(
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
    want_jump_probs: bool = False,
    extra_aux_out: dict[str, np.ndarray] | None = None,
    blend_w: float,
    blend_temp: float,
    vocab_patterns: torch.Tensor | None,
    sc_passes: int,
    sc_mask_ratio: float,
    sc_blend: float,
    song_tensor_cache: SongEvalTensorCache | None = None,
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
    if can_share_song_audio_prefix(
        model,
        chunk_charts,
        forward_aux_fn=forward_aux_fn,
        has_hold=has_hold,
        resolved_hold_fn=resolved_hold_fn,
        sc_passes=sc_passes,
    ):
        reused = (
            song_tensor_cache.pack_single_chart_inputs(
                chunk_charts[0], padded_len=padded_len, diff_src=diff_src
            )
            if song_tensor_cache is not None
            else None
        )
        if reused is not None:
            tensor_inputs_1, mask_1 = reused
        else:
            inputs_1, _, mask_1 = datasets.pack_charts_tensors(
                [chunk_charts[0]],
                max_beats=max_beats,
                padded_beats=padded_len,
                difficulty_source=diff_src,
            )
            tensor_inputs_1 = forward.prepare_eval_tensor_inputs(
                inputs_1, target_device, amp_dtype
            )
            del inputs_1
        bpm_t, diff_t, same_bpm = pack_scalar_cond_tensors(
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
                logits, aux = forward.forward_aux_with_self_cond(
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
            decode_logits_and_aux_to_numpy(
                logits,
                aux,
                audio_nz_mask=audio_nz_b,
                has_hold=has_hold,
                want_trans_probs=want_trans_probs,
                want_subslot_offsets=want_subslot_offsets,
                want_card_logits=want_card_logits,
                want_hold_dur_logits=want_hold_dur_logits,
                want_jump_probs=want_jump_probs,
                extra_aux_out=extra_aux_out,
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

    reused_single = (
        song_tensor_cache.pack_single_chart_inputs(
            chunk_charts[0], padded_len=padded_len, diff_src=diff_src
        )
        if song_tensor_cache is not None and len(chunk_charts) == 1
        else None
    )
    if reused_single is not None:
        tensor_inputs, mask_t = reused_single
    else:
        inputs_t, _, mask_t = datasets.pack_charts_tensors(
            chunk_charts,
            max_beats=max_beats,
            padded_beats=padded_len,
            difficulty_source=diff_src,
        )
        tensor_inputs = forward.prepare_eval_tensor_inputs(
            inputs_t, target_device, amp_dtype
        )
        del inputs_t
    with runtime.autocast_context(target_device, amp_dtype):
        if need_aux and callable(forward_aux_fn):
            logits, aux = forward.forward_aux_with_self_cond(
                forward_aux_fn,
                tensor_inputs,
                passes=sc_passes,
                mask_ratio=sc_mask_ratio,
                cond_blend=sc_blend,
            )
            audio_t = tensor_inputs["audio"]
            audio_nz_t = audio_t.abs().amax(dim=tuple(range(2, audio_t.ndim))) > 0
            probs_np, hs_np, he_np, trans_np, subslot_np, card_np, hdur_np = (
                decode_logits_and_aux_to_numpy(
                    logits,
                    aux,
                    audio_nz_mask=audio_nz_t,
                    has_hold=has_hold,
                    want_trans_probs=want_trans_probs,
                    want_subslot_offsets=want_subslot_offsets,
                    want_card_logits=want_card_logits,
                    want_hold_dur_logits=want_hold_dur_logits,
                    want_jump_probs=want_jump_probs,
                    extra_aux_out=extra_aux_out,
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
