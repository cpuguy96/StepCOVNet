"""Chart-to-tensor packing, TPU pad bucketing, and subslot offset targets."""

from __future__ import annotations

import concurrent.futures
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.slot48 import slots as ddcl_slots
from stepcovnet.stage1 import constants

TPU_STATIC_PAD_BUCKETS: tuple[int, ...] = (384, 512, 1024, 1536, 2048)
DELTANET_PAD_ALIGN = 32

__all__ = [
    "DELTANET_PAD_ALIGN",
    "TPU_STATIC_PAD_BUCKETS",
    "compute_subslot_offset_targets",
    "pack_chart",
    "pack_chart_tensors",
    "pack_charts_numpy",
    "pack_charts_tensors",
    "pad_length",
    "resolve_stage1_pad_align",
    "resolve_tpu_pad_buckets",
    "sample_weight",
]


def resolve_stage1_pad_align(model_arch: str, *, is_tpu: bool = False) -> int:
    """Return optimal temporal pad alignment (in beats) for a Stage-1 family.

    Keeps ``CHUNK_ALIGN`` (64) on TPU (static XLA buckets), legacy ``itgpt``
    (requires ``T % 64 == 0`` at ``level5``), and ``itgpt_v2`` (internally pads
    to 64 beats). Uses ``32`` beats (matching ``gla_chunk_size=32``) on all
    other CUDA/CPU families to cut padded HBM traffic without tail-chunk padding.

    Args:
        model_arch: Stage-1 ``model_arch`` identifier.
        is_tpu: Whether training executes on TPU/XLA.

    Returns:
        Positive beat alignment divisor (``32`` or ``64``).
    """
    if is_tpu or str(model_arch) in (
        constants.MODEL_ARCH_ITGPT,
        constants.MODEL_ARCH_ITGPT_V2,
    ):
        return constants.CHUNK_ALIGN
    return DELTANET_PAD_ALIGN


def resolve_tpu_pad_buckets(max_beats: int) -> tuple[int, ...]:
    """Return sorted static 64-beat-aligned pad buckets bounded by ``max_beats``.

    Args:
        max_beats: Dataset ``max_beats`` cap.

    Returns:
        Non-empty tuple of static pad lengths (e.g. ``(384, 512, 1024)``
        when ``max_beats == 1024``).
    """
    aligned_max = pad_length(max_beats, max_beats)
    buckets = [b for b in TPU_STATIC_PAD_BUCKETS if b <= aligned_max]
    if not buckets or buckets[-1] < aligned_max:
        buckets.append(aligned_max)
    return tuple(buckets)


def pad_length(
    n_beats: int,
    max_beats: int,
    *,
    pad_buckets: Sequence[int] | None = None,
    pad_align: int = constants.CHUNK_ALIGN,
) -> int:
    """Return the padded beat count aligned to ``pad_align``, capped at ``max_beats``.

    When ``pad_buckets`` is provided (e.g. static TPU compilation buckets),
    snaps ``min(n_beats, max_beats)`` up to the smallest bucket ``>= usable``
    (or the largest bucket if ``usable`` exceeds all buckets).

    Args:
        n_beats: True integer-beat count.
        max_beats: Inclusive cap.
        pad_buckets: Optional sorted/unsorted static bucket lengths.
        pad_align: Positive beat multiple when ``pad_buckets`` is omitted
            (default ``CHUNK_ALIGN == 64``).

    Returns:
        Padded length.

    Raises:
        ValueError: If ``pad_align < 1`` when ``pad_buckets`` is omitted.
    """
    usable = min(int(n_beats), int(max_beats))
    if pad_buckets:
        sorted_buckets = sorted(int(b) for b in pad_buckets if int(b) > 0)
        for bucket in sorted_buckets:
            if bucket >= usable:
                return bucket
        if sorted_buckets:
            return sorted_buckets[-1]
    align = int(pad_align)
    if align < 1:
        raise ValueError(f"pad_align must be >= 1, got {pad_align}")
    aligned = ((usable + align - 1) // align) * align
    return max(align, aligned)


def compute_subslot_offset_targets(
    chart: ddcl_datasets.DdclChart,
    *,
    usable_beats: int | None = None,
    n_slots: int = constants.N_SLOTS,
) -> np.ndarray:
    """Compute continuous beat-slot offset residuals in ``[-0.5, +0.5]`` slots.

    For each onset timestamp in ``chart.gt_times_sec``, converts to beat units
    and computes ``clip(pos_in_slots - round(pos_in_slots), -0.5, +0.5)`` on the
    corresponding positive slot ``(beat_idx, slot_idx)`` in ``chart.slots``.

    Args:
        chart: Loaded DDCL beat-grid chart.
        usable_beats: Optional leading beat count cap (defaults to
            ``chart.n_beats``).
        n_slots: Sub-beat slots per beat (default ``48``).

    Returns:
        Float32 array of shape ``(usable_beats, n_slots)`` with zero on negative
        slots or when timing metadata is absent.
    """
    usable = int(chart.n_beats) if usable_beats is None else max(0, int(usable_beats))
    offsets = np.zeros((usable, n_slots), dtype=np.float32)
    timing = chart.effective_timing_segments
    if usable <= 0 or chart.gt_times_sec.size == 0 or not timing:
        return offsets
    beats = np.asarray(
        ddcl_slots.times_to_beats_array(
            chart.gt_times_sec,
            chart.offset_sec,
            timing,
        ),
        dtype=np.float64,
    )
    if beats.size == 0:
        return offsets
    beat_idx = np.floor(beats + 1e-9).astype(np.int64)
    in_range = (beat_idx >= 0) & (beat_idx < usable)
    if not np.any(in_range):
        return offsets
    b_valid = beats[in_range]
    bi_valid = beat_idx[in_range]
    frac = b_valid - np.floor(b_valid)
    frac = np.where(frac < 0.0, frac + 1.0, frac)
    si_valid = np.floor(frac * float(n_slots) + 1e-9).astype(np.int64) % int(n_slots)
    pos_mask = chart.slots[bi_valid, si_valid] > 0.5
    if not np.any(pos_mask):
        return offsets
    b_pos = b_valid[pos_mask]
    bi_pos = bi_valid[pos_mask]
    si_pos = si_valid[pos_mask]
    pos_in_slots = b_pos * float(n_slots)
    residual = np.clip(pos_in_slots - np.round(pos_in_slots), -0.5, 0.5).astype(
        np.float32
    )
    counts = np.zeros((usable, n_slots), dtype=np.float32)
    np.add.at(offsets, (bi_pos, si_pos), residual)
    np.add.at(counts, (bi_pos, si_pos), 1.0)
    nonzero = counts > 0.0
    offsets[nonzero] /= counts[nonzero]
    return offsets


def pack_charts_numpy(
    charts: Sequence[ddcl_datasets.DdclChart],
    *,
    max_beats: int,
    padded_beats: int | None = None,
    pad_buckets: Sequence[int] | None = None,
    pad_align: int = constants.CHUNK_ALIGN,
    difficulty_source: str = constants.DIFFICULTY_SOURCE_METER,
    include_hold_targets: bool = False,
    include_hold_context_targets: bool = False,
    include_subslot_offsets: bool = False,
    include_hold_dur_targets: bool = False,
    teacher_probs: Sequence[np.ndarray | None] | None = None,
    audio_buffer: np.ndarray | None = None,
    copy_executor: concurrent.futures.ThreadPoolExecutor | None = None,
) -> tuple[Any, ...]:
    """Pack one or more charts into padded NumPy batch arrays.

    Preserves ``chart.beat_audio.dtype`` (e.g. ``float16`` when cached with
    ``mert_cache_dtype="float16"``) so callers avoid upcasting large host audio
    tensors on CPU before H2D transfer.
    """
    if not charts:
        raise ValueError("charts must be non-empty")
    if difficulty_source not in constants.DIFFICULTY_SOURCES:
        raise ValueError(
            "difficulty_source must be one of "
            f"{constants.DIFFICULTY_SOURCES}, got {difficulty_source!r}"
        )
    if teacher_probs is not None and len(teacher_probs) != len(charts):
        raise ValueError(
            f"teacher_probs length ({len(teacher_probs)}) != charts length ({len(charts)})"
        )
    batch_size = len(charts)
    padded = (
        int(padded_beats)
        if padded_beats is not None
        else max(
            pad_length(
                chart.n_beats,
                max_beats,
                pad_buckets=pad_buckets,
                pad_align=pad_align,
            )
            for chart in charts
        )
    )
    beat_audios = [chart.beat_audio for chart in charts]
    audio_dtype = beat_audios[0].dtype
    audio_shape = (batch_size, padded) + beat_audios[0].shape[1:]
    need_bytes = int(np.prod(audio_shape)) * int(np.dtype(audio_dtype).itemsize)
    if (
        audio_buffer is not None
        and audio_buffer.flags.c_contiguous
        and audio_buffer.nbytes >= need_bytes
    ):
        audio = (
            audio_buffer.view(np.uint8)
            .reshape(-1)[:need_bytes]
            .view(audio_dtype)
            .reshape(audio_shape)
        )
    else:
        audio = np.empty(audio_shape, dtype=audio_dtype)
    slots = np.zeros((batch_size, padded, constants.N_SLOTS), dtype=np.float32)
    mask = np.zeros((batch_size, padded), dtype=np.float32)
    bpm = np.zeros((batch_size, 1), dtype=np.float32)
    difficulty = np.zeros((batch_size, 1), dtype=np.float32)
    song_progress = np.zeros((batch_size, padded, 2), dtype=np.float32)

    has_beat_act = charts[0].beat_activations is not None
    beat_act: np.ndarray | None = None
    if has_beat_act and charts[0].beat_activations is not None:
        n_act_frames = int(charts[0].beat_activations.shape[1])
        act_dim = int(charts[0].beat_activations.shape[2])
        beat_act = np.zeros(
            (batch_size, padded, n_act_frames, act_dim), dtype=np.float32
        )

    first_transient = next(
        (
            getattr(chart, "transient_features", None)
            for chart in charts
            if getattr(chart, "transient_features", None) is not None
        ),
        None,
    )
    transient: np.ndarray | None = None
    if first_transient is not None:
        transient = np.zeros(
            (batch_size, padded) + first_transient.shape[1:],
            dtype=first_transient.dtype,
        )

    first_struct_bar = next(
        (
            getattr(chart, "struct_bar", None)
            for chart in charts
            if getattr(chart, "struct_bar", None) is not None
        ),
        None,
    )
    struct_bar: np.ndarray | None = None
    if first_struct_bar is not None:
        struct_bar = np.zeros(
            (batch_size, padded, int(first_struct_bar.shape[1])),
            dtype=np.float32,
        )

    emit_hold_targets = bool(include_hold_targets or include_hold_context_targets)
    hold_channels = 4 if include_hold_context_targets else 2
    hold_slots: np.ndarray | None = (
        np.zeros(
            (batch_size, padded, constants.N_SLOTS, hold_channels), dtype=np.float32
        )
        if emit_hold_targets
        else None
    )
    subslot_offsets: np.ndarray | None = (
        np.zeros((batch_size, padded, constants.N_SLOTS), dtype=np.float32)
        if include_subslot_offsets
        else None
    )
    hold_dur_targets: np.ndarray | None = (
        np.full((batch_size, padded, constants.N_SLOTS), -100, dtype=np.int64)
        if include_hold_dur_targets
        else None
    )
    teacher_arr: np.ndarray | None = (
        np.zeros((batch_size, padded, constants.N_SLOTS), dtype=np.float16)
        if teacher_probs is not None
        else None
    )
    teacher_mask: np.ndarray | None = (
        np.zeros((batch_size, padded), dtype=np.float32)
        if teacher_probs is not None
        else None
    )

    audio_copy_futs: list[concurrent.futures.Future[None]] = []
    use_parallel_audio_copy = bool(
        copy_executor is not None
        and batch_size >= 2
        and audio.nbytes >= 32 * 1024 * 1024
    )
    if use_parallel_audio_copy and copy_executor is not None:

        def _copy_audio_row(row_idx: int, row_usable: int, row_src: np.ndarray) -> None:
            if row_usable > 0:
                audio[row_idx, :row_usable] = row_src[:row_usable]
            if row_usable < padded:
                audio[row_idx, row_usable:] = 0

        for idx, (chart, beat_audio) in enumerate(
            zip(charts, beat_audios, strict=True)
        ):
            usable_i = min(chart.n_beats, padded)
            audio_copy_futs.append(
                copy_executor.submit(_copy_audio_row, idx, usable_i, beat_audio)
            )

    for idx, (chart, beat_audio) in enumerate(zip(charts, beat_audios, strict=True)):
        usable = min(chart.n_beats, padded)
        if not use_parallel_audio_copy:
            if usable > 0:
                audio[idx, :usable] = beat_audio[:usable]
            if usable < padded:
                audio[idx, usable:] = 0
        if usable > 0:
            slots[idx, :usable] = chart.slots[:usable]
            mask[idx, :usable] = 1.0
            bpm[idx, 0] = float(np.median(chart.stream[:usable, 1]))
            frac = np.arange(usable, dtype=np.float32) / float(max(usable - 1, 1))
            song_progress[idx, :usable, 0] = frac
            song_progress[idx, :usable, 1] = 1.0 - frac
        if difficulty_source == constants.DIFFICULTY_SOURCE_DENSITY:
            difficulty[idx, 0] = float(np.sum(chart.slots[:usable])) / float(
                max(1, usable)
            )
        else:
            difficulty[idx, 0] = float(chart.meter)
        if beat_act is not None and chart.beat_activations is not None and usable > 0:
            beat_act[idx, :usable] = chart.beat_activations[:usable]
        chart_transient = getattr(chart, "transient_features", None)
        if transient is not None and chart_transient is not None and usable > 0:
            if chart_transient.shape[1:] != transient.shape[2:]:
                raise ValueError(
                    f"Mismatched transient_features shape {chart_transient.shape[1:]} "
                    f"!= expected {transient.shape[2:]}"
                )
            n_tr = min(usable, int(chart_transient.shape[0]))
            if n_tr > 0:
                transient[idx, :n_tr] = chart_transient[:n_tr]
        chart_struct_bar = getattr(chart, "struct_bar", None)
        if struct_bar is not None and chart_struct_bar is not None and usable > 0:
            if chart_struct_bar.ndim != 2 or int(chart_struct_bar.shape[1]) != int(
                struct_bar.shape[2]
            ):
                raise ValueError(
                    f"Mismatched struct_bar shape {chart_struct_bar.shape} "
                    f"!= expected (T, {struct_bar.shape[2]})"
                )
            n_sb = min(usable, int(chart_struct_bar.shape[0]))
            if n_sb > 0:
                struct_bar[idx, :n_sb] = chart_struct_bar[:n_sb]
        if hold_slots is not None and usable > 0:
            if chart.hold_start_slots is not None:
                hold_slots[idx, :usable, :, 0] = chart.hold_start_slots[:usable]
            if chart.hold_end_slots is not None:
                hold_slots[idx, :usable, :, 1] = chart.hold_end_slots[:usable]
            if include_hold_context_targets:
                active_hold = getattr(chart, "active_hold_slots", None)
                if active_hold is not None:
                    hold_slots[idx, :usable, :, 2] = active_hold[:usable]
                jump = getattr(chart, "jump_slots", None)
                if jump is not None:
                    hold_slots[idx, :usable, :, 3] = jump[:usable]
        if subslot_offsets is not None and usable > 0:
            subslot_offsets[idx, :usable] = compute_subslot_offset_targets(
                chart, usable_beats=usable
            )
        if hold_dur_targets is not None and usable > 0:
            chart_hdur = getattr(chart, "hold_dur_slots", None)
            if chart_hdur is not None and int(chart_hdur.shape[0]) > 0:
                n_hd = min(usable, int(chart_hdur.shape[0]))
                hold_dur_targets[idx, :n_hd] = chart_hdur[:n_hd]
        if (
            teacher_arr is not None
            and teacher_mask is not None
            and teacher_probs is not None
            and usable > 0
        ):
            t_prob = teacher_probs[idx]
            if t_prob is not None:
                n_t = min(usable, int(t_prob.shape[0]))
                if n_t > 0:
                    teacher_arr[idx, :n_t] = t_prob[:n_t]
                    teacher_mask[idx, :n_t] = 1.0

    for fut in audio_copy_futs:
        fut.result()

    inputs: dict[str, np.ndarray] = {
        "audio": audio,
        "bpm": bpm,
        "difficulty": difficulty,
        "song_progress": song_progress,
        "beat_mask": mask,
    }
    if beat_act is not None:
        inputs["beat_act"] = beat_act
    if transient is not None:
        inputs["transient"] = transient
    if struct_bar is not None:
        inputs["struct_bar"] = struct_bar
    if hold_dur_targets is not None:
        inputs["_hold_dur_targets"] = hold_dur_targets
    if subslot_offsets is not None:
        inputs["_subslot_offsets"] = subslot_offsets
    if teacher_arr is not None and teacher_mask is not None:
        inputs["_teacher_probs"] = teacher_arr
        inputs["_teacher_mask"] = teacher_mask
    if hold_slots is not None:
        return inputs, slots, mask, hold_slots
    return inputs, slots, mask


def pack_chart(
    chart: ddcl_datasets.DdclChart,
    *,
    max_beats: int,
    difficulty_source: str = constants.DIFFICULTY_SOURCE_METER,
    include_hold_targets: bool = False,
    include_hold_context_targets: bool = False,
    include_subslot_offsets: bool = False,
    include_hold_dur_targets: bool = False,
    pad_buckets: Sequence[int] | None = None,
    pad_align: int = constants.CHUNK_ALIGN,
    padded_beats: int | None = None,
) -> tuple[Any, ...]:
    """Pad one chart to a ``pad_align``-beat multiple (or static bucket length).

    Preserves ``chart.beat_audio.dtype`` (e.g. ``float16`` when cached as
    float16) to avoid redundant CPU float32 upcasts.

    Args:
        chart: Loaded DDCL beat-grid chart.
        max_beats: Length cap.
        difficulty_source: Scalar conditioning signal (``"meter"`` or
            ``"density"`` for mean steps per beat).
        include_hold_targets: When True, append a ``(1, padded, 48, 2)``
            binary tensor containing ``[hold_start_slots, hold_end_slots]``.
        include_hold_context_targets: When True, emit 4-channel
            ``[hold_start, hold_end, active_hold, jump]`` ``hold_slots``.
        include_subslot_offsets: When True, store continuous sub-slot offset
            targets ``(1, padded, 48)`` under ``inputs["_subslot_offsets"]``.
        pad_buckets: Optional static pad bucket lengths.
        pad_align: Positive beat multiple when ``pad_buckets`` is omitted.
        padded_beats: Optional explicit padded length override.

    Returns:
        ``(inputs, slots, beat_mask)`` (or ``(inputs, slots, beat_mask,
        hold_slots)`` when ``include_hold_targets=True`` or
        ``include_hold_context_targets=True``) with a leading batch axis of 1.

    Raises:
        ValueError: If ``difficulty_source`` is unsupported.
    """
    return pack_charts_numpy(
        [chart],
        max_beats=max_beats,
        padded_beats=padded_beats,
        pad_buckets=pad_buckets,
        pad_align=pad_align,
        difficulty_source=difficulty_source,
        include_hold_targets=include_hold_targets,
        include_hold_context_targets=include_hold_context_targets,
        include_subslot_offsets=include_subslot_offsets,
        include_hold_dur_targets=include_hold_dur_targets,
    )


def sample_weight(mask: np.ndarray) -> np.ndarray:
    """Broadcast the beat mask across the 48-slot grid weights.

    Args:
        mask: ``(batch, beats)`` 1 on real beats.

    Returns:
        ``(batch, beats, 48)`` sample weights.
    """
    grid = np.ones((constants.N_SLOTS,), dtype=np.float32) * constants.GRID_WEIGHT_MICRO
    for index in constants.INDICES_16TH:
        grid[index] = constants.GRID_WEIGHT_16TH
    for index in constants.INDICES_24TH:
        grid[index] = constants.GRID_WEIGHT_24TH
    for index in constants.INDICES_32ND:
        grid[index] = 1.0
    return mask[..., None] * grid[None, None, :]


def pack_charts_tensors(
    charts: Sequence[ddcl_datasets.DdclChart],
    *,
    max_beats: int,
    padded_beats: int | None = None,
    pad_buckets: Sequence[int] | None = None,
    pad_align: int = constants.CHUNK_ALIGN,
    difficulty_source: str = constants.DIFFICULTY_SOURCE_METER,
    include_hold_targets: bool = False,
    include_hold_context_targets: bool = False,
    include_subslot_offsets: bool = False,
    include_hold_dur_targets: bool = False,
    teacher_probs: Sequence[np.ndarray | None] | None = None,
    audio_buffer: np.ndarray | torch.Tensor | None = None,
    copy_executor: concurrent.futures.ThreadPoolExecutor | None = None,
) -> tuple[Any, ...]:
    """Pack one or more charts into PyTorch tensors with leading batch axis ``B``.

    Preserves ``chart.beat_audio.dtype`` (e.g. ``float16`` when cached as
    float16) for ``inputs["audio"]`` while storing conditioning/target/mask
    tensors as ``float32``.

    Args:
        charts: Non-empty sequence of loaded DDCL beat-grid charts.
        max_beats: Length cap.
        padded_beats: Optional explicit padded length override.
        pad_buckets: Optional static pad bucket lengths.
        pad_align: Positive beat multiple when ``pad_buckets`` is omitted.
        difficulty_source: Scalar conditioning signal (``"meter"`` or
            ``"density"``).
        include_hold_targets: When True, include ``hold_slots`` as 4th element.
        include_hold_context_targets: When True, emit 4-channel
            ``[hold_start, hold_end, active_hold, jump]`` ``hold_slots``.
        include_subslot_offsets: When True, store continuous sub-slot offset
            targets ``(B, T, 48)`` under ``inputs["_subslot_offsets"]``.
        teacher_probs: Optional per-chart teacher slot probabilities aligned
            with ``charts``.

    Returns:
        ``(inputs, slots, beat_mask)`` (or 4-tuple with ``hold_slots``) as
        :class:`torch.Tensor` objects.
    """
    audio_tensor_buf: torch.Tensor | None = None
    audio_np_buf: np.ndarray | None = None
    if isinstance(audio_buffer, torch.Tensor):
        if audio_buffer.device.type == "cpu" and audio_buffer.is_contiguous():
            audio_tensor_buf = audio_buffer.view(torch.uint8).reshape(-1)
            audio_np_buf = audio_tensor_buf.numpy()
    elif audio_buffer is not None:
        audio_np_buf = audio_buffer
    packed = pack_charts_numpy(
        charts,
        max_beats=max_beats,
        padded_beats=padded_beats,
        pad_buckets=pad_buckets,
        pad_align=pad_align,
        difficulty_source=difficulty_source,
        include_hold_targets=include_hold_targets,
        include_hold_context_targets=include_hold_context_targets,
        include_subslot_offsets=include_subslot_offsets,
        include_hold_dur_targets=include_hold_dur_targets,
        teacher_probs=teacher_probs,
        audio_buffer=audio_np_buf,
        copy_executor=copy_executor,
    )
    inputs_np = packed[0]
    inputs_t: dict[str, torch.Tensor] = {}
    for key, val in inputs_np.items():
        if (
            key == "audio"
            and audio_tensor_buf is not None
            and audio_tensor_buf.numel() >= val.nbytes
            and val.nbytes > 0
        ):
            t_dtype = torch.from_numpy(np.empty(0, dtype=val.dtype)).dtype
            inputs_t[key] = (
                audio_tensor_buf[: val.nbytes].view(t_dtype).view(tuple(val.shape))
            )
        else:
            inputs_t[key] = torch.from_numpy(val)
    if include_hold_targets or include_hold_context_targets:
        return (
            inputs_t,
            torch.from_numpy(packed[1]),
            torch.from_numpy(packed[2]),
            torch.from_numpy(packed[3]),
        )
    return inputs_t, torch.from_numpy(packed[1]), torch.from_numpy(packed[2])


def pack_chart_tensors(
    chart: ddcl_datasets.DdclChart,
    *,
    max_beats: int,
    difficulty_source: str = constants.DIFFICULTY_SOURCE_METER,
    include_hold_targets: bool = False,
    include_hold_context_targets: bool = False,
    include_subslot_offsets: bool = False,
    include_hold_dur_targets: bool = False,
    pad_buckets: Sequence[int] | None = None,
    pad_align: int = constants.CHUNK_ALIGN,
    padded_beats: int | None = None,
    teacher_probs: np.ndarray | None = None,
) -> tuple[Any, ...]:
    """Pack one chart into PyTorch tensors with leading batch axis 1.

    Preserves ``chart.beat_audio.dtype`` (e.g. ``float16`` when cached as
    float16) for ``inputs["audio"]`` while storing conditioning/target/mask
    tensors as ``float32``.

    Args:
        chart: Loaded DDCL beat-grid chart.
        max_beats: Length cap.
        difficulty_source: Scalar conditioning signal (``"meter"`` or
            ``"density"``).
        include_hold_targets: When True, include ``hold_slots`` as 4th element.
        include_hold_context_targets: When True, emit 4-channel
            ``[hold_start, hold_end, active_hold, jump]`` ``hold_slots``.
        include_subslot_offsets: When True, store continuous sub-slot offset
            targets ``(1, T, 48)`` under ``inputs["_subslot_offsets"]``.
        pad_buckets: Optional static pad bucket lengths.
        pad_align: Positive beat multiple when ``pad_buckets`` is omitted.
        padded_beats: Optional explicit padded length override.
        teacher_probs: Optional cached teacher probabilities for ``chart``.

    Returns:
        ``(inputs, slots, beat_mask)`` (or 4-tuple with ``hold_slots``) as
        :class:`torch.Tensor` objects.
    """
    return pack_charts_tensors(
        [chart],
        max_beats=max_beats,
        padded_beats=padded_beats,
        pad_buckets=pad_buckets,
        pad_align=pad_align,
        difficulty_source=difficulty_source,
        include_hold_targets=include_hold_targets,
        include_hold_context_targets=include_hold_context_targets,
        include_subslot_offsets=include_subslot_offsets,
        include_hold_dur_targets=include_hold_dur_targets,
        teacher_probs=[teacher_probs] if teacher_probs is not None else None,
    )
