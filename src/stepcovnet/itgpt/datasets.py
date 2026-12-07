"""Pure NumPy/PyTorch dataset helpers for ITGPT placement."""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import os
import pathlib
import re
import threading
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import numpy as np
import torch
from torch.utils import data

from stepcovnet import slot48_eval
from stepcovnet.dataset_prep import training_index
from stepcovnet.ddcl import config as ddcl_config
from stepcovnet.ddcl import constants as ddcl_constants
from stepcovnet.ddcl import datasets as ddcl_datasets
from stepcovnet.ddcl import features as ddcl_features
from stepcovnet.ddcl import slots as ddcl_slots
from stepcovnet.itgpt import config, constants

TPU_STATIC_PAD_BUCKETS: tuple[int, ...] = (384, 512, 1024, 1536, 2048)
corrupt_chart_audio = slot48_eval.corrupt_chart_audio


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
) -> int:
    """Return the padded beat count (multiple of 64, capped at ``max_beats``).

    When ``pad_buckets`` is provided (e.g. static TPU compilation buckets),
    snaps ``min(n_beats, max_beats)`` up to the smallest bucket ``>= usable``
    (or the largest bucket if ``usable`` exceeds all buckets).

    Args:
        n_beats: True integer-beat count.
        max_beats: Inclusive cap (already a multiple of 64 in configs).
        pad_buckets: Optional sorted/unsorted static bucket lengths.

    Returns:
        Padded length.
    """
    usable = min(int(n_beats), int(max_beats))
    if pad_buckets:
        sorted_buckets = sorted(int(b) for b in pad_buckets if int(b) > 0)
        for bucket in sorted_buckets:
            if bucket >= usable:
                return bucket
        if sorted_buckets:
            return sorted_buckets[-1]
    aligned = (
        (usable + constants.CHUNK_ALIGN - 1)
        // constants.CHUNK_ALIGN
        * constants.CHUNK_ALIGN
    )
    return max(constants.CHUNK_ALIGN, aligned)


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
    beats = ddcl_slots.times_to_beats_array(
        chart.gt_times_sec,
        chart.offset_sec,
        timing,
    )
    counts = np.zeros((usable, n_slots), dtype=np.float32)
    for beat in beats:
        beat_f = float(beat)
        beat_idx = int(np.floor(beat_f + 1e-9))
        if beat_idx < 0 or beat_idx >= usable:
            continue
        slot_idx = ddcl_slots.slot_index(beat_f, n_slots=n_slots)
        if chart.slots[beat_idx, slot_idx] <= 0.5:
            continue
        pos_in_slots = beat_f * float(n_slots)
        round_slot = float(np.round(pos_in_slots))
        residual = float(np.clip(pos_in_slots - round_slot, -0.5, 0.5))
        offsets[beat_idx, slot_idx] += residual
        counts[beat_idx, slot_idx] += 1.0
    nonzero = counts > 0.0
    offsets[nonzero] /= counts[nonzero]
    return offsets


def _pack_charts_numpy(
    charts: Sequence[ddcl_datasets.DdclChart],
    *,
    max_beats: int,
    padded_beats: int | None = None,
    pad_buckets: Sequence[int] | None = None,
    difficulty_source: str = constants.DIFFICULTY_SOURCE_METER,
    include_hold_targets: bool = False,
    include_subslot_offsets: bool = False,
    teacher_probs: Sequence[np.ndarray | None] | None = None,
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
            pad_length(chart.n_beats, max_beats, pad_buckets=pad_buckets)
            for chart in charts
        )
    )
    beat_audios = [chart.beat_audio for chart in charts]
    audio_dtype = beat_audios[0].dtype
    audio = np.zeros(
        (batch_size, padded) + beat_audios[0].shape[1:],
        dtype=audio_dtype,
    )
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

    hold_slots: np.ndarray | None = (
        np.zeros((batch_size, padded, constants.N_SLOTS, 2), dtype=np.float32)
        if include_hold_targets
        else None
    )
    subslot_offsets: np.ndarray | None = (
        np.zeros((batch_size, padded, constants.N_SLOTS), dtype=np.float32)
        if include_subslot_offsets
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

    for idx, (chart, beat_audio) in enumerate(zip(charts, beat_audios, strict=True)):
        usable = min(chart.n_beats, padded)
        if usable > 0:
            audio[idx, :usable] = beat_audio[:usable]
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
        if hold_slots is not None and usable > 0:
            if chart.hold_start_slots is not None:
                hold_slots[idx, :usable, :, 0] = chart.hold_start_slots[:usable]
            if chart.hold_end_slots is not None:
                hold_slots[idx, :usable, :, 1] = chart.hold_end_slots[:usable]
        if subslot_offsets is not None and usable > 0:
            subslot_offsets[idx, :usable] = compute_subslot_offset_targets(
                chart, usable_beats=usable
            )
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
    include_subslot_offsets: bool = False,
    pad_buckets: Sequence[int] | None = None,
    padded_beats: int | None = None,
) -> tuple[Any, ...]:
    """Pad one chart to a 64-beat multiple (or static bucket length).

    Preserves ``chart.beat_audio.dtype`` (e.g. ``float16`` when cached as
    float16) to avoid redundant CPU float32 upcasts.

    Args:
        chart: Loaded DDCL beat-grid chart.
        max_beats: Length cap.
        difficulty_source: Scalar conditioning signal (``"meter"`` or
            ``"density"`` for mean steps per beat).
        include_hold_targets: When True, append a ``(1, padded, 48, 2)``
            binary tensor containing ``[hold_start_slots, hold_end_slots]``.
        include_subslot_offsets: When True, store continuous sub-slot offset
            targets ``(1, padded, 48)`` under ``inputs["_subslot_offsets"]``.
        pad_buckets: Optional static pad bucket lengths.
        padded_beats: Optional explicit padded length override.

    Returns:
        ``(inputs, slots, beat_mask)`` (or ``(inputs, slots, beat_mask,
        hold_slots)`` when ``include_hold_targets=True``) with a leading batch
        axis of 1.

    Raises:
        ValueError: If ``difficulty_source`` is unsupported.
    """
    return _pack_charts_numpy(
        [chart],
        max_beats=max_beats,
        padded_beats=padded_beats,
        pad_buckets=pad_buckets,
        difficulty_source=difficulty_source,
        include_hold_targets=include_hold_targets,
        include_subslot_offsets=include_subslot_offsets,
    )


def _load_transient_or_spectral48_array(
    audio_path: str | pathlib.Path,
    cache_suffix: str,
) -> np.ndarray:
    """Load precomputed 24-frame transient or 48-slot spectral sidecar features.

    Args:
        audio_path: Song audio path used to resolve sibling sidecar filename.
        cache_suffix: Sibling ``.npy`` suffix (e.g. ``.transient_24f.npy`` or
            ``.spectral48.npy``).

    Returns:
        Array of shape ``(n_beats, 24, 32)`` or ``(n_beats, 48, 32)``.

    Raises:
        FileNotFoundError: If the sidecar cache file does not exist.
        ValueError: If the loaded array does not match ``(n_beats, 24|48, 32)``.
    """
    sidecar_path = pathlib.Path(audio_path).with_suffix(cache_suffix)
    if not sidecar_path.is_file():
        raise FileNotFoundError(
            f"Transient/spectral sidecar file not found: {sidecar_path} "
            "(run scripts/extract_transient_features.py or "
            "scripts/extract_beat_sync_48slot_features.py first)"
        )
    arr = np.load(sidecar_path, allow_pickle=False)
    valid_frames = (ddcl_constants.TRANSIENT_FRAMES_PER_BEAT, constants.N_SLOTS)
    if (
        arr.ndim != 3
        or arr.shape[1] not in valid_frames
        or arr.shape[2] != ddcl_constants.TRANSIENT_FEATURE_DIM
    ):
        raise ValueError(
            f"Transient/spectral sidecar {sidecar_path} expected shape "
            f"(n_beats, 24|48, {ddcl_constants.TRANSIENT_FEATURE_DIM}), "
            f"got {arr.shape}"
        )
    return arr


def _dual_ssl_ssd_cache_path(
    cache_dir: pathlib.Path,
    *,
    song_key: str,
    primary_path: pathlib.Path,
    secondary_path: pathlib.Path,
    n_frames: int,
    mert_cache_dtype: str,
    beat_times: np.ndarray,
    preserve_primary_layers: bool = False,
) -> pathlib.Path | None:
    """Build collision-safe local-SSD ``.npy`` path for fused Dual-SSL beats."""
    try:
        p_stat = primary_path.stat()
        s_stat = secondary_path.stat()
    except OSError:
        return None
    beat_arr = np.ascontiguousarray(beat_times, dtype=np.float64)
    stream_hash = hashlib.sha256(beat_arr.tobytes()).hexdigest()[:16]
    n_beats = max(0, int(beat_arr.size) - 1)
    packed_tag = "|packed" if preserve_primary_layers else ""
    raw_key = (
        f"{primary_path.resolve(strict=False)}|{p_stat.st_mtime_ns}|{p_stat.st_size}|"
        f"{secondary_path.resolve(strict=False)}|{s_stat.st_mtime_ns}|{s_stat.st_size}|"
        f"{n_beats}|{mert_cache_dtype}|{int(n_frames)}|{stream_hash}{packed_tag}"
    )
    digest = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:16]
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", song_key).strip("_")[:64] or "song"
    return cache_dir / f"{slug}_dual_{digest}.npy"


def _make_lazy_dual_ssl_loader(
    *,
    cache: ddcl_datasets.LazyMertBeatCache,
    song_key: str,
    audio_key: str,
    beat_times: np.ndarray,
    n_frames: int,
    primary_cache_suffix: str,
    secondary_cache_suffix: str,
    mert_cache_dtype: str,
    beat_cache_dir: pathlib.Path | None,
    preserve_primary_layers: bool = False,
) -> Callable[[int], np.ndarray]:
    """Build a per-song lazy Dual-SSL loader backed by LRU + optional local SSD."""
    primary_path = pathlib.Path(audio_key).with_suffix(primary_cache_suffix)
    secondary_path = pathlib.Path(audio_key).with_suffix(secondary_cache_suffix)
    ssd_path = (
        _dual_ssl_ssd_cache_path(
            beat_cache_dir,
            song_key=song_key,
            primary_path=primary_path,
            secondary_path=secondary_path,
            n_frames=n_frames,
            mert_cache_dtype=mert_cache_dtype,
            beat_times=beat_times,
            preserve_primary_layers=preserve_primary_layers,
        )
        if beat_cache_dir is not None
        else None
    )
    expected_beats = max(0, int(beat_times.size) - 1)
    expected_dtype = (
        np.float16
        if mert_cache_dtype == ddcl_constants.MERT_CACHE_DTYPE_FLOAT16
        else np.float32
    )

    def _load_full_song() -> np.ndarray:
        if ssd_path is not None and ssd_path.is_file():
            try:
                cached = np.load(ssd_path, mmap_mode="r")
                if (
                    cached.ndim >= 3
                    and cached.shape[0] >= expected_beats
                    and cached.shape[1] == n_frames
                    and cached.dtype == expected_dtype
                ):
                    return cached
            except (OSError, ValueError):
                pass
        prim_spec, sec_spec = ddcl_features.load_dual_ssl_features(
            audio_key,
            primary_cache_suffix=primary_cache_suffix,
            secondary_cache_suffix=secondary_cache_suffix,
            mmap=True,
        )
        tensor = ddcl_features.beats_to_dual_ssl_tensor(
            prim_spec,
            sec_spec,
            beat_times,
            n_frames=n_frames,
            out_dtype=expected_dtype,
            preserve_primary_layers=preserve_primary_layers,
        )
        if ssd_path is not None:
            tmp_path: pathlib.Path | None = None
            try:
                ssd_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = ssd_path.with_name(
                    f".{ssd_path.name}.{os.getpid()}.{threading.get_ident()}.tmp.npy"
                )
                with tmp_path.open("wb") as handle:
                    np.save(handle, tensor)
                tmp_path.replace(ssd_path)
                try:
                    return np.load(ssd_path, mmap_mode="r")
                except (OSError, ValueError):
                    pass
            except OSError:
                if tmp_path is not None:
                    with contextlib.suppress(OSError):
                        tmp_path.unlink(missing_ok=True)
        return tensor

    def _load_prefix(n_beats: int) -> np.ndarray:
        return cache.get_or_load(song_key, _load_full_song)[:n_beats]

    return _load_prefix


def resolve_secondary_feature_dim(
    charts: Sequence[ddcl_datasets.DdclChart],
    dataset_config: config.ItgptDatasetConfig,
) -> int:
    """Return secondary SSL feature width attached to Dual-SSL charts, else 0."""
    if not dataset_config.secondary_mert_cache_suffix or not charts:
        return 0
    return int(getattr(charts[0], "_secondary_feature_dim", 0))


def _resolve_dual_ssl_dims(
    *,
    prim_dim: int,
    prim_layers: int,
    sec_dim: int,
    sec_layers: int,
    preserve_primary_layers: bool,
) -> tuple[int, int]:
    """Return effective ``(feature_dim, n_mert_layers)`` for Dual-SSL charts."""
    keep_layers = prim_layers > 1 and (
        preserve_primary_layers or sec_layers == prim_layers
    )
    return prim_dim + sec_dim, (prim_layers if keep_layers else 1)


def resolve_ssl_feature_layout(
    charts: Sequence[ddcl_datasets.DdclChart],
    dataset_config: config.ItgptDatasetConfig,
) -> tuple[int, int, int]:
    """Resolve ``(feature_dim, n_mert_layers, secondary_feature_dim)`` for charts.

    Args:
        charts: Loaded split charts.
        dataset_config: ITGPT dataset configuration.

    Returns:
        Tuple ``(feature_dim, n_mert_layers, secondary_feature_dim)``.
    """
    if not charts:
        return ddcl_constants.MERT_FEATURE_DIM, 1, 0
    sec_dim = resolve_secondary_feature_dim(charts, dataset_config)
    attr_dim = getattr(charts[0], "_ssl_feature_dim", None)
    attr_layers = getattr(charts[0], "_primary_n_mert_layers", None)
    if attr_dim is not None and attr_layers is not None:
        return int(attr_dim), int(attr_layers), sec_dim
    beat_shape = charts[0].beat_audio.shape
    feature_dim = int(beat_shape[-1])
    n_mert_layers = int(beat_shape[-2]) if len(beat_shape) == 4 else 1
    return feature_dim, n_mert_layers, sec_dim


def load_split_charts(
    dataset_config: config.ItgptDatasetConfig,
    split: str,
) -> list[ddcl_datasets.DdclChart]:
    """Load charts via the pure-NumPy DDCL beat-grid loader (log-mel or MERT/Dual-SSL).

    Supports both 24-frame (``*.transient_24f.npy``) and 48-slot
    (``*.spectral48.npy``) sidecars when ``transient_cache_suffix`` is set,
    plus Dual-SSL early fusion when ``secondary_mert_cache_suffix`` is set.

    Args:
        dataset_config: ITGPT dataset config.
        split: ``train`` or ``val``.

    Returns:
        Loaded charts.

    Raises:
        RuntimeError: If loaded chart count diverges from split manifest rows.
    """
    ddcl_dataset = ddcl_config.DdclDatasetConfig(
        training_index_path=dataset_config.training_index_path,
        data_root=dataset_config.data_root,
        extra_sources=[list(pair) for pair in dataset_config.extra_sources],
        include_bundles=list(dataset_config.include_bundles),
        exclude_bundles=list(dataset_config.exclude_bundles),
        exclude_difficulties=list(dataset_config.exclude_difficulties),
        batch_size=1,
        memlen=0,
        max_train_songs=dataset_config.max_train_songs,
        max_val_songs=dataset_config.max_val_songs,
        cache_features=dataset_config.cache_features,
        exclude_normalized_ids=list(dataset_config.exclude_normalized_ids),
        audio_feature_type=dataset_config.audio_feature_type,
        n_frames_per_beat=dataset_config.n_frames_per_beat,
        mert_cache_suffix=dataset_config.mert_cache_suffix,
        lazy_mert_cache_size=dataset_config.lazy_mert_cache_size,
        mert_cache_dtype=dataset_config.mert_cache_dtype,
        use_beat_this_activations=dataset_config.use_beat_this_activations,
        beat_this_cache_suffix=dataset_config.beat_this_cache_suffix,
        transient_cache_suffix=dataset_config.transient_cache_suffix,
    )
    has_transient = bool(dataset_config.transient_cache_suffix)
    has_secondary = bool(dataset_config.secondary_mert_cache_suffix)
    if not has_transient and not has_secondary:
        return ddcl_datasets.load_split_charts(ddcl_dataset, split)

    ddcl_base = dataclasses.replace(ddcl_dataset, transient_cache_suffix="")
    charts = ddcl_datasets.load_split_charts(ddcl_base, split)
    sources = ddcl_datasets.list_split_sources(ddcl_dataset, split)

    use_lazy_dual = bool(
        has_secondary
        and dataset_config.audio_feature_type == ddcl_constants.AUDIO_FEATURE_MERT
        and dataset_config.lazy_mert_cache_size > 0
    )
    beat_cache_dir = (
        ddcl_datasets.resolve_beat_mert_cache_dir() if use_lazy_dual else None
    )
    effective_lazy_size = (
        ddcl_datasets.effective_lazy_cache_size(
            dataset_config.lazy_mert_cache_size,
            has_ssd_cache=(beat_cache_dir is not None),
        )
        if use_lazy_dual
        else 0
    )
    dual_lazy_cache = (
        ddcl_datasets.LazyMertBeatCache(effective_lazy_size) if use_lazy_dual else None
    )
    target_np_dtype = (
        np.float16
        if dataset_config.mert_cache_dtype == ddcl_constants.MERT_CACHE_DTYPE_FLOAT16
        else np.float32
    )

    chart_idx = 0
    for src_idx, (data_root, entries) in enumerate(sources):
        grouped: dict[str, list[training_index.TrainingIndexEntry]] = {}
        song_order: list[str] = []
        for entry in entries:
            key = training_index.song_key(entry.normalized_bundle, entry.normalized_id)
            if key not in grouped:
                grouped[key] = []
                song_order.append(key)
            grouped[key].append(entry)
        for song_key in song_order:
            group = grouped[song_key]
            audio_key = pathlib.Path(data_root) / group[0].audio_relpath
            if chart_idx + len(group) > len(charts):
                raise RuntimeError(
                    "Loaded chart count mismatch while attaching Dual-SSL / transient sidecars"
                )
            group_charts = charts[chart_idx : chart_idx + len(group)]

            if has_transient:
                shared_tr = _load_transient_or_spectral48_array(
                    audio_key, dataset_config.transient_cache_suffix
                )
                shared_tr.setflags(write=False)
                for c in group_charts:
                    c.transient_features = ddcl_datasets._slice_or_pad_transient(
                        shared_tr, c.n_beats
                    )

            if has_secondary:
                timing_subgroups: dict[
                    tuple[float, tuple[object, ...]], list[ddcl_datasets.DdclChart]
                ] = {}
                for c in group_charts:
                    segs_key = tuple(
                        (type(seg).__name__, tuple(sorted(vars(seg).items())))
                        for seg in c.effective_timing_segments
                    )
                    t_key = (round(float(c.offset_sec), 6), segs_key)
                    timing_subgroups.setdefault(t_key, []).append(c)

                if use_lazy_dual and dual_lazy_cache is not None:
                    prim_shape, sec_shape = ddcl_features.validate_dual_ssl_features(
                        audio_key,
                        primary_cache_suffix=dataset_config.mert_cache_suffix,
                        secondary_cache_suffix=dataset_config.secondary_mert_cache_suffix,
                    )
                    sec_dim = int(sec_shape[-1])
                    eff_feature_dim, eff_layers = _resolve_dual_ssl_dims(
                        prim_dim=int(prim_shape[-1]),
                        prim_layers=int(prim_shape[1]) if len(prim_shape) == 3 else 1,
                        sec_dim=sec_dim,
                        sec_layers=int(sec_shape[1]) if len(sec_shape) == 3 else 1,
                        preserve_primary_layers=dataset_config.preserve_primary_layers,
                    )
                    for sub_idx, sub_charts in enumerate(timing_subgroups.values()):
                        max_n_beats = max((c.n_beats for c in sub_charts), default=0)
                        sub_beat_times = (
                            ddcl_slots.beat_times_sec(
                                max_n_beats,
                                sub_charts[0].offset_sec,
                                sub_charts[0].effective_timing_segments,
                            )
                            if max_n_beats > 0
                            else None
                        )
                        dual_loader = (
                            _make_lazy_dual_ssl_loader(
                                cache=dual_lazy_cache,
                                song_key=f"{src_idx}:{song_key}#t{sub_idx}",
                                audio_key=str(audio_key),
                                beat_times=sub_beat_times,
                                n_frames=dataset_config.n_frames_per_beat,
                                primary_cache_suffix=dataset_config.mert_cache_suffix,
                                secondary_cache_suffix=dataset_config.secondary_mert_cache_suffix,
                                mert_cache_dtype=dataset_config.mert_cache_dtype,
                                beat_cache_dir=beat_cache_dir,
                                preserve_primary_layers=dataset_config.preserve_primary_layers,
                            )
                            if sub_beat_times is not None
                            else None
                        )
                        for c in sub_charts:
                            if dual_loader is not None:
                                c.beat_audio = np.empty(0, dtype=target_np_dtype)
                                c._beat_audio_loader = (
                                    lambda _fn=dual_loader, _nb=c.n_beats: _fn(_nb)
                                )
                            c._secondary_feature_dim = sec_dim  # type: ignore[attr-defined]
                            c._primary_n_mert_layers = eff_layers  # type: ignore[attr-defined]
                            c._ssl_feature_dim = eff_feature_dim  # type: ignore[attr-defined]
                else:
                    sec_spec = ddcl_features.load_mert_features(
                        audio_key,
                        cache_suffix=dataset_config.secondary_mert_cache_suffix,
                    )
                    sec_dim = int(sec_spec.shape[-1])
                    sec_layers = int(sec_spec.shape[1]) if sec_spec.ndim == 3 else 1
                    for sub_charts in timing_subgroups.values():
                        max_n_beats = max((c.n_beats for c in sub_charts), default=0)
                        sub_sec_beats = (
                            ddcl_features.beats_to_mert_tensor(
                                sec_spec,
                                ddcl_slots.beat_times_sec(
                                    max_n_beats,
                                    sub_charts[0].offset_sec,
                                    sub_charts[0].effective_timing_segments,
                                ),
                                n_frames=dataset_config.n_frames_per_beat,
                            )
                            if max_n_beats > 0
                            else None
                        )
                        shared_fused: np.ndarray | None = None
                        if sub_sec_beats is not None and sub_charts:
                            longest = max(sub_charts, key=lambda item: item.n_beats)
                            if longest.beat_audio.shape[0] == sub_sec_beats.shape[0]:
                                shared_fused = ddcl_features.fuse_beat_ssl_tensors(
                                    longest.beat_audio,
                                    sub_sec_beats,
                                    dtype=target_np_dtype,
                                    preserve_primary_layers=dataset_config.preserve_primary_layers,
                                )
                                shared_fused.setflags(write=False)
                        for c in sub_charts:
                            prim_shape_c = c.beat_audio.shape
                            eff_feature_dim, eff_layers = _resolve_dual_ssl_dims(
                                prim_dim=int(prim_shape_c[-1]),
                                prim_layers=(
                                    int(prim_shape_c[-2])
                                    if len(prim_shape_c) == 4
                                    else 1
                                ),
                                sec_dim=sec_dim,
                                sec_layers=sec_layers,
                                preserve_primary_layers=dataset_config.preserve_primary_layers,
                            )
                            if (
                                shared_fused is not None
                                and shared_fused.shape[0] >= c.n_beats
                            ):
                                c.beat_audio = shared_fused[: c.n_beats]
                            else:
                                c_times = ddcl_slots.beat_times_sec(
                                    c.n_beats,
                                    c.offset_sec,
                                    c.effective_timing_segments,
                                )
                                sec_beats = ddcl_features.beats_to_mert_tensor(
                                    sec_spec,
                                    c_times,
                                    n_frames=dataset_config.n_frames_per_beat,
                                )
                                fused = ddcl_features.fuse_beat_ssl_tensors(
                                    c.beat_audio,
                                    sec_beats,
                                    dtype=target_np_dtype,
                                    preserve_primary_layers=dataset_config.preserve_primary_layers,
                                )
                                fused.setflags(write=False)
                                c.beat_audio = fused
                            c._secondary_feature_dim = sec_dim  # type: ignore[attr-defined]
                            c._primary_n_mert_layers = eff_layers  # type: ignore[attr-defined]
                            c._ssl_feature_dim = eff_feature_dim  # type: ignore[attr-defined]

            chart_idx += len(group)
    if chart_idx != len(charts):
        raise RuntimeError(
            f"Loaded chart count ({len(charts)}) != split manifest rows ({chart_idx})"
        )
    return charts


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
    difficulty_source: str = constants.DIFFICULTY_SOURCE_METER,
    include_hold_targets: bool = False,
    include_subslot_offsets: bool = False,
    teacher_probs: Sequence[np.ndarray | None] | None = None,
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
        difficulty_source: Scalar conditioning signal (``"meter"`` or
            ``"density"``).
        include_hold_targets: When True, include ``hold_slots`` as 4th element.
        include_subslot_offsets: When True, store continuous sub-slot offset
            targets ``(B, T, 48)`` under ``inputs["_subslot_offsets"]``.
        teacher_probs: Optional per-chart teacher slot probabilities aligned
            with ``charts``.

    Returns:
        ``(inputs, slots, beat_mask)`` (or 4-tuple with ``hold_slots``) as
        :class:`torch.Tensor` objects.
    """
    packed = _pack_charts_numpy(
        charts,
        max_beats=max_beats,
        padded_beats=padded_beats,
        pad_buckets=pad_buckets,
        difficulty_source=difficulty_source,
        include_hold_targets=include_hold_targets,
        include_subslot_offsets=include_subslot_offsets,
        teacher_probs=teacher_probs,
    )
    inputs_np = packed[0]
    inputs_t = {key: torch.from_numpy(val) for key, val in inputs_np.items()}
    if include_hold_targets:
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
    include_subslot_offsets: bool = False,
    pad_buckets: Sequence[int] | None = None,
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
        include_subslot_offsets: When True, store continuous sub-slot offset
            targets ``(1, T, 48)`` under ``inputs["_subslot_offsets"]``.
        pad_buckets: Optional static pad bucket lengths.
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
        difficulty_source=difficulty_source,
        include_hold_targets=include_hold_targets,
        include_subslot_offsets=include_subslot_offsets,
        teacher_probs=[teacher_probs] if teacher_probs is not None else None,
    )


class ItgptRandomChartDataset(data.IterableDataset[tuple[Any, ...]]):
    """Infinite PyTorch iterable dataset sampling padded chart batches per step.

    When ``batch_size == 1``, matches :func:`stepcovnet.itgpt.datasets.batch_generator`
    exactly so each step draws uniformly at random with replacement from
    ``charts``. When ``batch_size > 1``, uses length-bucketing so charts in a
    batch share similar lengths and pads to the batch max multiple of 64 (or
    matching static ``pad_buckets``), capped at ``max_beats``, while keeping
    every chart's marginal sampling probability uniform.

    Args:
        charts: Non-empty list of loaded charts.
        max_beats: Padded beat length cap.
        seed: Base NumPy RNG seed.
        batch_size: Charts per yielded batch (``>= 1``).
        difficulty_source: Scalar conditioning signal (``"meter"`` or
            ``"density"``).
        include_hold_targets: Include ``hold_slots`` 4th tensor per batch.
        include_subslot_offsets: Include ``inputs["_subslot_offsets"]`` targets.
        pad_buckets: Optional static pad bucket lengths (e.g. for TPU).
        teacher_probs_per_chart: Optional sequence aligned with ``charts``
            holding per-chart cached teacher probabilities for Stage-1 KD.
        song_locality_songs: Optional working-set song block size (``> 0``) to
            keep shuffled songs resident in a bounded lazy-MERT cache window
            before advancing to the next block (``0`` disables).

    Raises:
        ValueError: If ``charts`` is empty, ``batch_size < 1``,
            ``song_locality_songs < 0``, ``teacher_probs_per_chart`` length
            mismatches ``charts``, or ``difficulty_source`` is invalid.
    """

    def __init__(
        self,
        charts: list[ddcl_datasets.DdclChart],
        *,
        max_beats: int,
        seed: int,
        batch_size: int = 1,
        difficulty_source: str = constants.DIFFICULTY_SOURCE_METER,
        include_hold_targets: bool = False,
        include_subslot_offsets: bool = False,
        pad_buckets: Sequence[int] | None = None,
        teacher_probs_per_chart: Sequence[np.ndarray | None] | None = None,
        song_locality_songs: int = 0,
    ) -> None:
        super().__init__()
        if not charts:
            raise ValueError("charts must be non-empty")
        if int(batch_size) < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if int(song_locality_songs) < 0:
            raise ValueError(
                f"song_locality_songs must be >= 0, got {song_locality_songs}"
            )
        if difficulty_source not in constants.DIFFICULTY_SOURCES:
            raise ValueError(
                "difficulty_source must be one of "
                f"{constants.DIFFICULTY_SOURCES}, got {difficulty_source!r}"
            )
        if teacher_probs_per_chart is not None and len(teacher_probs_per_chart) != len(
            charts
        ):
            raise ValueError(
                f"teacher_probs_per_chart length ({len(teacher_probs_per_chart)}) "
                f"!= charts length ({len(charts)})"
            )
        self.charts = charts
        self.max_beats = int(max_beats)
        self.seed = int(seed)
        self.batch_size = int(batch_size)
        self.difficulty_source = str(difficulty_source)
        self.include_hold_targets = bool(include_hold_targets)
        self.include_subslot_offsets = bool(include_subslot_offsets)
        self.pad_buckets = tuple(int(b) for b in pad_buckets) if pad_buckets else None
        self.teacher_probs_per_chart = (
            list(teacher_probs_per_chart)
            if teacher_probs_per_chart is not None
            else None
        )
        self.song_locality_songs = int(song_locality_songs)
        self._padded_lengths = [
            pad_length(chart.n_beats, self.max_beats, pad_buckets=self.pad_buckets)
            for chart in self.charts
        ]
        self._buckets: list[list[int]] = []
        self._chart_to_bucket: list[int] = []
        if self.batch_size > 1:
            grouped: dict[int, list[int]] = {}
            for idx, padded_len in enumerate(self._padded_lengths):
                key = (
                    padded_len
                    if self.pad_buckets is not None
                    else (padded_len + 127) // 128
                )
                grouped.setdefault(key, []).append(idx)
            self._chart_to_bucket = [0] * len(self.charts)
            for bucket_id, key in enumerate(sorted(grouped)):
                indices = grouped[key]
                self._buckets.append(indices)
                for idx in indices:
                    self._chart_to_bucket[idx] = bucket_id
        self._song_groups: list[list[int]] = []
        if self.song_locality_songs > 0:
            song_grouped: dict[str, list[int]] = {}
            for idx, chart in enumerate(self.charts):
                song_grouped.setdefault(chart.song_key, []).append(idx)
            self._song_groups = list(song_grouped.values())

    def _pack_indices(
        self,
        indices: Sequence[int],
        *,
        padded_beats: int | None = None,
    ) -> tuple[Any, ...]:
        batch_charts = [self.charts[i] for i in indices]
        t_probs = (
            [self.teacher_probs_per_chart[i] for i in indices]
            if self.teacher_probs_per_chart is not None
            else None
        )
        return pack_charts_tensors(
            batch_charts,
            max_beats=self.max_beats,
            padded_beats=padded_beats,
            difficulty_source=self.difficulty_source,
            include_hold_targets=self.include_hold_targets,
            include_subslot_offsets=self.include_subslot_offsets,
            pad_buckets=self.pad_buckets if padded_beats is None else None,
            teacher_probs=t_probs,
        )

    def _build_locality_block_batches(
        self,
        block_indices: list[int],
        rng: np.random.Generator,
    ) -> list[list[int]]:
        """Build length-bucketed batches inside one song working-set block."""
        if self.batch_size == 1:
            order = rng.permutation(len(block_indices))
            return [[block_indices[int(pos)]] for pos in order]

        block_buckets: dict[int, list[int]] = {}
        for idx in block_indices:
            block_buckets.setdefault(self._chart_to_bucket[idx], []).append(idx)

        batches: list[list[int]] = []
        for bucket_indices in block_buckets.values():
            shuffled = [
                bucket_indices[int(pos)] for pos in rng.permutation(len(bucket_indices))
            ]
            n_full = len(shuffled) // self.batch_size
            for b_idx in range(n_full):
                start = b_idx * self.batch_size
                batches.append(shuffled[start : start + self.batch_size])
            rem = len(shuffled) % self.batch_size
            if rem > 0 and float(rng.random()) < (float(rem) / float(self.batch_size)):
                tail = shuffled[-rem:]
                needed = self.batch_size - rem
                if len(shuffled) >= self.batch_size:
                    pool = shuffled[:-rem]
                    extra = rng.choice(pool, size=needed, replace=False)
                else:
                    extra = rng.choice(shuffled, size=needed, replace=True)
                batches.append(tail + [int(x) for x in extra])

        if not batches:
            largest = max(block_buckets.values(), key=len)
            chosen = rng.choice(largest, size=self.batch_size, replace=True)
            batches.append([int(x) for x in chosen])

        batch_order = rng.permutation(len(batches))
        return [batches[int(pos)] for pos in batch_order]

    def _iter_song_locality(
        self,
        rng: np.random.Generator,
    ) -> Iterator[tuple[Any, ...]]:
        """Yield batches grouped by shuffled song working-set blocks."""
        n_songs = len(self._song_groups)
        block_size = min(self.song_locality_songs, n_songs)
        n_blocks = max(1, (n_songs + block_size - 1) // block_size)
        while True:
            song_perm = rng.permutation(n_songs)
            for block_song_ids in np.array_split(song_perm, n_blocks):
                block_indices = [
                    idx for sid in block_song_ids for idx in self._song_groups[int(sid)]
                ]
                for indices in self._build_locality_block_batches(block_indices, rng):
                    if self.batch_size == 1:
                        yield self._pack_indices(indices)
                    else:
                        batch_padded = max(self._padded_lengths[i] for i in indices)
                        yield self._pack_indices(indices, padded_beats=batch_padded)

    def __iter__(self) -> Iterator[tuple[Any, ...]]:
        """Yield packed chart batches indefinitely.

        Yields:
            Packed ``(inputs_dict, slots_tensor, beat_mask_tensor[, hold_slots])``.
        """
        worker_info = torch.utils.data.get_worker_info()
        worker_offset = 0 if worker_info is None else int(worker_info.id) + 1
        rng = np.random.default_rng(self.seed + worker_offset * 100003)
        if self.song_locality_songs > 0:
            yield from self._iter_song_locality(rng)
            return
        n_charts = len(self.charts)
        if self.batch_size == 1:
            while True:
                chart_idx = int(rng.integers(0, n_charts))
                yield self._pack_indices([chart_idx])
        while True:
            anchor = int(rng.integers(0, n_charts))
            bucket = self._buckets[self._chart_to_bucket[anchor]]
            other_offsets = rng.integers(0, len(bucket), size=self.batch_size - 1)
            indices = [anchor, *(bucket[int(offset)] for offset in other_offsets)]
            batch_padded = max(self._padded_lengths[i] for i in indices)
            yield self._pack_indices(indices, padded_beats=batch_padded)


def build_dataloader(
    charts: list[ddcl_datasets.DdclChart],
    *,
    max_beats: int,
    seed: int,
    batch_size: int = 1,
    pin_memory: bool = False,
    num_workers: int = 0,
    difficulty_source: str = constants.DIFFICULTY_SOURCE_METER,
    include_hold_targets: bool = False,
    include_subslot_offsets: bool = False,
    pad_buckets: Sequence[int] | None = None,
    teacher_probs_per_chart: Sequence[np.ndarray | None] | None = None,
    song_locality_songs: int = 0,
) -> data.DataLoader:
    """Build a PyTorch :class:`data.DataLoader` yielding pre-batched chart tuples.

    Args:
        charts: Loaded split (non-empty).
        max_beats: Padded beat length cap.
        seed: Base RNG seed.
        batch_size: Charts per step (``1`` preserves single-chart packing;
            ``> 1`` uses length-bucketed batching).
        pin_memory: Whether to pin CPU host memory for faster CUDA transfers.
        num_workers: Subprocess worker count (``0`` loads on the main process).
        difficulty_source: Scalar conditioning signal (``"meter"`` or
            ``"density"``).
        include_hold_targets: When True, include ``hold_slots`` targets.
        include_subslot_offsets: When True, include ``inputs["_subslot_offsets"]``
            continuous sub-slot offset targets.
        pad_buckets: Optional static pad bucket lengths (e.g. for TPU).
        teacher_probs_per_chart: Optional per-chart teacher probability list
            aligned with ``charts`` for Stage-1 KD.
        song_locality_songs: Optional working-set song block size (``> 0``) to
            bound lazy-MERT cache eviction across epochs.

    Returns:
        Configured :class:`data.DataLoader` (``batch_size=None`` because charts are
        already packed with leading batch axis and have dynamic/bucketed lengths).

    Raises:
        ValueError: If ``num_workers`` is negative, ``song_locality_songs < 0``,
            or ``batch_size < 1``.
    """
    workers = int(num_workers)
    if workers < 0:
        raise ValueError(f"num_workers must be >= 0, got {num_workers}")
    dataset = ItgptRandomChartDataset(
        charts,
        max_beats=max_beats,
        seed=seed,
        batch_size=batch_size,
        difficulty_source=difficulty_source,
        include_hold_targets=include_hold_targets,
        include_subslot_offsets=include_subslot_offsets,
        pad_buckets=pad_buckets,
        teacher_probs_per_chart=teacher_probs_per_chart,
        song_locality_songs=song_locality_songs,
    )
    if workers > 0:
        return data.DataLoader(
            dataset,
            batch_size=None,
            num_workers=workers,
            pin_memory=pin_memory,
            persistent_workers=True,
            prefetch_factor=2,
        )
    return data.DataLoader(
        dataset,
        batch_size=None,
        num_workers=0,
        pin_memory=pin_memory,
    )


def batch_generator(
    charts: list[ddcl_datasets.DdclChart],
    *,
    max_beats: int,
    seed: int,
) -> Iterator[tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]]:
    """Infinite NumPy generator of one padded chart per step.

    Args:
        charts: Loaded split.
        max_beats: Pad cap.
        seed: RNG seed.

    Yields:
        tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
            Packed ``(inputs, slots, beat_mask)`` arrays.
    """
    rng = np.random.default_rng(seed)
    while True:
        chart = charts[int(rng.integers(0, len(charts)))]
        yield pack_chart(chart, max_beats=max_beats)
