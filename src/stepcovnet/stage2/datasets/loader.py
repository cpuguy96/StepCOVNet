"""Dataset index filtering, beat computation, and split loading for selection."""

from __future__ import annotations

import os
import pathlib
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from stepcovnet.core import hold_duration
from stepcovnet.core import multiscale_logmel as ddc_features
from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.dataset_prep import training_index
from stepcovnet.slot48 import placement_common as pc
from stepcovnet.slot48 import slots as ddcl_slots
from stepcovnet.ssl import features as ssl_features
from stepcovnet.ssl import fp16_ops
from stepcovnet.stage2 import config, constants, hold_state
from stepcovnet.stage2.datasets import audio, chart


def _host_total_ram_gib() -> float | None:
    """Return total host RAM in GiB on POSIX hosts, or ``None`` if unavailable."""
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        return None
    if pages <= 0 or page_size <= 0:
        return None
    return float(pages * page_size) / float(1024**3)


def resolve_host_capped_audio_cache_size(
    configured_max_songs: int,
    *,
    n_charts: int,
    split: str,
    host_total_gib: float | None = None,
    is_dual_ssl: bool = False,
) -> int:
    """Cap Stage-2 lazy song-audio LRU size on <=50 GiB hosts for large corpora.

    On 47–50 GiB TPU/L4 hosts running >=4,000 charts, precomputed ``selection_aux``
    tables (~18–20 GiB) plus XLA/TorchInductor runtime buffers (~12–14 GiB) leave
    tight headroom for full-song SSL caches. Capping the train audio LRU to 96 songs
    and val to 48 songs prevents >=85% RSS cliffs while keeping Stage-2 data time
    under 0.5s/epoch. On <=20 GiB hosts with Dual-SSL (in-RAM concatenated arrays),
    caps train to 16 songs and val to 8 songs.

    Args:
        configured_max_songs: Requested maximum number of cached songs.
        n_charts: Number of charts in the split.
        split: Dataset split name (``"train"`` or ``"val"``).
        host_total_gib: Optional host RAM override in GiB for testing.
        is_dual_ssl: Whether Dual-SSL concatenation allocates in-RAM song arrays.

    Returns:
        Effective bounded LRU cache size in songs (at least ``1``).
    """
    base = max(1, int(configured_max_songs))
    ram_gib = _host_total_ram_gib() if host_total_gib is None else host_total_gib
    if ram_gib is None or ram_gib > 50.0:
        return base
    if is_dual_ssl and ram_gib <= 20.0:
        return min(base, 16 if split == "train" else 8)
    if split != "train":
        return min(base, 48)
    if int(n_charts) >= 4000:
        return min(base, 96)
    return base


def _limit_songs(
    items: list[tuple[pathlib.Path, training_index.TrainingIndexEntry]],
    max_songs: int,
) -> list[tuple[pathlib.Path, training_index.TrainingIndexEntry]]:
    """Keep entries belonging to the first ``max_songs`` unique ``(root, song)`` keys.

    Args:
        items: Split-filtered ``(data_root, entry)`` pairs.
        max_songs: Maximum unique songs (``< 0`` keeps all).

    Returns:
        Filtered list of ``(data_root, entry)`` pairs.
    """
    return pc.limit_songs(
        items,
        max_songs,
        lambda item: (
            f"{item[0]}\0"
            f"{training_index.song_key(item[1].normalized_bundle, item[1].normalized_id)}"
        ),
    )


def _filter_index_entries(
    index: training_index.TrainingIndex,
    split: str,
    dataset_config: config.SelectionDatasetConfig,
) -> list[training_index.TrainingIndexEntry]:
    """Filter manifest entries by split, bundle, difficulty, and song ID.

    Args:
        index: Loaded training index manifest.
        split: Split name (``"train"`` or ``"val"``).
        dataset_config: Dataset config providing optional include/exclude rules.

    Returns:
        Filtered list of manifest entries.
    """
    entries = [e for e in index.entries if e.split == split]
    if dataset_config.include_bundles:
        include_set = set(dataset_config.include_bundles)
        entries = [e for e in entries if e.normalized_bundle in include_set]
    if dataset_config.exclude_bundles:
        exclude_set = set(dataset_config.exclude_bundles)
        entries = [e for e in entries if e.normalized_bundle not in exclude_set]
    if dataset_config.exclude_difficulties:
        exclude_diffs = set(dataset_config.exclude_difficulties)
        entries = [
            e for e in entries if str(e.difficulty).strip().lower() not in exclude_diffs
        ]
    exclude_ids = set(prep_constants.PERMANENT_HOLDOUT_NORMALIZED_IDS) | set(
        dataset_config.exclude_normalized_ids
    )
    entries = [e for e in entries if e.normalized_id not in exclude_ids]
    return entries


def _compute_chart_beats(
    times_sec: np.ndarray,
    offset_sec: float,
    bpm_segments: Sequence[prep_models.BpmSegment | prep_models.TimingSegment],
) -> np.ndarray:
    """Convert sorted step timestamps to beat positions using SM timing.

    Vectorized equivalent of :func:`stepcovnet.slot48.slots.time_to_beat` over
    all chart steps, supporting both legacy ``BpmSegment`` and canonical
    ``TimingSegment`` ladders.

    Args:
        times_sec: 1D step timestamps in seconds.
        offset_sec: Simfile ``#OFFSET``.
        bpm_segments: Non-empty ``#BPMS`` or canonical timing ladder.

    Returns:
        Float64 array of beat positions ``(N,)``.

    Raises:
        ValueError: If ``bpm_segments`` is empty or contains non-positive BPM.
    """
    if times_sec.size == 0:
        return np.zeros(0, dtype=np.float64)
    if not bpm_segments:
        raise ValueError("bpm_segments must be non-empty")
    if isinstance(bpm_segments[0], prep_models.TimingSegment):
        return ddcl_slots.times_to_beats_array(times_sec, offset_sec, bpm_segments)

    ordered = tuple(sorted(bpm_segments, key=lambda item: item.start_beat))
    cursor = 0.0
    bpm = float(ordered[0].bpm)
    next_idx = 0
    while next_idx < len(ordered) and ordered[next_idx].start_beat <= cursor + 1e-12:
        bpm = float(ordered[next_idx].bpm)
        next_idx += 1
    if bpm <= 0.0:
        raise ValueError(f"BPM must be positive, got {bpm}")

    times = np.asarray(times_sec, dtype=np.float64)
    rem = times + float(offset_sec)
    if next_idx >= len(ordered):
        return np.where(rem > 1e-12, rem * (bpm / 60.0), 0.0)

    seg_rem_start: list[float] = []
    seg_rem_end: list[float] = []
    seg_beat_start: list[float] = []
    seg_bpm: list[float] = []
    rem_acc = 0.0
    while True:
        next_change = (
            float(ordered[next_idx].start_beat) if next_idx < len(ordered) else np.inf
        )
        span_sec = (next_change - cursor) * 60.0 / bpm
        seg_rem_start.append(rem_acc)
        seg_rem_end.append(rem_acc + span_sec)
        seg_beat_start.append(cursor)
        seg_bpm.append(bpm)
        if next_idx >= len(ordered):
            break
        rem_acc += span_sec
        cursor = next_change
        bpm = float(ordered[next_idx].bpm)
        if bpm <= 0.0:
            raise ValueError(f"BPM must be positive, got {bpm}")
        next_idx += 1

    seg_rem_end_arr = np.asarray(seg_rem_end, dtype=np.float64)
    seg_rem_start_arr = np.asarray(seg_rem_start, dtype=np.float64)
    seg_beat_start_arr = np.asarray(seg_beat_start, dtype=np.float64)
    seg_bpm_arr = np.asarray(seg_bpm, dtype=np.float64)
    seg_idx = np.clip(
        np.searchsorted(seg_rem_end_arr, rem - 1e-12, side="left"),
        0,
        len(seg_bpm) - 1,
    )
    return np.where(
        rem > 1e-12,
        seg_beat_start_arr[seg_idx]
        + (rem - seg_rem_start_arr[seg_idx]) * (seg_bpm_arr[seg_idx] / 60.0),
        0.0,
    )


def _load_mert_array(
    audio_path: pathlib.Path,
    *,
    features_dir: str,
    data_root: pathlib.Path,
    suffix: str,
    cache_dtype: Any,
) -> np.ndarray:
    """Load one 2D SSL array from disk (with mirror lookup and POSIX mmap)."""
    npy_path = ssl_features.mert_npy_path(
        str(audio_path),
        features_dir=features_dir,
        data_root=str(data_root),
        suffix=suffix,
    )
    mirror_root = os.environ.get("STEPCOVNET_MERT_MIRROR_DIR", "").strip()
    if mirror_root:
        try:
            rel = (
                pathlib.Path(npy_path)
                .resolve()
                .relative_to(pathlib.Path(data_root).resolve())
            )
            cand = pathlib.Path(mirror_root) / pathlib.Path(data_root).name / rel
            if cand.is_file():
                npy_path = str(cand)
        except ValueError:
            pass
    if os.name == "posix" and not fp16_ops.is_slow_mmap_path(npy_path):
        mmap_arr = np.load(npy_path, mmap_mode="r")
        if mmap_arr.ndim == 2 and mmap_arr.dtype == cache_dtype:
            return mmap_arr
        del mmap_arr
    arr = np.load(npy_path)
    if arr.ndim == 3:
        arr = fp16_ops.fast_fp16_mean_f32(arr, axis=1)
    elif arr.dtype == np.float16 and cache_dtype == np.float32:
        arr = fp16_ops.fast_fp16_to_f32(arr)
    return arr.astype(cache_dtype, copy=False)


def _make_song_audio_loader(
    audio_path: pathlib.Path,
    song_key: str,
    dataset_config: config.SelectionDatasetConfig,
    data_root: pathlib.Path,
    cache: audio._SongAudioCache,
) -> Callable[[], np.ndarray]:
    """Build a lazy cached loader for a song's 100 Hz mel or MERT array.

    Args:
        audio_path: Resolved path to the song's audio file.
        song_key: Unique ``bundle/id`` song identifier.
        dataset_config: Dataset configuration selecting audio feature type.
        data_root: Dataset root directory for resolving sidecar feature paths.
        cache: Bounded song-level audio LRU cache.

    Returns:
        Zero-argument callable returning the cached song feature array.
    """
    cache_dtype = (
        np.float16 if dataset_config.audio_cache_dtype == "float16" else np.float32
    )

    def _load() -> np.ndarray:
        if dataset_config.audio_feature_type == constants.AUDIO_TYPE_MEL:
            arr = ddc_features.load_or_compute_ddc_logmel(audio_path, cache=True)
            return arr.astype(cache_dtype, copy=False)
        if dataset_config.audio_feature_type == constants.AUDIO_TYPE_MERT:
            primary = _load_mert_array(
                audio_path,
                features_dir=dataset_config.mert_features_dir,
                data_root=data_root,
                suffix=dataset_config.mert_file_suffix,
                cache_dtype=cache_dtype,
            )
            sec_suffix = dataset_config.secondary_mert_file_suffix
            if not sec_suffix:
                return primary
            secondary = _load_mert_array(
                audio_path,
                features_dir=dataset_config.mert_features_dir,
                data_root=data_root,
                suffix=sec_suffix,
                cache_dtype=cache_dtype,
            )
            return audio.concat_dual_ssl_arrays(
                primary,
                secondary,
                audio_path=str(audio_path),
                primary_suffix=dataset_config.mert_file_suffix,
                secondary_suffix=sec_suffix,
                dtype=cache_dtype,
            )
        raise ValueError(
            f"Unsupported audio_feature_type: {dataset_config.audio_feature_type!r}"
        )

    class _CachedSongAudioLoader:
        def __init__(self) -> None:
            self._song_audio_cache = cache
            self._song_key = song_key

        def __call__(self) -> np.ndarray:
            return cache.get_or_load(song_key, _load)

        def evict(self) -> bool:
            return cache.evict(self._song_key)

    return _CachedSongAudioLoader()


def load_selection_split(
    dataset_config: config.SelectionDatasetConfig,
    split: str,
) -> list[chart.SelectionChart]:
    """Load all charts for ``split`` (``train`` or ``val``) from the manifest.

    Args:
        dataset_config: Selection dataset configuration.
        split: Manifest split name (``"train"`` or ``"val"``).

    Returns:
        List of :class:`SelectionChart` instances sorted deterministically.

    Raises:
        ValueError: If no valid charts are found for ``split``.
    """
    primary_index_path = pathlib.Path(dataset_config.training_index_path)
    primary_index = training_index.load_training_index(primary_index_path)
    primary_root = (
        pathlib.Path(dataset_config.data_root)
        if dataset_config.data_root
        else training_index.resolve_output_dir(primary_index, primary_index_path)
    )
    source_specs: list[
        tuple[pathlib.Path, pathlib.Path, training_index.TrainingIndex | None]
    ] = [
        (primary_index_path, primary_root, primary_index),
        *(
            (pathlib.Path(idx_p), pathlib.Path(root_p), None)
            for idx_p, root_p in dataset_config.extra_sources
        ),
    ]

    merged_items: list[tuple[pathlib.Path, training_index.TrainingIndexEntry]] = []
    for src_index_path, src_root, preloaded_index in source_specs:
        src_index = (
            preloaded_index
            if preloaded_index is not None
            else training_index.load_training_index(src_index_path)
        )
        for entry in _filter_index_entries(src_index, split, dataset_config):
            merged_items.append((src_root, entry))

    max_songs = (
        dataset_config.max_train_songs
        if split == "train"
        else dataset_config.max_val_songs
    )
    merged_items = _limit_songs(merged_items, max_songs)
    if not merged_items:
        raise ValueError(
            f"no selection entries for split={split!r} in {primary_index_path}"
        )

    cache = audio._SongAudioCache(
        max_songs=resolve_host_capped_audio_cache_size(
            dataset_config.lazy_audio_cache_size,
            n_charts=len(merged_items),
            split=split,
            is_dual_ssl=bool(dataset_config.secondary_mert_file_suffix),
        )
    )
    pack_cache: dict[tuple[str, str], prep_models.ParsedSongPack] = {}
    loader_cache: dict[tuple[str, str], Callable[[], np.ndarray] | None] = {}
    charts: list[chart.SelectionChart] = []

    for src_root, entry in merged_items:
        key = training_index.song_key(entry.normalized_bundle, entry.normalized_id)
        cache_key = (str(src_root), key)
        if cache_key not in pack_cache:
            pack_cache[cache_key] = prep_models.load_parsed_song(
                src_root,
                entry.normalized_bundle,
                entry.normalized_id,
            )
        pack = pack_cache[cache_key]
        parsed_chart = pack.charts[entry.chart_index]
        times_sec = np.asarray(parsed_chart.times_sec, dtype=np.float64)
        codes = np.asarray(parsed_chart.column_codes, dtype=np.int64)
        if codes.size == 0:
            continue

        bpm_segments = prep_models.resolve_timing_segments(pack.metadata, parsed_chart)
        if not bpm_segments:
            bpm_segments = (
                prep_models.BpmSegment(
                    start_beat=0.0,
                    bpm=max(1.0, float(pack.metadata.initial_bpm)),
                ),
            )
        beats = _compute_chart_beats(
            times_sec,
            float(pack.metadata.offset_sec),
            bpm_segments,
        )

        delta_prev = np.zeros((codes.size,), dtype=np.float32)
        delta_next = np.zeros((codes.size,), dtype=np.float32)
        if codes.size > 1:
            diffs = np.clip(
                np.diff(beats),
                0.0,
                constants.MAX_DELTA_BEATS,
            ).astype(np.float32)
            delta_prev[1:] = diffs
            delta_next[:-1] = diffs
        beat_phase = np.mod(beats, 1.0).astype(np.float32)
        hold_states = hold_state.compute_causal_hold_states(codes)
        panel_recency = hold_state.compute_causal_panel_recency(codes, beats)
        foot_stance = (
            hold_state.compute_causal_foot_stance(codes, beats, times_sec)
            if dataset_config.use_foot_stance_input
            else None
        )

        span_beats = max(1.0, float(beats[-1] - beats[0])) if beats.size > 1 else 1.0
        density = float(codes.size) / span_beats
        hold_dur_targets = hold_duration.compute_hold_duration_targets_from_codes(
            codes, beats
        )
        roll_targets: np.ndarray | None = None
        if parsed_chart.roll_heads:
            roll_targets = np.zeros((codes.size, constants.N_PANELS), dtype=np.float32)
            for step_i, bitmask in parsed_chart.roll_heads:
                s_i = int(step_i)
                m_i = int(bitmask)
                if 0 <= s_i < codes.size and m_i:
                    for p_i in range(constants.N_PANELS):
                        if m_i & (1 << p_i):
                            roll_targets[s_i, p_i] = 1.0
        audio_path = (
            src_root / pack.normalized_bundle / pack.normalized_id / pack.audio_filename
        )

        if cache_key not in loader_cache:
            if dataset_config.audio_feature_type == constants.AUDIO_TYPE_NONE:
                loader_cache[cache_key] = None
            else:
                loader_cache[cache_key] = _make_song_audio_loader(
                    audio_path=audio_path,
                    song_key=f"{src_root}::{key}",
                    dataset_config=dataset_config,
                    data_root=src_root,
                    cache=cache,
                )

        charts.append(
            chart.SelectionChart(
                song_key=key,
                difficulty=str(parsed_chart.summary.difficulty).strip().lower(),
                meter=int(parsed_chart.summary.meter),
                bpm=float(pack.metadata.initial_bpm),
                density=density,
                times_sec=times_sec,
                beats=beats,
                arrow_codes=codes,
                delta_beat_prev=delta_prev,
                delta_beat_next=delta_next,
                beat_phase=beat_phase,
                hold_states=hold_states,
                audio_path=str(audio_path),
                panel_recency=panel_recency,
                foot_stance=foot_stance,
                hold_dur_targets=hold_dur_targets,
                roll_targets=roll_targets,
                _song_audio_loader=loader_cache[cache_key],
            )
        )

    if not charts:
        raise ValueError(
            f"all charts were empty for split={split!r} in {primary_index_path}"
        )
    return charts
