"""Single-chart and split-level DDCL dataset loaders."""

from __future__ import annotations

import pathlib
from collections.abc import Callable

import numpy as np

from stepcovnet.core import hold_duration
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.dataset_prep import training_index
from stepcovnet.slot48 import constants, dataset_cache, features, slots
from stepcovnet.slot48 import dataset_config as config


def _compute_active_hold_slots(
    *,
    row_strs: list[str],
    times_sec: np.ndarray,
    offset_sec: float,
    chart_timing: slots.TimingLadder,
    n_beats: int,
) -> np.ndarray:
    """Build a ``(n_beats, 48)`` mask of slots strictly inside open hold spans.

    Pairs ``"2"`` / ``"4"`` hold/roll starts with matching ``"3"`` tails per
    panel ``0..3`` and marks slots strictly inside ``(hs_idx, he_idx)``.

    Args:
        row_strs: Quaternary chart rows aligned with ``times_sec``.
        times_sec: Row timestamps in seconds.
        offset_sec: Simfile ``#OFFSET``.
        chart_timing: BPM or canonical timing ladder.
        n_beats: Target integer beat count.

    Returns:
        ``uint8`` array of shape ``(max(0, n_beats), 48)``.
    """
    n_slots = constants.N_SLOTS
    beats_count = max(0, int(n_beats))
    active_flat = np.zeros(beats_count * n_slots, dtype=np.uint8)
    beats = slots.times_to_beats_array(times_sec, offset_sec, chart_timing)
    total_slots = beats_count * n_slots
    open_start: list[int | None] = [None, None, None, None]
    for row, beat in zip(row_strs, beats, strict=True):
        beat_f = float(beat)
        beat_idx = int(np.floor(beat_f + 1e-9))
        if beat_idx < 0 or beat_idx >= beats_count:
            continue
        flat_idx = beat_idx * n_slots + slots.slot_index(beat_f, n_slots=n_slots)
        for panel in range(min(4, len(row))):
            ch = row[panel]
            if ch in ("2", "4"):
                open_start[panel] = flat_idx
            elif ch == "3":
                hs_idx = open_start[panel]
                if hs_idx is not None:
                    start = max(0, hs_idx + 1)
                    end = min(total_slots, flat_idx)
                    if end > start:
                        active_flat[start:end] = 1
                    open_start[panel] = None
    return active_flat.reshape((beats_count, n_slots))


def _compute_hold_dur_slots(
    *,
    arrow_codes: np.ndarray,
    times_sec: np.ndarray,
    offset_sec: float,
    chart_timing: slots.TimingLadder,
    n_beats: int,
) -> np.ndarray:
    """Build ``(n_beats, 48)`` ``int8`` hold-duration bucket targets (``-100`` elsewhere)."""
    beats_count = max(0, int(n_beats))
    out = np.full((beats_count, constants.N_SLOTS), -100, dtype=np.int8)
    beats = slots.times_to_beats_array(times_sec, offset_sec, chart_timing)
    row_targets = hold_duration.compute_hold_duration_targets_from_codes(
        arrow_codes, beats
    )
    for idx in np.flatnonzero(row_targets >= 0):
        bucket = int(row_targets[idx])
        if bucket > 127:
            raise ValueError(
                f"hold duration bucket {bucket} exceeds int8 storage range [-128, 127]"
            )
        beat_f = float(beats[idx])
        beat_idx = int(np.floor(beat_f + 1e-9))
        if 0 <= beat_idx < beats_count:
            slot_idx = slots.slot_index(beat_f, n_slots=constants.N_SLOTS)
            out[beat_idx, slot_idx] = bucket
    return out


def load_ddcl_chart(
    entry: training_index.TrainingIndexEntry,
    data_root: str,
    *,
    memlen: int,
    cache_features: bool = True,
    spec: np.ndarray | None = None,
    shared_beat_audio: np.ndarray | None = None,
    lazy_beat_audio_loader: Callable[[int], np.ndarray] | None = None,
    shared_beat_activations: np.ndarray | None = None,
    pack: prep_models.ParsedSongPack | None = None,
    audio_feature_type: str = constants.AUDIO_FEATURE_LOGMEL,
    n_frames_per_beat: int = constants.N_FRAMES_PER_BEAT,
    mert_cache_suffix: str = constants.MERT_CACHE_SUFFIX,
    use_beat_this_activations: bool = False,
    beat_this_cache_suffix: str = constants.BEAT_THIS_ACT_CACHE_SUFFIX,
    transient_cache_suffix: str = "",
    shared_transient_features: np.ndarray | None = None,
    lazy_transient_loader: Callable[[int], np.ndarray] | None = None,
    load_aux_targets: bool = True,
) -> dataset_cache.DdclChart:
    """Load beat-grid features and ``M-slot48`` targets for one chart.

    Args:
        entry: Manifest row.
        data_root: Prepared output root.
        memlen: Context length for windows.
        cache_features: Write/read ``*.ddc_mel.npy`` beside audio.
        spec: Optional precomputed audio features shared across difficulties.
        shared_beat_audio: Optional per-song beat-aligned MERT tensor sliced
            zero-copy to ``[:n_beats]`` across difficulties of the same song.
        lazy_beat_audio_loader: Optional callable ``(n_beats) -> beat_audio``
            that defers MERT disk loading until ``chart.beat_audio`` is read.
        shared_beat_activations: Optional per-song beat-aligned Beat This!
            activation tensor sliced zero-copy to ``[:n_beats]``.
        pack: Optional preloaded parsed song metadata/charts.
        audio_feature_type: Beat audio frontend (``logmel`` or ``mert``).
        n_frames_per_beat: Sub-beat frames resampled per beat.
        mert_cache_suffix: Sibling filename suffix for cached MERT arrays.
        use_beat_this_activations: If True, load Beat This! 50 Hz activations
            per beat alongside primary audio features.
        beat_this_cache_suffix: Sibling filename suffix for Beat This!
            activation caches.
        load_aux_targets: When False, skip allocating ``hold_start_slots``,
            ``hold_end_slots``, ``active_hold_slots``, ``jump_slots``, and
            ``hold_dur_slots`` (left ``None``).

    Returns:
        In-memory chart example (or lazy MERT chart when
        ``lazy_beat_audio_loader`` is provided).

    Raises:
        ValueError: If the chart has no onsets or ``audio_feature_type`` is invalid.
    """
    root = pathlib.Path(data_root)
    audio_path = root / entry.audio_relpath
    if pack is None:
        pack = prep_models.load_parsed_song(
            data_root,
            entry.normalized_bundle,
            entry.normalized_id,
        )
    if entry.chart_index < 0 or entry.chart_index >= len(pack.charts):
        raise ValueError(
            f"chart_index {entry.chart_index} out of range for {entry.output_relpath}"
        )
    chart_block = pack.charts[entry.chart_index]
    chart_timing = prep_models.resolve_timing_segments(pack.metadata, chart_block)
    times = np.asarray(chart_block.times_sec, dtype=np.float64)
    slot_matrix = slots.times_to_slot_matrix(
        times,
        pack.metadata.offset_sec,
        chart_timing,
        dtype=np.uint8,
    )
    n_beats = slot_matrix.shape[0]
    beat_times: np.ndarray | None = None
    beat_audio_loader: Callable[[], np.ndarray] | None = None
    if audio_feature_type == constants.AUDIO_FEATURE_MERT:
        if lazy_beat_audio_loader is not None:
            beat_audio = np.empty(0, dtype=np.float32)

            def _resolve_beats(
                _loader: Callable[[int], np.ndarray] = lazy_beat_audio_loader,
                _n_beats: int = n_beats,
            ) -> np.ndarray:
                return _loader(_n_beats)

            beat_audio_loader = _resolve_beats
        elif shared_beat_audio is not None and shared_beat_audio.shape[0] >= n_beats:
            beat_audio = shared_beat_audio[:n_beats]
        else:
            beat_times = slots.beat_times_sec(
                n_beats,
                pack.metadata.offset_sec,
                chart_timing,
            )
            if spec is None:
                spec = features.load_mert_features(
                    audio_path, cache_suffix=mert_cache_suffix
                )
            beat_audio = features.beats_to_mert_tensor(
                spec,
                beat_times,
                n_frames=n_frames_per_beat,
            )
    elif audio_feature_type == constants.AUDIO_FEATURE_LOGMEL:
        beat_times = slots.beat_times_sec(
            n_beats,
            pack.metadata.offset_sec,
            chart_timing,
        )
        if spec is None:
            spec = features.load_or_compute_logmel(audio_path, cache=cache_features)
        beat_audio = features.zscore_beats(
            features.beats_to_audio_tensor(
                spec,
                beat_times,
                n_frames=n_frames_per_beat,
            )
        )
    else:
        raise ValueError(f"unsupported audio_feature_type: {audio_feature_type!r}")

    beat_activations: np.ndarray | None = None
    if use_beat_this_activations:
        if (
            shared_beat_activations is not None
            and shared_beat_activations.shape[0] >= n_beats
        ):
            beat_activations = shared_beat_activations[:n_beats]
        else:
            if beat_times is None:
                beat_times = slots.beat_times_sec(
                    n_beats,
                    pack.metadata.offset_sec,
                    chart_timing,
                )
            act_spec = features.load_beat_this_activations(
                audio_path, cache_suffix=beat_this_cache_suffix
            )
            beat_activations = features.beats_to_beat_activations_tensor(
                act_spec,
                beat_times,
                n_frames=n_frames_per_beat,
            )

    transient_features: np.ndarray | None = None
    transient_loader: Callable[[], np.ndarray] | None = None
    if transient_cache_suffix:
        if lazy_transient_loader is not None:
            transient_features = np.empty((0, 0, 0), dtype=np.float16)

            def _resolve_transient(
                _loader: Callable[[int], np.ndarray] = lazy_transient_loader,
                _n_beats: int = n_beats,
            ) -> np.ndarray:
                return _loader(_n_beats)

            transient_loader = _resolve_transient
        elif shared_transient_features is not None:
            transient_features = dataset_cache.slice_or_pad_transient(
                shared_transient_features, n_beats
            )
        else:
            transient_features = dataset_cache.slice_or_pad_transient(
                dataset_cache.load_transient_features_array(
                    audio_path, transient_cache_suffix
                ),
                n_beats,
            )

    stream = slots.stream_features(
        n_beats,
        int(chart_block.summary.meter),
        chart_timing,
    )
    hold_start_slots: np.ndarray | None = None
    hold_end_slots: np.ndarray | None = None
    active_hold_slots: np.ndarray | None = None
    jump_slots: np.ndarray | None = None
    hold_dur_slots: np.ndarray | None = None
    arrow_rows = getattr(chart_block, "arrow_rows", ())
    if load_aux_targets and len(arrow_rows) == times.size and times.size > 0:
        row_strs = [str(row) for row in arrow_rows]
        hs_mask = np.fromiter(
            ("2" in row or "4" in row for row in row_strs),
            dtype=bool,
            count=times.size,
        )
        he_mask = np.fromiter(
            ("3" in row for row in row_strs),
            dtype=bool,
            count=times.size,
        )
        jump_mask = np.fromiter(
            (
                sum(1 for c in row if c in ("1", "2", "4")) >= 2
                and "2" not in row
                and "4" not in row
                for row in row_strs
            ),
            dtype=bool,
            count=times.size,
        )
        hold_start_slots = slots.event_times_to_slot_matrix(
            times[hs_mask],
            pack.metadata.offset_sec,
            chart_timing,
            n_beats=n_beats,
            dtype=np.uint8,
        )
        hold_end_slots = slots.event_times_to_slot_matrix(
            times[he_mask],
            pack.metadata.offset_sec,
            chart_timing,
            n_beats=n_beats,
            dtype=np.uint8,
        )
        jump_slots = slots.event_times_to_slot_matrix(
            times[jump_mask],
            pack.metadata.offset_sec,
            chart_timing,
            n_beats=n_beats,
            dtype=np.uint8,
        )
        active_hold_slots = _compute_active_hold_slots(
            row_strs=row_strs,
            times_sec=times,
            offset_sec=pack.metadata.offset_sec,
            chart_timing=chart_timing,
            n_beats=n_beats,
        )
        arrow_codes = hold_duration.arrow_rows_to_codes(row_strs)
        hold_dur_slots = _compute_hold_dur_slots(
            arrow_codes=arrow_codes,
            times_sec=times,
            offset_sec=pack.metadata.offset_sec,
            chart_timing=chart_timing,
            n_beats=n_beats,
        )
    return dataset_cache.DdclChart(
        song_key=training_index.song_key(
            entry.normalized_bundle,
            entry.normalized_id,
        ),
        difficulty=entry.difficulty.lower(),
        meter=int(chart_block.summary.meter),
        beat_audio=beat_audio,
        stream=stream,
        slots=slot_matrix,
        memlen=memlen,
        offset_sec=float(pack.metadata.offset_sec),
        bpm_segments=tuple(pack.metadata.bpm_segments),
        timing_segments=tuple(
            seg for seg in chart_timing if isinstance(seg, prep_models.TimingSegment)
        ),
        gt_times_sec=np.sort(times),
        beat_activations=beat_activations,
        transient_features=transient_features,
        hold_start_slots=hold_start_slots,
        hold_end_slots=hold_end_slots,
        active_hold_slots=active_hold_slots,
        jump_slots=jump_slots,
        hold_dur_slots=hold_dur_slots,
        source_name=pathlib.Path(data_root).name if data_root else "",
        _beat_audio_loader=beat_audio_loader,
        _transient_loader=transient_loader,
    )


def load_split_charts(
    dataset_config: config.DdclDatasetConfig,
    split: str,
    *,
    load_aux_targets: bool = True,
) -> list[dataset_cache.DdclChart]:
    """Load all charts for one split, sharing per-song audio features.

    Args:
        dataset_config: Dataset config.
        split: ``train`` or ``val``.
        load_aux_targets: When False, skip allocating hold/jump/hold-duration
            auxiliary target arrays (left ``None``).

    Returns:
        Loaded charts.
    """
    sources = dataset_cache.list_split_sources(dataset_config, split)
    use_lazy_mert = (
        dataset_config.audio_feature_type == constants.AUDIO_FEATURE_MERT
        and dataset_config.lazy_mert_cache_size > 0
    )
    base_beat_cache_dir = (
        dataset_cache.resolve_facade_hook(
            "resolve_beat_mert_cache_dir",
            dataset_cache.resolve_beat_mert_cache_dir,
            "_resolve_beat_mert_cache_dir",
        )()
        if use_lazy_mert
        else None
    )
    beat_cache_dir, beat_cache_max_bytes = (
        dataset_cache.resolve_split_beat_cache_dir(base_beat_cache_dir, split)
        if base_beat_cache_dir is not None
        else (None, None)
    )
    effective_lazy_size = dataset_cache.resolve_facade_hook(
        "effective_lazy_cache_size",
        dataset_cache.effective_lazy_cache_size,
        "_effective_lazy_cache_size",
    )(
        dataset_config.lazy_mert_cache_size,
        has_ssd_cache=(beat_cache_dir is not None),
        split=split,
        n_frames_per_beat=dataset_config.n_frames_per_beat,
    )
    if (
        use_lazy_mert
        and beat_cache_dir is not None
        and effective_lazy_size < dataset_config.lazy_mert_cache_size
    ):
        host_ram_gib = dataset_cache.resolve_facade_hook(
            "read_system_ram_gib",
            dataset_cache.read_system_ram_gib,
            "_read_system_ram_gib",
        )()
        host_desc = (
            f"{host_ram_gib:.1f} GiB host"
            if host_ram_gib is not None
            else f"<={dataset_cache.CONSTRAINED_RAM_GIB:.0f} GiB host"
        )
        print(
            f"Local SSD MERT beat cache active ({beat_cache_dir}); capping {split} "
            f"in-RAM LRU cache {dataset_config.lazy_mert_cache_size} -> "
            f"{effective_lazy_size} songs for {host_desc}.",
            flush=True,
        )
    lazy_cache = (
        dataset_cache.LazyMertBeatCache(
            effective_lazy_size,
            max_anon_songs=dataset_cache.resolve_val_anon_cache_cap(split),
            max_anon_bytes=dataset_cache.resolve_val_anon_cache_bytes(split),
            min_avail_ram_bytes=dataset_cache.resolve_val_anon_min_avail_bytes(split),
        )
        if use_lazy_mert
        else None
    )
    transient_lazy_cache: dataset_cache.LazyMertBeatCache | None = None
    if lazy_cache is not None and dataset_config.transient_cache_suffix:
        tr_max_songs, tr_max_bytes, tr_min_avail = (
            dataset_cache.resolve_transient_lazy_cache_budget(
                effective_lazy_size, split=split
            )
        )
        transient_lazy_cache = dataset_cache.LazyMertBeatCache(
            tr_max_songs,
            max_bytes=tr_max_bytes,
            min_avail_ram_bytes=tr_min_avail,
        )
    charts: list[dataset_cache.DdclChart] = []
    total_songs_est = sum(
        len(
            {
                training_index.song_key(e.normalized_bundle, e.normalized_id)
                for e in ents
            }
        )
        for _, ents in sources
    )
    verbose_songs = total_songs_est <= 100
    global_song_idx = 0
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
            global_song_idx += 1
            group = grouped[song_key]
            audio_key = str(pathlib.Path(data_root) / group[0].audio_relpath)
            pack = prep_models.load_parsed_song(
                data_root,
                group[0].normalized_bundle,
                group[0].normalized_id,
            )
            song_timing = prep_models.resolve_timing_segments(pack.metadata)
            max_n_beats = 0
            if (
                dataset_config.audio_feature_type == constants.AUDIO_FEATURE_MERT
                or dataset_config.use_beat_this_activations
            ):
                for entry in group:
                    if 0 <= entry.chart_index < len(pack.charts):
                        c_block = pack.charts[entry.chart_index]
                        if c_block.timing_segments:
                            continue
                        chart_times = np.asarray(
                            c_block.times_sec,
                            dtype=np.float64,
                        )
                        if chart_times.size > 0:
                            n_beats_i = slots.times_to_slot_matrix(
                                chart_times,
                                pack.metadata.offset_sec,
                                song_timing,
                                dtype=np.uint8,
                            ).shape[0]
                            max_n_beats = max(max_n_beats, n_beats_i)
            song_beat_times = (
                slots.beat_times_sec(
                    max_n_beats,
                    pack.metadata.offset_sec,
                    song_timing,
                )
                if max_n_beats > 0
                else None
            )
            spec: np.ndarray | None = None
            shared_beat_audio: np.ndarray | None = None
            lazy_loader: Callable[[int], np.ndarray] | None = None
            shared_beat_activations: np.ndarray | None = None
            shared_transient_features: np.ndarray | None = None
            lazy_transient_loader: Callable[[int], np.ndarray] | None = None
            empty_transient_override: np.ndarray | None = None
            if dataset_config.audio_feature_type == constants.AUDIO_FEATURE_MERT:
                if lazy_cache is not None:
                    features.validate_mert_features(
                        audio_key, cache_suffix=dataset_config.mert_cache_suffix
                    )
                    if song_beat_times is not None:
                        lazy_loader = dataset_cache.resolve_facade_hook(
                            "make_lazy_song_loader",
                            dataset_cache.make_lazy_song_loader,
                            "_make_lazy_song_loader",
                        )(
                            cache=lazy_cache,
                            song_key=f"{src_idx}:{song_key}",
                            audio_key=audio_key,
                            beat_times=song_beat_times,
                            n_frames=dataset_config.n_frames_per_beat,
                            mert_cache_suffix=dataset_config.mert_cache_suffix,
                            mert_cache_dtype=dataset_config.mert_cache_dtype,
                            beat_cache_dir=beat_cache_dir,
                            keep_in_ram=dataset_cache.should_materialize_lazy_ssl_in_ram(
                                split
                            ),
                            max_cache_bytes=beat_cache_max_bytes,
                        )
                else:
                    spec = features.load_mert_features(
                        audio_key, cache_suffix=dataset_config.mert_cache_suffix
                    )
                    if song_beat_times is not None:
                        shared_beat_audio = features.beats_to_mert_tensor(
                            spec,
                            song_beat_times,
                            n_frames=dataset_config.n_frames_per_beat,
                        )
                        if (
                            dataset_config.mert_cache_dtype
                            == constants.MERT_CACHE_DTYPE_FLOAT16
                        ):
                            shared_beat_audio = shared_beat_audio.astype(
                                np.float16, copy=False
                            )
                        shared_beat_audio.setflags(write=False)
            else:
                spec = features.load_or_compute_logmel(
                    audio_key,
                    cache=dataset_config.cache_features,
                )

            if dataset_config.use_beat_this_activations and song_beat_times is not None:
                act_spec = features.load_beat_this_activations(
                    audio_key,
                    cache_suffix=dataset_config.beat_this_cache_suffix,
                )
                shared_beat_activations = features.beats_to_beat_activations_tensor(
                    act_spec,
                    song_beat_times,
                    n_frames=dataset_config.n_frames_per_beat,
                )
                shared_beat_activations.setflags(write=False)

            if dataset_config.transient_cache_suffix:
                if transient_lazy_cache is not None:
                    tr_path, tr_shape, tr_dtype = (
                        dataset_cache.validate_transient_features_array(
                            audio_key,
                            dataset_config.transient_cache_suffix,
                        )
                    )
                    max_group_beats = 0
                    for entry in group:
                        if 0 <= entry.chart_index < len(pack.charts):
                            c_block = pack.charts[entry.chart_index]
                            c_times = np.asarray(c_block.times_sec, dtype=np.float64)
                            if c_times.size > 0:
                                c_timing = prep_models.resolve_timing_segments(
                                    pack.metadata, c_block
                                )
                                max_group_beats = max(
                                    max_group_beats,
                                    slots.times_to_slot_matrix(
                                        c_times,
                                        pack.metadata.offset_sec,
                                        c_timing,
                                        dtype=np.uint8,
                                    ).shape[0],
                                )
                    if max_group_beats > 0:
                        lazy_transient_loader = (
                            dataset_cache.make_lazy_transient_loader(
                                cache=transient_lazy_cache,
                                song_key=f"{src_idx}:{song_key}",
                                sidecar_paths=(tr_path,),
                                max_group_beats=max_group_beats,
                                base_dtype=tr_dtype,
                                output_shape_tail=(tr_shape[1], tr_shape[2]),
                            )
                        )
                    else:
                        empty_transient_override = np.empty(
                            (0, tr_shape[1], tr_shape[2]), dtype=tr_dtype
                        )
                        empty_transient_override.setflags(write=False)
                else:
                    shared_transient_features = (
                        dataset_cache.load_transient_features_array(
                            audio_key,
                            dataset_config.transient_cache_suffix,
                        )
                    )
                    shared_transient_features.setflags(write=False)

            split_timing_loaders: dict[
                tuple[float, tuple[object, ...]], Callable[[int], np.ndarray]
            ] = {}
            if (
                lazy_cache is not None
                and dataset_config.audio_feature_type == constants.AUDIO_FEATURE_MERT
            ):
                split_subgroups: dict[
                    tuple[float, tuple[object, ...]],
                    tuple[slots.TimingLadder, int],
                ] = {}
                for entry in group:
                    if not (
                        0 <= entry.chart_index < len(pack.charts)
                        and bool(pack.charts[entry.chart_index].timing_segments)
                    ):
                        continue
                    c_block = pack.charts[entry.chart_index]
                    c_timing = prep_models.resolve_timing_segments(
                        pack.metadata, c_block
                    )
                    c_times = np.asarray(c_block.times_sec, dtype=np.float64)
                    c_n_beats = (
                        slots.times_to_slot_matrix(
                            c_times,
                            pack.metadata.offset_sec,
                            c_timing,
                            dtype=np.uint8,
                        ).shape[0]
                        if c_times.size > 0
                        else 0
                    )
                    if c_n_beats <= 0:
                        continue
                    segs_key = tuple(
                        (type(seg).__name__, tuple(sorted(vars(seg).items())))
                        for seg in c_timing
                    )
                    t_key = (round(float(pack.metadata.offset_sec), 6), segs_key)
                    prev = split_subgroups.get(t_key)
                    if prev is None or c_n_beats > prev[1]:
                        split_subgroups[t_key] = (c_timing, c_n_beats)
                for sub_idx, (t_key, (sub_timing, sub_max_beats)) in enumerate(
                    split_subgroups.items()
                ):
                    sub_beat_times = slots.beat_times_sec(
                        sub_max_beats,
                        pack.metadata.offset_sec,
                        sub_timing,
                    )
                    split_timing_loaders[t_key] = dataset_cache.resolve_facade_hook(
                        "make_lazy_song_loader",
                        dataset_cache.make_lazy_song_loader,
                        "_make_lazy_song_loader",
                    )(
                        cache=lazy_cache,
                        song_key=f"{src_idx}:{song_key}#t{sub_idx}",
                        audio_key=audio_key,
                        beat_times=sub_beat_times,
                        n_frames=dataset_config.n_frames_per_beat,
                        mert_cache_suffix=dataset_config.mert_cache_suffix,
                        mert_cache_dtype=dataset_config.mert_cache_dtype,
                        beat_cache_dir=beat_cache_dir,
                        keep_in_ram=dataset_cache.should_materialize_lazy_ssl_in_ram(
                            split
                        ),
                        max_cache_bytes=beat_cache_max_bytes,
                    )

            for entry in group:
                has_split_timing = 0 <= entry.chart_index < len(pack.charts) and bool(
                    pack.charts[entry.chart_index].timing_segments
                )
                entry_lazy_loader = lazy_loader
                if has_split_timing:
                    entry_lazy_loader = None
                    if split_timing_loaders:
                        c_block = pack.charts[entry.chart_index]
                        c_timing = prep_models.resolve_timing_segments(
                            pack.metadata, c_block
                        )
                        segs_key = tuple(
                            (type(seg).__name__, tuple(sorted(vars(seg).items())))
                            for seg in c_timing
                        )
                        t_key = (round(float(pack.metadata.offset_sec), 6), segs_key)
                        entry_lazy_loader = split_timing_loaders.get(t_key)
                charts.append(
                    load_ddcl_chart(
                        entry,
                        data_root,
                        memlen=dataset_config.memlen,
                        cache_features=dataset_config.cache_features,
                        spec=spec,
                        shared_beat_audio=(
                            None if has_split_timing else shared_beat_audio
                        ),
                        lazy_beat_audio_loader=entry_lazy_loader,
                        shared_beat_activations=(
                            None if has_split_timing else shared_beat_activations
                        ),
                        pack=pack,
                        audio_feature_type=dataset_config.audio_feature_type,
                        n_frames_per_beat=dataset_config.n_frames_per_beat,
                        mert_cache_suffix=dataset_config.mert_cache_suffix,
                        use_beat_this_activations=dataset_config.use_beat_this_activations,
                        beat_this_cache_suffix=dataset_config.beat_this_cache_suffix,
                        transient_cache_suffix=dataset_config.transient_cache_suffix,
                        shared_transient_features=(
                            empty_transient_override
                            if empty_transient_override is not None
                            else shared_transient_features
                        ),
                        lazy_transient_loader=lazy_transient_loader,
                        load_aux_targets=load_aux_targets,
                    )
                )
            del spec
            if (
                verbose_songs
                or global_song_idx % 100 == 0
                or global_song_idx == total_songs_est
            ):
                mode_tag = " [lazy]" if lazy_cache is not None else ""
                print(
                    f"loaded {split} {global_song_idx}/{total_songs_est} "
                    f"{song_key}: {len(group)} charts, {charts[-1].n_beats} "
                    f"beats{mode_tag}",
                    flush=True,
                )
    print(
        f"loaded {len(charts)} {split} charts from {total_songs_est} songs",
        flush=True,
    )
    return charts


__all__ = [
    "load_ddcl_chart",
    "load_split_charts",
]
