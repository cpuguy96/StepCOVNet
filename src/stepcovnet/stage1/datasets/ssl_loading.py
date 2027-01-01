"""Stage-1 split chart loading and dual/tri-SSL lazy disk caching."""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import os
import pathlib
import re
import threading
from collections.abc import Callable, Sequence

import numpy as np

from stepcovnet.core import disk_cache
from stepcovnet.dataset_prep import training_index
from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.slot48 import dataset_cache as ddcl_dataset_cache
from stepcovnet.slot48 import dataset_config as ddcl_config
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.slot48 import features as ddcl_features
from stepcovnet.slot48 import slots as ddcl_slots
from stepcovnet.slot48 import structure as ddcl_structure
from stepcovnet.stage1 import config, constants

__all__ = [
    "load_split_charts",
    "resolve_secondary_feature_dim",
    "resolve_ssl_feature_layout",
    "resolve_tertiary_feature_dim",
]


def _warn_non_mert_fp32_streams(
    audio_key: pathlib.Path,
    suffixes: Sequence[str],
    target_dtype: np.dtype,
    *,
    min_bytes: int = 4 * 1024 * 1024,
) -> list[str]:
    """Emit a one-time warning when large non-MERT SSL files are fp32 under fp16 caching."""
    if target_dtype != np.float16:
        return []
    warnings: list[str] = []
    for suf in suffixes:
        if not suf or "mert" in suf.lower():
            continue
        path = audio_key.with_suffix(suf)
        if not path.is_file():
            continue
        try:
            arr = np.load(path, mmap_mode="r", allow_pickle=False)
        except (OSError, ValueError):
            continue
        if arr.dtype == np.float32 and int(arr.nbytes) >= int(min_bytes):
            msg = (
                f"[PERF WARNING] Non-MERT SSL cache '{suf}' is stored as float32 "
                f"({arr.nbytes / 1e6:.1f} MB on {path.name}) while "
                "mert_cache_dtype=float16 (2x disk/I/O bloat; convert archive to float16)."
            )
            print(msg, flush=True)
            warnings.append(msg)
    return warnings


def _check_transient_or_spectral48_shape(
    sidecar_path: pathlib.Path,
    shape: tuple[int, ...],
    *,
    expected_dim: int | tuple[int, ...] | None,
) -> None:
    valid_frames = (ddcl_constants.TRANSIENT_FRAMES_PER_BEAT, constants.N_SLOTS)
    allowed_dims = (
        None
        if expected_dim is None
        else (
            tuple(int(d) for d in expected_dim)
            if isinstance(expected_dim, tuple)
            else (int(expected_dim),)
        )
    )
    if (
        len(shape) != 3
        or shape[1] not in valid_frames
        or (allowed_dims is not None and shape[2] not in allowed_dims)
        or shape[2] <= 0
    ):
        dim_desc = (
            str(expected_dim)
            if expected_dim is not None
            else str(ddcl_constants.TRANSIENT_FEATURE_DIM)
        )
        raise ValueError(
            f"Transient/spectral sidecar {sidecar_path} expected shape "
            f"(n_beats, 24|48, {dim_desc}), got {shape}"
        )


def _validate_transient_or_spectral48_header(
    audio_path: str | pathlib.Path,
    cache_suffix: str,
    *,
    expected_dim: int | tuple[int, ...] | None = ddcl_constants.TRANSIENT_FEATURE_DIM,
) -> tuple[pathlib.Path, tuple[int, ...], np.dtype]:
    """Validate transient/spectral/stems sidecar header via ``mmap_mode="r"``."""
    sidecar_path = pathlib.Path(audio_path).with_suffix(cache_suffix)
    if not sidecar_path.is_file():
        raise FileNotFoundError(
            f"Transient/spectral sidecar file not found: {sidecar_path} "
            "(run scripts/extract_transient_features.py, "
            "scripts/extract_beat_sync_48slot_features.py, "
            "scripts/extract_stems48_features.py, "
            "scripts/extract_accomp_hpss48_features.py, or "
            "scripts/extract_superflux48_features.py first)"
        )
    arr = np.load(sidecar_path, mmap_mode="r", allow_pickle=False)
    shape = tuple(int(dim) for dim in arr.shape)
    dtype = np.dtype(arr.dtype)
    del arr
    _check_transient_or_spectral48_shape(sidecar_path, shape, expected_dim=expected_dim)
    return sidecar_path, shape, dtype


def _load_transient_or_spectral48_array(
    audio_path: str | pathlib.Path,
    cache_suffix: str,
    *,
    expected_dim: int | tuple[int, ...] | None = ddcl_constants.TRANSIENT_FEATURE_DIM,
) -> np.ndarray:
    """Load precomputed 24-frame transient, 48-slot spectral, or stems sidecar features.

    Args:
        audio_path: Song audio path used to resolve sibling sidecar filename.
        cache_suffix: Sibling ``.npy`` suffix (e.g. ``.transient_24f.npy``,
            ``.spectral48.npy``, ``.spectral48_44k.npy``, ``.stems48.npy``, or
            ``.stems48_44k.npy``).
        expected_dim: Expected channel dimension (int or allowed tuple of ints),
            or ``None`` to accept any positive dim.

    Returns:
        Array of shape ``(n_beats, 24|48, C)``.

    Raises:
        FileNotFoundError: If the sidecar cache file does not exist.
        ValueError: If the loaded array shape is invalid.
    """
    sidecar_path = pathlib.Path(audio_path).with_suffix(cache_suffix)
    if not sidecar_path.is_file():
        raise FileNotFoundError(
            f"Transient/spectral sidecar file not found: {sidecar_path} "
            "(run scripts/extract_transient_features.py, "
            "scripts/extract_beat_sync_48slot_features.py, "
            "scripts/extract_stems48_features.py, "
            "scripts/extract_accomp_hpss48_features.py, or "
            "scripts/extract_superflux48_features.py first)"
        )
    arr = np.load(sidecar_path, allow_pickle=False)
    _check_transient_or_spectral48_shape(
        sidecar_path,
        tuple(int(dim) for dim in arr.shape),
        expected_dim=expected_dim,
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
    tertiary_path: pathlib.Path | None = None,
) -> pathlib.Path | None:
    """Build collision-safe local-SSD ``.npy`` path for fused Dual/Tri-SSL beats."""
    try:
        p_stat = primary_path.stat()
        s_stat = secondary_path.stat()
        t_stat = tertiary_path.stat() if tertiary_path is not None else None
    except OSError:
        return None
    beat_arr = np.ascontiguousarray(beat_times, dtype=np.float64)
    stream_hash = hashlib.sha256(beat_arr.tobytes()).hexdigest()[:16]
    n_beats = max(0, int(beat_arr.size) - 1)
    packed_tag = "|packed" if preserve_primary_layers else ""
    ssl_stride = ddcl_features._resolve_ssl_stride(None)
    stride_tag = f"|s{ssl_stride}" if ssl_stride > 1 else ""
    tert_key = (
        f"{tertiary_path.resolve(strict=False)}|{t_stat.st_mtime_ns}|{t_stat.st_size}|"
        if tertiary_path is not None and t_stat is not None
        else ""
    )
    raw_key = (
        f"{primary_path.resolve(strict=False)}|{p_stat.st_mtime_ns}|{p_stat.st_size}|"
        f"{secondary_path.resolve(strict=False)}|{s_stat.st_mtime_ns}|{s_stat.st_size}|"
        f"{tert_key}"
        f"{n_beats}|{mert_cache_dtype}|{int(n_frames)}|{stream_hash}{packed_tag}{stride_tag}"
    )
    digest = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:16]
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", song_key).strip("_")[:64] or "song"
    kind_tag = "tri" if tertiary_path is not None else "dual"
    return cache_dir / f"{slug}_{kind_tag}_{digest}.npy"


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
    tertiary_cache_suffix: str = "",
    keep_in_ram: bool = False,
    max_cache_bytes: int | None = None,
) -> Callable[[int], np.ndarray]:
    """Build a per-song lazy Dual/Tri-SSL loader backed by LRU + optional local SSD."""
    primary_path = pathlib.Path(audio_key).with_suffix(primary_cache_suffix)
    secondary_path = pathlib.Path(audio_key).with_suffix(secondary_cache_suffix)
    tertiary_path = (
        pathlib.Path(audio_key).with_suffix(tertiary_cache_suffix)
        if tertiary_cache_suffix
        else None
    )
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
            tertiary_path=tertiary_path,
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
            use_ram = False
            try:
                ssd_size = disk_cache.safe_file_size(ssd_path)
                use_ram = bool(
                    keep_in_ram
                    and ssd_size is not None
                    and ssd_size > 0
                    and cache.try_reserve_anon_bytes(int(ssd_size))
                )
                cached = (
                    np.load(ssd_path, allow_pickle=False)
                    if use_ram
                    else np.load(ssd_path, mmap_mode="r", allow_pickle=False)
                )
                if (
                    cached.ndim >= 3
                    and cached.shape[0] >= expected_beats
                    and cached.shape[1] == n_frames
                    and cached.dtype == expected_dtype
                ):
                    disk_cache.touch_cache_hit(ssd_path)
                    if use_ram:
                        ddcl_dataset_cache.advise_file_dontneed(ssd_path)
                    return cached
                if use_ram:
                    cache.release_thread_anon_reservation()
            except (OSError, ValueError):
                if use_ram:
                    cache.release_thread_anon_reservation()
        if tertiary_cache_suffix:
            specs = ddcl_features.load_multi_ssl_features(
                audio_key,
                (primary_cache_suffix, secondary_cache_suffix, tertiary_cache_suffix),
                mmap=True,
                preserve_fp16=(expected_dtype == np.float16),
            )
            tensor = ddcl_features.beats_to_multi_ssl_tensor(
                specs,
                beat_times,
                n_frames=n_frames,
                out_dtype=expected_dtype,
                preserve_primary_layers=preserve_primary_layers,
            )
        else:
            prim_spec, sec_spec = ddcl_features.load_dual_ssl_features(
                audio_key,
                primary_cache_suffix=primary_cache_suffix,
                secondary_cache_suffix=secondary_cache_suffix,
                mmap=True,
                preserve_fp16=(expected_dtype == np.float16),
            )
            tensor = ddcl_features.beats_to_dual_ssl_tensor(
                prim_spec,
                sec_spec,
                beat_times,
                n_frames=n_frames,
                out_dtype=expected_dtype,
                preserve_primary_layers=preserve_primary_layers,
            )
        wrote_ssd = False
        if ssd_path is not None:
            tmp_path: pathlib.Path | None = None
            try:
                ssd_path.parent.mkdir(parents=True, exist_ok=True)
                eff_max_cache_bytes = (
                    int(max_cache_bytes)
                    if max_cache_bytes is not None
                    else disk_cache.resolve_cache_max_bytes(
                        ddcl_dataset_cache.BEAT_CACHE_MAX_GIB_ENV_VAR,
                        ddcl_dataset_cache.DEFAULT_BEAT_CACHE_MAX_GIB,
                    )
                )
                if disk_cache.can_write_to_cache(
                    ssd_path.parent,
                    int(tensor.nbytes),
                    min_free_bytes=ddcl_dataset_cache.MIN_BEAT_CACHE_FREE_BYTES,
                    max_bytes=eff_max_cache_bytes,
                    suffixes=(".npy",),
                ):
                    tmp_path = ssd_path.with_name(
                        f".{ssd_path.name}.{os.getpid()}.{threading.get_ident()}.tmp.npy"
                    )
                    with tmp_path.open("wb") as handle:
                        np.save(handle, tensor)
                    tmp_path.replace(ssd_path)
                    disk_cache.record_cache_write(
                        ssd_path.parent,
                        disk_cache.safe_file_size(ssd_path) or int(tensor.nbytes),
                        suffixes=(".npy",),
                    )
                    wrote_ssd = True
            except OSError:
                if tmp_path is not None:
                    with contextlib.suppress(OSError):
                        tmp_path.unlink(missing_ok=True)
        mem_gib = ddcl_dataset_cache.read_system_ram_gib()
        drop_raw_pages = wrote_ssd or (
            mem_gib is not None and mem_gib <= ddcl_dataset_cache.CONSTRAINED_RAM_GIB
        )
        if drop_raw_pages:
            ddcl_dataset_cache.advise_file_dontneed(primary_path)
            ddcl_dataset_cache.advise_file_dontneed(secondary_path)
            if tertiary_path is not None:
                ddcl_dataset_cache.advise_file_dontneed(tertiary_path)
        if wrote_ssd and ssd_path is not None:
            if keep_in_ram and cache.try_reserve_anon_bytes(
                int(tensor.nbytes), already_allocated=True
            ):
                ddcl_dataset_cache.advise_file_dontneed(ssd_path)
                return tensor
            try:
                return np.load(ssd_path, mmap_mode="r", allow_pickle=False)
            except (OSError, ValueError):
                pass
        return tensor

    def _load_prefix(n_beats: int) -> np.ndarray:
        return cache.get_or_load(song_key, _load_full_song)[:n_beats]

    _load_prefix._lazy_cache = cache  # type: ignore[attr-defined]
    _load_prefix._lazy_song_key = song_key  # type: ignore[attr-defined]
    _load_prefix._lazy_ssd_path = ssd_path  # type: ignore[attr-defined]
    _load_prefix._lazy_source_paths = (  # type: ignore[attr-defined]
        (primary_path, secondary_path, tertiary_path)
        if tertiary_path is not None
        else (primary_path, secondary_path)
    )
    return _load_prefix


def resolve_secondary_feature_dim(
    charts: Sequence[ddcl_datasets.DdclChart],
    dataset_config: config.ItgptDatasetConfig,
) -> int:
    """Return secondary SSL feature width attached to Dual/Tri-SSL charts, else 0."""
    if not dataset_config.secondary_mert_cache_suffix or not charts:
        return 0
    return int(getattr(charts[0], "_secondary_feature_dim", 0))


def resolve_tertiary_feature_dim(
    charts: Sequence[ddcl_datasets.DdclChart],
    dataset_config: config.ItgptDatasetConfig,
) -> int:
    """Return tertiary SSL feature width attached to Tri-SSL charts, else 0."""
    if not dataset_config.tertiary_mert_cache_suffix or not charts:
        return 0
    return int(getattr(charts[0], "_tertiary_feature_dim", 0))


def _resolve_dual_ssl_dims(
    *,
    prim_dim: int,
    prim_layers: int,
    sec_dim: int,
    sec_layers: int,
    preserve_primary_layers: bool,
    tert_dim: int = 0,
    tert_layers: int = 1,
) -> tuple[int, int]:
    """Return effective ``(feature_dim, n_mert_layers)`` for Dual/Tri-SSL charts."""
    if tert_dim > 0:
        keep_layers = prim_layers > 1 and (
            preserve_primary_layers
            or (sec_layers == prim_layers and tert_layers == prim_layers)
        )
    else:
        keep_layers = prim_layers > 1 and (
            preserve_primary_layers or sec_layers == prim_layers
        )
    return prim_dim + sec_dim + tert_dim, (prim_layers if keep_layers else 1)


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
    *,
    load_aux_targets: bool = True,
) -> list[ddcl_datasets.DdclChart]:
    """Load charts via the pure-NumPy DDCL beat-grid loader (log-mel or MERT/Dual-SSL).

    Supports both 24-frame (``*.transient_24f.npy``) and 48-slot
    (``*.spectral48.npy``) sidecars when ``transient_cache_suffix`` is set,
    plus Dual-SSL early fusion when ``secondary_mert_cache_suffix`` is set.

    Args:
        dataset_config: ITGPT dataset config.
        split: ``train`` or ``val``.
        load_aux_targets: When False, skip allocating hold/jump/hold-duration
            auxiliary target arrays (left ``None``).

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
        use_struct_bar=dataset_config.use_struct_bar,
        struct_bar_cache_suffix=dataset_config.struct_bar_cache_suffix,
    )
    has_transient = bool(dataset_config.transient_cache_suffix)
    has_stems = bool(dataset_config.stems_cache_suffix)
    has_accomp_hpss = bool(dataset_config.accomp_hpss_cache_suffix)
    has_superflux = bool(dataset_config.superflux_cache_suffix)
    has_secondary = bool(dataset_config.secondary_mert_cache_suffix)
    has_tertiary = bool(dataset_config.tertiary_mert_cache_suffix)
    has_struct_bar = bool(dataset_config.use_struct_bar)
    if (
        not has_transient
        and not has_stems
        and not has_accomp_hpss
        and not has_superflux
        and not has_secondary
        and not has_struct_bar
    ):
        return ddcl_datasets.load_split_charts(
            ddcl_dataset, split, load_aux_targets=load_aux_targets
        )

    ddcl_base = dataclasses.replace(ddcl_dataset, transient_cache_suffix="")
    charts = ddcl_datasets.load_split_charts(
        ddcl_base, split, load_aux_targets=load_aux_targets
    )
    sources = ddcl_datasets.list_split_sources(ddcl_dataset, split)

    use_lazy_dual = bool(
        has_secondary
        and dataset_config.audio_feature_type == ddcl_constants.AUDIO_FEATURE_MERT
        and dataset_config.lazy_mert_cache_size > 0
    )
    base_beat_cache_dir = (
        ddcl_datasets.resolve_beat_mert_cache_dir() if use_lazy_dual else None
    )
    beat_cache_dir, beat_cache_max_bytes = (
        ddcl_dataset_cache.resolve_split_beat_cache_dir(base_beat_cache_dir, split)
        if base_beat_cache_dir is not None
        else (None, None)
    )
    effective_lazy_size = (
        ddcl_datasets.effective_lazy_cache_size(
            dataset_config.lazy_mert_cache_size,
            has_ssd_cache=(beat_cache_dir is not None),
            n_ssl_streams=1 + int(has_secondary) + int(has_tertiary),
            split=split,
            n_frames_per_beat=dataset_config.n_frames_per_beat,
        )
        if use_lazy_dual
        else 0
    )
    dual_lazy_cache = (
        ddcl_datasets.LazyMertBeatCache(
            effective_lazy_size,
            max_anon_songs=ddcl_dataset_cache.resolve_val_anon_cache_cap(split),
            max_anon_bytes=ddcl_dataset_cache.resolve_val_anon_cache_bytes(split),
            min_avail_ram_bytes=ddcl_dataset_cache.resolve_val_anon_min_avail_bytes(
                split
            ),
        )
        if use_lazy_dual
        else None
    )
    has_any_transient = bool(
        has_transient or has_stems or has_accomp_hpss or has_superflux
    )
    use_lazy_transient = bool(
        has_any_transient and (use_lazy_dual or dataset_config.lazy_mert_cache_size > 0)
    )
    transient_lazy_cache: ddcl_dataset_cache.LazyMertBeatCache | None = None
    if use_lazy_transient:
        tr_max_songs, tr_max_bytes, tr_min_avail = (
            ddcl_dataset_cache.resolve_transient_lazy_cache_budget(
                dataset_config.lazy_mert_cache_size,
                split=split,
            )
        )
        transient_lazy_cache = ddcl_dataset_cache.LazyMertBeatCache(
            tr_max_songs,
            max_bytes=tr_max_bytes,
            min_avail_ram_bytes=tr_min_avail,
        )
    target_np_dtype = (
        np.float16
        if dataset_config.mert_cache_dtype == ddcl_constants.MERT_CACHE_DTYPE_FLOAT16
        else np.float32
    )

    checked_fp32_bloat = False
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

            if has_any_transient:
                sidecar_specs_req = (
                    (has_transient, dataset_config.transient_cache_suffix, (32, 48)),
                    (has_stems, dataset_config.stems_cache_suffix, (24, 36)),
                    (has_accomp_hpss, dataset_config.accomp_hpss_cache_suffix, (4,)),
                    (has_superflux, dataset_config.superflux_cache_suffix, (4,)),
                )
                if transient_lazy_cache is not None:
                    validated = [
                        _validate_transient_or_spectral48_header(
                            audio_key, suffix, expected_dim=dims
                        )
                        for enabled, suffix, dims in sidecar_specs_req
                        if enabled
                    ]
                    base_frames = validated[0][1][1]
                    for _, part_shape, _ in validated[1:]:
                        if part_shape[1] != base_frames:
                            raise ValueError(
                                f"Transient/stems frame mismatch for {audio_key}: "
                                f"{validated[0][1]} vs {part_shape}"
                            )
                    max_group_beats = max((c.n_beats for c in group_charts), default=0)
                    base_dtype = validated[0][2]
                    total_dim = sum(shape[2] for _, shape, _ in validated)
                    if max_group_beats > 0:
                        tr_loader = ddcl_dataset_cache.make_lazy_transient_loader(
                            cache=transient_lazy_cache,
                            song_key=f"{src_idx}:{song_key}",
                            sidecar_paths=[p for p, _, _ in validated],
                            max_group_beats=max_group_beats,
                            base_dtype=base_dtype,
                            output_shape_tail=(base_frames, total_dim),
                        )
                        sentinel = np.empty((0, 0, 0), dtype=base_dtype)
                        for c in group_charts:
                            c.transient_features = sentinel
                            c._transient_loader = lambda _fn=tr_loader, _nb=c.n_beats: (
                                _fn(_nb)
                            )
                    else:
                        empty_tr = np.empty(
                            (0, base_frames, total_dim), dtype=base_dtype
                        )
                        empty_tr.setflags(write=False)
                        for c in group_charts:
                            c.transient_features = empty_tr
                else:
                    parts = [
                        _load_transient_or_spectral48_array(
                            audio_key, suffix, expected_dim=dims
                        )
                        for enabled, suffix, dims in sidecar_specs_req
                        if enabled
                    ]
                    if len(parts) >= 2:
                        max_group_beats = max(
                            (c.n_beats for c in group_charts), default=0
                        )
                        padded_parts = [
                            ddcl_datasets._slice_or_pad_transient(p, max_group_beats)
                            for p in parts
                        ]
                        base_dtype = padded_parts[0].dtype
                        base_frames = padded_parts[0].shape[1]
                        for part_arr in padded_parts[1:]:
                            if part_arr.shape[1] != base_frames:
                                raise ValueError(
                                    f"Transient/stems frame mismatch for {audio_key}: "
                                    f"{padded_parts[0].shape} vs {part_arr.shape}"
                                )
                        cast_parts = [padded_parts[0]] + [
                            p.astype(base_dtype, copy=False) for p in padded_parts[1:]
                        ]
                        shared_combined = np.concatenate(cast_parts, axis=-1)
                        shared_combined.setflags(write=False)
                        for c in group_charts:
                            c.transient_features = shared_combined[: c.n_beats]
                    else:
                        only_tr = parts[0]
                        only_tr.setflags(write=False)
                        for c in group_charts:
                            c.transient_features = (
                                ddcl_datasets._slice_or_pad_transient(
                                    only_tr, c.n_beats
                                )
                            )

            if has_struct_bar:
                shared_sb = ddcl_structure.load_struct_bar_features(
                    audio_key,
                    cache_suffix=dataset_config.struct_bar_cache_suffix,
                )
                shared_sb.setflags(write=False)
                for c in group_charts:
                    c.struct_bar = ddcl_structure.slice_or_pad_struct_bar(
                        shared_sb, c.n_beats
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
                    if not checked_fp32_bloat and split == "train":
                        checked_fp32_bloat = True
                        _warn_non_mert_fp32_streams(
                            audio_key,
                            (
                                dataset_config.mert_cache_suffix,
                                dataset_config.secondary_mert_cache_suffix,
                                dataset_config.tertiary_mert_cache_suffix,
                            ),
                            np.dtype(target_np_dtype),
                        )
                    if has_tertiary:
                        prim_shape, sec_shape, tert_shape = (
                            ddcl_features.validate_multi_ssl_features(
                                audio_key,
                                (
                                    dataset_config.mert_cache_suffix,
                                    dataset_config.secondary_mert_cache_suffix,
                                    dataset_config.tertiary_mert_cache_suffix,
                                ),
                            )
                        )
                        tert_dim = int(tert_shape[-1])
                        tert_layers = int(tert_shape[1]) if len(tert_shape) == 3 else 1
                    else:
                        prim_shape, sec_shape = (
                            ddcl_features.validate_dual_ssl_features(
                                audio_key,
                                primary_cache_suffix=dataset_config.mert_cache_suffix,
                                secondary_cache_suffix=dataset_config.secondary_mert_cache_suffix,
                            )
                        )
                        tert_dim = 0
                        tert_layers = 1
                    sec_dim = int(sec_shape[-1])
                    eff_feature_dim, eff_layers = _resolve_dual_ssl_dims(
                        prim_dim=int(prim_shape[-1]),
                        prim_layers=int(prim_shape[1]) if len(prim_shape) == 3 else 1,
                        sec_dim=sec_dim,
                        sec_layers=int(sec_shape[1]) if len(sec_shape) == 3 else 1,
                        preserve_primary_layers=dataset_config.preserve_primary_layers,
                        tert_dim=tert_dim,
                        tert_layers=tert_layers,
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
                                tertiary_cache_suffix=dataset_config.tertiary_mert_cache_suffix,
                                keep_in_ram=ddcl_dataset_cache.should_materialize_lazy_ssl_in_ram(
                                    split
                                ),
                                max_cache_bytes=beat_cache_max_bytes,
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
                                c._ssl_signature_audio_key = str(audio_key)  # type: ignore[attr-defined]
                                c._ssl_signature_suffix = str(  # type: ignore[attr-defined]
                                    dataset_config.secondary_mert_cache_suffix
                                    or dataset_config.mert_cache_suffix
                                )
                            c._secondary_feature_dim = sec_dim  # type: ignore[attr-defined]
                            c._tertiary_feature_dim = tert_dim  # type: ignore[attr-defined]
                            c._primary_n_mert_layers = eff_layers  # type: ignore[attr-defined]
                            c._ssl_feature_dim = eff_feature_dim  # type: ignore[attr-defined]
                else:
                    sec_spec = ddcl_features.load_mert_features(
                        audio_key,
                        cache_suffix=dataset_config.secondary_mert_cache_suffix,
                        preserve_fp16=(target_np_dtype == np.float16),
                    )
                    sec_dim = int(sec_spec.shape[-1])
                    sec_layers = int(sec_spec.shape[1]) if sec_spec.ndim == 3 else 1
                    tert_spec = (
                        ddcl_features.load_mert_features(
                            audio_key,
                            cache_suffix=dataset_config.tertiary_mert_cache_suffix,
                            preserve_fp16=(target_np_dtype == np.float16),
                        )
                        if has_tertiary
                        else None
                    )
                    tert_dim = int(tert_spec.shape[-1]) if tert_spec is not None else 0
                    tert_layers = (
                        int(tert_spec.shape[1])
                        if tert_spec is not None and tert_spec.ndim == 3
                        else 1
                    )
                    for sub_charts in timing_subgroups.values():
                        max_n_beats = max((c.n_beats for c in sub_charts), default=0)
                        sub_times = (
                            ddcl_slots.beat_times_sec(
                                max_n_beats,
                                sub_charts[0].offset_sec,
                                sub_charts[0].effective_timing_segments,
                            )
                            if max_n_beats > 0
                            else None
                        )
                        sub_sec_beats = (
                            ddcl_features.beats_to_mert_tensor(
                                sec_spec,
                                sub_times,
                                n_frames=dataset_config.n_frames_per_beat,
                            )
                            if sub_times is not None
                            else None
                        )
                        sub_tert_beats = (
                            ddcl_features.beats_to_mert_tensor(
                                tert_spec,
                                sub_times,
                                n_frames=dataset_config.n_frames_per_beat,
                            )
                            if sub_times is not None and tert_spec is not None
                            else None
                        )
                        shared_fused: np.ndarray | None = None
                        if sub_sec_beats is not None and sub_charts:
                            longest = max(sub_charts, key=lambda item: item.n_beats)
                            if longest.beat_audio.shape[0] == sub_sec_beats.shape[0]:
                                shared_fused = ddcl_features.fuse_beat_ssl_tensors(
                                    longest.beat_audio,
                                    sub_sec_beats,
                                    tertiary=sub_tert_beats,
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
                                tert_dim=tert_dim,
                                tert_layers=tert_layers,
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
                                tert_beats = (
                                    ddcl_features.beats_to_mert_tensor(
                                        tert_spec,
                                        c_times,
                                        n_frames=dataset_config.n_frames_per_beat,
                                    )
                                    if tert_spec is not None
                                    else None
                                )
                                fused = ddcl_features.fuse_beat_ssl_tensors(
                                    c.beat_audio,
                                    sec_beats,
                                    tertiary=tert_beats,
                                    dtype=target_np_dtype,
                                    preserve_primary_layers=dataset_config.preserve_primary_layers,
                                )
                                fused.setflags(write=False)
                                c.beat_audio = fused
                            c._secondary_feature_dim = sec_dim  # type: ignore[attr-defined]
                            c._tertiary_feature_dim = tert_dim  # type: ignore[attr-defined]
                            c._primary_n_mert_layers = eff_layers  # type: ignore[attr-defined]
                            c._ssl_feature_dim = eff_feature_dim  # type: ignore[attr-defined]

            chart_idx += len(group)
    if chart_idx != len(charts):
        raise RuntimeError(
            f"Loaded chart count ({len(charts)}) != split manifest rows ({chart_idx})"
        )
    return charts
