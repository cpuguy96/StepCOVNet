"""Persistent content-keyed local SSD cache for Stage-2 selection aux/motif/pooled."""

from __future__ import annotations

import contextlib
import ctypes
import gc
import hashlib
import json
import math
import os
import pathlib
import shutil
import tempfile
import zipfile
from collections.abc import Callable, Sequence
from typing import Any, cast

import numpy as np
from numpy.lib import format as np_format

from stepcovnet.ssl import features as ssl_features
from stepcovnet.stage2 import config, constants, motif
from stepcovnet.stage2.datasets import chart as chart_mod

AUX_CACHE_ENV_VAR = "STEPCOVNET_AUX_CACHE_DIR"
POOLED_MMAP_ENV_VAR = "STEPCOVNET_POOLED_MMAP"
POOLED_RAM_HEADROOM_GIB_ENV_VAR = "STEPCOVNET_POOLED_RAM_HEADROOM_GIB"
MIN_POOLED_CACHE_FREE_BYTES = 8 * 1024 * 1024 * 1024
_POOLED_RAM_HEADROOM_BYTES = 16 * 1024 * 1024 * 1024
_POOLED_MMAP_MIN_BYTES = 2 * 1024 * 1024 * 1024
_POOLED_RAM_LOG_MIN_BYTES = 512 * 1024 * 1024
_CACHE_SCHEMA_VERSION = 1
_DISABLE_ENV_VALUES = frozenset({"0", "false", "no", "off", "disable", "disabled"})
_ENABLE_ENV_VALUES = frozenset(
    {"1", "true", "yes", "on", "enable", "enabled", "always"}
)


def _available_ram_bytes() -> int | None:
    """Return available host RAM in bytes, or ``None`` if unavailable."""
    try:
        with pathlib.Path("/proc/meminfo").open(encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
    except OSError:
        pass
    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return int(pages) * int(page_size)
    except (AttributeError, OSError, ValueError):
        pass
    return None


def _pooled_ram_headroom_bytes() -> int:
    """Return host RAM headroom floor for keeping ``.pooled.npy`` in RAM."""
    raw = os.environ.get(POOLED_RAM_HEADROOM_GIB_ENV_VAR)
    if raw is not None:
        stripped = raw.strip()
        if stripped:
            try:
                gib = float(stripped)
            except ValueError:
                gib = -1.0
            if math.isfinite(gib) and gib >= 0.0:
                return int(gib * float(1024**3))
    return _POOLED_RAM_HEADROOM_BYTES


def _advise_dontneed(path: pathlib.Path) -> bool:
    """Drop OS page-cache pages for ``path`` via ``POSIX_FADV_DONTNEED``."""
    fadvise = getattr(os, "posix_fadvise", None)
    advice = getattr(os, "POSIX_FADV_DONTNEED", None)
    if fadvise is None or advice is None:
        return False
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            fadvise(fd, 0, 0, int(advice))
        finally:
            os.close(fd)
        return True
    except OSError:
        return False


def _malloc_trim() -> None:
    """Run Python GC and best-effort glibc ``malloc_trim(0)``."""
    gc.collect()
    with contextlib.suppress(OSError, AttributeError):
        ctypes.CDLL("libc.so.6").malloc_trim(0)


def _should_mmap_pooled(
    pooled_path: pathlib.Path,
    *,
    already_in_ram: bool = False,
) -> bool:
    """Use read-only ``mmap`` when keeping ``.pooled.npy`` leaves too little RAM.

    Honors ``STEPCOVNET_POOLED_MMAP`` (``1`` forces mmap, ``0`` forces RAM)
    and ``STEPCOVNET_POOLED_RAM_HEADROOM_GIB`` (default ``16 GiB`` headroom).

    Args:
        pooled_path: Path to the ``.pooled.npy`` bundle on disk.
        already_in_ram: True when the pooled arrays are already resident in host
            RAM (so ``MemAvailable`` already reflects their footprint).

    Returns:
        True if the bundle should be mapped read-only from disk instead of kept
        or loaded directly in RAM.
    """
    override = os.environ.get(POOLED_MMAP_ENV_VAR)
    if override is not None:
        low = override.strip().lower()
        if low in _ENABLE_ENV_VALUES:
            return True
        if low in _DISABLE_ENV_VALUES or low == "never":
            return False
    try:
        size_bytes = int(pooled_path.stat().st_size)
    except OSError:
        return False
    headroom = _pooled_ram_headroom_bytes()
    avail = _available_ram_bytes()
    if avail is None or avail <= 0:
        return (not already_in_ram) and (size_bytes >= _POOLED_MMAP_MIN_BYTES)
    if already_in_ram:
        return avail < headroom
    return (avail - size_bytes) < headroom


def _default_cache_dir() -> pathlib.Path:
    """Return the default user cache directory for Stage-2 aux artifacts."""
    return pathlib.Path.home() / ".cache" / "stepcovnet" / "selection_aux_cache" / "v1"


def resolve_cache_dir() -> pathlib.Path | None:
    """Resolve and verify the writable disk cache directory, or ``None`` if disabled.

    Reads ``STEPCOVNET_AUX_CACHE_DIR`` (defaults to
    ``~/.cache/stepcovnet/selection_aux_cache/v1``). Returns ``None`` when
    explicitly disabled (``0``/``false``/``off``) or when the target directory
    cannot be created or written.
    """
    raw = os.environ.get(AUX_CACHE_ENV_VAR)
    if raw is not None:
        stripped = raw.strip()
        if stripped.lower() in _DISABLE_ENV_VALUES:
            return None
        cache_dir = (
            pathlib.Path(stripped).expanduser() if stripped else _default_cache_dir()
        )
    else:
        cache_dir = _default_cache_dir()
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    if not os.access(cache_dir, os.R_OK | os.W_OK | os.X_OK):
        return None
    return cache_dir


def _stat_file(path_str: str) -> tuple[str, int | None, int | None]:
    """Return ``(path, size, mtime_ns)`` or ``(path, None, None)`` if missing."""
    try:
        st = pathlib.Path(path_str).stat()
    except OSError:
        return (path_str, None, None)
    return (path_str, int(st.st_size), int(st.st_mtime_ns))


def _resolve_mert_sidecar_path(
    audio_path: str,
    *,
    features_dir: str,
    data_root: str,
    suffix: str,
    mirror_root: str,
) -> str:
    """Resolve the MERT/SSL ``.npy`` sidecar path matching ``loader._load_mert_array``."""
    if not audio_path or not pathlib.Path(audio_path).name:
        return ""
    eff_root = data_root
    if not eff_root:
        parents = pathlib.Path(audio_path).parents
        if len(parents) >= 3:
            eff_root = str(parents[2])
    npy_path = ssl_features.mert_npy_path(
        audio_path,
        features_dir=features_dir,
        data_root=eff_root,
        suffix=suffix,
    )
    if mirror_root and eff_root:
        try:
            rel = (
                pathlib.Path(npy_path)
                .resolve()
                .relative_to(pathlib.Path(eff_root).resolve())
            )
            cand = pathlib.Path(mirror_root) / pathlib.Path(eff_root).name / rel
            if cand.is_file():
                return str(cand)
        except (OSError, ValueError):
            pass
    return npy_path


def _candidate_source_roots(
    dataset_config: config.SelectionDatasetConfig,
) -> list[tuple[pathlib.Path, str]]:
    """Return ``(resolved_root, raw_root)`` pairs ordered longest-first."""
    raw_roots: list[str] = []
    if dataset_config.data_root:
        raw_roots.append(dataset_config.data_root)
    for _, extra_root in dataset_config.extra_sources:
        if extra_root:
            raw_roots.append(extra_root)
    pairs = [(pathlib.Path(root).resolve(), root) for root in raw_roots]
    pairs.sort(key=lambda item: len(str(item[0])), reverse=True)
    return pairs


def _resolve_chart_data_root(
    audio_path: str,
    dataset_config: config.SelectionDatasetConfig,
    candidate_roots: Sequence[tuple[pathlib.Path, str]],
) -> str:
    """Resolve the source root matching ``audio_path`` across primary and ``extra_sources``."""
    if not dataset_config.extra_sources:
        return dataset_config.data_root
    if audio_path and candidate_roots:
        audio_res = pathlib.Path(audio_path).resolve()
        for root_res, raw_root in candidate_roots:
            if audio_res.is_relative_to(root_res):
                return raw_root
    return dataset_config.data_root


def build_cache_key(
    charts: Sequence[chart_mod.SelectionChart],
    dataset_config: config.SelectionDatasetConfig,
    *,
    motif_k: int,
) -> str | None:
    """Build a deterministic SHA-256 cache key, or ``None`` if uncacheable.

    Skips caching (returns ``None``) when no audio-derived caches are active or
    when an audio-enabled dataset references purely synthetic in-memory charts
    with no audio/feature files on disk.

    Args:
        charts: Loaded selection charts in deterministic order.
        dataset_config: Selection dataset configuration.
        motif_k: Effective Motif top-``K`` candidate pool size.

    Returns:
        Hex SHA-256 digest string, or ``None`` when disk caching is skipped.
    """
    if not charts:
        return None
    need_audio_caches = bool(
        dataset_config.use_mert_accent_input
        or dataset_config.use_sustain_to_next_input
        or dataset_config.use_motif_input
        or dataset_config.audio_feature_type == constants.AUDIO_TYPE_MERT
    )
    if not need_audio_caches:
        return None

    mirror_root = os.environ.get("STEPCOVNET_MERT_MIRROR_DIR", "").strip()
    is_mert = dataset_config.audio_feature_type == constants.AUDIO_TYPE_MERT
    candidate_roots = (
        _candidate_source_roots(dataset_config)
        if (is_mert and dataset_config.extra_sources)
        else []
    )
    seen_songs: set[tuple[str, str]] = set()
    audio_stats: list[list[Any]] = []
    any_file_on_disk = False

    for chart in charts:
        song_ident = (chart.song_key, chart.audio_path)
        if song_ident in seen_songs:
            continue
        seen_songs.add(song_ident)
        entry_stats: list[Any] = [chart.song_key, list(_stat_file(chart.audio_path))]
        if entry_stats[-1][1] is not None:
            any_file_on_disk = True
        if is_mert:
            chart_root = _resolve_chart_data_root(
                chart.audio_path, dataset_config, candidate_roots
            )
            primary_npy = _resolve_mert_sidecar_path(
                chart.audio_path,
                features_dir=dataset_config.mert_features_dir,
                data_root=chart_root,
                suffix=dataset_config.mert_file_suffix,
                mirror_root=mirror_root,
            )
            p_stat = _stat_file(primary_npy)
            entry_stats.append(list(p_stat))
            if p_stat[1] is not None:
                any_file_on_disk = True
            if dataset_config.secondary_mert_file_suffix:
                sec_npy = _resolve_mert_sidecar_path(
                    chart.audio_path,
                    features_dir=dataset_config.mert_features_dir,
                    data_root=chart_root,
                    suffix=dataset_config.secondary_mert_file_suffix,
                    mirror_root=mirror_root,
                )
                s_stat = _stat_file(sec_npy)
                entry_stats.append(list(s_stat))
                if s_stat[1] is not None:
                    any_file_on_disk = True
        audio_stats.append(entry_stats)

    if (
        dataset_config.audio_feature_type != constants.AUDIO_TYPE_NONE
        and not any_file_on_disk
    ):
        return None

    payload = {
        "version": _CACHE_SCHEMA_VERSION,
        "audio_feature_type": dataset_config.audio_feature_type,
        "audio_cache_dtype": dataset_config.audio_cache_dtype,
        "mert_features_dir": dataset_config.mert_features_dir,
        "mert_file_suffix": dataset_config.mert_file_suffix,
        "secondary_mert_file_suffix": dataset_config.secondary_mert_file_suffix,
        "audio_radius": int(dataset_config.audio_radius),
        "ddcl_audio_steps": int(dataset_config.ddcl_audio_steps),
        "use_mert_accent_input": bool(dataset_config.use_mert_accent_input),
        "use_sustain_to_next_input": bool(dataset_config.use_sustain_to_next_input),
        "use_motif_input": bool(dataset_config.use_motif_input),
        "motif_version": int(dataset_config.motif_version),
        "motif_min_lag_beats": float(dataset_config.motif_min_lag_beats),
        "motif_min_sim": float(dataset_config.motif_min_sim),
        "motif_top_k": int(motif_k),
        "motif_fallback_min_lag_beats": dataset_config.active_motif_fallback_min_lag_beats,
        "fallback_min_sim": float(motif.DEFAULT_MOTIF_FALLBACK_MIN_SIM),
        "charts": [
            [
                c.song_key,
                c.difficulty,
                int(c.n_steps),
                float(c.bpm),
                c.audio_path,
            ]
            for c in charts
        ],
        "audio_files": audio_stats,
    }
    hasher = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    for c in charts:
        for arr in (
            c.times_sec,
            c.beats,
            c.delta_beat_prev,
            c.delta_beat_next,
            c.beat_phase,
        ):
            raw_bytes = np.ascontiguousarray(arr).tobytes()
            hasher.update(len(raw_bytes).to_bytes(8, "little"))
            hasher.update(raw_bytes)
    return hasher.hexdigest()


def _motif_cache_key(
    dataset_config: config.SelectionDatasetConfig,
    motif_k: int,
) -> tuple[float, float, int, float | None, float]:
    """Build the exact ``SelectionChart._motif_index_cache`` key tuple."""
    fb = dataset_config.active_motif_fallback_min_lag_beats
    return (
        float(dataset_config.motif_min_lag_beats),
        float(dataset_config.motif_min_sim),
        int(motif_k),
        float(fb) if fb is not None else None,
        float(motif.DEFAULT_MOTIF_FALLBACK_MIN_SIM),
    )


def _atomic_write(target_path: pathlib.Path, writer_fn: Callable[[Any], None]) -> None:
    """Write ``target_path`` via same-directory temp file and ``Path.replace``."""
    tmp_path: pathlib.Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target_path.parent,
            prefix=f".{target_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = pathlib.Path(handle.name)
            writer_fn(handle)
            handle.flush()
        tmp_path.replace(target_path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink()


def _load_core_bundle(
    core_path: pathlib.Path,
    cache_key: str,
    charts: Sequence[chart_mod.SelectionChart],
    dataset_config: config.SelectionDatasetConfig,
    *,
    motif_k: int,
) -> bool:
    """Load and validate ``.core.npz``, populating per-chart caches atomically."""
    need_accent = bool(dataset_config.use_mert_accent_input)
    need_s2n = bool(dataset_config.use_sustain_to_next_input)
    need_motif = bool(dataset_config.use_motif_input)
    if not (need_accent or need_s2n or need_motif):
        return True
    if not core_path.is_file():
        return False

    expected_counts = np.asarray([c.n_steps for c in charts], dtype=np.int64)
    total_steps = int(expected_counts.sum())
    r_key = int(dataset_config.audio_radius)

    try:
        with np.load(core_path, allow_pickle=False) as npz:
            if str(npz["cache_key"].item()) != cache_key:
                return False
            if int(npz["radius"].item()) != r_key:
                return False
            if not np.array_equal(npz["step_counts"], expected_counts):
                return False

            accent_all: np.ndarray | None = None
            s2n_all: np.ndarray | None = None
            m_idx_all: np.ndarray | None = None
            m_sim_all: np.ndarray | None = None
            m_lag_all: np.ndarray | None = None

            if need_accent:
                accent_all = np.asarray(npz["mert_accent"], dtype=np.float32)
                if accent_all.shape != (total_steps, motif.MERT_ACCENT_DIM):
                    return False
            if need_s2n:
                s2n_all = np.asarray(npz["sustain_to_next"], dtype=np.float32)
                if s2n_all.shape != (total_steps, motif.SUSTAIN_TO_NEXT_DIM):
                    return False
            if need_motif:
                if int(motif_k) > 1:
                    m_idx_all = np.asarray(npz["motif_cand_idx"], dtype=np.int64)
                    m_sim_all = np.asarray(npz["motif_cand_sim"], dtype=np.float32)
                    m_lag_all = np.asarray(npz["motif_cand_beat_lag"], dtype=np.float32)
                    expected_shape = (total_steps, int(motif_k))
                else:
                    m_idx_all = np.asarray(npz["motif_match_idx"], dtype=np.int64)
                    m_sim_all = np.asarray(npz["motif_match_sim"], dtype=np.float32)
                    m_lag_all = np.asarray(
                        npz["motif_match_beat_lag"], dtype=np.float32
                    )
                    expected_shape = (total_steps,)
                if (
                    m_idx_all.shape != expected_shape
                    or m_sim_all.shape != expected_shape
                    or m_lag_all.shape != expected_shape
                ):
                    return False
    except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile):
        return False

    offsets = np.zeros(len(charts) + 1, dtype=np.int64)
    np.cumsum(expected_counts, out=offsets[1:])
    m_key = _motif_cache_key(dataset_config, motif_k)

    for i, chart in enumerate(charts):
        start, end = int(offsets[i]), int(offsets[i + 1])
        if accent_all is not None:
            acc = accent_all[start:end]
            acc.setflags(write=False)
            chart._mert_accent_cache = (r_key, acc)
        if s2n_all is not None:
            s2n = s2n_all[start:end]
            s2n.setflags(write=False)
            chart._sustain_to_next_cache = (r_key, s2n)
        if m_idx_all is not None and m_sim_all is not None and m_lag_all is not None:
            ci = m_idx_all[start:end]
            cs = m_sim_all[start:end]
            cl = m_lag_all[start:end]
            if int(motif_k) > 1:
                idx = motif.CausalMotifIndex(
                    match_idx=ci[:, 0].copy(),
                    match_sim=cs[:, 0].copy(),
                    match_beat_lag=cl[:, 0].copy(),
                    cand_idx=ci,
                    cand_sim=cs,
                    cand_beat_lag=cl,
                )
            else:
                idx = motif.CausalMotifIndex(
                    match_idx=ci,
                    match_sim=cs,
                    match_beat_lag=cl,
                )
            chart._motif_index_cache = (m_key, idx)
    return True


def _load_pooled_bundle(
    pooled_path: pathlib.Path,
    charts: Sequence[chart_mod.SelectionChart],
    dataset_config: config.SelectionDatasetConfig,
    *,
    force_mmap: bool = False,
) -> bool:
    """Load and validate ``.pooled.npy``, populating ``_ddcl_mert_pooled_cache``."""
    if not pooled_path.is_file():
        return False

    expected_counts = np.asarray([c.n_steps for c in charts], dtype=np.int64)
    total_steps = int(expected_counts.sum())
    expected_dtype = (
        np.float16 if dataset_config.audio_cache_dtype == "float16" else np.float32
    )
    r_key = int(dataset_config.audio_radius)

    try:
        size_bytes = int(pooled_path.stat().st_size)
    except OSError:
        size_bytes = 0
    avail_before = _available_ram_bytes()
    headroom_bytes = _pooled_ram_headroom_bytes()
    use_mmap = force_mmap or _should_mmap_pooled(pooled_path)
    try:
        pooled_all = np.load(
            pooled_path,
            mmap_mode="r" if use_mmap else None,
            allow_pickle=False,
        )
    except (OSError, ValueError, EOFError):
        return False

    dropped_page_cache = False
    if not use_mmap:
        dropped_page_cache = _advise_dontneed(pooled_path)
        if size_bytes >= _POOLED_MMAP_MIN_BYTES:
            _malloc_trim()
    if size_bytes >= _POOLED_RAM_LOG_MIN_BYTES:
        avail_str = (
            f"{avail_before / float(1024**3):.2f}GiB"
            if avail_before is not None
            else "unknown"
        )
        print(
            f"[selection_aux] pooled load mode={'mmap' if use_mmap else 'ram'} "
            f"size={size_bytes / float(1024**3):.2f}GiB avail={avail_str} "
            f"headroom={headroom_bytes / float(1024**3):.1f}GiB "
            f"fadvise_dontneed={dropped_page_cache}",
            flush=True,
        )

    if (
        pooled_all.ndim < 3
        or int(pooled_all.shape[0]) != total_steps
        or int(pooled_all.shape[1]) != 2
        or pooled_all.dtype != expected_dtype
    ):
        return False

    offsets = np.zeros(len(charts) + 1, dtype=np.int64)
    np.cumsum(expected_counts, out=offsets[1:])
    for i, chart in enumerate(charts):
        start, end = int(offsets[i]), int(offsets[i + 1])
        slc = pooled_all[start:end]
        if slc.flags.writeable:
            slc.setflags(write=False)
        chart._ddcl_mert_pooled_cache = (r_key, slc)
    return True


def try_load_cached_aux(
    cache_dir: pathlib.Path,
    cache_key: str,
    charts: Sequence[chart_mod.SelectionChart],
    dataset_config: config.SelectionDatasetConfig,
    *,
    motif_k: int,
    need_pooled: bool,
) -> tuple[bool, bool]:
    """Attempt to restore precomputed aux/motif and pooled caches from ``cache_dir``.

    Args:
        cache_dir: Writable disk cache directory.
        cache_key: SHA-256 content key from :func:`build_cache_key`.
        charts: Loaded selection charts to populate.
        dataset_config: Selection dataset configuration.
        motif_k: Effective Motif top-``K`` candidate pool size.
        need_pooled: Whether ``_ddcl_mert_pooled_cache`` is required.

    Returns:
        Tuple ``(core_hit, pooled_hit)``.
    """
    core_path = cache_dir / f"{cache_key}.core.npz"
    core_hit = _load_core_bundle(
        core_path,
        cache_key,
        charts,
        dataset_config,
        motif_k=motif_k,
    )
    pooled_hit = True
    if need_pooled:
        pooled_path = cache_dir / f"{cache_key}.pooled.npy"
        pooled_hit = _load_pooled_bundle(pooled_path, charts, dataset_config)
    return core_hit, pooled_hit


def save_cached_aux(
    cache_dir: pathlib.Path,
    cache_key: str,
    charts: Sequence[chart_mod.SelectionChart],
    dataset_config: config.SelectionDatasetConfig,
    *,
    motif_k: int,
    need_pooled: bool,
) -> tuple[bool, bool]:
    """Persist computed aux/motif and optional pooled caches atomically to disk.

    Args:
        cache_dir: Writable disk cache directory.
        cache_key: SHA-256 content key from :func:`build_cache_key`.
        charts: Selection charts with warmed caches.
        dataset_config: Selection dataset configuration.
        motif_k: Effective Motif top-``K`` candidate pool size.
        need_pooled: Whether to also persist ``ddcl_mert_pooled`` when free
            disk space exceeds ``8 GiB``.

    Returns:
        Tuple ``(core_saved, pooled_saved)``.
    """
    r_key = int(dataset_config.audio_radius)
    step_counts = np.asarray([c.n_steps for c in charts], dtype=np.int64)
    core_saved = False
    pooled_saved = False

    need_accent = bool(dataset_config.use_mert_accent_input)
    need_s2n = bool(dataset_config.use_sustain_to_next_input)
    need_motif = bool(dataset_config.use_motif_input)
    core_path = cache_dir / f"{cache_key}.core.npz"
    if (need_accent or need_s2n or need_motif) and not core_path.is_file():
        arrays: dict[str, np.ndarray] = {
            "cache_key": np.asarray(cache_key),
            "radius": np.asarray(r_key, dtype=np.int64),
            "step_counts": step_counts,
        }
        ready = True
        if need_accent:
            acc_parts = [
                c._mert_accent_cache[1]
                for c in charts
                if c._mert_accent_cache is not None and c._mert_accent_cache[0] == r_key
            ]
            if len(acc_parts) != len(charts):
                ready = False
            else:
                arrays["mert_accent"] = np.concatenate(acc_parts, axis=0).astype(
                    np.float32, copy=False
                )
        if ready and need_s2n:
            s2n_parts = [
                c._sustain_to_next_cache[1]
                for c in charts
                if c._sustain_to_next_cache is not None
                and c._sustain_to_next_cache[0] == r_key
            ]
            if len(s2n_parts) != len(charts):
                ready = False
            else:
                arrays["sustain_to_next"] = np.concatenate(s2n_parts, axis=0).astype(
                    np.float32, copy=False
                )
        if ready and need_motif:
            m_key = _motif_cache_key(dataset_config, motif_k)
            m_parts = [
                c._motif_index_cache[1]
                for c in charts
                if c._motif_index_cache is not None and c._motif_index_cache[0] == m_key
            ]
            if len(m_parts) != len(charts):
                ready = False
            elif int(motif_k) > 1:
                if any(
                    m.cand_idx is None or m.cand_sim is None or m.cand_beat_lag is None
                    for m in m_parts
                ):
                    ready = False
                else:
                    arrays["motif_cand_idx"] = np.concatenate(
                        [m.cand_idx for m in m_parts if m.cand_idx is not None], axis=0
                    ).astype(np.int64, copy=False)
                    arrays["motif_cand_sim"] = np.concatenate(
                        [m.cand_sim for m in m_parts if m.cand_sim is not None], axis=0
                    ).astype(np.float32, copy=False)
                    arrays["motif_cand_beat_lag"] = np.concatenate(
                        [
                            m.cand_beat_lag
                            for m in m_parts
                            if m.cand_beat_lag is not None
                        ],
                        axis=0,
                    ).astype(np.float32, copy=False)
            else:
                arrays["motif_match_idx"] = np.concatenate(
                    [m.match_idx for m in m_parts], axis=0
                ).astype(np.int64, copy=False)
                arrays["motif_match_sim"] = np.concatenate(
                    [m.match_sim for m in m_parts], axis=0
                ).astype(np.float32, copy=False)
                arrays["motif_match_beat_lag"] = np.concatenate(
                    [m.match_beat_lag for m in m_parts], axis=0
                ).astype(np.float32, copy=False)
        if ready:
            try:
                _atomic_write(core_path, lambda f: cast(Any, np.savez)(f, **arrays))
                core_saved = True
            except OSError:
                core_saved = False

    pooled_path = cache_dir / f"{cache_key}.pooled.npy"
    if need_pooled and not pooled_path.is_file():
        pooled_parts = [
            c._ddcl_mert_pooled_cache[1]
            for c in charts
            if c._ddcl_mert_pooled_cache is not None
            and c._ddcl_mert_pooled_cache[0] == r_key
        ]
        if len(pooled_parts) == len(charts):
            tail_shapes = {arr.shape[1:] for arr in pooled_parts if arr.shape[0] > 0}
            if len(tail_shapes) == 1:
                pooled_nbytes = sum(int(arr.nbytes) for arr in pooled_parts)
                try:
                    free_bytes = int(shutil.disk_usage(cache_dir).free)
                except OSError:
                    free_bytes = 0
                if free_bytes > MIN_POOLED_CACHE_FREE_BYTES and free_bytes > (
                    pooled_nbytes + 1024 * 1024 * 1024
                ):
                    try:

                        def _stream_pooled(f: Any) -> None:
                            total_rows = sum(int(arr.shape[0]) for arr in pooled_parts)
                            out_dtype = np.result_type(
                                *(arr.dtype for arr in pooled_parts)
                            )
                            tail_shape = next(iter(tail_shapes))
                            np_format.write_array_header_2_0(
                                f,
                                {
                                    "descr": np_format.dtype_to_descr(out_dtype),
                                    "fortran_order": False,
                                    "shape": (total_rows, *tail_shape),
                                },
                            )
                            for arr in pooled_parts:
                                if arr.shape[0] > 0:
                                    f.write(
                                        np.ascontiguousarray(
                                            arr, dtype=out_dtype
                                        ).tobytes()
                                    )

                        _atomic_write(pooled_path, _stream_pooled)
                        pooled_saved = True
                        if _should_mmap_pooled(pooled_path, already_in_ram=True):
                            del pooled_parts
                            if _load_pooled_bundle(
                                pooled_path,
                                charts,
                                dataset_config,
                                force_mmap=True,
                            ):
                                _malloc_trim()
                        else:
                            _advise_dontneed(pooled_path)
                            _malloc_trim()
                    except OSError:
                        pooled_saved = False

    return core_saved, pooled_saved


__all__ = [
    "AUX_CACHE_ENV_VAR",
    "MIN_POOLED_CACHE_FREE_BYTES",
    "POOLED_MMAP_ENV_VAR",
    "POOLED_RAM_HEADROOM_GIB_ENV_VAR",
    "build_cache_key",
    "resolve_cache_dir",
    "save_cached_aux",
    "try_load_cached_aux",
]
