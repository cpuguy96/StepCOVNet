"""Content-key generation, atomic file writes, and core bundle I/O for aux cache."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import pathlib
import tempfile
import zipfile
from collections.abc import Callable, Sequence
from typing import Any, cast

import numpy as np

from stepcovnet.ssl import features as ssl_features
from stepcovnet.stage2 import config, constants, motif
from stepcovnet.stage2.datasets import aux_disk_cache_offline, aux_shard_keys
from stepcovnet.stage2.datasets import chart as chart_mod

_CACHE_SCHEMA_VERSION = 1
_AUX_INDEX_VERSION = aux_shard_keys._AUX_INDEX_VERSION
_sample_file_digest = aux_shard_keys._sample_file_digest
build_chart_reuse_keys = aux_shard_keys.build_chart_reuse_keys
build_feature_spec_payload = aux_shard_keys.build_feature_spec_payload
compute_chart_timeline_hash = aux_disk_cache_offline.compute_chart_timeline_hash


def _is_poisoned_zero_sidecar(
    arr: np.ndarray,
    *,
    total_steps: int,
    has_multi_step: bool,
    allow_env: str,
    label: str,
) -> bool:
    """Return True if a cached sidecar feature array is identically zero when required."""
    if (
        total_steps <= 0
        or not has_multi_step
        or os.environ.get(allow_env, "").strip() == "1"
    ):
        return False
    if np.any(arr):
        return False
    print(
        f"[selection_aux] rejecting poisoned all-zero '{label}' cache; rebuilding.",
        flush=True,
    )
    return True


def _stat_file(path_str: str) -> tuple[str, int | None, int | None]:
    """Return ``(path, size, mtime_ns)`` or ``(path, None, None)`` if missing."""
    if not path_str:
        return (path_str, None, None)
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


def _peek_npy_first_dim(path_str: str) -> int | None:
    """Return ``shape[0]`` of an ``.npy`` file without reading its array data."""
    if not path_str or not pathlib.Path(path_str).is_file():
        return None
    try:
        arr = np.load(path_str, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError, EOFError):
        return None
    try:
        return int(arr.shape[0]) if arr.ndim >= 1 else 0
    finally:
        mm = getattr(arr, "_mmap", None)
        if mm is not None:
            with contextlib.suppress(OSError, ValueError):
                mm.close()


def peek_song_audio_n_frames(
    chart: chart_mod.SelectionChart,
    dataset_config: config.SelectionDatasetConfig,
    candidate_roots: Sequence[tuple[pathlib.Path, str]],
    mirror_root: str,
) -> int | None:
    """Peek frame count ``F`` for a MERT/SSL chart sidecar without loading data."""
    if dataset_config.audio_feature_type != constants.AUDIO_TYPE_MERT:
        return None
    eff_root = _resolve_chart_data_root(
        chart.audio_path, dataset_config, candidate_roots
    )
    primary = _resolve_mert_sidecar_path(
        chart.audio_path,
        features_dir=dataset_config.mert_features_dir,
        data_root=eff_root,
        suffix=dataset_config.mert_file_suffix,
        mirror_root=mirror_root,
    )
    n_frames = _peek_npy_first_dim(primary)
    if n_frames is None:
        return None
    sec_suffix = str(dataset_config.secondary_mert_file_suffix or "").strip()
    if sec_suffix:
        secondary = _resolve_mert_sidecar_path(
            chart.audio_path,
            features_dir=dataset_config.mert_features_dir,
            data_root=eff_root,
            suffix=sec_suffix,
            mirror_root=mirror_root,
        )
        n_sec = _peek_npy_first_dim(secondary)
        if n_sec is not None:
            n_frames = min(n_frames, n_sec)
    return n_frames


def build_cache_key(
    charts: Sequence[chart_mod.SelectionChart],
    dataset_config: config.SelectionDatasetConfig,
    *,
    motif_k: int,
) -> str | None:
    """Build a deterministic SHA-256 cache key, or ``None`` if uncacheable."""
    if not charts:
        return None
    need_audio_caches = bool(
        dataset_config.use_mert_accent_input
        or dataset_config.use_sustain_to_next_input
        or dataset_config.use_local_audio_sim_input
        or dataset_config.use_drum_local_sim_input
        or dataset_config.use_chroma_contour_sim_input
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
    seen_songs: set[tuple[str, str, bool, bool]] = set()
    audio_stats: list[list[Any]] = []
    any_file_on_disk = False

    for chart in charts:
        if dataset_config.use_drum_local_sim_input and chart.stems48_44k is not None:
            return None
        if dataset_config.use_chroma_contour_sim_input and chart.chroma is not None:
            return None
        disallow_flag = (
            bool(chart.disallow_sibling_stems48)
            if dataset_config.use_drum_local_sim_input
            else False
        )
        disallow_chroma_flag = (
            bool(chart.disallow_sibling_chroma)
            if dataset_config.use_chroma_contour_sim_input
            else False
        )
        song_ident = (
            chart.song_key,
            chart.audio_path,
            disallow_flag,
            disallow_chroma_flag,
        )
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
        if dataset_config.use_drum_local_sim_input:
            from stepcovnet.stage2.kind_planner import features as kpf  # noqa: PLC0415

            stems_p = (
                None
                if (disallow_flag or not chart.audio_path)
                else kpf.resolve_stems48_44k_path(chart.audio_path)
            )
            st_stat = _stat_file(str(stems_p) if stems_p is not None else "")
            entry_stats.append([disallow_flag, *st_stat])
            if st_stat[1] is not None:
                any_file_on_disk = True
        if dataset_config.use_chroma_contour_sim_input:
            chroma_p = (
                None
                if (disallow_chroma_flag or not chart.audio_path)
                else motif.resolve_chroma_path(chart.audio_path)
            )
            ch_stat = _stat_file(str(chroma_p) if chroma_p is not None else "")
            mcache_stat: tuple[str, int | None, int | None] = ("", None, None)
            if chroma_p is None and not disallow_chroma_flag and chart.audio_path:
                disk_dir = motif.resolve_chroma_disk_cache_dir()
                if disk_dir is not None:
                    from stepcovnet.musicality import (  # noqa: PLC0415
                        audio as musicality_audio,
                    )

                    mp = musicality_audio._musicality_audio_cache_path(
                        pathlib.Path(chart.audio_path),
                        disk_dir,
                        sr=int(chart.chroma_sr),
                        hop_length=int(chart.chroma_hop_length),
                    )
                    mcache_stat = _stat_file(str(mp) if mp is not None else "")
            entry_stats.append(
                [
                    disallow_chroma_flag,
                    int(chart.chroma_sr),
                    int(chart.chroma_hop_length),
                    *ch_stat,
                    *mcache_stat,
                ]
            )
            if ch_stat[1] is not None or mcache_stat[1] is not None:
                any_file_on_disk = True
        audio_stats.append(entry_stats)

    if (
        dataset_config.audio_feature_type != constants.AUDIO_TYPE_NONE
        or dataset_config.use_drum_local_sim_input
        or dataset_config.use_chroma_contour_sim_input
    ) and not any_file_on_disk:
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
    if dataset_config.use_local_audio_sim_input:
        payload["use_local_audio_sim_input"] = True
    if dataset_config.use_drum_local_sim_input:
        payload["use_drum_local_sim_input"] = True
    if dataset_config.use_chroma_contour_sim_input:
        payload["use_chroma_contour_sim_input"] = True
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
    need_local_sim = bool(dataset_config.use_local_audio_sim_input)
    need_drum_sim = bool(dataset_config.use_drum_local_sim_input)
    need_chroma_sim = bool(dataset_config.use_chroma_contour_sim_input)
    need_motif = bool(dataset_config.use_motif_input)
    if not (
        need_accent
        or need_s2n
        or need_local_sim
        or need_drum_sim
        or need_chroma_sim
        or need_motif
    ):
        return True
    if not core_path.is_file():
        return False

    expected_counts = np.asarray([c.n_steps for c in charts], dtype=np.int64)
    total_steps = int(expected_counts.sum())
    has_multi_step = any(c.n_steps > 1 for c in charts)
    r_key = int(dataset_config.audio_radius)
    poisoned = False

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
            lsim_all: np.ndarray | None = None
            dsim_all: np.ndarray | None = None
            csim_all: np.ndarray | None = None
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
            if need_local_sim:
                lsim_all = np.asarray(npz["local_audio_sim"], dtype=np.float32)
                if lsim_all.shape != (total_steps, motif.LOCAL_AUDIO_SIM_DIM):
                    return False
            if need_drum_sim:
                dsim_all = np.asarray(npz["drum_local_sim"], dtype=np.float32)
                if dsim_all.shape != (total_steps, motif.DRUM_LOCAL_SIM_DIM):
                    return False
                if _is_poisoned_zero_sidecar(
                    dsim_all,
                    total_steps=total_steps,
                    has_multi_step=has_multi_step,
                    allow_env="STEPCOVNET_ALLOW_MISSING_DRUM_STEMS",
                    label="drum_local_sim",
                ):
                    poisoned = True
            if need_chroma_sim and not poisoned:
                csim_all = np.asarray(npz["chroma_contour_sim"], dtype=np.float32)
                if csim_all.shape != (total_steps, motif.CHROMA_CONTOUR_SIM_DIM):
                    return False
                if _is_poisoned_zero_sidecar(
                    csim_all,
                    total_steps=total_steps,
                    has_multi_step=has_multi_step,
                    allow_env="STEPCOVNET_ALLOW_MISSING_CHROMA",
                    label="chroma_contour_sim",
                ):
                    poisoned = True
            if need_motif and not poisoned:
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
    if poisoned:
        with contextlib.suppress(OSError):
            core_path.unlink()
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
        if lsim_all is not None:
            lsim = lsim_all[start:end]
            lsim.setflags(write=False)
            chart._local_audio_sim_cache = (r_key, lsim)
        if dsim_all is not None:
            dsim = dsim_all[start:end]
            dsim.setflags(write=False)
            chart._drum_local_sim_cache = dsim
        if csim_all is not None:
            csim = csim_all[start:end]
            csim.setflags(write=False)
            chart._chroma_contour_sim_cache = csim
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


def _save_core_bundle(
    core_path: pathlib.Path,
    cache_key: str,
    charts: Sequence[chart_mod.SelectionChart],
    dataset_config: config.SelectionDatasetConfig,
    *,
    motif_k: int,
    step_counts: np.ndarray,
) -> bool:
    """Persist computed ``.core.npz`` aux/motif caches atomically if ready."""
    r_key = int(dataset_config.audio_radius)
    need_accent = bool(dataset_config.use_mert_accent_input)
    need_s2n = bool(dataset_config.use_sustain_to_next_input)
    need_local_sim = bool(dataset_config.use_local_audio_sim_input)
    need_drum_sim = bool(dataset_config.use_drum_local_sim_input)
    need_chroma_sim = bool(dataset_config.use_chroma_contour_sim_input)
    need_motif = bool(dataset_config.use_motif_input)
    if (
        not (
            need_accent
            or need_s2n
            or need_local_sim
            or need_drum_sim
            or need_chroma_sim
            or need_motif
        )
        or core_path.is_file()
    ):
        return False
    arrays: dict[str, np.ndarray] = {
        "cache_key": np.asarray(cache_key),
        "radius": np.asarray(r_key, dtype=np.int64),
        "step_counts": step_counts,
        "chart_timeline_hash": np.asarray(compute_chart_timeline_hash(charts)),
        "aux_index_version": np.asarray(_AUX_INDEX_VERSION, dtype=np.int64),
        "feature_spec_json": np.asarray(
            json.dumps(
                build_feature_spec_payload(dataset_config, motif_k=motif_k),
                sort_keys=True,
                separators=(",", ":"),
            )
        ),
    }
    if need_accent or need_s2n or need_local_sim or need_motif:
        arrays["chart_keys_mert"] = build_chart_reuse_keys(
            charts, dataset_config, family="mert"
        )
    if need_drum_sim:
        arrays["chart_keys_drum"] = build_chart_reuse_keys(
            charts, dataset_config, family="drum"
        )
    if need_chroma_sim:
        arrays["chart_keys_chroma"] = build_chart_reuse_keys(
            charts, dataset_config, family="chroma"
        )
    if need_accent:
        acc_parts = [
            c._mert_accent_cache[1]
            for c in charts
            if c._mert_accent_cache is not None and c._mert_accent_cache[0] == r_key
        ]
        if len(acc_parts) != len(charts):
            return False
        arrays["mert_accent"] = np.concatenate(acc_parts, axis=0).astype(
            np.float32, copy=False
        )
    if need_s2n:
        s2n_parts = [
            c._sustain_to_next_cache[1]
            for c in charts
            if c._sustain_to_next_cache is not None
            and c._sustain_to_next_cache[0] == r_key
        ]
        if len(s2n_parts) != len(charts):
            return False
        arrays["sustain_to_next"] = np.concatenate(s2n_parts, axis=0).astype(
            np.float32, copy=False
        )
    if need_local_sim:
        lsim_parts = [
            c._local_audio_sim_cache[1]
            for c in charts
            if c._local_audio_sim_cache is not None
            and c._local_audio_sim_cache[0] == r_key
        ]
        if len(lsim_parts) != len(charts):
            return False
        arrays["local_audio_sim"] = np.concatenate(lsim_parts, axis=0).astype(
            np.float32, copy=False
        )
    if need_drum_sim:
        dsim_parts = [
            c._drum_local_sim_cache
            for c in charts
            if c._drum_local_sim_cache is not None
        ]
        if len(dsim_parts) != len(charts):
            return False
        arrays["drum_local_sim"] = np.concatenate(dsim_parts, axis=0).astype(
            np.float32, copy=False
        )
    if need_chroma_sim:
        csim_parts = [
            c._chroma_contour_sim_cache
            for c in charts
            if c._chroma_contour_sim_cache is not None
        ]
        if len(csim_parts) != len(charts):
            return False
        arrays["chroma_contour_sim"] = np.concatenate(csim_parts, axis=0).astype(
            np.float32, copy=False
        )
    if need_motif:
        m_key = _motif_cache_key(dataset_config, motif_k)
        m_parts = [
            c._motif_index_cache[1]
            for c in charts
            if c._motif_index_cache is not None and c._motif_index_cache[0] == m_key
        ]
        if len(m_parts) != len(charts):
            return False
        if int(motif_k) > 1:
            if any(
                m.cand_idx is None or m.cand_sim is None or m.cand_beat_lag is None
                for m in m_parts
            ):
                return False
            arrays["motif_cand_idx"] = np.concatenate(
                [m.cand_idx for m in m_parts if m.cand_idx is not None], axis=0
            ).astype(np.int64, copy=False)
            arrays["motif_cand_sim"] = np.concatenate(
                [m.cand_sim for m in m_parts if m.cand_sim is not None], axis=0
            ).astype(np.float32, copy=False)
            arrays["motif_cand_beat_lag"] = np.concatenate(
                [m.cand_beat_lag for m in m_parts if m.cand_beat_lag is not None],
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
    try:
        _atomic_write(core_path, lambda f: cast(Any, np.savez)(f, **arrays))
        return True
    except OSError:
        return False


__all__ = [
    "_AUX_INDEX_VERSION",
    "_CACHE_SCHEMA_VERSION",
    "_atomic_write",
    "_candidate_source_roots",
    "_is_poisoned_zero_sidecar",
    "_load_core_bundle",
    "_motif_cache_key",
    "_resolve_chart_data_root",
    "_resolve_mert_sidecar_path",
    "_save_core_bundle",
    "_stat_file",
    "build_cache_key",
    "build_chart_reuse_keys",
    "build_feature_spec_payload",
    "compute_chart_timeline_hash",
    "peek_song_audio_n_frames",
]
