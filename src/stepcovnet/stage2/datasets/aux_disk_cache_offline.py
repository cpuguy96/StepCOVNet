"""Manifest-verified offline lookup for Stage-2 ``selection_aux_cache`` bundles."""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import os
import pathlib
import zipfile
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from stepcovnet.core import disk_cache
from stepcovnet.stage2 import config, constants, motif
from stepcovnet.stage2.datasets import aux_pooled_budget as _budget
from stepcovnet.stage2.datasets import aux_pooled_q8_io as _q8_io
from stepcovnet.stage2.datasets import aux_shard_keys
from stepcovnet.stage2.datasets import chart as chart_mod


@dataclasses.dataclass(frozen=True)
class OfflineCacheResult:
    """Outcome of a manifest-verified offline ``selection_aux_cache`` lookup.

    Attributes:
        core_hit: True if all required core aux/motif arrays were loaded (or none
            were required by ``dataset_config``).
        pooled_hit: True if ``need_pooled`` is False or a valid ``.pooled.npy``
            was attached to all charts.
        core_stem: Cache stem (without ``.core.npz``) of the matched core bundle,
            or ``None``.
        pooled_stem: Cache stem (without ``.pooled.npy``) of the matched pooled
            bundle, or ``None``.
        timeline_verified: True if the matched bundle carried a matching
            ``chart_timeline_hash``.
    """

    core_hit: bool
    pooled_hit: bool
    core_stem: str | None = None
    pooled_stem: str | None = None
    timeline_verified: bool = False


@dataclasses.dataclass(frozen=True)
class _OfflineCandidate:
    """Metadata-validated ``.core.npz`` candidate from header scan."""

    core_path: pathlib.Path
    pooled_path: pathlib.Path
    base_stem: str
    timeline_verified: bool
    has_core_arrays: bool
    has_valid_pooled: bool
    mtime: float


def compute_chart_timeline_hash(
    charts: Sequence[chart_mod.SelectionChart],
) -> str:
    """Compute a portable SHA-256 over chart identities and timeline arrays.

    Excludes machine-specific paths and raw file stats/mtimes so bundles built
    on a workstation verify identically on Colab VMs.

    Args:
        charts: Ordered sequence of loaded :class:`SelectionChart` instances.

    Returns:
        Hex-encoded SHA-256 digest string.
    """
    payload = [[c.song_key, c.difficulty, int(c.n_steps), float(c.bpm)] for c in charts]
    hasher = hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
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


def has_primary_ssl_sidecar_on_disk(
    charts: Sequence[chart_mod.SelectionChart],
    dataset_config: config.SelectionDatasetConfig,
) -> bool:
    """Return True if at least one primary SSL ``.npy`` sidecar exists on disk.

    Args:
        charts: Loaded selection charts.
        dataset_config: Dataset config specifying SSL feature directory/suffix.

    Returns:
        ``True`` when any chart's resolved primary SSL sidecar file exists.
    """
    if dataset_config.audio_feature_type != constants.AUDIO_TYPE_MERT:
        return False
    from stepcovnet.stage2.datasets import (  # noqa: PLC0415
        aux_disk_cache_core as _core,
    )

    mirror_root = os.environ.get("STEPCOVNET_MERT_MIRROR_DIR", "").strip()
    candidate_roots = (
        _core._candidate_source_roots(dataset_config)
        if dataset_config.extra_sources
        else []
    )
    seen_audio: set[str] = set()
    for chart in charts:
        if not chart.audio_path or chart.audio_path in seen_audio:
            continue
        seen_audio.add(chart.audio_path)
        chart_root = _core._resolve_chart_data_root(
            chart.audio_path, dataset_config, candidate_roots
        )
        primary_npy = _core._resolve_mert_sidecar_path(
            chart.audio_path,
            features_dir=dataset_config.mert_features_dir,
            data_root=chart_root,
            suffix=dataset_config.mert_file_suffix,
            mirror_root=mirror_root,
        )
        if primary_npy and pathlib.Path(primary_npy).is_file():
            return True
    return False


def has_chroma_sidecar_on_disk(charts: Sequence[chart_mod.SelectionChart]) -> bool:
    """Return True if at least one chart has an in-memory or ``.chroma.npy`` source.

    Args:
        charts: Loaded selection charts.

    Returns:
        ``True`` when any chart provides chroma directly or via sibling file.
    """
    seen_audio: set[str] = set()
    for chart in charts:
        if chart.chroma is not None:
            return True
        if chart.disallow_sibling_chroma or not chart.audio_path:
            continue
        if chart.audio_path in seen_audio:
            continue
        seen_audio.add(chart.audio_path)
        if motif.resolve_chroma_path(chart.audio_path) is not None:
            return True
    return False


def _required_core_flags(
    dataset_config: config.SelectionDatasetConfig,
) -> dict[str, bool]:
    return {
        "mert_accent": bool(dataset_config.use_mert_accent_input),
        "sustain_to_next": bool(dataset_config.use_sustain_to_next_input),
        "local_audio_sim": bool(dataset_config.use_local_audio_sim_input),
        "drum_local_sim": bool(dataset_config.use_drum_local_sim_input),
        "chroma_contour_sim": bool(dataset_config.use_chroma_contour_sim_input),
        "motif": bool(dataset_config.use_motif_input),
    }


def _required_member_names(flags: dict[str, bool], *, motif_k: int) -> frozenset[str]:
    members: list[str] = []
    for key in (
        "mert_accent",
        "sustain_to_next",
        "local_audio_sim",
        "drum_local_sim",
        "chroma_contour_sim",
    ):
        if flags[key]:
            members.append(f"{key}.npy")
    if not flags["motif"]:
        return frozenset(members)
    return frozenset((*members, *aux_shard_keys.motif_members(motif_k)))


def _match_offline_header(
    core_path: pathlib.Path,
    *,
    r_key: int,
    expected_counts: np.ndarray,
    total_steps: int,
    target_spec: dict[str, Any],
    need_motif: bool,
    expected_timeline_hash: str,
    required_members: frozenset[str],
    need_pooled: bool,
    expected_dtype: np.dtype[Any],
) -> _OfflineCandidate | None:
    """Validate zip metadata headers without loading large feature arrays."""
    base_stem = core_path.name.removesuffix(".core.npz")
    pooled_path = core_path.with_name(f"{base_stem}.pooled.npy")
    try:
        mtime = float(core_path.stat().st_mtime)
        with zipfile.ZipFile(core_path, "r") as zf:
            names = frozenset(zf.namelist())
            for meta in (
                "radius.npy",
                "step_counts.npy",
                "aux_index_version.npy",
                "feature_spec_json.npy",
            ):
                if meta not in names:
                    return None
            rad_arr = aux_shard_keys.read_zip_npy(zf, "radius.npy")
            if (
                rad_arr.size != 1
                or not np.issubdtype(rad_arr.dtype, np.integer)
                or int(rad_arr.item()) != r_key
            ):
                return None
            sc_arr = aux_shard_keys.read_zip_npy(zf, "step_counts.npy")
            if sc_arr.ndim != 1 or not np.issubdtype(sc_arr.dtype, np.integer):
                return None
            if not np.array_equal(np.asarray(sc_arr, dtype=np.int64), expected_counts):
                return None
            ver_arr = aux_shard_keys.read_zip_npy(zf, "aux_index_version.npy")
            if (
                ver_arr.size != 1
                or not np.issubdtype(ver_arr.dtype, np.integer)
                or int(ver_arr.item()) != aux_shard_keys._AUX_INDEX_VERSION
            ):
                return None
            spec_raw = aux_shard_keys.read_zip_npy(zf, "feature_spec_json.npy")
            if spec_raw.size != 1:
                return None
            src_spec = json.loads(str(spec_raw.item()))
            if not isinstance(src_spec, dict):
                return None
            spec_ver = src_spec.get("version", -1)
            if (
                not isinstance(spec_ver, int)
                or isinstance(spec_ver, bool)
                or spec_ver != int(target_spec["version"])
            ):
                return None
            if src_spec.get("mert") != target_spec["mert"]:
                return None
            if need_motif and src_spec.get("motif") != target_spec["motif"]:
                return None

            timeline_verified = False
            if "chart_timeline_hash.npy" in names:
                tl_arr = aux_shard_keys.read_zip_npy(zf, "chart_timeline_hash.npy")
                if tl_arr.size != 1 or str(tl_arr.item()) != expected_timeline_hash:
                    return None
                timeline_verified = True
    except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile):
        return None

    has_core_arrays = required_members.issubset(names)
    has_valid_pooled = bool(
        need_pooled
        and aux_shard_keys.pooled_header_valid(
            pooled_path,
            total_steps=total_steps,
            expected_dtype=expected_dtype,
        )
    )
    if not has_core_arrays and not has_valid_pooled:
        return None
    return _OfflineCandidate(
        core_path=core_path,
        pooled_path=pooled_path,
        base_stem=base_stem,
        timeline_verified=timeline_verified,
        has_core_arrays=has_core_arrays,
        has_valid_pooled=has_valid_pooled,
        mtime=mtime,
    )


def _read_and_validate_core_arrays(
    core_path: pathlib.Path,
    *,
    flags: dict[str, bool],
    motif_k: int,
    total_steps: int,
    has_multi_step: bool,
) -> tuple[dict[str, np.ndarray] | None, bool]:
    """Read and validate core arrays without mutating ``charts``.

    Returns ``(arrays, poisoned)``; ``poisoned=True`` only when a
    metadata-matched cache holds an all-zero required sidecar.
    """
    from stepcovnet.stage2.datasets import (  # noqa: PLC0415
        aux_disk_cache_core as _core,
    )

    loaded: dict[str, np.ndarray] = {}
    poisoned = False
    try:
        with np.load(core_path, allow_pickle=False) as npz:
            scalar_specs = (
                ("mert_accent", motif.MERT_ACCENT_DIM, None),
                ("sustain_to_next", motif.SUSTAIN_TO_NEXT_DIM, None),
                ("local_audio_sim", motif.LOCAL_AUDIO_SIM_DIM, None),
                (
                    "drum_local_sim",
                    motif.DRUM_LOCAL_SIM_DIM,
                    "STEPCOVNET_ALLOW_MISSING_DRUM_STEMS",
                ),
                (
                    "chroma_contour_sim",
                    motif.CHROMA_CONTOUR_SIM_DIM,
                    "STEPCOVNET_ALLOW_MISSING_CHROMA",
                ),
            )
            for key, dim, allow_env in scalar_specs:
                if not flags[key] or poisoned:
                    continue
                arr = np.asarray(npz[key], dtype=np.float32)
                if arr.shape != (total_steps, dim):
                    return None, False
                if allow_env is not None and _core._is_poisoned_zero_sidecar(
                    arr,
                    total_steps=total_steps,
                    has_multi_step=has_multi_step,
                    allow_env=allow_env,
                    label=key,
                ):
                    poisoned = True
                loaded[key] = arr
            if flags["motif"] and not poisoned:
                if int(motif_k) > 1:
                    m_idx = np.asarray(npz["motif_cand_idx"], dtype=np.int64)
                    m_sim = np.asarray(npz["motif_cand_sim"], dtype=np.float32)
                    m_lag = np.asarray(npz["motif_cand_beat_lag"], dtype=np.float32)
                    expected_shape: tuple[int, ...] = (total_steps, int(motif_k))
                else:
                    m_idx = np.asarray(npz["motif_match_idx"], dtype=np.int64)
                    m_sim = np.asarray(npz["motif_match_sim"], dtype=np.float32)
                    m_lag = np.asarray(npz["motif_match_beat_lag"], dtype=np.float32)
                    expected_shape = (total_steps,)
                if (
                    m_idx.shape != expected_shape
                    or m_sim.shape != expected_shape
                    or m_lag.shape != expected_shape
                ):
                    return None, False
                loaded["m_idx"], loaded["m_sim"], loaded["m_lag"] = m_idx, m_sim, m_lag
    except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile):
        return None, False
    if poisoned:
        return None, True
    return loaded, False


def _attach_core_arrays(
    charts: Sequence[chart_mod.SelectionChart],
    arrays: dict[str, np.ndarray],
    dataset_config: config.SelectionDatasetConfig,
    *,
    motif_k: int,
    expected_counts: np.ndarray,
    r_key: int,
) -> None:
    """Attach validated read-only core arrays atomically to ``charts``."""
    from stepcovnet.stage2.datasets import (  # noqa: PLC0415
        aux_disk_cache_core as _core,
    )

    offsets = np.zeros(len(charts) + 1, dtype=np.int64)
    np.cumsum(expected_counts, out=offsets[1:])
    m_key = _core._motif_cache_key(dataset_config, motif_k)
    slot_map = (
        ("mert_accent", "_mert_accent_cache", True),
        ("sustain_to_next", "_sustain_to_next_cache", True),
        ("local_audio_sim", "_local_audio_sim_cache", True),
        ("drum_local_sim", "_drum_local_sim_cache", False),
        ("chroma_contour_sim", "_chroma_contour_sim_cache", False),
    )
    for i, chart in enumerate(charts):
        start, end = int(offsets[i]), int(offsets[i + 1])
        for key, attr, with_r in slot_map:
            full = arrays.get(key)
            if full is not None:
                slc = full[start:end]
                slc.setflags(write=False)
                setattr(chart, attr, (r_key, slc) if with_r else slc)
        if "m_idx" in arrays:
            ci = arrays["m_idx"][start:end]
            cs = arrays["m_sim"][start:end]
            cl = arrays["m_lag"][start:end]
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
                    match_idx=ci, match_sim=cs, match_beat_lag=cl
                )
            chart._motif_index_cache = (m_key, idx)


def try_load_offline_cached_aux(
    cache_dir: pathlib.Path,
    charts: Sequence[chart_mod.SelectionChart],
    dataset_config: config.SelectionDatasetConfig,
    *,
    motif_k: int,
    need_pooled: bool,
    load_pooled_fn: Callable[..., bool],
    force_mmap_pooled: bool = False,
    allow_prewarm: bool = True,
    register_active_mmap: bool = True,
) -> OfflineCacheResult:
    """Restore aux/motif and pooled caches without raw SSL files on disk.

    Matches candidates strictly by ``(radius, step_counts, aux_index_version,
    feature_spec_json, optional chart_timeline_hash)``. Mismatched hashes are
    hard-rejected; legacy bundles lacking the hash are accepted only when no
    verified candidate matches and are never unlinked on poison checks. Core
    caches are attached to ``charts`` only after pooled loading succeeds (when
    ``need_pooled=True``).

    Args:
        cache_dir: Directory containing ``*.core.npz`` and ``*.pooled.npy`` files.
        charts: Ordered selection charts to populate.
        dataset_config: Target dataset configuration.
        motif_k: Effective motif top-K count.
        need_pooled: Whether pre-pooled ``(N, 2, *D)`` arrays must be attached.
        load_pooled_fn: Loader callable matching ``_load_pooled_bundle``.
        force_mmap_pooled: Force read-only ``mmap`` loading for ``.pooled.npy``.
        allow_prewarm: Enable background page-cache prewarm when mmap'd.
        register_active_mmap: Register attached mmap for post-Ep1 rewarm.

    Returns:
        :class:`OfflineCacheResult` detailing hit status and matched stems.
    """
    if not charts or not cache_dir.is_dir():
        return OfflineCacheResult(core_hit=False, pooled_hit=not need_pooled)

    flags = _required_core_flags(dataset_config)
    need_core_arrays = any(flags.values())
    if not need_core_arrays and not need_pooled:
        return OfflineCacheResult(core_hit=True, pooled_hit=True)

    required_members = _required_member_names(flags, motif_k=motif_k)
    expected_counts = np.asarray([c.n_steps for c in charts], dtype=np.int64)
    total_steps = int(expected_counts.sum())
    has_multi_step = any(c.n_steps > 1 for c in charts)
    r_key = int(dataset_config.audio_radius)
    target_spec = aux_shard_keys.build_feature_spec_payload(
        dataset_config, motif_k=motif_k
    )
    expected_timeline_hash = compute_chart_timeline_hash(charts)
    expected_dtype = _budget._expected_pooled_dtype(dataset_config)

    candidates: list[_OfflineCandidate] = []
    for path in sorted(cache_dir.glob("*.core.npz")):
        if path.name.startswith("."):
            continue
        cand = _match_offline_header(
            path,
            r_key=r_key,
            expected_counts=expected_counts,
            total_steps=total_steps,
            target_spec=target_spec,
            need_motif=flags["motif"],
            expected_timeline_hash=expected_timeline_hash,
            required_members=required_members,
            need_pooled=need_pooled,
            expected_dtype=expected_dtype,
        )
        if cand is not None:
            candidates.append(cand)

    if not candidates:
        return OfflineCacheResult(core_hit=False, pooled_hit=not need_pooled)

    core_candidates = sorted(
        (c for c in candidates if c.has_core_arrays),
        key=lambda c: (
            not c.timeline_verified,
            not (need_pooled and c.has_valid_pooled),
            -c.mtime,
            c.base_stem,
        ),
    )
    pooled_candidates = sorted(
        (c for c in candidates if c.has_valid_pooled),
        key=lambda c: (not c.timeline_verified, -c.mtime, c.base_stem),
    )

    matched_core: _OfflineCandidate | None = None
    core_arrays: dict[str, np.ndarray] | None = None
    poisoned_paths: set[pathlib.Path] = set()

    if need_core_arrays:
        for cand in core_candidates:
            arrays, poisoned = _read_and_validate_core_arrays(
                cand.core_path,
                flags=flags,
                motif_k=motif_k,
                total_steps=total_steps,
                has_multi_step=has_multi_step,
            )
            if poisoned:
                poisoned_paths.add(cand.core_path)
                if cand.timeline_verified:
                    with contextlib.suppress(OSError):
                        cand.core_path.unlink()
                continue
            if arrays is not None:
                core_arrays = arrays
                matched_core = cand
                break
        if matched_core is None:
            return OfflineCacheResult(core_hit=False, pooled_hit=not need_pooled)

    matched_pooled: _OfflineCandidate | None = None
    pooled_hit = not need_pooled
    if need_pooled:
        ordered_pooled: list[_OfflineCandidate] = []
        seen_pooled: set[pathlib.Path] = set()
        if matched_core is not None and matched_core.has_valid_pooled:
            ordered_pooled.append(matched_core)
            seen_pooled.add(matched_core.pooled_path)
        for pc in pooled_candidates:
            if pc.core_path in poisoned_paths or pc.pooled_path in seen_pooled:
                continue
            ordered_pooled.append(pc)
            seen_pooled.add(pc.pooled_path)
        for pc in ordered_pooled:
            if load_pooled_fn(
                pc.pooled_path,
                charts,
                dataset_config,
                force_mmap=force_mmap_pooled,
                allow_prewarm=allow_prewarm,
                register_active_mmap=register_active_mmap,
            ):
                _q8_io.touch_pooled_with_sidecars(pc.pooled_path)
                pooled_hit = True
                matched_pooled = pc
                if matched_core is None:
                    matched_core = pc
                break
        if not pooled_hit:
            return OfflineCacheResult(
                core_hit=False,
                pooled_hit=False,
                core_stem=matched_core.base_stem if matched_core is not None else None,
            )

    if core_arrays is not None and matched_core is not None:
        _attach_core_arrays(
            charts,
            core_arrays,
            dataset_config,
            motif_k=motif_k,
            expected_counts=expected_counts,
            r_key=r_key,
        )
        disk_cache.touch_cache_hit(matched_core.core_path)

    timeline_verified = bool(
        matched_core is not None
        and matched_core.timeline_verified
        and (
            not need_pooled
            or (matched_pooled is not None and matched_pooled.timeline_verified)
        )
    )
    return OfflineCacheResult(
        core_hit=True,
        pooled_hit=pooled_hit,
        core_stem=matched_core.base_stem if matched_core is not None else None,
        pooled_stem=matched_pooled.base_stem if matched_pooled is not None else None,
        timeline_verified=timeline_verified,
    )


__all__ = [
    "OfflineCacheResult",
    "compute_chart_timeline_hash",
    "has_chroma_sidecar_on_disk",
    "has_primary_ssl_sidecar_on_disk",
    "try_load_offline_cached_aux",
]
