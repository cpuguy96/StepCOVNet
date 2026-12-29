"""Incremental per-chart shard reuse for Stage-2 selection aux/motif/pooled caches."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import pathlib
import zipfile
from collections.abc import Sequence
from typing import Any

import numpy as np

from stepcovnet.core import disk_cache
from stepcovnet.stage2 import config, motif
from stepcovnet.stage2.datasets import (
    aux_disk_cache,
    aux_disk_cache_core,
    aux_pooled_stream,
    aux_shard_keys,
)
from stepcovnet.stage2.datasets import chart as chart_mod

derive_local_audio_sim_from_pooled = aux_shard_keys.derive_local_audio_sim_from_pooled
_read_pooled_header = aux_shard_keys.read_pooled_header
_pooled_header_valid = aux_shard_keys.pooled_header_valid
_motif_members = aux_shard_keys.motif_members
_ARTIFACT_NAMES = aux_shard_keys.ARTIFACT_NAMES
_SCALAR_ART_SPECS = aux_shard_keys.SCALAR_ART_SPECS
_read_zip_npy = aux_shard_keys.read_zip_npy
_needed_map = aux_shard_keys.needed_artifact_map


@dataclasses.dataclass
class ShardMatch:
    """Validated per-chart mapping from one cached shard to target charts."""

    core_path: pathlib.Path
    pooled_path: pathlib.Path
    mode: str
    src_step_counts: np.ndarray
    mappings: dict[str, list[tuple[int, int]]]
    use_pooled: bool = False


@dataclasses.dataclass
class ReusePlan:
    """Discovery plan computed strictly from zip/npy metadata headers."""

    matches: list[ShardMatch]
    protected_paths: tuple[pathlib.Path, ...]


@dataclasses.dataclass
class ReuseReport:
    """Summary counts of charts populated via incremental shard reuse."""

    counts: dict[str, int]
    shards_used: int

    @property
    def reused_any(self) -> bool:
        """Return True if at least one chart artifact was copied from a shard."""
        return any(v > 0 for v in self.counts.values())


def _match_indexed_shard(
    zf: zipfile.ZipFile,
    names: frozenset[str],
    *,
    src_step_counts: np.ndarray,
    pooled_path: pathlib.Path,
    charts: Sequence[chart_mod.SelectionChart],
    dataset_config: config.SelectionDatasetConfig,
    motif_k: int,
    target_spec: dict[str, Any],
    expected_dtype: np.dtype[Any],
    remaining: dict[str, set[int]],
    target_keys_cache: dict[str, np.ndarray],
) -> tuple[dict[str, list[tuple[int, int]]], bool]:
    """Match an indexed (``aux_index_version == 1``) shard per artifact family."""
    ver_arr = _read_zip_npy(zf, "aux_index_version.npy")
    if (
        ver_arr.size != 1
        or not np.issubdtype(ver_arr.dtype, np.integer)
        or int(ver_arr.item()) != aux_shard_keys._AUX_INDEX_VERSION
        or "feature_spec_json.npy" not in names
    ):
        return {}, False
    src_spec = json.loads(str(_read_zip_npy(zf, "feature_spec_json.npy").item()))
    spec_ver = src_spec.get("version", -1) if isinstance(src_spec, dict) else None
    if (
        not isinstance(src_spec, dict)
        or not isinstance(spec_ver, int)
        or isinstance(spec_ver, bool)
        or spec_ver != int(target_spec["version"])
    ):
        return {}, False

    def _pair(family: str, art: str, src_keys: np.ndarray) -> list[tuple[int, int]]:
        want = remaining[art]
        if not want:
            return []
        lookup: dict[bytes, int] = {}
        for s_idx, raw_k in enumerate(src_keys):
            lookup.setdefault(bytes(raw_k), s_idx)
        if family not in target_keys_cache:
            target_keys_cache[family] = aux_shard_keys.build_chart_reuse_keys(
                charts, dataset_config, family=family
            )
        t_keys = target_keys_cache[family]
        return [
            (s_idx, t_idx)
            for t_idx in sorted(want)
            if (s_idx := lookup.get(bytes(t_keys[t_idx]))) is not None
            and int(src_step_counts[s_idx]) == charts[t_idx].n_steps
        ]

    mappings: dict[str, list[tuple[int, int]]] = {}
    use_pooled = False
    mert_ok = src_spec.get("mert") == target_spec["mert"]
    motif_ok = src_spec.get("motif") == target_spec["motif"]
    n_src = len(src_step_counts)

    if "chart_keys_mert.npy" in names and (mert_ok or motif_ok):
        src_mert_keys = _read_zip_npy(zf, "chart_keys_mert.npy")
        if src_mert_keys.shape == (n_src,) and src_mert_keys.dtype == np.dtype("S64"):
            if mert_ok:
                for art in ("mert_accent", "sustain_to_next", "local_audio_sim"):
                    if f"{art}.npy" in names and (
                        pairs := _pair("mert", art, src_mert_keys)
                    ):
                        mappings[art] = pairs
                if (
                    remaining["pooled"]
                    and _pooled_header_valid(
                        pooled_path,
                        total_steps=int(src_step_counts.sum()),
                        expected_dtype=expected_dtype,
                    )
                    and (pairs := _pair("mert", "pooled", src_mert_keys))
                ):
                    mappings["pooled"] = pairs
                    use_pooled = True
            if (
                motif_ok
                and remaining["motif"]
                and all(m in names for m in _motif_members(motif_k))
                and (pairs := _pair("mert", "motif", src_mert_keys))
            ):
                mappings["motif"] = pairs

    for family, art in (("drum", "drum_local_sim"), ("chroma", "chroma_contour_sim")):
        key_member = f"chart_keys_{family}.npy"
        if key_member in names and f"{art}.npy" in names and remaining[art]:
            src_keys = _read_zip_npy(zf, key_member)
            if (
                src_keys.shape == (n_src,)
                and src_keys.dtype == np.dtype("S64")
                and (pairs := _pair(family, art, src_keys))
            ):
                mappings[art] = pairs
    return mappings, use_pooled


def _match_legacy_prefix_shard(
    core_path: pathlib.Path,
    zf: zipfile.ZipFile,
    names: frozenset[str],
    *,
    src_step_counts: np.ndarray,
    expected_counts: np.ndarray,
    pooled_path: pathlib.Path,
    charts: Sequence[chart_mod.SelectionChart],
    dataset_config: config.SelectionDatasetConfig,
    motif_k: int,
    expected_dtype: np.dtype[Any],
    remaining: dict[str, set[int]],
) -> tuple[dict[str, list[tuple[int, int]]], bool]:
    """Cryptographically match a legacy (pre-index) prefix cache via SHA-256."""
    k_prefix = int(src_step_counts.shape[0])
    if (
        k_prefix <= 0
        or k_prefix >= len(charts)
        or not np.array_equal(src_step_counts, expected_counts[:k_prefix])
    ):
        return {}, False
    src_key = str(_read_zip_npy(zf, "cache_key.npy").item())
    if core_path.stem != f"{src_key}.core":
        return {}, False

    prefix_charts = charts[:k_prefix]
    cand_cfgs = [dataset_config]
    has_ld = (
        dataset_config.use_local_audio_sim_input
        or dataset_config.use_drum_local_sim_input
    )
    if dataset_config.use_chroma_contour_sim_input and has_ld:
        cand_cfgs.append(
            dataclasses.replace(dataset_config, use_chroma_contour_sim_input=False)
        )
    if has_ld or dataset_config.use_chroma_contour_sim_input:
        cand_cfgs.append(
            dataclasses.replace(
                dataset_config,
                use_local_audio_sim_input=False,
                use_drum_local_sim_input=False,
                use_chroma_contour_sim_input=False,
            )
        )
    matched_cfg = next(
        (
            cfg
            for cfg in cand_cfgs
            if aux_disk_cache_core.build_cache_key(prefix_charts, cfg, motif_k=motif_k)
            == src_key
        ),
        None,
    )
    if matched_cfg is None:
        return {}, False

    mappings: dict[str, list[tuple[int, int]]] = {}
    prefix_indices = range(k_prefix)
    for art, _, _, _, _, flag_attr in _SCALAR_ART_SPECS:
        if (
            getattr(matched_cfg, flag_attr)
            and f"{art}.npy" in names
            and remaining[art]
            and (pairs := [(i, i) for i in prefix_indices if i in remaining[art]])
        ):
            mappings[art] = pairs
    if (
        matched_cfg.use_motif_input
        and remaining["motif"]
        and all(m in names for m in _motif_members(motif_k))
        and (pairs := [(i, i) for i in prefix_indices if i in remaining["motif"]])
    ):
        mappings["motif"] = pairs

    use_pooled = False
    if (
        remaining["pooled"]
        and _pooled_header_valid(
            pooled_path,
            total_steps=int(src_step_counts.sum()),
            expected_dtype=expected_dtype,
        )
        and (pairs := [(i, i) for i in prefix_indices if i in remaining["pooled"]])
    ):
        mappings["pooled"] = pairs
        use_pooled = True
    return mappings, use_pooled


def plan_shard_reuse(
    cache_dir: pathlib.Path,
    target_cache_key: str,
    charts: Sequence[chart_mod.SelectionChart],
    dataset_config: config.SelectionDatasetConfig,
    *,
    motif_k: int,
    need_pooled: bool,
) -> ReusePlan:
    """Scan ``cache_dir`` headers to plan zero-mismatch incremental shard reuse."""
    remaining = _needed_map(
        charts, dataset_config, motif_k=motif_k, need_pooled=need_pooled
    )
    if not any(remaining.values()):
        return ReusePlan(matches=[], protected_paths=())

    expected_counts = np.asarray([c.n_steps for c in charts], dtype=np.int64)
    expected_dtype = aux_disk_cache._expected_pooled_dtype(dataset_config)
    target_spec = aux_shard_keys.build_feature_spec_payload(
        dataset_config, motif_k=motif_k
    )
    target_core_name = f"{target_cache_key}.core.npz"
    candidates: list[tuple[float, pathlib.Path]] = []
    for path in cache_dir.glob("*.core.npz"):
        if path.name == target_core_name or path.name.startswith("."):
            continue
        with contextlib.suppress(OSError):
            candidates.append((float(path.stat().st_mtime), path))
    candidates.sort(key=lambda item: item[0], reverse=True)

    matches: list[ShardMatch] = []
    protected: list[pathlib.Path] = []
    target_keys_cache: dict[str, np.ndarray] = {}
    for _, core_path in candidates:
        if not any(remaining.values()):
            break
        pooled_path = core_path.with_name(
            core_path.name.removesuffix(".core.npz") + ".pooled.npy"
        )
        try:
            with zipfile.ZipFile(core_path, "r") as zf:
                names = frozenset(zf.namelist())
                if "step_counts.npy" not in names or "cache_key.npy" not in names:
                    continue
                raw_step_counts = _read_zip_npy(zf, "step_counts.npy")
                if raw_step_counts.ndim != 1 or not np.issubdtype(
                    raw_step_counts.dtype, np.integer
                ):
                    continue
                src_step_counts = np.asarray(raw_step_counts, dtype=np.int64)
                if np.any(src_step_counts < 0):
                    continue
                is_indexed = "aux_index_version.npy" in names
                if is_indexed:
                    mappings, use_pooled = _match_indexed_shard(
                        zf,
                        names,
                        src_step_counts=src_step_counts,
                        pooled_path=pooled_path,
                        charts=charts,
                        dataset_config=dataset_config,
                        motif_k=motif_k,
                        target_spec=target_spec,
                        expected_dtype=expected_dtype,
                        remaining=remaining,
                        target_keys_cache=target_keys_cache,
                    )
                else:
                    mappings, use_pooled = _match_legacy_prefix_shard(
                        core_path,
                        zf,
                        names,
                        src_step_counts=src_step_counts,
                        expected_counts=expected_counts,
                        pooled_path=pooled_path,
                        charts=charts,
                        dataset_config=dataset_config,
                        motif_k=motif_k,
                        expected_dtype=expected_dtype,
                        remaining=remaining,
                    )
        except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile):
            continue

        if not mappings:
            continue
        matches.append(
            ShardMatch(
                core_path=core_path,
                pooled_path=pooled_path,
                mode="indexed" if is_indexed else "legacy_prefix",
                src_step_counts=src_step_counts,
                mappings=mappings,
                use_pooled=use_pooled,
            )
        )
        protected.append(core_path)
        if use_pooled:
            protected.append(pooled_path)
        for art, pairs in mappings.items():
            for _, t_idx in pairs:
                remaining[art].discard(t_idx)

    return ReusePlan(matches=matches, protected_paths=tuple(protected))


def _copy_core_arrays(
    match: ShardMatch,
    charts: Sequence[chart_mod.SelectionChart],
    *,
    src_offsets: np.ndarray,
    total_src_steps: int,
    has_multi_step: bool,
    r_cfg: int,
    m_key: tuple[float, float, int, float | None, float],
    motif_k: int,
    counts: dict[str, int],
) -> bool:
    """Copy validated scalar/motif feature slices from one shard ``.core.npz``."""
    shard_hit = False
    try:
        with np.load(match.core_path, allow_pickle=False) as npz:
            for art, dim, attr, with_r, allow_env, _ in _SCALAR_ART_SPECS:
                pairs = match.mappings.get(art)
                if not pairs:
                    continue
                arr = np.asarray(npz[art], dtype=np.float32)
                if arr.shape != (total_src_steps, dim) or (
                    allow_env is not None
                    and aux_disk_cache_core._is_poisoned_zero_sidecar(
                        arr,
                        total_steps=total_src_steps,
                        has_multi_step=has_multi_step,
                        allow_env=allow_env,
                        label=art,
                    )
                ):
                    continue
                allow_missing = (
                    allow_env is not None
                    and os.environ.get(allow_env, "").strip() == "1"
                )
                rejected_zero_slices = 0
                for s_idx, t_idx in pairs:
                    s0, s1 = int(src_offsets[s_idx]), int(src_offsets[s_idx + 1])
                    slc = arr[s0:s1].copy()
                    if (
                        allow_env is not None
                        and not allow_missing
                        and int(slc.shape[0]) > 1
                        and not np.any(slc)
                    ):
                        rejected_zero_slices += 1
                        continue
                    slc.setflags(write=False)
                    setattr(charts[t_idx], attr, (r_cfg, slc) if with_r else slc)
                    counts[art] += 1
                    shard_hit = True
                if rejected_zero_slices > 0:
                    print(
                        f"[selection_aux] skipped {rejected_zero_slices} all-zero "
                        f"'{art}' chart slice(s) from shard; recomputing.",
                        flush=True,
                    )
            motif_pairs = match.mappings.get("motif")
            if motif_pairs:
                idx_m, sim_m, lag_m = _motif_members(motif_k)
                m_idx = np.asarray(npz[idx_m.removesuffix(".npy")], dtype=np.int64)
                m_sim = np.asarray(npz[sim_m.removesuffix(".npy")], dtype=np.float32)
                m_lag = np.asarray(npz[lag_m.removesuffix(".npy")], dtype=np.float32)
                exp_shape: tuple[int, ...] = (
                    (total_src_steps, int(motif_k))
                    if int(motif_k) > 1
                    else (total_src_steps,)
                )
                if (
                    m_idx.shape == exp_shape
                    and m_sim.shape == exp_shape
                    and m_lag.shape == exp_shape
                ):
                    for s_idx, t_idx in motif_pairs:
                        s0, s1 = int(src_offsets[s_idx]), int(src_offsets[s_idx + 1])
                        ci, cs, cl = (
                            m_idx[s0:s1].copy(),
                            m_sim[s0:s1].copy(),
                            m_lag[s0:s1].copy(),
                        )
                        idx_obj = (
                            motif.CausalMotifIndex(
                                ci[:, 0].copy(),
                                cs[:, 0].copy(),
                                cl[:, 0].copy(),
                                cand_idx=ci,
                                cand_sim=cs,
                                cand_beat_lag=cl,
                            )
                            if int(motif_k) > 1
                            else motif.CausalMotifIndex(ci, cs, cl)
                        )
                        charts[t_idx]._motif_index_cache = (m_key, idx_obj)
                        counts["motif"] += 1
                        shard_hit = True
    except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile):
        return shard_hit
    if shard_hit:
        disk_cache.touch_cache_hit(match.core_path)
    return shard_hit


def apply_shard_reuse(
    plan: ReusePlan,
    charts: Sequence[chart_mod.SelectionChart],
    dataset_config: config.SelectionDatasetConfig,
    *,
    motif_k: int,
    pooled_writer: aux_pooled_stream.StreamingPooledWriter | None = None,
) -> ReuseReport:
    """Copy validated chart slices from ``plan`` shards sequentially into ``charts``."""
    counts: dict[str, int] = dict.fromkeys(_ARTIFACT_NAMES, 0)
    if not plan.matches:
        return ReuseReport(counts=counts, shards_used=0)

    r_cfg = int(dataset_config.audio_radius)
    m_key = aux_disk_cache_core._motif_cache_key(dataset_config, motif_k)
    need_local_sim = bool(dataset_config.use_local_audio_sim_input)
    cand_roots = aux_disk_cache_core._candidate_source_roots(dataset_config)
    mirror_root = os.environ.get("STEPCOVNET_MERT_MIRROR_DIR", "").strip()
    n_frames_by_song: dict[str, int | None] = {}
    oob_audio_state: dict[str, Any] = {"song_key": None, "song_aud": None}
    planned_local_sim_targets = {
        t_idx
        for m in plan.matches
        for _, t_idx in m.mappings.get("local_audio_sim", ())
    }
    shards_used = 0

    for match in plan.matches:
        src_counts = match.src_step_counts
        src_offsets = np.zeros(len(src_counts) + 1, dtype=np.int64)
        np.cumsum(src_counts, out=src_offsets[1:])
        shard_hit = any(a != "pooled" for a in match.mappings) and _copy_core_arrays(
            match,
            charts,
            src_offsets=src_offsets,
            total_src_steps=int(src_counts.sum()),
            has_multi_step=bool(np.any(src_counts > 1)),
            r_cfg=r_cfg,
            m_key=m_key,
            motif_k=motif_k,
            counts=counts,
        )

        pooled_hit = False
        if match.use_pooled and "pooled" in match.mappings:
            src_mm: Any = None
            loaded_mm: Any = None
            slc: Any = None
            try:
                loaded_mm = np.load(
                    match.pooled_path, mmap_mode="r", allow_pickle=False
                )
                src_mm = loaded_mm
                for s_idx, t_idx in sorted(
                    match.mappings["pooled"], key=lambda pair: pair[0]
                ):
                    s0, s1 = int(src_offsets[s_idx]), int(src_offsets[s_idx + 1])
                    slc = loaded_mm[s0:s1]
                    ch = charts[t_idx]
                    if pooled_writer is not None and pooled_writer.is_streaming:
                        pooled_writer.write_chart(t_idx, slc)
                        wrote_ok = pooled_writer.has_chart(t_idx)
                    else:
                        arr = np.array(slc, copy=True)
                        arr.setflags(write=False)
                        if pooled_writer is not None:
                            pooled_writer.write_chart(t_idx, arr)
                        else:
                            ch._ddcl_mert_pooled_cache = (r_cfg, arr)
                        wrote_ok = True
                    if wrote_ok:
                        counts["pooled"] += 1
                        pooled_hit = True
                        if (
                            need_local_sim
                            and r_cfg >= 1
                            and t_idx not in planned_local_sim_targets
                            and (
                                ch._local_audio_sim_cache is None
                                or ch._local_audio_sim_cache[0] != r_cfg
                            )
                        ):
                            lsim = derive_local_audio_sim_from_pooled(
                                ch,
                                slc,
                                dataset_config=dataset_config,
                                candidate_roots=cand_roots,
                                mirror_root=mirror_root,
                                n_frames_by_song=n_frames_by_song,
                                oob_audio_state=oob_audio_state,
                            )
                            ch._local_audio_sim_cache = (r_cfg, lsim)
                            counts["local_audio_sim"] += 1
            except (OSError, ValueError, EOFError):
                pass
            finally:
                slc = None
                loaded_mm = None
                if src_mm is not None:
                    mm_obj = getattr(src_mm, "_mmap", None)
                    if mm_obj is not None:
                        with contextlib.suppress(OSError, ValueError):
                            mm_obj.close()
                    del src_mm
                aux_disk_cache._advise_dontneed(match.pooled_path)
            if pooled_hit:
                disk_cache.touch_cache_hit(match.pooled_path)
                shard_hit = True

        if shard_hit:
            shards_used += 1

    oob_audio_state["song_aud"] = None
    return ReuseReport(counts=counts, shards_used=shards_used)


__all__ = [
    "ReusePlan",
    "ReuseReport",
    "ShardMatch",
    "apply_shard_reuse",
    "derive_local_audio_sim_from_pooled",
    "plan_shard_reuse",
]
