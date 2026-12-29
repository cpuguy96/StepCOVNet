"""Portable per-chart reuse keys and spec digests for Stage-2 aux shards."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import pathlib
import zipfile
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.lib import format as np_format

from stepcovnet.stage2 import config, constants, motif, motif_audio
from stepcovnet.stage2.datasets import chart as chart_mod

_AUX_INDEX_VERSION = 1
_FULL_HASH_MAX_BYTES = 256 * 1024
_SAMPLE_HASH_CHUNK_BYTES = 16 * 1024
ARTIFACT_NAMES = (
    "mert_accent",
    "sustain_to_next",
    "local_audio_sim",
    "drum_local_sim",
    "chroma_contour_sim",
    "motif",
    "pooled",
)
# (artifact, dim, cache_attr, store_radius, allow_env, cfg_flag_attr)
SCALAR_ART_SPECS: tuple[tuple[str, int, str, bool, str | None, str], ...] = (
    (
        "mert_accent",
        motif.MERT_ACCENT_DIM,
        "_mert_accent_cache",
        True,
        None,
        "use_mert_accent_input",
    ),
    (
        "sustain_to_next",
        motif.SUSTAIN_TO_NEXT_DIM,
        "_sustain_to_next_cache",
        True,
        None,
        "use_sustain_to_next_input",
    ),
    (
        "local_audio_sim",
        motif.LOCAL_AUDIO_SIM_DIM,
        "_local_audio_sim_cache",
        True,
        None,
        "use_local_audio_sim_input",
    ),
    (
        "drum_local_sim",
        motif.DRUM_LOCAL_SIM_DIM,
        "_drum_local_sim_cache",
        False,
        "STEPCOVNET_ALLOW_MISSING_DRUM_STEMS",
        "use_drum_local_sim_input",
    ),
    (
        "chroma_contour_sim",
        motif.CHROMA_CONTOUR_SIM_DIM,
        "_chroma_contour_sim_cache",
        False,
        "STEPCOVNET_ALLOW_MISSING_CHROMA",
        "use_chroma_contour_sim_input",
    ),
)


def _sample_file_digest(path_str: str) -> tuple[str, int | None, str]:
    """Return portable ``(basename, size, sample_sha256)`` for cross-machine shard reuse.

    Full-hashes files ``<= 256 KiB`` and samples 5 evenly-spaced ``16 KiB``
    chunks (head, 25%, 50%, 75%, tail) for larger files to catch interior edits
    at ``<0.1 ms`` extra cost without reading multi-GiB sidecars end-to-end.
    """
    if not path_str:
        return ("", None, "")
    p = pathlib.Path(path_str)
    try:
        size = int(p.stat().st_size)
    except OSError:
        return (p.name, None, "")
    hasher = hashlib.sha256()
    hasher.update(size.to_bytes(8, "little"))
    try:
        with p.open("rb") as handle:
            if size <= _FULL_HASH_MAX_BYTES:
                hasher.update(handle.read())
            else:
                span = size - _SAMPLE_HASH_CHUNK_BYTES
                for frac in range(5):
                    handle.seek((span * frac) // 4)
                    hasher.update(handle.read(_SAMPLE_HASH_CHUNK_BYTES))
    except OSError:
        return (p.name, None, "")
    return (p.name, size, hasher.hexdigest()[:32])


def build_feature_spec_payload(
    dataset_config: config.SelectionDatasetConfig,
    *,
    motif_k: int,
    schema_version: int = 1,
) -> dict[str, Any]:
    """Build portable per-family feature spec dict embedded in indexed ``.core.npz``."""
    return {
        "version": int(schema_version),
        "mert": {
            "audio_feature_type": str(dataset_config.audio_feature_type),
            "audio_cache_dtype": str(dataset_config.audio_cache_dtype),
            "mert_features_dir": str(dataset_config.mert_features_dir),
            "mert_file_suffix": str(dataset_config.mert_file_suffix),
            "secondary_mert_file_suffix": str(
                dataset_config.secondary_mert_file_suffix
            ),
            "audio_radius": int(dataset_config.audio_radius),
            "ddcl_audio_steps": int(dataset_config.ddcl_audio_steps),
        },
        "motif": {
            "audio_feature_type": str(dataset_config.audio_feature_type),
            "audio_cache_dtype": str(dataset_config.audio_cache_dtype),
            "mert_features_dir": str(dataset_config.mert_features_dir),
            "mert_file_suffix": str(dataset_config.mert_file_suffix),
            "secondary_mert_file_suffix": str(
                dataset_config.secondary_mert_file_suffix
            ),
            "motif_min_lag_beats": float(dataset_config.motif_min_lag_beats),
            "motif_min_sim": float(dataset_config.motif_min_sim),
            "motif_top_k": int(motif_k),
            "motif_fallback_min_lag_beats": (
                dataset_config.active_motif_fallback_min_lag_beats
            ),
            "fallback_min_sim": float(motif.DEFAULT_MOTIF_FALLBACK_MIN_SIM),
        },
    }


def _chart_base_hash(chart: chart_mod.SelectionChart) -> str:
    """Hash portable chart identity and exact timeline arrays (no machine paths)."""
    meta = [chart.song_key, chart.difficulty, int(chart.n_steps), float(chart.bpm)]
    hasher = hashlib.sha256(json.dumps(meta, separators=(",", ":")).encode("utf-8"))
    for arr in (
        chart.times_sec,
        chart.beats,
        chart.delta_beat_prev,
        chart.delta_beat_next,
        chart.beat_phase,
    ):
        raw_bytes = np.ascontiguousarray(arr).tobytes()
        hasher.update(len(raw_bytes).to_bytes(8, "little"))
        hasher.update(raw_bytes)
    return hasher.hexdigest()


def build_chart_reuse_keys(
    charts: Sequence[chart_mod.SelectionChart],
    dataset_config: config.SelectionDatasetConfig,
    *,
    family: str,
    candidate_roots: Sequence[tuple[pathlib.Path, str]] | None = None,
    mirror_root: str | None = None,
) -> np.ndarray:
    """Build portable ``S64`` per-chart SHA-256 keys for artifact family ``family``.

    Uses basename + size + sample SHA-256 (never absolute prefixes or brittle
    ``mtime_ns``) so locally pre-built shards merge cleanly on Colab while
    rejecting overwritten sidecars, suffix changes, or timeline drift.
    """
    from stepcovnet.stage2.datasets import aux_disk_cache_core as core  # noqa: PLC0415

    eff_mirror = (
        os.environ.get("STEPCOVNET_MERT_MIRROR_DIR", "").strip()
        if mirror_root is None
        else mirror_root
    )
    is_mert = dataset_config.audio_feature_type == constants.AUDIO_TYPE_MERT
    roots = (
        core._candidate_source_roots(dataset_config)
        if (candidate_roots is None and family == "mert" and is_mert)
        else (candidate_roots or ())
    )
    digest_cache: dict[str, tuple[str, int | None, str]] = {}

    def _digest(path_str: str) -> tuple[str, int | None, str]:
        if path_str not in digest_cache:
            digest_cache[path_str] = _sample_file_digest(path_str)
        return digest_cache[path_str]

    out: list[bytes] = []
    for chart in charts:
        fp: list[Any] = [family, _chart_base_hash(chart)]
        if family == "mert":
            if is_mert:
                chart_root = core._resolve_chart_data_root(
                    chart.audio_path, dataset_config, roots
                )
                primary_npy = core._resolve_mert_sidecar_path(
                    chart.audio_path,
                    features_dir=dataset_config.mert_features_dir,
                    data_root=chart_root,
                    suffix=dataset_config.mert_file_suffix,
                    mirror_root=eff_mirror,
                )
                fp.append(list(_digest(primary_npy)))
                if dataset_config.secondary_mert_file_suffix:
                    sec_npy = core._resolve_mert_sidecar_path(
                        chart.audio_path,
                        features_dir=dataset_config.mert_features_dir,
                        data_root=chart_root,
                        suffix=dataset_config.secondary_mert_file_suffix,
                        mirror_root=eff_mirror,
                    )
                    fp.append(list(_digest(sec_npy)))
            else:
                fp.append(list(_digest(chart.audio_path)))
        elif family == "drum":
            from stepcovnet.stage2.kind_planner import features as kpf  # noqa: PLC0415

            disallow = bool(chart.disallow_sibling_stems48)
            stems_p = (
                None
                if (disallow or not chart.audio_path)
                else kpf.resolve_stems48_44k_path(chart.audio_path)
            )
            st_dig = _digest(str(stems_p)) if stems_p is not None else ("", None, "")
            fp.append([disallow, *st_dig])
        elif family == "chroma":
            disallow_ch = bool(chart.disallow_sibling_chroma)
            chroma_p = (
                None
                if (disallow_ch or not chart.audio_path)
                else motif.resolve_chroma_path(chart.audio_path)
            )
            ch_dig = _digest(str(chroma_p)) if chroma_p is not None else ("", None, "")
            mc_dig: tuple[str, int | None, str] = ("", None, "")
            raw_audio_dig: list[Any] | None = None
            if chroma_p is None and not disallow_ch:
                raw_audio_dig = list(_digest(chart.audio_path))
                if chart.audio_path:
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
                        if mp is not None:
                            mc_dig = _digest(str(mp))
            fp.append(
                [
                    disallow_ch,
                    int(chart.chroma_sr),
                    int(chart.chroma_hop_length),
                    *ch_dig,
                    *mc_dig,
                ]
            )
            if raw_audio_dig is not None:
                fp.append(raw_audio_dig)
        else:
            raise ValueError(f"Unsupported aux reuse family: {family!r}")
        out.append(
            hashlib.sha256(json.dumps(fp, separators=(",", ":")).encode("utf-8"))
            .hexdigest()
            .encode("ascii")
        )
    return np.asarray(out, dtype="S64")


def read_pooled_header(
    pooled_path: pathlib.Path,
    *,
    require_payload: bool = False,
) -> tuple[tuple[int, ...], np.dtype[Any]] | None:
    """Read ``(shape, dtype)`` from ``.pooled.npy`` header without touching array data."""
    try:
        with pooled_path.open("rb") as handle:
            major, minor = np_format.read_magic(handle)
            if (major, minor) == (1, 0):
                shape, _, dtype = np_format.read_array_header_1_0(handle)
            elif (major, minor) == (2, 0):
                shape, _, dtype = np_format.read_array_header_2_0(handle)
            else:
                return None
            shape_t = tuple(int(d) for d in shape)
            dtype_o = np.dtype(dtype)
            if require_payload and (
                any(d < 0 for d in shape_t)
                or int(os.fstat(handle.fileno()).st_size)
                < int(handle.tell()) + math.prod(shape_t) * int(dtype_o.itemsize)
            ):
                return None
    except (OSError, ValueError, EOFError):
        return None
    return (shape_t, dtype_o)


def derive_local_audio_sim_from_pooled(
    chart: chart_mod.SelectionChart,
    pooled_arr: np.ndarray,
    *,
    dataset_config: config.SelectionDatasetConfig,
    candidate_roots: Sequence[tuple[pathlib.Path, str]],
    mirror_root: str,
    n_frames_by_song: dict[str, int | None],
    oob_audio_state: dict[str, Any] | None = None,
) -> np.ndarray:
    """Derive read-only ``local_audio_sim`` from pre-pooled ``(N, 2, *D)`` post means.

    Only reads full-song audio when a step's ``center_idx`` is out of bounds
    relative to ``n_frames`` (preserving parity with cold builds).
    """
    from stepcovnet.stage2.datasets import aux_disk_cache_core as core  # noqa: PLC0415

    r_cfg = max(1, int(dataset_config.audio_radius))
    post_flat_dim = int(np.prod(pooled_arr.shape[2:]))
    post = np.asarray(pooled_arr[:, 1, :], dtype=np.float32).reshape(
        chart.n_steps, post_flat_dim
    )
    if chart.n_steps > 0:
        times_f64 = np.asarray(chart.times_sec, dtype=np.float64)
        center_idx = np.rint(times_f64 / float(constants.MEL_HOP_SEC)).astype(np.int64)
        if chart.song_key not in n_frames_by_song:
            n_frames_by_song[chart.song_key] = core.peek_song_audio_n_frames(
                chart,
                dataset_config,
                candidate_roots,
                mirror_root,
            )
        n_frames = n_frames_by_song[chart.song_key]
        if (
            n_frames is None
            or int(center_idx.min()) < 0
            or int(center_idx.max()) + r_cfg >= n_frames
        ):
            if oob_audio_state is not None:
                if chart.song_key != oob_audio_state.get("song_key"):
                    oob_audio_state["song_aud"] = chart.load_song_audio()
                    oob_audio_state["song_key"] = chart.song_key
                song_aud = oob_audio_state["song_aud"]
            else:
                song_aud = chart.load_song_audio()
            if song_aud is not None and song_aud.shape[0] > 0:
                oob = (center_idx < 0) | (center_idx + r_cfg >= int(song_aud.shape[0]))
                if np.any(oob):
                    post = post.copy()
                    post[oob] = motif_audio.compute_post_means(
                        song_aud, times_f64[oob], radius=r_cfg
                    )
    lsim = motif_audio.compute_local_audio_sim_features(
        None,
        chart.times_sec,
        radius=r_cfg,
        precomputed_post=post,
    )
    lsim.setflags(write=False)
    return lsim


def pooled_header_valid(
    pooled_path: pathlib.Path,
    *,
    total_steps: int,
    expected_dtype: np.dtype[Any],
) -> bool:
    """Return True iff ``pooled_path`` is a valid ``(total_steps, 2, *D)`` cache."""
    hdr = read_pooled_header(pooled_path, require_payload=True)
    if hdr is None:
        return False
    shape, dtype = hdr
    return (
        len(shape) >= 3
        and shape[0] == int(total_steps)
        and shape[1] == 2
        and all(d > 0 for d in shape[2:])
        and dtype == expected_dtype
    )


def motif_members(motif_k: int) -> tuple[str, str, str]:
    """Return required ``.npz`` member names for ``motif_k``."""
    return (
        ("motif_cand_idx.npy", "motif_cand_sim.npy", "motif_cand_beat_lag.npy")
        if int(motif_k) > 1
        else ("motif_match_idx.npy", "motif_match_sim.npy", "motif_match_beat_lag.npy")
    )


def read_zip_npy(zf: zipfile.ZipFile, member: str) -> np.ndarray:
    """Read a single ``.npy`` entry from an open zip archive without pickle."""
    return np.load(io.BytesIO(zf.read(member)), allow_pickle=False)


def needed_artifact_map(
    charts: Sequence[chart_mod.SelectionChart],
    dataset_config: config.SelectionDatasetConfig,
    *,
    motif_k: int,
    need_pooled: bool,
) -> dict[str, set[int]]:
    """Return ``artifact -> set(target_chart_indices)`` still missing."""
    from stepcovnet.stage2.datasets import aux_disk_cache_core as core  # noqa: PLC0415

    r_cfg = int(dataset_config.audio_radius)
    m_key = core._motif_cache_key(dataset_config, motif_k)
    needed: dict[str, set[int]] = {name: set() for name in ARTIFACT_NAMES}
    active = [spec for spec in SCALAR_ART_SPECS if getattr(dataset_config, spec[5])]
    for i, ch in enumerate(charts):
        for art, _, attr, with_r, _, _ in active:
            cached = getattr(ch, attr)
            if cached is None or (with_r and cached[0] != r_cfg):
                needed[art].add(i)
        if dataset_config.use_motif_input and (
            ch._motif_index_cache is None or ch._motif_index_cache[0] != m_key
        ):
            needed["motif"].add(i)
        if need_pooled and (
            ch._ddcl_mert_pooled_cache is None or ch._ddcl_mert_pooled_cache[0] != r_cfg
        ):
            needed["pooled"].add(i)
    return needed


__all__ = [
    "ARTIFACT_NAMES",
    "SCALAR_ART_SPECS",
    "_AUX_INDEX_VERSION",
    "_sample_file_digest",
    "build_chart_reuse_keys",
    "build_feature_spec_payload",
    "derive_local_audio_sim_from_pooled",
    "motif_members",
    "needed_artifact_map",
    "pooled_header_valid",
    "read_pooled_header",
    "read_zip_npy",
]
