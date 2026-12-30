"""Stage-1 beat-aligned SSL/MERT/transient/Beat-This! feature extraction & caching."""

from __future__ import annotations

import collections.abc
import contextlib
import pathlib
import tempfile
import zipfile
from typing import Any

import numpy as np
import torch

from stepcovnet import runtime
from stepcovnet.beat_tracking import beat_grid as beat_grid_mod
from stepcovnet.beat_tracking.beat_this import model as beat_this_model
from stepcovnet.core import audio_cache as core_audio_cache
from stepcovnet.core import disk_cache, pretrained
from stepcovnet.slot48 import accomp_hpss48, spectral48, stems48, superflux48
from stepcovnet.slot48 import features as ddcl_features
from stepcovnet.slot48 import structure as ddcl_structure
from stepcovnet.ssl import cache as ssl_cache
from stepcovnet.ssl import features as ssl_features
from stepcovnet.ssl import fp16_ops
from stepcovnet.stage1.inference import loaders, member_cache

song_phase1_cache_scope = core_audio_cache.song_phase1_cache_scope
get_active_phase1_audio_cache = core_audio_cache.get_active_phase1_audio_cache

__all__ = [
    "extract_optional_accomp_hpss48",
    "extract_optional_beat_this_act",
    "extract_optional_spectral48",
    "extract_optional_spectral48_44k",
    "extract_optional_stems48",
    "extract_optional_stems48_44k",
    "extract_optional_struct_bar",
    "extract_optional_superflux48",
    "get_active_phase1_audio_cache",
    "load_or_extract_mert_for_audio",
    "needs_accomp_hpss48_transient",
    "needs_beat_this_activations",
    "needs_spectral48_44k_transient",
    "needs_spectral48_transient",
    "needs_stems48_44k_transient",
    "needs_stems48_transient",
    "needs_struct_bar",
    "needs_superflux48_transient",
    "prepare_beat_mert_for_onset_model",
    "prepare_beat_ssl_for_onset_model",
    "resolve_beat_synced_accomp_hpss48",
    "resolve_beat_synced_spectral48_44k",
    "resolve_beat_synced_stems48_44k",
    "resolve_beat_synced_superflux48",
    "resolve_member_mert_suffix",
    "resolve_member_secondary_mert_suffix",
    "resolve_member_ssl_cache_key",
    "resolve_member_tertiary_mert_suffix",
    "single_needs_accomp_hpss48_transient",
    "single_needs_beat_this_activations",
    "single_needs_spectral48_44k_transient",
    "single_needs_spectral48_transient",
    "single_needs_stems48_44k_transient",
    "single_needs_stems48_transient",
    "single_needs_struct_bar",
    "single_needs_superflux48_transient",
    "song_phase1_cache_scope",
]


def load_or_extract_mert_for_audio(
    audio_path: str,
    *,
    mert_layers: tuple[int, ...] = beat_grid_mod.DEFAULT_MERT_LAYERS,
    mert_cache_suffix: str = beat_grid_mod.DEFAULT_MERT_CACHE_SUFFIX,
    device: str = "cpu",
    use_mert_cache: bool = True,
    mert_cache_dir: str | pathlib.Path | None = None,
    preserve_fp16: bool = False,
) -> np.ndarray:
    """Load sibling or audio-hash cached MERT features if present, else extract.

    Args:
        audio_path: Path to the source audio file.
        mert_layers: Tuple of MERT transformer layer indices to extract/average.
        mert_cache_suffix: Filename suffix for sibling ``.npy`` MERT caches.
        device: Device string for MERT extraction when uncached.
        use_mert_cache: Whether to read/write the shared audio-hash MERT cache.
        mert_cache_dir: Optional override directory for the shared MERT cache.
        preserve_fp16: If True and sibling cache is ``float16``, keep ``float16``
            to avoid redundant ``fp16 -> fp32 -> fp16`` copies.

    Returns:
        2-D (or 3-D) MERT feature array of shape ``(n_frames, [n_layers,] hidden_dim)``.
    """
    sibling = pathlib.Path(audio_path).with_suffix(mert_cache_suffix)
    if sibling.is_file():
        return ddcl_features.load_mert_features(
            audio_path,
            cache_suffix=mert_cache_suffix,
            preserve_fp16=preserve_fp16,
        )
    cache_dir: str | pathlib.Path | None = None
    if use_mert_cache:
        cache_dir = (
            mert_cache_dir
            if mert_cache_dir is not None
            else pretrained.get_default_mert_cache_dir()
        )
    return ssl_features.load_or_extract_ssl_features_cached(
        audio_path,
        cache_suffix=mert_cache_suffix,
        cache_dir=cache_dir,
        mert_layers=mert_layers,
        device=device,
    )


def single_needs_spectral48_transient(model: Any) -> bool:
    """Return True if a single Stage-1 model uses V1 32-ch (or 56-ch) spectral48."""
    return bool(getattr(model, "use_transient_stream", False)) and getattr(
        getattr(model, "transient_stem", None), "transient_dim", 32
    ) in (32, 56)


def single_needs_stems48_transient(model: Any) -> bool:
    """Return True if a single Stage-1 model requires V1 24-ch stems48 (dim=56)."""
    return (
        bool(getattr(model, "use_transient_stream", False))
        and getattr(getattr(model, "transient_stem", None), "transient_dim", 32) == 56
    )


def single_needs_spectral48_44k_transient(model: Any) -> bool:
    """Return True if a single Stage-1 model uses 48/84/88/92-ch 44.1 kHz spectral48."""
    return bool(getattr(model, "use_transient_stream", False)) and getattr(
        getattr(model, "transient_stem", None), "transient_dim", 32
    ) in (48, 84, 88, 92)


def single_needs_stems48_44k_transient(model: Any) -> bool:
    """Return True if a single Stage-1 model requires 36-ch 44.1 kHz stems48 (dim=84/88/92)."""
    return bool(getattr(model, "use_transient_stream", False)) and getattr(
        getattr(model, "transient_stem", None), "transient_dim", 32
    ) in (84, 88, 92)


def single_needs_accomp_hpss48_transient(model: Any) -> bool:
    """Return True if a single Stage-1 model requires 4-ch accomp_hpss48 (dim=88/92)."""
    return bool(getattr(model, "use_transient_stream", False)) and getattr(
        getattr(model, "transient_stem", None), "transient_dim", 32
    ) in (88, 92)


def single_needs_superflux48_transient(model: Any) -> bool:
    """Return True if a single Stage-1 model requires 4-ch superflux48 (dim=92)."""
    return (
        bool(getattr(model, "use_transient_stream", False))
        and getattr(getattr(model, "transient_stem", None), "transient_dim", 32) == 92
    )


def needs_stems48_transient(itgpt_model: Any) -> bool:
    """Return True if ``itgpt_model`` (or an ensemble member) needs V1 stems48."""
    if single_needs_stems48_transient(itgpt_model):
        return True
    members = getattr(itgpt_model, "models", ())
    if isinstance(members, collections.abc.Iterable) and not isinstance(
        members, (str, bytes, dict)
    ):
        return any(single_needs_stems48_transient(m) for m in members)
    return False


def needs_spectral48_transient(itgpt_model: Any) -> bool:
    """Return True if ``itgpt_model`` (or an ensemble member) needs V1 spectral48."""
    if single_needs_spectral48_transient(itgpt_model):
        return True
    members = getattr(itgpt_model, "models", ())
    if isinstance(members, collections.abc.Iterable) and not isinstance(
        members, (str, bytes, dict)
    ):
        return any(single_needs_spectral48_transient(m) for m in members)
    return False


def needs_stems48_44k_transient(itgpt_model: Any) -> bool:
    """Return True if ``itgpt_model`` (or an ensemble member) needs 44.1 kHz stems48."""
    if single_needs_stems48_44k_transient(itgpt_model):
        return True
    members = getattr(itgpt_model, "models", ())
    if isinstance(members, collections.abc.Iterable) and not isinstance(
        members, (str, bytes, dict)
    ):
        return any(single_needs_stems48_44k_transient(m) for m in members)
    return False


def needs_spectral48_44k_transient(itgpt_model: Any) -> bool:
    """Return True if ``itgpt_model`` (or an ensemble member) needs 44.1 kHz spectral48."""
    if single_needs_spectral48_44k_transient(itgpt_model):
        return True
    members = getattr(itgpt_model, "models", ())
    if isinstance(members, collections.abc.Iterable) and not isinstance(
        members, (str, bytes, dict)
    ):
        return any(single_needs_spectral48_44k_transient(m) for m in members)
    return False


def needs_accomp_hpss48_transient(itgpt_model: Any) -> bool:
    """Return True if ``itgpt_model`` (or an ensemble member) needs 4-ch accomp_hpss48."""
    if single_needs_accomp_hpss48_transient(itgpt_model):
        return True
    members = getattr(itgpt_model, "models", ())
    if isinstance(members, collections.abc.Iterable) and not isinstance(
        members, (str, bytes, dict)
    ):
        return any(single_needs_accomp_hpss48_transient(m) for m in members)
    return False


def needs_superflux48_transient(itgpt_model: Any) -> bool:
    """Return True if ``itgpt_model`` (or an ensemble member) needs 4-ch superflux48."""
    if single_needs_superflux48_transient(itgpt_model):
        return True
    members = getattr(itgpt_model, "models", ())
    if isinstance(members, collections.abc.Iterable) and not isinstance(
        members, (str, bytes, dict)
    ):
        return any(single_needs_superflux48_transient(m) for m in members)
    return False


def single_needs_beat_this_activations(model: Any) -> bool:
    """Return True if a single Stage-1 model uses Beat This! frame activations."""
    base = getattr(model, "_orig_mod", model)
    raw = getattr(
        model,
        "use_beat_this_activations",
        getattr(base, "use_beat_this_activations", False),
    )
    return bool(raw) if isinstance(raw, (bool, int, np.bool_)) else False


def needs_beat_this_activations(itgpt_model: Any) -> bool:
    """Return True if ``itgpt_model`` (or an ensemble member) needs Beat This! activations."""
    if single_needs_beat_this_activations(itgpt_model):
        return True
    members = getattr(itgpt_model, "models", ())
    if isinstance(members, collections.abc.Iterable) and not isinstance(
        members, (str, bytes, dict)
    ):
        return any(single_needs_beat_this_activations(m) for m in members)
    return False


def single_needs_struct_bar(model: Any) -> bool:
    """Return True if a single Stage-1 model uses whole-song ``struct_bar`` conditioning."""
    base = getattr(model, "_orig_mod", model)
    raw = getattr(
        model,
        "use_struct_bar",
        getattr(base, "use_struct_bar", False),
    )
    return bool(raw) if isinstance(raw, (bool, int, np.bool_)) else False


def needs_struct_bar(itgpt_model: Any) -> bool:
    """Return True if ``itgpt_model`` (or an ensemble member) needs ``struct_bar``."""
    if single_needs_struct_bar(itgpt_model):
        return True
    members = getattr(itgpt_model, "models", ())
    if isinstance(members, collections.abc.Iterable) and not isinstance(
        members, (str, bytes, dict)
    ):
        return any(single_needs_struct_bar(m) for m in members)
    return False


def extract_optional_spectral48(
    audio_path: str,
    grid: beat_grid_mod.BeatGrid,
    itgpt_model: Any,
    *,
    device: torch.device | str | None = None,
) -> np.ndarray | None:
    """Compute beat-synced 32-ch spectral48 features iff ``itgpt_model`` requires them."""
    if not runtime.facade.resolve_facade_hook(
        "stepcovnet.stage1.inference",
        "needs_spectral48_transient",
        needs_spectral48_transient,
    )(itgpt_model):
        return None
    fn = spectral48.compute_beat_synced_spectral48_features
    if (
        getattr(fn, "__module__", "") == spectral48.__name__
        and pathlib.Path(audio_path).is_file()
    ):
        phase1_cache = get_active_phase1_audio_cache()
        if phase1_cache is not None:
            sp_cache = phase1_cache["spectral48_frames"]
            cached_frames = sp_cache.get(str(audio_path))
            if cached_frames is None:
                y, actual_sr = beat_grid_mod.load_mono_audio_cached(
                    audio_path, sr=spectral48.SPECTRAL48_SR
                )
                cached_frames = spectral48.extract_spectral48_frame_features(
                    audio_path,
                    sr=int(actual_sr),
                    y=y,
                    device=device,
                )
                sp_cache[str(audio_path)] = cached_frames
            feats, f_times = cached_frames
            return spectral48.align_spectral48_features_to_beats(
                feats, f_times, grid.beat_times_with_end
            ).astype(np.float32)
        y, actual_sr = beat_grid_mod.load_mono_audio_cached(
            audio_path, sr=spectral48.SPECTRAL48_SR
        )
        return fn(
            audio_path,
            grid.beat_times_with_end,
            sr=int(actual_sr),
            y=y,
            device=device,
        ).astype(np.float32)
    return fn(audio_path, grid.beat_times_with_end).astype(np.float32)


def _resolve_stems48_frames_cache_dir(
    *,
    use_mert_cache: bool,
) -> pathlib.Path | None:
    """Return active member cache dir, else persistent XDG dir when caching is enabled."""
    active = member_cache.get_active_member_cache_dir()
    if active is not None:
        return active
    if use_mert_cache:
        return disk_cache.resolve_xdg_cache_dir("stepcovnet")
    return None


def _load_or_extract_cached_frames(
    audio_path: str,
    *,
    cache_key: str,
    subdir: str,
    tag: str,
    extract_fn: collections.abc.Callable[[], tuple[np.ndarray, np.ndarray]],
    phase1_cache: dict[str, dict[str, Any]] | None = None,
    member_cache_dir: pathlib.Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(feats, frame_times)`` reusing phase1 and scoped disk caches."""
    audio_key = str(audio_path)
    mem_cache = (
        phase1_cache.setdefault(cache_key, {}) if phase1_cache is not None else None
    )
    if mem_cache is not None and audio_key in mem_cache:
        return mem_cache[audio_key]

    disk_path: pathlib.Path | None = None
    if member_cache_dir is not None:
        digest = ssl_cache.audio_file_sha256(audio_path)
        disk_path = pathlib.Path(member_cache_dir) / subdir / f"{digest}_{tag}.npz"
        if disk_path.is_file():
            try:
                with np.load(disk_path, allow_pickle=False) as loaded:
                    if "feats" in loaded and "frame_times" in loaded:
                        cached_pair = (
                            np.asarray(loaded["feats"], dtype=np.float32),
                            np.asarray(loaded["frame_times"], dtype=np.float64),
                        )
                        disk_cache.touch_cache_hit(disk_path)
                        if mem_cache is not None:
                            mem_cache[audio_key] = cached_pair
                        return cached_pair
            except (OSError, ValueError, KeyError, zipfile.BadZipFile):
                pass

    cached_frames = extract_fn()
    if disk_path is not None:
        disk_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: pathlib.Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=disk_path.parent,
                prefix=f".{disk_path.stem}.",
                suffix=".tmp.npz",
                delete=False,
            ) as tmp_file:
                tmp_path = pathlib.Path(tmp_file.name)
                np.savez(
                    tmp_file,
                    feats=np.asarray(cached_frames[0], dtype=np.float32),
                    frame_times=np.asarray(cached_frames[1], dtype=np.float64),
                )
                tmp_file.flush()
            tmp_path.replace(disk_path)
            tmp_path = None
            disk_cache.enforce_disk_cache_budget(
                disk_path.parent,
                max_bytes=disk_cache.resolve_cache_max_bytes(
                    disk_cache.BEAT_MERT_CACHE_MAX_GIB_ENV_VAR,
                    disk_cache.DEFAULT_BEAT_MERT_CACHE_MAX_GIB,
                ),
                suffixes=(".npz",),
                protected_filenames=(disk_path,),
            )
        finally:
            if tmp_path is not None:
                with contextlib.suppress(OSError):
                    tmp_path.unlink(missing_ok=True)
    if mem_cache is not None:
        mem_cache[audio_key] = cached_frames
    return cached_frames


def _load_or_extract_stems48_frames(
    audio_path: str,
    *,
    fullband: bool,
    device: torch.device | str | None = None,
    phase1_cache: dict[str, dict[str, Any]] | None = None,
    member_cache_dir: pathlib.Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(feats, frame_times)`` reusing phase1 and scoped disk caches."""
    return _load_or_extract_cached_frames(
        audio_path,
        cache_key="stems48_44k_frames" if fullband else "stems48_frames",
        subdir="stems48_frames",
        tag="44k_v1" if fullband else "22k_v1",
        extract_fn=(
            (
                lambda: stems48.extract_stems48_44k_frame_features(
                    audio_path, device=device
                )
            )
            if fullband
            else (
                lambda: stems48.extract_stems48_frame_features(
                    audio_path, device=device
                )
            )
        ),
        phase1_cache=phase1_cache,
        member_cache_dir=member_cache_dir,
    )


def extract_optional_stems48(
    audio_path: str,
    grid: beat_grid_mod.BeatGrid,
    itgpt_model: Any,
    *,
    device: torch.device | str | None = None,
    use_mert_cache: bool = False,
) -> np.ndarray | None:
    """Compute beat-synced 24-ch stems48 features iff ``itgpt_model`` requires them."""
    if not runtime.facade.resolve_facade_hook(
        "stepcovnet.stage1.inference",
        "needs_stems48_transient",
        needs_stems48_transient,
    )(itgpt_model):
        return None
    fn = stems48.compute_beat_synced_stems48_features
    if (
        getattr(fn, "__module__", "") == stems48.__name__
        and pathlib.Path(audio_path).is_file()
    ):
        phase1_cache = get_active_phase1_audio_cache()
        member_cache_dir = _resolve_stems48_frames_cache_dir(
            use_mert_cache=use_mert_cache
        )
        if phase1_cache is not None or member_cache_dir is not None:
            feats, f_times = _load_or_extract_stems48_frames(
                audio_path,
                fullband=False,
                device=device,
                phase1_cache=phase1_cache,
                member_cache_dir=member_cache_dir,
            )
            return stems48.align_stems48_features_to_beats(
                feats, f_times, grid.beat_times_with_end
            ).astype(np.float32)
        return fn(
            audio_path,
            grid.beat_times_with_end,
            device=device,
        ).astype(np.float32)
    return fn(audio_path, grid.beat_times_with_end).astype(np.float32)


def resolve_beat_synced_spectral48_44k(
    audio_path: str,
    grid: beat_grid_mod.BeatGrid,
    *,
    device: torch.device | str | None = None,
    use_mert_cache: bool = False,
    is_oracle_grid: bool | None = None,
    cache_suffix: str = spectral48.SPECTRAL48_44K_CACHE_SUFFIX,
    dtype: Any = np.float16,
) -> np.ndarray:
    """Resolve beat-synced 48-ch 44.1 kHz ``spectral48`` aligned strictly to ``grid``.

    Reuses a sibling ``.spectral48_44k.npy`` sidecar only when
    ``use_mert_cache=True``, ``grid`` is verified as an Oracle grid, and the
    sidecar matches ``(grid.n_beats, 48, 48)`` exactly. Otherwise computes live
    from frame-level features (reusing the active Phase-1 frame cache when
    populated) aligned to ``grid.beat_times_with_end``.
    """
    audio_p = pathlib.Path(audio_path)
    if _can_reuse_oracle_sidecar(
        grid, use_mert_cache=use_mert_cache, is_oracle_grid=is_oracle_grid
    ):
        sidecar_path = audio_p.with_suffix(cache_suffix)
        if sidecar_path.is_file():
            loaded = np.load(sidecar_path, allow_pickle=False)
            if (
                loaded.ndim == 3
                and int(loaded.shape[0]) == int(grid.n_beats)
                and int(loaded.shape[1]) == 48
                and int(loaded.shape[2]) == spectral48.SPECTRAL48_44K_FEATURE_DIM
            ):
                return loaded.astype(dtype, copy=False)
    fn = spectral48.compute_beat_synced_spectral48_44k_features
    if getattr(fn, "__module__", "") == spectral48.__name__ and audio_p.is_file():
        phase1_cache = get_active_phase1_audio_cache()
        if phase1_cache is not None:
            sp_cache = phase1_cache.setdefault("spectral48_44k_frames", {})
            cached_frames = sp_cache.get(str(audio_path))
            if cached_frames is None:
                y, actual_sr = beat_grid_mod.load_mono_audio_cached(
                    audio_path, sr=spectral48.SPECTRAL48_44K_SR
                )
                cached_frames = spectral48.extract_spectral48_44k_frame_features(
                    audio_path,
                    sr=int(actual_sr),
                    y=y,
                    device=device,
                )
                sp_cache[str(audio_path)] = cached_frames
            feats, f_times = cached_frames
            return spectral48.align_spectral48_features_to_beats(
                feats, f_times, grid.beat_times_with_end
            ).astype(dtype, copy=False)
        y, actual_sr = beat_grid_mod.load_mono_audio_cached(
            audio_path, sr=spectral48.SPECTRAL48_44K_SR
        )
        return fn(
            audio_path,
            grid.beat_times_with_end,
            sr=int(actual_sr),
            y=y,
            device=device,
        ).astype(dtype, copy=False)
    return fn(audio_path, grid.beat_times_with_end).astype(dtype, copy=False)


def extract_optional_spectral48_44k(
    audio_path: str,
    grid: beat_grid_mod.BeatGrid,
    itgpt_model: Any,
    *,
    device: torch.device | str | None = None,
) -> np.ndarray | None:
    """Compute beat-synced 48-ch 44.1 kHz spectral48 features iff required."""
    if not needs_spectral48_44k_transient(itgpt_model):
        return None
    return resolve_beat_synced_spectral48_44k(
        audio_path,
        grid,
        device=device,
        use_mert_cache=False,
        is_oracle_grid=False,
        dtype=np.float32,
    )


def _can_reuse_oracle_sidecar(
    grid: beat_grid_mod.BeatGrid,
    *,
    use_mert_cache: bool,
    is_oracle_grid: bool | None = None,
) -> bool:
    """Return True iff sibling Oracle-aligned sidecars may be reused for ``grid``."""
    if not use_mert_cache:
        return False
    if is_oracle_grid is not None:
        return bool(is_oracle_grid)
    return str(getattr(grid, "tracker", "")).strip().lower() == "oracle"


def resolve_beat_synced_stems48_44k(
    audio_path: str,
    grid: beat_grid_mod.BeatGrid,
    *,
    device: torch.device | str | None = None,
    use_mert_cache: bool = False,
    is_oracle_grid: bool | None = None,
    stems_suffix: str = ddcl_structure.STRUCT_STEMS_CACHE_SUFFIX,
    dtype: Any = np.float16,
) -> np.ndarray:
    """Resolve beat-synced 36-ch 44.1 kHz ``stems48`` aligned strictly to ``grid``.

    Reuses a sibling ``.stems48_44k.npy`` sidecar only when
    ``use_mert_cache=True``, ``grid`` is verified as an Oracle grid, and the
    sidecar matches ``(grid.n_beats, 48, 36)`` exactly. Otherwise computes live
    from frame-level features (reusing the active Phase-1 Demucs frame cache
    when populated) aligned to ``grid.beat_times_with_end``.

    Args:
        audio_path: Path to the song audio file.
        grid: Predicted or oracle :class:`beat_grid_mod.BeatGrid`.
        device: Optional torch device for live HDemucs extraction.
        use_mert_cache: Allow Oracle-grid sidecar reuse when True.
        is_oracle_grid: Optional explicit override for Oracle-grid eligibility.
        stems_suffix: Sidecar suffix for verified Oracle-grid reuse.
        dtype: Output NumPy dtype (default ``np.float16``).

    Returns:
        Array of shape ``(grid.n_beats, 48, 36)`` cast to ``dtype``.
    """
    audio_p = pathlib.Path(audio_path)
    if _can_reuse_oracle_sidecar(
        grid, use_mert_cache=use_mert_cache, is_oracle_grid=is_oracle_grid
    ):
        stems_path = audio_p.with_suffix(stems_suffix)
        if stems_path.is_file():
            loaded = np.load(stems_path, allow_pickle=False)
            if (
                loaded.ndim == 3
                and int(loaded.shape[0]) == int(grid.n_beats)
                and int(loaded.shape[1]) == 48
                and int(loaded.shape[2]) == stems48.STEMS48_44K_FEATURE_DIM
            ):
                return loaded.astype(dtype, copy=False)
    fn = stems48.compute_beat_synced_stems48_44k_features
    if getattr(fn, "__module__", "") == stems48.__name__ and audio_p.is_file():
        phase1_cache = get_active_phase1_audio_cache()
        member_cache_dir = _resolve_stems48_frames_cache_dir(
            use_mert_cache=use_mert_cache
        )
        if phase1_cache is not None or member_cache_dir is not None:
            feats, f_times = _load_or_extract_stems48_frames(
                audio_path,
                fullband=True,
                device=device,
                phase1_cache=phase1_cache,
                member_cache_dir=member_cache_dir,
            )
            return stems48.align_stems48_features_to_beats(
                feats, f_times, grid.beat_times_with_end
            ).astype(dtype, copy=False)
        return fn(
            audio_path,
            grid.beat_times_with_end,
            device=device,
        ).astype(dtype, copy=False)
    return fn(audio_path, grid.beat_times_with_end).astype(dtype, copy=False)


def extract_optional_stems48_44k(
    audio_path: str,
    grid: beat_grid_mod.BeatGrid,
    itgpt_model: Any,
    *,
    device: torch.device | str | None = None,
    use_mert_cache: bool = False,
    is_oracle_grid: bool | None = None,
    stems_suffix: str = ddcl_structure.STRUCT_STEMS_CACHE_SUFFIX,
) -> np.ndarray | None:
    """Compute beat-synced 36-ch 44.1 kHz stems48 features iff required.

    Reuses a sibling ``.stems48_44k.npy`` sidecar only when
    ``use_mert_cache=True``, ``grid`` is verified as an Oracle grid, and the
    sidecar matches ``(grid.n_beats, 48, 36)`` exactly. Otherwise computes live
    from frame-level features aligned to ``grid.beat_times_with_end``.
    """
    if not needs_stems48_44k_transient(itgpt_model):
        return None
    return resolve_beat_synced_stems48_44k(
        audio_path,
        grid,
        device=device,
        use_mert_cache=use_mert_cache,
        is_oracle_grid=is_oracle_grid,
        stems_suffix=stems_suffix,
        dtype=np.float32,
    )


def _load_or_extract_accomp_hpss48_frames(
    audio_path: str,
    *,
    device: torch.device | str | None = None,
    phase1_cache: dict[str, dict[str, Any]] | None = None,
    member_cache_dir: pathlib.Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(feats, frame_times)`` reusing phase1 and scoped disk caches."""
    return _load_or_extract_cached_frames(
        audio_path,
        cache_key="accomp_hpss48_frames",
        subdir="accomp_hpss48_frames",
        tag="44k_v1",
        extract_fn=lambda: accomp_hpss48.extract_accomp_hpss48_frame_features(
            audio_path, device=device
        ),
        phase1_cache=phase1_cache,
        member_cache_dir=member_cache_dir,
    )


def resolve_beat_synced_accomp_hpss48(
    audio_path: str,
    grid: beat_grid_mod.BeatGrid,
    *,
    device: torch.device | str | None = None,
    use_mert_cache: bool = False,
    is_oracle_grid: bool | None = None,
    cache_suffix: str = accomp_hpss48.ACCOMP_HPSS48_CACHE_SUFFIX,
    dtype: Any = np.float16,
) -> np.ndarray:
    """Resolve beat-synced 4-ch vocal-free ``accomp_hpss48`` aligned to ``grid``."""
    audio_p = pathlib.Path(audio_path)
    if _can_reuse_oracle_sidecar(
        grid, use_mert_cache=use_mert_cache, is_oracle_grid=is_oracle_grid
    ):
        sidecar_path = audio_p.with_suffix(cache_suffix)
        if sidecar_path.is_file():
            loaded = np.load(sidecar_path, allow_pickle=False)
            if (
                loaded.ndim == 3
                and int(loaded.shape[0]) == int(grid.n_beats)
                and int(loaded.shape[1]) == 48
                and int(loaded.shape[2]) == accomp_hpss48.ACCOMP_HPSS48_FEATURE_DIM
            ):
                return loaded.astype(dtype, copy=False)
    fn = accomp_hpss48.compute_beat_synced_accomp_hpss48_features
    if getattr(fn, "__module__", "") == accomp_hpss48.__name__ and audio_p.is_file():
        phase1_cache = get_active_phase1_audio_cache()
        member_cache_dir = _resolve_stems48_frames_cache_dir(
            use_mert_cache=use_mert_cache
        )
        if phase1_cache is not None or member_cache_dir is not None:
            feats, f_times = _load_or_extract_accomp_hpss48_frames(
                audio_path,
                device=device,
                phase1_cache=phase1_cache,
                member_cache_dir=member_cache_dir,
            )
            return accomp_hpss48.align_accomp_hpss48_features_to_beats(
                feats, f_times, grid.beat_times_with_end
            ).astype(dtype, copy=False)
        return fn(
            audio_path,
            grid.beat_times_with_end,
            device=device,
        ).astype(dtype, copy=False)
    return fn(audio_path, grid.beat_times_with_end).astype(dtype, copy=False)


def extract_optional_accomp_hpss48(
    audio_path: str,
    grid: beat_grid_mod.BeatGrid,
    itgpt_model: Any,
    *,
    device: torch.device | str | None = None,
    use_mert_cache: bool = False,
    is_oracle_grid: bool | None = None,
    cache_suffix: str = accomp_hpss48.ACCOMP_HPSS48_CACHE_SUFFIX,
) -> np.ndarray | None:
    """Compute beat-synced 4-ch vocal-free ``accomp_hpss48`` features iff required."""
    if not needs_accomp_hpss48_transient(itgpt_model):
        return None
    return resolve_beat_synced_accomp_hpss48(
        audio_path,
        grid,
        device=device,
        use_mert_cache=use_mert_cache,
        is_oracle_grid=is_oracle_grid,
        cache_suffix=cache_suffix,
        dtype=np.float32,
    )


def _load_or_extract_superflux48_frames(
    audio_path: str,
    *,
    device: torch.device | str | None = None,
    phase1_cache: dict[str, dict[str, Any]] | None = None,
    member_cache_dir: pathlib.Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(feats, frame_times)`` reusing phase1 and scoped disk caches."""

    def _extract() -> tuple[np.ndarray, np.ndarray]:
        y, actual_sr = beat_grid_mod.load_mono_audio_cached(
            audio_path, sr=superflux48.SUPERFLUX48_SR
        )
        return superflux48.extract_superflux48_frame_features(
            audio_path,
            sr=superflux48.SUPERFLUX48_SR,
            y=y,
            y_sr=int(actual_sr),
            device=device,
        )

    return _load_or_extract_cached_frames(
        audio_path,
        cache_key="superflux48_frames",
        subdir="superflux48_frames",
        tag="22k_v1",
        extract_fn=_extract,
        phase1_cache=phase1_cache,
        member_cache_dir=member_cache_dir,
    )


def resolve_beat_synced_superflux48(
    audio_path: str,
    grid: beat_grid_mod.BeatGrid,
    *,
    device: torch.device | str | None = None,
    use_mert_cache: bool = False,
    is_oracle_grid: bool | None = None,
    cache_suffix: str = superflux48.SUPERFLUX48_CACHE_SUFFIX,
    dtype: Any = np.float16,
) -> np.ndarray:
    """Resolve beat-synced 4-ch vibrato-immune ``superflux48`` aligned to ``grid``."""
    audio_p = pathlib.Path(audio_path)
    if _can_reuse_oracle_sidecar(
        grid, use_mert_cache=use_mert_cache, is_oracle_grid=is_oracle_grid
    ):
        sidecar_path = audio_p.with_suffix(cache_suffix)
        if sidecar_path.is_file():
            loaded = np.load(sidecar_path, allow_pickle=False)
            if (
                loaded.ndim == 3
                and int(loaded.shape[0]) == int(grid.n_beats)
                and int(loaded.shape[1]) == 48
                and int(loaded.shape[2]) == superflux48.SUPERFLUX48_FEATURE_DIM
            ):
                return loaded.astype(dtype, copy=False)
    fn = superflux48.compute_beat_synced_superflux48_features
    if getattr(fn, "__module__", "") == superflux48.__name__ and audio_p.is_file():
        phase1_cache = get_active_phase1_audio_cache()
        member_cache_dir = _resolve_stems48_frames_cache_dir(
            use_mert_cache=use_mert_cache
        )
        if phase1_cache is not None or member_cache_dir is not None:
            feats, f_times = _load_or_extract_superflux48_frames(
                audio_path,
                device=device,
                phase1_cache=phase1_cache,
                member_cache_dir=member_cache_dir,
            )
            return superflux48.align_superflux48_features_to_beats(
                feats, f_times, grid.beat_times_with_end
            ).astype(dtype, copy=False)
        return fn(
            audio_path,
            grid.beat_times_with_end,
            device=device,
        ).astype(dtype, copy=False)
    return fn(audio_path, grid.beat_times_with_end).astype(dtype, copy=False)


def extract_optional_superflux48(
    audio_path: str,
    grid: beat_grid_mod.BeatGrid,
    itgpt_model: Any,
    *,
    device: torch.device | str | None = None,
    use_mert_cache: bool = False,
    is_oracle_grid: bool | None = None,
    cache_suffix: str = superflux48.SUPERFLUX48_CACHE_SUFFIX,
) -> np.ndarray | None:
    """Compute beat-synced 4-ch vibrato-immune ``superflux48`` features iff required."""
    if not needs_superflux48_transient(itgpt_model):
        return None
    return resolve_beat_synced_superflux48(
        audio_path,
        grid,
        device=device,
        use_mert_cache=use_mert_cache,
        is_oracle_grid=is_oracle_grid,
        cache_suffix=cache_suffix,
        dtype=np.float32,
    )


def extract_optional_beat_this_act(
    audio_path: str,
    grid: beat_grid_mod.BeatGrid,
    itgpt_model: Any,
    *,
    device: torch.device | str | None = None,
) -> dict[int, np.ndarray] | None:
    """Resolve and beat-sync 50 Hz Beat This! activations iff a model requests them.

    Resolution order for raw 50 Hz ``(time, 2)`` activations:
        1. Sibling ``.beat_this_act.npy`` via :func:`ddcl_features.load_beat_this_activations`.
        2. Per-song Phase-1 cache ``phase1_cache["beat_this_act"]`` populated by
           :func:`regularize.estimate_beats_beat_this`.
        3. Fallback :func:`beat_this_model.predict_frame_activations_from_audio`.

    Args:
        audio_path: Path to the source audio file.
        grid: Estimated or oracle :class:`BeatGrid`.
        itgpt_model: Loaded placement model or :class:`loaders.OnsetEnsembleModelWrapper`.
        device: Optional compute device for fallback Beat This! extraction.

    Returns:
        Mapping ``{n_frames_per_beat: (n_beats, n_frames_per_beat, 2) float32}``
        for members with ``use_beat_this_activations=True``, or ``None`` when no
        member uses Beat This! activations.
    """
    if not runtime.facade.resolve_facade_hook(
        "stepcovnet.stage1.inference",
        "needs_beat_this_activations",
        needs_beat_this_activations,
    )(itgpt_model):
        return None

    members = (
        list(itgpt_model.models)
        if isinstance(itgpt_model, loaders.OnsetEnsembleModelWrapper)
        and itgpt_model.models
        else [itgpt_model]
    )
    frame_counts: list[int] = []
    seen_nf: set[int] = set()
    for m in members:
        if single_needs_beat_this_activations(m):
            nf = int(getattr(m, "n_frames_per_beat", 24))
            if nf not in seen_nf:
                seen_nf.add(nf)
                frame_counts.append(nf)
    if not frame_counts:
        frame_counts = [int(getattr(members[0], "n_frames_per_beat", 24))]

    act_50hz: np.ndarray | None = None
    phase1_cache = get_active_phase1_audio_cache()
    try:
        act_50hz = ddcl_features.load_beat_this_activations(audio_path)
    except FileNotFoundError:
        act_50hz = None

    if act_50hz is None and phase1_cache is not None:
        act_50hz = phase1_cache["beat_this_act"].get(str(audio_path))

    if act_50hz is None:
        target_device = runtime.resolve_device(device)
        act_50hz = beat_this_model.predict_frame_activations_from_audio(
            str(audio_path),
            device=target_device,
            float16=(target_device.type == "cuda"),
        )
        if phase1_cache is not None:
            phase1_cache["beat_this_act"][str(audio_path)] = act_50hz

    beat_times = grid.beat_times_with_end
    return {
        nf: ddcl_features.beats_to_beat_activations_tensor(
            act_50hz, beat_times, n_frames=nf
        ).astype(np.float32, copy=False)
        for nf in frame_counts
    }


def extract_optional_struct_bar(
    audio_path: str,
    grid: beat_grid_mod.BeatGrid,
    itgpt_model: Any,
    *,
    device: torch.device | str | None = None,
    use_mert_cache: bool = True,
    is_oracle_grid: bool | None = None,
    mert_layers: tuple[int, ...] = beat_grid_mod.DEFAULT_MERT_LAYERS,
    cache_suffix: str = ddcl_structure.STRUCT_BAR_CACHE_SUFFIX,
    muq_suffix: str = ddcl_structure.STRUCT_MUQ_CACHE_SUFFIX,
    stems_suffix: str = ddcl_structure.STRUCT_STEMS_CACHE_SUFFIX,
    muq_fps: float = ddcl_structure.STRUCT_MUQ_FPS,
    target_n_beats: int | None = None,
    beat_stems48_44k: np.ndarray | None = None,
) -> np.ndarray | None:
    """Load or compute ``(n_beats, 14)`` ``struct_bar`` features iff a model requests them.

    Sibling ``.struct_bar.npy`` and ``.stems48_44k.npy`` sidecars are reused
    only when ``use_mert_cache=True``, ``grid`` is verified as an Oracle grid
    (``is_oracle_grid=True`` or ``grid.tracker == "oracle"``), and the sidecar
    beat count matches ``n_beats`` exactly. For raw-audio (e.g. Beat This!)
    grids or length mismatches, computes live from ``.muq`` frames and
    frame-level stems aligned to ``grid.beat_times_with_end``.
    """
    if not runtime.facade.resolve_facade_hook(
        "stepcovnet.stage1.inference",
        "needs_struct_bar",
        needs_struct_bar,
    )(itgpt_model):
        return None
    n_beats = int(grid.n_beats) if target_n_beats is None else int(target_n_beats)
    if n_beats <= 0:
        return np.zeros((0, ddcl_structure.STRUCT_BAR_DIM), dtype=np.float16)

    allow_oracle_sidecar = _can_reuse_oracle_sidecar(
        grid, use_mert_cache=use_mert_cache, is_oracle_grid=is_oracle_grid
    )
    audio_p = pathlib.Path(audio_path)
    if allow_oracle_sidecar and audio_p.with_suffix(cache_suffix).is_file():
        loaded = ddcl_structure.load_struct_bar_features(
            audio_path, cache_suffix=cache_suffix
        )
        if (
            loaded.ndim == 2
            and int(loaded.shape[0]) == n_beats
            and int(loaded.shape[1]) == ddcl_structure.STRUCT_BAR_DIM
        ):
            return loaded.astype(np.float16, copy=False)

    target_device = runtime.resolve_device(device)
    phase1_cache = get_active_phase1_audio_cache()
    muq_arr = (
        phase1_cache["raw_ssl"].get((str(audio_path), muq_suffix))
        if phase1_cache is not None
        else None
    )
    if muq_arr is None:
        load_fn = runtime.facade.resolve_facade_hook(
            "stepcovnet.stage1.inference",
            "load_or_extract_mert_for_audio",
            load_or_extract_mert_for_audio,
        )
        load_kw: dict[str, Any] = {
            "mert_layers": mert_layers,
            "mert_cache_suffix": muq_suffix,
            "device": "cuda" if target_device.type == "cuda" else "cpu",
            "use_mert_cache": use_mert_cache,
        }
        if load_fn is load_or_extract_mert_for_audio:
            load_kw["preserve_fp16"] = True
        muq_arr = load_fn(audio_path, **load_kw)
        if phase1_cache is not None:
            phase1_cache["raw_ssl"][(str(audio_path), muq_suffix)] = muq_arr

    stems_arr: np.ndarray | None = beat_stems48_44k
    if stems_arr is None and allow_oracle_sidecar:
        stems_path = audio_p.with_suffix(stems_suffix)
        if stems_path.is_file():
            stems_cand = np.load(stems_path, allow_pickle=False)
            if (
                stems_cand.ndim == 3
                and int(stems_cand.shape[0]) == n_beats
                and int(stems_cand.shape[1]) == 48
                and int(stems_cand.shape[2]) == stems48.STEMS48_44K_FEATURE_DIM
            ):
                stems_arr = stems_cand
    if stems_arr is None:
        fn = stems48.compute_beat_synced_stems48_44k_features
        if getattr(fn, "__module__", "") == stems48.__name__ and audio_p.is_file():
            member_cache_dir = _resolve_stems48_frames_cache_dir(
                use_mert_cache=use_mert_cache
            )
            if phase1_cache is not None or member_cache_dir is not None:
                feats, f_times = _load_or_extract_stems48_frames(
                    audio_path,
                    fullband=True,
                    device=target_device,
                    phase1_cache=phase1_cache,
                    member_cache_dir=member_cache_dir,
                )
                stems_arr = stems48.align_stems48_features_to_beats(
                    feats, f_times, grid.beat_times_with_end
                ).astype(np.float32)
            else:
                stems_arr = fn(
                    audio_path, grid.beat_times_with_end, device=target_device
                ).astype(np.float32)
        else:
            stems_arr = fn(audio_path, grid.beat_times_with_end).astype(np.float32)

    beat_times = (
        grid.beat_times_with_end
        if grid.beat_times_with_end.size >= n_beats + 1
        else grid.beat_times
    )
    sb = ddcl_structure.compute_song_struct_bar_features(
        muq_arr,
        stems_arr,
        beat_times,
        muq_fps=muq_fps,
        dtype=np.float16,
    )
    return ddcl_structure.slice_or_pad_struct_bar(sb, n_beats)


def resolve_member_mert_suffix(model: Any, default_suffix: str) -> str:
    """Return the SSL feature suffix requested by ``model``, else ``default_suffix``.

    Args:
        model: Loaded onset placement model object.
        default_suffix: Fallback SSL cache suffix when ``model`` omits it.

    Returns:
        Resolved cache filename suffix string.
    """
    raw = getattr(model, "mert_cache_suffix", None)
    text = str(raw).strip() if raw is not None else ""
    return text or default_suffix


def resolve_member_secondary_mert_suffix(model: Any) -> str:
    """Return the secondary SSL cache suffix requested by ``model``, else ``""``.

    Args:
        model: Loaded onset placement model object.

    Returns:
        Resolved secondary cache filename suffix (empty for single-SSL).
    """
    raw = getattr(model, "secondary_mert_cache_suffix", "")
    return raw.strip() if isinstance(raw, str) else ""


def resolve_member_tertiary_mert_suffix(model: Any) -> str:
    """Return the tertiary SSL cache suffix requested by ``model``, else ``""``.

    Args:
        model: Loaded onset placement model object.

    Returns:
        Resolved tertiary cache filename suffix (empty for single/Dual-SSL).
    """
    raw = getattr(model, "tertiary_mert_cache_suffix", "")
    return raw.strip() if isinstance(raw, str) else ""


def _format_ssl_cache_key(sfx: str, sec_sfx: str, tert_sfx: str) -> str:
    if sec_sfx and tert_sfx:
        return f"{sfx}+{sec_sfx}+{tert_sfx}"
    if tert_sfx:
        return f"{sfx}++{tert_sfx}"
    return f"{sfx}+{sec_sfx}" if sec_sfx else sfx


def resolve_member_ssl_cache_key(model: Any, default_suffix: str) -> str:
    """Return composite SSL cache key for ``model``."""
    sfx = resolve_member_mert_suffix(model, default_suffix)
    sec_sfx = resolve_member_secondary_mert_suffix(model)
    tert_sfx = resolve_member_tertiary_mert_suffix(model)
    return _format_ssl_cache_key(sfx, sec_sfx, tert_sfx)


def _resolve_member_preserve_primary_layers(model: Any) -> bool:
    """Return whether ``model`` expects packed 4D-primary + 3D-secondary SSL."""
    base = getattr(model, "_orig_mod", model)
    raw = getattr(
        model,
        "preserve_primary_layers",
        getattr(base, "preserve_primary_layers", False),
    )
    return bool(raw) if isinstance(raw, (bool, int, np.bool_)) else False


def prepare_beat_ssl_for_onset_model(
    audio_path: str,
    grid: beat_grid_mod.BeatGrid,
    itgpt_model: Any,
    *,
    mert_layers: tuple[int, ...],
    mert_cache_suffix: str,
    device: str,
    use_mert_cache: bool,
    out_dtype: np.dtype | type | None = None,
) -> tuple[np.ndarray, dict[int, np.ndarray], dict[tuple[str, int], np.ndarray]]:
    """Load/extract each unique SSL backbone suffix once and beat-sync per ``n_frames``.

    Supports single-SSL, Dual-SSL, and Tri-SSL (primary + secondary + optional
    tertiary SSL early fusion via ``secondary_mert_cache_suffix`` and
    ``tertiary_mert_cache_suffix``) across ``24f`` and ``48f``.
    Multi-SSL entries are keyed in ``by_suffix_and_n_frames`` using the
    composite key ``(f"{sfx}+{sec_sfx}", n_frames)`` or
    ``(f"{sfx}+{sec_sfx}+{tert_sfx}", n_frames)``.

    Args:
        audio_path: Path to the source audio file.
        grid: Estimated song :class:`BeatGrid`.
        itgpt_model: Loaded placement model or :class:`loaders.OnsetEnsembleModelWrapper`.
        mert_layers: MERT transformer layer indices for fallback MERT extraction.
        mert_cache_suffix: Default SSL cache suffix.
        device: Compute device string for on-demand SSL extraction.
        use_mert_cache: Whether to read/write the shared SHA-256 disk cache.

    Returns:
        Tuple ``(primary_beat_features, by_n_frames, by_suffix_and_n_frames)``.
    """
    members = (
        list(itgpt_model.models)
        if isinstance(itgpt_model, loaders.OnsetEnsembleModelWrapper)
        and itgpt_model.models
        else [itgpt_model]
    )
    pair_order: list[tuple[str, str, str, int]] = []
    seen_pairs: set[tuple[str, str, str, int]] = set()
    pair_preserve: dict[tuple[str, str, str, int], bool] = {}
    for m in members:
        sfx = resolve_member_mert_suffix(m, mert_cache_suffix)
        sec_sfx = resolve_member_secondary_mert_suffix(m)
        tert_sfx = resolve_member_tertiary_mert_suffix(m)
        nf = int(getattr(m, "n_frames_per_beat", 24))
        preserve = _resolve_member_preserve_primary_layers(m)
        pair = (sfx, sec_sfx, tert_sfx, nf)
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            pair_order.append(pair)
            pair_preserve[pair] = preserve
        else:
            pair_preserve[pair] = pair_preserve[pair] or preserve

    raw_by_suffix: dict[str, np.ndarray] = {}
    raw_reduced_by_key: dict[tuple[str, bool, bool], np.ndarray] = {}
    beat_by_key: dict[tuple[str, bool, bool, int], np.ndarray] = {}
    by_suffix_nf: dict[tuple[str, int], np.ndarray] = {}
    primary_sfx, primary_sec_sfx, primary_tert_sfx, primary_nf = pair_order[0]
    by_nf_primary: dict[int, np.ndarray] = {}
    load_fn = runtime.facade.resolve_facade_hook(
        "stepcovnet.stage1.inference",
        "load_or_extract_mert_for_audio",
        load_or_extract_mert_for_audio,
    )
    phase1_cache = get_active_phase1_audio_cache()
    eff_out_dtype = np.dtype(np.float32 if out_dtype is None else out_dtype)
    want_fp16_load = eff_out_dtype == np.float16

    def _load_raw_ssl(sfx_name: str) -> np.ndarray:
        if sfx_name in raw_by_suffix:
            return raw_by_suffix[sfx_name]
        if phase1_cache is not None:
            raw_cache = phase1_cache["raw_ssl"]
            ck = (str(audio_path), sfx_name)
            if ck in raw_cache:
                raw_by_suffix[sfx_name] = raw_cache[ck]
                return raw_by_suffix[sfx_name]
        load_kw: dict[str, Any] = {
            "mert_layers": mert_layers,
            "mert_cache_suffix": sfx_name,
            "device": device,
            "use_mert_cache": use_mert_cache,
        }
        if load_fn is load_or_extract_mert_for_audio:
            load_kw["preserve_fp16"] = want_fp16_load
        arr = load_fn(audio_path, **load_kw)
        raw_by_suffix[sfx_name] = arr
        if phase1_cache is not None:
            phase1_cache["raw_ssl"][(str(audio_path), sfx_name)] = arr
        return arr

    def _beat_sync_ssl(sfx_name: str, *, reduce_layers: bool, nf: int) -> np.ndarray:
        raw = _load_raw_ssl(sfx_name)
        will_reduce = bool(reduce_layers and raw.ndim == 3)
        narrow_to_fp16 = want_fp16_load and (will_reduce or raw.dtype == np.float32)
        bk = (sfx_name, will_reduce, bool(narrow_to_fp16), int(nf))
        cached_b = beat_by_key.get(bk)
        if cached_b is not None:
            return cached_b
        prepped = _prep_raw_ssl(sfx_name, reduce_layers=reduce_layers)
        synced = ddcl_features.beats_to_mert_tensor(
            prepped, grid.beat_times_with_end, n_frames=nf
        )
        beat_by_key[bk] = synced
        return synced

    def _prep_raw_ssl(sfx_name: str, *, reduce_layers: bool) -> np.ndarray:
        raw = _load_raw_ssl(sfx_name)
        will_reduce = bool(reduce_layers and raw.ndim == 3)
        # Pre-reduce and/or pre-cast once at 100 Hz so beat indexing and fusion
        # move less memory while preserving exact float32 mean precision.
        narrow_to_fp16 = eff_out_dtype == np.float16 and (
            will_reduce or raw.dtype == np.float32
        )
        cache_k = (sfx_name, will_reduce, bool(narrow_to_fp16))
        cached = raw_reduced_by_key.get(cache_k)
        if cached is not None:
            return cached
        if will_reduce:
            prepped = fp16_ops.fast_fp16_mean_f32(raw, axis=1)
            if eff_out_dtype == np.float16:
                prepped = prepped.astype(np.float16)
        elif narrow_to_fp16:
            prepped = raw.astype(np.float16)
        else:
            prepped = raw
        raw_reduced_by_key[cache_k] = prepped
        return prepped

    for sfx, sec_sfx, tert_sfx, nf in pair_order:
        preserve = pair_preserve[(sfx, sec_sfx, tert_sfx, nf)]
        extra_suffixes = [s for s in (sec_sfx, tert_sfx) if s]
        if extra_suffixes:
            raw_prim = _load_raw_ssl(sfx)
            raw_extras = [_load_raw_ssl(s) for s in extra_suffixes]
            all_same_3d_layers = raw_prim.ndim == 3 and all(
                r.ndim == 3 and r.shape[1] == raw_prim.shape[1] for r in raw_extras
            )
            prim_beats = _beat_sync_ssl(
                sfx, reduce_layers=(not preserve and not all_same_3d_layers), nf=nf
            )
            extra_beats = [
                _beat_sync_ssl(s, reduce_layers=(not all_same_3d_layers), nf=nf)
                for s in extra_suffixes
            ]
            beat_arr = ddcl_features.fuse_beat_ssl_tensors(
                prim_beats,
                extra_beats[0],
                tertiary=(extra_beats[1] if len(extra_beats) > 1 else None),
                dtype=eff_out_dtype,
                preserve_primary_layers=preserve,
            )
            cache_key = _format_ssl_cache_key(sfx, sec_sfx, tert_sfx)
        else:
            prim_beats = _beat_sync_ssl(sfx, reduce_layers=False, nf=nf)
            beat_arr = prim_beats.astype(eff_out_dtype, copy=False)
            cache_key = sfx
        by_suffix_nf[(cache_key, nf)] = beat_arr
        if (
            sfx == primary_sfx
            and sec_sfx == primary_sec_sfx
            and tert_sfx == primary_tert_sfx
        ):
            by_nf_primary[nf] = beat_arr
    primary_cache_key = _format_ssl_cache_key(
        primary_sfx, primary_sec_sfx, primary_tert_sfx
    )
    return by_suffix_nf[(primary_cache_key, primary_nf)], by_nf_primary, by_suffix_nf


def prepare_beat_mert_for_onset_model(
    mert_100hz: np.ndarray,
    grid: beat_grid_mod.BeatGrid,
    itgpt_model: Any,
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Build primary beat MERT tensor and a per-``n_frames`` cache once."""
    if (
        isinstance(itgpt_model, loaders.OnsetEnsembleModelWrapper)
        and itgpt_model.models
    ):
        frame_counts = [
            int(getattr(m, "n_frames_per_beat", 24)) for m in itgpt_model.models
        ]
    else:
        frame_counts = [int(getattr(itgpt_model, "n_frames_per_beat", 24))]
    by_nf: dict[int, np.ndarray] = {}
    for nf in frame_counts:
        if nf not in by_nf:
            by_nf[nf] = ddcl_features.beats_to_mert_tensor(
                mert_100hz, grid.beat_times_with_end, n_frames=nf
            ).astype(np.float32)
    return by_nf[frame_counts[0]], by_nf
