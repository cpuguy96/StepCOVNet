"""Disk serialization and exact float32 I/O for Stage-1 member pack caches."""

from __future__ import annotations

import dataclasses
import pathlib
import tempfile
import zipfile
import zlib
from typing import Any

import numpy as np

from stepcovnet.core import disk_cache

__all__ = [
    "CachedMemberPack",
    "compute_audio_nonzero_mask",
    "load_member_pack_cache",
    "save_member_pack_cache",
]

_NPZ_SUFFIXES: tuple[str, ...] = (".npz",)


@dataclasses.dataclass(frozen=True)
class CachedMemberPack:
    """Exact float32 outputs produced by one Stage-1 member across pack presets.

    Attributes:
        probs: Per-preset slot probability arrays ``(n_beats, n_slots)`` in float32.
        hs: Optional per-preset hold-start probability arrays in float32.
        he: Optional per-preset hold-end probability arrays in float32.
        off: Optional per-preset sub-slot offset arrays in float32.
        card: Optional per-preset beat cardinality logits in float32.
        trans: Optional per-preset beat transition probabilities in float32.
        jump: Optional per-preset jump probability arrays in float32.
        audio_nz: Optional ``(n_beats,)`` boolean mask of non-silent SSL beats.
        saved_want_hold: Whether hold heads were requested when saved.
        saved_want_subslot: Whether sub-slot offsets were requested when saved.
        saved_want_card: Whether cardinality logits were requested when saved.
        saved_want_trans: Whether transition probabilities were requested when saved.
        saved_want_jump: Whether jump probabilities were requested when saved.
    """

    probs: list[np.ndarray]
    hs: list[np.ndarray] | None = None
    he: list[np.ndarray] | None = None
    off: list[np.ndarray] | None = None
    card: list[np.ndarray] | None = None
    trans: list[np.ndarray] | None = None
    jump: list[np.ndarray] | None = None
    audio_nz: np.ndarray | None = None
    saved_want_hold: bool = False
    saved_want_subslot: bool = False
    saved_want_card: bool = False
    saved_want_trans: bool = False
    saved_want_jump: bool = False

    def satisfies(
        self,
        *,
        want_hold: bool,
        want_subslot: bool,
        want_card: bool,
        want_trans: bool,
        want_jump: bool,
        need_audio_nz: bool = False,
    ) -> bool:
        """Return True iff this cached payload contains every requested head.

        Args:
            want_hold: Whether hold-start/hold-end outputs are required.
            want_subslot: Whether sub-slot offset outputs are required.
            want_card: Whether beat cardinality logits are required.
            want_trans: Whether beat transition probabilities are required.
            want_jump: Whether jump probabilities are required.
            need_audio_nz: Whether ``audio_nz`` is required for ensemble HMM.
        """
        return (
            (not want_hold or self.saved_want_hold)
            and (not want_subslot or self.saved_want_subslot)
            and (not want_card or self.saved_want_card)
            and (not want_trans or self.saved_want_trans)
            and (not want_jump or self.saved_want_jump)
            and (not need_audio_nz or self.audio_nz is not None)
        )


def _cache_path(cache_dir: pathlib.Path, key: str) -> pathlib.Path:
    """Return ``.npz`` cache path for ``key`` inside ``cache_dir``."""
    return cache_dir / f"{key}.npz"


def _load_optional_array_list(
    archive: Any,
    prefix: str,
    n_presets: int,
) -> list[np.ndarray] | None:
    """Load ``prefix_0..prefix_{n_presets-1}`` as float32 arrays when flagged present."""
    if not bool(archive[f"has_{prefix}"]):
        return None
    return [
        np.asarray(archive[f"{prefix}_{idx}"], dtype=np.float32)
        for idx in range(n_presets)
    ]


def load_member_pack_cache(
    cache_dir: pathlib.Path,
    key: str,
    *,
    n_presets: int,
) -> CachedMemberPack | None:
    """Load exact float32 cached member outputs from ``cache_dir`` if intact.

    Corrupt or incompatible ``.npz`` files are automatically unlinked and treated
    as cache misses.

    Args:
        cache_dir: Directory containing per-member ``.npz`` cache entries.
        key: Deterministic key from :func:`build_member_pack_cache_key`.
        n_presets: Expected number of pack presets in ``probs``.

    Returns:
        Loaded :class:`CachedMemberPack`, or ``None`` on cache miss / corruption.
    """
    path = _cache_path(cache_dir, key)
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as archive:
            if int(archive["n_presets"]) != int(n_presets):
                raise ValueError("n_presets mismatch")
            probs = [
                np.asarray(archive[f"probs_{idx}"], dtype=np.float32)
                for idx in range(n_presets)
            ]
            if any(p.ndim != 2 for p in probs):
                raise ValueError("probs array rank mismatch")
            hs = _load_optional_array_list(archive, "hs", n_presets)
            he = _load_optional_array_list(archive, "he", n_presets)
            off = _load_optional_array_list(archive, "off", n_presets)
            card = _load_optional_array_list(archive, "card", n_presets)
            trans = _load_optional_array_list(archive, "trans", n_presets)
            jump = _load_optional_array_list(archive, "jump", n_presets)
            audio_nz = (
                np.asarray(archive["audio_nz"], dtype=bool)
                if bool(archive["has_audio_nz"])
                else None
            )
            if audio_nz is not None and (
                audio_nz.ndim != 1
                or (probs and int(audio_nz.shape[0]) != int(probs[0].shape[0]))
            ):
                raise ValueError("audio_nz shape mismatch")
            pack = CachedMemberPack(
                probs=probs,
                hs=hs,
                he=he,
                off=off,
                card=card,
                trans=trans,
                jump=jump,
                audio_nz=audio_nz,
                saved_want_hold=bool(archive["saved_want_hold"]),
                saved_want_subslot=bool(archive["saved_want_subslot"]),
                saved_want_card=bool(archive["saved_want_card"]),
                saved_want_trans=bool(archive["saved_want_trans"]),
                saved_want_jump=bool(archive["saved_want_jump"]),
            )
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile, zlib.error):
        path.unlink(missing_ok=True)
        return None
    disk_cache.touch_cache_hit(path)
    return pack


def _merge_pack_with_existing(
    pack: CachedMemberPack,
    existing: CachedMemberPack | None,
) -> CachedMemberPack:
    """Preserve previously cached auxiliary heads when upgrading a partial hit."""
    if existing is None or len(existing.probs) != len(pack.probs):
        return pack
    keep_hold = not pack.saved_want_hold and existing.saved_want_hold
    keep_subslot = not pack.saved_want_subslot and existing.saved_want_subslot
    keep_card = not pack.saved_want_card and existing.saved_want_card
    keep_trans = not pack.saved_want_trans and existing.saved_want_trans
    keep_jump = not pack.saved_want_jump and existing.saved_want_jump
    return CachedMemberPack(
        probs=pack.probs,
        hs=existing.hs if keep_hold else pack.hs,
        he=existing.he if keep_hold else pack.he,
        off=existing.off if keep_subslot else pack.off,
        card=existing.card if keep_card else pack.card,
        trans=existing.trans if keep_trans else pack.trans,
        jump=existing.jump if keep_jump else pack.jump,
        audio_nz=pack.audio_nz if pack.audio_nz is not None else existing.audio_nz,
        saved_want_hold=pack.saved_want_hold or existing.saved_want_hold,
        saved_want_subslot=pack.saved_want_subslot or existing.saved_want_subslot,
        saved_want_card=pack.saved_want_card or existing.saved_want_card,
        saved_want_trans=pack.saved_want_trans or existing.saved_want_trans,
        saved_want_jump=pack.saved_want_jump or existing.saved_want_jump,
    )


def _store_optional_array_list(
    payload: dict[str, Any],
    prefix: str,
    arrays: list[np.ndarray] | None,
) -> None:
    """Insert ``has_<prefix>`` and exact float32 ``<prefix>_i`` entries into ``payload``."""
    payload[f"has_{prefix}"] = np.asarray(arrays is not None, dtype=bool)
    if arrays is not None:
        for idx, arr in enumerate(arrays):
            payload[f"{prefix}_{idx}"] = np.asarray(arr, dtype=np.float32)


def save_member_pack_cache(
    cache_dir: pathlib.Path,
    key: str,
    pack: CachedMemberPack,
    *,
    existing: CachedMemberPack | None = None,
) -> pathlib.Path:
    """Atomically save exact float32 member predictions to ``cache_dir``.

    Args:
        cache_dir: Directory storing per-member ``.npz`` cache files.
        key: Deterministic key from :func:`build_member_pack_cache_key`.
        pack: Freshly computed :class:`CachedMemberPack`.
        existing: Optional prior partial cache payload whose extra heads are preserved.

    Returns:
        Path to the persisted ``.npz`` file.
    """
    merged = _merge_pack_with_existing(pack, existing)
    payload: dict[str, Any] = {
        "n_presets": np.asarray(len(merged.probs), dtype=np.int64),
        "saved_want_hold": np.asarray(merged.saved_want_hold, dtype=bool),
        "saved_want_subslot": np.asarray(merged.saved_want_subslot, dtype=bool),
        "saved_want_card": np.asarray(merged.saved_want_card, dtype=bool),
        "saved_want_trans": np.asarray(merged.saved_want_trans, dtype=bool),
        "saved_want_jump": np.asarray(merged.saved_want_jump, dtype=bool),
        "has_audio_nz": np.asarray(merged.audio_nz is not None, dtype=bool),
    }
    for idx, arr in enumerate(merged.probs):
        payload[f"probs_{idx}"] = np.asarray(arr, dtype=np.float32)
    _store_optional_array_list(payload, "hs", merged.hs)
    _store_optional_array_list(payload, "he", merged.he)
    _store_optional_array_list(payload, "off", merged.off)
    _store_optional_array_list(payload, "card", merged.card)
    _store_optional_array_list(payload, "trans", merged.trans)
    _store_optional_array_list(payload, "jump", merged.jump)
    if merged.audio_nz is not None:
        payload["audio_nz"] = np.asarray(merged.audio_nz, dtype=bool)

    cache_dir.mkdir(parents=True, exist_ok=True)
    path = _cache_path(cache_dir, key)
    tmp_path: pathlib.Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=cache_dir,
            prefix=f".{key}.",
            suffix=".tmp.npz",
            delete=False,
        ) as tmp_file:
            tmp_path = pathlib.Path(tmp_file.name)
            np.savez_compressed(tmp_file, **payload)
            tmp_file.flush()
        tmp_path.replace(path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)

    max_bytes = disk_cache.resolve_cache_max_bytes(
        disk_cache.AUX_CACHE_MAX_GIB_ENV_VAR,
        disk_cache.DEFAULT_AUX_CACHE_MAX_GIB,
    )
    disk_cache.record_cache_write(
        cache_dir,
        disk_cache.safe_file_size(path),
        suffixes=_NPZ_SUFFIXES,
    )
    if not disk_cache.can_write_to_cache(
        cache_dir,
        0,
        min_free_bytes=0,
        max_bytes=max_bytes,
        suffixes=_NPZ_SUFFIXES,
    ):
        disk_cache.enforce_disk_cache_budget(
            cache_dir,
            max_bytes=max_bytes,
            suffixes=_NPZ_SUFFIXES,
            protected_filenames=(path,),
        )
    return path


def compute_audio_nonzero_mask(beat_mert: np.ndarray) -> np.ndarray:
    """Return 1-D boolean mask of beats with any nonzero SSL feature value."""
    n_beats = int(beat_mert.shape[0])
    if n_beats <= 0:
        return np.empty((0,), dtype=bool)
    return np.asarray(
        np.max(np.abs(beat_mert), axis=tuple(range(1, beat_mert.ndim))) > 0.0,
        dtype=bool,
    )
