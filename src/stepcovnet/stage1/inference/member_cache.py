"""Per-member Stage-1 raw-probability disk cache for fast ensemble/decode sweeps."""

from __future__ import annotations

import collections.abc
import contextlib
import contextvars
import dataclasses
import hashlib
import json
import pathlib
import tempfile
import zipfile
import zlib
from typing import Any

import numpy as np
import torch

from stepcovnet.core import disk_cache
from stepcovnet.stage1 import constants as itgpt_constants
from stepcovnet.stage1.inference import loaders

__all__ = [
    "CACHE_FORMAT_VERSION",
    "CachedMemberPack",
    "MemberCacheProbe",
    "MemberCacheQuery",
    "MemberCacheScope",
    "build_member_pack_cache_key",
    "compute_audio_nonzero_mask",
    "get_active_member_cache",
    "get_active_member_cache_dir",
    "load_member_pack_cache",
    "member_cache_scope",
    "probe_member_cache",
    "resolve_member_checkpoint_path",
    "resolve_member_effective_decode_params",
    "save_member_pack_cache",
]

CACHE_FORMAT_VERSION: str = "s1_member_pack_v1"

_NPZ_SUFFIXES: tuple[str, ...] = (".npz",)


@dataclasses.dataclass
class MemberCacheScope:
    """Active per-member Stage-1 cache directory and hit/miss counters.

    Attributes:
        cache_dir: Directory storing per-member compressed float32 ``.npz`` files.
        hits: Count of member cache hits recorded inside this scope.
        misses: Count of member cache misses recorded inside this scope.
    """

    cache_dir: pathlib.Path
    hits: int = 0
    misses: int = 0


_ACTIVE_MEMBER_CACHE: contextvars.ContextVar[MemberCacheScope | None] = (
    contextvars.ContextVar("_stepcovnet_s1_member_cache", default=None)
)


@contextlib.contextmanager
def member_cache_scope(
    cache_dir: str | pathlib.Path | None,
) -> collections.abc.Iterator[MemberCacheScope | None]:
    """Activate per-member Stage-1 raw-probability caching within a ``with`` block.

    Args:
        cache_dir: Target cache directory, or ``None`` to leave caching disabled.

    Yields:
        Active :class:`MemberCacheScope`, or ``None`` when ``cache_dir`` is ``None``.
    """
    if cache_dir is None:
        yield None
        return
    scope = MemberCacheScope(cache_dir=pathlib.Path(cache_dir))
    token = _ACTIVE_MEMBER_CACHE.set(scope)
    try:
        yield scope
    finally:
        _ACTIVE_MEMBER_CACHE.reset(token)


def get_active_member_cache() -> MemberCacheScope | None:
    """Return the active :class:`MemberCacheScope`, or ``None`` if inactive."""
    return _ACTIVE_MEMBER_CACHE.get()


def get_active_member_cache_dir() -> pathlib.Path | None:
    """Return the active per-member cache directory, or ``None`` if inactive."""
    scope = _ACTIVE_MEMBER_CACHE.get()
    return scope.cache_dir if scope is not None else None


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


def resolve_member_checkpoint_path(
    itgpt_model: Any,
    member: Any,
    member_idx: int,
) -> pathlib.Path | None:
    """Return existing checkpoint path for ``member`` or ``None`` if synthetic.

    Args:
        itgpt_model: Single model or :class:`loaders.OnsetEnsembleModelWrapper`.
        member: Individual Stage-1 member model.
        member_idx: Zero-based index of ``member`` inside ``itgpt_model``.
    """
    raw: Any = None
    if (
        isinstance(itgpt_model, loaders.OnsetEnsembleModelWrapper)
        and itgpt_model.checkpoint_paths is not None
        and 0 <= member_idx < len(itgpt_model.checkpoint_paths)
    ):
        raw = itgpt_model.checkpoint_paths[member_idx]
    if not raw:
        raw = getattr(member, "checkpoint_path", None)
    if not raw:
        return None
    path = pathlib.Path(str(raw))
    return path if path.is_file() else None


def _file_fingerprint(path: pathlib.Path) -> str:
    """Return resolved-path + mtime_ns + size fingerprint for an existing file."""
    resolved = path.resolve(strict=False)
    st = resolved.stat()
    return f"{resolved.as_posix()}@{st.st_mtime_ns}:{st.st_size}"


def _audio_source_fingerprint(audio_path: str) -> str:
    """Return stable audio source identifier incorporating file stat when present."""
    path = pathlib.Path(audio_path)
    if path.is_file():
        return _file_fingerprint(path)
    return str(audio_path)


def _hash_hmm_params(
    hmm_params: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
) -> str:
    """Return short SHA-256 digest over ``(vocab_patterns, log_uni, log_trans)``."""
    if hmm_params is None:
        return ""
    hasher = hashlib.sha256()
    for arr in hmm_params:
        c_arr = np.ascontiguousarray(arr)
        hasher.update(str(c_arr.dtype).encode("ascii"))
        hasher.update(str(c_arr.shape).encode("ascii"))
        hasher.update(c_arr.tobytes())
    return hasher.hexdigest()[:20]


def resolve_member_effective_decode_params(
    member: Any,
    *,
    max_beats: int | None,
    blend_w: float,
    run_member_vocab_blend: bool,
    hmm_alpha: float,
    card_w: float,
    run_member_hmm: bool,
    resolved_hmm_params: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
) -> tuple[int, float, float, float, tuple[np.ndarray, np.ndarray, np.ndarray] | None]:
    """Return effective ``(max_beats, blend_w, hmm_alpha, card_w, hmm_params)`` for one member.

    Args:
        member: Individual Stage-1 model.
        max_beats: Optional explicit beat chunk override.
        blend_w: Requested beat-vocab blend weight.
        run_member_vocab_blend: Whether vocab blending is enabled for ``member``.
        hmm_alpha: Requested beat-HMM alpha.
        card_w: Requested beat cardinality emission weight.
        run_member_hmm: Whether HMM runs per-member rather than at ensemble level.
        resolved_hmm_params: Explicit or ensemble-resolved HMM parameter tuple.

    Returns:
        Tuple ``(eff_max_beats, eff_blend_w, eff_hmm_alpha, eff_card_w, eff_hmm_params)``.
    """
    unwrapped = getattr(member, "_orig_mod", member)
    eff_max_beats = int(
        max_beats
        if max_beats is not None
        else getattr(member, "max_beats", itgpt_constants.MAX_BEATS)
    )
    has_vocab = isinstance(
        getattr(unwrapped, "beat_vocab_patterns", None), torch.Tensor
    ) and callable(getattr(unwrapped, "forward_with_aux", None))
    eff_blend_w = (
        float(blend_w)
        if (float(blend_w) > 0.0 and run_member_vocab_blend and has_vocab)
        else 0.0
    )
    eff_hmm_params = (
        resolved_hmm_params
        if resolved_hmm_params is not None
        else getattr(unwrapped, "beat_hmm_params", None)
    )
    use_member_hmm = (
        bool(run_member_hmm) and float(hmm_alpha) > 0.0 and eff_hmm_params is not None
    )
    eff_hmm_alpha = float(hmm_alpha) if use_member_hmm else 0.0
    eff_card_w = float(card_w) if use_member_hmm else 0.0
    return (
        eff_max_beats,
        eff_blend_w,
        eff_hmm_alpha,
        eff_card_w,
        eff_hmm_params if use_member_hmm else None,
    )


def build_member_pack_cache_key(
    *,
    checkpoint_path: pathlib.Path,
    audio_path: str,
    adj_beat_times_with_end: np.ndarray,
    per_beat_bpm: np.ndarray,
    orig_n_beats: int,
    n_beats: int,
    preset_sig: collections.abc.Sequence[tuple[int, int]],
    max_beats: int,
    amp_dtype: torch.dtype | None,
    s1_shift_tta: bool,
    s1_bar_phase_tta: bool,
    eff_blend_w: float,
    eff_hmm_alpha: float,
    eff_card_w: float,
    eff_hmm_params: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    mert_layers: tuple[int, ...],
    mert_cache_suffix: str,
    grid_tracker: str,
    use_mert_cache: bool,
) -> str:
    """Build deterministic SHA-256 cache key for one member's raw pack predictions.

    Intentionally excludes ``DifficultyPreset.name``, ensemble pooling weights
    (including ``intro_weights``), and post-prediction decoding thresholds so
    weight, intro-weight, threshold, and 1-of-N member swap sweeps reuse cached
    member probabilities bit-for-bit.

    Args:
        checkpoint_path: Existing checkpoint file for this Stage-1 member.
        audio_path: Source audio file path.
        adj_beat_times_with_end: Downbeat-adjusted beat timestamps with end time.
        per_beat_bpm: Per-beat BPM array sliced to ``n_beats``.
        orig_n_beats: Original beat count prior to downbeat trim/pad.
        n_beats: Adjusted beat count passed into the Stage-1 model.
        preset_sig: Sequence of ``(meter, target_n_steps)`` pairs per pack preset.
        max_beats: Effective Stage-1 beat chunk length.
        amp_dtype: Effective autocast dtype (or ``None`` on CPU).
        s1_shift_tta: Whether intra-beat shift TTA is enabled.
        s1_bar_phase_tta: Whether 4-phase bar TTA is enabled.
        eff_blend_w: Effective per-member beat-vocab blend weight.
        eff_hmm_alpha: Effective per-member HMM alpha (``0.0`` when deferred).
        eff_card_w: Effective per-member HMM cardinality weight.
        eff_hmm_params: Effective per-member HMM parameter tuple when active.
        mert_layers: MERT transformer layer tuple.
        mert_cache_suffix: Default SSL cache suffix.
        grid_tracker: BeatGrid tracker identifier (distinguishes oracle sidecars).
        use_mert_cache: Whether SSL/sidecar caches are enabled.

    Returns:
        32-character hexadecimal SHA-256 key.
    """
    bt_bytes = np.ascontiguousarray(adj_beat_times_with_end, dtype=np.float64).tobytes()
    bpm_bytes = np.ascontiguousarray(per_beat_bpm, dtype=np.float32).tobytes()
    payload = {
        "v": CACHE_FORMAT_VERSION,
        "ckpt": _file_fingerprint(checkpoint_path),
        "audio": _audio_source_fingerprint(audio_path),
        "bt": hashlib.sha256(bt_bytes).hexdigest()[:24],
        "bpm": hashlib.sha256(bpm_bytes).hexdigest()[:24],
        "orig_n_beats": int(orig_n_beats),
        "n_beats": int(n_beats),
        "presets": [[int(meter), int(steps)] for meter, steps in preset_sig],
        "max_beats": int(max_beats),
        "amp_dtype": str(amp_dtype),
        "shift_tta": bool(s1_shift_tta),
        "bar_phase_tta": bool(s1_bar_phase_tta),
        "blend_w": f"{float(eff_blend_w):.8g}",
        "hmm_alpha": f"{float(eff_hmm_alpha):.8g}",
        "card_w": f"{float(eff_card_w):.8g}",
        "hmm_digest": _hash_hmm_params(eff_hmm_params)
        if float(eff_hmm_alpha) > 0.0
        else "",
        "mert_layers": [int(layer) for layer in mert_layers],
        "mert_cache_suffix": str(mert_cache_suffix),
        "grid_tracker": str(grid_tracker).strip().lower(),
        "use_mert_cache": bool(use_mert_cache),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:32]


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


@dataclasses.dataclass(frozen=True)
class MemberCacheQuery:
    """Cache lookup requirements for one active Stage-1 member.

    Attributes:
        member_idx: Zero-based index of the member inside the model/ensemble.
        member: Loaded Stage-1 member model instance.
        want_hold: Whether hold-start/hold-end outputs are required.
        want_subslot: Whether sub-slot offsets are required.
        want_card: Whether beat cardinality logits are required.
        want_trans: Whether beat transition probabilities are required.
        want_jump: Whether jump probabilities are required.
        run_member_hmm: Whether HMM decoding runs inside this member.
        run_member_vocab_blend: Whether beat-vocab blending runs inside this member.
        need_audio_nz: Whether ``audio_nz`` is required from this member's cache entry.
    """

    member_idx: int
    member: Any
    want_hold: bool
    want_subslot: bool
    want_card: bool
    want_trans: bool
    want_jump: bool
    run_member_hmm: bool
    run_member_vocab_blend: bool
    need_audio_nz: bool = False


@dataclasses.dataclass(frozen=True)
class MemberCacheProbe:
    """Result of probing per-member Stage-1 disk cache across active members.

    Attributes:
        keys: Mapping ``member_idx -> cache_key`` for cache-eligible members.
        hits: Mapping ``member_idx -> CachedMemberPack`` for satisfying cache hits.
        partial: Mapping ``member_idx -> CachedMemberPack`` for partial hits to merge.
        missed_indices: Ordered active member indices requiring live inference.
    """

    keys: dict[int, str]
    hits: dict[int, CachedMemberPack]
    partial: dict[int, CachedMemberPack]
    missed_indices: list[int]


def probe_member_cache(
    cache_dir: pathlib.Path,
    *,
    itgpt_model: Any,
    queries: collections.abc.Sequence[MemberCacheQuery],
    audio_path: str,
    adj_beat_times_with_end: np.ndarray,
    per_beat_bpm: np.ndarray,
    orig_n_beats: int,
    n_beats: int,
    preset_sig: collections.abc.Sequence[tuple[int, int]],
    max_beats: int | None,
    amp_dtype: torch.dtype | None,
    s1_shift_tta: bool,
    s1_bar_phase_tta: bool,
    blend_w: float,
    hmm_alpha: float,
    card_w: float,
    resolved_hmm_params: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    mert_layers: tuple[int, ...],
    mert_cache_suffix: str,
    grid_tracker: str,
    use_mert_cache: bool,
) -> MemberCacheProbe:
    """Probe ``cache_dir`` for all active members and partition hits vs misses.

    Args:
        cache_dir: Per-member Stage-1 cache directory.
        itgpt_model: Single Stage-1 model or :class:`loaders.OnsetEnsembleModelWrapper`.
        queries: Per-member cache requirement descriptors.
        audio_path: Source audio file path.
        adj_beat_times_with_end: Downbeat-adjusted beat timestamps with end time.
        per_beat_bpm: Per-beat BPM array sliced to ``n_beats``.
        orig_n_beats: Original beat count prior to downbeat trim/pad.
        n_beats: Adjusted beat count passed into the Stage-1 model.
        preset_sig: Sequence of ``(meter, target_n_steps)`` pairs per pack preset.
        max_beats: Optional explicit beat chunk override.
        amp_dtype: Effective autocast dtype (or ``None`` on CPU).
        s1_shift_tta: Whether intra-beat shift TTA is enabled.
        s1_bar_phase_tta: Whether 4-phase bar TTA is enabled.
        blend_w: Requested beat-vocab blend weight.
        hmm_alpha: Requested beat-HMM alpha.
        card_w: Requested beat cardinality emission weight.
        resolved_hmm_params: Explicit or ensemble-resolved HMM parameter tuple.
        mert_layers: MERT transformer layer tuple.
        mert_cache_suffix: Default SSL cache suffix.
        grid_tracker: BeatGrid tracker identifier.
        use_mert_cache: Whether SSL/sidecar caches are enabled.

    Returns:
        :class:`MemberCacheProbe` partitioning cache hits, partial hits, and misses.
    """
    keys: dict[int, str] = {}
    hits: dict[int, CachedMemberPack] = {}
    partial: dict[int, CachedMemberPack] = {}
    missed_indices: list[int] = []
    n_presets = len(preset_sig)
    for query in queries:
        ckpt_path = resolve_member_checkpoint_path(
            itgpt_model, query.member, query.member_idx
        )
        if ckpt_path is None:
            missed_indices.append(query.member_idx)
            continue
        eff_max_beats, eff_blend_w, eff_hmm_alpha, eff_card_w, eff_hmm_params = (
            resolve_member_effective_decode_params(
                query.member,
                max_beats=max_beats,
                blend_w=blend_w,
                run_member_vocab_blend=query.run_member_vocab_blend,
                hmm_alpha=hmm_alpha,
                card_w=card_w,
                run_member_hmm=query.run_member_hmm,
                resolved_hmm_params=resolved_hmm_params,
            )
        )
        key = build_member_pack_cache_key(
            checkpoint_path=ckpt_path,
            audio_path=audio_path,
            adj_beat_times_with_end=adj_beat_times_with_end,
            per_beat_bpm=per_beat_bpm,
            orig_n_beats=orig_n_beats,
            n_beats=n_beats,
            preset_sig=preset_sig,
            max_beats=eff_max_beats,
            amp_dtype=amp_dtype,
            s1_shift_tta=s1_shift_tta,
            s1_bar_phase_tta=s1_bar_phase_tta,
            eff_blend_w=eff_blend_w,
            eff_hmm_alpha=eff_hmm_alpha,
            eff_card_w=eff_card_w,
            eff_hmm_params=eff_hmm_params,
            mert_layers=mert_layers,
            mert_cache_suffix=mert_cache_suffix,
            grid_tracker=grid_tracker,
            use_mert_cache=use_mert_cache,
        )
        keys[query.member_idx] = key
        loaded = load_member_pack_cache(cache_dir, key, n_presets=n_presets)
        if loaded is not None and loaded.satisfies(
            want_hold=query.want_hold,
            want_subslot=query.want_subslot,
            want_card=query.want_card,
            want_trans=query.want_trans,
            want_jump=query.want_jump,
            need_audio_nz=query.need_audio_nz,
        ):
            hits[query.member_idx] = loaded
        else:
            if loaded is not None:
                partial[query.member_idx] = loaded
            missed_indices.append(query.member_idx)
    return MemberCacheProbe(
        keys=keys,
        hits=hits,
        partial=partial,
        missed_indices=missed_indices,
    )
