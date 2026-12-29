"""Disk cache for expensive beat grids and Stage-1 onset predictions."""

from __future__ import annotations

import collections.abc
import hashlib
import json
import pathlib
import tempfile

import numpy as np

from stepcovnet import beat_tracking
from stepcovnet.e2e_eval import types
from stepcovnet.stage1.inference import phrase_consistency

_DEFAULT_BEAT_TRACKING_FP: str | None = None


def beat_tracking_code_fingerprint(root: pathlib.Path | None = None) -> str:
    """Return a deterministic SHA-256 prefix over ``beat_tracking/**/*.py`` sources.

    Caches the default package digest once per process so E2E beat-grid caches
    auto-invalidate whenever any ``beat_tracking/`` module (including
    ``regularize/`` and ``beat_this/``) changes, while keeping zero-cost hits
    when code is unchanged.
    """
    global _DEFAULT_BEAT_TRACKING_FP
    if root is None and _DEFAULT_BEAT_TRACKING_FP is not None:
        return _DEFAULT_BEAT_TRACKING_FP
    bt_root = (
        pathlib.Path(root)
        if root is not None
        else pathlib.Path(beat_tracking.__file__).resolve().parent
    )
    hasher = hashlib.sha256()
    for path in sorted(bt_root.rglob("*.py")):
        rel = path.relative_to(bt_root).as_posix()
        hasher.update(rel.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(path.read_bytes())
        hasher.update(b"\0")
    digest = hasher.hexdigest()[:16]
    if root is None:
        _DEFAULT_BEAT_TRACKING_FP = digest
    return digest


def _normalize_phrase_lags(
    s1_phrase_consistency_lags: collections.abc.Sequence[int] | None,
) -> tuple[int, ...]:
    """Return integer phrase lags defaulting to ``phrase_consistency.DEFAULT_PHRASE_LAGS``."""
    raw = (
        phrase_consistency.DEFAULT_PHRASE_LAGS
        if s1_phrase_consistency_lags is None
        else s1_phrase_consistency_lags
    )
    return tuple(int(lag) for lag in raw)


def _atomic_save_npy(path: pathlib.Path, arr: np.ndarray) -> None:
    """Atomically write ``arr`` to ``path`` via a sibling temp file and ``replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: pathlib.Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.stem}.",
            suffix=".tmp.npy",
            delete=False,
        ) as tmp_file:
            tmp_path = pathlib.Path(tmp_file.name)
            np.save(tmp_file, arr)
            tmp_file.flush()
        tmp_path.replace(path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def extend_onset_fingerprint(
    base_fingerprint: str,
    *,
    s1_bar_phase_tta: bool = False,
    s1_intro_preroll_beats: int = 0,
    s1_intro_threshold: float | None = None,
    s1_beat_vocab_blend_weight: float = 0.0,
    s1_beat_hmm_alpha: float = 0.0,
    s1_beat_card_weight: float = 0.0,
    s1_density_clamp_band: float = 0.0,
    s1_density_clamp_max_shift: float = 0.8,
    s1_gap4_nms_prob_cap: float = 0.0,
    s1_phrase_consistency_alpha: float = 0.0,
    s1_phrase_consistency_sim_threshold: float = 0.85,
    s1_phrase_consistency_lags: collections.abc.Sequence[int] | None = None,
    s1_quiet_rel_db: float | None = None,
    s1_quiet_window_sec: float = 0.25,
    threshold: float = 0.5,
    subslot_offset_scale: float = 0.0,
    use_struct_bar: bool = False,
) -> str:
    """Return ``base_fingerprint`` isolated for non-default Stage-1 decoding options."""
    bar_phase = bool(s1_bar_phase_tta)
    intro_preroll = int(s1_intro_preroll_beats)
    intro_thr = None if s1_intro_threshold is None else float(s1_intro_threshold)
    blend_w = float(s1_beat_vocab_blend_weight)
    hmm_alpha = float(s1_beat_hmm_alpha)
    card_w = float(s1_beat_card_weight)
    clamp_band = float(s1_density_clamp_band)
    clamp_max_shift = float(s1_density_clamp_max_shift)
    gap4_cap = float(s1_gap4_nms_prob_cap)
    phrase_alpha = float(s1_phrase_consistency_alpha)
    phrase_sim_thr = float(s1_phrase_consistency_sim_threshold)
    quiet_rel_db = None if s1_quiet_rel_db is None else float(s1_quiet_rel_db)
    quiet_win = float(s1_quiet_window_sec)
    thr = float(threshold)
    subslot_scale = float(subslot_offset_scale)
    struct_bar_flag = bool(use_struct_bar)
    if (
        not bar_phase
        and intro_preroll == 0
        and intro_thr is None
        and blend_w == 0.0
        and hmm_alpha == 0.0
        and card_w == 0.0
        and clamp_band == 0.0
        and gap4_cap == 0.0
        and phrase_alpha == 0.0
        and quiet_rel_db is None
        and thr == 0.5
        and subslot_scale == 0.0
        and not struct_bar_flag
    ):
        return str(base_fingerprint)
    parts = [
        str(base_fingerprint),
        str(bar_phase),
        f"{blend_w:.8g}",
        f"{hmm_alpha:.8g}",
    ]
    if card_w != 0.0:
        parts.append(f"card_w={card_w:.8g}")
    if intro_preroll != 0:
        parts.append(f"intro_preroll={intro_preroll}")
        parts.append("intro_splice_v=3")
    if intro_thr is not None:
        parts.append(f"intro_thr={intro_thr:.8g}")
        parts.append("intro_thr_v=6")
    if clamp_band != 0.0:
        parts.append(f"clamp_band={clamp_band:.8g}")
        parts.append(f"clamp_max={clamp_max_shift:.8g}")
    if gap4_cap != 0.0:
        parts.append(f"gap4_cap={gap4_cap:.8g}")
        parts.append("gap4_v=2")
    if phrase_alpha != 0.0:
        phrase_lags = _normalize_phrase_lags(s1_phrase_consistency_lags)
        parts.append(f"phrase_alpha={phrase_alpha:.8g}")
        parts.append(f"phrase_sim={phrase_sim_thr:.8g}")
        parts.append(f"phrase_lags={','.join(str(lag) for lag in phrase_lags)}")
    if quiet_rel_db is not None:
        parts.append(f"quiet_rel_db={quiet_rel_db:.8g}")
        parts.append(f"quiet_win={quiet_win:.8g}")
    if thr != 0.5:
        parts.append(f"thr={thr:.8g}")
    if subslot_scale != 0.0:
        parts.append(f"subslot={subslot_scale:.8g}")
    if struct_bar_flag:
        parts.append("struct_bar=1")
    return types.hash_cache_key(parts)


def _resolve_beat_grid_digest(
    *,
    beat_grid_digest: str = "",
    beat_times: np.ndarray | collections.abc.Sequence[float] | None = None,
) -> str:
    """Return a short deterministic digest for ``beat_times`` (or pass-through digest)."""
    if beat_grid_digest:
        return str(beat_grid_digest)
    if beat_times is None:
        return ""
    arr = np.ascontiguousarray(
        np.asarray(beat_times, dtype=np.float64).reshape(-1), dtype=np.float64
    )
    return hashlib.sha256(arr.tobytes()).hexdigest()[:24]


class E2eStage1Cache:
    """Disk cache for expensive beat grids and Stage-1 onset predictions.

    Attributes:
        cache_dir: Optional root directory for cached files (disabled when ``None``).
        onset_fingerprint: Fingerprint identifying onset checkpoints and parameters.
        cache_hits: Count of cache hits recorded by this instance.
        cache_misses: Count of cache misses recorded by this instance.
    """

    def __init__(
        self,
        cache_dir: str | pathlib.Path | None,
        *,
        onset_fingerprint: str = "",
        s1_bar_phase_tta: bool = False,
        s1_intro_preroll_beats: int = 0,
        s1_intro_threshold: float | None = None,
        s1_beat_vocab_blend_weight: float = 0.0,
        s1_beat_hmm_alpha: float = 0.0,
        s1_beat_card_weight: float = 0.0,
        s1_density_clamp_band: float = 0.0,
        s1_density_clamp_max_shift: float = 0.8,
        s1_gap4_nms_prob_cap: float = 0.0,
        s1_phrase_consistency_alpha: float = 0.0,
        s1_phrase_consistency_sim_threshold: float = 0.85,
        s1_phrase_consistency_lags: collections.abc.Sequence[int] | None = None,
        s1_quiet_rel_db: float | None = None,
        s1_quiet_window_sec: float = 0.25,
        threshold: float = 0.5,
        subslot_offset_scale: float = 0.0,
        use_struct_bar: bool = False,
        beat_tracking_fingerprint: str | None = None,
    ) -> None:
        self.cache_dir = pathlib.Path(cache_dir) if cache_dir is not None else None
        self.beat_tracking_fingerprint = (
            beat_tracking_code_fingerprint()
            if beat_tracking_fingerprint is None
            else str(beat_tracking_fingerprint)
        )
        self.onset_fingerprint = extend_onset_fingerprint(
            onset_fingerprint,
            s1_bar_phase_tta=s1_bar_phase_tta,
            s1_intro_preroll_beats=s1_intro_preroll_beats,
            s1_intro_threshold=s1_intro_threshold,
            s1_beat_vocab_blend_weight=s1_beat_vocab_blend_weight,
            s1_beat_hmm_alpha=s1_beat_hmm_alpha,
            s1_beat_card_weight=s1_beat_card_weight,
            s1_density_clamp_band=s1_density_clamp_band,
            s1_density_clamp_max_shift=s1_density_clamp_max_shift,
            s1_gap4_nms_prob_cap=s1_gap4_nms_prob_cap,
            s1_phrase_consistency_alpha=s1_phrase_consistency_alpha,
            s1_phrase_consistency_sim_threshold=s1_phrase_consistency_sim_threshold,
            s1_phrase_consistency_lags=s1_phrase_consistency_lags,
            s1_quiet_rel_db=s1_quiet_rel_db,
            s1_quiet_window_sec=s1_quiet_window_sec,
            threshold=threshold,
            subslot_offset_scale=subslot_offset_scale,
            use_struct_bar=use_struct_bar,
        )
        self.cache_hits = 0
        self.cache_misses = 0

    def _grid_path(
        self,
        *,
        song_key: str,
        beat_mode: str,
        beat_tracker: str,
        snap_beats: bool,
    ) -> pathlib.Path | None:
        if self.cache_dir is None:
            return None
        digest = types.hash_cache_key(
            [
                song_key,
                beat_mode,
                beat_tracker,
                str(bool(snap_beats)),
                self.beat_tracking_fingerprint,
            ]
        )
        return self.cache_dir / "grids" / f"{digest}.json"

    def _chart_cache_path(
        self,
        subdir: str,
        *,
        song_key: str,
        difficulty: str,
        meter: int,
        target_density: float,
        beat_mode: str,
        beat_grid_digest: str = "",
        beat_times: np.ndarray | collections.abc.Sequence[float] | None = None,
    ) -> pathlib.Path | None:
        if self.cache_dir is None:
            return None
        parts = [
            song_key,
            difficulty,
            str(int(meter)),
            f"{float(target_density):.6f}",
            beat_mode,
            self.onset_fingerprint,
        ]
        resolved_grid_digest = _resolve_beat_grid_digest(
            beat_grid_digest=beat_grid_digest,
            beat_times=beat_times,
        )
        if resolved_grid_digest:
            parts.append(resolved_grid_digest)
        digest = types.hash_cache_key(parts)
        return self.cache_dir / subdir / f"{digest}.npy"

    def _onsets_path(
        self,
        *,
        song_key: str,
        difficulty: str,
        meter: int,
        target_density: float,
        beat_mode: str,
        beat_grid_digest: str = "",
        beat_times: np.ndarray | collections.abc.Sequence[float] | None = None,
    ) -> pathlib.Path | None:
        return self._chart_cache_path(
            "onsets",
            song_key=song_key,
            difficulty=difficulty,
            meter=meter,
            target_density=target_density,
            beat_mode=beat_mode,
            beat_grid_digest=beat_grid_digest,
            beat_times=beat_times,
        )

    def _hold_probs_path(
        self,
        *,
        song_key: str,
        difficulty: str,
        meter: int,
        target_density: float,
        beat_mode: str,
        beat_grid_digest: str = "",
        beat_times: np.ndarray | collections.abc.Sequence[float] | None = None,
    ) -> pathlib.Path | None:
        return self._chart_cache_path(
            "hold_probs",
            song_key=song_key,
            difficulty=difficulty,
            meter=meter,
            target_density=target_density,
            beat_mode=beat_mode,
            beat_grid_digest=beat_grid_digest,
            beat_times=beat_times,
        )

    def load_grid(
        self,
        *,
        song_key: str,
        beat_mode: str,
        beat_tracker: str,
        snap_beats: bool,
    ) -> beat_tracking.BeatGrid | None:
        """Load a cached :class:`beat_tracking.BeatGrid` if present on disk.

        Args:
            song_key: Unique song identifier.
            beat_mode: Evaluation mode name.
            beat_tracker: Beat tracker backend identifier.
            snap_beats: Whether onset snapping was enabled.

        Returns:
            Cached :class:`beat_tracking.BeatGrid`, or ``None`` on cache miss.
        """
        path = self._grid_path(
            song_key=song_key,
            beat_mode=beat_mode,
            beat_tracker=beat_tracker,
            snap_beats=snap_beats,
        )
        if path is None or not path.is_file():
            self.cache_misses += 1
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            grid = beat_tracking.BeatGrid(
                beat_times=np.asarray(payload["beat_times"], dtype=np.float64),
                downbeat_times=np.asarray(payload["downbeat_times"], dtype=np.float64),
                bpm=float(payload["bpm"]),
                tracker=str(payload["tracker"]),
            )
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            self.cache_misses += 1
            return None
        self.cache_hits += 1
        return grid

    def save_grid(
        self,
        grid: beat_tracking.BeatGrid,
        *,
        song_key: str,
        beat_mode: str,
        beat_tracker: str,
        snap_beats: bool,
    ) -> None:
        """Persist a computed :class:`beat_tracking.BeatGrid` to the cache.

        Args:
            grid: Beat grid to save.
            song_key: Unique song identifier.
            beat_mode: Evaluation mode name.
            beat_tracker: Beat tracker backend identifier.
            snap_beats: Whether onset snapping was enabled.
        """
        path = self._grid_path(
            song_key=song_key,
            beat_mode=beat_mode,
            beat_tracker=beat_tracker,
            snap_beats=snap_beats,
        )
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "beat_times": np.asarray(grid.beat_times, dtype=np.float64).tolist(),
            "downbeat_times": np.asarray(
                grid.downbeat_times, dtype=np.float64
            ).tolist(),
            "bpm": float(grid.bpm),
            "tracker": str(grid.tracker),
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    def load_onsets(
        self,
        *,
        song_key: str,
        difficulty: str,
        meter: int,
        target_density: float,
        beat_mode: str,
        beat_grid_digest: str = "",
        beat_times: np.ndarray | collections.abc.Sequence[float] | None = None,
    ) -> np.ndarray | None:
        """Load cached Stage-1 onset timestamps if present on disk.

        Args:
            song_key: Unique song identifier.
            difficulty: Chart difficulty label.
            meter: Chart numeric meter.
            target_density: Target steps per beat.
            beat_mode: Evaluation mode name.
            beat_grid_digest: Optional precomputed beat-grid digest.
            beat_times: Optional beat timestamps hashed when ``beat_grid_digest`` is empty.

        Returns:
            1D float64 onset array, or ``None`` on cache miss.
        """
        path = self._onsets_path(
            song_key=song_key,
            difficulty=difficulty,
            meter=meter,
            target_density=target_density,
            beat_mode=beat_mode,
            beat_grid_digest=beat_grid_digest,
            beat_times=beat_times,
        )
        if path is None or not path.is_file():
            self.cache_misses += 1
            return None
        try:
            arr = np.asarray(np.load(path), dtype=np.float64).reshape(-1)
        except (OSError, ValueError):
            self.cache_misses += 1
            return None
        self.cache_hits += 1
        return arr

    def save_onsets(
        self,
        onsets: np.ndarray,
        *,
        song_key: str,
        difficulty: str,
        meter: int,
        target_density: float,
        beat_mode: str,
        beat_grid_digest: str = "",
        beat_times: np.ndarray | collections.abc.Sequence[float] | None = None,
    ) -> None:
        """Persist Stage-1 onset timestamps to the disk cache.

        Args:
            onsets: 1D array of onset timestamps in seconds.
            song_key: Unique song identifier.
            difficulty: Chart difficulty label.
            meter: Chart numeric meter.
            target_density: Target steps per beat.
            beat_mode: Evaluation mode name.
            beat_grid_digest: Optional precomputed beat-grid digest.
            beat_times: Optional beat timestamps hashed when ``beat_grid_digest`` is empty.
        """
        path = self._onsets_path(
            song_key=song_key,
            difficulty=difficulty,
            meter=meter,
            target_density=target_density,
            beat_mode=beat_mode,
            beat_grid_digest=beat_grid_digest,
            beat_times=beat_times,
        )
        if path is None:
            return
        _atomic_save_npy(path, np.asarray(onsets, dtype=np.float64).reshape(-1))

    def _load_chart_float32(
        self,
        subdir: str,
        *,
        song_key: str,
        difficulty: str,
        meter: int,
        target_density: float,
        beat_mode: str,
        beat_grid_digest: str = "",
        beat_times: np.ndarray | collections.abc.Sequence[float] | None = None,
    ) -> np.ndarray | None:
        path = self._chart_cache_path(
            subdir,
            song_key=song_key,
            difficulty=difficulty,
            meter=meter,
            target_density=target_density,
            beat_mode=beat_mode,
            beat_grid_digest=beat_grid_digest,
            beat_times=beat_times,
        )
        if path is None or not path.is_file():
            self.cache_misses += 1
            return None
        try:
            arr = np.asarray(np.load(path), dtype=np.float32).reshape(-1)
        except (OSError, ValueError):
            self.cache_misses += 1
            return None
        self.cache_hits += 1
        return arr

    def _save_chart_float32(
        self,
        subdir: str,
        values: np.ndarray,
        *,
        song_key: str,
        difficulty: str,
        meter: int,
        target_density: float,
        beat_mode: str,
        beat_grid_digest: str = "",
        beat_times: np.ndarray | collections.abc.Sequence[float] | None = None,
    ) -> None:
        path = self._chart_cache_path(
            subdir,
            song_key=song_key,
            difficulty=difficulty,
            meter=meter,
            target_density=target_density,
            beat_mode=beat_mode,
            beat_grid_digest=beat_grid_digest,
            beat_times=beat_times,
        )
        if path is None:
            return
        _atomic_save_npy(path, np.asarray(values, dtype=np.float32).reshape(-1))

    def load_hold_probs(
        self,
        *,
        song_key: str,
        difficulty: str,
        meter: int,
        target_density: float,
        beat_mode: str,
        beat_grid_digest: str = "",
        beat_times: np.ndarray | collections.abc.Sequence[float] | None = None,
    ) -> np.ndarray | None:
        """Load cached Stage-1 ``hold_start`` probabilities if present on disk."""
        return self._load_chart_float32(
            "hold_probs",
            song_key=song_key,
            difficulty=difficulty,
            meter=meter,
            target_density=target_density,
            beat_mode=beat_mode,
            beat_grid_digest=beat_grid_digest,
            beat_times=beat_times,
        )

    def save_hold_probs(
        self,
        hold_probs: np.ndarray,
        *,
        song_key: str,
        difficulty: str,
        meter: int,
        target_density: float,
        beat_mode: str,
        beat_grid_digest: str = "",
        beat_times: np.ndarray | collections.abc.Sequence[float] | None = None,
    ) -> None:
        """Persist Stage-1 ``hold_start`` probabilities to the disk cache."""
        self._save_chart_float32(
            "hold_probs",
            hold_probs,
            song_key=song_key,
            difficulty=difficulty,
            meter=meter,
            target_density=target_density,
            beat_mode=beat_mode,
            beat_grid_digest=beat_grid_digest,
            beat_times=beat_times,
        )

    def load_hold_end_probs(
        self,
        *,
        song_key: str,
        difficulty: str,
        meter: int,
        target_density: float,
        beat_mode: str,
        beat_grid_digest: str = "",
        beat_times: np.ndarray | collections.abc.Sequence[float] | None = None,
    ) -> np.ndarray | None:
        """Load cached Stage-1 ``hold_end`` probabilities if present on disk."""
        return self._load_chart_float32(
            "hold_end_probs",
            song_key=song_key,
            difficulty=difficulty,
            meter=meter,
            target_density=target_density,
            beat_mode=beat_mode,
            beat_grid_digest=beat_grid_digest,
            beat_times=beat_times,
        )

    def save_hold_end_probs(
        self,
        hold_end_probs: np.ndarray,
        *,
        song_key: str,
        difficulty: str,
        meter: int,
        target_density: float,
        beat_mode: str,
        beat_grid_digest: str = "",
        beat_times: np.ndarray | collections.abc.Sequence[float] | None = None,
    ) -> None:
        """Persist Stage-1 ``hold_end`` probabilities to the disk cache."""
        self._save_chart_float32(
            "hold_end_probs",
            hold_end_probs,
            song_key=song_key,
            difficulty=difficulty,
            meter=meter,
            target_density=target_density,
            beat_mode=beat_mode,
            beat_grid_digest=beat_grid_digest,
            beat_times=beat_times,
        )

    def load_jump_probs(
        self,
        *,
        song_key: str,
        difficulty: str,
        meter: int,
        target_density: float,
        beat_mode: str,
        beat_grid_digest: str = "",
        beat_times: np.ndarray | collections.abc.Sequence[float] | None = None,
    ) -> np.ndarray | None:
        """Load cached Stage-1 ``jump_event_head`` probabilities if present on disk."""
        return self._load_chart_float32(
            "jump_probs",
            song_key=song_key,
            difficulty=difficulty,
            meter=meter,
            target_density=target_density,
            beat_mode=beat_mode,
            beat_grid_digest=beat_grid_digest,
            beat_times=beat_times,
        )

    def save_jump_probs(
        self,
        jump_probs: np.ndarray,
        *,
        song_key: str,
        difficulty: str,
        meter: int,
        target_density: float,
        beat_mode: str,
        beat_grid_digest: str = "",
        beat_times: np.ndarray | collections.abc.Sequence[float] | None = None,
    ) -> None:
        """Persist Stage-1 ``jump_event_head`` probabilities to the disk cache."""
        self._save_chart_float32(
            "jump_probs",
            jump_probs,
            song_key=song_key,
            difficulty=difficulty,
            meter=meter,
            target_density=target_density,
            beat_mode=beat_mode,
            beat_grid_digest=beat_grid_digest,
            beat_times=beat_times,
        )

    def load_slot_probs(
        self,
        *,
        song_key: str,
        difficulty: str,
        meter: int,
        target_density: float,
        beat_mode: str,
        beat_grid_digest: str = "",
        beat_times: np.ndarray | collections.abc.Sequence[float] | None = None,
    ) -> np.ndarray | None:
        """Load cached Stage-1 ``slot_prob`` probabilities if present on disk."""
        return self._load_chart_float32(
            "slot_probs",
            song_key=song_key,
            difficulty=difficulty,
            meter=meter,
            target_density=target_density,
            beat_mode=beat_mode,
            beat_grid_digest=beat_grid_digest,
            beat_times=beat_times,
        )

    def save_slot_probs(
        self,
        slot_probs: np.ndarray,
        *,
        song_key: str,
        difficulty: str,
        meter: int,
        target_density: float,
        beat_mode: str,
        beat_grid_digest: str = "",
        beat_times: np.ndarray | collections.abc.Sequence[float] | None = None,
    ) -> None:
        """Persist Stage-1 ``slot_prob`` probabilities to the disk cache."""
        self._save_chart_float32(
            "slot_probs",
            slot_probs,
            song_key=song_key,
            difficulty=difficulty,
            meter=meter,
            target_density=target_density,
            beat_mode=beat_mode,
            beat_grid_digest=beat_grid_digest,
            beat_times=beat_times,
        )

    def load_slot_prob_grid(
        self,
        *,
        song_key: str,
        difficulty: str,
        meter: int,
        target_density: float,
        beat_mode: str,
        beat_grid_digest: str = "",
        beat_times: np.ndarray | collections.abc.Sequence[float] | None = None,
    ) -> np.ndarray | None:
        """Load cached 2D Stage-1 ``(B, 48)`` slot probability grid if present."""
        path = self._chart_cache_path(
            "slot_prob_grids",
            song_key=song_key,
            difficulty=difficulty,
            meter=meter,
            target_density=target_density,
            beat_mode=beat_mode,
            beat_grid_digest=beat_grid_digest,
            beat_times=beat_times,
        )
        if path is None or not path.is_file():
            self.cache_misses += 1
            return None
        try:
            arr = np.asarray(np.load(path), dtype=np.float32)
        except (OSError, ValueError):
            self.cache_misses += 1
            return None
        if arr.ndim != 2:
            self.cache_misses += 1
            return None
        self.cache_hits += 1
        return arr

    def save_slot_prob_grid(
        self,
        slot_prob_grid: np.ndarray,
        *,
        song_key: str,
        difficulty: str,
        meter: int,
        target_density: float,
        beat_mode: str,
        beat_grid_digest: str = "",
        beat_times: np.ndarray | collections.abc.Sequence[float] | None = None,
    ) -> None:
        """Persist a 2D Stage-1 ``(B, 48)`` slot probability grid to the disk cache."""
        arr = np.asarray(slot_prob_grid, dtype=np.float32)
        if arr.ndim != 2:
            return
        path = self._chart_cache_path(
            "slot_prob_grids",
            song_key=song_key,
            difficulty=difficulty,
            meter=meter,
            target_density=target_density,
            beat_mode=beat_mode,
            beat_grid_digest=beat_grid_digest,
            beat_times=beat_times,
        )
        if path is None:
            return
        _atomic_save_npy(path, arr)

    def _stems48_44k_path(
        self,
        *,
        song_key: str,
        beat_mode: str,
        beat_grid_digest: str = "",
        beat_times: np.ndarray | collections.abc.Sequence[float] | None = None,
    ) -> pathlib.Path | None:
        if self.cache_dir is None:
            return None
        resolved_grid_digest = _resolve_beat_grid_digest(
            beat_grid_digest=beat_grid_digest,
            beat_times=beat_times,
        )
        parts = [song_key, beat_mode, "stems48_44k_v1"]
        if resolved_grid_digest:
            parts.append(resolved_grid_digest)
        digest = types.hash_cache_key(parts)
        return self.cache_dir / "stems48_44k" / f"{digest}.npy"

    def load_stems48_44k(
        self,
        *,
        song_key: str,
        beat_mode: str,
        beat_grid_digest: str = "",
        beat_times: np.ndarray | collections.abc.Sequence[float] | None = None,
    ) -> np.ndarray | None:
        """Load cached ``(n_beats, 48, 36)`` beat-grid-aligned 44.1 kHz stems48.

        Args:
            song_key: Unique song identifier.
            beat_mode: Evaluation mode name.
            beat_grid_digest: Optional precomputed beat-grid digest.
            beat_times: Optional beat timestamps hashed when ``beat_grid_digest`` is empty.

        Returns:
            Float16 array ``(n_beats, 48, 36)``, or ``None`` on cache miss.
        """
        path = self._stems48_44k_path(
            song_key=song_key,
            beat_mode=beat_mode,
            beat_grid_digest=beat_grid_digest,
            beat_times=beat_times,
        )
        if path is None or not path.is_file():
            self.cache_misses += 1
            return None
        try:
            arr = np.asarray(np.load(path, allow_pickle=False), dtype=np.float16)
        except (OSError, ValueError, EOFError):
            self.cache_misses += 1
            return None
        expected_beats = None if beat_times is None else int(len(beat_times))
        if (
            arr.ndim != 3
            or int(arr.shape[1]) != 48
            or int(arr.shape[2]) != 36
            or (expected_beats is not None and int(arr.shape[0]) != expected_beats)
        ):
            self.cache_misses += 1
            return None
        self.cache_hits += 1
        return arr

    def save_stems48_44k(
        self,
        stems48: np.ndarray,
        *,
        song_key: str,
        beat_mode: str,
        beat_grid_digest: str = "",
        beat_times: np.ndarray | collections.abc.Sequence[float] | None = None,
    ) -> None:
        """Persist beat-grid-aligned ``(n_beats, 48, 36)`` 44.1 kHz stems48 to cache.

        Args:
            stems48: Beat-aligned 36-ch 44.1 kHz stems array.
            song_key: Unique song identifier.
            beat_mode: Evaluation mode name.
            beat_grid_digest: Optional precomputed beat-grid digest.
            beat_times: Optional beat timestamps hashed when ``beat_grid_digest`` is empty.
        """
        arr = np.asarray(stems48, dtype=np.float16)
        if arr.ndim != 3 or int(arr.shape[1]) != 48 or int(arr.shape[2]) != 36:
            return
        if beat_times is not None and int(arr.shape[0]) != int(len(beat_times)):
            return
        path = self._stems48_44k_path(
            song_key=song_key,
            beat_mode=beat_mode,
            beat_grid_digest=beat_grid_digest,
            beat_times=beat_times,
        )
        if path is None:
            return
        _atomic_save_npy(path, arr)


__all__ = [
    "E2eStage1Cache",
    "beat_tracking_code_fingerprint",
    "extend_onset_fingerprint",
]
