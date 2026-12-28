"""SelectionChart dataclass and chart sampling weights."""

from __future__ import annotations

import collections
import dataclasses
import functools
import math
import os
import pathlib
import queue
import threading
import weakref
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from stepcovnet.stage2 import config, constants, hold_state, motif
from stepcovnet.stage2.datasets import audio

_MOTIF_V3_MAX_CACHE_BYTES_CEILING = int(2.0 * 1024**3)
_MOTIF_V3_MIN_CACHE_BYTES = int(512 * 1024**2)
LOW_RAM_HOST_THRESHOLD_BYTES = int(18 * 1024**3)
_MOTIF_V3_LOW_RAM_HOST_THRESHOLD = LOW_RAM_HOST_THRESHOLD_BYTES
_MOTIF_V3_RAM_FRACTION = 0.15
_MOTIF_V3_LRU_LOCK = threading.Lock()
_MOTIF_V3_LRU: collections.OrderedDict[
    tuple[int, tuple[Any, ...]], tuple[weakref.ref[SelectionChart], int]
] = collections.OrderedDict()
_MOTIF_V3_LRU_BYTES = 0
_MOTIF_V3_DEAD_QUEUE: queue.SimpleQueue[
    tuple[weakref.ref[SelectionChart], tuple[int, tuple[Any, ...]]]
] = queue.SimpleQueue()


@functools.lru_cache(maxsize=1)
def host_mem_total_bytes() -> int | None:
    """Return total host RAM in bytes from ``/proc/meminfo``, or ``None``."""
    try:
        with pathlib.Path("/proc/meminfo").open(encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
                    break
    except (OSError, ValueError):
        return None
    return None


_host_mem_total_bytes = host_mem_total_bytes


def is_low_ram_host() -> bool:
    """Return True when physical host RAM is known and <= ``LOW_RAM_HOST_THRESHOLD_BYTES``."""
    total_bytes = host_mem_total_bytes()
    return total_bytes is not None and 0 < total_bytes <= LOW_RAM_HOST_THRESHOLD_BYTES


def _motif_v3_cache_budget_bytes() -> int:
    """Return process-wide byte budget for ``SelectionChart._motif_v3_cand_cache``.

    Caps non-reclaimable ``RssAnon`` growth when pre-warming is skipped on
    large multi-genre corpora (~8.75 GiB uncapped), preventing Linux OOM
    ``SIGKILL`` on <=16 GiB WSL hosts while preserving hot-chart cache hits.
    """
    override = os.environ.get("STEPCOVNET_MOTIF_V3_CACHE_MB", "").strip()
    if override:
        try:
            raw_mb = float(override)
            if math.isfinite(raw_mb):
                return max(0, int(raw_mb * 1024 * 1024))
        except ValueError:
            pass
    total_bytes = host_mem_total_bytes()
    if total_bytes is None or total_bytes <= 0:
        return _MOTIF_V3_MAX_CACHE_BYTES_CEILING
    if total_bytes <= LOW_RAM_HOST_THRESHOLD_BYTES:
        return _MOTIF_V3_MIN_CACHE_BYTES
    return min(
        _MOTIF_V3_MAX_CACHE_BYTES_CEILING,
        max(_MOTIF_V3_MIN_CACHE_BYTES, int(total_bytes * _MOTIF_V3_RAM_FRACTION)),
    )


def _motif_v3_entry_nbytes(
    entry: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> int:
    return int(sum(int(arr.nbytes) for arr in entry))


def _evict_dead_motif_v3_ref(
    dead_ref: weakref.ref[SelectionChart],
    lru_key: tuple[int, tuple[Any, ...]],
) -> None:
    _MOTIF_V3_DEAD_QUEUE.put_nowait((dead_ref, lru_key))


def _drain_dead_motif_v3_refs_locked() -> None:
    global _MOTIF_V3_LRU_BYTES
    while True:
        try:
            dead_ref, lru_key = _MOTIF_V3_DEAD_QUEUE.get_nowait()
        except queue.Empty:
            return
        cur = _MOTIF_V3_LRU.get(lru_key)
        if cur is not None and cur[0] is dead_ref:
            _MOTIF_V3_LRU.pop(lru_key, None)
            _MOTIF_V3_LRU_BYTES = max(0, _MOTIF_V3_LRU_BYTES - cur[1])


def _motif_v3_cache_record(
    chart: SelectionChart,
    key: tuple[Any, ...],
    entry: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """Store ``entry`` on ``chart`` under a process-wide LRU byte cap."""
    global _MOTIF_V3_LRU_BYTES
    budget = _motif_v3_cache_budget_bytes()
    nbytes = _motif_v3_entry_nbytes(entry)
    lru_key = (id(chart), key)
    with _MOTIF_V3_LRU_LOCK:
        _drain_dead_motif_v3_refs_locked()
        prev = _MOTIF_V3_LRU.pop(lru_key, None)
        if prev is not None:
            _MOTIF_V3_LRU_BYTES = max(0, _MOTIF_V3_LRU_BYTES - prev[1])
        if budget <= 0 or nbytes > budget:
            chart._motif_v3_cand_cache.pop(key, None)
            return
        while _MOTIF_V3_LRU and (_MOTIF_V3_LRU_BYTES + nbytes) > budget:
            (_, old_key), (old_ref, old_bytes) = _MOTIF_V3_LRU.popitem(last=False)
            _MOTIF_V3_LRU_BYTES = max(0, _MOTIF_V3_LRU_BYTES - old_bytes)
            old_chart = old_ref()
            if old_chart is not None:
                old_chart._motif_v3_cand_cache.pop(old_key, None)
        chart._motif_v3_cand_cache[key] = entry
        ref = weakref.ref(
            chart, lambda dead_ref, k=lru_key: _evict_dead_motif_v3_ref(dead_ref, k)
        )
        _MOTIF_V3_LRU[lru_key] = (ref, nbytes)
        _MOTIF_V3_LRU_BYTES += nbytes


def _motif_v3_cache_touch(chart: SelectionChart, key: tuple[Any, ...]) -> None:
    lru_key = (id(chart), key)
    with _MOTIF_V3_LRU_LOCK:
        _drain_dead_motif_v3_refs_locked()
        entry = _MOTIF_V3_LRU.get(lru_key)
        if entry is not None and entry[0]() is chart:
            _MOTIF_V3_LRU.move_to_end(lru_key)


def clear_motif_v3_cache(chart: SelectionChart) -> None:
    """Clear ``chart._motif_v3_cand_cache`` and update process-wide LRU accounting."""
    global _MOTIF_V3_LRU_BYTES
    cid = id(chart)
    with _MOTIF_V3_LRU_LOCK:
        _drain_dead_motif_v3_refs_locked()
        keys = list(chart._motif_v3_cand_cache.keys())
        chart._motif_v3_cand_cache.clear()
        for key in keys:
            entry = _MOTIF_V3_LRU.pop((cid, key), None)
            if entry is not None:
                _MOTIF_V3_LRU_BYTES = max(0, _MOTIF_V3_LRU_BYTES - entry[1])


@dataclasses.dataclass
class SelectionChart:
    """One dance-single chart represented as a sequence of placed steps.

    Attributes:
        song_key: ``bundle/id`` identifier.
        difficulty: Lowercase DDR difficulty label.
        meter: Chart ``#METER``.
        bpm: Initial chart BPM.
        density: Average steps per beat across the chart.
        times_sec: Step timestamps in seconds, shape ``(N,)``.
        beats: Step beat positions via ``#OFFSET``/``#BPMS``, shape ``(N,)``.
        arrow_codes: Target arrow classes in ``0..255``, shape ``(N,)``.
        delta_beat_prev: Beat gap since previous step, clipped, shape ``(N,)``.
        delta_beat_next: Beat gap until next step, clipped, shape ``(N,)``.
        beat_phase: Fractional beat position ``beats % 1.0``, shape ``(N,)``.
        hold_states: Causal 4-panel hold state prior to each step ``(N, 4)``.
        audio_path: Resolved path to song audio file.
        panel_recency: Optional causal 4-panel recency prior to each step ``(N, 4)``.
        foot_stance: Optional causal 2-foot stance prior to each step ``(N, 15)``.
        s1_hold_start_probs: Optional per-step Stage-1 hold-start probabilities
            in ``[0, 1]`` aligned with ``times_sec``, shape ``(N,)``.
        s1_hold_end_probs: Optional per-step Stage-1 hold-end probabilities
            in ``[0, 1]`` aligned with ``times_sec``, shape ``(N,)``.
        s1_slot_probs: Optional per-step Stage-1 onset slot probabilities
            in ``[0, 1]`` aligned with ``times_sec``, shape ``(N,)``.
    """

    song_key: str
    difficulty: str
    meter: int
    bpm: float
    density: float
    times_sec: np.ndarray
    beats: np.ndarray
    arrow_codes: np.ndarray
    delta_beat_prev: np.ndarray
    delta_beat_next: np.ndarray
    beat_phase: np.ndarray
    hold_states: np.ndarray
    audio_path: str
    panel_recency: np.ndarray | None = None
    foot_stance: np.ndarray | None = None
    s1_hold_start_probs: np.ndarray | None = None
    s1_hold_end_probs: np.ndarray | None = None
    s1_jump_probs: np.ndarray | None = None
    s1_slot_probs: np.ndarray | None = None
    stage2a_posteriors: np.ndarray | None = None
    hold_dur_targets: np.ndarray | None = None
    roll_targets: np.ndarray | None = None
    stems48_44k: np.ndarray | None = None
    disallow_sibling_stems48: bool = False
    chroma: np.ndarray | None = None
    chroma_sr: int = 22050
    chroma_hop_length: int = 220
    disallow_sibling_chroma: bool = False
    motif_prior_alpha: float = 0.0
    motif_prior_min_sim: float = 0.78
    _song_audio_loader: Callable[[], np.ndarray] | None = dataclasses.field(
        default=None,
        repr=False,
        compare=False,
    )
    _mert_accent_cache: tuple[int, np.ndarray] | None = dataclasses.field(
        default=None,
        repr=False,
        compare=False,
    )
    _sustain_to_next_cache: tuple[int, np.ndarray] | None = dataclasses.field(
        default=None,
        repr=False,
        compare=False,
    )
    _local_audio_sim_cache: tuple[int, np.ndarray] | None = dataclasses.field(
        default=None,
        repr=False,
        compare=False,
    )
    _drum_local_sim_cache: np.ndarray | None = dataclasses.field(
        default=None,
        repr=False,
        compare=False,
    )
    _chroma_contour_sim_cache: np.ndarray | None = dataclasses.field(
        default=None,
        repr=False,
        compare=False,
    )
    _drum_repeat_mask_cache: tuple[Any, np.ndarray] | None = dataclasses.field(
        default=None,
        repr=False,
        compare=False,
    )
    _motif_index_cache: (
        tuple[tuple[float, float, int, float | None, float], motif.CausalMotifIndex]
        | None
    ) = dataclasses.field(
        default=None,
        repr=False,
        compare=False,
    )
    _aux_cache: dict[tuple[Any, ...], np.ndarray] = dataclasses.field(
        default_factory=dict,
        init=False,
        repr=False,
        compare=False,
    )
    _mirrored_codes_cache: dict[int, np.ndarray] = dataclasses.field(
        default_factory=dict,
        init=False,
        repr=False,
        compare=False,
    )
    _mirrored_prev_cache: dict[int, np.ndarray] = dataclasses.field(
        default_factory=dict,
        init=False,
        repr=False,
        compare=False,
    )
    _motif_v3_cand_cache: dict[
        tuple[Any, ...], tuple[np.ndarray, np.ndarray, np.ndarray]
    ] = dataclasses.field(
        default_factory=dict,
        init=False,
        repr=False,
        compare=False,
    )
    _ddcl_mert_pooled_cache: tuple[int, np.ndarray] | None = dataclasses.field(
        default=None,
        init=False,
        repr=False,
        compare=False,
    )

    @property
    def n_steps(self) -> int:
        """Number of placed steps in this chart."""
        return int(self.arrow_codes.shape[0])

    def get_mirrored_arrow_codes(self, mirror_mode: int) -> np.ndarray:
        """Return ``arrow_codes`` mirrored by ``mirror_mode``, cached per chart.

        Args:
            mirror_mode: Mirror symmetry id in ``0..3``.

        Returns:
            Read-only mirrored int64 array of shape ``(N,)``.
        """
        mode_i = int(mirror_mode)
        cached = self._mirrored_codes_cache.get(mode_i)
        if cached is not None:
            return cached
        if mode_i == 0:
            arr = np.asarray(self.arrow_codes, dtype=np.int64)
        else:
            arr = hold_state.mirror_arrow_codes(self.arrow_codes, mode_i)
            arr.setflags(write=False)
        self._mirrored_codes_cache[mode_i] = arr
        return arr

    def get_mirrored_roll_targets(self, mirror_mode: int) -> np.ndarray | None:
        """Return ``(N, 4)`` float32 per-panel roll targets under ``mirror_mode``."""
        if self.roll_targets is None:
            return None
        mode_i = int(mirror_mode)
        if mode_i == 0:
            return self.roll_targets
        perm = constants.MIRROR_PANEL_PERMS[mode_i]
        return self.roll_targets[:, perm]

    def get_mirrored_prev_tokens(self, mirror_mode: int) -> np.ndarray:
        """Return shifted ``prev_tokens`` ``(N,)`` starting with ``START_TOKEN_ID``."""
        mode_i = int(mirror_mode)
        cached = self._mirrored_prev_cache.get(mode_i)
        if cached is not None:
            return cached
        codes = self.get_mirrored_arrow_codes(mode_i)
        n = int(codes.shape[0])
        prev_seq = np.empty((n,), dtype=np.int64)
        if n > 0:
            prev_seq[0] = constants.START_TOKEN_ID
            if n > 1:
                prev_seq[1:] = codes[:-1]
        prev_seq.setflags(write=False)
        self._mirrored_prev_cache[mode_i] = prev_seq
        return prev_seq

    def load_song_audio(self) -> np.ndarray | None:
        """Load the full-song 100 Hz audio array.

        Returns:
            Full-song 100 Hz feature array, or ``None`` if audio is disabled.
        """
        if self._song_audio_loader is None:
            return None
        return self._song_audio_loader()

    def get_mert_accent_features(
        self,
        *,
        radius: int = constants.DDCL_AUDIO_RADIUS,
        audio_corruption: str = constants.GROUNDING_NONE,
        corruption_seed: int = 0,
        precomputed_frame_norms: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return ``(N, 6)`` MERT-native norm/attack/sustain features, cached when clean.

        Args:
            radius: Frame radius for pre/post attack windows.
            audio_corruption: Grounding mode (``"none"``, ``"shuffle"``, ``"zeros"``).
            corruption_seed: Deterministic seed when ``audio_corruption="shuffle"``.
            precomputed_frame_norms: Optional ``(F,)`` float32 frame L2 norms
                precomputed once per song.

        Returns:
            Float32 array of shape ``(N, MERT_ACCENT_DIM)``.
        """
        mode = str(audio_corruption).strip().lower()
        r_key = int(radius)
        if mode == constants.GROUNDING_NONE:
            cached = self._mert_accent_cache
            if cached is not None and cached[0] == r_key:
                return cached[1]
            arr = motif.compute_mert_accent_features(
                self.load_song_audio(),
                self.times_sec,
                radius=r_key,
                audio_corruption=mode,
                precomputed_frame_norms=precomputed_frame_norms,
            )
            arr.setflags(write=False)
            self._mert_accent_cache = (r_key, arr)
            return arr
        return motif.compute_mert_accent_features(
            self.load_song_audio(),
            self.times_sec,
            radius=r_key,
            audio_corruption=mode,
            corruption_seed=corruption_seed,
            precomputed_frame_norms=precomputed_frame_norms,
        )

    def get_motif_index(
        self,
        *,
        min_lag_beats: float = motif.DEFAULT_MOTIF_MIN_LAG_BEATS,
        min_sim: float = motif.DEFAULT_MOTIF_MIN_SIM,
        top_k: int = 1,
        fallback_min_lag_beats: float | None = None,
        fallback_min_sim: float = motif.DEFAULT_MOTIF_FALLBACK_MIN_SIM,
        audio_corruption: str = constants.GROUNDING_NONE,
        corruption_seed: int = 0,
    ) -> motif.CausalMotifIndex:
        """Return causal phrase-MERT motif pointers for this chart, cached when clean.

        Args:
            min_lag_beats: Minimum causal lag in beats.
            min_sim: Minimum phrase cosine similarity to accept a match.
            top_k: Candidate pool size per step (``1`` for v1, ``>= 5`` for v2).
            fallback_min_lag_beats: Optional shorter causal lag floor for
                ``no_match`` steps.
            fallback_min_sim: Minimum similarity for fallback matches.
            audio_corruption: Grounding mode (``"none"``, ``"shuffle"``, ``"zeros"``).
            corruption_seed: Deterministic seed when ``audio_corruption="shuffle"``.

        Returns:
            :class:`motif.CausalMotifIndex` for this chart.
        """
        mode = str(audio_corruption).strip().lower()
        fb_lag = (
            float(fallback_min_lag_beats)
            if fallback_min_lag_beats is not None
            else None
        )
        key = (
            float(min_lag_beats),
            float(min_sim),
            int(top_k),
            fb_lag,
            float(fallback_min_sim),
        )
        if mode == constants.GROUNDING_NONE:
            cached = self._motif_index_cache
            if cached is not None and cached[0] == key:
                return cached[1]
            idx = motif.compute_causal_motif_index(
                self.load_song_audio(),
                self.times_sec,
                self.beats,
                self.beat_phase,
                self.delta_beat_prev,
                self.delta_beat_next,
                self.bpm,
                min_lag_beats=key[0],
                min_sim=key[1],
                top_k=key[2],
                fallback_min_lag_beats=key[3],
                fallback_min_sim=key[4],
                audio_corruption=mode,
            )
            self._motif_index_cache = (key, idx)
            return idx
        return motif.compute_causal_motif_index(
            self.load_song_audio(),
            self.times_sec,
            self.beats,
            self.beat_phase,
            self.delta_beat_prev,
            self.delta_beat_next,
            self.bpm,
            min_lag_beats=key[0],
            min_sim=key[1],
            top_k=key[2],
            fallback_min_lag_beats=key[3],
            fallback_min_sim=key[4],
            audio_corruption=mode,
            corruption_seed=corruption_seed,
        )

    def get_sustain_to_next_features(
        self,
        *,
        radius: int = constants.DDCL_AUDIO_RADIUS,
        audio_corruption: str = constants.GROUNDING_NONE,
        corruption_seed: int = 0,
    ) -> np.ndarray:
        """Return ``(N, 6)`` sustain-to-next-step and future rhythm features.

        Args:
            radius: Frame radius for post-onset MERT windows.
            audio_corruption: Grounding mode (``"none"``, ``"shuffle"``, ``"zeros"``).
            corruption_seed: Deterministic seed when ``audio_corruption="shuffle"``.

        Returns:
            Float32 array of shape ``(N, constants.SUSTAIN_TO_NEXT_DIM)``.
        """
        mode = str(audio_corruption).strip().lower()
        r_key = int(radius)
        if mode == constants.GROUNDING_NONE:
            cached = self._sustain_to_next_cache
            if cached is not None and cached[0] == r_key:
                return cached[1]
            arr = motif.compute_sustain_to_next_features(
                self.load_song_audio(),
                self.times_sec,
                self.delta_beat_prev,
                self.delta_beat_next,
                radius=r_key,
                audio_corruption=mode,
            )
            arr.setflags(write=False)
            self._sustain_to_next_cache = (r_key, arr)
            return arr
        return motif.compute_sustain_to_next_features(
            self.load_song_audio(),
            self.times_sec,
            self.delta_beat_prev,
            self.delta_beat_next,
            radius=r_key,
            audio_corruption=mode,
            corruption_seed=corruption_seed,
        )

    def get_local_audio_sim_features(
        self,
        *,
        radius: int = constants.DDCL_AUDIO_RADIUS,
        audio_corruption: str = constants.GROUNDING_NONE,
        corruption_seed: int = 0,
    ) -> np.ndarray:
        """Return ``(N, 6)`` local step-to-step audio similarity features.

        Args:
            radius: Frame radius for post-onset audio windows.
            audio_corruption: Grounding mode (``"none"``, ``"shuffle"``, ``"zeros"``).
            corruption_seed: Deterministic seed when ``audio_corruption="shuffle"``.

        Returns:
            Float32 array of shape ``(N, constants.LOCAL_AUDIO_SIM_DIM)``.
        """
        mode = str(audio_corruption).strip().lower()
        r_key = int(radius)
        if mode == constants.GROUNDING_NONE:
            cached = self._local_audio_sim_cache
            if cached is not None and cached[0] == r_key:
                return cached[1]
            arr = motif.compute_local_audio_sim_features(
                self.load_song_audio(),
                self.times_sec,
                radius=r_key,
                audio_corruption=mode,
            )
            arr.setflags(write=False)
            self._local_audio_sim_cache = (r_key, arr)
            return arr
        return motif.compute_local_audio_sim_features(
            self.load_song_audio(),
            self.times_sec,
            radius=r_key,
            audio_corruption=mode,
            corruption_seed=corruption_seed,
        )

    def _resolve_stems48_44k(self) -> np.ndarray | None:
        """Return explicit ``stems48_44k`` or sibling GT-grid ``*.stems48_44k.npy``."""
        if self.stems48_44k is not None:
            return self.stems48_44k
        if self.disallow_sibling_stems48 or not self.audio_path:
            return None
        from stepcovnet.stage2.kind_planner import features as kpf  # noqa: PLC0415

        path = kpf.resolve_stems48_44k_path(self.audio_path)
        if path is None:
            return None
        try:
            return np.load(path, allow_pickle=False)
        except (OSError, ValueError):
            return None

    def get_drum_local_sim_features(
        self,
        *,
        audio_corruption: str = constants.GROUNDING_NONE,
        corruption_seed: int = 0,
        preloaded_stems48: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return ``(N, 6)`` vocal-free drum-stem local similarity features."""
        mode = str(audio_corruption).strip().lower()
        if mode == constants.GROUNDING_NONE and preloaded_stems48 is None:
            cached = self._drum_local_sim_cache
            if cached is not None:
                return cached
            arr = motif.compute_drum_local_sim_features(
                self._resolve_stems48_44k(),
                self.beats,
                audio_corruption=mode,
            )
            arr.setflags(write=False)
            self._drum_local_sim_cache = arr
            return arr
        stems_arr = (
            preloaded_stems48
            if preloaded_stems48 is not None
            else self._resolve_stems48_44k()
        )
        return motif.compute_drum_local_sim_features(
            stems_arr,
            self.beats,
            audio_corruption=mode,
            corruption_seed=corruption_seed,
        )

    def _resolve_chroma(self) -> tuple[np.ndarray, int, int] | None:
        """Return explicit ``chroma``, sibling ``*.chroma.npy``, or musicality chroma."""
        if self.chroma is not None:
            return (self.chroma, int(self.chroma_sr), int(self.chroma_hop_length))
        if self.disallow_sibling_chroma or not self.audio_path:
            return None
        path = motif.resolve_chroma_path(self.audio_path)
        if path is not None:
            try:
                arr = np.load(path, allow_pickle=False)
                if arr.ndim == 2 and arr.shape[0] == 12:
                    return (
                        arr,
                        int(self.chroma_sr),
                        int(self.chroma_hop_length),
                    )
            except (OSError, ValueError):
                pass
        from stepcovnet.musicality import audio as musicality_audio  # noqa: PLC0415

        sr_i = int(self.chroma_sr)
        hop_i = int(self.chroma_hop_length)
        active_cache = musicality_audio.get_active_musicality_audio_cache()
        cache_key = (
            str(pathlib.Path(self.audio_path).resolve())
            if active_cache is not None
            else ""
        )
        if active_cache is not None and cache_key in active_cache:
            feats = active_cache[cache_key]
            if feats is not None and feats.sr == sr_i and feats.hop_length == hop_i:
                return (feats.chroma, int(feats.sr), int(feats.hop_length))
        disk_dir = musicality_audio.get_active_musicality_audio_cache_dir()
        if disk_dir is None:
            env_dir = os.environ.get(
                "STEPCOVNET_MUSICALITY_AUDIO_CACHE_DIR", ""
            ).strip()
            disk_dir = pathlib.Path(env_dir) if env_dir else None
        feats = musicality_audio.extract_audio_features_for_musicality(
            self.audio_path,
            sr=sr_i,
            hop_length=hop_i,
            cache_dir=disk_dir,
        )
        if (
            active_cache is not None
            and feats is not None
            and sr_i == 22050
            and hop_i == 220
        ):
            active_cache[cache_key] = feats
        if feats is None:
            return None
        return (feats.chroma, int(feats.sr), int(feats.hop_length))

    def get_chroma_contour_sim_features(
        self,
        *,
        audio_corruption: str = constants.GROUNDING_NONE,
        corruption_seed: int = 0,
        preloaded_chroma: np.ndarray | None = None,
        chroma_sr: int | None = None,
        chroma_hop_length: int | None = None,
    ) -> np.ndarray:
        """Return ``(N, 6)`` Klein-4-invariant harmonic chroma & contour features."""
        mode = str(audio_corruption).strip().lower()
        if mode == constants.GROUNDING_NONE and preloaded_chroma is None:
            cached = self._chroma_contour_sim_cache
            if cached is not None:
                return cached
            resolved = self._resolve_chroma()
            if resolved is None:
                arr = np.zeros(
                    (self.n_steps, constants.CHROMA_CONTOUR_SIM_DIM), dtype=np.float32
                )
            else:
                ch_arr, sr_i, hop_i = resolved
                arr = motif.compute_chroma_contour_sim_features(
                    ch_arr,
                    self.times_sec,
                    sr=sr_i,
                    hop_length=hop_i,
                    audio_corruption=mode,
                )
            arr.setflags(write=False)
            self._chroma_contour_sim_cache = arr
            return arr
        if preloaded_chroma is not None:
            ch_arr = preloaded_chroma
            sr_i = int(chroma_sr if chroma_sr is not None else self.chroma_sr)
            hop_i = int(
                chroma_hop_length
                if chroma_hop_length is not None
                else self.chroma_hop_length
            )
        else:
            resolved = self._resolve_chroma()
            if resolved is None:
                return np.zeros(
                    (self.n_steps, constants.CHROMA_CONTOUR_SIM_DIM), dtype=np.float32
                )
            ch_arr, sr_i, hop_i = resolved
        return motif.compute_chroma_contour_sim_features(
            ch_arr,
            self.times_sec,
            sr=sr_i,
            hop_length=hop_i,
            audio_corruption=mode,
            corruption_seed=corruption_seed,
        )

    def get_ddcl_mert_pooled(
        self,
        *,
        radius: int = constants.DDCL_AUDIO_RADIUS,
        audio_corruption: str = constants.GROUNDING_NONE,
        corruption_seed: int = 0,
    ) -> np.ndarray:
        """Return pre-pooled ``(N, 2, D)`` pre/post onset MERT means, cached per chart.

        Args:
            radius: Frame radius around each step.
            audio_corruption: Grounding mode (``"none"``, ``"shuffle"``, ``"zeros"``).
            corruption_seed: Deterministic seed when ``audio_corruption="shuffle"``.

        Returns:
            Read-only (when clean) or corrupted float array of shape ``(N, 2, D)``.
        """
        mode = str(audio_corruption).strip().lower()
        r_key = int(radius)
        cached = self._ddcl_mert_pooled_cache
        if cached is not None and cached[0] == r_key:
            clean = cached[1]
        else:
            song_audio = self.load_song_audio()
            assert song_audio is not None
            clean = audio.gather_ddcl_mert_pooled_windows(
                song_audio, self.times_sec, radius=r_key
            )
            clean.setflags(write=False)
            self._ddcl_mert_pooled_cache = (r_key, clean)
        if mode == constants.GROUNDING_NONE:
            return clean
        return audio.corrupt_step_audio(clean, mode, seed=corruption_seed)

    def get_step_mert_attack_sustain(
        self,
        *,
        radius: int = constants.ITGPT_AUDIO_RADIUS,
        audio_corruption: str = constants.GROUNDING_NONE,
        corruption_seed: int = 0,
    ) -> np.ndarray:
        """Return pre-pooled ``(N, 2, D)`` attack/sustain MERT means, cached per chart."""
        return self.get_ddcl_mert_pooled(
            radius=radius,
            audio_corruption=audio_corruption,
            corruption_seed=corruption_seed,
        )

    def get_motif_v3_candidates(
        self,
        dataset_config: config.SelectionDatasetConfig,
        *,
        mirror_mode: int = 0,
        top_k: int | None = None,
        audio_corruption: str = constants.GROUNDING_NONE,
        corruption_seed: int = 0,
        include_prev_cont: bool | None = None,
        include_rhythm_context: bool | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return Motif v3 all-``K`` candidate features, K4 targets, and valid mask.

        Args:
            dataset_config: Dataset config providing motif retrieval thresholds.
            mirror_mode: Mirror symmetry index ``0..3``.
            top_k: Optional override for candidate count ``K``.
            audio_corruption: Grounding mode (``"none"``, ``"shuffle"``, ``"zeros"``).
            corruption_seed: Deterministic seed when ``audio_corruption="shuffle"``.
            include_prev_cont: Append top-2 ``j_{t-1}+1`` continuation rows
                (defaults to ``dataset_config.use_motif_v3_prev_cont`` when ``None``).
            include_rhythm_context: Append 4 causal rhythm/stagnation context
                scalars (defaults to ``dataset_config.use_motif_v3_rhythm_context``
                when ``None``).

        Returns:
            Tuple ``(cand_feats, cand_targets, cand_valid)`` with shapes
            ``(N, K_tot, cand_dim)``, ``(N, K_tot, 4)``, and ``(N, K_tot)``.
        """
        mode_corr = str(audio_corruption).strip().lower()
        eff_k = int(top_k) if top_k is not None else dataset_config.active_motif_top_k
        use_prev_cont = (
            bool(dataset_config.use_motif_v3_prev_cont)
            if include_prev_cont is None
            else bool(include_prev_cont)
        )
        use_rhythm_ctx = (
            bool(dataset_config.use_motif_v3_rhythm_context)
            if include_rhythm_context is None
            else bool(include_rhythm_context)
        )
        fb_lag = (
            float(dataset_config.motif_fallback_min_lag_beats)
            if dataset_config.motif_fallback_min_lag_beats > 0.0
            else None
        )
        key = (
            int(mirror_mode),
            eff_k,
            float(dataset_config.motif_min_lag_beats),
            float(dataset_config.motif_min_sim),
            fb_lag,
            use_prev_cont,
            use_rhythm_ctx,
        )
        if mode_corr == constants.GROUNDING_NONE:
            cached = self._motif_v3_cand_cache.get(key)
            if cached is not None:
                _motif_v3_cache_touch(self, key)
                return cached
        motif_idx = self.get_motif_index(
            min_lag_beats=dataset_config.motif_min_lag_beats,
            min_sim=dataset_config.motif_min_sim,
            top_k=eff_k,
            fallback_min_lag_beats=fb_lag,
            audio_corruption=mode_corr,
            corruption_seed=corruption_seed,
        )
        mirrored_codes = self.get_mirrored_arrow_codes(mirror_mode)
        result = motif.compute_motif_v3_candidates_sequence(
            mirrored_codes,
            motif_idx,
            min_sim=dataset_config.motif_min_sim,
            include_prev_cont=use_prev_cont,
            include_rhythm_context=use_rhythm_ctx,
            beats=self.beats,
        )
        if mode_corr == constants.GROUNDING_NONE:
            _motif_v3_cache_record(self, key, result)
        return result


def chart_sampling_weights(charts: Sequence[SelectionChart]) -> np.ndarray:
    """Compute step-count-proportional sampling probabilities over ``charts``.

    Args:
        charts: Sequence of loaded selection charts.

    Returns:
        1D float64 probability vector summing to 1.0.
    """
    counts = np.asarray([max(1, c.n_steps) for c in charts], dtype=np.float64)
    return counts / counts.sum()
