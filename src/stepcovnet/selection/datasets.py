"""Dataset loading, step-audio gathering, and batch samplers for step selection."""

from __future__ import annotations

import collections
import concurrent.futures
import dataclasses
import json
import os
import pathlib
import threading
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch

from stepcovnet import ssl_features
from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.dataset_prep import training_index
from stepcovnet.ddc import features as ddc_features
from stepcovnet.selection import config, constants, hold_state, motif


class _SongAudioCache:
    """Thread-safe bounded LRU cache of song-level 100 Hz feature arrays.

    Args:
        max_songs: Maximum number of songs retained in memory (``>= 1``).

    Raises:
        ValueError: If ``max_songs < 1``.
    """

    def __init__(self, max_songs: int) -> None:
        if max_songs < 1:
            raise ValueError(f"max_songs must be >= 1, got {max_songs}")
        self._max_songs = int(max_songs)
        self._lock = threading.Lock()
        self._cache: collections.OrderedDict[str, np.ndarray] = (
            collections.OrderedDict()
        )

    @property
    def cached_song_count(self) -> int:
        """Number of songs currently resident in the cache."""
        with self._lock:
            return len(self._cache)

    def get_or_load(
        self,
        song_key: str,
        loader: Callable[[], np.ndarray],
    ) -> np.ndarray:
        """Return cached song feature array or invoke ``loader`` and cache it.

        Args:
            song_key: Unique ``bundle/id`` song identifier.
            loader: Zero-argument callable returning the song feature array.

        Returns:
            Read-only song feature array.
        """
        with self._lock:
            cached = self._cache.get(song_key)
            if cached is not None:
                self._cache.move_to_end(song_key)
                return cached
        loaded = loader()
        loaded.setflags(write=False)
        with self._lock:
            existing = self._cache.get(song_key)
            if existing is not None:
                self._cache.move_to_end(song_key)
                return existing
            self._cache[song_key] = loaded
            while len(self._cache) > self._max_songs:
                self._cache.popitem(last=False)
            return loaded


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
    ) -> np.ndarray:
        """Return ``(N, 6)`` MERT-native norm/attack/sustain features, cached when clean.

        Args:
            radius: Frame radius for pre/post attack windows.
            audio_corruption: Grounding mode (``"none"``, ``"shuffle"``, ``"zeros"``).
            corruption_seed: Deterministic seed when ``audio_corruption="shuffle"``.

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
            clean = gather_ddcl_mert_pooled_windows(
                song_audio, self.times_sec, radius=r_key
            )
            clean.setflags(write=False)
            self._ddcl_mert_pooled_cache = (r_key, clean)
        if mode == constants.GROUNDING_NONE:
            return clean
        return corrupt_step_audio(clean, mode, seed=corruption_seed)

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
            self._motif_v3_cand_cache[key] = result
        return result


def _limit_songs(
    items: list[tuple[pathlib.Path, training_index.TrainingIndexEntry]],
    max_songs: int,
) -> list[tuple[pathlib.Path, training_index.TrainingIndexEntry]]:
    """Keep entries belonging to the first ``max_songs`` unique ``(root, song)`` keys.

    Args:
        items: Split-filtered ``(data_root, entry)`` pairs.
        max_songs: Maximum unique songs (``< 0`` keeps all).

    Returns:
        Filtered list of ``(data_root, entry)`` pairs.
    """
    if max_songs < 0:
        return list(items)
    seen_set: set[tuple[str, str]] = set()
    kept: list[tuple[pathlib.Path, training_index.TrainingIndexEntry]] = []
    for src_root, entry in items:
        key = (
            str(src_root),
            training_index.song_key(entry.normalized_bundle, entry.normalized_id),
        )
        if key not in seen_set:
            if len(seen_set) >= max_songs:
                continue
            seen_set.add(key)
        kept.append((src_root, entry))
    return kept


def _filter_index_entries(
    index: training_index.TrainingIndex,
    split: str,
    dataset_config: config.SelectionDatasetConfig,
) -> list[training_index.TrainingIndexEntry]:
    """Filter manifest entries by split, bundle, difficulty, and song ID.

    Args:
        index: Loaded training index manifest.
        split: Split name (``"train"`` or ``"val"``).
        dataset_config: Dataset config providing optional include/exclude rules.

    Returns:
        Filtered list of manifest entries.
    """
    entries = [e for e in index.entries if e.split == split]
    if dataset_config.include_bundles:
        include_set = set(dataset_config.include_bundles)
        entries = [e for e in entries if e.normalized_bundle in include_set]
    if dataset_config.exclude_bundles:
        exclude_set = set(dataset_config.exclude_bundles)
        entries = [e for e in entries if e.normalized_bundle not in exclude_set]
    if dataset_config.exclude_difficulties:
        exclude_diffs = set(dataset_config.exclude_difficulties)
        entries = [
            e for e in entries if str(e.difficulty).strip().lower() not in exclude_diffs
        ]
    exclude_ids = set(prep_constants.PERMANENT_HOLDOUT_NORMALIZED_IDS) | set(
        dataset_config.exclude_normalized_ids
    )
    entries = [e for e in entries if e.normalized_id not in exclude_ids]
    return entries


def _compute_chart_beats(
    times_sec: np.ndarray,
    offset_sec: float,
    bpm_segments: Sequence[prep_models.BpmSegment],
) -> np.ndarray:
    """Convert sorted step timestamps to beat positions using SM timing.

    Vectorized equivalent of :func:`stepcovnet.ddcl.slots.time_to_beat` over
    all chart steps.

    Args:
        times_sec: 1D step timestamps in seconds.
        offset_sec: Simfile ``#OFFSET``.
        bpm_segments: Non-empty ``#BPMS`` ladder.

    Returns:
        Float64 array of beat positions ``(N,)``.

    Raises:
        ValueError: If ``bpm_segments`` is empty or contains non-positive BPM.
    """
    if times_sec.size == 0:
        return np.zeros(0, dtype=np.float64)
    if not bpm_segments:
        raise ValueError("bpm_segments must be non-empty")

    ordered = tuple(sorted(bpm_segments, key=lambda item: item.start_beat))
    cursor = 0.0
    bpm = float(ordered[0].bpm)
    next_idx = 0
    while next_idx < len(ordered) and ordered[next_idx].start_beat <= cursor + 1e-12:
        bpm = float(ordered[next_idx].bpm)
        next_idx += 1
    if bpm <= 0.0:
        raise ValueError(f"BPM must be positive, got {bpm}")

    times = np.asarray(times_sec, dtype=np.float64)
    rem = times + float(offset_sec)
    if next_idx >= len(ordered):
        return np.where(rem > 1e-12, rem * (bpm / 60.0), 0.0)

    seg_rem_start: list[float] = []
    seg_rem_end: list[float] = []
    seg_beat_start: list[float] = []
    seg_bpm: list[float] = []
    rem_acc = 0.0
    while True:
        next_change = (
            float(ordered[next_idx].start_beat) if next_idx < len(ordered) else np.inf
        )
        span_sec = (next_change - cursor) * 60.0 / bpm
        seg_rem_start.append(rem_acc)
        seg_rem_end.append(rem_acc + span_sec)
        seg_beat_start.append(cursor)
        seg_bpm.append(bpm)
        if next_idx >= len(ordered):
            break
        rem_acc += span_sec
        cursor = next_change
        bpm = float(ordered[next_idx].bpm)
        if bpm <= 0.0:
            raise ValueError(f"BPM must be positive, got {bpm}")
        next_idx += 1

    seg_rem_end_arr = np.asarray(seg_rem_end, dtype=np.float64)
    seg_rem_start_arr = np.asarray(seg_rem_start, dtype=np.float64)
    seg_beat_start_arr = np.asarray(seg_beat_start, dtype=np.float64)
    seg_bpm_arr = np.asarray(seg_bpm, dtype=np.float64)
    seg_idx = np.clip(
        np.searchsorted(seg_rem_end_arr, rem - 1e-12, side="left"),
        0,
        len(seg_bpm) - 1,
    )
    return np.where(
        rem > 1e-12,
        seg_beat_start_arr[seg_idx]
        + (rem - seg_rem_start_arr[seg_idx]) * (seg_bpm_arr[seg_idx] / 60.0),
        0.0,
    )


def _aux_cache_key(
    dataset_config: config.SelectionDatasetConfig,
    mirror_mode: int,
) -> tuple[Any, ...]:
    """Build hashable cache key for clean per-(chart, mirror_mode) aux features.

    Args:
        dataset_config: Feature flags controlling included aux columns.
        mirror_mode: Mirror symmetry index ``0..3``.

    Returns:
        Hashable tuple uniquely identifying the aux feature specification.
    """
    return (
        int(mirror_mode),
        bool(dataset_config.use_beat_phase),
        bool(dataset_config.use_hold_state_input),
        bool(dataset_config.use_panel_recency_input),
        bool(dataset_config.use_difficulty_input),
        bool(dataset_config.use_density_input),
        bool(dataset_config.use_mert_accent_input),
        int(dataset_config.audio_radius) if dataset_config.use_mert_accent_input else 0,
        bool(dataset_config.use_motif_input),
        int(dataset_config.motif_version) if dataset_config.use_motif_input else 0,
        (
            float(dataset_config.motif_min_lag_beats)
            if dataset_config.use_motif_input
            else 0.0
        ),
        (
            float(dataset_config.motif_min_sim)
            if dataset_config.use_motif_input
            else 0.0
        ),
        (
            int(dataset_config.active_motif_top_k)
            if dataset_config.use_motif_input
            else 0
        ),
        (
            dataset_config.active_motif_fallback_min_lag_beats
            if dataset_config.use_motif_input
            else None
        ),
        bool(dataset_config.use_foot_stance_input),
        bool(dataset_config.use_sustain_to_next_input),
        (
            int(dataset_config.audio_radius)
            if dataset_config.use_sustain_to_next_input
            else 0
        ),
        bool(dataset_config.use_future_rhythm_lookahead),
    )


def build_aux_features(
    chart: SelectionChart,
    dataset_config: config.SelectionDatasetConfig,
    *,
    mirror_mode: int = 0,
    audio_corruption: str = constants.GROUNDING_NONE,
    corruption_seed: int = 0,
) -> np.ndarray:
    """Build per-step auxiliary scalar feature matrix ``(N, aux_dim)``.

    Clean (``audio_corruption == "none"``) matrices are cached per
    ``(dataset_config_key, mirror_mode)`` on ``chart`` so training epochs do
    not recompute full-chart motif/hold features on every sampled step.

    Args:
        chart: Loaded :class:`SelectionChart`.
        dataset_config: Feature flags controlling included columns.
        mirror_mode: Optional mirror symmetry applied to ``hold_states``,
            ``panel_recency``, and causal ``motif`` features when enabled.
        audio_corruption: Grounding corruption mode applied to audio-derived
            ``mert_accent`` and ``motif`` columns.
        corruption_seed: Deterministic seed when ``audio_corruption="shuffle"``.

    Returns:
        Float32 array of shape ``(N, dataset_config.aux_dim)``.
    """
    mode_corr = str(audio_corruption).strip().lower()
    cache_key: tuple[Any, ...] | None = None
    if mode_corr == constants.GROUNDING_NONE:
        cache_key = _aux_cache_key(dataset_config, mirror_mode)
        cached = chart._aux_cache.get(cache_key)
        if cached is not None:
            return cached

    n = chart.n_steps
    cols: list[np.ndarray] = [
        chart.delta_beat_prev[:, np.newaxis],
        chart.delta_beat_next[:, np.newaxis],
    ]
    if dataset_config.use_beat_phase:
        cols.append(chart.beat_phase[:, np.newaxis])
    if dataset_config.use_hold_state_input:
        hs = hold_state.mirror_panel_features(chart.hold_states, mirror_mode)
        cols.append(hs.astype(np.float32, copy=False))
    if dataset_config.use_panel_recency_input:
        pr = (
            chart.panel_recency
            if chart.panel_recency is not None
            else hold_state.compute_causal_panel_recency(chart.arrow_codes, chart.beats)
        )
        pr = hold_state.mirror_panel_features(pr, mirror_mode)
        cols.append(pr.astype(np.float32, copy=False))
    if dataset_config.use_difficulty_input:
        meter_col = np.full(
            (n, 1), min(float(chart.meter), 30.0) / 30.0, dtype=np.float32
        )
        bpm_col = np.full(
            (n, 1), min(float(chart.bpm), 400.0) / 400.0, dtype=np.float32
        )
        cols.extend([meter_col, bpm_col])
    if dataset_config.use_density_input:
        density_col = np.full(
            (n, 1), min(float(chart.density), 8.0) / 8.0, dtype=np.float32
        )
        cols.append(density_col)
    if dataset_config.use_mert_accent_input:
        accent = chart.get_mert_accent_features(
            radius=dataset_config.audio_radius,
            audio_corruption=mode_corr,
            corruption_seed=corruption_seed,
        )
        cols.append(accent)
    if dataset_config.use_motif_input:
        motif_idx = chart.get_motif_index(
            min_lag_beats=dataset_config.motif_min_lag_beats,
            min_sim=dataset_config.motif_min_sim,
            top_k=dataset_config.active_motif_top_k,
            fallback_min_lag_beats=dataset_config.active_motif_fallback_min_lag_beats,
            audio_corruption=mode_corr,
            corruption_seed=corruption_seed,
        )
        mirrored_codes = chart.get_mirrored_arrow_codes(mirror_mode)
        motif_feats = motif.compute_motif_features_sequence(
            mirrored_codes,
            motif_idx,
            min_sim=dataset_config.motif_min_sim,
            version=dataset_config.motif_version,
        )
        cols.append(motif_feats)
    if dataset_config.use_foot_stance_input:
        fs = (
            chart.foot_stance
            if chart.foot_stance is not None
            else hold_state.compute_causal_foot_stance(
                chart.arrow_codes, chart.beats, chart.times_sec
            )
        )
        fs = hold_state.mirror_foot_stance_features(fs, mirror_mode)
        cols.append(fs.astype(np.float32, copy=False))
    if dataset_config.use_sustain_to_next_input:
        s2n = chart.get_sustain_to_next_features(
            radius=dataset_config.audio_radius,
            audio_corruption=mode_corr,
            corruption_seed=corruption_seed,
        )
        cols.append(s2n)
    if dataset_config.use_future_rhythm_lookahead:
        cols.append(
            motif.compute_future_rhythm_lookahead_features(
                chart.delta_beat_prev,
                chart.delta_beat_next,
            )
        )
    out = np.concatenate(cols, axis=-1).astype(np.float32, copy=False)
    if cache_key is not None:
        chart._aux_cache[cache_key] = out
    return out


def gather_step_audio_windows(
    song_audio: np.ndarray,
    times_sec: np.ndarray,
    *,
    radius: int,
    hop_sec: float = constants.MEL_HOP_SEC,
) -> np.ndarray:
    """Extract ``(N, 2*radius+1, ...)`` audio slices centered on ``times_sec``.

    Out-of-bounds frames before track start or past track end are zero-padded.

    Args:
        song_audio: 100 Hz song feature array with time on axis 0, shape
            ``(F, 80, 3)`` for log-mel or ``(F, D)`` for MERT.
        times_sec: Step timestamps in seconds, shape ``(N,)``.
        radius: Number of past and future frames around each step frame.
        hop_sec: Frame hop in seconds (default ``0.01`` = 100 Hz).

    Returns:
        Float32 array of shape ``(N, 2*radius+1, *song_audio.shape[1:])``.
    """
    n_steps = int(times_sec.shape[0])
    win_len = 2 * int(radius) + 1
    tail_shape = song_audio.shape[1:]
    out_dtype = (
        song_audio.dtype if np.issubdtype(song_audio.dtype, np.floating) else np.float32
    )
    if n_steps == 0:
        return np.zeros((0, win_len, *tail_shape), dtype=out_dtype)

    n_frames = int(song_audio.shape[0])
    center_idx = np.rint(
        np.asarray(times_sec, dtype=np.float64) / float(hop_sec)
    ).astype(np.int64)
    offsets = np.arange(-int(radius), int(radius) + 1, dtype=np.int64)
    grid = center_idx[:, np.newaxis] + offsets[np.newaxis, :]  # (N, win_len)
    valid = (grid >= 0) & (grid < n_frames)
    clipped = np.clip(grid, 0, max(0, n_frames - 1))

    out = song_audio[clipped].astype(out_dtype, copy=False)
    if not np.all(valid):
        mask_shape = valid.shape + (1,) * len(tail_shape)
        out *= valid.reshape(mask_shape).astype(out_dtype)
    return out


def gather_ddcl_mert_pooled_windows(
    song_audio: np.ndarray,
    times_sec: np.ndarray,
    *,
    radius: int,
    hop_sec: float = constants.MEL_HOP_SEC,
) -> np.ndarray:
    """Gather pre-pooled ``(N, 2, D)`` pre/post onset MERT means for DDCL.

    Computes the exact pre-onset (``[:mid+1]``) and post-onset (``[mid:]``)
    frame means expected by :class:`models._DdclStepMertBranch` on CPU so DDCL
    batches transfer ``7.5x`` fewer floats per step when ``radius=7``.

    Args:
        song_audio: 100 Hz MERT feature array ``(F, D)``.
        times_sec: Step timestamps in seconds, shape ``(N,)``.
        radius: Frame radius around each step.
        hop_sec: Frame hop in seconds (default ``0.01`` = 100 Hz).

    Returns:
        Array of shape ``(N, 2, *song_audio.shape[1:])`` preserving floating
        ``song_audio.dtype``.
    """
    wins = gather_step_audio_windows(
        song_audio, times_sec, radius=radius, hop_sec=hop_sec
    )
    out_dtype = wins.dtype
    if wins.shape[0] == 0:
        return np.zeros((0, 2, *wins.shape[2:]), dtype=out_dtype)
    mid = int(wins.shape[1]) // 2
    pre = wins[:, : mid + 1, ...].mean(axis=1, dtype=np.float32)
    post = wins[:, mid:, ...].mean(axis=1, dtype=np.float32)
    return np.stack([pre, post], axis=1).astype(out_dtype, copy=False)


def corrupt_step_audio(
    step_audio: np.ndarray,
    mode: str,
    *,
    seed: int = 0,
) -> np.ndarray:
    """Apply Stage-2 audio-grounding corruption to per-step audio tensors.

    Args:
        step_audio: Per-step audio tensor ``(N, win_len, ...)``.
        mode: One of ``"none"``, ``"shuffle"``, or ``"zeros"``.
        seed: Deterministic RNG seed for ``"shuffle"``.

    Returns:
        Corrupted float array preserving ``step_audio`` floating dtype.

    Raises:
        ValueError: If ``mode`` is not in ``VALID_GROUNDING_MODES``.
    """
    mode_norm = str(mode).strip().lower()
    if mode_norm not in constants.VALID_GROUNDING_MODES:
        raise ValueError(
            f"corruption mode must be in {constants.VALID_GROUNDING_MODES}, "
            f"got {mode!r}"
        )
    if mode_norm == constants.GROUNDING_NONE:
        return step_audio
    if mode_norm == constants.GROUNDING_ZEROS:
        return np.zeros_like(step_audio)
    n_steps = int(step_audio.shape[0])
    if n_steps <= 1:
        return step_audio.copy()
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(n_steps)
    return step_audio[perm].copy()


def _make_song_audio_loader(
    audio_path: pathlib.Path,
    song_key: str,
    dataset_config: config.SelectionDatasetConfig,
    data_root: pathlib.Path,
    cache: _SongAudioCache,
) -> Callable[[], np.ndarray]:
    """Build a lazy cached loader for a song's 100 Hz mel or MERT array.

    Args:
        audio_path: Resolved path to the song's audio file.
        song_key: Unique ``bundle/id`` song identifier.
        dataset_config: Dataset configuration selecting audio feature type.
        data_root: Dataset root directory for resolving sidecar feature paths.
        cache: Bounded song-level audio LRU cache.

    Returns:
        Zero-argument callable returning the cached song feature array.
    """
    cache_dtype = (
        np.float16 if dataset_config.audio_cache_dtype == "float16" else np.float32
    )

    def _load() -> np.ndarray:
        if dataset_config.audio_feature_type == constants.AUDIO_TYPE_MEL:
            arr = ddc_features.load_or_compute_ddc_logmel(audio_path, cache=True)
            return arr.astype(cache_dtype, copy=False)
        if dataset_config.audio_feature_type == constants.AUDIO_TYPE_MERT:
            npy_path = ssl_features.mert_npy_path(
                str(audio_path),
                features_dir=dataset_config.mert_features_dir,
                data_root=str(data_root),
                suffix=dataset_config.mert_file_suffix,
            )
            mirror_root = os.environ.get("STEPCOVNET_MERT_MIRROR_DIR", "").strip()
            if mirror_root:
                try:
                    rel = (
                        pathlib.Path(npy_path)
                        .resolve()
                        .relative_to(pathlib.Path(data_root).resolve())
                    )
                    cand = (
                        pathlib.Path(mirror_root) / pathlib.Path(data_root).name / rel
                    )
                    if cand.is_file():
                        npy_path = str(cand)
                except ValueError:
                    pass
            if os.name == "posix":
                mmap_arr = np.load(npy_path, mmap_mode="r")
                if mmap_arr.ndim == 2 and mmap_arr.dtype == cache_dtype:
                    return mmap_arr
                del mmap_arr
            arr = np.asarray(np.load(npy_path), dtype=np.float32)
            if arr.ndim == 3:
                arr = arr.mean(axis=1)
            return arr.astype(cache_dtype, copy=False)
        raise ValueError(
            f"Unsupported audio_feature_type: {dataset_config.audio_feature_type!r}"
        )

    def _cached() -> np.ndarray:
        return cache.get_or_load(song_key, _load)

    return _cached


def load_selection_split(
    dataset_config: config.SelectionDatasetConfig,
    split: str,
) -> list[SelectionChart]:
    """Load all charts for ``split`` (``train`` or ``val``) from the manifest.

    Args:
        dataset_config: Selection dataset configuration.
        split: Manifest split name (``"train"`` or ``"val"``).

    Returns:
        List of :class:`SelectionChart` instances sorted deterministically.

    Raises:
        ValueError: If no valid charts are found for ``split``.
    """
    primary_index_path = pathlib.Path(dataset_config.training_index_path)
    primary_index = training_index.load_training_index(primary_index_path)
    primary_root = (
        pathlib.Path(dataset_config.data_root)
        if dataset_config.data_root
        else training_index.resolve_output_dir(primary_index, primary_index_path)
    )
    source_specs: list[
        tuple[pathlib.Path, pathlib.Path, training_index.TrainingIndex | None]
    ] = [
        (primary_index_path, primary_root, primary_index),
        *(
            (pathlib.Path(idx_p), pathlib.Path(root_p), None)
            for idx_p, root_p in dataset_config.extra_sources
        ),
    ]

    merged_items: list[tuple[pathlib.Path, training_index.TrainingIndexEntry]] = []
    for src_index_path, src_root, preloaded_index in source_specs:
        src_index = (
            preloaded_index
            if preloaded_index is not None
            else training_index.load_training_index(src_index_path)
        )
        for entry in _filter_index_entries(src_index, split, dataset_config):
            merged_items.append((src_root, entry))

    max_songs = (
        dataset_config.max_train_songs
        if split == "train"
        else dataset_config.max_val_songs
    )
    merged_items = _limit_songs(merged_items, max_songs)
    if not merged_items:
        raise ValueError(
            f"no selection entries for split={split!r} in {primary_index_path}"
        )

    cache = _SongAudioCache(max_songs=max(1, dataset_config.lazy_audio_cache_size))
    pack_cache: dict[tuple[str, str], prep_models.ParsedSongPack] = {}
    loader_cache: dict[tuple[str, str], Callable[[], np.ndarray] | None] = {}
    charts: list[SelectionChart] = []

    for src_root, entry in merged_items:
        key = training_index.song_key(entry.normalized_bundle, entry.normalized_id)
        cache_key = (str(src_root), key)
        if cache_key not in pack_cache:
            pack_cache[cache_key] = prep_models.load_parsed_song(
                src_root,
                entry.normalized_bundle,
                entry.normalized_id,
            )
        pack = pack_cache[cache_key]
        parsed_chart = pack.charts[entry.chart_index]
        times_sec = np.asarray(parsed_chart.times_sec, dtype=np.float64)
        codes = np.asarray(parsed_chart.column_codes, dtype=np.int64)
        if codes.size == 0:
            continue

        bpm_segments = tuple(pack.metadata.bpm_segments)
        if not bpm_segments:
            bpm_segments = (
                prep_models.BpmSegment(
                    start_beat=0.0,
                    bpm=max(1.0, float(pack.metadata.initial_bpm)),
                ),
            )
        beats = _compute_chart_beats(
            times_sec,
            float(pack.metadata.offset_sec),
            bpm_segments,
        )

        delta_prev = np.zeros((codes.size,), dtype=np.float32)
        delta_next = np.zeros((codes.size,), dtype=np.float32)
        if codes.size > 1:
            diffs = np.clip(
                np.diff(beats),
                0.0,
                constants.MAX_DELTA_BEATS,
            ).astype(np.float32)
            delta_prev[1:] = diffs
            delta_next[:-1] = diffs
        beat_phase = np.mod(beats, 1.0).astype(np.float32)
        hold_states = hold_state.compute_causal_hold_states(codes)
        panel_recency = hold_state.compute_causal_panel_recency(codes, beats)
        foot_stance = (
            hold_state.compute_causal_foot_stance(codes, beats, times_sec)
            if dataset_config.use_foot_stance_input
            else None
        )

        span_beats = max(1.0, float(beats[-1] - beats[0])) if beats.size > 1 else 1.0
        density = float(codes.size) / span_beats
        audio_path = (
            src_root / pack.normalized_bundle / pack.normalized_id / pack.audio_filename
        )

        if cache_key not in loader_cache:
            if dataset_config.audio_feature_type == constants.AUDIO_TYPE_NONE:
                loader_cache[cache_key] = None
            else:
                loader_cache[cache_key] = _make_song_audio_loader(
                    audio_path=audio_path,
                    song_key=f"{src_root}::{key}",
                    dataset_config=dataset_config,
                    data_root=src_root,
                    cache=cache,
                )

        charts.append(
            SelectionChart(
                song_key=key,
                difficulty=str(parsed_chart.summary.difficulty).strip().lower(),
                meter=int(parsed_chart.summary.meter),
                bpm=float(pack.metadata.initial_bpm),
                density=density,
                times_sec=times_sec,
                beats=beats,
                arrow_codes=codes,
                delta_beat_prev=delta_prev,
                delta_beat_next=delta_next,
                beat_phase=beat_phase,
                hold_states=hold_states,
                audio_path=str(audio_path),
                panel_recency=panel_recency,
                foot_stance=foot_stance,
                _song_audio_loader=loader_cache[cache_key],
            )
        )

    if not charts:
        raise ValueError(
            f"all charts were empty for split={split!r} in {primary_index_path}"
        )
    return charts


@dataclasses.dataclass(frozen=True)
class TeacherChartDistribution:
    """Compact offline teacher distribution for one chart.

    Attributes:
        n_steps: Number of chart steps ``N``.
        probs: Float16 array of probabilities, shaped ``(N, K)`` when
            ``top_k_indices`` is provided or ``(N, 256)`` when full.
        top_k_indices: Optional uint8 class index array ``(N, K)`` when stored
            in compact top-K mode.
    """

    n_steps: int
    probs: np.ndarray
    top_k_indices: np.ndarray | None = None


@dataclasses.dataclass(frozen=True)
class TeacherKdBundle:
    """Offline cached teacher distributions keyed by ``(song_key, difficulty)``.

    Attributes:
        charts: Mapping from ``(song_key, lowercase_difficulty)`` to
            :class:`TeacherChartDistribution`.
        top_k: Stored top-K count (``256`` when full distributions are stored).
        temperature: Teacher caching softmax temperature (normally ``1.0``).
        k4_tta: Whether 4-way Klein-4 TTA averaging was used.
        blend_mode: Teacher ensemble blend mode (``"probs"`` or ``"logits"``).
    """

    charts: dict[tuple[str, str], TeacherChartDistribution]
    top_k: int = constants.N_ARROW_CLASSES
    temperature: float = 1.0
    k4_tta: bool = False
    blend_mode: str = "probs"

    def get(self, song_key: str, difficulty: str) -> TeacherChartDistribution | None:
        """Look up cached teacher entry for ``(song_key, difficulty)``."""
        return self.charts.get((str(song_key), str(difficulty).strip().lower()))


def load_teacher_kd_bundle(path: str | pathlib.Path) -> TeacherKdBundle:
    """Load an offline teacher KD bundle from ``.npz`` or ``.pt``.

    Args:
        path: Path to a bundle saved by ``scripts/cache_selection_teacher_logits.py``.

    Returns:
        Loaded :class:`TeacherKdBundle`.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the bundle format or tensor shapes are invalid.
    """
    bundle_path = pathlib.Path(path)
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Teacher KD bundle not found: {bundle_path}")

    charts: dict[tuple[str, str], TeacherChartDistribution] = {}
    if bundle_path.suffix.lower() == ".npz":
        with np.load(bundle_path, allow_pickle=False) as archive:
            if "__meta__" not in archive:
                raise ValueError(f"Missing __meta__ in KD .npz bundle: {bundle_path}")
            meta = json.loads(str(archive["__meta__"].item()))
            if meta.get("format") != "stepcovnet_teacher_kd_v1":
                raise ValueError(
                    f"Unsupported KD bundle format in {bundle_path}: {meta.get('format')!r}"
                )
            keys = meta.get("keys", [])
            for idx, pair in enumerate(keys):
                if len(pair) != 2:
                    raise ValueError(
                        f"Malformed chart key entry {pair!r} in {bundle_path}"
                    )
                song_k, diff_k = str(pair[0]), str(pair[1]).strip().lower()
                prob_arr = np.asarray(archive[f"prob_{idx}"], dtype=np.float16)
                idx_key = f"idx_{idx}"
                top_idx = (
                    np.asarray(archive[idx_key], dtype=np.uint8)
                    if idx_key in archive
                    else None
                )
                charts[(song_k, diff_k)] = TeacherChartDistribution(
                    n_steps=int(prob_arr.shape[0]),
                    probs=prob_arr,
                    top_k_indices=top_idx,
                )
        return TeacherKdBundle(
            charts=charts,
            top_k=int(meta.get("top_k", constants.N_ARROW_CLASSES)),
            temperature=float(meta.get("temperature", 1.0)),
            k4_tta=bool(meta.get("k4_tta", False)),
            blend_mode=str(meta.get("blend_mode", "probs")),
        )

    payload = torch.load(bundle_path, map_location="cpu", weights_only=False)
    if (
        not isinstance(payload, dict)
        or payload.get("format") != "stepcovnet_teacher_kd_v1"
    ):
        raise ValueError(f"Not a valid stepcovnet_teacher_kd_v1 bundle: {bundle_path}")
    raw_charts = payload.get("charts", {})
    for key, entry in raw_charts.items():
        if not isinstance(key, tuple) or len(key) != 2:
            raise ValueError(f"Malformed chart key {key!r} in {bundle_path}")
        song_k, diff_k = str(key[0]), str(key[1]).strip().lower()
        if "probs" in entry:
            prob_arr = np.asarray(entry["probs"].cpu().numpy(), dtype=np.float16)
            top_idx = None
        else:
            prob_arr = np.asarray(entry["top_k_probs"].cpu().numpy(), dtype=np.float16)
            top_idx = np.asarray(entry["top_k_indices"].cpu().numpy(), dtype=np.uint8)
        charts[(song_k, diff_k)] = TeacherChartDistribution(
            n_steps=int(prob_arr.shape[0]),
            probs=prob_arr,
            top_k_indices=top_idx,
        )
    return TeacherKdBundle(
        charts=charts,
        top_k=int(payload.get("top_k", constants.N_ARROW_CLASSES)),
        temperature=float(payload.get("temperature", 1.0)),
        k4_tta=bool(payload.get("k4_tta", False)),
        blend_mode=str(payload.get("blend_mode", "probs")),
    )


def _expand_teacher_probs(
    prob_sub: np.ndarray,
    idx_sub: np.ndarray | None,
    *,
    mirror_mode: int = 0,
) -> np.ndarray:
    """Reconstruct dense ``(L, 256)`` float32 probs and apply Klein-4 mirror."""
    length = int(prob_sub.shape[0])
    if length == 0:
        return np.zeros((0, constants.N_ARROW_CLASSES), dtype=np.float32)

    mode_i = int(mirror_mode)
    if mode_i not in constants.MIRROR_MODES:
        raise ValueError(
            f"mirror mode must be in {constants.MIRROR_MODES}, got {mode_i}"
        )
    probs_pos = np.maximum(np.asarray(prob_sub, dtype=np.float32), 0.0)
    if idx_sub is None:
        dense = probs_pos.copy()
        if mode_i != 0:
            dense = dense[:, constants.MIRROR_TABLES[mode_i]].copy()
    else:
        idx_i64 = np.asarray(idx_sub, dtype=np.int64)
        # MIRROR_TABLES[mode] is an involution, so permuting sparse indices
        # directly before scattering avoids a second (L, 256) allocation/copy.
        if mode_i != 0:
            idx_i64 = constants.MIRROR_TABLES[mode_i, idx_i64]
        k = int(idx_i64.shape[1])
        rem_classes = constants.N_ARROW_CLASSES - k
        if rem_classes > 0:
            rem_mass = np.maximum(0.0, 1.0 - probs_pos.sum(axis=-1, keepdims=True))
            tail = (rem_mass / float(rem_classes)).astype(np.float32, copy=False)
            dense = np.empty((length, constants.N_ARROW_CLASSES), dtype=np.float32)
            dense[:] = tail
        else:
            dense = np.zeros((length, constants.N_ARROW_CLASSES), dtype=np.float32)
        rows = np.arange(length, dtype=np.int64)[:, np.newaxis]
        dense[rows, idx_i64] = probs_pos

    row_sum = dense.sum(axis=-1, keepdims=True)
    pos_rows = row_sum[:, 0] > 0.0
    if np.all(pos_rows):
        np.divide(dense, row_sum, out=dense)
    else:
        safe_div = np.where(row_sum > 0.0, row_sum, 1.0)
        np.divide(dense, safe_div, out=dense)
        dense[~pos_rows] = 0.0
    return dense


def slice_teacher_probs(
    entry: TeacherChartDistribution,
    start: int,
    end: int,
    *,
    mirror_mode: int = 0,
) -> np.ndarray:
    """Reconstruct ``(end - start, 256)`` teacher probs with mirror permutation."""
    prob_sub = entry.probs[start:end]
    idx_sub = (
        entry.top_k_indices[start:end] if entry.top_k_indices is not None else None
    )
    return _expand_teacher_probs(prob_sub, idx_sub, mirror_mode=mirror_mode)


def gather_teacher_probs(
    entry: TeacherChartDistribution,
    step_indices: np.ndarray,
    *,
    mirror_mode: int = 0,
) -> np.ndarray:
    """Reconstruct ``(len(step_indices), 256)`` teacher probs with mirror perm."""
    idx_arr = np.asarray(step_indices, dtype=np.int64).reshape(-1)
    prob_sub = entry.probs[idx_arr]
    idx_sub = entry.top_k_indices[idx_arr] if entry.top_k_indices is not None else None
    return _expand_teacher_probs(prob_sub, idx_sub, mirror_mode=mirror_mode)


def precompute_selection_aux(
    charts: Sequence[SelectionChart],
    dataset_config: config.SelectionDatasetConfig,
    *,
    max_aux_cache_bytes: int = 2 * 1024 * 1024 * 1024,
    max_v3_cache_bytes: int | None = None,
    include_motif_v3: bool | None = None,
    motif_v3_top_k: int | None = None,
    include_ddcl_mert_pooled: bool = False,
    num_workers: int = 0,
) -> None:
    """Pre-warm song audio-derived caches and safe aux/Motif-v3 matrices sequentially.

    Iterates ``charts`` in order so multi-difficulty charts for the same song
    hit the bounded ``_SongAudioCache`` sequentially instead of thrashing on
    random epoch-1 sampling. Precomputes ``mert_accent``, ``sustain_to_next``,
    ``motif_index``, and optional pre-pooled ``(N, 2, D)`` DDCL MERT caches,
    and eagerly populates ``build_aux_features`` + Motif v3 candidate caches
    within host RAM budgets across all active mirror modes.

    Args:
        charts: Loaded training charts.
        dataset_config: Dataset configuration.
        max_aux_cache_bytes: Host RAM cap for eagerly caching per-chart aux
            matrices across active mirror modes (default ``2 GiB``).
        max_v3_cache_bytes: Optional explicit host RAM cap for eagerly caching
            per-chart Motif v3 candidate tensors. When ``None`` and
            ``max_aux_cache_bytes > 0``, defaults to
            ``max(max_aux_cache_bytes * 2, 1_536 MiB)`` so canonical ``mode=0``
            warms upfront without exhausting constrained host RAM.
        include_motif_v3: Pre-warm Motif v3 candidate caches when True
            (defaults to ``use_motif_input and motif_version >= 3`` when ``None``).
        motif_v3_top_k: Optional override for Motif v3 candidate pool size ``K``.
        include_ddcl_mert_pooled: Pre-warm ``(N, 2, D)`` pre-pooled chart MERT
            arrays when True and ``audio_feature_type == "mert"``.
    """
    if not charts:
        return
    modes = (
        tuple(dataset_config.mirror_modes) if dataset_config.mirror_augment else (0,)
    )
    use_v3 = (
        bool(dataset_config.use_motif_input and dataset_config.motif_version >= 3)
        if include_motif_v3 is None
        else bool(include_motif_v3 and dataset_config.use_motif_input)
    )
    eff_v3_k = (
        int(motif_v3_top_k)
        if motif_v3_top_k is not None
        else int(dataset_config.motif_top_k or constants.DEFAULT_MOTIF_V3_TOP_K)
    )
    motif_k = eff_v3_k if use_v3 else dataset_config.active_motif_top_k

    groups_by_song: dict[str, list[SelectionChart]] = {}
    for chart in charts:
        groups_by_song.setdefault(chart.song_key, []).append(chart)
    song_groups = list(groups_by_song.values())

    def _warm_song_group(group: list[SelectionChart]) -> None:
        for chart in group:
            for mode in modes:
                chart.get_mirrored_arrow_codes(mode)
            if dataset_config.use_mert_accent_input:
                chart.get_mert_accent_features(radius=dataset_config.audio_radius)
            if dataset_config.use_sustain_to_next_input:
                chart.get_sustain_to_next_features(radius=dataset_config.audio_radius)
            if dataset_config.use_motif_input:
                chart.get_motif_index(
                    min_lag_beats=dataset_config.motif_min_lag_beats,
                    min_sim=dataset_config.motif_min_sim,
                    top_k=motif_k,
                    fallback_min_lag_beats=(
                        dataset_config.active_motif_fallback_min_lag_beats
                    ),
                )
            if (
                include_ddcl_mert_pooled
                and dataset_config.audio_feature_type == constants.AUDIO_TYPE_MERT
            ):
                chart.get_ddcl_mert_pooled(radius=dataset_config.audio_radius)

    if int(num_workers) > 0:
        eff_workers = int(num_workers)
    else:
        eff_workers = min(
            8,
            max(1, os.cpu_count() or 1),
            max(1, int(dataset_config.lazy_audio_cache_size) // 4),
        )
    eff_workers = min(eff_workers, len(song_groups))
    if eff_workers > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=eff_workers) as pool:
            list(pool.map(_warm_song_group, song_groups))
    else:
        for grp in song_groups:
            _warm_song_group(grp)

    total_steps = sum(c.n_steps for c in charts)
    cap_bytes = max(0, int(max_aux_cache_bytes))
    bytes_per_mode = total_steps * dataset_config.aux_dim * 4
    if bytes_per_mode * len(modes) <= cap_bytes:
        warm_modes = modes
    elif bytes_per_mode <= cap_bytes:
        warm_modes = (0,)
    else:
        warm_modes = ()

    v3_warm_modes: tuple[int, ...] = ()
    if use_v3:
        cand_dim = config.effective_motif_v3_cand_dim(dataset_config)
        cand_slots = eff_v3_k + (
            constants.MOTIF_V3_PREV_CONT_SLOTS
            if dataset_config.use_motif_v3_prev_cont
            else 0
        )
        v3_bytes_per_mode = total_steps * cand_slots * (cand_dim * 4 + 4 * 8 + 1)
        if max_v3_cache_bytes is not None:
            v3_cap = max(0, int(max_v3_cache_bytes))
        elif cap_bytes > 0:
            v3_cap = max(cap_bytes * 2, 1_536 * 1024 * 1024)
        else:
            v3_cap = 0
        if v3_bytes_per_mode * len(modes) <= v3_cap:
            v3_warm_modes = modes
        elif v3_bytes_per_mode <= v3_cap:
            v3_warm_modes = (0,)

    for chart in charts:
        for mode in warm_modes:
            build_aux_features(chart, dataset_config, mirror_mode=mode)
        for mode in v3_warm_modes:
            chart.get_motif_v3_candidates(
                dataset_config,
                mirror_mode=mode,
                top_k=eff_v3_k,
            )


def sample_sequence_batch(
    charts: Sequence[SelectionChart],
    dataset_config: config.SelectionDatasetConfig,
    rng: np.random.Generator,
    *,
    batch_size: int | None = None,
    chart_weights: np.ndarray | None = None,
    include_step_audio: bool = True,
    pool_step_mert: bool = False,
    teacher_bundle: TeacherKdBundle | None = None,
    include_motif_v3: bool | None = None,
    motif_v3_top_k: int | None = None,
) -> dict[str, np.ndarray]:
    """Sample a causal sequence mini-batch for DDC LSTM or ITGPT Transformer.

    Each sampled window covers up to ``context_len`` contiguous placed steps
    from a chart, with optional 4-way panel mirror augmentation applied
    consistently to previous tokens, targets, hold-state aux features, and
    optional offline teacher distributions.

    Args:
        charts: Training charts.
        dataset_config: Dataset config specifying ``context_len`` and audio.
        rng: NumPy random generator.
        batch_size: Optional override for ``dataset_config.batch_size``.
        chart_weights: Optional sampling probabilities over ``charts``.
        include_step_audio: When False, skip gathering raw per-step audio
            windows (used by ``ddc_lstm``, which only consumes ``aux`` even when
            MERT is loaded to compute motif/accent aux features).
        pool_step_mert: When True and ``audio_feature_type == "mert"``, gather
            pre-pooled ``(B, L, 2, D)`` pre/post onset MERT means instead of full
            ``(B, L, W, D)`` windows.
        teacher_bundle: Optional offline teacher KD bundle for distillation.
        include_motif_v3: Include Motif v3 all-candidate tensors when True
            (defaults to ``use_motif_input and motif_version >= 3`` when ``None``).
        motif_v3_top_k: Optional override for Motif v3 candidate pool size ``K``.

    Returns:
        Dictionary with ``prev_tokens`` ``(B, L)``, ``aux`` ``(B, L, A)``,
        ``targets`` ``(B, L)``, ``valid_mask`` ``(B, L)``, optional
        ``step_audio`` ``(B, L, W, ...)``, optional ``teacher_probs``
        ``(B, L, 256)``, and optional ``motif_cand_*`` tensors.
    """
    bs = int(batch_size or dataset_config.batch_size)
    ctx = int(dataset_config.context_len)
    n_charts = len(charts)
    indices = rng.choice(n_charts, size=bs, replace=True, p=chart_weights)

    prev_tokens = np.empty((bs, ctx), dtype=np.int64)
    targets = np.empty((bs, ctx), dtype=np.int64)
    aux = np.empty((bs, ctx, dataset_config.aux_dim), dtype=np.float32)
    valid_mask = np.empty((bs, ctx), dtype=np.bool_)
    teacher_probs = (
        np.empty((bs, ctx, constants.N_ARROW_CLASSES), dtype=np.float32)
        if teacher_bundle is not None
        else None
    )

    use_v3 = (
        bool(dataset_config.use_motif_input and dataset_config.motif_version >= 3)
        if include_motif_v3 is None
        else bool(include_motif_v3 and dataset_config.use_motif_input)
    )
    eff_v3_k = (
        int(motif_v3_top_k)
        if motif_v3_top_k is not None
        else int(dataset_config.motif_top_k or constants.DEFAULT_MOTIF_V3_TOP_K)
    )
    cand_slots = eff_v3_k + (
        constants.MOTIF_V3_PREV_CONT_SLOTS
        if (use_v3 and dataset_config.use_motif_v3_prev_cont)
        else 0
    )
    cand_dim = config.effective_motif_v3_cand_dim(dataset_config)
    cand_feats_batch = (
        np.empty((bs, ctx, cand_slots, cand_dim), dtype=np.float32) if use_v3 else None
    )
    cand_targets_batch = (
        np.empty((bs, ctx, cand_slots, 4), dtype=np.int64) if use_v3 else None
    )
    cand_valid_batch = (
        np.empty((bs, ctx, cand_slots), dtype=np.bool_) if use_v3 else None
    )

    use_audio = bool(include_step_audio) and (
        dataset_config.audio_feature_type != constants.AUDIO_TYPE_NONE
    )
    step_audio_buf: np.ndarray | None = None

    for b_idx, c_idx in enumerate(indices):
        chart = charts[int(c_idx)]
        n = chart.n_steps
        mode = (
            int(rng.choice(dataset_config.mirror_modes))
            if dataset_config.mirror_augment
            else 0
        )
        codes = chart.get_mirrored_arrow_codes(mode)
        chart_aux = build_aux_features(chart, dataset_config, mirror_mode=mode)

        if n <= ctx:
            start = 0
            length = n
        else:
            start = int(rng.integers(0, n - ctx + 1))
            length = ctx

        end = start + length
        targets[b_idx, :length] = codes[start:end]
        if start == 0:
            prev_tokens[b_idx, 0] = constants.START_TOKEN_ID
            if length > 1:
                prev_tokens[b_idx, 1:length] = codes[0 : length - 1]
        else:
            prev_tokens[b_idx, :length] = codes[start - 1 : end - 1]

        aux[b_idx, :length] = chart_aux[start:end]
        valid_mask[b_idx, :length] = True

        if length < ctx:
            prev_tokens[b_idx, length:] = constants.BLANK_TOKEN_ID
            targets[b_idx, length:] = -100
            aux[b_idx, length:] = 0.0
            valid_mask[b_idx, length:] = False

        if teacher_probs is not None and teacher_bundle is not None:
            kd_entry = teacher_bundle.get(chart.song_key, chart.difficulty)
            if kd_entry is not None:
                teacher_probs[b_idx, :length] = slice_teacher_probs(
                    kd_entry, start, end, mirror_mode=mode
                )
                if length < ctx:
                    teacher_probs[b_idx, length:] = 0.0
            else:
                teacher_probs[b_idx] = 0.0
        if (
            use_v3
            and cand_feats_batch is not None
            and cand_targets_batch is not None
            and cand_valid_batch is not None
        ):
            cf, ct, cv = chart.get_motif_v3_candidates(
                dataset_config,
                mirror_mode=mode,
                top_k=eff_v3_k,
            )
            cand_feats_batch[b_idx, :length] = cf[start:end]
            cand_targets_batch[b_idx, :length] = ct[start:end]
            cand_valid_batch[b_idx, :length] = cv[start:end]
            if length < ctx:
                cand_feats_batch[b_idx, length:] = 0.0
                cand_targets_batch[b_idx, length:] = 0
                cand_valid_batch[b_idx, length:] = False

        if use_audio:
            if (
                pool_step_mert
                and dataset_config.audio_feature_type == constants.AUDIO_TYPE_MERT
            ):
                step_aud = chart.get_ddcl_mert_pooled(
                    radius=dataset_config.audio_radius
                )[start:end]
            else:
                song_audio = chart.load_song_audio()
                assert song_audio is not None
                step_aud = gather_step_audio_windows(
                    song_audio,
                    chart.times_sec[start:end],
                    radius=dataset_config.audio_radius,
                )
            if step_audio_buf is None:
                step_audio_buf = np.empty(
                    (bs, ctx, *step_aud.shape[1:]), dtype=step_aud.dtype
                )
            assert step_audio_buf is not None
            step_audio_buf[b_idx, :length] = step_aud
            if length < ctx:
                step_audio_buf[b_idx, length:] = 0

    batch: dict[str, np.ndarray] = {
        "prev_tokens": prev_tokens,
        "aux": aux,
        "targets": targets,
        "valid_mask": valid_mask,
    }
    if step_audio_buf is not None:
        batch["step_audio"] = step_audio_buf
    if teacher_probs is not None:
        batch["teacher_probs"] = teacher_probs
    if (
        use_v3
        and cand_feats_batch is not None
        and cand_targets_batch is not None
        and cand_valid_batch is not None
    ):
        batch["motif_cand_feats"] = cand_feats_batch
        batch["motif_cand_targets"] = cand_targets_batch
        batch["motif_cand_valid"] = cand_valid_batch
    return batch


def _fill_ddcl_future_rhythm(
    chart: SelectionChart,
    idx_arr: np.ndarray,
    k_steps: int,
    out: np.ndarray,
) -> None:
    """Fill ``out`` ``(M, K, 3)`` with reversed future rhythm scalars for ``idx_arr``."""
    m = int(idx_arr.shape[0])
    if m == 0:
        return
    n = chart.n_steps
    if m == 1:
        t = int(idx_arr[0])
        f_end = min(n - 1, t + k_steps - 1)
        f_len = f_end - t + 1
        dst_start = k_steps - f_len
        if dst_start > 0:
            out[0, :dst_start] = 0.0
        if f_len > 0:
            sl = slice(t, f_end + 1)
            out[0, dst_start:, 0] = chart.delta_beat_prev[sl][::-1]
            out[0, dst_start:, 1] = chart.delta_beat_next[sl][::-1]
            out[0, dst_start:, 2] = chart.beat_phase[sl][::-1]
        return

    all_rhythm = np.stack(
        [chart.delta_beat_prev, chart.delta_beat_next, chart.beat_phase],
        axis=-1,
    ).astype(np.float32, copy=False)
    f_offsets = np.arange(k_steps - 1, -1, -1, dtype=np.int64)[np.newaxis, :]
    f_grid = idx_arr[:, np.newaxis] + f_offsets
    if int(idx_arr.min()) >= 0 and int(idx_arr.max()) + k_steps - 1 < n:
        np.take(all_rhythm, f_grid, axis=0, out=out)
    else:
        f_valid = (f_grid >= 0) & (f_grid < n)
        f_clipped = np.clip(f_grid, 0, max(0, n - 1))
        np.take(all_rhythm, f_clipped, axis=0, out=out)
        if not np.all(f_valid):
            out[~f_valid] = 0.0


def build_ddcl_future_rhythm(
    chart: SelectionChart,
    step_indices: np.ndarray,
    k_steps: int,
) -> np.ndarray:
    """Build ``(M, K, 3)`` future placement-known rhythm scalars for DDCL.

    For each target step ``t`` in ``step_indices``, populates ``K`` steps
    ``[t + K - 1 .. t]`` (reverse order so index ``-1`` aligns with step ``t``,
    matching ``future_audio``) with ``[delta_beat_prev, delta_beat_next,
    beat_phase]`` and zero-padding past the chart end.

    Args:
        chart: Source chart.
        step_indices: 1D array of target step positions ``t`` in ``[0, N)``.
        k_steps: Number of future lookahead steps ``K``.

    Returns:
        Float32 array of shape ``(len(step_indices), k_steps, 3)``.
    """
    idx_arr = np.asarray(step_indices, dtype=np.int64).reshape(-1)
    m = int(idx_arr.shape[0])
    k = int(k_steps)
    out = np.empty((m, k, constants.DDCL_FUTURE_RHYTHM_DIM), dtype=np.float32)
    _fill_ddcl_future_rhythm(chart, idx_arr, k, out)
    return out


def _resolve_ddcl_v3_meta(
    dataset_config: config.SelectionDatasetConfig,
    include_motif_v3: bool | None,
    motif_v3_top_k: int | None,
) -> tuple[bool, int, int, int]:
    """Return ``(use_v3, eff_v3_k, cand_slots, cand_dim)`` for DDCL batches."""
    use_v3 = (
        bool(dataset_config.use_motif_input and dataset_config.motif_version >= 3)
        if include_motif_v3 is None
        else bool(include_motif_v3 and dataset_config.use_motif_input)
    )
    eff_v3_k = (
        int(motif_v3_top_k)
        if motif_v3_top_k is not None
        else int(dataset_config.motif_top_k or constants.DEFAULT_MOTIF_V3_TOP_K)
    )
    cand_slots = (
        eff_v3_k
        + (
            constants.MOTIF_V3_PREV_CONT_SLOTS
            if dataset_config.use_motif_v3_prev_cont
            else 0
        )
        if use_v3
        else 0
    )
    cand_dim = (
        config.effective_motif_v3_cand_dim(dataset_config)
        if use_v3
        else constants.MOTIF_V3_CAND_DIM
    )
    return use_v3, eff_v3_k, cand_slots, cand_dim


def _sample_ddcl_grouped_indices(
    charts: Sequence[SelectionChart],
    batch_size: int,
    steps_per_chart: int,
    rng: np.random.Generator,
    chart_weights: np.ndarray | None,
) -> dict[int, list[int]]:
    """Sample target step anchors grouped by chart index."""
    bs = int(batch_size)
    k_per = max(1, int(steps_per_chart))
    grouped: dict[int, list[int]] = {}
    if k_per == 1:
        chart_ids = rng.choice(len(charts), size=bs, replace=True, p=chart_weights)
        for cid in chart_ids:
            cid_i = int(cid)
            t = int(rng.integers(0, charts[cid_i].n_steps))
            grouped.setdefault(cid_i, []).append(t)
        return grouped
    n_draws = (bs + k_per - 1) // k_per
    chart_ids = rng.choice(len(charts), size=n_draws, replace=True, p=chart_weights)
    rem = bs
    for cid in chart_ids:
        cid_i = int(cid)
        take = min(k_per, rem)
        steps_arr = rng.integers(0, charts[cid_i].n_steps, size=take)
        grouped.setdefault(cid_i, []).extend(int(s) for s in steps_arr)
        rem -= take
    return grouped


def _fill_ddcl_history_ctx(
    chart: SelectionChart,
    idx_arr: np.ndarray,
    dataset_config: config.SelectionDatasetConfig,
    prev_dst: np.ndarray,
    aux_dst: np.ndarray,
    *,
    mirror_mode: int,
    audio_corruption: str,
    corruption_seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Populate ``(M, ctx)`` ``prev_dst`` and ``(M, ctx, aux_dim)`` ``aux_dst``."""
    m = int(idx_arr.shape[0])
    ctx = int(dataset_config.context_len)
    codes = chart.get_mirrored_arrow_codes(mirror_mode)
    chart_aux = build_aux_features(
        chart,
        dataset_config,
        mirror_mode=mirror_mode,
        audio_corruption=audio_corruption,
        corruption_seed=corruption_seed,
    )
    if m == 0:
        return codes, chart_aux
    if m == 1:
        t = int(idx_arr[0])
        src_start = max(0, t - ctx + 1)
        length = t - src_start + 1
        dst_start = ctx - length
        if dst_start > 0:
            prev_dst[0, :dst_start] = constants.BLANK_TOKEN_ID
            aux_dst[0, :dst_start] = 0.0
        if src_start == 0:
            prev_dst[0, dst_start] = constants.START_TOKEN_ID
            if length > 1:
                prev_dst[0, dst_start + 1 :] = codes[0:t]
        else:
            prev_dst[0, dst_start:] = codes[src_start - 1 : t]
        aux_dst[0, dst_start:] = chart_aux[src_start : t + 1]
    else:
        prev_seq = chart.get_mirrored_prev_tokens(mirror_mode)
        h_offsets = np.arange(-ctx + 1, 1, dtype=np.int64)[np.newaxis, :]
        h_grid = idx_arr[:, np.newaxis] + h_offsets
        if int(idx_arr.min()) >= ctx - 1:
            np.take(prev_seq, h_grid, axis=0, out=prev_dst)
            np.take(chart_aux, h_grid, axis=0, out=aux_dst)
        else:
            h_valid = h_grid >= 0
            h_clipped = np.maximum(h_grid, 0)
            np.take(prev_seq, h_clipped, axis=0, out=prev_dst)
            np.take(chart_aux, h_clipped, axis=0, out=aux_dst)
            if not np.all(h_valid):
                prev_dst[~h_valid] = constants.BLANK_TOKEN_ID
                aux_dst[~h_valid] = 0.0
    return codes, chart_aux


def _prepare_ddcl_chart_audio(
    chart: SelectionChart,
    idx_arr: np.ndarray,
    dataset_config: config.SelectionDatasetConfig,
    k_steps: int,
    *,
    pool_ddcl_mert: bool,
    audio_corruption: str,
    corruption_seed: int,
    extra_past_steps: int = 0,
) -> tuple[
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    tuple[int, ...],
    np.dtype[Any],
]:
    """Load chart step audio (full array or sparse needed slice) for DDCL fill."""
    m = int(idx_arr.shape[0])
    n = chart.n_steps
    use_pooled_mert = bool(
        pool_ddcl_mert
        and dataset_config.audio_feature_type == constants.AUDIO_TYPE_MERT
    )
    if use_pooled_mert:
        all_step_audio = chart.get_ddcl_mert_pooled(
            radius=dataset_config.audio_radius,
            audio_corruption=audio_corruption,
            corruption_seed=corruption_seed,
        )
        return (
            all_step_audio,
            None,
            None,
            all_step_audio.shape[1:],
            all_step_audio.dtype,
        )
    song_audio = chart.load_song_audio()
    assert song_audio is not None
    if audio_corruption == constants.GROUNDING_NONE:
        if m == 0:
            needed_sorted = np.empty((0,), dtype=np.int64)
        elif m == 1:
            t = int(idx_arr[0])
            lo = max(0, t - k_steps + 1 - extra_past_steps)
            hi = min(n - 1, t + k_steps - 1)
            needed_sorted = np.arange(lo, hi + 1, dtype=np.int64)
        else:
            needed_set: set[int] = set()
            for t_pos in idx_arr:
                t = int(t_pos)
                lo = max(0, t - k_steps + 1 - extra_past_steps)
                hi = min(n - 1, t + k_steps - 1)
                needed_set.update(range(lo, hi + 1))
            needed_sorted = np.asarray(sorted(needed_set), dtype=np.int64)
        gathered = gather_step_audio_windows(
            song_audio,
            chart.times_sec[needed_sorted],
            radius=dataset_config.audio_radius,
        )
        return None, needed_sorted, gathered, gathered.shape[1:], gathered.dtype
    all_step_audio = gather_step_audio_windows(
        song_audio,
        chart.times_sec,
        radius=dataset_config.audio_radius,
    )
    all_step_audio = corrupt_step_audio(
        all_step_audio, audio_corruption, seed=corruption_seed
    )
    return all_step_audio, None, None, all_step_audio.shape[1:], all_step_audio.dtype


def _fill_ddcl_step_examples(
    chart: SelectionChart,
    idx_arr: np.ndarray,
    dataset_config: config.SelectionDatasetConfig,
    *,
    out_bufs: dict[str, np.ndarray],
    offset: int,
    total_rows: int,
    mirror_mode: int = 0,
    audio_corruption: str = constants.GROUNDING_NONE,
    corruption_seed: int = 0,
    include_future_rhythm: bool = False,
    teacher_bundle: TeacherKdBundle | None = None,
    use_v3: bool = False,
    eff_v3_k: int = constants.DEFAULT_MOTIF_V3_TOP_K,
    cand_slots: int = 0,
    cand_dim: int = constants.MOTIF_V3_CAND_DIM,
    pool_ddcl_mert: bool = True,
    mtp_horizons: int = 0,
) -> None:
    """Populate DDCL step-selection tensors directly into ``out_bufs[offset:offset+M]``."""
    m = int(idx_arr.shape[0])
    ctx = int(dataset_config.context_len)
    k_steps = int(dataset_config.ddcl_audio_steps)
    n = chart.n_steps
    row_end = offset + m
    eff_mtp = max(0, int(mtp_horizons))

    if "prev_tokens" not in out_bufs:
        out_bufs["prev_tokens"] = np.empty((total_rows, ctx), dtype=np.int64)
        out_bufs["aux"] = np.empty(
            (total_rows, ctx, dataset_config.aux_dim), dtype=np.float32
        )
        out_bufs["targets"] = np.empty((total_rows,), dtype=np.int64)
    if eff_mtp > 0 and "future_targets" not in out_bufs:
        out_bufs["future_targets"] = np.full(
            (total_rows, eff_mtp), -100, dtype=np.int64
        )
    prev_dst = out_bufs["prev_tokens"][offset:row_end]
    aux_dst = out_bufs["aux"][offset:row_end]
    targets_dst = out_bufs["targets"][offset:row_end]

    codes, _ = _fill_ddcl_history_ctx(
        chart,
        idx_arr,
        dataset_config,
        prev_dst,
        aux_dst,
        mirror_mode=mirror_mode,
        audio_corruption=audio_corruption,
        corruption_seed=corruption_seed,
    )
    if m > 0:
        targets_dst[:] = codes[idx_arr]
        if eff_mtp > 0:
            ft_dst = out_bufs["future_targets"][offset:row_end]
            last_idx = max(0, n - 1)
            for k_off in range(1, eff_mtp + 1):
                pos = idx_arr + k_off
                ft_dst[:, k_off - 1] = np.where(
                    pos < n, codes[np.minimum(pos, last_idx)], -100
                )

    if dataset_config.audio_feature_type != constants.AUDIO_TYPE_NONE:
        all_step_audio, needed_sorted, gathered, tail_shape, aud_dtype = (
            _prepare_ddcl_chart_audio(
                chart,
                idx_arr,
                dataset_config,
                k_steps,
                pool_ddcl_mert=pool_ddcl_mert,
                audio_corruption=audio_corruption,
                corruption_seed=corruption_seed,
            )
        )

        if "past_audio" not in out_bufs:
            out_bufs["past_audio"] = np.empty(
                (total_rows, k_steps, *tail_shape), dtype=aud_dtype
            )
            out_bufs["future_audio"] = np.empty(
                (total_rows, k_steps, *tail_shape), dtype=aud_dtype
            )
        past_dst = out_bufs["past_audio"][offset:row_end]
        future_dst = out_bufs["future_audio"][offset:row_end]

        if m > 0:
            if all_step_audio is not None:
                if m == 1:
                    t = int(idx_arr[0])
                    p_start = max(0, t - k_steps + 1)
                    p_len = t - p_start + 1
                    p_dst = k_steps - p_len
                    if p_dst > 0:
                        past_dst[0, :p_dst] = 0
                    past_dst[0, p_dst:] = all_step_audio[p_start : t + 1]

                    f_end = min(n - 1, t + k_steps - 1)
                    f_len = f_end - t + 1
                    f_dst = k_steps - f_len
                    if f_dst > 0:
                        future_dst[0, :f_dst] = 0
                    future_dst[0, f_dst:] = all_step_audio[t : f_end + 1][::-1]
                else:
                    p_grid = (
                        idx_arr[:, np.newaxis]
                        + np.arange(-k_steps + 1, 1, dtype=np.int64)[np.newaxis, :]
                    )
                    if int(idx_arr.min()) >= k_steps - 1 and int(idx_arr.max()) < n:
                        np.take(all_step_audio, p_grid, axis=0, out=past_dst)
                    else:
                        p_valid = (p_grid >= 0) & (p_grid < n)
                        p_clipped = np.clip(p_grid, 0, max(0, n - 1))
                        np.take(all_step_audio, p_clipped, axis=0, out=past_dst)
                        if not np.all(p_valid):
                            past_dst[~p_valid] = 0

                    f_grid = (
                        idx_arr[:, np.newaxis]
                        + np.arange(k_steps - 1, -1, -1, dtype=np.int64)[np.newaxis, :]
                    )
                    if int(idx_arr.min()) >= 0 and int(idx_arr.max()) + k_steps - 1 < n:
                        np.take(all_step_audio, f_grid, axis=0, out=future_dst)
                    else:
                        f_valid = (f_grid >= 0) & (f_grid < n)
                        f_clipped = np.clip(f_grid, 0, max(0, n - 1))
                        np.take(all_step_audio, f_clipped, axis=0, out=future_dst)
                        if not np.all(f_valid):
                            future_dst[~f_valid] = 0
            elif m == 1:
                assert gathered is not None
                t = int(idx_arr[0])
                p_start = max(0, t - k_steps + 1)
                p_len = t - p_start + 1
                p_dst = k_steps - p_len
                if p_dst > 0:
                    past_dst[0, :p_dst] = 0
                past_dst[0, p_dst:] = gathered[:p_len]

                f_end = min(n - 1, t + k_steps - 1)
                f_len = f_end - t + 1
                f_dst = k_steps - f_len
                if f_dst > 0:
                    future_dst[0, :f_dst] = 0
                rel_t = t - p_start
                future_dst[0, f_dst:] = gathered[rel_t : rel_t + f_len][::-1]
            else:
                assert gathered is not None and needed_sorted is not None
                past_dst.fill(0)
                future_dst.fill(0)
                pos_map = {int(s): i for i, s in enumerate(needed_sorted)}
                for row_i, t_pos in enumerate(idx_arr):
                    t = int(t_pos)
                    p_start = max(0, t - k_steps + 1)
                    p_len = t - p_start + 1
                    p_idx = [pos_map[s] for s in range(p_start, t + 1)]
                    past_dst[row_i, k_steps - p_len :] = gathered[p_idx]

                    f_end = min(n - 1, t + k_steps - 1)
                    f_len = f_end - t + 1
                    f_idx = [pos_map[s] for s in range(f_end, t - 1, -1)]
                    future_dst[row_i, k_steps - f_len :] = gathered[f_idx]

    if include_future_rhythm:
        if "future_rhythm" not in out_bufs:
            out_bufs["future_rhythm"] = np.empty(
                (total_rows, k_steps, constants.DDCL_FUTURE_RHYTHM_DIM),
                dtype=np.float32,
            )
        _fill_ddcl_future_rhythm(
            chart, idx_arr, k_steps, out_bufs["future_rhythm"][offset:row_end]
        )

    if teacher_bundle is not None:
        if "teacher_probs" not in out_bufs:
            out_bufs["teacher_probs"] = np.empty(
                (total_rows, constants.N_ARROW_CLASSES), dtype=np.float32
            )
        tp_dst = out_bufs["teacher_probs"][offset:row_end]
        if m > 0:
            kd_entry = teacher_bundle.get(chart.song_key, chart.difficulty)
            if kd_entry is not None:
                tp_dst[:] = gather_teacher_probs(
                    kd_entry, idx_arr, mirror_mode=mirror_mode
                )
            else:
                tp_dst.fill(0.0)

    if use_v3:
        if "motif_cand_feats" not in out_bufs:
            out_bufs["motif_cand_feats"] = np.empty(
                (total_rows, cand_slots, cand_dim), dtype=np.float32
            )
            out_bufs["motif_cand_targets"] = np.empty(
                (total_rows, cand_slots, 4), dtype=np.int64
            )
            out_bufs["motif_cand_valid"] = np.empty(
                (total_rows, cand_slots), dtype=np.bool_
            )
        if m > 0:
            cf, ct, cv = chart.get_motif_v3_candidates(
                dataset_config,
                mirror_mode=mirror_mode,
                top_k=eff_v3_k,
                audio_corruption=audio_corruption,
                corruption_seed=corruption_seed,
            )
            cf_dst = out_bufs["motif_cand_feats"][offset:row_end]
            ct_dst = out_bufs["motif_cand_targets"][offset:row_end]
            cv_dst = out_bufs["motif_cand_valid"][offset:row_end]
            if m == 1:
                t = int(idx_arr[0])
                cf_dst[0] = cf[t]
                ct_dst[0] = ct[t]
                cv_dst[0] = cv[t]
            else:
                np.take(cf, idx_arr, axis=0, out=cf_dst)
                np.take(ct, idx_arr, axis=0, out=ct_dst)
                np.take(cv, idx_arr, axis=0, out=cv_dst)


def _fill_ddcl_multi_target_examples(
    chart: SelectionChart,
    idx_arr: np.ndarray,
    dataset_config: config.SelectionDatasetConfig,
    *,
    out_bufs: dict[str, np.ndarray],
    offset: int,
    total_rows: int,
    k_tgt: int,
    mirror_mode: int = 0,
    audio_corruption: str = constants.GROUNDING_NONE,
    corruption_seed: int = 0,
    include_future_rhythm: bool = False,
    teacher_bundle: TeacherKdBundle | None = None,
    use_v3: bool = False,
    eff_v3_k: int = constants.DEFAULT_MOTIF_V3_TOP_K,
    cand_slots: int = 0,
    cand_dim: int = constants.MOTIF_V3_CAND_DIM,
    pool_ddcl_mert: bool = True,
    mtp_horizons: int = 0,
) -> None:
    """Populate trailing-``K`` multi-target DDCL tensors into ``out_bufs[offset:offset+M]``."""
    m = int(idx_arr.shape[0])
    ctx = int(dataset_config.context_len)
    k_steps = int(dataset_config.ddcl_audio_steps)
    n = chart.n_steps
    row_end = offset + m
    eff_mtp = max(0, int(mtp_horizons))

    if "prev_tokens" not in out_bufs:
        out_bufs["prev_tokens"] = np.empty((total_rows, ctx), dtype=np.int64)
        out_bufs["aux"] = np.empty(
            (total_rows, ctx, dataset_config.aux_dim), dtype=np.float32
        )
        out_bufs["targets"] = np.full((total_rows, k_tgt), -100, dtype=np.int64)
    if eff_mtp > 0 and "future_targets" not in out_bufs:
        out_bufs["future_targets"] = np.full(
            (total_rows, k_tgt, eff_mtp), -100, dtype=np.int64
        )
    prev_dst = out_bufs["prev_tokens"][offset:row_end]
    aux_dst = out_bufs["aux"][offset:row_end]
    targets_dst = out_bufs["targets"][offset:row_end]

    codes, _ = _fill_ddcl_history_ctx(
        chart,
        idx_arr,
        dataset_config,
        prev_dst,
        aux_dst,
        mirror_mode=mirror_mode,
        audio_corruption=audio_corruption,
        corruption_seed=corruption_seed,
    )
    t_grid = (
        idx_arr[:, np.newaxis] + np.arange(-k_tgt + 1, 1, dtype=np.int64)[np.newaxis, :]
    )
    t_valid = t_grid >= 0
    t_clipped = np.clip(t_grid, 0, max(0, n - 1))
    all_t_valid = bool(m == 0 or np.all(t_valid))

    if m > 0:
        targets_dst[:] = np.where(t_valid, codes[t_clipped], -100)
        if eff_mtp > 0:
            ft_dst = out_bufs["future_targets"][offset:row_end]
            last_idx = max(0, n - 1)
            for k_off in range(1, eff_mtp + 1):
                pos = t_grid + k_off
                ft_dst[:, :, k_off - 1] = np.where(
                    t_valid & (pos < n),
                    codes[np.clip(pos, 0, last_idx)],
                    -100,
                )

    if dataset_config.audio_feature_type != constants.AUDIO_TYPE_NONE:
        all_step_audio, needed_sorted, gathered, tail_shape, aud_dtype = (
            _prepare_ddcl_chart_audio(
                chart,
                idx_arr,
                dataset_config,
                k_steps,
                pool_ddcl_mert=pool_ddcl_mert,
                audio_corruption=audio_corruption,
                corruption_seed=corruption_seed,
                extra_past_steps=max(0, k_tgt - 1),
            )
        )
        if "past_audio" not in out_bufs:
            out_bufs["past_audio"] = np.empty(
                (total_rows, k_tgt, k_steps, *tail_shape), dtype=aud_dtype
            )
            out_bufs["future_audio"] = np.empty(
                (total_rows, k_tgt, k_steps, *tail_shape), dtype=aud_dtype
            )
        past_dst = out_bufs["past_audio"][offset:row_end]
        future_dst = out_bufs["future_audio"][offset:row_end]

        if m > 0:
            p_grid = (
                t_grid[:, :, np.newaxis]
                + np.arange(-k_steps + 1, 1, dtype=np.int64)[np.newaxis, np.newaxis, :]
            )
            f_grid = (
                t_grid[:, :, np.newaxis]
                + np.arange(k_steps - 1, -1, -1, dtype=np.int64)[
                    np.newaxis, np.newaxis, :
                ]
            )
            p_valid = t_valid[:, :, np.newaxis] & (p_grid >= 0) & (p_grid < n)
            f_valid = t_valid[:, :, np.newaxis] & (f_grid >= 0) & (f_grid < n)
            if all_step_audio is not None:
                np.take(
                    all_step_audio,
                    np.clip(p_grid, 0, max(0, n - 1)),
                    axis=0,
                    out=past_dst,
                )
                np.take(
                    all_step_audio,
                    np.clip(f_grid, 0, max(0, n - 1)),
                    axis=0,
                    out=future_dst,
                )
            else:
                assert gathered is not None and needed_sorted is not None
                fallback_idx = int(needed_sorted[0])
                p_gidx = np.searchsorted(
                    needed_sorted, np.where(p_valid, p_grid, fallback_idx)
                )
                f_gidx = np.searchsorted(
                    needed_sorted, np.where(f_valid, f_grid, fallback_idx)
                )
                np.take(gathered, p_gidx, axis=0, out=past_dst)
                np.take(gathered, f_gidx, axis=0, out=future_dst)
            if not np.all(p_valid):
                past_dst[~p_valid] = 0
            if not np.all(f_valid):
                future_dst[~f_valid] = 0

    if include_future_rhythm:
        if "future_rhythm" not in out_bufs:
            out_bufs["future_rhythm"] = np.empty(
                (total_rows, k_tgt, k_steps, constants.DDCL_FUTURE_RHYTHM_DIM),
                dtype=np.float32,
            )
        fr_dst = out_bufs["future_rhythm"][offset:row_end]
        if m > 0:
            _fill_ddcl_future_rhythm(
                chart,
                t_clipped.reshape(-1),
                k_steps,
                fr_dst.reshape(m * k_tgt, k_steps, constants.DDCL_FUTURE_RHYTHM_DIM),
            )
            if not all_t_valid:
                fr_dst[~t_valid] = 0.0

    if teacher_bundle is not None:
        if "teacher_probs" not in out_bufs:
            out_bufs["teacher_probs"] = np.empty(
                (total_rows, k_tgt, constants.N_ARROW_CLASSES), dtype=np.float32
            )
        tp_dst = out_bufs["teacher_probs"][offset:row_end]
        if m > 0:
            kd_entry = teacher_bundle.get(chart.song_key, chart.difficulty)
            if kd_entry is not None:
                tp_dst[:] = gather_teacher_probs(
                    kd_entry, t_clipped.reshape(-1), mirror_mode=mirror_mode
                ).reshape(m, k_tgt, constants.N_ARROW_CLASSES)
                if not all_t_valid:
                    tp_dst[~t_valid] = 0.0
            else:
                tp_dst.fill(0.0)

    if use_v3:
        if "motif_cand_feats" not in out_bufs:
            out_bufs["motif_cand_feats"] = np.empty(
                (total_rows, k_tgt, cand_slots, cand_dim), dtype=np.float32
            )
            out_bufs["motif_cand_targets"] = np.empty(
                (total_rows, k_tgt, cand_slots, 4), dtype=np.int64
            )
            out_bufs["motif_cand_valid"] = np.empty(
                (total_rows, k_tgt, cand_slots), dtype=np.bool_
            )
        if m > 0:
            cf, ct, cv = chart.get_motif_v3_candidates(
                dataset_config,
                mirror_mode=mirror_mode,
                top_k=eff_v3_k,
                audio_corruption=audio_corruption,
                corruption_seed=corruption_seed,
            )
            cf_dst = out_bufs["motif_cand_feats"][offset:row_end]
            ct_dst = out_bufs["motif_cand_targets"][offset:row_end]
            cv_dst = out_bufs["motif_cand_valid"][offset:row_end]
            np.take(cf, t_clipped, axis=0, out=cf_dst)
            np.take(ct, t_clipped, axis=0, out=ct_dst)
            np.take(cv, t_clipped, axis=0, out=cv_dst)
            if not all_t_valid:
                cf_dst[~t_valid] = 0.0
                ct_dst[~t_valid] = 0
                cv_dst[~t_valid] = False


def build_ddcl_step_examples(
    chart: SelectionChart,
    step_indices: np.ndarray,
    dataset_config: config.SelectionDatasetConfig,
    *,
    mirror_mode: int = 0,
    audio_corruption: str = constants.GROUNDING_NONE,
    corruption_seed: int = 0,
    include_future_rhythm: bool = False,
    teacher_bundle: TeacherKdBundle | None = None,
    include_motif_v3: bool | None = None,
    motif_v3_top_k: int | None = None,
    pool_ddcl_mert: bool = True,
    mtp_horizons: int = 0,
) -> dict[str, np.ndarray]:
    """Build DDCL single-step examples for specified ``step_indices`` in one chart.

    Each target step ``t`` receives:
      - ``prev_tokens`` ``(M, ctx)``: last ``ctx`` (64) placed steps ending at
        ``t - 1``, left-padded with ``BLANK_TOKEN_ID`` and ``START_TOKEN_ID``
        just before step 0.
      - ``aux`` ``(M, ctx, aux_dim)``: matching per-step aux aligned with each
        history position's predicted step ``t - ctx + 1 .. t``.
      - ``past_audio`` ``(M, K, win, ...)``: ``K`` (8) step audio windows ending
        at step ``t`` (``[t - K + 1 .. t]``), zero-padded before step 0 (when
        ``pool_ddcl_mert=True`` and ``audio_feature_type="mert"``, ``win=2``
        holds ``[pre_mean, post_mean]``).
      - ``future_audio`` ``(M, K, win, ...)``: ``K`` (8) step audio windows in
        reverse order ending at step ``t`` (``[t + K - 1 .. t]``), zero-padded
        past the end of the chart.
      - ``future_rhythm`` ``(M, K, 3)`` (when ``include_future_rhythm=True``):
        future placement-known rhythm scalars ``[delta_beat_prev,
        delta_beat_next, beat_phase]`` for ``[t + K - 1 .. t]``.
      - ``motif_cand_*`` (when Motif v3 is enabled): target-step candidate
        features ``(M, K_m, 55)``, K4 targets ``(M, K_m, 4)``, and mask
        ``(M, K_m)``.
      - ``targets`` ``(M,)``: target arrow classes at ``step_indices``.
      - ``teacher_probs`` ``(M, 256)`` (when ``teacher_bundle`` is provided):
        mirrored teacher probability distributions at ``step_indices``.

    Args:
        chart: Source chart.
        step_indices: 1D array of target step positions ``t`` in ``[0, N)``.
        dataset_config: Dataset config.
        mirror_mode: Optional mirror symmetry applied to arrows and hold states.
        audio_corruption: Grounding corruption mode for chart step audio.
        corruption_seed: Seed for ``"shuffle"`` corruption.
        include_future_rhythm: Include ``future_rhythm`` ``(M, K, 3)`` tensor.
        teacher_bundle: Optional offline teacher KD bundle for distillation.
        include_motif_v3: Include Motif v3 candidate tensors (defaults to
            ``use_motif_input and motif_version >= 3`` when ``None``).
        motif_v3_top_k: Optional override for Motif v3 candidate pool size ``K``.
        pool_ddcl_mert: Pre-pool MERT windows to ``(2, D)`` pre/post onset
            means when True (default) and ``audio_feature_type == "mert"``.

    Returns:
        Dictionary of NumPy arrays ready for :class:`DdclSelectionModel`.
    """
    idx_arr = np.asarray(step_indices, dtype=np.int64).reshape(-1)
    m = int(idx_arr.shape[0])
    use_v3, eff_v3_k, cand_slots, cand_dim = _resolve_ddcl_v3_meta(
        dataset_config, include_motif_v3, motif_v3_top_k
    )
    out: dict[str, np.ndarray] = {}
    _fill_ddcl_step_examples(
        chart,
        idx_arr,
        dataset_config,
        out_bufs=out,
        offset=0,
        total_rows=m,
        mirror_mode=mirror_mode,
        audio_corruption=audio_corruption,
        corruption_seed=corruption_seed,
        include_future_rhythm=include_future_rhythm,
        teacher_bundle=teacher_bundle,
        use_v3=use_v3,
        eff_v3_k=eff_v3_k,
        cand_slots=cand_slots,
        cand_dim=cand_dim,
        pool_ddcl_mert=pool_ddcl_mert,
        mtp_horizons=mtp_horizons,
    )
    return out


def sample_ddcl_multi_target_batch(
    charts: Sequence[SelectionChart],
    dataset_config: config.SelectionDatasetConfig,
    rng: np.random.Generator,
    *,
    batch_size: int | None = None,
    chart_weights: np.ndarray | None = None,
    include_future_rhythm: bool = False,
    teacher_bundle: TeacherKdBundle | None = None,
    include_motif_v3: bool | None = None,
    motif_v3_top_k: int | None = None,
    pool_ddcl_mert: bool = True,
    mtp_horizons: int = 0,
    target_steps: int | None = None,
) -> dict[str, np.ndarray]:
    """Sample a trailing-``K`` multi-target DDCL mini-batch across charts.

    Draws ``B`` anchor steps ``t_end`` (optionally grouped by chart via
    ``ddcl_steps_per_chart``) and emits trailing target slices
    ``[t_end - K + 1 .. t_end]`` alongside the shared ``(B, ctx)`` causal
    history ending at ``t_end``. Slots with ``t_j < 0`` are masked with
    ``targets == -100`` (and ``future_targets == -100``) plus zeroed audio/aux/
    teacher/candidate tensors.

    Args:
        charts: Training charts.
        dataset_config: Dataset config.
        rng: NumPy random generator.
        batch_size: Number of sequence rows ``B`` per batch.
        chart_weights: Optional sampling probabilities over ``charts``.
        include_future_rhythm: Include ``future_rhythm`` ``(B, K, s, 3)``.
        teacher_bundle: Optional offline teacher KD bundle for distillation.
        include_motif_v3: Include Motif v3 candidate tensors.
        motif_v3_top_k: Optional override for Motif v3 candidate pool size.
        pool_ddcl_mert: Pre-pool MERT windows to ``(2, D)`` when True.
        mtp_horizons: Multi-token future target horizons per step.
        target_steps: Trailing target count ``K`` (defaults to
            ``min(context_len, ddcl_target_steps)``).

    Returns:
        Batch dictionary with leading target axis ``(B, K, ...)`` for
        :class:`DdclSelectionModel`.
    """
    bs = int(batch_size or dataset_config.batch_size)
    ctx = int(dataset_config.context_len)
    k_tgt = max(
        1,
        min(
            ctx,
            int(
                target_steps
                if target_steps is not None
                else dataset_config.ddcl_target_steps
            ),
        ),
    )
    grouped = _sample_ddcl_grouped_indices(
        charts, bs, int(dataset_config.ddcl_steps_per_chart), rng, chart_weights
    )
    k_steps = int(dataset_config.ddcl_audio_steps)
    use_v3, eff_v3_k, cand_slots, cand_dim = _resolve_ddcl_v3_meta(
        dataset_config, include_motif_v3, motif_v3_top_k
    )
    eff_mtp = max(0, int(mtp_horizons))
    merged: dict[str, np.ndarray] = {
        "prev_tokens": np.empty((bs, ctx), dtype=np.int64),
        "aux": np.empty((bs, ctx, dataset_config.aux_dim), dtype=np.float32),
        "targets": np.full((bs, k_tgt), -100, dtype=np.int64),
    }
    if eff_mtp > 0:
        merged["future_targets"] = np.full((bs, k_tgt, eff_mtp), -100, dtype=np.int64)
    if include_future_rhythm:
        merged["future_rhythm"] = np.empty(
            (bs, k_tgt, k_steps, constants.DDCL_FUTURE_RHYTHM_DIM),
            dtype=np.float32,
        )
    if teacher_bundle is not None:
        merged["teacher_probs"] = np.empty(
            (bs, k_tgt, constants.N_ARROW_CLASSES), dtype=np.float32
        )
    if use_v3:
        merged["motif_cand_feats"] = np.empty(
            (bs, k_tgt, cand_slots, cand_dim), dtype=np.float32
        )
        merged["motif_cand_targets"] = np.empty(
            (bs, k_tgt, cand_slots, 4), dtype=np.int64
        )
        merged["motif_cand_valid"] = np.empty((bs, k_tgt, cand_slots), dtype=np.bool_)

    offset = 0
    for cid_i, steps in grouped.items():
        mode = (
            int(rng.choice(dataset_config.mirror_modes))
            if dataset_config.mirror_augment
            else 0
        )
        idx_arr = np.asarray(steps, dtype=np.int64)
        _fill_ddcl_multi_target_examples(
            charts[cid_i],
            idx_arr,
            dataset_config,
            out_bufs=merged,
            offset=offset,
            total_rows=bs,
            k_tgt=k_tgt,
            mirror_mode=mode,
            include_future_rhythm=include_future_rhythm,
            teacher_bundle=teacher_bundle,
            use_v3=use_v3,
            eff_v3_k=eff_v3_k,
            cand_slots=cand_slots,
            cand_dim=cand_dim,
            pool_ddcl_mert=pool_ddcl_mert,
            mtp_horizons=eff_mtp,
        )
        offset += int(idx_arr.shape[0])

    return merged


def sample_ddcl_batch(
    charts: Sequence[SelectionChart],
    dataset_config: config.SelectionDatasetConfig,
    rng: np.random.Generator,
    *,
    batch_size: int | None = None,
    chart_weights: np.ndarray | None = None,
    include_future_rhythm: bool = False,
    teacher_bundle: TeacherKdBundle | None = None,
    include_motif_v3: bool | None = None,
    motif_v3_top_k: int | None = None,
    pool_ddcl_mert: bool = True,
    mtp_horizons: int = 0,
) -> dict[str, np.ndarray]:
    """Sample a mini-batch of DDCL step-selection training targets across charts.

    Dispatches to :func:`sample_ddcl_multi_target_batch` when
    ``dataset_config.ddcl_target_steps > 1`` and ``context_len > 1``.

    Args:
        charts: Training charts.
        dataset_config: Dataset config.
        rng: NumPy random generator.
        batch_size: Number of target steps per batch.
        chart_weights: Optional sampling probabilities over ``charts``.
        include_future_rhythm: Include ``future_rhythm`` ``(B, K, 3)`` tensor.
        teacher_bundle: Optional offline teacher KD bundle for distillation.
        include_motif_v3: Include Motif v3 candidate tensors.
        motif_v3_top_k: Optional override for Motif v3 candidate pool size ``K``.
        pool_ddcl_mert: Pre-pool MERT windows to ``(2, D)`` when True.
        mtp_horizons: Multi-token future target horizons per step.

    Returns:
        Batch dictionary for :class:`DdclSelectionModel`.
    """
    ctx = int(dataset_config.context_len)
    if min(ctx, int(dataset_config.ddcl_target_steps)) > 1:
        return sample_ddcl_multi_target_batch(
            charts,
            dataset_config,
            rng,
            batch_size=batch_size,
            chart_weights=chart_weights,
            include_future_rhythm=include_future_rhythm,
            teacher_bundle=teacher_bundle,
            include_motif_v3=include_motif_v3,
            motif_v3_top_k=motif_v3_top_k,
            pool_ddcl_mert=pool_ddcl_mert,
            mtp_horizons=mtp_horizons,
        )

    bs = int(batch_size or dataset_config.batch_size)
    grouped = _sample_ddcl_grouped_indices(
        charts, bs, int(dataset_config.ddcl_steps_per_chart), rng, chart_weights
    )

    k_steps = int(dataset_config.ddcl_audio_steps)
    use_v3, eff_v3_k, cand_slots, cand_dim = _resolve_ddcl_v3_meta(
        dataset_config, include_motif_v3, motif_v3_top_k
    )

    merged: dict[str, np.ndarray] = {
        "prev_tokens": np.empty((bs, ctx), dtype=np.int64),
        "aux": np.empty((bs, ctx, dataset_config.aux_dim), dtype=np.float32),
        "targets": np.empty((bs,), dtype=np.int64),
    }
    eff_mtp = max(0, int(mtp_horizons))
    if eff_mtp > 0:
        merged["future_targets"] = np.empty((bs, eff_mtp), dtype=np.int64)
    if include_future_rhythm:
        merged["future_rhythm"] = np.empty(
            (bs, k_steps, constants.DDCL_FUTURE_RHYTHM_DIM), dtype=np.float32
        )
    if teacher_bundle is not None:
        merged["teacher_probs"] = np.empty(
            (bs, constants.N_ARROW_CLASSES), dtype=np.float32
        )
    if use_v3:
        merged["motif_cand_feats"] = np.empty(
            (bs, cand_slots, cand_dim), dtype=np.float32
        )
        merged["motif_cand_targets"] = np.empty((bs, cand_slots, 4), dtype=np.int64)
        merged["motif_cand_valid"] = np.empty((bs, cand_slots), dtype=np.bool_)

    offset = 0
    for cid_i, steps in grouped.items():
        mode = (
            int(rng.choice(dataset_config.mirror_modes))
            if dataset_config.mirror_augment
            else 0
        )
        idx_arr = np.asarray(steps, dtype=np.int64)
        _fill_ddcl_step_examples(
            charts[cid_i],
            idx_arr,
            dataset_config,
            out_bufs=merged,
            offset=offset,
            total_rows=bs,
            mirror_mode=mode,
            include_future_rhythm=include_future_rhythm,
            teacher_bundle=teacher_bundle,
            use_v3=use_v3,
            eff_v3_k=eff_v3_k,
            cand_slots=cand_slots,
            cand_dim=cand_dim,
            pool_ddcl_mert=pool_ddcl_mert,
            mtp_horizons=eff_mtp,
        )
        offset += int(idx_arr.shape[0])

    return merged


def chart_sampling_weights(charts: Sequence[SelectionChart]) -> np.ndarray:
    """Compute step-count-proportional sampling probabilities over ``charts``.

    Args:
        charts: Sequence of loaded selection charts.

    Returns:
        1D float64 probability vector summing to 1.0.
    """
    counts = np.asarray([max(1, c.n_steps) for c in charts], dtype=np.float64)
    return counts / counts.sum()
