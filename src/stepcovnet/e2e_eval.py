"""End-to-end audio-to-StepMania evaluation, caching, guardrails, and attribution."""

from __future__ import annotations

import collections
import collections.abc
import dataclasses
import datetime
import gc
import hashlib
import json
import pathlib
import statistics
import time
from typing import Any

import numpy as np
import torch

from stepcovnet import beat_tracking, generator, runtime
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.dataset_prep import training_index
from stepcovnet.ddc import peak_pick
from stepcovnet.ddcl import slots as ddcl_slots
from stepcovnet.onset_events import matching as onset_matching
from stepcovnet.selection import constants as selection_constants
from stepcovnet.selection import evaluation as selection_eval
from stepcovnet.selection import hold_state, playability

SCHEMA_VERSION = "e2e_eval_v1"

VALID_E2E_MODES: tuple[str, ...] = ("e2e", "oracle_grid", "oracle_onsets")
DEFAULT_E2E_MODES: tuple[str, ...] = ("e2e", "oracle_grid", "oracle_onsets")

MAX_DOUBLESTEP_RATE_FLOOR = 0.015
MAX_FAST_JACK_RATE_FLOOR = 0.05
MIN_ARROW_DIST_MATCH = 0.92
MIN_PANEL_ENTROPY = 0.90
MAX_SAME_PANEL_STREAK = 6
MIN_PACK_MONOTONICITY = 0.90

WEIGHT_TIMING = 0.40
WEIGHT_ALIGNMENT = 0.25
WEIGHT_PLAYABILITY = 0.25
WEIGHT_DENSITY = 0.10

_EPS = 1e-7
_MODE_E2E = "e2e"
_MODE_ORACLE_GRID = "oracle_grid"
_MODE_ORACLE_ONSETS = "oracle_onsets"


@dataclasses.dataclass(frozen=True)
class E2eChartGroundTruth:
    """Ground-truth timing and arrow sequence for one chart.

    Attributes:
        song_key: Unique ``bundle/id`` song identifier.
        normalized_id: Normalized song slug from the manifest.
        difficulty: Lowercase difficulty label.
        meter: Numeric StepMania difficulty meter.
        gt_times_sec: Sorted ground-truth step timestamps in seconds.
        gt_arrow_codes: Ground-truth quaternary arrow codes ``0..255`` aligned
            with ``gt_times_sec``.
        n_gt_beats: Number of integer beats covered by the ground-truth grid.
        target_density: Ground-truth average steps per beat.
        gt_beats: Continuous ground-truth beat indices for ``gt_times_sec``.
    """

    song_key: str
    normalized_id: str
    difficulty: str
    meter: int
    gt_times_sec: np.ndarray
    gt_arrow_codes: np.ndarray
    n_gt_beats: int
    target_density: float
    gt_beats: np.ndarray


@dataclasses.dataclass(frozen=True)
class E2eSongGroup:
    """One song and all its ground-truth evaluation charts.

    Attributes:
        song_key: Unique ``bundle/id`` song identifier.
        normalized_id: Normalized song slug from the manifest.
        audio_path: Path to the raw audio file.
        oracle_grid: Ground-truth simfile :class:`stepcovnet.beat_tracking.BeatGrid`.
        gt_bpm: Ground-truth initial BPM.
        charts: Tuple of charts belonging to this song sorted by difficulty.
    """

    song_key: str
    normalized_id: str
    audio_path: str
    oracle_grid: beat_tracking.BeatGrid
    gt_bpm: float
    charts: tuple[E2eChartGroundTruth, ...]


@dataclasses.dataclass(frozen=True)
class E2eDecodingConfig:
    """Decoding configuration matching :mod:`scripts.generate` CLI options.

    Attributes:
        beat_tracker: Beat tracker backend (``"auto"``, ``"beat_this"``, ``"librosa"``).
        snap_beats: Align estimated beats to audio attack transients.
        threshold: Stage-1 slot occupancy probability threshold.
        use_mert_cache: Reuse SHA-256 cached audio feature arrays.
        selection_greedy: Use greedy argmax decoding for Stage-2 selection.
        selection_temperature: Softmax temperature for stochastic Stage-2 sampling.
        selection_top_p: Nucleus sampling probability cutoff.
        selection_kind_preserving_top_p: Preserve note-kind marginals before
            within-kind nucleus truncation.
        selection_hold_bias: Additive logit bias on legal hold-start classes.
        selection_rep_penalty: N-gram repetition penalty base.
        selection_rate_control: Enable bounded hold/jump rate control.
        selection_crossover_penalty: Additive penalty on crossover-completing steps.
        selection_doublestep_penalty: Additive penalty on hold-coincident
            doublestep single steps.
        selection_precision: Stage-2 inference autocast precision (``"auto"``,
            ``"fp16"``, ``"bf16"``, or ``None`` for fp32).
        compile_selection_step: Enable compiled stepping during Stage-2 decoding.
        seed: Random seed for Stage-2 selection decoding.
    """

    beat_tracker: str = beat_tracking.TRACKER_AUTO
    snap_beats: bool = True
    threshold: float = 0.5
    use_mert_cache: bool = True
    selection_greedy: bool = False
    selection_temperature: float = 1.0
    selection_top_p: float = 0.95
    selection_kind_preserving_top_p: bool = True
    selection_hold_bias: float = 0.0
    selection_rep_penalty: float = 1.07
    selection_rate_control: bool = True
    selection_crossover_penalty: float = 1.0
    selection_doublestep_penalty: float = 3.0
    selection_precision: str | None = "auto"
    compile_selection_step: bool | None = None
    seed: int = 42


def _hash_cache_key(parts: collections.abc.Sequence[str]) -> str:
    """Return a short deterministic SHA-256 hex digest for cache filenames."""
    joined = "\x1f".join(str(p) for p in parts)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:24]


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
    ) -> None:
        self.cache_dir = pathlib.Path(cache_dir) if cache_dir is not None else None
        self.onset_fingerprint = str(onset_fingerprint)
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
        digest = _hash_cache_key(
            [song_key, beat_mode, beat_tracker, str(bool(snap_beats))]
        )
        return self.cache_dir / "grids" / f"{digest}.json"

    def _onsets_path(
        self,
        *,
        song_key: str,
        difficulty: str,
        meter: int,
        target_density: float,
        beat_mode: str,
    ) -> pathlib.Path | None:
        if self.cache_dir is None:
            return None
        digest = _hash_cache_key(
            [
                song_key,
                difficulty,
                str(int(meter)),
                f"{float(target_density):.6f}",
                beat_mode,
                self.onset_fingerprint,
            ]
        )
        return self.cache_dir / "onsets" / f"{digest}.npy"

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
    ) -> np.ndarray | None:
        """Load cached Stage-1 onset timestamps if present on disk.

        Args:
            song_key: Unique song identifier.
            difficulty: Chart difficulty label.
            meter: Chart numeric meter.
            target_density: Target steps per beat.
            beat_mode: Evaluation mode name.

        Returns:
            1D float64 onset array, or ``None`` on cache miss.
        """
        path = self._onsets_path(
            song_key=song_key,
            difficulty=difficulty,
            meter=meter,
            target_density=target_density,
            beat_mode=beat_mode,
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
    ) -> None:
        """Persist Stage-1 onset timestamps to the disk cache.

        Args:
            onsets: 1D array of onset timestamps in seconds.
            song_key: Unique song identifier.
            difficulty: Chart difficulty label.
            meter: Chart numeric meter.
            target_density: Target steps per beat.
            beat_mode: Evaluation mode name.
        """
        path = self._onsets_path(
            song_key=song_key,
            difficulty=difficulty,
            meter=meter,
            target_density=target_density,
            beat_mode=beat_mode,
        )
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, np.asarray(onsets, dtype=np.float64).reshape(-1))


def load_e2e_song_groups(
    training_index_paths: collections.abc.Sequence[str | pathlib.Path],
    *,
    split: training_index.SplitName = training_index.SPLIT_VAL,
    exclude_normalized_ids: collections.abc.Collection[str] | None = None,
    exclude_bundles: collections.abc.Collection[str] | None = None,
    exclude_difficulties: collections.abc.Collection[str] | None = None,
    max_songs: int = 0,
    difficulties: collections.abc.Collection[str] | None = None,
) -> list[E2eSongGroup]:
    """Load and deduplicate ground-truth songs and charts across manifests.

    Args:
        training_index_paths: One or more ``training_index*.json`` paths.
        split: Manifest split to load (``"train"`` or ``"val"``).
        exclude_normalized_ids: Optional collection of normalized song IDs to omit.
        exclude_bundles: Optional collection of lowercase bundle names to omit.
        exclude_difficulties: Optional collection of lowercase difficulty names to omit.
        max_songs: Optional positive limit on sorted songs to load (``0`` = all).
        difficulties: Optional collection of lowercase difficulty names to keep.

    Returns:
        Sorted list of :class:`E2eSongGroup` instances.

    Raises:
        ValueError: If ``training_index_paths`` is empty.
    """
    if not training_index_paths:
        raise ValueError("training_index_paths must contain at least one manifest path")

    excluded = {
        str(x).strip() for x in (exclude_normalized_ids or ()) if str(x).strip()
    }
    excluded_bundles = {
        str(b).strip().lower() for b in (exclude_bundles or ()) if str(b).strip()
    }
    excluded_diffs = {
        str(d).strip().lower() for d in (exclude_difficulties or ()) if str(d).strip()
    }
    diff_filter = (
        {str(d).strip().lower() for d in difficulties if str(d).strip()}
        if difficulties
        else None
    )

    by_song: dict[str, list[Any]] = collections.defaultdict(list)
    seen_song_rows: set[tuple[str, int, str]] = set()
    for raw_idx_path in training_index_paths:
        idx_path = pathlib.Path(raw_idx_path)
        idx = training_index.load_training_index(idx_path)
        root = training_index.resolve_output_dir(idx, idx_path)
        rows = training_index.rows_from_index(idx, root, split=split)
        for row in rows:
            if excluded and row.normalized_id in excluded:
                continue
            audio_p = pathlib.Path(row.audio_path)
            bundle_name = audio_p.parent.parent.name.lower()
            if excluded_bundles and bundle_name in excluded_bundles:
                continue
            song_key = f"{audio_p.parent.parent.name}/{audio_p.parent.name}"
            dedup_key = (song_key, int(row.chart_index), str(row.chart_json_path))
            if dedup_key in seen_song_rows:
                continue
            seen_song_rows.add(dedup_key)
            by_song[song_key].append(row)

    groups: list[E2eSongGroup] = []
    for song_key in sorted(by_song):
        song_rows = by_song[song_key]
        audio_path = str(song_rows[0].audio_path)
        norm_id = str(song_rows[0].normalized_id)
        chart_path = pathlib.Path(song_rows[0].chart_json_path)
        doc = prep_models.ParsedSongPack.from_dict(
            json.loads(chart_path.read_text(encoding="utf-8"))
        )
        segments = doc.metadata.bpm_segments
        offset_sec = float(doc.metadata.offset_sec)
        gt_bpm = float(doc.metadata.initial_bpm)
        if (
            not segments
            or gt_bpm <= 0.0
            or any(float(seg.bpm) <= 0.0 for seg in segments)
        ):
            continue

        max_time = 0.0
        seen_charts: set[tuple[str, int]] = set()
        raw_charts: list[tuple[str, int, np.ndarray, np.ndarray]] = []
        for row in song_rows:
            chart = doc.charts[int(row.chart_index)]
            diff_label = str(chart.summary.difficulty).strip().lower()
            if excluded_diffs and diff_label in excluded_diffs:
                continue
            if diff_filter is not None and diff_label not in diff_filter:
                continue
            meter = int(chart.summary.meter)
            if (diff_label, meter) in seen_charts:
                continue
            seen_charts.add((diff_label, meter))

            times = np.asarray(chart.times_sec, dtype=np.float64).reshape(-1)
            codes = np.asarray(chart.column_codes, dtype=np.int64).reshape(-1)
            if times.size == 0 or times.size != codes.size:
                continue
            keep = codes != 0
            times = times[keep]
            codes = codes[keep]
            if times.size == 0:
                continue
            order = np.argsort(times, kind="stable")
            times = times[order]
            codes = codes[order]
            max_time = max(max_time, float(times[-1]))
            raw_charts.append((diff_label, meter, times, codes))

        if not raw_charts:
            continue

        last_beat = ddcl_slots.time_to_beat(max_time, offset_sec, segments)
        n_gt_beats = max(2, int(np.ceil(last_beat)) + 1)
        beat_edges = ddcl_slots.beat_times_sec(n_gt_beats, offset_sec, segments)
        gt_beats_grid = beat_edges[:-1]
        if gt_beats_grid.size < 2 or not np.all(np.diff(gt_beats_grid) > 0.0):
            continue
        oracle_grid = beat_tracking.BeatGrid(
            beat_times=gt_beats_grid,
            downbeat_times=gt_beats_grid[::4],
            bpm=gt_bpm,
            tracker="oracle",
        )

        chart_objs = [
            E2eChartGroundTruth(
                song_key=song_key,
                normalized_id=norm_id,
                difficulty=diff_label,
                meter=meter,
                gt_times_sec=times,
                gt_arrow_codes=codes,
                n_gt_beats=n_gt_beats,
                target_density=float(times.size) / float(n_gt_beats),
                gt_beats=oracle_grid.times_to_beats(times),
            )
            for diff_label, meter, times, codes in raw_charts
        ]
        chart_objs.sort(key=lambda c: (c.meter, c.target_density, c.difficulty))
        groups.append(
            E2eSongGroup(
                song_key=song_key,
                normalized_id=norm_id,
                audio_path=audio_path,
                oracle_grid=oracle_grid,
                gt_bpm=gt_bpm,
                charts=tuple(chart_objs),
            )
        )
        if max_songs > 0 and len(groups) >= max_songs:
            break

    return groups


def max_same_panel_streak(arrow_codes: np.ndarray) -> int:
    """Compute the longest run of consecutive single steps on the same panel.

    Args:
        arrow_codes: 1D array of quaternary arrow codes ``0..255``.

    Returns:
        Maximum consecutive same-panel single-step streak length (``0`` if empty
        or no single-panel steps exist).
    """
    arr = np.asarray(arrow_codes, dtype=np.int64).reshape(-1)
    if arr.size == 0:
        return 0
    clipped = np.clip(arr, 0, selection_constants.N_ARROW_CLASSES - 1)
    digits = selection_constants.ARROW_TO_DIGITS[clipped]
    active = (digits == 1) | (digits == 2)
    counts = np.sum(active, axis=-1)

    best = 0
    current = 0
    prev_panel: int | None = None
    for idx in range(arr.size):
        if int(counts[idx]) != 1:
            prev_panel = None
            current = 0
            continue
        panel = int(np.argmax(active[idx]))
        if panel == prev_panel:
            current += 1
        else:
            prev_panel = panel
            current = 1
        if current > best:
            best = current
    return best


def jsd_similarity_from_counts(
    pred_counts: np.ndarray,
    true_counts: np.ndarray,
    *,
    eps: float = _EPS,
) -> float:
    """Compute ``1 - JSD`` similarity between two discrete count histograms.

    Args:
        pred_counts: Predicted histogram bin counts.
        true_counts: Ground-truth histogram bin counts.
        eps: Numerical smoothing constant.

    Returns:
        Similarity score in ``[0.0, 1.0]`` (``1.0`` for identical distributions).
    """
    p_arr = np.asarray(pred_counts, dtype=np.float64)
    q_arr = np.asarray(true_counts, dtype=np.float64)
    p_sum = float(np.sum(p_arr))
    q_sum = float(np.sum(q_arr))
    if p_sum <= 0.0 and q_sum <= 0.0:
        return 1.0
    if p_sum <= 0.0 or q_sum <= 0.0:
        return 0.0
    p = p_arr / p_sum
    q = q_arr / q_sum
    m = 0.5 * (p + q)
    kl_p = float(
        np.sum(np.where(p > 0.0, p * (np.log(p + eps) - np.log(m + eps)), 0.0))
    )
    kl_q = float(
        np.sum(np.where(q > 0.0, q * (np.log(q + eps) - np.log(m + eps)), 0.0))
    )
    return float(np.clip(1.0 - 0.5 * (kl_p + kl_q), 0.0, 1.0))


def _match_times_pair(
    pred_times: np.ndarray,
    gt_times: np.ndarray,
    *,
    tolerance_sec: float,
) -> tuple[peak_pick.OnsetMatchCounts, np.ndarray, np.ndarray]:
    """Run bipartite onset matching with empty-array guards."""
    n_pred = int(pred_times.size)
    n_gt = int(gt_times.size)
    if n_pred == 0 or n_gt == 0:
        empty = np.zeros((0,), dtype=np.int32)
        return peak_pick.OnsetMatchCounts(0, n_pred, n_gt), empty, empty

    gt_mask = np.ones((n_gt,), dtype=np.float64)
    res = onset_matching.match_onsets_numpy(
        pred_times,
        gt_times,
        gt_mask,
        tolerance_sec=tolerance_sec,
    )
    n_match = int(res.num_matches[0])
    p_idx = np.asarray(res.matched_pred_indices[0, :n_match], dtype=np.int32)
    g_idx = np.asarray(res.matched_gt_indices[0, :n_match], dtype=np.int32)
    counts = peak_pick.OnsetMatchCounts(
        true_positives=n_match,
        false_positives=n_pred - n_match,
        false_negatives=n_gt - n_match,
    )
    return counts, p_idx, g_idx


def _delta_beats_prev(beats: np.ndarray | None) -> np.ndarray | None:
    """Compute clipped beat-delta array matching Stage-2 ``delta_beat_prev``."""
    if beats is None:
        return None
    b_arr = np.asarray(beats, dtype=np.float64).reshape(-1)
    out = np.zeros((b_arr.size,), dtype=np.float32)
    if b_arr.size > 1:
        diffs = np.clip(np.diff(b_arr), 0.0, selection_constants.MAX_DELTA_BEATS)
        out[1:] = diffs.astype(np.float32)
    return out


def _binary_f1(tp: int, fp: int, fn: int) -> float:
    """Compute binary F1 from TP/FP/FN counts (``0.0`` when denominator is zero)."""
    denom = 2 * tp + fp + fn
    return float(2 * tp / denom) if denom > 0 else 0.0


def score_generated_chart(
    pred_times_sec: np.ndarray,
    pred_arrow_codes: np.ndarray,
    gt_times_sec: np.ndarray,
    gt_arrow_codes: np.ndarray,
    *,
    pred_beats: np.ndarray | None = None,
    gt_beats: np.ndarray | None = None,
) -> dict[str, Any]:
    """Score one generated chart against ground truth across timing, alignment, and playability.

    Args:
        pred_times_sec: Predicted step timestamps in seconds.
        pred_arrow_codes: Predicted arrow codes ``0..255`` aligned with ``pred_times_sec``.
        gt_times_sec: Ground-truth step timestamps in seconds.
        gt_arrow_codes: Ground-truth arrow codes ``0..255`` aligned with ``gt_times_sec``.
        pred_beats: Optional predicted beat positions aligned with ``pred_times_sec``.
        gt_beats: Optional ground-truth beat positions aligned with ``gt_times_sec``.

    Returns:
        Dictionary of chart-level timing counts, matched musical alignment counts,
        playability metrics, and arrow/note-kind histograms.

    Raises:
        ValueError: If predicted or ground-truth timestamp and code lengths differ.
    """
    p_times = np.asarray(pred_times_sec, dtype=np.float64).reshape(-1)
    p_codes = np.asarray(pred_arrow_codes, dtype=np.int64).reshape(-1)
    g_times = np.asarray(gt_times_sec, dtype=np.float64).reshape(-1)
    g_codes = np.asarray(gt_arrow_codes, dtype=np.int64).reshape(-1)
    if p_times.size != p_codes.size:
        raise ValueError(
            f"pred_times_sec ({p_times.size}) and pred_arrow_codes ({p_codes.size}) length mismatch"
        )
    if g_times.size != g_codes.size:
        raise ValueError(
            f"gt_times_sec ({g_times.size}) and gt_arrow_codes ({g_codes.size}) length mismatch"
        )

    p_order = np.argsort(p_times, kind="stable") if p_times.size > 1 else None
    if p_order is not None:
        p_times = p_times[p_order]
        p_codes = p_codes[p_order]
        if pred_beats is not None:
            pred_beats = np.asarray(pred_beats, dtype=np.float64).reshape(-1)[p_order]

    g_order = np.argsort(g_times, kind="stable") if g_times.size > 1 else None
    if g_order is not None:
        g_times = g_times[g_order]
        g_codes = g_codes[g_order]
        if gt_beats is not None:
            gt_beats = np.asarray(gt_beats, dtype=np.float64).reshape(-1)[g_order]

    p_codes = np.clip(p_codes, 0, selection_constants.N_ARROW_CLASSES - 1)
    g_codes = np.clip(g_codes, 0, selection_constants.N_ARROW_CLASSES - 1)

    cnt20, p_idx20, g_idx20 = _match_times_pair(p_times, g_times, tolerance_sec=0.020)
    cnt50, _p_idx50, _g_idx50 = _match_times_pair(p_times, g_times, tolerance_sec=0.050)

    n_matched = int(p_idx20.size)
    if n_matched > 0:
        mp = p_codes[p_idx20]
        mg = g_codes[g_idx20]
        kind_matches = int(
            np.sum(
                selection_constants.ARROW_TO_NOTE_KIND[mp]
                == selection_constants.ARROW_TO_NOTE_KIND[mg]
            )
        )
        exact_matches = int(np.sum(mp == mg))
        k4_matches = int(
            max(
                np.sum(selection_constants.MIRROR_TABLES[m, mp] == mg)
                for m in selection_constants.MIRROR_MODES
            )
        )
        p_hs = selection_constants.IS_HOLD_START_CLASS[mp]
        g_hs = selection_constants.IS_HOLD_START_CLASS[mg]
        hold_tp = int(np.sum(p_hs & g_hs))
        hold_fp = int(np.sum(p_hs & (~g_hs)))
        hold_fn = int(np.sum((~p_hs) & g_hs))

        p_jmp = selection_constants.IS_JUMP_CLASS[mp]
        g_jmp = selection_constants.IS_JUMP_CLASS[mg]
        jump_tp = int(np.sum(p_jmp & g_jmp))
        jump_fp = int(np.sum(p_jmp & (~g_jmp)))
        jump_fn = int(np.sum((~p_jmp) & g_jmp))
    else:
        kind_matches = 0
        exact_matches = 0
        k4_matches = 0
        hold_tp = hold_fp = hold_fn = 0
        jump_tp = jump_fp = jump_fn = 0

    p_erg = hold_state.compute_sequence_ergonomics(
        p_codes, _delta_beats_prev(pred_beats)
    )
    g_erg = hold_state.compute_sequence_ergonomics(g_codes, _delta_beats_prev(gt_beats))
    p_choreo = playability.analyze_choreography(
        p_codes, beats=pred_beats, times=p_times
    )
    g_choreo = playability.analyze_choreography(g_codes, beats=gt_beats, times=g_times)

    p_arrow_hist = np.bincount(
        p_codes, minlength=selection_constants.N_ARROW_CLASSES
    ).astype(np.float64)
    g_arrow_hist = np.bincount(
        g_codes, minlength=selection_constants.N_ARROW_CLASSES
    ).astype(np.float64)
    p_kind_hist = np.bincount(
        selection_constants.ARROW_TO_NOTE_KIND[p_codes],
        minlength=selection_constants.N_NOTE_KINDS,
    ).astype(np.float64)
    g_kind_hist = np.bincount(
        selection_constants.ARROW_TO_NOTE_KIND[g_codes],
        minlength=selection_constants.N_NOTE_KINDS,
    ).astype(np.float64)

    return {
        "n_pred_steps": int(p_codes.size),
        "n_gt_steps": int(g_codes.size),
        "tp_20ms": cnt20.true_positives,
        "fp_20ms": cnt20.false_positives,
        "fn_20ms": cnt20.false_negatives,
        "ev_f1_20ms": cnt20.f_score,
        "tp_50ms": cnt50.true_positives,
        "fp_50ms": cnt50.false_positives,
        "fn_50ms": cnt50.false_negatives,
        "ev_f1_50ms": cnt50.f_score,
        "n_matched_20ms": n_matched,
        "matched_note_kind_correct": kind_matches,
        "matched_exact_arrow_correct": exact_matches,
        "matched_k4_arrow_correct": k4_matches,
        "matched_note_kind_acc": (kind_matches / n_matched) if n_matched > 0 else 0.0,
        "matched_exact_arrow_acc": (exact_matches / n_matched)
        if n_matched > 0
        else 0.0,
        "matched_k4_arrow_acc": (k4_matches / n_matched) if n_matched > 0 else 0.0,
        "matched_hold_tp": hold_tp,
        "matched_hold_fp": hold_fp,
        "matched_hold_fn": hold_fn,
        "matched_hold_f1": _binary_f1(hold_tp, hold_fp, hold_fn),
        "matched_jump_tp": jump_tp,
        "matched_jump_fp": jump_fp,
        "matched_jump_fn": jump_fn,
        "matched_jump_f1": _binary_f1(jump_tp, jump_fp, jump_fn),
        "n_violations": int(round(float(p_erg["n_violations"]))),
        "hard_validity": float(p_erg["hard_validity"]),
        "hold_start_rate": float(p_erg["hold_start_rate"]),
        "gt_hold_start_rate": float(g_erg["hold_start_rate"]),
        "jump_rate": float(p_erg["jump_rate"]),
        "gt_jump_rate": float(g_erg["jump_rate"]),
        "fast_jack_rate": float(p_erg["fast_jack_rate"]),
        "gt_fast_jack_rate": float(g_erg["fast_jack_rate"]),
        "panel_entropy": float(p_erg["panel_entropy"]),
        "gt_panel_entropy": float(g_erg["panel_entropy"]),
        "doublestep_rate": float(p_choreo["doublestep_rate"]),
        "gt_doublestep_rate": float(g_choreo["doublestep_rate"]),
        "crossover_rate": float(p_choreo["crossover_rate"]),
        "gt_crossover_rate": float(g_choreo["crossover_rate"]),
        "jack_rate": float(p_choreo["jack_rate"]),
        "gt_jack_rate": float(g_choreo["jack_rate"]),
        "candle_rate": float(p_choreo["candle_rate"]),
        "gt_candle_rate": float(g_choreo["candle_rate"]),
        "max_same_panel_streak": max_same_panel_streak(p_codes),
        "gt_max_same_panel_streak": max_same_panel_streak(g_codes),
        "arrow_dist_match": jsd_similarity_from_counts(p_arrow_hist, g_arrow_hist),
        "note_kind_dist_match": jsd_similarity_from_counts(p_kind_hist, g_kind_hist),
        "pred_arrow_hist": p_arrow_hist,
        "gt_arrow_hist": g_arrow_hist,
        "pred_kind_hist": p_kind_hist,
        "gt_kind_hist": g_kind_hist,
    }


def compute_pack_monotonicity(
    song_chart_counts: collections.abc.Mapping[
        str, collections.abc.Sequence[tuple[int, float, int]]
    ],
) -> dict[str, float | int]:
    """Measure how often predicted step counts scale monotonically with difficulty.

    Args:
        song_chart_counts: Mapping from ``song_key`` to sequences of
            ``(meter, target_density, n_pred_steps)`` per chart.

    Returns:
        Dictionary containing ``n_pairs``, ``n_monotonic``, and
        ``pack_monotonicity_rate``.
    """
    n_pairs = 0
    n_monotonic = 0
    for entries in song_chart_counts.values():
        if len(entries) < 2:
            continue
        ordered = sorted(entries, key=lambda item: (int(item[0]), float(item[1])))
        for idx in range(len(ordered) - 1):
            meter_a, dens_a, count_a = ordered[idx]
            meter_b, dens_b, count_b = ordered[idx + 1]
            if int(meter_a) < int(meter_b) or float(dens_a) < float(dens_b):
                n_pairs += 1
                if int(count_a) <= int(count_b):
                    n_monotonic += 1
    rate = float(n_monotonic / n_pairs) if n_pairs > 0 else 1.0
    return {
        "n_pairs": n_pairs,
        "n_monotonic": n_monotonic,
        "pack_monotonicity_rate": rate,
    }


def compute_e2e_score(summary: collections.abc.Mapping[str, Any]) -> dict[str, Any]:
    """Compute composite E2E score and hard guardrail verdicts from summary metrics.

    Args:
        summary: Pooled mode summary dictionary containing timing, alignment,
            ergonomics, density ratio, and pack monotonicity metrics.

    Returns:
        Dictionary of derived composite sub-scores, ``e2e_score``,
        ``guardrails_pass``, and ``guardrail_failures``.
    """
    ev_f1_20 = float(summary.get("ev_f1_20ms", 0.0))
    matched_kind_acc = float(summary.get("matched_note_kind_acc", 0.0))
    kind_dist = float(summary.get("note_kind_dist_match", 0.0))
    arrow_dist = float(summary.get("arrow_dist_match", 0.0))
    density_ratio = float(summary.get("density_ratio", 0.0))

    density_abs_err = abs(density_ratio - 1.0)
    density_cal = max(0.0, 1.0 - min(1.0, density_abs_err))

    hold_diff = abs(
        float(summary.get("hold_start_rate", 0.0))
        - float(summary.get("gt_hold_start_rate", 0.0))
    )
    jump_diff = abs(
        float(summary.get("jump_rate", 0.0)) - float(summary.get("gt_jump_rate", 0.0))
    )
    cross_diff = abs(
        float(summary.get("crossover_rate", 0.0))
        - float(summary.get("gt_crossover_rate", 0.0))
    )
    jack_diff = abs(
        float(summary.get("jack_rate", 0.0)) - float(summary.get("gt_jack_rate", 0.0))
    )
    dbl_diff = abs(
        float(summary.get("doublestep_rate", 0.0))
        - float(summary.get("gt_doublestep_rate", 0.0))
    )
    ent_diff = abs(
        float(summary.get("panel_entropy", 0.0))
        - float(summary.get("gt_panel_entropy", 0.0))
    )
    ergonomic_style_l1 = (
        hold_diff + jump_diff + cross_diff + jack_diff + dbl_diff + ent_diff
    ) / 6.0
    style_match = max(0.0, 1.0 - ergonomic_style_l1)

    alignment_quality = 0.5 * matched_kind_acc + 0.5 * kind_dist
    playability_quality = 0.5 * arrow_dist + 0.5 * style_match
    e2e_score = (
        WEIGHT_TIMING * ev_f1_20
        + WEIGHT_ALIGNMENT * alignment_quality
        + WEIGHT_PLAYABILITY * playability_quality
        + WEIGHT_DENSITY * density_cal
    )

    failures: list[str] = []
    n_violations = int(summary.get("n_violations", 0))
    if n_violations > 0:
        failures.append("violations")

    doublestep_rate = float(summary.get("doublestep_rate", 0.0))
    gt_doublestep_rate = float(summary.get("gt_doublestep_rate", 0.0))
    if doublestep_rate > max(MAX_DOUBLESTEP_RATE_FLOOR, 2.0 * gt_doublestep_rate):
        failures.append("doublestep")

    fast_jack_rate = float(summary.get("fast_jack_rate", 0.0))
    gt_fast_jack_rate = float(summary.get("gt_fast_jack_rate", 0.0))
    if fast_jack_rate > max(MAX_FAST_JACK_RATE_FLOOR, 2.5 * gt_fast_jack_rate):
        failures.append("fast_jack")

    if arrow_dist < MIN_ARROW_DIST_MATCH:
        failures.append("arrow_dist")

    panel_entropy = float(summary.get("panel_entropy", 0.0))
    if panel_entropy < MIN_PANEL_ENTROPY:
        failures.append("panel_entropy")

    streak = int(summary.get("max_same_panel_streak", 0))
    gt_streak = int(summary.get("gt_max_same_panel_streak", 0))
    if streak > max(MAX_SAME_PANEL_STREAK, gt_streak):
        failures.append("streak")

    n_mono_pairs = int(summary.get("n_monotonicity_pairs", 0))
    pack_mono = float(summary.get("pack_monotonicity_rate", 1.0))
    if n_mono_pairs > 0 and pack_mono < MIN_PACK_MONOTONICITY:
        failures.append("monotonicity")

    sm_collisions = int(summary.get("sm_tick_collisions", 0))
    if sm_collisions > 0:
        failures.append("sm_collisions")

    return {
        "density_abs_err": float(density_abs_err),
        "density_cal": float(density_cal),
        "ergonomic_style_l1": float(ergonomic_style_l1),
        "style_match": float(style_match),
        "alignment_quality": float(alignment_quality),
        "playability_quality": float(playability_quality),
        "e2e_score": float(e2e_score),
        "guardrails_pass": len(failures) == 0,
        "guardrail_failures": failures,
    }


_BOTTLENECK_ACTIONS: dict[str, str] = {
    "beat_tracking": "Fix beat grid drift/octave/phase in src/stepcovnet/beat_tracking.py (raw-audio-onset)",
    "stage1_placement": "Improve Stage-1 onset model or threshold calibration (onset-detection / MuQ+MERT)",
    "density_calibration": "Recalibrate Stage-1 threshold / target_density scaling / pack monotonicity",
    "stage1_to_stage2_handoff": "Train Stage-2 with Stage-1/jittered timestamps or pass Stage-1 hold/slot probs",
    "stage2_or_post_decoding": "Tune POST decoding params (temperature/top_p/rate_control/crossover_penalty) or improve Stage-2",
}


def compute_stage_attribution(
    mode_summaries: collections.abc.Mapping[str, collections.abc.Mapping[str, Any]],
) -> dict[str, Any]:
    """Decompose E2E score loss across pipeline stages and identify the top bottleneck.

    Args:
        mode_summaries: Mapping from evaluation mode (``"e2e"``, ``"oracle_grid"``,
            ``"oracle_onsets"``) to summary dicts produced by the evaluator.

    Returns:
        Dictionary with per-stage gap metrics, weighted ``score_loss`` attribution,
        ``primary_bottleneck``, ``recommended_action``, and ``ranked_bottlenecks``.
    """
    e2e = mode_summaries.get(_MODE_E2E)
    og = mode_summaries.get(_MODE_ORACLE_GRID)
    oo = mode_summaries.get(_MODE_ORACLE_ONSETS)

    if e2e is None:
        return {
            "attribution_scope": "unavailable",
            "primary_bottleneck": "unknown",
            "recommended_action": "Run --modes e2e oracle_grid oracle_onsets",
            "ranked_bottlenecks": [],
        }

    density_abs_err = float(
        e2e.get("density_abs_err", abs(float(e2e.get("density_ratio", 1.0)) - 1.0))
    )
    density_loss = max(0.0, WEIGHT_DENSITY * min(1.0, density_abs_err))

    if og is not None and oo is not None:
        beat_gap = float(og.get("ev_f1_20ms", 0.0)) - float(e2e.get("ev_f1_20ms", 0.0))
        stage1_gap = 1.0 - float(og.get("ev_f1_20ms", 0.0))
        handoff_align_gap = float(oo.get("alignment_quality", 0.0)) - float(
            og.get("alignment_quality", 0.0)
        )
        handoff_play_gap = float(oo.get("playability_quality", 0.0)) - float(
            og.get("playability_quality", 0.0)
        )
        stage2_align_gap = 1.0 - float(oo.get("alignment_quality", 0.0))
        stage2_play_gap = 1.0 - float(oo.get("playability_quality", 0.0))

        losses = {
            "beat_tracking": max(0.0, WEIGHT_TIMING * beat_gap),
            "stage1_placement": max(0.0, WEIGHT_TIMING * stage1_gap),
            "density_calibration": density_loss,
            "stage1_to_stage2_handoff": max(
                0.0,
                WEIGHT_ALIGNMENT * max(0.0, handoff_align_gap)
                + WEIGHT_PLAYABILITY * max(0.0, handoff_play_gap),
            ),
            "stage2_or_post_decoding": max(
                0.0,
                WEIGHT_ALIGNMENT * max(0.0, stage2_align_gap)
                + WEIGHT_PLAYABILITY * max(0.0, stage2_play_gap),
            ),
        }
        scope = "full_3mode"
        gaps = {
            "beat_tracking_gap_f1_20ms": float(beat_gap),
            "stage1_placement_gap_f1_20ms": float(stage1_gap),
            "density_abs_err": float(density_abs_err),
            "handoff_alignment_gap": float(handoff_align_gap),
            "handoff_playability_gap": float(handoff_play_gap),
            "stage2_post_non_timing_gap": float(
                0.5 * max(0.0, stage2_align_gap) + 0.5 * max(0.0, stage2_play_gap)
            ),
        }
    else:
        timing_gap = 1.0 - float(e2e.get("ev_f1_20ms", 0.0))
        align_gap = 1.0 - float(e2e.get("alignment_quality", 0.0))
        play_gap = 1.0 - float(e2e.get("playability_quality", 0.0))
        losses = {
            "stage1_placement": max(0.0, WEIGHT_TIMING * timing_gap),
            "density_calibration": density_loss,
            "stage2_or_post_decoding": max(
                0.0, WEIGHT_ALIGNMENT * align_gap + WEIGHT_PLAYABILITY * play_gap
            ),
        }
        scope = "e2e_only"
        gaps = {
            "timing_gap_f1_20ms": float(timing_gap),
            "density_abs_err": float(density_abs_err),
            "non_timing_gap": float(0.5 * align_gap + 0.5 * play_gap),
        }

    ranked = sorted(
        (
            {
                "stage": stage,
                "score_loss": float(loss),
                "action": _BOTTLENECK_ACTIONS[stage],
            }
            for stage, loss in losses.items()
        ),
        key=lambda row: (-row["score_loss"], row["stage"]),
    )
    top = ranked[0]
    return {
        "attribution_scope": scope,
        "primary_bottleneck": top["stage"],
        "recommended_action": top["action"],
        "gaps": gaps,
        "ranked_bottlenecks": ranked,
    }


def compute_sm_quantization_stats(
    pred_times_sec: np.ndarray,
    beat_grid: beat_tracking.BeatGrid,
) -> dict[str, float | int]:
    """Measure StepMania 192-tick/measure quantization collisions and drift.

    Args:
        pred_times_sec: 1D predicted step timestamps in seconds.
        beat_grid: Tracked or oracle :class:`beat_tracking.BeatGrid`.

    Returns:
        Dictionary with ``sm_tick_collisions`` (int) and ``sm_quant_mae_ms`` (float).
    """
    times = np.asarray(pred_times_sec, dtype=np.float64).reshape(-1)
    if times.size == 0:
        return {"sm_tick_collisions": 0, "sm_quant_mae_ms": 0.0}
    beats = beat_grid.times_to_beats(times)
    min_beat = float(np.min(beats))
    shift_measures = int(np.ceil(-min_beat / 4.0)) if min_beat < -1e-6 else 0
    shifted_beats = beats + 4.0 * float(shift_measures)
    ticks = np.maximum(0, np.rint(shifted_beats * 48.0).astype(int))
    collisions = int(ticks.size - np.unique(ticks).size)
    bpm_f = max(float(beat_grid.bpm), 1.0)
    mae_ms = float(np.mean(np.abs(shifted_beats - ticks / 48.0) * (60000.0 / bpm_f)))
    return {
        "sm_tick_collisions": collisions,
        "sm_quant_mae_ms": mae_ms,
    }


def check_stage1_silence_fp(
    onset_model: Any,
    *,
    threshold: float = 0.5,
    device: Any = "cpu",
    n_beats: int = 16,
) -> dict[str, Any]:
    """Check whether Stage-1 placement emits false-positive onsets on zeroed audio.

    Args:
        onset_model: Loaded Stage-1 placement model or
            :class:`beat_tracking.OnsetEnsembleModelWrapper`.
        threshold: Slot probability cutoff.
        device: Target compute device.
        n_beats: Number of synthetic silent beats to evaluate.

    Returns:
        Dictionary with ``checked``, ``silence_n_pred``, and ``passed`` flags.
    """
    members = (
        list(onset_model.models)
        if isinstance(onset_model, beat_tracking.OnsetEnsembleModelWrapper)
        and onset_model.models
        else [onset_model]
    )
    primary = members[0]
    primary_nf = int(getattr(primary, "n_frames_per_beat", 24))
    primary_dim = int(getattr(primary, "feature_dim", 1024))
    by_nf: dict[int, np.ndarray] = {}
    by_suffix_nf: dict[tuple[str, int], np.ndarray] = {}
    for m in members:
        nf = int(getattr(m, "n_frames_per_beat", 24))
        dim = int(getattr(m, "feature_dim", primary_dim))
        sfx = beat_tracking._resolve_member_mert_suffix(
            m, beat_tracking.DEFAULT_MERT_CACHE_SUFFIX
        )
        if nf not in by_nf:
            by_nf[nf] = np.zeros((n_beats, nf, dim), dtype=np.float32)
        if (sfx, nf) not in by_suffix_nf:
            by_suffix_nf[(sfx, nf)] = np.zeros((n_beats, nf, dim), dtype=np.float32)

    silent_grid = beat_tracking.BeatGrid(
        beat_times=np.arange(n_beats, dtype=np.float64) * 0.5,
        downbeat_times=np.arange(0, n_beats, 4, dtype=np.float64) * 0.5,
        bpm=120.0,
        tracker="silence_check",
    )
    silent_transient = (
        np.zeros((n_beats, 48, 32), dtype=np.float32)
        if beat_tracking._needs_spectral48_transient(onset_model)
        else None
    )
    onsets = beat_tracking._predict_itgpt_onsets_for_mert(
        "silence_check",
        by_nf[primary_nf],
        silent_grid,
        onset_model,
        difficulty="challenge",
        target_density=2.0,
        meter=10,
        threshold=float(threshold),
        max_beats=None,
        device=runtime.resolve_device(device),
        fallback_top_k=False,
        beat_transient=silent_transient,
        beat_mert_by_n_frames=by_nf,
        beat_mert_by_suffix_n_frames=by_suffix_nf,
    )
    n_pred = int(np.asarray(onsets).size)
    return {
        "checked": True,
        "silence_n_pred": n_pred,
        "passed": n_pred == 0,
    }


def build_perf_profile(
    *,
    total_eval_s: float,
    audio_load_s: float,
    beat_track_s: float,
    stage1_s: float,
    stage2_s: float,
    scoring_s: float,
    cache_hits: int,
    cache_misses: int,
    n_songs: int = 0,
    n_stage1_passes: int = 1,
    n_stage2_passes: int = 1,
    sec_per_song_threshold_s: float = 30.0,
) -> dict[str, Any]:
    """Summarize E2E evaluator wall-clock stage timings and ``[PERF WARNING]`` flags.

    Args:
        total_eval_s: Total wall-clock seconds for the evaluation run.
        audio_load_s: Seconds spent preloading per-song Stage-2 audio features.
        beat_track_s: Seconds spent running beat tracking.
        stage1_s: Seconds spent running Stage-1 onset placement.
        stage2_s: Seconds spent running Stage-2 arrow decoding.
        scoring_s: Seconds spent scoring charts and aggregating metrics.
        cache_hits: Total Stage-1 / beat-grid cache hits.
        cache_misses: Total Stage-1 / beat-grid cache misses.
        n_songs: Number of evaluated songs for per-song latency check.
        n_stage1_passes: Number of Stage-1 passes per song across active modes.
        n_stage2_passes: Number of Stage-2 passes per song across modes and seeds.
        sec_per_song_threshold_s: Per-song Stage-1+Stage-2 inference ceiling
            before emitting ``[PERF WARNING] gen_sec_per_song>...``.

    Returns:
        Structured profiling dict with ``status`` (``"PASS"`` or ``"WARN"``)
        and ``warnings``.
    """
    denom = max(float(total_eval_s), 1e-6)
    overhead_pct = 100.0 * (float(audio_load_s) + float(scoring_s)) / denom
    total_lookups = int(cache_hits) + int(cache_misses)
    cache_hit_pct = 100.0 * float(cache_hits) / float(max(total_lookups, 1))
    s1_per_pass = float(stage1_s) / float(max(int(n_stage1_passes), 1))
    s2_per_pass = float(stage2_s) / float(max(int(n_stage2_passes), 1))
    gen_sec_per_song = (
        (s1_per_pass + s2_per_pass) / float(n_songs) if n_songs > 0 else 0.0
    )
    warnings: list[str] = []
    if float(total_eval_s) > 300.0:
        warnings.append(f"[PERF WARNING] eval_total>{300}s ({total_eval_s:.1f}s)")
    if float(total_eval_s) > 10.0 and overhead_pct > 30.0:
        warnings.append(f"[PERF WARNING] overhead>30pct ({overhead_pct:.1f}%)")
    if n_songs > 0 and gen_sec_per_song > float(sec_per_song_threshold_s):
        warnings.append(
            f"[PERF WARNING] gen_sec_per_song>{int(round(float(sec_per_song_threshold_s)))}s "
            f"({gen_sec_per_song:.1f}s/song)"
        )
    return {
        "total_eval_s": float(total_eval_s),
        "audio_load_s": float(audio_load_s),
        "beat_track_s": float(beat_track_s),
        "stage1_s": float(stage1_s),
        "stage2_s": float(stage2_s),
        "scoring_s": float(scoring_s),
        "gen_sec_per_song": float(gen_sec_per_song),
        "overhead_pct": float(overhead_pct),
        "cache_hit_pct": float(cache_hit_pct),
        "warnings": warnings,
        "status": "PASS" if not warnings else "WARN",
    }


def _aggregate_subset_stats(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute core pooled metrics for a subset of chart records."""
    tp20 = sum(int(r["tp_20ms"]) for r in records)
    fp20 = sum(int(r["fp_20ms"]) for r in records)
    fn20 = sum(int(r["fn_20ms"]) for r in records)
    c20 = peak_pick.OnsetMatchCounts(tp20, fp20, fn20)
    tp50 = sum(int(r["tp_50ms"]) for r in records)
    fp50 = sum(int(r["fp_50ms"]) for r in records)
    fn50 = sum(int(r["fn_50ms"]) for r in records)
    c50 = peak_pick.OnsetMatchCounts(tp50, fp50, fn50)
    n_pred = sum(int(r["n_pred_steps"]) for r in records)
    n_gt = sum(int(r["n_gt_steps"]) for r in records)
    n_matched = sum(int(r["n_matched_20ms"]) for r in records)
    kind_ok = sum(int(r["matched_note_kind_correct"]) for r in records)
    return {
        "n_charts": len(records),
        "ev_f1_20ms": float(c20.f_score),
        "ev_f1_50ms": float(c50.f_score),
        "density_ratio": float(n_pred / n_gt) if n_gt > 0 else 0.0,
        "matched_note_kind_acc": float(kind_ok / n_matched) if n_matched > 0 else 0.0,
        "n_violations": sum(int(r["n_violations"]) for r in records),
        "doublestep_rate": float(
            np.mean([float(r["doublestep_rate"]) for r in records])
        )
        if records
        else 0.0,
        "fast_jack_rate": float(np.mean([float(r["fast_jack_rate"]) for r in records]))
        if records
        else 0.0,
        "sm_tick_collisions": sum(int(r.get("sm_tick_collisions", 0)) for r in records),
    }


def _aggregate_mode_results(
    chart_records: list[dict[str, Any]],
    *,
    song_chart_counts: dict[str, list[tuple[int, float, int]]],
    elapsed_sec: float,
    n_songs: int,
    seeds: tuple[int, ...] = (42,),
) -> dict[str, Any]:
    """Pool chart-level records into mode summary plus song, difficulty, and bundle slices."""
    n_charts = len(chart_records)
    tp20 = sum(int(r["tp_20ms"]) for r in chart_records)
    fp20 = sum(int(r["fp_20ms"]) for r in chart_records)
    fn20 = sum(int(r["fn_20ms"]) for r in chart_records)
    c20 = peak_pick.OnsetMatchCounts(tp20, fp20, fn20)

    tp50 = sum(int(r["tp_50ms"]) for r in chart_records)
    fp50 = sum(int(r["fp_50ms"]) for r in chart_records)
    fn50 = sum(int(r["fn_50ms"]) for r in chart_records)
    c50 = peak_pick.OnsetMatchCounts(tp50, fp50, fn50)

    total_pred = sum(int(r["n_pred_steps"]) for r in chart_records)
    total_gt = sum(int(r["n_gt_steps"]) for r in chart_records)
    density_ratio = float(total_pred / total_gt) if total_gt > 0 else 0.0

    total_matched = sum(int(r["n_matched_20ms"]) for r in chart_records)
    matched_kind_ok = sum(int(r["matched_note_kind_correct"]) for r in chart_records)
    matched_exact_ok = sum(int(r["matched_exact_arrow_correct"]) for r in chart_records)
    matched_k4_ok = sum(int(r["matched_k4_arrow_correct"]) for r in chart_records)
    hold_tp = sum(int(r["matched_hold_tp"]) for r in chart_records)
    hold_fp = sum(int(r["matched_hold_fp"]) for r in chart_records)
    hold_fn = sum(int(r["matched_hold_fn"]) for r in chart_records)
    jump_tp = sum(int(r["matched_jump_tp"]) for r in chart_records)
    jump_fp = sum(int(r["matched_jump_fp"]) for r in chart_records)
    jump_fn = sum(int(r["matched_jump_fn"]) for r in chart_records)

    pred_arrow_hist = np.zeros((selection_constants.N_ARROW_CLASSES,), dtype=np.float64)
    gt_arrow_hist = np.zeros((selection_constants.N_ARROW_CLASSES,), dtype=np.float64)
    pred_kind_hist = np.zeros((selection_constants.N_NOTE_KINDS,), dtype=np.float64)
    gt_kind_hist = np.zeros((selection_constants.N_NOTE_KINDS,), dtype=np.float64)
    for r in chart_records:
        pred_arrow_hist += r["pred_arrow_hist"]
        gt_arrow_hist += r["gt_arrow_hist"]
        pred_kind_hist += r["pred_kind_hist"]
        gt_kind_hist += r["gt_kind_hist"]

    def _mean(key: str) -> float:
        return (
            float(np.mean([float(r[key]) for r in chart_records]))
            if chart_records
            else 0.0
        )

    mono = compute_pack_monotonicity(song_chart_counts)
    summary: dict[str, Any] = {
        "n_songs": int(n_songs),
        "n_charts": int(n_charts),
        "n_seeds": len(seeds),
        "seeds": [int(s) for s in seeds],
        "n_pred_steps": int(total_pred),
        "n_gt_steps": int(total_gt),
        "density_ratio": float(density_ratio),
        "ev_prec_20ms": float(c20.precision),
        "ev_rec_20ms": float(c20.recall),
        "ev_f1_20ms": float(c20.f_score),
        "ev_prec_50ms": float(c50.precision),
        "ev_rec_50ms": float(c50.recall),
        "ev_f1_50ms": float(c50.f_score),
        "n_matched_20ms": int(total_matched),
        "matched_note_kind_acc": (
            float(matched_kind_ok / total_matched) if total_matched > 0 else 0.0
        ),
        "matched_exact_arrow_acc": (
            float(matched_exact_ok / total_matched) if total_matched > 0 else 0.0
        ),
        "matched_k4_arrow_acc": (
            float(matched_k4_ok / total_matched) if total_matched > 0 else 0.0
        ),
        "matched_hold_f1": _binary_f1(hold_tp, hold_fp, hold_fn),
        "matched_jump_f1": _binary_f1(jump_tp, jump_fp, jump_fn),
        "arrow_dist_match": jsd_similarity_from_counts(pred_arrow_hist, gt_arrow_hist),
        "note_kind_dist_match": jsd_similarity_from_counts(
            pred_kind_hist, gt_kind_hist
        ),
        "n_violations": sum(int(r["n_violations"]) for r in chart_records),
        "hold_start_rate": _mean("hold_start_rate"),
        "gt_hold_start_rate": _mean("gt_hold_start_rate"),
        "jump_rate": _mean("jump_rate"),
        "gt_jump_rate": _mean("gt_jump_rate"),
        "doublestep_rate": _mean("doublestep_rate"),
        "gt_doublestep_rate": _mean("gt_doublestep_rate"),
        "crossover_rate": _mean("crossover_rate"),
        "gt_crossover_rate": _mean("gt_crossover_rate"),
        "jack_rate": _mean("jack_rate"),
        "gt_jack_rate": _mean("gt_jack_rate"),
        "fast_jack_rate": _mean("fast_jack_rate"),
        "gt_fast_jack_rate": _mean("gt_fast_jack_rate"),
        "candle_rate": _mean("candle_rate"),
        "gt_candle_rate": _mean("gt_candle_rate"),
        "panel_entropy": _mean("panel_entropy"),
        "gt_panel_entropy": _mean("gt_panel_entropy"),
        "max_same_panel_streak": (
            max(int(r["max_same_panel_streak"]) for r in chart_records)
            if chart_records
            else 0
        ),
        "gt_max_same_panel_streak": (
            max(int(r["gt_max_same_panel_streak"]) for r in chart_records)
            if chart_records
            else 0
        ),
        "sm_tick_collisions": sum(
            int(r.get("sm_tick_collisions", 0)) for r in chart_records
        ),
        "sm_quant_mae_ms": _mean("sm_quant_mae_ms"),
        "n_monotonicity_pairs": int(mono["n_pairs"]),
        "n_monotonic_pairs": int(mono["n_monotonic"]),
        "pack_monotonicity_rate": float(mono["pack_monotonicity_rate"]),
        "elapsed_sec": float(elapsed_sec),
        "sec_per_song": float(elapsed_sec / max(1, n_songs)),
        "sec_per_chart": float(elapsed_sec / max(1, n_charts)),
    }
    summary.update(compute_e2e_score(summary))

    if len(seeds) > 1:
        by_seed: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
        for r in chart_records:
            by_seed[int(r.get("seed_value", seeds[0]))].append(r)
        seed_scores: list[float] = []
        for s_val in seeds:
            s_recs = by_seed.get(int(s_val), [])
            if not s_recs:
                continue
            s_stats = _aggregate_subset_stats(s_recs)
            s_p_arr = np.sum([x["pred_arrow_hist"] for x in s_recs], axis=0)
            s_g_arr = np.sum([x["gt_arrow_hist"] for x in s_recs], axis=0)
            s_p_k = np.sum([x["pred_kind_hist"] for x in s_recs], axis=0)
            s_g_k = np.sum([x["gt_kind_hist"] for x in s_recs], axis=0)
            s_payload = {
                **s_stats,
                "arrow_dist_match": jsd_similarity_from_counts(s_p_arr, s_g_arr),
                "note_kind_dist_match": jsd_similarity_from_counts(s_p_k, s_g_k),
                "hold_start_rate": float(
                    np.mean([float(x["hold_start_rate"]) for x in s_recs])
                ),
                "gt_hold_start_rate": float(
                    np.mean([float(x["gt_hold_start_rate"]) for x in s_recs])
                ),
                "jump_rate": float(np.mean([float(x["jump_rate"]) for x in s_recs])),
                "gt_jump_rate": float(
                    np.mean([float(x["gt_jump_rate"]) for x in s_recs])
                ),
                "crossover_rate": float(
                    np.mean([float(x["crossover_rate"]) for x in s_recs])
                ),
                "gt_crossover_rate": float(
                    np.mean([float(x["gt_crossover_rate"]) for x in s_recs])
                ),
                "jack_rate": float(np.mean([float(x["jack_rate"]) for x in s_recs])),
                "gt_jack_rate": float(
                    np.mean([float(x["gt_jack_rate"]) for x in s_recs])
                ),
                "gt_doublestep_rate": float(
                    np.mean([float(x["gt_doublestep_rate"]) for x in s_recs])
                ),
                "gt_fast_jack_rate": float(
                    np.mean([float(x["gt_fast_jack_rate"]) for x in s_recs])
                ),
                "panel_entropy": float(
                    np.mean([float(x["panel_entropy"]) for x in s_recs])
                ),
                "gt_panel_entropy": float(
                    np.mean([float(x["gt_panel_entropy"]) for x in s_recs])
                ),
            }
            seed_scores.append(float(compute_e2e_score(s_payload)["e2e_score"]))
        summary["e2e_score_std"] = float(np.std(seed_scores)) if seed_scores else 0.0
    else:
        summary["e2e_score_std"] = 0.0

    by_song: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    by_diff: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    by_bundle: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    bundle_songs: dict[str, set[str]] = collections.defaultdict(set)
    for r in chart_records:
        s_key = str(r["song_key"])
        by_song[s_key].append(r)
        by_diff[str(r["difficulty"])].append(r)
        bundle_name = s_key.split("/", 1)[0]
        by_bundle[bundle_name].append(r)
        bundle_songs[bundle_name].add(s_key)

    per_song: dict[str, dict[str, Any]] = {}
    song_rows: list[dict[str, Any]] = []
    for song_key in sorted(by_song):
        items = by_song[song_key]
        stats = _aggregate_subset_stats(items)
        s_p_arr = np.sum([x["pred_arrow_hist"] for x in items], axis=0)
        s_g_arr = np.sum([x["gt_arrow_hist"] for x in items], axis=0)
        s_p_k = np.sum([x["pred_kind_hist"] for x in items], axis=0)
        s_g_k = np.sum([x["gt_kind_hist"] for x in items], axis=0)
        s_arrow_jsd = jsd_similarity_from_counts(s_p_arr, s_g_arr)
        s_kind_jsd = jsd_similarity_from_counts(s_p_k, s_g_k)
        s_score_dict = compute_e2e_score(
            {
                **stats,
                "arrow_dist_match": s_arrow_jsd,
                "note_kind_dist_match": s_kind_jsd,
                "hold_start_rate": float(
                    np.mean([float(x["hold_start_rate"]) for x in items])
                ),
                "gt_hold_start_rate": float(
                    np.mean([float(x["gt_hold_start_rate"]) for x in items])
                ),
                "jump_rate": float(np.mean([float(x["jump_rate"]) for x in items])),
                "gt_jump_rate": float(
                    np.mean([float(x["gt_jump_rate"]) for x in items])
                ),
                "crossover_rate": float(
                    np.mean([float(x["crossover_rate"]) for x in items])
                ),
                "gt_crossover_rate": float(
                    np.mean([float(x["gt_crossover_rate"]) for x in items])
                ),
                "jack_rate": float(np.mean([float(x["jack_rate"]) for x in items])),
                "gt_jack_rate": float(
                    np.mean([float(x["gt_jack_rate"]) for x in items])
                ),
                "gt_doublestep_rate": float(
                    np.mean([float(x["gt_doublestep_rate"]) for x in items])
                ),
                "gt_fast_jack_rate": float(
                    np.mean([float(x["gt_fast_jack_rate"]) for x in items])
                ),
                "panel_entropy": float(
                    np.mean([float(x["panel_entropy"]) for x in items])
                ),
                "gt_panel_entropy": float(
                    np.mean([float(x["gt_panel_entropy"]) for x in items])
                ),
            }
        )
        song_entry = {
            **stats,
            "arrow_dist_match": s_arrow_jsd,
            "style_match": float(s_score_dict["style_match"]),
            "e2e_score": float(s_score_dict["e2e_score"]),
        }
        per_song[song_key] = song_entry
        song_rows.append({"song_key": song_key, **song_entry})

    song_rows.sort(
        key=lambda row: (
            row["ev_f1_20ms"],
            row["matched_note_kind_acc"],
            row["song_key"],
        )
    )
    summary["per_song"] = per_song
    summary["worst_songs"] = song_rows[:5]
    summary["by_difficulty"] = {
        diff: _aggregate_subset_stats(items) for diff, items in sorted(by_diff.items())
    }
    summary["by_bundle"] = {
        bnd: {"n_songs": len(bundle_songs[bnd]), **_aggregate_subset_stats(items)}
        for bnd, items in sorted(by_bundle.items())
    }
    return summary


def _resolve_grid_for_mode(
    song: E2eSongGroup,
    *,
    mode: str,
    decoding: E2eDecodingConfig,
    cache: E2eStage1Cache,
    device: Any,
) -> beat_tracking.BeatGrid:
    """Return the BeatGrid for ``song`` in ``mode``, consulting ``cache`` for raw audio."""
    if mode in (_MODE_ORACLE_GRID, _MODE_ORACLE_ONSETS):
        return song.oracle_grid
    cached = cache.load_grid(
        song_key=song.song_key,
        beat_mode=mode,
        beat_tracker=decoding.beat_tracker,
        snap_beats=decoding.snap_beats,
    )
    if cached is not None:
        return cached
    grid = beat_tracking.estimate_beats(
        song.audio_path,
        tracker=decoding.beat_tracker,
        device=device,
        snap_to_onsets=decoding.snap_beats,
    )
    cache.save_grid(
        grid,
        song_key=song.song_key,
        beat_mode=mode,
        beat_tracker=decoding.beat_tracker,
        snap_beats=decoding.snap_beats,
    )
    return grid


def _resolve_grid_target_density(
    chart_target_density: float,
    *,
    oracle_grid: beat_tracking.BeatGrid,
    active_grid: beat_tracking.BeatGrid,
) -> float:
    """Scale oracle steps-per-beat when ``active_grid`` sits in another tempo octave."""
    base_density = float(chart_target_density)
    ora_bt = np.asarray(oracle_grid.beat_times, dtype=np.float64).reshape(-1)
    act_bt = np.asarray(active_grid.beat_times, dtype=np.float64).reshape(-1)
    if ora_bt.size < 2 or act_bt.size < 2:
        return base_density
    ora_ibi = float(np.median(np.diff(ora_bt)))
    act_ibi = float(np.median(np.diff(act_bt)))
    if not (ora_ibi > 1e-4 and act_ibi > 1e-4):
        return base_density
    ratio = act_ibi / ora_ibi
    if abs(ratio - 1.0) <= 0.15:
        return base_density
    return float(np.clip(base_density * ratio, 0.05, 4.0))


def _resolve_song_onsets_for_mode(
    song: E2eSongGroup,
    *,
    mode: str,
    grid: beat_tracking.BeatGrid,
    onset_model: Any,
    decoding: E2eDecodingConfig,
    cache: E2eStage1Cache,
    device: Any,
) -> list[np.ndarray]:
    """Resolve Stage-1 onsets for all charts of ``song`` using one batched pack pass on misses."""
    if mode == _MODE_ORACLE_ONSETS:
        return [chart.gt_times_sec for chart in song.charts]

    resolved: list[np.ndarray | None] = []
    missed_indices: list[int] = []
    missed_presets: list[beat_tracking.DifficultyPreset] = []
    eff_densities: list[float] = []
    for idx, chart in enumerate(song.charts):
        eff_td = _resolve_grid_target_density(
            chart.target_density,
            oracle_grid=song.oracle_grid,
            active_grid=grid,
        )
        eff_densities.append(eff_td)
        cached = cache.load_onsets(
            song_key=song.song_key,
            difficulty=chart.difficulty,
            meter=chart.meter,
            target_density=eff_td,
            beat_mode=mode,
        )
        if cached is not None:
            resolved.append(cached)
        else:
            resolved.append(None)
            missed_indices.append(idx)
            missed_presets.append(
                beat_tracking.DifficultyPreset(
                    name=f"{chart.difficulty}:{chart.meter}:{idx}",
                    meter=int(chart.meter),
                    target_density=eff_td,
                    allowed_slots=beat_tracking.SLOTS_16TH_24TH,
                )
            )

    if missed_presets:
        onsets_by_key, _used_grid = beat_tracking.predict_itgpt_pack_from_audio(
            song.audio_path,
            onset_model,
            difficulties=missed_presets,
            beat_grid=grid,
            beat_tracker=decoding.beat_tracker,
            snap_beats=decoding.snap_beats,
            threshold=decoding.threshold,
            use_mert_cache=decoding.use_mert_cache,
            device=device,
        )
        for chart_idx, preset in zip(missed_indices, missed_presets, strict=True):
            chart = song.charts[chart_idx]
            onset_arr = np.sort(
                np.asarray(onsets_by_key[preset.name], dtype=np.float64).reshape(-1)
            )
            cache.save_onsets(
                onset_arr,
                song_key=song.song_key,
                difficulty=chart.difficulty,
                meter=chart.meter,
                target_density=eff_densities[chart_idx],
                beat_mode=mode,
            )
            resolved[chart_idx] = onset_arr

    return [arr for arr in resolved if arr is not None]


def _song_stage2_sort_key(
    song: E2eSongGroup, onsets_by_mode: dict[str, list[np.ndarray]]
) -> tuple[int, int, str]:
    """Sort songs by Stage-2 `(bucket_len, max_onsets, song_key)` to avoid graph churn."""
    max_onsets = max(
        (int(arr.size) for arrs in onsets_by_mode.values() for arr in arrs),
        default=0,
    )
    bucket_len = (
        1024 if max_onsets <= 1024 else max(2048, ((max_onsets + 511) // 512) * 512)
    )
    return (bucket_len, max_onsets, song.song_key)


def _release_cuda_stage_cache(device: Any) -> None:
    """Free inactive CUDA allocator pools between Stage-1 and Stage-2 phases."""
    if getattr(device, "type", None) == "cuda":
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _set_onset_model_device(onset_model: Any, target: Any) -> None:
    """Move loaded Stage-1 onset modules between GPU and CPU cleanly."""
    if onset_model is None:
        return
    if isinstance(onset_model, torch.nn.Module):
        onset_model.to(target)
        return
    for attr in ("models", "members"):
        sub = getattr(onset_model, attr, None)
        if sub is not None:
            for item in sub:
                _set_onset_model_device(item, target)
            return
    inner = getattr(onset_model, "model", None)
    if inner is not None:
        _set_onset_model_device(inner, target)
        return
    to_fn = getattr(onset_model, "to", None)
    if callable(to_fn):
        to_fn(target)


def _resolve_stage2_batch_size(
    stage2_batch_size: int, device: Any, n_total_flat: int
) -> int:
    """Choose Stage-2 max batch size (`0` = auto `32` on >=7.5 GiB CUDA when large)."""
    if int(stage2_batch_size) > 0:
        return max(1, int(stage2_batch_size))
    dev_obj = runtime.resolve_device(device) if isinstance(device, str) else device
    if (
        getattr(dev_obj, "type", None) == "cuda"
        and torch.cuda.is_available()
        and n_total_flat >= 24
    ):
        try:
            _free_b, total_bytes = torch.cuda.mem_get_info(dev_obj)
            if float(total_bytes) / float(1024**3) >= 7.5:
                return 32
        except RuntimeError:
            pass
    return 16


type _Phase2Item = tuple[
    E2eSongGroup,
    dict[str, beat_tracking.BeatGrid],
    dict[str, list[np.ndarray]],
]


def _group_phase2_superbatches(
    sorted_phase2: collections.abc.Sequence[_Phase2Item],
    *,
    modes: collections.abc.Sequence[str],
    n_seeds: int,
    stage2_batch_size: int,
    device: Any,
) -> list[tuple[int, int, list[_Phase2Item]]]:
    """Pack same-bucket songs into tight Stage-2 super-batches using Best-Fit Decreasing."""
    n_total_flat = sum(
        len(s.charts) * len(modes) * n_seeds for s, _g, _o in sorted_phase2
    )
    base_bs = _resolve_stage2_batch_size(stage2_batch_size, device, n_total_flat)

    # Partition by (bucket_len, bucket_cap) preserving bucket_len ascending order.
    by_bucket: dict[tuple[int, int], list[tuple[int, int, _Phase2Item]]] = (
        collections.defaultdict(list)
    )
    for orig_idx, item in enumerate(sorted_phase2):
        song, _grids, onsets = item
        bucket_len, max_onsets, _sk = _song_stage2_sort_key(song, onsets)
        bucket_cap = (
            min(base_bs, 32 if bucket_len <= 2048 else 16)
            if (int(stage2_batch_size) <= 0 and bucket_len >= 2048)
            else base_bs
        )
        by_bucket[(bucket_len, bucket_cap)].append((orig_idx, max_onsets, item))

    groups: list[tuple[int, int, list[_Phase2Item]]] = []
    for bucket_len, bucket_cap in sorted(by_bucket.keys()):
        entries = by_bucket[(bucket_len, bucket_cap)]
        oversize: list[tuple[int, _Phase2Item]] = []
        packable: list[tuple[int, int, int, _Phase2Item]] = []
        for orig_idx, max_onsets, item in entries:
            song_flat = len(item[0].charts) * len(modes) * n_seeds
            if song_flat == 0 or song_flat > bucket_cap:
                oversize.append((orig_idx, item))
            else:
                packable.append((song_flat, orig_idx, max_onsets, item))

        # Best-Fit Decreasing by chart count packs non-adjacent small songs into full bins.
        packable.sort(key=lambda t: (-t[0], t[2], t[1]))
        bins: list[tuple[int, list[tuple[int, int, _Phase2Item]]]] = []
        for song_flat, orig_idx, max_onsets, item in packable:
            best_bin_idx = -1
            best_slack = bucket_cap + 1
            for b_idx, (cur_flat, _items) in enumerate(bins):
                slack = bucket_cap - (cur_flat + song_flat)
                if 0 <= slack < best_slack:
                    best_slack = slack
                    best_bin_idx = b_idx
                    if slack == 0:
                        break
            if best_bin_idx >= 0:
                prev_flat, bin_items = bins[best_bin_idx]
                bin_items.append((max_onsets, orig_idx, item))
                bins[best_bin_idx] = (prev_flat + song_flat, bin_items)
            else:
                bins.append((song_flat, [(max_onsets, orig_idx, item)]))

        # Largest bins first so warm-B runner capture happens at max batch utilization.
        bins.sort(key=lambda b: (-b[0], min(t[0] for t in b[1])))
        for _cur_flat, bin_items in bins:
            bin_items.sort(key=lambda t: (t[0], t[1]))
            groups.append((bucket_len, bucket_cap, [t[2] for t in bin_items]))
        for _orig_idx, item in oversize:
            groups.append((bucket_len, bucket_cap, [item]))
    return groups


def _cuda_vram_brief(
    device: Any,
) -> tuple[str, float | None, float | None, float | None]:
    """Return formatted VRAM string plus ``(alloc_gb, reserved_gb, free_gb)``."""
    if getattr(device, "type", None) != "cuda" or not torch.cuda.is_available():
        return ("", None, None, None)
    try:
        gib = float(1024**3)
        alloc_gb = torch.cuda.memory_allocated(device) / gib
        reserved_gb = torch.cuda.memory_reserved(device) / gib
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        free_gb = free_bytes / gib
        total_gb = total_bytes / gib
    except RuntimeError:
        return ("", None, None, None)
    return (
        f"vram={alloc_gb:.2f}/{reserved_gb:.2f}G free={free_gb:.2f}/{total_gb:.2f}G",
        alloc_gb,
        reserved_gb,
        free_gb,
    )


class _LivePerfWatchdog:
    """Tracks live per-song Stage-1/Stage-2 rates, VRAM headroom, and collapse flags."""

    def __init__(self) -> None:
        self.start_stats = selection_eval.get_static_step_runner_stats()
        self.warm_s1_s: list[float] = []
        self.warm_s2_ms_per_step: list[float] = []
        self.vram_low_events = 0
        self.slow_events = 0
        self.quality_events = 0
        self.consecutive_slow = 0

    def record_phase1(
        self,
        idx: int,
        total: int,
        song_key: str,
        *,
        beat_s: float,
        s1_s: float,
        cache_hit: bool,
        device: Any,
        progress: bool,
    ) -> None:
        vram_str, _a, _r, _f = _cuda_vram_brief(device)
        if progress and (
            not cache_hit or total <= 12 or idx == 1 or idx == total or idx % 5 == 0
        ):
            vram_sfx = f" {vram_str}" if vram_str else ""
            print(
                f"[e2e phase1 {idx}/{total}] {song_key} beat={beat_s:.2f}s "
                f"s1={s1_s:.2f}s cache={'HIT' if cache_hit else 'MISS'}{vram_sfx}",
                flush=True,
            )
        if cache_hit:
            return
        is_slow = (
            s1_s > 15.0
            or beat_s > 12.0
            or (
                len(self.warm_s1_s) >= 2
                and s1_s > 3.0 * statistics.median(self.warm_s1_s)
            )
        )
        if is_slow:
            vram_sfx = f" {vram_str}" if vram_str else ""
            print(
                f"[PERF WARNING] Phase1 slow on {song_key}: beat={beat_s:.2f}s "
                f"s1={s1_s:.2f}s{vram_sfx}",
                flush=True,
            )
            _release_cuda_stage_cache(device)
            self.slow_events += 1
        else:
            self.warm_s1_s.append(float(s1_s))

    def record_phase2(
        self,
        idx: int,
        total: int,
        song_key: str,
        *,
        s2_s: float,
        audio_s: float,
        max_steps: int,
        n_charts_flat: int,
        bucket_len: int,
        graph_captures_delta: int,
        nonfinite_delta: int,
        max_streak: int,
        max_fast_jack: float,
        device: Any,
        progress: bool,
        max_sec_per_song: float,
    ) -> None:
        del audio_s
        ms_per_step = 1000.0 * float(s2_s) / float(max(1, max_steps))
        vram_str, _a, _r, free_gb = _cuda_vram_brief(device)
        graph_tag = "CAPTURE" if graph_captures_delta > 0 else "HIT"
        if progress:
            vram_sfx = f" {vram_str}" if vram_str else ""
            print(
                f"[e2e phase2 {idx}/{total}] {song_key} charts={n_charts_flat} "
                f"L={bucket_len} s2={s2_s:.1f}s ({ms_per_step:.1f}ms/step) "
                f"graph={graph_tag} streak={max_streak} jack={max_fast_jack:.3f}{vram_sfx}",
                flush=True,
            )
        if nonfinite_delta > 0 or max_streak > 25 or max_fast_jack > 0.60:
            self.quality_events += 1
            print(
                f"[QUALITY WARNING] Phase2 anomaly on {song_key}: "
                f"nonfinite={nonfinite_delta} streak={max_streak} "
                f"fast_jack={max_fast_jack:.3f} (L={bucket_len}, graph={graph_tag})",
                flush=True,
            )
        if free_gb is not None and free_gb < 1.0:
            self.vram_low_events += 1
            _release_cuda_stage_cache(device)
            print(
                f"[VRAM GUARD] Phase2 low free VRAM ({free_gb:.2f}G) "
                f"after {song_key}; flushed CUDA cache",
                flush=True,
            )
        if graph_captures_delta == 0:
            is_spike = False
            if len(self.warm_s2_ms_per_step) >= 2:
                med = statistics.median(self.warm_s2_ms_per_step)
                if ms_per_step > max(25.0, 3.0 * med):
                    is_spike = True
                    vram_sfx = f" {vram_str}" if vram_str else ""
                    print(
                        f"[PERF WARNING] Phase2 rate spike on {song_key}: "
                        f"{ms_per_step:.1f}ms/step vs warm median {med:.1f}ms/step "
                        f"(s2={s2_s:.1f}s{vram_sfx})",
                        flush=True,
                    )
                    _release_cuda_stage_cache(device)
                    self.slow_events += 1
                    self.consecutive_slow += 1
            if not is_spike:
                self.consecutive_slow = 0
                self.warm_s2_ms_per_step.append(ms_per_step)
            if max_sec_per_song > 0.0 and (
                s2_s > max_sec_per_song or self.consecutive_slow >= 2
            ):
                raise RuntimeError(
                    f"E2E fail-fast aborted on {song_key}: s2={s2_s:.1f}s "
                    f"({ms_per_step:.1f}ms/step, limit={max_sec_per_song:.1f}s, "
                    f"consecutive_slow={self.consecutive_slow}, {vram_str or 'cpu'})"
                )

    def summary(self) -> dict[str, int]:
        cur = selection_eval.get_static_step_runner_stats()
        return {
            "vram_low_events": int(self.vram_low_events),
            "slow_events": int(self.slow_events),
            "quality_events": int(self.quality_events),
            "graph_captures": int(
                max(0, cur["captures"] - self.start_stats["captures"])
            ),
            "graph_hits": int(max(0, cur["hits"] - self.start_stats["hits"])),
            "graph_evictions": int(
                max(0, cur["evictions"] - self.start_stats["evictions"])
            ),
            "vram_guard_flushes": int(
                max(
                    0,
                    cur["vram_guard_flushes"] - self.start_stats["vram_guard_flushes"],
                )
            ),
            "nonfinite_events": int(
                max(0, cur["nonfinite_events"] - self.start_stats["nonfinite_events"])
            ),
        }


def _resolve_phase1_for_songs(
    song_groups: collections.abc.Sequence[E2eSongGroup],
    *,
    modes: collections.abc.Sequence[str],
    decoding: E2eDecodingConfig,
    onset_model: Any,
    cache: E2eStage1Cache,
    device: Any,
    timings_targets: collections.abc.Sequence[dict[str, float]],
    watchdog: _LivePerfWatchdog | None = None,
    progress: bool = False,
) -> list[
    tuple[
        E2eSongGroup,
        dict[str, beat_tracking.BeatGrid],
        dict[str, list[np.ndarray]],
    ]
]:
    """Resolve BeatGrid + Stage-1 onsets for all songs before entering Stage-2."""
    phase1_items: list[
        tuple[
            E2eSongGroup,
            dict[str, beat_tracking.BeatGrid],
            dict[str, list[np.ndarray]],
        ]
    ] = []
    n_total = len(song_groups)
    for song_idx, song in enumerate(song_groups, start=1):
        grids_by_mode: dict[str, beat_tracking.BeatGrid] = {}
        onsets_by_mode: dict[str, list[np.ndarray]] = {}
        song_bt = 0.0
        song_s1 = 0.0
        misses_before = int(cache.cache_misses)
        for mode in modes:
            t_bt = time.monotonic()
            grid = _resolve_grid_for_mode(
                song,
                mode=mode,
                decoding=decoding,
                cache=cache,
                device=device,
            )
            dt_bt = time.monotonic() - t_bt
            grids_by_mode[mode] = grid
            song_bt += dt_bt

            t_s1 = time.monotonic()
            onsets_by_mode[mode] = _resolve_song_onsets_for_mode(
                song,
                mode=mode,
                grid=grid,
                onset_model=onset_model,
                decoding=decoding,
                cache=cache,
                device=device,
            )
            dt_s1 = time.monotonic() - t_s1
            song_s1 += dt_s1
            for target_timings in timings_targets:
                target_timings["beat_track_s"] += dt_bt
                target_timings["stage1_s"] += dt_s1
                target_timings[f"mode_elapsed:{mode}"] += dt_bt + dt_s1
        if watchdog is not None:
            watchdog.record_phase1(
                song_idx,
                n_total,
                song.song_key,
                beat_s=song_bt,
                s1_s=song_s1,
                cache_hit=(int(cache.cache_misses) == misses_before),
                device=device,
                progress=progress,
            )
        phase1_items.append((song, grids_by_mode, onsets_by_mode))
    return phase1_items


def _evaluate_superbatch_with_decoding(
    items: collections.abc.Sequence[
        tuple[
            E2eSongGroup,
            dict[str, beat_tracking.BeatGrid],
            dict[str, list[np.ndarray]],
        ]
    ],
    *,
    modes: collections.abc.Sequence[str],
    cfg: E2eDecodingConfig,
    seed_list: tuple[int, ...],
    preloaded_per_song: collections.abc.Sequence[generator.PreloadedSelectionAudio],
    arrow_model: Any,
    max_batch_size: int,
    timings: dict[str, float],
    records_by_mode: dict[str, list[dict[str, Any]]],
    counts_by_mode: dict[str, dict[str, list[tuple[int, float, int]]]],
    compile_step_inductor: bool = False,
) -> tuple[float, int, int, int, float]:
    """Decode and score 1+ same-bucket songs in a single Stage-2 super-batch call."""
    if len(items) == 1:
        song, grids_by_mode, onsets_by_mode = items[0]
        return _evaluate_song_with_decoding(
            song,
            modes=modes,
            cfg=cfg,
            seed_list=seed_list,
            grids_by_mode=grids_by_mode,
            onsets_by_mode=onsets_by_mode,
            preloaded=preloaded_per_song[0],
            arrow_model=arrow_model,
            max_batch_size=max_batch_size,
            timings=timings,
            records_by_mode=records_by_mode,
            counts_by_mode=counts_by_mode,
            compile_step_inductor=compile_step_inductor,
        )

    flat_specs: list[tuple[np.ndarray, str, int, float]] = []
    flat_grids: list[beat_tracking.BeatGrid | None] = []
    flat_seeds: list[int] = []
    flat_audio_paths: list[str] = []
    flat_preloaded: list[generator.PreloadedSelectionAudio] = []
    flat_meta: list[
        tuple[E2eSongGroup, str, int, E2eChartGroundTruth, beat_tracking.BeatGrid]
    ] = []
    for (song, grids_by_mode, onsets_by_mode), preloaded in zip(
        items, preloaded_per_song, strict=True
    ):
        for mode in modes:
            grid = grids_by_mode[mode]
            chart_onsets = onsets_by_mode[mode]
            for seed_val in seed_list:
                for chart_idx, (chart, onsets) in enumerate(
                    zip(song.charts, chart_onsets, strict=True)
                ):
                    flat_specs.append(
                        (onsets, chart.difficulty, chart.meter, chart.target_density)
                    )
                    flat_grids.append(grid)
                    flat_seeds.append(int(seed_val) + chart_idx)
                    flat_audio_paths.append(song.audio_path)
                    flat_preloaded.append(preloaded)
                    flat_meta.append((song, mode, int(seed_val), chart, grid))

    if not flat_specs:
        return (0.0, 0, 0, 0, 0.0)

    first_song = items[0][0]
    first_grid = items[0][1][modes[0]]
    first_bpm = max(1, min(9999, int(round(first_grid.bpm))))
    t_s2 = time.monotonic()
    decoded_pack = generator.decode_pack_arrows_for_onsets(
        flat_specs,
        arrow_model=arrow_model,
        audio_path=first_song.audio_path,
        bpm=first_bpm,
        beat_grid=first_grid,
        beat_grids=flat_grids,
        audio_paths=flat_audio_paths,
        preloaded_audios=flat_preloaded,
        use_mert_cache=cfg.use_mert_cache,
        selection_greedy=cfg.selection_greedy,
        selection_temperature=cfg.selection_temperature,
        selection_top_p=cfg.selection_top_p,
        selection_kind_preserving_top_p=cfg.selection_kind_preserving_top_p,
        selection_hold_bias=cfg.selection_hold_bias,
        selection_rep_penalty=cfg.selection_rep_penalty,
        selection_rate_control=cfg.selection_rate_control,
        selection_crossover_penalty=cfg.selection_crossover_penalty,
        selection_doublestep_penalty=cfg.selection_doublestep_penalty,
        selection_precision=cfg.selection_precision,
        compile_selection_step=cfg.compile_selection_step,
        compile_step_inductor=compile_step_inductor,
        seeds=flat_seeds,
        max_batch_size=max_batch_size,
    )
    dt_s2 = time.monotonic() - t_s2
    timings["stage2_s"] += dt_s2
    per_mode_s2 = dt_s2 / float(len(modes))
    for mode in modes:
        timings[f"mode_elapsed:{mode}"] += per_mode_s2

    first_seed = int(seed_list[0])
    batch_max_streak = 0
    batch_max_fast_jack = 0.0
    for (song, mode, seed_val, chart, grid), (pred_times, pred_codes) in zip(
        flat_meta, decoded_pack, strict=True
    ):
        t_sc = time.monotonic()
        pred_beats = (
            grid.times_to_beats(pred_times)
            if pred_times.size > 0
            else np.zeros((0,), dtype=np.float64)
        )
        rec = score_generated_chart(
            pred_times,
            pred_codes,
            chart.gt_times_sec,
            chart.gt_arrow_codes,
            pred_beats=pred_beats,
            gt_beats=chart.gt_beats,
        )
        sm_stats = compute_sm_quantization_stats(pred_times, grid)
        rec.update(sm_stats)
        rec["song_key"] = song.song_key
        rec["difficulty"] = chart.difficulty
        rec["meter"] = chart.meter
        rec["seed_value"] = int(seed_val)
        records_by_mode[mode].append(rec)
        batch_max_streak = max(
            batch_max_streak, int(rec.get("max_same_panel_streak", 0))
        )
        batch_max_fast_jack = max(
            batch_max_fast_jack, float(rec.get("fast_jack_rate", 0.0))
        )
        if int(seed_val) == first_seed:
            counts_by_mode[mode][song.song_key].append(
                (chart.meter, chart.target_density, int(rec["n_pred_steps"]))
            )
        dt_sc = time.monotonic() - t_sc
        timings["scoring_s"] += dt_sc
        timings[f"mode_elapsed:{mode}"] += dt_sc

    max_steps = max((int(spec[0].size) for spec in flat_specs), default=0)
    return (
        dt_s2,
        len(flat_specs),
        max_steps,
        batch_max_streak,
        batch_max_fast_jack,
    )


def _evaluate_song_with_decoding(
    song: E2eSongGroup,
    *,
    modes: collections.abc.Sequence[str],
    cfg: E2eDecodingConfig,
    seed_list: tuple[int, ...],
    grids_by_mode: dict[str, beat_tracking.BeatGrid],
    onsets_by_mode: dict[str, list[np.ndarray]],
    preloaded: generator.PreloadedSelectionAudio,
    arrow_model: Any,
    max_batch_size: int = 16,
    timings: dict[str, float],
    records_by_mode: dict[str, list[dict[str, Any]]],
    counts_by_mode: dict[str, dict[str, list[tuple[int, float, int]]]],
    compile_step_inductor: bool = False,
) -> tuple[float, int, int, int, float]:
    """Decode and score one song across ``modes`` and ``seed_list`` in one Stage-2 call."""
    if not modes or not seed_list or not song.charts:
        return (0.0, 0, 0, 0, 0.0)

    flat_specs: list[tuple[np.ndarray, str, int, float]] = []
    flat_grids: list[beat_tracking.BeatGrid | None] = []
    flat_seeds: list[int] = []
    flat_meta: list[tuple[str, int, E2eChartGroundTruth, beat_tracking.BeatGrid]] = []
    for mode in modes:
        grid = grids_by_mode[mode]
        chart_onsets = onsets_by_mode[mode]
        for seed_val in seed_list:
            for chart_idx, (chart, onsets) in enumerate(
                zip(song.charts, chart_onsets, strict=True)
            ):
                flat_specs.append(
                    (onsets, chart.difficulty, chart.meter, chart.target_density)
                )
                flat_grids.append(grid)
                flat_seeds.append(int(seed_val) + chart_idx)
                flat_meta.append((mode, int(seed_val), chart, grid))

    first_grid = grids_by_mode[modes[0]]
    first_bpm = max(1, min(9999, int(round(first_grid.bpm))))
    t_s2 = time.monotonic()
    decoded_pack = generator.decode_pack_arrows_for_onsets(
        flat_specs,
        arrow_model=arrow_model,
        audio_path=song.audio_path,
        bpm=first_bpm,
        beat_grid=first_grid,
        beat_grids=flat_grids,
        preloaded_audio=preloaded,
        use_mert_cache=cfg.use_mert_cache,
        selection_greedy=cfg.selection_greedy,
        selection_temperature=cfg.selection_temperature,
        selection_top_p=cfg.selection_top_p,
        selection_kind_preserving_top_p=cfg.selection_kind_preserving_top_p,
        selection_hold_bias=cfg.selection_hold_bias,
        selection_rep_penalty=cfg.selection_rep_penalty,
        selection_rate_control=cfg.selection_rate_control,
        selection_crossover_penalty=cfg.selection_crossover_penalty,
        selection_doublestep_penalty=cfg.selection_doublestep_penalty,
        selection_precision=cfg.selection_precision,
        compile_selection_step=cfg.compile_selection_step,
        compile_step_inductor=compile_step_inductor,
        seeds=flat_seeds,
        max_batch_size=max_batch_size,
    )
    dt_s2 = time.monotonic() - t_s2
    timings["stage2_s"] += dt_s2
    per_mode_s2 = dt_s2 / float(len(modes))
    for mode in modes:
        timings[f"mode_elapsed:{mode}"] += per_mode_s2

    first_seed = int(seed_list[0])
    song_max_streak = 0
    song_max_fast_jack = 0.0
    for (mode, seed_val, chart, grid), (pred_times, pred_codes) in zip(
        flat_meta, decoded_pack, strict=True
    ):
        t_sc = time.monotonic()
        pred_beats = (
            grid.times_to_beats(pred_times)
            if pred_times.size > 0
            else np.zeros((0,), dtype=np.float64)
        )
        rec = score_generated_chart(
            pred_times,
            pred_codes,
            chart.gt_times_sec,
            chart.gt_arrow_codes,
            pred_beats=pred_beats,
            gt_beats=chart.gt_beats,
        )
        sm_stats = compute_sm_quantization_stats(pred_times, grid)
        rec.update(sm_stats)
        rec["song_key"] = song.song_key
        rec["difficulty"] = chart.difficulty
        rec["meter"] = chart.meter
        rec["seed_value"] = int(seed_val)
        records_by_mode[mode].append(rec)
        song_max_streak = max(song_max_streak, int(rec.get("max_same_panel_streak", 0)))
        song_max_fast_jack = max(
            song_max_fast_jack, float(rec.get("fast_jack_rate", 0.0))
        )
        if int(seed_val) == first_seed:
            counts_by_mode[mode][song.song_key].append(
                (chart.meter, chart.target_density, int(rec["n_pred_steps"]))
            )
        dt_sc = time.monotonic() - t_sc
        timings["scoring_s"] += dt_sc
        timings[f"mode_elapsed:{mode}"] += dt_sc

    max_steps = max((int(spec[0].size) for spec in flat_specs), default=0)
    return (dt_s2, len(flat_specs), max_steps, song_max_streak, song_max_fast_jack)


def evaluate_e2e_pipeline(
    song_groups: collections.abc.Sequence[E2eSongGroup],
    onset_model: Any,
    arrow_model: Any,
    *,
    modes: collections.abc.Sequence[str] = DEFAULT_E2E_MODES,
    decoding: E2eDecodingConfig | None = None,
    seeds: collections.abc.Sequence[int] | None = None,
    check_silence_fp: bool = False,
    device: Any = "cpu",
    cache_dir: str | pathlib.Path | None = None,
    onset_fingerprint: str = "",
    run_name: str = "",
    metadata: collections.abc.Mapping[str, Any] | None = None,
    progress: bool = False,
    max_sec_per_song: float = 0.0,
    stage2_batch_size: int = 0,
) -> dict[str, Any]:
    """Run end-to-end audio-to-chart evaluation in O(1)-song RAM with profiling & attribution.

    Args:
        song_groups: Sequence of :class:`E2eSongGroup` instances to evaluate.
        onset_model: Loaded Stage-1 placement model or ensemble wrapper.
        arrow_model: Loaded Stage-2 selection wrapper or ensemble wrapper.
        modes: Subset of :data:`VALID_E2E_MODES` to evaluate.
        decoding: Decoding settings (defaults to :class:`E2eDecodingConfig`).
        seeds: Optional sequence of random seeds averaged per chart.
        check_silence_fp: Run synthetic zero-audio Stage-1 silence-FP check when True.
        device: Target compute device (``"auto"``, ``"cuda"``, ``"cpu"``, etc.).
        cache_dir: Optional directory caching beat grids and Stage-1 onsets.
        onset_fingerprint: Fingerprint string invalidating Stage-1 cache on
            onset model or threshold changes.
        run_name: Optional identifier recorded in the report.
        metadata: Optional extra metadata dictionary recorded under ``"metadata"``.

    Returns:
        JSON-serializable evaluation report matching schema :data:`SCHEMA_VERSION`.

    Raises:
        ValueError: If ``modes`` is empty or contains an unknown mode.
    """
    if not modes:
        raise ValueError("modes must contain at least one mode")
    for mode in modes:
        if mode not in VALID_E2E_MODES:
            raise ValueError(f"Unsupported mode {mode!r}; expected {VALID_E2E_MODES}")

    cfg = decoding if decoding is not None else E2eDecodingConfig()
    seed_list = tuple(int(s) for s in seeds) if seeds else (int(cfg.seed),)
    target_device = runtime.resolve_device(device)
    cache = E2eStage1Cache(cache_dir, onset_fingerprint=onset_fingerprint)

    t_total_start = time.monotonic()
    timings: dict[str, float] = {
        "audio_load_s": 0.0,
        "beat_track_s": 0.0,
        "stage1_s": 0.0,
        "stage2_s": 0.0,
        "scoring_s": 0.0,
        **{f"mode_elapsed:{m}": 0.0 for m in modes},
    }
    records_by_mode: dict[str, list[dict[str, Any]]] = {m: [] for m in modes}
    counts_by_mode: dict[str, dict[str, list[tuple[int, float, int]]]] = {
        m: collections.defaultdict(list) for m in modes
    }

    watchdog = _LivePerfWatchdog()
    phase1_items = _resolve_phase1_for_songs(
        song_groups,
        modes=modes,
        decoding=cfg,
        onset_model=onset_model,
        cache=cache,
        device=target_device,
        timings_targets=(timings,),
        watchdog=watchdog,
        progress=progress,
    )

    silence_grounding: dict[str, Any] = {
        "checked": False,
        "silence_n_pred": 0,
        "passed": True,
    }
    if check_silence_fp:
        silence_grounding = check_stage1_silence_fp(
            onset_model, threshold=cfg.threshold, device=target_device
        )

    offloaded_stage1 = getattr(target_device, "type", None) == "cuda"
    if offloaded_stage1:
        _set_onset_model_device(onset_model, "cpu")
    _release_cuda_stage_cache(target_device)

    try:
        sorted_phase2 = sorted(
            phase1_items, key=lambda item: _song_stage2_sort_key(item[0], item[2])
        )
        superbatches = _group_phase2_superbatches(
            sorted_phase2,
            modes=modes,
            n_seeds=len(seed_list),
            stage2_batch_size=stage2_batch_size,
            device=target_device,
        )
        n_batches = len(superbatches)
        bucket_counts = collections.Counter(
            b_len for b_len, _cap, _items in superbatches
        )
        for sb_idx, (bucket_len, batch_cap, sb_items) in enumerate(
            superbatches, start=1
        ):
            t_audio = time.monotonic()
            preloaded_sb = [
                generator.preload_selection_audio_for_song(
                    s.audio_path,
                    arrow_model,
                    use_mert_cache=cfg.use_mert_cache,
                )
                for s, _g, _o in sb_items
            ]
            dt_audio = time.monotonic() - t_audio
            timings["audio_load_s"] += dt_audio
            stats_before = selection_eval.get_static_step_runner_stats()
            dt_s2, n_flat, max_steps, max_streak, max_fast_jack = (
                _evaluate_superbatch_with_decoding(
                    sb_items,
                    modes=modes,
                    cfg=cfg,
                    seed_list=seed_list,
                    preloaded_per_song=preloaded_sb,
                    arrow_model=arrow_model,
                    max_batch_size=batch_cap,
                    timings=timings,
                    records_by_mode=records_by_mode,
                    counts_by_mode=counts_by_mode,
                    compile_step_inductor=(bucket_counts[bucket_len] >= 3),
                )
            )
            stats_after = selection_eval.get_static_step_runner_stats()
            sb_label = (
                sb_items[0][0].song_key
                if len(sb_items) == 1
                else f"{sb_items[0][0].song_key}+{len(sb_items) - 1}"
            )
            watchdog.record_phase2(
                sb_idx,
                n_batches,
                sb_label,
                s2_s=dt_s2,
                audio_s=dt_audio,
                max_steps=max_steps,
                n_charts_flat=n_flat,
                bucket_len=bucket_len,
                graph_captures_delta=stats_after["captures"] - stats_before["captures"],
                nonfinite_delta=stats_after["nonfinite_events"]
                - stats_before["nonfinite_events"],
                max_streak=max_streak,
                max_fast_jack=max_fast_jack,
                device=target_device,
                progress=progress,
                max_sec_per_song=float(max_sec_per_song),
            )
            del preloaded_sb
    finally:
        if offloaded_stage1:
            _set_onset_model_device(onset_model, target_device)

    t_agg = time.monotonic()
    mode_summaries: dict[str, dict[str, Any]] = {}
    for mode in modes:
        summary = _aggregate_mode_results(
            records_by_mode[mode],
            song_chart_counts=counts_by_mode[mode],
            elapsed_sec=timings[f"mode_elapsed:{mode}"],
            n_songs=len(song_groups),
            seeds=seed_list,
        )
        if (
            mode == _MODE_E2E
            and silence_grounding["checked"]
            and not silence_grounding["passed"]
        ):
            failures = list(summary.get("guardrail_failures", []))
            if "silence_fp" not in failures:
                failures.append("silence_fp")
            summary["guardrail_failures"] = failures
            summary["guardrails_pass"] = False
        mode_summaries[mode] = summary

    attribution = compute_stage_attribution(mode_summaries)
    timings["scoring_s"] += time.monotonic() - t_agg
    total_eval_s = time.monotonic() - t_total_start

    perf_profile = build_perf_profile(
        total_eval_s=total_eval_s,
        audio_load_s=timings["audio_load_s"],
        beat_track_s=timings["beat_track_s"],
        stage1_s=timings["stage1_s"],
        stage2_s=timings["stage2_s"],
        scoring_s=timings["scoring_s"],
        cache_hits=cache.cache_hits,
        cache_misses=cache.cache_misses,
        n_songs=len(song_groups),
        n_stage1_passes=max(1, sum(1 for m in modes if m != _MODE_ORACLE_ONSETS)),
        n_stage2_passes=max(1, len(modes) * len(seed_list)),
    )
    perf_profile["live_watchdog"] = watchdog.summary()
    started_utc = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "schema_version": SCHEMA_VERSION,
        "run_name": run_name,
        "started_utc": started_utc,
        "n_songs": len(song_groups),
        "n_charts": sum(len(s.charts) for s in song_groups),
        "modes": mode_summaries,
        "attribution": attribution,
        "silence_grounding": silence_grounding,
        "perf_profile": perf_profile,
        "decoding": dataclasses.asdict(cfg),
        "cache_stats": {
            "enabled": cache_dir is not None,
            "cache_dir": str(cache_dir) if cache_dir is not None else "",
            "hits": int(cache.cache_hits),
            "misses": int(cache.cache_misses),
        },
        "metadata": dict(metadata) if metadata is not None else {},
    }


def evaluate_e2e_decoding_sweep(
    song_groups: collections.abc.Sequence[E2eSongGroup],
    onset_model: Any,
    arrow_model: Any,
    decoding_configs: collections.abc.Sequence[E2eDecodingConfig],
    *,
    modes: collections.abc.Sequence[str] = (_MODE_E2E,),
    seeds: collections.abc.Sequence[int] | None = None,
    device: Any = "cpu",
    cache_dir: str | pathlib.Path | None = None,
    onset_fingerprint: str = "",
    run_name_prefix: str = "sweep",
    progress: bool = False,
    max_sec_per_song: float = 0.0,
) -> list[dict[str, Any]]:
    """Sweep multiple POST decoding configs in memory, sharing Stage-1 and song audio.

    Args:
        song_groups: Sequence of :class:`E2eSongGroup` instances to evaluate.
        onset_model: Loaded Stage-1 placement model or ensemble wrapper.
        arrow_model: Loaded Stage-2 selection wrapper or ensemble wrapper.
        decoding_configs: Non-empty sequence of candidate :class:`E2eDecodingConfig`s.
        modes: Subset of :data:`VALID_E2E_MODES` to evaluate (defaults to ``("e2e",)``).
        seeds: Optional sequence of random seeds averaged per chart.
        device: Target compute device.
        cache_dir: Optional directory caching beat grids and Stage-1 onsets.
        onset_fingerprint: Stage-1 cache fingerprint string.
        run_name_prefix: Prefix for generated candidate ``run_name`` labels.

    Returns:
        List of ``e2e_eval_v1`` report dicts matching ``decoding_configs`` order.

    Raises:
        ValueError: If ``decoding_configs`` or ``modes`` is empty, or ``modes`` invalid.
    """
    if not decoding_configs:
        raise ValueError("decoding_configs must contain at least one config")
    if not modes:
        raise ValueError("modes must contain at least one mode")
    for mode in modes:
        if mode not in VALID_E2E_MODES:
            raise ValueError(f"Unsupported mode {mode!r}; expected {VALID_E2E_MODES}")

    target_device = runtime.resolve_device(device)
    base_cfg = decoding_configs[0]
    cache = E2eStage1Cache(cache_dir, onset_fingerprint=onset_fingerprint)

    n_cand = len(decoding_configs)
    timings_list: list[dict[str, float]] = [
        {
            "audio_load_s": 0.0,
            "beat_track_s": 0.0,
            "stage1_s": 0.0,
            "stage2_s": 0.0,
            "scoring_s": 0.0,
            **{f"mode_elapsed:{m}": 0.0 for m in modes},
        }
        for _ in range(n_cand)
    ]
    records_list: list[dict[str, list[dict[str, Any]]]] = [
        {m: [] for m in modes} for _ in range(n_cand)
    ]
    counts_list: list[dict[str, dict[str, list[tuple[int, float, int]]]]] = [
        {m: collections.defaultdict(list) for m in modes} for _ in range(n_cand)
    ]

    t_start = time.monotonic()
    watchdog = _LivePerfWatchdog()
    phase1_items = _resolve_phase1_for_songs(
        song_groups,
        modes=modes,
        decoding=base_cfg,
        onset_model=onset_model,
        cache=cache,
        device=target_device,
        timings_targets=timings_list,
        watchdog=watchdog,
        progress=progress,
    )
    offloaded_stage1 = getattr(target_device, "type", None) == "cuda"
    if offloaded_stage1:
        _set_onset_model_device(onset_model, "cpu")
    _release_cuda_stage_cache(target_device)

    try:
        sorted_phase2 = sorted(
            phase1_items, key=lambda item: _song_stage2_sort_key(item[0], item[2])
        )
        n_phase2 = len(sorted_phase2)
        sweep_bucket_counts = collections.Counter(
            _song_stage2_sort_key(song, onsets_by_mode)[0]
            for song, _grids, onsets_by_mode in sorted_phase2
        )
        for song_idx, (song, grids_by_mode, onsets_by_mode) in enumerate(
            sorted_phase2, start=1
        ):
            bucket_len, _max_onsets, _song_key = _song_stage2_sort_key(
                song, onsets_by_mode
            )
            t_audio = time.monotonic()
            preloaded = generator.preload_selection_audio_for_song(
                song.audio_path,
                arrow_model,
                use_mert_cache=base_cfg.use_mert_cache,
            )
            dt_audio = time.monotonic() - t_audio

            song_s2_total = 0.0
            song_n_flat = 0
            song_max_steps = 0
            song_max_streak = 0
            song_max_jack = 0.0
            stats_before = selection_eval.get_static_step_runner_stats()
            use_sweep_inductor = (sweep_bucket_counts[bucket_len] * n_cand) >= 3
            for c_idx, cand_cfg in enumerate(decoding_configs):
                timings_list[c_idx]["audio_load_s"] += dt_audio
                cand_seeds = (
                    tuple(int(s) for s in seeds) if seeds else (int(cand_cfg.seed),)
                )
                dt_s2, n_flat, max_steps, max_streak, max_jack = (
                    _evaluate_song_with_decoding(
                        song,
                        modes=modes,
                        cfg=cand_cfg,
                        seed_list=cand_seeds,
                        grids_by_mode=grids_by_mode,
                        onsets_by_mode=onsets_by_mode,
                        preloaded=preloaded,
                        arrow_model=arrow_model,
                        timings=timings_list[c_idx],
                        records_by_mode=records_list[c_idx],
                        counts_by_mode=counts_list[c_idx],
                        compile_step_inductor=use_sweep_inductor,
                    )
                )
                song_s2_total += dt_s2
                song_n_flat += n_flat
                song_max_steps = max(song_max_steps, max_steps)
                song_max_streak = max(song_max_streak, max_streak)
                song_max_jack = max(song_max_jack, max_jack)
            stats_after = selection_eval.get_static_step_runner_stats()
            watchdog.record_phase2(
                song_idx,
                n_phase2,
                song.song_key,
                s2_s=song_s2_total,
                audio_s=dt_audio,
                max_steps=song_max_steps,
                n_charts_flat=song_n_flat,
                bucket_len=bucket_len,
                graph_captures_delta=stats_after["captures"] - stats_before["captures"],
                nonfinite_delta=stats_after["nonfinite_events"]
                - stats_before["nonfinite_events"],
                max_streak=song_max_streak,
                max_fast_jack=song_max_jack,
                device=target_device,
                progress=progress,
                max_sec_per_song=float(max_sec_per_song),
            )
            del preloaded
    finally:
        if offloaded_stage1:
            _set_onset_model_device(onset_model, target_device)

    total_wall = time.monotonic() - t_start
    watchdog_summary = watchdog.summary()
    started_utc = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    reports: list[dict[str, Any]] = []
    for c_idx, cand_cfg in enumerate(decoding_configs):
        cand_seeds = tuple(int(s) for s in seeds) if seeds else (int(cand_cfg.seed),)
        mode_summaries = {
            mode: _aggregate_mode_results(
                records_list[c_idx][mode],
                song_chart_counts=counts_list[c_idx][mode],
                elapsed_sec=timings_list[c_idx][f"mode_elapsed:{mode}"],
                n_songs=len(song_groups),
                seeds=cand_seeds,
            )
            for mode in modes
        }
        cand_total = (
            timings_list[c_idx]["audio_load_s"]
            + timings_list[c_idx]["beat_track_s"]
            + timings_list[c_idx]["stage1_s"]
            + timings_list[c_idx]["stage2_s"]
            + timings_list[c_idx]["scoring_s"]
        )
        reports.append(
            {
                "schema_version": SCHEMA_VERSION,
                "run_name": f"{run_name_prefix}_{c_idx}",
                "started_utc": started_utc,
                "n_songs": len(song_groups),
                "n_charts": sum(len(s.charts) for s in song_groups),
                "modes": mode_summaries,
                "attribution": compute_stage_attribution(mode_summaries),
                "silence_grounding": {
                    "checked": False,
                    "silence_n_pred": 0,
                    "passed": True,
                },
                "perf_profile": {
                    **build_perf_profile(
                        total_eval_s=cand_total,
                        audio_load_s=timings_list[c_idx]["audio_load_s"],
                        beat_track_s=timings_list[c_idx]["beat_track_s"],
                        stage1_s=timings_list[c_idx]["stage1_s"],
                        stage2_s=timings_list[c_idx]["stage2_s"],
                        scoring_s=timings_list[c_idx]["scoring_s"],
                        cache_hits=cache.cache_hits,
                        cache_misses=cache.cache_misses,
                        n_songs=len(song_groups),
                        n_stage1_passes=max(
                            1, sum(1 for m in modes if m != _MODE_ORACLE_ONSETS)
                        ),
                        n_stage2_passes=max(1, len(modes) * len(cand_seeds)),
                    ),
                    "live_watchdog": watchdog_summary,
                },
                "decoding": dataclasses.asdict(cand_cfg),
                "cache_stats": {
                    "enabled": cache_dir is not None,
                    "cache_dir": str(cache_dir) if cache_dir is not None else "",
                    "hits": int(cache.cache_hits),
                    "misses": int(cache.cache_misses),
                },
                "metadata": {"sweep_index": c_idx, "sweep_wall_s": float(total_wall)},
            }
        )
    return reports


__all__ = [
    "DEFAULT_E2E_MODES",
    "E2eChartGroundTruth",
    "E2eDecodingConfig",
    "E2eSongGroup",
    "E2eStage1Cache",
    "MAX_DOUBLESTEP_RATE_FLOOR",
    "MAX_FAST_JACK_RATE_FLOOR",
    "MAX_SAME_PANEL_STREAK",
    "MIN_ARROW_DIST_MATCH",
    "MIN_PACK_MONOTONICITY",
    "MIN_PANEL_ENTROPY",
    "SCHEMA_VERSION",
    "VALID_E2E_MODES",
    "WEIGHT_ALIGNMENT",
    "WEIGHT_DENSITY",
    "WEIGHT_PLAYABILITY",
    "WEIGHT_TIMING",
    "build_perf_profile",
    "check_stage1_silence_fp",
    "compute_e2e_score",
    "compute_pack_monotonicity",
    "compute_sm_quantization_stats",
    "compute_stage_attribution",
    "evaluate_e2e_decoding_sweep",
    "evaluate_e2e_pipeline",
    "jsd_similarity_from_counts",
    "load_e2e_song_groups",
    "max_same_panel_streak",
    "score_generated_chart",
]
