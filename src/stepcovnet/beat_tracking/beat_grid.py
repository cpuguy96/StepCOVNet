"""BeatGrid dataclass, tracker constants, cached audio loading, and hook resolution."""

from __future__ import annotations

import dataclasses
import pathlib
from typing import Any

import librosa
import numpy as np

from stepcovnet import runtime
from stepcovnet.core import constants


def resolve_facade_hook(name: str, default: Any) -> Any:
    """Resolve ``name`` on the ``stepcovnet.beat_tracking`` facade if patched in tests."""
    return runtime.facade.resolve_facade_hook("stepcovnet.beat_tracking", name, default)


TRACKER_AUTO = "auto"


TRACKER_BEAT_THIS = "beat_this"


TRACKER_LIBROSA = "librosa"


TRACKER_FALLBACK = "fallback"


VALID_TRACKERS = (TRACKER_AUTO, TRACKER_BEAT_THIS, TRACKER_LIBROSA)


DEFAULT_MERT_LAYERS: tuple[int, ...] = (2, 6, 10, 16)


DEFAULT_MERT_CACHE_SUFFIX = ".mert_l2_6_10_16.npy"


DEFAULT_SILENCE_REL_DB: float = -40.0


DEFAULT_SILENCE_ABS_DB: float = -50.0


DEFAULT_SILENCE_WINDOW_SEC: float = 0.15

MIN_BPM_PLATEAU_BEATS: int = 4

MAX_PLAUSIBLE_SEGMENT_BPM: float = 250.0

BPM_SPIKE_RATIO: float = 1.6

MAX_FAST_BURST_BEATS: int = 16

NEIGHBOR_JUMP_RATIO: float = 1.35

SHORT_SPIKE_MAX_BEATS: int = 2

SHORT_SPIKE_NEIGHBOR_JUMP_RATIO: float = 1.18


def _weighted_median_bpm(segs: list[tuple[int, int, float]]) -> float:
    """Return beat-span-weighted median BPM across ``(start_idx, end_idx, bpm)`` segments.

    Args:
        segs: Non-empty list of ``(start_idx, end_idx, bpm)`` tuples.
    """
    ordered = sorted(segs, key=lambda s: s[2])
    weights = np.array([max(1, s[1] - s[0]) for s in ordered], dtype=np.float64)
    cum = np.cumsum(weights)
    idx = int(np.searchsorted(cum, cum[-1] * 0.5, side="left"))
    return float(ordered[min(idx, len(ordered) - 1)][2])


def _seg_bpm_from_times(bt: np.ndarray, start_idx: int, end_idx: int) -> float:
    """Compute exact elapsed-time-preserving BPM over ``[start_idx, end_idx]``.

    Args:
        bt: Strictly increasing 1-D beat timestamps in seconds.
        start_idx: Start beat index (inclusive).
        end_idx: End beat index (inclusive, ``end_idx > start_idx``).

    Returns:
        Elapsed-time-preserving tempo in BPM.
    """
    seg_ibi = max(
        (float(bt[end_idx]) - float(bt[start_idx])) / float(end_idx - start_idx),
        1e-4,
    )
    return 60.0 / seg_ibi


def _bpm_ratio(bpm_a: float, bpm_b: float) -> float:
    """Return symmetric tempo ratio ``>= 1.0`` between two positive BPM values.

    Args:
        bpm_a: First tempo in BPM.
        bpm_b: Second tempo in BPM.
    """
    return max(bpm_a / max(bpm_b, 1e-6), bpm_b / max(bpm_a, 1e-6))


def _has_direction_reversal(
    raw_segs: list[tuple[int, int, float]],
    start_idx: int,
    end_idx: int,
) -> bool:
    """Return True when a short segment run oscillates rather than ramping monotonically.

    Args:
        raw_segs: Full list of ``(start_idx, end_idx, bpm)`` segments.
        start_idx: First segment index in the candidate short run.
        end_idx: Exclusive end segment index of the candidate short run.
    """
    seq_lo = max(0, start_idx - 1)
    seq_hi = min(len(raw_segs), end_idx + 1)
    bpms = [raw_segs[k][2] for k in range(seq_lo, seq_hi)]
    prev_dir = 0
    for a, b in zip(bpms, bpms[1:], strict=False):
        diff = b - a
        if abs(diff) <= 1e-6:
            continue
        cur_dir = 1 if diff > 0.0 else -1
        if prev_dir != 0 and cur_dir != prev_dir:
            return True
        prev_dir = cur_dir
    return False


def _filter_transient_bpm_spikes(
    raw_segs: list[tuple[int, int, float]],
    bt: np.ndarray,
    *,
    min_plateau_beats: int = MIN_BPM_PLATEAU_BEATS,
    max_bpm: float = MAX_PLAUSIBLE_SEGMENT_BPM,
    spike_ratio: float = BPM_SPIKE_RATIO,
    max_fast_burst_beats: int = MAX_FAST_BURST_BEATS,
    neighbor_jump_ratio: float = NEIGHBOR_JUMP_RATIO,
) -> list[tuple[int, int, float]]:
    """Collapse transient BPM spikes, fast double-time bursts, and short ping-pongs.

    Preserves smooth monotonic multi-segment ramps and legitimate fast-tempo
    tracks whose median tempo exceeds ``max_bpm``.

    Args:
        raw_segs: Raw ``(start_idx, end_idx, bpm)`` segments from greedy linear
            segmentation.
        bt: Strictly increasing 1-D beat timestamps in seconds.
        min_plateau_beats: Minimum beat span for a stable tempo plateau.
        max_bpm: Upper plausible segment BPM when track median ``<= max_bpm``.
        spike_ratio: Multiplicative deviation ratio from median BPM marking an
            extreme short spike.
        max_fast_burst_beats: Maximum span for collapsing ``> max_bpm``
            double-time bursts when track median ``<= max_bpm``.
        neighbor_jump_ratio: Symmetric BPM jump ratio vs both adjacent segments
            marking an isolated short whiplash glitch.

    Returns:
        Filtered ``(start_idx, end_idx, bpm)`` list preserving beat alignment.
    """
    if len(raw_segs) <= 1:
        return raw_segs
    med_bpm = _weighted_median_bpm(raw_segs)
    max_b = float(max_bpm)
    enforce_max_b = med_bpm <= max_b
    lo_b = med_bpm / float(spike_ratio)
    hi_b = med_bpm * float(spike_ratio)
    min_plat = max(1, int(min_plateau_beats))
    absorb_min_plat = max(2, min_plat)
    max_fast = int(max_fast_burst_beats)
    jump_ratio = float(neighbor_jump_ratio)
    n_segs = len(raw_segs)

    is_short = [(s_j - s_i) < min_plat for s_i, s_j, _ in raw_segs]
    is_ext = [
        (enforce_max_b and s_bpm > max_b and (s_j - s_i) < max_fast)
        or (
            (s_j - s_i) < min_plat
            and ((enforce_max_b and s_bpm > max_b) or s_bpm >= hi_b or s_bpm <= lo_b)
        )
        for s_i, s_j, s_bpm in raw_segs
    ]
    is_jump = [
        is_short[k]
        and k > 0
        and k + 1 < n_segs
        and (raw_segs[k][2] - raw_segs[k - 1][2])
        * (raw_segs[k][2] - raw_segs[k + 1][2])
        > 0.0
        and _bpm_ratio(raw_segs[k][2], raw_segs[k - 1][2])
        >= (
            min(jump_ratio, SHORT_SPIKE_NEIGHBOR_JUMP_RATIO)
            if (raw_segs[k][1] - raw_segs[k][0]) <= SHORT_SPIKE_MAX_BEATS
            else jump_ratio
        )
        and _bpm_ratio(raw_segs[k][2], raw_segs[k + 1][2])
        >= (
            min(jump_ratio, SHORT_SPIKE_NEIGHBOR_JUMP_RATIO)
            if (raw_segs[k][1] - raw_segs[k][0]) <= SHORT_SPIKE_MAX_BEATS
            else jump_ratio
        )
        for k in range(n_segs)
    ]

    flag = [False] * n_segs
    idx = 0
    while idx < n_segs:
        if is_ext[idx] or is_short[idx]:
            end = idx
            trigger = False
            while end < n_segs and (is_ext[end] or is_short[end]):
                if is_ext[end] or is_jump[end]:
                    trigger = True
                end += 1
            if trigger or (
                (end - idx) >= 2 and _has_direction_reversal(raw_segs, idx, end)
            ):
                for k in range(idx, end):
                    flag[k] = True
            idx = end
        else:
            idx += 1

    if not any(flag):
        return raw_segs

    segs: list[tuple[int, int, float]] = [
        (int(s_i), int(s_j), float(s_bpm)) for s_i, s_j, s_bpm in raw_segs
    ]
    out: list[tuple[int, int, float, bool]] = []
    idx = 0
    while idx < n_segs:
        if not flag[idx]:
            s_i, s_j, s_bpm = segs[idx]
            out.append((s_i, s_j, s_bpm, False))
            idx += 1
            continue
        run_end = idx
        while run_end < n_segs and flag[run_end]:
            run_end += 1
        seg_i = segs[idx][0]
        seg_j = segs[run_end - 1][1]
        seg_bpm = _seg_bpm_from_times(bt, seg_i, seg_j)

        too_fast = enforce_max_b and seg_bpm > max_b
        if (
            not out
            and run_end < n_segs
            and ((seg_j - seg_i) < min_plat or too_fast or seg_bpm < lo_b)
        ):
            _p_i, p_j, p_bpm = segs[run_end]
            if lo_b <= p_bpm and (not enforce_max_b or p_bpm <= max_b):
                # Project the first stable plateau backward so all plateau beats
                # align to 0.0 ms error when anchored at bt[p_j].
                out.append((seg_i, p_j, p_bpm, True))
                idx = run_end + 1
                continue

        if (
            (seg_j - seg_i) < min_plat
            and lo_b <= seg_bpm
            and (not enforce_max_b or seg_bpm <= max_b)
            and out
            and run_end < n_segs
        ):
            l_bpm = out[-1][2]
            r_bpm = segs[run_end][2]
            r_ok = not (enforce_max_b and r_bpm > max_b + 1e-6)
            l_ok = not (enforce_max_b and l_bpm > max_b + 1e-6)
            eff_jump_ratio = (
                min(jump_ratio, SHORT_SPIKE_NEIGHBOR_JUMP_RATIO)
                if (seg_j - seg_i) <= SHORT_SPIKE_MAX_BEATS
                else jump_ratio
            )
            if (
                (r_ok or l_ok)
                and (seg_bpm - l_bpm) * (seg_bpm - r_bpm) > 0.0
                and _bpm_ratio(seg_bpm, l_bpm) >= eff_jump_ratio
                and _bpm_ratio(seg_bpm, r_bpm) >= eff_jump_ratio
            ):
                if r_ok and (
                    not l_ok or _bpm_ratio(seg_bpm, r_bpm) <= _bpm_ratio(seg_bpm, l_bpm)
                ):
                    r_i, r_j, _r_bpm = segs[run_end]
                    rem_bpm = (
                        _seg_bpm_from_times(bt, seg_j + 1, r_j)
                        if r_j - r_i > min_plat
                        else 0.0
                    )
                    if r_j - r_i <= min_plat or (
                        enforce_max_b and rem_bpm >= max_b - 1e-6
                    ):
                        seg_j = r_j
                        run_end += 1
                    else:
                        seg_j += 1
                        segs[run_end] = (seg_j, r_j, rem_bpm)
                else:
                    p_i, p_j, p_bpm, p_proj = out.pop()
                    new_bpm = (
                        (p_bpm if p_proj else _seg_bpm_from_times(bt, p_i, p_j - 1))
                        if p_j - p_i > min_plat
                        else 0.0
                    )
                    if p_j - p_i <= min_plat or (
                        enforce_max_b and new_bpm >= max_b - 1e-6
                    ):
                        seg_i = p_i
                    else:
                        p_j -= 1
                        seg_i -= 1
                        out.append((p_i, p_j, new_bpm, p_proj))
                seg_bpm = _seg_bpm_from_times(bt, seg_i, seg_j)

        while (enforce_max_b and seg_bpm > max_b) or (
            seg_bpm < lo_b and (seg_j - seg_i) < min_plat
        ):
            need_slower = enforce_max_b and seg_bpm > max_b
            can_right = run_end < n_segs and (
                (flag[run_end] or segs[run_end][2] < max_b - 1e-6)
                if need_slower
                else (
                    segs[run_end][2] > lo_b + 1e-6
                    and (not enforce_max_b or segs[run_end][2] <= max_b + 1e-6)
                )
            )
            can_left = bool(out) and (
                out[-1][2] < max_b - 1e-6
                if need_slower
                else (
                    out[-1][2] > lo_b + 1e-6
                    and (not enforce_max_b or out[-1][2] <= max_b + 1e-6)
                )
            )
            if can_right:
                r_i, r_j, _r_bpm = segs[run_end]
                rem_bpm = (
                    _seg_bpm_from_times(bt, seg_j + 1, r_j)
                    if r_j - r_i >= absorb_min_plat
                    else 0.0
                )
                if r_j - r_i < absorb_min_plat or (
                    enforce_max_b and rem_bpm >= max_b - 1e-6
                ):
                    # Absorb short bracketing segment (or near-max_b neighbor whose
                    # post-peel remainder would exceed max_b) in full.
                    seg_j = r_j
                    run_end += 1
                else:
                    seg_j += 1
                    segs[run_end] = (seg_j, r_j, rem_bpm)
            elif can_left:
                p_i, p_j, p_bpm, p_proj = out.pop()
                new_bpm = (
                    (p_bpm if p_proj else _seg_bpm_from_times(bt, p_i, p_j - 1))
                    if p_j - p_i >= absorb_min_plat
                    else 0.0
                )
                if p_j - p_i < absorb_min_plat or (
                    enforce_max_b and new_bpm >= max_b - 1e-6
                ):
                    seg_i = p_i
                else:
                    p_j -= 1
                    seg_i -= 1
                    # Keep projected plateau BPM when peeling its trailing beat
                    # so unaligned bt[0] never corrupts opening plateau sync.
                    out.append((p_i, p_j, new_bpm, p_proj))
            else:
                break
            seg_bpm = _seg_bpm_from_times(bt, seg_i, seg_j)
        out.append((seg_i, seg_j, seg_bpm, False))
        idx = run_end
    return [(s_i, s_j, s_bpm) for s_i, s_j, s_bpm, _proj in out]


def load_mono_audio_cached(
    audio_path: str | pathlib.Path,
    *,
    sr: int = constants.TARGET_SR,
) -> tuple[np.ndarray, int]:
    """Decode mono audio with bounded LRU reuse across pipeline stages."""
    return runtime.load_mono_audio_cached(audio_path, sr=int(sr), load_fn=librosa.load)


_BEATS_PER_BAR: int = 4
_MIN_DOMINANT_DB_VOTES: int = 4
_DOMINANT_DB_RATIO: int = 2
_DB_PHASE_MIN_TOL_SEC: float = 0.08
_DB_PHASE_IBI_FRAC: float = 0.35
_DB_PHASE_TOL_EPS_SEC: float = 1e-12


def match_downbeats_to_beats(
    beat_times: np.ndarray,
    downbeat_times: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted finite downbeats and their matched nearest beat indices.

    Matches every finite timestamp in ``downbeat_times`` to its nearest beat in
    ``beat_times`` within the purely local tolerance
    ``min(max(0.08, 0.35 * local_ibi), 0.5 * local_ibi) + 1e-12``, where
    ``local_ibi`` is the smaller adjacent inter-beat interval at the matched
    beat (or ``0.08 + 1e-12`` for a single-beat grid).

    Args:
        beat_times: 1-D strictly increasing finite beat timestamps in seconds.
        downbeat_times: 1-D downbeat timestamps in seconds.

    Returns:
        Tuple ``(matched_db_times, matched_beat_indices)`` containing only
        downbeats within tolerance, sorted by timestamp.
    """
    bt = np.asarray(beat_times, dtype=np.float64).reshape(-1)
    db = np.asarray(downbeat_times, dtype=np.float64).reshape(-1)
    empty_t = np.zeros(0, dtype=np.float64)
    empty_i = np.zeros(0, dtype=np.intp)
    if bt.size == 0 or db.size == 0 or not np.all(np.isfinite(bt)):
        return empty_t, empty_i
    diffs = np.diff(bt) if bt.size >= 2 else np.zeros(0, dtype=np.float64)
    if diffs.size > 0 and not (
        bool(np.all(np.isfinite(diffs))) and bool(np.all(diffs > 0.0))
    ):
        return empty_t, empty_i
    db_fin = np.sort(db[np.isfinite(db)])
    if db_fin.size == 0:
        return empty_t, empty_i
    ins = np.searchsorted(bt, db_fin)
    right = np.minimum(ins, bt.size - 1)
    left = np.maximum(ins - 1, 0)
    use_right = np.abs(bt[right] - db_fin) < np.abs(bt[left] - db_fin)
    nearest = np.where(use_right, right, left)
    if diffs.size > 0:
        left_d = diffs[np.maximum(nearest - 1, 0)]
        right_d = diffs[np.minimum(nearest, diffs.size - 1)]
        local_ibi = np.minimum(left_d, right_d)
        local_tol = np.maximum(_DB_PHASE_MIN_TOL_SEC, _DB_PHASE_IBI_FRAC * local_ibi)
        per_db_tol: float | np.ndarray = (
            np.minimum(local_tol, 0.5 * local_ibi) + _DB_PHASE_TOL_EPS_SEC
        )
    else:
        per_db_tol = _DB_PHASE_MIN_TOL_SEC + _DB_PHASE_TOL_EPS_SEC
    keep = np.abs(bt[nearest] - db_fin) <= per_db_tol
    return db_fin[keep], nearest[keep].astype(np.intp, copy=False)


def dominant_phase_from_matched_indices(
    n_beats: int,
    matched_idx: np.ndarray,
) -> int | None:
    """Return consensus ``mod 4`` phase from pre-matched sorted beat indices.

    Overturns the earliest matched downbeat's ``mod 4`` phase only when another
    phase holds the unique mode with at least ``4`` distinct matched beat
    indices and at least ``2x`` the earliest phase's count. Returns ``None``
    when ``n_beats < 4``, ``matched_idx`` is empty, or no index lies in
    ``[0, n_beats)``.

    Args:
        n_beats: Total number of beats in the grid.
        matched_idx: 1-D integer sequence of matched beat indices ordered by
            timestamp.

    Raises:
        TypeError: If ``matched_idx`` does not have an integer dtype.
    """
    arr = np.asarray(matched_idx).reshape(-1)
    if not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"matched_idx must have integer dtype, got {arr.dtype}")
    if n_beats < _BEATS_PER_BAR or arr.size == 0:
        return None
    valid = arr[(arr >= 0) & (arr < int(n_beats))].astype(np.intp, copy=False)
    if valid.size == 0:
        return None
    db0_phase = int(valid[0]) % _BEATS_PER_BAR
    uniq_matched = np.unique(valid)
    votes = np.bincount(np.mod(uniq_matched, _BEATS_PER_BAR), minlength=_BEATS_PER_BAR)
    best_phase = int(np.argmax(votes))
    best_cnt = int(votes[best_phase])
    db0_cnt = int(votes[db0_phase])
    if (
        best_phase != db0_phase
        and best_cnt >= _MIN_DOMINANT_DB_VOTES
        and best_cnt >= _DOMINANT_DB_RATIO * db0_cnt
        and int(np.sum(votes == best_cnt)) == 1
    ):
        return best_phase
    return db0_phase


def dominant_downbeat_phase_idx(
    beat_times: np.ndarray,
    downbeat_times: np.ndarray,
) -> int | None:
    """Return consensus downbeat ``mod 4`` beat phase, guarding against noisy intros.

    Matches finite downbeats via :func:`match_downbeats_to_beats` and counts
    deduplicated beat-index votes across ``idx % 4``. Preserves the earliest
    matched downbeat's phase unless another phase is the unique mode with
    ``>= 4`` unique votes and ``>= 2x`` the earliest phase's vote count.

    Args:
        beat_times: 1-D sorted beat timestamps in seconds.
        downbeat_times: 1-D downbeat timestamps in seconds.

    Returns:
        Winning phase in ``{0, 1, 2, 3}``, or ``None`` when no downbeats match
        or ``beat_times`` has fewer than 4 beats.
    """
    bt = np.asarray(beat_times, dtype=np.float64).reshape(-1)
    if bt.size < 4:
        return None
    _, matched = match_downbeats_to_beats(bt, downbeat_times)
    return dominant_phase_from_matched_indices(int(bt.size), matched)


@dataclasses.dataclass(frozen=True)
class BeatGrid:
    """Estimated beat and downbeat timestamps for an audio track.

    Attributes:
        beat_times: Strictly increasing 1D float64 beat timestamps in seconds.
        downbeat_times: 1D float64 downbeat timestamps in seconds (may be empty).
        bpm: Tempo in beats per minute derived from ``beat_times``.
        tracker: Backend name that produced this grid (``beat_this``,
            ``librosa``, ``fallback``, or ``oracle``).
    """

    beat_times: np.ndarray
    downbeat_times: np.ndarray
    bpm: float
    tracker: str

    def __post_init__(self) -> None:
        """Validate that the beat grid contains at least two strictly increasing beats.

        Raises:
            ValueError: If ``beat_times`` has fewer than two entries or ``bpm <= 0``.
        """
        bt = np.asarray(self.beat_times, dtype=np.float64).reshape(-1)
        if bt.size < 2:
            raise ValueError(
                f"BeatGrid requires at least 2 beats, got {bt.size} from {self.tracker!r}"
            )
        if not np.all(np.diff(bt) > 0.0):
            raise ValueError("BeatGrid.beat_times must be strictly increasing")
        if not (self.bpm > 0.0 and np.isfinite(self.bpm)):
            raise ValueError(f"BeatGrid.bpm must be positive finite, got {self.bpm}")

    @property
    def n_beats(self) -> int:
        """Number of beat intervals represented by this grid."""
        return int(self.beat_times.size)

    @property
    def beat_times_with_end(self) -> np.ndarray:
        """Beat start times plus an exclusive end timestamp (length ``n_beats + 1``)."""
        bt = np.asarray(self.beat_times, dtype=np.float64).reshape(-1)
        median_ibi = float(np.median(np.diff(bt)))
        return np.concatenate([bt, [bt[-1] + median_ibi]])

    def per_beat_bpm(
        self,
        *,
        min_bpm: float = 30.0,
        max_bpm: float = 300.0,
    ) -> np.ndarray:
        """Return per-beat local BPM values clamped to ``[min_bpm, max_bpm]``.

        Args:
            min_bpm: Lower BPM clamp.
            max_bpm: Upper BPM clamp.

        Returns:
            Float32 array of shape ``(n_beats,)``.
        """
        ibis = np.diff(self.beat_times_with_end)
        bpms = 60.0 / np.maximum(ibis, 1e-3)
        return np.clip(bpms, min_bpm, max_bpm).astype(np.float32)

    @property
    def anchor_time_sec(self) -> float:
        """Measure-1 beat-0 timestamp in seconds (consensus downbeat phase)."""
        matched_db, matched_idx = match_downbeats_to_beats(
            self.beat_times, self.downbeat_times
        )
        if matched_db.size == 0:
            return float(self.beat_times[0])
        dom = dominant_phase_from_matched_indices(
            int(self.beat_times.size), matched_idx
        )
        if dom is not None and (int(matched_idx[0]) % 4) != dom:
            return float(matched_db[np.mod(matched_idx, 4) == dom][0])
        return float(matched_db[0])

    @property
    def sm_offset_sec(self) -> float:
        """StepMania ``#OFFSET`` in seconds (``-anchor_time_sec``)."""
        return -self.anchor_time_sec

    def times_to_beats(
        self,
        times: np.ndarray,
        *,
        anchor_time_sec: float | None = None,
    ) -> np.ndarray:
        """Map onset timestamps in seconds to continuous beat indices.

        Uses piecewise-linear interpolation across ``self.beat_times`` and
        extrapolates linearly beyond the first/last beat using the boundary
        inter-beat interval. Beat ``0.0`` corresponds to ``anchor_time_sec``
        (defaulting to :attr:`anchor_time_sec`, the consensus downbeat anchor).

        Args:
            times: 1D array of timestamps in seconds.
            anchor_time_sec: Optional override for the beat-0 timestamp.

        Returns:
            Float64 array of continuous beat indices with the same shape as
            ``times``.
        """
        t_arr = np.asarray(times, dtype=np.float64)
        bt = np.asarray(self.beat_times, dtype=np.float64).reshape(-1)
        idx_grid = np.arange(bt.size, dtype=np.float64)

        def _interp(vals: np.ndarray) -> np.ndarray:
            out = np.interp(vals, bt, idx_grid)
            first_ibi = max(float(bt[1] - bt[0]), 1e-6)
            last_ibi = max(float(bt[-1] - bt[-2]), 1e-6)
            before = vals < bt[0]
            if np.any(before):
                out = np.where(before, (vals - bt[0]) / first_ibi, out)
            after = vals > bt[-1]
            if np.any(after):
                out = np.where(after, idx_grid[-1] + (vals - bt[-1]) / last_ibi, out)
            return out

        anchor = (
            self.anchor_time_sec if anchor_time_sec is None else float(anchor_time_sec)
        )
        anchor_beat = float(_interp(np.asarray([anchor], dtype=np.float64))[0])
        return _interp(t_arr) - anchor_beat

    def beat_phase_for_times(self, times: np.ndarray) -> np.ndarray:
        """Compute fractional beat phase in ``[0, 1)`` for each timestamp.

        Args:
            times: 1D array of onset timestamps in seconds.

        Returns:
            Float32 array of beat phases in ``[0, 1)``.
        """
        beats = self.times_to_beats(times)
        return np.mod(beats, 1.0).astype(np.float32)

    def sm_bpm_segments(
        self,
        *,
        anchor_time_sec: float | None = None,
        shift_beats: float = 0.0,
        max_drift_sec: float = 0.025,
    ) -> tuple[list[tuple[float, float]], float]:
        """Compute piecewise-constant StepMania ``#BPMS`` segments and ``#OFFSET``.

        Constant-tempo grids (all inter-beat intervals within 5 ms) return a
        single ``[(0.0, self.bpm)]`` segment so steady songs are unaffected.
        Variable-tempo grids are merged greedily into smooth constant-BPM
        plateaus whose cumulative timing error stays within ``max_drift_sec``
        without noisy beat-by-beat scroll-speed jitter.

        Args:
            anchor_time_sec: Beat-0 anchor timestamp before ``shift_beats``
                (defaults to :attr:`anchor_time_sec`).
            shift_beats: Non-negative beat shift added to accommodate pickup
                notes before ``anchor_time_sec`` (typically ``4 * shift_measures``).
            max_drift_sec: Maximum timing deviation (seconds) allowed inside
                each constant-BPM plateau.

        Returns:
            Tuple ``(bpm_segments, sm_offset_sec)`` where ``bpm_segments`` is a
            list of ``(beat, bpm)`` pairs starting at beat ``0.0`` and
            ``sm_offset_sec`` is the matching StepMania ``#OFFSET``.
        """
        bt = np.asarray(self.beat_times, dtype=np.float64).reshape(-1)
        anchor = (
            self.anchor_time_sec if anchor_time_sec is None else float(anchor_time_sec)
        )
        ibis = np.diff(bt)
        if ibis.size == 0 or float(np.max(ibis) - np.min(ibis)) <= 0.005:
            bpm_f = max(float(self.bpm), 1.0)
            t_beat0 = anchor - float(shift_beats) * (60.0 / bpm_f)
            return [(0.0, bpm_f)], -t_beat0

        # Greedy piecewise-linear segmentation over beat_times.
        raw_segs: list[tuple[int, int, float]] = []
        n = int(bt.size)
        i = 0
        while i < n - 1:
            best_j = i + 1
            for j in range(i + 2, n):
                seg_ibi = (bt[j] - bt[i]) / float(j - i)
                ks = np.arange(j - i + 1, dtype=np.float64)
                pred = bt[i] + ks * seg_ibi
                if float(np.max(np.abs(bt[i : j + 1] - pred))) <= float(max_drift_sec):
                    best_j = j
                else:
                    break
            seg_ibi = max((bt[best_j] - bt[i]) / float(best_j - i), 1e-4)
            raw_segs.append((i, best_j, 60.0 / seg_ibi))
            i = best_j

        raw_segs = _filter_transient_bpm_spikes(raw_segs, bt)

        anchor_idx = float(
            self.times_to_beats(
                np.asarray([anchor], dtype=np.float64),
                anchor_time_sec=float(bt[0]),
            )[0]
        )
        idx_0 = anchor_idx - float(shift_beats)

        # Evaluate audio time and active BPM at continuous beat index idx_0.
        # Anchor each segment at bt[s_j] so absorbed leading spikes preserve
        # exact 0.0 ms sync on all plateau beats.
        if idx_0 <= 0.0:
            _first_i, first_j, first_bpm = raw_segs[0]
            t_beat0 = float(bt[first_j]) + (idx_0 - float(first_j)) * (60.0 / first_bpm)
            active_bpm = first_bpm
        elif idx_0 >= float(n - 1):
            last_bpm = raw_segs[-1][2]
            t_beat0 = float(bt[-1]) + (idx_0 - float(n - 1)) * (60.0 / last_bpm)
            active_bpm = last_bpm
        else:
            for s_i, s_j, s_bpm in raw_segs[:-1]:
                if float(s_i) <= idx_0 <= float(s_j):
                    active_bpm = s_bpm
                    t_beat0 = float(bt[s_j]) + (idx_0 - float(s_j)) * (60.0 / s_bpm)
                    break
            else:
                _s_i, s_j, s_bpm = raw_segs[-1]
                active_bpm = s_bpm
                t_beat0 = float(bt[s_j]) + (idx_0 - float(s_j)) * (60.0 / s_bpm)

        sm_segments: list[tuple[float, float]] = [(0.0, float(active_bpm))]
        for s_i, _s_j, s_bpm in raw_segs:
            if float(s_i) > idx_0 + 1e-6:
                sm_beat = float(s_i) - idx_0
                if abs(float(s_bpm) - sm_segments[-1][1]) >= 0.05:
                    sm_segments.append((sm_beat, float(s_bpm)))

        return sm_segments, -t_beat0


def clean_beat_times(
    raw_beats: np.ndarray, *, min_spacing_sec: float = 0.05
) -> np.ndarray:
    """Sort and deduplicate beat timestamps so consecutive beats are strictly increasing.

    Args:
        raw_beats: Raw beat timestamps in seconds.
        min_spacing_sec: Minimum allowed gap between consecutive beats.

    Returns:
        Sorted, strictly increasing 1D float64 array.
    """
    bt = np.sort(np.asarray(raw_beats, dtype=np.float64).reshape(-1))
    bt = bt[np.isfinite(bt) & (bt >= 0.0)]
    if bt.size < 2:
        return bt
    keep = np.concatenate([[True], np.diff(bt) > float(min_spacing_sec)])
    return bt[keep]


def robust_bpm_from_beats(beats: np.ndarray) -> float:
    """Compute robust tempo in BPM from beat timestamps.

    Averages inter-beat intervals within 15% of the median IBI to eliminate
    20 ms frame-quantization bias (at 50 FPS) while remaining immune to breaks,
    silences, or double-time outliers.

    Args:
        beats: Strictly increasing 1D beat timestamps in seconds.

    Returns:
        Estimated tempo in beats per minute.
    """
    ibis = np.diff(beats)
    median_ibi = float(np.median(ibis))
    inliers = ibis[np.abs(ibis - median_ibi) <= 0.15 * max(median_ibi, 1e-6)]
    effective_ibi = float(np.mean(inliers)) if inliers.size > 0 else median_ibi
    return 60.0 / max(effective_ibi, 1e-6)


__all__ = [
    "resolve_facade_hook",
    "TRACKER_AUTO",
    "TRACKER_BEAT_THIS",
    "TRACKER_LIBROSA",
    "TRACKER_FALLBACK",
    "VALID_TRACKERS",
    "DEFAULT_MERT_LAYERS",
    "DEFAULT_MERT_CACHE_SUFFIX",
    "DEFAULT_SILENCE_REL_DB",
    "DEFAULT_SILENCE_ABS_DB",
    "DEFAULT_SILENCE_WINDOW_SEC",
    "load_mono_audio_cached",
    "BeatGrid",
    "clean_beat_times",
    "dominant_downbeat_phase_idx",
    "dominant_phase_from_matched_indices",
    "match_downbeats_to_beats",
    "robust_bpm_from_beats",
]
