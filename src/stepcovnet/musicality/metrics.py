"""Reference-free choreography metrics and musicality scorecard orchestrator.

Measures choreography and audio-alignment properties that aggregate onset-F1
and whole-song histogram metrics (``ArrowJSD``, ``Style``) miss, using strictly
the chart itself and optional song audio (no ground-truth `.sm` required):

- **Wandering-filler streaks & generic staircases:** Longest unpunctuated
  alternating single-tap run, fraction of active rows in long wandering runs,
  and generic 4-panel staircase ratio.
- **2-foot Viterbi flow cost:** Exact dynamic programming over 32 ``(L, R, last)``
  foot states (exact Klein-4 invariant, including 3-panel hands) separating
  smooth pad choreography from awkward doublesteps, fast jacks, or shuffled rows.
- **Audio-coupled musicality (via :mod:`musicality_audio`):** Pitch-repeat to
  panel-repeat jack lift, chorus/phrase Klein-4 motif consistency lift, jump
  spectral-flux accent lift, and hold RMS dB sustain contrast.
"""

from __future__ import annotations

import collections.abc
import dataclasses
import itertools
import math
from typing import Any

import numpy as np

from stepcovnet.musicality import audio as musicality_audio
from stepcovnet.stage2 import constants

__all__ = [
    "ChartMusicalityMetrics",
    "MUSICALITY_METRIC_FIELDS",
    "compute_chart_musicality_metrics",
    "compute_viterbi_flow_cost",
    "compute_wandering_metrics",
    "delta_beats_prev",
    "extract_hold_spans_from_codes",
    "extract_hold_spans_from_rows",
    "max_same_panel_streak",
    "summarize_musicality_reports",
]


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
    clipped = np.clip(arr, 0, constants.N_ARROW_CLASSES - 1)
    digits = constants.ARROW_TO_DIGITS[clipped]
    active = (digits == 1) | (digits == 2)
    counts = np.sum(active, axis=-1)
    single_mask = counts == 1
    if not np.any(single_mask):
        return 0
    panels = np.argmax(active, axis=-1)

    best = 0
    current = 0
    prev_panel = -1
    for is_single, panel in zip(single_mask.tolist(), panels.tolist(), strict=True):
        if not is_single:
            prev_panel = -1
            current = 0
            continue
        if panel == prev_panel:
            current += 1
        else:
            prev_panel = panel
            current = 1
        if current > best:
            best = current
    return best


def delta_beats_prev(beats: np.ndarray | None) -> np.ndarray | None:
    """Compute clipped beat-delta array matching Stage-2 ``delta_beat_prev``."""
    if beats is None:
        return None
    b_arr = np.asarray(beats, dtype=np.float64).reshape(-1)
    out = np.zeros((b_arr.size,), dtype=np.float32)
    if b_arr.size > 1:
        diffs = np.clip(np.diff(b_arr), 0.0, constants.MAX_DELTA_BEATS)
        out[1:] = diffs.astype(np.float32)
    return out


MUSICALITY_METRIC_FIELDS: tuple[str, ...] = (
    "max_unpunctuated_tap_run",
    "wandering_tap_frac",
    "generic_staircase_rate",
    "viterbi_flow_cost",
    "viterbi_flow_score",
    "same_pitch_jack_rate",
    "diff_pitch_jack_rate",
    "pitch_repeat_jack_lift",
    "motif_k4_similarity",
    "motif_k4_lift",
    "jump_accent_lift",
    "hold_sustain_db",
)

_GENERIC_STAIRCASES: frozenset[tuple[int, int, int, int]] = frozenset(
    {
        (0, 1, 2, 3),
        (3, 2, 1, 0),
        (0, 2, 1, 3),
        (3, 1, 2, 0),
    }
)
_PANEL_X: tuple[int, ...] = (-1, 0, 0, 1)  # L=-1, D=0, U=0, R=+1
_IS_ACTIVE_ROW_LUT: np.ndarray = np.asarray(
    [bool(np.any((row == 1) | (row == 2))) for row in constants.ARROW_TO_DIGITS],
    dtype=np.bool_,
)
_IS_ACTIVE_ROW_LUT.setflags(write=False)

_SINGLE_PANEL_LUT: np.ndarray = np.asarray(
    [
        int(np.flatnonzero((row == 1) | (row == 2))[0])
        if int(np.sum((row == 1) | (row == 2))) == 1
        else -1
        for row in constants.ARROW_TO_DIGITS
    ],
    dtype=np.int32,
)
_SINGLE_PANEL_LUT.setflags(write=False)

_DP_INF: float = 1e6
_VITERBI_FAST_JACK_SEC: float = 0.15
_VITERBI_MED_JACK_SEC: float = 0.45
_VITERBI_FAST_CROSS_SEC: float = 0.18
_DEFAULT_MAX_RUN_GAP_SEC: float = 0.60
_DEFAULT_MIN_LONG_RUN: int = 16


@dataclasses.dataclass(frozen=True)
class ChartMusicalityMetrics:
    """Reference-free choreography and audio-musicality metrics for one chart."""

    max_unpunctuated_tap_run: int = 0
    wandering_tap_frac: float = 0.0
    generic_staircase_rate: float = 0.0
    viterbi_flow_cost: float = 0.0
    viterbi_flow_score: float = 1.0
    same_pitch_jack_rate: float | None = None
    diff_pitch_jack_rate: float | None = None
    pitch_repeat_jack_lift: float | None = None
    motif_k4_similarity: float | None = None
    motif_k4_lift: float | None = None
    jump_accent_lift: float | None = None
    hold_sustain_db: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize metrics into a JSON-compatible dictionary."""
        return dataclasses.asdict(self)


def _as_clipped_codes(
    arrow_codes: np.ndarray | collections.abc.Sequence[int],
) -> np.ndarray:
    """Coerce 1D arrow codes to int64 clipped to ``[0, 255]``."""
    arr = np.asarray(arrow_codes, dtype=np.int64).reshape(-1)
    if arr.size == 0:
        return arr
    return np.clip(arr, 0, constants.N_ARROW_CLASSES - 1)


def _as_float_1d(values: np.ndarray | collections.abc.Sequence[float]) -> np.ndarray:
    """Coerce a 1D numeric sequence to float64."""
    return np.asarray(values, dtype=np.float64).reshape(-1)


def _filter_active_codes_and_times(
    arrow_codes: np.ndarray | collections.abc.Sequence[int],
    times_sec: np.ndarray | collections.abc.Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Validate lengths and keep only active press rows with finite timestamps."""
    codes = _as_clipped_codes(arrow_codes)
    times = _as_float_1d(times_sec)
    if codes.size != times.size:
        raise ValueError(
            f"arrow_codes ({codes.size}) and times_sec ({times.size}) length mismatch"
        )
    if codes.size == 0:
        return codes, times
    mask = _IS_ACTIVE_ROW_LUT[codes] & np.isfinite(times)
    codes, times = codes[mask], times[mask]
    if times.size > 1 and bool(np.any(np.diff(times) < 0.0)):
        order = np.argsort(times, kind="stable")
        codes, times = codes[order], times[order]
    return codes, times


def extract_hold_spans_from_codes(
    arrow_codes: np.ndarray | collections.abc.Sequence[int],
    times_sec: np.ndarray | collections.abc.Sequence[float],
) -> list[tuple[float, float]]:
    """Extract completed ``(start_sec, end_sec)`` hold spans from arrow codes.

    Args:
        arrow_codes: 1D sorted sequence of quaternary arrow codes ``0..255``.
        times_sec: 1D timestamps in seconds aligned with ``arrow_codes``.

    Returns:
        List of finite ``(start_sec, end_sec)`` tuples with ``end_sec > start_sec``.

    Raises:
        ValueError: If ``arrow_codes`` and ``times_sec`` lengths differ.
    """
    codes = _as_clipped_codes(arrow_codes)
    times = _as_float_1d(times_sec)
    if codes.size != times.size:
        raise ValueError(
            f"arrow_codes ({codes.size}) and times_sec ({times.size}) length mismatch"
        )
    if codes.size == 0:
        return []
    open_holds: dict[int, float] = {}
    spans: list[tuple[float, float]] = []
    digits_lut = constants.ARROW_TO_DIGITS
    for idx in range(codes.size):
        t_val = float(times[idx])
        if not math.isfinite(t_val):
            continue
        row = digits_lut[int(codes[idx])]
        for col in range(constants.N_PANELS):
            digit = int(row[col])
            if digit == 2:
                open_holds[col] = t_val
            elif digit == 3 and col in open_holds:
                start_t = open_holds.pop(col)
                if t_val > start_t:
                    spans.append((start_t, t_val))
    return spans


def extract_hold_spans_from_rows(
    all_rows: collections.abc.Sequence[tuple[float, float, str]],
) -> list[tuple[float, float]]:
    """Extract completed ``(start_sec, end_sec)`` hold spans from timed `.sm` rows.

    Args:
        all_rows: Sorted ``(beat, time_sec, row_str)`` tuples including ``'3'``
            hold-release rows.

    Returns:
        List of finite ``(start_sec, end_sec)`` tuples with ``end_sec > start_sec``.
    """
    open_holds: dict[int, float] = {}
    spans: list[tuple[float, float]] = []
    for _beat, t_sec, row_str in all_rows:
        t_val = float(t_sec)
        if not math.isfinite(t_val):
            continue
        for col, ch in enumerate(row_str[: constants.N_PANELS]):
            if ch in ("2", "4"):
                open_holds[col] = t_val
            elif ch == "3" and col in open_holds:
                start_t = open_holds.pop(col)
                if t_val > start_t:
                    spans.append((start_t, t_val))
    return spans


def compute_wandering_metrics(
    arrow_codes: np.ndarray | collections.abc.Sequence[int],
    times_sec: np.ndarray | collections.abc.Sequence[float],
    *,
    max_gap_sec: float = _DEFAULT_MAX_RUN_GAP_SEC,
    min_long_run: int = _DEFAULT_MIN_LONG_RUN,
) -> tuple[int, float, float]:
    """Compute unpunctuated single-tap streaks and generic 4-panel staircase rate.

    Filters out empty and hold-end-only rows so ``scoring.py`` and
    ``chart_musical_audit.py`` yield identical values on identical charts.

    Args:
        arrow_codes: 1D arrow class codes ``0..255``.
        times_sec: 1D note timestamps in seconds matching ``arrow_codes``.
        max_gap_sec: Maximum inter-step gap in seconds before a rest resets a run.
        min_long_run: Minimum streak length counted toward ``wandering_tap_frac``.

    Returns:
        Tuple ``(max_unpunctuated_tap_run, wandering_tap_frac, generic_staircase_rate)``.

    Raises:
        ValueError: If ``arrow_codes`` and ``times_sec`` lengths differ or
            ``min_long_run < 1``.
    """
    codes, times = _filter_active_codes_and_times(arrow_codes, times_sec)
    if int(min_long_run) < 1:
        raise ValueError(f"min_long_run must be >= 1, got {min_long_run}")
    gap_cap = float(max_gap_sec)
    if not math.isfinite(gap_cap) or gap_cap < 0.0:
        raise ValueError(f"max_gap_sec must be finite and >= 0, got {max_gap_sec}")
    if codes.size == 0:
        return 0, 0.0, 0.0

    is_hs = constants.IS_HOLD_START_CLASS
    max_run = 0
    cur_run = 0
    long_steps = 0
    prev_panel = -1
    prev_t = float(times[0])
    tap_seg: list[int] = []
    n_windows = 0
    n_stair = 0
    min_len = int(min_long_run)

    def _flush_seg() -> None:
        nonlocal n_windows, n_stair
        if len(tap_seg) >= 4:
            for w_idx in range(len(tap_seg) - 3):
                n_windows += 1
                if (
                    tap_seg[w_idx],
                    tap_seg[w_idx + 1],
                    tap_seg[w_idx + 2],
                    tap_seg[w_idx + 3],
                ) in _GENERIC_STAIRCASES:
                    n_stair += 1
        tap_seg.clear()

    for idx in range(codes.size):
        code = int(codes[idx])
        panel = int(_SINGLE_PANEL_LUT[code])
        is_plain_tap = panel >= 0 and not bool(is_hs[code])
        t_cur = float(times[idx])
        dt = t_cur - prev_t if idx > 0 else 0.0
        if is_plain_tap:
            if tap_seg and dt > gap_cap:
                _flush_seg()
            tap_seg.append(panel)
            if cur_run == 0:
                cur_run = 1
            elif panel != prev_panel and dt <= gap_cap:
                cur_run += 1
            else:
                if cur_run >= min_len:
                    long_steps += cur_run
                cur_run = 1
            if cur_run > max_run:
                max_run = cur_run
            prev_panel = panel
        else:
            _flush_seg()
            if cur_run >= min_len:
                long_steps += cur_run
            cur_run = 0
            prev_panel = -1
        prev_t = t_cur

    _flush_seg()
    if cur_run >= min_len:
        long_steps += cur_run

    wandering_frac = float(long_steps) / float(codes.size)
    stair_rate = float(n_stair) / float(n_windows) if n_windows > 0 else 0.0
    return max_run, wandering_frac, stair_rate


def compute_viterbi_flow_cost(
    arrow_codes: np.ndarray | collections.abc.Sequence[int],
    times_sec: np.ndarray | collections.abc.Sequence[float],
) -> tuple[float, float]:
    """Compute exact 2-foot Viterbi dynamic-programming flow cost (Klein-4 invariant).

    Finds the minimum-cost sequence of ``(foot_l, foot_r, last_foot)`` stances
    over the 4-panel pad, penalizing fast jacks, forced doublesteps, and
    crossovers while allowing smooth alternating flow and symmetric jump/hand
    stance resets across all panel pairs.

    Args:
        arrow_codes: 1D arrow class codes ``0..255``.
        times_sec: 1D note timestamps in seconds matching ``arrow_codes``.

    Returns:
        Tuple ``(viterbi_flow_cost, viterbi_flow_score)`` where
        ``viterbi_flow_score = 1 / (1 + viterbi_flow_cost)``.

    Raises:
        ValueError: If ``arrow_codes`` and ``times_sec`` lengths differ.
    """
    codes, times = _filter_active_codes_and_times(arrow_codes, times_sec)
    if codes.size < 2:
        return 0.0, 1.0

    cur_dp = np.zeros((4, 4, 2), dtype=np.float64)
    for fl in range(4):
        for fr in range(4):
            if fl == fr:
                cur_dp[fl, fr, :] = _DP_INF
            elif _PANEL_X[fl] > _PANEL_X[fr]:
                cur_dp[fl, fr, :] = 0.5

    started = False
    n_trans = 0
    prev_t = float(times[0])
    digits_lut = constants.ARROW_TO_DIGITS

    for idx in range(codes.size):
        code = int(codes[idx])
        t_cur = float(times[idx])
        dt = max(0.0, t_cur - prev_t) if started else 0.5
        prev_t = t_cur
        panel = int(_SINGLE_PANEL_LUT[code])

        if panel < 0:
            row = digits_lut[code]
            cols = [c for c in range(4) if int(row[c]) in (1, 2)]
            best_prev = float(np.min(cur_dp))
            nxt = np.full((4, 4, 2), _DP_INF, dtype=np.float64)
            # Initialize all unordered pairs symmetrically for exact Klein-4 invariance
            # on 3-panel hands and 4-panel quads as well as 2-panel jumps.
            for p0, p1 in itertools.combinations(cols, 2):
                nxt[p0, p1, :] = best_prev + (
                    0.0 if _PANEL_X[p0] <= _PANEL_X[p1] else 0.8
                )
                nxt[p1, p0, :] = best_prev + (
                    0.0 if _PANEL_X[p1] <= _PANEL_X[p0] else 0.8
                )
            cur_dp = nxt
            started = True
            continue

        if not started:
            nxt = np.full((4, 4, 2), _DP_INF, dtype=np.float64)
            for other in range(4):
                if other != panel:
                    nxt[panel, other, 0] = (
                        0.0 if _PANEL_X[panel] <= _PANEL_X[other] else 0.6
                    )
                    nxt[other, panel, 1] = (
                        0.0 if _PANEL_X[other] <= _PANEL_X[panel] else 0.6
                    )
            cur_dp = nxt
            started = True
            continue

        n_trans += 1
        same_jack_pen = (
            2.5
            if dt < _VITERBI_FAST_JACK_SEC
            else (0.35 if dt < _VITERBI_MED_JACK_SEC else 0.1)
        )
        dbl_pen = 3.0 if dt < _VITERBI_MED_JACK_SEC else 0.8
        cross_pen = 1.8 if dt < _VITERBI_FAST_CROSS_SEC else 0.5
        nxt = np.full((4, 4, 2), _DP_INF, dtype=np.float64)

        for fl in range(4):
            for fr in range(4):
                for last in (0, 1):
                    base = float(cur_dp[fl, fr, last])
                    if base >= _DP_INF * 0.5:
                        continue
                    if panel != fr:
                        cost = 0.0
                        if last == 0:
                            cost += same_jack_pen if panel == fl else dbl_pen
                        if _PANEL_X[panel] > _PANEL_X[fr]:
                            cost += cross_pen
                        cand = base + cost
                        if cand < nxt[panel, fr, 0]:
                            nxt[panel, fr, 0] = cand
                    if panel != fl:
                        cost = 0.0
                        if last == 1:
                            cost += same_jack_pen if panel == fr else dbl_pen
                        if _PANEL_X[fl] > _PANEL_X[panel]:
                            cost += cross_pen
                        cand = base + cost
                        if cand < nxt[fl, panel, 1]:
                            nxt[fl, panel, 1] = cand
        cur_dp = nxt

    best_cost = float(np.min(cur_dp))
    if n_trans == 0 or not math.isfinite(best_cost) or best_cost >= _DP_INF * 0.5:
        return 0.0, 1.0
    mean_cost = max(0.0, best_cost / float(n_trans))
    return mean_cost, float(1.0 / (1.0 + mean_cost))


def compute_chart_musicality_metrics(
    arrow_codes: np.ndarray | collections.abc.Sequence[int],
    times_sec: np.ndarray | collections.abc.Sequence[float],
    *,
    beats: np.ndarray | collections.abc.Sequence[float] | None = None,
    hold_spans: collections.abc.Sequence[tuple[float, float]] = (),
    audio_features: musicality_audio.MusicalityAudioFeatures | None = None,
    spec: np.ndarray | None = None,
    spec_pow: np.ndarray | None = None,
    rms_db: np.ndarray | None = None,
    sr: int = 22050,
    hop_length: int = 220,
) -> ChartMusicalityMetrics:
    """Compute all reference-free musicality metrics, reusing precomputed STFT/RMS.

    Args:
        arrow_codes: 1D arrow class codes ``0..255``.
        times_sec: 1D note timestamps in seconds matching ``arrow_codes``.
        beats: Optional 1D beat positions aligned with ``arrow_codes``.
        hold_spans: Optional completed ``(start_sec, end_sec)`` hold spans.
        audio_features: Optional precomputed
            :class:`musicality_audio.MusicalityAudioFeatures` reused across
            charts and seeds of the same song.
        spec: Optional precomputed STFT magnitude matrix ``(n_freq, n_frames)``.
        spec_pow: Optional precomputed ``spec ** 2`` power matrix to avoid
            redundant squaring.
        rms_db: Optional precomputed relative RMS dB curve ``(n_frames,)``.
        sr: Audio sample rate in Hz corresponding to ``spec``/``rms_db``.
        hop_length: Hop length in samples corresponding to ``spec``/``rms_db``.

    Returns:
        Populated :class:`ChartMusicalityMetrics` dataclass.

    Raises:
        ValueError: If ``arrow_codes``, ``times_sec``, or ``beats`` lengths differ.
    """
    codes_arr = _as_clipped_codes(arrow_codes)
    times_arr = _as_float_1d(times_sec)
    if codes_arr.size != times_arr.size:
        raise ValueError(
            f"arrow_codes ({codes_arr.size}) and times_sec ({times_arr.size}) length mismatch"
        )
    if beats is not None:
        beats_arr = _as_float_1d(beats)
        if beats_arr.size != codes_arr.size:
            raise ValueError(
                f"beats ({beats_arr.size}) and arrow_codes ({codes_arr.size}) length mismatch"
            )
    else:
        beats_arr = None
    max_run, wandering_frac, stair_rate = compute_wandering_metrics(
        codes_arr, times_arr
    )
    v_cost, v_score = compute_viterbi_flow_cost(codes_arr, times_arr)

    sp_rate: float | None = None
    dp_rate: float | None = None
    pitch_lift: float | None = None
    motif_sim: float | None = None
    motif_lift: float | None = None
    jump_lift: float | None = None
    hold_sustain: float | None = None

    feats = audio_features
    if (
        feats is None
        and spec is not None
        and spec.ndim == 2
        and spec.shape[1] > 0
        and sr > 0
        and hop_length > 0
    ):
        feats = musicality_audio.build_audio_features_from_spec(
            spec, rms_db, sr=int(sr), hop_length=int(hop_length), spec_pow=spec_pow
        )

    if feats is not None:
        sp_rate, dp_rate, pitch_lift = musicality_audio.compute_pitch_repeat_jack_lift(
            codes_arr,
            times_arr,
            feats.chroma,
            sr=feats.sr,
            hop_length=feats.hop_length,
        )
        if beats_arr is not None:
            motif_sim, motif_lift = musicality_audio.compute_motif_k4_consistency(
                codes_arr,
                beats_arr,
                times_arr,
                feats.chroma,
                sr=feats.sr,
                hop_length=feats.hop_length,
            )
        jump_lift, hold_sustain = musicality_audio.compute_accent_and_hold_alignment(
            codes_arr,
            times_arr,
            hold_spans,
            feats.onset_z,
            feats.rms_db,
            sr=feats.sr,
            hop_length=feats.hop_length,
        )
    elif rms_db is not None and hold_spans and sr > 0 and hop_length > 0:
        _, hold_sustain = musicality_audio.compute_accent_and_hold_alignment(
            codes_arr,
            times_arr,
            hold_spans,
            np.zeros(0, dtype=np.float32),
            np.asarray(rms_db, dtype=np.float32).reshape(-1),
            sr=int(sr),
            hop_length=int(hop_length),
        )

    return ChartMusicalityMetrics(
        max_unpunctuated_tap_run=max_run,
        wandering_tap_frac=wandering_frac,
        generic_staircase_rate=stair_rate,
        viterbi_flow_cost=v_cost,
        viterbi_flow_score=v_score,
        same_pitch_jack_rate=sp_rate,
        diff_pitch_jack_rate=dp_rate,
        pitch_repeat_jack_lift=pitch_lift,
        motif_k4_similarity=motif_sim,
        motif_k4_lift=motif_lift,
        jump_accent_lift=jump_lift,
        hold_sustain_db=hold_sustain,
    )


def summarize_musicality_reports(
    reports: collections.abc.Sequence[Any],
) -> dict[str, float | None]:
    """Compute pack-wide mean reference-free musicality metrics across reports.

    Args:
        reports: Sequence of :class:`ChartMusicalityMetrics` or
            :class:`ChartMusicalAuditReport` instances exposing matching fields.

    Returns:
        Dictionary mapping each musicality metric name to its mean across
        reports with finite non-None values (or ``None`` when none are available).
    """
    summary: dict[str, float | None] = {}
    for name in MUSICALITY_METRIC_FIELDS:
        vals: list[float] = []
        for rep in reports:
            raw = getattr(rep, name, None)
            if raw is None:
                continue
            fval = float(raw)
            if math.isfinite(fval):
                vals.append(fval)
        summary[name] = float(np.mean(vals)) if vals else None
    return summary
