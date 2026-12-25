"""Multi-difficulty musical feel-defect checks for generated StepMania packs."""

from __future__ import annotations

import collections.abc
import dataclasses
import math
from typing import Any

import librosa
import numpy as np

from stepcovnet.dataset_prep import simfile_parser

__all__ = [
    "DEFAULT_CROSS_DIFF_LATE_START_SEC",
    "DEFAULT_EARLY_END_GAP_SEC",
    "DEFAULT_HARD_INTRO_DROPOUT_SEC",
    "DEFAULT_INTRO_DROPOUT_MIN_DB",
    "DEFAULT_INTRO_DROPOUT_MIN_SEC",
    "DEFAULT_INTRO_WINDOW_SEC",
    "DEFAULT_JUMP_DROUGHT_MIN_ROWS",
    "DEFAULT_JUMP_DROUGHT_MIN_SEC",
    "DEFAULT_LATE_START_SUSTAINED_SEC",
    "DEFAULT_MID_DROPOUT_MIN_DB",
    "DEFAULT_MID_DROPOUT_MIN_SEC",
    "DEFAULT_VERY_LOW_JUMP_MIN_ROWS",
    "DEFAULT_VERY_LOW_JUMP_PCT",
    "PackFeelAuditSummary",
    "audit_chart_feel_defects",
    "audit_cross_difficulty_feel",
    "detect_jump_drought_flags",
    "detect_loud_dropout_flags",
    "detect_repeated_percussion_crossover_flags",
    "extract_hold_intervals",
    "first_sustained_loud_sec",
    "last_sustained_loud_sec",
]

_DIFFICULTY_ORDER: tuple[str, ...] = ("beginner", "easy", "medium", "hard", "challenge")
_ACTIVE_NOTE_CHARS: str = "124"

DEFAULT_INTRO_WINDOW_SEC: float = 18.0
DEFAULT_INTRO_DROPOUT_MIN_SEC: float = 1.0
DEFAULT_INTRO_DROPOUT_MIN_DB: float = -14.0
DEFAULT_HARD_INTRO_DROPOUT_SEC: float = 1.5
DEFAULT_MID_DROPOUT_MIN_SEC: float = 2.0
DEFAULT_MID_DROPOUT_MIN_DB: float = -10.0
DEFAULT_LATE_START_SUSTAINED_SEC: float = 2.5
DEFAULT_EARLY_END_GAP_SEC: float = 4.0
DEFAULT_CROSS_DIFF_LATE_START_SEC: float = 1.5
DEFAULT_VERY_LOW_JUMP_MIN_ROWS: int = 120
DEFAULT_VERY_LOW_JUMP_PCT: float = 1.5
DEFAULT_JUMP_DROUGHT_MIN_SEC: float = 35.0
DEFAULT_JUMP_DROUGHT_MIN_ROWS: int = 75
_SUSTAIN_WINDOW_SEC: float = 0.5
_SUSTAIN_FILL_FRAC: float = 0.6
_LOUD_START_REL_DB: float = -12.0
_LOUD_END_REL_DB: float = -14.0
_REP_PERC_MIN_DT_SEC: float = 0.13
_REP_PERC_MAX_DT_SEC: float = 0.40
_REP_PERC_MIN_EDGES: int = 5
_REP_PERC_MIN_COS: float = 0.96
_REP_PERC_MAX_SAME_PANEL_RATE: float = 0.25


@dataclasses.dataclass(frozen=True)
class PackFeelAuditSummary:
    """Per-song multi-difficulty feel-defect measurements."""

    intro_dropout_sec: float = 0.0
    mid_song_dropout_sec: float = 0.0
    max_jump_drought_sec: float = 0.0
    hard_start_lag_sec: float | None = None
    repeated_percussion_crossover_runs: int = 0
    flags: tuple[str, ...] = ()


def _single_panel(row_str: str) -> int:
    """Return pressed panel index ``0..3`` for a pure single-panel row, else ``-1``."""
    pressed = [idx for idx, ch in enumerate(row_str[:4]) if ch in "12"]
    return pressed[0] if len(pressed) == 1 else -1


def _is_jump_row(row_str: str) -> bool:
    """Return True if ``row_str`` presses two or more active panels."""
    return sum(ch in _ACTIVE_NOTE_CHARS for ch in row_str[:4]) >= 2


def first_sustained_loud_sec(
    rms_db: np.ndarray,
    rms_t: np.ndarray,
    *,
    rel_db: float = _LOUD_START_REL_DB,
    sustain_sec: float = _SUSTAIN_WINDOW_SEC,
) -> float:
    """Return the earliest timestamp with sustained audio ``>= rel_db``."""
    n = min(rms_db.size, rms_t.size)
    if n == 0:
        return 0.0
    rms_db, rms_t = rms_db[:n], rms_t[:n]
    loud = np.isfinite(rms_db) & (rms_db >= float(rel_db))
    if not bool(np.any(loud)):
        return float(rms_t[0])
    dt = float(np.median(np.diff(rms_t))) if n > 1 else 0.01
    win = max(1, int(round(float(sustain_sec) / max(dt, 1e-4))))
    if n <= win:
        return float(rms_t[int(np.argmax(loud))])
    cs = np.concatenate([np.zeros(1, dtype=np.int32), np.cumsum(loud.astype(np.int32))])
    min_cnt = max(1, int(round(_SUSTAIN_FILL_FRAC * float(win))))
    hits = np.flatnonzero((cs[win:] - cs[:-win]) >= min_cnt)
    return (
        float(rms_t[int(hits[0])])
        if hits.size > 0
        else float(rms_t[int(np.argmax(loud))])
    )


def last_sustained_loud_sec(
    rms_db: np.ndarray,
    rms_t: np.ndarray,
    *,
    rel_db: float = _LOUD_END_REL_DB,
    sustain_sec: float = _SUSTAIN_WINDOW_SEC,
) -> float:
    """Return the latest timestamp with sustained audio ``>= rel_db``."""
    n = min(rms_db.size, rms_t.size)
    if n == 0:
        return 0.0
    rms_db, rms_t = rms_db[:n], rms_t[:n]
    loud = np.isfinite(rms_db) & (rms_db >= float(rel_db))
    if not bool(np.any(loud)):
        return float(rms_t[-1])
    dt = float(np.median(np.diff(rms_t))) if n > 1 else 0.01
    win = max(1, int(round(float(sustain_sec) / max(dt, 1e-4))))
    if n <= win:
        return float(rms_t[int(np.flatnonzero(loud)[-1])])
    cs = np.concatenate([np.zeros(1, dtype=np.int32), np.cumsum(loud.astype(np.int32))])
    min_cnt = max(1, int(round(_SUSTAIN_FILL_FRAC * float(win))))
    hits = np.flatnonzero((cs[win:] - cs[:-win]) >= min_cnt)
    if hits.size > 0:
        return float(rms_t[min(int(hits[-1]) + win - 1, n - 1)])
    return float(rms_t[int(np.flatnonzero(loud)[-1])])


def _median_segment_db(
    rms_db: np.ndarray,
    rms_t: np.ndarray,
    t0: float,
    t1: float,
) -> float:
    """Return median ``rms_db`` strictly inside ``[t0, t1]`` (``-80.0`` if empty)."""
    if rms_db.size == 0 or rms_t.size == 0 or t1 <= t0:
        return -80.0
    lo = int(np.searchsorted(rms_t, float(t0), side="left"))
    hi = int(np.searchsorted(rms_t, float(t1), side="right"))
    if hi <= lo:
        return -80.0
    seg = rms_db[lo:hi]
    finite = seg[np.isfinite(seg)]
    return float(np.median(finite)) if finite.size > 0 else -80.0


def extract_hold_intervals(
    parsed: Any,
    chart: Any,
) -> list[tuple[float, float]]:
    """Return ``(start_sec, end_sec)`` spans for sustained holds/rolls in ``chart``."""
    if parsed is None or chart is None or getattr(chart, "notes", None) is None:
        return []
    timed = simfile_parser.time_chart_notes(parsed, chart)
    open_starts: dict[int, float] = {}
    intervals: list[tuple[float, float]] = []
    last_t = 0.0
    for tn in timed:
        col = int(tn.note.column)
        val = str(tn.note.note_type.value)
        t_sec = float(tn.time)
        if t_sec > last_t:
            last_t = t_sec
        if val in ("2", "4"):
            open_starts[col] = t_sec
        elif val == "3" and col in open_starts:
            intervals.append((open_starts.pop(col), t_sec))
    for t0 in open_starts.values():
        if last_t > t0:
            intervals.append((t0, last_t))
    return intervals


def _gap_covered_by_hold(
    t0: float,
    t1: float,
    hold_intervals: collections.abc.Sequence[tuple[float, float]] | None,
) -> bool:
    """Return True if an active sustained hold covers >= 50% of ``[t0, t1]``."""
    if not hold_intervals or t1 <= t0:
        return False
    need = 0.50 * (t1 - t0)
    return any((min(t1, h1) - max(t0, h0)) >= need for h0, h1 in hold_intervals)


def detect_loud_dropout_flags(
    note_times: np.ndarray,
    rms_db: np.ndarray | None,
    rms_t: np.ndarray | None,
    *,
    hold_intervals: collections.abc.Sequence[tuple[float, float]] | None = None,
    intro_window_sec: float = DEFAULT_INTRO_WINDOW_SEC,
    intro_min_gap_sec: float = DEFAULT_INTRO_DROPOUT_MIN_SEC,
    intro_min_db: float = DEFAULT_INTRO_DROPOUT_MIN_DB,
    mid_min_gap_sec: float = DEFAULT_MID_DROPOUT_MIN_SEC,
    mid_min_db: float = DEFAULT_MID_DROPOUT_MIN_DB,
    label_prefix: str = "",
) -> tuple[float, float, list[str]]:
    """Detect loud mid-intro and mid-song gaps lacking notes.

    Returns:
        Tuple ``(worst_intro_gap_sec, worst_mid_gap_sec, flags)``.
    """
    if (
        rms_db is None
        or rms_t is None
        or note_times.size < 2
        or rms_db.size == 0
        or rms_t.size == 0
    ):
        return 0.0, 0.0, []

    worst_intro: tuple[float, float, float, float] | None = None
    worst_mid: tuple[float, float, float, float] | None = None
    for idx in range(int(note_times.size) - 1):
        t0 = float(note_times[idx])
        t1 = float(note_times[idx + 1])
        gap = t1 - t0
        if _gap_covered_by_hold(t0, t1, hold_intervals):
            continue
        if 0.5 * (t0 + t1) <= float(intro_window_sec):
            if gap >= float(intro_min_gap_sec):
                med_db = _median_segment_db(rms_db, rms_t, t0 + 0.10, t1 - 0.10)
                if med_db >= float(intro_min_db) and (
                    worst_intro is None or gap > worst_intro[0]
                ):
                    worst_intro = (gap, t0, t1, med_db)
        elif gap >= float(mid_min_gap_sec):
            med_db = _median_segment_db(rms_db, rms_t, t0 + 0.15, t1 - 0.15)
            if med_db >= float(mid_min_db) and (
                worst_mid is None or gap > worst_mid[0]
            ):
                worst_mid = (gap, t0, t1, med_db)

    flags: list[str] = []
    if worst_intro is not None:
        g, t0, t1, db = worst_intro
        flags.append(
            f"{label_prefix}intro_dropout({t0:.2f}-{t1:.2f}s={g:.2f}s@{db:.1f}dB)"
        )
    if worst_mid is not None:
        g, t0, t1, db = worst_mid
        flags.append(
            f"{label_prefix}mid_song_dropout({t0:.2f}-{t1:.2f}s={g:.2f}s@{db:.1f}dB)"
        )
    return (
        worst_intro[0] if worst_intro is not None else 0.0,
        worst_mid[0] if worst_mid is not None else 0.0,
        flags,
    )


def detect_jump_drought_flags(
    rows: collections.abc.Sequence[tuple[float, float, str]],
    *,
    difficulty: str,
    min_rows: int = DEFAULT_VERY_LOW_JUMP_MIN_ROWS,
    min_jump_pct: float = DEFAULT_VERY_LOW_JUMP_PCT,
    drought_min_sec: float = DEFAULT_JUMP_DROUGHT_MIN_SEC,
    drought_min_rows: int = DEFAULT_JUMP_DROUGHT_MIN_ROWS,
) -> tuple[float, list[str]]:
    """Flag near-zero jump charts and long active stretches with zero jumps."""
    diff_low = str(difficulty).strip().lower()
    n_rows = len(rows)
    if diff_low not in ("hard", "challenge") or n_rows < int(min_rows):
        return 0.0, []

    times = np.asarray([r[1] for r in rows], dtype=np.float64)
    is_jmp = np.asarray([_is_jump_row(r[2]) for r in rows], dtype=np.bool_)
    jump_pct = 100.0 * float(np.sum(is_jmp)) / float(n_rows)

    flags: list[str] = []
    if jump_pct < float(min_jump_pct):
        flags.append(f"very_low_jumps({jump_pct:.1f}%)")

    # Longest contiguous run of non-jump rows (duration & row count).
    worst_dur = 0.0
    worst_span: tuple[float, float, int] | None = None
    run_start = 0
    for idx in range(n_rows + 1):
        at_end = idx == n_rows or bool(is_jmp[idx])
        if not at_end:
            continue
        run_len = idx - run_start
        if run_len >= int(drought_min_rows):
            dur = float(times[idx - 1] - times[run_start])
            if dur >= float(drought_min_sec) and dur > worst_dur:
                worst_dur = dur
                worst_span = (float(times[run_start]), float(times[idx - 1]), run_len)
        run_start = idx + 1

    if worst_span is not None:
        t0, t1, cnt = worst_span
        flags.append(f"jump_drought({t0:.0f}-{t1:.0f}s:0/{cnt})")
    return worst_dur, flags


def detect_repeated_percussion_crossover_flags(
    rows: collections.abc.Sequence[tuple[float, float, str]],
    *,
    spec: np.ndarray | None,
    freqs: np.ndarray | None,
    sr: int,
    hop_length: int,
    min_edges: int = _REP_PERC_MIN_EDGES,
    min_cos: float = _REP_PERC_MIN_COS,
    max_same_panel_rate: float = _REP_PERC_MAX_SAME_PANEL_RATE,
) -> tuple[int, list[str]]:
    """Detect repeated identical percussive/timbral hits played as alternating streams.

    Uses the precomputed STFT magnitude ``spec`` over the ``200–5500 Hz``
    snare/attack band and chroma pitch stability to identify runs of ``>= 5``
    consecutive single-panel steps with strongly matching onset timbre & pitch
    whose chart repeats the same panel on ``< 25%`` of transitions.
    """
    n_rows = len(rows)
    if (
        spec is None
        or freqs is None
        or n_rows < int(min_edges) + 1
        or spec.ndim != 2
        or spec.shape[0] < 2
        or spec.shape[1] < 8
        or sr <= 0
        or hop_length <= 0
    ):
        return 0, []

    times = np.asarray([r[1] for r in rows], dtype=np.float64)
    panels = np.asarray([_single_panel(r[2]) for r in rows], dtype=np.int32)
    dt = np.diff(times)
    cand = (
        (dt >= _REP_PERC_MIN_DT_SEC)
        & (dt <= _REP_PERC_MAX_DT_SEC)
        & (panels[:-1] >= 0)
        & (panels[1:] >= 0)
    )
    run = max_run = 0
    for ok in cand:
        run = run + 1 if ok else 0
        if run > max_run:
            max_run = run
    band_mask = (freqs >= 200.0) & (freqs <= 5500.0)
    if max_run < int(min_edges) or not bool(np.any(band_mask)):
        return 0, []

    pow_mat = np.asarray(spec, dtype=np.float64) ** 2
    band_pow = pow_mat[band_mask]
    n_bins = int(band_pow.shape[0])
    edges = np.unique(
        np.round(np.geomspace(1.0, float(n_bins + 1), 17)).astype(np.int64) - 1
    )
    sub_list = [
        np.mean(band_pow[edges[k] : max(edges[k] + 1, edges[k + 1])], axis=0)
        for k in range(int(edges.size) - 1)
    ]
    log_band = np.log1p(np.stack(sub_list, axis=0) * 10.0)  # (B, F)
    chroma = librosa.feature.chroma_stft(
        S=pow_mat, sr=int(sr), hop_length=int(hop_length)
    )
    n_f = int(log_band.shape[1])
    frame_idx = np.clip(
        np.rint(times * (float(sr) / float(hop_length))).astype(np.int64), 0, n_f - 1
    )
    t_vecs = np.stack(
        [
            log_band[:, max(0, int(fi) - 1) : min(n_f, int(fi) + 3)].mean(axis=1)
            for fi in frame_idx
        ],
        axis=0,
    )
    c_vecs = np.stack(
        [
            chroma[:, max(0, int(fi) - 1) : min(n_f, int(fi) + 3)].mean(axis=1)
            for fi in frame_idx
        ],
        axis=0,
    )
    t_norms = np.linalg.norm(t_vecs, axis=1)
    t_med = float(np.median(t_norms)) if t_norms.size else 0.0
    if not math.isfinite(t_med) or t_med <= 1e-6:
        return 0, []
    t_unit = t_vecs / np.maximum(t_norms[:, None], 1e-6)
    c_unit = c_vecs / np.maximum(np.linalg.norm(c_vecs, axis=1, keepdims=True), 1e-6)
    cos_t = np.sum(t_unit[1:] * t_unit[:-1], axis=1)
    cos_c = np.sum(c_unit[1:] * c_unit[:-1], axis=1)
    is_rep_edge = (
        cand
        & (t_norms[:-1] >= 0.90 * t_med)
        & (t_norms[1:] >= 0.90 * t_med)
        & (cos_t >= float(min_cos))
        & (cos_c >= float(min_cos))
    )

    hits: list[tuple[float, float, int, float]] = []
    idx = 0
    n_edges = int(is_rep_edge.size)
    while idx < n_edges:
        if not bool(is_rep_edge[idx]):
            idx += 1
            continue
        end = idx
        while end < n_edges and bool(is_rep_edge[end]):
            end += 1
        span_edges = end - idx
        if span_edges >= int(min_edges):
            sub_p = panels[idx : end + 1]
            same_rate = float(np.mean(sub_p[1:] == sub_p[:-1]))
            if same_rate < float(max_same_panel_rate):
                hits.append(
                    (float(times[idx]), float(times[end]), span_edges + 1, same_rate)
                )
        idx = end + 1

    if not hits:
        return 0, []
    worst = max(hits, key=lambda item: item[2])
    return len(hits), [
        f"repeated_percussion_crossover({len(hits)}runs,worst={worst[0]:.1f}-{worst[1]:.1f}s/{worst[2]}st)"
    ]


def _extract_rows_by_difficulty(
    parsed: Any,
    extract_rows_fn: collections.abc.Callable[
        [Any, Any], list[tuple[float, float, str]]
    ],
) -> dict[str, list[tuple[float, float, str]]]:
    """Extract active rows keyed by lowercase difficulty for dance-single charts."""
    out: dict[str, list[tuple[float, float, str]]] = {}
    for ch in getattr(parsed, "charts", ()):
        st = str(getattr(ch, "stepstype", getattr(ch, "steps_type", "")) or "").lower()
        if st and st != "dance-single":
            continue
        dkey = str(getattr(ch, "difficulty", "") or "").strip().lower()
        if dkey and dkey not in out:
            out[dkey] = extract_rows_fn(parsed, ch)
    return out


def _find_chart_by_difficulty(parsed: Any, target_diff: str) -> Any:
    """Return the first dance-single chart matching lowercase ``target_diff``."""
    want = str(target_diff).strip().lower()
    for ch in getattr(parsed, "charts", ()):
        st = str(getattr(ch, "stepstype", getattr(ch, "steps_type", "")) or "").lower()
        if st and st != "dance-single":
            continue
        if str(getattr(ch, "difficulty", "") or "").strip().lower() == want:
            return ch
    return None


def audit_cross_difficulty_feel(
    parsed: Any,
    *,
    extract_rows_fn: collections.abc.Callable[
        [Any, Any], list[tuple[float, float, str]]
    ],
    rms_db: np.ndarray | None = None,
    rms_t: np.ndarray | None = None,
    cross_diff_late_sec: float = DEFAULT_CROSS_DIFF_LATE_START_SEC,
    hard_intro_dropout_sec: float = DEFAULT_HARD_INTRO_DROPOUT_SEC,
) -> tuple[float | None, list[str]]:
    """Audit sibling difficulties for Hard late starts, Hard intro gaps, and density inversions."""
    by_diff = _extract_rows_by_difficulty(parsed, extract_rows_fn)
    flags: list[str] = []

    present = [d for d in _DIFFICULTY_ORDER if d in by_diff and len(by_diff[d]) > 0]
    for d_lo, d_hi in zip(present, present[1:], strict=False):
        n_lo = len(by_diff[d_lo])
        n_hi = len(by_diff[d_hi])
        if n_lo > n_hi:
            flags.append(f"non_monotonic_density({d_lo}={n_lo}>{d_hi}={n_hi})")

    hard_lag: float | None = None
    if (
        "hard" in by_diff
        and "challenge" in by_diff
        and by_diff["hard"]
        and by_diff["challenge"]
    ):
        hard_t0 = float(by_diff["hard"][0][1])
        chal_t0 = float(by_diff["challenge"][0][1])
        hard_lag = hard_t0 - chal_t0
        if hard_lag >= float(cross_diff_late_sec):
            flags.append(
                f"cross_diff_late_start(Hard={hard_t0:.2f}s vs Challenge={chal_t0:.2f}s,+{hard_lag:.2f}s)"
            )

    if (
        "hard" in by_diff
        and len(by_diff["hard"]) >= 2
        and rms_db is not None
        and rms_t is not None
    ):
        hard_times = np.asarray([r[1] for r in by_diff["hard"]], dtype=np.float64)
        hard_holds = extract_hold_intervals(
            parsed, _find_chart_by_difficulty(parsed, "hard")
        )
        _, _, h_flags = detect_loud_dropout_flags(
            hard_times,
            rms_db,
            rms_t,
            hold_intervals=hard_holds,
            intro_min_gap_sec=float(hard_intro_dropout_sec),
            mid_min_gap_sec=1e9,  # Intro-focused sibling guard
            label_prefix="hard_",
        )
        flags.extend(h_flags)

    return hard_lag, flags


def audit_chart_feel_defects(
    parsed: Any,
    rows: collections.abc.Sequence[tuple[float, float, str]],
    *,
    difficulty: str,
    extract_rows_fn: collections.abc.Callable[
        [Any, Any], list[tuple[float, float, str]]
    ],
    chart: Any = None,
    rms_db: np.ndarray | None = None,
    rms_t: np.ndarray | None = None,
    spec: np.ndarray | None = None,
    freqs: np.ndarray | None = None,
    sr: int = 22050,
    hop_length: int = 220,
) -> PackFeelAuditSummary:
    """Run all reference-free feel-defect checks for one simfile."""
    note_times = np.asarray([r[1] for r in rows], dtype=np.float64)
    flags: list[str] = []
    target_chart = (
        chart if chart is not None else _find_chart_by_difficulty(parsed, difficulty)
    )
    hold_intervals = extract_hold_intervals(parsed, target_chart)

    in_gap, mid_gap, drop_flags = detect_loud_dropout_flags(
        note_times,
        rms_db,
        rms_t,
        hold_intervals=hold_intervals,
    )
    flags.extend(drop_flags)

    max_drought, jmp_flags = detect_jump_drought_flags(rows, difficulty=difficulty)
    flags.extend(jmp_flags)

    rep_runs, rep_flags = detect_repeated_percussion_crossover_flags(
        rows,
        spec=spec,
        freqs=freqs,
        sr=sr,
        hop_length=hop_length,
    )
    flags.extend(rep_flags)

    hard_lag, xdiff_flags = audit_cross_difficulty_feel(
        parsed,
        extract_rows_fn=extract_rows_fn,
        rms_db=rms_db,
        rms_t=rms_t,
    )
    flags.extend(xdiff_flags)

    return PackFeelAuditSummary(
        intro_dropout_sec=in_gap,
        mid_song_dropout_sec=mid_gap,
        max_jump_drought_sec=max_drought,
        hard_start_lag_sec=hard_lag,
        repeated_percussion_crossover_runs=rep_runs,
        flags=tuple(flags),
    )
