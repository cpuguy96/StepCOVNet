"""Pad-ergonomics admission filter and per-song musical/chart diversity telemetry."""

from __future__ import annotations

import dataclasses
import hashlib
import math
import re
import unicodedata
from collections.abc import Sequence

import numpy as np

from stepcovnet.dataset_prep import models, timing_convert

__all__ = [
    "BPM_BUCKET_ORDER",
    "DEFAULT_IMMEDIATE_INTRO_MAX_BEAT",
    "DEFAULT_MAX_DUMP_SUB80MS_RATE",
    "DEFAULT_MAX_FAST_JACK_100MS_RATE",
    "DEFAULT_MAX_HAND_RATE",
    "HOLD_STYLE_ORDER",
    "STANDARD_DIFFICULTIES",
    "ChartErgonomics",
    "SongDiversityMetrics",
    "analyze_chart_ergonomics",
    "classify_bpm_bucket",
    "classify_hold_style",
    "classify_pack_flux_offsets",
    "evaluate_pad_legality",
    "normalize_charter_key",
    "select_single_diff_overflow_keys",
]

DEFAULT_MAX_HAND_RATE: float = 0.03
DEFAULT_MAX_FAST_JACK_100MS_RATE: float = 0.08
DEFAULT_MAX_DUMP_SUB80MS_RATE: float = 0.55
DEFAULT_IMMEDIATE_INTRO_MAX_BEAT: float = 8.0

STANDARD_DIFFICULTIES: tuple[str, ...] = (
    "beginner",
    "easy",
    "medium",
    "hard",
    "challenge",
)
_STANDARD_DIFF_SET: frozenset[str] = frozenset(STANDARD_DIFFICULTIES)
BPM_BUCKET_ORDER: tuple[str, ...] = ("lt_105", "105_145", "145_185", "ge_185")
HOLD_STYLE_ORDER: tuple[str, ...] = ("low_lt6", "med_6_15", "high_ge15")

_CHARTER_SEP_RE = re.compile(r"[^\w]+", re.UNICODE)
# Ternary fractions in StepMania (4 beats/measure): 12ths (1/3, 2/3),
# 24ths (1/6, 5/6), and ternary 48ths (1/12, 5/12, 7/12, 11/12) vs odd 32nds.
# Min separation vs 32nds is 1/8 - 1/12 = 0.0417 > 2 * 0.018 (zero overlap).
_TERNARY_FRACS = np.asarray(
    [
        1.0 / 12.0,
        1.0 / 6.0,
        1.0 / 3.0,
        5.0 / 12.0,
        7.0 / 12.0,
        2.0 / 3.0,
        5.0 / 6.0,
        11.0 / 12.0,
    ],
    dtype=np.float64,
)
_SUBDIV32_FRACS = np.asarray([0.125, 0.375, 0.625, 0.875], dtype=np.float64)
_SUBDIV_MATCH_TOL: float = 0.018


@dataclasses.dataclass(frozen=True)
class ChartErgonomics:
    """Ergonomics and rhythmic-structure metrics for one ``dance-single`` chart.

    All rate metrics are computed over active press rows (rows with at least one
    tap ``"1"`` or hold/roll head ``"2"``), so release-only tail rows (``"3000"``)
    cannot dilute keyboard-ergonomics or rhythmic-subdivision rates.

    Attributes:
        difficulty: Lowercase difficulty label (e.g. ``"challenge"``).
        meter: Numeric chart difficulty meter.
        num_steps: Total encoded step rows in the chart (incl. hold tails).
        num_press_rows: Active press rows (excluding release-only tail rows).
        hand_press_rate: Fraction of press rows with ``>= 3`` simultaneous presses.
        quad_press_rate: Fraction of press rows with ``4`` simultaneous presses.
        fast_jack_100ms_rate: Fraction of press rows repeating any panel pressed
            in the immediately preceding press row within ``0 < dt < 0.100 s``.
        dump_sub80ms_rate: Fraction of press rows with ``0 < dt < 0.080 s``.
        hold_start_rate: Fraction of press rows containing a hold/roll head.
        jump_rate: Fraction of press rows with exactly ``2`` simultaneous presses.
        first_note_beat: Beat index of the first press row, or ``None``.
        triplet_step_rate: Fraction of press rows aligned to ``12th/24th/48th``
            ternary subdivisions.
        subdiv32_step_rate: Fraction of press rows aligned to odd ``32nd`` slots.
    """

    difficulty: str
    meter: int
    num_steps: int
    num_press_rows: int
    hand_press_rate: float
    quad_press_rate: float
    fast_jack_100ms_rate: float
    dump_sub80ms_rate: float
    hold_start_rate: float
    jump_rate: float
    first_note_beat: float | None
    triplet_step_rate: float
    subdiv32_step_rate: float


@dataclasses.dataclass(frozen=True)
class SongDiversityMetrics:
    """Song-level choreography, tempo, intro, and style diversity metrics.

    Attributes:
        bundle: Normalized pack bundle slug.
        song_id: Normalized song slug.
        initial_bpm: Primary song tempo in BPM.
        bpm_bucket: One of ``"lt_105"``, ``"105_145"``, ``"145_185"``, ``"ge_185"``.
        n_standard_diffs: Count of distinct valid standard difficulties present.
        difficulties: Sorted tuple of present standard difficulty labels.
        has_full_5diffs: True when all 5 standard difficulties are present.
        has_multi_diff_ge3: True when at least 3 standard difficulties are present.
        is_single_diff: True when ``n_standard_diffs == 1``.
        charter: Canonical normalized Unicode author slug (``"unknown"`` if blank).
        total_steps: Total step rows summed across standard charts.
        first_note_beat: Earliest first-note beat across standard charts.
        is_immediate_intro: True when ``first_note_beat < 8.0``.
        mean_hold_start_rate: Press-weighted hold-start rate across charts.
        hold_style_bucket: One of ``"low_lt6"``, ``"med_6_15"``, ``"high_ge15"``.
        mean_jump_rate: Press-weighted jump rate across charts.
        has_triplets: True when any standard chart uses real ternary subdivisions.
        has_32nds: True when the challenge (or hardest) chart uses real ``32nd``s.
        max_hand_press_rate: Maximum ``hand_press_rate`` across standard charts.
        max_fast_jack_100ms_rate: Maximum ``fast_jack_100ms_rate`` across charts.
        max_dump_sub80ms_rate: Maximum ``dump_sub80ms_rate`` across charts.
    """

    bundle: str
    song_id: str
    initial_bpm: float
    bpm_bucket: str
    n_standard_diffs: int
    difficulties: tuple[str, ...]
    has_full_5diffs: bool
    has_multi_diff_ge3: bool
    is_single_diff: bool
    charter: str
    total_steps: int
    first_note_beat: float | None
    is_immediate_intro: bool
    mean_hold_start_rate: float
    hold_style_bucket: str
    mean_jump_rate: float
    has_triplets: bool
    has_32nds: bool
    max_hand_press_rate: float
    max_fast_jack_100ms_rate: float
    max_dump_sub80ms_rate: float


def classify_bpm_bucket(bpm: float) -> str:
    """Return canonical BPM bucket slug for ``bpm``.

    Args:
        bpm: Finite song tempo in beats per minute.

    Returns:
        One of ``"lt_105"``, ``"105_145"``, ``"145_185"``, or ``"ge_185"``.

    Raises:
        ValueError: When ``bpm`` is not finite.
    """
    val = float(bpm)
    if not math.isfinite(val):
        raise ValueError(f"bpm must be finite; got {bpm}")
    if val < 105.0:
        return "lt_105"
    if val < 145.0:
        return "105_145"
    if val < 185.0:
        return "145_185"
    return "ge_185"


def classify_hold_style(hold_start_rate: float) -> str:
    """Return canonical hold-density style bucket slug.

    Args:
        hold_start_rate: Finite fraction of press rows initiating a hold/roll.

    Returns:
        One of ``"low_lt6"``, ``"med_6_15"``, or ``"high_ge15"``.

    Raises:
        ValueError: When ``hold_start_rate`` is not finite.
    """
    rate = float(hold_start_rate)
    if not math.isfinite(rate):
        raise ValueError(f"hold_start_rate must be finite; got {hold_start_rate}")
    if rate < 0.06:
        return "low_lt6"
    if rate < 0.15:
        return "med_6_15"
    return "high_ge15"


def normalize_charter_key(credit: str) -> str:
    """Return canonical NFKC-casefolded Unicode charter slug (or ``"unknown"``).

    Args:
        credit: Raw simfile chart ``#CREDIT`` or author tag.

    Returns:
        Normalized author key preserving CJK/non-ASCII scripts, or ``"unknown"``.
    """
    norm = unicodedata.normalize("NFKC", str(credit or "").strip()).casefold()
    slug = _CHARTER_SEP_RE.sub("_", norm).strip("_")
    return slug if slug else "unknown"


def analyze_chart_ergonomics(
    chart: models.ParsedChart,
    metadata: models.SimfileMetadata,
) -> ChartErgonomics:
    """Compute pad-ergonomics and rhythmic metrics for a single chart.

    Args:
        chart: Parsed ``dance-single`` chart.
        metadata: Parent song metadata containing timing segments.

    Returns:
        Populated ``ChartErgonomics`` summary.
    """
    diff = str(chart.summary.difficulty or "").strip().lower()
    meter = int(chart.summary.meter)
    rows = chart.arrow_rows
    times = chart.times_sec
    n_steps = min(len(rows), len(times))
    if n_steps <= 0:
        return ChartErgonomics(
            difficulty=diff,
            meter=meter,
            num_steps=0,
            num_press_rows=0,
            hand_press_rate=0.0,
            quad_press_rate=0.0,
            fast_jack_100ms_rate=0.0,
            dump_sub80ms_rate=0.0,
            hold_start_rate=0.0,
            jump_rate=0.0,
            first_note_beat=None,
            triplet_step_rate=0.0,
            subdiv32_step_rate=0.0,
        )

    press_times: list[float] = []
    hands = 0
    quads = 0
    fast_jacks = 0
    sub80 = 0
    hold_starts = 0
    jumps = 0
    prev_press_cols: set[int] = set()
    prev_press_t = -1e9

    for row, t_raw in zip(rows[:n_steps], times[:n_steps], strict=True):
        press_cols = {i for i, ch in enumerate(row[:4]) if ch in ("1", "2")}
        if not press_cols:
            continue
        t_val = float(t_raw)
        press_times.append(t_val)
        if "2" in row[:4]:
            hold_starts += 1
        n_press = len(press_cols)
        if n_press == 2:
            jumps += 1
        elif n_press >= 3:
            hands += 1
            if n_press >= 4:
                quads += 1
        dt = t_val - prev_press_t
        if 0.0 < dt < 0.080:
            sub80 += 1
        if 0.0 < dt < 0.100 and (press_cols & prev_press_cols):
            fast_jacks += 1
        prev_press_cols = press_cols
        prev_press_t = t_val

    n_press_rows = len(press_times)
    if n_press_rows <= 0:
        return ChartErgonomics(
            difficulty=diff,
            meter=meter,
            num_steps=n_steps,
            num_press_rows=0,
            hand_press_rate=0.0,
            quad_press_rate=0.0,
            fast_jack_100ms_rate=0.0,
            dump_sub80ms_rate=0.0,
            hold_start_rate=0.0,
            jump_rate=0.0,
            first_note_beat=None,
            triplet_step_rate=0.0,
            subdiv32_step_rate=0.0,
        )

    segments = models.resolve_timing_segments(metadata, chart)
    first_beat: float | None = None
    triplets = 0
    sub32s = 0
    if segments and all(
        math.isfinite(float(s.bpm)) and float(s.bpm) > 0.0 for s in segments
    ):
        beats = timing_convert.times_to_beats_array(
            np.asarray(press_times, dtype=np.float64), metadata.offset_sec, segments
        )
        first_beat = float(beats[0])
        fracs = beats - np.floor(beats)
        best_tri = np.min(np.abs(fracs[:, None] - _TERNARY_FRACS[None, :]), axis=1)
        best_32 = np.min(np.abs(fracs[:, None] - _SUBDIV32_FRACS[None, :]), axis=1)
        is_tri = (best_tri <= _SUBDIV_MATCH_TOL) & (best_tri <= best_32)
        is_32 = (~is_tri) & (best_32 <= _SUBDIV_MATCH_TOL)
        triplets = int(np.sum(is_tri))
        sub32s = int(np.sum(is_32))

    denom = float(n_press_rows)
    return ChartErgonomics(
        difficulty=diff,
        meter=meter,
        num_steps=n_steps,
        num_press_rows=n_press_rows,
        hand_press_rate=hands / denom,
        quad_press_rate=quads / denom,
        fast_jack_100ms_rate=fast_jacks / denom,
        dump_sub80ms_rate=sub80 / denom,
        hold_start_rate=hold_starts / denom,
        jump_rate=jumps / denom,
        first_note_beat=first_beat,
        triplet_step_rate=triplets / denom,
        subdiv32_step_rate=sub32s / denom,
    )


def _resolve_song_charter(charts: Sequence[models.ParsedChart]) -> str:
    """Return normalized primary charter credit across ``charts``."""
    for ch in charts:
        slug = normalize_charter_key(ch.summary.credit)
        if slug != "unknown":
            return slug
    return "unknown"


def evaluate_pad_legality(
    pack: models.ParsedSongPack,
    *,
    max_hand_rate: float = DEFAULT_MAX_HAND_RATE,
    max_fast_jack_100ms_rate: float = DEFAULT_MAX_FAST_JACK_100MS_RATE,
    max_dump_sub80ms_rate: float = DEFAULT_MAX_DUMP_SUB80MS_RATE,
    max_single_meter_only: int = 16,
    immediate_intro_max_beat: float = DEFAULT_IMMEDIATE_INTRO_MAX_BEAT,
    included_chart_indices: Sequence[int] | None = None,
) -> tuple[bool, tuple[str, ...], SongDiversityMetrics]:
    """Audit a prepared song for pad-only legality and compute diversity metrics.

    Args:
        pack: Parsed song pack loaded from ``*.chart.json``.
        max_hand_rate: Reject if any standard chart exceeds this 3+/4-panel
            simultaneous press fraction.
        max_fast_jack_100ms_rate: Reject if any standard chart exceeds this
            ``< 100 ms`` overlapping-panel jack rate.
        max_dump_sub80ms_rate: Reject if any standard chart exceeds this
            ``< 80 ms`` inter-step dumpstream fraction.
        max_single_meter_only: Reject single-difficulty songs above this meter.
        immediate_intro_max_beat: Beat threshold below which a song counts as
            having an immediate (non-4-bar-blank) intro.
        included_chart_indices: Optional subset of ``pack.charts`` indices to
            evaluate instead of all charts in ``pack``.

    Returns:
        Tuple ``(passed, rejected_reasons, diversity_metrics)``.
    """
    for name, val in (
        ("max_hand_rate", max_hand_rate),
        ("max_fast_jack_100ms_rate", max_fast_jack_100ms_rate),
        ("max_dump_sub80ms_rate", max_dump_sub80ms_rate),
        ("immediate_intro_max_beat", immediate_intro_max_beat),
    ):
        if not math.isfinite(float(val)):
            raise ValueError(f"{name} must be finite; got {val}")
    idx_filter = (
        set(included_chart_indices) if included_chart_indices is not None else None
    )
    cand_charts = [
        ch
        for idx, ch in enumerate(pack.charts)
        if (idx_filter is None or idx in idx_filter)
        and ch.summary.num_steps > 0
        and len(ch.arrow_rows) > 0
        and len(ch.times_sec) > 0
        and str(ch.summary.difficulty or "").strip().lower() in _STANDARD_DIFF_SET
    ]
    paired = [(ch, analyze_chart_ergonomics(ch, pack.metadata)) for ch in cand_charts]
    valid_pairs = [(ch, e) for ch, e in paired if e.num_press_rows > 0]
    raw_bpm = float(pack.metadata.initial_bpm)
    bpm = raw_bpm if math.isfinite(raw_bpm) else 0.0
    bpm_bucket = classify_bpm_bucket(bpm)

    if not valid_pairs:
        empty_metrics = SongDiversityMetrics(
            bundle=pack.normalized_bundle,
            song_id=pack.normalized_id,
            initial_bpm=bpm,
            bpm_bucket=bpm_bucket,
            n_standard_diffs=0,
            difficulties=(),
            has_full_5diffs=False,
            has_multi_diff_ge3=False,
            is_single_diff=False,
            charter="unknown",
            total_steps=0,
            first_note_beat=None,
            is_immediate_intro=False,
            mean_hold_start_rate=0.0,
            hold_style_bucket=classify_hold_style(0.0),
            mean_jump_rate=0.0,
            has_triplets=False,
            has_32nds=False,
            max_hand_press_rate=0.0,
            max_fast_jack_100ms_rate=0.0,
            max_dump_sub80ms_rate=0.0,
        )
        return False, ("no_valid_charts",), empty_metrics

    std_charts = [ch for ch, _ in valid_pairs]
    ergos = [e for _, e in valid_pairs]
    total_steps = sum(e.num_steps for e in ergos)
    press_denom = float(sum(e.num_press_rows for e in ergos))
    mean_hold = sum(e.hold_start_rate * e.num_press_rows for e in ergos) / press_denom
    mean_jump = sum(e.jump_rate * e.num_press_rows for e in ergos) / press_denom
    first_beats = [e.first_note_beat for e in ergos if e.first_note_beat is not None]
    min_first_beat = min(first_beats) if first_beats else None
    max_hand = max(e.hand_press_rate for e in ergos)
    max_fj = max(e.fast_jack_100ms_rate for e in ergos)
    max_dump = max(e.dump_sub80ms_rate for e in ergos)

    diff_set = sorted({e.difficulty for e in ergos})
    has_full_5 = all(d in diff_set for d in STANDARD_DIFFICULTIES)
    chal_ergos = [e for e in ergos if e.difficulty == "challenge"]
    target_32_chart = (
        max(chal_ergos, key=lambda e: (e.meter, e.num_press_rows))
        if chal_ergos
        else max(ergos, key=lambda e: (e.meter, e.num_press_rows))
    )
    has_triplets = any(
        e.num_press_rows >= 20 and e.triplet_step_rate >= 0.02 for e in ergos
    )
    has_32nds = (
        target_32_chart.num_press_rows >= 20
        and target_32_chart.subdiv32_step_rate >= 0.01
    )

    reasons: list[str] = []
    if len(diff_set) == 1 and max(e.meter for e in ergos) > int(max_single_meter_only):
        reasons.append("extreme_single_meter")
    if max_hand > float(max_hand_rate):
        reasons.append("keyboard_hands")
    if max_fj > float(max_fast_jack_100ms_rate):
        reasons.append("keyboard_fast_jacks")
    if max_dump > float(max_dump_sub80ms_rate):
        reasons.append("keyboard_dumpstream")

    metrics = SongDiversityMetrics(
        bundle=pack.normalized_bundle,
        song_id=pack.normalized_id,
        initial_bpm=bpm,
        bpm_bucket=bpm_bucket,
        n_standard_diffs=len(diff_set),
        difficulties=tuple(diff_set),
        has_full_5diffs=has_full_5,
        has_multi_diff_ge3=(len(diff_set) >= 3),
        is_single_diff=(len(diff_set) == 1),
        charter=_resolve_song_charter(std_charts),
        total_steps=total_steps,
        first_note_beat=min_first_beat,
        is_immediate_intro=(
            min_first_beat is not None
            and min_first_beat < float(immediate_intro_max_beat)
        ),
        mean_hold_start_rate=mean_hold,
        hold_style_bucket=classify_hold_style(mean_hold),
        mean_jump_rate=mean_jump,
        has_triplets=has_triplets,
        has_32nds=has_32nds,
        max_hand_press_rate=max_hand,
        max_fast_jack_100ms_rate=max_fj,
        max_dump_sub80ms_rate=max_dump,
    )
    return not reasons, tuple(reasons), metrics


def select_single_diff_overflow_keys(
    single_diff_keys: Sequence[str],
    n_multi_diff: int,
    max_single_diff_share: float,
    *,
    seed: int = 42,
) -> set[str]:
    """Return deterministic pack-stratified overflow single-diff keys over cap.

    Args:
        single_diff_keys: Candidate kept single-difficulty song keys.
        n_multi_diff: Count of kept multi-difficulty (``>= 2`` diffs) songs.
        max_single_diff_share: Maximum fraction of single-diff songs in ``[0, 1)``.
        seed: Deterministic hash seed for unbiased tie-breaking.

    Returns:
        Set of overflow song keys to drop so the share cap holds.

    Raises:
        ValueError: When ``max_single_diff_share`` is outside ``[0, 1)``.
    """
    cap = float(max_single_diff_share)
    if not (math.isfinite(cap) and 0.0 <= cap < 1.0):
        raise ValueError(f"max_single_diff_share must be in [0, 1); got {cap}")
    max_allowed = int(math.floor(max(int(n_multi_diff), 0) * cap / (1.0 - cap)))
    if len(single_diff_keys) <= max_allowed:
        return set()

    def _h(token: str) -> tuple[str, str]:
        return (hashlib.sha256(f"{seed}:{token}".encode()).hexdigest(), token)

    by_pack: dict[str, list[str]] = {}
    for key in single_diff_keys:
        pack = key.split("/", 1)[0] if "/" in key else ""
        by_pack.setdefault(pack, []).append(key)
    queues = [sorted(by_pack[p], key=_h) for p in sorted(by_pack, key=_h)]
    ordered: list[str] = []
    idx = 0
    while len(ordered) < len(single_diff_keys):
        for q in queues:
            if idx < len(q):
                ordered.append(q[idx])
        idx += 1
    return set(ordered[max_allowed:])


def classify_pack_flux_offsets(
    vals: Sequence[float],
) -> tuple[float | None, float | None, str]:
    """Classify a pack's Null vs ITG2 sync alignment from per-song flux offsets.

    Args:
        vals: Per-song onset-flux peak residuals in milliseconds.

    Returns:
        Tuple ``(median_ms, iqr_ms, classification)`` where ``classification`` is
        one of ``"insufficient_data"``, ``"drifting_or_misaligned"``,
        ``"itg2_minus9ms"``, or ``"null_0ms"``.
    """
    finite = [float(v) for v in vals if math.isfinite(float(v))]
    if len(finite) < 3:
        return None, None, "insufficient_data"
    arr = np.asarray(finite, dtype=np.float64)
    med = float(np.median(arr))
    iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25))
    if iqr > 15.0 or med < -7.5 or med > 16.0:
        return med, iqr, "drifting_or_misaligned"
    if med >= 4.0:
        return med, iqr, "itg2_minus9ms"
    return med, iqr, "null_0ms"
