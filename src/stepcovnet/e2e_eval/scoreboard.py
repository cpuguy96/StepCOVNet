"""Machine-readable scoreboard, Pareto frontier, and plateau detection for E2E runs."""

from __future__ import annotations

import collections.abc
import dataclasses
import json
import math
import pathlib
from typing import Any

from stepcovnet import e2e_eval

DEFAULT_SEARCH_ROOTS: tuple[str, ...] = ("experiments/e2e", "logs")
VALID_SORT_KEYS: tuple[str, ...] = (
    "e2e_score",
    "ev_f1_20ms",
    "ev_f1_50ms",
    "matched_note_kind_acc",
    "style_match",
    "arrow_dist_match",
    "sec_per_song",
    "started_utc",
    "run_name",
)
PLATEAU_WINDOW = 5
PLATEAU_TOLERANCE = 0.0020
CACHE_ASYMMETRY_THRESHOLD_PP = 10.0


@dataclasses.dataclass(frozen=True)
class E2eScoreboardRow:
    """Normalized summary of one E2E evaluation report.

    Attributes:
        run_name: Run identifier from report or file parent directory.
        source: Origin label (e.g. ``"e2e"``, ``"logs"``, or ``"local"``).
        report_path: Path to the source evaluation JSON file.
        mode: Evaluated pipeline mode (e.g. ``"e2e"``, ``"oracle_grid"``).
        e2e_score: Composite E2E score in ``[0, 1]``.
        ev_f1_20ms: Pooled ±20 ms event F1.
        ev_f1_50ms: Pooled ±50 ms event F1.
        matched_note_kind_acc: Note-kind accuracy on ±20 ms matched steps.
        matched_k4_arrow_acc: Klein-4 symmetry-invariant arrow accuracy on matched steps.
        arrow_dist_match: Corpus-level ``1 - JSD`` over 256 arrow classes.
        note_kind_dist_match: Corpus-level ``1 - JSD`` over 5 note-kind categories.
        style_match: Playability ergonomic style match in ``[0, 1]``.
        density_ratio: Predicted-to-GT total step count ratio.
        n_violations: Total hold-state grammar violations.
        doublestep_rate: Mean doublestep rate across charts.
        crossover_rate: Mean crossover rate across charts.
        jack_rate: Mean jack rate across charts.
        fast_jack_rate: Mean fast-jack rate across charts.
        panel_entropy: Mean 4-panel Shannon entropy across charts.
        max_same_panel_streak: Maximum consecutive same-panel single-step streak.
        pack_monotonicity_rate: Fraction of difficulty pairs scaling monotonically.
        sec_per_song: Mean wall-clock inference seconds per song.
        primary_bottleneck: Attribution-identified top bottleneck stage.
        guardrails_pass: True when all mandatory E2E guardrails pass.
        guardrail_failures: Tuple of failed guardrail names.
        n_songs: Evaluated song count.
        n_charts: Evaluated chart count.
        started_utc: ISO-8601 UTC timestamp string when recorded.
        eval_perf_status: Eval wall-clock profiler status (``"PASS"`` or ``"WARN"``).
        sm_tick_collisions: Total StepMania 192-tick quantization collisions.
        gt_crossover_rate: Mean ground-truth crossover rate across charts.
        candle_rate: Mean candle transition rate across charts.
        gt_candle_rate: Mean ground-truth candle rate across charts.
        stage1_s: Optional total Stage-1 wall-clock seconds from ``perf_profile``.
        stage2_s: Optional total Stage-2 decode seconds from ``perf_profile``.
        cache_hit_pct: Optional Stage-1 cache hit percentage from ``perf_profile``.
        n_chart_decodes: Optional total chart decodes summed into ``stage2_s``.
    """

    run_name: str
    source: str
    report_path: str
    mode: str
    e2e_score: float
    ev_f1_20ms: float
    ev_f1_50ms: float
    matched_note_kind_acc: float
    matched_k4_arrow_acc: float
    arrow_dist_match: float
    note_kind_dist_match: float
    style_match: float
    density_ratio: float
    n_violations: int
    doublestep_rate: float
    crossover_rate: float
    jack_rate: float
    fast_jack_rate: float
    panel_entropy: float
    max_same_panel_streak: int
    pack_monotonicity_rate: float
    sec_per_song: float
    primary_bottleneck: str
    guardrails_pass: bool
    guardrail_failures: tuple[str, ...] = ()
    n_songs: int = 0
    n_charts: int = 0
    started_utc: str = ""
    eval_perf_status: str = "PASS"
    sm_tick_collisions: int = 0
    gt_crossover_rate: float = 0.0
    candle_rate: float = 0.0
    gt_candle_rate: float = 0.0
    stage1_s: float | None = None
    stage2_s: float | None = None
    cache_hit_pct: float | None = None
    n_chart_decodes: int | None = None

    def as_dict(self) -> dict[str, object]:
        """Serialize scoreboard row to a JSON-compatible dictionary."""
        data = dataclasses.asdict(self)
        data["guardrail_failures"] = list(self.guardrail_failures)
        return data


def _optional_finite_float(value: object) -> float | None:
    """Return a finite float for numeric/string ``value``, else ``None``."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        parsed = float(value)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def _optional_nonneg_int(value: object) -> int | None:
    """Return a non-negative integer for integer/numeric-string ``value``, else ``None``."""
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        return None
    try:
        parsed = int(value)
    except ValueError:
        return None
    return parsed if parsed >= 0 else None


def _read_json_dict(path: pathlib.Path) -> dict[str, Any] | None:
    """Read a JSON object from ``path``, returning ``None`` on error."""
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return raw if isinstance(raw, dict) else None


def _source_tag(root: pathlib.Path) -> str:
    """Derive a compact origin tag from a search root path."""
    joined = root.as_posix().lower()
    if "e2e" in joined:
        return "e2e"
    if "logs" in joined:
        return "logs"
    return root.name or "local"


def load_e2e_report_row(
    report_path: str | pathlib.Path,
    *,
    source: str = "local",
    mode: str = "e2e",
) -> E2eScoreboardRow | None:
    """Parse one ``e2e_eval_v1`` JSON report into an :class:`E2eScoreboardRow`.

    Args:
        report_path: Path to an ``eval_e2e*.json`` report file.
        source: Short origin tag attached to the row.
        mode: Mode section to extract (default ``"e2e"``).

    Returns:
        Parsed :class:`E2eScoreboardRow`, or ``None`` if invalid or missing ``mode``.
    """
    path = pathlib.Path(report_path)
    data = _read_json_dict(path)
    if data is None or data.get("schema_version") != e2e_eval.SCHEMA_VERSION:
        return None
    modes = data.get("modes")
    if not isinstance(modes, dict) or mode not in modes:
        return None
    m = modes[mode]
    if not isinstance(m, dict):
        return None

    run_name = str(data.get("run_name") or "").strip()
    if not run_name:
        run_name = path.parent.name if path.stem == "eval_e2e" else path.stem
    attribution = data.get("attribution")
    primary_bottleneck = (
        str(attribution.get("primary_bottleneck") or "unknown")
        if isinstance(attribution, dict)
        else "unknown"
    )
    failures_raw = m.get("guardrail_failures") or []
    failures = tuple(str(x) for x in failures_raw if str(x))
    perf_prof = data.get("perf_profile")
    perf_dict = perf_prof if isinstance(perf_prof, dict) else {}
    perf_status = str(perf_dict.get("status") or "PASS")
    stage1_s = _optional_finite_float(perf_dict.get("stage1_s"))
    stage2_s = _optional_finite_float(perf_dict.get("stage2_s"))
    cache_hit_pct = _optional_finite_float(perf_dict.get("cache_hit_pct"))
    n_chart_decodes = _optional_nonneg_int(perf_dict.get("n_chart_decodes"))
    return E2eScoreboardRow(
        run_name=run_name,
        source=source,
        report_path=str(path),
        mode=mode,
        e2e_score=float(m.get("e2e_score", 0.0)),
        ev_f1_20ms=float(m.get("ev_f1_20ms", 0.0)),
        ev_f1_50ms=float(m.get("ev_f1_50ms", 0.0)),
        matched_note_kind_acc=float(m.get("matched_note_kind_acc", 0.0)),
        matched_k4_arrow_acc=float(m.get("matched_k4_arrow_acc", 0.0)),
        arrow_dist_match=float(m.get("arrow_dist_match", 0.0)),
        note_kind_dist_match=float(m.get("note_kind_dist_match", 0.0)),
        style_match=float(m.get("style_match", 0.0)),
        density_ratio=float(m.get("density_ratio", 0.0)),
        n_violations=int(m.get("n_violations", 0)),
        doublestep_rate=float(m.get("doublestep_rate", 0.0)),
        crossover_rate=float(m.get("crossover_rate", 0.0)),
        jack_rate=float(m.get("jack_rate", 0.0)),
        fast_jack_rate=float(m.get("fast_jack_rate", 0.0)),
        panel_entropy=float(m.get("panel_entropy", 0.0)),
        max_same_panel_streak=int(m.get("max_same_panel_streak", 0)),
        pack_monotonicity_rate=float(m.get("pack_monotonicity_rate", 1.0)),
        sec_per_song=float(m.get("sec_per_song", 0.0)),
        primary_bottleneck=primary_bottleneck,
        guardrails_pass=bool(m.get("guardrails_pass", False)),
        guardrail_failures=failures,
        n_songs=int(m.get("n_songs", data.get("n_songs", 0))),
        n_charts=int(m.get("n_charts", data.get("n_charts", 0))),
        started_utc=str(data.get("started_utc") or ""),
        eval_perf_status=perf_status,
        sm_tick_collisions=int(m.get("sm_tick_collisions", 0)),
        gt_crossover_rate=float(m.get("gt_crossover_rate", 0.0)),
        candle_rate=float(m.get("candle_rate", 0.0)),
        gt_candle_rate=float(m.get("gt_candle_rate", 0.0)),
        stage1_s=stage1_s,
        stage2_s=stage2_s,
        cache_hit_pct=cache_hit_pct,
        n_chart_decodes=n_chart_decodes,
    )


def scan_e2e_runs(
    roots: collections.abc.Sequence[str | pathlib.Path],
    *,
    name_filter: str = "",
    min_charts: int = 0,
    mode: str = "e2e",
) -> list[E2eScoreboardRow]:
    """Scan directories or report files for matching E2E evaluation reports.

    Args:
        roots: Directory paths (searched recursively for ``eval_e2e*.json``) or
            direct JSON file paths.
        name_filter: Optional case-insensitive substring filter on ``run_name``.
        min_charts: Minimum evaluated chart count required to include a row.
        mode: Evaluation mode to extract from each report.

    Returns:
        List of parsed :class:`E2eScoreboardRow` records.
    """
    needle = name_filter.strip().lower()
    rows: list[E2eScoreboardRow] = []
    seen_paths: set[pathlib.Path] = set()
    for raw_root in roots:
        root = pathlib.Path(raw_root)
        if root.is_file():
            candidates = [root]
            src_tag = "file"
        elif root.is_dir():
            candidates = sorted(root.rglob("eval_e2e*.json"))
            src_tag = _source_tag(root)
        else:
            continue
        for cand in candidates:
            resolved = cand.resolve()
            if resolved in seen_paths:
                continue
            seen_paths.add(resolved)
            row = load_e2e_report_row(cand, source=src_tag, mode=mode)
            if row is None:
                continue
            if needle and needle not in row.run_name.lower():
                continue
            if row.n_charts < int(min_charts):
                continue
            rows.append(row)
    return rows


def rank_e2e_rows(
    rows: collections.abc.Sequence[E2eScoreboardRow],
    *,
    sort_by: str = "e2e_score",
) -> list[E2eScoreboardRow]:
    """Sort E2E scoreboard rows by ``sort_by``.

    Args:
        rows: Sequence of :class:`E2eScoreboardRow` instances.
        sort_by: Field name in :data:`VALID_SORT_KEYS`.

    Returns:
        Sorted list of :class:`E2eScoreboardRow` instances.

    Raises:
        ValueError: If ``sort_by`` is not in :data:`VALID_SORT_KEYS`.
    """
    if sort_by not in VALID_SORT_KEYS:
        raise ValueError(f"Unsupported sort_by {sort_by!r}; expected {VALID_SORT_KEYS}")

    if sort_by == "run_name":
        return sorted(rows, key=lambda r: (r.run_name.lower(), r.report_path))
    if sort_by == "sec_per_song":
        return sorted(rows, key=lambda r: (r.sec_per_song, -r.e2e_score, r.run_name))
    if sort_by == "started_utc":
        return sorted(
            rows,
            key=lambda r: (r.started_utc, r.e2e_score, r.run_name),
            reverse=True,
        )
    return sorted(
        rows,
        key=lambda r: (
            float(getattr(r, sort_by)),
            r.e2e_score,
            r.ev_f1_20ms,
            r.run_name,
        ),
        reverse=True,
    )


def compute_pareto_frontier(
    rows: collections.abc.Sequence[E2eScoreboardRow],
) -> set[str]:
    """Identify ``run_name`` values on the quality-vs-latency Pareto frontier.

    Only guardrail-passing runs with positive ``sec_per_song`` are eligible;
    a run is Pareto-optimal when no other eligible run has both strictly higher
    (or equal) ``e2e_score`` and strictly lower (or equal) ``sec_per_song`` with
    at least one strict improvement.

    Args:
        rows: Sequence of :class:`E2eScoreboardRow` instances.

    Returns:
        Set of Pareto-optimal ``run_name`` strings.
    """
    eligible = [r for r in rows if r.guardrails_pass and r.sec_per_song > 0.0]
    frontier: set[str] = set()
    for cand in eligible:
        dominated = False
        for other in eligible:
            if other is cand:
                continue
            better_or_eq_score = other.e2e_score >= cand.e2e_score
            faster_or_eq = other.sec_per_song <= cand.sec_per_song
            strictly_better = (
                other.e2e_score > cand.e2e_score
                or other.sec_per_song < cand.sec_per_song
            )
            if better_or_eq_score and faster_or_eq and strictly_better:
                dominated = True
                break
        if not dominated:
            frontier.add(cand.run_name)
    return frontier


def detect_e2e_plateau(
    rows: collections.abc.Sequence[E2eScoreboardRow],
    *,
    window: int = PLATEAU_WINDOW,
    min_gain: float = PLATEAU_TOLERANCE,
) -> dict[str, Any]:
    """Detect whether recent timestamped E2E runs have plateaued.

    Args:
        rows: Sequence of :class:`E2eScoreboardRow` records.
        window: Number of most-recent timestamped runs to check.
        min_gain: Minimum ``e2e_score`` gain over prior best to clear plateau.

    Returns:
        Dictionary with ``plateaued`` flag, ``window``, ``prior_best``,
        ``recent_best``, and ``gain`` metrics.
    """
    stamped = sorted(
        (r for r in rows if r.started_utc),
        key=lambda r: (r.started_utc, r.run_name),
    )
    if len(stamped) <= window:
        best = max((r.e2e_score for r in stamped), default=0.0)
        return {
            "plateaued": False,
            "window": int(window),
            "n_timestamped": len(stamped),
            "prior_best": best,
            "recent_best": best,
            "gain": 0.0,
        }
    prior = stamped[:-window]
    recent = stamped[-window:]
    prior_best = max(r.e2e_score for r in prior)
    recent_best = max(r.e2e_score for r in recent)
    gain = float(recent_best - prior_best)
    return {
        "plateaued": gain < float(min_gain),
        "window": int(window),
        "n_timestamped": len(stamped),
        "prior_best": float(prior_best),
        "recent_best": float(recent_best),
        "gain": gain,
    }


def _find_baseline_row(
    rows: collections.abc.Sequence[E2eScoreboardRow],
    baseline_name: str,
) -> E2eScoreboardRow | None:
    """Resolve a baseline row by exact name or case-insensitive substring."""
    if not baseline_name.strip():
        return None
    needle = baseline_name.strip().lower()
    for r in rows:
        if r.run_name.lower() == needle:
            return r
    for r in rows:
        if needle in r.run_name.lower():
            return r
    return None


def format_markdown_table(
    rows: collections.abc.Sequence[E2eScoreboardRow],
    *,
    baseline_name: str = "",
    top_k: int = 0,
) -> str:
    """Format ranked E2E scoreboard rows as a compact Markdown table.

    Args:
        rows: Ranked sequence of :class:`E2eScoreboardRow` records.
        baseline_name: Optional run name or substring for ``Δe2e`` comparisons.
        top_k: Maximum rows to show (``0`` shows all).

    Returns:
        Markdown scoreboard string.
    """
    if not rows:
        return "No E2E evaluation reports found."

    visible = list(rows[:top_k]) if top_k > 0 else list(rows)
    baseline = _find_baseline_row(rows, baseline_name)
    pareto_names = compute_pareto_frontier(rows)
    plateau = detect_e2e_plateau(rows)

    lines: list[str] = []
    if plateau["plateaued"]:
        lines.append(
            f"> **PLATEAU WARNING:** Last `{plateau['window']}` timestamped E2E runs "
            f"gained `{plateau['gain']:+.4f}` (`<{PLATEAU_TOLERANCE:.4f}`) over prior "
            f"best `{plateau['prior_best']:.4f}` — escalate tier or target top bottleneck."
        )
        lines.append("")

    header = (
        "| Run | Mode | E2E | Δe2e | evF1@20 | KindAcc | K4Acc | ArrowJSD | "
        "Style | Dens | Viol | Dbl | Jack | XO | Candle | s/song | Guardrails | Bottleneck |"
    )
    sep = (
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |"
    )
    lines.extend([header, sep])
    for r in visible:
        tag = f"{r.run_name}*" if r.run_name in pareto_names else r.run_name
        delta = (
            f"{(r.e2e_score - baseline.e2e_score) * 100.0:+.2f} pp"
            if baseline is not None
            else "-"
        )
        guard = (
            "PASS"
            if r.guardrails_pass
            else "FAIL(" + ",".join(r.guardrail_failures) + ")"
        )
        lines.append(
            f"| `{tag}` | `{r.mode}` | `{r.e2e_score:.4f}` | `{delta}` | "
            f"`{r.ev_f1_20ms:.4f}` | `{r.matched_note_kind_acc:.4f}` | "
            f"`{r.matched_k4_arrow_acc:.4f}` | `{r.arrow_dist_match:.4f}` | "
            f"`{r.style_match:.4f}` | `{r.density_ratio:.3f}` | "
            f"`{r.n_violations}` | `{r.doublestep_rate:.4f}` | "
            f"`{r.fast_jack_rate:.4f}` | `{r.crossover_rate:.3f}` | "
            f"`{r.candle_rate:.4f}` | `{r.sec_per_song:.1f}` | "
            f"`{guard}` | `{r.primary_bottleneck}` |"
        )
    if pareto_names:
        lines.append("")
        lines.append("`*` indicates Pareto-optimal `(e2e_score, sec_per_song)` run.")
    return "\n".join(lines)


def compute_paired_song_comparison(
    before_report_path: str | pathlib.Path,
    after_report_path: str | pathlib.Path,
    *,
    mode: str = "e2e",
    tie_tol: float = 1e-4,
) -> dict[str, Any]:
    """Compute paired per-song win/loss/tie statistics between two E2E JSON reports.

    Args:
        before_report_path: Baseline ``eval_e2e*.json`` path.
        after_report_path: Candidate ``eval_e2e*.json`` path.
        mode: Evaluation mode key to compare (default ``"e2e"``).
        tie_tol: Absolute delta tolerance within which song F1 is treated as a tie.

    Returns:
        Dictionary with ``n_common_songs``, win/loss/tie counts, mean delta,
        ``worst_regression``, and ``best_improvement``.
    """
    b_data = _read_json_dict(pathlib.Path(before_report_path)) or {}
    a_data = _read_json_dict(pathlib.Path(after_report_path)) or {}
    b_songs = b_data.get("modes", {}).get(mode, {}).get("per_song", {})
    a_songs = a_data.get("modes", {}).get(mode, {}).get("per_song", {})
    if not isinstance(b_songs, dict) or not isinstance(a_songs, dict):
        return {
            "n_common_songs": 0,
            "ev_f1_wins": 0,
            "ev_f1_losses": 0,
            "ev_f1_ties": 0,
            "ev_f1_win_rate": 0.0,
            "mean_delta_ev_f1_20ms": 0.0,
            "worst_regression": None,
            "best_improvement": None,
        }
    common = sorted(set(b_songs.keys()) & set(a_songs.keys()))
    if not common:
        return {
            "n_common_songs": 0,
            "ev_f1_wins": 0,
            "ev_f1_losses": 0,
            "ev_f1_ties": 0,
            "ev_f1_win_rate": 0.0,
            "mean_delta_ev_f1_20ms": 0.0,
            "worst_regression": None,
            "best_improvement": None,
        }

    deltas: list[tuple[str, float]] = []
    wins = losses = ties = 0
    for key in common:
        delta = float(a_songs[key].get("ev_f1_20ms", 0.0)) - float(
            b_songs[key].get("ev_f1_20ms", 0.0)
        )
        deltas.append((key, delta))
        if delta > float(tie_tol):
            wins += 1
        elif delta < -float(tie_tol):
            losses += 1
        else:
            ties += 1
    deltas.sort(key=lambda item: (item[1], item[0]))
    worst_key, worst_val = deltas[0]
    best_key, best_val = deltas[-1]
    mean_delta = sum(d for _, d in deltas) / float(len(deltas))
    return {
        "n_common_songs": len(common),
        "ev_f1_wins": wins,
        "ev_f1_losses": losses,
        "ev_f1_ties": ties,
        "ev_f1_win_rate": float(wins / len(common)),
        "mean_delta_ev_f1_20ms": float(mean_delta),
        "worst_regression": {
            "song_key": worst_key,
            "delta_ev_f1_20ms": float(worst_val),
        },
        "best_improvement": {"song_key": best_key, "delta_ev_f1_20ms": float(best_val)},
    }


def format_before_after_table(
    before_row: E2eScoreboardRow,
    after_row: E2eScoreboardRow,
    *,
    paired_stats: collections.abc.Mapping[str, Any] | None = None,
    swarm_telemetry: collections.abc.Mapping[str, Any] | None = None,
) -> str:
    """Render a Before vs. After E2E comparison scorecard table.

    Args:
        before_row: Baseline :class:`E2eScoreboardRow`.
        after_row: Candidate :class:`E2eScoreboardRow`.
        paired_stats: Optional paired per-song statistics from
            :func:`compute_paired_song_comparison`.
        swarm_telemetry: Optional Part-2 autoresearch & swarm telemetry dict.

    Returns:
        Markdown Before vs. After scorecard table.
    """

    def _pp(after_val: float, before_val: float) -> str:
        return f"{(after_val - before_val) * 100.0:+.2f} pp"

    lines = [
        "# End-to-End Chart Generation Before vs. After Scorecard",
        "",
        "## 1. End-to-End Chart Quality & Latency",
        "",
        f"- **Before:** `{before_row.run_name}` (`{before_row.n_songs}` songs, `{before_row.n_charts}` charts)",
        f"- **After:** `{after_row.run_name}` (`{after_row.n_songs}` songs, `{after_row.n_charts}` charts)",
        "",
        "| Metric | Before | After | Δ |",
        "| --- | ---: | ---: | ---: |",
        f"| **Composite `e2e_score`** | `{before_row.e2e_score:.4f}` | **`{after_row.e2e_score:.4f}`** | `{_pp(after_row.e2e_score, before_row.e2e_score)}` |",
        f"| **Raw-Audio `evF1@20ms`** | `{before_row.ev_f1_20ms:.4f}` | `{after_row.ev_f1_20ms:.4f}` | `{_pp(after_row.ev_f1_20ms, before_row.ev_f1_20ms)}` |",
        f"| **Raw-Audio `evF1@50ms`** | `{before_row.ev_f1_50ms:.4f}` | `{after_row.ev_f1_50ms:.4f}` | `{_pp(after_row.ev_f1_50ms, before_row.ev_f1_50ms)}` |",
        f"| **Matched `NoteKindAcc`** | `{before_row.matched_note_kind_acc:.4f}` | `{after_row.matched_note_kind_acc:.4f}` | `{_pp(after_row.matched_note_kind_acc, before_row.matched_note_kind_acc)}` |",
        f"| **Matched `K4 ArrowAcc`** | `{before_row.matched_k4_arrow_acc:.4f}` | `{after_row.matched_k4_arrow_acc:.4f}` | `{_pp(after_row.matched_k4_arrow_acc, before_row.matched_k4_arrow_acc)}` |",
        f"| **Arrow Dist `1 - JSD`** | `{before_row.arrow_dist_match:.4f}` | `{after_row.arrow_dist_match:.4f}` | `{_pp(after_row.arrow_dist_match, before_row.arrow_dist_match)}` |",
        f"| **Ergonomic `style_match`** | `{before_row.style_match:.4f}` | `{after_row.style_match:.4f}` | `{_pp(after_row.style_match, before_row.style_match)}` |",
        f"| **Density Ratio** | `{before_row.density_ratio:.4f}` | `{after_row.density_ratio:.4f}` | `{after_row.density_ratio - before_row.density_ratio:+.4f}` |",
        f"| **Pack Monotonicity** | `{before_row.pack_monotonicity_rate:.4f}` | `{after_row.pack_monotonicity_rate:.4f}` | `{_pp(after_row.pack_monotonicity_rate, before_row.pack_monotonicity_rate)}` |",
        f"| **Hold Violations** | `{before_row.n_violations}` | `{after_row.n_violations}` | `{after_row.n_violations - before_row.n_violations:+d}` |",
        f"| **`.sm` Tick Collisions** | `{before_row.sm_tick_collisions}` | `{after_row.sm_tick_collisions}` | `{after_row.sm_tick_collisions - before_row.sm_tick_collisions:+d}` |",
        f"| **Doublestep Rate** | `{before_row.doublestep_rate:.5f}` | `{after_row.doublestep_rate:.5f}` | `{after_row.doublestep_rate - before_row.doublestep_rate:+.5f}` |",
        f"| **Fast-Jack Rate** | `{before_row.fast_jack_rate:.5f}` | `{after_row.fast_jack_rate:.5f}` | `{after_row.fast_jack_rate - before_row.fast_jack_rate:+.5f}` |",
        f"| **Crossover Rate (GT {after_row.gt_crossover_rate:.3f})** | `{before_row.crossover_rate:.4f}` | `{after_row.crossover_rate:.4f}` | `{after_row.crossover_rate - before_row.crossover_rate:+.4f}` |",
        f"| **Candle Rate (GT {after_row.gt_candle_rate:.4f})** | `{before_row.candle_rate:.5f}` | `{after_row.candle_rate:.5f}` | `{after_row.candle_rate - before_row.candle_rate:+.5f}` |",
        f"| **Latency (`s/song`)** | `{before_row.sec_per_song:.2f}s` | `{after_row.sec_per_song:.2f}s` | `{after_row.sec_per_song - before_row.sec_per_song:+.2f}s` |",
    ]
    if before_row.stage2_s is not None and after_row.stage2_s is not None:
        s2_diff = after_row.stage2_s - before_row.stage2_s
        if before_row.stage2_s > 0.0:
            s2_pct = (s2_diff / before_row.stage2_s) * 100.0
            s2_delta_str = f"`{s2_diff:+.2f}s ({s2_pct:+.1f}%)`"
        else:
            s2_delta_str = f"`{s2_diff:+.2f}s`"
        lines.append(
            f"| **Stage-2 Decode (`stage2_s`)** | `{before_row.stage2_s:.2f}s` | `{after_row.stage2_s:.2f}s` | {s2_delta_str} |"
        )
    if before_row.cache_hit_pct is not None and after_row.cache_hit_pct is not None:
        lines.append(
            f"| **Stage-1 Cache Hit** | `{before_row.cache_hit_pct:.1f}%` | `{after_row.cache_hit_pct:.1f}%` | `{after_row.cache_hit_pct - before_row.cache_hit_pct:+.1f} pp` |"
        )
    lines.extend(
        [
            f"| **Eval Perf Audit** | `{before_row.eval_perf_status}` | `{after_row.eval_perf_status}` | - |",
            f"| **Guardrails** | `{'PASS' if before_row.guardrails_pass else 'FAIL'}` | `{'PASS' if after_row.guardrails_pass else 'FAIL'}` | - |",
            f"| **Primary Bottleneck** | `{before_row.primary_bottleneck}` | `{after_row.primary_bottleneck}` | - |",
        ]
    )
    if (
        before_row.stage2_s is not None
        and after_row.stage2_s is not None
        and before_row.n_chart_decodes is not None
        and after_row.n_chart_decodes is not None
        and before_row.n_chart_decodes != after_row.n_chart_decodes
    ):
        lines.extend(
            [
                "",
                (
                    f"> **[DECODE-COUNT-MISMATCH]:** Stage-2 decode count differs "
                    f"(`{before_row.n_chart_decodes}` vs `{after_row.n_chart_decodes}` "
                    "chart decodes, e.g. single-mode vs multi-mode run); raw `stage2_s` "
                    "is confounded — compare per-chart decode time or re-run with "
                    "matched modes."
                ),
            ]
        )
    if (
        before_row.cache_hit_pct is not None
        and after_row.cache_hit_pct is not None
        and abs(after_row.cache_hit_pct - before_row.cache_hit_pct)
        >= CACHE_ASYMMETRY_THRESHOLD_PP
    ):
        lines.extend(
            [
                "",
                (
                    f"> **[CACHE-ASYMMETRY]:** Stage-1 cache hit rate differs "
                    f"(`{before_row.cache_hit_pct:.1f}%` vs `{after_row.cache_hit_pct:.1f}%`); "
                    "aggregate `s/song` is confounded — compare `stage2_s` or re-run with "
                    "matched caches before claiming a speedup."
                ),
            ]
        )
    if paired_stats and int(paired_stats.get("n_common_songs", 0)) > 0:
        worst = paired_stats.get("worst_regression") or {}
        best = paired_stats.get("best_improvement") or {}
        lines.extend(
            [
                "",
                "### Paired Per-Song Verification",
                "",
                f"- **Common songs (`evF1@20ms`):** `{paired_stats['ev_f1_wins']}` wins / "
                f"`{paired_stats['ev_f1_losses']}` losses / `{paired_stats['ev_f1_ties']}` ties "
                f"across `{paired_stats['n_common_songs']}` songs "
                f"(mean `Δ={float(paired_stats.get('mean_delta_ev_f1_20ms', 0.0)) * 100.0:+.2f} pp`)",
                f"- **Best improvement:** `{best.get('song_key', '-')}` (`{float(best.get('delta_ev_f1_20ms', 0.0)) * 100.0:+.2f} pp`)",
                f"- **Worst regression:** `{worst.get('song_key', '-')}` (`{float(worst.get('delta_ev_f1_20ms', 0.0)) * 100.0:+.2f} pp`)",
            ]
        )

    if swarm_telemetry:
        burn_before = swarm_telemetry.get("burn_before") or {}
        burn_after = swarm_telemetry.get("burn_after") or {}
        telemetry = swarm_telemetry.get("telemetry") or {}
        lines.extend(["", "## 2. Autoresearch & Swarm Behavior", ""])
        if burn_after:
            b_eq = burn_before.get("eq_per_hr")
            a_eq = burn_after.get("eq_per_hr")
            b_calls = burn_before.get("calls_per_hr")
            a_calls = burn_after.get("calls_per_hr")
            lines.extend(
                [
                    "| Swarm Behavior Metric | Before | After |",
                    "| --- | ---: | ---: |",
                    f"| **Weighted Token Burn (`eq/hr`)** | `{float(b_eq or 0.0) / 1e6:.2f}M/hr` | **`{float(a_eq or 0.0) / 1e6:.2f}M/hr`** |",
                    f"| **LLM Calls / Hour** | `{float(b_calls or 0.0):.1f}/hr` | **`{float(a_calls or 0.0):.1f}/hr`** |",
                    f"| **Clean Lane Median `avgCtx`** | `{float(burn_before.get('lane_avg_ctx_med') or 0.0) / 1e3:.1f}K` | **`{float(burn_after.get('lane_avg_ctx_med') or 0.0) / 1e3:.1f}K`** |",
                    f"| **Watcher Share (`monitor`+`perf-watch`)** | `{float(burn_before.get('watcher_share_pct') or 0.0):.1f}%` | **`{float(burn_after.get('watcher_share_pct') or 0.0):.1f}%`** |",
                    f"| **Lane Poll Calls** | `{burn_before.get('poll_calls', 0)}` | `{burn_after.get('poll_calls', 0)}` |",
                    f"| **`[BURN-WARN]` Flags** | `{burn_before.get('burn_warns', '-')}` | `{burn_after.get('burn_warns', '-')}` |",
                    "",
                ]
            )
        if telemetry:
            lines.extend(
                [
                    f"- **Logged Experiments (`EXP`):** `{telemetry.get('exp_count', 0)}` (latest: `{telemetry.get('latest_exp', '-')}`)",
                    f"- **Meta-Loop Synthesis Notes (`NOTE`):** `{telemetry.get('note_count', 0)}` (latest: `{telemetry.get('latest_note', '-')}`)",
                    f"- **Train Perf Audits (`steady>=1`):** `{telemetry.get('perf_audit_pass', 0)}/{telemetry.get('train_logs', 0)}` `PASS`",
                    f"- **Active Colab VM Lease Files:** `{telemetry.get('active_colab_vms', 0)}`",
                ]
            )
    return "\n".join(lines)


__all__ = [
    "DEFAULT_SEARCH_ROOTS",
    "E2eScoreboardRow",
    "PLATEAU_TOLERANCE",
    "PLATEAU_WINDOW",
    "VALID_SORT_KEYS",
    "compute_paired_song_comparison",
    "compute_pareto_frontier",
    "detect_e2e_plateau",
    "format_before_after_table",
    "format_markdown_table",
    "load_e2e_report_row",
    "rank_e2e_rows",
    "scan_e2e_runs",
]
