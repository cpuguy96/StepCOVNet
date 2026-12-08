"""Disk-truth scanners and dataclasses for :mod:`tools.campaign_ratchet`."""

from __future__ import annotations

import collections.abc
import dataclasses
import datetime
import pathlib
from typing import Any

from stepcovnet import e2e_eval, e2e_scoreboard
from tools import audit_train_log_perf, common

E2E_DECODE_FLOOR_S = 0.5
DEFAULT_STALE_WINDOW = 2
DEFAULT_NOISE_TOL = 0.001
DEFAULT_E2E_ROOTS: tuple[str, ...] = ("experiments/e2e",)
DEFAULT_COLAB_ROOTS: tuple[str, ...] = ("experiments/colab",)
REPO = pathlib.Path(__file__).resolve().parents[1]

__all__ = [
    "DEFAULT_COLAB_ROOTS",
    "DEFAULT_E2E_ROOTS",
    "DEFAULT_NOISE_TOL",
    "DEFAULT_STALE_WINDOW",
    "E2E_DECODE_FLOOR_S",
    "E2eRunRecord",
    "REPO",
    "RatchetAxisSummary",
    "TrainPerfRecord",
    "extract_burn_summary",
    "load_ceilings_registry",
    "load_e2e_run_record",
    "scan_e2e_runs",
    "scan_train_logs",
]


@dataclasses.dataclass(frozen=True)
class E2eRunRecord:
    """Normalized E2E evaluation record for ratchet and Pareto tracking.

    Attributes:
        run_name: Run identifier from the JSON report or parent directory.
        cohort: Corpus cohort (``"allpad"`` or ``"ood"``).
        started_utc: ISO-8601 timestamp string (or mtime fallback).
        sort_key: Deterministic chronological sort tuple.
        report_path: Source ``eval_e2e.json`` file path.
        e2e_score: Composite E2E score in ``[0, 1]``.
        ev_f1_20ms: Pooled +-20 ms event F1.
        matched_note_kind_acc: Matched note-kind accuracy.
        matched_k4_arrow_acc: Matched Klein-4 invariant arrow accuracy.
        matched_hold_f1: Matched hold F1 if recorded, else ``None``.
        density_cal: Density calibration score ``1 - |density_ratio - 1|``.
        sec_per_chart_decode: Decode latency in seconds per chart if known.
        guardrails_pass: True when all mandatory E2E guardrails passed.
        eval_perf_status: Eval profiler status (``"PASS"`` or ``"WARN"``).
    """

    run_name: str
    cohort: str
    started_utc: str
    sort_key: tuple[str, float, str]
    report_path: str
    e2e_score: float
    ev_f1_20ms: float
    matched_note_kind_acc: float
    matched_k4_arrow_acc: float
    matched_hold_f1: float | None
    density_cal: float
    sec_per_chart_decode: float | None
    guardrails_pass: bool
    eval_perf_status: str

    def as_dict(self) -> dict[str, Any]:
        """Serialize E2E run record to a JSON-compatible dictionary."""
        data = dataclasses.asdict(self)
        data.pop("sort_key", None)
        return data


@dataclasses.dataclass(frozen=True)
class TrainPerfRecord:
    """Normalized training log performance record parsed via ``audit_train_log_perf``.

    Attributes:
        run_name: Run directory name.
        log_path: Source ``train.log`` file path.
        accelerator: Accelerator class (``"gpu"`` or ``"tpu"``).
        stage: Training stage tag from ``[perf-meta]``, if present.
        gpu_name: Accelerator model name from ``[perf-meta]``, if present.
        steady_s_ep: Median steady-state step/epoch accelerator seconds.
        gpu_util_pct: Reported CUDA compute utilization percentage, if present.
        status: Perf audit status (``"PASS"`` or ``"WARN"``).
        clean_compile: True when both recompile hits and eager fallbacks are zero.
        sort_key: Deterministic chronological sort tuple.
    """

    run_name: str
    log_path: str
    accelerator: str
    stage: str | None
    gpu_name: str | None
    steady_s_ep: float
    gpu_util_pct: float | None
    status: str
    clean_compile: bool
    sort_key: tuple[int, str]

    def as_dict(self) -> dict[str, Any]:
        """Serialize training perf record to a JSON-compatible dictionary."""
        data = dataclasses.asdict(self)
        data.pop("sort_key", None)
        return data


@dataclasses.dataclass(frozen=True)
class RatchetAxisSummary:
    """Progression, ratchet target, and staleness summary for one tracked axis.

    Attributes:
        axis: Machine-readable metric identifier.
        cohort: Metric group (``"allpad"``, ``"ood"``, ``"train_gpu"``, etc.).
        label: Human-readable metric label.
        direction: Optimization direction (``"max"`` or ``"min"``).
        unit: Display unit suffix (e.g. ``"s"``, ``"s/ch"``, ``"%"``).
        n_runs: Number of runs contributing to this axis.
        baseline: First chronological value.
        best_ever: High-water mark across all runs.
        best_run: Run name achieving ``best_ever``.
        latest: Most recent chronological value.
        latest_run: Most recent run name.
        ratchet_target: Auto-ratchet target toward roofline ceiling, if defined.
        roofline_floor: Hard physical/roofline floor or ceiling for this axis.
        at_target: True when ``latest`` satisfies ``ratchet_target``.
        runs_since_improvement: Runs elapsed since last significant improvement.
        stale_alarm: True when below target with ``runs_since_improvement >= window``.
        escalation_tag: Tier-escalation tag on stale axes, if applicable.
        ceiling_info: Logged physical wall and break lever when registered.
    """

    axis: str
    cohort: str
    label: str
    direction: str
    unit: str
    n_runs: int
    baseline: float
    best_ever: float
    best_run: str
    latest: float
    latest_run: str
    ratchet_target: float | None
    roofline_floor: float | None
    at_target: bool
    runs_since_improvement: int
    stale_alarm: bool
    escalation_tag: str | None = None
    ceiling_info: dict[str, str] | None = None

    def as_dict(self) -> dict[str, Any]:
        """Serialize axis summary to a JSON-compatible dictionary."""
        return dataclasses.asdict(self)


def _classify_e2e_cohort(run_name: str, report_path: pathlib.Path) -> str:
    """Separate Blind OOD ``ood_*`` runs from AllPAD E2E runs."""
    low_run = run_name.strip().lower()
    low_dir = report_path.parent.name.strip().lower()
    if low_run.startswith("ood_") or low_dir.startswith("ood_") or "_ood_" in low_run:
        return "ood"
    return "allpad"


def _extract_decode_s_per_chart(
    row: e2e_scoreboard.E2eScoreboardRow,
    mode_payload: dict[str, Any],
    perf_profile: dict[str, Any] | None,
) -> float | None:
    """Extract chart decode latency in seconds/chart with legacy fallbacks."""
    if isinstance(perf_profile, dict):
        raw = perf_profile.get("sec_per_chart_decode")
        if isinstance(raw, (int, float)) and float(raw) > 0.0:
            return float(raw)
    for key in ("sec_per_chart_decode", "sec_per_chart"):
        raw = mode_payload.get(key)
        if isinstance(raw, (int, float)) and float(raw) > 0.0:
            return float(raw)
    if row.n_charts > 0 and row.n_songs > 0 and row.sec_per_song > 0.0:
        return float(row.sec_per_song) * float(row.n_songs) / float(row.n_charts)
    return None


def load_e2e_run_record(
    report_path: str | pathlib.Path,
    *,
    mode: str = "e2e",
) -> E2eRunRecord | None:
    """Load one ``e2e_eval_v1`` JSON file into an :class:`E2eRunRecord`.

    Args:
        report_path: Path to an ``eval_e2e.json`` report file.
        mode: Evaluation mode section to extract (default ``"e2e"``).

    Returns:
        Parsed :class:`E2eRunRecord`, or ``None`` if invalid or missing ``mode``.
    """
    path = pathlib.Path(report_path)
    row = e2e_scoreboard.load_e2e_report_row(path, source="e2e", mode=mode)
    if row is None:
        return None
    raw = common.read_json_dict(path)
    if raw is None or raw.get("schema_version") != e2e_eval.SCHEMA_VERSION:
        return None
    modes = raw.get("modes")
    mode_payload = modes.get(mode) if isinstance(modes, dict) else None
    if not isinstance(mode_payload, dict):
        return None
    perf_profile = raw.get("perf_profile")
    perf_dict = perf_profile if isinstance(perf_profile, dict) else None

    raw_hold = mode_payload.get("matched_hold_f1")
    matched_hold_f1 = float(raw_hold) if isinstance(raw_hold, (int, float)) else None
    raw_dcal = mode_payload.get("density_cal")
    density_cal = (
        float(raw_dcal)
        if isinstance(raw_dcal, (int, float))
        else max(0.0, 1.0 - abs(float(row.density_ratio) - 1.0))
    )
    mtime = path.stat().st_mtime
    started_utc = row.started_utc.strip()
    if not started_utc:
        started_utc = datetime.datetime.fromtimestamp(mtime, tz=datetime.UTC).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
    return E2eRunRecord(
        run_name=row.run_name,
        cohort=_classify_e2e_cohort(row.run_name, path),
        started_utc=started_utc,
        sort_key=(started_utc, mtime, row.run_name),
        report_path=str(path),
        e2e_score=float(row.e2e_score),
        ev_f1_20ms=float(row.ev_f1_20ms),
        matched_note_kind_acc=float(row.matched_note_kind_acc),
        matched_k4_arrow_acc=float(row.matched_k4_arrow_acc),
        matched_hold_f1=matched_hold_f1,
        density_cal=density_cal,
        sec_per_chart_decode=_extract_decode_s_per_chart(row, mode_payload, perf_dict),
        guardrails_pass=bool(row.guardrails_pass),
        eval_perf_status=row.eval_perf_status,
    )


def scan_e2e_runs(
    roots: collections.abc.Sequence[str | pathlib.Path],
    *,
    mode: str = "e2e",
) -> dict[str, list[E2eRunRecord]]:
    """Scan ``roots`` for ``eval_e2e.json`` reports split into AllPAD and Blind OOD.

    Args:
        roots: Directories (searched for ``eval_e2e.json``) or direct file paths.
        mode: Evaluation mode to extract (default ``"e2e"``).

    Returns:
        Dictionary ``{"allpad": [...], "ood": [...]}`` sorted chronologically.
    """
    grouped: dict[str, list[E2eRunRecord]] = {"allpad": [], "ood": []}
    seen: set[pathlib.Path] = set()
    for raw_root in roots:
        root = pathlib.Path(raw_root)
        if root.is_file():
            candidates = [root]
        elif root.is_dir():
            candidates = sorted(root.rglob("eval_e2e.json"))
        else:
            continue
        for cand in candidates:
            resolved = cand.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            rec = load_e2e_run_record(cand, mode=mode)
            if rec is not None:
                grouped[rec.cohort].append(rec)
    for cohort_runs in grouped.values():
        cohort_runs.sort(key=lambda r: r.sort_key)
    return grouped


def scan_train_logs(
    roots: collections.abc.Sequence[str | pathlib.Path],
) -> list[TrainPerfRecord]:
    """Scan ``roots`` for ``train.log`` runs using :mod:`tools.audit_train_log_perf`.

    Args:
        roots: Directories (searched for ``train.log``) or direct file paths.

    Returns:
        Chronologically sorted list of :class:`TrainPerfRecord` items with at
        least one steady-state epoch.
    """
    records: list[TrainPerfRecord] = []
    seen: set[pathlib.Path] = set()
    for raw_root in roots:
        root = pathlib.Path(raw_root)
        if root.is_file():
            candidates = [root]
        elif root.is_dir():
            candidates = sorted(root.rglob("train.log"))
        else:
            continue
        for cand in candidates:
            resolved = cand.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            try:
                rep = audit_train_log_perf.audit_train_log_perf(
                    cand, auto_ratchet=False
                )
            except OSError:
                continue
            med_gpu_s = float(rep.get("median_steady_gpu_s") or 0.0)
            if int(rep.get("steady_epochs") or 0) < 1 or med_gpu_s <= 0.0:
                continue
            is_tpu = (
                rep.get("device") in ("tpu", "xla")
                or rep.get("gpu_name") == "tpu"
                or float(rep.get("roofline_floor_s") or 0.0)
                == audit_train_log_perf.TPU_ROOFLINE_FLOOR_S
            )
            raw_util = rep.get("gpu_util_pct")
            util_pct = float(raw_util) if isinstance(raw_util, (int, float)) else None
            clean_compile = (
                int(rep.get("recompile_limit_count") or 0) == 0
                and int(rep.get("eager_fallback_count") or 0) == 0
            )
            run_name = cand.parent.name or cand.name
            records.append(
                TrainPerfRecord(
                    run_name=run_name,
                    log_path=str(cand),
                    accelerator="tpu" if is_tpu else "gpu",
                    stage=rep.get("stage"),
                    gpu_name=rep.get("gpu_name"),
                    steady_s_ep=med_gpu_s,
                    gpu_util_pct=util_pct,
                    status=str(rep.get("status") or "PASS"),
                    clean_compile=clean_compile,
                    sort_key=(cand.stat().st_mtime_ns, run_name),
                )
            )
    records.sort(key=lambda r: r.sort_key)
    return records


def extract_burn_summary(burn_json_path: str | pathlib.Path) -> dict[str, Any] | None:
    """Load optional ``audit_swarm_burn`` JSON metrics without failing when absent.

    Args:
        burn_json_path: Path to a JSON file produced by ``audit_swarm_burn.py``.

    Returns:
        Normalized burn rate dictionary, or ``None`` if unavailable/invalid.
    """
    if not str(burn_json_path).strip():
        return None
    raw = common.read_json_dict(pathlib.Path(burn_json_path))
    if raw is None:
        return None
    totals = raw.get("totals")
    if not isinstance(totals, dict):
        return None
    eq_hr = common.resolve_burn_hourly_metric(totals, raw, "eq_per_hr", "eq_total")
    calls_hr = totals.get("calls_per_hr")
    cache_hit = totals.get("cache_hit_pct")
    warnings = raw.get("warnings")
    return {
        "eq_per_hr": float(eq_hr) if eq_hr is not None else None,
        "calls_per_hr": float(calls_hr) if calls_hr is not None else None,
        "cache_hit_pct": float(cache_hit) if cache_hit is not None else None,
        "burn_warns": len(warnings) if isinstance(warnings, list) else 0,
    }


def load_ceilings_registry(
    ceilings_json_path: str | pathlib.Path,
) -> dict[str, dict[str, str]]:
    """Load optional falsifiable ceiling registry mapping axis to wall/lever.

    Args:
        ceilings_json_path: Path to a JSON file mapping metric/axis names to
            ``{"wall": "...", "break_lever": "..."}`` objects.

    Returns:
        Normalized dictionary of ``axis -> {"wall": str, "break_lever": str}``.
    """
    if not str(ceilings_json_path).strip():
        return {}
    raw = common.read_json_dict(pathlib.Path(ceilings_json_path))
    if raw is None:
        return {}
    out: dict[str, dict[str, str]] = {}
    for key, val in raw.items():
        if not isinstance(val, dict):
            continue
        wall = str(val.get("wall") or "").strip()
        break_lever = str(val.get("break_lever") or "").strip()
        if wall or break_lever:
            out[str(key).strip()] = {"wall": wall, "break_lever": break_lever}
    return out
