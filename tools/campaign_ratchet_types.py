"""Core dataclasses, constants, and timestamp/stage helpers for ``campaign_ratchet``."""

from __future__ import annotations

import dataclasses
import datetime
import pathlib
from typing import Any

E2E_DECODE_FLOOR_S = 0.5
DEFAULT_STALE_WINDOW = 2
DEFAULT_NOISE_TOL = 0.001
DEFAULT_E2E_ROOTS: tuple[str, ...] = ("experiments/e2e",)
DEFAULT_COLAB_ROOTS: tuple[str, ...] = (
    "experiments/colab",
    "models/onset",
    "models/selection",
    "models_wsl/ddc",
)
REPO = pathlib.Path(__file__).resolve().parents[1]
GENERIC_METRICS_SCHEMA = "rsi_metrics_v1"

__all__ = [
    "DEFAULT_COLAB_ROOTS",
    "DEFAULT_E2E_ROOTS",
    "DEFAULT_NOISE_TOL",
    "DEFAULT_STALE_WINDOW",
    "E2E_DECODE_FLOOR_S",
    "E2eRunRecord",
    "GENERIC_METRICS_SCHEMA",
    "REPO",
    "RatchetAxisSummary",
    "TrainPerfRecord",
    "infer_stage_bucket",
    "parse_iso_utc",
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
        extra_metrics: Additional numeric metrics extracted for domain specs.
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
    extra_metrics: dict[str, float] = dataclasses.field(default_factory=dict)

    def get_metric(self, name: str) -> float | None:
        """Return numeric metric value by ``name`` from core or extra fields."""
        if name in (
            "e2e_score",
            "ev_f1_20ms",
            "matched_note_kind_acc",
            "matched_k4_arrow_acc",
            "matched_hold_f1",
            "density_cal",
            "sec_per_chart_decode",
        ):
            val = getattr(self, name)
            return float(val) if val is not None else None
        extra = self.extra_metrics.get(name)
        return float(extra) if extra is not None else None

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
        stage_bucket: Normalized stage bucket (``"stage1"``, ``"stage2"``, or ``None``).
        mtime_ns: Log file modification timestamp in nanoseconds.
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
    stage_bucket: str | None = None
    mtime_ns: int = 0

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
        cohort: Metric group (``"allpad"``, ``"ood"``, ``"train_gpu_stage2"``, etc.).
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
    ceiling_info: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        """Serialize axis summary to a JSON-compatible dictionary."""
        return dataclasses.asdict(self)


def parse_iso_utc(raw: str | None) -> datetime.datetime | None:
    """Parse an ISO-8601 timestamp string into a UTC-aware datetime."""
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        dt = datetime.datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=datetime.UTC)
    return dt.astimezone(datetime.UTC)


def infer_stage_bucket(stage: str | None, run_name: str) -> str | None:
    """Classify training run into ``"stage1"``, ``"stage2"``, or ``None``.

    Args:
        stage: Raw ``stage`` field from ``[perf-meta]``, if any.
        run_name: Run directory name.

    Returns:
        ``"stage1"``, ``"stage2"``, or ``None`` when stage cannot be inferred.
    """
    low_stage = str(stage or "").strip().lower()
    if low_stage.startswith(("s1", "stage1", "itgpt", "onset", "placement")) or (
        low_stage.startswith(("ddcl", "ddc"))
        and ("placement" in low_stage or "onset" in low_stage)
    ):
        return "stage1"
    if low_stage.startswith(("s2", "stage2", "sel")):
        return "stage2"
    low_name = run_name.strip().lower()
    if low_name.startswith(("s1_", "stage1_", "itgpt_", "onset_", "placement_")) or (
        low_name.startswith(("ddcl_", "ddc_"))
        and ("placement" in low_name or "onset" in low_name)
    ):
        return "stage1"
    if low_name.startswith(("s2_", "stage2_", "k4_", "ddcl_", "ddc_", "sel_", "gla_")):
        return "stage2"
    return None
