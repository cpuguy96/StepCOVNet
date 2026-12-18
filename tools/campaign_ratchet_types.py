"""Core dataclasses, constants, and timestamp/stage helpers for ``campaign_ratchet``."""

from __future__ import annotations

import collections.abc
import dataclasses
import datetime
import math
import pathlib
import re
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
ARCHIVE_SCHEMA_VERSION = 1
DEFAULT_ARCHIVE_PATH = "_tmp/campaign_archive.json"
VALID_ARCHIVE_STATUSES: tuple[str, ...] = (
    "kept",
    "stepping_stone",
    "falsified",
    "promoted",
)
INNER_METRIC_KEYS: tuple[str, ...] = (
    "id_allpad",
    "id_mg134",
    "hold_f1",
    "jump_f1",
    "sec_per_chart_decode",
    "adv_stability",
)
BLIND_OOD_METRIC_TOKENS: tuple[str, ...] = (
    "cute",
    "sweet_arrows",
    "sweet3",
    "mg_ood",
    "ood",
)
_BLIND_OOD_RE = re.compile(
    r"(?:^|[^a-z])("
    r"eval_e2e_multigenre|ood_multigenre|"
    r"sweet_?arrows?|sweet_?3|"
    r"mg_?ood|mg_?198|"
    r"blind_?(?:mg|suite|ood)|"
    r"cute|ood"
    r")(?:$|[^a-z])"
)
_OOD_PROSE_RE = re.compile(
    r"\b(?:cute|sweet_?3|sweet_?arrows?|mg[\s_]*ood|mg[\s_]*198|blind[\s_]*(?:mg|ood|suite)|eval_e2e_multigenre|ood_multigenre|ood)\b",
    re.IGNORECASE,
)
_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")
ARCHIVE_CELL_SPECS: tuple[tuple[str, str, float], ...] = (
    ("id_allpad", "allpad", 0.002),
    ("id_mg134", "mg134", 0.002),
    ("hold_f1", "hold", 0.02),
    ("jump_f1", "jump", 0.02),
)
ARCHIVE_COMPOSITE_WEIGHTS: dict[str, float] = {
    "id_allpad": 0.30,
    "id_mg134": 0.25,
    "hold_f1": 0.15,
    "jump_f1": 0.15,
    "adv_stability": 0.05,
    "sec_per_chart_decode": 0.10,
}
ARCHIVE_STATUS_RANK: dict[str, int] = {
    "promoted": 3,
    "kept": 2,
    "stepping_stone": 1,
}

__all__ = [
    "ARCHIVE_CELL_SPECS",
    "ARCHIVE_COMPOSITE_WEIGHTS",
    "ARCHIVE_SCHEMA_VERSION",
    "ARCHIVE_STATUS_RANK",
    "ArchiveNode",
    "BLIND_OOD_METRIC_TOKENS",
    "DEFAULT_ARCHIVE_PATH",
    "DEFAULT_COLAB_ROOTS",
    "DEFAULT_E2E_ROOTS",
    "DEFAULT_NOISE_TOL",
    "DEFAULT_STALE_WINDOW",
    "E2E_DECODE_FLOOR_S",
    "E2eRunRecord",
    "GENERIC_METRICS_SCHEMA",
    "INNER_METRIC_KEYS",
    "REPO",
    "RatchetAxisSummary",
    "TrainPerfRecord",
    "VALID_ARCHIVE_STATUSES",
    "cell_key_for_node",
    "coerce_finite_float",
    "compute_axis_bounds",
    "compute_map_elites",
    "format_archive_summary",
    "infer_stage_bucket",
    "is_blind_ood_metric",
    "latency_bucket",
    "metric_utility",
    "node_composite_score",
    "parse_iso_utc",
    "redact_ood_clauses",
    "safe_inner_metrics",
    "summarize_sibling_failures",
    "sync_children_counts",
    "validate_inner_metrics",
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


@dataclasses.dataclass(frozen=True)
class ArchiveNode:
    """Immutable experiment lineage node stored in the BFTS/MAP-Elites archive.

    Attributes:
        run_id: Unique experiment or run identifier.
        parent_id: Parent ``run_id`` or ``None`` for root nodes.
        hypothesis: Concise testable hypothesis statement.
        axis_family: Orthogonal research axis family (e.g. ``"tri_ssl"``).
        phase: Stage/phase tag (e.g. ``"model + train + eval"``).
        status: One of ``"kept"``, ``"stepping_stone"``, ``"falsified"``, ``"promoted"``.
        metrics: Strictly inner-search numeric metrics (no Blind OOD keys).
        failure_reason: Concise reason for falsification or partial regression.
        children_count: Number of direct child experiments recorded in archive.
        commit_sha: Optional git commit hash associated with the run.
        timestamp_utc: ISO-8601 UTC timestamp string.
        outer_promotion_gate: True when node carries read-only Blind OOD gate data.
        outer_promotion_metrics: Read-only Blind OOD metrics excluded from selection.
    """

    run_id: str
    parent_id: str | None
    hypothesis: str
    axis_family: str
    phase: str
    status: str
    metrics: dict[str, float]
    failure_reason: str
    children_count: int
    commit_sha: str
    timestamp_utc: str
    outer_promotion_gate: bool = False
    outer_promotion_metrics: dict[str, float] = dataclasses.field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """Serialize lineage archive node to a JSON-compatible dictionary."""
        return dataclasses.asdict(self)


def is_blind_ood_metric(name: str) -> bool:
    """Return True if ``name`` references a protected Blind OOD suite or metric."""
    norm = _CAMEL_RE.sub(r"\1_\2", str(name or "").strip()).lower()
    return bool(norm and _BLIND_OOD_RE.search(norm))


def coerce_finite_float(key: str, value: Any) -> float:
    """Coerce ``value`` to a finite float, rejecting booleans and NaN/Inf."""
    if isinstance(value, bool):
        raise ValueError(f"Metric {key!r} must be numeric, got bool.")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Metric {key!r} must be numeric, got {value!r}.") from exc
    if not math.isfinite(num):
        raise ValueError(f"Metric {key!r} must be finite, got {value!r}.")
    return num


def validate_inner_metrics(
    metrics: collections.abc.Mapping[str, Any] | None,
    *,
    outer_promotion_gate: bool = False,
) -> tuple[dict[str, float], dict[str, float]]:
    """Validate metrics and segregate/block Blind OOD keys."""
    inner: dict[str, float] = {}
    outer: dict[str, float] = {}
    for raw_k, raw_v in (metrics or {}).items():
        key = str(raw_k).strip()
        if not key or raw_v is None:
            continue
        num = coerce_finite_float(key, raw_v)
        if is_blind_ood_metric(key):
            if not outer_promotion_gate:
                raise ValueError(
                    f"Blind OOD metric {key!r} forbidden in inner-search selection; "
                    "set outer_promotion_gate=True."
                )
            outer[key] = num
        else:
            inner[key] = num
    return inner, outer


def latency_bucket(sec_per_chart_decode: float | None) -> str:
    """Return discrete latency bucket label for ``sec_per_chart_decode``."""
    if sec_per_chart_decode is None:
        return "unknown"
    v = float(sec_per_chart_decode)
    return "fast" if v < 1.0 else ("med" if v < 2.5 else "slow")


def safe_inner_metrics(node: collections.abc.Mapping[str, Any]) -> dict[str, float]:
    """Extract only finite non-OOD numeric metrics from a raw archive node dict."""
    clean: dict[str, float] = {}
    for k, v in (node.get("metrics") or {}).items():
        key = str(k).strip()
        if not key or v is None or is_blind_ood_metric(key):
            continue
        try:
            num = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(num):
            clean[key] = num
    return clean


def cell_key_for_node(node: collections.abc.Mapping[str, Any]) -> str:
    """Return MAP-Elites cell key across ID, hold, jump, and latency buckets."""
    m = safe_inner_metrics(node)
    parts = [
        f"{lbl}=na"
        if k not in m
        else f"{lbl}={round(math.floor(m[k] / st + 1e-12) * st, 4):.4f}"
        for k, lbl, st in ARCHIVE_CELL_SPECS
    ]
    return "|".join([*parts, f"lat={latency_bucket(m.get('sec_per_chart_decode'))}"])


def metric_utility(key: str, val: float) -> float:
    """Return higher-is-better utility for an inner-search metric."""
    return 1.0 / (1.0 + max(0.0, val)) if key == "sec_per_chart_decode" else val


def compute_axis_bounds(
    nodes: collections.abc.Sequence[collections.abc.Mapping[str, Any]],
) -> dict[str, tuple[float, float]]:
    """Compute per-axis ``(min, max)`` utility bounds across non-falsified nodes."""
    bounds: dict[str, tuple[float, float]] = {}
    for key in ARCHIVE_COMPOSITE_WEIGHTS:
        vals = [
            metric_utility(key, m[key])
            for n in nodes
            if str(n.get("status", "")) != "falsified"
            and key in (m := safe_inner_metrics(n))
        ]
        if vals:
            bounds[key] = (min(vals), max(vals))
    return bounds


def node_composite_score(
    node: collections.abc.Mapping[str, Any],
    axis_bounds: collections.abc.Mapping[str, tuple[float, float]] | None = None,
) -> float:
    """Return fixed-weight normalized composite score (missing axes score 0)."""
    m = safe_inner_metrics(node)
    total = 0.0
    for key, weight in ARCHIVE_COMPOSITE_WEIGHTS.items():
        if key not in m:
            continue
        util = metric_utility(key, m[key])
        if axis_bounds and key in axis_bounds:
            lo, hi = axis_bounds[key]
            norm = 1.0 if hi - lo <= 1e-12 else (util - lo) / (hi - lo)
        else:
            norm = util
        total += weight * norm
    return total


def compute_map_elites(archive: collections.abc.Mapping[str, Any]) -> dict[str, str]:
    """Return sorted ``{cell_key: run_id}`` champions over non-falsified nodes."""
    nodes = archive.get("nodes", [])
    bounds = compute_axis_bounds(nodes)
    best: dict[str, tuple[tuple[float, int, str, str], str]] = {}
    for n in nodes:
        st = str(n.get("status", ""))
        if st == "falsified":
            continue
        cell = cell_key_for_node(n)
        rank = (
            node_composite_score(n, bounds),
            ARCHIVE_STATUS_RANK.get(st, 0),
            str(n.get("timestamp_utc", "")),
            str(n.get("run_id", "")),
        )
        if cell not in best or rank > best[cell][0]:
            best[cell] = (rank, str(n["run_id"]))
    return {k: best[k][1] for k in sorted(best)}


def summarize_sibling_failures(
    archive: collections.abc.Mapping[str, Any], parent_id: str | None
) -> dict[str, Any]:
    """Return structured summary of falsified children under ``parent_id``."""
    if not parent_id:
        return {
            "parent_id": None,
            "n_total_children": 0,
            "n_falsified": 0,
            "failures": [],
            "summary_text": "No parent specified.",
        }
    kids = [n for n in archive.get("nodes", []) if n.get("parent_id") == parent_id]
    fails = [
        {
            "run_id": str(c["run_id"]),
            "axis_family": str(c.get("axis_family", "general")),
            "phase": str(c.get("phase", "")),
            "hypothesis": str(c.get("hypothesis", "")),
            "failure_reason": str(c.get("failure_reason", "")),
        }
        for c in kids
        if str(c.get("status", "")) == "falsified"
    ]
    text = (
        "\n".join(
            f"- {f['run_id']} [{f['axis_family']}]: {f['failure_reason'] or f['hypothesis'] or 'falsified'}"
            for f in fails
        )
        if fails
        else f"No falsified children under {parent_id}."
    )
    return {
        "parent_id": parent_id,
        "n_total_children": len(kids),
        "n_falsified": len(fails),
        "failures": fails,
        "summary_text": text,
    }


def redact_ood_clauses(text: str) -> str:
    """Drop clauses mentioning Blind OOD suites/tokens so prose cannot leak scores."""
    kept = [
        c.strip()
        for c in re.split(r"[;&|]+", str(text or ""))
        if c.strip() and not _OOD_PROSE_RE.search(c)
    ]
    cleaned = "; ".join(kept)
    if _OOD_PROSE_RE.search(cleaned):
        return ""
    return re.sub(r"\s+", " ", cleaned).strip()[:240]


def sync_children_counts(archive: dict[str, Any]) -> dict[str, int]:
    """Recompute and write ``children_count`` for all nodes in ``archive``."""
    counts: dict[str, int] = {}
    for n in archive.get("nodes", []):
        if n.get("parent_id"):
            counts[str(n["parent_id"])] = counts.get(str(n["parent_id"]), 0) + 1
    for n in archive.get("nodes", []):
        n["children_count"] = counts.get(str(n["run_id"]), 0)
    return counts


def format_archive_summary(summary: collections.abc.Mapping[str, Any]) -> str:
    """Return concise Markdown representation of an archive summary dict."""
    lines = [
        f"## Campaign Lineage Archive (v{summary['schema_version']})",
        f"- **Nodes:** {summary['n_nodes']} | **MAP-Elites cells:** {summary['n_elite_cells']}",
        "- **Statuses:** "
        + ", ".join(f"{k}={v}" for k, v in summary["status_counts"].items()),
    ]
    if summary.get("axis_family_counts"):
        lines.append(
            "- **Axis families:** "
            + ", ".join(f"{k}={v}" for k, v in summary["axis_family_counts"].items())
        )
    if summary.get("axis_elites"):
        lines.extend(
            [
                "\n| Inner Axis | Best Node | Value | Status |",
                "| --- | --- | ---: | --- |",
            ]
        )
        lines.extend(
            f"| `{ax}` | `{it['run_id']}` | `{it['value']:.5f}` | `{it['status']}` |"
            for ax, it in summary["axis_elites"].items()
        )
    return "\n".join(lines)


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
