"""Built-in fallback defaults for :mod:`tools.campaign.campaign_ratchet_spec`."""

from __future__ import annotations

import dataclasses

from tools.campaign import campaign_ratchet_io
from tools.ci import audit_train_log_perf

DEFAULT_SPEC_REL_PATH = "configs/rsi_harness.json"
SCHEMA_VERSION = "rsi_harness_v1"
DEFAULT_CAMPAIGN_WINDOW_HOURS = 0.0
DEFAULT_STALE_TIER_BC = campaign_ratchet_io.DEFAULT_STALE_WINDOW
DEFAULT_STALE_LIT_CEILING = 4
DEFAULT_PARETO_NOISE_TOL = campaign_ratchet_io.DEFAULT_NOISE_TOL
DEFAULT_RATCHET_FACTOR = audit_train_log_perf.RATCHET_SPEEDUP_FACTOR
DEFAULT_MAX_COMMITS_AHEAD = 10
DEFAULT_MAX_HOURS_SINCE_PUSH = 2.0
DEFAULT_MAX_OOD_AUDIT_AGE_HOURS = 4.0
DEFAULT_MAX_TRAIN_LOG_AGE_HOURS = 4.0
DEFAULT_MAX_WATCHER_BURN_SHARE_PCT = 3.5
DEFAULT_MIN_WATCHER_EQ_PER_HR = 500_000.0
DEFAULT_MAX_NEON_WORKER_BURN_SHARE_PCT = 35.0
DEFAULT_MIN_NEON_WORKER_EQ_PER_HR = 1_500_000.0
DEFAULT_MAX_NEON_WORKER_AVG_CTX = 150_000
DEFAULT_MAX_NEON_WORKER_COLD_MISS = 100_000
DEFAULT_PLATEAU_PIVOT_RUNS = 3

__all__ = [
    "DEFAULT_CAMPAIGN_WINDOW_HOURS",
    "DEFAULT_MAX_COMMITS_AHEAD",
    "DEFAULT_MAX_HOURS_SINCE_PUSH",
    "DEFAULT_MAX_NEON_WORKER_AVG_CTX",
    "DEFAULT_MAX_NEON_WORKER_BURN_SHARE_PCT",
    "DEFAULT_MAX_NEON_WORKER_COLD_MISS",
    "DEFAULT_MAX_OOD_AUDIT_AGE_HOURS",
    "DEFAULT_MAX_TRAIN_LOG_AGE_HOURS",
    "DEFAULT_MAX_WATCHER_BURN_SHARE_PCT",
    "DEFAULT_MIN_NEON_WORKER_EQ_PER_HR",
    "DEFAULT_MIN_WATCHER_EQ_PER_HR",
    "DEFAULT_PARETO_NOISE_TOL",
    "DEFAULT_PLATEAU_PIVOT_RUNS",
    "DEFAULT_RATCHET_FACTOR",
    "DEFAULT_SPEC_REL_PATH",
    "DEFAULT_STALE_LIT_CEILING",
    "DEFAULT_STALE_TIER_BC",
    "HarnessSpec",
    "ImmutableAnchorsSpec",
    "MetaInvariantsSpec",
    "MetricSpec",
    "SCHEMA_VERSION",
    "default_harness_spec",
    "default_immutable_anchors",
]


@dataclasses.dataclass(frozen=True)
class MetricSpec:
    """Declarative specification for one tracked optimization metric.

    Attributes:
        id: Machine-readable metric identifier.
        label: Human-readable display label.
        cohorts: Tuple of cohorts where this metric applies.
        direction: Optimization direction (``"max"`` or ``"min"``).
        unit: Display unit suffix.
        roofline_floor: Physical floor/ceiling for target checks, if defined.
        ratchet_kind: ``"latency"``, ``"gpu_util"``, or ``None`` for direct floor.
        ratchet_factor: Multiplicative ratchet factor for latency axes.
        priority_weight: Base ROI dispatch weight for this metric.
        cohort_weights: Optional per-cohort ROI priority weight overrides.
        recommended_lever: Actionable lever hint emitted in ROI dispatch.
        noise_tol: Optional metric-specific noise tolerance override.
        pareto: Whether this metric participates in Pareto non-regression diffs.
        source_field: Source attribute/key name when different from ``id``.
    """

    id: str
    label: str
    cohorts: tuple[str, ...] = ("allpad", "ood")
    direction: str = "max"
    unit: str = ""
    roofline_floor: float | None = 1.0
    ratchet_kind: str | None = None
    ratchet_factor: float | None = None
    priority_weight: float = 1.0
    cohort_weights: tuple[tuple[str, float], ...] = ()
    recommended_lever: str = ""
    noise_tol: float | None = None
    pareto: bool = True
    source_field: str | None = None

    @property
    def field_name(self) -> str:
        """Return the attribute/key name read from source records."""
        return self.source_field or self.id

    def weight_for_cohort(self, cohort: str) -> float:
        """Return ROI priority weight for ``cohort``."""
        for key, weight in self.cohort_weights:
            if key == cohort:
                return float(weight)
        return float(self.priority_weight)


@dataclasses.dataclass(frozen=True)
class MetaInvariantsSpec:
    """Process-drift invariant thresholds for ``[META-WARN]`` self-audits.

    Attributes:
        max_commits_ahead: Maximum unpushed local commits before warning.
        max_hours_since_push: Maximum age (hours) of unpushed work when ahead > 0.
        max_ood_audit_age_hours: Maximum Blind OOD audit age while newer ID runs exist.
        max_train_log_age_hours: Maximum train.log lag behind newest E2E run (0 disables).
        max_watcher_burn_share_pct: Maximum active watcher token-burn percentage.
        min_watcher_eq_per_hr: Minimum absolute watcher burn (eq/hr) before share alarms.
        max_neon_worker_burn_share_pct: Maximum non-coordinator Neon worker burn percentage.
        min_neon_worker_eq_per_hr: Minimum Neon worker burn (eq/hr) before share alarms.
        max_neon_worker_avg_ctx: Maximum average context size for active Neon workers.
        max_neon_worker_cold_miss: Maximum single cold-miss fresh input for active Neon workers.
        plateau_pivot_runs: Consecutive sub-noise runs on primary axes before auto-pivot alarm.
    """

    max_commits_ahead: int = DEFAULT_MAX_COMMITS_AHEAD
    max_hours_since_push: float = DEFAULT_MAX_HOURS_SINCE_PUSH
    max_ood_audit_age_hours: float = DEFAULT_MAX_OOD_AUDIT_AGE_HOURS
    max_watcher_burn_share_pct: float = DEFAULT_MAX_WATCHER_BURN_SHARE_PCT
    max_train_log_age_hours: float = DEFAULT_MAX_TRAIN_LOG_AGE_HOURS
    min_watcher_eq_per_hr: float = DEFAULT_MIN_WATCHER_EQ_PER_HR
    max_neon_worker_burn_share_pct: float = DEFAULT_MAX_NEON_WORKER_BURN_SHARE_PCT
    min_neon_worker_eq_per_hr: float = DEFAULT_MIN_NEON_WORKER_EQ_PER_HR
    max_neon_worker_avg_ctx: int = DEFAULT_MAX_NEON_WORKER_AVG_CTX
    max_neon_worker_cold_miss: int = DEFAULT_MAX_NEON_WORKER_COLD_MISS
    plateau_pivot_runs: int = DEFAULT_PLATEAU_PIVOT_RUNS


@dataclasses.dataclass(frozen=True)
class ImmutableAnchorsSpec:
    """Goedel-safe immutable kernel protecting core axes and invariants.

    Attributes:
        required_axes: Axis names that must remain active in the harness.
        required_meta_invariants: Process-drift invariant codes that cannot be disabled.
        min_roofline_floors: Lower bound on ``roofline_floor`` for protected ``max`` axes.
        max_invariants: Upper bounds preventing weakening of ``meta_invariants``.
    """

    required_axes: tuple[str, ...] = ()
    required_meta_invariants: tuple[str, ...] = ()
    min_roofline_floors: tuple[tuple[str, float], ...] = ()
    max_invariants: tuple[tuple[str, float], ...] = ()


@dataclasses.dataclass(frozen=True)
class HarnessSpec:
    """Complete declarative RSI Meta-Harness specification.

    Attributes:
        schema_version: Spec schema identifier.
        domain: Target domain tag (e.g. ``"stepcovnet"`` or custom).
        campaign_window_hours: Default campaign window in hours (0 = all history).
        pareto_noise_tol: Default absolute tie/noise tolerance for Pareto & E2E.
        stale_tier_bc: Non-improving run threshold for ``[ESCALATE: TIER-B/C]``.
        stale_lit_ceiling: Non-improving run threshold for literature/ceiling escalation.
        ratchet_speedup_factor: Default multiplicative ratchet factor for latency axes.
        gpu_util_floor_pct: Minimum target floor for GPU utilization ratchet.
        gpu_util_ceiling_pct: Hardware ceiling for GPU utilization ratchet.
        gpu_util_step_pct: Per-iteration additive step for GPU utilization ratchet.
        meta_invariants: Process-drift invariant thresholds.
        immutable_anchors: Protected anchors enforced against self-weakening.
        metrics: Tuple of declared :class:`MetricSpec` entries.
        spec_source: File path loaded, or ``"built-in"`` when using defaults.
    """

    schema_version: str = SCHEMA_VERSION
    domain: str = "stepcovnet"
    campaign_window_hours: float = DEFAULT_CAMPAIGN_WINDOW_HOURS
    pareto_noise_tol: float = DEFAULT_PARETO_NOISE_TOL
    stale_tier_bc: int = DEFAULT_STALE_TIER_BC
    stale_lit_ceiling: int = DEFAULT_STALE_LIT_CEILING
    ratchet_speedup_factor: float = DEFAULT_RATCHET_FACTOR
    gpu_util_floor_pct: float = audit_train_log_perf.GPU_UTIL_FLOOR_PCT
    gpu_util_ceiling_pct: float = audit_train_log_perf.GPU_UTIL_CEILING_PCT
    gpu_util_step_pct: float = audit_train_log_perf.GPU_UTIL_STEP_PCT
    meta_invariants: MetaInvariantsSpec = dataclasses.field(
        default_factory=MetaInvariantsSpec
    )
    immutable_anchors: ImmutableAnchorsSpec | None = None
    metrics: tuple[MetricSpec, ...] = ()
    spec_source: str = "built-in"

    def metrics_for_cohort(self, cohort: str) -> tuple[MetricSpec, ...]:
        """Return metrics declared for ``cohort`` in declaration order."""
        return tuple(m for m in self.metrics if cohort in m.cohorts)

    def pareto_metrics(self) -> tuple[MetricSpec, ...]:
        """Return E2E metrics enabled for Pareto non-regression comparison."""
        return tuple(
            m
            for m in self.metrics
            if m.pareto and ("allpad" in m.cohorts or "ood" in m.cohorts)
        )

    def find_metric(self, axis_name: str) -> tuple[MetricSpec | None, str]:
        """Find matching :class:`MetricSpec` and cohort for ``axis_name``."""
        for m in self.metrics:
            if m.id == axis_name:
                return m, (m.cohorts[0] if m.cohorts else "allpad")
            if axis_name.startswith("ood_") and m.id == axis_name[4:]:
                return m, "ood"
        return None, ""


def default_immutable_anchors() -> ImmutableAnchorsSpec:
    """Return built-in Goedel-safe immutable anchors for StepCOVNet."""
    return ImmutableAnchorsSpec(
        required_axes=("ood_e2e_score", "e2e_score"),
        required_meta_invariants=(
            "git_push_overdue",
            "ood_audit_stale",
            "pareto_regression",
            "unowned_stale_axis",
            "plateau_auto_pivot",
        ),
        min_roofline_floors=(("ood_e2e_score", 0.99), ("e2e_score", 0.99)),
        max_invariants=(
            ("max_commits_ahead", 15.0),
            ("max_hours_since_push", 4.0),
            ("max_ood_audit_age_hours", 8.0),
            ("max_watcher_burn_share_pct", 5.0),
            ("min_watcher_eq_per_hr", 1_000_000.0),
            ("max_neon_worker_burn_share_pct", 60.0),
            ("min_neon_worker_eq_per_hr", 5_000_000.0),
            ("max_neon_worker_avg_ctx", 250_000.0),
            ("max_neon_worker_cold_miss", 180_000.0),
            ("plateau_pivot_runs", 6.0),
        ),
    )


def _default_metrics() -> tuple[MetricSpec, ...]:
    tol = DEFAULT_PARETO_NOISE_TOL
    gpu_f = audit_train_log_perf.GPU_ROOFLINE_FLOOR_S
    tpu_f = audit_train_log_perf.TPU_ROOFLINE_FLOOR_S
    util_c = audit_train_log_perf.GPU_UTIL_CEILING_PCT
    dec_f = campaign_ratchet_io.E2E_DECODE_FLOOR_S
    rf = DEFAULT_RATCHET_FACTOR
    return (
        MetricSpec(
            "e2e_score",
            "E2E Score",
            priority_weight=1.8,
            cohort_weights=(("allpad", 1.8), ("ood", 2.5)),
            recommended_lever="Stage-1/2 ensemble calibration",
            noise_tol=tol,
        ),
        MetricSpec(
            "ev_f1_20ms",
            "Event F1@20ms",
            priority_weight=1.4,
            cohort_weights=(("allpad", 1.4), ("ood", 1.8)),
            recommended_lever="Stage-1 onset ensemble & grounding",
            noise_tol=tol,
        ),
        MetricSpec(
            "matched_note_kind_acc",
            "Note Kind Acc",
            priority_weight=1.2,
            cohort_weights=(("allpad", 1.2), ("ood", 1.5)),
            recommended_lever="Stage-2 note-kind / hold-end loss",
            noise_tol=tol,
        ),
        MetricSpec(
            "matched_k4_arrow_acc",
            "K4 Arrow Acc",
            priority_weight=1.5,
            cohort_weights=(("allpad", 1.5), ("ood", 2.0)),
            recommended_lever="Dual-SSL Stage-2 arrow model & soup",
            noise_tol=tol,
        ),
        MetricSpec(
            "matched_hold_f1",
            "Matched Hold F1",
            priority_weight=1.1,
            cohort_weights=(("allpad", 1.1), ("ood", 1.3)),
            recommended_lever="Active-hold he_prob ensemble",
            noise_tol=tol,
        ),
        MetricSpec(
            "density_cal",
            "Density Cal",
            priority_weight=1.0,
            cohort_weights=(("allpad", 1.0), ("ood", 1.3)),
            recommended_lever="Peak-picking threshold calibration",
            noise_tol=tol,
        ),
        MetricSpec(
            "sec_per_chart_decode",
            "Decode s/chart",
            direction="min",
            unit="s/ch",
            roofline_floor=dec_f,
            ratchet_kind="latency",
            ratchet_factor=rf,
            priority_weight=1.0,
            cohort_weights=(("allpad", 1.0), ("ood", 1.1)),
            recommended_lever="Batched Viterbi / cached decode",
            noise_tol=tol,
        ),
        MetricSpec(
            "train_gpu_stage1_steady_s_ep",
            "Train GPU S1 s/ep",
            cohorts=("train_gpu_stage1",),
            direction="min",
            unit="s",
            roofline_floor=gpu_f,
            ratchet_kind="latency",
            ratchet_factor=rf,
            priority_weight=0.9,
            recommended_lever="Compiled Stage-1 prefix cache",
            noise_tol=0.1,
            pareto=False,
            source_field="steady_s_ep",
        ),
        MetricSpec(
            "train_gpu_stage2_steady_s_ep",
            "Train GPU S2 s/ep",
            cohorts=("train_gpu_stage2",),
            direction="min",
            unit="s",
            roofline_floor=gpu_f,
            ratchet_kind="latency",
            ratchet_factor=rf,
            priority_weight=0.9,
            recommended_lever="Aux disk cache / fused batch",
            noise_tol=0.1,
            pareto=False,
            source_field="steady_s_ep",
        ),
        MetricSpec(
            "train_gpu_steady_s_ep",
            "Train GPU s/ep",
            cohorts=("train_gpu_unknown",),
            direction="min",
            unit="s",
            roofline_floor=gpu_f,
            ratchet_kind="latency",
            ratchet_factor=rf,
            priority_weight=0.8,
            recommended_lever="torch.compile / dataloader prefetch",
            noise_tol=0.1,
            pareto=False,
            source_field="steady_s_ep",
        ),
        MetricSpec(
            "train_tpu_stage1_steady_s_ep",
            "Train TPU S1 s/ep",
            cohorts=("train_tpu_stage1",),
            direction="min",
            unit="s",
            roofline_floor=tpu_f,
            ratchet_kind="latency",
            ratchet_factor=rf,
            priority_weight=0.8,
            recommended_lever="Static-shape XLA compile",
            noise_tol=0.1,
            pareto=False,
            source_field="steady_s_ep",
        ),
        MetricSpec(
            "train_tpu_stage2_steady_s_ep",
            "Train TPU S2 s/ep",
            cohorts=("train_tpu_stage2",),
            direction="min",
            unit="s",
            roofline_floor=tpu_f,
            ratchet_kind="latency",
            ratchet_factor=rf,
            priority_weight=0.9,
            recommended_lever="TPU v5e-1 static dense-matmul batch",
            noise_tol=0.1,
            pareto=False,
            source_field="steady_s_ep",
        ),
        MetricSpec(
            "train_tpu_steady_s_ep",
            "Train TPU s/ep",
            cohorts=("train_tpu_unknown",),
            direction="min",
            unit="s",
            roofline_floor=tpu_f,
            ratchet_kind="latency",
            ratchet_factor=rf,
            priority_weight=0.8,
            recommended_lever="Static-shape XLA graph",
            noise_tol=0.1,
            pareto=False,
            source_field="steady_s_ep",
        ),
        MetricSpec(
            "gpu_util_pct",
            "GPU Util",
            cohorts=("train_gpu",),
            direction="max",
            unit="%",
            roofline_floor=util_c,
            ratchet_kind="gpu_util",
            priority_weight=0.7,
            recommended_lever="Eliminate val/dataloader stalls",
            noise_tol=0.5,
            pareto=False,
            source_field="gpu_util_pct",
        ),
        MetricSpec(
            "burn_eq_per_hr",
            "Swarm eq/hr",
            cohorts=("burn",),
            direction="min",
            unit="tok/h",
            roofline_floor=0.0,
            priority_weight=0.4,
            recommended_lever="Rotate bloated workers & mentions_only",
            noise_tol=1e-6,
            pareto=False,
            source_field="eq_per_hr",
        ),
        MetricSpec(
            "burn_calls_per_hr",
            "Swarm calls/hr",
            cohorts=("burn",),
            direction="min",
            unit="/h",
            roofline_floor=0.0,
            priority_weight=0.4,
            recommended_lever="Coalesce handoffs & eliminate polling",
            noise_tol=1e-6,
            pareto=False,
            source_field="calls_per_hr",
        ),
        MetricSpec(
            "burn_cache_hit_pct",
            "Swarm Cache Hit",
            cohorts=("burn",),
            direction="max",
            unit="%",
            roofline_floor=100.0,
            priority_weight=0.4,
            recommended_lever="Keep prefixes warm",
            noise_tol=1e-6,
            pareto=False,
            source_field="cache_hit_pct",
        ),
    )


def default_harness_spec() -> HarnessSpec:
    """Return built-in fallback :class:`HarnessSpec` matching StepCOVNet defaults."""
    return HarnessSpec(
        immutable_anchors=default_immutable_anchors(),
        metrics=_default_metrics(),
        spec_source="built-in",
    )
