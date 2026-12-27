"""Generalization-first ID non-regression gate before read-only Blind OOD."""

from __future__ import annotations

import argparse
import collections.abc
import dataclasses
import json
import math
import pathlib
import sys
from typing import Any

DEFAULT_MIN_GENERAL_MEAN_BPS: float = 0.0
DEFAULT_MAX_GENERAL_SLICE_DROP_BPS: float = 10.0
DEFAULT_TIE_TOL_BPS: float = 1.0
_FLOAT_EPS: float = 1e-9

__all__ = [
    "CandidateEvaluation",
    "CandidateMetrics",
    "DEFAULT_MAX_GENERAL_SLICE_DROP_BPS",
    "DEFAULT_MIN_GENERAL_MEAN_BPS",
    "DEFAULT_TIE_TOL_BPS",
    "GateDecision",
    "evaluate_generalization_first_gate",
    "main",
]


@dataclasses.dataclass(frozen=True)
class CandidateMetrics:
    """ID and optional diagnostic deltas (in basis points) vs frozen Champion.

    Attributes:
        name: Human-readable candidate identifier.
        general_id_deltas_bps: Mapping of general ID suite name (e.g.
            ``allpad``, ``id_mg``) to delta in basis points vs frozen Champion.
        diagnostic_deltas_bps: Optional mapping of user-reported song or
            diagnostic pack metrics (tie-breaker only among general winners).
    """

    name: str
    general_id_deltas_bps: dict[str, float]
    diagnostic_deltas_bps: dict[str, float] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class CandidateEvaluation:
    """Per-candidate eligibility verdict under the generalization-first gate."""

    name: str
    eligible: bool
    general_mean_bps: float
    worst_general_slice_name: str
    worst_general_slice_bps: float
    diagnostic_mean_bps: float | None
    reasons: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        """Serialize evaluation record to a JSON-compatible dictionary."""
        return {
            "name": self.name,
            "eligible": self.eligible,
            "general_mean_bps": self.general_mean_bps,
            "worst_general_slice_name": self.worst_general_slice_name,
            "worst_general_slice_bps": self.worst_general_slice_bps,
            "diagnostic_mean_bps": self.diagnostic_mean_bps,
            "reasons": list(self.reasons),
        }


@dataclasses.dataclass(frozen=True)
class GateDecision:
    """Single-winner pre-OOD selection decision."""

    selected: str | None
    evaluations: tuple[CandidateEvaluation, ...]
    min_general_mean_bps: float
    max_general_slice_drop_bps: float
    tie_tol_bps: float

    def as_dict(self) -> dict[str, Any]:
        """Serialize gate decision to a JSON-compatible dictionary."""
        return {
            "selected": self.selected,
            "min_general_mean_bps": self.min_general_mean_bps,
            "max_general_slice_drop_bps": self.max_general_slice_drop_bps,
            "tie_tol_bps": self.tie_tol_bps,
            "evaluations": [ev.as_dict() for ev in self.evaluations],
        }


def _validate_threshold(name: str, raw: float, *, non_negative: bool = False) -> float:
    """Validate a finite numeric threshold (rejecting bool)."""
    if isinstance(raw, bool):
        raise ValueError(f"{name} must be numeric, got bool.")
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {raw!r}.")
    if non_negative and val < 0.0:
        raise ValueError(f"{name} must be >= 0, got {val!r}.")
    return val


def _validate_metric_map(
    label: str, metrics: Any, *, allow_empty: bool
) -> dict[str, float]:
    """Validate finite numeric values for a candidate metric mapping."""
    if not isinstance(metrics, collections.abc.Mapping):
        raise ValueError(f"{label} must be a mapping, got {type(metrics).__name__}.")
    if not metrics and not allow_empty:
        raise ValueError(f"{label} must be non-empty.")
    cleaned: dict[str, float] = {}
    for key, raw_val in metrics.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"{label} keys must be non-empty strings, got {key!r}.")
        if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
            raise ValueError(
                f"{label}[{key!r}] must be numeric (int/float), got {raw_val!r}."
            )
        val = float(raw_val)
        if not math.isfinite(val):
            raise ValueError(f"{label}[{key!r}] must be finite, got {raw_val!r}.")
        cleaned[key] = val
    return cleaned


def evaluate_generalization_first_gate(
    candidates: collections.abc.Sequence[CandidateMetrics],
    *,
    min_general_mean_bps: float = DEFAULT_MIN_GENERAL_MEAN_BPS,
    max_general_slice_drop_bps: float = DEFAULT_MAX_GENERAL_SLICE_DROP_BPS,
    tie_tol_bps: float = DEFAULT_TIE_TOL_BPS,
) -> GateDecision:
    """Select at most one general-ID winner for the read-only Blind OOD gate.

    Rejects any candidate whose general-ID mean falls below
    ``min_general_mean_bps`` or whose worst general-ID suite regresses by
    ``>= max_general_slice_drop_bps`` (or ``< 0`` when ``max_general_slice_drop_bps == 0``),
    regardless of gains on user-reported songs or diagnostic packs. All
    candidates must report the exact same set of general-ID suite keys.
    Diagnostic metrics break ties among eligible candidates within
    ``tie_tol_bps`` of the top general-ID mean only when every candidate in
    that top tier provides diagnostic metrics.

    Args:
        candidates: Candidate metric records to evaluate.
        min_general_mean_bps: Minimum required general-ID mean delta (bps).
        max_general_slice_drop_bps: Maximum allowed general-ID slice drop
            magnitude (bps; drops ``<= -max_general_slice_drop_bps`` fail when
            ``> 0``, or ``< 0`` when ``== 0``).
        tie_tol_bps: General-ID mean band (bps) within which diagnostic
            metrics may break ties among eligible candidates.

    Returns:
        ``GateDecision`` naming the single pre-registered winner (or ``None``
        if every candidate fails general-ID non-regression).

    Raises:
        ValueError: If thresholds are invalid, general-ID suite keys mismatch
            across candidates, or candidate names/metrics are invalid.
    """
    min_mean = _validate_threshold("min_general_mean_bps", min_general_mean_bps)
    max_drop = _validate_threshold(
        "max_general_slice_drop_bps", max_general_slice_drop_bps, non_negative=True
    )
    tie_tol = _validate_threshold("tie_tol_bps", tie_tol_bps, non_negative=True)

    seen_names: set[str] = set()
    expected_general_keys: frozenset[str] | None = None
    evaluations: list[CandidateEvaluation] = []
    for cand in candidates:
        if not isinstance(cand.name, str) or not cand.name.strip():
            raise ValueError(
                f"Candidate name must be a non-empty string, got {cand.name!r}."
            )
        name = cand.name.strip()
        if name in seen_names:
            raise ValueError(f"Duplicate candidate name: {name!r}.")
        seen_names.add(name)

        gen = _validate_metric_map(
            f"{name}.general_id_deltas_bps",
            cand.general_id_deltas_bps,
            allow_empty=False,
        )
        gen_keys = frozenset(gen.keys())
        if expected_general_keys is None:
            expected_general_keys = gen_keys
        elif gen_keys != expected_general_keys:
            raise ValueError(
                f"Mismatched general_id_deltas_bps suite keys for {name!r}: "
                f"expected {sorted(expected_general_keys)}, got {sorted(gen_keys)}."
            )
        diag = _validate_metric_map(
            f"{name}.diagnostic_deltas_bps",
            cand.diagnostic_deltas_bps,
            allow_empty=True,
        )

        gen_mean = math.fsum(gen.values()) / float(len(gen))
        worst_slice, worst_val = min(gen.items(), key=lambda kv: (kv[1], kv[0]))
        diag_mean = (math.fsum(diag.values()) / float(len(diag))) if diag else None

        reasons: list[str] = []
        if gen_mean < min_mean - _FLOAT_EPS:
            reasons.append(
                f"general_id_mean_below_floor({gen_mean:+.1f}bps<{min_mean:+.1f}bps)"
            )
        for slice_name, delta in sorted(gen.items()):
            regressed = (
                delta < -_FLOAT_EPS
                if max_drop == 0.0
                else delta <= -max_drop + _FLOAT_EPS
            )
            if regressed:
                op = "<" if max_drop == 0.0 else "<="
                bound = 0.0 if max_drop == 0.0 else -max_drop
                reasons.append(
                    f"general_slice_regression({slice_name}={delta:+.1f}bps{op}{bound:+.1f}bps)"
                )

        evaluations.append(
            CandidateEvaluation(
                name=name,
                eligible=(len(reasons) == 0),
                general_mean_bps=gen_mean,
                worst_general_slice_name=worst_slice,
                worst_general_slice_bps=worst_val,
                diagnostic_mean_bps=diag_mean,
                reasons=tuple(reasons),
            )
        )

    eligible = [ev for ev in evaluations if ev.eligible]
    selected: str | None = None
    if eligible:
        best_gen_mean = max(ev.general_mean_bps for ev in eligible)
        top_tier = [
            ev
            for ev in eligible
            if ev.general_mean_bps >= best_gen_mean - tie_tol - _FLOAT_EPS
        ]
        all_have_diag = all(ev.diagnostic_mean_bps is not None for ev in top_tier)
        if all_have_diag:
            winner = max(
                top_tier,
                key=lambda ev: (
                    float(ev.diagnostic_mean_bps or 0.0),
                    ev.general_mean_bps,
                    ev.worst_general_slice_bps,
                    ev.name,
                ),
            )
        else:
            winner = max(
                top_tier,
                key=lambda ev: (
                    ev.general_mean_bps,
                    ev.worst_general_slice_bps,
                    ev.name,
                ),
            )
        selected = winner.name

    return GateDecision(
        selected=selected,
        evaluations=tuple(evaluations),
        min_general_mean_bps=min_mean,
        max_general_slice_drop_bps=max_drop,
        tie_tol_bps=tie_tol,
    )


def _load_candidates_json(path: pathlib.Path) -> list[CandidateMetrics]:
    """Load candidate records from a JSON array or ``{"candidates": [...]}``."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = raw["candidates"] if isinstance(raw, dict) and "candidates" in raw else raw
    if not isinstance(items, list):
        raise ValueError("Input JSON must be a list or contain a 'candidates' list.")
    out: list[CandidateMetrics] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"Candidate entry #{idx} must be a JSON object.")
        if "name" not in item or "general_id_deltas_bps" not in item:
            raise ValueError(
                f"Candidate entry #{idx} must contain 'name' and 'general_id_deltas_bps'."
            )
        raw_name = item["name"]
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError(
                f"Candidate entry #{idx} 'name' must be a non-empty string, got {raw_name!r}."
            )
        raw_gen = item["general_id_deltas_bps"]
        if not isinstance(raw_gen, dict):
            raise ValueError(
                f"Candidate entry #{idx} 'general_id_deltas_bps' must be a JSON object."
            )
        raw_diag = item.get("diagnostic_deltas_bps")
        if raw_diag is None:
            diag_map: dict[str, float] = {}
        elif isinstance(raw_diag, dict):
            diag_map = raw_diag
        else:
            raise ValueError(
                f"Candidate entry #{idx} 'diagnostic_deltas_bps' must be a JSON object or null."
            )
        out.append(
            CandidateMetrics(
                name=raw_name,
                general_id_deltas_bps=raw_gen,
                diagnostic_deltas_bps=diag_map,
            )
        )
    return out


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generalization-first ID non-regression gate selecting at most one "
            "candidate for the read-only Blind OOD promotion gate."
        ),
    )
    parser.add_argument(
        "--input",
        required=True,
        help=(
            'Path to JSON file (list or {"candidates": [...]}) where each item '
            'has {"name": str, "general_id_deltas_bps": {suite: bps}, '
            '"diagnostic_deltas_bps": {metric: bps}}.'
        ),
    )
    parser.add_argument(
        "--min-general-mean-bps",
        type=float,
        default=DEFAULT_MIN_GENERAL_MEAN_BPS,
        help="Minimum general-ID mean delta in bps (default: 0.0).",
    )
    parser.add_argument(
        "--max-general-slice-drop-bps",
        type=float,
        default=DEFAULT_MAX_GENERAL_SLICE_DROP_BPS,
        help="Reject any general-ID slice regressing by >= this magnitude in bps (default: 10.0).",
    )
    parser.add_argument(
        "--tie-tol-bps",
        type=float,
        default=DEFAULT_TIE_TOL_BPS,
        help="General-ID mean band (bps) where diagnostic deltas break ties (default: 1.0).",
    )
    parser.add_argument(
        "--assert-selected",
        default=None,
        help="Optional expected winner name; exits with code 2 if selected differs.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 2 if no candidate passes general-ID non-regression.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON decision.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the generalization-first pre-OOD candidate gate CLI."""
    args = _build_parser().parse_args(argv)
    assert_expected: str | None = None
    if args.assert_selected is not None:
        assert_expected = args.assert_selected.strip()
        if not assert_expected:
            print(
                "[candidate-gate] ERROR: --assert-selected must be non-empty.",
                file=sys.stderr,
            )
            return 1
    try:
        candidates = _load_candidates_json(pathlib.Path(args.input))
        decision = evaluate_generalization_first_gate(
            candidates,
            min_general_mean_bps=args.min_general_mean_bps,
            max_general_slice_drop_bps=args.max_general_slice_drop_bps,
            tie_tol_bps=args.tie_tol_bps,
        )
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"[candidate-gate] ERROR: {exc}", file=sys.stderr)
        return 1
    if args.as_json:
        print(json.dumps(decision.as_dict(), indent=2))
    else:
        drop_op = (
            "<=0.0bps"
            if decision.max_general_slice_drop_bps == 0.0
            else f"<{decision.max_general_slice_drop_bps:.1f}bps"
        )
        print(
            f"[candidate-gate] selected={decision.selected or 'NONE'} "
            f"(min_mean>={decision.min_general_mean_bps:+.1f}bps, "
            f"max_drop{drop_op}, "
            f"tie_tol={decision.tie_tol_bps:.1f}bps)"
        )
        for ev in decision.evaluations:
            status = "PASS" if ev.eligible else "REJECT"
            diag_str = (
                f" diag={ev.diagnostic_mean_bps:+.1f}bps"
                if ev.diagnostic_mean_bps is not None
                else ""
            )
            reason_str = f" reasons=[{', '.join(ev.reasons)}]" if ev.reasons else ""
            print(
                f"  [{status:6s}] {ev.name}: mean={ev.general_mean_bps:+.1f}bps "
                f"worst={ev.worst_general_slice_name}({ev.worst_general_slice_bps:+.1f}bps)"
                f"{diag_str}{reason_str}"
            )
    if assert_expected is not None and decision.selected != assert_expected:
        return 2
    if args.strict and decision.selected is None:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
