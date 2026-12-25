"""Level-2+ Meta-Harness self-scoring and telemetry snapshot helpers."""

from __future__ import annotations

import collections.abc
from typing import Any

__all__ = ["build_meta_history_entry", "evaluate_meta_harness_health"]


def _as_num(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    return None


def _as_str_list(val: Any) -> list[str]:
    if not isinstance(val, list):
        return []
    return [str(x) for x in val if x is not None and not isinstance(x, (dict, list))]


def _as_num_map(val: Any) -> dict[str, float]:
    if not isinstance(val, dict):
        return {}
    out: dict[str, float] = {}
    for key, raw in val.items():
        num = _as_num(raw)
        if num is not None:
            out[str(key)] = num
    return out


def _infer_direction(axis: str, ticks: collections.abc.Sequence[dict[str, Any]]) -> str:
    for tick in reversed(ticks):
        dirs = tick.get("axis_directions")
        if isinstance(dirs, dict) and dirs.get(axis) in ("max", "min"):
            return str(dirs[axis])
    low = axis.lower()
    if any(
        tok in low for tok in ("_s_ep", "decode", "latency", "burn_eq", "burn_calls")
    ):
        return "min"
    return "max"


def _is_regression_state(tick: dict[str, Any]) -> bool:
    return tick.get(
        "pareto_verdict"
    ) == "REGRESSION" or "pareto_regression" in _as_str_list(tick.get("meta_warnings"))


def _extract_disk_counts(tick: dict[str, Any]) -> dict[str, int] | None:
    raw = tick.get("disk_counts")
    if not isinstance(raw, dict) or not raw:
        return None
    out: dict[str, int] = {}
    for key, val in raw.items():
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            out[str(key)] = int(val)
    return out or None


def _non_burn_axis_latest(tick: dict[str, Any]) -> dict[str, float]:
    return {
        k: v
        for k, v in _as_num_map(tick.get("axis_latest")).items()
        if not k.startswith("burn_")
    }


def _maps_close(a: dict[str, float], b: dict[str, float], tol: float = 1e-9) -> bool:
    if a.keys() != b.keys():
        return False
    return all(abs(a[k] - b[k]) <= tol for k in a)


def _nums_close(a: float | None, b: float | None, tol: float = 1e-9) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return abs(a - b) <= tol


def _axis_cohort_bucket(axis: str) -> str | None:
    """Return the ``disk_counts`` cohort key for ``axis``, or ``None`` for burn axes.

    Args:
        axis: Metric axis identifier.

    Returns:
        Cohort key in ``disk_counts`` (``"ood_e2e"``, ``"train_gpu"``,
        ``"train_tpu"``, ``"allpad_e2e"``) or ``None`` for ``burn_*`` axes.
    """
    if axis.startswith("burn_"):
        return None
    if axis.startswith("ood_"):
        return "ood_e2e"
    if axis.startswith("train_gpu_") or axis == "gpu_util_pct":
        return "train_gpu"
    if axis.startswith("train_tpu_"):
        return "train_tpu"
    return "allpad_e2e"


def _has_eval_progress(prev: dict[str, Any], cur: dict[str, Any]) -> bool:
    """Return True if disk run counts or non-burn metric values changed between ticks.

    Args:
        prev: Previous snapshot tick.
        cur: Current snapshot tick.

    Returns:
        Whether any cohort run count changed or any non-burn metric moved.
    """
    prev_counts = _extract_disk_counts(prev)
    cur_counts = _extract_disk_counts(cur)
    if prev_counts is not None and cur_counts is not None and prev_counts != cur_counts:
        return True
    if not _maps_close(_non_burn_axis_latest(prev), _non_burn_axis_latest(cur)):
        return True
    return not _nums_close(
        _as_num(prev.get("ood_e2e_score")), _as_num(cur.get("ood_e2e_score"))
    )


def _axis_cohort_advanced(
    axis: str, prev_t: dict[str, Any], cur_t: dict[str, Any]
) -> bool:
    """Return True if ``axis``'s cohort disk count increased or its metric value moved.

    Args:
        axis: Metric axis identifier.
        prev_t: Previous event tick.
        cur_t: Current event tick.

    Returns:
        Whether ``axis`` experienced an actual evaluation or metric update.
    """
    bucket = _axis_cohort_bucket(axis)
    if bucket is not None:
        prev_counts = _extract_disk_counts(prev_t)
        cur_counts = _extract_disk_counts(cur_t)
        if (
            prev_counts is not None
            and cur_counts is not None
            and bucket in prev_counts
            and bucket in cur_counts
            and cur_counts[bucket] > prev_counts[bucket]
        ):
            return True
    prev_val = _as_num_map(prev_t.get("axis_latest")).get(axis)
    cur_val = _as_num_map(cur_t.get("axis_latest")).get(axis)
    return (
        prev_val is not None and cur_val is not None and abs(cur_val - prev_val) > 1e-9
    )


def _is_distinct_event(prev: dict[str, Any], cur: dict[str, Any]) -> bool:
    if _has_eval_progress(prev, cur):
        return True
    for field in ("stale_axes", "meta_warnings", "ceiling_broken"):
        if set(_as_str_list(prev.get(field))) != set(_as_str_list(cur.get(field))):
            return True
    return _is_regression_state(prev) != _is_regression_state(cur)


def _collapse_event_ticks(
    ticks: collections.abc.Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for tick in ticks:
        if not events or _is_distinct_event(events[-1], tick):
            events.append(tick)
    return events


def _score_alert_episodes(
    ticks: collections.abc.Sequence[dict[str, Any]],
) -> tuple[float, float, float | None, int]:
    """Score alert resolution rate, cohort-scoped false alarms, and MTTR across ticks.

    Args:
        ticks: Chronological event-deduplicated snapshot ticks.

    Returns:
        Tuple of ``(alert_resolution_rate, false_alarm_rate, mttr, persisted_unmoved)``.
    """
    open_ep: dict[tuple[str, str], tuple[int, float | None, bool, int]] = {}
    resolved_durations: list[int] = []
    persisted_unmoved = 0

    for idx, tick in enumerate(ticks):
        latest_map = _as_num_map(tick.get("axis_latest"))
        active: set[tuple[str, str]] = {
            ("stale", ax) for ax in _as_str_list(tick.get("stale_axes"))
        } | {("meta", code) for code in _as_str_list(tick.get("meta_warnings"))}
        for key in list(open_ep):
            if key not in active:
                start_idx, _, _, _ = open_ep.pop(key)
                resolved_durations.append(idx - start_idx)
        for key in active:
            kind, name = key
            cur_val = latest_map.get(name) if kind == "stale" else None
            if key not in open_ep:
                open_ep[key] = (idx, cur_val, False, 1)
            else:
                start_idx, init_val, moved, cohort_ticks = open_ep[key]
                if kind == "meta":
                    cohort_ticks += 1
                else:
                    if (
                        init_val is not None
                        and cur_val is not None
                        and abs(cur_val - init_val) > 1e-6
                    ):
                        moved = True
                    if idx > 0 and _axis_cohort_advanced(name, ticks[idx - 1], tick):
                        cohort_ticks += 1
                open_ep[key] = (start_idx, init_val, moved, cohort_ticks)

    last_idx = len(ticks) - 1
    for (kind, _), (start_idx, _, moved, cohort_ticks) in open_ep.items():
        if (kind == "stale" and cohort_ticks >= 4 and not moved) or (
            kind == "meta" and (last_idx - start_idx) + 1 >= 4
        ):
            persisted_unmoved += 1

    denom = len(resolved_durations) + persisted_unmoved
    false_alarm_rate = round(persisted_unmoved / denom, 4) if denom > 0 else 0.0
    alert_resolution_rate = (
        round(len(resolved_durations) / denom, 4) if denom > 0 else 1.0
    )
    mttr = (
        round(sum(resolved_durations) / len(resolved_durations), 2)
        if resolved_durations
        else None
    )
    return alert_resolution_rate, false_alarm_rate, mttr, persisted_unmoved


def evaluate_meta_harness_health(
    history: collections.abc.Sequence[dict[str, Any]],
    current_ledger: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Score the meta-harness itself over event-deduplicated history ticks (Level-2+ RSI).

    Args:
        history: Chronological list of historical meta-harness snapshots.
        current_ledger: Optional current ledger dictionary (used for directions).

    Returns:
        Dictionary with ``status``, ``history_ticks``, ``event_ticks``,
        meta-metrics (``alert_resolution_rate``, ``false_alarm_rate``,
        ``roi_top3_hit_rate``, ``blind_spot_count``, ``ceiling_break_count``,
        ``alert_mttr_ticks``), and ``triggers`` list.
    """
    ticks = [t for t in history if isinstance(t, dict)]
    event_ticks = _collapse_event_ticks(ticks)
    ceiling_break_count = sum(
        len(_as_str_list(t.get("ceiling_broken"))) for t in event_ticks
    )
    if len(event_ticks) < 2:
        return {
            "status": "bootstrapping",
            "history_ticks": len(ticks),
            "event_ticks": len(event_ticks),
            "alert_resolution_rate": None,
            "false_alarm_rate": None,
            "roi_top3_hit_rate": None,
            "blind_spot_count": 0,
            "ceiling_break_count": ceiling_break_count,
            "alert_mttr_ticks": None,
            "triggers": [],
        }

    alert_res_rate, false_alarm_rate, mttr, persisted_unmoved = _score_alert_episodes(
        event_ticks
    )
    roi_evals = 0
    roi_hits = 0
    blind_spot_count = 0
    ledger_dirs = {
        str(item["axis"]): str(item["direction"])
        for item in ((current_ledger or {}).get("axes") or ())
        if isinstance(item, dict) and item.get("direction") in ("max", "min")
    }

    for prev_t, cur_t in zip(event_ticks, event_ticks[1:], strict=False):
        if _has_eval_progress(prev_t, cur_t):
            top3 = _as_str_list(prev_t.get("top3_roi_axes"))
            prev_vals = _as_num_map(prev_t.get("axis_latest"))
            cur_vals = _as_num_map(cur_t.get("axis_latest"))
            comparable = [
                ax
                for ax in top3
                if ax in prev_vals
                and ax in cur_vals
                and _axis_cohort_advanced(ax, prev_t, cur_t)
            ]
            if comparable:
                roi_evals += 1
                for ax in comparable:
                    direction = ledger_dirs.get(ax) or _infer_direction(
                        ax, [prev_t, cur_t]
                    )
                    delta = cur_vals[ax] - prev_vals[ax]
                    if (direction == "max" and delta > 1e-6) or (
                        direction == "min" and delta < -1e-6
                    ):
                        roi_hits += 1
                        break

        had_warning = bool(
            _as_str_list(prev_t.get("stale_axes"))
            or _as_str_list(prev_t.get("meta_warnings"))
        )
        ood_prev = _as_num(prev_t.get("ood_e2e_score"))
        ood_cur = _as_num(cur_t.get("ood_e2e_score"))
        ood_drop = (
            ood_prev is not None and ood_cur is not None and ood_cur < ood_prev - 0.001
        )
        newly_regressed = ood_drop or (
            _is_regression_state(cur_t) and not _is_regression_state(prev_t)
        )
        if newly_regressed and not had_warning:
            blind_spot_count += 1

    roi_hit_rate = round(roi_hits / roi_evals, 4) if roi_evals > 0 else None
    triggers: list[dict[str, Any]] = []
    if false_alarm_rate > 0.35:
        triggers.append(
            {
                "code": "noisy_alerts",
                "tag": "[META-SELF-IMPROVE: noisy_alerts]",
                "message": (
                    f"false_alarm_rate={false_alarm_rate:.2f} > 0.35 "
                    f"({persisted_unmoved} alert(s) flat >=4 event ticks); recalibrate buckets/thresholds"
                ),
            }
        )
    if roi_evals >= 3 and roi_hit_rate is not None and roi_hit_rate < 0.25:
        triggers.append(
            {
                "code": "roi_miscalibrated",
                "tag": "[META-SELF-IMPROVE: roi_miscalibrated]",
                "message": (
                    f"roi_top3_hit_rate={roi_hit_rate:.2f} < 0.25 over "
                    f"{roi_evals} event transitions; recalibrate priority weights/levers"
                ),
            }
        )
    if blind_spot_count > 0:
        triggers.append(
            {
                "code": "blind_spot_detected",
                "tag": "[META-SELF-IMPROVE: blind_spot_detected]",
                "message": (
                    f"{blind_spot_count} newly appearing unwarned regression event(s); "
                    "promote new invariant + RED->GREEN test"
                ),
            }
        )
    return {
        "status": "active",
        "history_ticks": len(ticks),
        "event_ticks": len(event_ticks),
        "alert_resolution_rate": alert_res_rate,
        "false_alarm_rate": false_alarm_rate,
        "roi_top3_hit_rate": roi_hit_rate,
        "blind_spot_count": blind_spot_count,
        "ceiling_break_count": ceiling_break_count,
        "alert_mttr_ticks": mttr,
        "triggers": triggers,
    }


def build_meta_history_entry(ledger: dict[str, Any]) -> dict[str, Any]:
    """Extract a compact 1-line JSON snapshot from ``ledger`` for history logging."""
    axis_latest = {str(ax["axis"]): ax["latest"] for ax in (ledger.get("axes") or ())}
    axis_directions = {
        str(ax["axis"]): ax["direction"] for ax in (ledger.get("axes") or ())
    }
    burn = (ledger.get("loop_health") or {}).get("token_cost") or {}
    raw_counts = ledger.get("counts")
    disk_counts = (
        {
            str(k): int(v)
            for k, v in raw_counts.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        }
        if isinstance(raw_counts, dict)
        else {}
    )
    entry: dict[str, Any] = {
        "ts_utc": ledger.get("generated_utc"),
        "spec_version": ledger.get("spec_version"),
        "top3_roi_axes": [
            str(a["axis"]) for a in (ledger.get("next_actions") or ())[:3]
        ],
        "stale_axes": [str(a["axis"]) for a in (ledger.get("stale_axes") or ())],
        "meta_warnings": [str(w["code"]) for w in (ledger.get("meta_warnings") or ())],
        "ceiling_broken": [
            str(c["axis"]) for c in (ledger.get("ceiling_broken") or ())
        ],
        "axis_latest": axis_latest,
        "axis_directions": axis_directions,
        "ood_e2e_score": axis_latest.get("ood_e2e_score"),
        "eq_per_hr": burn.get("eq_per_hr"),
        "pareto_verdict": (ledger.get("pareto_diff") or {}).get("verdict"),
    }
    if disk_counts:
        entry["disk_counts"] = disk_counts
    return entry
