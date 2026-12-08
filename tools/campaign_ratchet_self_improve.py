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


def _score_alert_episodes(
    ticks: collections.abc.Sequence[dict[str, Any]],
) -> tuple[float, float, float | None, int]:
    open_ep: dict[tuple[str, str], tuple[int, float | None, bool]] = {}
    resolved_durations: list[int] = []
    persisted_unmoved = 0

    for idx, tick in enumerate(ticks):
        latest_map = _as_num_map(tick.get("axis_latest"))
        active: set[tuple[str, str]] = {
            ("stale", ax) for ax in _as_str_list(tick.get("stale_axes"))
        } | {("meta", code) for code in _as_str_list(tick.get("meta_warnings"))}
        for key in list(open_ep):
            if key not in active:
                start_idx, _, _ = open_ep.pop(key)
                resolved_durations.append(idx - start_idx)
        for key in active:
            kind, name = key
            cur_val = latest_map.get(name) if kind == "stale" else None
            if key not in open_ep:
                open_ep[key] = (idx, cur_val, False)
            else:
                start_idx, init_val, moved = open_ep[key]
                if (
                    kind == "stale"
                    and init_val is not None
                    and cur_val is not None
                    and abs(cur_val - init_val) > 1e-6
                ):
                    moved = True
                open_ep[key] = (start_idx, init_val, moved)

    last_idx = len(ticks) - 1
    for (kind, _), (start_idx, _, moved) in open_ep.items():
        if (last_idx - start_idx) + 1 >= 4 and (kind == "meta" or not moved):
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
    """Score the meta-harness itself over append-only history ticks (Level-2+ RSI).

    Args:
        history: Chronological list of historical meta-harness snapshots.
        current_ledger: Optional current ledger dictionary (used for directions).

    Returns:
        Dictionary with ``status``, meta-metrics (``alert_resolution_rate``,
        ``false_alarm_rate``, ``roi_top3_hit_rate``, ``blind_spot_count``,
        ``ceiling_break_count``, ``alert_mttr_ticks``), and ``triggers`` list.
    """
    ticks = [t for t in history if isinstance(t, dict)]
    if len(ticks) < 2:
        return {
            "status": "bootstrapping",
            "history_ticks": len(ticks),
            "alert_resolution_rate": None,
            "false_alarm_rate": None,
            "roi_top3_hit_rate": None,
            "blind_spot_count": 0,
            "ceiling_break_count": 0,
            "alert_mttr_ticks": None,
            "triggers": [],
        }

    alert_res_rate, false_alarm_rate, mttr, persisted_unmoved = _score_alert_episodes(
        ticks
    )
    roi_evals = 0
    roi_hits = 0
    blind_spot_count = 0
    ceiling_break_count = sum(len(_as_str_list(t.get("ceiling_broken"))) for t in ticks)
    ledger_dirs = {
        str(item["axis"]): str(item["direction"])
        for item in ((current_ledger or {}).get("axes") or ())
        if isinstance(item, dict) and item.get("direction") in ("max", "min")
    }

    for prev_t, cur_t in zip(ticks, ticks[1:], strict=False):
        top3 = _as_str_list(prev_t.get("top3_roi_axes"))
        prev_vals = _as_num_map(prev_t.get("axis_latest"))
        cur_vals = _as_num_map(cur_t.get("axis_latest"))
        comparable = [ax for ax in top3 if ax in prev_vals and ax in cur_vals]
        if comparable:
            roi_evals += 1
            for ax in comparable:
                direction = ledger_dirs.get(ax) or _infer_direction(ax, [prev_t, cur_t])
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
                    f"({persisted_unmoved} alert(s) flat >=4 ticks); recalibrate buckets/thresholds"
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
                    f"{roi_evals} transitions; recalibrate priority weights/levers"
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
    return {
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
