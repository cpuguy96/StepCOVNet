"""Markdown and 5-lever Loop Health rendering for :mod:`tools.campaign.campaign_ratchet`."""

from __future__ import annotations

import collections.abc
from typing import Any

from tools.campaign import campaign_ratchet_io

__all__ = ["compute_loop_health", "format_markdown_report"]


def _pick_train_axis(
    axes: collections.abc.Sequence[campaign_ratchet_io.RatchetAxisSummary],
    candidates: tuple[str, ...],
    prefix: str,
) -> campaign_ratchet_io.RatchetAxisSummary | None:
    by_name = {ax.axis: ax for ax in axes}
    for name in candidates:
        if name in by_name:
            return by_name[name]
    for ax in axes:
        if ax.axis.startswith(prefix) and ax.axis.endswith("_steady_s_ep"):
            return ax
    return None


def compute_loop_health(
    *,
    e2e_grouped: dict[str, list[campaign_ratchet_io.E2eRunRecord]],
    train_runs: list[campaign_ratchet_io.TrainPerfRecord],
    axes: list[campaign_ratchet_io.RatchetAxisSummary],
    burn: dict[str, Any] | None,
    pareto_diff: dict[str, Any] | None,
    noise_tol: float,
    primary_e2e_metric: str = "e2e_score",
) -> dict[str, Any]:
    """Compute the 5 universal loop-health levers from live disk truth.

    Args:
        e2e_grouped: Chronological ``{"allpad": ..., "ood": ...}`` E2E records.
        train_runs: Chronological training log perf records.
        axes: Computed ratchet axis summaries.
        burn: Optional normalized swarm burn metrics.
        pareto_diff: Optional latest Pareto diff summary.
        noise_tol: Noise tolerance for counting E2E score improvements.
        primary_e2e_metric: Primary score field used for hit-rate transitions.

    Returns:
        Dictionary covering ``velocity``, ``hit_rate``, ``hw_utilization``,
        ``reliability``, and ``token_cost``.
    """
    allpad_runs = e2e_grouped["allpad"]
    ood_runs = e2e_grouped["ood"]
    total_e2e = len(allpad_runs) + len(ood_runs)

    latest_decode = next(
        (
            r.sec_per_chart_decode
            for r in reversed(allpad_runs)
            if r.sec_per_chart_decode is not None
        ),
        None,
    )
    transitions = 0
    hits = 0
    for cohort_runs in (allpad_runs, ood_runs):
        for prev_r, cur_r in zip(cohort_runs, cohort_runs[1:], strict=False):
            p_val = prev_r.get_metric(primary_e2e_metric)
            c_val = cur_r.get_metric(primary_e2e_metric)
            if p_val is None or c_val is None:
                continue
            transitions += 1
            if c_val > p_val + float(noise_tol):
                hits += 1
    hit_rate_pct = round(100.0 * hits / transitions, 1) if transitions > 0 else None

    perf_pass = sum(1 for r in train_runs if r.status == "PASS")
    gpu_axis = _pick_train_axis(
        axes,
        (
            "train_gpu_stage2_steady_s_ep",
            "train_gpu_stage1_steady_s_ep",
            "train_gpu_steady_s_ep",
        ),
        "train_gpu",
    )
    tpu_axis = _pick_train_axis(
        axes,
        (
            "train_tpu_stage2_steady_s_ep",
            "train_tpu_stage1_steady_s_ep",
            "train_tpu_steady_s_ep",
        ),
        "train_tpu",
    )
    util_axis = next((a for a in axes if a.axis == "gpu_util_pct"), None)

    e2e_pass = sum(1 for r in (*allpad_runs, *ood_runs) if r.guardrails_pass)
    clean_compile = sum(1 for r in train_runs if r.clean_compile)

    return {
        "velocity": {
            "e2e_runs": total_e2e,
            "train_runs": len(train_runs),
            "latest_decode_s_per_chart": latest_decode,
        },
        "hit_rate": {
            "e2e_score_gains": hits,
            "e2e_transitions": transitions,
            "hit_rate_pct": hit_rate_pct,
        },
        "hw_utilization": {
            "perf_audit_pass": perf_pass,
            "perf_audit_total": len(train_runs),
            "gpu_latest_s": gpu_axis.latest if gpu_axis else None,
            "gpu_target_s": gpu_axis.ratchet_target if gpu_axis else None,
            "tpu_latest_s": tpu_axis.latest if tpu_axis else None,
            "tpu_target_s": tpu_axis.ratchet_target if tpu_axis else None,
            "train_gpu_steady_s_ep": gpu_axis.latest if gpu_axis else None,
            "train_tpu_steady_s_ep": tpu_axis.latest if tpu_axis else None,
            "gpu_util_latest_pct": util_axis.latest if util_axis else None,
            "gpu_util_target_pct": util_axis.ratchet_target if util_axis else None,
        },
        "reliability": {
            "e2e_guardrails_pass": e2e_pass,
            "e2e_total": total_e2e,
            "train_clean_compile": clean_compile,
            "train_total": len(train_runs),
            "latest_pareto_verdict": (pareto_diff or {}).get("verdict"),
        },
        "token_cost": burn or {"available": False},
    }


def _fmt_val(val: float | None, unit: str) -> str:
    """Format a metric scalar concisely according to its unit."""
    if val is None:
        return "-"
    if unit == "tok/h":
        return f"{val / 1e6:.2f}M/h"
    if unit in ("s", "s/ch"):
        return f"{val:.2f}{unit}"
    if unit == "%":
        return f"{val:.1f}%"
    if unit == "/h":
        return f"{val:.1f}/h"
    return f"{val:.4f}"


def _append_meta_sections(lines: list[str], ledger: dict[str, Any]) -> None:
    meta_warnings = ledger.get("meta_warnings") or []
    ceiling_broken = ledger.get("ceiling_broken") or []
    lines.extend(["", "### Meta-Harness Self-Audit", ""])
    if meta_warnings or ceiling_broken:
        for warn in meta_warnings:
            lines.append(f"- `{warn['tag']}` {warn['message']}")
        for brk in ceiling_broken:
            unit = str(brk.get("unit") or "")
            lines.append(
                f"- `{brk['tag']}` `{brk['axis']}` hit `{_fmt_val(brk['best_ever'], unit)}` "
                f"in `{brk['best_run']}` (breaks logged wall: {brk.get('wall') or '-'})"
            )
    else:
        lines.append(
            "- `OK` — all process-drift invariants clean (`git_push_overdue`, "
            "`ood_audit_stale`, `train_log_stale`, `unowned_stale_axis`, "
            "`watcher_burn_high`, `neon_worker_burn_high`, `pareto_regression`)."
        )

    msi = ledger.get("meta_self_improve")
    if isinstance(msi, dict):
        lines.extend(["", "### Meta-Harness Self-Improvement (Level-2+)", ""])
        hist_ticks = msi.get("history_ticks", 0)
        event_ticks = msi.get("event_ticks", hist_ticks)
        if msi.get("status") == "bootstrapping":
            lines.append(
                f"- `bootstrapping` (`{hist_ticks}` snapshot(s), "
                f"`{event_ticks}` event_ticks in meta history; need >=2 events)."
            )
        else:
            res = msi.get("alert_resolution_rate")
            fa = msi.get("false_alarm_rate")
            hit = msi.get("roi_top3_hit_rate")
            mttr = msi.get("alert_mttr_ticks")
            lines.append(
                f"- **Ticks:** `{hist_ticks}` | "
                f"**Event Ticks:** `{event_ticks}` | "
                f"**Resolution:** `{f'{res:.2f}' if res is not None else '-'}` | "
                f"**False-Alarm:** `{f'{fa:.2f}' if fa is not None else '-'}` | "
                f"**Top-3 ROI Hit:** `{f'{hit:.2f}' if hit is not None else '-'}` | "
                f"**Blind Spots:** `{msi.get('blind_spot_count', 0)}` | "
                f"**MTTR:** `{f'{mttr:.1f}t' if mttr is not None else '-'}`"
            )
            triggers = msi.get("triggers") or []
            if triggers:
                for trig in triggers:
                    lines.append(f"- `{trig['tag']}` {trig['message']}")
            else:
                lines.append(
                    "- `OK` — meta-harness calibrated (0 self-improve triggers)."
                )


def format_markdown_report(ledger: dict[str, Any]) -> str:
    """Render ROI next-actions, self-audits, scoreboard, Pareto diff, and 5-lever health.

    Args:
        ledger: Output dictionary from ``build_campaign_ledger``.

    Returns:
        Formatted Markdown report string.
    """
    counts = ledger.get("counts", {})
    stale_axes = ledger.get("stale_axes", [])
    ceiling_axes = ledger.get("ceiling_axes", [])
    axes = ledger.get("axes", [])
    next_actions = ledger.get("next_actions") or []
    lines = [
        "# Multi-Objective Ratchet & Stale-Axis Ledger",
        "",
        (
            f"**Disk Truth:** `{counts.get('allpad_e2e', 0)}` AllPAD E2E | "
            f"`{counts.get('ood_e2e', 0)}` Blind OOD E2E | "
            f"`{counts.get('train_gpu', 0)}` GPU + `{counts.get('train_tpu', 0)}` TPU logs | "
            f"**`[STALE-AXIS]` alarms:** `{len(stale_axes)}` "
            f"(window>={ledger.get('stale_window', 2)})"
        ),
        "",
        "## Top-3 Optimal Next Actions (ROI-Ranked)",
        "",
        "| Rank | Axis | ROI | Gap | Stale | Owner | Recommended Lever |",
        "| ---: | --- | ---: | ---: | ---: | --- | --- |",
    ]
    if next_actions:
        for rank, act in enumerate(next_actions[:3], start=1):
            unit = str(act.get("unit") or "")
            owner = act.get("owner") or "unowned"
            lever = act.get("recommended_lever") or "-"
            lines.append(
                f"| {rank} | `{act['axis']}` | `{act['roi_score']:.2f}` | "
                f"`{_fmt_val(act['gap'], unit)}` | `{act['runs_since_improvement']}` | "
                f"`{owner}` | {lever} |"
            )
    else:
        lines.append(
            "| - | `-` | `-` | `-` | `-` | `-` | `All tracked axes at target or ceiling` |"
        )

    _append_meta_sections(lines, ledger)

    lines.extend(
        [
            "",
            "## Scoreboard (1 Metric Per Row)",
            "",
            "| Metric | Baseline | Best-Ever (HWM) | Latest | Ratchet Target | Stale | Status |",
            "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for ax in axes:
        unit = str(ax.get("unit") or "")
        if ax.get("ceiling_info"):
            status = "[CEILING]"
        elif ax.get("stale_alarm"):
            esc = ax.get("escalation_tag")
            status = f"[STALE-AXIS] {esc}" if esc else "[STALE-AXIS]"
        elif ax.get("at_target"):
            status = "AT-TARGET"
        else:
            status = "ACTIVE"
        lines.append(
            f"| {ax['label']} | `{_fmt_val(ax['baseline'], unit)}` | "
            f"`{_fmt_val(ax['best_ever'], unit)}` | `{_fmt_val(ax['latest'], unit)}` | "
            f"`{_fmt_val(ax['ratchet_target'], unit)}` | `{ax['runs_since_improvement']}` | "
            f"`{status}` |"
        )
    if not axes:
        lines.append("| - | `-` | `-` | `-` | `-` | `-` | `NO_DATA` |")

    lines.extend(["", "## Stale-Axis & Ratchet Alarms", ""])
    if stale_axes:
        for ax in stale_axes:
            unit = str(ax.get("unit") or "")
            esc = f"`{ax['escalation_tag']}` " if ax.get("escalation_tag") else ""
            lines.append(
                f"- `[STALE-AXIS]` {esc}`{ax['axis']}`: latest `{_fmt_val(ax['latest'], unit)}` "
                f"vs target `{_fmt_val(ax['ratchet_target'], unit)}` "
                f"(best `{_fmt_val(ax['best_ever'], unit)}` in `{ax['best_run']}`, "
                f"`{ax['runs_since_improvement']}` runs flat)"
            )
    else:
        lines.append("- None (all tracked metrics improving or at target).")
    for ax in ceiling_axes:
        unit = str(ax.get("unit") or "")
        cinfo = ax.get("ceiling_info") or {}
        lines.append(
            f"- `[CEILING]` `{ax['axis']}`: latest `{_fmt_val(ax['latest'], unit)}` "
            f"(`{ax['runs_since_improvement']}` runs flat) | "
            f"wall: {cinfo.get('wall') or '-'} | "
            f"break_lever: {cinfo.get('break_lever') or '-'}"
        )

    pareto = ledger.get("pareto_diff")
    if isinstance(pareto, dict):
        lines.extend(
            [
                "",
                "## Pareto Non-Regression Diff",
                "",
                (
                    f"- **Verdict:** `{pareto['verdict']}` (`{pareto['before_run']}` -> "
                    f"`{pareto['after_run']}`, tol=`{pareto['noise_tol']}`)"
                ),
                f"- **Improved:** `{', '.join(pareto['improved_axes']) or 'none'}`",
                f"- **Regressed:** `{', '.join(pareto['regressed_axes']) or 'none'}`",
            ]
        )

    lh = ledger.get("loop_health", {})
    vel = lh.get("velocity", {})
    hit = lh.get("hit_rate", {})
    hw = lh.get("hw_utilization", {})
    rel = lh.get("reliability", {})
    tok = lh.get("token_cost", {})
    decode_str = (
        f"{vel['latest_decode_s_per_chart']:.2f} s/ch"
        if vel.get("latest_decode_s_per_chart") is not None
        else "-"
    )
    hit_str = (
        f"{hit['e2e_score_gains']}/{hit['e2e_transitions']} ({hit['hit_rate_pct']:.1f}%)"
        if hit.get("hit_rate_pct") is not None
        else "-"
    )
    hw_parts: list[str] = [
        f"perf_pass={hw.get('perf_audit_pass', 0)}/{hw.get('perf_audit_total', 0)}"
    ]
    if hw.get("gpu_latest_s") is not None:
        hw_parts.append(f"GPU={hw['gpu_latest_s']:.1f}s(->{hw['gpu_target_s']:.1f}s)")
    if hw.get("tpu_latest_s") is not None:
        hw_parts.append(f"TPU={hw['tpu_latest_s']:.1f}s(->{hw['tpu_target_s']:.1f}s)")
    if hw.get("gpu_util_latest_pct") is not None:
        hw_parts.append(f"util={hw['gpu_util_latest_pct']:.0f}%")
    tok_str = (
        f"{float(tok['eq_per_hr']) / 1e6:.2f}M eq/h | "
        f"{float(tok['calls_per_hr']):.0f} calls/h | "
        f"cache={float(tok.get('cache_hit_pct') or 0.0):.1f}% | "
        f"warns={tok.get('burn_warns', 0)}"
        if tok.get("eq_per_hr") is not None
        else "no burn json (pass --burn-json)"
    )
    lines.extend(
        [
            "",
            "## 5-Lever Loop Health",
            "",
            "| Lever | Live State |",
            "| --- | --- |",
            f"| **1. Velocity** | `{vel.get('e2e_runs', 0)}` E2E, `{vel.get('train_runs', 0)}` train logs, decode `{decode_str}` |",
            f"| **2. Hit Rate** | E2E gains `{hit_str}` |",
            f"| **3. HW Utilization** | `{', '.join(hw_parts)}` |",
            f"| **4. Reliability** | E2E guardrails `{rel.get('e2e_guardrails_pass', 0)}/{rel.get('e2e_total', 0)}`, clean compile `{rel.get('train_clean_compile', 0)}/{rel.get('train_total', 0)}`, latest Pareto `{rel.get('latest_pareto_verdict') or '-'}` |",
            f"| **5. Token Cost** | `{tok_str}` |",
        ]
    )
    return "\n".join(lines)
