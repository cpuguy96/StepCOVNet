"""Markdown and 5-lever Loop Health rendering for :mod:`tools.campaign_ratchet`."""

from __future__ import annotations

from typing import Any

from tools import campaign_ratchet_io

__all__ = ["compute_loop_health", "format_markdown_report"]


def compute_loop_health(
    *,
    e2e_grouped: dict[str, list[campaign_ratchet_io.E2eRunRecord]],
    train_runs: list[campaign_ratchet_io.TrainPerfRecord],
    axes: list[campaign_ratchet_io.RatchetAxisSummary],
    burn: dict[str, Any] | None,
    pareto_diff: dict[str, Any] | None,
    noise_tol: float,
) -> dict[str, Any]:
    """Compute the 5 universal loop-health levers from live disk truth.

    Args:
        e2e_grouped: Chronological ``{"allpad": ..., "ood": ...}`` E2E records.
        train_runs: Chronological training log perf records.
        axes: Computed ratchet axis summaries.
        burn: Optional normalized swarm burn metrics.
        pareto_diff: Optional latest Pareto diff summary.
        noise_tol: Noise tolerance for counting E2E score improvements.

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
            transitions += 1
            if cur_r.e2e_score > prev_r.e2e_score + float(noise_tol):
                hits += 1
    hit_rate_pct = round(100.0 * hits / transitions, 1) if transitions > 0 else None

    perf_pass = sum(1 for r in train_runs if r.status == "PASS")
    gpu_axis = next((a for a in axes if a.axis == "train_gpu_steady_s_ep"), None)
    tpu_axis = next((a for a in axes if a.axis == "train_tpu_steady_s_ep"), None)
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


def format_markdown_report(ledger: dict[str, Any]) -> str:
    """Render a compact Markdown scoreboard, stale-axis summary, and 5-lever health.

    Args:
        ledger: Output dictionary from ``build_campaign_ledger``.

    Returns:
        Formatted Markdown report string.
    """
    counts = ledger.get("counts", {})
    stale_axes = ledger.get("stale_axes", [])
    ceiling_axes = ledger.get("ceiling_axes", [])
    axes = ledger.get("axes", [])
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
        "## Scoreboard (1 Metric Per Row)",
        "",
        "| Metric | Baseline | Best-Ever (HWM) | Latest | Ratchet Target | Stale | Status |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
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
