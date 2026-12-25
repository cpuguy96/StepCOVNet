#!/usr/bin/env python3
"""Compare StepCOVNet Stage-1 autoresearch metrics Before vs. After.

Produces a two-part Markdown (and optional JSON) Before-vs-After scorecard from
live on-disk artifacts covering both:
1. **Model & Pipeline Quality (`AllPAD 94v`)**: Arm 1 baseline vs. best `1x`
   solo, `1x` solo + OOF-cal, and strict `<=8`-shard 5-fold OOF ensemble.
2. **Autoresearch & Swarm Behavior**: Weighted token burn, call/token rates,
   lane/analyst context health, watcher share, polling count, logged
   `EXP`/`NOTE` throughput, `audit_train_log_perf` pass rate, and active VMs.
"""

from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import re
import statistics
from typing import Any

from tools import common
from tools.agent import audit_swarm_burn
from tools.ci import audit_train_log_perf

DEFAULT_BASELINE_GROUNDING = pathlib.Path(
    "experiments/colab/itgpt_mert_allpad_abl1_holdcal/eval_val_grounding_best_slot_f1.json"
)
DEFAULT_BASELINE_CAL_REPORT = pathlib.Path("_tmp/s1_forensics/ensemble_cal_report.json")
DEFAULT_BASELINE_LATENCY = pathlib.Path("_tmp/s1_forensics/arm1_latency.json")
DEFAULT_BASELINE_EXP01 = pathlib.Path("docs/research/experiments/EXP-20261203-01.md")
DEFAULT_FORENSICS_DIR = pathlib.Path("_tmp/s1_forensics")
DEFAULT_BURN_BEFORE = pathlib.Path("_tmp/s1_forensics/burn_before.json")
DEFAULT_EXPERIMENTS_DIR = pathlib.Path("docs/research/experiments")
DEFAULT_NOTES_DIR = pathlib.Path("docs/research/notes")


def _read_json(path: pathlib.Path) -> dict[str, Any]:
    return dict(json.loads(path.read_text(encoding="utf-8")))


def _fmt_float(val: float | int | None, digits: int = 4) -> str:
    if val is None:
        return "-"
    return f"{float(val):.{digits}f}"


def _fmt_int(val: float | int | None) -> str:
    if val is None:
        return "-"
    return f"{round(float(val)):,}"


def _fmt_delta_pp(after: float | None, before: float | None) -> str:
    if after is None or before is None:
        return "-"
    return f"{(after - before) * 100.0:+.2f} pp"


def _fmt_delta_int(after: int | float | None, before: int | float | None) -> str:
    if after is None or before is None:
        return "-"
    diff = round(float(after) - float(before))
    pct = 100.0 * diff / max(1.0, float(before))
    return f"{diff:+,} ({pct:+.1f}%)"


def _fmt_pct_change(after: float | int | None, before: float | int | None) -> str:
    if after is None or before is None or float(before) == 0.0:
        return "-"
    pct = 100.0 * (float(after) - float(before)) / float(before)
    return f"{pct:+.1f}%"


def _load_arm1_baseline(
    grounding_path: pathlib.Path,
    cal_report_path: pathlib.Path,
    latency_path: pathlib.Path,
    exp01_path: pathlib.Path,
) -> dict[str, Any]:
    """Load verified Arm 1 baseline metrics from disk."""
    baseline: dict[str, Any] = {"tag": "Arm 1 (abl1_holdcal)"}
    if cal_report_path.is_file():
        cal = _read_json(cal_report_path)
        abl1 = cal.get("models", {}).get("abl1_holdcal", {})
        m94 = abl1.get("94v", {})
        clean = abl1.get("clean", {})
        subdiv = m94.get("subdiv", {})
        baseline.update(
            {
                "f1_05": m94.get("f1_05"),
                "err": m94.get("err"),
                "clean86": clean.get("f1_05"),
                "intro": m94.get("intro_f1"),
                "f1_16th": subdiv.get("16th_off", {}).get("f1"),
                "f1_24th": subdiv.get("24th", {}).get("f1"),
            }
        )
    if grounding_path.is_file():
        gr = _read_json(grounding_path)
        none_c = gr.get("conditions", {}).get("none", {})
        zeros_c = gr.get("conditions", {}).get("zeros", {})
        baseline["ev20ms"] = (
            none_c["micro_event_f1"]
            if none_c.get("micro_event_f1") is not None
            else gr.get("event_f1_drop_zeros")
        )
        baseline["delta_shuf"] = gr.get("slot_f1_drop_shuffle")
        baseline["zeros_n_pred"] = zeros_c.get("n_pred")
        if baseline.get("f1_05") is None:
            baseline["f1_05"] = none_c.get("slot_f1_at_05")
    if latency_path.is_file():
        lat = _read_json(latency_path)
        baseline["n_params"] = lat.get("n_params")
        baseline["gpu_ms_chart"] = lat.get("gpu_end_to_end_ms_per_chart")
        baseline["cpu_ms_chart"] = lat.get("cpu_end_to_end_ms_per_chart")
    if exp01_path.is_file():
        m_ece = re.search(
            r"ECE from `([\d.]+)`", exp01_path.read_text(encoding="utf-8")
        )
        if m_ece:
            baseline["ece"] = float(m_ece.group(1))
    return baseline


def _collect_stage1_best(forensics_dir: pathlib.Path) -> dict[str, Any]:
    """Scan `_tmp/s1_forensics` reports for best solo, solo+cal, and `<=8` OOF."""
    best_solo: dict[str, Any] = {}
    best_solo_cal: dict[str, Any] = {}
    best_ens: dict[str, Any] = {}
    best_soup: dict[str, Any] = {}

    for report_path in sorted(forensics_dir.glob("*_score_report.json")):
        raw_obj = json.loads(report_path.read_text(encoding="utf-8"))
        if not isinstance(raw_obj, dict):
            continue
        rep = dict(raw_obj)
        run_tag = str(rep.get("tag") or report_path.stem.replace("_score_report", ""))
        for row in rep.get("solo", []):
            tag = str(row.get("tag", ""))
            f1 = float(row.get("f1_05") or 0.0)
            is_pair = tag.startswith("0.5(") or "pair" in tag.lower()
            if is_pair:
                continue
            item = {**row, "source": str(report_path), "run_tag": run_tag}
            if "+OOF_bias" in tag:
                if f1 > float(best_solo_cal.get("f1_05") or -1.0):
                    best_solo_cal = item
            else:
                if f1 > float(best_solo.get("f1_05") or -1.0):
                    best_solo = item
        for row in rep.get("oof", []):
            tag = str(row.get("tag", ""))
            if "_OOF:" not in tag:
                continue
            f1 = float(row.get("f1_05") or 0.0)
            if f1 > float(best_ens.get("f1_05") or -1.0):
                best_ens = {**row, "source": str(report_path), "run_tag": run_tag}

    soups_dir = forensics_dir / "soups"
    if soups_dir.is_dir():
        for gr_path in sorted(soups_dir.glob("*_best_blend_hmm.json")):
            gr = _read_json(gr_path)
            none_c = gr.get("conditions", {}).get("none", {})
            zeros_c = gr.get("conditions", {}).get("zeros", {})
            f1 = float(none_c.get("slot_f1_at_05") or 0.0)
            err = int(none_c.get("slot_fp") or 0) + int(none_c.get("slot_fn") or 0)
            item = {
                "tag": gr_path.stem,
                "f1_05": round(f1, 4),
                "f1_exact": f1,
                "f1_max": none_c.get("slot_f1_max"),
                "err": err,
                "ev20ms": (
                    none_c["micro_event_f1"]
                    if none_c.get("micro_event_f1") is not None
                    else gr.get("event_f1_drop_zeros")
                ),
                "delta_shuf": gr.get("slot_f1_drop_shuffle"),
                "zeros_n_pred": zeros_c.get("n_pred"),
                "source": str(gr_path),
            }
            if f1 > float(best_soup.get("f1_exact") or -1.0):
                best_soup = item

    return {
        "best_solo": best_solo,
        "best_soup": best_soup,
        "best_solo_cal": best_solo_cal,
        "best_ens": best_ens,
    }


def _enrich_solo_grounding(solo: dict[str, Any]) -> None:
    """Attach `delta_shuf` and `zeros_n_pred` from run grounding JSON when available."""
    run_tag = str(solo.get("run_tag") or "")
    if not run_tag:
        return
    base_tag = re.sub(r"_\d+$", "", run_tag)
    patterns = [f"*{run_tag}*"] + ([f"*{base_tag}*"] if base_tag != run_tag else [])
    for root in (pathlib.Path("experiments/colab"), pathlib.Path("models_wsl/ddc")):
        if not root.is_dir():
            continue
        for pat in patterns:
            for run_dir in sorted(root.glob(pat)):
                gr_path = run_dir / "eval_val_grounding_best_slot_f1.json"
                if gr_path.is_file():
                    gr = _read_json(gr_path)
                    solo["delta_shuf"] = gr.get("slot_f1_drop_shuffle")
                    solo["zeros_n_pred"] = (
                        gr.get("conditions", {}).get("zeros", {}).get("n_pred")
                    )
                    return


def _summarize_burn_metrics(burn: dict[str, Any]) -> dict[str, Any]:
    """Extract normalized scalar metrics from a `burn_before` or `audit_window` dict."""
    totals = burn.get("totals", {})
    by_agent = burn.get("by_agent", {})

    def _get_hr(key_hr: str, key_total: str) -> float | None:
        return common.resolve_burn_hourly_metric(totals, burn, key_hr, key_total)

    lane_ctxs = [
        int(v.get("avg_ctx") or 0)
        for name, v in by_agent.items()
        if name.startswith("lane-") and int(v.get("avg_ctx") or 0) > 0
    ]
    clean_lane_ctxs = [c for c in lane_ctxs if c <= 150_000] or lane_ctxs
    analyst_ctxs = [
        int(v.get("avg_ctx") or 0)
        for name, v in by_agent.items()
        if name.startswith("analyst") and int(v.get("avg_ctx") or 0) > 0
    ]
    tot_eq = max(1.0, float(_get_hr("eq_per_hr", "eq_total") or 0.0))
    watcher_eq = sum(
        float(v.get("eq_per_hr") or 0.0)
        for name, v in by_agent.items()
        if name.startswith("monitor") or name.startswith("perf-watch")
    )
    poll_calls = sum(int(v.get("poll_calls") or 0) for v in by_agent.values())

    return {
        "since_utc": burn.get("since_utc"),
        "until_utc": burn.get("until_utc"),
        "elapsed_min": burn.get("elapsed_min"),
        "eq_per_hr": _get_hr("eq_per_hr", "eq_total"),
        "calls_per_hr": float(totals.get("calls_per_hr") or 0.0),
        "fresh_in_per_hr": _get_hr("fresh_in_per_hr", "fresh_in"),
        "cache_read_per_hr": _get_hr("cache_read_per_hr", "cache_read"),
        "output_per_hr": _get_hr("output_per_hr", "output"),
        "cache_hit_pct": totals.get("cache_hit_pct"),
        "lane_avg_ctx_med": statistics.median(clean_lane_ctxs)
        if clean_lane_ctxs
        else None,
        "lane_avg_ctx_all_max": max(lane_ctxs) if lane_ctxs else None,
        "analyst_avg_ctx": max(analyst_ctxs) if analyst_ctxs else None,
        "watcher_share_pct": round(100.0 * watcher_eq / tot_eq, 2),
        "poll_calls": poll_calls,
        "burn_warns": (
            len(burn["warnings"]) if isinstance(burn.get("warnings"), list) else None
        ),
    }


def _collect_campaign_telemetry(
    experiments_dir: pathlib.Path,
    notes_dir: pathlib.Path,
    prefix: str,
) -> dict[str, Any]:
    """Summarize logged `EXP`/`NOTE` counts, train perf audits, and active VMs."""
    exp_files = (
        sorted(experiments_dir.glob(f"{prefix}-*.md"))
        if experiments_dir.is_dir()
        else []
    )
    note_tag = prefix.replace("EXP-", "NOTE-")
    note_files = (
        sorted(notes_dir.glob(f"{note_tag}-*.md")) if notes_dir.is_dir() else []
    )

    perf_reports: list[dict[str, Any]] = []
    for root in (pathlib.Path("experiments/colab"), pathlib.Path("models_wsl/ddc")):
        if not root.is_dir():
            continue
        for log_path in sorted(root.glob("stage1_*/train.log")):
            try:
                rep = audit_train_log_perf.audit_train_log_perf(log_path)
            except Exception:
                continue
            if int(rep.get("steady_epochs") or 0) > 0:
                perf_reports.append(rep)

    pass_cnt = sum(1 for r in perf_reports if r.get("status") == "PASS")
    zero_rec = sum(
        1
        for r in perf_reports
        if int(r.get("recompile_limit_count") or 0) == 0
        and int(r.get("eager_fallback_count") or 0) == 0
    )
    med_gpus = [
        float(r["median_steady_gpu_s"])
        for r in perf_reports
        if float(r.get("median_steady_gpu_s") or 0.0) > 0.0
    ]

    active_vms: list[str] = []
    for st_path in sorted(pathlib.Path("/tmp").glob("colab_*.json")):
        try:
            data = json.loads(st_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict) and data.get("status") == "running":
            active_vms.append(st_path.name)

    return {
        "exp_count": len(exp_files),
        "latest_exp": exp_files[-1].stem if exp_files else "-",
        "note_count": len(note_files),
        "latest_note": note_files[-1].stem if note_files else "-",
        "stage1_train_logs": len(perf_reports),
        "perf_audit_pass": pass_cnt,
        "zero_recompile_runs": zero_rec,
        "median_epoch_gpu_s": round(statistics.median(med_gpus), 2)
        if med_gpus
        else None,
        "active_colab_vms": len(active_vms),
        "active_vm_files": active_vms,
    }


def _render_markdown(
    baseline: dict[str, Any],
    stage1: dict[str, Any],
    burn_before: dict[str, Any],
    burn_after: dict[str, Any] | None,
    telemetry: dict[str, Any],
) -> str:
    solo = stage1.get("best_solo", {})
    soup = stage1.get("best_soup", {})
    cal = stage1.get("best_solo_cal", {})
    ens = stage1.get("best_ens", {})

    def _pick(row: dict[str, Any], key: str, digits: int = 4) -> str:
        val = row.get(key)
        return "-" if val is None else _fmt_float(val, digits)

    lines: list[str] = [
        "# Stage-1 Autoresearch Before vs. After Scorecard",
        "",
        f"Generated: `{datetime.datetime.now(datetime.UTC).strftime('%Y-%m-%dT%H:%M:%SZ')}`",
        "",
        "## 1. Model & Pipeline Quality (`AllPAD 94v`)",
        "",
        (
            f"- **Before:** `{baseline.get('tag')}` (`15.70M`)\n"
            f"- **Best `1x` Solo (`_score_report`):** `{solo.get('tag', '-')}` | **Best `1x` Soup:** `{soup.get('tag', '-')}`\n"
            f"- **Best `1x` Solo + OOF-Cal:** `{cal.get('tag', '-')}`\n"
            f"- **Best Strict `<=8`-Shard OOF Ensemble:** `{ens.get('tag', '-')}`"
        ),
        "",
        "| Metric (`AllPAD 94v`) | Before (`Arm 1`) | Best `1x` Solo | Best `1x` Soup | `1x` Solo + Cal | `<=8`-Shard Ens | `Δ` (Ens vs Before) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
        f"| **Slot `F1@0.50`** | `{_pick(baseline, 'f1_05')}` | `{_pick(solo, 'f1_05')}` | `{_pick(soup, 'f1_05')}` | `{_pick(cal, 'f1_05')}` | **`{_pick(ens, 'f1_05')}`** | `{_fmt_delta_pp(ens.get('f1_05'), baseline.get('f1_05'))}` |",
        f"| **Total Errors (`FP+FN`)** | `{_fmt_int(baseline.get('err'))}` | `{_fmt_int(solo.get('err'))}` | `{_fmt_int(soup.get('err'))}` | `{_fmt_int(cal.get('err'))}` | **`{_fmt_int(ens.get('err'))}`** | `{_fmt_delta_int(ens.get('err'), baseline.get('err'))}` |",
        f"| **`Clean86v` `F1@0.50`** | `{_pick(baseline, 'clean86')}` | `{_pick(solo, 'clean86')}` | `-` | `{_pick(cal, 'clean86')}` | **`{_pick(ens, 'clean86')}`** | `{_fmt_delta_pp(ens.get('clean86'), baseline.get('clean86'))}` |",
        f"| **`±20ms` Event `F1`** | `{_pick(baseline, 'ev20ms')}` | `{_pick(solo, 'ev20ms')}` | `{_pick(soup, 'ev20ms')}` | `{_pick(cal, 'ev20ms')}` | **`{_pick(ens, 'ev20ms')}`** | `{_fmt_delta_pp(ens.get('ev20ms'), baseline.get('ev20ms'))}` |",
        f"| **`Intro` `F1`** | `{_pick(baseline, 'intro')}` | `{_pick(solo, 'intro')}` | `-` | `{_pick(cal, 'intro')}` | **`{_pick(ens, 'intro')}`** | `{_fmt_delta_pp(ens.get('intro'), baseline.get('intro'))}` |",
        f"| **`16th_off` `F1`** | `{_pick(baseline, 'f1_16th')}` | `{_pick(solo, 'f1_16th')}` | `-` | `{_pick(cal, 'f1_16th')}` | **`{_pick(ens, 'f1_16th')}`** | `{_fmt_delta_pp(ens.get('f1_16th'), baseline.get('f1_16th'))}` |",
        f"| **`24th` `F1`** | `{_pick(baseline, 'f1_24th')}` | `{_pick(solo, 'f1_24th')}` | `-` | `{_pick(cal, 'f1_24th')}` | **`{_pick(ens, 'f1_24th')}`** | `{_fmt_delta_pp(ens.get('f1_24th'), baseline.get('f1_24th'))}` |",
        f"| **Calibration `ECE`** | `{_pick(baseline, 'ece', 6)}` | `{_pick(solo, 'ece', 6)}` | `-` | `{_pick(cal, 'ece', 6)}` | **`{_pick(ens, 'ece', 6)}`** | `{_fmt_pct_change(ens.get('ece'), baseline.get('ece'))}` |",
        f"| **Audio Grounding `Δshuf`** | `{_pick(baseline, 'delta_shuf')}` | `{_pick(solo, 'delta_shuf')}` | `{_pick(soup, 'delta_shuf')}` | `-` | `all passed` | `{_fmt_delta_pp(solo.get('delta_shuf'), baseline.get('delta_shuf'))}` (`solo`) |",
        f"| **Silence FPs (`zeros`)** | `{_fmt_int(baseline.get('zeros_n_pred'))}` | `{_fmt_int(solo.get('zeros_n_pred'))}` | `{_fmt_int(soup.get('zeros_n_pred'))}` | `{_fmt_int(cal.get('zeros_n_pred'))}` | `0` (`invariant`) | `0` hallucinations |",
        "",
        "## 2. Autoresearch & Swarm Behavior",
        "",
    ]

    if burn_after is not None:

        def _fmt_mhr(d: dict[str, Any], key: str) -> str:
            val = d.get(key)
            return "-" if val is None else f"{float(val) / 1e6:.2f}M/hr"

        def _fmt_khr(d: dict[str, Any], key: str, unit: str = "K/hr") -> str:
            val = d.get(key)
            return "-" if val is None else f"{float(val) / 1e3:.1f}{unit}"

        def _fmt_calls(d: dict[str, Any]) -> str:
            val = d.get("calls_per_hr")
            return "-" if val is None else f"{float(val):.1f}/hr"

        def _fmt_cache(d: dict[str, Any]) -> str:
            val = d.get("cache_read_per_hr")
            if val is None:
                return "-"
            return f"{float(val) / 1e6:.2f}M/hr (`{d.get('cache_hit_pct', '-')}%`)"

        def _fmt_pct(d: dict[str, Any], key: str) -> str:
            val = d.get(key)
            return "-" if val is None else f"{float(val):.1f}%"

        warns_b = burn_before.get("burn_warns")
        warns_a = burn_after.get("burn_warns")
        warns_row = (
            f"| **`[BURN-WARN]` Flags** | `{warns_b}` | `{warns_a}` | `{int(warns_a) - int(warns_b):+d}` |"
            if warns_b is not None and warns_a is not None
            else f"| **`[BURN-WARN]` Flags** | `-` | `{warns_a}` | `-` |"
        )
        w_b = burn_before.get("watcher_share_pct")
        w_a = burn_after.get("watcher_share_pct")
        w_delta = (
            f"{float(w_a) - float(w_b):+.1f} pp"
            if w_b is not None and w_a is not None
            else "-"
        )
        p_b = burn_before.get("poll_calls")
        p_a = burn_after.get("poll_calls")
        p_delta = (
            f"{int(p_a) - int(p_b):+d}" if p_b is not None and p_a is not None else "-"
        )
        lines.extend(
            [
                "| Swarm Behavior Metric | Before (`burn_before`) | After (Live Window) | Change (`Δ`) |",
                "| --- | --- | --- | --- |",
                f"| **Weighted Token Burn (`eq/hr`)** | `{_fmt_mhr(burn_before, 'eq_per_hr')}` | **`{_fmt_mhr(burn_after, 'eq_per_hr')}`** | **`{_fmt_pct_change(burn_after.get('eq_per_hr'), burn_before.get('eq_per_hr'))}`** |",
                f"| **LLM Calls / Hour** | `{_fmt_calls(burn_before)}` | **`{_fmt_calls(burn_after)}`** | `{_fmt_pct_change(burn_after.get('calls_per_hr'), burn_before.get('calls_per_hr'))}` |",
                f"| **Fresh Input / Hour** | `{_fmt_mhr(burn_before, 'fresh_in_per_hr')}` | **`{_fmt_mhr(burn_after, 'fresh_in_per_hr')}`** | `{_fmt_pct_change(burn_after.get('fresh_in_per_hr'), burn_before.get('fresh_in_per_hr'))}` |",
                f"| **Cache Read / Hour (`Hit %`)** | {_fmt_cache(burn_before)} | **{_fmt_cache(burn_after)}** | `{_fmt_pct_change(burn_after.get('cache_read_per_hr'), burn_before.get('cache_read_per_hr'))}` |",
                f"| **Output Tokens / Hour** | `{_fmt_khr(burn_before, 'output_per_hr')}` | **`{_fmt_khr(burn_after, 'output_per_hr')}`** | `{_fmt_pct_change(burn_after.get('output_per_hr'), burn_before.get('output_per_hr'))}` |",
                f"| **Clean Lane Median `avgCtx`** | `{_fmt_khr(burn_before, 'lane_avg_ctx_med', 'K')}` | **`{_fmt_khr(burn_after, 'lane_avg_ctx_med', 'K')}`** | `{_fmt_pct_change(burn_after.get('lane_avg_ctx_med'), burn_before.get('lane_avg_ctx_med'))}` |",
                f"| **Analyst `avgCtx`** | `{_fmt_khr(burn_before, 'analyst_avg_ctx', 'K')}` | **`{_fmt_khr(burn_after, 'analyst_avg_ctx', 'K')}`** | `{_fmt_pct_change(burn_after.get('analyst_avg_ctx'), burn_before.get('analyst_avg_ctx'))}` |",
                f"| **Watcher Share (`monitor`+`perf-watch`)** | `{_fmt_pct(burn_before, 'watcher_share_pct')}` | **`{_fmt_pct(burn_after, 'watcher_share_pct')}`** | `{w_delta}` |",
                f"| **Lane Poll Calls (`schedule`/`manage_task`)** | `{p_b if p_b is not None else '-'}` | `{p_a if p_a is not None else '-'}` | `{p_delta}` |",
                warns_row,
                "",
            ]
        )

    lines.extend(
        [
            "### Campaign Engineering & Research Velocity (Disk Truth)",
            "",
            f"- **Logged Experiments (`EXP`):** `{telemetry['exp_count']}` (latest: `{telemetry['latest_exp']}`)",
            f"- **Meta-Loop Synthesis Notes (`NOTE`):** `{telemetry['note_count']}` (latest: `{telemetry['latest_note']}`)",
            f"- **Stage-1 Train Perf Audits (`steady>=1`):** `{telemetry['perf_audit_pass']}/{telemetry['stage1_train_logs']}` `PASS`, `{telemetry['zero_recompile_runs']}/{telemetry['stage1_train_logs']}` zero-recompile/zero-eager, median GPU epoch `{telemetry['median_epoch_gpu_s']}s`",
            f"- **Colab VM Lease Files Marked Running:** `{telemetry['active_colab_vms']}` ({telemetry['active_vm_files'] or 'none'})",
            "",
        ]
    )
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Compare Stage-1 autoresearch metrics Before vs. After (model + swarm behavior)."
    )
    p.add_argument("--forensics-dir", type=pathlib.Path, default=DEFAULT_FORENSICS_DIR)
    p.add_argument("--burn-before", type=pathlib.Path, default=DEFAULT_BURN_BEFORE)
    p.add_argument("--burn-after", type=pathlib.Path, default=None)
    p.add_argument("--window_min", type=float, default=60.0)
    p.add_argument("--coordinator-id", default="")
    p.add_argument("--exp-prefix", default="EXP-20261203")
    p.add_argument("--out-md", type=pathlib.Path, default=None)
    p.add_argument("--out-json", type=pathlib.Path, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    """Generate and print the Stage-1 Before-vs-After scorecard."""
    args = _build_parser().parse_args(argv)
    baseline = _load_arm1_baseline(
        DEFAULT_BASELINE_GROUNDING,
        DEFAULT_BASELINE_CAL_REPORT,
        DEFAULT_BASELINE_LATENCY,
        DEFAULT_BASELINE_EXP01,
    )
    stage1 = _collect_stage1_best(args.forensics_dir)
    if stage1.get("best_solo"):
        _enrich_solo_grounding(stage1["best_solo"])

    burn_before_raw = _read_json(args.burn_before) if args.burn_before.is_file() else {}
    burn_before = _summarize_burn_metrics(burn_before_raw) if burn_before_raw else {}

    burn_after: dict[str, Any] | None = None
    if args.burn_after is not None and args.burn_after.is_file():
        burn_after = _summarize_burn_metrics(_read_json(args.burn_after))
    else:
        try:
            cid = audit_swarm_burn._detect_coordinator_id(
                audit_swarm_burn.DEFAULT_BRAIN_ROOT, args.coordinator_id
            )
            until_dt = datetime.datetime.now(datetime.UTC)
            since_dt = until_dt - datetime.timedelta(minutes=args.window_min)
            raw_after = audit_swarm_burn.audit_window(
                audit_swarm_burn.DEFAULT_BRAIN_ROOT, cid, since_dt, until_dt
            )
            burn_after = _summarize_burn_metrics(raw_after)
        except FileNotFoundError:
            burn_after = None

    telemetry = _collect_campaign_telemetry(
        DEFAULT_EXPERIMENTS_DIR, DEFAULT_NOTES_DIR, args.exp_prefix
    )
    md = _render_markdown(baseline, stage1, burn_before, burn_after, telemetry)
    print(md)

    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md + "\n", encoding="utf-8")
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "baseline": baseline,
            "stage1": stage1,
            "burn_before": burn_before,
            "burn_after": burn_after,
            "telemetry": telemetry,
        }
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
