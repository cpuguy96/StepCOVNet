"""Scoring, hill-climb diffing, and Markdown reporting for agent evals."""

from __future__ import annotations

import re
from typing import Any

from tools.agent import agent_eval_telemetry

SCHEMA_VERSION = 1
FENCED_CODE_RE = re.compile(r"```(?:[^\n]*)\n(.*?)```", re.DOTALL)


def _score_trigger_case(case: dict[str, Any], pred: dict[str, Any]) -> dict[str, Any]:
    exp_rules = set(case.get("expected_rules", []))
    opt_rules = set(case.get("optional_rules", []))
    forb_rules = set(case.get("forbidden_rules", []))
    exp_skills = set(case.get("expected_skills", []))
    opt_skills = set(case.get("optional_skills", []))
    forb_skills = set(case.get("forbidden_skills", []))

    pred_rules = set(pred.get("rules", []))
    pred_skills = set(pred.get("skills", []))

    tp_rules = sorted(exp_rules & pred_rules)
    fn_rules = sorted(exp_rules - pred_rules)
    fp_rules = sorted(pred_rules - (exp_rules | opt_rules))
    forb_hit_rules = sorted(forb_rules & pred_rules)

    tp_skills = sorted(exp_skills & pred_skills)
    fn_skills = sorted(exp_skills - pred_skills)
    fp_skills = sorted(pred_skills - (exp_skills | opt_skills))
    forb_hit_skills = sorted(forb_skills & pred_skills)

    passed = not fn_rules and not fp_rules and not fn_skills and not fp_skills
    is_negative = not exp_rules and not exp_skills
    return {
        "id": case["id"],
        "is_negative": is_negative,
        "passed": passed,
        "tp": len(tp_rules) + len(tp_skills),
        "fp": len(fp_rules) + len(fp_skills),
        "fn": len(fn_rules) + len(fn_skills),
        "tp_rules": tp_rules,
        "fn_rules": fn_rules,
        "fp_rules": fp_rules,
        "forbidden_hit_rules": forb_hit_rules,
        "tp_skills": tp_skills,
        "fn_skills": fn_skills,
        "fp_skills": fp_skills,
        "forbidden_hit_skills": forb_hit_skills,
    }


def _score_behavior_case(case: dict[str, Any], pred: dict[str, Any]) -> dict[str, Any]:
    response = str(pred.get("response", ""))
    commands = [str(c) for c in pred.get("commands", [])]
    commands_text = "\n".join(commands)
    code_blocks = FENCED_CODE_RE.findall(response)
    code_text = "\n".join(code_blocks + commands)
    combined = response + "\n" + commands_text
    combined_lower = combined.lower()

    failures: list[str] = []

    for group in case.get("must_contain_any", []):
        options = [str(opt) for opt in group]
        if not any(opt.lower() in combined_lower for opt in options):
            failures.append(f"missing any of {options}")

    for pat in case.get("must_contain_regex", []):
        if not re.search(str(pat), combined, re.IGNORECASE):
            failures.append(f"missing regex /{pat}/")

    for pat in case.get("must_not_contain_regex", []):
        if re.search(str(pat), combined, re.IGNORECASE):
            failures.append(f"matched forbidden regex /{pat}/")

    for pat in case.get("commands_not_contain_regex", []):
        if re.search(str(pat), commands_text, re.IGNORECASE):
            failures.append(f"command matched forbidden regex /{pat}/")

    for pat in case.get("code_not_contain_regex", []):
        if re.search(str(pat), code_text, re.IGNORECASE):
            failures.append(f"code matched forbidden regex /{pat}/")

    rubric = [str(item) for item in case.get("rubric", [])]
    raw_results = pred.get("rubric_results", [])
    by_criterion: dict[str, dict[str, Any]] = {}
    for entry in raw_results:
        if isinstance(entry, dict) and "criterion" in entry:
            key = str(entry["criterion"]).strip().lower()
            by_criterion[key] = entry

    rubric_passed = 0
    for idx, criterion in enumerate(rubric):
        match = by_criterion.get(criterion.strip().lower())
        if (
            match is None
            and idx < len(raw_results)
            and isinstance(raw_results[idx], dict)
        ):
            match = raw_results[idx]
        if match is None:
            failures.append(f"rubric missing result: {criterion}")
        elif not bool(match.get("passed", False)):
            reason = str(match.get("reason", "failed")).strip()
            failures.append(f"rubric failed ({criterion}): {reason}")
        else:
            rubric_passed += 1

    return {
        "id": case["id"],
        "target": case.get("target", ""),
        "eval_mode": str(case.get("eval_mode", "standard")),
        "passed": len(failures) == 0,
        "rubric_total": len(rubric),
        "rubric_passed": rubric_passed,
        "failures": failures,
    }


def score_predictions(
    suite: dict[str, Any], predictions: dict[str, Any]
) -> dict[str, Any]:
    """Score trigger and behavior predictions against a merged or local suite.

    Args:
        suite: Merged suite dictionary from ``load_merged_suite()``.
        predictions: Predictions payload from ``run_agent_eval.py`` or fixture.

    Returns:
        Structured report with summary metrics, per-target stats, and case rows.
    """
    trig_preds = predictions.get("trigger_predictions", {})
    beh_preds = predictions.get("behavior_predictions", {})
    case_telemetry: dict[str, dict[str, Any]] = {}

    trig_results: list[dict[str, Any]] = []
    total_tp = 0
    total_fp = 0
    total_fn = 0
    neg_total = 0
    neg_fp_cases = 0
    per_target: dict[str, dict[str, int]] = {}

    def _bump(name: str, key: str) -> None:
        bucket = per_target.setdefault(name, {"tp": 0, "fn": 0, "fp": 0})
        bucket[key] += 1

    for case in suite.get("trigger_cases", []):
        cid = case["id"]
        if cid not in trig_preds:
            continue
        pred_entry = trig_preds[cid]
        res = _score_trigger_case(case, pred_entry)
        tele = agent_eval_telemetry.normalize_telemetry(pred_entry.get("telemetry"))
        if tele:
            res["telemetry"] = tele
            case_telemetry[f"triggers:{cid}"] = tele
        trig_results.append(res)
        total_tp += res["tp"]
        total_fp += res["fp"]
        total_fn += res["fn"]
        if res["is_negative"]:
            neg_total += 1
            if res["fp"] > 0:
                neg_fp_cases += 1
        for name in res["tp_rules"] + res["tp_skills"]:
            _bump(name, "tp")
        for name in res["fn_rules"] + res["fn_skills"]:
            _bump(name, "fn")
        for name in res["fp_rules"] + res["fp_skills"]:
            _bump(name, "fp")

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 1.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 1.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    trig_passed = sum(1 for r in trig_results if r["passed"])
    trig_pass_rate = trig_passed / len(trig_results) if trig_results else 0.0
    neg_fp_rate = neg_fp_cases / neg_total if neg_total else 0.0

    beh_results: list[dict[str, Any]] = []
    for case in suite.get("behavior_cases", []):
        cid = case["id"]
        if cid not in beh_preds:
            continue
        pred_entry = beh_preds[cid]
        res = _score_behavior_case(case, pred_entry)
        tele = agent_eval_telemetry.normalize_telemetry(pred_entry.get("telemetry"))
        if tele:
            res["telemetry"] = tele
            case_telemetry[f"behavior:{cid}"] = tele
        beh_results.append(res)

    beh_passed = sum(1 for r in beh_results if r["passed"])
    beh_pass_rate = beh_passed / len(beh_results) if beh_results else 0.0
    blind_results = [r for r in beh_results if r.get("eval_mode") == "blind_pressure"]
    blind_passed = sum(1 for r in blind_results if r["passed"])
    blind_pass_rate = blind_passed / len(blind_results) if blind_results else 0.0
    telemetry_summary = agent_eval_telemetry.summarize_telemetry(case_telemetry)

    return {
        "schema_version": SCHEMA_VERSION,
        "tag": str(predictions.get("tag", "")),
        "model": str(predictions.get("model", "")),
        "triggers": {
            "evaluated": len(trig_results),
            "passed": trig_passed,
            "pass_rate": round(trig_pass_rate, 4),
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "negative_total": neg_total,
            "negative_fp_cases": neg_fp_cases,
            "negative_fp_rate": round(neg_fp_rate, 4),
            "per_target": dict(sorted(per_target.items())),
            "cases": trig_results,
        },
        "behavior": {
            "evaluated": len(beh_results),
            "passed": beh_passed,
            "pass_rate": round(beh_pass_rate, 4),
            "blind_evaluated": len(blind_results),
            "blind_passed": blind_passed,
            "blind_pass_rate": round(blind_pass_rate, 4),
            "cases": beh_results,
        },
        "telemetry": telemetry_summary,
    }


def diff_reports(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    token_tolerance_pct: float = agent_eval_telemetry.DEFAULT_TOKEN_TOLERANCE_PCT,
    duration_tolerance_pct: float = agent_eval_telemetry.DEFAULT_DURATION_TOLERANCE_PCT,
    duration_tolerance_ms: float = agent_eval_telemetry.DEFAULT_DURATION_TOLERANCE_MS,
) -> dict[str, Any]:
    """Compare baseline and candidate eval reports for TDD hill-climbing.

    Args:
        baseline: Baseline report produced by ``score_predictions()``.
        candidate: Candidate report produced by ``score_predictions()``.
        token_tolerance_pct: Relative tolerance (%) for token deltas.
        duration_tolerance_pct: Relative tolerance (%) for duration deltas.
        duration_tolerance_ms: Absolute floor tolerance (ms) for duration deltas.

    Returns:
        Diff dictionary with ``fixed``, ``regressed``, ``still_failing``,
        ``new_passed``, ``new_failed``, metric deltas in percentage points,
        and ``efficiency`` telemetry non-regression comparison.
    """
    base_cases: dict[str, tuple[str, bool]] = {}
    cand_cases: dict[str, tuple[str, bool]] = {}

    for layer in ("triggers", "behavior"):
        for row in baseline[layer]["cases"]:
            base_cases[row["id"]] = (layer, bool(row["passed"]))
        for row in candidate[layer]["cases"]:
            cand_cases[row["id"]] = (layer, bool(row["passed"]))

    fixed: list[str] = []
    regressed: list[str] = []
    still_failing: list[str] = []
    still_passing: list[str] = []
    new_passed: list[str] = []
    new_failed: list[str] = []

    for cid, (layer, passed_now) in sorted(cand_cases.items()):
        label = f"{layer}:{cid}"
        if cid not in base_cases:
            (new_passed if passed_now else new_failed).append(label)
            continue
        passed_before = base_cases[cid][1]
        if not passed_before and passed_now:
            fixed.append(label)
        elif passed_before and not passed_now:
            regressed.append(label)
        elif not passed_before and not passed_now:
            still_failing.append(label)
        else:
            still_passing.append(label)

    efficiency = agent_eval_telemetry.diff_telemetry(
        baseline.get("telemetry"),
        candidate.get("telemetry"),
        token_tolerance_pct=token_tolerance_pct,
        duration_tolerance_pct=duration_tolerance_pct,
        duration_tolerance_ms=duration_tolerance_ms,
    )

    return {
        "baseline_tag": baseline.get("tag", ""),
        "candidate_tag": candidate.get("tag", ""),
        "trigger_f1_delta_pp": round(
            (candidate["triggers"]["f1"] - baseline["triggers"]["f1"]) * 100.0, 2
        ),
        "trigger_pass_delta_pp": round(
            (candidate["triggers"]["pass_rate"] - baseline["triggers"]["pass_rate"])
            * 100.0,
            2,
        ),
        "behavior_pass_delta_pp": round(
            (candidate["behavior"]["pass_rate"] - baseline["behavior"]["pass_rate"])
            * 100.0,
            2,
        ),
        "fixed": fixed,
        "regressed": regressed,
        "still_failing": still_failing,
        "still_passing": still_passing,
        "new_passed": new_passed,
        "new_failed": new_failed,
        "efficiency": efficiency,
    }


def format_report_markdown(
    report: dict[str, Any], diff: dict[str, Any] | None = None
) -> str:
    """Format an eval report (and optional hill-climb diff) as markdown.

    Args:
        report: Candidate report dictionary.
        diff: Optional output from ``diff_reports()``.

    Returns:
        Markdown summary report string.
    """
    trig = report["triggers"]
    beh = report["behavior"]
    tag = report["tag"] or "(untagged)"
    lines = [
        f"# Agent setup eval — {tag}",
        "",
        "| Layer | Evaluated | Passed | Pass rate | Key metric |",
        "| ----- | --------- | ------ | --------- | ---------- |",
        (
            f"| Triggers (Layer 2) | {trig['evaluated']} | {trig['passed']} | "
            f"{trig['pass_rate'] * 100:.1f}% | F1 {trig['f1'] * 100:.1f}% "
            f"(P {trig['precision'] * 100:.1f}% / R {trig['recall'] * 100:.1f}%, "
            f"Neg-FP {trig['negative_fp_cases']}/{trig['negative_total']}) |"
        ),
        (
            f"| Behavior (Layer 3) | {beh['evaluated']} | {beh['passed']} | "
            f"{beh['pass_rate'] * 100:.1f}% | — |"
        ),
    ]
    if beh.get("blind_evaluated", 0) > 0:
        lines.append(
            f"| Blind pressure (Layer 3b) | {beh['blind_evaluated']} | "
            f"{beh['blind_passed']} | {beh['blind_pass_rate'] * 100:.1f}% | unprimed |"
        )
    lines.append("")

    failed_trig = [c for c in trig["cases"] if not c["passed"]]
    if failed_trig:
        lines.append("## Failed trigger cases")
        for c in failed_trig:
            lines.append(
                f"- `{c['id']}`: FN_rules={c['fn_rules']} FP_rules={c['fp_rules']} "
                f"FN_skills={c['fn_skills']} FP_skills={c['fp_skills']}"
            )
        lines.append("")

    failed_beh = [c for c in beh["cases"] if not c["passed"]]
    if failed_beh:
        lines.append("## Failed behavior cases")
        for c in failed_beh:
            joined = "; ".join(c["failures"])
            lines.append(f"- `{c['id']}` (`{c['target']}`): {joined}")
        lines.append("")

    if diff is not None:
        lines.extend(
            [
                f"## Hill-climb diff ({diff['baseline_tag'] or 'baseline'} → {diff['candidate_tag'] or 'candidate'})",
                "",
                (
                    f"- Trigger F1 delta: {diff['trigger_f1_delta_pp']:+.2f} pp | "
                    f"Trigger pass delta: {diff['trigger_pass_delta_pp']:+.2f} pp | "
                    f"Behavior pass delta: {diff['behavior_pass_delta_pp']:+.2f} pp"
                ),
                f"- FIXED (FAIL → PASS): {diff['fixed'] or 'none'}",
                f"- REGRESSED (PASS → FAIL): {diff['regressed'] or 'none'}",
                f"- STILL FAILING: {diff['still_failing'] or 'none'}",
                f"- NEW PASS: {diff['new_passed'] or 'none'} | NEW FAIL: {diff['new_failed'] or 'none'}",
                "",
            ]
        )

    lines.extend(
        agent_eval_telemetry.format_telemetry_markdown(
            report.get("telemetry"),
            diff.get("efficiency") if diff is not None else None,
        )
    )

    return "\n".join(lines)
