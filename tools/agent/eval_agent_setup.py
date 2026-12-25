#!/usr/bin/env python3
"""Validate, discover, render, score, and diff skill-local/rule-local agent evals.

Usage (repo root, project venv):
    python scripts/eval_agent_setup.py validate
    python scripts/eval_agent_setup.py validate --skill onset-evaluation
    python scripts/eval_agent_setup.py list-suites --format json
    python scripts/eval_agent_setup.py render-catalog --format json
    python scripts/eval_agent_setup.py score --skill onset-evaluation --predictions cand.json --baseline base.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any

from tools import common
from tools.agent import agent_eval_scoring, agent_eval_telemetry, agent_eval_validation

REPO = agent_eval_validation.REPO
RULES_DIR = agent_eval_validation.RULES_DIR
RULE_EVALS_DIR = agent_eval_validation.RULE_EVALS_DIR
SKILLS_DIR = agent_eval_validation.SKILLS_DIR
SCHEMA_VERSION = agent_eval_validation.SCHEMA_VERSION
FRONTMATTER_RE = common.FRONTMATTER_RE
FENCED_CODE_RE = agent_eval_validation.FENCED_CODE_RE
_parse_frontmatter = common.parse_frontmatter

load_live_catalog = agent_eval_validation.load_live_catalog
format_catalog_markdown = agent_eval_validation.format_catalog_markdown
load_always_on_rules_markdown = agent_eval_validation.load_always_on_rules_markdown
VALID_BEHAVIOR_EVAL_MODES = agent_eval_validation.VALID_BEHAVIOR_EVAL_MODES
load_json = agent_eval_validation.load_json
discover_suites = agent_eval_validation.discover_suites
load_merged_suite = agent_eval_validation.load_merged_suite
_validate_target_names = agent_eval_validation._validate_target_names
validate_local_suites = agent_eval_validation.validate_local_suites

_score_trigger_case = agent_eval_scoring._score_trigger_case
_score_behavior_case = agent_eval_scoring._score_behavior_case
score_predictions = agent_eval_scoring.score_predictions
diff_reports = agent_eval_scoring.diff_reports
format_report_markdown = agent_eval_scoring.format_report_markdown


def _cmd_render_catalog(args: argparse.Namespace) -> int:
    catalog = load_live_catalog()
    if args.format == "json":
        print(json.dumps(catalog, indent=2))
    else:
        print(format_catalog_markdown(catalog))
    return 0


def _cmd_list_suites(args: argparse.Namespace) -> int:
    paths = discover_suites(skill=args.skill, rule=args.rule)
    if args.format == "json":
        print(json.dumps([str(p) for p in paths], indent=2))
    else:
        for p in paths:
            print(p)
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    paths = discover_suites(skill=args.skill, rule=args.rule, suite_path=args.suite)
    check_all = bool(getattr(args, "require_coverage", False)) and not (
        args.skill or args.rule or args.suite
    )
    errors = validate_local_suites(paths, check_all_coverage=check_all)
    if errors:
        print(f"INVALID local eval suites ({len(errors)} errors):")
        for err in errors:
            print(f"  - {err}")
        return 1
    if not paths:
        print("OK - no local eval suites found (local-only, gitignored).")
        return 0
    merged = load_merged_suite(paths)
    n_trig = len(merged["trigger_cases"])
    n_beh = len(merged["behavior_cases"])
    print(
        f"OK - {len(paths)} local suite(s) valid "
        f"({n_trig} trigger cases, {n_beh} behavior cases)."
    )
    return 0


def _cmd_score(args: argparse.Namespace) -> int:
    paths = discover_suites(skill=args.skill, rule=args.rule, suite_path=args.suite)
    if not paths:
        print("No local eval suite files found to score against.")
        return 1
    errors = validate_local_suites(paths, check_all_coverage=False)
    if errors:
        print("Suite validation errors:")
        for err in errors:
            print(f"  - {err}")
        return 1

    merged_suite = load_merged_suite(paths)
    cand_preds = load_json(args.predictions)
    cand_report = score_predictions(merged_suite, cand_preds)

    base_report: dict[str, Any] | None = None
    diff: dict[str, Any] | None = None
    if args.baseline:
        base_preds = load_json(args.baseline)
        base_report = score_predictions(merged_suite, base_preds)
        diff = diff_reports(
            base_report,
            cand_report,
            token_tolerance_pct=float(args.token_tolerance_pct),
            duration_tolerance_pct=float(args.duration_tolerance_pct),
        )

    print(format_report_markdown(cand_report, diff=diff))

    if args.out:
        out_path = pathlib.Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {"report": cand_report}
        if diff is not None:
            payload["diff"] = diff
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if diff is not None and diff["regressed"]:
        return 1
    if (
        diff is not None
        and diff.get("efficiency", {}).get("regressed")
        and not args.allow_efficiency_regression
    ):
        worse = diff["efficiency"].get("worse", [])
        print(
            "ERROR: Efficiency regression detected on matched cases "
            f"(worse={worse}, improved=none). Metrics must stay the same or better "
            "(pass --allow-efficiency-regression only for intentional trade-offs)."
        )
        return 1
    if args.strict:
        trig_ev = cand_report["triggers"]["evaluated"]
        beh_ev = cand_report["behavior"]["evaluated"]
        trig_total = len(merged_suite.get("trigger_cases", []))
        beh_total = len(merged_suite.get("behavior_cases", []))
        total_ev = trig_ev + beh_ev
        if total_ev == 0:
            print("ERROR: --strict requires at least 1 evaluated case (got 0).")
            return 1
        if not args.allow_partial and (trig_ev < trig_total or beh_ev < beh_total):
            print(
                f"ERROR: --strict requires full suite coverage "
                f"(triggers {trig_ev}/{trig_total}, behavior {beh_ev}/{beh_total}); "
                f"pass --allow-partial only for intentional subsets."
            )
            return 1
        if not args.allow_missing_telemetry:
            n_tele = int(
                cand_report.get("telemetry", {}).get("cases_with_telemetry", 0)
            )
            if n_tele < total_ev:
                print(
                    f"ERROR: --strict requires full telemetry coverage "
                    f"({n_tele}/{total_ev} evaluated cases have telemetry); "
                    f"attach per-case telemetry via `attach-telemetry` or pass "
                    f"--allow-missing-telemetry only for legacy runs."
                )
                return 1
            if diff is not None and base_report is not None:
                matched_cases = int(diff.get("efficiency", {}).get("compared_cases", 0))
                base_ids = {
                    f"{layer}:{row['id']}"
                    for layer in ("triggers", "behavior")
                    for row in base_report[layer]["cases"]
                }
                cand_ids = {
                    f"{layer}:{row['id']}"
                    for layer in ("triggers", "behavior")
                    for row in cand_report[layer]["cases"]
                }
                common_eval = len(base_ids & cand_ids)
                if matched_cases < common_eval:
                    print(
                        f"ERROR: --strict with --baseline requires baseline telemetry "
                        f"on all matched cases ({matched_cases}/{common_eval}); "
                        f"pass --allow-missing-telemetry only for legacy baselines."
                    )
                    return 1
        if not args.allow_any_grader_model:
            beh_preds = cand_preds.get("behavior_predictions", {})
            top_grader = str(cand_preds.get("grader_model", "")).strip()
            top_effort = str(cand_preds.get("grader_effort", "")).strip()
            grader_violations: list[str] = []
            for case in merged_suite.get("behavior_cases", []):
                cid = case["id"]
                if not case.get("rubric") or cid not in beh_preds:
                    continue
                entry = beh_preds[cid]
                g_tele = entry.get("grader_telemetry") or {}
                resolved = (
                    str(g_tele.get("model", "")).strip()
                    or str(entry.get("graded_by", "")).strip()
                    or top_grader
                )
                if not resolved:
                    continue
                errs = agent_eval_telemetry.validate_grader_model(
                    resolved, effort=top_effort
                )
                if errs:
                    grader_violations.append(f"{cid}: {'; '.join(errs)}")
            if grader_violations:
                print(
                    "ERROR: Grader model policy violation against configs/agent_eval.json:"
                )
                for msg in grader_violations[:5]:
                    print(f"  - {msg}")
                if len(grader_violations) > 5:
                    print(f"  ... ({len(grader_violations) - 5} more)")
                return 1
        if (trig_ev and cand_report["triggers"]["passed"] < trig_ev) or (
            beh_ev and cand_report["behavior"]["passed"] < beh_ev
        ):
            return 1
    return 0


def _parse_case_map(
    map_path: str,
    case_args: list[str] | None,
    flag_name: str,
) -> tuple[dict[str, str], str]:
    """Parse ``--*-transcript-map`` and repeatable ``--*-case`` CLI arguments."""
    mapping: dict[str, str] = {}
    if map_path:
        raw_map = load_json(map_path)
        for key, val in raw_map.items():
            mapping[str(key)] = str(val)
    for item in case_args or []:
        if "=" not in item:
            return (
                {},
                f"ERROR: {flag_name} must be '<case_id>=<transcript_path_or_id>' (got {item!r})",
            )
        cid, ref = item.split("=", 1)
        mapping[cid.strip()] = ref.strip()
    return mapping, ""


def _cmd_attach_telemetry(args: argparse.Namespace) -> int:
    """Attach transcript-derived candidate/grader telemetry onto predictions JSON."""
    pred_path = pathlib.Path(args.predictions)
    predictions = load_json(pred_path)
    cand_map, err = _parse_case_map(args.transcript_map, args.case, "--case")
    if err:
        print(err)
        return 1
    grader_map, err = _parse_case_map(
        args.grader_transcript_map, args.grader_case, "--grader-case"
    )
    if err:
        print(err)
        return 1
    if not cand_map and not grader_map:
        print(
            "ERROR: provide --transcript-map/--case and/or --grader-transcript-map/--grader-case."
        )
        return 1

    brain_root = pathlib.Path(args.brain_root) if args.brain_root else None
    updated = 0
    if cand_map:
        updated += agent_eval_telemetry.attach_transcript_telemetry(
            predictions,
            cand_map,
            brain_root=brain_root,
            field="telemetry",
        )
    if grader_map:
        updated += agent_eval_telemetry.attach_transcript_telemetry(
            predictions,
            grader_map,
            brain_root=brain_root,
            field="grader_telemetry",
        )
    out_path = pathlib.Path(args.out) if args.out else pred_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(predictions, indent=2) + "\n", encoding="utf-8")
    print(f"OK - attached telemetry for {updated} case(s) -> {out_path}")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate, render, score, and diff local agent eval suites."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cat = sub.add_parser("render-catalog", help="Print live rules and skills.")
    p_cat.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Output format (default: markdown).",
    )

    p_list = sub.add_parser(
        "list-suites", help="List discovered skill-local and rule-local eval suites."
    )
    p_list.add_argument("--skill", default="", help="Filter to one skill name.")
    p_list.add_argument("--rule", default="", help="Filter to one rule name/stem.")
    p_list.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="Output format (default: text).",
    )

    p_val = sub.add_parser("validate", help="Validate local eval suites against disk.")
    p_val.add_argument("--skill", default="", help="Validate only one skill suite.")
    p_val.add_argument("--rule", default="", help="Validate only one rule suite.")
    p_val.add_argument("--suite", default="", help="Validate an explicit suite path.")
    p_val.add_argument(
        "--require-coverage",
        action="store_true",
        help="Require every live skill and model_decision rule to have a local suite.",
    )

    p_score = sub.add_parser("score", help="Score predictions and optional diff.")
    p_score.add_argument("--skill", default="", help="Score only one skill suite.")
    p_score.add_argument("--rule", default="", help="Score only one rule suite.")
    p_score.add_argument("--suite", default="", help="Score an explicit suite path.")
    p_score.add_argument(
        "--predictions",
        required=True,
        help="Path to candidate predictions JSON.",
    )
    p_score.add_argument(
        "--baseline",
        default="",
        help="Optional baseline predictions JSON for hill-climb diff.",
    )
    p_score.add_argument(
        "--out",
        default="",
        help="Optional output path for JSON report + diff.",
    )
    p_score.add_argument(
        "--strict",
        action="store_true",
        help="Return exit code 1 unless all suite cases are evaluated and pass.",
    )
    p_score.add_argument(
        "--allow-partial",
        action="store_true",
        help="With --strict, allow evaluating a subset of suite cases (still fails if 0 evaluated).",
    )
    p_score.add_argument(
        "--allow-missing-telemetry",
        action="store_true",
        help="With --strict, allow evaluated cases without per-case telemetry (legacy runs only).",
    )
    p_score.add_argument(
        "--allow-any-grader-model",
        action="store_true",
        help="With --strict, skip configs/agent_eval.json Pro-medium grader model verification.",
    )
    p_score.add_argument(
        "--allow-efficiency-regression",
        action="store_true",
        help="Allow Pareto-worse efficiency telemetry regressions when comparing against --baseline.",
    )
    p_score.add_argument(
        "--token-tolerance-pct",
        type=float,
        default=agent_eval_telemetry.DEFAULT_TOKEN_TOLERANCE_PCT,
        help="Relative tolerance (%%) for input/output token deltas (default: %(default)s).",
    )
    p_score.add_argument(
        "--duration-tolerance-pct",
        type=float,
        default=agent_eval_telemetry.DEFAULT_DURATION_TOLERANCE_PCT,
        help="Relative tolerance (%%) for duration_ms deltas (default: %(default)s).",
    )

    p_tele = sub.add_parser(
        "attach-telemetry",
        help="Extract turns/tokens/tool-calls/duration from transcript JSONLs into predictions JSON.",
    )
    p_tele.add_argument(
        "--predictions",
        required=True,
        help="Predictions JSON file to enrich with per-case telemetry.",
    )
    p_tele.add_argument(
        "--transcript-map",
        default="",
        help="JSON file mapping case_id (or layer:case_id) -> transcript path or conversation ID.",
    )
    p_tele.add_argument(
        "--case",
        action="append",
        default=[],
        help="Repeatable '<case_id>=<transcript_path_or_id>' candidate mapping.",
    )
    p_tele.add_argument(
        "--grader-transcript-map",
        default="",
        help="Optional JSON file mapping case_id -> grader transcript path or conversation ID.",
    )
    p_tele.add_argument(
        "--grader-case",
        action="append",
        default=[],
        help="Repeatable '<case_id>=<transcript_path_or_id>' grader mapping.",
    )
    p_tele.add_argument(
        "--brain-root",
        default="",
        help="Optional root directory for resolving conversation IDs.",
    )
    p_tele.add_argument(
        "--out",
        default="",
        help="Optional output path (defaults to updating --predictions in-place).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for agent-setup evaluation utilities.

    Args:
        argv: Optional CLI argument list.

    Returns:
        Process exit code.
    """
    args = _build_parser().parse_args(argv)
    if args.command == "render-catalog":
        return _cmd_render_catalog(args)
    if args.command == "list-suites":
        return _cmd_list_suites(args)
    if args.command == "validate":
        return _cmd_validate(args)
    if args.command == "attach-telemetry":
        return _cmd_attach_telemetry(args)
    return _cmd_score(args)


if __name__ == "__main__":
    raise SystemExit(main())
