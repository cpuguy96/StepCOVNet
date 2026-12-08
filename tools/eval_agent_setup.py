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

from tools import agent_eval_scoring, agent_eval_validation, common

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

    diff: dict[str, Any] | None = None
    if args.baseline:
        base_preds = load_json(args.baseline)
        base_report = score_predictions(merged_suite, base_preds)
        diff = diff_reports(base_report, cand_report)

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
    if args.strict:
        trig_ev = cand_report["triggers"]["evaluated"]
        beh_ev = cand_report["behavior"]["evaluated"]
        trig_total = len(merged_suite.get("trigger_cases", []))
        beh_total = len(merged_suite.get("behavior_cases", []))
        if trig_ev + beh_ev == 0:
            print("ERROR: --strict requires at least 1 evaluated case (got 0).")
            return 1
        if not args.allow_partial and (trig_ev < trig_total or beh_ev < beh_total):
            print(
                f"ERROR: --strict requires full suite coverage "
                f"(triggers {trig_ev}/{trig_total}, behavior {beh_ev}/{beh_total}); "
                f"pass --allow-partial only for intentional subsets."
            )
            return 1
        if (trig_ev and cand_report["triggers"]["passed"] < trig_ev) or (
            beh_ev and cand_report["behavior"]["passed"] < beh_ev
        ):
            return 1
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
    return _cmd_score(args)


if __name__ == "__main__":
    raise SystemExit(main())
