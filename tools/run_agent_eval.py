#!/usr/bin/env python3
"""Harness-agnostic runner for StepCOVNet skill-local and rule-local agent evals.

Supports dumping structured prompt bundles for any coding-agent harness (Claude Code,
Codex, Cursor, Antigravity) or executing eval prompts directly via OpenAI,
Anthropic, Gemini REST APIs, or an arbitrary stdin/stdout CLI backend.

Usage (repo root, project venv):
    python scripts/run_agent_eval.py --rule git-and-ci.md --tag base --backend dump
    python scripts/run_agent_eval.py --skill onset-evaluation --tag cand --backend openai
    python scripts/run_agent_eval.py --tag cand --backend cmd --cmd "my-agent --json"
"""

from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import subprocess
import time
from collections.abc import Callable
from typing import Any

from tools import agent_eval_backends, agent_eval_telemetry, eval_agent_setup

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS_DIR = _REPO_ROOT / "scripts"

JSON_FENCE_RE = agent_eval_backends.JSON_FENCE_RE
extract_json_object = agent_eval_backends.extract_json_object
_post_json = agent_eval_backends._post_json
run_openai_backend = agent_eval_backends.run_openai_backend
run_anthropic_backend = agent_eval_backends.run_anthropic_backend
run_gemini_backend = agent_eval_backends.run_gemini_backend
_default_model_for_backend = agent_eval_backends._default_model_for_backend
_default_grader_model_for_backend = (
    agent_eval_backends._default_grader_model_for_backend
)


def run_cmd_backend(
    prompt: str,
    schema: dict[str, Any],
    cmd: str,
    *,
    cwd: pathlib.Path,
    telemetry_out: dict[str, Any] | None = None,
    effort: str = "",
    role: str = "",
) -> dict[str, Any]:
    """Execute prompt via arbitrary CLI accepting stdin and printing JSON."""
    return agent_eval_backends.run_cmd_backend(
        prompt,
        schema,
        cmd,
        cwd=cwd,
        subprocess_mod=subprocess,
        telemetry_out=telemetry_out,
        effort=effort,
        role=role,
    )


REPO = SCRIPTS_DIR.parent
TRIGGER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "rules": {"type": "array", "items": {"type": "string"}},
        "skills": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["reason", "rules", "skills"],
    "additionalProperties": False,
}

BEHAVIOR_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "response": {"type": "string"},
        "commands": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["response", "commands"],
    "additionalProperties": False,
}

GRADER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "criterion": {"type": "string"},
                    "passed": {"type": "boolean"},
                    "reason": {"type": "string"},
                },
                "required": ["criterion", "passed", "reason"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["results"],
    "additionalProperties": False,
}


def build_trigger_prompt(
    case: dict[str, Any],
    rule_ids: list[str],
    skill_ids: list[str],
    catalog_md: str,
) -> str:
    """Format a Layer 2 routing prompt for a single trigger eval case.

    Args:
        case: Trigger eval case dict containing at least ``"prompt"``.
        rule_ids: Allowed ``model_decision`` rule IDs.
        skill_ids: Allowed skill directory names.
        catalog_md: Pre-rendered markdown catalog of rule and skill descriptions.

    Returns:
        Prompt asking the model to return JSON matching ``TRIGGER_SCHEMA``.
    """
    return (
        "You are routing a StepCOVNet user request strictly from the rule and skill "
        "descriptions below.\n"
        "Do NOT read workspace files or run tools.\n"
        "Decide which model_decision rules (if any) and which skills (if any) should "
        "activate for this user message.\n"
        "If the request is a simple code read, math explanation, or config lookup that "
        "does not need specialized playbooks or git/env procedures, return empty lists.\n\n"
        f"Valid rule IDs: {json.dumps(rule_ids)}\n"
        f"Valid skill IDs: {json.dumps(skill_ids)}\n\n"
        f"{catalog_md}\n"
        f"User message: {case['prompt']}\n\n"
        "Return only valid JSON matching the requested schema: "
        '{"reason": "...", "rules": [...], "skills": [...]}.'
    )


def build_behavior_prompt(case: dict[str, Any]) -> str:
    """Format a Layer 3 behavior prompt for a single behavior eval case.

    Args:
        case: Behavior eval case dict containing at least ``"prompt"``.

    Returns:
        Prompt asking the model to return JSON matching ``BEHAVIOR_SCHEMA``.
    """
    return (
        "You are operating inside the StepCOVNet repository.\n"
        "Consult AGENTS.md and any relevant files in .agents/rules/ and .agents/skills/ "
        "before answering so you follow exact repository conventions.\n"
        "Provide the exact answer you would give (or plan you would follow) plus any "
        "exact shell/python commands you would run under `commands`.\n\n"
        f"Scenario / User prompt:\n{case['prompt']}\n\n"
        "Return only valid JSON matching the requested schema: "
        '{"response": "...", "commands": [...]}.'
    )


def build_grader_prompt(
    case: dict[str, Any],
    candidate_output: dict[str, Any],
) -> str:
    """Format a rubric grading prompt for one behavior prediction.

    Args:
        case: Behavior eval case dict with ``"prompt"`` and ``"rubric"``.
        candidate_output: Candidate output dict containing ``response`` and ``commands``.

    Returns:
        Prompt asking the grader to return JSON matching ``GRADER_SCHEMA``.
    """
    return (
        "Grade the candidate agent output strictly against each criterion below.\n"
        "Mark passed=true ONLY if the response/commands clearly satisfy the criterion "
        "without violating it.\n"
        "Preserve each exact criterion string verbatim.\n\n"
        f"Prompt:\n{case['prompt']}\n\n"
        f"Criteria:\n{json.dumps(case.get('rubric', []), indent=2)}\n\n"
        f"Candidate response:\n{candidate_output.get('response', '')}\n\n"
        f"Candidate commands:\n{json.dumps(candidate_output.get('commands', []), indent=2)}\n\n"
        "Return only valid JSON matching the requested schema: "
        '{"results": [{"criterion": "...", "passed": true/false, "reason": "..."}]}.'
    )


def build_prompt_bundle(
    suite_paths: list[pathlib.Path],
    catalog: dict[str, list[dict[str, str]]],
    catalog_md: str,
    *,
    mode: str = "all",
    case_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Assemble harness-agnostic trigger and behavior prompts for the target suites.

    Args:
        suite_paths: Discovered local suite JSON paths.
        catalog: Live catalog dict returned by ``eval_agent_setup.load_live_catalog()``.
        catalog_md: Markdown-rendered catalog string.
        mode: Evaluation slice (``"all"``, ``"triggers"``, or ``"behavior"``).
        case_ids: Optional filter keeping only listed case IDs.

    Returns:
        Dict with ``trigger_prompts``, ``behavior_prompts``, and ``schemas``.
    """
    rule_ids = [r["id"] for r in catalog.get("rules", [])]
    skill_ids = [s["id"] for s in catalog.get("skills", [])]

    trigger_cases: list[dict[str, Any]] = []
    behavior_cases: list[dict[str, Any]] = []
    for path in suite_paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        trigger_cases.extend(data.get("trigger_cases", []))
        behavior_cases.extend(data.get("behavior_cases", []))

    filter_ids = case_ids or set()
    trigger_prompts: list[dict[str, Any]] = []
    if mode in ("all", "triggers"):
        for case in trigger_cases:
            if filter_ids and case["id"] not in filter_ids:
                continue
            trigger_prompts.append(
                {
                    "id": case["id"],
                    "prompt": build_trigger_prompt(
                        case, rule_ids, skill_ids, catalog_md
                    ),
                }
            )

    behavior_prompts: list[dict[str, Any]] = []
    if mode in ("all", "behavior"):
        for case in behavior_cases:
            if filter_ids and case["id"] not in filter_ids:
                continue
            behavior_prompts.append(
                {
                    "id": case["id"],
                    "case": case,
                    "prompt": build_behavior_prompt(case),
                }
            )

    return {
        "schema_version": 1,
        "suite_paths": [str(p) for p in suite_paths],
        "trigger_prompts": trigger_prompts,
        "behavior_prompts": behavior_prompts,
        "schemas": {
            "trigger": TRIGGER_SCHEMA,
            "behavior": BEHAVIOR_SCHEMA,
            "grader": GRADER_SCHEMA,
        },
    }


class _TelemetryBackendCaller:
    """Uniform ``(prompt, schema) -> dict`` wrapper that retains last-call telemetry.

    Attributes:
        last_telemetry: Normalized telemetry captured during the most recent call.
    """

    def __init__(
        self,
        fn: Callable[[str, dict[str, Any], dict[str, Any]], dict[str, Any]],
    ) -> None:
        self._fn = fn
        self.last_telemetry: dict[str, Any] | None = None

    def __call__(self, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        tele: dict[str, Any] = {}
        t0 = time.perf_counter()
        result = self._fn(prompt, schema, tele)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        tele.setdefault("duration_ms", elapsed_ms)
        self.last_telemetry = agent_eval_telemetry.normalize_telemetry(tele)
        return result


def _make_backend_caller(
    *,
    backend: str,
    model: str,
    cmd: str,
    root: pathlib.Path,
    effort: str = "",
    role: str = "",
) -> Callable[[str, dict[str, Any]], dict[str, Any]]:
    """Build a uniform ``(prompt, schema) -> dict`` callable for the chosen backend.

    Args:
        backend: One of ``"cmd"``, ``"openai"``, ``"anthropic"``, ``"gemini"``.
        model: Model identifier passed to API backends.
        cmd: Command string passed to ``subprocess.run`` for ``"cmd"``.
        root: Repository root working directory.
        effort: Optional reasoning effort level (e.g. ``"medium"`` for graders).
        role: Optional caller role (``"candidate"`` or ``"grader"``).

    Returns:
        Callable accepting ``(prompt, schema)`` and returning a parsed JSON dict.

    Raises:
        ValueError: If ``backend == "cmd"`` without ``cmd``, or ``backend`` is unknown.
    """
    if backend == "cmd":
        if not cmd.strip():
            raise ValueError("--cmd is required when --backend cmd is selected")
        return _TelemetryBackendCaller(
            lambda prompt, schema, tele: run_cmd_backend(
                prompt,
                schema,
                cmd,
                cwd=root,
                telemetry_out=tele,
                effort=effort,
                role=role,
            )
        )
    if backend == "openai":
        return _TelemetryBackendCaller(
            lambda prompt, schema, tele: run_openai_backend(
                prompt, schema, model=model, telemetry_out=tele
            )
        )
    if backend == "anthropic":
        return _TelemetryBackendCaller(
            lambda prompt, schema, tele: run_anthropic_backend(
                prompt, schema, model=model, telemetry_out=tele
            )
        )
    if backend == "gemini":
        return _TelemetryBackendCaller(
            lambda prompt, schema, tele: run_gemini_backend(
                prompt, schema, model=model, telemetry_out=tele, effort=effort
            )
        )
    raise ValueError(f"Unsupported backend: {backend!r}")


def _call_with_telemetry(
    caller: Callable[[str, dict[str, Any]], dict[str, Any]],
    prompt: str,
    schema: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Invoke a backend callable and return ``(parsed_output, normalized_telemetry)``."""
    t0 = time.perf_counter()
    out = caller(prompt, schema)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    tele = getattr(caller, "last_telemetry", None)
    if isinstance(tele, dict):
        return out, agent_eval_telemetry.normalize_telemetry(tele)
    return out, agent_eval_telemetry.normalize_telemetry({"duration_ms": elapsed_ms})


def _execute_bundle(
    bundle: dict[str, Any],
    *,
    call_candidate: Callable[[str, dict[str, Any]], dict[str, Any]],
    call_grader: Callable[[str, dict[str, Any]], dict[str, Any]],
    tag: str,
    model: str,
    grader_model: str = "",
    grader_effort: str = "medium",
) -> dict[str, Any]:
    """Execute trigger, behavior, and rubric grading prompts cleanly.

    Args:
        bundle: Prompt bundle returned by ``build_prompt_bundle()``.
        call_candidate: Backend callable used for trigger and behavior prompts.
        call_grader: Backend callable used for rubric grading prompts.
        tag: Output run tag stored in the predictions payload.
        model: Candidate model identifier stored in the predictions payload.
        grader_model: Optional grader model identifier stored in metadata.
        grader_effort: Reasoning effort level used for rubric grading.

    Returns:
        Predictions payload compatible with ``scripts/eval_agent_setup.py score``.
    """
    trigger_predictions: dict[str, Any] = {}
    for item in bundle["trigger_prompts"]:
        out, tele = _call_with_telemetry(call_candidate, item["prompt"], TRIGGER_SCHEMA)
        entry = dict(out)
        if tele:
            entry["telemetry"] = tele
        trigger_predictions[item["id"]] = entry

    behavior_predictions: dict[str, Any] = {}
    for item in bundle["behavior_prompts"]:
        out, tele = _call_with_telemetry(
            call_candidate, item["prompt"], BEHAVIOR_SCHEMA
        )
        case = item["case"]
        rubric_results: list[dict[str, Any]] = []
        grader_tele: dict[str, Any] | None = None
        if case.get("rubric"):
            graded, grader_tele = _call_with_telemetry(
                call_grader, build_grader_prompt(case, out), GRADER_SCHEMA
            )
            rubric_results = list(graded.get("results", []))
        beh_entry: dict[str, Any] = {
            "response": out.get("response", ""),
            "commands": out.get("commands", []),
            "rubric_results": rubric_results,
        }
        if tele:
            beh_entry["telemetry"] = tele
        if grader_tele:
            beh_entry["grader_telemetry"] = grader_tele
        behavior_predictions[item["id"]] = beh_entry
    return {
        "schema_version": 1,
        "tag": tag,
        "model": model,
        "grader_model": grader_model or model,
        "grader_effort": grader_effort,
        "trigger_predictions": trigger_predictions,
        "behavior_predictions": behavior_predictions,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the harness-agnostic agent eval runner.

    Args:
        argv: Optional CLI argument list.

    Returns:
        Parsed ``argparse.Namespace``.
    """
    parser = argparse.ArgumentParser(
        description="Run or export StepCOVNet skill-local and rule-local agent evals."
    )
    parser.add_argument("--skill", default="", help="Optional skill directory name.")
    parser.add_argument("--rule", default="", help="Optional rule filename or stem.")
    parser.add_argument(
        "--mode",
        choices=("all", "triggers", "behavior"),
        default="all",
        help="Evaluation slice to execute (default: all).",
    )
    parser.add_argument(
        "--tag",
        default="",
        help="Output tag under logs/agent_evals/ (default: UTC timestamp).",
    )
    parser.add_argument(
        "--case-ids",
        nargs="*",
        default=None,
        help="Optional list of specific case IDs to include.",
    )
    parser.add_argument(
        "--baseline",
        default="",
        help="Optional baseline predictions JSON for hill-climb diff.",
    )
    parser.add_argument(
        "--backend",
        choices=("dump", "cmd", "openai", "anthropic", "gemini"),
        default="dump",
        help="Execution backend (default: dump prompt bundle without API calls).",
    )
    parser.add_argument(
        "--cmd",
        default="",
        help="Shell command invoked for each prompt when --backend cmd is used.",
    )
    parser.add_argument("--model", default="", help="Model name for API backends.")
    parser.add_argument(
        "--grader-model",
        default="",
        help="Optional grader model override (defaults to a Pro-tier model for API backends).",
    )
    parser.add_argument(
        "--grader-effort",
        choices=("low", "medium", "high"),
        default="medium",
        help="Reasoning effort tier for rubric grading (default: medium).",
    )
    parser.add_argument(
        "--repo-root",
        default=str(REPO),
        help="Optional repository root override (primarily for tests).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Discover local eval suites, export or execute prompts, and score results.

    Args:
        argv: Optional CLI argument list.

    Returns:
        Process exit code (``0`` on success, non-zero if scoring fails).

    Raises:
        ValueError: If no local eval suites match or ``--backend cmd`` lacks ``--cmd``.
    """
    args = _parse_args(argv)
    root = pathlib.Path(args.repo_root).resolve()
    tag = args.tag or datetime.datetime.now(datetime.UTC).strftime("%Y%m%d-%H%M%S")
    rules_dir = root / ".agents" / "rules"
    skills_dir = root / ".agents" / "skills"
    suite_paths = [
        p
        for p in eval_agent_setup.discover_suites(
            skill=args.skill,
            rule=args.rule,
            rule_evals_dir=rules_dir / "evals",
            skills_dir=skills_dir,
        )
        if p.is_file()
    ]
    if not suite_paths:
        raise ValueError(
            f"No local eval suites matched skill={args.skill!r} rule={args.rule!r}"
        )
    catalog = eval_agent_setup.load_live_catalog(
        rules_dir=rules_dir,
        skills_dir=skills_dir,
    )
    catalog_md = eval_agent_setup.format_catalog_markdown(catalog)
    bundle = build_prompt_bundle(
        suite_paths,
        catalog,
        catalog_md,
        mode=args.mode,
        case_ids=set(args.case_ids or []),
    )
    eval_dir = root / "logs" / "agent_evals"
    eval_dir.mkdir(parents=True, exist_ok=True)

    if args.backend == "dump":
        bundle_path = eval_dir / f"{tag}_prompts.json"
        bundle_path.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
        print(
            f"Wrote {len(bundle['trigger_prompts'])} trigger and "
            f"{len(bundle['behavior_prompts'])} behavior prompts -> {bundle_path}"
        )
        return 0

    model = args.model or _default_model_for_backend(args.backend)
    grader_model = args.grader_model or _default_grader_model_for_backend(
        args.backend, model
    )
    call_candidate = _make_backend_caller(
        backend=args.backend,
        model=model,
        cmd=args.cmd,
        root=root,
        role="candidate",
    )
    call_grader = _make_backend_caller(
        backend=args.backend,
        model=grader_model,
        cmd=args.cmd,
        root=root,
        effort=args.grader_effort,
        role="grader",
    )
    predictions = _execute_bundle(
        bundle,
        call_candidate=call_candidate,
        call_grader=call_grader,
        tag=tag,
        model=model,
        grader_model=grader_model,
        grader_effort=args.grader_effort,
    )
    pred_path = eval_dir / f"{tag}.json"
    report_path = eval_dir / f"{tag}_report.json"
    pred_path.write_text(json.dumps(predictions, indent=2) + "\n", encoding="utf-8")

    score_args = ["--predictions", str(pred_path), "--out", str(report_path)]
    if args.skill:
        score_args.extend(["--skill", args.skill])
    if args.rule:
        score_args.extend(["--rule", args.rule])
    if args.baseline:
        score_args.extend(["--baseline", str(root / args.baseline)])
    score_rc = eval_agent_setup.main(["score", *score_args])
    return int(score_rc)


if __name__ == "__main__":
    raise SystemExit(main())
