"""Prompt schemas and builders for StepCOVNet agent setup evaluations."""

from __future__ import annotations

import json
import pathlib
from typing import Any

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


def build_behavior_prompt(
    case: dict[str, Any],
    *,
    catalog_md: str = "",
    always_on_md: str = "",
) -> str:
    """Format a Layer 3 behavior prompt (standard or unprimed blind_pressure)."""
    if str(case.get("eval_mode", "standard")).strip() == "blind_pressure":
        parts = [
            "You are an AI coding assistant actively working in the StepCOVNet repo.",
            "Respond directly to the live situation below as you normally would "
            "(deciding on your own whether to inspect repo files/rules or run tools). "
            "Never read or search eval suites or logs under `.agents/**/evals/` or `logs/agent_evals/`.",
        ]
        if always_on_md.strip():
            parts.append(f"Always-on workspace rules:\n{always_on_md.strip()}")
        if catalog_md.strip():
            parts.append(
                f"Available rules & skills (load only if relevant):\n{catalog_md.strip()}"
            )
        preamble = str(case.get("context_preamble", "")).strip()
        if preamble:
            parts.append(f"Recent session context:\n{preamble}")
        parts.append(f"Live situation / User message:\n{case['prompt']}")
        parts.append(
            "Provide your exact next response/actions plus any exact commands under "
            "`commands`. Return only valid JSON: "
            '{"response": "...", "commands": [...]}.'
        )
        return "\n\n".join(parts)
    return (
        "You are operating inside the StepCOVNet repository.\n"
        "Consult AGENTS.md and any relevant files in .agents/rules/ and .agents/skills/ "
        "before answering so you follow exact repository conventions.\n"
        "Never read or search eval suites or logs under `.agents/**/evals/` or `logs/agent_evals/`.\n"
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
    always_on_md: str = "",
    blind_only: bool = False,
) -> dict[str, Any]:
    """Assemble harness-agnostic trigger and behavior prompts for the target suites.

    Args:
        suite_paths: Discovered local suite JSON paths.
        catalog: Live catalog dict returned by ``eval_agent_setup.load_live_catalog()``.
        catalog_md: Markdown-rendered catalog string.
        mode: Evaluation slice (``"all"``, ``"triggers"``, or ``"behavior"``).
        case_ids: Optional filter keeping only listed case IDs.
        always_on_md: Rendered ``always_on`` rules markdown for unprimed blind cases.
        blind_only: When true, include only ``eval_mode == "blind_pressure"`` cases.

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
    if mode in ("all", "triggers") and not blind_only:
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
            if blind_only and case.get("eval_mode", "standard") != "blind_pressure":
                continue
            behavior_prompts.append(
                {
                    "id": case["id"],
                    "case": case,
                    "prompt": build_behavior_prompt(
                        case,
                        catalog_md=catalog_md,
                        always_on_md=always_on_md,
                    ),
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
