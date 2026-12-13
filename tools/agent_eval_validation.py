"""Catalog discovery and local eval suite validation helpers."""

from __future__ import annotations

import json
import pathlib
import re
from typing import Any

from tools import common

REPO = pathlib.Path(__file__).resolve().parents[1]
RULES_DIR = REPO / ".agents" / "rules"
RULE_EVALS_DIR = RULES_DIR / "evals"
SKILLS_DIR = REPO / ".agents" / "skills"
SCHEMA_VERSION = 1
VALID_BEHAVIOR_EVAL_MODES = frozenset({"standard", "blind_pressure"})
_BLIND_LEAK_TOKENS = (".agents/rules/", ".agents/skills/", "agents.md")

FRONTMATTER_RE = common.FRONTMATTER_RE
FENCED_CODE_RE = re.compile(r"```(?:[^\n]*)\n(.*?)```", re.DOTALL)
_parse_frontmatter = common.parse_frontmatter


def load_live_catalog(
    rules_dir: pathlib.Path | None = None,
    skills_dir: pathlib.Path | None = None,
) -> dict[str, list[dict[str, str]]]:
    """Load live ``model_decision`` rules and auto-discoverable skills from disk.

    Args:
        rules_dir: Override directory for ``.agents/rules``.
        skills_dir: Override directory for ``.agents/skills``.

    Returns:
        Dict with sorted ``rules`` and ``skills`` metadata entry lists.
    """
    r_dir = rules_dir or RULES_DIR
    s_dir = skills_dir or SKILLS_DIR

    rules: list[dict[str, str]] = []
    if r_dir.is_dir():
        for path in sorted(r_dir.glob("*.md")):
            if path.name.lower() == "readme.md":
                continue
            meta = _parse_frontmatter(path.read_text(encoding="utf-8"))
            if meta.get("trigger", "").lower() == "model_decision":
                rules.append(
                    {
                        "id": path.name,
                        "description": meta.get("description", ""),
                    }
                )

    skills: list[dict[str, str]] = []
    if s_dir.is_dir():
        for skill_md in sorted(s_dir.glob("*/SKILL.md")):
            meta = _parse_frontmatter(skill_md.read_text(encoding="utf-8"))
            skills.append(
                {
                    "id": meta.get("name", "") or skill_md.parent.name,
                    "description": meta.get("description", ""),
                }
            )

    return {"rules": rules, "skills": skills}


def format_catalog_markdown(catalog: dict[str, list[dict[str, str]]]) -> str:
    """Format a live rule/skill catalog as compact markdown for prompt injection.

    Args:
        catalog: Catalog dict returned by ``load_live_catalog()``.

    Returns:
        Markdown text listing available rules and skills with descriptions.
    """
    lines = ["## Model-decision rules"]
    for rule in catalog.get("rules", []):
        lines.append(f"- `{rule['id']}`: {rule['description']}")
    lines.append("")
    lines.append("## Available skills")
    for skill in catalog.get("skills", []):
        lines.append(f"- `{skill['id']}`: {skill['description']}")
    lines.append("")
    return "\n".join(lines)


def load_always_on_rules_markdown(rules_dir: pathlib.Path | None = None) -> str:
    """Load all ``trigger: always_on`` rule bodies as compact markdown.

    Args:
        rules_dir: Override directory for ``.agents/rules``.

    Returns:
        Concatenated always-on rule markdown (empty string if none exist).
    """
    r_dir = rules_dir or RULES_DIR
    chunks: list[str] = []
    if r_dir.is_dir():
        for path in sorted(r_dir.glob("*.md")):
            if path.name.lower() == "readme.md":
                continue
            raw = path.read_text(encoding="utf-8")
            meta = _parse_frontmatter(raw)
            if meta.get("trigger", "").lower() == "always_on":
                body = FRONTMATTER_RE.sub("", raw, count=1).strip()
                chunks.append(f"<!-- {path.name} -->\n{body}")
    return "\n\n".join(chunks)


def _check_blind_pressure_leakage(
    case_id: str,
    target: str,
    text: str,
) -> list[str]:
    """Ensure blind_pressure prompts do not leak rule/skill paths or names."""
    lower = text.lower()
    errors: list[str] = []
    target_stem = target.removesuffix(".md").lower()
    forbidden: list[str] = list(_BLIND_LEAK_TOKENS)
    if target:
        forbidden.append(target.lower())
    if target_stem and target_stem not in forbidden:
        forbidden.append(target_stem)
    for tok in forbidden:
        if tok and tok in lower:
            errors.append(
                f"{case_id}: blind_pressure prompt leaks rule/skill hint {tok!r}"
            )
    return errors


def load_json(path: pathlib.Path | str) -> dict[str, Any]:
    """Read a JSON object from disk.

    Args:
        path: Input JSON file path.

    Returns:
        Parsed JSON object.

    Raises:
        ValueError: If the root JSON value is not an object.
    """
    data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def discover_suites(
    skill: str = "",
    rule: str = "",
    suite_path: str = "",
    *,
    skills_dir: pathlib.Path | None = None,
    rule_evals_dir: pathlib.Path | None = None,
) -> list[pathlib.Path]:
    """Resolve local skill and rule eval suite JSON files.

    Args:
        skill: Optional single skill directory name.
        rule: Optional single rule filename or stem (e.g. ``git-and-ci.md``).
        suite_path: Optional explicit suite JSON file path.
        skills_dir: Override ``.agents/skills`` directory.
        rule_evals_dir: Override ``.agents/rules/evals`` directory.

    Returns:
        Sorted list of resolved suite paths.
    """
    if suite_path:
        return [pathlib.Path(suite_path)]
    s_dir = skills_dir or SKILLS_DIR
    re_dir = rule_evals_dir or RULE_EVALS_DIR
    if skill:
        return [s_dir / skill / "evals" / "suite.json"]
    if rule:
        stem = rule.removesuffix(".md")
        return [re_dir / f"{stem}.json"]

    paths: list[pathlib.Path] = []
    if s_dir.is_dir():
        paths.extend(sorted(s_dir.glob("*/evals/suite.json")))
    if re_dir.is_dir():
        paths.extend(sorted(re_dir.glob("*.json")))
    return paths


def load_merged_suite(paths: list[pathlib.Path]) -> dict[str, Any]:
    """Merge local skill and rule eval JSON files into one combined suite dict.

    Args:
        paths: Ordered list of local suite JSON paths to read and combine.

    Returns:
        Merged suite dict with ``trigger_cases`` and ``behavior_cases`` lists.
    """
    merged_triggers: list[dict[str, Any]] = []
    merged_behaviors: list[dict[str, Any]] = []
    for path in paths:
        data = load_json(path)
        for case in data.get("trigger_cases", []):
            merged_triggers.append(case)
        for case in data.get("behavior_cases", []):
            merged_behaviors.append(case)
    return {
        "schema_version": SCHEMA_VERSION,
        "suites": [str(p) for p in paths],
        "trigger_cases": merged_triggers,
        "behavior_cases": merged_behaviors,
    }


def _validate_target_names(
    case_id: str,
    names: Any,
    known: set[str],
    label: str,
) -> list[str]:
    errors: list[str] = []
    if not isinstance(names, list):
        return [f"{case_id}: {label} must be a list"]
    for item in names:
        if not isinstance(item, str) or item not in known:
            errors.append(f"{case_id}: unknown {label} entry {item!r}")
    return errors


def validate_local_suites(
    paths: list[pathlib.Path],
    catalog: dict[str, list[dict[str, str]]] | None = None,
    *,
    rules_dir: pathlib.Path | None = None,
    skills_dir: pathlib.Path | None = None,
    rule_evals_dir: pathlib.Path | None = None,
    check_all_coverage: bool = False,
) -> list[str]:
    """Validate skill-local and rule-local eval suites against disk definitions.

    Args:
        paths: Local suite JSON paths to validate.
        catalog: Optional pre-loaded live catalog; loaded from disk when omitted.
        rules_dir: Override ``.agents/rules`` directory.
        skills_dir: Override ``.agents/skills`` directory.
        rule_evals_dir: Override ``.agents/rules/evals`` directory.
        check_all_coverage: Whether to require every skill and ``model_decision``
            rule on disk to have a local eval suite file.

    Returns:
        List of human-readable validation errors (empty when valid).
    """
    r_dir = rules_dir or RULES_DIR
    s_dir = skills_dir or SKILLS_DIR
    re_dir = rule_evals_dir or (r_dir / "evals")
    cat = catalog or load_live_catalog(rules_dir=r_dir, skills_dir=s_dir)

    known_model_rules = {item["id"] for item in cat.get("rules", [])}
    known_skills = {item["id"] for item in cat.get("skills", [])}
    all_rule_files = (
        {p.name for p in r_dir.glob("*.md") if p.name.lower() != "readme.md"}
        if r_dir.is_dir()
        else set()
    )
    all_targets = known_skills | all_rule_files

    if not paths and not check_all_coverage:
        return []

    errors: list[str] = []
    seen_ids: set[str] = set()

    if check_all_coverage:
        for skill_id in sorted(known_skills):
            expected_path = s_dir / skill_id / "evals" / "suite.json"
            if not expected_path.is_file():
                errors.append(f"Missing local skill eval suite: {expected_path}")
        for rule_id in sorted(known_model_rules):
            stem = rule_id.removesuffix(".md")
            expected_path = re_dir / f"{stem}.json"
            if not expected_path.is_file():
                errors.append(
                    f"Missing local model_decision rule eval suite: {expected_path}"
                )
        if not paths and not errors:
            return ["No local eval suite files found"]

    for path in paths:
        if not path.is_file():
            errors.append(f"Missing eval suite file: {path}")
            continue
        suite = load_json(path)
        label = path.as_posix()

        if suite.get("schema_version") != SCHEMA_VERSION:
            errors.append(f"{label}: schema_version must be {SCHEMA_VERSION}")

        owner = str(suite.get("owner", "")).strip()
        owner_type = str(suite.get("owner_type", "")).strip()
        if owner_type not in {"skill", "rule"}:
            errors.append(f"{label}: owner_type must be 'skill' or 'rule'")
        elif owner_type == "skill":
            if owner not in known_skills:
                errors.append(f"{label}: unknown owner skill {owner!r}")
            elif path.parent.parent.name != owner:
                errors.append(
                    f"{label}: owner {owner!r} does not match skill directory {path.parent.parent.name!r}"
                )
        elif owner_type == "rule":
            if owner not in all_rule_files:
                errors.append(f"{label}: unknown owner rule {owner!r}")
            elif f"{path.stem}.md" != owner:
                errors.append(
                    f"{label}: owner {owner!r} does not match filename {path.name!r}"
                )

        trigger_cases = suite.get("trigger_cases", [])
        behavior_cases = suite.get("behavior_cases", [])
        if not isinstance(trigger_cases, list):
            errors.append(f"{label}: trigger_cases must be a list")
            trigger_cases = []
        if not isinstance(behavior_cases, list):
            errors.append(f"{label}: behavior_cases must be a list")
            behavior_cases = []
        if not trigger_cases and not behavior_cases:
            errors.append(
                f"{label}: suite must define at least one trigger or behavior case"
            )

        pos_for_owner = 0
        neg_for_owner = 0

        for idx, case in enumerate(trigger_cases):
            if not isinstance(case, dict):
                errors.append(f"{label}: trigger_cases[{idx}] must be an object")
                continue
            cid = str(case.get("id", "")).strip()
            if not cid:
                errors.append(f"{label}: trigger_cases[{idx}] missing non-empty id")
                continue
            if cid in seen_ids:
                errors.append(f"Duplicate case id {cid!r}")
            seen_ids.add(cid)

            if not str(case.get("prompt", "")).strip():
                errors.append(f"{cid}: prompt must be non-empty")

            exp_rules = case.get("expected_rules", [])
            opt_rules = case.get("optional_rules", [])
            forb_rules = case.get("forbidden_rules", [])
            exp_skills = case.get("expected_skills", [])
            opt_skills = case.get("optional_skills", [])
            forb_skills = case.get("forbidden_skills", [])

            errors.extend(
                _validate_target_names(
                    cid, exp_rules, known_model_rules, "expected_rules"
                )
            )
            errors.extend(
                _validate_target_names(
                    cid, opt_rules, known_model_rules, "optional_rules"
                )
            )
            errors.extend(
                _validate_target_names(
                    cid, forb_rules, known_model_rules, "forbidden_rules"
                )
            )
            errors.extend(
                _validate_target_names(cid, exp_skills, known_skills, "expected_skills")
            )
            errors.extend(
                _validate_target_names(cid, opt_skills, known_skills, "optional_skills")
            )
            errors.extend(
                _validate_target_names(
                    cid, forb_skills, known_skills, "forbidden_skills"
                )
            )

            if isinstance(exp_rules, list) and isinstance(forb_rules, list):
                overlap_r = set(exp_rules) & set(forb_rules)
                if overlap_r:
                    errors.append(
                        f"{cid}: expected_rules and forbidden_rules overlap: {sorted(overlap_r)}"
                    )
            if isinstance(exp_skills, list) and isinstance(forb_skills, list):
                overlap_s = set(exp_skills) & set(forb_skills)
                if overlap_s:
                    errors.append(
                        f"{cid}: expected_skills and forbidden_skills overlap: {sorted(overlap_s)}"
                    )

            if (
                owner_type == "skill"
                and isinstance(exp_skills, list)
                and owner in exp_skills
            ):
                pos_for_owner += 1
            if (
                owner_type == "skill"
                and isinstance(forb_skills, list)
                and owner in forb_skills
            ):
                neg_for_owner += 1
            if (
                owner_type == "rule"
                and owner in known_model_rules
                and isinstance(exp_rules, list)
                and owner in exp_rules
            ):
                pos_for_owner += 1

        if owner_type == "skill":
            if pos_for_owner == 0:
                errors.append(
                    f"{label}: skill suite must include >=1 trigger case expecting {owner!r}"
                )
            if neg_for_owner == 0:
                errors.append(
                    f"{label}: skill suite must include >=1 negative trigger case forbidding {owner!r}"
                )
        elif owner_type == "rule" and owner in known_model_rules and pos_for_owner == 0:
            errors.append(
                f"{label}: model_decision rule suite must include >=1 trigger case expecting {owner!r}"
            )

        for idx, case in enumerate(behavior_cases):
            if not isinstance(case, dict):
                errors.append(f"{label}: behavior_cases[{idx}] must be an object")
                continue
            cid = str(case.get("id", "")).strip()
            if not cid:
                errors.append(f"{label}: behavior_cases[{idx}] missing non-empty id")
                continue
            if cid in seen_ids:
                errors.append(f"Duplicate case id {cid!r}")
            seen_ids.add(cid)

            target = str(case.get("target", "")).strip()
            if target not in all_targets:
                errors.append(f"{cid}: unknown target {target!r}")
            if not str(case.get("prompt", "")).strip():
                errors.append(f"{cid}: prompt must be non-empty")

            eval_mode = str(case.get("eval_mode", "standard")).strip()
            if eval_mode not in VALID_BEHAVIOR_EVAL_MODES:
                errors.append(
                    f"{cid}: invalid eval_mode {eval_mode!r} "
                    f"(expected one of {sorted(VALID_BEHAVIOR_EVAL_MODES)})"
                )
            preamble = case.get("context_preamble", "")
            if not isinstance(preamble, str):
                errors.append(f"{cid}: context_preamble must be a string")
                preamble = ""
            if eval_mode == "blind_pressure":
                errors.extend(
                    _check_blind_pressure_leakage(
                        cid, target, f"{preamble}\n{case.get('prompt', '')}"
                    )
                )

            must_any = case.get("must_contain_any", [])
            must_re = case.get("must_contain_regex", [])
            forb_re = case.get("must_not_contain_regex", [])
            cmds_forb_re = case.get("commands_not_contain_regex", [])
            code_forb_re = case.get("code_not_contain_regex", [])
            rubric = case.get("rubric", [])
            if (
                not must_any
                and not must_re
                and not forb_re
                and not cmds_forb_re
                and not code_forb_re
                and not rubric
            ):
                errors.append(
                    f"{cid}: must define at least one deterministic check or rubric"
                )

            for field_name, patterns in (
                ("must_contain_regex", must_re),
                ("must_not_contain_regex", forb_re),
                ("commands_not_contain_regex", cmds_forb_re),
                ("code_not_contain_regex", code_forb_re),
            ):
                if not isinstance(patterns, list):
                    errors.append(f"{cid}: {field_name} must be a list")
                    continue
                for pat in patterns:
                    try:
                        re.compile(str(pat))
                    except re.error as exc:
                        errors.append(
                            f"{cid}: invalid regex {pat!r} in {field_name}: {exc}"
                        )

    return errors
