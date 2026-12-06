#!/usr/bin/env python3
"""Read-only audit of StepCOVNet agent customization files.

Usage (repo root, project venv):
    python scripts/audit_agent_brain.py

Verifies rule and skill frontmatter, relative markdown link integrity, and
legacy/path portability hygiene.
"""

from __future__ import annotations

import pathlib
import re

REPO = pathlib.Path(__file__).resolve().parents[1]
RULES_DIR = REPO / ".agents" / "rules"
SKILLS_DIR = REPO / ".agents" / "skills"
AGENTS_MD = REPO / "AGENTS.md"
CLAUDE_MD = REPO / "CLAUDE.md"
PROJECT_LAYOUT = REPO / "docs" / "agents" / "project-layout.md"

HOT_LOG_REL_PATHS: tuple[pathlib.Path, ...] = (
    pathlib.Path("docs/research/EXPERIMENT_LOG.md"),
    pathlib.Path("docs/research/DISCUSSION_NOTES.md"),
    pathlib.Path("docs/agents/self-journal.md"),
)
MAX_HOT_LOG_BYTES = 25_000
MAX_CURRENT_PHASE_LINES = 80
MAX_ALWAYS_ON_RULES = 1
MAX_ALWAYS_ON_TOTAL_BYTES = 1_000
MAX_ALWAYS_ON_LINES = 12
MAX_AGENTS_MD_BYTES = 4_000
MAX_RULE_BYTES = 5_000
MAX_SKILL_ENTRY_BYTES = 12_000
INLINE_HOT_LOG_ENTRY_RE = re.compile(r"^#{2,6}\s+(?:EXP|NOTE|JRN)-\d{8}-", re.MULTILINE)
SHARDED_LOG_DIRS: tuple[tuple[pathlib.Path, str], ...] = (
    (pathlib.Path("docs/research/experiments"), "EXP"),
    (pathlib.Path("docs/research/notes"), "NOTE"),
    (pathlib.Path("docs/agents/journal"), "JRN"),
)
SHARDED_ENTRY_RE = re.compile(
    r"^(EXP|NOTE|JRN)-(\d{4})(\d{2})(\d{2})-([A-Za-z0-9]+)\.md$"
)

VALID_RULE_TRIGGERS = {"always_on", "glob", "model_decision"}

FRONTMATTER_RE = re.compile(r"^---\s*\r?\n(.*?)\r?\n---", re.DOTALL)
FENCED_CODE_RE = re.compile(r"```.*?```", re.DOTALL)
INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
MARKDOWN_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
LEGACY_RULE_RE = re.compile(r"[\w-]+\.mdc\b")
CURSOR_DIR_RE = re.compile(r"\.cursor/")
ABS_USER_PATH_RE = re.compile(r"(?:[A-Za-z]:\\Users\\|/mnt/[a-z]/Users/)")
HARNESS_LOCKIN_RE = re.compile(
    r"(?:\bantigravity\b|/home/antigravity|\brun_workflow\b)",
    re.IGNORECASE,
)
HARDCODED_LOG_ID_RE = re.compile(r"\b(?:EXP|NOTE|JRN)-\d{8}-[A-Za-z0-9]+\b")


def _parse_frontmatter(text: str) -> dict[str, str]:
    """Extract top YAML frontmatter key-value pairs from markdown text.

    Args:
        text: Raw markdown file contents.

    Returns:
        Mapping of frontmatter keys to parsed string values.
    """
    text = text.lstrip("\ufeff")
    match = FRONTMATTER_RE.match(text)
    if not match:
        return {}

    lines = match.group(1).splitlines()
    out: dict[str, str] = {}
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        if ":" not in line or line.startswith((" ", "\t")):
            idx += 1
            continue
        key, _, raw_val = line.partition(":")
        key = key.strip()
        val = raw_val.strip()
        if val in {">", ">-", "|", "|-"}:
            parts: list[str] = []
            idx += 1
            while idx < len(lines) and (
                lines[idx].startswith((" ", "\t")) or not lines[idx].strip()
            ):
                stripped = lines[idx].strip()
                if stripped:
                    parts.append(stripped)
                idx += 1
            out[key] = " ".join(parts)
            continue
        out[key] = val.strip('"').strip("'")
        idx += 1
    return out


def load_rules() -> list[dict[str, str]]:
    """Load rule metadata from ``.agents/rules/*.md``.

    Returns:
        Sorted rule metadata dicts with ``file``, ``trigger``, ``always_apply``,
        ``globs``, and ``description`` keys.
    """
    rules: list[dict[str, str]] = []
    if not RULES_DIR.is_dir():
        return rules
    for path in sorted(RULES_DIR.glob("*.md")):
        if path.name.lower() == "readme.md":
            continue
        meta = _parse_frontmatter(path.read_text(encoding="utf-8"))
        trigger = meta.get("trigger", "").lower()
        always_apply = (
            "true"
            if trigger == "always_on" or meta.get("alwaysApply", "").lower() == "true"
            else "false"
        )
        rules.append(
            {
                "file": path.name,
                "trigger": trigger,
                "always_apply": always_apply,
                "globs": meta.get("globs", "") or meta.get("paths", ""),
                "description": meta.get("description", ""),
            }
        )
    return rules


def load_skills() -> list[dict[str, str]]:
    """Load skill metadata from ``.agents/skills/*/SKILL.md``.

    Returns:
        Sorted skill metadata dicts with ``dir``, ``name``, and ``description``.
    """
    skills: list[dict[str, str]] = []
    if not SKILLS_DIR.is_dir():
        return skills
    for skill_md in sorted(SKILLS_DIR.glob("*/SKILL.md")):
        meta = _parse_frontmatter(skill_md.read_text(encoding="utf-8"))
        skills.append(
            {
                "dir": skill_md.parent.name,
                "name": meta.get("name", ""),
                "description": meta.get("description", ""),
            }
        )
    return skills


def _broken_relative_links(
    source_path: pathlib.Path,
    text: str,
    repo_root: pathlib.Path,
) -> list[str]:
    """Find broken relative markdown links in ``text``.

    Args:
        source_path: Markdown file path containing ``text``.
        text: Raw markdown file contents.
        repo_root: Repository root boundary for resolved targets.

    Returns:
        Sorted list of broken link ``href`` strings.
    """
    stripped = FENCED_CODE_RE.sub("", text)
    stripped = INLINE_CODE_RE.sub("", stripped)
    repo_resolved = repo_root.resolve()
    broken: set[str] = set()
    for raw_href in MARKDOWN_LINK_RE.findall(stripped):
        href = raw_href.strip()
        if not href or href.startswith(
            ("http://", "https://", "mailto:", "file://", "#", "<")
        ):
            continue
        target_part = href.split("#", 1)[0].strip()
        if not target_part:
            continue
        resolved = (source_path.parent / target_part).resolve()
        if not resolved.is_relative_to(repo_resolved) or not resolved.exists():
            broken.add(href)
    return sorted(broken)


def _hygiene_violations(text: str) -> list[str]:
    """Collect legacy Cursor, harness lock-in, and machine-specific tokens.

    Args:
        text: Markdown contents of an active agent configuration file.

    Returns:
        Sorted list of matched legacy, lock-in, or non-portable substrings.
    """
    hits: set[str] = set()
    hits.update(LEGACY_RULE_RE.findall(text))
    hits.update(CURSOR_DIR_RE.findall(text))
    hits.update(ABS_USER_PATH_RE.findall(text))
    hits.update(HARNESS_LOCKIN_RE.findall(text))
    return sorted(hits)


def _hardcoded_log_id_violations(text: str) -> list[str]:
    """Collect concrete ``EXP-``/``NOTE-``/``JRN-`` IDs in rules or skills.

    Args:
        text: Markdown contents of a rule or skill file.

    Returns:
        Sorted list of matched concrete date-stamped log IDs.
    """
    return sorted(set(HARDCODED_LOG_ID_RE.findall(text)))


def _active_markdown_files() -> list[pathlib.Path]:
    """Collect active agent markdown files subject to link and hygiene checks.

    Returns:
        Existing markdown file paths across ``AGENTS.md``, ``CLAUDE.md``,
        ``.agents/``, and ``docs/agents/project-layout.md``.
    """
    files: list[pathlib.Path] = []
    if AGENTS_MD.is_file():
        files.append(AGENTS_MD)
    if CLAUDE_MD.is_file():
        files.append(CLAUDE_MD)
    if RULES_DIR.is_dir():
        files.extend(sorted(RULES_DIR.glob("*.md")))
    if SKILLS_DIR.is_dir():
        files.extend(sorted(SKILLS_DIR.rglob("*.md")))
    if PROJECT_LAYOUT.is_file():
        files.append(PROJECT_LAYOUT)
    return files


def _validate_rules(rules: list[dict[str, str]]) -> list[str]:
    """Validate rule frontmatter fields.

    Args:
        rules: Rule metadata dicts returned by ``load_rules()``.

    Returns:
        Human-readable validation error strings.
    """
    errors: list[str] = []
    for rule in rules:
        name = rule["file"]
        if not rule["description"]:
            errors.append(f".agents/rules/{name}: missing frontmatter description")
        trigger = rule["trigger"]
        if trigger not in VALID_RULE_TRIGGERS:
            allowed = ", ".join(sorted(VALID_RULE_TRIGGERS))
            errors.append(
                f".agents/rules/{name}: trigger must be one of {allowed} (got {trigger!r})"
            )
        if trigger == "glob" and not rule["globs"]:
            errors.append(f".agents/rules/{name}: trigger 'glob' requires globs")
    return errors


def _validate_skills(skills: list[dict[str, str]]) -> list[str]:
    """Validate skill directories and ``SKILL.md`` frontmatter fields.

    Args:
        skills: Skill metadata dicts returned by ``load_skills()``.

    Returns:
        Human-readable validation error strings.
    """
    errors: list[str] = []
    if SKILLS_DIR.is_dir():
        for child in sorted(SKILLS_DIR.iterdir()):
            if child.is_dir() and not (child / "SKILL.md").is_file():
                errors.append(f".agents/skills/{child.name}: missing SKILL.md")
    for skill in skills:
        skill_dir = skill["dir"]
        if skill["name"] != skill_dir:
            errors.append(
                f".agents/skills/{skill_dir}/SKILL.md: name {skill['name']!r} != folder {skill_dir!r}"
            )
        if not skill["description"]:
            errors.append(
                f".agents/skills/{skill_dir}/SKILL.md: missing frontmatter description"
            )
    return errors


def _validate_context_budgets(
    rules: list[dict[str, str]],
    skills: list[dict[str, str]],
) -> list[str]:
    """Validate size and count budgets on always-on, rule, router, and skill files.

    Args:
        rules: Rule metadata dicts returned by ``load_rules()``.
        skills: Skill metadata dicts returned by ``load_skills()``.

    Returns:
        Human-readable validation error strings.
    """
    errors: list[str] = []
    if AGENTS_MD.is_file():
        agents_bytes = len(AGENTS_MD.read_bytes())
        if agents_bytes > MAX_AGENTS_MD_BYTES:
            errors.append(
                f"AGENTS.md: exceeds {MAX_AGENTS_MD_BYTES} bytes ({agents_bytes} bytes)"
            )

    always_on_rules = [r for r in rules if r["always_apply"].lower() == "true"]
    if len(always_on_rules) > MAX_ALWAYS_ON_RULES:
        errors.append(
            f".agents/rules/: always_on rules exceeds {MAX_ALWAYS_ON_RULES} "
            f"({len(always_on_rules)} rules)"
        )

    always_on_total_bytes = 0
    for rule in rules:
        name = rule["file"]
        rule_path = RULES_DIR / name
        if not rule_path.is_file():
            continue
        raw_bytes = rule_path.read_bytes()
        n_bytes = len(raw_bytes)
        if n_bytes > MAX_RULE_BYTES:
            errors.append(
                f".agents/rules/{name}: exceeds {MAX_RULE_BYTES} bytes ({n_bytes} bytes)"
            )
        if rule["always_apply"].lower() == "true":
            always_on_total_bytes += n_bytes
            n_lines = len(raw_bytes.decode("utf-8").splitlines())
            if n_lines > MAX_ALWAYS_ON_LINES:
                errors.append(
                    f".agents/rules/{name}: always_on rule exceeds {MAX_ALWAYS_ON_LINES} "
                    f"lines ({n_lines} lines)"
                )

    if always_on_total_bytes > MAX_ALWAYS_ON_TOTAL_BYTES:
        errors.append(
            f".agents/rules/: always_on rules total size exceeds "
            f"{MAX_ALWAYS_ON_TOTAL_BYTES} bytes ({always_on_total_bytes} bytes)"
        )

    for skill in skills:
        skill_dir = skill["dir"]
        skill_md = SKILLS_DIR / skill_dir / "SKILL.md"
        if not skill_md.is_file():
            continue
        n_bytes = len(skill_md.read_bytes())
        if n_bytes > MAX_SKILL_ENTRY_BYTES:
            errors.append(
                f".agents/skills/{skill_dir}/SKILL.md: SKILL.md exceeds "
                f"{MAX_SKILL_ENTRY_BYTES} bytes ({n_bytes} bytes)"
            )
    return errors


def format_disk_inventory(
    rules: list[dict[str, str]],
    skills: list[dict[str, str]] | list[str],
) -> str:
    """Format a read-only markdown summary of rules and skills on disk.

    Args:
        rules: Rule metadata dicts loaded from disk.
        skills: Skill metadata dicts or sorted skill names.

    Returns:
        Formatted markdown inventory string.
    """
    lines = ["## Disk inventory", ""]
    always = [r for r in rules if r["always_apply"].lower() == "true"]
    model_decided = [
        r for r in rules if r.get("trigger", "").lower() == "model_decision"
    ]
    scoped = [
        r
        for r in rules
        if r["always_apply"].lower() != "true"
        and r.get("trigger", "").lower() != "model_decision"
    ]

    lines.append(f"Always-apply ({len(always)}):")
    for r in always:
        lines.append(f"  - {r['file']}: {r['description']}")

    lines.append(f"\nModel-decision ({len(model_decided)}):")
    for r in model_decided:
        lines.append(f"  - {r['file']}: {r['description']}")

    lines.append(f"\nScoped ({len(scoped)}):")
    for r in scoped:
        globs = r["globs"] or "(no globs)"
        lines.append(f"  - {r['file']} [{globs}]: {r['description']}")

    lines.append(f"\nSkills ({len(skills)}):")
    for item in skills:
        label = item["dir"] if isinstance(item, dict) else item
        lines.append(f"  - {label}")

    lines.append("")
    return "\n".join(lines)


def _validate_hot_log_sizes(repo_root: pathlib.Path) -> list[str]:
    """Ensure hot index logs stay compact instead of growing into monoliths.

    Args:
        repo_root: Repository root boundary for reporting relative paths.

    Returns:
        Human-readable validation error strings.
    """
    errors: list[str] = []
    for rel_path in HOT_LOG_REL_PATHS:
        path = repo_root / rel_path
        if not path.is_file():
            continue
        raw_bytes = path.read_bytes()
        rel = rel_path.as_posix()
        if len(raw_bytes) > MAX_HOT_LOG_BYTES:
            errors.append(
                f"{rel}: hot log exceeds {MAX_HOT_LOG_BYTES} bytes "
                f"({len(raw_bytes)} bytes) — shard older entries into archive"
            )
        text = raw_bytes.decode("utf-8")
        stripped = FENCED_CODE_RE.sub("", text)
        if INLINE_HOT_LOG_ENTRY_RE.search(stripped):
            errors.append(
                f"{rel}: contains inline full entry heading(s) — shard entries into YYYY-MM-DD/ files and keep only index rows"
            )
        for href in _broken_relative_links(path, text, repo_root):
            errors.append(f"{rel}: broken relative link ({href})")
        if rel == "docs/research/EXPERIMENT_LOG.md":
            start = text.find("## Current phase")
            if start >= 0:
                end = text.find("\n---", start)
                block = text[start:end] if end >= 0 else text[start:]
                n_lines = len(block.splitlines())
                if n_lines > MAX_CURRENT_PHASE_LINES:
                    errors.append(
                        f"{rel}: § Current phase exceeds {MAX_CURRENT_PHASE_LINES} "
                        f"lines ({n_lines} lines)"
                    )
    return errors


def _validate_sharded_log_dirs(repo_root: pathlib.Path) -> list[str]:
    """Ensure sharded EXP/NOTE/JRN logs are grouped by date without legacy monoliths.

    Args:
        repo_root: Repository root boundary for resolving sharded directories.

    Returns:
        Human-readable validation error strings.
    """
    errors: list[str] = []
    for rel_dir, kind in SHARDED_LOG_DIRS:
        sharded_dir = repo_root / rel_dir
        if not sharded_dir.is_dir():
            continue
        for root_md in sorted(sharded_dir.glob("*.md")):
            if root_md.name != "INDEX_ARCHIVE.md":
                errors.append(
                    f"{root_md.relative_to(repo_root).as_posix()}: stray flat file — move into YYYY-MM-DD/"
                )
        for md_path in sorted(sharded_dir.rglob("*.md")):
            if md_path.parent == sharded_dir:
                continue
            rel = md_path.relative_to(sharded_dir)
            rel_posix = md_path.relative_to(repo_root).as_posix()
            if len(rel.parts) != 2:
                errors.append(f"{rel_posix}: expected <YYYY-MM-DD>/<file>.md")
                continue
            date_dir, filename = rel.parts
            match = SHARDED_ENTRY_RE.match(filename)
            if match is None or match.group(1) != kind:
                errors.append(f"{rel_posix}: invalid {kind} filename")
                continue
            expected_dir = f"{match.group(2)}-{match.group(3)}-{match.group(4)}"
            if date_dir != expected_dir:
                errors.append(f"{rel_posix}: expected date folder {expected_dir}")

    legacy_archive_dir = repo_root / "docs" / "agents" / "archive"
    if legacy_archive_dir.is_dir():
        for legacy_jrn in sorted(legacy_archive_dir.glob("self-journal-*.md")):
            errors.append(
                f"{legacy_jrn.relative_to(repo_root).as_posix()}: unsharded legacy journal monolith — shard into docs/agents/journal/YYYY-MM-DD/"
            )
    return errors


def audit() -> int:
    """Print inventory and validation errors for the agent setup.

    Returns:
        Process exit code (``0`` if clean, ``1`` if violations are detected).
    """
    rules = load_rules()
    skills = load_skills()
    errors: list[str] = []
    errors.extend(_validate_rules(rules))
    errors.extend(_validate_skills(skills))
    errors.extend(_validate_context_budgets(rules, skills))
    errors.extend(_validate_hot_log_sizes(REPO))
    errors.extend(_validate_sharded_log_dirs(REPO))

    repo_resolved = REPO.resolve()
    rules_resolved = RULES_DIR.resolve()
    skills_resolved = SKILLS_DIR.resolve()
    for path in _active_markdown_files():
        text = path.read_text(encoding="utf-8")
        resolved_path = path.resolve()
        try:
            rel = resolved_path.relative_to(repo_resolved).as_posix()
        except ValueError:
            rel = path.as_posix()
        for href in _broken_relative_links(path, text, REPO):
            errors.append(f"{rel}: broken relative link ({href})")
        for hit in _hygiene_violations(text):
            errors.append(f"{rel}: disallowed legacy/path token ({hit})")
        if resolved_path.is_relative_to(rules_resolved) or resolved_path.is_relative_to(
            skills_resolved
        ):
            for hit in _hardcoded_log_id_violations(text):
                errors.append(
                    f"{rel}: hardcoded log ID ({hit}) — keep specific EXP/NOTE/JRN IDs in docs logs, not rules/skills"
                )

    always_count = sum(1 for r in rules if r["always_apply"].lower() == "true")
    model_count = sum(
        1 for r in rules if r.get("trigger", "").lower() == "model_decision"
    )
    scoped_count = len(rules) - always_count - model_count
    print(format_disk_inventory(rules, skills))
    print(
        f"Summary: {len(rules)} rules "
        f"({always_count} always-apply, {model_count} model-decision, {scoped_count} scoped), "
        f"{len(skills)} skills"
    )

    if errors:
        print("\nDRIFT:")
        for err in errors:
            print(f"  - {err}")
        return 1

    print("\nOK - agent setup clean.")
    return 0


def main() -> None:
    raise SystemExit(audit())


if __name__ == "__main__":
    main()
