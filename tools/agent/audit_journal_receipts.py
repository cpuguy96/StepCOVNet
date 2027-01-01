"""Validation helpers for recent sharded agent journal (JRN) receipts."""

from __future__ import annotations

import pathlib
import re
import subprocess

MIN_VALIDATED_JRN_DATE = "2026-12-19"
MIN_ROOT_CAUSE_CHARS = 40

_MARKDOWN_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
_JRN_RC_RE = re.compile(
    r"^(?:\|\s*\*\*Root cause\*\*\s*\|\s*(.+?)\s*\||\*\*Root cause:?\*\*\s*(.+))\s*$",
    re.I | re.M,
)
_JRN_ART_RE = re.compile(
    r"^(?:\|\s*\*\*Artifact\*\*\s*\|\s*(.+?)\s*\||\*\*Artifact:?\*\*\s*(.+))\s*$",
    re.I | re.M,
)
_JRN_CAUSAL_MECHANISM_RE = re.compile(
    r"\b(?:gate|test|check|audit|hook|script|mock(?:ed|ing)?|assumption|template|"
    r"schema|regex|firewall|ci|lint|validator|assertion|invariant|parser|"
    r"loader|cach(?:e|ing)|helper|bypass(?:ed)?|mask(?:ed)?|roofline|checklist|policy|"
    r"skill|receipt|eval|suite|review|plann(?:er|ing)|verification|unmocked|side effect)s?\b",
    re.I,
)
_PLACEHOLDER_NN_RE = re.compile(r"YYYYMMDD-NN|\bNN\b")
_JRN_BOILERPLATE_RE = re.compile(
    r"^(?:tbd|todo|n/?a|none|unknown|human error|oversight|we forgot|forgot|"
    r"missed this|just missed|accidentally|oops)\b",
    re.I,
)
_JRN_ART_PATH_RE = re.compile(
    r"`((?:\.agents|\.github|src|scripts|tools|configs|tests|docs|web|mobile|resources)/[^`\s*{}<>]+|pre_submit\.py|AGENTS\.md|CLAUDE\.md)`"
)


def find_gitignored_paths(
    repo_root: pathlib.Path, rel_paths: list[str]
) -> frozenset[str]:
    """Return the subset of ``rel_paths`` ignored by Git inside ``repo_root``.

    Args:
        repo_root: Repository root path.
        rel_paths: Repo-relative POSIX paths to check in one batched git call.

    Returns:
        Frozenset of paths from ``rel_paths`` matched by ``git check-ignore``.
    """
    unique_paths = list(dict.fromkeys(rel_paths))
    if not unique_paths or not (repo_root / ".git").exists():
        return frozenset()
    payload = ("\0".join(unique_paths) + "\0").encode("utf-8")
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "check-ignore", "--stdin", "-z"],
        input=payload,
        capture_output=True,
        check=False,
        timeout=10,
    )
    if not proc.stdout:
        return frozenset()
    return frozenset(
        item
        for item in proc.stdout.decode("utf-8", errors="replace").split("\0")
        if item
    )


def validate_recent_journal_receipts(
    repo_root: pathlib.Path, *, min_date: str = MIN_VALIDATED_JRN_DATE
) -> list[str]:
    """Validate substantive ``**Root cause**`` and tracked ``**Artifact**`` paths."""
    jrn_root = repo_root / "docs" / "agents" / "journal"
    if not jrn_root.is_dir():
        return []
    errors: list[str] = []
    repo_resolved = repo_root.resolve()
    existing_cands: list[tuple[str, str]] = []
    existing_links: list[tuple[str, str, str]] = []
    for path in sorted(jrn_root.glob("20*/JRN-*.md")):
        if path.parent.name < min_date:
            continue
        rel = path.relative_to(repo_root).as_posix()
        text = path.read_text(encoding="utf-8", errors="replace")
        rc_m = _JRN_RC_RE.search(text)
        rc_val = (rc_m.group(1) or rc_m.group(2)).strip() if rc_m else ""
        if len(rc_val) < MIN_ROOT_CAUSE_CHARS:
            errors.append(
                f"{rel}: missing substantive `**Root cause**` (<{MIN_ROOT_CAUSE_CHARS} chars)"
            )
        elif not _JRN_CAUSAL_MECHANISM_RE.search(rc_val) or (
            _JRN_BOILERPLATE_RE.match(rc_val) and len(rc_val) < 60
        ):
            errors.append(
                f"{rel}: non-causal/boilerplate `**Root cause**` (cite gate/test/mock/audit/hook)"
            )
        art_m = _JRN_ART_RE.search(text)
        art_val = (art_m.group(1) or art_m.group(2)).strip() if art_m else ""
        cands = [
            r.rstrip(".,;:)")
            for r in _JRN_ART_PATH_RE.findall(art_val)
            if "..." not in r and "YYYY" not in r and not _PLACEHOLDER_NN_RE.search(r)
        ]
        for cand in cands:
            if not (repo_root / cand).exists():
                errors.append(
                    f"{rel}: broken `**Artifact**` path `{cand}` does not exist on disk"
                )
            else:
                existing_cands.append((rel, cand))
        links = [
            h.strip().split("#", 1)[0].strip()
            for h in _MARKDOWN_LINK_RE.findall(art_val)
            if h.strip() and not h.strip().startswith(("http", "mailto:", "file:", "#"))
        ]
        for target in links:
            resolved = (path.parent / target).resolve()
            if not resolved.is_relative_to(repo_resolved) or not resolved.exists():
                errors.append(
                    f"{rel}: broken `**Artifact**` link `{target}` does not exist"
                )
            else:
                existing_links.append(
                    (rel, target, resolved.relative_to(repo_resolved).as_posix())
                )
        if not cands and not links:
            errors.append(f"{rel}: missing repo-relative `**Artifact**` path(s)")

    ignored = find_gitignored_paths(
        repo_root,
        [cand for _, cand in existing_cands]
        + [rel_target for _, _, rel_target in existing_links],
    )
    for rel, cand in existing_cands:
        if cand in ignored:
            errors.append(
                f"{rel}: gitignored `**Artifact**` path `{cand}` will not exist in CI checkout"
            )
    for rel, target, rel_target in existing_links:
        if rel_target in ignored:
            errors.append(
                f"{rel}: gitignored `**Artifact**` link `{target}` will not exist in CI checkout"
            )
    return errors
