#!/usr/bin/env python3
"""Ratchet blocking new or improperly tagged no-cover pragmas in ``src/`` and ``tools/``.

Strict ratchet rules against ``configs/ci/pragma_hygiene_baseline.json``:
  - Files NOT in the baseline must have 0 no-cover pragmas.
  - Files IN the baseline must have counts <= their baseline values.
  - Any non-baselined pragma (or any pragma when ``--validate-tags`` is set or
    the file is listed in ``tagged_files``) must carry an approved category tag
    with a non-empty reason (``cuda-only``, ``tpu-only``, ``gui-mainloop``, or
    ``defensive-unreachable``) and must not sit on a ``def``, ``async def``, or
    ``class`` header line.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import io
import json
import pathlib
import re
import sys
import tokenize

REPO = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_BASELINE_REL = pathlib.PurePosixPath("configs/ci/pragma_hygiene_baseline.json")
SCAN_DIRS: tuple[str, ...] = ("src", "tools")
APPROVED_TAGS: tuple[str, ...] = (
    "cuda-only",
    "tpu-only",
    "gui-mainloop",
    "defensive-unreachable",
)
_PRAGMA_RE = re.compile(r"#\s*pragma:\s*no\s+cover\b", re.IGNORECASE)
_TAGGED_PRAGMA_RE = re.compile(
    r"^#\s*(?i:pragma:\s*no\s+cover)\s*-\s*"
    r"(cuda-only|tpu-only|gui-mainloop|defensive-unreachable)\s*:\s*\S.*$"
)


@dataclasses.dataclass(frozen=True)
class PragmaFinding:
    """Single no-cover pragma comment discovered in a Python source file.

    Attributes:
        rel_posix: Repo-relative POSIX path to the file.
        lineno: 1-based line number of the comment token.
        comment: Raw comment token text.
        is_header_line: True if the line is part of a function/class header.
        has_valid_tag: True if the comment matches the approved tag format.
    """

    rel_posix: str
    lineno: int
    comment: str
    is_header_line: bool
    has_valid_tag: bool


@dataclasses.dataclass(frozen=True)
class PragmaAuditResult:
    """Outcome of comparing scanned source files against the pragma baseline.

    Attributes:
        total_files: Total ``.py`` files scanned under ``src/`` and ``tools/``.
        counts_by_file: Mapping of repo-relative path to pragma count (>0 only).
        findings_by_file: Mapping of repo-relative path to detailed findings.
        regressions: Files exceeding their baseline count (or newly introduced).
        tag_violations: Human-readable tag-format or header-placement failures.
        improvements: Baseline files whose count decreased (including to zero).
    """

    total_files: int
    counts_by_file: dict[str, int]
    findings_by_file: dict[str, list[PragmaFinding]]
    regressions: list[str]
    tag_violations: list[str]
    improvements: list[str]


def _def_header_lines(source: str) -> set[int]:
    """Return 1-based line numbers belonging to ``def``/``async def``/``class`` headers.

    Args:
        source: Python source text.

    Returns:
        Set of line numbers spanning function and class header lines.
    """
    header_lines: set[int] = set()
    source_lines = source.splitlines()
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body_stmt = node.body[0]
            if body_stmt.lineno == node.lineno:
                end_line = node.lineno
            elif ":" in source_lines[body_stmt.lineno - 1][: body_stmt.col_offset]:
                end_line = body_stmt.lineno
            else:
                end_line = body_stmt.lineno - 1
            header_lines.update(range(node.lineno, end_line + 1))
    return header_lines


def scan_file(path: pathlib.Path, rel_posix: str) -> list[PragmaFinding]:
    """Scan a single Python file for no-cover pragma comments.

    Args:
        path: Absolute or relative path to the Python file.
        rel_posix: Repo-relative POSIX path recorded in returned findings.

    Returns:
        Findings in source order (empty when no pragma comment is present).
    """
    source = path.read_text(encoding="utf-8")
    if "pragma" not in source.lower():
        return []
    header_lines: set[int] | None = None
    findings: list[PragmaFinding] = []
    reader = io.StringIO(source).readline
    for tok in tokenize.generate_tokens(reader):
        if tok.type != tokenize.COMMENT:
            continue
        comment = tok.string.strip()
        if not _PRAGMA_RE.search(comment):
            continue
        if header_lines is None:
            header_lines = _def_header_lines(source)
        lineno = tok.start[0]
        findings.append(
            PragmaFinding(
                rel_posix=rel_posix,
                lineno=lineno,
                comment=comment,
                is_header_line=lineno in header_lines,
                has_valid_tag=_TAGGED_PRAGMA_RE.match(comment) is not None,
            )
        )
    return findings


def load_baseline(baseline_path: pathlib.Path) -> tuple[dict[str, int], frozenset[str]]:
    """Load the pragma hygiene baseline JSON.

    Args:
        baseline_path: Path to ``pragma_hygiene_baseline.json``.

    Returns:
        Tuple of ``(counts_by_file, tagged_files)``.
    """
    raw = json.loads(baseline_path.read_text(encoding="utf-8"))
    counts = {str(k): int(v) for k, v in raw.get("files", {}).items()}
    tagged = frozenset(str(p) for p in raw.get("tagged_files", []))
    return counts, tagged


def write_baseline(
    baseline_path: pathlib.Path,
    counts_by_file: dict[str, int],
    *,
    tagged_files: frozenset[str] = frozenset(),
) -> None:
    """Write a sorted pragma hygiene baseline JSON file.

    Args:
        baseline_path: Destination JSON file path.
        counts_by_file: Mapping of repo-relative path to pragma count.
        tagged_files: Optional set of files required to keep approved tags.
    """
    baseline_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "tagged_files": sorted(tagged_files & set(counts_by_file)),
        "files": {k: counts_by_file[k] for k in sorted(counts_by_file)},
    }
    baseline_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def audit_repo(
    repo_root: pathlib.Path,
    baseline: dict[str, int],
    *,
    tagged_files: frozenset[str] = frozenset(),
    validate_tags: bool = False,
) -> PragmaAuditResult:
    """Audit ``src/`` and ``tools/`` Python files against a pragma baseline.

    Args:
        repo_root: Repository root containing ``src/`` and ``tools/``.
        baseline: Allowed pragma count per repo-relative POSIX path.
        tagged_files: Baseline files whose pragmas must satisfy tag validation.
        validate_tags: When True, validate tag format and header placement on
            every pragma across the entire repo (including legacy baseline entries).

    Returns:
        Populated ``PragmaAuditResult``.
    """
    total_files = 0
    counts_by_file: dict[str, int] = {}
    findings_by_file: dict[str, list[PragmaFinding]] = {}
    regressions: list[str] = []
    tag_violations: list[str] = []

    for base_name in SCAN_DIRS:
        base_dir = repo_root / base_name
        if not base_dir.is_dir():
            continue
        for path in sorted(base_dir.rglob("*.py")):
            total_files += 1
            rel = path.relative_to(repo_root).as_posix()
            findings = scan_file(path, rel)
            if not findings:
                continue
            counts_by_file[rel] = len(findings)
            findings_by_file[rel] = findings
            base_count = baseline.get(rel, 0)
            if len(findings) > base_count:
                regressions.append(rel)
            if validate_tags or rel in tagged_files or len(findings) > base_count:
                for item in findings:
                    if item.is_header_line:
                        tag_violations.append(
                            f"{item.rel_posix}:{item.lineno}: "
                            "banned on def/async def/class header line"
                        )
                    if not item.has_valid_tag:
                        allowed = "|".join(APPROVED_TAGS)
                        tag_violations.append(
                            f"{item.rel_posix}:{item.lineno}: "
                            f"invalid tag format (expected "
                            f"'- ({allowed}): <reason>'): {item.comment}"
                        )

    improvements = [
        rel for rel in sorted(baseline) if counts_by_file.get(rel, 0) < baseline[rel]
    ]
    return PragmaAuditResult(
        total_files=total_files,
        counts_by_file=counts_by_file,
        findings_by_file=findings_by_file,
        regressions=regressions,
        tag_violations=tag_violations,
        improvements=improvements,
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Enforce no-cover pragma hygiene ratchet across src/ and tools/."
    )
    parser.add_argument(
        "--repo-root",
        default=str(REPO),
        help="Repository root directory (default: current repo).",
    )
    parser.add_argument(
        "--baseline",
        default=None,
        help=f"Baseline JSON path (default: <repo>/{DEFAULT_BASELINE_REL}).",
    )
    parser.add_argument(
        "--validate-tags",
        action="store_true",
        help="Validate approved category tags and header ban on all pragmas.",
    )
    parser.add_argument(
        "--write-baseline",
        action="store_true",
        help="Write updated baseline JSON (refuses increases unless --allow-increase).",
    )
    parser.add_argument(
        "--allow-increase",
        action="store_true",
        help="Allow --write-baseline to initialize or increase counts.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the pragma hygiene ratchet CLI.

    Args:
        argv: Optional argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Exit code ``0`` on pass, ``1`` on regression or tag violation.
    """
    args = _parse_args(argv)
    repo_root = pathlib.Path(args.repo_root).resolve()
    baseline_path = (
        pathlib.Path(args.baseline).resolve()
        if args.baseline
        else repo_root / DEFAULT_BASELINE_REL
    )
    baseline_exists = baseline_path.is_file()
    baseline, tagged_files = (
        load_baseline(baseline_path) if baseline_exists else ({}, frozenset())
    )
    result = audit_repo(
        repo_root,
        baseline,
        tagged_files=tagged_files,
        validate_tags=bool(args.validate_tags),
    )
    total_pragmas = sum(result.counts_by_file.values())

    if args.write_baseline:
        if baseline_exists and result.regressions and not args.allow_increase:
            print(
                "[PRAGMA-HYGIENE] Refusing to ratchet baseline UP for: "
                + ", ".join(result.regressions),
                file=sys.stderr,
            )
            return 1
        write_baseline(baseline_path, result.counts_by_file, tagged_files=tagged_files)
        print(
            f"Updated {baseline_path} ({len(result.counts_by_file)} files, "
            f"{total_pragmas} pragmas)."
        )
        return 0

    print(
        f"Checked {result.total_files} Python files across src/ and tools/: "
        f"{total_pragmas} no-cover pragma(s) in {len(result.counts_by_file)} file(s)."
    )
    if result.improvements:
        print(
            f"[INFO] Pragma count improved in {len(result.improvements)} file(s); "
            "run `python scripts/audit_pragma_hygiene.py --write-baseline` to tighten."
        )

    failed = False
    if result.regressions:
        failed = True
        print("\n[PRAGMA-HYGIENE REGRESSION]", file=sys.stderr)
        for rel in result.regressions:
            base_count = baseline.get(rel, 0)
            cur_count = result.counts_by_file[rel]
            print(f"  {rel}: {base_count} -> {cur_count}", file=sys.stderr)
            for item in result.findings_by_file[rel]:
                print(
                    f"    {item.rel_posix}:{item.lineno}: {item.comment}",
                    file=sys.stderr,
                )
    if result.tag_violations:
        failed = True
        print("\n[PRAGMA-HYGIENE TAG/PLACEMENT VIOLATION]", file=sys.stderr)
        for msg in result.tag_violations:
            print(f"  {msg}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
