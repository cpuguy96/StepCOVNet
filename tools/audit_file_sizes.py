#!/usr/bin/env python3
"""Report non-blocking soft file-size hints and monolith reduction backlog.

Soft hints flag Python files over 600 lines (``src/``, ``scripts/``, ``tools/``,
repo-root ``*.py``) or 800 lines (``tests/``) without hard-blocking CI, so cohesive
units are never split artificially while mega-files stay visible with targeted
refactoring hints.

Usage (repo root, project venv):
    python scripts/audit_file_sizes.py
    python scripts/audit_file_sizes.py --changed
    python scripts/audit_file_sizes.py --report --top 15
"""

from __future__ import annotations

import argparse
import dataclasses
import pathlib
import subprocess

REPO = pathlib.Path(__file__).resolve().parents[1]
SOFT_CODE_LINES = 600
SOFT_TEST_LINES = 800
TARGET_DIRS: tuple[str, ...] = ("src", "scripts", "tools", "tests")
_SKIP_DIRS = frozenset(
    {
        "__pycache__",
        ".git",
        ".venv",
        "venv",
        "_tmp",
        ".worktrees",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
    }
)


@dataclasses.dataclass(frozen=True)
class FileSizeHint:
    """Soft-hint summary for one Python file exceeding its size target.

    Attributes:
        rel_posix: Repo-relative POSIX path string.
        lines: Current line count on disk.
        soft_limit: Non-blocking soft threshold for this path.
        head_delta: Line delta versus ``HEAD`` when available, else ``None``.
        suggestion: Concise decomposition guidance for this file category.
    """

    rel_posix: str
    lines: int
    soft_limit: int
    head_delta: int | None
    suggestion: str


@dataclasses.dataclass(frozen=True)
class AuditResult:
    """Aggregated soft-hint evaluation across inspected Python files.

    Attributes:
        hints: Files exceeding their soft limit, sorted descending by lines.
        total_files: Total number of inspected Python files.
        excess_lines: Sum of ``lines - soft_limit`` across hinted files.
        by_group: Mapping of package/dir group to ``(file_count, excess_lines)``.
    """

    hints: list[FileSizeHint]
    total_files: int
    excess_lines: int
    by_group: dict[str, tuple[int, int]]


def soft_limit_for_path(
    rel_posix: str,
    *,
    soft_code_lines: int = SOFT_CODE_LINES,
    soft_test_lines: int = SOFT_TEST_LINES,
) -> int:
    """Return the non-blocking soft line hint for a repo-relative Python path.

    Args:
        rel_posix: Repo-relative POSIX path string.
        soft_code_lines: Soft limit for non-test Python files.
        soft_test_lines: Soft limit for test files under ``tests/``.

    Returns:
        Soft line threshold for ``rel_posix``.
    """
    return soft_test_lines if rel_posix.startswith("tests/") else soft_code_lines


def reduction_hint_for_path(rel_posix: str) -> str:
    """Return concise decomposition advice matched to the file's layer.

    Args:
        rel_posix: Repo-relative POSIX path string.

    Returns:
        Short actionable refactoring hint string.
    """
    if rel_posix.startswith("tests/"):
        return "split by topic into tests/<pkg>/<topic>_test.py + shared fixtures"
    if rel_posix.startswith("scripts/"):
        return "hoist core logic into src/stepcovnet/ and keep thin CLI wrapper"
    if rel_posix.startswith("tools/"):
        return "split by responsibility into sibling modules under tools/"
    return (
        "split by responsibility into a package/sibling modules with public re-exports"
    )


def _is_target_python_rel(rel: pathlib.Path) -> bool:
    if _SKIP_DIRS & set(rel.parts):
        return False
    if rel.suffix != ".py":
        return False
    if len(rel.parts) == 1:
        return True
    return rel.parts[0] in TARGET_DIRS


def iter_python_files(repo_root: pathlib.Path) -> list[pathlib.Path]:
    """Return sorted Python files across repo root, ``src/``, ``scripts/``, ``tools/``, and ``tests/``.

    Args:
        repo_root: Repository root directory.

    Returns:
        Sorted list of discovered Python file paths.
    """
    candidates: list[pathlib.Path] = list(repo_root.glob("*.py"))
    for dirname in TARGET_DIRS:
        subdir = repo_root / dirname
        if subdir.is_dir():
            candidates.extend(subdir.rglob("*.py"))

    filtered: list[pathlib.Path] = []
    seen: set[str] = set()
    for path in candidates:
        if not path.is_file():
            continue
        rel = path.relative_to(repo_root)
        if not _is_target_python_rel(rel):
            continue
        rel_posix = rel.as_posix()
        if rel_posix not in seen:
            seen.add(rel_posix)
            filtered.append(path)
    filtered.sort(key=lambda p: p.relative_to(repo_root).as_posix())
    return filtered


def git_changed_python_files(
    repo_root: pathlib.Path, *, diff_base: str | None = None
) -> list[pathlib.Path]:
    """Return sorted modified/untracked target Python files from ``git``.

    Args:
        repo_root: Repository root directory.
        diff_base: Optional base git ref to also include committed changes in
            ``<diff_base>...HEAD``.

    Returns:
        Sorted list of existing changed Python file paths under target dirs.
    """
    seen_rel: set[str] = set()
    status_proc = subprocess.run(
        ["git", "status", "--porcelain", "-uall"],
        cwd=repo_root,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    if status_proc.returncode == 0:
        for raw_line in status_proc.stdout.splitlines():
            if len(raw_line) < 4:
                continue
            if raw_line[:2].strip() == "D":
                continue
            path_part = raw_line[3:].strip()
            if " -> " in path_part:
                path_part = path_part.split(" -> ", 1)[1].strip()
            cleaned = path_part.strip('"').replace("\\", "/").lstrip("./")
            if cleaned:
                seen_rel.add(cleaned)

    if diff_base:
        diff_proc = subprocess.run(
            ["git", "diff", "--name-only", "--diff-filter=ACMR", f"{diff_base}...HEAD"],
            cwd=repo_root,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        if diff_proc.returncode == 0:
            for raw_line in diff_proc.stdout.splitlines():
                cleaned = raw_line.strip().strip('"').replace("\\", "/").lstrip("./")
                if cleaned:
                    seen_rel.add(cleaned)

    paths: list[pathlib.Path] = []
    for rel_str in sorted(seen_rel):
        rel = pathlib.PurePosixPath(rel_str)
        rel_path = pathlib.Path(*rel.parts)
        if not _is_target_python_rel(rel_path):
            continue
        candidate = repo_root / rel_path
        if candidate.is_file():
            paths.append(candidate)
    return paths


def git_head_line_count(repo_root: pathlib.Path, rel_posix: str) -> int | None:
    """Return the line count of ``rel_posix`` at ``HEAD``, or ``None`` if untracked.

    Args:
        repo_root: Repository root directory.
        rel_posix: Repo-relative POSIX path string.

    Returns:
        Line count in ``HEAD`` or ``None`` when unavailable.
    """
    proc = subprocess.run(
        ["git", "show", f"HEAD:{rel_posix}"],
        cwd=repo_root,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    return len(proc.stdout.splitlines())


def count_lines(path: pathlib.Path) -> int:
    """Return the line count of a UTF-8 Python source file.

    Args:
        path: Path to the Python file.

    Returns:
        Number of lines in ``path``.
    """
    return len(path.read_text(encoding="utf-8").splitlines())


def group_key_for_path(rel_posix: str) -> str:
    """Return a package/directory group label for backlog summarization.

    Args:
        rel_posix: Repo-relative POSIX path string.

    Returns:
        Short group key such as ``src/stepcovnet/selection/`` or ``scripts/``.
    """
    parts = pathlib.PurePosixPath(rel_posix).parts
    if len(parts) >= 3 and parts[0] == "src" and parts[1] == "stepcovnet":
        return f"src/stepcovnet/{parts[2]}/" if len(parts) >= 4 else "src/stepcovnet/"
    if len(parts) >= 2 and parts[0] == "tests":
        return f"tests/{parts[1]}/" if len(parts) >= 3 else "tests/"
    if len(parts) >= 2:
        return f"{parts[0]}/"
    return "root"


def evaluate_files(
    repo_root: pathlib.Path,
    paths: list[pathlib.Path],
    *,
    include_head_delta: bool = False,
    soft_code_lines: int = SOFT_CODE_LINES,
    soft_test_lines: int = SOFT_TEST_LINES,
) -> AuditResult:
    """Evaluate Python files against soft size targets and group backlog totals.

    Args:
        repo_root: Repository root directory.
        paths: Python file paths to inspect.
        include_head_delta: Whether to query ``HEAD`` line counts for delta display.
        soft_code_lines: Soft limit for non-test Python files.
        soft_test_lines: Soft limit for ``tests/`` Python files.

    Returns:
        Structured ``AuditResult`` with soft hints and group summaries.
    """
    hints: list[FileSizeHint] = []
    excess_lines = 0
    by_group_mut: dict[str, list[int]] = {}

    for path in paths:
        rel = path.relative_to(repo_root).as_posix()
        lines = count_lines(path)
        limit = soft_limit_for_path(
            rel, soft_code_lines=soft_code_lines, soft_test_lines=soft_test_lines
        )
        if lines <= limit:
            continue
        excess = lines - limit
        excess_lines += excess
        head_delta: int | None = None
        if include_head_delta:
            head_lines = git_head_line_count(repo_root, rel)
            if head_lines is not None:
                head_delta = lines - head_lines
        hints.append(
            FileSizeHint(
                rel_posix=rel,
                lines=lines,
                soft_limit=limit,
                head_delta=head_delta,
                suggestion=reduction_hint_for_path(rel),
            )
        )
        group = group_key_for_path(rel)
        bucket = by_group_mut.setdefault(group, [0, 0])
        bucket[0] += 1
        bucket[1] += excess

    hints.sort(key=lambda h: (-h.lines, h.rel_posix))
    by_group = {k: (v[0], v[1]) for k, v in by_group_mut.items()}
    return AuditResult(
        hints=hints,
        total_files=len(paths),
        excess_lines=excess_lines,
        by_group=by_group,
    )


def _format_hint_line(hint: FileSizeHint) -> str:
    delta_str = (
        f" ({hint.head_delta:+d} vs HEAD)" if hint.head_delta is not None else ""
    )
    return (
        f"[SIZE HINT] {hint.rel_posix}: {hint.lines} lines{delta_str} "
        f"(soft {hint.soft_limit}) — {hint.suggestion}"
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Report non-blocking soft file-size hints and reduction backlog."
    )
    parser.add_argument(
        "--changed",
        action="store_true",
        help="Check only modified/untracked Python files vs HEAD.",
    )
    parser.add_argument(
        "--diff-base",
        default=None,
        help="Optional git ref (e.g. origin/master) included with --changed.",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="Print per-package backlog summary and top largest files.",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=15,
        help="Maximum number of hinted files to print (default: 15).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 if any inspected file exceeds its soft limit.",
    )
    parser.add_argument(
        "--repo-root",
        default=str(REPO),
        help="Optional repository root override (primarily for tests).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the soft file-size hint and backlog report CLI.

    Args:
        argv: Optional CLI argument list.

    Returns:
        Process exit code (``0`` by default; ``1`` only when ``--strict`` is set
        and inspected files exceed their soft limits).
    """
    args = _parse_args(argv)
    repo_root = pathlib.Path(args.repo_root).resolve()
    paths = (
        git_changed_python_files(repo_root, diff_base=args.diff_base)
        if args.changed
        else iter_python_files(repo_root)
    )
    result = evaluate_files(repo_root, paths, include_head_delta=bool(args.changed))
    scope = "changed Python files" if args.changed else "Python files"
    print(
        f"Checked {result.total_files} {scope} "
        f"({len(result.hints)} over soft hint {SOFT_CODE_LINES}/{SOFT_TEST_LINES}; "
        f"{result.excess_lines} excess lines)."
    )

    if args.report and result.by_group:
        print("\nPackage backlog (over soft hint):")
        ranked_groups = sorted(
            result.by_group.items(), key=lambda kv: (-kv[1][1], kv[0])
        )
        for group, (count, excess) in ranked_groups:
            print(f"  {group:30s} {count:2d} files  (+{excess:5d} lines)")

    shown = result.hints if args.changed else result.hints[: max(args.top, 0)]
    if shown:
        print()
        for hint in shown:
            print(_format_hint_line(hint))

    return 1 if (args.strict and result.hints) else 0


if __name__ == "__main__":
    raise SystemExit(main())
