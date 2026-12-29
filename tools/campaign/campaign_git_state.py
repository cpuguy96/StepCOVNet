"""Offline git push-state inspection that filters superseded local commits."""

from __future__ import annotations

import dataclasses
import datetime
import os
import pathlib
import subprocess
from typing import Any

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_FIELD_SEP = "\x1f"
_MAX_UPSTREAM_SCAN = 200
_GIT_SCRUB_ENV_KEYS = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_COMMON_DIR",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
)

__all__ = ["probe_git_state"]


@dataclasses.dataclass(frozen=True)
class _CommitMeta:
    """Compact git commit metadata extracted via a single ``git log`` call.

    Attributes:
        sha: Full 40-character commit object hash.
        author_email: Lowercased author email address.
        author_ts: Author UNIX timestamp in seconds, or ``None`` if unparseable.
        committer_ts: Committer UNIX timestamp in seconds, or ``None`` if unparseable.
        subject: First-line commit subject.
    """

    sha: str
    author_email: str
    author_ts: int | None
    committer_ts: int | None
    subject: str


def _run_git(
    repo_root: pathlib.Path,
    *args: str,
    input_text: str | None = None,
) -> str | None:
    """Run a bounded offline git command and return stripped stdout on success.

    Args:
        repo_root: Git working tree directory.
        *args: Git subcommand and arguments.
        input_text: Optional UTF-8 stdin text for plumbing commands.

    Returns:
        Stripped stdout string if git exits 0, otherwise ``None``.
    """
    clean_env = {k: v for k, v in os.environ.items() if k not in _GIT_SCRUB_ENV_KEYS}
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(repo_root),
            env=clean_env,
            input=input_text,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def _parse_int(raw: str) -> int | None:
    """Parse an integer timestamp string or return ``None`` on failure.

    Args:
        raw: Raw string token from git output.

    Returns:
        Parsed integer value, or ``None`` when invalid.
    """
    try:
        return int(raw.strip())
    except ValueError:
        return None


def _parse_commit_lines(raw: str) -> list[_CommitMeta]:
    """Parse ``%H%x1f%ae%x1f%at%x1f%ct%x1f%s`` lines into commit records.

    Args:
        raw: Multi-line output from ``git log``.

    Returns:
        Ordered list of parsed :class:`_CommitMeta` entries.
    """
    commits: list[_CommitMeta] = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        parts = line.split(_FIELD_SEP, 4)
        if len(parts) != 5:
            continue
        sha, author_email, author_ts_s, committer_ts_s, subject = parts
        sha = sha.strip()
        if not sha:
            continue
        commits.append(
            _CommitMeta(
                sha=sha,
                author_email=author_email.strip().lower(),
                author_ts=_parse_int(author_ts_s),
                committer_ts=_parse_int(committer_ts_s),
                subject=subject.strip(),
            )
        )
    return commits


def _list_commit_files(repo_root: pathlib.Path, sha: str) -> frozenset[str]:
    """Return the set of repository paths modified by commit ``sha``.

    Args:
        repo_root: Git working tree directory.
        sha: Commit hash to inspect.

    Returns:
        Frozen set of touched repo-relative paths (empty on error/merge/empty).
    """
    out = _run_git(
        repo_root, "diff-tree", "--no-commit-id", "--name-only", "-r", "--root", sha
    )
    if not out:
        return frozenset()
    return frozenset(line.strip() for line in out.splitlines() if line.strip())


def _is_doc_path(rel_path: str) -> bool:
    """Return whether ``rel_path`` is a Markdown/docs file allowed to vary on amend."""
    norm = rel_path.strip('"').replace("\\", "/")
    return norm.startswith("docs/") or norm.lower().endswith(".md")


def _paths_patch_id(
    repo_root: pathlib.Path,
    sha: str,
    paths: list[str],
) -> str | None:
    """Compute a stable git patch-ID for ``sha`` restricted to ``paths``.

    Args:
        repo_root: Git working tree directory.
        sha: Commit hash to diff against its first parent (or empty tree for root).
        paths: Sorted repository-relative paths to include in the diff.

    Returns:
        Stable patch-ID hex digest, or ``None`` if unavailable.
    """
    diff_out = _run_git(
        repo_root,
        "diff-tree",
        "--no-commit-id",
        "-p",
        "--root",
        sha,
        "--",
        *paths,
    )
    if not diff_out:
        return None
    pid_out = _run_git(repo_root, "patch-id", "--stable", input_text=diff_out)
    if not pid_out:
        return None
    return pid_out.split()[0]


def _non_doc_patches_match(
    repo_root: pathlib.Path,
    local_sha: str,
    upstream_sha: str,
    local_files: frozenset[str],
) -> bool:
    """Verify every non-doc file touched by ``local_sha`` matches ``upstream_sha``.

    Allows regenerated Markdown/index files (e.g. ``EXPERIMENT_LOG.md`` or
    ``EXP-*.md``) to differ on upstream rebase+amend while ensuring zero
    unlanded code/config/script/test changes can ever be suppressed.

    Args:
        repo_root: Git working tree directory.
        local_sha: Local commit hash.
        upstream_sha: Candidate upstream commit hash.
        local_files: File set touched by ``local_sha``.

    Returns:
        ``True`` if there are no non-doc files or their combined stable patch-ID
        matches identically between ``local_sha`` and ``upstream_sha``.
    """
    code_files = sorted(f for f in local_files if not _is_doc_path(f))
    if not code_files:
        return True
    c_pid = _paths_patch_id(repo_root, local_sha, code_files)
    if not c_pid:
        return False
    u_pid = _paths_patch_id(repo_root, upstream_sha, code_files)
    return u_pid == c_pid


def _find_superseded_shas(
    repo_root: pathlib.Path,
    upstream: str,
    ahead_commits: list[_CommitMeta],
) -> set[str]:
    """Identify local commits already landed on ``upstream`` without false negatives.

    A commit ``C`` in ``upstream..HEAD`` is considered superseded only when:
    1. ``git cherry <upstream> HEAD`` marks ``C`` with ``-`` (exact patch-ID match), OR
    2. A distinct upstream commit ``U`` in ``HEAD..<upstream>`` has identical
       immutable ``(author_email, author_ts, subject)``, a strictly newer
       committer timestamp (``U.committer_ts > C.committer_ts``, preventing local
       post-push ``git commit --amend`` from ever being suppressed), touches a
       superset of ``C``'s non-empty file set, and matches ``C``'s exact stable
       patch-ID across all non-doc/code files (matched 1-to-1).

    Args:
        repo_root: Git working tree directory.
        upstream: Resolved upstream ref name (e.g. ``"origin/master"``).
        ahead_commits: Local commits in ``upstream..HEAD``.

    Returns:
        Set of commit SHAs from ``ahead_commits`` proven superseded on ``upstream``.
    """
    superseded: set[str] = set()
    cherry_raw = _run_git(repo_root, "cherry", upstream, "HEAD")
    if cherry_raw:
        for line in cherry_raw.splitlines():
            parts = line.strip().split()
            if len(parts) >= 2 and parts[0] == "-":
                superseded.add(parts[1])

    remaining = [c for c in ahead_commits if c.sha not in superseded]
    if not remaining:
        return superseded

    upstream_raw = _run_git(
        repo_root,
        "log",
        f"-n{_MAX_UPSTREAM_SCAN}",
        f"--format=%H{_FIELD_SEP}%ae{_FIELD_SEP}%at{_FIELD_SEP}%ct{_FIELD_SEP}%s",
        f"HEAD..{upstream}",
    )
    if not upstream_raw:
        return superseded

    by_identity: dict[tuple[str, int, str], list[_CommitMeta]] = {}
    for u_meta in _parse_commit_lines(upstream_raw):
        if u_meta.author_ts is None or u_meta.committer_ts is None:
            continue
        key = (u_meta.author_email, u_meta.author_ts, u_meta.subject)
        by_identity.setdefault(key, []).append(u_meta)

    upstream_files_cache: dict[str, frozenset[str]] = {}
    consumed_upstream: set[str] = set()
    for c_meta in remaining:
        if c_meta.author_ts is None or c_meta.committer_ts is None:
            continue
        candidates = by_identity.get(
            (c_meta.author_email, c_meta.author_ts, c_meta.subject)
        )
        if not candidates:
            continue
        newer_candidates = [
            u
            for u in candidates
            if u.sha not in consumed_upstream
            and u.committer_ts is not None
            and u.committer_ts > c_meta.committer_ts
        ]
        if not newer_candidates:
            continue
        c_files = _list_commit_files(repo_root, c_meta.sha)
        if not c_files:
            continue
        for u_meta in newer_candidates:
            u_files = upstream_files_cache.get(u_meta.sha)
            if u_files is None:
                u_files = _list_commit_files(repo_root, u_meta.sha)
                upstream_files_cache[u_meta.sha] = u_files
            if c_files <= u_files and _non_doc_patches_match(
                repo_root, c_meta.sha, u_meta.sha, c_files
            ):
                superseded.add(c_meta.sha)
                consumed_upstream.add(u_meta.sha)
                break
    return superseded


def probe_git_state(
    repo_root: pathlib.Path | None = None,
    *,
    now_utc: datetime.datetime | None = None,
) -> dict[str, Any] | None:
    """Inspect local git ahead count and oldest unpushed commit age without network.

    Excludes local commits already landed on ``upstream`` via exact patch-ID
    match (``git cherry``) or strictly newer rebased/amended upstream commits
    matching all non-doc hunks, while surfacing raw and superseded counts for
    diagnostics.

    Args:
        repo_root: Git working tree directory (defaults to repository root).
        now_utc: Optional reference UTC timestamp.

    Returns:
        Dictionary with ``upstream``, ``commits_ahead``, ``hours_since_push``,
        ``raw_commits_ahead``, and ``superseded_commits_ahead``, or ``None`` if
        git/upstream state cannot be determined locally.
    """
    root = repo_root or _REPO_ROOT
    upstream = _run_git(
        root, "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"
    )
    if not upstream:
        for candidate in ("origin/master", "origin/main"):
            if _run_git(root, "rev-parse", "--verify", candidate) is not None:
                upstream = candidate
                break
    if not upstream:
        return None

    ahead_raw = _run_git(
        root,
        "log",
        f"--format=%H{_FIELD_SEP}%ae{_FIELD_SEP}%at{_FIELD_SEP}%ct{_FIELD_SEP}%s",
        "--reverse",
        f"{upstream}..HEAD",
    )
    if ahead_raw is None:
        return None

    ahead_commits = _parse_commit_lines(ahead_raw)
    raw_ahead = len(ahead_commits)
    if raw_ahead <= 0:
        return {
            "upstream": upstream,
            "commits_ahead": 0,
            "hours_since_push": 0.0,
            "raw_commits_ahead": 0,
            "superseded_commits_ahead": 0,
        }

    superseded = _find_superseded_shas(root, upstream, ahead_commits)
    unpushed = [c for c in ahead_commits if c.sha not in superseded]
    commits_ahead = len(unpushed)
    superseded_count = raw_ahead - commits_ahead
    if commits_ahead <= 0:
        return {
            "upstream": upstream,
            "commits_ahead": 0,
            "hours_since_push": 0.0,
            "raw_commits_ahead": raw_ahead,
            "superseded_commits_ahead": superseded_count,
        }

    valid_ts = [c.committer_ts for c in unpushed if c.committer_ts is not None]
    oldest_ts = min(valid_ts) if valid_ts else None
    hours_since_push: float | None = None
    if oldest_ts is not None:
        ref_now = (now_utc or datetime.datetime.now(datetime.UTC)).timestamp()
        hours_since_push = round(max(0.0, (ref_now - oldest_ts) / 3600.0), 3)
    return {
        "upstream": upstream,
        "commits_ahead": commits_ahead,
        "hours_since_push": hours_since_push,
        "raw_commits_ahead": raw_ahead,
        "superseded_commits_ahead": superseded_count,
    }
