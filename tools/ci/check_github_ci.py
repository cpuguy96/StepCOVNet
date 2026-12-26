#!/usr/bin/env python3
"""Deterministic GitHub Actions CI status checker and bounded waiter.

Queries the GitHub REST API for workflow runs and job/step outcomes on a git
commit without external CLI dependencies (such as ``gh`` or ``gh.exe``, which
can hang reading stdin under WSL) or ad-hoc ``curl`` shell snippets.

Exit codes:
    0: All matched workflow runs completed with ``success``.
    1: At least one matched workflow run or job failed/cancelled/timed out.
    2: Matched workflow runs are still queued/in-progress (or not yet registered).
    3: Local git or remote GitHub API error.

Usage:
    python scripts/check_github_ci.py
    python scripts/check_github_ci.py --wait --poll-interval 20 --timeout 600
    python scripts/check_github_ci.py --sha 016d0e3 --all-workflows --json
"""

from __future__ import annotations

import argparse
import collections.abc
import json
import re
import subprocess
import sys
import time
import urllib.error
from typing import Any

from tools.ci import github_ci_http, github_ci_report, github_ci_security

EXIT_SUCCESS = 0
EXIT_FAILURE = 1
EXIT_PENDING = 2
EXIT_ERROR = 3

DEFAULT_WORKFLOW = "Pre-Submit Checks"
DEFAULT_WARN_RUN_SECONDS = 180.0
DEFAULT_WARN_JOB_SECONDS = 150.0

_FAILURE_CONCLUSIONS = frozenset(
    {"failure", "cancelled", "timed_out", "action_required", "startup_failure"}
)
_GITHUB_HTTPS_RE = re.compile(
    r"^https?://(?:[^@/]+@)?github\.com/([^/]+/[^/]+?)(?:\.git)?/?$"
)
_GITHUB_SSH_RE = re.compile(
    r"^(?:ssh://)?git@github\.com[:/]([^/]+/[^/]+?)(?:\.git)?/?$"
)


def parse_github_repo_from_remote(remote_url: str) -> str:
    """Extract ``owner/repo`` from a GitHub HTTPS or SSH git remote URL.

    Args:
        remote_url: Remote URL string (e.g. ``https://github.com/o/r.git`` or
            ``git@github.com:o/r.git``).

    Returns:
        Normalized ``owner/repo`` string.

    Raises:
        ValueError: If ``remote_url`` is not a recognized GitHub remote URL.
    """
    cleaned = remote_url.strip()
    for pattern in (_GITHUB_HTTPS_RE, _GITHUB_SSH_RE):
        match = pattern.match(cleaned)
        if match:
            return match.group(1)
    raise ValueError(f"Unrecognized GitHub remote URL: {remote_url!r}")


def _run_git(args: collections.abc.Sequence[str]) -> str:
    """Execute a read-only git command with stdin detached and bounded timeout.

    Args:
        args: Git subcommand and arguments.

    Returns:
        Stripped stdout text.

    Raises:
        ValueError: If git fails or times out.
    """
    try:
        proc = subprocess.run(
            ["git", *args],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=10.0,
            check=True,
        )
    except (subprocess.SubprocessError, OSError) as exc:
        raise ValueError(f"Failed to run `git {' '.join(args)}`: {exc}") from exc
    return proc.stdout.strip()


def resolve_repo_and_sha(repo: str | None, sha: str | None) -> tuple[str, str]:
    """Resolve target ``owner/repo`` and commit SHA from args or local git.

    Args:
        repo: Optional explicit ``owner/repo`` slug.
        sha: Optional full or short commit SHA (defaults to ``HEAD``).

    Returns:
        Tuple ``(owner_repo, sha_str)``.

    Raises:
        ValueError: If repository slug or commit SHA cannot be resolved.
    """
    resolved_repo = (
        repo.strip()
        if repo and repo.strip()
        else parse_github_repo_from_remote(_run_git(["remote", "get-url", "origin"]))
    )
    resolved_sha = (
        sha.strip() if sha and sha.strip() else _run_git(["rev-parse", "HEAD"])
    )
    if "/" not in resolved_repo:
        raise ValueError(f"Expected 'owner/repo' slug, got {resolved_repo!r}")
    if not resolved_sha:
        raise ValueError("Commit SHA must be non-empty")
    return resolved_repo, resolved_sha


clear_cached_github_token = github_ci_http.clear_cached_github_token
resolve_github_token = github_ci_http.resolve_github_token
CrossHostAuthStripRedirectHandler = github_ci_http.CrossHostAuthStripRedirectHandler
_build_github_headers = github_ci_http._build_github_headers
fetch_github_json = github_ci_http.fetch_github_json
fetch_github_annotations = github_ci_http.fetch_github_annotations
fetch_github_text = github_ci_http.fetch_github_text


_parse_iso_timestamp = github_ci_report._parse_iso_timestamp
_parse_duration_seconds = github_ci_report._parse_duration_seconds
_format_duration = github_ci_report._format_duration
_parse_annotation = github_ci_report._parse_annotation
_filter_failure_annotations = github_ci_report._filter_failure_annotations
_extract_warning_annotations = github_ci_report._extract_warning_annotations
_select_latest_runs_per_workflow = github_ci_report._select_latest_runs_per_workflow
format_status_report = github_ci_report.format_status_report


def _summarize_run_jobs(
    run: dict[str, Any],
    *,
    repo: str,
    http_timeout: float,
    token: str | None,
    fetcher: collections.abc.Callable[..., dict[str, Any]],
    annotations_fetcher: collections.abc.Callable[..., list[dict[str, Any]]]
    | None = None,
    log_fetcher: collections.abc.Callable[..., str] | None = None,
    include_annotations: bool = True,
    include_logs: bool = False,
    log_lines: int = 40,
) -> tuple[list[dict[str, Any]], float | None]:
    """Summarize jobs/steps for a workflow run using script-level fetchers."""
    return github_ci_report._summarize_run_jobs(
        run,
        repo=repo,
        http_timeout=http_timeout,
        token=token,
        fetcher=fetcher,
        annotations_fetcher=(
            fetch_github_annotations
            if annotations_fetcher is None
            else annotations_fetcher
        ),
        log_fetcher=fetch_github_text if log_fetcher is None else log_fetcher,
        include_annotations=include_annotations,
        include_logs=include_logs,
        log_lines=log_lines,
    )


def inspect_ci_status(
    *,
    repo: str,
    sha: str,
    workflow: str | None = DEFAULT_WORKFLOW,
    all_workflows: bool = False,
    per_page: int = 20,
    http_timeout: float = 15.0,
    token: str | None = None,
    fetcher: collections.abc.Callable[..., dict[str, Any]] | None = None,
    annotations_fetcher: collections.abc.Callable[..., list[dict[str, Any]]]
    | None = None,
    log_fetcher: collections.abc.Callable[..., str] | None = None,
    include_annotations: bool = True,
    include_logs: bool = False,
    log_lines: int = 60,
) -> dict[str, Any]:
    """Query GitHub Actions runs and jobs for ``sha`` and compute status code.

    Args:
        repo: GitHub ``owner/repo`` slug.
        sha: Full 40-char commit SHA or unambiguous prefix.
        workflow: Target workflow name (ignored when ``all_workflows=True``).
        all_workflows: Inspect every triggered workflow on ``sha``.
        per_page: GitHub Actions runs pagination count.
        http_timeout: Per-request HTTP timeout in seconds.
        token: Optional GitHub API bearer token.
        fetcher: JSON fetch callable matching :func:`fetch_github_json`.
        annotations_fetcher: List fetch callable matching
            :func:`fetch_github_annotations`.
        log_fetcher: Text fetch callable matching :func:`fetch_github_text`.
        include_annotations: Fetch check-run annotations on failed jobs.
        include_logs: Fetch failed job log tails when token is available.
        log_lines: Trailing line cap for ``include_logs=True``.

    Returns:
        Structured CI status report containing ``repo``, ``sha``, ``state``,
        ``exit_code``, and ``runs``.
    """
    resolved_fetcher = fetch_github_json if fetcher is None else fetcher
    base_url = f"https://api.github.com/repos/{repo}/actions/runs"
    recent_url = f"{base_url}?per_page={int(per_page)}"
    if len(sha) >= 40:
        runs_url = f"{base_url}?head_sha={sha}&per_page={int(per_page)}"
        runs_payload = resolved_fetcher(runs_url, timeout=http_timeout, token=token)
        if not runs_payload.get("workflow_runs"):
            runs_payload = resolved_fetcher(
                recent_url, timeout=http_timeout, token=token
            )
    else:
        runs_payload = resolved_fetcher(recent_url, timeout=http_timeout, token=token)
    matched = [
        r
        for r in runs_payload.get("workflow_runs", [])
        if str(r.get("head_sha") or "").startswith(sha)
    ]
    if not all_workflows and workflow:
        matched = [r for r in matched if r.get("name") == workflow]

    selected_runs = _select_latest_runs_per_workflow(matched)
    if not selected_runs:
        return {
            "repo": repo,
            "sha": sha,
            "workflow_filter": None if all_workflows else workflow,
            "state": "pending",
            "exit_code": EXIT_PENDING,
            "runs": [],
        }

    run_summaries: list[dict[str, Any]] = []
    any_failure = False
    any_pending = False

    for run in selected_runs:
        jobs, wall_clock_sec = _summarize_run_jobs(
            run,
            repo=repo,
            http_timeout=http_timeout,
            token=token,
            fetcher=resolved_fetcher,
            annotations_fetcher=annotations_fetcher,
            log_fetcher=log_fetcher,
            include_annotations=include_annotations,
            include_logs=include_logs,
            log_lines=log_lines,
        )
        run_status = str(run.get("status") or "")
        run_conclusion = run.get("conclusion")
        run_failed = run_conclusion in _FAILURE_CONCLUSIONS or any(
            j.get("conclusion") in _FAILURE_CONCLUSIONS for j in jobs
        )
        run_completed = run_status == "completed" and run_conclusion == "success"
        if run_failed:
            any_failure = True
        elif not run_completed:
            any_pending = True

        run_summaries.append(
            {
                "id": int(run.get("id") or 0),
                "name": str(run.get("name") or ""),
                "head_sha": str(run.get("head_sha") or ""),
                "status": run_status,
                "conclusion": run_conclusion,
                "wall_clock_sec": wall_clock_sec,
                "html_url": str(run.get("html_url") or ""),
                "jobs": jobs,
            }
        )

    if any_failure:
        state = "failure"
        exit_code = EXIT_FAILURE
    elif any_pending:
        state = "pending"
        exit_code = EXIT_PENDING
    else:
        state = "success"
        exit_code = EXIT_SUCCESS

    return {
        "repo": repo,
        "sha": sha,
        "workflow_filter": None if all_workflows else workflow,
        "state": state,
        "exit_code": exit_code,
        "runs": run_summaries,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Check GitHub Actions workflow and job statuses for a commit SHA."
        ),
    )
    parser.add_argument(
        "--repo",
        default=None,
        help="GitHub owner/repo slug (default: inferred from git origin).",
    )
    parser.add_argument(
        "--sha",
        default=None,
        help="Commit SHA or prefix to inspect (default: git rev-parse HEAD).",
    )
    parser.add_argument(
        "--workflow",
        default=DEFAULT_WORKFLOW,
        help=f"Workflow name to filter (default: {DEFAULT_WORKFLOW!r}).",
    )
    parser.add_argument(
        "--all-workflows",
        action="store_true",
        default=False,
        help="Inspect every workflow run triggered on the commit instead of one.",
    )
    parser.add_argument(
        "--wait",
        action="store_true",
        default=False,
        help="Poll until all matched runs finish cleanly or --timeout expires.",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=20.0,
        help="Seconds between polls when --wait is enabled (default: 20.0).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=600.0,
        help="Maximum wait duration in seconds when --wait is enabled (default: 600).",
    )
    parser.add_argument(
        "--http-timeout",
        type=float,
        default=15.0,
        help="HTTP request timeout in seconds per GitHub API call (default: 15.0).",
    )
    parser.add_argument(
        "--logs",
        action="store_true",
        default=False,
        help=(
            "Include failed job log tails when authenticated "
            "(GITHUB_TOKEN, GH_TOKEN, or git credential fill)."
        ),
    )
    parser.add_argument(
        "--log-lines",
        type=int,
        default=60,
        help="Number of trailing lines per failed job with --logs (default: 60).",
    )
    parser.add_argument(
        "--warn-run-seconds",
        type=float,
        default=DEFAULT_WARN_RUN_SECONDS,
        help=(
            "Warn when workflow wall-clock duration exceeds this many seconds "
            f"(default: {int(DEFAULT_WARN_RUN_SECONDS)}; 0 disables)."
        ),
    )
    parser.add_argument(
        "--warn-job-seconds",
        type=float,
        default=DEFAULT_WARN_JOB_SECONDS,
        help=(
            "Warn when any job duration exceeds this many seconds "
            f"(default: {int(DEFAULT_WARN_JOB_SECONDS)}; 0 disables)."
        ),
    )
    parser.add_argument(
        "--security-alerts",
        action="store_true",
        default=False,
        help=(
            "Also inspect open GitHub Dependabot and Code Scanning alerts and "
            "fail (exit 1) if any remain open."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Emit machine-readable JSON output.",
    )
    return parser


def _status_fingerprint(report: dict[str, Any]) -> tuple[Any, ...]:
    """Build compact state signature so ``--wait`` only prints when status changes."""
    return (
        report.get("state"),
        tuple(
            (
                run.get("id"),
                run.get("status"),
                run.get("conclusion"),
                tuple(
                    (job.get("name"), job.get("status"), job.get("conclusion"))
                    for job in run.get("jobs", [])
                ),
            )
            for run in report.get("runs", [])
        ),
    )


def run_check(
    argv: collections.abc.Sequence[str] | None = None,
    *,
    fetcher: collections.abc.Callable[..., dict[str, Any]] | None = None,
    annotations_fetcher: collections.abc.Callable[..., list[dict[str, Any]]]
    | None = None,
    log_fetcher: collections.abc.Callable[..., str] | None = None,
    sleep_fn: collections.abc.Callable[[float], None] | None = None,
    clock_fn: collections.abc.Callable[[], float] | None = None,
) -> int:
    """Run the CLI entrypoint cleanly with injectable network and timing hooks.

    Args:
        argv: Optional CLI argument list.
        fetcher: JSON fetch callable matching :func:`fetch_github_json`.
        annotations_fetcher: Optional list fetch callable matching
            :func:`fetch_github_annotations`.
        log_fetcher: Optional text fetch callable matching
            :func:`fetch_github_text`.
        sleep_fn: Sleep callable used in ``--wait`` polling loops.
        clock_fn: Monotonic clock callable used for ``--wait`` deadlines.

    Returns:
        Process exit code (0 success, 1 failure, 2 pending, 3 error).
    """
    resolved_fetcher = fetch_github_json if fetcher is None else fetcher
    resolved_sleep = time.sleep if sleep_fn is None else sleep_fn
    resolved_clock = time.monotonic if clock_fn is None else clock_fn
    args = _build_parser().parse_args(argv)
    try:
        repo, sha = resolve_repo_and_sha(args.repo, args.sha)
    except ValueError as exc:
        print(f"[github ci] error: {exc}", file=sys.stderr, flush=True)
        return EXIT_ERROR

    deadline = resolved_clock() + max(0.0, float(args.timeout))
    last_fingerprint: tuple[Any, ...] | None = None

    while True:
        try:
            report = inspect_ci_status(
                repo=repo,
                sha=sha,
                workflow=args.workflow,
                all_workflows=bool(args.all_workflows),
                http_timeout=float(args.http_timeout),
                fetcher=resolved_fetcher,
                annotations_fetcher=annotations_fetcher,
                log_fetcher=log_fetcher,
                include_logs=bool(args.logs),
                log_lines=int(args.log_lines),
            )
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            print(f"[github ci] error: {exc}", file=sys.stderr, flush=True)
            return EXIT_ERROR

        code = int(report["exit_code"])
        fingerprint = _status_fingerprint(report)
        is_terminal = code in (EXIT_SUCCESS, EXIT_FAILURE)
        remaining = deadline - resolved_clock()

        if not args.wait or is_terminal or remaining <= 0.0:
            if args.security_alerts and code != EXIT_PENDING:
                try:
                    sec_report = github_ci_security.inspect_security_alerts(
                        repo=repo,
                        http_timeout=float(args.http_timeout),
                        list_fetcher=annotations_fetcher,
                    )
                except (
                    urllib.error.URLError,
                    TimeoutError,
                    OSError,
                    ValueError,
                ) as exc:
                    print(
                        f"[github security] error: {exc}", file=sys.stderr, flush=True
                    )
                    return EXIT_ERROR
                report["security_alerts"] = sec_report
                if sec_report["total_open"] > 0 and code == EXIT_SUCCESS:
                    report["state"] = "failure"
                    report["exit_code"] = EXIT_FAILURE
                    code = EXIT_FAILURE
            if args.json:
                print(json.dumps(report, indent=2), flush=True)
            else:
                text = format_status_report(
                    report,
                    warn_run_seconds=float(args.warn_run_seconds),
                    warn_job_seconds=float(args.warn_job_seconds),
                )
                if report.get("security_alerts") is not None:
                    text = (
                        text
                        + "\n"
                        + github_ci_security.format_security_report(
                            report["security_alerts"]
                        )
                    )
                print(text, flush=True)
            return code

        if fingerprint != last_fingerprint and not args.json:
            print(
                format_status_report(
                    report,
                    warn_run_seconds=float(args.warn_run_seconds),
                    warn_job_seconds=float(args.warn_job_seconds),
                ),
                flush=True,
            )
            last_fingerprint = fingerprint

        resolved_sleep(min(max(0.1, float(args.poll_interval)), remaining))


def main(argv: collections.abc.Sequence[str] | None = None) -> int:
    """CLI entrypoint returning the deterministic CI status exit code."""
    return run_check(argv)


if __name__ == "__main__":
    raise SystemExit(main())
