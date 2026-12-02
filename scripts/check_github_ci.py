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
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any

EXIT_SUCCESS = 0
EXIT_FAILURE = 1
EXIT_PENDING = 2
EXIT_ERROR = 3

DEFAULT_WORKFLOW = "Pre-Submit Checks"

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


def _build_github_headers(*, token: str | None, accept: str) -> dict[str, str]:
    headers = {
        "Accept": accept,
        "User-Agent": "stepcovnet-check-github-ci",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    auth_token = (
        token or os.environ.get("GITHUB_TOKEN", "") or os.environ.get("GH_TOKEN", "")
    ).strip()
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"
    return headers


def fetch_github_json(
    url: str,
    *,
    timeout: float = 15.0,
    token: str | None = None,
) -> dict[str, Any]:
    """Fetch and decode JSON from a GitHub REST API URL with a hard timeout.

    Args:
        url: Full HTTPS GitHub API endpoint URL.
        timeout: Socket timeout in seconds.
        token: Optional bearer token (defaults to ``GITHUB_TOKEN`` / ``GH_TOKEN``).

    Returns:
        Parsed JSON response object.

    Raises:
        ValueError: If the HTTP response is not a JSON object or fails to parse.
        urllib.error.URLError: On network or HTTP error status.
        TimeoutError: If the request exceeds ``timeout``.
    """
    req = urllib.request.Request(
        url,
        headers=_build_github_headers(
            token=token, accept="application/vnd.github+json"
        ),
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(
            f"Expected JSON object from {url}, got {type(payload).__name__}"
        )
    return payload


def fetch_github_annotations(
    url: str,
    *,
    timeout: float = 15.0,
    token: str | None = None,
) -> list[dict[str, Any]]:
    """Fetch check-run annotation entries (JSON array) from GitHub REST API."""
    req = urllib.request.Request(
        url,
        headers=_build_github_headers(
            token=token, accept="application/vnd.github+json"
        ),
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"Expected JSON list from {url}, got {type(payload).__name__}")
    return [item for item in payload if isinstance(item, dict)]


def fetch_github_text(
    url: str,
    *,
    timeout: float = 15.0,
    token: str | None = None,
) -> str:
    """Fetch raw text content (such as job logs when authorized) from GitHub."""
    req = urllib.request.Request(
        url,
        headers=_build_github_headers(
            token=token, accept="application/vnd.github+json"
        ),
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _filter_failure_annotations(
    annotations: collections.abc.Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Keep actionable annotations and drop generic exit-code noise when specifics exist."""
    parsed: list[dict[str, Any]] = []
    for item in annotations:
        path = str(item.get("path") or "")
        title = str(item.get("title") or "")
        message = " ".join(str(item.get("message") or "").split())
        start_line = item.get("start_line")
        line_val = (
            int(start_line) if isinstance(start_line, int) and start_line > 0 else None
        )
        parsed.append(
            {
                "path": path,
                "start_line": line_val,
                "title": title,
                "message": message,
            }
        )
    specific = [
        a
        for a in parsed
        if not (
            a["path"] == ".github"
            and a["title"] == ""
            and a["message"].startswith("Process completed with exit code ")
        )
    ]
    return specific or parsed


def _select_latest_runs_per_workflow(
    runs: collections.abc.Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Keep the most recent run (by ``run_number``, ``id``) per workflow name.

    Args:
        runs: Raw GitHub workflow run dictionaries.

    Returns:
        Sorted list containing at most one latest run per workflow name.
    """
    latest: dict[str, dict[str, Any]] = {}
    for run in runs:
        wf_name = str(run.get("name") or "")
        key = (int(run.get("run_number") or 0), int(run.get("id") or 0))
        prev = latest.get(wf_name)
        if prev is None or key > (
            int(prev.get("run_number") or 0),
            int(prev.get("id") or 0),
        ):
            latest[wf_name] = run
    return [latest[name] for name in sorted(latest)]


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
    log_lines: int = 60,
) -> list[dict[str, Any]]:
    """Fetch and summarize per-job status, failed steps, and annotations.

    Args:
        run: GitHub workflow run dictionary.
        repo: ``owner/repo`` slug.
        http_timeout: Per-request HTTP timeout in seconds.
        token: Optional GitHub API bearer token.
        fetcher: Callable matching ``fetch_github_json``.
        annotations_fetcher: Callable matching ``fetch_github_annotations``.
        log_fetcher: Callable matching ``fetch_github_text``.
        include_annotations: Fetch check-run annotations for failed jobs.
        include_logs: Fetch failed job log tails when auth token is set.
        log_lines: Maximum trailing lines per failed job when ``include_logs=True``.

    Returns:
        List of summarized job dictionaries.
    """
    jobs_url = str(
        run.get("jobs_url")
        or f"https://api.github.com/repos/{repo}/actions/runs/{run.get('id')}/jobs"
    )
    jobs_payload = fetcher(jobs_url, timeout=http_timeout, token=token)
    resolved_ann_fetcher = (
        fetch_github_annotations if annotations_fetcher is None else annotations_fetcher
    )
    resolved_log_fetcher = fetch_github_text if log_fetcher is None else log_fetcher
    auth_token = (
        token or os.environ.get("GITHUB_TOKEN", "") or os.environ.get("GH_TOKEN", "")
    ).strip()

    summarized: list[dict[str, Any]] = []
    for job in jobs_payload.get("jobs", []):
        job_id = int(job.get("id") or 0)
        conclusion = job.get("conclusion")
        failed_steps = [
            str(step.get("name") or "<unnamed step>")
            for step in job.get("steps", [])
            if step.get("conclusion") not in (None, "success", "skipped")
        ]
        job_entry: dict[str, Any] = {
            "id": job_id,
            "name": str(job.get("name") or ""),
            "status": str(job.get("status") or ""),
            "conclusion": conclusion,
            "failed_steps": failed_steps,
        }
        if include_annotations and conclusion in _FAILURE_CONCLUSIONS and job_id > 0:
            ann_url = (
                f"https://api.github.com/repos/{repo}/check-runs/{job_id}/annotations"
                "?per_page=30"
            )
            try:
                raw_anns = resolved_ann_fetcher(
                    ann_url, timeout=http_timeout, token=token
                )
                anns = _filter_failure_annotations(raw_anns)
            except (urllib.error.URLError, TimeoutError, OSError, ValueError):
                anns = []
            if anns:
                job_entry["annotations"] = anns

        if include_logs and conclusion in _FAILURE_CONCLUSIONS and job_id > 0:
            if not auth_token and log_fetcher is None:
                job_entry["log_note"] = (
                    "Set GITHUB_TOKEN or GH_TOKEN to download full Actions job logs."
                )
            else:
                log_url = (
                    f"https://api.github.com/repos/{repo}/actions/jobs/{job_id}/logs"
                )
                try:
                    raw_log = resolved_log_fetcher(
                        log_url, timeout=http_timeout, token=token
                    )
                    tail = raw_log.splitlines()[-max(1, int(log_lines)) :]
                    if tail:
                        job_entry["log_tail"] = tail
                except (
                    urllib.error.URLError,
                    TimeoutError,
                    OSError,
                    ValueError,
                ) as exc:
                    job_entry["log_note"] = f"Unable to fetch job logs: {exc}"

        summarized.append(job_entry)
    return summarized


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
    if len(sha) >= 40:
        runs_url = f"{base_url}?head_sha={sha}&per_page={int(per_page)}"
    else:
        runs_url = f"{base_url}?per_page={int(per_page)}"
    runs_payload = resolved_fetcher(runs_url, timeout=http_timeout, token=token)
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
        jobs = _summarize_run_jobs(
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


def format_status_report(report: dict[str, Any]) -> str:
    """Render a deterministic human-readable summary of a CI status report.

    Args:
        report: Dictionary returned by :func:`inspect_ci_status`.

    Returns:
        Multi-line summary text.
    """
    short_sha = str(report.get("sha") or "")[:7]
    lines = [
        f"[github ci] repo={report.get('repo')} sha={short_sha} "
        f"state={report.get('state')} (exit={report.get('exit_code')})"
    ]
    runs = report.get("runs") or []
    if not runs:
        wf = report.get("workflow_filter") or "all workflows"
        lines.append(f"  no runs found yet for filter={wf!r}")
        return "\n".join(lines)

    for run in runs:
        concl = run.get("conclusion") or "-"
        lines.append(
            f"  run {run['id']} ({run['name']}): "
            f"{run['status']}/{concl} {run['html_url']}"
        )
        for job in run.get("jobs", []):
            j_concl = job.get("conclusion") or "-"
            extra = (
                f" failed_steps={job['failed_steps']}"
                if job.get("failed_steps")
                else ""
            )
            lines.append(f"    - {job['name']}: {job['status']}/{j_concl}{extra}")
            for ann in (job.get("annotations") or [])[:10]:
                loc = ann.get("path") or ""
                if loc and ann.get("start_line"):
                    loc = f"{loc}:{ann['start_line']}"
                title = f"[{ann['title']}] " if ann.get("title") else ""
                loc_prefix = f"{loc} - " if loc else ""
                lines.append(f"      * {title}{loc_prefix}{ann.get('message', '')}")
            if job.get("log_note"):
                lines.append(f"      [logs] {job['log_note']}")
            for log_line in job.get("log_tail") or []:
                lines.append(f"      | {log_line}")
    return "\n".join(lines)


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
        help="Include failed job log tails when GITHUB_TOKEN/GH_TOKEN is set.",
    )
    parser.add_argument(
        "--log-lines",
        type=int,
        default=60,
        help="Number of trailing lines per failed job with --logs (default: 60).",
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
            if args.json:
                print(json.dumps(report, indent=2), flush=True)
            else:
                print(format_status_report(report), flush=True)
            return code

        if fingerprint != last_fingerprint and not args.json:
            print(format_status_report(report), flush=True)
            last_fingerprint = fingerprint

        resolved_sleep(min(max(0.1, float(args.poll_interval)), remaining))


def main(argv: collections.abc.Sequence[str] | None = None) -> int:
    """CLI entrypoint returning the deterministic CI status exit code."""
    return run_check(argv)


if __name__ == "__main__":
    raise SystemExit(main())
