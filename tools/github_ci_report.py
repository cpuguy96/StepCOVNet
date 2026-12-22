"""Job summarization and markdown/text report formatting for GitHub CI checks."""

from __future__ import annotations

import collections.abc
import datetime
import urllib.error
from typing import Any

DEFAULT_WARN_RUN_SECONDS = 180.0
DEFAULT_WARN_JOB_SECONDS = 150.0
_FAILURE_CONCLUSIONS = frozenset(
    {"failure", "cancelled", "timed_out", "action_required", "startup_failure"}
)


def _parse_iso_timestamp(value: Any) -> datetime.datetime | None:
    """Parse an ISO-8601 timestamp string into an aware or naive datetime.

    Args:
        value: Raw timestamp value from a GitHub API payload.

    Returns:
        Parsed :class:`datetime.datetime`, or ``None`` if missing or invalid.
    """
    text = str(value or "").strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return datetime.datetime.fromisoformat(text)
    except ValueError:
        return None


def _parse_duration_seconds(started_at: Any, completed_at: Any) -> float | None:
    """Compute non-negative elapsed seconds between two ISO-8601 timestamps.

    Args:
        started_at: Start timestamp string or ``None``.
        completed_at: Completion timestamp string or ``None``.

    Returns:
        Rounded duration in seconds, or ``None`` if either timestamp is invalid.
    """
    start_dt = _parse_iso_timestamp(started_at)
    end_dt = _parse_iso_timestamp(completed_at)
    if start_dt is None or end_dt is None:
        return None
    return round(max(0.0, (end_dt - start_dt).total_seconds()), 1)


def _format_duration(seconds: float | None) -> str:
    """Format an elapsed duration in seconds as ``44s`` or ``2m 32s``.

    Args:
        seconds: Duration in seconds, or ``None``.

    Returns:
        Formatted duration string, or ``""`` when ``seconds`` is ``None``.
    """
    if seconds is None:
        return ""
    total_secs = int(round(max(0.0, float(seconds))))
    if total_secs < 60:
        return f"{total_secs}s"
    mins, secs = divmod(total_secs, 60)
    return f"{mins}m {secs}s"


def _parse_annotation(item: dict[str, Any]) -> dict[str, Any]:
    """Normalize a GitHub check-run annotation dictionary."""
    start_line = item.get("start_line")
    line_val = (
        int(start_line) if isinstance(start_line, int) and start_line > 0 else None
    )
    return {
        "path": str(item.get("path") or ""),
        "start_line": line_val,
        "title": str(item.get("title") or ""),
        "message": " ".join(str(item.get("message") or "").split()),
    }


def _filter_failure_annotations(
    annotations: collections.abc.Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Keep actionable annotations and drop generic exit-code noise when specifics exist."""
    parsed = [_parse_annotation(item) for item in annotations]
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


def _extract_warning_annotations(
    annotations: collections.abc.Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Extract non-empty ``warning``-level annotations from a check run.

    Args:
        annotations: Raw GitHub check-run annotation objects.

    Returns:
        Normalized warning annotation dictionaries with non-empty messages.
    """
    warnings: list[dict[str, Any]] = []
    for item in annotations:
        if str(item.get("annotation_level") or "").lower() != "warning":
            continue
        parsed = _parse_annotation(item)
        if parsed["message"]:
            warnings.append(parsed)
    return warnings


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
) -> tuple[list[dict[str, Any]], float | None]:
    """Fetch and summarize per-job status, duration, failed steps, and annotations.

    Args:
        run: GitHub workflow run dictionary.
        repo: ``owner/repo`` slug.
        http_timeout: Per-request HTTP timeout in seconds.
        token: Optional GitHub API bearer token.
        fetcher: Callable matching ``fetch_github_json``.
        annotations_fetcher: Callable matching ``fetch_github_annotations``.
        log_fetcher: Callable matching ``fetch_github_text``.
        include_annotations: Fetch check-run annotations for completed/failed jobs.
        include_logs: Fetch failed job log tails when auth token is set.
        log_lines: Maximum trailing lines per failed job when ``include_logs=True``.

    Returns:
        Tuple of ``(summarized_jobs, wall_clock_sec)``.
    """
    jobs_url = str(
        run.get("jobs_url")
        or f"https://api.github.com/repos/{repo}/actions/runs/{run.get('id')}/jobs"
    )
    jobs_payload = fetcher(jobs_url, timeout=http_timeout, token=token)
    if annotations_fetcher is None:
        raise ValueError("annotations_fetcher is required")
    if log_fetcher is None:
        raise ValueError("log_fetcher is required")
    resolved_ann_fetcher = annotations_fetcher
    resolved_log_fetcher = log_fetcher

    summarized: list[dict[str, Any]] = []
    earliest_start: datetime.datetime | None = None
    latest_end: datetime.datetime | None = None
    run_status = str(run.get("status") or "")

    raw_jobs = list(jobs_payload.get("jobs", []))
    run_failed = run.get("conclusion") in _FAILURE_CONCLUSIONS or any(
        j.get("conclusion") in _FAILURE_CONCLUSIONS for j in raw_jobs
    )

    for job in raw_jobs:
        job_id = int(job.get("id") or 0)
        job_status = str(job.get("status") or "")
        conclusion = job.get("conclusion")
        start_dt = _parse_iso_timestamp(job.get("started_at"))
        end_dt = _parse_iso_timestamp(job.get("completed_at"))
        if start_dt is not None and (
            earliest_start is None or start_dt < earliest_start
        ):
            earliest_start = start_dt
        if end_dt is not None and (latest_end is None or end_dt > latest_end):
            latest_end = end_dt
        duration_sec = _parse_duration_seconds(
            job.get("started_at"), job.get("completed_at")
        )
        failed_steps = [
            str(step.get("name") or "<unnamed step>")
            for step in job.get("steps", [])
            if step.get("conclusion") not in (None, "success", "skipped")
        ]
        job_entry: dict[str, Any] = {
            "id": job_id,
            "name": str(job.get("name") or ""),
            "status": job_status,
            "conclusion": conclusion,
            "duration_sec": duration_sec,
            "failed_steps": failed_steps,
        }
        if include_annotations and job_id > 0:
            ann_url = (
                f"https://api.github.com/repos/{repo}/check-runs/{job_id}/annotations"
                "?per_page=30"
            )
            if conclusion in _FAILURE_CONCLUSIONS:
                try:
                    raw_anns = resolved_ann_fetcher(
                        ann_url, timeout=http_timeout, token=token
                    )
                    anns = _filter_failure_annotations(raw_anns)
                except (
                    urllib.error.URLError,
                    TimeoutError,
                    OSError,
                    ValueError,
                ) as exc:
                    anns = []
                    job_entry["annotations_note"] = (
                        f"Unable to fetch check-run annotations: {exc}"
                    )
                if anns:
                    job_entry["annotations"] = anns
            elif (
                not run_failed
                and run_status == "completed"
                and job_status == "completed"
            ):
                try:
                    raw_anns = resolved_ann_fetcher(
                        ann_url, timeout=http_timeout, token=token
                    )
                    warnings = _extract_warning_annotations(raw_anns)
                except (urllib.error.URLError, TimeoutError, OSError, ValueError):
                    warnings = []
                if warnings:
                    job_entry["warnings"] = warnings

        if include_logs and conclusion in _FAILURE_CONCLUSIONS and job_id > 0:
            log_url = f"https://api.github.com/repos/{repo}/actions/jobs/{job_id}/logs"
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

    if earliest_start is not None and latest_end is not None:
        wall_clock_sec: float | None = round(
            max(0.0, (latest_end - earliest_start).total_seconds()), 1
        )
    elif run_status == "completed":
        wall_clock_sec = _parse_duration_seconds(
            run.get("run_started_at") or run.get("created_at"),
            run.get("updated_at"),
        )
    else:
        wall_clock_sec = None

    return summarized, wall_clock_sec


def format_status_report(
    report: dict[str, Any],
    *,
    warn_run_seconds: float = DEFAULT_WARN_RUN_SECONDS,
    warn_job_seconds: float = DEFAULT_WARN_JOB_SECONDS,
) -> str:
    """Render a deterministic human-readable summary of a CI status report.

    Args:
        report: Dictionary returned by :func:`inspect_ci_status`.
        warn_run_seconds: Wall-clock budget in seconds above which a run triggers a
            ``[WARN] slow CI run`` line (``<= 0`` disables).
        warn_job_seconds: Per-job duration budget in seconds above which a job
            triggers a ``[WARN] slow CI job`` line (``<= 0`` disables).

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
        wall_clock_sec = run.get("wall_clock_sec")
        wall_str = _format_duration(wall_clock_sec)
        wall_suffix = f" [{wall_str}]" if wall_str else ""
        lines.append(
            f"  run {run['id']} ({run['name']}): "
            f"{run['status']}/{concl}{wall_suffix} {run['html_url']}"
        )
        for job in run.get("jobs", []):
            j_concl = job.get("conclusion") or "-"
            dur_str = _format_duration(job.get("duration_sec"))
            dur_suffix = f" ({dur_str})" if dur_str else ""
            extra = (
                f" failed_steps={job['failed_steps']}"
                if job.get("failed_steps")
                else ""
            )
            lines.append(
                f"    - {job['name']}: {job['status']}/{j_concl}{dur_suffix}{extra}"
            )
            for ann in (job.get("annotations") or [])[:10]:
                loc = ann.get("path") or ""
                if loc and ann.get("start_line"):
                    loc = f"{loc}:{ann['start_line']}"
                title = f"[{ann['title']}] " if ann.get("title") else ""
                loc_prefix = f"{loc} - " if loc else ""
                lines.append(f"      * {title}{loc_prefix}{ann.get('message', '')}")
            if job.get("annotations_note"):
                lines.append(f"      [annotations] {job['annotations_note']}")
            if job.get("log_note"):
                lines.append(f"      [logs] {job['log_note']}")
            for log_line in job.get("log_tail") or []:
                lines.append(f"      | {log_line}")

        if (
            warn_run_seconds > 0
            and wall_clock_sec is not None
            and float(wall_clock_sec) > warn_run_seconds
        ):
            lines.append(
                f"    [WARN] slow CI run: {_format_duration(wall_clock_sec)} "
                f"> {_format_duration(warn_run_seconds)} budget"
            )
        for job in run.get("jobs", []):
            job_dur = job.get("duration_sec")
            if (
                warn_job_seconds > 0
                and job_dur is not None
                and float(job_dur) > warn_job_seconds
            ):
                lines.append(
                    f"    [WARN] slow CI job {job['name']}: "
                    f"{_format_duration(job_dur)} > {_format_duration(warn_job_seconds)} budget"
                )
        warnings_by_msg: dict[str, list[str]] = {}
        for job in run.get("jobs", []):
            job_name = str(job.get("name") or "<unnamed job>")
            for warn in job.get("warnings") or []:
                msg = str(warn.get("message") or "").strip()
                if msg:
                    seen_jobs = warnings_by_msg.setdefault(msg, [])
                    if job_name not in seen_jobs:
                        seen_jobs.append(job_name)
        for msg, job_names in warnings_by_msg.items():
            scope = job_names[0] if len(job_names) == 1 else f"{len(job_names)} jobs"
            lines.append(f"    [WARN] ({scope}) {msg}")
    if report.get("state") == "failure":
        lines.append(
            "[CI PARITY GAP] GitHub CI failed on a pushed commit — do NOT stop at a "
            "symptom-only fix."
        )
        lines.append(
            "  1. Diagnose WHY local pre_submit.py / scripts/git_hooks/pre-push / "
            "tests/ missed this failure before push."
        )
        lines.append(
            "  2. Close the local-vs-CI parity gap (hook trigger, pre_submit.py, or "
            "hygiene/regression test) alongside the fix before re-pushing."
        )
    return "\n".join(lines)
