"""GitHub Dependabot and Code Scanning open-alert inspection helpers."""

from __future__ import annotations

import collections.abc
from typing import Any

from tools.ci import github_ci_http

_DEPENDABOT_URL_TMPL = (
    "https://api.github.com/repos/{repo}/dependabot/alerts?state=open&per_page=100"
)
_CODE_SCANNING_URL_TMPL = (
    "https://api.github.com/repos/{repo}/code-scanning/alerts?state=open&per_page=100"
)


def _summarize_dependabot(raw_alerts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract compact Dependabot alert summaries from raw GitHub API records.

    Args:
        raw_alerts: Raw JSON objects returned by the GitHub Dependabot endpoint.

    Returns:
        List of normalized Dependabot summary dictionaries.
    """
    items: list[dict[str, Any]] = []
    for alert in raw_alerts:
        dep = alert.get("dependency") or {}
        pkg = dep.get("package") or {}
        adv = alert.get("security_advisory") or {}
        items.append(
            {
                "number": alert.get("number"),
                "severity": str(adv.get("severity") or "unknown"),
                "package": str(pkg.get("name") or "unknown"),
                "manifest": str(dep.get("manifest_path") or ""),
            }
        )
    return items


def _summarize_code_scanning(raw_alerts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract compact Code Scanning alert summaries from raw GitHub API records.

    Args:
        raw_alerts: Raw JSON objects returned by the GitHub Code Scanning API.

    Returns:
        List of normalized Code Scanning summary dictionaries.
    """
    items: list[dict[str, Any]] = []
    for alert in raw_alerts:
        rule = alert.get("rule") or {}
        inst = alert.get("most_recent_instance") or {}
        loc = inst.get("location") or {}
        items.append(
            {
                "number": alert.get("number"),
                "severity": str(
                    rule.get("security_severity_level")
                    or rule.get("severity")
                    or "unknown"
                ),
                "rule_id": str(rule.get("id") or "unknown"),
                "path": str(loc.get("path") or ""),
                "line": loc.get("start_line"),
            }
        )
    return items


def inspect_security_alerts(
    repo: str,
    *,
    http_timeout: float = 15.0,
    token: str | None = None,
    list_fetcher: collections.abc.Callable[..., list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Query open GitHub Dependabot and Code Scanning alerts for ``repo``.

    Args:
        repo: GitHub ``owner/repo`` slug.
        http_timeout: HTTP timeout in seconds per GitHub API call.
        token: Optional GitHub bearer token forwarded to ``list_fetcher``.
        list_fetcher: Optional injectable fetcher matching
            :func:`tools.ci.github_ci_http.fetch_github_annotations`.

    Returns:
        Structured summary dictionary with ``dependabot``, ``code_scanning``,
        and ``total_open`` counts.
    """
    fetch = (
        github_ci_http.fetch_github_annotations
        if list_fetcher is None
        else list_fetcher
    )
    dep_raw = fetch(
        _DEPENDABOT_URL_TMPL.format(repo=repo),
        timeout=float(http_timeout),
        token=token,
    )
    cs_raw = fetch(
        _CODE_SCANNING_URL_TMPL.format(repo=repo),
        timeout=float(http_timeout),
        token=token,
    )
    dependabot = _summarize_dependabot(dep_raw)
    code_scanning = _summarize_code_scanning(cs_raw)
    return {
        "dependabot": dependabot,
        "code_scanning": code_scanning,
        "total_open": len(dependabot) + len(code_scanning),
    }


def format_security_report(summary: dict[str, Any]) -> str:
    """Format a human-readable summary of open Dependabot and Code Scanning alerts.

    Args:
        summary: Result dictionary returned by :func:`inspect_security_alerts`.

    Returns:
        Multi-line human-readable report string.
    """
    dependabot: list[dict[str, Any]] = list(summary.get("dependabot") or [])
    code_scanning: list[dict[str, Any]] = list(summary.get("code_scanning") or [])
    total = int(summary.get("total_open", len(dependabot) + len(code_scanning)))
    lines = [
        f"[github security] open_alerts={total} "
        f"(dependabot={len(dependabot)}, code_scanning={len(code_scanning)})"
    ]
    for item in dependabot:
        manifest = str(item.get("manifest") or "")
        suffix = f" in {manifest}" if manifest else ""
        lines.append(
            f"  - [dependabot #{item['number']}] ({item['severity']}) "
            f"{item['package']}{suffix}"
        )
    for item in code_scanning:
        path = str(item.get("path") or "")
        line_no = item.get("line")
        loc = f"{path}:{line_no}" if path and line_no else path
        suffix = f" at {loc}" if loc else ""
        lines.append(
            f"  - [code-scanning #{item['number']}] ({item['severity']}) "
            f"{item['rule_id']}{suffix}"
        )
    return "\n".join(lines)
