"""Authenticated GitHub REST API HTTP helpers for CI status checks."""

from __future__ import annotations

import json
import os
import subprocess
import urllib.parse
import urllib.request
from typing import Any

_GIT_CREDENTIAL_TOKEN_UNSET = object()
_git_credential_token_cache: str | object = _GIT_CREDENTIAL_TOKEN_UNSET


def clear_cached_github_token() -> None:
    """Reset the process-local ``git credential fill`` token cache."""
    global _git_credential_token_cache
    _git_credential_token_cache = _GIT_CREDENTIAL_TOKEN_UNSET


def _read_git_credential_token() -> str:
    """Read a GitHub HTTPS token non-interactively from git's credential helper."""
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GCM_INTERACTIVE"] = "never"
    try:
        proc = subprocess.run(
            ["git", "credential", "fill"],
            input="protocol=https\nhost=github.com\n\n",
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
            env=env,
        )
    except (subprocess.SubprocessError, OSError):
        return ""
    if proc.returncode != 0:
        return ""
    for line in proc.stdout.splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() == "password":
            return value.strip()
    return ""


def resolve_github_token(token: str | None = None) -> str:
    """Resolve a GitHub bearer token from argument, env vars, or git credentials.

    Precedence: explicit ``token`` -> ``GITHUB_TOKEN`` -> ``GH_TOKEN`` -> cached
    non-interactive ``git credential fill`` for ``https://github.com`` (skipped
    when ``STEPCOVNET_NO_GIT_CREDENTIAL=1``).
    """
    global _git_credential_token_cache
    for candidate in (
        token,
        os.environ.get("GITHUB_TOKEN", ""),
        os.environ.get("GH_TOKEN", ""),
    ):
        cleaned = (candidate or "").strip()
        if cleaned:
            return cleaned
    if os.environ.get("STEPCOVNET_NO_GIT_CREDENTIAL", "").strip() == "1":
        return ""
    if _git_credential_token_cache is _GIT_CREDENTIAL_TOKEN_UNSET:
        _git_credential_token_cache = _read_git_credential_token()
    return str(_git_credential_token_cache)


def _build_github_headers(*, token: str | None, accept: str) -> dict[str, str]:
    headers = {
        "Accept": accept,
        "User-Agent": "stepcovnet-check-github-ci",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    auth_token = resolve_github_token(token)
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"
    return headers


class CrossHostAuthStripRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip ``Authorization`` headers when following cross-host redirects.

    GitHub job-log endpoints respond with ``302`` redirects to signed Azure Blob
    Storage URLs (``*.actions.githubusercontent.com``). Forwarding the GitHub
    ``Authorization`` header causes Azure to reject the request with HTTP 401
    and leaks the bearer token to a different host.
    """

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        src = urllib.parse.urlparse(req.full_url)
        dst = urllib.parse.urlparse(newurl)
        same_https_origin = (
            src.scheme.lower() == "https"
            and dst.scheme.lower() == "https"
            and src.netloc.lower() == dst.netloc.lower()
        )
        if redirected is not None and not same_https_origin:
            redirected.remove_header("Authorization")
        return redirected


def _open_github_request(req: urllib.request.Request, *, timeout: float) -> Any:
    opener = urllib.request.build_opener(CrossHostAuthStripRedirectHandler())
    return opener.open(req, timeout=float(timeout))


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
        token: Optional bearer token (defaults to env vars / git credential fill).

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
    with _open_github_request(req, timeout=timeout) as resp:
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
    with _open_github_request(req, timeout=timeout) as resp:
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
    with _open_github_request(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")
