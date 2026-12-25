"""Pure payload, validation, and release-note helpers for Microsoft Store API v1.0."""

from __future__ import annotations

import html
import json
import re
import urllib.parse
from typing import Any

MAX_RELEASE_NOTES_CHARS: int = 1500

_STORE_PRODUCT_ID_RE = re.compile(r"^[A-Za-z0-9]{12}$")
_UUID_OR_DOMAIN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.-]{1,127}$")
_MD_COMMIT_PAREN_RE = re.compile(r"\s*\(\[`[0-9a-f]{7,40}`\]\([^)]+\)\)")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_SUMMARY_MARKER: str = "### Summary of Changes"
_CHANGELOG_MARKER: str = "**Full Changelog:**"


def validate_product_id(product_id: str) -> str:
    """Validate a 12-character Microsoft Store Product ID (e.g. ``9PM43QZT7GFH``)."""
    cleaned = str(product_id).strip()
    if not _STORE_PRODUCT_ID_RE.fullmatch(cleaned):
        raise ValueError(
            f"Invalid Microsoft Store Product ID {product_id!r}: expected 12 alphanumeric characters."
        )
    return cleaned


def validate_tenant_id(tenant_id: str) -> str:
    """Validate a Microsoft Entra tenant GUID or verified domain name."""
    cleaned = str(tenant_id).strip()
    if not _UUID_OR_DOMAIN_RE.fullmatch(cleaned):
        raise ValueError(
            f"Invalid Microsoft Entra tenant ID {tenant_id!r}: expected GUID or domain."
        )
    return cleaned


def scrub_secret(text: str, secret: str) -> str:
    """Redact both raw and URL-encoded occurrences of ``secret`` from ``text``."""
    if not secret:
        return text
    return text.replace(secret, "***").replace(urllib.parse.quote_plus(secret), "***")


def scrub_url_query(text: str, *urls: str) -> str:
    """Redact raw/normalized URL queries and SAS ``sig`` values from error text."""
    out = text
    tokens: list[str] = []
    for url in urls:
        query = urllib.parse.urlsplit(url).query
        if not query:
            continue
        tokens.append(query)
        for pair in query.split("&"):
            if "=" not in pair:
                continue
            key, raw_val = pair.split("=", 1)
            if key.lower() == "sig" and raw_val:
                decoded = urllib.parse.unquote(raw_val)
                tokens.extend(
                    (
                        raw_val,
                        decoded,
                        urllib.parse.quote(decoded, safe=""),
                        urllib.parse.quote_plus(decoded),
                    )
                )
    for tok in sorted(set(tokens), key=len, reverse=True):
        out = scrub_secret(out, tok)
    return out


def validate_https_url(url: str, *, field_name: str) -> str:
    """Ensure ``url`` is a syntactically valid ``https://`` URL with a host."""
    cleaned = str(url).strip()
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme.lower() != "https" or not parsed.netloc:
        raise ValueError(f"{field_name} must be a valid https:// URL, got {url!r}")
    return cleaned


def normalize_blob_sas_url(url: str) -> str:
    """Validate an Azure Blob SAS HTTPS URL and percent-encode literal ``+`` in query."""
    safe = validate_https_url(url, field_name="file_upload_url")
    parts = urllib.parse.urlsplit(safe)
    return urllib.parse.urlunsplit(
        parts._replace(query=parts.query.replace("+", "%2B"))
    )


def format_store_release_notes(
    text: str, max_chars: int = MAX_RELEASE_NOTES_CHARS
) -> str:
    """Convert Markdown or plain-text release notes into Store-ready plain text."""
    raw = str(text or "").strip()
    if _SUMMARY_MARKER in raw:
        raw = raw.split(_SUMMARY_MARKER, 1)[1]
    if _CHANGELOG_MARKER in raw:
        raw = raw.split(_CHANGELOG_MARKER, 1)[0]

    out_lines: list[str] = []
    for raw_line in raw.splitlines():
        line = _MD_COMMIT_PAREN_RE.sub("", raw_line).strip()
        line = _MD_LINK_RE.sub(r"\1", line)
        line = html.unescape(line).replace("`", "").replace("**", "").strip()
        if not line:
            if out_lines and out_lines[-1] != "":
                out_lines.append("")
            continue
        if "(see Full Changelog below)" in line:
            continue
        if line.startswith("#"):
            heading = line.lstrip("#").strip().rstrip(":")
            if heading:
                out_lines.append(f"{heading}:")
            continue
        out_lines.append(line)

    cleaned = "\n".join(out_lines).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    if max_chars <= 1:
        return cleaned[: max(0, max_chars)]
    return cleaned[: max_chars - 1].rstrip() + "…"


def prepare_submission_payload(
    submission: dict[str, Any],
    *,
    msix_filename: str,
    release_notes: str = "",
) -> dict[str, Any]:
    """Return a cloned submission payload swapping in ``msix_filename`` and notes."""
    updated = json.loads(json.dumps(submission))
    existing_pkgs = updated.get("applicationPackages")
    if not isinstance(existing_pkgs, list):
        existing_pkgs = []

    min_dx = "None"
    min_ram = "None"
    next_pkgs: list[dict[str, Any]] = []
    for pkg in existing_pkgs:
        if not isinstance(pkg, dict):
            continue
        if min_dx == "None" and pkg.get("minimumDirectXVersion"):
            min_dx = str(pkg["minimumDirectXVersion"])
        if min_ram == "None" and pkg.get("minimumSystemRam"):
            min_ram = str(pkg["minimumSystemRam"])
        marked = dict(pkg)
        marked["fileStatus"] = "PendingDelete"
        next_pkgs.append(marked)

    next_pkgs.append(
        {
            "fileName": msix_filename,
            "fileStatus": "PendingUpload",
            "minimumDirectXVersion": min_dx,
            "minimumSystemRam": min_ram,
        }
    )
    updated["applicationPackages"] = next_pkgs

    trimmed_notes = format_store_release_notes(release_notes)
    if trimmed_notes:
        listings = updated.get("listings")
        if isinstance(listings, dict):
            for locale_val in listings.values():
                if not isinstance(locale_val, dict):
                    continue
                base = locale_val.get("baseListing")
                if isinstance(base, dict):
                    base["releaseNotes"] = trimmed_notes
    return updated


def status_error_suffix(status_payload: dict[str, Any]) -> str:
    """Format Partner Center ``statusDetails.errors`` into a compact parenthetical."""
    details = status_payload.get("statusDetails")
    if not isinstance(details, dict):
        return ""
    errors = details.get("errors")
    if not isinstance(errors, list) or not errors:
        return ""
    parts: list[str] = []
    for err in errors:
        if isinstance(err, dict):
            code = str(err.get("code", "")).strip()
            msg = str(err.get("details", "")).strip()
            parts.append(f"{code}: {msg}" if code and msg else (msg or code))
        else:
            parts.append(str(err))
    joined = "; ".join(p for p in parts if p)
    return f" ({joined})" if joined else ""


__all__ = [
    "MAX_RELEASE_NOTES_CHARS",
    "format_store_release_notes",
    "normalize_blob_sas_url",
    "prepare_submission_payload",
    "scrub_secret",
    "scrub_url_query",
    "status_error_suffix",
    "validate_https_url",
    "validate_product_id",
    "validate_tenant_id",
]
