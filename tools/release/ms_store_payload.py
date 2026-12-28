"""Pure payload, listing validation, and release-note hygiene helpers for Microsoft Store API v1.0."""

from __future__ import annotations

import collections.abc
import dataclasses
import html
import json
import pathlib
import re
import urllib.parse
import zipfile
from typing import Any

MAX_RELEASE_NOTES_CHARS: int = 1500
MAX_DESCRIPTION_CHARS: int = 10000
MAX_FEATURE_CHARS: int = 200
MAX_FEATURES_COUNT: int = 20
DEFAULT_STORE_LISTING_REL_PATH: str = "configs/release/ms_store_listing.json"
DEFAULT_FALLBACK_RELEASE_NOTES: str = (
    "Stability, performance, and usability improvements for StepCOVNet Studio."
)

_STORE_PRODUCT_ID_RE = re.compile(r"^[A-Za-z0-9]{12}$")
_UUID_OR_DOMAIN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.-]{1,127}$")
_MD_COMMIT_PAREN_RE = re.compile(r"\s*\(\[`[0-9a-f]{7,40}`\]\([^)]+\)\)")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_HIGHLIGHTS_MARKER: str = "### Highlights"
_SUMMARY_MARKER: str = "### Summary of Changes"
_CHANGELOG_MARKER: str = "**Full Changelog:**"
_BULLET_SCOPE_RE = re.compile(r"^-\s+(?P<scope>[A-Za-z0-9_.,/+-]+):\s+(?P<body>.+)$")
_RANGE_SUMMARY_PREFIXES: tuple[str, ...] = (
    "Changes since previous ",
    "Changes ahead of ",
    "Recent changes included in ",
    "Rebuilt release assets for ",
)

_INTERNAL_COMMIT_SCOPES: frozenset[str] = frozenset(
    {
        "agent",
        "agents",
        "bench",
        "build",
        "chore",
        "ci",
        "colab",
        "doc",
        "docs",
        "e2e",
        "eval",
        "evals",
        "hook",
        "hooks",
        "modal",
        "paper",
        "refactor",
        "release",
        "research",
        "script",
        "scripts",
        "slot48",
        "ssl",
        "stage1",
        "stage2",
        "style",
        "test",
        "tests",
        "tool",
        "tools",
        "web",
        "workflow",
        "workflows",
    }
)

_PUBLIC_COPY_FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("commit SHA", re.compile(r"\([0-9a-f]{7,40}\)")),
    ("changelog header", re.compile(r"(?i)\bchanges since previous\b")),
    ("research/journal ID", re.compile(r"\b(?:EXP|NOTE|JRN)-\d{8}-\d+\b")),
    ("raw conventional scope", re.compile(r"(?m)^-\s+[a-z0-9_,-]+:\s+")),
    (
        "internal engineering jargon",
        re.compile(
            r"(?i)\b(?:"
            r"pytest|pyright|ruff|xdist|nbmake|turnstile|triton|numba|rclone|"
            r"paper_hygiene|import_hygiene|sync_generation_models|pre_submit|"
            r"pytest_ignore_collect|beep_rescue|axial2d|superflux|conformer|"
            r"metastacker|slot48|stage1|stage2|e2e|ddcl|itgpt|mert|evf1|allpad|"
            r"simfile|cuda|worktree|isolated local runtime|batch queue"
            r")\b"
        ),
    ),
    ("em-dash", re.compile(r"—")),
)


@dataclasses.dataclass(frozen=True)
class StoreListingCopy:
    """Validated public-facing Microsoft Store listing text for one locale."""

    locale: str
    description: str
    features: tuple[str, ...]
    release_notes: str = ""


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


def find_public_copy_violations(text: str) -> list[str]:
    """Return human-readable hygiene violation messages for Store-facing copy."""
    violations: list[str] = []
    for label, pattern in _PUBLIC_COPY_FORBIDDEN_PATTERNS:
        match = pattern.search(text)
        if match is not None:
            violations.append(f"contains disallowed {label}: {match.group(0)!r}")
    return violations


def validate_store_public_copy(
    *,
    description: str | None = None,
    features: collections.abc.Sequence[str] | None = None,
    release_notes: str | None = None,
) -> None:
    """Validate Microsoft Store public copy lengths and ban internal repo leaks.

    Raises:
        ValueError: If any provided field is empty, exceeds Microsoft Store limits,
            or contains internal engineering/CI/research jargon.
    """
    errors: list[str] = []

    if description is not None:
        desc = description.strip()
        if not desc:
            errors.append("description must be non-empty")
        elif len(desc) > MAX_DESCRIPTION_CHARS:
            errors.append(
                f"description exceeds {MAX_DESCRIPTION_CHARS} chars ({len(desc)})"
            )
        for msg in find_public_copy_violations(desc):
            errors.append(f"description {msg}")

    if features is not None:
        if not features:
            errors.append("features must contain at least 1 item")
        elif len(features) > MAX_FEATURES_COUNT:
            errors.append(
                f"features exceeds {MAX_FEATURES_COUNT} items ({len(features)})"
            )
        for idx, raw_item in enumerate(features, start=1):
            item = str(raw_item).strip()
            if not item:
                errors.append(f"features[{idx}] must be non-empty")
            elif len(item) > MAX_FEATURE_CHARS:
                errors.append(
                    f"features[{idx}] exceeds {MAX_FEATURE_CHARS} chars ({len(item)})"
                )
            for msg in find_public_copy_violations(item):
                errors.append(f"features[{idx}] {msg}")

    if release_notes is not None:
        notes = release_notes.strip()
        if not notes:
            errors.append("release_notes must be non-empty")
        elif len(notes) > MAX_RELEASE_NOTES_CHARS:
            errors.append(
                f"release_notes exceeds {MAX_RELEASE_NOTES_CHARS} chars ({len(notes)})"
            )
        for msg in find_public_copy_violations(notes):
            errors.append(f"release_notes {msg}")

    if errors:
        raise ValueError("Invalid Microsoft Store public copy: " + "; ".join(errors))


def load_store_listing(
    path: pathlib.Path,
    *,
    version: str | None = None,
    locale: str | None = None,
    require_version_notes: bool = False,
) -> StoreListingCopy:
    """Load and validate a tracked Microsoft Store listing JSON config."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in Store listing file {path}")
    locales = raw.get("locales")
    if not isinstance(locales, dict) or not locales:
        raise ValueError(f"Missing non-empty 'locales' mapping in {path}")
    target_locale = str(locale or raw.get("default_locale") or "en-us").strip().lower()
    entry = None
    matched_locale = target_locale
    for loc_key, loc_val in locales.items():
        if str(loc_key).strip().lower() == target_locale and isinstance(loc_val, dict):
            entry = loc_val
            matched_locale = str(loc_key).strip().lower()
            break
    if entry is None:
        raise ValueError(f"Locale {target_locale!r} not found in {path}")

    description = str(entry.get("description", "")).strip()
    raw_features = entry.get("features")
    if not isinstance(raw_features, list):
        raise ValueError(f"Missing 'features' list for locale {matched_locale!r}")
    features = tuple(str(item).strip() for item in raw_features)

    notes_map = entry.get("release_notes", {})
    if not isinstance(notes_map, dict):
        raise ValueError(
            f"Expected 'release_notes' object for locale {matched_locale!r}"
        )

    release_notes = ""
    if version is not None and version.strip():
        clean_ver = version.strip()
        if clean_ver in notes_map:
            release_notes = str(notes_map[clean_ver]).strip()
        elif require_version_notes:
            raise ValueError(
                f"Missing curated Microsoft Store release_notes entry for version "
                f"{clean_ver!r} in {path}"
            )

    validate_store_public_copy(
        description=description,
        features=features,
        release_notes=release_notes if release_notes else None,
    )
    return StoreListingCopy(
        locale=matched_locale,
        description=description,
        features=features,
        release_notes=release_notes,
    )


def read_msix_version(msix_path: pathlib.Path) -> str:
    """Return the package version from ``app/bundle_manifest.json`` inside an MSIX."""
    with zipfile.ZipFile(msix_path, "r") as zf:
        member = next(
            (
                name
                for name in zf.namelist()
                if name.replace("\\", "/") == "app/bundle_manifest.json"
            ),
            None,
        )
        if member is None:
            return ""
        raw = zf.read(member).decode("utf-8")
    try:
        parsed = json.loads(raw)
    except ValueError:
        return ""
    if not isinstance(parsed, dict):
        return ""
    return str(parsed.get("version", "")).strip()


def _sanitize_changelog_bullet(line: str) -> str | None:
    """Return cleaned player-facing bullet text, or ``None`` for internal commits."""
    candidate = line
    scope_match = _BULLET_SCOPE_RE.match(line)
    if scope_match is not None:
        raw_scope = scope_match.group("scope").lower()
        scope_tokens = [tok for tok in re.split(r"[,/\s-]+", raw_scope) if tok]
        if any(tok in _INTERNAL_COMMIT_SCOPES for tok in scope_tokens):
            return None
        candidate = f"- {scope_match.group('body').strip()}"
    if find_public_copy_violations(candidate):
        return None
    return candidate


def _extract_highlights_section(raw: str) -> str:
    """Extract an explicit ``### Highlights`` block if present in release Markdown."""
    if _HIGHLIGHTS_MARKER not in raw:
        return ""
    after = raw.split(_HIGHLIGHTS_MARKER, 1)[1]
    lines: list[str] = []
    for line in after.splitlines():
        if re.match(r"^#{1,3}\s+", line):
            break
        lines.append(line)
    return "\n".join(lines).strip()


def _truncate_store_text(text: str, max_chars: int) -> str:
    """Fit plain text within ``max_chars``, preferring clean line breaks."""
    if len(text) <= max_chars:
        return text
    if max_chars <= 1:
        return text[: max(0, max_chars)]
    cutoff = text[: max_chars - 1]
    if "\n" in cutoff:
        kept = cutoff.rsplit("\n", 1)[0].splitlines()
        while kept and (not kept[-1].strip() or kept[-1].strip().endswith(":")):
            kept.pop()
        by_line = "\n".join(kept).rstrip()
        if by_line:
            return by_line
    return cutoff.rstrip() + "…"


def format_store_release_notes(
    text: str, max_chars: int = MAX_RELEASE_NOTES_CHARS
) -> str:
    """Convert Markdown or plain-text release notes into Store-ready plain text.

    Prefers curated ``### Highlights`` when present. When falling back to an
    auto-generated monorepo changelog (``### Summary of Changes``), strips commit
    SHAs, range headers, and conventional-commit scope prefixes, filters out
    internal CI/tooling/research/web commits, drops empty headings, and falls
    back to a clean player-facing sentence if no user-facing entries remain.
    """
    raw = str(text or "").strip()
    if not raw:
        return ""

    highlights = _extract_highlights_section(raw)
    if highlights:
        raw = highlights
        is_changelog = False
    else:
        is_changelog = _SUMMARY_MARKER in raw
        if is_changelog:
            raw = raw.split(_SUMMARY_MARKER, 1)[1]
        if _CHANGELOG_MARKER in raw:
            raw = raw.split(_CHANGELOG_MARKER, 1)[0]

    sections: list[tuple[str | None, list[str]]] = [(None, [])]
    saw_heading = False
    for raw_line in raw.splitlines():
        line = _MD_COMMIT_PAREN_RE.sub("", raw_line).strip()
        line = _MD_LINK_RE.sub(r"\1", line)
        line = html.unescape(line).replace("`", "").replace("**", "").strip()
        if not line:
            if sections[-1][1] and sections[-1][1][-1] != "":
                sections[-1][1].append("")
            continue
        if "(see Full Changelog below)" in line:
            continue
        if any(line.startswith(prefix) for prefix in _RANGE_SUMMARY_PREFIXES):
            is_changelog = True
            continue
        if line.startswith("#"):
            saw_heading = True
            heading = line.lstrip("#").strip().rstrip(":")
            if heading:
                sections.append((f"{heading}:", []))
            continue
        if (is_changelog or saw_heading) and line.startswith("- "):
            cleaned_bullet = _sanitize_changelog_bullet(line)
            if cleaned_bullet is not None:
                sections[-1][1].append(cleaned_bullet)
            continue
        if (is_changelog or saw_heading) and find_public_copy_violations(line):
            continue
        sections[-1][1].append(line)

    out_lines: list[str] = []
    for heading, body_lines in sections:
        trimmed_body = list(body_lines)
        while trimmed_body and trimmed_body[-1] == "":
            trimmed_body.pop()
        if not trimmed_body:
            continue
        if out_lines:
            out_lines.append("")
        if heading is not None:
            out_lines.append(heading)
            out_lines.append("")
        out_lines.extend(trimmed_body)

    cleaned = "\n".join(out_lines).strip()
    if not cleaned and (is_changelog or saw_heading):
        cleaned = DEFAULT_FALLBACK_RELEASE_NOTES
    return _truncate_store_text(cleaned, max_chars)


def prepare_submission_payload(
    submission: dict[str, Any],
    *,
    msix_filename: str | None = None,
    release_notes: str = "",
    listing: StoreListingCopy | None = None,
) -> dict[str, Any]:
    """Return a cloned submission payload with updated package and/or Store copy.

    When ``msix_filename`` is omitted (``None``), ``applicationPackages`` is
    preserved as-is for metadata-only Store listing updates without re-uploading
    a new MSIX binary.
    """
    updated = json.loads(json.dumps(submission))
    if msix_filename is not None:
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

    effective_notes_raw = release_notes.strip() or (
        listing.release_notes if listing is not None else ""
    )
    trimmed_notes = format_store_release_notes(effective_notes_raw)
    if trimmed_notes:
        validate_store_public_copy(release_notes=trimmed_notes)

    listings = updated.get("listings")
    if isinstance(listings, dict):
        target_locale = listing.locale.lower() if listing is not None else ""
        for locale_key, locale_val in listings.items():
            if not isinstance(locale_val, dict):
                continue
            base = locale_val.get("baseListing")
            if not isinstance(base, dict):
                continue
            if listing is not None and str(locale_key).strip().lower() == target_locale:
                base["description"] = listing.description
                base["features"] = list(listing.features)
            if trimmed_notes:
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
    "DEFAULT_FALLBACK_RELEASE_NOTES",
    "DEFAULT_STORE_LISTING_REL_PATH",
    "MAX_DESCRIPTION_CHARS",
    "MAX_FEATURES_COUNT",
    "MAX_FEATURE_CHARS",
    "MAX_RELEASE_NOTES_CHARS",
    "StoreListingCopy",
    "find_public_copy_violations",
    "format_store_release_notes",
    "load_store_listing",
    "normalize_blob_sas_url",
    "prepare_submission_payload",
    "read_msix_version",
    "scrub_secret",
    "scrub_url_query",
    "status_error_suffix",
    "validate_https_url",
    "validate_product_id",
    "validate_store_public_copy",
    "validate_tenant_id",
]
