"""Shared constants, validators, and descriptor types for portable templates."""

from __future__ import annotations

import dataclasses
import re

SUPPORTED_PLATFORMS: tuple[str, ...] = (
    "windows-x64",
    "macos-arm64",
    "linux-x64",
)

_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9._+-]+$")
_SAFE_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_STAMP_COMPONENTS_RE = re.compile(
    r"^.+_py(?P<py>[0-9.]+)_(?P<whl>[A-Za-z0-9]+)_(?P<req>[A-Za-z0-9]+)$"
)


def normalize_release_channel(channel: str | None) -> str:
    """Normalize a desktop release channel token to ``"stable"`` or ``"nightly"``.

    Args:
        channel: Optional raw release channel label.

    Returns:
        Normalized channel token (``"stable"`` or ``"nightly"``).
    """
    return "nightly" if str(channel or "").strip().lower() == "nightly" else "stable"


def resolve_app_display_name(channel: str | None = "stable") -> str:
    """Return the user-facing desktop app name for ``channel``."""
    return (
        "StepCOVNet Nightly"
        if normalize_release_channel(channel) == "nightly"
        else "StepCOVNet"
    )


def extract_stamp_req_hash(stamp_id: str) -> str:
    """Return the requirements digest token from a structured ``stamp_id``, or ``""``."""
    match = _STAMP_COMPONENTS_RE.fullmatch(str(stamp_id).strip())
    return match.group("req") if match is not None else ""


@dataclasses.dataclass(frozen=True)
class LauncherFile:
    """Single generated launcher or documentation file inside a portable bundle.

    Attributes:
        rel_path: POSIX relative path inside the bundle root directory.
        content: UTF-8 text content of the generated file.
        executable: Whether POSIX execute bits (``0o755``) should be set.
        crlf: Whether line endings should be normalized to Windows CRLF.
    """

    rel_path: str
    content: str
    executable: bool = False
    crlf: bool = False


def validate_template_token(value: str, *, field_name: str) -> str:
    """Validate that a launcher template parameter contains only safe characters.

    Prevents shell, batch, PowerShell, or URL path injection when interpolating
    version/filename/stamp tokens into generated launcher scripts.

    Args:
        value: Raw token string to validate.
        field_name: Parameter name included in error messages.

    Returns:
        Validated trimmed token string.

    Raises:
        ValueError: If ``value`` is empty, contains ``..``, starts with ``.`` or
            ``-``, or includes characters outside ``[A-Za-z0-9._+-]``.
    """
    cleaned = str(value).strip()
    if (
        not cleaned
        or ".." in cleaned
        or cleaned.startswith((".", "-"))
        or not _SAFE_TOKEN_RE.fullmatch(cleaned)
    ):
        raise ValueError(
            f"Unsafe characters in portable template {field_name!r}: {value!r}"
        )
    return cleaned


def validate_optional_sha256(value: str) -> str:
    """Validate an optional 64-character hex SHA-256 digest.

    Args:
        value: Optional hex SHA-256 digest string (empty string disables check).

    Returns:
        Normalized lowercase 64-char hex digest, or ``""`` when empty.

    Raises:
        ValueError: If ``value`` is non-empty and not a 64-character hex string.
    """
    cleaned = str(value).strip().lower()
    if not cleaned:
        return ""
    if not _SAFE_SHA256_RE.fullmatch(cleaned):
        raise ValueError(f"Expected 64-char hex SHA-256 digest, got {value!r}")
    return cleaned


__all__ = [
    "LauncherFile",
    "SUPPORTED_PLATFORMS",
    "extract_stamp_req_hash",
    "normalize_release_channel",
    "resolve_app_display_name",
    "validate_optional_sha256",
    "validate_template_token",
]
