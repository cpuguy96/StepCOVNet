"""AppImage update-information and ``.zsync`` binary delta generation helpers."""

from __future__ import annotations

import pathlib
import re
import shutil
import subprocess

_ZSYNC_TIMEOUT_SEC: float = 300.0
_GITHUB_REPO_RE = re.compile(
    r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})/(?!\.{1,2}$)[A-Za-z0-9_.-]{1,100}$"
)
_SAFE_ZSYNC_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,199}$")
_VALID_UPDATE_INFO_PREFIXES: tuple[str, ...] = (
    "gh-releases-zsync|",
    "zsync|",
    "pling-v1-zsync|",
)
_ZSYNC_MAGIC: bytes = b"zsync: "


def _has_control_or_space(value: str) -> bool:
    """Return True if ``value`` contains whitespace, ASCII control, or DEL chars."""
    return any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in value)


def validate_update_info(update_info: str) -> str:
    """Validate and normalize an AppImage ``appimagetool -u`` update string.

    Args:
        update_info: Raw AppImage update-information string (e.g.
            ``gh-releases-zsync|owner|repo|latest|App-x86_64.AppImage.zsync``).

    Returns:
        Normalized update-information string safe to embed in ELF ``.upd_info``.

    Raises:
        ValueError: If ``update_info`` is empty, contains whitespace or control
            characters, uses an unsupported transport prefix, lacks a payload,
            or has an invalid ``gh-releases-zsync`` field count.
    """
    cleaned = update_info.strip()
    if not cleaned:
        raise ValueError("AppImage update_info must not be empty.")
    if _has_control_or_space(cleaned):
        raise ValueError(
            "AppImage update_info must not contain whitespace or control characters."
        )
    if not cleaned.startswith(_VALID_UPDATE_INFO_PREFIXES):
        raise ValueError(
            f"Unsupported AppImage update_info transport prefix: {cleaned!r}"
        )
    parts = cleaned.split("|")
    if any(not part for part in parts):
        raise ValueError(
            f"AppImage update_info contains empty '|'-separated field(s): {cleaned!r}"
        )
    if cleaned.startswith("gh-releases-zsync|") and len(parts) != 5:
        raise ValueError(
            "gh-releases-zsync update_info must have 5 non-empty '|'-separated "
            f"fields, got: {cleaned!r}"
        )
    return cleaned


def validate_zsync_file_url(zsync_file_url: str) -> tuple[str, bool]:
    """Validate ``zsync_file_url`` as either an ``http(s)://`` URL or safe filename.

    Args:
        zsync_file_url: Target AppImage filename or ``http(s)://`` URL to embed
            in the companion ``.zsync`` control file.

    Returns:
        Tuple ``(cleaned_value, is_http_url)`` where ``is_http_url`` is ``True``
        for ``http://`` / ``https://`` URLs and ``False`` for safe single
        filenames.

    Raises:
        ValueError: If ``zsync_file_url`` is empty, contains whitespace/control
            characters, begins with ``-``, or is neither a valid ``http(s)://``
            URL nor a safe single filename.
    """
    cleaned = zsync_file_url.strip()
    if not cleaned:
        raise ValueError("zsync_file_url must not be empty.")
    if _has_control_or_space(cleaned):
        raise ValueError(
            "zsync_file_url must not contain whitespace or control characters."
        )
    if cleaned.startswith("-"):
        raise ValueError(f"zsync_file_url must not start with '-': {zsync_file_url!r}")
    if cleaned.startswith(("http://", "https://")):
        if not cleaned.split("://", 1)[1]:
            raise ValueError(f"Incomplete zsync_file_url: {zsync_file_url!r}")
        return cleaned, True
    if ".." in cleaned or not _SAFE_ZSYNC_FILENAME_RE.match(cleaned):
        raise ValueError(f"Unsafe zsync target filename: {zsync_file_url!r}")
    return cleaned, False


def build_github_releases_zsync_update_info(
    *,
    repo: str,
    channel: str,
) -> tuple[str, str]:
    """Build GitHub Releases ``gh-releases-zsync`` update metadata for a channel.

    Uses ``latest`` for ``stable`` (and dry-run ``none``) releases so updates
    track the repository's latest stable release automatically, and explicit
    tag ``nightly`` for pre-release nightly builds.

    Args:
        repo: GitHub repository slug in ``owner/name`` form.
        channel: Release channel (``"stable"``, ``"nightly"``, or ``"none"``).

    Returns:
        Tuple ``(update_info, published_asset_filename)`` where ``update_info``
        is passed to ``appimagetool -u`` and ``published_asset_filename`` is
        the final channel asset name referenced inside the ``.zsync`` file.

    Raises:
        ValueError: If ``repo`` or ``channel`` is invalid.
    """
    clean_repo = repo.strip()
    if not _GITHUB_REPO_RE.match(clean_repo):
        raise ValueError(f"Invalid GitHub repository slug: {repo!r}")
    if channel not in {"stable", "nightly", "none"}:
        raise ValueError(
            f"Unsupported release channel for zsync update_info: {channel!r}"
        )
    owner, repo_name = clean_repo.split("/", 1)
    if channel == "nightly":
        tag = "nightly"
        asset_name = "StepCOVNet-nightly-x86_64.AppImage"
    else:
        tag = "latest"
        asset_name = "StepCOVNet-x86_64.AppImage"
    update_info = f"gh-releases-zsync|{owner}|{repo_name}|{tag}|{asset_name}.zsync"
    return update_info, asset_name


def generate_zsync_file(
    *,
    appimage_path: pathlib.Path,
    zsync_path: pathlib.Path,
    target_filename: str,
    zsyncmake_bin: str | None = None,
) -> pathlib.Path:
    """Generate a ``.zsync`` binary-delta control file for a built AppImage.

    Sets both ``Filename:`` (``-f``) and relative ``URL:`` (``-u``) inside the
    ``.zsync`` header to ``target_filename`` so AppImageUpdate resolves the
    published GitHub Release asset name even when the intermediate CI artifact
    includes a version suffix.

    Args:
        appimage_path: Path to the built ``.AppImage`` binary.
        zsync_path: Destination ``.zsync`` file path.
        target_filename: Published AppImage asset filename (e.g.
            ``StepCOVNet-x86_64.AppImage``).
        zsyncmake_bin: Optional explicit path to ``zsyncmake``.

    Returns:
        Resolved path to the generated ``.zsync`` file.

    Raises:
        FileNotFoundError: If ``appimage_path`` or ``zsyncmake`` is missing.
        ValueError: If ``target_filename`` is not a safe single filename.
        RuntimeError: If ``zsyncmake`` fails or produces an invalid control file.
    """
    src = appimage_path.resolve()
    if not src.is_file():
        raise FileNotFoundError(f"AppImage not found for zsyncmake: {src}")
    clean_target, is_http_url = validate_zsync_file_url(target_filename)
    if is_http_url:
        raise ValueError(f"Unsafe zsync target filename: {target_filename!r}")
    exe = zsyncmake_bin or shutil.which("zsyncmake")
    if not exe:
        raise FileNotFoundError(
            "zsyncmake not found on PATH. Install the 'zsync' package to generate "
            ".zsync binary delta update files."
        )

    dst = zsync_path.resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = dst.with_name(f"{dst.name}.tmp")
    tmp_out.unlink(missing_ok=True)
    try:
        res = subprocess.run(
            [exe, "-f", clean_target, "-u", clean_target, "-o", str(tmp_out), str(src)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_ZSYNC_TIMEOUT_SEC,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        tmp_out.unlink(missing_ok=True)
        raise
    if res.returncode != 0:
        tmp_out.unlink(missing_ok=True)
        raise RuntimeError(
            f"zsyncmake failed (exit {res.returncode}):\n"
            f"stdout: {res.stdout}\nstderr: {res.stderr}"
        )
    header_magic = b""
    if tmp_out.is_file():
        with tmp_out.open("rb") as fh:
            header_magic = fh.read(len(_ZSYNC_MAGIC))
    if header_magic != _ZSYNC_MAGIC:
        tmp_out.unlink(missing_ok=True)
        raise RuntimeError(f"Expected valid zsync control file at {dst}")
    tmp_out.replace(dst)
    return dst


__all__ = [
    "build_github_releases_zsync_update_info",
    "generate_zsync_file",
    "validate_update_info",
    "validate_zsync_file_url",
]
