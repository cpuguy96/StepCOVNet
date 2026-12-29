"""Resolve onset/arrow model paths: use provided path, or download from Google Drive to a cache dir.

Models on Drive are expected as separate zip files containing a single .pt checkpoint each.
Paste Google Drive file ID or full share link below; leave empty to require explicit
--onset_model_path / --arrow_model_path.
"""

import importlib
import os
import pathlib
import re
import typing
import zipfile


def _require_gdown() -> typing.Any:
    """Return the ``gdown`` module, importing it lazily on first use."""
    existing = globals().get("gdown")
    if existing is not None:
        return existing
    mod = importlib.import_module("gdown")
    globals()["gdown"] = mod
    return mod


def __getattr__(name: str) -> typing.Any:
    """Resolve lazily imported optional helpers (``gdown``) on attribute access."""
    if name == "gdown":
        return _require_gdown()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Paste Google Drive file ID or full share link below; leave empty to require explicit path.
# Pure-Pad Stage-1 ITGPT-MERT Arm 1 (hold-calibrated, 94v F1@0.50 = 0.7995)
DEFAULT_ONSET_DRIVE_ID: str = "https://drive.google.com/file/d/1ajjyGgjfRFP8GK-NtNfw2P47ZRqIEQxR/view?usp=drive_link"
# Stage-2 DDCL-XL Motif v2 + MERT-Accent (D7-XL, 94v Top-1 = 0.6520)
DEFAULT_ARROW_DRIVE_ID: str = "https://drive.google.com/file/d/1kPxAcG9IgnZjbgH438drg03fkyNrTgMK/view?usp=drive_link"

_ONSET_FILENAME = "onset_allpad_arm1.pt"
_ARROW_FILENAME = "arrow_d7xl_motifv2.pt"
_LEGACY_CACHE_FILENAMES = ("onset.pt", "arrow.pt")
CACHE_DIR_ENV_VAR: str = "STEPCOVNET_CACHE_DIR"
APP_ROOT_ENV_VAR: str = "STEPCOVNET_APP_ROOT"


def _extract_drive_file_id(url_or_id: str) -> str:
    """Extract Google Drive file ID from a share URL, or return as-is if already an ID.

    Accepts e.g. https://drive.google.com/file/d/XXXX/view?usp=sharing or plain XXXX.
    """
    url_or_id = (url_or_id or "").strip()
    if not url_or_id:
        return ""
    # Match /file/d/<id>/ or /open?id=<id> or uc?id=<id>
    match = re.search(r"/file/d/([a-zA-Z0-9_-]+)", url_or_id)
    if match:
        return match.group(1)
    match = re.search(r"[?&]id=([a-zA-Z0-9_-]+)", url_or_id)
    if match:
        return match.group(1)
    return url_or_id


def get_default_cache_dir() -> pathlib.Path:
    """Return the root StepCOVNet user cache directory.

    Honors ``STEPCOVNET_CACHE_DIR`` first, then ``<STEPCOVNET_APP_ROOT>/cache``
    for self-contained portable desktop bundles, before falling back to
    ``%LOCALAPPDATA%/stepcovnet`` on Windows or ``~/.stepcovnet`` on POSIX.

    Returns:
        Path to the active StepCOVNet cache directory.
    """
    env_cache = os.environ.get(CACHE_DIR_ENV_VAR, "").strip()
    if env_cache:
        return pathlib.Path(env_cache)
    env_root = os.environ.get(APP_ROOT_ENV_VAR, "").strip()
    if env_root:
        return pathlib.Path(env_root) / "cache"
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA")
        if not base:
            base = str(pathlib.Path.home())
        return pathlib.Path(base) / "stepcovnet"
    return pathlib.Path.home() / ".stepcovnet"


def get_default_models_dir() -> pathlib.Path:
    """Return the directory where downloaded models are cached. Creates it when writing.

    Returns:
        Path to the cache directory for downloaded models.
    """
    return get_default_cache_dir() / "models"


def get_default_mert_cache_dir() -> pathlib.Path | None:
    """Return the directory for audio-hash-keyed MERT feature caches.

    Honors the ``STEPCOVNET_MERT_CACHE_DIR`` environment variable. Setting it
    to ``"0"``, ``"false"``, or ``"off"`` disables disk caching and returns
    ``None``.

    Returns:
        Cache directory path, or ``None`` if explicitly disabled via env var.
    """
    env_override = os.environ.get("STEPCOVNET_MERT_CACHE_DIR")
    if env_override is not None:
        cleaned = env_override.strip()
        if cleaned.lower() in {"0", "false", "off", "none"}:
            return None
        if cleaned:
            return pathlib.Path(cleaned)
    return get_default_cache_dir() / "mert_cache"


def _download_zip_and_extract_checkpoint(
    drive_id: str, output_path: pathlib.Path
) -> None:
    """Download a zip from Google Drive and extract the single .pt checkpoint to output_path.

    The zip is expected to contain exactly one .pt file. If multiple exist, the first
    is used. Raises RuntimeError if the zip contains no .pt file or download fails.
    """
    default_dir = output_path.parent
    default_dir.mkdir(parents=True, exist_ok=True)
    url = f"https://drive.google.com/uc?id={drive_id}"
    zip_path = default_dir / "_download.zip"
    try:
        _require_gdown().download(url, str(zip_path), quiet=False)
        if not zip_path.is_file():
            raise RuntimeError(f"Download from Drive did not produce file: {zip_path}")
        with zipfile.ZipFile(zip_path, "r") as zf:
            pt_members = [n for n in zf.namelist() if n.endswith(".pt")]
            if not pt_members:
                raise RuntimeError(
                    f"Zip from Drive contains no .pt file; got: {zf.namelist()!r}"
                )
            # Extract the first .pt (strip any subdir so we get the file content)
            member = pt_members[0]
            with zf.open(member) as src:
                output_path.write_bytes(src.read())
    finally:
        zip_path.unlink(missing_ok=True)


def _normalize_optional_path(provided_path: str | pathlib.Path | None) -> str | None:
    if provided_path is None:
        return None
    text = str(provided_path).strip()
    return text or None


def resolve_onset_model_path(provided_path: str | pathlib.Path | None) -> str:
    """Return path to onset model: use provided path if set and exists, else cache or download.

    If provided_path is non-empty and the file exists, return it.
    If provided_path is non-empty but file is missing, raise FileNotFoundError.
    If provided_path is empty/None: use file in default dir if present; else if
    DEFAULT_ONSET_DRIVE_ID is set, download via gdown and return path; else raise ValueError.

    Args:
        provided_path: User-supplied path to the onset model, or None to use default/cache.

    Returns:
        Absolute path to the onset model checkpoint (.pt).
    """
    normalized = _normalize_optional_path(provided_path)
    if normalized:
        p = pathlib.Path(normalized)
        if not p.is_file():
            raise FileNotFoundError(f"Onset model path does not exist: {p}")
        return str(p.resolve())

    default_dir = get_default_models_dir()
    cached = default_dir / _ONSET_FILENAME
    if cached.is_file():
        return str(cached)

    drive_id = _extract_drive_file_id(DEFAULT_ONSET_DRIVE_ID)
    if not drive_id:
        raise ValueError(
            "No onset model path provided and DEFAULT_ONSET_DRIVE_ID is not set. "
            "Set it in stepcovnet.core.pretrained or pass --onset_model_path."
        )

    _download_zip_and_extract_checkpoint(drive_id, cached)
    if not cached.is_file():
        raise RuntimeError(f"Download from Drive did not produce file: {cached}")
    return str(cached)


def resolve_arrow_model_path(provided_path: str | pathlib.Path | None) -> str:
    """Return path to arrow model: use provided path if set and exists, else cache or download.

    If provided_path is non-empty and the file exists, return it.
    If provided_path is non-empty but file is missing, raise FileNotFoundError.
    If provided_path is empty/None: use file in default dir if present; else if
    DEFAULT_ARROW_DRIVE_ID is set, download via gdown and return path; else raise ValueError.

    Args:
        provided_path: User-supplied path to the arrow model, or None to use default/cache.

    Returns:
        Absolute path to the arrow model checkpoint (.pt).
    """
    normalized = _normalize_optional_path(provided_path)
    if normalized:
        p = pathlib.Path(normalized)
        if not p.is_file():
            raise FileNotFoundError(f"Arrow model path does not exist: {p}")
        return str(p.resolve())

    default_dir = get_default_models_dir()
    cached = default_dir / _ARROW_FILENAME
    if cached.is_file():
        return str(cached)

    drive_id = _extract_drive_file_id(DEFAULT_ARROW_DRIVE_ID)
    if not drive_id:
        raise ValueError(
            "No arrow model path provided and DEFAULT_ARROW_DRIVE_ID is not set. "
            "Set it in stepcovnet.core.pretrained or pass --arrow_model_path."
        )

    _download_zip_and_extract_checkpoint(drive_id, cached)
    if not cached.is_file():
        raise RuntimeError(f"Download from Drive did not produce file: {cached}")
    return str(cached)


def clear_model_cache() -> None:
    """Remove cached onset and arrow model files from the default models directory.

    Does nothing if the cache directory or files do not exist. Only deletes the
    known default .pt filenames (current and legacy), not other contents of the
    directory.
    """
    default_dir = get_default_models_dir()
    for name in (_ONSET_FILENAME, _ARROW_FILENAME, *_LEGACY_CACHE_FILENAMES):
        path = default_dir / name
        if path.is_file():
            path.unlink(missing_ok=True)


def clear_mert_cache() -> int:
    """Remove cached ``.mert.npy`` feature files from the default MERT cache directory.

    Returns:
        Number of cached feature files removed.
    """
    cache_dir = get_default_mert_cache_dir()
    if cache_dir is None or not cache_dir.is_dir():
        return 0
    removed = 0
    for path in cache_dir.glob("*.mert.npy"):
        if path.is_file():
            path.unlink(missing_ok=True)
            removed += 1
    return removed


def refresh_model_cache() -> None:
    """Re-download onset and arrow models into the cache, replacing any existing files.

    Clears the cache then downloads both models from Google Drive using the default
    Drive IDs. Raises ValueError if either default Drive ID is not set. Raises
    RuntimeError if a download fails.
    """
    clear_model_cache()
    resolve_onset_model_path(None)
    resolve_arrow_model_path(None)
