"""Portable desktop runtime entrypoint, hardware probe, and preset weight sync."""

from __future__ import annotations

import argparse
import collections.abc
import contextlib
import dataclasses
import hashlib
import importlib
import json
import os
import pathlib
import sys
import tempfile
import urllib.parse
import urllib.request
from typing import Any

import torch

from stepcovnet import runtime
from stepcovnet.core import pretrained
from stepcovnet.generator import preset_loading, presets

BUNDLE_MANIFEST_REL: pathlib.PurePosixPath = pathlib.PurePosixPath(
    "app/bundle_manifest.json"
)
WEIGHTS_BASE_URL_ENV_VAR: str = "STEPCOVNET_WEIGHTS_BASE_URL"
DEFAULT_WEIGHTS_BASE_URL: str = (
    "https://github.com/cpuguy96/StepCOVNet/releases/download/weights"
)
DEFAULT_DESKTOP_PRESET: str = "fast"
_DOWNLOAD_CHUNK_BYTES: int = 1024 * 1024
_ALLOWED_DOWNLOAD_SCHEMES: frozenset[str] = frozenset({"https", "http", "file"})
_HTTPS_ONLY_SCHEMES: frozenset[str] = frozenset({"https"})
_DISABLED_MIRROR_VALUES: frozenset[str] = frozenset(
    {"0", "false", "off", "none", "disabled"}
)


@dataclasses.dataclass(frozen=True)
class AcceleratorInfo:
    """Detected PyTorch compute accelerator summary for the local desktop host.

    Attributes:
        device_type: Resolved PyTorch device type (e.g. ``"cuda"``, ``"mps"``,
            or ``"cpu"``).
        device_name: Human-readable GPU or CPU descriptor.
        cuda_available: Whether CUDA GPU acceleration is available.
        mps_available: Whether Apple Metal (MPS) acceleration is available.
        torch_version: Installed PyTorch version string.
    """

    device_type: str
    device_name: str
    cuda_available: bool
    mps_available: bool
    torch_version: str


@dataclasses.dataclass(frozen=True)
class PresetDownloadItem:
    """Single checkpoint download target belonging to a generation preset.

    Attributes:
        rel_path: POSIX relative path under ``app_root`` (e.g.
            ``models/release/stage1/.../best_slot_f1.pt``).
        sha256: Expected lowercase hex SHA-256 digest (empty disables digest check).
        url: Source download URL for the checkpoint file.
        dest_path: Destination filesystem path under ``app_root``.
    """

    rel_path: str
    sha256: str
    url: str
    dest_path: pathlib.Path


class _ValidatedRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Redirect handler that rejects scheme downgrades or disallowed schemes."""

    def __init__(self, allowed_schemes: frozenset[str]) -> None:
        super().__init__()
        self._allowed_schemes = allowed_schemes

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        """Validate redirect target URL scheme before following redirect.

        Args:
            req: Original request object.
            fp: Open response stream.
            code: HTTP redirect status code.
            msg: HTTP status message.
            headers: Response headers mapping.
            newurl: Redirect destination URL.

        Returns:
            New ``Request`` for ``newurl`` if scheme is permitted.

        Raises:
            ValueError: If ``newurl`` downgrades ``https`` or uses an unapproved scheme.
        """
        orig_scheme = urllib.parse.urlparse(req.full_url).scheme.lower()
        target_schemes = (
            _HTTPS_ONLY_SCHEMES if orig_scheme == "https" else self._allowed_schemes
        )
        validate_download_url(newurl, allowed_schemes=target_schemes)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def detect_accelerator() -> AcceleratorInfo:
    """Inspect PyTorch to determine the active desktop compute accelerator.

    Returns:
        Populated :class:`AcceleratorInfo` describing CUDA, MPS, or CPU support.
    """
    cuda_ok = bool(torch.cuda.is_available())
    mps_backend = getattr(torch.backends, "mps", None)
    mps_ok = bool(mps_backend is not None and mps_backend.is_available())
    resolved = runtime.resolve_device("auto")
    device_type = str(resolved.type)
    if cuda_ok and device_type == "cuda":
        try:
            device_name = str(torch.cuda.get_device_name(0))
        except Exception:  # noqa: BLE001
            device_name = "NVIDIA CUDA GPU"
    elif mps_ok and device_type == "mps":
        device_name = "Apple Silicon (MPS)"
    else:
        device_name = "CPU"
    return AcceleratorInfo(
        device_type=device_type,
        device_name=device_name,
        cuda_available=cuda_ok,
        mps_available=mps_ok,
        torch_version=str(torch.__version__),
    )


def format_accelerator_summary(info: AcceleratorInfo) -> str:
    """Return a concise single-line summary string for ``info``.

    Args:
        info: Detected :class:`AcceleratorInfo`.

    Returns:
        Human-readable summary line suitable for terminal or log output.
    """
    return (
        f"Compute device: {info.device_type.upper()} ({info.device_name}) | "
        f"PyTorch {info.torch_version}"
    )


def configure_portable_environment(
    app_root: str | pathlib.Path,
    *,
    overwrite: bool = False,
) -> dict[str, str]:
    """Configure self-contained portable environment variables under ``app_root``.

    Args:
        app_root: Root directory of the portable StepCOVNet installation.
        overwrite: When ``True``, overwrite any pre-existing values in
            ``os.environ``; otherwise only fill unset variables.

    Returns:
        Dictionary of resolved portable environment variable values.
    """
    root = pathlib.Path(app_root).resolve()
    cache_dir = root / "cache"
    models_dir = root / "models"
    cache_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    portable_presets = root / "app" / "configs" / "generation"
    presets_dir = (
        portable_presets
        if portable_presets.is_dir()
        else root / "configs" / "generation"
    )
    desired = {
        presets.APP_ROOT_ENV_VAR: str(root),
        pretrained.CACHE_DIR_ENV_VAR: str(cache_dir),
        presets.MODELS_BASE_DIR_ENV_VAR: str(root),
        presets.PRESETS_ENV_VAR: str(presets_dir),
        "HF_HOME": str(cache_dir / "hf_cache"),
        "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
        "TORCH_HOME": str(cache_dir / "torch_cache"),
        "STEPCOVNET_MERT_CACHE_DIR": str(cache_dir / "mert_cache"),
    }
    applied: dict[str, str] = {}
    for key, val in desired.items():
        if overwrite or not os.environ.get(key, "").strip():
            os.environ[key] = val
        applied[key] = os.environ[key]
    return applied


def load_bundle_manifest(app_root: str | pathlib.Path) -> dict[str, Any]:
    """Read ``app/bundle_manifest.json`` under ``app_root`` when present.

    Args:
        app_root: Root directory of the portable installation.

    Returns:
        Parsed manifest dictionary, or an empty dictionary if missing/invalid.
    """
    manifest_path = pathlib.Path(app_root) / BUNDLE_MANIFEST_REL
    if not manifest_path.is_file():
        return {}
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def validate_download_url(
    url: str,
    *,
    allowed_schemes: frozenset[str] = _ALLOWED_DOWNLOAD_SCHEMES,
) -> str:
    """Validate that ``url`` uses an approved scheme without remote ``file://`` hosts.

    Args:
        url: Candidate download URL.
        allowed_schemes: Permitted lowercase URL schemes.

    Returns:
        Trimmed, validated URL string.

    Raises:
        ValueError: If the scheme is disallowed, an HTTP(S) URL has no host, or
            a ``file://`` URL specifies a remote UNC/SMB host.
    """
    cleaned = url.strip()
    parsed = urllib.parse.urlparse(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in allowed_schemes:
        raise ValueError(
            f"Unsupported download URL scheme {parsed.scheme!r} in {url!r}; "
            f"expected one of {sorted(allowed_schemes)}."
        )
    if scheme in {"http", "https"} and not parsed.netloc:
        raise ValueError(f"Download URL is missing host: {url!r}")
    if scheme == "file" and parsed.netloc not in {"", "localhost"}:
        raise ValueError(
            f"Remote file:// URL host {parsed.netloc!r} is disallowed: {url!r}"
        )
    return cleaned


def _normalize_rel_checkpoint_path(raw_path: str) -> str:
    """Normalize and validate a manifest checkpoint path against traversal.

    Args:
        raw_path: Raw relative path read from a preset JSON manifest.

    Returns:
        Normalized relative POSIX path string.

    Raises:
        ValueError: If ``raw_path`` is empty, contains NUL bytes, is absolute,
            resolves to ``.``, or contains ``..`` path segments.
    """
    if "\x00" in raw_path:
        raise ValueError(f"Checkpoint path contains NUL byte: {raw_path!r}")
    cleaned = raw_path.strip().replace("\\", "/")
    if not cleaned:
        raise ValueError("Checkpoint path inside preset manifest is empty.")
    pure = pathlib.PurePosixPath(cleaned)
    if pure.is_absolute() or (len(cleaned) >= 2 and cleaned[1] == ":"):
        raise ValueError(
            f"Preset checkpoint path must be relative, got absolute path {raw_path!r}."
        )
    if ".." in pure.parts or pure.as_posix() in {"", "."}:
        raise ValueError(
            f"Preset checkpoint path must not escape app root: {raw_path!r}."
        )
    return pure.as_posix()


def _iter_manifest_entries(
    manifest: presets.GenerationPreset,
) -> list[tuple[str, str]]:
    """Return deduplicated, traversal-validated ``(rel_path, sha256)`` entries.

    Args:
        manifest: Loaded :class:`stepcovnet.generator.presets.GenerationPreset`.

    Returns:
        Ordered list of unique ``(rel_posix_path, sha256)`` tuples.

    Raises:
        ValueError: If any path is unsafe or duplicated with conflicting SHA-256.
    """
    seen: dict[str, str] = {}
    ordered_paths: list[str] = []

    def _record(raw_path: str, sha: str) -> None:
        rel = _normalize_rel_checkpoint_path(raw_path)
        norm_sha = sha.strip().lower()
        if rel in seen:
            if seen[rel] and norm_sha and seen[rel] != norm_sha:
                raise ValueError(
                    f"Conflicting SHA-256 digests for {rel}: {seen[rel]} vs {norm_sha}"
                )
            seen[rel] = seen[rel] or norm_sha
            return
        seen[rel] = norm_sha
        ordered_paths.append(rel)

    for spec in (*manifest.stage1.models, *manifest.stage2.models):
        _record(spec.path, spec.sha256)
    if manifest.stage2.meta_stacker_path:
        _record(manifest.stage2.meta_stacker_path, manifest.stage2.meta_stacker_sha256)
    kp_path = manifest.stage2.decoding.get("selection_kind_planner_path")
    if kp_path:
        _record(str(kp_path), manifest.stage2.kind_planner_sha256)

    return [(rel, seen[rel]) for rel in ordered_paths]


def is_github_releases_base_url(base_url: str) -> bool:
    """Return ``True`` if ``base_url`` points at a GitHub Releases download prefix.

    GitHub Release assets use flat filenames without subdirectories, so nested
    checkpoint paths are mapped via :func:`github_release_asset_name`.

    Args:
        base_url: Validated base URL string.

    Returns:
        ``True`` for ``https://github.com/<owner>/<repo>/releases/download/<tag>``.
    """
    parsed = urllib.parse.urlparse(base_url.strip())
    return (
        parsed.scheme.lower() == "https"
        and parsed.netloc.lower() == "github.com"
        and "/releases/download/" in parsed.path
    )


def github_release_asset_name(rel_path: str) -> str:
    """Map a relative checkpoint path to its flat GitHub Release asset filename.

    Args:
        rel_path: Relative POSIX checkpoint path (e.g.
            ``models/release/stage1/run/best.pt``).

    Returns:
        Deterministic flat asset name joining path parts with ``"--"``.
    """
    normalized = _normalize_rel_checkpoint_path(rel_path)
    return "--".join(pathlib.PurePosixPath(normalized).parts)


def collect_preset_download_items(
    preset_name: str,
    *,
    base_url: str,
    app_root: str | pathlib.Path,
    presets_dir: pathlib.Path | None = None,
) -> list[PresetDownloadItem]:
    """Collect deduplicated download items for every checkpoint in ``preset_name``.

    Args:
        preset_name: Generation preset name (e.g. ``"fast"`` or ``"champion"``).
        base_url: Base HTTPS/HTTP/file URL hosting ``models/release/...`` paths
            or a GitHub Releases ``/releases/download/<tag>`` prefix.
        app_root: Portable root directory under which files will be stored.
        presets_dir: Optional override for ``configs/generation``.

    Returns:
        Ordered list of unique :class:`PresetDownloadItem` entries.

    Raises:
        ValueError: If ``base_url`` is invalid or a manifest path is unsafe or
            has conflicting digests.
    """
    validated_base = validate_download_url(base_url).rstrip("/")
    use_flat_github_assets = is_github_releases_base_url(validated_base)
    root = pathlib.Path(app_root).resolve()
    manifest = presets.load_preset(preset_name, presets_dir=presets_dir)
    entries = _iter_manifest_entries(manifest)

    items: list[PresetDownloadItem] = []
    for rel, sha in entries:
        if use_flat_github_assets:
            url_tail = urllib.parse.quote(github_release_asset_name(rel), safe="")
        else:
            url_tail = urllib.parse.quote(rel, safe="/")
        dest = (root / rel).resolve()
        try:
            dest.relative_to(root)
        except ValueError as exc:
            raise ValueError(
                f"Checkpoint destination {dest} escapes app root {root}."
            ) from exc
        items.append(
            PresetDownloadItem(
                rel_path=rel,
                sha256=sha,
                url=f"{validated_base}/{url_tail}",
                dest_path=dest,
            )
        )
    return items


def download_file_verified(
    url: str,
    dest_path: pathlib.Path,
    *,
    expected_sha256: str = "",
    allow_unverified_remote: bool = False,
    timeout_sec: float = 60.0,
    progress_cb: collections.abc.Callable[[int, int | None], None] | None = None,
) -> bool:
    """Download ``url`` atomically into ``dest_path`` with SHA-256 verification.

    Skips the network transfer if ``dest_path`` already exists and matches
    ``expected_sha256``.

    Args:
        url: Validated HTTP/HTTPS/file source URL.
        dest_path: Target file path on disk.
        expected_sha256: Lowercase hex SHA-256 digest to verify (required for
            remote HTTP(S) downloads unless ``allow_unverified_remote=True``).
        allow_unverified_remote: Allow remote HTTP(S) downloads without a pinned
            SHA-256 digest (defaults to ``False``).
        timeout_sec: Socket timeout in seconds.
        progress_cb: Optional callback receiving ``(bytes_downloaded, total_bytes)``.

    Returns:
        ``True`` if the file was downloaded, or ``False`` if an existing valid
        local file was reused.

    Raises:
        ValueError: If ``url`` is invalid, a remote download omits ``expected_sha256``
            without ``allow_unverified_remote=True``, or SHA-256 verification fails.
    """
    validated_url = validate_download_url(url)
    scheme = urllib.parse.urlparse(validated_url).scheme.lower()
    expected = expected_sha256.strip().lower()
    if scheme in {"http", "https"} and not expected and not allow_unverified_remote:
        raise ValueError(
            f"Refusing remote checkpoint download without pinned SHA-256: {validated_url}"
        )
    if dest_path.is_file() and (
        not expected or preset_loading.compute_file_sha256(dest_path) == expected
    ):
        return False

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    req = urllib.request.Request(
        validated_url,
        headers={"User-Agent": "StepCOVNet-Portable/1.0"},
    )
    opener = urllib.request.build_opener(
        _ValidatedRedirectHandler(_ALLOWED_DOWNLOAD_SCHEMES)
    )
    tmp_path: pathlib.Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=dest_path.parent,
            prefix=f".{dest_path.name}.",
            suffix=".part",
            delete=False,
        ) as tmp_file:
            tmp_path = pathlib.Path(tmp_file.name)
            with opener.open(req, timeout=timeout_sec) as resp:
                raw_len = resp.headers.get("Content-Length")
                total_bytes = (
                    int(raw_len) if raw_len is not None and raw_len.isdigit() else None
                )
                written = 0
                while True:
                    chunk = resp.read(_DOWNLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    tmp_file.write(chunk)
                    digest.update(chunk)
                    written += len(chunk)
                    if progress_cb is not None:
                        progress_cb(written, total_bytes)
        actual = digest.hexdigest()
        if expected and actual != expected:
            raise ValueError(
                f"SHA-256 mismatch after downloading {validated_url}: "
                f"expected {expected[:16]}…, got {actual[:16]}…."
            )
        tmp_path.replace(dest_path)
        tmp_path = None
        return True
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def resolve_weights_base_url(
    explicit_url: str | None = None,
    *,
    app_root: pathlib.Path | None = None,
    use_default: bool = True,
) -> str | None:
    """Resolve the preset weights mirror URL from CLI, env, manifest, or default.

    Manifest-supplied URLs must use ``https://``; explicit CLI or environment
    overrides also permit local ``http://`` or ``file://`` mirrors, or ``"off"``
    / ``"none"`` / ``"0"`` to disable remote downloads completely.

    Args:
        explicit_url: Explicit CLI override URL, if provided.
        app_root: Optional portable app root for reading ``bundle_manifest.json``.
        use_default: When ``True`` (default), fall back to
            :data:`DEFAULT_WEIGHTS_BASE_URL` if no override is configured.

    Returns:
        Validated URL string, or ``None`` if remote mirror downloads are disabled.

    Raises:
        ValueError: If a configured URL uses a disallowed scheme.
    """
    if explicit_url and explicit_url.strip():
        cleaned = explicit_url.strip()
        if cleaned.lower() in _DISABLED_MIRROR_VALUES:
            return None
        return validate_download_url(cleaned)
    env_url = os.environ.get(WEIGHTS_BASE_URL_ENV_VAR, "").strip()
    if env_url:
        if env_url.lower() in _DISABLED_MIRROR_VALUES:
            return None
        return validate_download_url(env_url)
    if app_root is not None:
        manifest = load_bundle_manifest(app_root)
        manifest_url = str(manifest.get("weights_base_url", "")).strip()
        if manifest_url:
            if manifest_url.lower() in _DISABLED_MIRROR_VALUES:
                return None
            return validate_download_url(
                manifest_url, allowed_schemes=_HTTPS_ONLY_SCHEMES
            )
    return DEFAULT_WEIGHTS_BASE_URL if use_default else None


def ensure_preset_weights(
    preset_name: str,
    *,
    app_root: str | pathlib.Path,
    base_url: str | None = None,
    presets_dir: pathlib.Path | None = None,
    progress_cb: collections.abc.Callable[[str, int, int | None], None] | None = None,
) -> list[pathlib.Path]:
    """Ensure all checkpoints for ``preset_name`` exist locally and match SHA-256.

    Args:
        preset_name: Preset name (e.g. ``"fast"`` or ``"champion"``).
        app_root: Portable root directory containing ``models/``.
        base_url: Optional HTTPS/HTTP/file base URL for downloading missing files.
        presets_dir: Optional override for ``configs/generation``.
        progress_cb: Optional callback receiving ``(rel_path, bytes_done, total_bytes)``.

    Returns:
        Deduplicated list of local checkpoint paths under ``app_root``.

    Raises:
        FileNotFoundError: If checkpoints are missing and no download URL is
            configured.
        ValueError: If any manifest path is unsafe or any checkpoint fails SHA-256.
    """
    root = pathlib.Path(app_root).resolve()
    resolved_dir = (
        presets_dir if presets_dir is not None else presets.get_default_presets_dir()
    )
    loaded = presets.load_preset(preset_name, presets_dir=resolved_dir)
    # Always validate relative paths against traversal before touching disk.
    entries = _iter_manifest_entries(loaded)
    local_targets: list[tuple[str, str, pathlib.Path]] = []
    for rel, sha in entries:
        dest = (root / rel).resolve()
        try:
            dest.relative_to(root)
        except ValueError as exc:
            raise ValueError(
                f"Checkpoint destination {dest} escapes app root {root}."
            ) from exc
        local_targets.append((rel, sha, dest))

    if all(dest.is_file() for _, _, dest in local_targets):
        for _, sha, dest in local_targets:
            preset_loading.verify_file_sha256(dest, sha)
        return [dest for _, _, dest in local_targets]

    effective_url = resolve_weights_base_url(base_url, app_root=root)
    if not effective_url:
        raise FileNotFoundError(
            f"Checkpoints for preset {preset_name!r} are not present under {root}. "
            f"Pass --weights-base-url or set {WEIGHTS_BASE_URL_ENV_VAR}, or copy "
            f"the preset checkpoints into {root / 'models'}."
        )

    items = collect_preset_download_items(
        preset_name,
        base_url=effective_url,
        app_root=root,
        presets_dir=resolved_dir,
    )
    downloaded_paths: list[pathlib.Path] = []
    for item in items:
        item_cb: collections.abc.Callable[[int, int | None], None] | None = None
        if progress_cb is not None:

            def _item_progress(
                done: int, total: int | None, *, _rel: str = item.rel_path
            ) -> None:
                progress_cb(_rel, done, total)

            item_cb = _item_progress

        download_file_verified(
            item.url,
            item.dest_path,
            expected_sha256=item.sha256,
            progress_cb=item_cb,
        )
        downloaded_paths.append(item.dest_path)
    return downloaded_paths


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for ``stepcovnet-desktop``.

    Returns:
        Configured :class:`argparse.ArgumentParser`.
    """
    parser = argparse.ArgumentParser(
        prog="stepcovnet-desktop",
        description=(
            "Portable desktop launcher for StepCOVNet: configures isolated "
            "portable caches, checks GPU/CPU support, optionally syncs preset "
            "weights, and opens the Generator GUI."
        ),
    )
    parser.add_argument(
        "--app-root",
        default=None,
        help="Portable installation root directory (defaults to STEPCOVNET_APP_ROOT).",
    )
    parser.add_argument(
        "--preset",
        default=None,
        help=(
            "Preset to verify or download "
            f"(default: manifest default or {DEFAULT_DESKTOP_PRESET!r})."
        ),
    )
    parser.add_argument(
        "--weights-base-url",
        default=None,
        help=(
            "Base URL hosting models/release/... preset checkpoints "
            f"(defaults to ${WEIGHTS_BASE_URL_ENV_VAR} or bundle_manifest.json)."
        ),
    )
    parser.add_argument(
        "--download-preset",
        action="store_true",
        help="Download and SHA-256 verify checkpoints for --preset before launching.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Print accelerator and preset status summary and exit without opening GUI.",
    )
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Run environment setup and optional weight sync, then exit without GUI.",
    )
    return parser


def _resolve_app_root(explicit: str | None) -> pathlib.Path | None:
    """Resolve explicit or environment-configured portable ``app_root``.

    Args:
        explicit: Explicit ``--app-root`` CLI argument, if supplied.

    Returns:
        Resolved directory path, or ``None`` if neither CLI nor env is set.
    """
    if explicit and explicit.strip():
        return pathlib.Path(explicit).resolve()
    env_root = os.environ.get(presets.APP_ROOT_ENV_VAR, "").strip()
    if env_root:
        return pathlib.Path(env_root).resolve()
    return None


def _report_launch_error(
    message: str,
    *,
    app_root: pathlib.Path | None,
    headless: bool,
) -> None:
    """Surface startup errors via stderr, portable log file, and GUI dialog if windowed.

    Args:
        message: Human-readable error message.
        app_root: Optional portable root directory for writing ``desktop_launch.log``.
        headless: When ``True``, skip GUI error dialogs.
    """
    if app_root is not None:
        with contextlib.suppress(OSError):
            log_path = app_root / "cache" / "desktop_launch.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8") as log_f:
                log_f.write(f"[stepcovnet-desktop] {message}\n")
    if sys.stderr is not None:
        print(f"[stepcovnet-desktop] {message}", file=sys.stderr)
    elif not headless:
        with contextlib.suppress(Exception):
            tk_mb = importlib.import_module("tkinter.messagebox")
            tk_mb.showerror("StepCOVNet Setup Error", message)


def launch_gui() -> int:
    """Import and launch the StepCOVNet Desktop Studio UI lazily.

    Returns:
        Process exit code from ``stepcovnet.generator.ui_app.main()``.
    """
    ui_mod = importlib.import_module("stepcovnet.generator.ui_app")
    return int(ui_mod.main())


def main(argv: collections.abc.Sequence[str] | None = None) -> int:
    """Run the portable desktop launcher entrypoint."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    app_root = _resolve_app_root(args.app_root)
    if app_root is not None:
        configure_portable_environment(app_root)

    manifest = load_bundle_manifest(app_root) if app_root is not None else {}
    target_preset = (
        str(args.preset).strip()
        if args.preset
        else str(manifest.get("default_preset", DEFAULT_DESKTOP_PRESET)).strip()
        or DEFAULT_DESKTOP_PRESET
    )

    accel = detect_accelerator()
    if args.check:
        presets_dir = presets.get_default_presets_dir()
        avail = presets.list_presets(presets_dir)
        ready = (
            preset_loading.preset_checkpoints_available(
                target_preset,
                presets_dir=presets_dir,
                base_dir=app_root,
            )
            if target_preset in avail
            else False
        )
        print(format_accelerator_summary(accel))
        if app_root is not None:
            print(f"Portable root: {app_root}")
        print(f"Presets dir: {presets_dir} (available: {', '.join(avail) or 'none'})")
        print(f"Target preset: {target_preset} (checkpoints ready: {ready})")
        return 0

    try:
        weights_url = resolve_weights_base_url(args.weights_base_url, app_root=app_root)
    except ValueError as exc:
        _report_launch_error(
            f"Weight sync failed: {exc}",
            app_root=app_root,
            headless=bool(args.no_gui),
        )
        return 1

    should_sync = bool(args.download_preset)
    if should_sync:
        sync_root = app_root if app_root is not None else pathlib.Path.cwd()

        def _print_progress(rel_path: str, done: int, total: int | None) -> None:
            if sys.stdout is not None and total and total > 0 and done == total:
                mb = done / (1024 * 1024)
                print(f"  [verified] {rel_path} ({mb:.1f} MiB)")

        try:
            ensure_preset_weights(
                target_preset,
                app_root=sync_root,
                base_url=weights_url,
                progress_cb=_print_progress,
            )
        except (FileNotFoundError, ValueError, OSError) as exc:
            _report_launch_error(
                f"Weight sync failed: {exc}",
                app_root=app_root,
                headless=bool(args.no_gui),
            )
            return 1

    if args.no_gui:
        if sys.stdout is not None:
            print(format_accelerator_summary(accel))
        return 0

    return launch_gui()


__all__ = [
    "AcceleratorInfo",
    "BUNDLE_MANIFEST_REL",
    "DEFAULT_DESKTOP_PRESET",
    "DEFAULT_WEIGHTS_BASE_URL",
    "PresetDownloadItem",
    "WEIGHTS_BASE_URL_ENV_VAR",
    "build_parser",
    "collect_preset_download_items",
    "configure_portable_environment",
    "detect_accelerator",
    "download_file_verified",
    "ensure_preset_weights",
    "format_accelerator_summary",
    "github_release_asset_name",
    "is_github_releases_base_url",
    "launch_gui",
    "load_bundle_manifest",
    "main",
    "resolve_weights_base_url",
    "validate_download_url",
]


if __name__ == "__main__":
    raise SystemExit(main())
