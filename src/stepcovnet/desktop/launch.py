"""Portable desktop runtime entrypoint, hardware probe, and preset weight sync."""

from __future__ import annotations

import argparse
import collections.abc
import contextlib
import dataclasses
import importlib
import json
import os
import pathlib
import sys
import threading
from typing import Any

from stepcovnet.core import disk_cache, pretrained
from stepcovnet.generator import preset_downloads, preset_loading, preset_sync, presets

_LAZY_MODULES: dict[str, str] = {
    "runtime": "stepcovnet.runtime",
    "torch": "torch",
}


def _require_module(alias: str) -> Any:
    """Return a lazily imported heavy dependency (``torch`` or ``runtime``)."""
    existing = globals().get(alias)
    if existing is not None:
        return existing
    mod = importlib.import_module(_LAZY_MODULES[alias])
    globals()[alias] = mod
    return mod


def __getattr__(name: str) -> Any:
    """Lazily resolve ``torch`` and ``runtime`` on attribute access."""
    if name in _LAZY_MODULES:
        return _require_module(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


BUNDLE_MANIFEST_REL: pathlib.PurePosixPath = pathlib.PurePosixPath(
    "app/bundle_manifest.json"
)
WEIGHTS_BASE_URL_ENV_VAR: str = preset_downloads.WEIGHTS_BASE_URL_ENV_VAR
DEFAULT_WEIGHTS_BASE_URL: str = preset_downloads.DEFAULT_WEIGHTS_BASE_URL
DEFAULT_DESKTOP_PRESET: str = "fast"
_ALLOWED_DOWNLOAD_SCHEMES: frozenset[str] = preset_downloads._ALLOWED_DOWNLOAD_SCHEMES  # noqa: SLF001
_ALLOWED_REDIRECT_SCHEMES: frozenset[str] = preset_downloads._ALLOWED_REDIRECT_SCHEMES  # noqa: SLF001
_HTTPS_ONLY_SCHEMES: frozenset[str] = preset_downloads._HTTPS_ONLY_SCHEMES  # noqa: SLF001
DownloadCancelledError = preset_downloads.DownloadCancelledError
PresetDownloadItem = preset_downloads.PresetDownloadItem
_ValidatedRedirectHandler = preset_downloads._ValidatedRedirectHandler  # noqa: SLF001
validate_download_url = preset_downloads.validate_download_url
_normalize_rel_checkpoint_path = preset_downloads.normalize_rel_checkpoint_path
_iter_manifest_entries = preset_downloads.iter_manifest_entries
is_github_releases_base_url = preset_downloads.is_github_releases_base_url
github_release_asset_name = preset_downloads.github_release_asset_name
collect_preset_download_items = preset_downloads.collect_preset_download_items
download_file_verified = preset_downloads.download_file_verified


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


def detect_accelerator() -> AcceleratorInfo:
    """Inspect PyTorch to determine the active desktop compute accelerator.

    Returns an ``"online"`` placeholder cleanly when running inside a thin
    Online-only desktop shell without PyTorch installed.

    Returns:
        Populated :class:`AcceleratorInfo` describing CUDA, MPS, CPU, or Online-only state.
    """
    try:
        torch_mod = _require_module("torch")
        runtime_mod = _require_module("runtime")
    except ImportError:
        return AcceleratorInfo(
            device_type="online",
            device_name="Online only",
            cuda_available=False,
            mps_available=False,
            torch_version="",
        )
    cuda_ok = bool(torch_mod.cuda.is_available())
    mps_backend = getattr(torch_mod.backends, "mps", None)
    mps_ok = bool(mps_backend is not None and mps_backend.is_available())
    resolved = runtime_mod.resolve_device("auto")
    device_type = str(resolved.type)
    if cuda_ok and device_type == "cuda":
        try:
            device_name = str(torch_mod.cuda.get_device_name(0))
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
        torch_version=str(torch_mod.__version__),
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
        disk_cache.BEAT_MERT_CACHE_MAX_GIB_ENV_VAR: "1.0",
        disk_cache.AUX_CACHE_MAX_GIB_ENV_VAR: "1.0",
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


def resolve_weights_base_url(
    explicit_url: str | None = None,
    *,
    app_root: pathlib.Path | None = None,
    use_default: bool = True,
) -> str | None:
    """Resolve the preset weights mirror URL from CLI, env, manifest, or default.

    Args:
        explicit_url: Explicit CLI override URL, if provided.
        app_root: Optional portable app root for reading ``bundle_manifest.json``.
        use_default: When ``True`` (default), fall back to
            :data:`DEFAULT_WEIGHTS_BASE_URL` if no override is configured.

    Returns:
        Validated URL string, or ``None`` if remote mirror downloads are disabled.
    """
    manifest_url: str | None = None
    if app_root is not None:
        manifest = load_bundle_manifest(app_root)
        raw_manifest_url = str(manifest.get("weights_base_url", "")).strip()
        if raw_manifest_url:
            manifest_url = raw_manifest_url
    return preset_downloads.resolve_weights_base_url(
        explicit_url, manifest_url=manifest_url, use_default=use_default
    )


def refresh_remote_presets(
    app_root: str | pathlib.Path,
    *,
    base_url: str | None = None,
    force: bool = False,
    timeout_sec: float = 5.0,
) -> preset_sync.PresetSyncResult:
    """Refresh compatible newer preset manifests into ``<app_root>/presets``.

    Safe to call on startup or before model downloads: respects offline env
    flags, enforces capability & SHA-256 verification, and never raises on
    network errors.

    Args:
        app_root: Writable portable/installed app root directory.
        base_url: Optional override mirror base URL.
        force: Bypass the default TTL throttle when ``True``.
        timeout_sec: Network timeout in seconds.

    Returns:
        :class:`stepcovnet.generator.preset_sync.PresetSyncResult`.
    """
    root = pathlib.Path(app_root).resolve()
    try:
        effective_url = resolve_weights_base_url(base_url, app_root=root)
    except ValueError:
        return preset_sync.PresetSyncResult(skipped_reason="invalid_url")
    if not effective_url:
        return preset_sync.PresetSyncResult(skipped_reason="disabled")
    portable_presets = root / "app" / "configs" / "generation"
    bundled_dir = (
        portable_presets
        if portable_presets.is_dir()
        else root / "configs" / "generation"
    )
    overlay_dir = presets.get_preset_overlay_dir(root)
    if overlay_dir is None:
        return preset_sync.PresetSyncResult(skipped_reason="git_checkout")
    return preset_sync.sync_remote_presets(
        overlay_dir=overlay_dir,
        bundled_presets_dir=bundled_dir,
        base_url=effective_url,
        force=force,
        timeout_sec=timeout_sec,
    )


def ensure_preset_weights(
    preset_name: str,
    *,
    app_root: str | pathlib.Path,
    base_url: str | None = None,
    presets_dir: pathlib.Path | None = None,
    progress_cb: collections.abc.Callable[[str, int, int | None], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> list[pathlib.Path]:
    """Ensure all checkpoints for ``preset_name`` exist locally and match SHA-256."""
    root = pathlib.Path(app_root).resolve()
    manifest = load_bundle_manifest(root)
    manifest_url = str(manifest.get("weights_base_url", "")).strip() or None
    return preset_downloads.ensure_preset_weights(
        preset_name,
        app_root=root,
        base_url=base_url,
        manifest_url=manifest_url,
        presets_dir=presets_dir,
        progress_cb=progress_cb,
        cancel_event=cancel_event,
    )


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
        Process exit code from ``stepcovnet.desktop.ui_app.main()``.
    """
    ui_mod = importlib.import_module("stepcovnet.desktop.ui_app")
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

    if args.check:
        accel = detect_accelerator()
        presets_dir = presets.resolve_bundled_presets_dir(None, app_root)
        avail = presets.list_presets(app_root=app_root)
        ready = (
            preset_loading.preset_checkpoints_available(
                target_preset,
                app_root=app_root,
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
            print(format_accelerator_summary(detect_accelerator()))
        return 0

    return launch_gui()


__all__ = [
    "AcceleratorInfo",
    "BUNDLE_MANIFEST_REL",
    "DEFAULT_DESKTOP_PRESET",
    "DEFAULT_WEIGHTS_BASE_URL",
    "DownloadCancelledError",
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
    "refresh_remote_presets",
    "resolve_weights_base_url",
    "validate_download_url",
]


if __name__ == "__main__":
    raise SystemExit(main())
