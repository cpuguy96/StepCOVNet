"""SHA-256-verified preset checkpoint download primitives (shared by CLI & Desktop)."""

from __future__ import annotations

import collections.abc
import contextlib
import dataclasses
import hashlib
import os
import pathlib
import tempfile
import threading
import urllib.parse
import urllib.request
from typing import Any

from stepcovnet.core import download_cancel
from stepcovnet.generator import preset_loading, presets

DownloadCancelledError = download_cancel.DownloadCancelledError

WEIGHTS_BASE_URL_ENV_VAR: str = "STEPCOVNET_WEIGHTS_BASE_URL"
DEFAULT_WEIGHTS_BASE_URL: str = (
    "https://github.com/cpuguy96/StepCOVNet/releases/download/weights"
)
_DOWNLOAD_CHUNK_BYTES: int = 64 * 1024
_ALLOWED_DOWNLOAD_SCHEMES: frozenset[str] = frozenset({"https", "http", "file"})
_ALLOWED_REDIRECT_SCHEMES: frozenset[str] = frozenset({"https", "http"})
_HTTPS_ONLY_SCHEMES: frozenset[str] = frozenset({"https"})
_DISABLED_VALUES: frozenset[str] = frozenset({"0", "false", "off", "none", "disabled"})
_TRUTHY_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})


@dataclasses.dataclass(frozen=True)
class PresetDownloadItem:
    """Single checkpoint download target belonging to a generation preset.

    Attributes:
        rel_path: POSIX relative path under ``app_root``.
        sha256: Expected lowercase hex SHA-256 digest (empty disables check).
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
        """Validate redirect target URL scheme before following redirect."""
        orig_scheme = urllib.parse.urlparse(req.full_url).scheme.lower()
        target_schemes = (
            _HTTPS_ONLY_SCHEMES if orig_scheme == "https" else self._allowed_schemes
        )
        validate_download_url(newurl, allowed_schemes=target_schemes)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def is_offline_mode() -> bool:
    """Return ``True`` when environment variables disable network weight downloads."""
    for env_key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "STEPCOVNET_OFFLINE"):
        if os.environ.get(env_key, "").strip().lower() in _TRUTHY_VALUES:
            return True
    env_url = os.environ.get(WEIGHTS_BASE_URL_ENV_VAR, "").strip().lower()
    return env_url in _DISABLED_VALUES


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


def is_github_releases_base_url(base_url: str) -> bool:
    """Return ``True`` if ``base_url`` points at a GitHub Releases download prefix."""
    parsed = urllib.parse.urlparse(base_url.strip())
    return (
        parsed.scheme.lower() == "https"
        and parsed.netloc.lower() == "github.com"
        and "/releases/download/" in parsed.path
    )


def normalize_rel_checkpoint_path(raw_path: str) -> str:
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


def github_release_asset_name(rel_path: str) -> str:
    """Map a relative checkpoint path to its flat GitHub Release asset filename."""
    normalized = normalize_rel_checkpoint_path(rel_path)
    return "--".join(pathlib.PurePosixPath(normalized).parts)


def preset_release_asset_name(preset_name: str) -> str:
    """Return the flat GitHub Release asset name for a published preset JSON."""
    if "\x00" in preset_name:
        raise ValueError(f"Unsafe preset name: {preset_name!r}")
    clean = preset_name.strip().removesuffix(".json")
    if not clean or "/" in clean or "\\" in clean or ".." in clean:
        raise ValueError(f"Unsafe preset name: {preset_name!r}")
    return f"preset--{clean}.json"


def iter_manifest_entries(
    manifest: presets.GenerationPreset,
) -> list[tuple[str, str]]:
    """Return deduplicated, traversal-validated ``(rel_path, sha256)`` entries."""
    seen: dict[str, str] = {}
    ordered_paths: list[str] = []

    def _record(raw_path: str, sha: str) -> None:
        rel = normalize_rel_checkpoint_path(raw_path)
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
    if manifest.stage1.combiner_path:
        _record(manifest.stage1.combiner_path, manifest.stage1.combiner_sha256)
    if manifest.stage2.meta_stacker_path:
        _record(manifest.stage2.meta_stacker_path, manifest.stage2.meta_stacker_sha256)
    kp_multi = manifest.stage2.decoding.get("selection_kind_planner_paths")
    if kp_multi:
        shas = manifest.stage2.kind_planner_sha256s
        for idx, kp_item in enumerate(kp_multi):
            _record(str(kp_item), shas[idx] if shas is not None else "")
    elif kp_path := manifest.stage2.decoding.get("selection_kind_planner_path"):
        _record(str(kp_path), manifest.stage2.kind_planner_sha256)
    lv_path = manifest.stage2.decoding.get("selection_learned_verifier_path")
    if lv_path:
        _record(str(lv_path), manifest.stage2.learned_verifier_sha256)

    return [(rel, seen[rel]) for rel in ordered_paths]


def resolve_weights_base_url(
    explicit_url: str | None = None,
    *,
    manifest_url: str | None = None,
    use_default: bool = True,
) -> str | None:
    """Resolve the preset weights mirror URL from explicit arg, env, manifest, or default.

    Args:
        explicit_url: Explicit override URL (or ``"off"`` to disable).
        manifest_url: Optional ``https://`` URL from a bundle manifest.
        use_default: Fall back to :data:`DEFAULT_WEIGHTS_BASE_URL` when ``True``.

    Returns:
        Validated URL string, or ``None`` if remote downloads are disabled.
    """
    if explicit_url and explicit_url.strip():
        cleaned = explicit_url.strip()
        if cleaned.lower() in _DISABLED_VALUES:
            return None
        return validate_download_url(cleaned)
    env_url = os.environ.get(WEIGHTS_BASE_URL_ENV_VAR, "").strip()
    if env_url:
        if env_url.lower() in _DISABLED_VALUES:
            return None
        return validate_download_url(env_url)
    if manifest_url and manifest_url.strip():
        cleaned = manifest_url.strip()
        if cleaned.lower() in _DISABLED_VALUES:
            return None
        return validate_download_url(cleaned, allowed_schemes=_HTTPS_ONLY_SCHEMES)
    return DEFAULT_WEIGHTS_BASE_URL if use_default else None


def collect_preset_download_items(
    preset_name: str,
    *,
    base_url: str,
    app_root: str | pathlib.Path,
    presets_dir: pathlib.Path | None = None,
) -> list[PresetDownloadItem]:
    """Collect deduplicated download items for every checkpoint in ``preset_name``."""
    validated_base = validate_download_url(base_url).rstrip("/")
    use_flat_github_assets = is_github_releases_base_url(validated_base)
    root = pathlib.Path(app_root).resolve()
    manifest = presets.load_preset(preset_name, presets_dir=presets_dir, app_root=root)
    entries = iter_manifest_entries(manifest)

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


def _raise_if_cancelled(cancel_event: threading.Event | None) -> None:
    """Raise :class:`DownloadCancelledError` when ``cancel_event`` is set."""
    if cancel_event is not None and cancel_event.is_set():
        raise DownloadCancelledError("Download cancelled.")


def download_file_verified(
    url: str,
    dest_path: pathlib.Path,
    *,
    expected_sha256: str = "",
    allow_unverified_remote: bool = False,
    timeout_sec: float = 60.0,
    max_bytes: int | None = None,
    progress_cb: collections.abc.Callable[[int, int | None], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> bool:
    """Download ``url`` atomically into ``dest_path`` with SHA-256 verification.

    Args:
        url: Validated HTTP/HTTPS/file source URL.
        dest_path: Target file path on disk.
        expected_sha256: Lowercase hex SHA-256 digest to verify (required for
            remote HTTP(S) downloads unless ``allow_unverified_remote=True``).
        allow_unverified_remote: Allow remote HTTP(S) downloads without a pinned
            SHA-256 digest.
        timeout_sec: Socket timeout in seconds.
        max_bytes: Optional maximum response size cap in bytes.
        progress_cb: Optional callback receiving ``(bytes_downloaded, total_bytes)``.
        cancel_event: Optional cooperative cancellation event.

    Returns:
        ``True`` if downloaded, or ``False`` if an existing valid file was reused.

    Raises:
        ValueError: If ``url`` is invalid, a remote download omits ``expected_sha256``
            without ``allow_unverified_remote=True``, ``max_bytes`` is exceeded, or
            SHA-256 verification fails.
        DownloadCancelledError: If ``cancel_event`` is set before or during transfer.
    """
    _raise_if_cancelled(cancel_event)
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
        headers={"User-Agent": "StepCOVNet-PresetSync/1.0"},
    )
    redirect_handler = _ValidatedRedirectHandler(_ALLOWED_REDIRECT_SCHEMES)
    tmp_path: pathlib.Path | None = None
    tracker_cm: contextlib.AbstractContextManager[
        download_cancel.CancelSocketTracker | None
    ] = (
        download_cancel.CancelSocketTracker(cancel_event)
        if cancel_event is not None
        else contextlib.nullcontext(None)
    )
    try:
        with (
            tracker_cm as tracker,
            tempfile.NamedTemporaryFile(
                mode="wb",
                dir=dest_path.parent,
                prefix=f".{dest_path.name}.",
                suffix=".part",
                delete=False,
            ) as tmp_file,
        ):
            tmp_path = pathlib.Path(tmp_file.name)
            opener = (
                download_cancel.build_cancellable_opener(
                    redirect_handler,
                    cancel_event=cancel_event,
                    tracker=tracker,
                )
                if cancel_event is not None and tracker is not None
                else urllib.request.build_opener(redirect_handler)
            )
            _raise_if_cancelled(cancel_event)
            with opener.open(req, timeout=timeout_sec) as resp:
                if tracker is not None:
                    tracker.register_socket(download_cancel.extract_socket(resp))
                raw_len = resp.headers.get("Content-Length")
                len_text = raw_len.strip() if raw_len is not None else ""
                total_bytes = (
                    int(len_text) if len_text.isascii() and len_text.isdigit() else None
                )
                written = 0
                while True:
                    _raise_if_cancelled(cancel_event)
                    chunk = resp.read(_DOWNLOAD_CHUNK_BYTES)
                    _raise_if_cancelled(cancel_event)
                    if not chunk:
                        break
                    written += len(chunk)
                    if max_bytes is not None and written > max_bytes:
                        raise ValueError(
                            f"Download from {validated_url} exceeded {max_bytes} bytes."
                        )
                    tmp_file.write(chunk)
                    digest.update(chunk)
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
    except DownloadCancelledError:
        raise
    except Exception as exc:  # noqa: BLE001
        if cancel_event is not None and cancel_event.is_set():
            raise DownloadCancelledError("Download cancelled.") from exc
        raise
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def ensure_preset_weights(
    preset_name: str,
    *,
    app_root: str | pathlib.Path,
    base_url: str | None = None,
    manifest_url: str | None = None,
    presets_dir: pathlib.Path | None = None,
    progress_cb: collections.abc.Callable[[str, int, int | None], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> list[pathlib.Path]:
    """Ensure all checkpoints for ``preset_name`` exist locally and match SHA-256."""
    _raise_if_cancelled(cancel_event)
    root = pathlib.Path(app_root).resolve()
    loaded = presets.load_preset(preset_name, presets_dir=presets_dir, app_root=root)
    entries = iter_manifest_entries(loaded)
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
            _raise_if_cancelled(cancel_event)
            preset_loading.verify_file_sha256(dest, sha)
        return [dest for _, _, dest in local_targets]

    effective_url = resolve_weights_base_url(base_url, manifest_url=manifest_url)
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
        presets_dir=presets_dir,
    )
    downloaded_paths: list[pathlib.Path] = []
    for item in items:
        _raise_if_cancelled(cancel_event)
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
            cancel_event=cancel_event,
        )
        downloaded_paths.append(item.dest_path)
    return downloaded_paths


__all__ = [
    "DEFAULT_WEIGHTS_BASE_URL",
    "DownloadCancelledError",
    "PresetDownloadItem",
    "WEIGHTS_BASE_URL_ENV_VAR",
    "collect_preset_download_items",
    "download_file_verified",
    "ensure_preset_weights",
    "github_release_asset_name",
    "is_github_releases_base_url",
    "is_offline_mode",
    "iter_manifest_entries",
    "normalize_rel_checkpoint_path",
    "preset_release_asset_name",
    "resolve_weights_base_url",
    "validate_download_url",
]
