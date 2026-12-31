"""Build a tiny (~15-25 MB) portable ``uv`` desktop release bundle for StepCOVNet.

Assembles a self-contained portable ZIP containing:
- ``bin/uv[.exe]`` (official Astral standalone ``uv`` binary)
- ``app/stepcovnet-*.whl`` + ``app/requirements-desktop.txt`` (from ``pyproject.toml``)
- ``app/configs/generation/`` (presets + priors) & referenced ``stage1``/``baselines`` JSONs
- ``app/bundle_manifest.json`` (version, platform, SHA-256 digests, optional weights URL)
- Platform launchers (``Launch StepCOVNet.bat`` / ``.command`` / ``.sh`` + CLI wrapper)

On first launch, the launcher creates an isolated local Python 3.13 + PyTorch
environment inside the portable folder using ``uv --torch-backend auto``
(NVIDIA CUDA when detected, Apple Silicon MPS on macOS, or CPU otherwise).
"""

from __future__ import annotations

import argparse
import collections.abc
import contextlib
import dataclasses
import hashlib
import json
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import urllib.parse
import urllib.request
import zipfile
from typing import Any

from tools.release import license_compliance, portable_templates

DEFAULT_PYTHON_VERSION: str = "3.13"
DEFAULT_UV_VERSION: str = "0.11.26"
DEFAULT_PRESET_NAME: str = "fast"
DEFAULT_WEIGHTS_BASE_URL: str = (
    "https://github.com/cpuguy96/StepCOVNet/releases/download/weights"
)
_HASH_CHUNK_BYTES: int = 1024 * 1024
MAX_UV_BINARY_BYTES: int = 128 * 1024 * 1024
_WHEEL_BUILD_TIMEOUT_SEC: int = 300


@dataclasses.dataclass(frozen=True)
class UvAssetSpec:
    """Official ``astral-sh/uv`` release archive descriptor for one platform.

    Attributes:
        archive_name: Release asset filename on GitHub Releases.
        binary_name: Executable filename extracted into ``bin/``.
    """

    archive_name: str
    binary_name: str


UV_ASSET_SPECS: dict[str, UvAssetSpec] = {
    "windows-x64": UvAssetSpec(
        archive_name="uv-x86_64-pc-windows-msvc.zip",
        binary_name="uv.exe",
    ),
    "macos-arm64": UvAssetSpec(
        archive_name="uv-aarch64-apple-darwin.tar.gz",
        binary_name="uv",
    ),
    "linux-x64": UvAssetSpec(
        archive_name="uv-x86_64-unknown-linux-gnu.tar.gz",
        binary_name="uv",
    ),
}


@dataclasses.dataclass(frozen=True)
class PortableBundleResult:
    """Output summary returned by :func:`build_portable_bundle`.

    Attributes:
        platform_id: Built target platform identifier.
        version: StepCOVNet version string.
        archive_path: Path to the generated ``.zip`` archive.
        sha256_path: Path to the accompanying ``.sha256`` checksum file.
        archive_sha256: Lowercase hex SHA-256 digest of ``archive_path``.
        archive_size_bytes: Byte size of ``archive_path``.
        staging_dir: Path to retained staging directory, or ``None`` if cleaned.
    """

    platform_id: str
    version: str
    archive_path: pathlib.Path
    sha256_path: pathlib.Path
    archive_sha256: str
    archive_size_bytes: int
    staging_dir: pathlib.Path | None


def _repo_root() -> pathlib.Path:
    """Return the StepCOVNet repository root directory."""
    return pathlib.Path(__file__).resolve().parents[2]


def compute_sha256(path: pathlib.Path) -> str:
    """Return lowercase hex SHA-256 digest of ``path``.

    Args:
        path: File path to hash.

    Returns:
        Lowercase 64-character hex SHA-256 digest string.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def detect_host_platform() -> str:
    """Map the current host OS/architecture to a supported portable platform ID.

    Returns:
        One of :data:`tools.release.portable_templates.SUPPORTED_PLATFORMS`.

    Raises:
        RuntimeError: If the host OS/architecture is not supported.
    """
    sys_name = sys.platform.lower()
    machine = platform.machine().lower()
    if sys_name.startswith("win"):
        return "windows-x64"
    if sys_name == "darwin":
        if machine in {"arm64", "aarch64"}:
            return "macos-arm64"
        raise RuntimeError(
            f"Unsupported macOS architecture {machine!r}; pass --platform explicitly."
        )
    if sys_name.startswith("linux") and machine in {"x86_64", "amd64"}:
        return "linux-x64"
    raise RuntimeError(
        f"Unsupported host platform ({sys_name}/{machine}); pass --platform explicitly."
    )


def read_pyproject_desktop_metadata(
    pyproject_path: pathlib.Path,
) -> tuple[str, list[str]]:
    """Read package version and ``[desktop]`` requirements from ``pyproject.toml``.

    Args:
        pyproject_path: Path to ``pyproject.toml``.

    Returns:
        Tuple ``(version, desktop_requirements)``.

    Raises:
        ValueError: If version or ``desktop`` optional dependencies are missing,
            or if a disallowed copyleft package is listed.
    """
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    project = data.get("project", {})
    version = str(project.get("version", "")).strip()
    if not version:
        raise ValueError(f"Missing [project].version in {pyproject_path}")
    opt_deps = project.get("optional-dependencies", {})
    desktop_deps = opt_deps.get("desktop")
    if not isinstance(desktop_deps, list) or not desktop_deps:
        raise ValueError(
            f"Missing non-empty [project.optional-dependencies].desktop in {pyproject_path}"
        )
    return version, license_compliance.validate_bundled_requirements(
        desktop_deps,
        source_label=f"{pyproject_path.name} [desktop]",
    )


def read_pyproject_desktop_online_requirements(
    pyproject_path: pathlib.Path,
) -> list[str]:
    """Read lightweight ``[desktop-online]`` requirements from ``pyproject.toml``.

    Falls back to ``[desktop]`` requirements if ``desktop-online`` is absent.

    Args:
        pyproject_path: Path to ``pyproject.toml``.

    Returns:
        List of requirement specifiers for the thin Online desktop shell.

    Raises:
        ValueError: If a disallowed copyleft package is listed.
    """
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    opt_deps = data.get("project", {}).get("optional-dependencies", {})
    online_deps = opt_deps.get("desktop-online")
    if isinstance(online_deps, list) and online_deps:
        return license_compliance.validate_bundled_requirements(
            online_deps,
            source_label=f"{pyproject_path.name} [desktop-online]",
        )
    _, desktop_deps = read_pyproject_desktop_metadata(pyproject_path)
    return desktop_deps


def collect_referenced_stage1_configs(
    repo_root: pathlib.Path,
) -> list[tuple[str, pathlib.Path]]:
    """Collect Stage-1/baseline JSON configs referenced by generation presets.

    Args:
        repo_root: Repository root containing ``configs/generation``,
            ``configs/stage1``, and ``configs/baselines``.

    Returns:
        Sorted list of ``(subdir_name, config_path)`` tuples for existing
        referenced configs (e.g. ``("stage1", Path(".../run.json"))``).
    """
    gen_dir = repo_root / "configs" / "generation"
    if not gen_dir.is_dir():
        return []
    found: dict[tuple[str, str], pathlib.Path] = {}
    for manifest_path in sorted(gen_dir.glob("*.json")):
        if manifest_path.name == "default.json":
            continue
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        for entry in payload.get("stage1", {}).get("models", []):
            if not isinstance(entry, dict):
                continue
            raw_path = str(entry.get("path", "")).strip()
            if not raw_path:
                continue
            run_name = pathlib.PurePosixPath(raw_path.replace("\\", "/")).parent.name
            if not run_name:
                continue
            for subdir in ("stage1", "baselines"):
                cand = repo_root / "configs" / subdir / f"{run_name}.json"
                if cand.is_file():
                    found[(subdir, cand.name)] = cand
    return [(subdir, found[(subdir, name)]) for subdir, name in sorted(found)]


def build_wheel(
    repo_root: pathlib.Path,
    out_dir: pathlib.Path,
    *,
    uv_bin: str | None = None,
) -> pathlib.Path:
    """Build the pure-Python ``stepcovnet`` wheel cleanly into ``out_dir``.

    Args:
        repo_root: StepCOVNet repository root directory.
        out_dir: Directory where the built ``.whl`` file will be written.
        uv_bin: Optional path to a local ``uv`` executable.

    Returns:
        Path to the newly built ``.whl`` file.

    Raises:
        RuntimeError: If wheel building fails or produces no wheel.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_uv = uv_bin or shutil.which("uv")
    with tempfile.TemporaryDirectory(prefix="stepcovnet_whl_") as tmp_dir:
        tmp_out = pathlib.Path(tmp_dir)
        if resolved_uv:
            cmd = [resolved_uv, "build", "--wheel", "--out-dir", str(tmp_out)]
        else:
            cmd = [
                sys.executable,
                "-m",
                "pip",
                "wheel",
                "--no-deps",
                "--no-build-isolation",
                "-w",
                str(tmp_out),
                str(repo_root),
            ]
        res = subprocess.run(
            cmd,
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=_WHEEL_BUILD_TIMEOUT_SEC,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"Wheel build failed (exit {res.returncode}):\n"
                f"stdout: {res.stdout}\nstderr: {res.stderr}"
            )
        wheels = sorted(tmp_out.glob("stepcovnet-*.whl"))
        if not wheels:
            raise RuntimeError(f"Wheel build succeeded but no .whl found in {tmp_out}")
        built = wheels[-1]
        target = out_dir / built.name
        shutil.copy2(built, target)
        return target


def _stream_bounded_to_file(
    src: Any,
    dest_path: pathlib.Path,
    *,
    max_bytes: int = MAX_UV_BINARY_BYTES,
) -> None:
    """Stream ``src`` atomically into ``dest_path`` enforcing ``max_bytes`` limit.

    Args:
        src: Readable binary file-like object.
        dest_path: Destination file path on disk.
        max_bytes: Maximum allowed extracted byte size.

    Raises:
        ValueError: If extracted bytes exceed ``max_bytes``.
    """
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: pathlib.Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=dest_path.parent,
            prefix=f".{dest_path.name}.",
            suffix=".part",
            delete=False,
        ) as tmp_f:
            tmp_path = pathlib.Path(tmp_f.name)
            total = 0
            while True:
                chunk = src.read(_HASH_CHUNK_BYTES)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError(
                        f"Extracted binary exceeds {max_bytes} byte safety limit."
                    )
                tmp_f.write(chunk)
        tmp_path.replace(dest_path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def extract_uv_binary_from_archive(
    archive_path: pathlib.Path,
    *,
    binary_name: str,
    dest_path: pathlib.Path,
    max_bytes: int = MAX_UV_BINARY_BYTES,
) -> pathlib.Path:
    """Extract ``binary_name`` (``uv`` or ``uv.exe``) safely from a release archive.

    Args:
        archive_path: Downloaded ``.zip`` or ``.tar.gz`` release archive.
        binary_name: Exact basename to extract (``"uv"`` or ``"uv.exe"``).
        dest_path: Destination file path for the extracted executable.
        max_bytes: Safety cap on extracted binary size in bytes.

    Returns:
        Resolved ``dest_path`` after extraction.

    Raises:
        FileNotFoundError: If ``binary_name`` is not present in ``archive_path``.
        ValueError: If ``archive_path`` uses an unsupported extension or exceeds
            the binary size safety cap.
    """
    name_lower = archive_path.name.lower()
    if name_lower.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            match = next(
                (
                    info
                    for info in zf.infolist()
                    if not info.is_dir()
                    and pathlib.PurePosixPath(info.filename).name == binary_name
                ),
                None,
            )
            if match is None:
                raise FileNotFoundError(
                    f"{binary_name!r} not found inside zip archive {archive_path}"
                )
            with zf.open(match, "r") as src:
                _stream_bounded_to_file(src, dest_path, max_bytes=max_bytes)
    elif name_lower.endswith((".tar.gz", ".tgz")):
        with tarfile.open(archive_path, "r:gz") as tf:
            match_member = next(
                (
                    member
                    for member in tf.getmembers()
                    if member.isfile()
                    and pathlib.PurePosixPath(member.name).name == binary_name
                ),
                None,
            )
            if match_member is None:
                raise FileNotFoundError(
                    f"{binary_name!r} not found inside tar archive {archive_path}"
                )
            extracted = tf.extractfile(match_member)
            if extracted is None:
                raise FileNotFoundError(
                    f"Could not read {binary_name!r} from tar archive {archive_path}"
                )
            with extracted:
                _stream_bounded_to_file(extracted, dest_path, max_bytes=max_bytes)
    else:
        raise ValueError(f"Unsupported uv archive format: {archive_path.name!r}")

    if not binary_name.endswith(".exe"):
        dest_path.chmod(dest_path.stat().st_mode | 0o755)
    return dest_path.resolve()


def download_uv_binary(
    platform_id: str,
    dest_path: pathlib.Path,
    *,
    uv_version: str = DEFAULT_UV_VERSION,
    expected_sha256: str = "",
    timeout_sec: float = 120.0,
) -> pathlib.Path:
    """Download the official Astral ``uv`` binary for ``platform_id`` into ``dest_path``.

    Args:
        platform_id: Target platform identifier.
        dest_path: Destination path for the extracted ``uv`` binary.
        uv_version: Pinned ``astral-sh/uv`` GitHub release version.
        expected_sha256: Optional SHA-256 digest of the downloaded archive.
        timeout_sec: Network timeout in seconds.

    Returns:
        Path to the extracted ``uv`` binary.

    Raises:
        ValueError: If ``platform_id`` or ``uv_version`` is invalid, or SHA-256
            verification fails.
    """
    spec = UV_ASSET_SPECS.get(platform_id)
    if spec is None:
        raise ValueError(f"Unsupported platform for uv download: {platform_id!r}")
    safe_uv_ver = portable_templates.validate_template_token(
        uv_version, field_name="uv_version"
    )
    url = (
        f"https://github.com/astral-sh/uv/releases/download/"
        f"{safe_uv_ver}/{spec.archive_name}"
    )
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "StepCOVNet-Portable-Builder/1.0"},
    )
    with tempfile.TemporaryDirectory(prefix="stepcovnet_uv_dl_") as tmp_dir:
        archive_path = pathlib.Path(tmp_dir) / spec.archive_name
        with (
            urllib.request.urlopen(req, timeout=timeout_sec) as resp,
            archive_path.open("wb") as out_f,
        ):
            shutil.copyfileobj(resp, out_f)
        if expected_sha256.strip():
            actual = compute_sha256(archive_path)
            if actual != expected_sha256.strip().lower():
                raise ValueError(
                    f"SHA-256 mismatch for {spec.archive_name}: "
                    f"expected {expected_sha256}, got {actual}"
                )
        return extract_uv_binary_from_archive(
            archive_path,
            binary_name=spec.binary_name,
            dest_path=dest_path,
        )


def write_zip_preserving_permissions(
    source_dir: pathlib.Path,
    archive_path: pathlib.Path,
    *,
    root_folder_name: str,
    executable_rel_paths: collections.abc.Collection[str] = (),
) -> pathlib.Path:
    """Create a deterministic ZIP archive preserving explicit POSIX execute bits.

    Uses ``executable_rel_paths`` exclusively (never host ``st_mode`` bits, which
    leak ``0o777`` on NTFS/WSL2 mounts) and streams entries without buffering
    entire binaries into memory.

    Args:
        source_dir: Directory whose contents will be archived.
        archive_path: Output ``.zip`` path.
        root_folder_name: Top-level folder name inside the archive.
        executable_rel_paths: POSIX relative paths inside ``source_dir`` that
            must have ``0o755`` mode bits recorded in the ZIP header.

    Returns:
        Resolved path to ``archive_path``.
    """
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    exec_set = set(executable_rel_paths)
    with zipfile.ZipFile(
        archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as zf:
        for file_path in sorted(source_dir.rglob("*")):
            if not file_path.is_file():
                continue
            rel_posix = file_path.relative_to(source_dir).as_posix()
            arcname = f"{root_folder_name}/{rel_posix}"
            info = zipfile.ZipInfo(arcname)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3  # Unix permissions respected by unzip/macOS/Linux
            unix_mode = (0o100755 if rel_posix in exec_set else 0o100644) << 16
            info.external_attr = unix_mode
            with file_path.open("rb") as src_f, zf.open(info, "w") as dst_f:
                shutil.copyfileobj(src_f, dst_f, length=_HASH_CHUNK_BYTES)
    return archive_path.resolve()


def _copy_tree_files(src_dir: pathlib.Path, dst_dir: pathlib.Path) -> None:
    """Copy all regular files under ``src_dir`` into ``dst_dir`` preserving layout.

    Args:
        src_dir: Source directory to copy from (no-op if absent).
        dst_dir: Destination directory mirroring ``src_dir``.
    """
    if not src_dir.is_dir():
        return
    for item in sorted(src_dir.rglob("*")):
        if not item.is_file():
            continue
        rel = item.relative_to(src_dir)
        target = dst_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item, target)


def _validate_manifest_weights_url(raw_url: str) -> str:
    """Validate optional ``weights_base_url`` written to ``bundle_manifest.json``.

    Args:
        raw_url: Raw CLI/env URL string (empty string is permitted).

    Returns:
        Trimmed validated HTTPS URL string, or ``""`` when empty.

    Raises:
        ValueError: If non-empty and not a valid ``https://`` URL with a host.
    """
    cleaned = raw_url.strip()
    if not cleaned:
        return ""
    if cleaned.lower() in {"off", "none", "0", "false"}:
        return "off"
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme.lower() != "https" or not parsed.netloc:
        raise ValueError(
            f"Bundle weights_base_url must be a valid https:// URL or 'off', got {raw_url!r}"
        )
    return cleaned


def build_portable_bundle(
    *,
    repo_root: pathlib.Path,
    platform_id: str,
    output_dir: pathlib.Path,
    wheel_path: pathlib.Path | None = None,
    uv_binary: pathlib.Path | None = None,
    download_uv: bool = False,
    embed_uv: bool = True,
    uv_version: str = DEFAULT_UV_VERSION,
    uv_archive_sha256: str = "",
    python_version: str = DEFAULT_PYTHON_VERSION,
    default_preset: str = DEFAULT_PRESET_NAME,
    weights_base_url: str = "",
    release_channel: str = "stable",
    keep_staging: bool = False,
) -> PortableBundleResult:
    """Assemble and zip a portable ``uv`` desktop bundle for ``platform_id``.

    Args:
        repo_root: StepCOVNet repository root directory.
        platform_id: Target platform (``"windows-x64"``, ``"macos-arm64"``, or
            ``"linux-x64"``).
        output_dir: Destination directory for the ``.zip`` and ``.sha256`` files.
        wheel_path: Pre-built ``stepcovnet-*.whl`` path (builds one if omitted).
        uv_binary: Local ``uv`` / ``uv.exe`` binary to embed in ``bin/``.
        download_uv: Download official ``uv`` binary when ``uv_binary`` is omitted.
        embed_uv: Embed ``bin/uv[.exe]`` in the archive (False creates a <2 MB
            script-only bundle whose launcher fetches ``uv`` on first run).
        uv_version: Pinned ``astral-sh/uv`` version recorded in launchers/downloads.
        uv_archive_sha256: Optional SHA-256 digest verified during download/fallback.
        python_version: Target Python minor version installed on first run.
        default_preset: Default generation preset recorded in ``bundle_manifest.json``.
        weights_base_url: Optional HTTPS mirror URL recorded in ``bundle_manifest.json``.
        keep_staging: Preserve the unpacked staging directory inside ``output_dir``.

    Returns:
        :class:`PortableBundleResult` with archive path, SHA-256, and size.

    Raises:
        FileNotFoundError: If an explicit ``wheel_path`` or ``uv_binary`` is missing.
        ValueError: If ``platform_id``, tokens, or ``weights_base_url`` are invalid,
            or ``embed_uv=True`` has no ``uv`` source configured.
    """
    if platform_id not in portable_templates.SUPPORTED_PLATFORMS:
        raise ValueError(
            f"Unsupported platform {platform_id!r}; expected one of "
            f"{portable_templates.SUPPORTED_PLATFORMS}."
        )
    safe_uv_ver = portable_templates.validate_template_token(
        uv_version, field_name="uv_version"
    )
    safe_py_ver = portable_templates.validate_template_token(
        python_version, field_name="python_version"
    )
    safe_preset = portable_templates.validate_template_token(
        default_preset, field_name="default_preset"
    )
    safe_weights_url = _validate_manifest_weights_url(weights_base_url)
    safe_channel = portable_templates.normalize_release_channel(release_channel)

    pyproject_path = repo_root / "pyproject.toml"
    license_compliance.validate_pyproject_bundled_dependencies(pyproject_path)
    version, desktop_deps = read_pyproject_desktop_metadata(pyproject_path)
    desktop_online_deps = read_pyproject_desktop_online_requirements(pyproject_path)
    safe_version = portable_templates.validate_template_token(
        version, field_name="version"
    )
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    bundle_name = f"StepCOVNet-Portable-{safe_version}-{platform_id}"

    with contextlib.ExitStack() as stack:
        if keep_staging:
            stage_root = output_dir / bundle_name
            if stage_root.exists():
                shutil.rmtree(stage_root)
        else:
            tmp_dir = stack.enter_context(
                tempfile.TemporaryDirectory(prefix="stepcovnet_portable_stage_")
            )
            stage_root = pathlib.Path(tmp_dir) / bundle_name
        stage_root.mkdir(parents=True, exist_ok=True)

        app_dir = stage_root / "app"
        app_dir.mkdir(parents=True, exist_ok=True)

        if wheel_path is not None:
            resolved_wheel = wheel_path.resolve()
            if not resolved_wheel.is_file():
                raise FileNotFoundError(f"Wheel file not found: {resolved_wheel}")
            bundled_wheel = app_dir / resolved_wheel.name
            shutil.copy2(resolved_wheel, bundled_wheel)
        else:
            bundled_wheel = build_wheel(repo_root, app_dir)
        license_compliance.validate_wheel_metadata(bundled_wheel)

        req_path = app_dir / "requirements-desktop.txt"
        req_path.write_text("\n".join(desktop_deps) + "\n", encoding="utf-8")
        online_req_path = app_dir / "requirements-desktop-online.txt"
        online_req_path.write_text(
            "\n".join(desktop_online_deps) + "\n", encoding="utf-8"
        )

        _copy_tree_files(
            repo_root / "configs" / "generation",
            app_dir / "configs" / "generation",
        )
        for subdir, cfg_file in collect_referenced_stage1_configs(repo_root):
            dst_cfg_dir = app_dir / "configs" / subdir
            dst_cfg_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cfg_file, dst_cfg_dir / cfg_file.name)

        res_src_dir = repo_root / "resources"
        for icon_name in ("icon.ico", "icon.png"):
            icon_file = res_src_dir / icon_name
            if icon_file.is_file():
                dst_res_dir = stage_root / "resources"
                dst_res_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(icon_file, dst_res_dir / icon_name)

        license_compliance.copy_license_files(repo_root, stage_root, strict=True)

        executable_rel_paths: list[str] = []
        uv_embedded = False
        if embed_uv:
            spec = UV_ASSET_SPECS[platform_id]
            uv_dest = stage_root / "bin" / spec.binary_name
            uv_dest.parent.mkdir(parents=True, exist_ok=True)
            if uv_binary is not None:
                src_uv = uv_binary.resolve()
                if not src_uv.is_file():
                    raise FileNotFoundError(f"uv binary not found: {src_uv}")
                shutil.copy2(src_uv, uv_dest)
                if not spec.binary_name.endswith(".exe"):
                    uv_dest.chmod(uv_dest.stat().st_mode | 0o755)
            elif download_uv:
                download_uv_binary(
                    platform_id,
                    uv_dest,
                    uv_version=safe_uv_ver,
                    expected_sha256=uv_archive_sha256,
                )
            else:
                raise ValueError(
                    "embed_uv=True requires either --uv-binary <path> or --download-uv "
                    "(or pass --no-embed-uv for a launcher-downloaded uv bundle)."
                )
            uv_embedded = True
            if not spec.binary_name.endswith(".exe"):
                executable_rel_paths.append(f"bin/{spec.binary_name}")

        wheel_sha256 = compute_sha256(bundled_wheel)
        req_sha256 = compute_sha256(req_path)
        online_req_sha256 = compute_sha256(online_req_path)
        combined_req_sha256 = hashlib.sha256(
            f"{req_sha256}:{online_req_sha256}".encode("ascii")
        ).hexdigest()
        stamp_id = (
            f"{safe_version}_py{safe_py_ver}_{wheel_sha256[:12]}_"
            f"{combined_req_sha256[:12]}"
        )

        manifest: dict[str, Any] = {
            "schema_version": 1,
            "version": safe_version,
            "release_channel": safe_channel,
            "platform": platform_id,
            "python_version": safe_py_ver,
            "default_preset": safe_preset,
            "weights_base_url": safe_weights_url,
            "wheel_filename": bundled_wheel.name,
            "wheel_sha256": wheel_sha256,
            "requirements_sha256": req_sha256,
            "online_requirements_sha256": online_req_sha256,
            "uv_version": safe_uv_ver,
            "uv_embedded": uv_embedded,
            "stamp_id": stamp_id,
        }
        (app_dir / "bundle_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n",
            encoding="utf-8",
        )

        launchers = portable_templates.build_platform_launchers(
            platform_id=platform_id,
            version=safe_version,
            wheel_filename=bundled_wheel.name,
            python_version=safe_py_ver,
            stamp_id=stamp_id,
            uv_version=safe_uv_ver,
            default_preset=safe_preset,
            uv_archive_sha256=uv_archive_sha256,
            release_channel=safe_channel,
        )
        for item in launchers:
            dest = stage_root / item.rel_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            content = (
                item.content.replace("\r\n", "\n").replace("\n", "\r\n")
                if item.crlf
                else item.content.replace("\r\n", "\n")
            )
            dest.write_bytes(content.encode("utf-8"))
            if item.executable:
                dest.chmod(dest.stat().st_mode | 0o755)
                executable_rel_paths.append(item.rel_path)

        archive_path = write_zip_preserving_permissions(
            stage_root,
            output_dir / f"{bundle_name}.zip",
            root_folder_name=bundle_name,
            executable_rel_paths=executable_rel_paths,
        )
        archive_sha256 = compute_sha256(archive_path)
        sha256_path = archive_path.with_suffix(".zip.sha256")
        sha256_path.write_text(
            f"{archive_sha256}  {archive_path.name}\n",
            encoding="utf-8",
        )
        return PortableBundleResult(
            platform_id=platform_id,
            version=safe_version,
            archive_path=archive_path,
            sha256_path=sha256_path,
            archive_sha256=archive_sha256,
            archive_size_bytes=archive_path.stat().st_size,
            staging_dir=stage_root if keep_staging else None,
        )


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for ``build_portable_bundle``.

    Returns:
        Configured :class:`argparse.ArgumentParser`.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Build a tiny portable uv desktop release bundle (~15-25 MB) for "
            "StepCOVNet (Windows, macOS Apple Silicon, or Linux)."
        )
    )
    parser.add_argument(
        "--platform",
        default="current",
        choices=("current", *portable_templates.SUPPORTED_PLATFORMS),
        help="Target platform ID or 'current' to auto-detect host (default: current).",
    )
    parser.add_argument(
        "--output-dir",
        default="dist",
        help="Output directory for the portable ZIP archive (default: dist).",
    )
    parser.add_argument(
        "--wheel",
        default=None,
        help="Optional pre-built stepcovnet-*.whl path (skips wheel build).",
    )
    parser.add_argument(
        "--uv-binary",
        default=None,
        help="Path to a local uv / uv.exe executable to embed under bin/.",
    )
    parser.add_argument(
        "--download-uv",
        action="store_true",
        help="Download the official Astral uv binary for --platform from GitHub Releases.",
    )
    parser.add_argument(
        "--no-embed-uv",
        action="store_true",
        help="Omit bin/uv[.exe] (launcher downloads uv automatically on first run).",
    )
    parser.add_argument(
        "--uv-version",
        default=DEFAULT_UV_VERSION,
        help=f"Pinned Astral uv release version (default: {DEFAULT_UV_VERSION}).",
    )
    parser.add_argument(
        "--uv-archive-sha256",
        default="",
        help="Optional 64-char hex SHA-256 checksum for downloaded/fallback uv archive.",
    )
    parser.add_argument(
        "--python-version",
        default=DEFAULT_PYTHON_VERSION,
        help=(
            "Python minor version bootstrapped on first run "
            f"(default: {DEFAULT_PYTHON_VERSION})."
        ),
    )
    parser.add_argument(
        "--default-preset",
        default=DEFAULT_PRESET_NAME,
        help=(
            "Default desktop preset recorded in bundle_manifest.json "
            f"(default: {DEFAULT_PRESET_NAME})."
        ),
    )
    parser.add_argument(
        "--weights-base-url",
        default=os.environ.get("STEPCOVNET_WEIGHTS_BASE_URL", "").strip()
        or DEFAULT_WEIGHTS_BASE_URL,
        help=(
            "Optional HTTPS base URL hosting preset checkpoints "
            f"(default: $STEPCOVNET_WEIGHTS_BASE_URL or {DEFAULT_WEIGHTS_BASE_URL})."
        ),
    )
    parser.add_argument(
        "--release-channel",
        default="stable",
        choices=("stable", "nightly", "none"),
        help="Release channel recorded in bundle_manifest.json ('nightly' or 'stable').",
    )
    parser.add_argument(
        "--keep-staging",
        action="store_true",
        help="Keep the unpacked portable folder next to the ZIP archive.",
    )
    parser.add_argument(
        "--repo-root",
        default=None,
        help="Optional override for the StepCOVNet repository root.",
    )
    return parser


def main(argv: collections.abc.Sequence[str] | None = None) -> int:
    """CLI entrypoint for building portable ``uv`` desktop bundles."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    repo_root = (
        pathlib.Path(args.repo_root).resolve() if args.repo_root else _repo_root()
    )
    platform_id = (
        detect_host_platform() if args.platform == "current" else str(args.platform)
    )
    embed_uv = not bool(args.no_embed_uv)
    uv_bin = pathlib.Path(args.uv_binary) if args.uv_binary else None
    download_uv = bool(args.download_uv)
    if embed_uv and uv_bin is None and not download_uv:
        host_platform: str | None = None
        with contextlib.suppress(RuntimeError):
            host_platform = detect_host_platform()
        if host_platform is not None and platform_id == host_platform:
            local_uv = shutil.which("uv")
            if local_uv:
                uv_bin = pathlib.Path(local_uv)
        if uv_bin is None:
            download_uv = True

    result = build_portable_bundle(
        repo_root=repo_root,
        platform_id=platform_id,
        output_dir=pathlib.Path(args.output_dir),
        wheel_path=pathlib.Path(args.wheel) if args.wheel else None,
        uv_binary=uv_bin,
        download_uv=download_uv,
        embed_uv=embed_uv,
        uv_version=str(args.uv_version),
        uv_archive_sha256=str(args.uv_archive_sha256),
        python_version=str(args.python_version),
        default_preset=str(args.default_preset),
        weights_base_url=str(args.weights_base_url),
        release_channel=str(args.release_channel),
        keep_staging=bool(args.keep_staging),
    )
    size_mb = result.archive_size_bytes / (1024 * 1024)
    print(
        f"[build_portable_bundle] Built {result.archive_path.name} "
        f"({size_mb:.2f} MiB, sha256={result.archive_sha256[:16]}...)"
    )
    return 0


__all__ = [
    "DEFAULT_PRESET_NAME",
    "DEFAULT_PYTHON_VERSION",
    "DEFAULT_UV_VERSION",
    "MAX_UV_BINARY_BYTES",
    "PortableBundleResult",
    "UV_ASSET_SPECS",
    "UvAssetSpec",
    "build_parser",
    "build_portable_bundle",
    "build_wheel",
    "collect_referenced_stage1_configs",
    "compute_sha256",
    "detect_host_platform",
    "download_uv_binary",
    "extract_uv_binary_from_archive",
    "main",
    "read_pyproject_desktop_metadata",
    "write_zip_preserving_permissions",
]


if __name__ == "__main__":
    raise SystemExit(main())
