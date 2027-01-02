"""Build native macOS (.dmg with .app bundle) and Linux (.AppImage) installers."""

from __future__ import annotations

import argparse
import collections.abc
import dataclasses
import hashlib
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

from tools.release import (
    appimage_zsync,
    license_compliance,
    linux_appimage_runtime,
    portable_templates,
    unix_installers_linux,
    unix_installers_macos,
)

_HASH_CHUNK_BYTES: int = 1024 * 1024
_BUILD_TIMEOUT_SEC: float = 600.0
_ELF_MAGIC: bytes = b"\x7fELF"

build_icns_from_png = unix_installers_macos.build_icns_from_png
render_macos_info_plist = unix_installers_macos.render_macos_info_plist
render_macos_app_launcher = unix_installers_macos.render_macos_app_launcher
render_linux_desktop_entry = unix_installers_linux.render_linux_desktop_entry
render_linux_apprun = unix_installers_linux.render_linux_apprun


@dataclasses.dataclass(frozen=True)
class UnixInstallerResult:
    """Output artifacts produced by macOS ``.dmg`` or Linux ``.AppImage`` builders.

    Attributes:
        platform_id: Target platform (``"macos-arm64"`` or ``"linux-x64"``).
        artifact_path: Path to the compiled ``.dmg`` or ``.AppImage`` file.
        sha256_path: Path to the companion ``.sha256`` checksum file.
        artifact_sha256: Lowercase 64-character hex SHA-256 digest.
        artifact_size_bytes: Artifact file size in bytes.
        zsync_path: Optional companion ``.zsync`` delta-update file for Linux AppImages.
    """

    platform_id: str
    artifact_path: pathlib.Path
    sha256_path: pathlib.Path
    artifact_sha256: str
    artifact_size_bytes: int
    zsync_path: pathlib.Path | None = None


def _compute_sha256(path: pathlib.Path) -> str:
    """Return the lowercase hex SHA-256 digest of ``path``.

    Args:
        path: File path to hash in streaming chunks.

    Returns:
        64-character lowercase hexadecimal SHA-256 digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_dmg_builder_cmd(
    tool_bin: str | None,
    *,
    dmg_root: pathlib.Path,
    dmg_path: pathlib.Path,
    volume_name: str = "StepCOVNet",
) -> list[str]:
    """Resolve the ``hdiutil`` or ``xorriso`` command using module platform/PATH.

    Args:
        tool_bin: Optional explicit path to ``hdiutil`` or ``xorriso``.
        dmg_root: Staged macOS DMG root directory.
        dmg_path: Output ``.dmg`` path.
        volume_name: Finder volume name for the disk image.

    Returns:
        Command argument vector for :func:`subprocess.run`.
    """
    return unix_installers_macos.resolve_dmg_builder_cmd(
        tool_bin,
        dmg_root=dmg_root,
        dmg_path=dmg_path,
        volume_name=volume_name,
        platform=sys.platform,
        which_fn=shutil.which,
    )


def build_macos_dmg(
    *,
    staging_dir: pathlib.Path,
    output_dir: pathlib.Path,
    version: str,
    wheel_filename: str,
    python_version: str,
    stamp_id: str,
    icon_png: pathlib.Path | None = None,
    dmg_tool_bin: str | None = None,
    channel: str = "stable",
) -> UnixInstallerResult:
    """Assemble ``StepCOVNet.app`` and package it into a macOS ``.dmg`` disk image.

    Uses native Apple ``hdiutil create -format UDZO`` on macOS (producing a
    zlib-compressed UDIF ``koly`` image) or ``xorriso -as mkisofs -hfsplus`` on
    Linux when ``hdiutil`` is unavailable.

    Args:
        staging_dir: Unpacked ``macos-arm64`` portable bundle directory.
        output_dir: Destination directory for the ``.dmg`` and ``.dmg.sha256``.
        version: Package version string.
        wheel_filename: Bundled ``stepcovnet-*.whl`` filename.
        python_version: Python minor version installed on first run.
        stamp_id: Deterministic bundle stamp string.
        icon_png: Optional 512x512 PNG icon converted into ``AppIcon.icns``.
        dmg_tool_bin: Optional explicit path to ``hdiutil`` or ``xorriso``.
        channel: Release channel (``"stable"`` or ``"nightly"``).

    Returns:
        :class:`UnixInstallerResult` with ``.dmg`` path, SHA-256, and byte size.

    Raises:
        FileNotFoundError: If ``staging_dir``, ``icon_png``, or the DMG builder is missing.
        RuntimeError: If the DMG builder fails or writes an empty image.
    """
    src_dir = staging_dir.resolve()
    if not src_dir.is_dir():
        raise FileNotFoundError(f"macOS staging directory not found: {src_dir}")

    safe_ver = portable_templates.validate_template_token(version, field_name="version")
    app_name = portable_templates.resolve_app_display_name(channel)
    out_dir = output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    dmg_path = out_dir / f"StepCOVNet-{safe_ver}-macos-arm64.dmg"

    with tempfile.TemporaryDirectory(prefix="stepcovnet_dmg_") as tmp:
        dmg_root = pathlib.Path(tmp) / "dmg_root"
        app_bundle = dmg_root / f"{app_name}.app"
        contents = app_bundle / "Contents"
        macos_dir = contents / "MacOS"
        res_dir = contents / "Resources"
        bundle_dst = res_dir / "bundle"
        macos_dir.mkdir(parents=True)
        res_dir.mkdir(parents=True)

        shutil.copytree(src_dir, bundle_dst)
        license_compliance.copy_license_files(src_dir, res_dir)
        has_icon = False
        if icon_png is not None:
            build_icns_from_png(icon_png, res_dir / "AppIcon.icns")
            has_icon = True

        (contents / "PkgInfo").write_text("APPL????", encoding="utf-8")
        (contents / "Info.plist").write_text(
            render_macos_info_plist(
                version=safe_ver, has_icon=has_icon, channel=channel
            ),
            encoding="utf-8",
        )
        launcher_path = macos_dir / "StepCOVNet"
        launcher_path.write_text(
            render_macos_app_launcher(
                wheel_filename=wheel_filename,
                python_version=python_version,
                stamp_id=stamp_id,
                channel=channel,
            ),
            encoding="utf-8",
        )
        launcher_path.chmod(0o755)
        uv_bin = bundle_dst / "bin" / "uv"
        if uv_bin.is_file():
            uv_bin.chmod(0o755)

        (dmg_root / "Applications").symlink_to("/Applications")

        if dmg_path.exists():
            dmg_path.unlink()
        cmd = _resolve_dmg_builder_cmd(
            dmg_tool_bin,
            dmg_root=dmg_root,
            dmg_path=dmg_path,
            volume_name=app_name,
        )
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_BUILD_TIMEOUT_SEC,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"DMG build failed (exit {res.returncode}):\n"
                f"stdout: {res.stdout}\nstderr: {res.stderr}"
            )

    if not dmg_path.is_file() or dmg_path.stat().st_size == 0:
        raise RuntimeError(f"Expected non-empty macOS .dmg image at {dmg_path}")

    digest = _compute_sha256(dmg_path)
    sha256_path = dmg_path.with_suffix(".dmg.sha256")
    sha256_path.write_text(f"{digest}  {dmg_path.name}\n", encoding="utf-8")
    return UnixInstallerResult(
        platform_id="macos-arm64",
        artifact_path=dmg_path,
        sha256_path=sha256_path,
        artifact_sha256=digest,
        artifact_size_bytes=dmg_path.stat().st_size,
    )


def build_linux_appimage(
    *,
    staging_dir: pathlib.Path,
    output_dir: pathlib.Path,
    version: str,
    wheel_filename: str,
    python_version: str,
    stamp_id: str,
    icon_png: pathlib.Path | None = None,
    appimagetool_bin: str | None = None,
    bundle_runtime: bool = False,
    prune_runtime: bool = True,
    update_info: str | None = None,
    zsync_file_url: str | None = None,
    channel: str = "stable",
) -> UnixInstallerResult:
    """Assemble ``StepCOVNet.AppDir`` and compile ``StepCOVNet-<ver>-x86_64.AppImage``.

    Uses standard AppImage naming (omitting redundant ``linux``) and embeds
    Freedesktop ``stepcovnet.desktop`` plus AppStream
    ``net.stepcov.desktop.appdata.xml`` metadata. When ``bundle_runtime=True``,
    pre-installs a self-contained relocatable Python + CPU PyTorch + PySide6
    WebEngine runtime inside the AppDir so the AppImage launches offline
    without any first-run download.

    Runs with ``APPIMAGE_EXTRACT_AND_RUN=1`` and ``ARCH=x86_64`` so it works
    cleanly on headless GitHub Actions runners without FUSE.

    Args:
        staging_dir: Unpacked ``linux-x64`` portable bundle directory.
        output_dir: Destination directory for the ``.AppImage`` and ``.sha256``.
        version: Package version string.
        wheel_filename: Bundled ``stepcovnet-*.whl`` filename.
        python_version: Python minor version installed on first run.
        stamp_id: Deterministic bundle stamp string.
        icon_png: Optional PNG icon embedded as ``stepcovnet.png`` and ``.DirIcon``.
        appimagetool_bin: Optional explicit path to ``appimagetool``.
        bundle_runtime: Pre-install relocatable Python + CPU PyTorch + PySide6
            into ``AppDir/usr/python`` for instant offline startup.
        prune_runtime: Strip unused Qt libraries, translations, and test suites
            when ``bundle_runtime=True``.
        update_info: Optional AppImage update-information string passed via ``-u``.
        zsync_file_url: Optional ``--file-url`` / published asset filename written
            into the companion ``.zsync`` control file when ``update_info`` is set.
        channel: Release channel (``"stable"`` or ``"nightly"``).

    Returns:
        :class:`UnixInstallerResult` with ``.AppImage`` path, SHA-256, size,
        and optional ``.zsync`` path.

    Raises:
        FileNotFoundError: If ``staging_dir``, ``icon_png``, ``appimagetool``,
            or required ``bundle_runtime`` inputs are missing.
        ValueError: If ``update_info`` is invalid or ``zsync_file_url`` is given
            without ``update_info``.
        RuntimeError: If ``appimagetool`` fails or writes an invalid ELF image.
    """
    src_dir = staging_dir.resolve()
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Linux staging directory not found: {src_dir}")

    clean_update_info = (
        appimage_zsync.validate_update_info(update_info)
        if update_info and update_info.strip()
        else None
    )
    clean_zsync_url: str | None = None
    zsync_url_is_http = False
    if zsync_file_url and zsync_file_url.strip():
        if clean_update_info is None:
            raise ValueError("zsync_file_url requires update_info to be set.")
        clean_zsync_url, zsync_url_is_http = appimage_zsync.validate_zsync_file_url(
            zsync_file_url
        )

    raw_tool_exe = appimagetool_bin or shutil.which("appimagetool")
    if not raw_tool_exe:
        raise FileNotFoundError(
            "appimagetool not found on PATH. Download appimagetool-x86_64.AppImage "
            "or pass --tool-bin to build the Linux .AppImage."
        )
    if (
        "/" in raw_tool_exe
        or "\\" in raw_tool_exe
        or pathlib.Path(raw_tool_exe).exists()
    ):
        tool_exe = str(pathlib.Path(raw_tool_exe).resolve())
    else:
        tool_exe = raw_tool_exe

    safe_ver = portable_templates.validate_template_token(version, field_name="version")
    out_dir = output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    appimage_path = out_dir / f"StepCOVNet-{safe_ver}-x86_64.AppImage"
    zsync_candidate = pathlib.Path(f"{appimage_path}.zsync")
    zsync_candidate.unlink(missing_ok=True)

    with tempfile.TemporaryDirectory(prefix="stepcovnet_appimage_") as tmp:
        appdir = pathlib.Path(tmp) / "StepCOVNet.AppDir"
        shutil.copytree(src_dir, appdir)
        license_compliance.copy_license_files(
            src_dir, appdir / "usr" / "share" / "licenses" / "stepcovnet"
        )

        desktop_text = render_linux_desktop_entry(version=safe_ver, channel=channel)
        (appdir / "stepcovnet.desktop").write_text(desktop_text, encoding="utf-8")
        apps_dir = appdir / "usr" / "share" / "applications"
        apps_dir.mkdir(parents=True, exist_ok=True)
        (apps_dir / "stepcovnet.desktop").write_text(desktop_text, encoding="utf-8")

        metainfo_dir = appdir / "usr" / "share" / "metainfo"
        metainfo_dir.mkdir(parents=True, exist_ok=True)
        is_nightly = portable_templates.normalize_release_channel(channel) == "nightly"
        appdata_filename = (
            "net.stepcov.desktop.nightly.appdata.xml"
            if is_nightly
            else "net.stepcov.desktop.appdata.xml"
        )
        (metainfo_dir / appdata_filename).write_text(
            linux_appimage_runtime.render_linux_appdata_xml(
                version=safe_ver, channel=channel
            ),
            encoding="utf-8",
        )

        apprun_path = appdir / "AppRun"
        apprun_path.write_text(
            render_linux_apprun(
                wheel_filename=wheel_filename,
                python_version=python_version,
                stamp_id=stamp_id,
                channel=channel,
            ),
            encoding="utf-8",
        )
        apprun_path.chmod(0o755)
        uv_bin = appdir / "bin" / "uv"
        if uv_bin.is_file():
            uv_bin.chmod(0o755)

        if bundle_runtime:
            resolved_uv: pathlib.Path | None = uv_bin if uv_bin.is_file() else None
            if resolved_uv is None:
                found_uv = shutil.which("uv")
                resolved_uv = pathlib.Path(found_uv) if found_uv else None
            if resolved_uv is None:
                raise FileNotFoundError(
                    "uv binary not found in staging bin/uv or PATH for --bundle-runtime."
                )
            linux_appimage_runtime.stage_bundled_python_runtime(
                appdir=appdir,
                uv_bin=resolved_uv,
                python_version=python_version,
                wheel_path=appdir / "app" / wheel_filename,
                requirements_path=appdir / "app" / "requirements-desktop.txt",
                prune=prune_runtime,
            )

        if icon_png is not None:
            resolved_png = icon_png.resolve()
            if not resolved_png.is_file():
                raise FileNotFoundError(f"PNG icon not found: {resolved_png}")
            shutil.copy2(resolved_png, appdir / "stepcovnet.png")
            icon_dir = (
                appdir / "usr" / "share" / "icons" / "hicolor" / "512x512" / "apps"
            )
            icon_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(resolved_png, icon_dir / "stepcovnet.png")
            (appdir / ".DirIcon").symlink_to("stepcovnet.png")

        env = dict(os.environ)
        env["APPIMAGE_EXTRACT_AND_RUN"] = "1"
        env["ARCH"] = "x86_64"
        tool_cmd = [tool_exe, "--no-appstream"]
        if clean_update_info is not None:
            tool_cmd.extend(["-u", clean_update_info])
            if clean_zsync_url is not None and zsync_url_is_http:
                tool_cmd.extend(["--file-url", clean_zsync_url])
        tool_cmd.extend([str(appdir), str(appimage_path)])
        res = subprocess.run(
            tool_cmd,
            cwd=out_dir,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=_BUILD_TIMEOUT_SEC,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"appimagetool failed (exit {res.returncode}):\n"
                f"stdout: {res.stdout}\nstderr: {res.stderr}"
            )

    if not appimage_path.is_file() or appimage_path.read_bytes()[:4] != _ELF_MAGIC:
        raise RuntimeError(f"Expected valid ELF AppImage at {appimage_path}")
    appimage_path.chmod(appimage_path.stat().st_mode | 0o755)

    zsync_out: pathlib.Path | None = None
    if clean_update_info is not None:
        if clean_zsync_url is not None and not zsync_url_is_http:
            zsync_out = appimage_zsync.generate_zsync_file(
                appimage_path=appimage_path,
                zsync_path=zsync_candidate,
                target_filename=clean_zsync_url,
            )
        elif zsync_candidate.is_file():
            zsync_out = zsync_candidate

    digest = _compute_sha256(appimage_path)
    sha256_path = appimage_path.with_suffix(".AppImage.sha256")
    sha256_path.write_text(f"{digest}  {appimage_path.name}\n", encoding="utf-8")
    return UnixInstallerResult(
        platform_id="linux-x64",
        artifact_path=appimage_path,
        sha256_path=sha256_path,
        artifact_sha256=digest,
        artifact_size_bytes=appimage_path.stat().st_size,
        zsync_path=zsync_out,
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for ``tools.release.unix_installers``.

    Returns:
        Configured :class:`argparse.ArgumentParser`.
    """
    parser = argparse.ArgumentParser(
        description="Build native macOS (.dmg) or Linux (.AppImage) single-file desktop packages."
    )
    parser.add_argument(
        "--platform",
        required=True,
        choices=("macos-arm64", "linux-x64"),
        help="Target Unix desktop platform ('macos-arm64' or 'linux-x64').",
    )
    parser.add_argument(
        "--staging-dir",
        required=True,
        help="Unpacked portable bundle directory for the target platform.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Output directory for the .dmg or .AppImage and companion .sha256.",
    )
    parser.add_argument(
        "--version",
        required=True,
        help="StepCOVNet package version (e.g. 2.1.0).",
    )
    parser.add_argument(
        "--wheel-filename",
        required=True,
        help="Bundled wheel filename under app/ (from bundle_manifest.json).",
    )
    parser.add_argument(
        "--python-version",
        default="3.13",
        help="Python minor version installed on first launch (default: 3.13).",
    )
    parser.add_argument(
        "--stamp-id",
        required=True,
        help="Deterministic bundle stamp_id from bundle_manifest.json.",
    )
    parser.add_argument(
        "--icon-png",
        default=None,
        help="Optional 512x512 PNG icon path.",
    )
    parser.add_argument(
        "--tool-bin",
        default=None,
        help="Optional explicit path to hdiutil/xorriso (macOS) or appimagetool (Linux).",
    )
    parser.add_argument(
        "--bundle-runtime",
        action="store_true",
        help="Pre-install relocatable Python + CPU PyTorch + PySide6 inside Linux AppDir.",
    )
    parser.add_argument(
        "--no-prune-runtime",
        action="store_true",
        help="Keep full unpruned Qt/test files when --bundle-runtime is enabled.",
    )
    parser.add_argument(
        "--update-info",
        default=None,
        help="Optional AppImage update-information string passed to appimagetool -u.",
    )
    parser.add_argument(
        "--zsync-file-url",
        default=None,
        help=(
            "Optional --file-url / published AppImage filename embedded in the "
            "companion .zsync file (requires --update-info)."
        ),
    )
    parser.add_argument(
        "--channel",
        default="stable",
        choices=("stable", "nightly"),
        help="Release channel ('nightly' brands desktop entry / Info.plist as StepCOVNet Nightly).",
    )
    return parser


def main(argv: collections.abc.Sequence[str] | None = None) -> int:
    """CLI entrypoint for building macOS ``.dmg`` or Linux ``.AppImage`` packages."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    icon_png = pathlib.Path(args.icon_png) if args.icon_png else None
    tool_bin = str(args.tool_bin) if args.tool_bin else None
    if args.platform == "macos-arm64":
        result = build_macos_dmg(
            staging_dir=pathlib.Path(args.staging_dir),
            output_dir=pathlib.Path(args.output_dir),
            version=str(args.version),
            wheel_filename=str(args.wheel_filename),
            python_version=str(args.python_version),
            stamp_id=str(args.stamp_id),
            icon_png=icon_png,
            dmg_tool_bin=tool_bin,
            channel=str(args.channel),
        )
    else:
        result = build_linux_appimage(
            staging_dir=pathlib.Path(args.staging_dir),
            output_dir=pathlib.Path(args.output_dir),
            version=str(args.version),
            wheel_filename=str(args.wheel_filename),
            python_version=str(args.python_version),
            stamp_id=str(args.stamp_id),
            icon_png=icon_png,
            appimagetool_bin=tool_bin,
            bundle_runtime=bool(args.bundle_runtime),
            prune_runtime=not bool(args.no_prune_runtime),
            update_info=str(args.update_info) if args.update_info else None,
            zsync_file_url=str(args.zsync_file_url) if args.zsync_file_url else None,
            channel=str(args.channel),
        )
    size_mb = result.artifact_size_bytes / (1024 * 1024)
    print(
        f"[unix_installers] Built {result.artifact_path.name} "
        f"({size_mb:.2f} MiB, sha256={result.artifact_sha256[:16]}...)"
    )
    return 0


__all__ = [
    "UnixInstallerResult",
    "build_icns_from_png",
    "build_linux_appimage",
    "build_macos_dmg",
    "build_parser",
    "main",
    "render_linux_apprun",
    "render_linux_desktop_entry",
    "render_macos_app_launcher",
    "render_macos_info_plist",
]


if __name__ == "__main__":
    raise SystemExit(main())
