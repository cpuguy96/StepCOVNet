"""Build Microsoft Store-ready Windows MSIX desktop packages for StepCOVNet."""

from __future__ import annotations

import argparse
import collections.abc
import dataclasses
import pathlib
import re
import shutil
import subprocess
import tempfile
import zipfile

from tools.release import (
    license_compliance,
    portable_templates,
    windows_msix_manifest,
    windows_signing,
)

DEFAULT_DESCRIPTION = windows_msix_manifest.DEFAULT_DESCRIPTION
DEFAULT_DISPLAY_NAME = windows_msix_manifest.DEFAULT_DISPLAY_NAME
DEFAULT_MAX_WIN_VERSION = windows_msix_manifest.DEFAULT_MAX_WIN_VERSION
DEFAULT_MIN_WIN_VERSION = windows_msix_manifest.DEFAULT_MIN_WIN_VERSION
DEFAULT_PACKAGE_NAME = windows_msix_manifest.DEFAULT_PACKAGE_NAME
DEFAULT_PUBLISHER = windows_msix_manifest.DEFAULT_PUBLISHER
DEFAULT_PUBLISHER_DISPLAY_NAME = windows_msix_manifest.DEFAULT_PUBLISHER_DISPLAY_NAME

generate_msix_visual_assets = windows_msix_manifest.generate_msix_visual_assets
normalize_msix_version = windows_msix_manifest.normalize_msix_version
render_appx_manifest = windows_msix_manifest.render_appx_manifest
render_pri_config = windows_msix_manifest.render_pri_config
validate_msix_identity = windows_msix_manifest.validate_msix_identity

_MSIX_TOOL_TIMEOUT_SEC: float = 300.0
_SDK_VER_DIR_RE = re.compile(r"^10\.\d+\.\d+\.\d+$")
_REQUIRED_MSIX_ENTRIES: tuple[str, ...] = (
    "AppxManifest.xml",
    "AppxBlockMap.xml",
    "StepCOVNet.exe",
    "Assets/StoreLogo.scale-100.png",
    "Assets/Square44x44Logo.scale-100.png",
    "Assets/Square150x150Logo.scale-100.png",
    "app/bundle_manifest.json",
    *license_compliance.BUNDLED_LICENSE_FILES,
)


@dataclasses.dataclass(frozen=True)
class WindowsMsixResult:
    """Output artifacts produced by :func:`build_windows_msix`.

    Attributes:
        msix_path: Path to the compiled ``StepCOVNet-<version>-windows-x64.msix``.
        sha256_path: Path to the companion ``.msix.sha256`` checksum file.
        msix_sha256: Lowercase 64-character hex SHA-256 digest of the MSIX.
        msix_size_bytes: MSIX package file size in bytes.
    """

    msix_path: pathlib.Path
    sha256_path: pathlib.Path
    msix_sha256: str
    msix_size_bytes: int


def stage_msix_layout(
    *,
    staging_dir: pathlib.Path,
    launcher_exe: pathlib.Path,
    icon_png: pathlib.Path,
    layout_dir: pathlib.Path,
    version: str,
    package_name: str = DEFAULT_PACKAGE_NAME,
    publisher: str = DEFAULT_PUBLISHER,
    publisher_display_name: str = DEFAULT_PUBLISHER_DISPLAY_NAME,
    display_name: str = DEFAULT_DISPLAY_NAME,
) -> pathlib.Path:
    """Populate an MSIX package layout directory ready for ``makepri``/``makeappx``.

    Args:
        staging_dir: Unpacked Windows portable bundle directory.
        launcher_exe: Prebuilt MSIX-mode ``StepCOVNet.exe`` PE launcher binary.
        icon_png: Source square PNG icon for Store/Taskbar visual assets.
        layout_dir: Destination layout root (created cleanly).
        version: Package version string.
        package_name: Partner Center ``Identity/@Name``.
        publisher: Partner Center ``Identity/@Publisher``.
        publisher_display_name: Partner Center ``PublisherDisplayName``.
        display_name: Reserved Microsoft Store ``DisplayName``.

    Returns:
        Resolved path to ``layout_dir``.

    Raises:
        FileNotFoundError: If ``staging_dir``, ``launcher_exe``, ``icon_png``, or
            required license files are missing.
        ValueError: If staged requirements reference a disallowed copyleft package.
        RuntimeError: If ``launcher_exe`` is not a valid Win32 PE binary.
    """
    src_dir = staging_dir.resolve()
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Staging directory not found: {src_dir}")
    launcher = launcher_exe.resolve()
    if not launcher.is_file():
        raise FileNotFoundError(f"MSIX launcher executable not found: {launcher}")
    if launcher.read_bytes()[:2] != windows_signing.PE_MAGIC:
        raise RuntimeError(f"Expected valid Win32 PE launcher at {launcher}")

    for req_name in ("requirements-desktop.txt", "requirements-desktop-online.txt"):
        req_file = src_dir / "app" / req_name
        if req_file.is_file():
            license_compliance.validate_requirements_file(req_file)
    missing_lic = [
        name
        for name in license_compliance.BUNDLED_LICENSE_FILES
        if not (src_dir / name).is_file()
    ]
    if missing_lic:
        raise FileNotFoundError(
            f"MSIX staging directory {src_dir} missing required license file(s): "
            f"{', '.join(missing_lic)}"
        )

    dest = layout_dir.resolve()
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src_dir, dest)
    shutil.copy2(launcher, dest / "StepCOVNet.exe")
    generate_msix_visual_assets(icon_png, dest / "Assets")
    manifest_xml = render_appx_manifest(
        version=version,
        package_name=package_name,
        publisher=publisher,
        publisher_display_name=publisher_display_name,
        display_name=display_name,
    )
    (dest / "AppxManifest.xml").write_text(manifest_xml, encoding="utf-8")
    return dest


def _parse_sdk_version_key(name: str) -> tuple[int, ...]:
    return tuple(int(part) for part in name.split("."))


def find_windows_sdk_tool(
    tool_name: str,
    *,
    explicit_path: str | None = None,
    kits_bin_root: pathlib.Path | None = None,
) -> str:
    """Locate a Windows 10/11 SDK packaging tool (``makeappx.exe`` or ``makepri.exe``).

    Checks ``explicit_path``, ``PATH``, and the highest installed build under
    ``C:\\Program Files (x86)\\Windows Kits\\10\\bin\\10.*\\x64\\``.

    Args:
        tool_name: Executable basename (e.g. ``"makeappx.exe"``).
        explicit_path: Optional explicit filesystem path to the executable.
        kits_bin_root: Optional override for Windows Kits ``bin`` directory.

    Returns:
        Resolved executable path string.

    Raises:
        FileNotFoundError: If the requested SDK tool cannot be located.
    """
    if explicit_path:
        cand = pathlib.Path(explicit_path)
        if cand.is_file():
            return str(cand.resolve())
        raise FileNotFoundError(f"Windows SDK tool not found: {explicit_path}")

    on_path = shutil.which(tool_name)
    if on_path:
        return on_path

    kits_root = kits_bin_root or pathlib.Path(
        r"C:\Program Files (x86)\Windows Kits\10\bin"
    )
    if kits_root.is_dir():
        ver_dirs = sorted(
            (
                entry
                for entry in kits_root.iterdir()
                if entry.is_dir() and _SDK_VER_DIR_RE.fullmatch(entry.name)
            ),
            key=lambda p: _parse_sdk_version_key(p.name),
            reverse=True,
        )
        for ver_dir in ver_dirs:
            tool_path = ver_dir / "x64" / tool_name
            if tool_path.is_file():
                return str(tool_path)

    raise FileNotFoundError(
        f"{tool_name} not found on PATH or under {kits_root}. "
        "Install the Windows 10/11 SDK or run on a GitHub windows-latest runner."
    )


def _run_sdk_cmd(cmd: list[str], *, label: str) -> None:
    res = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=_MSIX_TOOL_TIMEOUT_SEC,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"{label} failed (exit {res.returncode}):\n"
            f"stdout: {res.stdout}\nstderr: {res.stderr}"
        )


def validate_msix_archive(msix_path: pathlib.Path) -> None:
    """Verify that ``msix_path`` is a valid MSIX ZIP containing required entries.

    Args:
        msix_path: Path to the compiled ``.msix`` file.

    Raises:
        RuntimeError: If ``msix_path`` is missing, corrupt, or missing required files.
    """
    if not msix_path.is_file() or not zipfile.is_zipfile(msix_path):
        raise RuntimeError(f"Expected valid MSIX archive at {msix_path}")
    with zipfile.ZipFile(msix_path) as zf:
        names = {name.replace("\\", "/") for name in zf.namelist()}
    missing = [req for req in _REQUIRED_MSIX_ENTRIES if req not in names]
    if missing:
        raise RuntimeError(
            f"Compiled MSIX {msix_path.name} is missing required entries: {missing}"
        )


def build_windows_msix(
    *,
    staging_dir: pathlib.Path,
    launcher_exe: pathlib.Path,
    icon_png: pathlib.Path,
    output_dir: pathlib.Path,
    version: str,
    package_name: str = DEFAULT_PACKAGE_NAME,
    publisher: str = DEFAULT_PUBLISHER,
    publisher_display_name: str = DEFAULT_PUBLISHER_DISPLAY_NAME,
    display_name: str = DEFAULT_DISPLAY_NAME,
    makeappx_bin: str | None = None,
    makepri_bin: str | None = None,
) -> WindowsMsixResult:
    """Build ``StepCOVNet-<version>-windows-x64.msix`` and companion ``.sha256``.

    Stages the Windows bundle, MSIX-mode ``StepCOVNet.exe`` launcher, visual
    assets, and ``AppxManifest.xml``, runs ``makepri.exe`` when available to
    index scale/unplated resources into ``resources.pri``, packs via
    ``makeappx.exe``, verifies archive structure, and writes ``.msix.sha256``.

    Args:
        staging_dir: Unpacked Windows portable bundle directory.
        launcher_exe: Prebuilt MSIX-mode ``StepCOVNet.exe`` launcher binary.
        icon_png: Source square PNG icon.
        output_dir: Destination directory for the ``.msix`` and ``.msix.sha256``.
        version: Package version string.
        package_name: Partner Center ``Identity/@Name``.
        publisher: Partner Center ``Identity/@Publisher``.
        publisher_display_name: Partner Center ``PublisherDisplayName``.
        makeappx_bin: Optional explicit path to ``makeappx.exe``.
        makepri_bin: Optional explicit path to ``makepri.exe``.

    Returns:
        :class:`WindowsMsixResult` describing the built MSIX and checksum.
    """
    safe_ver = portable_templates.validate_template_token(version, field_name="version")
    makeappx_exe = find_windows_sdk_tool("makeappx.exe", explicit_path=makeappx_bin)
    resolved_makepri: str | None = None
    if makepri_bin is not None:
        resolved_makepri = find_windows_sdk_tool(
            "makepri.exe", explicit_path=makepri_bin
        )
    else:
        try:
            resolved_makepri = find_windows_sdk_tool("makepri.exe")
        except FileNotFoundError:
            resolved_makepri = None

    out_dir = output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    msix_path = out_dir / f"StepCOVNet-{safe_ver}-windows-x64.msix"

    with tempfile.TemporaryDirectory(prefix="stepcovnet_msix_") as tmp:
        tmp_p = pathlib.Path(tmp)
        layout_dir = tmp_p / "layout"
        stage_msix_layout(
            staging_dir=staging_dir,
            launcher_exe=launcher_exe,
            icon_png=icon_png,
            layout_dir=layout_dir,
            version=safe_ver,
            package_name=package_name,
            publisher=publisher,
            publisher_display_name=publisher_display_name,
            display_name=display_name,
        )

        if resolved_makepri is not None:
            pri_root = tmp_p / "pri_root"
            shutil.copytree(layout_dir / "Assets", pri_root / "Assets")
            pri_cfg = tmp_p / "priconfig.xml"
            pri_cfg.write_text(render_pri_config(), encoding="utf-8")
            _run_sdk_cmd(
                [
                    resolved_makepri,
                    "new",
                    "/pr",
                    str(pri_root),
                    "/cf",
                    str(pri_cfg),
                    "/mn",
                    str(layout_dir / "AppxManifest.xml"),
                    "/of",
                    str(layout_dir / "resources.pri"),
                    "/o",
                ],
                label="makepri new",
            )

        _run_sdk_cmd(
            [
                makeappx_exe,
                "pack",
                "/d",
                str(layout_dir),
                "/p",
                str(msix_path),
                "/o",
            ],
            label="makeappx pack",
        )

    validate_msix_archive(msix_path)
    digest = windows_signing.compute_file_sha256(msix_path)
    sha256_path = msix_path.with_suffix(".msix.sha256")
    sha256_path.write_text(f"{digest}  {msix_path.name}\n", encoding="utf-8")
    return WindowsMsixResult(
        msix_path=msix_path,
        sha256_path=sha256_path,
        msix_sha256=digest,
        msix_size_bytes=msix_path.stat().st_size,
    )


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for ``tools.release.windows_msix``."""
    parser = argparse.ArgumentParser(
        description="Build a Microsoft Store-ready Windows MSIX package for StepCOVNet."
    )
    parser.add_argument(
        "--staging-dir",
        required=True,
        help="Path to the unpacked Windows portable bundle staging directory.",
    )
    parser.add_argument(
        "--launcher-exe",
        required=True,
        help="Path to the MSIX-mode StepCOVNet.exe launcher executable.",
    )
    parser.add_argument(
        "--icon-png",
        required=True,
        help="Path to the square PNG source icon (e.g. resources/icon.png).",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Output directory for the .msix package (or staged layout with --stage-only).",
    )
    parser.add_argument(
        "--version",
        required=True,
        help="StepCOVNet version string (e.g. 2.1.0).",
    )
    parser.add_argument(
        "--package-name",
        default=DEFAULT_PACKAGE_NAME,
        help=f"Partner Center Identity Name (default: {DEFAULT_PACKAGE_NAME}).",
    )
    parser.add_argument(
        "--publisher",
        default=DEFAULT_PUBLISHER,
        help=f"Partner Center Identity Publisher CN=... (default: {DEFAULT_PUBLISHER}).",
    )
    parser.add_argument(
        "--publisher-display-name",
        default=DEFAULT_PUBLISHER_DISPLAY_NAME,
        help=f"Partner Center PublisherDisplayName (default: {DEFAULT_PUBLISHER_DISPLAY_NAME}).",
    )
    parser.add_argument(
        "--display-name",
        default=DEFAULT_DISPLAY_NAME,
        help=f"Reserved Microsoft Store DisplayName (default: {DEFAULT_DISPLAY_NAME}).",
    )
    parser.add_argument(
        "--makeappx",
        default=None,
        help="Optional explicit path to makeappx.exe.",
    )
    parser.add_argument(
        "--makepri",
        default=None,
        help="Optional explicit path to makepri.exe.",
    )
    parser.add_argument(
        "--stage-only",
        action="store_true",
        help="Write the unpacked MSIX layout directory into --output-dir without calling makeappx.",
    )
    return parser


def main(argv: collections.abc.Sequence[str] | None = None) -> int:
    """CLI entrypoint for staging or packing the Windows MSIX package."""
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    if args.stage_only:
        staged = stage_msix_layout(
            staging_dir=pathlib.Path(args.staging_dir),
            launcher_exe=pathlib.Path(args.launcher_exe),
            icon_png=pathlib.Path(args.icon_png),
            layout_dir=pathlib.Path(args.output_dir),
            version=str(args.version),
            package_name=str(args.package_name),
            publisher=str(args.publisher),
            publisher_display_name=str(args.publisher_display_name),
            display_name=str(args.display_name),
        )
        print(f"[windows_msix] Staged MSIX layout at {staged}")
        return 0

    result = build_windows_msix(
        staging_dir=pathlib.Path(args.staging_dir),
        launcher_exe=pathlib.Path(args.launcher_exe),
        icon_png=pathlib.Path(args.icon_png),
        output_dir=pathlib.Path(args.output_dir),
        version=str(args.version),
        package_name=str(args.package_name),
        publisher=str(args.publisher),
        publisher_display_name=str(args.publisher_display_name),
        display_name=str(args.display_name),
        makeappx_bin=str(args.makeappx) if args.makeappx else None,
        makepri_bin=str(args.makepri) if args.makepri else None,
    )
    size_mb = result.msix_size_bytes / (1024 * 1024)
    print(
        f"[windows_msix] Built {result.msix_path.name} "
        f"({size_mb:.2f} MiB, sha256={result.msix_sha256[:16]}...)"
    )
    return 0


__all__ = [
    "DEFAULT_DESCRIPTION",
    "DEFAULT_DISPLAY_NAME",
    "DEFAULT_MAX_WIN_VERSION",
    "DEFAULT_MIN_WIN_VERSION",
    "DEFAULT_PACKAGE_NAME",
    "DEFAULT_PUBLISHER",
    "DEFAULT_PUBLISHER_DISPLAY_NAME",
    "WindowsMsixResult",
    "build_parser",
    "build_windows_msix",
    "find_windows_sdk_tool",
    "generate_msix_visual_assets",
    "main",
    "normalize_msix_version",
    "render_appx_manifest",
    "render_pri_config",
    "stage_msix_layout",
    "validate_msix_archive",
    "validate_msix_identity",
]


if __name__ == "__main__":
    raise SystemExit(main())
