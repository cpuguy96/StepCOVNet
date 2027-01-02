"""Build native Windows .exe desktop installer (NSIS) for StepCOVNet."""

from __future__ import annotations

import argparse
import collections.abc
import dataclasses
import os
import pathlib
import shutil
import subprocess
import tempfile

from tools.release import (
    portable_templates,
    windows_installer_nsis,
    windows_signing,
)

_MAKENSIS_TIMEOUT_SEC: float = 300.0
_PE_MAGIC: bytes = windows_signing.PE_MAGIC
DEFAULT_TIMESTAMP_URL: str = windows_signing.DEFAULT_TIMESTAMP_URL
SIGN_CERT_PASSWORD_ENV_VAR: str = windows_signing.SIGN_CERT_PASSWORD_ENV_VAR

has_authenticode_signature = windows_signing.has_authenticode_signature
write_installer_sha256 = windows_signing.write_installer_sha256
normalize_win32_version = windows_installer_nsis.normalize_win32_version
render_windows_exe_launcher_nsi = windows_installer_nsis.render_windows_exe_launcher_nsi
render_windows_setup_nsi = windows_installer_nsis.render_windows_setup_nsi


@dataclasses.dataclass(frozen=True)
class WindowsInstallerResult:
    """Output artifacts produced by :func:`build_windows_installer`.

    Attributes:
        installer_path: Path to the compiled ``StepCOVNet-Setup-*.exe`` file.
        sha256_path: Path to the companion ``.exe.sha256`` checksum file.
        installer_sha256: Lowercase 64-character hex SHA-256 digest of the installer.
        installer_size_bytes: Installer binary size in bytes.
    """

    installer_path: pathlib.Path
    sha256_path: pathlib.Path
    installer_sha256: str
    installer_size_bytes: int


def _run_makensis(makensis_exe: str, nsi_path: pathlib.Path) -> None:
    """Invoke ``makensis -V2`` on ``nsi_path`` and raise on non-zero exit.

    Args:
        makensis_exe: Path or executable name of ``makensis``.
        nsi_path: NSIS script path to compile.

    Raises:
        RuntimeError: If ``makensis`` exits with a non-zero status code.
    """
    res = subprocess.run(
        [makensis_exe, "-V2", str(nsi_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=_MAKENSIS_TIMEOUT_SEC,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"makensis failed for {nsi_path.name} (exit {res.returncode}):\n"
            f"stdout: {res.stdout}\nstderr: {res.stderr}"
        )


def sign_windows_executable(
    exe_path: pathlib.Path,
    *,
    cert_path: pathlib.Path,
    cert_password: str,
    timestamp_url: str = DEFAULT_TIMESTAMP_URL,
    sign_tool_bin: str | None = None,
    app_name: str = "StepCOVNet",
    app_url: str = "https://stepcov.net",
) -> None:
    """Apply an Authenticode SHA-256 signature with RFC3161 timestamp to ``exe_path``.

    Delegates to :func:`tools.release.windows_signing.sign_windows_executable`
    using this module's ``subprocess.run`` and ``shutil.which``.

    Args:
        exe_path: Target Windows PE executable to sign in place.
        cert_path: Path to the PKCS#12 (``.pfx`` / ``.p12``) code-signing certificate.
        cert_password: Password protecting ``cert_path``.
        timestamp_url: HTTPS RFC3161 timestamp server URL.
        sign_tool_bin: Optional explicit path to ``osslsigncode`` or ``signtool``.
        app_name: Human-readable publisher/application description.
        app_url: HTTPS informational URL embedded in signature metadata.

    Raises:
        FileNotFoundError: If ``exe_path``, ``cert_path``, or the signing tool
            is missing.
        ValueError: If ``timestamp_url`` or ``app_url`` is not ``https://``.
        RuntimeError: If signing fails or produces an invalid PE binary.
    """
    windows_signing.sign_windows_executable(
        exe_path,
        cert_path=cert_path,
        cert_password=cert_password,
        timestamp_url=timestamp_url,
        sign_tool_bin=sign_tool_bin,
        app_name=app_name,
        app_url=app_url,
        subprocess_run=subprocess.run,
        which_fn=shutil.which,
    )


def build_windows_launcher(
    *,
    output_dir: pathlib.Path,
    version: str,
    stamp_id: str,
    icon_path: pathlib.Path | None = None,
    makensis_bin: str | None = None,
    sign_cert_path: pathlib.Path | None = None,
    sign_cert_password: str = "",
    timestamp_url: str = DEFAULT_TIMESTAMP_URL,
    sign_tool_bin: str | None = None,
    msix_mode: bool = False,
    channel: str = "stable",
) -> pathlib.Path:
    """Compile the standalone ``StepCOVNet.exe`` native launcher stub.

    Supports both standalone NSIS/external-signing workflows and Microsoft Store
    MSIX packaging (``msix_mode=True``, where writable runtime/model data lives
    under ``%LocalAppData%\\StepCOVNet`` instead of read-only ``WindowsApps``).

    Args:
        output_dir: Destination directory for ``StepCOVNet.exe``.
        version: Package version string.
        stamp_id: Deterministic bundle stamp string verified by ``StepCOVNet.exe``.
        icon_path: Optional ``.ico`` file embedded in ``StepCOVNet.exe``.
        makensis_bin: Optional explicit path to the ``makensis`` executable.
        sign_cert_path: Optional PKCS#12 ``.pfx`` certificate for local signing.
        sign_cert_password: Password for ``sign_cert_path``.
        timestamp_url: HTTPS RFC3161 timestamp server URL when signing.
        sign_tool_bin: Optional explicit path to ``osslsigncode`` or ``signtool``.
        msix_mode: When ``True``, emit MSIX-safe ``%LocalAppData%\\StepCOVNet``
            writable runtime paths.
        channel: Release channel (``"stable"`` or ``"nightly"``).

    Returns:
        Path to the compiled ``StepCOVNet.exe``.

    Raises:
        FileNotFoundError: If ``icon_path`` or ``makensis`` is missing.
        RuntimeError: If ``makensis`` or signing fails or produces an invalid binary.
    """
    resolved_icon: pathlib.Path | None = None
    if icon_path is not None:
        cand_icon = icon_path.resolve()
        if not cand_icon.is_file():
            raise FileNotFoundError(f"Icon file not found: {cand_icon}")
        resolved_icon = cand_icon

    makensis_exe = makensis_bin or shutil.which("makensis")
    if not makensis_exe:
        raise FileNotFoundError(
            "makensis (NSIS) not found on PATH. Install NSIS (`apt-get install nsis` "
            "on Linux or `choco install nsis` on Windows) to build the .exe installer."
        )

    safe_ver = portable_templates.validate_template_token(version, field_name="version")
    safe_stamp = portable_templates.validate_template_token(
        stamp_id, field_name="stamp_id"
    )
    app_name = portable_templates.resolve_app_display_name(channel)
    out_dir = output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    launcher_exe = out_dir / "StepCOVNet.exe"

    with tempfile.TemporaryDirectory(prefix="stepcovnet_nsis_launcher_") as tmp:
        launcher_nsi = pathlib.Path(tmp) / "launcher.nsi"
        launcher_nsi.write_text(
            render_windows_exe_launcher_nsi(
                version=safe_ver,
                stamp_id=safe_stamp,
                output_exe=launcher_exe,
                icon_path=resolved_icon,
                msix_mode=msix_mode,
                channel=channel,
            ),
            encoding="utf-8",
        )
        _run_makensis(makensis_exe, launcher_nsi)

    if not launcher_exe.is_file() or launcher_exe.read_bytes()[:2] != _PE_MAGIC:
        raise RuntimeError(f"Expected valid Win32 PE launcher at {launcher_exe}")
    if sign_cert_path is not None:
        sign_windows_executable(
            launcher_exe,
            cert_path=sign_cert_path,
            cert_password=sign_cert_password,
            timestamp_url=timestamp_url,
            sign_tool_bin=sign_tool_bin,
            app_name=app_name,
        )
    return launcher_exe


def build_windows_installer(
    *,
    staging_dir: pathlib.Path,
    output_dir: pathlib.Path,
    version: str,
    stamp_id: str,
    icon_path: pathlib.Path | None = None,
    makensis_bin: str | None = None,
    sign_cert_path: pathlib.Path | None = None,
    sign_cert_password: str = "",
    timestamp_url: str = DEFAULT_TIMESTAMP_URL,
    sign_tool_bin: str | None = None,
    prebuilt_launcher_exe: pathlib.Path | None = None,
    channel: str = "stable",
) -> WindowsInstallerResult:
    """Compile ``StepCOVNet-Setup-<version>-windows-x64.exe`` from a staged bundle.

    Copies ``staging_dir`` into an isolated temporary workspace, compiles (or
    copies ``prebuilt_launcher_exe`` for) the native ``StepCOVNet.exe`` launcher
    stub inside it, then builds (and optionally signs) the compressed NSIS
    Modern UI 2 installer ``.exe`` and companion ``.exe.sha256`` into
    ``output_dir``.

    Args:
        staging_dir: Unpacked Windows portable bundle directory.
        output_dir: Destination directory for the setup ``.exe`` and ``.sha256``.
        version: Package version string.
        stamp_id: Deterministic bundle stamp string verified by ``StepCOVNet.exe``.
        icon_path: Optional ``.ico`` file embedded in both binaries.
        makensis_bin: Optional explicit path to the ``makensis`` executable.
        sign_cert_path: Optional PKCS#12 ``.pfx`` certificate for Authenticode signing.
        sign_cert_password: Password for ``sign_cert_path``.
        timestamp_url: HTTPS RFC3161 timestamp server URL when signing.
        sign_tool_bin: Optional explicit path to ``osslsigncode`` or ``signtool``.
        prebuilt_launcher_exe: Optional pre-built (e.g. externally signed)
            ``StepCOVNet.exe`` binary to pack instead of compiling a new one.
        channel: Release channel (``"stable"`` or ``"nightly"``).

    Returns:
        :class:`WindowsInstallerResult` with installer path, SHA-256, and size.

    Raises:
        FileNotFoundError: If ``staging_dir``, ``icon_path``, ``makensis``,
            ``prebuilt_launcher_exe``, or the signing certificate/tool is missing.
        RuntimeError: If ``makensis`` or signing fails or produces an invalid executable.
    """
    src_dir = staging_dir.resolve()
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Staging directory not found: {src_dir}")

    resolved_icon: pathlib.Path | None = None
    if icon_path is not None:
        cand_icon = icon_path.resolve()
        if not cand_icon.is_file():
            raise FileNotFoundError(f"Icon file not found: {cand_icon}")
        resolved_icon = cand_icon

    resolved_prebuilt: pathlib.Path | None = None
    if prebuilt_launcher_exe is not None:
        cand_launcher = prebuilt_launcher_exe.resolve()
        if not cand_launcher.is_file():
            raise FileNotFoundError(f"Prebuilt launcher not found: {cand_launcher}")
        if cand_launcher.read_bytes()[:2] != _PE_MAGIC:
            raise RuntimeError(f"Expected valid Win32 PE launcher at {cand_launcher}")
        resolved_prebuilt = cand_launcher

    makensis_exe = makensis_bin or shutil.which("makensis")
    if not makensis_exe:
        raise FileNotFoundError(
            "makensis (NSIS) not found on PATH. Install NSIS (`apt-get install nsis` "
            "on Linux or `choco install nsis` on Windows) to build the .exe installer."
        )

    safe_ver = portable_templates.validate_template_token(version, field_name="version")
    safe_stamp = portable_templates.validate_template_token(
        stamp_id, field_name="stamp_id"
    )
    app_name = portable_templates.resolve_app_display_name(channel)
    out_dir = output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    installer_path = out_dir / f"StepCOVNet-Setup-{safe_ver}-windows-x64.exe"

    with tempfile.TemporaryDirectory(prefix="stepcovnet_nsis_") as tmp:
        tmp_p = pathlib.Path(tmp)
        payload_dir = tmp_p / "payload"
        shutil.copytree(src_dir, payload_dir)

        if resolved_prebuilt is not None:
            shutil.copy2(resolved_prebuilt, payload_dir / "StepCOVNet.exe")
        else:
            build_windows_launcher(
                output_dir=payload_dir,
                version=safe_ver,
                stamp_id=safe_stamp,
                icon_path=resolved_icon,
                makensis_bin=makensis_exe,
                sign_cert_path=sign_cert_path,
                sign_cert_password=sign_cert_password,
                timestamp_url=timestamp_url,
                sign_tool_bin=sign_tool_bin,
                channel=channel,
            )

        setup_nsi = tmp_p / "setup.nsi"
        setup_nsi.write_text(
            render_windows_setup_nsi(
                version=safe_ver,
                source_dir=payload_dir,
                output_exe=installer_path,
                icon_path=resolved_icon,
                channel=channel,
            ),
            encoding="utf-8",
        )
        _run_makensis(makensis_exe, setup_nsi)

    if not installer_path.is_file() or installer_path.read_bytes()[:2] != _PE_MAGIC:
        raise RuntimeError(f"Expected valid Win32 PE installer at {installer_path}")

    if sign_cert_path is not None:
        sign_windows_executable(
            installer_path,
            cert_path=sign_cert_path,
            cert_password=sign_cert_password,
            timestamp_url=timestamp_url,
            sign_tool_bin=sign_tool_bin,
            app_name=f"{app_name} Setup {safe_ver}",
        )

    sha256_path, digest = write_installer_sha256(installer_path)
    return WindowsInstallerResult(
        installer_path=installer_path,
        sha256_path=sha256_path,
        installer_sha256=digest,
        installer_size_bytes=installer_path.stat().st_size,
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for ``tools.release.windows_installer``.

    Returns:
        Configured :class:`argparse.ArgumentParser`.
    """
    parser = argparse.ArgumentParser(
        description="Compile a native Windows NSIS .exe installer from a staged portable bundle."
    )
    parser.add_argument(
        "--staging-dir",
        default=None,
        help="Path to the unpacked Windows portable bundle staging directory.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory for StepCOVNet.exe or StepCOVNet-Setup-<version>-windows-x64.exe.",
    )
    parser.add_argument(
        "--version",
        default=None,
        help="StepCOVNet version string (e.g. 2.1.0).",
    )
    parser.add_argument(
        "--stamp-id",
        default=None,
        help="Bundle stamp_id written to app/bundle_manifest.json.",
    )
    parser.add_argument(
        "--icon",
        default=None,
        help="Optional .ico file path embedded in the setup and launcher executables.",
    )
    parser.add_argument(
        "--makensis",
        default=None,
        help="Optional explicit path to the makensis executable.",
    )
    parser.add_argument(
        "--sign-cert",
        default=None,
        help=(
            "Optional PKCS#12 (.pfx/.p12) Authenticode signing certificate path "
            f"(reads password from ${SIGN_CERT_PASSWORD_ENV_VAR})."
        ),
    )
    parser.add_argument(
        "--timestamp-url",
        default=DEFAULT_TIMESTAMP_URL,
        help=f"HTTPS RFC3161 timestamp server URL (default: {DEFAULT_TIMESTAMP_URL}).",
    )
    parser.add_argument(
        "--sign-tool",
        default=None,
        help="Optional explicit path to osslsigncode or signtool.",
    )
    parser.add_argument(
        "--launcher-only",
        action="store_true",
        help="Compile only StepCOVNet.exe into --output-dir (for MSIX or external signing).",
    )
    parser.add_argument(
        "--msix-mode",
        action="store_true",
        help="With --launcher-only, emit MSIX-safe %%LocalAppData%%\\StepCOVNet data paths.",
    )
    parser.add_argument(
        "--prebuilt-launcher",
        default=None,
        help="Path to a pre-built (e.g. externally signed) StepCOVNet.exe to pack into setup.",
    )
    parser.add_argument(
        "--rehash-installer",
        default=None,
        help="Validate an existing (e.g. externally signed) setup .exe and rewrite its .sha256.",
    )
    parser.add_argument(
        "--channel",
        default="stable",
        choices=("stable", "nightly"),
        help="Release channel ('nightly' brands app, shortcuts, install dir, and Uninstall entry as StepCOVNet Nightly).",
    )
    parser.add_argument(
        "--require-signed",
        action="store_true",
        help="With --rehash-installer, fail unless the .exe has an Authenticode signature table.",
    )
    return parser


def main(argv: collections.abc.Sequence[str] | None = None) -> int:
    """CLI entrypoint for compiling or hashing the Windows ``.exe`` installer."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.rehash_installer:
        target = pathlib.Path(args.rehash_installer)
        sha_path, digest = write_installer_sha256(
            target, require_signed=bool(args.require_signed)
        )
        print(
            f"[windows_installer] Verified {target.name} "
            f"(sha256={digest[:16]}..., file={sha_path.name})"
        )
        return 0

    if not args.output_dir or not args.version or not args.stamp_id:
        parser.error("--output-dir, --version, and --stamp-id are required.")

    if args.launcher_only:
        launcher = build_windows_launcher(
            output_dir=pathlib.Path(args.output_dir),
            version=str(args.version),
            stamp_id=str(args.stamp_id),
            icon_path=pathlib.Path(args.icon) if args.icon else None,
            makensis_bin=str(args.makensis) if args.makensis else None,
            sign_cert_path=pathlib.Path(args.sign_cert) if args.sign_cert else None,
            sign_cert_password=os.environ.get(SIGN_CERT_PASSWORD_ENV_VAR, ""),
            timestamp_url=str(args.timestamp_url),
            sign_tool_bin=str(args.sign_tool) if args.sign_tool else None,
            msix_mode=bool(args.msix_mode),
            channel=str(args.channel),
        )
        print(f"[windows_installer] Built launcher {launcher.name}")
        return 0

    if not args.staging_dir:
        parser.error("--staging-dir is required unless --launcher-only is set.")

    result = build_windows_installer(
        staging_dir=pathlib.Path(args.staging_dir),
        output_dir=pathlib.Path(args.output_dir),
        version=str(args.version),
        stamp_id=str(args.stamp_id),
        icon_path=pathlib.Path(args.icon) if args.icon else None,
        makensis_bin=str(args.makensis) if args.makensis else None,
        sign_cert_path=pathlib.Path(args.sign_cert) if args.sign_cert else None,
        sign_cert_password=os.environ.get(SIGN_CERT_PASSWORD_ENV_VAR, ""),
        timestamp_url=str(args.timestamp_url),
        sign_tool_bin=str(args.sign_tool) if args.sign_tool else None,
        prebuilt_launcher_exe=(
            pathlib.Path(args.prebuilt_launcher) if args.prebuilt_launcher else None
        ),
        channel=str(args.channel),
    )
    size_mb = result.installer_size_bytes / (1024 * 1024)
    print(
        f"[windows_installer] Built {result.installer_path.name} "
        f"({size_mb:.2f} MiB, sha256={result.installer_sha256[:16]}...)"
    )
    return 0


__all__ = [
    "DEFAULT_TIMESTAMP_URL",
    "SIGN_CERT_PASSWORD_ENV_VAR",
    "WindowsInstallerResult",
    "build_parser",
    "build_windows_installer",
    "build_windows_launcher",
    "has_authenticode_signature",
    "main",
    "normalize_win32_version",
    "render_windows_exe_launcher_nsi",
    "render_windows_setup_nsi",
    "sign_windows_executable",
    "write_installer_sha256",
]


if __name__ == "__main__":
    raise SystemExit(main())
