"""Platform launcher script and README templates for portable ``uv`` desktop bundles."""

from __future__ import annotations

from tools.release import (
    portable_templates_common,
    portable_templates_posix,
    portable_templates_windows,
    portable_templates_windows_gui_worker,
)

SUPPORTED_PLATFORMS = portable_templates_common.SUPPORTED_PLATFORMS
LauncherFile = portable_templates_common.LauncherFile
extract_stamp_req_hash = portable_templates_common.extract_stamp_req_hash
normalize_release_channel = portable_templates_common.normalize_release_channel
resolve_app_display_name = portable_templates_common.resolve_app_display_name
validate_optional_sha256 = portable_templates_common.validate_optional_sha256
validate_template_token = portable_templates_common.validate_template_token
render_windows_first_run_gui_ps1 = (
    portable_templates_windows_gui_worker.render_windows_first_run_gui_ps1
)
render_windows_launcher = portable_templates_windows.render_windows_launcher
render_windows_cli_wrapper = portable_templates_windows.render_windows_cli_wrapper
render_posix_launcher = portable_templates_posix.render_posix_launcher
render_posix_cli_wrapper = portable_templates_posix.render_posix_cli_wrapper
render_portable_readme = portable_templates_posix.render_portable_readme

_validate_optional_sha256 = portable_templates_common.validate_optional_sha256


def build_platform_launchers(
    *,
    platform_id: str,
    version: str,
    wheel_filename: str,
    python_version: str,
    stamp_id: str,
    uv_version: str,
    default_preset: str,
    uv_archive_sha256: str = "",
    release_channel: str = "stable",
) -> list[LauncherFile]:
    """Generate all platform launcher scripts and README for ``platform_id``.

    Args:
        platform_id: Target platform (``"windows-x64"``, ``"macos-arm64"``, or
            ``"linux-x64"``).
        version: StepCOVNet version string.
        wheel_filename: Bundled ``.whl`` filename under ``app/``.
        python_version: Python minor version installed by ``uv``.
        stamp_id: Deterministic bundle stamp prefix.
        uv_version: Pinned ``uv`` version for fallback download.
        default_preset: Default generation preset name.
        uv_archive_sha256: Optional 64-char hex SHA-256 for fallback ``uv`` download.
        release_channel: Release channel token (``"stable"`` or ``"nightly"``).

    Returns:
        Ordered list of :class:`LauncherFile` descriptors to write into the bundle.

    Raises:
        ValueError: If ``platform_id`` is unsupported or any token is unsafe.
    """
    if platform_id not in SUPPORTED_PLATFORMS:
        raise ValueError(
            f"Unsupported platform {platform_id!r}; expected one of {SUPPORTED_PLATFORMS}."
        )
    safe_ver = validate_template_token(version, field_name="version")
    readme = LauncherFile(
        rel_path="README-PORTABLE.txt",
        content=render_portable_readme(
            version=safe_ver,
            platform_id=platform_id,
            python_version=validate_template_token(
                python_version, field_name="python_version"
            ),
            default_preset=validate_template_token(
                default_preset, field_name="default_preset"
            ),
        ),
        executable=False,
        crlf=platform_id == "windows-x64",
    )
    if platform_id == "windows-x64":
        return [
            LauncherFile(
                rel_path="Launch StepCOVNet.bat",
                content=render_windows_launcher(
                    wheel_filename=wheel_filename,
                    python_version=python_version,
                    stamp_id=stamp_id,
                    uv_version=uv_version,
                    default_preset=default_preset,
                    uv_archive_sha256=uv_archive_sha256,
                ),
                executable=False,
                crlf=True,
            ),
            LauncherFile(
                rel_path="StepCOVNet CLI.bat",
                content=render_windows_cli_wrapper(),
                executable=False,
                crlf=True,
            ),
            LauncherFile(
                rel_path="app/first_run_setup.ps1",
                content=render_windows_first_run_gui_ps1(
                    wheel_filename=wheel_filename,
                    python_version=python_version,
                    stamp_id=stamp_id,
                    uv_version=uv_version,
                    uv_archive_sha256=uv_archive_sha256,
                    release_channel=release_channel,
                ),
                executable=False,
                crlf=True,
            ),
            readme,
        ]

    launcher_name = (
        "Launch StepCOVNet.command"
        if platform_id == "macos-arm64"
        else "launch-stepcovnet.sh"
    )
    return [
        LauncherFile(
            rel_path=launcher_name,
            content=render_posix_launcher(
                platform_id=platform_id,
                wheel_filename=wheel_filename,
                python_version=python_version,
                stamp_id=stamp_id,
                uv_version=uv_version,
                default_preset=default_preset,
                uv_archive_sha256=uv_archive_sha256,
            ),
            executable=True,
            crlf=False,
        ),
        LauncherFile(
            rel_path="stepcovnet-cli.sh",
            content=render_posix_cli_wrapper(),
            executable=True,
            crlf=False,
        ),
        readme,
    ]


__all__ = [
    "LauncherFile",
    "SUPPORTED_PLATFORMS",
    "build_platform_launchers",
    "extract_stamp_req_hash",
    "normalize_release_channel",
    "render_portable_readme",
    "render_posix_cli_wrapper",
    "render_posix_launcher",
    "render_windows_cli_wrapper",
    "render_windows_first_run_gui_ps1",
    "render_windows_launcher",
    "resolve_app_display_name",
    "validate_optional_sha256",
    "validate_template_token",
]
