"""Self-contained Python/PySide6 runtime staging and AppStream metadata for Linux AppImages."""

from __future__ import annotations

import collections.abc
import dataclasses
import datetime
import os
import pathlib
import re
import shutil
import subprocess
import tempfile

from tools.release import license_compliance, portable_templates

_STAGE_TIMEOUT_SEC: float = 900.0
_LDD_TIMEOUT_SEC: float = 30.0
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# Subset of the official AppImage excludelist covering system/graphics libraries
# that must always resolve from the host OS rather than being bundled.
APPIMAGE_EXCLUDED_LIBS: frozenset[str] = frozenset(
    {
        "ld-linux-x86-64.so.2",
        "libGL.so.1",
        "libGLX.so.0",
        "libGLdispatch.so.0",
        "libEGL.so.1",
        "libOpenGL.so.0",
        "libX11.so.6",
        "libX11-xcb.so.1",
        "libasound.so.2",
        "libc.so.6",
        "libcom_err.so.2",
        "libdbus-1.so.3",
        "libdl.so.2",
        "libdrm.so.2",
        "libexpat.so.1",
        "libfontconfig.so.1",
        "libfreetype.so.6",
        "libgbm.so.1",
        "libgcc_s.so.1",
        "libgio-2.0.so.0",
        "libglib-2.0.so.0",
        "libgmodule-2.0.so.0",
        "libgobject-2.0.so.0",
        "libgpg-error.so.0",
        "libgthread-2.0.so.0",
        "libm.so.6",
        "libpthread.so.0",
        "libresolv.so.2",
        "librt.so.1",
        "libstdc++.so.6",
        "libsystemd.so.0",
        "libudev.so.1",
        "libuuid.so.1",
        "libxcb.so.1",
        "libxcb-dri2.so.0",
        "libxcb-dri3.so.0",
        "libxcb-glx.so.0",
        "libxcb-present.so.0",
        "libz.so.1",
    }
)

# Leaf X11/xcb/xkb libraries required by Qt6/QtWebEngine on minimal Linux hosts
# (e.g. Ubuntu 22.04 CI runners) that have no dlopen plugin modules and are safe
# to bundle without shadowing host glibc, Mesa, NSS, or D-Bus/systemd drivers.
SAFE_BUNDLE_LIB_PREFIXES: tuple[str, ...] = (
    "libxcb-",
    "libxkbcommon",
    "libxkbfile",
    "libXdamage",
    "libXcomposite",
    "libXrandr",
    "libXtst",
    "libXfixes",
    "libXrender",
    "libXext",
    "libXau",
    "libXdmcp",
    "libbsd.so",
    "libmd.so",
)

_KEEP_PYSIDE_MODULES: frozenset[str] = frozenset(
    {
        "QtCore",
        "QtDBus",
        "QtGui",
        "QtNetwork",
        "QtOpenGL",
        "QtOpenGLWidgets",
        "QtPrintSupport",
        "QtSvg",
        "QtWebChannel",
        "QtWebEngineCore",
        "QtWebEngineWidgets",
        "QtWidgets",
    }
)

_KEEP_QT_PLUGIN_DIRS: frozenset[str] = frozenset(
    {
        "iconengines",
        "imageformats",
        "networkinformation",
        "platforminputcontexts",
        "platforms",
        "platformthemes",
        "tls",
        "wayland-decoration-client",
        "wayland-graphics-integration-client",
        "wayland-shell-integration",
        "xcbglintegrations",
    }
)

_KEEP_QT_PLATFORMS: frozenset[str] = frozenset(
    {
        "libqminimal.so",
        "libqoffscreen.so",
        "libqwayland.so",
        "libqwayland-egl.so",
        "libqwayland-generic.so",
        "libqxcb.so",
    }
)

_PRUNE_PYSIDE_TOOLS: frozenset[str] = frozenset(
    {
        "android_deploy",
        "assistant",
        "balsam",
        "balsamui",
        "deploy",
        "designer",
        "linguist",
        "lrelease",
        "lupdate",
        "metaobjectdump",
        "project",
        "qmake",
        "qmlformat",
        "qmllint",
        "qmlls",
        "qmltc",
        "qmltyperegistrar",
        "qsb",
        "rcc",
        "svgtoqml",
        "uic",
    }
)

_PRUNE_THIRD_PARTY_TEST_PKGS: tuple[str, ...] = (
    "PIL",
    "librosa",
    "matplotlib",
    "numpy",
    "scipy",
    "sklearn",
    "torch",
    "transformers",
)


@dataclasses.dataclass(frozen=True)
class PruneStats:
    """Summary of bytes and files removed during AppImage runtime pruning.

    Attributes:
        removed_files: Number of deleted regular files and symlinks.
        removed_bytes: Approximate uncompressed bytes freed before SquashFS packing.
        kept_qt_libs: Count of ``PySide6/Qt/lib`` libraries retained via ``ldd`` closure.
    """

    removed_files: int
    removed_bytes: int
    kept_qt_libs: int


def render_linux_appdata_xml(
    *,
    version: str,
    release_date: str | None = None,
    channel: str = "stable",
) -> str:
    """Render AppStream metadata ``net.stepcov.desktop[.nightly].appdata.xml`` for AppImageHub.

    Uses classic AppStream 0.12-1.0 compatible tags so validation succeeds on
    both Ubuntu 22.04 ``appstreamcli 0.15`` and newer distributions.

    Args:
        version: Package version string (e.g. ``"2.1.0"``).
        release_date: Optional ISO ``YYYY-MM-DD`` release date (defaults to UTC today).
        channel: Release channel (``"stable"`` or ``"nightly"``).

    Returns:
        UTF-8 XML document text.

    Raises:
        ValueError: If ``version`` or ``release_date`` contains unsafe characters.
    """
    safe_ver = portable_templates.validate_template_token(version, field_name="version")
    is_nightly = portable_templates.normalize_release_channel(channel) == "nightly"
    app_name = portable_templates.resolve_app_display_name(channel)
    app_id = "net.stepcov.desktop.nightly" if is_nightly else "net.stepcov.desktop"
    date_str = (
        str(release_date).strip()
        if release_date is not None
        else datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%d")
    )
    if not _DATE_RE.fullmatch(date_str):
        raise ValueError(f"Expected YYYY-MM-DD release_date, got {release_date!r}")
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<component type="desktop-application">
  <id>{app_id}</id>
  <metadata_license>CC0-1.0</metadata_license>
  <project_license>Apache-2.0</project_license>
  <name>{app_name}</name>
  <summary>Generate playable StepMania charts from audio with AI</summary>
  <description>
    <p>StepCOVNet Desktop Studio generates playable 5-difficulty StepMania, ITGmania, and Project OutFox charts directly from MP3, WAV, OGG, FLAC, or M4A audio files using deep learning.</p>
    <p>Runs locally offline with built-in chart preview, quick offset and metadata polish, batch song pack export, and optional NVIDIA GPU acceleration.</p>
  </description>
  <launchable type="desktop-id">stepcovnet.desktop</launchable>
  <provides>
    <binary>AppRun</binary>
  </provides>
  <url type="homepage">https://stepcov.net</url>
  <url type="bugtracker">https://github.com/cpuguy96/StepCOVNet/issues</url>
  <url type="help">https://github.com/cpuguy96/StepCOVNet</url>
  <developer_name>cpuguy96</developer_name>
  <content_rating type="oars-1.1" />
  <releases>
    <release version="{safe_ver}" date="{date_str}" />
  </releases>
</component>
"""


def _remove_path(path: pathlib.Path) -> tuple[int, int]:
    """Delete a file, symlink, or directory tree and return ``(files, bytes)`` freed."""
    if not path.exists() and not path.is_symlink():
        return (0, 0)
    if path.is_symlink() or path.is_file():
        size = 0 if path.is_symlink() else path.stat().st_size
        path.unlink(missing_ok=True)
        return (1, size)
    files = 0
    total = 0
    for item in path.rglob("*"):
        if item.is_symlink():
            files += 1
        elif item.is_file():
            files += 1
            total += item.stat().st_size
    shutil.rmtree(path, ignore_errors=True)
    return (files, total)


def _run_ldd(
    binary: pathlib.Path,
    *,
    extra_lib_dirs: collections.abc.Sequence[pathlib.Path] = (),
) -> list[tuple[str, pathlib.Path | None]]:
    """Parse ``ldd`` output for ``binary`` into ``(soname, resolved_path_or_None)``."""
    env = dict(os.environ)
    if extra_lib_dirs:
        joined = ":".join(str(d) for d in extra_lib_dirs)
        existing = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{joined}:{existing}" if existing else joined
    res = subprocess.run(
        ["ldd", str(binary)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=_LDD_TIMEOUT_SEC,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"ldd failed for {binary}: {res.stderr.strip()}")
    deps: list[tuple[str, pathlib.Path | None]] = []
    for raw_line in res.stdout.splitlines():
        line = raw_line.strip()
        if "=>" not in line:
            continue
        soname, rest = line.split("=>", 1)
        soname = soname.strip()
        rest = rest.strip()
        if not soname:
            continue
        if rest.startswith("not found"):
            deps.append((soname, None))
            continue
        path_tok = rest.split()[0]
        if path_tok.startswith("/"):
            deps.append((soname, pathlib.Path(path_tok)))
    return deps


def _find_site_packages(python_root: pathlib.Path) -> pathlib.Path | None:
    """Locate ``lib/python*/site-packages`` inside ``python_root``."""
    matches = sorted((python_root / "lib").glob("python*/site-packages"))
    return matches[0] if matches else None


def _prune_pyside6(
    pyside_dir: pathlib.Path,
    *,
    ldd_fn: collections.abc.Callable[
        [pathlib.Path, collections.abc.Sequence[pathlib.Path]],
        list[tuple[str, pathlib.Path | None]],
    ],
) -> tuple[int, int, int]:
    """Prune unused PySide6 tools, translations, bindings, and Qt libs via ``ldd``."""
    removed_files = 0
    removed_bytes = 0

    def _drop(target: pathlib.Path) -> None:
        nonlocal removed_files, removed_bytes
        f_cnt, b_cnt = _remove_path(target)
        removed_files += f_cnt
        removed_bytes += b_cnt

    qt_dir = pyside_dir / "Qt"
    for sub in (
        qt_dir / "qml",
        qt_dir / "metatypes",
        pyside_dir / "include",
        pyside_dir / "scripts",
        pyside_dir / "typesystems",
        pyside_dir / "glue",
        pyside_dir / "doc",
        pyside_dir / "examples",
    ):
        _drop(sub)

    for tool_name in _PRUNE_PYSIDE_TOOLS:
        _drop(pyside_dir / tool_name)

    for stub in list(pyside_dir.glob("*.pyi")):
        _drop(stub)

    # Keep only en-US QtWebEngine locale pack.
    translations = qt_dir / "translations"
    if translations.is_dir():
        for entry in list(translations.iterdir()):
            if entry.name == "qtwebengine_locales" and entry.is_dir():
                for pak in list(entry.iterdir()):
                    if pak.name != "en-US.pak":
                        _drop(pak)
            else:
                _drop(entry)

    # Keep only runtime-needed Qt plugins.
    plugins_dir = qt_dir / "plugins"
    if plugins_dir.is_dir():
        for pdir in list(plugins_dir.iterdir()):
            if pdir.name not in _KEEP_QT_PLUGIN_DIRS:
                _drop(pdir)
        plat_dir = plugins_dir / "platforms"
        if plat_dir.is_dir():
            for pfile in list(plat_dir.iterdir()):
                if pfile.name not in _KEEP_QT_PLATFORMS:
                    _drop(pfile)

    # Prune unused PySide6 Qt*.abi3.so extension bindings.
    for ext_so in list(pyside_dir.glob("Qt*.abi3.so")):
        mod_name = ext_so.name.split(".", 1)[0]
        if mod_name not in _KEEP_PYSIDE_MODULES:
            _drop(ext_so)

    # Compute exact transitive Qt/lib closure from every retained binary.
    qt_lib = qt_dir / "lib"
    if not qt_lib.is_dir():
        return (removed_files, removed_bytes, 0)

    seeds: list[pathlib.Path] = list(pyside_dir.glob("Qt*.abi3.so"))
    if plugins_dir.is_dir():
        seeds.extend(p for p in plugins_dir.rglob("*.so") if p.is_file())
    webengine_proc = qt_dir / "libexec" / "QtWebEngineProcess"
    if webengine_proc.is_file():
        seeds.append(webengine_proc)

    qt_lib_resolved = qt_lib.resolve()
    needed_names: set[str] = set()
    queue = [s for s in seeds if s.is_file()]
    visited: set[pathlib.Path] = set(queue)
    ldd_ok = bool(queue)

    while queue:
        cur = queue.pop()
        try:
            deps = ldd_fn(cur, (qt_lib_resolved,))
        except (OSError, RuntimeError, subprocess.SubprocessError):
            ldd_ok = False
            break
        for soname, dep_path in deps:
            if dep_path is None:
                continue
            try:
                resolved = dep_path.resolve()
                resolved.relative_to(qt_lib_resolved)
            except ValueError:
                continue
            needed_names.add(soname)
            needed_names.add(dep_path.name)
            needed_names.add(resolved.name)
            if resolved not in visited:
                visited.add(resolved)
                queue.append(resolved)

    if not ldd_ok or not needed_names:
        kept = len(list(qt_lib.glob("*.so*")))
        return (removed_files, removed_bytes, kept)

    for candidate in list(qt_lib.glob("*.so*")):
        target_name = candidate.resolve().name if candidate.exists() else candidate.name
        if candidate.name not in needed_names and target_name not in needed_names:
            _drop(candidate)

    kept_count = len(list(qt_lib.glob("*.so*")))
    return (removed_files, removed_bytes, kept_count)


def prune_bundled_runtime(
    python_root: pathlib.Path,
    *,
    ldd_fn: collections.abc.Callable[
        [pathlib.Path, collections.abc.Sequence[pathlib.Path]],
        list[tuple[str, pathlib.Path | None]],
    ]
    | None = None,
) -> PruneStats:
    """Strip build headers, test suites, stubs, and unused Qt libraries from ``python_root``.

    Args:
        python_root: Path to bundled ``usr/python`` inside an AppDir.
        ldd_fn: Optional injectable ``(binary, extra_lib_dirs) -> deps`` probe.

    Returns:
        :class:`PruneStats` summarizing removed files, bytes, and retained Qt libs.
    """
    probe = (
        ldd_fn
        if ldd_fn is not None
        else lambda b, dirs: _run_ldd(b, extra_lib_dirs=dirs)
    )
    removed_files = 0
    removed_bytes = 0
    kept_qt = 0

    def _drop(target: pathlib.Path) -> None:
        nonlocal removed_files, removed_bytes
        f_cnt, b_cnt = _remove_path(target)
        removed_files += f_cnt
        removed_bytes += b_cnt

    # Prune CPython stdlib test suites & GUI demos.
    for py_lib_dir in sorted((python_root / "lib").glob("python*")):
        for std_sub in ("test", "idlelib", "turtledemo"):
            _drop(py_lib_dir / std_sub)
    _drop(python_root / "include")

    site_packages = _find_site_packages(python_root)
    if site_packages is not None:
        pyside_dir = site_packages / "PySide6"
        if pyside_dir.is_dir():
            pf, pb, kept_qt = _prune_pyside6(pyside_dir, ldd_fn=probe)
            removed_files += pf
            removed_bytes += pb

        shiboken_dir = site_packages / "shiboken6"
        if shiboken_dir.is_dir():
            for stub in list(shiboken_dir.glob("*.pyi")):
                _drop(stub)

        torch_dir = site_packages / "torch"
        if torch_dir.is_dir():
            for sub in ("include", "test"):
                _drop(torch_dir / sub)

        for pkg in _PRUNE_THIRD_PARTY_TEST_PKGS:
            pkg_dir = site_packages / pkg
            if not pkg_dir.is_dir():
                continue
            for test_dir in list(pkg_dir.rglob("tests")):
                if test_dir.is_dir():
                    _drop(test_dir)

    return PruneStats(
        removed_files=removed_files,
        removed_bytes=removed_bytes,
        kept_qt_libs=kept_qt,
    )


def is_safe_bundle_lib(soname: str) -> bool:
    """Return ``True`` if ``soname`` is a safe non-excluded Qt/X11/NSS leaf library."""
    clean = str(soname or "").strip()
    if not clean or clean in APPIMAGE_EXCLUDED_LIBS:
        return False
    return clean.startswith(SAFE_BUNDLE_LIB_PREFIXES)


def bundle_qt_system_libs(
    appdir: pathlib.Path,
    *,
    python_root: pathlib.Path,
    ldd_fn: collections.abc.Callable[
        [pathlib.Path, collections.abc.Sequence[pathlib.Path]],
        list[tuple[str, pathlib.Path | None]],
    ]
    | None = None,
) -> list[str]:
    """Copy safe non-excluded Qt/X11/NSS shared libraries into ``appdir/usr/lib``.

    Recursively inspects transitive dependencies of copied libraries so leaf
    dependencies (such as ``libxcb-cursor.so.0`` -> ``libxcb-util.so.1`` and
    ``libbsd.so.0`` -> ``libmd.so.0``) are bundled completely.

    Args:
        appdir: Root of the assembled ``StepCOVNet.AppDir``.
        python_root: Path to bundled ``usr/python`` inside ``appdir``.
        ldd_fn: Optional injectable ``(binary, extra_lib_dirs) -> deps`` probe.

    Returns:
        Sorted list of bundled shared-library filenames placed in ``appdir/usr/lib``.
    """
    site_packages = _find_site_packages(python_root)
    if site_packages is None:
        return []
    pyside_dir = site_packages / "PySide6"
    qt_lib = pyside_dir / "Qt" / "lib"
    if not pyside_dir.is_dir() or not qt_lib.is_dir():
        return []

    probe = (
        ldd_fn
        if ldd_fn is not None
        else lambda b, dirs: _run_ldd(b, extra_lib_dirs=dirs)
    )
    qt_lib_resolved = qt_lib.resolve()
    seeds: list[pathlib.Path] = list(pyside_dir.glob("Qt*.abi3.so"))
    plugins_dir = pyside_dir / "Qt" / "plugins"
    if plugins_dir.is_dir():
        seeds.extend(p for p in plugins_dir.rglob("*.so") if p.is_file())
    webengine_proc = pyside_dir / "Qt" / "libexec" / "QtWebEngineProcess"
    if webengine_proc.is_file():
        seeds.append(webengine_proc)

    dest_lib_dir = appdir / "usr" / "lib"
    bundled: dict[str, pathlib.Path] = {}
    queue: list[pathlib.Path] = [s for s in seeds if s.is_file()]
    scanned: set[pathlib.Path] = set(queue)

    while queue:
        cur = queue.pop()
        try:
            deps = probe(cur, (qt_lib_resolved,))
        except (OSError, RuntimeError, subprocess.SubprocessError):
            continue
        for soname, dep_path in deps:
            if dep_path is None or not is_safe_bundle_lib(soname):
                continue
            try:
                resolved = dep_path.resolve()
                resolved.relative_to(qt_lib_resolved)
                continue
            except ValueError:
                pass
            if not resolved.is_file():
                continue
            if soname not in bundled:
                bundled[soname] = resolved
                if resolved not in scanned:
                    scanned.add(resolved)
                    queue.append(resolved)

    if not bundled:
        return []

    dest_lib_dir.mkdir(parents=True, exist_ok=True)
    for soname, src_path in sorted(bundled.items()):
        shutil.copy2(src_path, dest_lib_dir / soname)
    return sorted(bundled)


def _run_checked(
    cmd: list[str],
    *,
    env: dict[str, str],
    label: str,
) -> None:
    res = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=_STAGE_TIMEOUT_SEC,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"{label} failed (exit {res.returncode}):\n"
            f"stdout: {res.stdout}\nstderr: {res.stderr}"
        )


def _find_installed_python_dir(install_root: pathlib.Path) -> pathlib.Path:
    """Locate the relocatable CPython tree created by ``uv python install``."""
    for cand in sorted(install_root.iterdir()):
        if cand.is_dir() and (cand / "bin" / "python3").exists():
            return cand
    raise RuntimeError(
        f"uv python install did not produce a Python tree under {install_root}"
    )


def stage_bundled_python_runtime(
    *,
    appdir: pathlib.Path,
    uv_bin: pathlib.Path,
    python_version: str,
    wheel_path: pathlib.Path,
    requirements_path: pathlib.Path,
    prune: bool = True,
) -> pathlib.Path:
    """Install a relocatable Python 3.13 + CPU PyTorch + PySide6 runtime into ``appdir``.

    Uses ``uv python install`` with ``UV_PYTHON_PREFERENCE=only-managed`` so the
    embedded interpreter is always a portable standalone build (glibc 2.17) with
    no host path dependencies, installs CPU PyTorch and desktop requirements
    directly into ``appdir/usr/python``, optionally prunes unused Qt/test files,
    pre-compiles bytecode for fast read-only SquashFS startup, and bundles safe
    Qt/X11/NSS leaf shared libraries into ``appdir/usr/lib``.

    Args:
        appdir: Root of the assembled ``StepCOVNet.AppDir``.
        uv_bin: Path to the ``uv`` executable.
        python_version: Target Python minor version (e.g. ``"3.13"``).
        wheel_path: Path to the built ``stepcovnet-*.whl`` file.
        requirements_path: Path to ``requirements-desktop.txt``.
        prune: Whether to strip unused Qt libraries, translations, and test suites.

    Returns:
        Path to ``appdir / "usr" / "python"``.

    Raises:
        FileNotFoundError: If ``uv_bin``, ``wheel_path``, or ``requirements_path``
            does not exist.
        ValueError: If ``requirements_path`` contains a disallowed copyleft package.
        RuntimeError: If any ``uv`` installation or bytecode compilation step fails.
    """
    uv_exe = uv_bin.resolve()
    whl = wheel_path.resolve()
    req = requirements_path.resolve()
    for label, p in (("uv binary", uv_exe), ("wheel", whl), ("requirements", req)):
        if not p.is_file():
            raise FileNotFoundError(f"Missing {label}: {p}")

    license_compliance.validate_requirements_file(req)

    safe_py_ver = portable_templates.validate_template_token(
        python_version, field_name="python_version"
    )
    python_dst = appdir / "usr" / "python"
    if python_dst.exists():
        shutil.rmtree(python_dst)

    with tempfile.TemporaryDirectory(prefix="stepcovnet_py_install_") as py_tmp:
        py_install_root = pathlib.Path(py_tmp)
        env = dict(os.environ)
        env["UV_PYTHON_INSTALL_DIR"] = str(py_install_root)
        env["UV_PYTHON_PREFERENCE"] = "only-managed"

        _run_checked(
            [str(uv_exe), "python", "install", safe_py_ver],
            env=env,
            label=f"uv python install {safe_py_ver}",
        )
        src_py_dir = _find_installed_python_dir(py_install_root)
        python_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src_py_dir, python_dst, symlinks=True)
        # Remove uv's EXTERNALLY-MANAGED marker on our private AppDir copy so
        # uv pip install can populate usr/python/lib/python*/site-packages directly.
        for ext_marker in (python_dst / "lib").glob("python*/EXTERNALLY-MANAGED"):
            ext_marker.unlink(missing_ok=True)

        bundled_py = python_dst / "bin" / "python3"
        _run_checked(
            [
                str(uv_exe),
                "pip",
                "install",
                "--python",
                str(bundled_py),
                "--break-system-packages",
                "--torch-backend",
                "cpu",
                "-r",
                str(req),
            ],
            env=env,
            label="uv pip install desktop requirements",
        )
        _run_checked(
            [
                str(uv_exe),
                "pip",
                "install",
                "--python",
                str(bundled_py),
                "--break-system-packages",
                "--no-deps",
                "--force-reinstall",
                str(whl),
            ],
            env=env,
            label="uv pip install stepcovnet wheel",
        )

    if prune:
        prune_bundled_runtime(python_dst)

    bundle_qt_system_libs(appdir, python_root=python_dst)

    site_packages = _find_site_packages(python_dst)
    if site_packages is not None:
        compile_env = dict(os.environ)
        compile_env["PYTHONNOUSERSITE"] = "1"
        _run_checked(
            [
                str(python_dst / "bin" / "python3"),
                "-m",
                "compileall",
                "-q",
                str(site_packages),
            ],
            env=compile_env,
            label="python compileall",
        )
    return python_dst


__all__ = [
    "APPIMAGE_EXCLUDED_LIBS",
    "PruneStats",
    "SAFE_BUNDLE_LIB_PREFIXES",
    "bundle_qt_system_libs",
    "is_safe_bundle_lib",
    "prune_bundled_runtime",
    "render_linux_appdata_xml",
    "stage_bundled_python_runtime",
]
