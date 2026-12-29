"""Release license bundling and copyleft dependency guards for StepCOVNet."""

from __future__ import annotations

import collections.abc
import email.parser
import pathlib
import re
import shutil
import tomllib
import zipfile

LEGAL_COPYRIGHT: str = (
    "Copyright (c) 2019-2026 Chimezie Iwuanyanwu (cpuguy96). Licensed under Apache-2.0."
)

BUNDLED_LICENSE_FILES: tuple[str, ...] = (
    "LICENSE",
    "NOTICE",
    "LICENSE-WEIGHTS",
    "THIRD_PARTY_LICENSES.md",
)

# Normalized PEP 503 package names that must never be bundled in Apache-2.0 releases.
DISALLOWED_BUNDLED_PACKAGES: frozenset[str] = frozenset({"omar-rq"})

WEIGHTS_LICENSE_SUMMARY: str = (
    "Non-commercial research and personal use only (see LICENSE-WEIGHTS; "
    "source code is Apache-2.0)"
)

_REQ_NAME_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)")
_EXTRAS_RE = re.compile(r"\[([^\]]+)\]")
_PEP503_SEP_RE = re.compile(r"[-_.]+")
_NESTED_REQ_FLAG_RE = re.compile(
    r"^(?:-[rc]|--requirement(?:=|\s|$)|--constraint(?:=|\s|$))",
    re.IGNORECASE,
)
_EXTRA_MARKER_RE = re.compile(
    r"""extra\s*==\s*['"]([A-Za-z0-9._-]+)['"]""",
    re.IGNORECASE,
)
_MARKER_OR_RE = re.compile(r"\bor\b", re.IGNORECASE)
_DISALLOWED_TOKEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (
        pkg,
        re.compile(
            r"(?<![A-Za-z0-9])"
            + r"[-_.]*".join(re.escape(part) for part in pkg.split("-"))
            + r"(?![A-Za-z0-9])",
            re.IGNORECASE,
        ),
    )
    for pkg in sorted(DISALLOWED_BUNDLED_PACKAGES)
)


def _normalize_token(token: str) -> str:
    return _PEP503_SEP_RE.sub("-", token.strip()).lower()


def normalize_requirement_name(spec: str) -> str:
    """Extract and PEP-503-normalize the distribution name from a requirement line.

    Args:
        spec: Requirement line from ``pyproject.toml`` or a ``requirements*.txt`` file.

    Returns:
        Normalized lowercase distribution name (e.g. ``"omar-rq"``), or ``""``
        for blank lines, comments, and pip CLI options.
    """
    cleaned = spec.split("#", 1)[0].strip()
    if not cleaned or cleaned.startswith("-"):
        return ""
    match = _REQ_NAME_RE.match(cleaned)
    if match is None:
        return ""
    return _normalize_token(match.group(1))


def _find_disallowed_packages_in_spec(spec: str) -> list[str]:
    """Return sorted disallowed package names referenced anywhere in non-empty ``spec``."""
    found: set[str] = set()
    norm = normalize_requirement_name(spec)
    if norm in DISALLOWED_BUNDLED_PACKAGES:
        found.add(norm)
    code_part = spec.split("#", 1)[0]
    for extras_match in _EXTRAS_RE.finditer(code_part):
        for raw_extra in extras_match.group(1).split(","):
            extra_norm = _normalize_token(raw_extra)
            if extra_norm in DISALLOWED_BUNDLED_PACKAGES:
                found.add(extra_norm)
    # Catch direct URLs, VCS specs (including #egg=...), and local wheel paths.
    for pkg, pattern in _DISALLOWED_TOKEN_PATTERNS:
        if pattern.search(spec):
            found.add(pkg)
    return sorted(found)


def validate_bundled_requirements(
    requirements: collections.abc.Sequence[str],
    *,
    source_label: str = "requirements",
) -> list[str]:
    """Validate that bundled desktop requirements exclude disallowed copyleft packages.

    Rejects direct distribution names, extras (e.g. ``stepcovnet[omar-rq]``),
    VCS/direct URLs and local wheel paths referencing disallowed packages, and
    nested ``-r`` / ``-c`` include directives.

    Args:
        requirements: Sequence of pip requirement specifier strings.
        source_label: Human-readable label for error reporting.

    Returns:
        Cleaned list of non-empty requirement specifier strings.

    Raises:
        ValueError: If any entry uses nested ``-r``/``-c`` includes or references
            a package in :data:`DISALLOWED_BUNDLED_PACKAGES`.
    """
    cleaned: list[str] = []
    forbidden: list[str] = []
    for raw in requirements:
        item = str(raw).strip()
        if not item:
            continue
        cleaned.append(item)
        if item.startswith("#"):
            continue
        if _NESTED_REQ_FLAG_RE.match(item):
            raise ValueError(
                f"Nested requirement/constraint directive not allowed in {source_label}: "
                f"{item!r}. List bundled desktop dependencies inline for license auditing."
            )
        forbidden.extend(_find_disallowed_packages_in_spec(item))
    if forbidden:
        names = ", ".join(sorted(set(forbidden)))
        raise ValueError(
            f"Disallowed copyleft package(s) in {source_label}: {names}. "
            "Keep AGPL-3.0 packages out of Apache-2.0 bundled desktop releases."
        )
    return cleaned


def validate_requirements_file(requirements_path: pathlib.Path) -> list[str]:
    """Read and validate a ``requirements*.txt`` file for bundled release compliance.

    Args:
        requirements_path: Path to a requirements file.

    Returns:
        Cleaned list of non-empty lines from ``requirements_path``.

    Raises:
        FileNotFoundError: If ``requirements_path`` does not exist.
        ValueError: If any entry uses nested includes or references a disallowed
            copyleft package.
    """
    resolved = requirements_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Requirements file not found: {resolved}")
    lines = resolved.read_text(encoding="utf-8").splitlines()
    return validate_bundled_requirements(lines, source_label=resolved.name)


def validate_pyproject_bundled_dependencies(pyproject_path: pathlib.Path) -> None:
    """Validate base, ``[desktop]``, and ``[desktop-online]`` deps in ``pyproject.toml``.

    Args:
        pyproject_path: Path to ``pyproject.toml``.

    Raises:
        FileNotFoundError: If ``pyproject_path`` does not exist.
        ValueError: If any bundled dependency list references a disallowed package.
    """
    resolved = pyproject_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"pyproject.toml not found: {resolved}")
    data = tomllib.loads(resolved.read_text(encoding="utf-8"))
    project = data.get("project", {})
    base_deps = project.get("dependencies")
    if isinstance(base_deps, list):
        validate_bundled_requirements(
            base_deps,
            source_label=f"{resolved.name} [project.dependencies]",
        )
    opt_deps = project.get("optional-dependencies", {})
    for group in ("desktop", "desktop-online"):
        group_deps = opt_deps.get(group)
        if isinstance(group_deps, list):
            validate_bundled_requirements(
                group_deps,
                source_label=f"{resolved.name} [{group}]",
            )


def validate_wheel_metadata(wheel_path: pathlib.Path) -> None:
    """Validate ``Requires-Dist`` entries in a built ``.whl`` archive's ``METADATA``.

    Allows opt-in extras explicitly gated by ``extra == "<disallowed>"`` (for
    example ``omar-rq; extra == "omar-rq"``) while rejecting unconditional or
    bundled-extra references to disallowed packages.

    Args:
        wheel_path: Path to a built ``.whl`` archive.

    Raises:
        FileNotFoundError: If ``wheel_path`` does not exist.
        ValueError: If ``METADATA`` declares a disallowed non-opt-in dependency.
    """
    resolved = wheel_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Wheel file not found: {resolved}")
    with zipfile.ZipFile(resolved, "r") as zf:
        meta_names = [
            name for name in zf.namelist() if name.endswith(".dist-info/METADATA")
        ]
        if not meta_names:
            return
        raw_meta = zf.read(meta_names[0]).decode("utf-8", errors="replace")
    msg = email.parser.Parser().parsestr(raw_meta)
    non_opt_in: list[str] = []
    for req in msg.get_all("Requires-Dist", []):
        marker = req.split(";", 1)[1] if ";" in req else ""
        gated_extras = {
            _normalize_token(m.group(1)) for m in _EXTRA_MARKER_RE.finditer(marker)
        }
        if (
            gated_extras
            and gated_extras.issubset(DISALLOWED_BUNDLED_PACKAGES)
            and _MARKER_OR_RE.search(marker) is None
        ):
            continue
        non_opt_in.append(req)
    validate_bundled_requirements(
        non_opt_in,
        source_label=f"{resolved.name} METADATA Requires-Dist",
    )


def copy_license_files(
    src_dir: pathlib.Path,
    dst_dir: pathlib.Path,
    *,
    strict: bool = False,
) -> list[pathlib.Path]:
    """Copy StepCOVNet license and attribution files into ``dst_dir`` with ``0o644`` mode.

    Args:
        src_dir: Directory containing top-level license/notice files.
        dst_dir: Destination directory receiving copied files.
        strict: When ``True``, raise :class:`FileNotFoundError` if any file in
            :data:`BUNDLED_LICENSE_FILES` is absent from ``src_dir``.

    Returns:
        List of destination paths written.

    Raises:
        FileNotFoundError: If ``strict=True`` and one or more required license
            files are missing from ``src_dir``.
    """
    missing = [name for name in BUNDLED_LICENSE_FILES if not (src_dir / name).is_file()]
    if strict and missing:
        raise FileNotFoundError(
            f"Missing required license file(s) in {src_dir}: {', '.join(missing)}"
        )
    copied: list[pathlib.Path] = []
    for filename in BUNDLED_LICENSE_FILES:
        src_file = src_dir / filename
        if src_file.is_file():
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst_file = dst_dir / filename
            shutil.copy2(src_file, dst_file)
            dst_file.chmod(0o644)
            copied.append(dst_file)
    return copied


__all__ = [
    "BUNDLED_LICENSE_FILES",
    "DISALLOWED_BUNDLED_PACKAGES",
    "LEGAL_COPYRIGHT",
    "WEIGHTS_LICENSE_SUMMARY",
    "copy_license_files",
    "normalize_requirement_name",
    "validate_bundled_requirements",
    "validate_pyproject_bundled_dependencies",
    "validate_requirements_file",
    "validate_wheel_metadata",
]
