from __future__ import annotations

import ast
import pathlib

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

# Test modules genuinely requiring a module docstring to explain non-obvious setup
# (empty unless strictly necessary; enforced against `*_test.py` / `test_*.py`).
_ALLOWED_SETUP_DOCSTRING_TESTS: frozenset[str] = frozenset()

_FORBIDDEN_STDLIB_FROM_IMPORTS: frozenset[str] = frozenset(
    {
        "argparse",
        "collections",
        "concurrent.futures",
        "contextlib",
        "dataclasses",
        "datetime",
        "functools",
        "json",
        "math",
        "os",
        "pathlib",
        "re",
        "shutil",
        "subprocess",
        "sys",
        "tempfile",
        "time",
        "types",
    }
)


def test_no_plain_redundant_import_aliases_in_src_tools_or_scripts() -> None:
    """Ban ``import X as X`` (including stdlib/3p re-exports) in code dirs."""
    violations: list[str] = []
    for root in ("src", "scripts", "tools"):
        for path in sorted((_REPO_ROOT / root).rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            rel = path.relative_to(_REPO_ROOT).as_posix()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.asname == alias.name:
                            violations.append(
                                f"{rel}:{node.lineno}: import {alias.name} as {alias.asname}"
                            )
                elif isinstance(node, ast.ImportFrom) and path.name != "__init__.py":
                    for alias in node.names:
                        if alias.asname == alias.name:
                            violations.append(
                                f"{rel}:{node.lineno}: from {node.module} import {alias.name} as {alias.asname}"
                            )
    assert not violations, "Redundant import aliases found:\n" + "\n".join(violations)


def test_no_scripts_sys_path_insert_in_tests() -> None:
    """Ban ``sys.path.insert(..., .../scripts)`` hacks in ``tests/``."""
    violations: list[str] = []
    for path in sorted((_REPO_ROOT / "tests").rglob("*.py")):
        src = path.read_text(encoding="utf-8")
        if "sys.path" not in src:
            continue
        tree = ast.parse(src, filename=str(path))
        rel = path.relative_to(_REPO_ROOT).as_posix()
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "insert"
                and isinstance(node.func.value, ast.Attribute)
                and node.func.value.attr == "path"
            ):
                src_seg = ast.get_source_segment(src, node) or ""
                if "script" in src_seg.lower():
                    violations.append(f"{rel}:{node.lineno}: {src_seg}")
    assert not violations, (
        "Import from `stepcovnet.*` or `tools.*` instead of sys.path.insert:\n"
        + "\n".join(violations)
    )


def test_no_importing_scripts_in_tests() -> None:
    """Enforce Option 2: ``tests/`` must never import from ``scripts/``."""
    violations: list[str] = []
    for path in sorted((_REPO_ROOT / "tests").rglob("*.py")):
        rel = path.relative_to(_REPO_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.ImportFrom)
                and node.module
                and (node.module == "scripts" or node.module.startswith("scripts."))
            ):
                violations.append(f"{rel}:{node.lineno}: from {node.module} import ...")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "scripts" or alias.name.startswith("scripts."):
                        violations.append(f"{rel}:{node.lineno}: import {alias.name}")

    assert not violations, (
        "Tests must import from `stepcovnet.*` or `tools.*`, never `scripts`:\n"
        + "\n".join(violations)
    )


def test_no_top_of_file_module_docstrings_in_tests() -> None:
    """Enforce no top-of-file module docstrings in test files."""
    seen_files: set[str] = set()
    violations: list[str] = []
    for path in sorted((_REPO_ROOT / "tests").rglob("*.py")):
        if not (path.name.endswith("_test.py") or path.name.startswith("test_")):
            continue
        rel = path.relative_to(_REPO_ROOT).as_posix()
        seen_files.add(rel)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        if (
            ast.get_docstring(tree, clean=False) is not None
            and rel not in _ALLOWED_SETUP_DOCSTRING_TESTS
        ):
            violations.append(rel)

    stale_allowlist = sorted(_ALLOWED_SETUP_DOCSTRING_TESTS - seen_files)
    assert not violations, (
        "Test files must not have top-of-file module docstrings "
        "(explain non-obvious setup inline or inside test functions):\n"
        + "\n".join(violations)
    )
    assert not stale_allowlist, (
        "Remove missing files from _ALLOWED_SETUP_DOCSTRING_TESTS:\n"
        + "\n".join(stale_allowlist)
    )


def test_no_improper_stdlib_symbol_imports() -> None:
    """Ban ``from <stdlib> import Symbol`` for standard modules in code dirs."""
    violations: list[str] = []
    for root in ("src", "tools", "scripts"):
        for path in sorted((_REPO_ROOT / root).rglob("*.py")):
            rel = path.relative_to(_REPO_ROOT).as_posix()
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.ImportFrom)
                    and node.module in _FORBIDDEN_STDLIB_FROM_IMPORTS
                ):
                    imported = ", ".join(a.name for a in node.names)
                    violations.append(
                        f"{rel}:{node.lineno}: from {node.module} import {imported}"
                    )

    assert not violations, (
        "Use module-level stdlib imports (import pathlib / import datetime / etc.):\n"
        + "\n".join(violations)
    )
