"""AST guards banning redundant ``X as X`` import aliases (PLC0414) in ``src/`` and ``scripts/``."""

from __future__ import annotations

import ast
import pathlib

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_no_plain_redundant_import_aliases_in_src_or_scripts() -> None:
    """Ban ``import X as X`` (including stdlib/3p re-exports) in all files including ``__init__.py``."""
    violations: list[str] = []
    for root in ("src", "scripts"):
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
    """Ban ``sys.path.insert(..., .../scripts)`` hacks in ``tests/``; use ``from scripts import ...``."""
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
        "Use `from scripts import ...` instead of sys.path.insert:\n"
        + "\n".join(violations)
    )
