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
