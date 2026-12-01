"""Guardrail tests verifying zero TensorFlow/Keras imports in src/ and scripts/."""

from __future__ import annotations

import ast
import pathlib
from collections.abc import Iterable

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
_SRC_ROOT = REPO_ROOT / "src"
FORBIDDEN_TOP_MODULES = frozenset({"tensorflow", "keras", "tf_keras"})


def _resolve_local_stepcovnet_path(module_name: str) -> pathlib.Path | None:
    rel = module_name.replace(".", "/")
    pkg_init = _SRC_ROOT / rel / "__init__.py"
    if pkg_init.is_file():
        return pkg_init
    py_file = _SRC_ROOT / f"{rel}.py"
    return py_file if py_file.is_file() else None


def assert_no_forbidden_transitive_imports(entry_modules: Iterable[str]) -> None:
    """Assert that entry modules and all reachable stepcovnet imports avoid TF/Keras."""
    queue = list(entry_modules)
    visited: set[str] = set()
    while queue:
        mod_name = queue.pop()
        if mod_name in visited:
            continue
        visited.add(mod_name)
        path = _resolve_local_stepcovnet_path(mod_name)
        if path is None:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        pkg_parts = mod_name.split(".")
        if path.name != "__init__.py":
            pkg_parts = pkg_parts[:-1]
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    assert top not in FORBIDDEN_TOP_MODULES, (
                        f"{path}: forbidden import {alias.name}"
                    )
                    if top == "stepcovnet":
                        queue.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if node.level > 0:
                    prefix = pkg_parts[: max(0, len(pkg_parts) - node.level + 1)]
                    mod = ".".join([*prefix, mod] if mod else prefix)
                top = mod.split(".", 1)[0] if mod else ""
                assert top not in FORBIDDEN_TOP_MODULES, (
                    f"{path}: forbidden import from {mod}"
                )
                if top == "stepcovnet":
                    queue.append(mod)
                    for alias in node.names:
                        cand = f"{mod}.{alias.name}"
                        if _resolve_local_stepcovnet_path(cand) is not None:
                            queue.append(cand)


def _find_forbidden_imports(py_file: pathlib.Path) -> list[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                if top in FORBIDDEN_TOP_MODULES:
                    hits.append(
                        f"{py_file.relative_to(REPO_ROOT)}:{node.lineno}: import {alias.name}"
                    )
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".", 1)[0]
            if top in FORBIDDEN_TOP_MODULES:
                hits.append(
                    f"{py_file.relative_to(REPO_ROOT)}:{node.lineno}: from {node.module} import ..."
                )
    return hits


def test_no_tensorflow_or_keras_imports_in_src_or_scripts() -> None:
    violations: list[str] = []
    for root in (REPO_ROOT / "src" / "stepcovnet", REPO_ROOT / "scripts"):
        for py_file in sorted(root.rglob("*.py")):
            violations.extend(_find_forbidden_imports(py_file))
    assert not violations, "Forbidden TF/Keras imports remain:\n" + "\n".join(
        violations
    )
