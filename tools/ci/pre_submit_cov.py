"""Targeted changed-file + reverse-importer coverage expansion for ``pre_submit.py``.

Mirrors the 100%-locked coverage ratchet in ``configs/ci/coverage_ratchet.json``
under ``pre_submit.py --no-cov`` by tracing both directly modified locked files
(``src/stepcovnet/**/*.py`` and ``tools/**/*.py``) and their direct/package-facade
reverse importers so cross-module behavioral changes cannot silently drop
coverage in unchanged consumers.
"""

from __future__ import annotations

import ast
import json
import pathlib
from collections.abc import Sequence

DEFAULT_LOCKED_PREFIXES: tuple[str, ...] = ("src/stepcovnet", "tools")
RATCHET_CONFIG_REL = pathlib.PurePosixPath("configs/ci/coverage_ratchet.json")


def _normalize_rel(raw: str) -> str:
    """Normalize a repo-relative path or prefix to forward-slash POSIX form."""
    return raw.replace("\\", "/").lstrip("./")


def _matches_prefix(rel_posix: str, prefix: str) -> bool:
    """Return True when ``rel_posix`` equals ``prefix`` or sits beneath it."""
    return rel_posix == prefix or rel_posix.startswith(prefix + "/")


def load_locked_cov_rules(
    root: pathlib.Path,
) -> tuple[tuple[str, ...], frozenset[str]]:
    """Load 100%-locked prefixes and excluded files from ``coverage_ratchet.json``.

    Falls back to :data:`DEFAULT_LOCKED_PREFIXES` with no exclusions when the
    ratchet config file is absent (for example in isolated temporary test repos).

    Args:
        root: Repository root directory.

    Returns:
        Tuple ``(locked_prefixes, excluded_files)``.
    """
    cfg_path = root / RATCHET_CONFIG_REL
    if not cfg_path.is_file():
        return DEFAULT_LOCKED_PREFIXES, frozenset()
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    prefixes = tuple(
        _normalize_rel(str(p)).rstrip("/") for p in raw.get("locked_100_prefixes", [])
    )
    excluded = frozenset(_normalize_rel(str(p)) for p in raw.get("excluded_files", []))
    return prefixes or DEFAULT_LOCKED_PREFIXES, excluded


def find_locked_changed_paths(
    changed_paths: Sequence[str], *, root: pathlib.Path
) -> list[str]:
    """Return sorted existing locked Python files from ``changed_paths``.

    Matches every non-excluded ``.py`` file under ``locked_100_prefixes``
    (``src/stepcovnet`` and ``tools`` by default) that currently exists on disk.

    Args:
        changed_paths: Repo-relative modified or untracked paths.
        root: Repository root directory.

    Returns:
        Sorted deduplicated list of existing locked POSIX file paths.
    """
    prefixes, excluded = load_locked_cov_rules(root)
    result: set[str] = set()
    for raw in changed_paths:
        norm = _normalize_rel(raw)
        if (
            norm.endswith(".py")
            and norm not in excluded
            and any(_matches_prefix(norm, pref) for pref in prefixes)
            and (root / norm).is_file()
        ):
            result.add(norm)
    return sorted(result)


def _path_to_module(rel_posix: str) -> str:
    """Convert a repo-relative ``src/...`` or top-level ``.py`` path to module name."""
    parts = list(pathlib.PurePosixPath(rel_posix).parts)
    if parts[0] == "src":
        parts = parts[1:]
    if parts[-1] == "__init__.py":
        parts = parts[:-1]
    else:
        parts[-1] = parts[-1].removesuffix(".py")
    return ".".join(parts)


def _imported_modules_from_source(source: str, *, cur_pkg: str) -> set[str]:
    """Extract candidate imported module/submodule names from Python source."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    imported: set[str] = set()
    pkg_parts = cur_pkg.split(".") if cur_pkg else []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                up = node.level - 1
                base_parts = (
                    pkg_parts[: len(pkg_parts) - up] if up <= len(pkg_parts) else []
                )
                if node.module:
                    base_parts = [*base_parts, *node.module.split(".")]
                base_mod = ".".join(part for part in base_parts if part)
            else:
                base_mod = node.module or ""
            if base_mod:
                imported.add(base_mod)
            for alias in node.names:
                if alias.name != "*":
                    cand = f"{base_mod}.{alias.name}" if base_mod else alias.name
                    imported.add(cand)
    return imported


def _package_scope_prefix(rel_posix: str, prefixes: tuple[str, ...]) -> str | None:
    """Return ``<prefix>/<subpkg>/`` for a file inside a locked subpackage, else None."""
    for pref in prefixes:
        if not rel_posix.startswith(pref + "/"):
            continue
        rest = rel_posix[len(pref) + 1 :]
        if "/" in rest:
            return f"{pref}/{rest.split('/', 1)[0]}/"
    return None


def expand_with_reverse_importers(
    changed_files: Sequence[str], *, root: pathlib.Path
) -> list[str]:
    """Expand ``changed_files`` with reverse importers and same-subpackage siblings.

    Scans locked ``.py`` files under ``root`` and adds:
    1. Any locked sibling in the same top-level locked subpackage
       (e.g. ``src/stepcovnet/stage2/*.py`` when ``stage2/hold_state.py`` changes)
       so incidental coverage shifts in co-called helpers are caught locally.
    2. Any locked consumer that imports a changed module directly or through one
       or more re-exporting ``__init__.py`` package facades (for example
       ``beat_grid.py`` -> ``beat_tracking/__init__.py`` ->
       ``generator/intro_holds.py``).

    Args:
        changed_files: Changed locked POSIX file paths.
        root: Repository root directory.

    Returns:
        Sorted deduplicated list of changed files plus sibling/reverse targets.
    """
    seed = sorted({_normalize_rel(p) for p in changed_files if p})
    if not seed:
        return []

    prefixes, excluded = load_locked_cov_rules(root)
    mod_to_path: dict[str, str] = {}
    path_to_mod: dict[str, str] = {}
    locked_files: list[str] = []
    for prefix in prefixes:
        base = root / prefix
        if base.is_file() and base.suffix == ".py":
            candidates = [base]
        elif base.is_dir():
            candidates = sorted(base.rglob("*.py"))
        else:
            continue
        for file_path in candidates:
            rel = file_path.relative_to(root).as_posix()
            if rel in excluded or "/__pycache__/" in rel:
                continue
            mod = _path_to_module(rel)
            mod_to_path[mod] = rel
            path_to_mod[rel] = mod
            locked_files.append(rel)

    rev_edges: dict[str, set[str]] = {}
    for rel in locked_files:
        cur_mod = path_to_mod[rel]
        is_pkg = rel.endswith("/__init__.py")
        cur_pkg = (
            cur_mod if is_pkg else cur_mod.rsplit(".", 1)[0] if "." in cur_mod else ""
        )
        source = (root / rel).read_text(encoding="utf-8", errors="ignore")
        for mod_name in _imported_modules_from_source(source, cur_pkg=cur_pkg):
            target = mod_to_path.get(mod_name)
            if target is not None and target != rel:
                rev_edges.setdefault(target, set()).add(rel)

    expanded: set[str] = set(seed)
    scope_prefixes = {
        scope
        for path in seed
        if (scope := _package_scope_prefix(path, prefixes)) is not None
    }
    if scope_prefixes:
        for rel in locked_files:
            if any(rel.startswith(scope) for scope in scope_prefixes):
                expanded.add(rel)

    facade_queue: list[str] = []
    seen_facades: set[str] = set()

    def _enqueue_importers(target: str) -> None:
        for importer in rev_edges.get(target, ()):
            expanded.add(importer)
            if importer.endswith("/__init__.py") and importer not in seen_facades:
                seen_facades.add(importer)
                facade_queue.append(importer)

    for path in seed:
        _enqueue_importers(path)
    while facade_queue:
        _enqueue_importers(facade_queue.pop())

    return sorted(expanded)


__all__ = [
    "DEFAULT_LOCKED_PREFIXES",
    "RATCHET_CONFIG_REL",
    "expand_with_reverse_importers",
    "find_locked_changed_paths",
    "load_locked_cov_rules",
]
