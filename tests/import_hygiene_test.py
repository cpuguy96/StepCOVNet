from __future__ import annotations

import ast
import pathlib

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

# Test files temporarily allowed to import from ``scripts`` because their target
# scripts currently have uncommitted peer-session WIP in the main checkout.
_PEER_WIP_DEFERRED_SCRIPT_IMPORTS: frozenset[str] = frozenset(
    {
        "tests/beat_tracking_raw_audio_medley_test.py",
        "tests/beat_tracking_raw_audio_spectral_test.py",
        "tests/dataset_prep/timing_segments_test.py",
        "tests/itgpt/spectral48_test.py",
        "tests/itgpt/transient_novelty_test.py",
        "tests/scripts/eval_e2e_charts_test.py",
    }
)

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

# Scripts temporarily allowed stdlib symbol imports while peer-session WIP is open.
_PEER_WIP_DEFERRED_STDLIB_IMPORTS: frozenset[str] = frozenset(
    {
        "scripts/extract_beat_sync_48slot_features.py",
        "scripts/extract_transient_features.py",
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
    importing_files: set[str] = set()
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
                importing_files.add(rel)
                if rel not in _PEER_WIP_DEFERRED_SCRIPT_IMPORTS:
                    violations.append(
                        f"{rel}:{node.lineno}: from {node.module} import ..."
                    )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "scripts" or alias.name.startswith("scripts."):
                        importing_files.add(rel)
                        if rel not in _PEER_WIP_DEFERRED_SCRIPT_IMPORTS:
                            violations.append(
                                f"{rel}:{node.lineno}: import {alias.name}"
                            )

    stale_allowlist = sorted(_PEER_WIP_DEFERRED_SCRIPT_IMPORTS - importing_files)
    assert not violations, (
        "Tests must import from `stepcovnet.*` or `tools.*`, never `scripts`:\n"
        + "\n".join(violations)
    )
    assert not stale_allowlist, (
        "Remove migrated files from _PEER_WIP_DEFERRED_SCRIPT_IMPORTS:\n"
        + "\n".join(stale_allowlist)
    )


def test_no_improper_stdlib_symbol_imports() -> None:
    """Ban ``from <stdlib> import Symbol`` for standard modules in code dirs."""
    violating_files: set[str] = set()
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
                    violating_files.add(rel)
                    if rel not in _PEER_WIP_DEFERRED_STDLIB_IMPORTS:
                        imported = ", ".join(a.name for a in node.names)
                        violations.append(
                            f"{rel}:{node.lineno}: from {node.module} import {imported}"
                        )

    stale_allowlist = sorted(_PEER_WIP_DEFERRED_STDLIB_IMPORTS - violating_files)
    assert not violations, (
        "Use module-level stdlib imports (import pathlib / import datetime / etc.):\n"
        + "\n".join(violations)
    )
    assert not stale_allowlist, (
        "Remove cleaned files from _PEER_WIP_DEFERRED_STDLIB_IMPORTS:\n"
        + "\n".join(stale_allowlist)
    )
