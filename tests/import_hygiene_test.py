from __future__ import annotations

import ast
import functools
import importlib
import importlib.metadata
import json
import pathlib
import re
import re._parser as _re_parser
import subprocess
import sys
import tomllib

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


@functools.cache
def _parse_py_file(path_str: str) -> ast.Module:
    """Read and AST-parse a repository Python file once per test worker."""
    return ast.parse(
        pathlib.Path(path_str).read_text(encoding="utf-8"),
        filename=path_str,
    )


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


def _is_sys_path_mutation(stmt: ast.stmt) -> bool:
    """Return True if ``stmt`` is a ``sys.path.insert/append(...)`` call."""
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Call)
        and isinstance(stmt.value.func, ast.Attribute)
        and stmt.value.func.attr in {"insert", "append"}
        and ast.unparse(stmt.value.func.value) == "sys.path"
    )


def _is_sys_path_guard(node: ast.If) -> bool:
    """Return True if ``node`` is ``if <expr> not in sys.path: sys.path.insert(...)``."""
    return (
        not node.orelse
        and isinstance(node.test, ast.Compare)
        and len(node.test.ops) == 1
        and isinstance(node.test.ops[0], ast.NotIn)
        and ast.unparse(node.test.comparators[0]) == "sys.path"
        and all(_is_sys_path_mutation(stmt) for stmt in node.body)
    )


def _is_main_guard(node: ast.If) -> bool:
    """Return True if ``node`` is ``if __name__ == '__main__':``."""
    return ast.unparse(node.test) == "__name__ == '__main__'"


def _is_wsl_gpu_bootstrap(stmt: ast.stmt) -> bool:
    """Return True if ``stmt`` is ``wsl_gpu.bootstrap_gpu_script(...)``."""
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Call)
        and isinstance(stmt.value.func, ast.Attribute)
        and stmt.value.func.attr == "bootstrap_gpu_script"
        and ast.unparse(stmt.value.func.value) == "wsl_gpu"
    )


def _is_allowed_thin_launcher_stmt(stmt: ast.stmt, *, is_first: bool) -> bool:
    """Return True if a top-level statement is allowed in a thin CLI launcher."""
    if is_first and (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    ):
        return True
    if _is_wsl_gpu_bootstrap(stmt):
        return True
    if isinstance(stmt, (ast.Import, ast.ImportFrom, ast.Assign)):
        return True
    if isinstance(stmt, ast.For):
        return not stmt.orelse and all(
            _is_sys_path_mutation(s)
            or (isinstance(s, ast.If) and _is_sys_path_guard(s))
            for s in stmt.body
        )
    if isinstance(stmt, ast.If):
        return _is_main_guard(stmt) or _is_sys_path_guard(stmt)
    return False


def test_scripts_are_thin_launchers() -> None:
    """Enforce every ``scripts/*.py`` file is a thin launcher (<=25 lines, no defs)."""
    scripts_dir = _REPO_ROOT / "scripts"
    violations: list[str] = []
    for path in sorted(scripts_dir.glob("*.py")):
        source = path.read_text(encoding="utf-8")
        lines = source.splitlines()
        rel = path.relative_to(_REPO_ROOT).as_posix()
        if len(lines) > 25:
            violations.append(f"{rel}: {len(lines)} lines (> 25)")
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                violations.append(
                    f"{rel}:{node.lineno}: forbidden {type(node).__name__} '{node.name}'"
                )
        for idx, stmt in enumerate(tree.body):
            if not _is_allowed_thin_launcher_stmt(stmt, is_first=idx == 0):
                violations.append(
                    f"{rel}:{stmt.lineno}: disallowed top-level "
                    f"{type(stmt).__name__} in thin launcher"
                )

    assert not violations, "Non-thin scripts found under scripts/:\n" + "\n".join(
        violations
    )


def test_no_plain_redundant_import_aliases_in_src_tools_or_scripts() -> None:
    """Ban ``import X as X`` (including stdlib/3p re-exports) in code dirs."""
    violations: list[str] = []
    for root in ("src", "scripts", "tools"):
        for path in sorted((_REPO_ROOT / root).rglob("*.py")):
            tree = _parse_py_file(str(path))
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
        tree = _parse_py_file(str(path))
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
        tree = _parse_py_file(str(path))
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
            tree = _parse_py_file(str(path))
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


def test_package_architecture_dag_import_boundaries() -> None:
    """Enforce downward package dependency DAG across ``src/stepcovnet/``."""
    src_pkg = _REPO_ROOT / "src" / "stepcovnet"
    leaf_roots = frozenset(
        {"core", "nn", "slot48", "runtime", "ssl", "dataset_prep", "onset_events"}
    )
    stage_roots = frozenset(
        {
            "beat_tracking",
            "baselines",
            "stage1",
            "stage2",
            "stacking",
            "musicality",
            "e2e_eval",
            "generator",
            "desktop",
        }
    )
    active_roots = frozenset(
        {
            "stage1",
            "stage2",
            "stacking",
            "musicality",
            "e2e_eval",
            "generator",
            "desktop",
        }
    )

    violations: list[str] = []
    for path in sorted(src_pkg.rglob("*.py")):
        rel_parts = path.relative_to(src_pkg).parts
        if len(rel_parts) < 2:
            continue
        src_root = rel_parts[0]
        rel = path.relative_to(_REPO_ROOT).as_posix()
        tree = _parse_py_file(str(path))
        imported_roots: list[tuple[int, str]] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                parts = node.module.split(".")
                if parts[0] == "stepcovnet":
                    if len(parts) > 1:
                        imported_roots.append((node.lineno, parts[1]))
                    else:
                        for alias in node.names:
                            imported_roots.append((node.lineno, alias.name))
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    parts = alias.name.split(".")
                    if parts[0] == "stepcovnet" and len(parts) > 1:
                        imported_roots.append((node.lineno, parts[1]))

        for lineno, target_root in imported_roots:
            if src_root == "core" and target_root != "core":
                violations.append(
                    f"{rel}:{lineno}: core/ must not import {target_root}/"
                )
            elif src_root in leaf_roots and target_root in stage_roots:
                violations.append(
                    f"{rel}:{lineno}: leaf {src_root}/ must not import {target_root}/"
                )
            elif src_root == "beat_tracking" and target_root in (
                active_roots | {"baselines"}
            ):
                violations.append(
                    f"{rel}:{lineno}: beat_tracking/ must not import {target_root}/"
                )
            elif src_root in active_roots and target_root == "baselines":
                violations.append(
                    f"{rel}:{lineno}: active {src_root}/ must not import baselines/"
                )
            elif src_root == "dataset_prep" and target_root == "slot48":
                violations.append(
                    f"{rel}:{lineno}: dataset_prep/ must not import slot48/"
                )
            elif src_root == "stage1" and target_root in {
                "stage2",
                "e2e_eval",
                "generator",
                "desktop",
            }:
                violations.append(
                    f"{rel}:{lineno}: stage1/ must not import {target_root}/"
                )
            elif src_root == "stage2" and target_root in {
                "stage1",
                "e2e_eval",
                "generator",
                "desktop",
            }:
                violations.append(
                    f"{rel}:{lineno}: stage2/ must not import {target_root}/"
                )
            elif src_root == "musicality" and target_root in {
                "generator",
                "e2e_eval",
                "desktop",
            }:
                violations.append(
                    f"{rel}:{lineno}: musicality/ must not import {target_root}/"
                )
            elif src_root == "generator" and target_root in {"e2e_eval", "desktop"}:
                violations.append(
                    f"{rel}:{lineno}: generator/ must not import {target_root}/"
                )
            elif src_root == "e2e_eval" and target_root == "desktop":
                violations.append(
                    f"{rel}:{lineno}: e2e_eval/ must not import {target_root}/"
                )

    assert not violations, "Package architecture DAG violations found:\n" + "\n".join(
        violations
    )


def _strip_ipython_cell_lines(source: str) -> str:
    """Replace IPython magic/shell lines with ``pass`` so code cells parse as AST."""
    cleaned: list[str] = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("%", "!")):
            indent = line[: len(line) - len(stripped)]
            cleaned.append(f"{indent}pass")
        else:
            cleaned.append(line)
    return "\n".join(cleaned)


def test_notebooks_internal_imports_and_attributes_resolve() -> None:
    """Verify every ``stepcovnet.*`` and ``tools.*`` import and attribute in notebooks."""
    nb_dir = _REPO_ROOT / "notebooks"
    if not nb_dir.is_dir():
        return
    violations: list[str] = []
    for nb_path in sorted(nb_dir.glob("*.ipynb")):
        rel = nb_path.relative_to(_REPO_ROOT).as_posix()
        notebook = json.loads(nb_path.read_text(encoding="utf-8"))
        for cell_idx, cell in enumerate(notebook.get("cells", [])):
            if cell.get("cell_type") != "code":
                continue
            raw_source = cell.get("source", "")
            source = (
                "".join(raw_source) if isinstance(raw_source, list) else str(raw_source)
            )
            tree = ast.parse(
                _strip_ipython_cell_lines(source),
                filename=f"{rel}#cell{cell_idx}",
            )
            bound_modules: dict[str, object] = {}
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if not (
                            alias.name == "stepcovnet"
                            or alias.name.startswith(("stepcovnet.", "tools."))
                        ):
                            continue
                        try:
                            mod = importlib.import_module(alias.name)
                        except Exception as exc:
                            violations.append(
                                f"{rel} cell {cell_idx}:{node.lineno}: "
                                f"import {alias.name} failed ({type(exc).__name__}: {exc})"
                            )
                            continue
                        bound_name = alias.asname or alias.name.split(".", 1)[0]
                        bound_modules[bound_name] = mod
                elif isinstance(node, ast.ImportFrom) and node.module:
                    if not (
                        node.module in ("stepcovnet", "tools")
                        or node.module.startswith(("stepcovnet.", "tools."))
                    ):
                        continue
                    try:
                        base_mod = importlib.import_module(node.module)
                    except Exception as exc:
                        violations.append(
                            f"{rel} cell {cell_idx}:{node.lineno}: "
                            f"from {node.module} import ... failed "
                            f"({type(exc).__name__}: {exc})"
                        )
                        continue
                    for alias in node.names:
                        if alias.name == "*":
                            continue
                        bound_name = alias.asname or alias.name
                        if hasattr(base_mod, alias.name):
                            bound_modules[bound_name] = getattr(base_mod, alias.name)
                            continue
                        sub_name = f"{node.module}.{alias.name}"
                        try:
                            bound_modules[bound_name] = importlib.import_module(
                                sub_name
                            )
                        except Exception as exc:
                            violations.append(
                                f"{rel} cell {cell_idx}:{node.lineno}: "
                                f"from {node.module} import {alias.name} failed "
                                f"({type(exc).__name__}: {exc})"
                            )
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Attribute)
                    and isinstance(node.value, ast.Name)
                    and node.value.id in bound_modules
                ):
                    target_obj = bound_modules[node.value.id]
                    if not hasattr(target_obj, node.attr):
                        violations.append(
                            f"{rel} cell {cell_idx}:{node.lineno}: "
                            f"{node.value.id}.{node.attr} missing on {target_obj!r}"
                        )
    assert not violations, "Broken internal notebook imports/attributes found:\n" + (
        "\n".join(violations)
    )


def _find_suspicious_regex_ranges(pattern: str, *, flags: int = 0) -> list[str]:
    """Return suspicious character ranges inside ``[...]`` (CodeQL py/overly-large-range)."""
    parsed = _re_parser.parse(pattern, flags)
    issues: list[str] = []

    def _walk(subpattern: object) -> None:
        for op, av in subpattern:  # type: ignore[union-attr]
            if op is _re_parser.IN:
                for item_op, item_av in av:
                    if item_op is _re_parser.RANGE:
                        lo, hi = item_av
                        is_safe = (
                            (ord("0") <= lo <= hi <= ord("9"))
                            or (ord("a") <= lo <= hi <= ord("z"))
                            or (ord("A") <= lo <= hi <= ord("Z"))
                            or (0x00 <= lo <= hi <= 0x1F)
                        )
                        if not is_safe:
                            issues.append(f"{chr(lo)!r}-{chr(hi)!r} ({lo}..{hi})")
            elif op is _re_parser.SUBPATTERN:
                _walk(av[3])
            elif op is _re_parser.BRANCH:
                for branch in av[1]:
                    _walk(branch)
            elif op in (
                _re_parser.MAX_REPEAT,
                _re_parser.MIN_REPEAT,
                _re_parser.POSSESSIVE_REPEAT,
            ):
                _walk(av[2])
            elif op in (_re_parser.ASSERT, _re_parser.ASSERT_NOT):
                _walk(av[1])

    _walk(parsed)
    return issues


def _extract_const_str(node: ast.AST | None) -> str | None:
    """Fold constant string literals and ``+`` concatenations."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _extract_const_str(node.left)
        right = _extract_const_str(node.right)
        if left is not None and right is not None:
            return left + right
    return None


def _call_uses_verbose_regex(call: ast.Call, func_name: str) -> bool:
    """Return True if a ``re.*`` call passes ``re.VERBOSE`` / ``re.X``."""
    flag_nodes: list[ast.AST] = [kw.value for kw in call.keywords if kw.arg == "flags"]
    if func_name == "compile" and len(call.args) >= 2:
        flag_nodes.append(call.args[1])
    elif (
        func_name in {"match", "search", "fullmatch", "findall", "finditer"}
        and len(call.args) >= 3
    ):
        flag_nodes.append(call.args[2])
    for flag_node in flag_nodes:
        for sub in ast.walk(flag_node):
            if isinstance(sub, ast.Attribute) and sub.attr in {"VERBOSE", "X"}:
                return True
    return False


def test_find_suspicious_regex_ranges_examples() -> None:
    assert _find_suspicious_regex_ranges(r"^\s*\d*\s*[+-|]\s") == ["'+'-'|' (43..124)"]
    assert _find_suspicious_regex_ranges(r"[A-z]") == ["'A'-'z' (65..122)"]
    assert _find_suspicious_regex_ranges(r"[a-z0-9,-_]") == ["','-'_' (44..95)"]
    assert _find_suspicious_regex_ranges(r"[]-a]") == ["']'-'a' (93..97)"]
    assert _find_suspicious_regex_ranges(r"[^]-a-fA-F0-9]") == ["']'-'a' (93..97)"]
    assert _find_suspicious_regex_ranges("[0-\u0669]") == ["'0'-'\u0669' (48..1641)"]
    assert _find_suspicious_regex_ranges(r"[\\-z]") == [r"'\\'-'z' (92..122)"]
    assert _find_suspicious_regex_ranges(r"[+-\\]") == [r"'+'-'\\' (43..92)"]
    assert _find_suspicious_regex_ranges(r"[\t-~]") == [r"'\t'-'~' (9..126)"]
    assert _find_suspicious_regex_ranges(r"^\s*\d*\s*[+\-|]\s") == []
    assert _find_suspicious_regex_ranges(r"^\s*\d*\s*[+|-]\s") == []
    assert _find_suspicious_regex_ranges(r"[-a-zA-Z0-9_]") == []
    assert _find_suspicious_regex_ranges(r"[^]a-fA-F0-9-]") == []
    assert _find_suspicious_regex_ranges(r"[\x00-\x1f]") == []
    assert _find_suspicious_regex_ranges("a  # [+-|] comment\n", flags=re.VERBOSE) == []


def test_no_overly_large_regex_character_ranges() -> None:
    """Ban ambiguous regex character ranges like ``[+-|]`` (mirrors CodeQL)."""
    regex_funcs = frozenset(
        {
            "compile",
            "fullmatch",
            "findall",
            "finditer",
            "match",
            "search",
            "split",
            "sub",
            "subn",
        }
    )
    paths = list(_REPO_ROOT.glob("*.py"))
    for root in ("src", "scripts", "tools"):
        paths.extend((_REPO_ROOT / root).rglob("*.py"))
    violations: list[str] = []
    for path in sorted(set(paths)):
        rel = path.relative_to(_REPO_ROOT).as_posix()
        tree = _parse_py_file(str(path))
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "re"
                and node.func.attr in regex_funcs
            ):
                continue
            pat_node = (
                node.args[0]
                if node.args
                else next(
                    (kw.value for kw in node.keywords if kw.arg == "pattern"), None
                )
            )
            pattern = _extract_const_str(pat_node)
            if pattern is None:
                continue
            flags = re.VERBOSE if _call_uses_verbose_regex(node, node.func.attr) else 0
            for issue in _find_suspicious_regex_ranges(pattern, flags=flags):
                violations.append(f"{rel}:{node.lineno}: {issue}")
    assert not violations, (
        "Suspicious/overly-large regex character ranges found "
        "(escape literal '-' as '\\-' or place it at start/end of '[...]'):\n"
        + "\n".join(violations)
    )


def test_workflows_internal_imports_resolve() -> None:
    """Verify every internal ``tools.*`` / ``stepcovnet.*`` reference in workflows resolves."""
    wf_dir = _REPO_ROOT / ".github" / "workflows"
    if not wf_dir.is_dir():
        return
    from_re = re.compile(
        r"^\s*from\s+((?:tools|stepcovnet)(?:\.[A-Za-z_][A-Za-z0-9_]*)*)\s+import\s+([^\n#]+)",
        re.MULTILINE,
    )
    mod_flag_re = re.compile(
        r"\bpython3?\s+-m\s+((?:tools|stepcovnet)(?:\.[A-Za-z_][A-Za-z0-9_]*)+)"
    )
    violations: list[str] = []
    for path in sorted(wf_dir.glob("*.yml")):
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(_REPO_ROOT).as_posix()
        for match in from_re.finditer(text):
            mod_name, names_str = match.group(1), match.group(2)
            try:
                base_mod = importlib.import_module(mod_name)
            except Exception as exc:
                violations.append(f"{rel}: from {mod_name} import ... failed ({exc})")
                continue
            for raw_item in names_str.split(","):
                item = raw_item.strip().split(" as ")[0].strip()
                if not item or item in {"(", ")", "*"}:
                    continue
                if hasattr(base_mod, item):
                    continue
                sub_name = f"{mod_name}.{item}"
                try:
                    importlib.import_module(sub_name)
                except Exception as exc:
                    violations.append(
                        f"{rel}: from {mod_name} import {item} failed ({exc})"
                    )
        for match in mod_flag_re.finditer(text):
            mod_name = match.group(1)
            try:
                importlib.import_module(mod_name)
            except Exception as exc:
                violations.append(f"{rel}: python -m {mod_name} failed ({exc})")
    assert not violations, "Broken internal imports in GitHub workflows:\n" + "\n".join(
        violations
    )


def test_no_source_files_silently_gitignored() -> None:
    """Block source files accidentally excluded by broad `.gitignore` rules (e.g. `lib/`)."""
    if not (_REPO_ROOT / ".git").exists():
        return
    generated_allowlist = frozenset({"web/src/data/benchmarks.generated.ts"})
    candidates: list[str] = []
    for root in ("src", "tools", "scripts", "tests"):
        root_dir = _REPO_ROOT / root
        if not root_dir.is_dir():
            continue
        for p in sorted(root_dir.rglob("*.py")):
            rel = p.relative_to(_REPO_ROOT).as_posix()
            if "__pycache__" in p.parts:
                continue
            candidates.append(rel)
    web_exts = frozenset({".ts", ".tsx", ".astro", ".mjs", ".js"})
    for sub in ("src", "worker", "desktop", "tests"):
        sub_dir = _REPO_ROOT / "web" / sub
        if not sub_dir.is_dir():
            continue
        for p in sorted(sub_dir.rglob("*")):
            if not p.is_file() or p.suffix not in web_exts:
                continue
            rel = p.relative_to(_REPO_ROOT).as_posix()
            if rel in generated_allowlist:
                continue
            candidates.append(rel)
    if not candidates:
        return
    proc = subprocess.run(
        ["git", "check-ignore", "--stdin"],
        cwd=_REPO_ROOT,
        input="\n".join(candidates) + "\n",
        capture_output=True,
        text=True,
        check=False,
    )
    ignored = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    assert not ignored, (
        "Source files silently matched by .gitignore (add explicit `!dir/` + `!dir/**` "
        "allowlists so CI checkouts include them):\n" + "\n".join(ignored)
    )


def test_top_level_third_party_imports_declared_in_pyproject() -> None:
    """Verify top-level third-party imports resolve within CI's `.[dev]` dep closure."""
    pyproject = tomllib.loads(
        (_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )
    direct = (
        list(pyproject["project"]["dependencies"])
        + list(pyproject["project"]["optional-dependencies"]["dev"])
        + ["torchvision"]
    )

    def _norm(req: str) -> str:
        base = re.split(r"[<>=!~;\[\s]", req, maxsplit=1)[0]
        return re.sub(r"[-_.]+", "-", base).lower()

    queue = [_norm(dep) for dep in direct]
    seen_dists: set[str] = set()
    while queue:
        dist = queue.pop()
        if not dist or dist in seen_dists:
            continue
        seen_dists.add(dist)
        try:
            reqs = importlib.metadata.requires(dist) or []
        except importlib.metadata.PackageNotFoundError:
            continue
        for req in reqs:
            if "extra ==" in req or "extra==" in req:
                continue
            nd = _norm(req)
            if nd not in seen_dists:
                queue.append(nd)

    allowed_mods: set[str] = set(sys.stdlib_module_names) | {
        "__future__",
        "stepcovnet",
        "tools",
        "tests",
        "deploy",
        "pre_submit",
        "conftest",
    }
    direct_dists = {_norm(dep) for dep in direct}
    # Transitive packages whose presence depends on major-version drift across
    # solves (e.g. transformers 5.x / huggingface-hub 1.x pulls httpx/httpcore
    # locally, whereas fresh CI solves constrained by omar-rq's transformers<5
    # install huggingface-hub 0.x without httpx/httpcore). Require direct
    # declaration in pyproject.toml before allowing top-level imports.
    non_portable_transitive = frozenset({"httpx", "httpcore", "h11", "anyio", "typer"})
    for mod, dists in importlib.metadata.packages_distributions().items():
        if mod in non_portable_transitive and not any(
            _norm(d) in direct_dists for d in dists
        ):
            continue
        if any(_norm(d) in seen_dists for d in dists):
            allowed_mods.add(mod)

    violations: list[str] = []
    for root in ("src", "tools", "scripts", "tests"):
        for path in sorted((_REPO_ROOT / root).rglob("*.py")):
            rel = path.relative_to(_REPO_ROOT).as_posix()
            tree = _parse_py_file(str(path))
            for stmt in tree.body:
                if isinstance(stmt, ast.Import):
                    for alias in stmt.names:
                        top = alias.name.split(".")[0]
                        if top not in allowed_mods:
                            violations.append(f"{rel}:{stmt.lineno}: import {top}")
                elif (
                    isinstance(stmt, ast.ImportFrom) and stmt.level == 0 and stmt.module
                ):
                    top = stmt.module.split(".")[0]
                    if top not in allowed_mods:
                        violations.append(f"{rel}:{stmt.lineno}: from {top} import ...")

    assert not violations, (
        "Top-level third-party imports not declared in pyproject.toml (.[dev]):\n"
        + "\n".join(violations)
    )


def test_ssl_contexts_enforce_tls12_minimum_version() -> None:
    """Mirror CodeQL py/insecure-protocol: SSLContext builders must enforce TLSv1_2+."""
    safe_versions = frozenset({"TLSv1_2", "TLSv1_3"})
    violations: list[str] = []

    def _is_ssl_ctor(call: ast.Call) -> bool:
        fn = call.func
        return (
            isinstance(fn, ast.Attribute)
            and isinstance(fn.value, ast.Name)
            and fn.value.id == "ssl"
            and fn.attr in {"create_default_context", "SSLContext"}
        )

    def _sets_safe_min_version(block: list[ast.stmt], var_name: str) -> bool:
        for stmt in block:
            for node in ast.walk(stmt):
                if not isinstance(node, ast.Assign):
                    continue
                if not isinstance(node.value, ast.Attribute) or (
                    node.value.attr not in safe_versions
                ):
                    continue
                for tgt in node.targets:
                    if (
                        isinstance(tgt, ast.Attribute)
                        and isinstance(tgt.value, ast.Name)
                        and tgt.value.id == var_name
                        and tgt.attr == "minimum_version"
                    ):
                        return True
        return False

    for root in ("src", "tools", "scripts", "deploy", "tests"):
        root_dir = _REPO_ROOT / root
        if not root_dir.is_dir():
            continue
        for path in sorted(root_dir.rglob("*.py")):
            text = path.read_text(encoding="utf-8")
            if (
                text.isascii()
                and "create_default_context" not in text
                and "SSLContext" not in text
            ):
                continue
            rel = path.relative_to(_REPO_ROOT).as_posix()
            tree = ast.parse(text, filename=str(path))
            hardened_calls: set[int] = set()
            for container in ast.walk(tree):
                for attr in ("body", "orelse", "finalbody"):
                    block = getattr(container, attr, None)
                    if not isinstance(block, list):
                        continue
                    for idx, stmt in enumerate(block):
                        if (
                            isinstance(stmt, ast.Assign)
                            and len(stmt.targets) == 1
                            and isinstance(stmt.targets[0], ast.Name)
                            and isinstance(stmt.value, ast.Call)
                            and _is_ssl_ctor(stmt.value)
                            and _sets_safe_min_version(
                                block[idx + 1 :], stmt.targets[0].id
                            )
                        ):
                            hardened_calls.add(id(stmt.value))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and _is_ssl_ctor(node)
                    and id(node) not in hardened_calls
                ):
                    violations.append(
                        f"{rel}:{node.lineno}: ssl.create_default_context()/SSLContext() "
                        "must assign to a variable and set .minimum_version = ssl.TLSVersion.TLSv1_2"
                    )

    assert not violations, (
        "CodeQL py/insecure-protocol parity violations:\n" + "\n".join(violations)
    )
