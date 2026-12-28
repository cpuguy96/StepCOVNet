from __future__ import annotations

import ast
import functools
import importlib
import importlib.metadata
import io
import json
import pathlib
import re
import subprocess
import sys
import tokenize
import tomllib

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


@functools.cache
def _extract_code_imports(
    path_str: str,
) -> tuple[
    tuple[tuple[int, str, str | None], ...],
    tuple[tuple[int, str | None, int, tuple[tuple[str, str | None], ...]], ...],
    tuple[tuple[int, str, bool], ...],
]:
    """Parse a code file and cache only immutable import tuples (never retain ASTs).

    Caching full ``ast.Module`` trees across 1,300+ files pins ~4M GC-tracked
    objects (~750 MB RSS) in the worker process, slowing every subsequent
    ``gc.collect()`` in the shard by ~700x and adding ~10s to worker shutdown.
    """
    source = pathlib.Path(path_str).read_text(encoding="utf-8")
    tree = ast.parse(source, filename=path_str)
    all_imports: list[tuple[int, str, str | None]] = []
    all_froms: list[
        tuple[int, str | None, int, tuple[tuple[str, str | None], ...]]
    ] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                all_imports.append((node.lineno, alias.name, alias.asname))
        elif isinstance(node, ast.ImportFrom):
            all_froms.append(
                (
                    node.lineno,
                    node.module,
                    node.level,
                    tuple((a.name, a.asname) for a in node.names),
                )
            )
    top_level: list[tuple[int, str, bool]] = []
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                top_level.append((stmt.lineno, alias.name.split(".")[0], False))
        elif isinstance(stmt, ast.ImportFrom) and stmt.level == 0 and stmt.module:
            top_level.append((stmt.lineno, stmt.module.split(".")[0], True))
    return tuple(all_imports), tuple(all_froms), tuple(top_level)


def _has_top_of_file_module_docstring(source: str, filename: str) -> bool:
    """Return True iff ``source`` starts with a module docstring (without retaining ASTs)."""
    clean_source = source.removeprefix("\ufeff")
    first_token: tokenize.TokenInfo | None = None
    try:
        for tok in tokenize.generate_tokens(io.StringIO(clean_source).readline):
            if tok.type in {
                tokenize.ENCODING,
                tokenize.NL,
                tokenize.NEWLINE,
                tokenize.COMMENT,
                tokenize.INDENT,
                tokenize.DEDENT,
            }:
                continue
            first_token = tok
            break
    except tokenize.TokenError:
        tree = ast.parse(clean_source, filename=filename)
        return ast.get_docstring(tree, clean=False) is not None
    if first_token is None or not (
        first_token.type == tokenize.STRING
        or (first_token.type == tokenize.OP and first_token.string == "(")
    ):
        return False
    tree = ast.parse(clean_source, filename=filename)
    return ast.get_docstring(tree, clean=False) is not None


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
            all_imports, all_froms, _ = _extract_code_imports(str(path))
            rel = path.relative_to(_REPO_ROOT).as_posix()
            for lineno, name, asname in all_imports:
                if asname == name:
                    violations.append(f"{rel}:{lineno}: import {name} as {asname}")
            if path.name != "__init__.py":
                for lineno, module, _level, names in all_froms:
                    for name, asname in names:
                        if asname == name:
                            violations.append(
                                f"{rel}:{lineno}: from {module} import {name} as {asname}"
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
        src = path.read_text(encoding="utf-8")
        if src.isascii() and "scripts" not in src:
            continue
        rel = path.relative_to(_REPO_ROOT).as_posix()
        tree = ast.parse(src, filename=str(path))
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
    # Sanity-check fast token pre-filter edge cases against ast.get_docstring.
    assert _has_top_of_file_module_docstring('"""doc"""\n', "a.py")
    assert _has_top_of_file_module_docstring('# comment\n\n"""doc"""\n', "b.py")
    assert _has_top_of_file_module_docstring('("parenthesized")\n', "c.py")
    assert _has_top_of_file_module_docstring('\ufeff"""bom doc"""\n', "bom.py")
    assert not _has_top_of_file_module_docstring(
        'from __future__ import annotations\n"""not doc"""\n', "d.py"
    )
    assert not _has_top_of_file_module_docstring("# only comment\n", "e.py")
    assert not _has_top_of_file_module_docstring('x = "str"\n', "f.py")

    seen_files: set[str] = set()
    violations: list[str] = []
    for path in sorted((_REPO_ROOT / "tests").rglob("*.py")):
        if not (path.name.endswith("_test.py") or path.name.startswith("test_")):
            continue
        rel = path.relative_to(_REPO_ROOT).as_posix()
        seen_files.add(rel)
        source = path.read_text(encoding="utf-8-sig")
        if (
            _has_top_of_file_module_docstring(source, str(path))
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
            _, all_froms, _ = _extract_code_imports(str(path))
            for lineno, module, _level, names in all_froms:
                if module in _FORBIDDEN_STDLIB_FROM_IMPORTS:
                    imported = ", ".join(name for name, _ in names)
                    violations.append(
                        f"{rel}:{lineno}: from {module} import {imported}"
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
        all_imports, all_froms, _ = _extract_code_imports(str(path))
        imported_roots: list[tuple[int, str]] = []
        for lineno, module, _level, names in all_froms:
            if module:
                parts = module.split(".")
                if parts[0] == "stepcovnet":
                    if len(parts) > 1:
                        imported_roots.append((lineno, parts[1]))
                    else:
                        for name, _ in names:
                            imported_roots.append((lineno, name))
        for lineno, name, _ in all_imports:
            parts = name.split(".")
            if parts[0] == "stepcovnet" and len(parts) > 1:
                imported_roots.append((lineno, parts[1]))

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
    for root in ("src", "tools", "scripts"):
        for path in sorted((_REPO_ROOT / root).rglob("*.py")):
            rel = path.relative_to(_REPO_ROOT).as_posix()
            _, _, top_level = _extract_code_imports(str(path))
            for lineno, top, is_from in top_level:
                if top not in allowed_mods:
                    stmt_desc = f"from {top} import ..." if is_from else f"import {top}"
                    violations.append(f"{rel}:{lineno}: {stmt_desc}")
    for path in sorted((_REPO_ROOT / "tests").rglob("*.py")):
        rel = path.relative_to(_REPO_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for stmt in tree.body:
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    top = alias.name.split(".")[0]
                    if top not in allowed_mods:
                        violations.append(f"{rel}:{stmt.lineno}: import {top}")
            elif isinstance(stmt, ast.ImportFrom) and stmt.level == 0 and stmt.module:
                top = stmt.module.split(".")[0]
                if top not in allowed_mods:
                    violations.append(f"{rel}:{stmt.lineno}: from {top} import ...")

    assert not violations, (
        "Top-level third-party imports not declared in pyproject.toml (.[dev]):\n"
        + "\n".join(violations)
    )


def test_import_hygiene_cache_retains_no_ast_nodes() -> None:
    """Guard against pinning AST trees in worker caches (prevents GC stalls)."""
    sample = str(pathlib.Path(__file__).resolve())
    entry = _extract_code_imports(sample)

    def _assert_no_ast(obj: object) -> None:
        assert not isinstance(obj, ast.AST), f"Cached AST node leaked: {type(obj)}"
        if isinstance(obj, (tuple, list, set, frozenset)):
            for item in obj:
                _assert_no_ast(item)
        elif isinstance(obj, dict):
            for key, val in obj.items():
                _assert_no_ast(key)
                _assert_no_ast(val)

    _assert_no_ast(entry)
