from __future__ import annotations

import ast
import pathlib
import re

import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]

_GITIGNORED_WEB_SYNC_PREFIXES: tuple[str, ...] = (
    "web/public/paper",
    "web/public/paper.pdf",
    "web/public/favicon.svg",
    "web/public/favicon.ico",
    "web/public/apple-touch-icon.png",
    "web/public/og-image.png",
    "web/src/data/benchmarks.generated.ts",
    "web/dist",
    "web/.astro",
)


def _is_temp_var_name(name: str) -> bool:
    """Return True for temp-directory fixture/variable names that never point at repo root."""
    low = name.lower()
    return "tmp" in low or "temp" in low


def _extract_path_segments(
    node: ast.AST,
    var_segments: dict[str, list[str] | None],
) -> list[str] | None:
    """Extract literal POSIX segments for repo-rooted path expressions, or None for temp roots."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [seg for seg in node.value.replace("\\", "/").split("/") if seg]
    if isinstance(node, ast.Name):
        if _is_temp_var_name(node.id):
            return None
        if node.id in var_segments:
            segs = var_segments[node.id]
            return None if segs is None else list(segs)
        return []
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        left = _extract_path_segments(node.left, var_segments)
        right = _extract_path_segments(node.right, var_segments)
        if left is None or right is None:
            return None
        return left + right
    if isinstance(node, ast.Call):
        fn = node.func
        is_path_ctor = (isinstance(fn, ast.Name) and fn.id == "Path") or (
            isinstance(fn, ast.Attribute) and fn.attr == "Path"
        )
        if is_path_ctor:
            combined: list[str] = []
            for arg in node.args:
                segs = _extract_path_segments(arg, var_segments)
                if segs is None:
                    return None
                combined.extend(segs)
            return combined
        # Preserve path segments & temp provenance through path-identity calls.
        if (
            isinstance(fn, ast.Attribute)
            and fn.attr in ("resolve", "absolute", "expanduser")
            and not node.args
        ):
            return _extract_path_segments(fn.value, var_segments)
        if (isinstance(fn, ast.Name) and fn.id == "str" and len(node.args) == 1) or (
            isinstance(fn, ast.Attribute)
            and fn.attr == "fspath"
            and len(node.args) == 1
        ):
            return _extract_path_segments(node.args[0], var_segments)
    return []


def _matches_gitignored_web_sync(segments: list[str] | None) -> str | None:
    """Return matched gitignored web-sync prefix when ``segments`` target one."""
    if not segments:
        return None
    joined = "/".join(segments)
    for prefix in _GITIGNORED_WEB_SYNC_PREFIXES:
        if (
            joined == prefix
            or joined.startswith(prefix + "/")
            or ("/" + prefix + "/") in ("/" + joined + "/")
        ):
            return prefix
    return None


def _extract_positive_existence_guards(
    node: ast.AST, tracked_vars: set[str]
) -> set[str]:
    """Return vars positively guaranteed to exist when ``node`` evaluates truthy.

    Only direct ``var.is_file()`` / ``var.exists()`` calls and ``and``
    conjunctions guarantee existence; negated or ``or`` expressions return empty.
    """
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in ("is_file", "exists")
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id in tracked_vars
    ):
        return {node.func.value.id}
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
        guarded: set[str] = set()
        for val in node.values:
            guarded.update(_extract_positive_existence_guards(val, tracked_vars))
        return guarded
    return set()


def _extract_negated_existence_guards(
    node: ast.AST, tracked_vars: set[str]
) -> set[str]:
    """Return vars guaranteed to exist after an early-exiting ``if <node>: return``."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return _extract_positive_existence_guards(node.operand, tracked_vars)
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
        guarded: set[str] = set()
        for val in node.values:
            guarded.update(_extract_negated_existence_guards(val, tracked_vars))
        return guarded
    return set()


def _body_always_exits(stmts: list[ast.stmt]) -> bool:
    """Return True when control flow cannot fall through the end of ``stmts``."""
    if not stmts:
        return False
    return isinstance(stmts[-1], (ast.Return, ast.Continue, ast.Break, ast.Raise))


def _find_unconditional_gitignored_web_checks(source: str, filename: str) -> list[str]:
    """Detect Python tests that assert existence or read gitignored web sync files unguarded.

    GitHub ``Pre-Submit Checks`` runs on a clean checkout without ``npm run sync``,
    so Python tests must never unconditionally require ``web/public/paper/*`` or
    other gitignored web build outputs (those are tested unconditionally in
    ``web/tests/`` after ``pretest -> npm run sync``).
    """
    tree = ast.parse(source, filename=filename)
    issues: list[str] = []

    module_segments: dict[str, list[str] | None] = {}
    module_tracked: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            segs = _extract_path_segments(stmt.value, module_segments)
            if segs is None or segs:
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        module_segments[target.id] = segs
                        if _matches_gitignored_web_sync(segs) is not None:
                            module_tracked.add(target.id)
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            segs = _extract_path_segments(stmt.value, module_segments)
            if (segs is None or segs) and isinstance(stmt.target, ast.Name):
                module_segments[stmt.target.id] = segs
                if _matches_gitignored_web_sync(segs) is not None:
                    module_tracked.add(stmt.target.id)

    def _scan_expr(
        expr: ast.AST,
        *,
        lineno: int,
        local_tracked: set[str],
        local_segments: dict[str, list[str] | None],
        guarded_vars: set[str],
        in_assert: bool,
    ) -> None:
        if isinstance(expr, ast.IfExp):
            _scan_expr(
                expr.test,
                lineno=lineno,
                local_tracked=local_tracked,
                local_segments=local_segments,
                guarded_vars=guarded_vars,
                in_assert=False,
            )
            pos_guards = _extract_positive_existence_guards(expr.test, local_tracked)
            _scan_expr(
                expr.body,
                lineno=lineno,
                local_tracked=local_tracked,
                local_segments=local_segments,
                guarded_vars=guarded_vars | pos_guards,
                in_assert=in_assert,
            )
            _scan_expr(
                expr.orelse,
                lineno=lineno,
                local_tracked=local_tracked,
                local_segments=local_segments,
                guarded_vars=guarded_vars,
                in_assert=in_assert,
            )
            return

        if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
            # `assert not p.exists()` is safe on clean checkouts; still scan for reads.
            _scan_expr(
                expr.operand,
                lineno=lineno,
                local_tracked=local_tracked,
                local_segments=local_segments,
                guarded_vars=guarded_vars,
                in_assert=False,
            )
            return

        if isinstance(expr, ast.BoolOp) and isinstance(expr.op, ast.And):
            cur_guarded = set(guarded_vars)
            for val in expr.values:
                _scan_expr(
                    val,
                    lineno=lineno,
                    local_tracked=local_tracked,
                    local_segments=local_segments,
                    guarded_vars=cur_guarded,
                    in_assert=in_assert,
                )
                cur_guarded.update(
                    _extract_positive_existence_guards(val, local_tracked)
                )
            return

        if isinstance(expr, ast.Compare) and in_assert and len(expr.ops) == 1:
            op = expr.ops[0]
            rhs = expr.comparators[0]
            if isinstance(op, (ast.Is, ast.Eq)):
                if isinstance(rhs, ast.Constant) and rhs.value is True:
                    _scan_expr(
                        expr.left,
                        lineno=lineno,
                        local_tracked=local_tracked,
                        local_segments=local_segments,
                        guarded_vars=guarded_vars,
                        in_assert=True,
                    )
                    return
                if isinstance(expr.left, ast.Constant) and expr.left.value is True:
                    _scan_expr(
                        rhs,
                        lineno=lineno,
                        local_tracked=local_tracked,
                        local_segments=local_segments,
                        guarded_vars=guarded_vars,
                        in_assert=True,
                    )
                    return

        if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute):
            attr = expr.func.attr
            if attr == "assertTrue" and expr.args:
                _scan_expr(
                    expr.args[0],
                    lineno=lineno,
                    local_tracked=local_tracked,
                    local_segments=local_segments,
                    guarded_vars=guarded_vars,
                    in_assert=True,
                )
                for extra in expr.args[1:]:
                    _scan_expr(
                        extra,
                        lineno=lineno,
                        local_tracked=local_tracked,
                        local_segments=local_segments,
                        guarded_vars=guarded_vars,
                        in_assert=False,
                    )
                return

            val = expr.func.value
            is_tracked_var = isinstance(val, ast.Name) and val.id in local_tracked
            is_inline_path = (
                not is_tracked_var
                and _matches_gitignored_web_sync(
                    _extract_path_segments(val, local_segments)
                )
                is not None
            )
            if is_tracked_var or is_inline_path:
                label = val.id if isinstance(val, ast.Name) else "(...)"
                if in_assert and attr in ("is_file", "exists"):
                    issues.append(
                        f"{filename}:{lineno}: unconditional "
                        f"`{label}.{attr}()` assertion on gitignored web sync path"
                    )
                elif attr in ("read_bytes", "read_text", "open", "stat") and not (
                    isinstance(val, ast.Name) and val.id in guarded_vars
                ):
                    issues.append(
                        f"{filename}:{lineno}: unguarded "
                        f"`{label}.{attr}()` on gitignored web sync path"
                    )

        for child in ast.iter_child_nodes(expr):
            _scan_expr(
                child,
                lineno=lineno,
                local_tracked=local_tracked,
                local_segments=local_segments,
                guarded_vars=guarded_vars,
                in_assert=in_assert if isinstance(expr, ast.BoolOp) else False,
            )

    def _visit_stmts(
        stmts: list[ast.stmt],
        tracked_vars: set[str],
        var_segments: dict[str, list[str] | None],
        guarded_vars: set[str],
    ) -> None:
        local_tracked = set(tracked_vars)
        local_segments = dict(var_segments)
        local_guarded = set(guarded_vars)

        for stmt in stmts:
            if isinstance(stmt, ast.Assign):
                _scan_expr(
                    stmt.value,
                    lineno=stmt.lineno,
                    local_tracked=local_tracked,
                    local_segments=local_segments,
                    guarded_vars=local_guarded,
                    in_assert=False,
                )
                segs = _extract_path_segments(stmt.value, local_segments)
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        local_guarded.discard(target.id)
                        if segs is None or segs:
                            local_segments[target.id] = segs
                        else:
                            local_segments.pop(target.id, None)
                        if _matches_gitignored_web_sync(segs) is not None:
                            local_tracked.add(target.id)
                        else:
                            local_tracked.discard(target.id)
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                _scan_expr(
                    stmt.value,
                    lineno=stmt.lineno,
                    local_tracked=local_tracked,
                    local_segments=local_segments,
                    guarded_vars=local_guarded,
                    in_assert=False,
                )
                segs = _extract_path_segments(stmt.value, local_segments)
                if isinstance(stmt.target, ast.Name):
                    local_guarded.discard(stmt.target.id)
                    if segs is None or segs:
                        local_segments[stmt.target.id] = segs
                    else:
                        local_segments.pop(stmt.target.id, None)
                    if _matches_gitignored_web_sync(segs) is not None:
                        local_tracked.add(stmt.target.id)
                    else:
                        local_tracked.discard(stmt.target.id)
            elif isinstance(stmt, ast.Assert):
                _scan_expr(
                    stmt.test,
                    lineno=stmt.lineno,
                    local_tracked=local_tracked,
                    local_segments=local_segments,
                    guarded_vars=local_guarded,
                    in_assert=True,
                )
            elif isinstance(stmt, (ast.AugAssign, ast.Expr)) or (
                isinstance(stmt, ast.Return) and stmt.value is not None
            ):
                _scan_expr(
                    stmt.value,
                    lineno=stmt.lineno,
                    local_tracked=local_tracked,
                    local_segments=local_segments,
                    guarded_vars=local_guarded,
                    in_assert=False,
                )
            elif isinstance(stmt, ast.Raise) and stmt.exc is not None:
                _scan_expr(
                    stmt.exc,
                    lineno=stmt.lineno,
                    local_tracked=local_tracked,
                    local_segments=local_segments,
                    guarded_vars=local_guarded,
                    in_assert=False,
                )
            elif isinstance(stmt, ast.If):
                _scan_expr(
                    stmt.test,
                    lineno=stmt.lineno,
                    local_tracked=local_tracked,
                    local_segments=local_segments,
                    guarded_vars=local_guarded,
                    in_assert=False,
                )
                pos_guards = _extract_positive_existence_guards(
                    stmt.test, local_tracked
                )
                neg_guards = _extract_negated_existence_guards(stmt.test, local_tracked)
                _visit_stmts(
                    stmt.body, local_tracked, local_segments, local_guarded | pos_guards
                )
                _visit_stmts(
                    stmt.orelse,
                    local_tracked,
                    local_segments,
                    local_guarded | neg_guards,
                )
                if neg_guards and _body_always_exits(stmt.body):
                    local_guarded.update(neg_guards)
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                _scan_expr(
                    stmt.iter,
                    lineno=stmt.lineno,
                    local_tracked=local_tracked,
                    local_segments=local_segments,
                    guarded_vars=local_guarded,
                    in_assert=False,
                )
                _visit_stmts(stmt.body, local_tracked, local_segments, local_guarded)
                _visit_stmts(stmt.orelse, local_tracked, local_segments, local_guarded)
            elif isinstance(stmt, ast.While):
                _scan_expr(
                    stmt.test,
                    lineno=stmt.lineno,
                    local_tracked=local_tracked,
                    local_segments=local_segments,
                    guarded_vars=local_guarded,
                    in_assert=False,
                )
                _visit_stmts(stmt.body, local_tracked, local_segments, local_guarded)
                _visit_stmts(stmt.orelse, local_tracked, local_segments, local_guarded)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    _scan_expr(
                        item.context_expr,
                        lineno=stmt.lineno,
                        local_tracked=local_tracked,
                        local_segments=local_segments,
                        guarded_vars=local_guarded,
                        in_assert=False,
                    )
                _visit_stmts(stmt.body, local_tracked, local_segments, local_guarded)
            elif isinstance(stmt, ast.Try):
                _visit_stmts(stmt.body, local_tracked, local_segments, local_guarded)
                for handler in stmt.handlers:
                    _visit_stmts(
                        handler.body, local_tracked, local_segments, local_guarded
                    )
                _visit_stmts(stmt.orelse, local_tracked, local_segments, local_guarded)
                _visit_stmts(
                    stmt.finalbody, local_tracked, local_segments, local_guarded
                )

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _visit_stmts(node.body, module_tracked, module_segments, set())
    return issues


def test_python_tests_never_require_gitignored_web_sync_outputs() -> None:
    """Block clean-checkout CI breaks from Python tests assuming gitignored web outputs exist."""
    gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "web/public/paper/" in gitignore
    assert "web/public/paper.pdf" in gitignore

    # Self-test failing patterns: direct, derived, module-const, Path(), negated/or guard,
    # control-flow exprs, Compare is True, chained .resolve(), and reassignment guard invalidation.
    bad_sample = (
        'MOD_PNG = ROOT / "web/public/paper/F1.png"\n'
        "def test_bad(self, flag):\n"
        '    d = ROOT / "web" / "public" / "paper"\n'
        '    p = d / "F1.png"\n'
        "    assert p.is_file()\n"
        "    assert p.exists() is True\n"
        "    data = p.read_bytes()\n"
        "    self.assertTrue(p.exists())\n"
        '    q = pathlib.Path(ROOT, "web", "public", "paper", "F2.png")\n'
        "    if not q.is_file():\n"
        "        _ = q.read_bytes()\n"
        "    if flag or q.is_file():\n"
        "        _ = q.read_bytes()\n"
        "    if MOD_PNG.read_bytes():\n"
        "        pass\n"
        "    for _line in p.read_text().splitlines():\n"
        "        pass\n"
        '    _ = (ROOT / "web/public/paper/F3.png").resolve().read_bytes()\n'
        "    if not p.is_file():\n"
        "        return\n"
        '    p = ROOT / "web/public/paper/F4.png"\n'
        "    _ = p.read_bytes()\n"
        '    return (ROOT / "web/public/paper.pdf").read_bytes()\n'
    )
    bad_hits = _find_unconditional_gitignored_web_checks(bad_sample, "bad_sample.py")
    assert len(bad_hits) == 11, bad_hits

    # Self-test safe patterns: guarded if, early return, ternary, temp-derived roots, negative assert
    good_sample = (
        "def test_good(tmp_path, tmp):\n"
        '    p = ROOT / "web" / "public" / "paper" / "F1.png"\n'
        "    if p.is_file():\n"
        "        assert p.read_bytes() == b'x'\n"
        '    _ = p.read_bytes() if p.is_file() else b""\n'
        "    assert not p.exists()\n"
        '    t = tmp_path.resolve() / "web" / "public" / "paper" / "F1.png"\n'
        "    assert t.is_file()\n"
        "    _ = t.read_bytes()\n"
        "    root = pathlib.Path(tmp)\n"
        '    repo = root / "repo"\n'
        '    assert (repo / "web/public/paper/F1.png").is_file()\n'
        "    if not p.is_file():\n"
        "        return\n"
        "    _ = p.read_bytes()\n"
    )
    assert (
        _find_unconditional_gitignored_web_checks(good_sample, "good_sample.py") == []
    )

    this_file = pathlib.Path(__file__).resolve()
    violations: list[str] = []
    for test_py in sorted((REPO_ROOT / "tests").rglob("*.py")):
        if test_py.resolve() == this_file:
            continue
        rel = test_py.relative_to(REPO_ROOT).as_posix()
        violations.extend(
            _find_unconditional_gitignored_web_checks(
                test_py.read_text(encoding="utf-8"), rel
            )
        )
    assert not violations, (
        "Python tests must not unconditionally assert/read gitignored web sync outputs "
        "(guard with `if path.is_file():` and enforce unconditional parity in `web/tests/`):\n"
        + "\n".join(f"  - {v}" for v in violations)
    )


def test_pre_push_hook_mirrors_web_check_workflow_path_triggers() -> None:
    """Keep scripts/git_hooks/pre-push `needs_web_check=1` block synced with web-check.yml."""
    wf_data = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "web-check.yml").read_text(
            encoding="utf-8"
        )
    )
    on_cfg = wf_data.get("on") or wf_data.get(True) or {}
    push_paths = list((on_cfg.get("push") or {}).get("paths") or [])
    pr_paths = list((on_cfg.get("pull_request") or {}).get("paths") or [])
    assert push_paths, "Expected push.paths in .github/workflows/web-check.yml"
    assert push_paths == pr_paths, (
        "push.paths and pull_request.paths drifted in web-check.yml"
    )

    hook_text = (REPO_ROOT / "scripts" / "git_hooks" / "pre-push").read_text(
        encoding="utf-8"
    )
    block_match = re.search(
        r"if \[\[((?:(?!\]\]).)*)\]\];\s*then\s+needs_web_check=1\s+fi",
        hook_text,
        re.DOTALL,
    )
    assert block_match is not None, (
        "Could not locate `needs_web_check=1` condition block in scripts/git_hooks/pre-push"
    )
    web_check_patterns = {
        quoted or bare
        for quoted, bare in re.findall(
            r'==\s*(?:"([^"]+)"|([^\s\\]+))', block_match.group(1)
        )
    }
    assert web_check_patterns
    assert all(not p.startswith("$") for p in web_check_patterns), (
        f"Regex leaked outside needs_web_check=1 block: {web_check_patterns}"
    )

    missing: list[str] = []
    for wf_pat in push_paths:
        bash_pat = wf_pat[:-1] if wf_pat.endswith("/**") else wf_pat
        if bash_pat not in web_check_patterns:
            missing.append(wf_pat)
    assert not missing, (
        "scripts/git_hooks/pre-push `needs_web_check=1` block is missing "
        f"web-check.yml path trigger(s): {missing}"
    )


def test_pre_push_hook_mirrors_mobile_check_workflow_path_triggers() -> None:
    """Keep scripts/git_hooks/pre-push `needs_mobile_check=1` block synced with mobile-check.yml."""
    wf_data = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "mobile-check.yml").read_text(
            encoding="utf-8"
        )
    )
    on_cfg = wf_data.get("on") or wf_data.get(True) or {}
    push_paths = list((on_cfg.get("push") or {}).get("paths") or [])
    pr_paths = list((on_cfg.get("pull_request") or {}).get("paths") or [])
    assert push_paths, "Expected push.paths in .github/workflows/mobile-check.yml"
    assert push_paths == pr_paths, (
        "push.paths and pull_request.paths drifted in mobile-check.yml"
    )

    hook_text = (REPO_ROOT / "scripts" / "git_hooks" / "pre-push").read_text(
        encoding="utf-8"
    )
    block_match = re.search(
        r"if \[\[((?:(?!\]\]).)*)\]\];\s*then\s+needs_mobile_check=1\s+fi",
        hook_text,
        re.DOTALL,
    )
    assert block_match is not None, (
        "Could not locate `needs_mobile_check=1` condition block in scripts/git_hooks/pre-push"
    )
    mobile_check_patterns = {
        quoted or bare
        for quoted, bare in re.findall(
            r'==\s*(?:"([^"]+)"|([^\s\\]+))', block_match.group(1)
        )
    }
    expected_patterns = {
        wf_pat[:-1] if wf_pat.endswith("/**") else wf_pat for wf_pat in push_paths
    }
    assert mobile_check_patterns == expected_patterns, (
        "scripts/git_hooks/pre-push `needs_mobile_check=1` patterns drifted from "
        f"mobile-check.yml: hook={sorted(mobile_check_patterns)} "
        f"workflow={sorted(expected_patterns)}"
    )
