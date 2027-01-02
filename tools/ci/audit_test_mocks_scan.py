"""AST scanner helpers for ``tools.ci.audit_test_mocks``."""

from __future__ import annotations

import ast
import dataclasses
import re
import unicodedata

_PREFILTER_PATCH_OR_MOCK_RE = re.compile(r"\bpatch\b|\b(?:Magic|Async)?Mock\b")
_PREFILTER_MONKEYPATCH_RE = re.compile(r"\bmonkeypatch\b")
_PREFILTER_SETATTR_RE = re.compile(r"\bsetattr\b")
_LEAF_AST_TYPES = (
    ast.Name,
    ast.Constant,
    ast.expr_context,
    ast.operator,
    ast.unaryop,
    ast.cmpop,
    ast.boolop,
)
_SPECCED_KWARGS = frozenset({"autospec", "spec_set"})
_SPEC_KWARGS = frozenset({"spec", "spec_set"})
_DEFAULT_NAMES = frozenset({"DEFAULT"})
_DEFAULT_MOCK_ALIASES = frozenset({"mock"})
_MULTIPLE_META_KWARGS = frozenset(
    {"autospec", "spec", "spec_set", "create", "new_callable"}
)
_MOCK_FACTORY_NAMES = frozenset({"Mock", "MagicMock", "AsyncMock"})
_SYNC_METHODS = frozenset(
    {"wait", "is_set", "clear", "set", "acquire", "release", "notify", "notify_all"}
)
_SYNC_TARGET_RE = re.compile(
    r"(?:(?:^|_)(?i:event|lock|rlock|cond|condition|sem|semaphore|"
    r"boundedsemaphore|barrier)|[a-z](?:Event|Lock|RLock|Cond|Condition|"
    r"Sem|Semaphore|BoundedSemaphore|Barrier))$"
)
_SYNC_PATCH_HINT = (
    "avoid mocking synchronization primitives (race-prone under threads); "
    "drive a real threading.Event/Lock on a non-threaded instance"
)
_UNSPECCED_MOCK_HINT = (
    "missing spec; use unittest.mock.create_autospec(..., instance=True) "
    "(preferred for functions/classes — validates method signatures recursively), "
    "spec_set=/spec=, or types.SimpleNamespace(...) for plain data stubs"
)


@dataclasses.dataclass(frozen=True)
class MockFinding:
    """Single mock-hygiene violation discovered in a test file."""

    rel_posix: str
    lineno: int
    col: int
    kind: str
    detail: str


def _is_private_attr(name: str) -> bool:
    return (
        len(name) > 1
        and name.startswith("_")
        and not (name.startswith("__") and name.endswith("__"))
    )


def _str_constant(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _kwarg_node(call: ast.Call, name: str) -> ast.AST | None:
    for kw in call.keywords:
        if kw.arg == name:
            return kw.value
    return None


def _needs_ast_scan(source: str) -> bool:
    hay = source if source.isascii() else unicodedata.normalize("NFKC", source)
    if _PREFILTER_PATCH_OR_MOCK_RE.search(hay) is not None:
        return True
    return (
        _PREFILTER_MONKEYPATCH_RE.search(hay) is not None
        and _PREFILTER_SETATTR_RE.search(hay) is not None
    )


def _collect_aliases_and_calls(
    tree: ast.Module,
) -> tuple[frozenset[str], list[ast.Call]]:
    """Collect mock module aliases and ``ast.Call`` nodes in a single stack pass."""
    aliases = set(_DEFAULT_MOCK_ALIASES)
    calls: list[ast.Call] = []
    stack: list[ast.AST] = list(tree.body)
    append = stack.append
    pop = stack.pop
    call_append = calls.append
    while stack:
        node = pop()
        node_type = type(node)
        if node_type is ast.Call:
            call_append(node)  # type: ignore[arg-type]
        elif node_type is ast.Import:
            aliases.update(
                a.asname
                for a in node.names  # type: ignore[attr-defined]
                if a.name in ("unittest.mock", "mock") and a.asname
            )
            continue
        elif node_type is ast.ImportFrom:
            if node.module == "unittest":  # type: ignore[attr-defined]
                aliases.update(
                    a.asname
                    for a in node.names  # type: ignore[attr-defined]
                    if a.name == "mock" and a.asname
                )
            continue
        for val in node.__dict__.values():
            if type(val) is list:
                for item in val:
                    if isinstance(item, ast.AST) and not isinstance(
                        item, _LEAF_AST_TYPES
                    ):
                        append(item)
            elif isinstance(val, ast.AST) and not isinstance(val, _LEAF_AST_TYPES):
                append(val)
    return frozenset(aliases), calls


def _is_falsy_constant(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value in (False, None)


def _is_mock_module(node: ast.AST, aliases: frozenset[str]) -> bool:
    if isinstance(node, ast.Name) and node.id in aliases:
        return True
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "mock"
        and isinstance(node.value, ast.Name)
        and node.value.id == "unittest"
    )


def _is_patch_func(node: ast.AST, aliases: frozenset[str]) -> bool:
    """Return True for ``patch``, ``mock.patch``, or ``unittest.mock.patch``."""
    return (isinstance(node, ast.Name) and node.id == "patch") or (
        isinstance(node, ast.Attribute)
        and node.attr == "patch"
        and _is_mock_module(node.value, aliases)
    )


def _is_monkeypatch_setattr(node: ast.AST) -> bool:
    if not (isinstance(node, ast.Attribute) and node.attr == "setattr"):
        return False
    return (isinstance(node.value, ast.Name) and node.value.id == "monkeypatch") or (
        isinstance(node.value, ast.Attribute) and node.value.attr == "monkeypatch"
    )


def _is_mock_symbol(
    node: ast.AST, names: frozenset[str], aliases: frozenset[str]
) -> bool:
    if isinstance(node, ast.Name):
        return node.id in names
    return (
        isinstance(node, ast.Attribute)
        and node.attr in names
        and _is_mock_module(node.value, aliases)
    )


def _has_truthy_kwarg(call: ast.Call, names: frozenset[str]) -> bool:
    return any(
        kw.arg in names and not _is_falsy_constant(kw.value) for kw in call.keywords
    )


def _has_spec_arg(call: ast.Call) -> bool:
    if call.args and not _is_falsy_constant(call.args[0]):
        return True
    return _has_truthy_kwarg(call, _SPEC_KWARGS)


def _is_unspecced_mock_call(node: ast.AST, aliases: frozenset[str]) -> bool:
    return (
        isinstance(node, ast.Call)
        and _is_mock_symbol(node.func, _MOCK_FACTORY_NAMES, aliases)
        and not _has_spec_arg(node)
    )


def _patch_new_arg(call: ast.Call, pos_idx: int) -> ast.AST | None:
    return call.args[pos_idx] if len(call.args) > pos_idx else _kwarg_node(call, "new")


def _has_spec_or_replacement(
    call: ast.Call, pos_idx: int, aliases: frozenset[str]
) -> bool:
    new_node = _patch_new_arg(call, pos_idx)
    if new_node is not None:
        if _is_unspecced_mock_call(new_node, aliases):
            return False
        if not _is_mock_symbol(new_node, _DEFAULT_NAMES, aliases):
            return True
    elif (nc := _kwarg_node(call, "new_callable")) is not None and not _is_mock_symbol(
        nc, _MOCK_FACTORY_NAMES, aliases
    ):
        return True
    return _has_truthy_kwarg(call, _SPECCED_KWARGS)


def _sync_target_leaf(
    target_node: ast.AST | None, dotted_target: str | None
) -> str | None:
    if dotted_target is not None:
        if "." not in dotted_target:
            return None
        return dotted_target.rsplit(".", 1)[0].rsplit(".", 1)[-1]
    if (raw_target := _str_constant(target_node)) is not None:
        return raw_target.rsplit(".", 1)[-1]
    if isinstance(target_node, ast.Attribute):
        return target_node.attr
    if isinstance(target_node, ast.Name):
        return target_node.id
    return None


def _is_sync_primitive_patch(
    attr: str | None, target_node: ast.AST | None, dotted_target: str | None
) -> bool:
    if attr not in _SYNC_METHODS:
        return False
    leaf = _sync_target_leaf(target_node, dotted_target)
    return leaf is not None and _SYNC_TARGET_RE.search(leaf) is not None


def _extract_setattr_target(
    node: ast.Call,
) -> tuple[ast.AST | None, str | None, str | None, str]:
    target_node = node.args[0] if len(node.args) >= 1 else _kwarg_node(node, "target")
    name_node = node.args[1] if len(node.args) >= 2 else _kwarg_node(node, "name")
    value_node = node.args[2] if len(node.args) >= 3 else _kwarg_node(node, "value")
    if value_node is not None:
        raw_attr = _str_constant(name_node)
        return (
            target_node,
            None,
            raw_attr,
            f'monkeypatch.setattr(..., "{raw_attr}", ...)',
        )
    raw_target = _str_constant(target_node)
    if raw_target is not None and "." in raw_target:
        return (
            None,
            raw_target,
            raw_target.rsplit(".", 1)[-1],
            f'monkeypatch.setattr("{raw_target}", ...)',
        )
    kw_name = _kwarg_node(node, "name")
    if kw_name is not None:
        raw_attr = _str_constant(kw_name)
        return (
            target_node,
            None,
            raw_attr,
            f'monkeypatch.setattr(..., name="{raw_attr}")',
        )
    return None, None, None, ""


def _patch_findings(
    rel: str,
    node: ast.Call,
    attr: str | None,
    detail: str,
    pos_idx: int,
    aliases: frozenset[str],
    skip_mock_ids: set[int],
    *,
    target_node: ast.AST | None = None,
    dotted_target: str | None = None,
) -> list[MockFinding]:
    ln, col = node.lineno, node.col_offset
    out: list[MockFinding] = []
    if attr is not None and _is_private_attr(attr):
        out.append(MockFinding(rel, ln, col, "private_patches", detail))
    if _is_sync_primitive_patch(attr, target_node, dotted_target):
        out.append(
            MockFinding(
                rel, ln, col, "sync_primitive_patches", f"{detail} ({_SYNC_PATCH_HINT})"
            )
        )
    if not _has_spec_or_replacement(node, pos_idx, aliases):
        msg = f"{detail} missing autospec=True/spec_set=True"
        out.append(MockFinding(rel, ln, col, "unspecced_patches", msg))
        new_node = _patch_new_arg(node, pos_idx)
        if new_node is not None and _is_unspecced_mock_call(new_node, aliases):
            skip_mock_ids.add(id(new_node))
    return out


def scan_source(source: str, rel_posix: str) -> list[MockFinding]:
    """AST-scan Python test source text for mock-hygiene anti-patterns."""
    if not _needs_ast_scan(source):
        return []
    tree = ast.parse(source, filename=rel_posix)
    aliases, calls = _collect_aliases_and_calls(tree)
    findings: list[MockFinding] = []
    skip_mock_ids: set[int] = set()
    for node in calls:
        func, ln, col = node.func, node.lineno, node.col_offset
        if _is_monkeypatch_setattr(func):
            t_node, dotted, attr, detail = _extract_setattr_target(node)
            if attr is not None and _is_private_attr(attr):
                findings.append(
                    MockFinding(rel_posix, ln, col, "private_patches", detail)
                )
            if _is_sync_primitive_patch(attr, t_node, dotted):
                findings.append(
                    MockFinding(
                        rel_posix,
                        ln,
                        col,
                        "sync_primitive_patches",
                        f"{detail} ({_SYNC_PATCH_HINT})",
                    )
                )
        elif _is_patch_func(func, aliases):
            raw = _str_constant(
                node.args[0] if node.args else _kwarg_node(node, "target")
            )
            a = raw.rsplit(".", 1)[-1] if raw is not None else None
            d = f'patch("{raw or "<dynamic>"}")'
            findings.extend(
                _patch_findings(
                    rel_posix, node, a, d, 1, aliases, skip_mock_ids, dotted_target=raw
                )
            )
        elif isinstance(func, ast.Attribute) and _is_patch_func(func.value, aliases):
            t_node = node.args[0] if node.args else _kwarg_node(node, "target")
            if func.attr == "object":
                raw = _str_constant(
                    node.args[1]
                    if len(node.args) >= 2
                    else _kwarg_node(node, "attribute")
                )
                d = f'patch.object(..., "{raw or "<dynamic>"}")'
                findings.extend(
                    _patch_findings(
                        rel_posix,
                        node,
                        raw,
                        d,
                        2,
                        aliases,
                        skip_mock_ids,
                        target_node=t_node,
                    )
                )
            elif func.attr == "multiple":
                has_spec = _has_truthy_kwarg(node, _SPECCED_KWARGS)
                for kw in node.keywords:
                    if kw.arg is None or kw.arg in _MULTIPLE_META_KWARGS:
                        continue
                    d = f"patch.multiple(..., {kw.arg}=...)"
                    if _is_private_attr(kw.arg):
                        findings.append(
                            MockFinding(rel_posix, ln, col, "private_patches", d)
                        )
                    if _is_sync_primitive_patch(kw.arg, t_node, None):
                        findings.append(
                            MockFinding(
                                rel_posix,
                                ln,
                                col,
                                "sync_primitive_patches",
                                f"{d} ({_SYNC_PATCH_HINT})",
                            )
                        )
                    is_unspec = _is_unspecced_mock_call(kw.value, aliases)
                    if is_unspec or (
                        _is_mock_symbol(kw.value, _DEFAULT_NAMES, aliases)
                        and not has_spec
                    ):
                        if is_unspec:
                            skip_mock_ids.add(id(kw.value))
                        msg = f"{d} missing autospec=True/spec_set=True"
                        findings.append(
                            MockFinding(rel_posix, ln, col, "unspecced_patches", msg)
                        )
    for node in calls:
        if id(node) not in skip_mock_ids and _is_unspecced_mock_call(node, aliases):
            detail = f"{ast.unparse(node.func)}(...) {_UNSPECCED_MOCK_HINT}"
            findings.append(
                MockFinding(
                    rel_posix, node.lineno, node.col_offset, "unspecced_mocks", detail
                )
            )
    findings.sort(key=lambda f: (f.lineno, f.col, f.kind))
    return findings
