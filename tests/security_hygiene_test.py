from __future__ import annotations

import ast
import pathlib
import re
import re._parser as _re_parser

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
_RE_IDENT_RE = re.compile(r"\bre\b")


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
        source = path.read_text(encoding="utf-8")
        if "." not in source or (source.isascii() and not _RE_IDENT_RE.search(source)):
            continue
        rel = path.relative_to(_REPO_ROOT).as_posix()
        tree = ast.parse(source, filename=str(path))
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
