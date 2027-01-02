#!/usr/bin/env python3
"""AST ratchet blocking new private-helper and un-specced mocks in ``tests/``.

Scans ``tests/**/*_test.py`` and ``tests/**/test_*.py`` for:
  1. ``private_patches``: ``monkeypatch.setattr`` (2- or 3-arg) or
     ``mock.patch`` / ``patch.object`` targeting an attribute starting with
     ``_`` (excluding dunder ``__...__``).
  2. ``unspecced_patches``: ``mock.patch`` / ``patch.object`` lacking
     ``autospec=True`` or ``spec_set=True`` (when not using positional ``new``,
     ``new=``, or ``new_callable=`` constant replacement).
  3. ``unspecced_mocks``: bare or module-qualified ``Mock()`` / ``MagicMock()`` /
     ``AsyncMock()`` calls with no positional ``spec`` argument and neither
     ``spec=`` nor ``spec_set=`` keyword argument.

Strict ratchet rules against ``configs/ci/mock_hygiene_baseline.json``:
  - Files NOT in the baseline must have 0 findings across all tracked kinds.
  - Files IN the baseline must have counts <= their baseline values.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import json
import os
import pathlib
import re
import sys
import unicodedata

REPO = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_BASELINE_REL = pathlib.PurePosixPath("configs/ci/mock_hygiene_baseline.json")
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


@dataclasses.dataclass(frozen=True)
class FileMockCounts:
    """Per-file counts for tracked mock-hygiene anti-patterns."""

    private_patches: int = 0
    unspecced_patches: int = 0
    unspecced_mocks: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "private_patches": self.private_patches,
            "unspecced_patches": self.unspecced_patches,
            "unspecced_mocks": self.unspecced_mocks,
        }

    @property
    def as_tuple(self) -> tuple[int, int, int]:
        return (self.private_patches, self.unspecced_patches, self.unspecced_mocks)

    @property
    def total(self) -> int:
        return sum(self.as_tuple)


@dataclasses.dataclass(frozen=True)
class RatchetResult:
    """Outcome of comparing scanned test files against a ratchet baseline."""

    total_files: int
    scanned_files: int
    counts_by_file: dict[str, FileMockCounts]
    findings_by_file: dict[str, list[MockFinding]]
    regressions: list[str]
    improvements: list[str]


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


def _extract_setattr_target(node: ast.Call) -> tuple[str | None, str]:
    target_node = node.args[0] if len(node.args) >= 1 else _kwarg_node(node, "target")
    name_node = node.args[1] if len(node.args) >= 2 else _kwarg_node(node, "name")
    value_node = node.args[2] if len(node.args) >= 3 else _kwarg_node(node, "value")
    if value_node is not None:
        raw_attr = _str_constant(name_node)
        return raw_attr, f'monkeypatch.setattr(..., "{raw_attr}", ...)'
    raw_target = _str_constant(target_node)
    if raw_target is not None and "." in raw_target:
        return raw_target.rsplit(".", 1)[
            -1
        ], f'monkeypatch.setattr("{raw_target}", ...)'
    kw_name = _kwarg_node(node, "name")
    if kw_name is not None:
        raw_attr = _str_constant(kw_name)
        return raw_attr, f'monkeypatch.setattr(..., name="{raw_attr}")'
    return None, ""


def _patch_findings(
    rel: str,
    node: ast.Call,
    attr: str | None,
    detail: str,
    pos_idx: int,
    aliases: frozenset[str],
    skip_mock_ids: set[int],
) -> list[MockFinding]:
    ln, col = node.lineno, node.col_offset
    out: list[MockFinding] = []
    if attr is not None and _is_private_attr(attr):
        out.append(MockFinding(rel, ln, col, "private_patches", detail))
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
            attr, detail = _extract_setattr_target(node)
            if attr is not None and _is_private_attr(attr):
                findings.append(
                    MockFinding(rel_posix, ln, col, "private_patches", detail)
                )
        elif _is_patch_func(func, aliases):
            raw = _str_constant(
                node.args[0] if node.args else _kwarg_node(node, "target")
            )
            a = raw.rsplit(".", 1)[-1] if raw is not None else None
            d = f'patch("{raw or "<dynamic>"}")'
            findings.extend(
                _patch_findings(rel_posix, node, a, d, 1, aliases, skip_mock_ids)
            )
        elif isinstance(func, ast.Attribute) and _is_patch_func(func.value, aliases):
            if func.attr == "object":
                raw = _str_constant(
                    node.args[1]
                    if len(node.args) >= 2
                    else _kwarg_node(node, "attribute")
                )
                d = f'patch.object(..., "{raw or "<dynamic>"}")'
                findings.extend(
                    _patch_findings(rel_posix, node, raw, d, 2, aliases, skip_mock_ids)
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


def iter_test_files(repo_root: pathlib.Path) -> list[pathlib.Path]:
    """Return sorted ``tests/**/*_test.py`` and ``tests/**/test_*.py`` paths."""
    tests_dir = repo_root / "tests"
    if not tests_dir.is_dir():
        return []
    found: list[pathlib.Path] = []
    for root, _, filenames in os.walk(tests_dir):
        root_path = pathlib.Path(root)
        for name in filenames:
            if name.endswith("_test.py") or (
                name.startswith("test_") and name.endswith(".py")
            ):
                candidate = root_path / name
                if candidate.is_file():
                    found.append(candidate)
    found.sort()
    return found


def load_baseline(baseline_path: pathlib.Path) -> dict[str, FileMockCounts]:
    """Load per-file ratchet baseline counts from JSON."""
    if not baseline_path.is_file():
        return {}
    raw = json.loads(baseline_path.read_text(encoding="utf-8"))
    files_raw = raw.get("files", {}) if isinstance(raw, dict) else {}
    baseline: dict[str, FileMockCounts] = {}
    for rel, entry in files_raw.items():
        if not isinstance(entry, dict):
            continue
        baseline[str(rel)] = FileMockCounts(
            private_patches=int(entry.get("private_patches", 0)),
            unspecced_patches=int(entry.get("unspecced_patches", 0)),
            unspecced_mocks=int(entry.get("unspecced_mocks", 0)),
        )
    return baseline


def write_baseline(
    baseline_path: pathlib.Path, counts_by_file: dict[str, FileMockCounts]
) -> None:
    """Write deterministic compact JSON ratchet baseline (one line per file)."""
    baseline_path.parent.mkdir(parents=True, exist_ok=True)
    entries = [
        f"    {json.dumps(rel)}: {json.dumps(counts_by_file[rel].as_dict())}"
        for rel in sorted(counts_by_file)
        if counts_by_file[rel].total > 0
    ]
    if entries:
        body = '{\n  "version": 1,\n  "files": {\n' + ",\n".join(entries) + "\n  }\n}\n"
    else:
        body = '{\n  "version": 1,\n  "files": {}\n}\n'
    baseline_path.write_text(body, encoding="utf-8")


def audit_repo(
    repo_root: pathlib.Path,
    baseline: dict[str, FileMockCounts],
) -> RatchetResult:
    """Scan all test files in ``repo_root`` and compare against ``baseline``."""
    test_files = iter_test_files(repo_root)
    counts_by_file: dict[str, FileMockCounts] = {}
    findings_by_file: dict[str, list[MockFinding]] = {}
    scanned_files = 0

    for path in test_files:
        rel = path.relative_to(repo_root).as_posix()
        source = path.read_text(encoding="utf-8")
        if not _needs_ast_scan(source):
            continue
        scanned_files += 1
        findings = scan_source(source, rel)
        if findings:
            priv = sum(1 for f in findings if f.kind == "private_patches")
            unspec = sum(1 for f in findings if f.kind == "unspecced_patches")
            unspec_mock = sum(1 for f in findings if f.kind == "unspecced_mocks")
            counts_by_file[rel] = FileMockCounts(
                private_patches=priv,
                unspecced_patches=unspec,
                unspecced_mocks=unspec_mock,
            )
            findings_by_file[rel] = findings

    all_keys = sorted(set(counts_by_file) | set(baseline))
    regressions: list[str] = []
    improvements: list[str] = []
    for rel in all_keys:
        cur = counts_by_file.get(rel, FileMockCounts())
        base = baseline.get(rel, FileMockCounts())
        if any(c > b for c, b in zip(cur.as_tuple, base.as_tuple, strict=True)):
            regressions.append(rel)
        elif any(c < b for c, b in zip(cur.as_tuple, base.as_tuple, strict=True)):
            improvements.append(rel)

    return RatchetResult(
        total_files=len(test_files),
        scanned_files=scanned_files,
        counts_by_file=counts_by_file,
        findings_by_file=findings_by_file,
        regressions=regressions,
        improvements=improvements,
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Enforce mock-hygiene AST ratchet across tests/**/*_test.py."
    )
    parser.add_argument(
        "--repo-root",
        default=str(REPO),
        help="Repository root directory (default: current repo).",
    )
    parser.add_argument(
        "--baseline",
        default=None,
        help=f"Ratchet baseline JSON path (default: <repo>/{DEFAULT_BASELINE_REL}).",
    )
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="Write updated baseline JSON (refuses increases unless --allow-increase).",
    )
    parser.add_argument(
        "--allow-increase",
        action="store_true",
        help="Allow --update-baseline to initialize or increase counts.",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="Print top legacy files by total findings.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run mock-hygiene AST ratchet CLI."""
    args = _parse_args(argv)
    repo_root = pathlib.Path(args.repo_root).resolve()
    baseline_path = (
        pathlib.Path(args.baseline).resolve()
        if args.baseline
        else repo_root / DEFAULT_BASELINE_REL
    )
    baseline_exists = baseline_path.is_file()
    baseline = load_baseline(baseline_path) if baseline_exists else {}
    result = audit_repo(repo_root, baseline)

    total_priv = sum(c.private_patches for c in result.counts_by_file.values())
    total_unspec = sum(c.unspecced_patches for c in result.counts_by_file.values())
    total_unspec_mocks = sum(c.unspecced_mocks for c in result.counts_by_file.values())

    if args.update_baseline:
        if baseline_exists and result.regressions and not args.allow_increase:
            print(
                "[MOCK-HYGIENE] Refusing to ratchet baseline UP for: "
                + ", ".join(result.regressions),
                file=sys.stderr,
            )
            return 1
        write_baseline(baseline_path, result.counts_by_file)
        print(
            f"Updated {baseline_path} ({len(result.counts_by_file)} files, "
            f"private={total_priv}, unspecced={total_unspec}, "
            f"unspecced_mocks={total_unspec_mocks})."
        )
        return 0

    print(
        f"Checked {result.total_files} test files ({result.scanned_files} AST-parsed): "
        f"private={total_priv}, unspecced={total_unspec}, "
        f"unspecced_mocks={total_unspec_mocks} across "
        f"{len(result.counts_by_file)} legacy files."
    )

    if args.report and result.counts_by_file:
        ranked = sorted(
            result.counts_by_file.items(),
            key=lambda kv: (-kv[1].total, kv[0]),
        )[:15]
        print("\nTop legacy mock-hygiene files:")
        for rel, counts in ranked:
            print(
                f"  {rel}: private={counts.private_patches}, "
                f"unspecced={counts.unspecced_patches}, "
                f"unspecced_mocks={counts.unspecced_mocks}"
            )

    if result.improvements:
        print(
            f"[INFO] Mock-hygiene improved in {len(result.improvements)} file(s); "
            "run `python scripts/audit_test_mocks.py --update-baseline` to ratchet down."
        )

    if result.regressions:
        print("\n[MOCK-HYGIENE REGRESSION]", file=sys.stderr)
        for rel in result.regressions:
            cur = result.counts_by_file.get(rel, FileMockCounts())
            base = baseline.get(rel, FileMockCounts())
            print(
                f"  {rel}: private {base.private_patches}->{cur.private_patches}, "
                f"unspecced {base.unspecced_patches}->{cur.unspecced_patches}, "
                f"unspecced_mocks {base.unspecced_mocks}->{cur.unspecced_mocks}",
                file=sys.stderr,
            )
            for finding in result.findings_by_file.get(rel, []):
                print(
                    f"    {finding.rel_posix}:{finding.lineno}: "
                    f"[{finding.kind}] {finding.detail}",
                    file=sys.stderr,
                )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
