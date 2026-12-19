#!/usr/bin/env python3
"""AST ratchet blocking new private-helper and un-specced mocks in ``tests/``.

Scans ``tests/**/*_test.py`` for:
  1. ``private_patches``: ``monkeypatch.setattr`` (2- or 3-arg) or
     ``mock.patch`` / ``patch.object`` targeting an attribute starting with
     ``_`` (excluding dunder ``__...__``).
  2. ``unspecced_patches``: ``mock.patch`` / ``patch.object`` lacking
     ``autospec=True`` or ``spec_set=True`` (when not using positional ``new``,
     ``new=``, or ``new_callable=`` constant replacement).

Strict ratchet rules against ``configs/ci/mock_hygiene_baseline.json``:
  - Files NOT in the baseline must have 0 private and 0 un-specced patches.
  - Files IN the baseline must have counts <= their baseline values.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import json
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_BASELINE_REL = pathlib.PurePosixPath("configs/ci/mock_hygiene_baseline.json")
_PREFILTER_TOKENS = ("patch", "setattr")
_SPECCED_KWARGS = frozenset({"autospec", "spec_set"})
_SPEC_KWARGS = frozenset({"spec", "spec_set"})
_DEFAULT_NAMES = frozenset({"DEFAULT"})
_MULTIPLE_META_KWARGS = frozenset(
    {"autospec", "spec", "spec_set", "create", "new_callable"}
)
_MOCK_FACTORY_NAMES = frozenset({"Mock", "MagicMock", "AsyncMock"})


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

    def as_dict(self) -> dict[str, int]:
        return {
            "private_patches": self.private_patches,
            "unspecced_patches": self.unspecced_patches,
        }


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


def _is_patch_func(node: ast.AST) -> bool:
    """Return True for ``patch``, ``mock.patch``, or ``unittest.mock.patch``."""
    return (isinstance(node, ast.Name) and node.id == "patch") or (
        isinstance(node, ast.Attribute)
        and node.attr == "patch"
        and _is_mock_module(node.value)
    )


def _is_monkeypatch_setattr(node: ast.AST) -> bool:
    if not (isinstance(node, ast.Attribute) and node.attr == "setattr"):
        return False
    if isinstance(node.value, ast.Name) and node.value.id == "monkeypatch":
        return True
    return isinstance(node.value, ast.Attribute) and node.value.attr == "monkeypatch"


def _is_mock_module(node: ast.AST) -> bool:
    if isinstance(node, ast.Name) and node.id == "mock":
        return True
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "mock"
        and isinstance(node.value, ast.Name)
        and node.value.id == "unittest"
    )


def _is_mock_symbol(node: ast.AST, names: frozenset[str]) -> bool:
    if isinstance(node, ast.Name):
        return node.id in names
    return (
        isinstance(node, ast.Attribute)
        and node.attr in names
        and _is_mock_module(node.value)
    )


def _has_truthy_kwarg(call: ast.Call, names: frozenset[str]) -> bool:
    return any(
        kw.arg in names
        and not (isinstance(kw.value, ast.Constant) and kw.value.value in (False, None))
        for kw in call.keywords
    )


def _is_unspecced_mock_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and _is_mock_symbol(node.func, _MOCK_FACTORY_NAMES)
        and not _has_truthy_kwarg(node, _SPEC_KWARGS)
    )


def _has_spec_or_replacement(call: ast.Call, *, positional_new_idx: int) -> bool:
    new_node = (
        call.args[positional_new_idx]
        if len(call.args) > positional_new_idx
        else _kwarg_node(call, "new")
    )
    if new_node is not None:
        if _is_unspecced_mock_call(new_node):
            return False
        if not _is_mock_symbol(new_node, _DEFAULT_NAMES):
            return True
    elif (nc_node := _kwarg_node(call, "new_callable")) is not None and (
        not _is_mock_symbol(nc_node, _MOCK_FACTORY_NAMES)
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
    rel: str, node: ast.Call, *, attr: str | None, detail: str, pos_idx: int
) -> list[MockFinding]:
    ln, col = node.lineno, node.col_offset
    out: list[MockFinding] = []
    if attr is not None and _is_private_attr(attr):
        out.append(MockFinding(rel, ln, col, "private_patches", detail))
    if not _has_spec_or_replacement(node, positional_new_idx=pos_idx):
        msg = f"{detail} missing autospec=True/spec_set=True"
        out.append(MockFinding(rel, ln, col, "unspecced_patches", msg))
    return out


def scan_source(source: str, rel_posix: str) -> list[MockFinding]:
    """AST-scan Python test source text for mock-hygiene anti-patterns."""
    if not any(tok in source for tok in _PREFILTER_TOKENS):
        return []
    findings: list[MockFinding] = []
    for node in ast.walk(ast.parse(source, filename=rel_posix)):
        if not isinstance(node, ast.Call):
            continue
        func, ln, col = node.func, node.lineno, node.col_offset
        if _is_monkeypatch_setattr(func):
            attr, detail = _extract_setattr_target(node)
            if attr is not None and _is_private_attr(attr):
                findings.append(
                    MockFinding(rel_posix, ln, col, "private_patches", detail)
                )
        elif _is_patch_func(func):
            raw = (
                _str_constant(node.args[0])
                if node.args
                else _str_constant(_kwarg_node(node, "target"))
            )
            a = raw.rsplit(".", 1)[-1] if raw is not None else None
            d = f'patch("{raw or "<dynamic>"}")'
            findings.extend(
                _patch_findings(rel_posix, node, attr=a, detail=d, pos_idx=1)
            )
        elif isinstance(func, ast.Attribute) and _is_patch_func(func.value):
            if func.attr == "object":
                raw = (
                    _str_constant(node.args[1])
                    if len(node.args) >= 2
                    else _str_constant(_kwarg_node(node, "attribute"))
                )
                d = f'patch.object(..., "{raw or "<dynamic>"}")'
                findings.extend(
                    _patch_findings(rel_posix, node, attr=raw, detail=d, pos_idx=2)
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
                    if _is_unspecced_mock_call(kw.value) or (
                        _is_mock_symbol(kw.value, _DEFAULT_NAMES) and not has_spec
                    ):
                        findings.append(
                            MockFinding(
                                rel_posix,
                                ln,
                                col,
                                "unspecced_patches",
                                f"{d} missing autospec=True/spec_set=True",
                            )
                        )
    findings.sort(key=lambda f: (f.lineno, f.col, f.kind))
    return findings


def iter_test_files(repo_root: pathlib.Path) -> list[pathlib.Path]:
    """Return sorted ``tests/**/*_test.py`` and ``tests/**/test_*.py`` paths."""
    tests_dir = repo_root / "tests"
    if not tests_dir.is_dir():
        return []
    return sorted(
        {
            p
            for pat in ("*_test.py", "test_*.py")
            for p in tests_dir.rglob(pat)
            if p.is_file()
        }
    )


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
        if counts_by_file[rel].private_patches > 0
        or counts_by_file[rel].unspecced_patches > 0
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
        if any(tok in source for tok in _PREFILTER_TOKENS):
            scanned_files += 1
        findings = scan_source(source, rel)
        if findings:
            priv = sum(1 for f in findings if f.kind == "private_patches")
            unspec = sum(1 for f in findings if f.kind == "unspecced_patches")
            counts_by_file[rel] = FileMockCounts(
                private_patches=priv, unspecced_patches=unspec
            )
            findings_by_file[rel] = findings

    all_keys = sorted(set(counts_by_file) | set(baseline))
    regressions: list[str] = []
    improvements: list[str] = []
    for rel in all_keys:
        cur = counts_by_file.get(rel, FileMockCounts())
        base = baseline.get(rel, FileMockCounts())
        if (
            cur.private_patches > base.private_patches
            or cur.unspecced_patches > base.unspecced_patches
        ):
            regressions.append(rel)
        elif (
            cur.private_patches < base.private_patches
            or cur.unspecced_patches < base.unspecced_patches
        ):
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
            f"private={total_priv}, unspecced={total_unspec})."
        )
        return 0

    print(
        f"Checked {result.total_files} test files ({result.scanned_files} AST-parsed): "
        f"private={total_priv}, unspecced={total_unspec} across "
        f"{len(result.counts_by_file)} legacy files."
    )

    if args.report and result.counts_by_file:
        ranked = sorted(
            result.counts_by_file.items(),
            key=lambda kv: (-(kv[1].private_patches + kv[1].unspecced_patches), kv[0]),
        )[:15]
        print("\nTop legacy mock-hygiene files:")
        for rel, counts in ranked:
            print(
                f"  {rel}: private={counts.private_patches}, "
                f"unspecced={counts.unspecced_patches}"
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
                f"unspecced {base.unspecced_patches}->{cur.unspecced_patches}",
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
