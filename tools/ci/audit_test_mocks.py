#!/usr/bin/env python3
"""AST ratchet blocking private-helper, un-specced, and sync-primitive mocks.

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
  4. ``sync_primitive_patches``: ``patch`` / ``patch.object`` / ``patch.multiple``
     / ``monkeypatch.setattr`` targeting synchronization primitive methods
     (``wait``, ``is_set``, ``clear``, ``set``, ``acquire``, ``release``,
     ``notify``, ``notify_all``) on event/lock/condition/semaphore/barrier targets.

Strict ratchet rules against ``configs/ci/mock_hygiene_baseline.json``:
  - Files NOT in the baseline must have 0 findings across all tracked kinds.
  - Files IN the baseline must have counts <= their baseline values.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]


def _ensure_repo_on_path(repo_root: pathlib.Path) -> None:
    """Ensure ``repo_root`` is on ``sys.path`` for direct script invocation."""
    repo_str = str(repo_root)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)


_ensure_repo_on_path(REPO)

from tools.ci.audit_test_mocks_scan import (  # noqa: E402
    MockFinding,
    _needs_ast_scan,
    scan_source,
)

DEFAULT_BASELINE_REL = pathlib.PurePosixPath("configs/ci/mock_hygiene_baseline.json")

__all__ = [
    "DEFAULT_BASELINE_REL",
    "REPO",
    "FileMockCounts",
    "MockFinding",
    "RatchetResult",
    "audit_repo",
    "iter_test_files",
    "load_baseline",
    "main",
    "scan_source",
    "write_baseline",
]


@dataclasses.dataclass(frozen=True)
class FileMockCounts:
    """Per-file counts for tracked mock-hygiene anti-patterns."""

    private_patches: int = 0
    unspecced_patches: int = 0
    unspecced_mocks: int = 0
    sync_primitive_patches: int = 0

    def as_dict(self) -> dict[str, int]:
        out = {
            "private_patches": self.private_patches,
            "unspecced_patches": self.unspecced_patches,
            "unspecced_mocks": self.unspecced_mocks,
        }
        if self.sync_primitive_patches:
            out["sync_primitive_patches"] = self.sync_primitive_patches
        return out

    @property
    def as_tuple(self) -> tuple[int, int, int, int]:
        return (
            self.private_patches,
            self.unspecced_patches,
            self.unspecced_mocks,
            self.sync_primitive_patches,
        )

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
            sync_primitive_patches=int(entry.get("sync_primitive_patches", 0)),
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
            sync_p = sum(1 for f in findings if f.kind == "sync_primitive_patches")
            counts_by_file[rel] = FileMockCounts(
                private_patches=priv,
                unspecced_patches=unspec,
                unspecced_mocks=unspec_mock,
                sync_primitive_patches=sync_p,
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
    total_sync = sum(c.sync_primitive_patches for c in result.counts_by_file.values())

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
            f"unspecced_mocks={total_unspec_mocks}, sync_primitive={total_sync})."
        )
        return 0

    print(
        f"Checked {result.total_files} test files ({result.scanned_files} AST-parsed): "
        f"private={total_priv}, unspecced={total_unspec}, "
        f"unspecced_mocks={total_unspec_mocks}, sync_primitive={total_sync} across "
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
                f"unspecced_mocks={counts.unspecced_mocks}, "
                f"sync_primitive={counts.sync_primitive_patches}"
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
                f"unspecced_mocks {base.unspecced_mocks}->{cur.unspecced_mocks}, "
                f"sync_primitive {base.sync_primitive_patches}->"
                f"{cur.sync_primitive_patches}",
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
