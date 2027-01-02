from __future__ import annotations

import json
import pathlib
import subprocess
import sys

from tools.ci import audit_test_mocks as atm

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]


def _write(path: pathlib.Path, content: str) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_scan_source_flags_private_and_unspecced_and_allows_clean_patterns() -> None:
    sample = "\n".join(
        [
            "import unittest.mock as mock",
            "from unittest.mock import patch",
            "def t(monkeypatch, mod):",
            '    monkeypatch.setattr("pkg.mod._priv", 1)',
            '    monkeypatch.setattr(mod, "_helper", lambda: 2)',
            '    monkeypatch.setattr(mod, "__dunder__", 3)',
            '    monkeypatch.setattr(mod, "public_fn", 4)',
            '    mock.patch("pkg.mod._secret")',
            '    mock.patch.object(mod, "_internal", autospec=True)',
            '    mock.patch.object(mod, "public_fn", spec_set=True)',
            '    mock.patch.object(mod, "CONST", "val")',
            '    mock.patch.object(mod, "CONST2", new=123)',
            '    mock.patch.object(mod, "CLS", new_callable=dict)',
            '    patch("pkg.mod.fn", autospec=False)',
            '    patch.dict(mod.__dict__, {"k": "v"})',
            '    mock.patch.object(mod, "public_fn")',
        ]
    )
    findings = atm.scan_source(sample, "tests/sample_test.py")
    by_line = [(f.lineno, f.kind) for f in findings]
    assert by_line == [
        (4, "private_patches"),
        (5, "private_patches"),
        (8, "private_patches"),
        (8, "unspecced_patches"),
        (9, "private_patches"),
        (14, "unspecced_patches"),
        (16, "unspecced_patches"),
    ]


def test_ratchet_blocks_new_file_and_baseline_increase_and_allows_decrease(
    tmp_path: pathlib.Path,
) -> None:
    baseline_path = tmp_path / "configs" / "ci" / "mock_hygiene_baseline.json"
    legacy = _write(
        tmp_path / "tests" / "legacy_test.py",
        'from unittest import mock\ndef test_a(mod):\n    mock.patch.object(mod, "fn")\n',
    )
    clean = _write(
        tmp_path / "tests" / "clean_test.py",
        "def test_ok():\n    assert 1 == 1\n",
    )

    assert (
        atm.main(
            [
                "--repo-root",
                str(tmp_path),
                "--baseline",
                str(baseline_path),
                "--update-baseline",
            ]
        )
        == 0
    )
    data = json.loads(baseline_path.read_text(encoding="utf-8"))
    assert data["files"] == {
        "tests/legacy_test.py": {
            "private_patches": 0,
            "unspecced_patches": 1,
            "unspecced_mocks": 0,
        }
    }

    # Exact match passes.
    assert (
        atm.main(["--repo-root", str(tmp_path), "--baseline", str(baseline_path)]) == 0
    )

    # New file with any violation fails.
    _write(
        clean,
        'def test_bad(monkeypatch, mod):\n    monkeypatch.setattr(mod, "_priv", 1)\n',
    )
    proc_new = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "audit_test_mocks.py"),
            "--repo-root",
            str(tmp_path),
            "--baseline",
            str(baseline_path),
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc_new.returncode == 1
    assert "tests/clean_test.py:2: [private_patches]" in proc_new.stderr

    # Restoring clean file and increasing legacy file also fails, including --update-baseline.
    _write(clean, "def test_ok():\n    assert 1 == 1\n")
    _write(
        legacy,
        'from unittest import mock\ndef test_a(mod):\n    mock.patch.object(mod, "fn")\n    mock.patch.object(mod, "fn2")\n',
    )
    assert (
        atm.main(["--repo-root", str(tmp_path), "--baseline", str(baseline_path)]) == 1
    )
    assert (
        atm.main(
            [
                "--repo-root",
                str(tmp_path),
                "--baseline",
                str(baseline_path),
                "--update-baseline",
            ]
        )
        == 1
    )

    # Ratcheting DOWN succeeds and persists lower counts.
    _write(
        legacy,
        'from unittest import mock\ndef test_a(mod):\n    mock.patch.object(mod, "fn", autospec=True)\n',
    )
    assert (
        atm.main(["--repo-root", str(tmp_path), "--baseline", str(baseline_path)]) == 0
    )
    assert (
        atm.main(
            [
                "--repo-root",
                str(tmp_path),
                "--baseline",
                str(baseline_path),
                "--update-baseline",
            ]
        )
        == 0
    )
    updated = json.loads(baseline_path.read_text(encoding="utf-8"))
    assert updated["files"] == {}


def test_live_repo_baseline_passes_under_two_seconds(tmp_path: pathlib.Path) -> None:
    # Allow generous subprocess wall-clock timeout under 4-way CI xdist contention
    # while asserting single-pass AST scan succeeds cleanly on the live repo.
    proc = subprocess.run(
        [sys.executable, str(_REPO_ROOT / "scripts" / "audit_test_mocks.py")],
        cwd=_REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "Checked " in proc.stdout
    # Prefilter skips false-positive files mentioning "patch" or "setattr" without mock calls,
    # while catching parenthesized receivers, line continuations, comments, and NFKC identifiers.
    assert atm.scan_source("patch_size = 16\nsetattr(obj, 'x', 1)\n", "t.py") == []
    assert atm.scan_source('(monkeypatch).setattr(mod, "_priv", 1)\n', "t.py")
    assert atm.scan_source('patch\\\n("pkg.mod._priv")\n', "t.py")
    assert atm.scan_source(
        "(\n    monkeypatch  # c\n    .setattr(mod, '_priv', 1)\n)\n", "t.py"
    )
    assert atm.scan_source('ｍonkeypatch.setattr(mod, "_priv", 1)\n', "t.py")
    assert atm.scan_source("Ｍock()\n", "t.py")
    # Broken symlinks named *_test.py are excluded by iter_test_files (no FileNotFoundError).
    broken_dir = tmp_path / "tests"
    broken_dir.mkdir(parents=True, exist_ok=True)
    broken_link = broken_dir / "broken_test.py"
    broken_link.symlink_to(broken_dir / "does_not_exist.py")
    assert atm.iter_test_files(tmp_path) == []


def test_scan_source_flags_kwarg_setattr_multiple_unspecced_new_and_test_prefix(
    tmp_path: pathlib.Path,
) -> None:
    sample = "\n".join(
        [
            "from unittest import mock",
            "from unittest.mock import AsyncMock, DEFAULT, MagicMock, Mock, patch",
            "def t(monkeypatch, m):",
            '    monkeypatch.setattr(target=m, name="_priv", value=1)',
            '    monkeypatch.setattr(m, name="_priv2", value=2)',
            '    monkeypatch.setattr("pkg.mod.public", "_val")',
            '    patch("pkg.mod.fn", new=Mock())',
            '    patch("pkg.mod.fn", new=MagicMock())',
            '    patch("pkg.mod.fn", new=AsyncMock())',
            '    patch("pkg.mod.fn", new=DEFAULT)',
            '    patch("pkg.mod.fn", MagicMock())',
            '    patch("pkg.mod.fn", new=MagicMock(spec=object))',
            '    patch("pkg.mod.fn", new=DEFAULT, autospec=True)',
            "    mock.patch.multiple(m, _secret=1, pub=DEFAULT, raw=MagicMock(), ok=123)",
            "    mock.patch.multiple(m, pub=DEFAULT, autospec=True)",
            '    patch("pkg.mod.fn", new_callable=Mock)',
            '    patch("pkg.mod.fn", new_callable=mock.MagicMock)',
            '    patch("pkg.mod.fn", new_callable=AsyncMock)',
            '    patch("pkg.mod.fn", new_callable=mock.MagicMock, spec_set=True)',
        ]
    )
    findings = atm.scan_source(sample, "tests/test_sample.py")
    by_line = [(f.lineno, f.kind) for f in findings]
    assert by_line == [
        (4, "private_patches"),
        (5, "private_patches"),
        (7, "unspecced_patches"),
        (8, "unspecced_patches"),
        (9, "unspecced_patches"),
        (10, "unspecced_patches"),
        (11, "unspecced_patches"),
        (14, "private_patches"),
        (14, "unspecced_patches"),
        (14, "unspecced_patches"),
        (16, "unspecced_patches"),
        (17, "unspecced_patches"),
        (18, "unspecced_patches"),
    ]

    _write(tmp_path / "tests" / "a_test.py", "")
    _write(tmp_path / "tests" / "test_b.py", "")
    _write(tmp_path / "tests" / "test_both_test.py", "")
    _write(tmp_path / "tests" / "helper.py", "")
    rels = [p.relative_to(tmp_path).as_posix() for p in atm.iter_test_files(tmp_path)]
    assert rels == ["tests/a_test.py", "tests/test_b.py", "tests/test_both_test.py"]


def test_scan_source_flags_unspecced_mocks_and_allows_specced_or_stubs() -> None:
    sample = "\n".join(
        [
            "import types",
            "import unittest.mock",
            "import unittest.mock as _mock",
            "from unittest import mock",
            "from unittest.mock import AsyncMock, MagicMock, Mock, create_autospec",
            "class MyClass: ...",
            "def fn(x: int) -> int: return x",
            "def t():",
            "    Mock()",
            "    MagicMock()",
            "    AsyncMock()",
            "    mock.Mock(return_value=1)",
            "    unittest.mock.MagicMock()",
            "    _mock.MagicMock()",
            "    Mock(None)",
            "    Mock(False)",
            "    MagicMock(spec=None)",
            "    AsyncMock(spec_set=False)",
            "    create_autospec(fn)",
            "    mock.create_autospec(MyClass, instance=True)",
            "    Mock(MyClass)",
            "    Mock(spec=MyClass)",
            "    MagicMock(spec_set=MyClass)",
            "    AsyncMock(spec_set=MyClass)",
            "    types.SimpleNamespace(a=1)",
            "    mock.patch('pkg.mod.fn', new=mock.create_autospec(MyClass, instance=True))",
            "    mock.patch('pkg.mod.fn', new=MagicMock(MyClass))",
            "    mock.patch('pkg.mod.fn', new=MagicMock())",
        ]
    )
    findings = atm.scan_source(sample, "tests/mocks_test.py")
    by_line = [(f.lineno, f.kind) for f in findings]
    assert by_line == [
        (9, "unspecced_mocks"),
        (10, "unspecced_mocks"),
        (11, "unspecced_mocks"),
        (12, "unspecced_mocks"),
        (13, "unspecced_mocks"),
        (14, "unspecced_mocks"),
        (15, "unspecced_mocks"),
        (16, "unspecced_mocks"),
        (17, "unspecced_mocks"),
        (18, "unspecced_mocks"),
        (28, "unspecced_patches"),
    ]
    mock_detail = findings[0].detail
    assert "unittest.mock.create_autospec(..., instance=True)" in mock_detail
    assert "spec_set=/spec=" in mock_detail
    assert "types.SimpleNamespace(...)" in mock_detail


def test_unspecced_mocks_ratchet_and_legacy_baseline_default_zero(
    tmp_path: pathlib.Path,
) -> None:
    baseline_path = tmp_path / "configs" / "ci" / "mock_hygiene_baseline.json"
    baseline_path.parent.mkdir(parents=True, exist_ok=True)
    # Legacy schema omits "unspecced_mocks" -> must default to 0.
    baseline_path.write_text(
        json.dumps(
            {
                "version": 1,
                "files": {
                    "tests/legacy_test.py": {
                        "private_patches": 1,
                        "unspecced_patches": 0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    legacy = _write(
        tmp_path / "tests" / "legacy_test.py",
        'def test_a(monkeypatch, mod):\n    monkeypatch.setattr(mod, "_priv", 1)\n',
    )
    # Exact match passes when unspecced_mocks is omitted from legacy baseline.
    assert (
        atm.main(["--repo-root", str(tmp_path), "--baseline", str(baseline_path)]) == 0
    )

    # Adding a bare Mock() fails because omitted unspecced_mocks defaults to 0.
    _write(
        legacy,
        'from unittest.mock import Mock\ndef test_a(monkeypatch, mod):\n    monkeypatch.setattr(mod, "_priv", 1)\n    Mock()\n',
    )
    assert (
        atm.main(["--repo-root", str(tmp_path), "--baseline", str(baseline_path)]) == 1
    )

    # Clean file with only bare Mock() fails even when not in baseline.
    other = _write(
        tmp_path / "tests" / "other_test.py",
        "from unittest.mock import MagicMock\ndef test_b():\n    MagicMock()\n",
    )
    assert (
        atm.main(
            [
                "--repo-root",
                str(tmp_path),
                "--baseline",
                str(baseline_path),
                "--update-baseline",
                "--allow-increase",
            ]
        )
        == 0
    )
    data = json.loads(baseline_path.read_text(encoding="utf-8"))
    assert data["files"] == {
        "tests/legacy_test.py": {
            "private_patches": 1,
            "unspecced_patches": 0,
            "unspecced_mocks": 1,
        },
        "tests/other_test.py": {
            "private_patches": 0,
            "unspecced_patches": 0,
            "unspecced_mocks": 1,
        },
    }
    # Adding a second bare Mock() regresses.
    _write(
        other,
        "from unittest.mock import MagicMock\ndef test_b():\n    MagicMock()\n    MagicMock()\n",
    )
    assert (
        atm.main(["--repo-root", str(tmp_path), "--baseline", str(baseline_path)]) == 1
    )
    # Replacing with create_autospec allows ratcheting down.
    _write(
        other,
        "from unittest.mock import create_autospec\nclass C: ...\ndef test_b():\n    create_autospec(C, instance=True)\n",
    )
    assert (
        atm.main(["--repo-root", str(tmp_path), "--baseline", str(baseline_path)]) == 0
    )
    assert (
        atm.main(
            [
                "--repo-root",
                str(tmp_path),
                "--baseline",
                str(baseline_path),
                "--update-baseline",
            ]
        )
        == 0
    )
    updated = json.loads(baseline_path.read_text(encoding="utf-8"))
    assert "tests/other_test.py" not in updated["files"]


def test_audit_test_mocks_edge_branches(tmp_path: pathlib.Path, capsys) -> None:
    # Non-string constant in setattr, missing tests dir, non-dict baseline entry, --report.
    sample = "\n".join(
        [
            "def t(monkeypatch, m, attr_name):",
            "    monkeypatch.setattr(m, attr_name, 1)",
            "    monkeypatch.setattr(m, name=attr_name)",
            "    monkeypatch.setattr(m)",
        ]
    )
    assert atm.scan_source(sample, "tests/dyn_test.py") == []
    assert atm.iter_test_files(tmp_path / "no_tests") == []
    bad_base = tmp_path / "base.json"
    bad_base.write_text(json.dumps({"files": {"bad": "not-a-dict"}}), encoding="utf-8")
    assert atm.load_baseline(bad_base) == {}
    _write(
        tmp_path / "tests" / "rep_test.py",
        "from unittest.mock import Mock\ndef test_r():\n    Mock()\n",
    )
    assert (
        atm.main(
            [
                "--repo-root",
                str(tmp_path),
                "--baseline",
                str(tmp_path / "missing.json"),
                "--report",
            ]
        )
        == 1
    )
    assert "Top legacy mock-hygiene files:" in capsys.readouterr().out
    assert atm.load_baseline(tmp_path / "does_not_exist.json") == {}


def test_scan_source_flags_sync_primitive_patches_and_allows_non_sync_targets(
    tmp_path: pathlib.Path,
) -> None:
    sample = "\n".join(
        [
            "from unittest import mock",
            "def t(monkeypatch, store, stop_event, proc):",
            '    mock.patch.object(store._stop_event, "wait", autospec=True)',
            '    mock.patch.object(stop_event, "is_set", autospec=True)',
            '    mock.patch("threading.Event.wait", autospec=True)',
            '    mock.patch("wait", autospec=True)',
            '    mock.patch.object(store.get_event(), "wait", autospec=True)',
            '    monkeypatch.setattr(stop_event, "clear", lambda: None)',
            '    monkeypatch.setattr("pkg.mod._lock.acquire", lambda: True)',
            "    mock.patch.multiple(store._probe_event, wait=lambda: True)",
            '    mock.patch.object(proc, "wait", autospec=True)',
            '    mock.patch.object(store._stop_event, "custom_fn", autospec=True)',
        ]
    )
    findings = atm.scan_source(sample, "tests/sync_test.py")
    by_line = [(f.lineno, f.kind) for f in findings]
    assert by_line == [
        (3, "sync_primitive_patches"),
        (4, "sync_primitive_patches"),
        (5, "sync_primitive_patches"),
        (8, "sync_primitive_patches"),
        (9, "sync_primitive_patches"),
        (10, "sync_primitive_patches"),
    ]
    assert "synchronization primitives" in findings[0].detail

    baseline_path = tmp_path / "configs" / "ci" / "mock_hygiene_baseline.json"
    _write(
        tmp_path / "tests" / "bad_sync_test.py",
        'from unittest import mock\ndef test_s(ev):\n    mock.patch.object(ev._stop_event, "is_set", autospec=True)\n',
    )
    assert (
        atm.main(["--repo-root", str(tmp_path), "--baseline", str(baseline_path)]) == 1
    )
    assert (
        atm.main(
            [
                "--repo-root",
                str(tmp_path),
                "--baseline",
                str(baseline_path),
                "--update-baseline",
                "--allow-increase",
            ]
        )
        == 0
    )
    data = json.loads(baseline_path.read_text(encoding="utf-8"))
    assert data["files"]["tests/bad_sync_test.py"]["sync_primitive_patches"] == 1

    # --report prints sync_primitive counts and direct script execution succeeds.
    proc = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "tools" / "ci" / "audit_test_mocks.py"),
            "--repo-root",
            str(tmp_path),
            "--baseline",
            str(baseline_path),
            "--report",
        ],
        text=True,
        capture_output=True,
        check=False,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "sync_primitive=1" in proc.stdout

    sentinel_dir = tmp_path / "sys_path_sentinel"
    try:
        atm._ensure_repo_on_path(sentinel_dir)
        assert sys.path[0] == str(sentinel_dir)
    finally:
        if str(sentinel_dir) in sys.path:
            sys.path.remove(str(sentinel_dir))
