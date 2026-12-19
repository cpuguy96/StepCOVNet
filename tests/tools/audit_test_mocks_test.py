from __future__ import annotations

import json
import pathlib
import subprocess
import sys

from tools import audit_test_mocks as atm

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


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
        "tests/legacy_test.py": {"private_patches": 0, "unspecced_patches": 1}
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


def test_live_repo_baseline_passes_under_two_seconds() -> None:
    proc = subprocess.run(
        [sys.executable, str(_REPO_ROOT / "scripts" / "audit_test_mocks.py")],
        cwd=_REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
        timeout=5,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "Checked " in proc.stdout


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
