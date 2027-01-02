from __future__ import annotations

from tools.ci import audit_test_mocks_scan as scan


def test_scan_source_flags_sync_primitive_variants_and_avoids_false_positives() -> None:
    sample = "\n".join(
        [
            "from unittest import mock",
            "def t(monkeypatch, store, stopEvent, prevent, clock, block, second):",
            '    mock.patch.multiple("threading.Event", wait=lambda: True)',
            '    mock.patch.multiple("pkg.mod._stop_event", is_set=lambda: False)',
            '    mock.patch.multiple(target="pkg.mod._stop_event", clear=lambda: None)',
            '    mock.patch("threading.BoundedSemaphore.acquire", autospec=True)',
            '    mock.patch.object(stopEvent, "wait", autospec=True)',
            '    mock.patch.object(store._probe_lock, "release", autospec=True)',
            '    mock.patch.object(prevent, "wait", autospec=True)',
            '    mock.patch.object(clock, "acquire", autospec=True)',
            '    mock.patch.object(block, "release", autospec=True)',
            '    mock.patch.object(second, "notify", autospec=True)',
        ]
    )
    findings = scan.scan_source(sample, "tests/sync_variants_test.py")
    assert [(f.lineno, f.kind) for f in findings] == [
        (3, "sync_primitive_patches"),
        (4, "sync_primitive_patches"),
        (5, "sync_primitive_patches"),
        (6, "sync_primitive_patches"),
        (7, "sync_primitive_patches"),
        (8, "sync_primitive_patches"),
    ]
    assert all(isinstance(f, scan.MockFinding) for f in findings)
    assert all("synchronization primitives" in f.detail for f in findings)


def test_needs_ast_scan_prefilter_fast_paths() -> None:
    assert scan._needs_ast_scan("x = 1\n") is False
    assert scan._needs_ast_scan("monkeypatch.setenv('A', '1')\n") is False
    assert scan._needs_ast_scan("mock.patch('a.b')\n") is True
    assert scan._needs_ast_scan("monkeypatch.setattr(x, 'a', 1)\n") is True
