from __future__ import annotations

import types

import pytest

from stepcovnet import runtime
from stepcovnet.runtime import facade as facade_hooks


def test_resolve_facade_hook_supports_single_sequence_aliases_and_use_dict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _default() -> str:
        return "default"

    def _patched() -> str:
        return "patched"

    def _alias() -> str:
        return "alias"

    assert (
        facade_hooks.resolve_facade_hook("stepcovnet._missing_facade", "fn", _default)
        is _default
    )

    mod_a = types.ModuleType("stepcovnet._fake_facade_a")
    mod_a.fn = _default  # type: ignore[attr-defined]
    monkeypatch.setitem(__import__("sys").modules, "stepcovnet._fake_facade_a", mod_a)
    assert (
        facade_hooks.resolve_facade_hook("stepcovnet._fake_facade_a", "fn", _default)
        is _default
    )

    mod_a.fn = _patched  # type: ignore[attr-defined]
    assert (
        facade_hooks.resolve_facade_hook("stepcovnet._fake_facade_a", "fn", _default)
        is _patched
    )

    mod_b = types.ModuleType("stepcovnet._fake_facade_b")
    mod_b._legacy_fn = _alias  # type: ignore[attr-defined]
    monkeypatch.setitem(__import__("sys").modules, "stepcovnet._fake_facade_b", mod_b)
    assert (
        facade_hooks.resolve_facade_hook(
            ("stepcovnet._missing", "stepcovnet._fake_facade_b"),
            "fn",
            _default,
            "_legacy_fn",
            use_dict=True,
        )
        is _alias
    )

    mod_a.fn = None  # type: ignore[attr-defined]
    assert (
        facade_hooks.resolve_facade_hook("stepcovnet._fake_facade_a", "fn", _default)
        is None
    )
    assert (
        facade_hooks.resolve_facade_hook(
            "stepcovnet._fake_facade_a", "fn", _default, use_dict=True
        )
        is _default
    )
    assert (
        facade_hooks.resolve_facade_hook(
            "stepcovnet._fake_facade_a", "", _default, "missing_attr"
        )
        is _default
    )


def test_resolve_facade_attr_distinguishes_missing_vs_dict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sentinel = object()
    assert (
        facade_hooks.resolve_facade_attr(
            "stepcovnet._missing_attr_facade", "obj", sentinel
        )
        is sentinel
    )
    mod = types.ModuleType("stepcovnet._fake_attr_facade")
    mod.obj = None  # type: ignore[attr-defined]
    monkeypatch.setitem(__import__("sys").modules, "stepcovnet._fake_attr_facade", mod)

    assert (
        facade_hooks.resolve_facade_attr(
            "stepcovnet._fake_attr_facade", "obj", sentinel, use_dict=True
        )
        is None
    )
    assert (
        facade_hooks.resolve_facade_attr(
            "stepcovnet._fake_attr_facade", "obj", sentinel, use_dict=False
        )
        is None
    )
    assert (
        facade_hooks.resolve_facade_attr(
            "stepcovnet._fake_attr_facade", "missing", sentinel, use_dict=True
        )
        is sentinel
    )
    assert (
        facade_hooks.resolve_facade_attr(
            "stepcovnet._fake_attr_facade", "missing", sentinel, use_dict=False
        )
        is sentinel
    )


def test_should_tpu_sync_step() -> None:
    assert runtime.should_tpu_sync_step(2, 5, 2) is True
    assert runtime.should_tpu_sync_step(3, 5, 2) is False
    assert runtime.should_tpu_sync_step(5, 5, 4) is True
    assert runtime.should_tpu_sync_step(1, 3, 0) is True
