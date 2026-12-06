"""Shared facade monkeypatch hook/attribute resolution helpers."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from typing import Any

_MISSING = object()


def resolve_facade_hook(
    facade_modules: str | Sequence[str],
    name: str,
    default: Any,
    *aliases: str,
    use_dict: bool = False,
) -> Any:
    """Resolve ``name`` (or legacy ``aliases``) on loaded facade module(s)."""
    mods = (
        (facade_modules,) if isinstance(facade_modules, str) else tuple(facade_modules)
    )
    for mod_name in mods:
        facade = sys.modules.get(mod_name)
        if facade is None:
            continue
        for attr in (name, *aliases):
            if not attr:
                continue
            if use_dict:
                cand = facade.__dict__.get(attr, _MISSING)
                if cand is not _MISSING and cand is not None and cand is not default:
                    return cand
            elif hasattr(facade, attr):
                cand = getattr(facade, attr)
                if cand is not default:
                    return cand
    return default


def resolve_facade_attr[T](
    facade_module: str,
    attr_name: str,
    default_obj: T,
    *,
    use_dict: bool = False,
) -> T:
    """Resolve ``attr_name`` on a loaded facade module (even if unchanged identity)."""
    facade = sys.modules.get(facade_module)
    if facade is None:
        return default_obj
    if use_dict:
        return facade.__dict__.get(attr_name, default_obj)
    if hasattr(facade, attr_name):
        return getattr(facade, attr_name)
    return default_obj


__all__ = [
    "resolve_facade_attr",
    "resolve_facade_hook",
]
