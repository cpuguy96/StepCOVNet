"""Per-song Phase-1 audio cache context variable shared by beat tracking and Stage-1."""

from __future__ import annotations

import collections.abc
import contextlib
import contextvars
from typing import Any

__all__ = [
    "get_active_phase1_audio_cache",
    "song_phase1_cache_scope",
]

_ACTIVE_PHASE1_AUDIO_CACHE: contextvars.ContextVar[dict[str, dict[Any, Any]] | None] = (
    contextvars.ContextVar("_ACTIVE_PHASE1_AUDIO_CACHE", default=None)
)


@contextlib.contextmanager
def song_phase1_cache_scope() -> collections.abc.Iterator[None]:
    """Cache raw 100 Hz SSL, RMS, Beat This! activations, and STFT frames per song."""
    cache_state: dict[str, dict[Any, Any]] = {
        "rms_env": {},
        "raw_ssl": {},
        "spectral48_frames": {},
        "stems48_frames": {},
        "accomp_hpss48_frames": {},
        "superflux48_frames": {},
        "beat_this_act": {},
    }
    token = _ACTIVE_PHASE1_AUDIO_CACHE.set(cache_state)
    try:
        yield
    finally:
        _ACTIVE_PHASE1_AUDIO_CACHE.reset(token)


def get_active_phase1_audio_cache() -> dict[str, dict[Any, Any]] | None:
    """Return active per-song Phase-1 audio cache dict when inside ``song_phase1_cache_scope``."""
    return _ACTIVE_PHASE1_AUDIO_CACHE.get()
