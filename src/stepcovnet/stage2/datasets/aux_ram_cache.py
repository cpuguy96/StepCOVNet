"""Process-wide LRU byte cap for ``SelectionChart._aux_cache``."""

from __future__ import annotations

import collections
import math
import os
import queue
import threading
import weakref
from typing import TYPE_CHECKING, Any

import numpy as np

from stepcovnet.stage2.datasets import chart as chart_mod

if TYPE_CHECKING:
    from stepcovnet.stage2.datasets.chart import SelectionChart

_AUX_MAX_CACHE_BYTES_CEILING = int(1.0 * 1024**3)
_AUX_MIN_CACHE_BYTES = int(256 * 1024**2)
_AUX_RAM_FRACTION = 0.04
_AUX_LRU_LOCK = threading.Lock()
_AUX_LRU: collections.OrderedDict[
    tuple[int, tuple[Any, ...]], tuple[weakref.ref[SelectionChart], int]
] = collections.OrderedDict()
_AUX_LRU_BYTES = 0
_AUX_DEAD_QUEUE: queue.SimpleQueue[
    tuple[weakref.ref[SelectionChart], tuple[int, tuple[Any, ...]]]
] = queue.SimpleQueue()
_UNSET_TOTAL_BYTES = -1


def _evict_dead_ref(
    dead_ref: weakref.ref[SelectionChart],
    lru_key: tuple[int, tuple[Any, ...]],
) -> None:
    """Enqueue GC'd chart refs lock-free to avoid self-deadlock during GC."""
    _AUX_DEAD_QUEUE.put_nowait((dead_ref, lru_key))


def _drain_dead_refs_locked() -> None:
    """Reclaim LRU byte accounting for GC'd charts (caller holds ``_AUX_LRU_LOCK``)."""
    global _AUX_LRU_BYTES
    while True:
        try:
            dead_ref, lru_key = _AUX_DEAD_QUEUE.get_nowait()
        except queue.Empty:
            return
        cur = _AUX_LRU.get(lru_key)
        if cur is not None and cur[0] is dead_ref:
            _AUX_LRU.pop(lru_key, None)
            _AUX_LRU_BYTES = max(0, _AUX_LRU_BYTES - cur[1])


def aux_cache_bytes() -> int:
    """Return current tracked byte total after draining any GC'd chart entries."""
    with _AUX_LRU_LOCK:
        _drain_dead_refs_locked()
        return _AUX_LRU_BYTES


def aux_cache_budget_bytes(
    *, host_mem_total_bytes: int | None = _UNSET_TOTAL_BYTES
) -> int:
    """Return process-wide byte budget for ``SelectionChart._aux_cache``.

    Caps non-reclaimable ``RssAnon`` growth from lazy K4 mirror caching on
    large multi-genre corpora so mmap-backed ``.pooled.npy`` stays resident in
    Linux page cache on <=48 GiB TPU/Colab hosts.
    """
    override = os.environ.get("STEPCOVNET_AUX_CACHE_MB", "").strip()
    if override:
        try:
            raw_mb = float(override)
            if math.isfinite(raw_mb):
                return max(0, int(raw_mb * 1024 * 1024))
        except ValueError:
            pass
    total_bytes = (
        chart_mod._host_mem_total_bytes()
        if host_mem_total_bytes == _UNSET_TOTAL_BYTES
        else host_mem_total_bytes
    )
    if total_bytes is None or total_bytes <= 0:
        return _AUX_MAX_CACHE_BYTES_CEILING
    return min(
        _AUX_MAX_CACHE_BYTES_CEILING,
        max(_AUX_MIN_CACHE_BYTES, int(total_bytes * _AUX_RAM_FRACTION)),
    )


def aux_cache_get(
    chart: SelectionChart,
    key: tuple[Any, ...],
) -> np.ndarray | None:
    """Look up ``key`` in ``chart._aux_cache`` and refresh LRU recency."""
    lru_key = (id(chart), key)
    with _AUX_LRU_LOCK:
        _drain_dead_refs_locked()
        arr = chart._aux_cache.get(key)
        if arr is None:
            return None
        entry = _AUX_LRU.get(lru_key)
        if entry is not None and entry[0]() is chart:
            _AUX_LRU.move_to_end(lru_key)
        return arr


def aux_cache_record(
    chart: SelectionChart,
    key: tuple[Any, ...],
    arr: np.ndarray,
) -> None:
    """Store ``arr`` in ``chart._aux_cache`` under a process-wide LRU cap."""
    global _AUX_LRU_BYTES
    budget = aux_cache_budget_bytes()
    nbytes = int(arr.nbytes)
    lru_key = (id(chart), key)
    with _AUX_LRU_LOCK:
        _drain_dead_refs_locked()
        prev = _AUX_LRU.pop(lru_key, None)
        if prev is not None:
            _AUX_LRU_BYTES = max(0, _AUX_LRU_BYTES - prev[1])
        if budget <= 0 or nbytes > budget:
            chart._aux_cache.pop(key, None)
            return
        while _AUX_LRU and (_AUX_LRU_BYTES + nbytes) > budget:
            (_, old_key), (old_ref, old_bytes) = _AUX_LRU.popitem(last=False)
            _AUX_LRU_BYTES = max(0, _AUX_LRU_BYTES - old_bytes)
            old_chart = old_ref()
            if old_chart is not None:
                old_chart._aux_cache.pop(old_key, None)
        chart._aux_cache[key] = arr
        ref = weakref.ref(
            chart, lambda dead_ref, k=lru_key: _evict_dead_ref(dead_ref, k)
        )
        _AUX_LRU[lru_key] = (ref, nbytes)
        _AUX_LRU_BYTES += nbytes


def aux_cache_touch(chart: SelectionChart, key: tuple[Any, ...]) -> None:
    """Mark ``(chart, key)`` as most-recently used in ``_AUX_LRU``."""
    lru_key = (id(chart), key)
    with _AUX_LRU_LOCK:
        _drain_dead_refs_locked()
        entry = _AUX_LRU.get(lru_key)
        if entry is not None and entry[0]() is chart:
            _AUX_LRU.move_to_end(lru_key)


def clear_aux_cache(chart: SelectionChart) -> None:
    """Clear ``chart._aux_cache`` and update process-wide LRU accounting."""
    global _AUX_LRU_BYTES
    cid = id(chart)
    with _AUX_LRU_LOCK:
        _drain_dead_refs_locked()
        keys = list(chart._aux_cache.keys())
        chart._aux_cache.clear()
        for key in keys:
            entry = _AUX_LRU.pop((cid, key), None)
            if entry is not None:
                _AUX_LRU_BYTES = max(0, _AUX_LRU_BYTES - entry[1])
