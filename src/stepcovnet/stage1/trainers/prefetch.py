"""Zero-fork single-thread daemon batch prefetcher for num_workers=0 loaders."""

from __future__ import annotations

import queue
import threading
from collections.abc import Iterator
from typing import Any


class ThreadedPrefetchIter(Iterator[Any]):
    """Zero-fork single-thread daemon prefetcher for ``num_workers == 0`` loaders.

    Overlaps host SSD reads, lazy MERT slicing, and batch collation with
    accelerator compute while bounding extra queued batches in host RAM.
    """

    _SENTINEL = object()

    def __init__(self, source: Iterator[Any], *, max_prefetch: int = 2) -> None:
        if max_prefetch < 1:
            raise ValueError(f"max_prefetch must be >= 1, got {max_prefetch}")
        self._source = source
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=int(max_prefetch))
        self._stop_event = threading.Event()
        self._closed = False
        self._thread = threading.Thread(
            target=self._producer,
            name="itgpt-batch-prefetch",
            daemon=True,
        )
        self._thread.start()

    def _put_item(self, item: Any) -> bool:
        while not self._stop_event.is_set():
            try:
                self._queue.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def _producer(self) -> None:
        try:
            while not self._stop_event.is_set():
                try:
                    batch = next(self._source)
                except StopIteration:
                    self._put_item((self._SENTINEL, None))
                    return
                if not self._put_item((None, batch)):
                    return
        except BaseException as exc:
            self._put_item((self._SENTINEL, exc))

    def __iter__(self) -> ThreadedPrefetchIter:
        return self

    def __next__(self) -> Any:
        if self._closed:
            raise StopIteration
        marker, payload = self._queue.get()
        if marker is self._SENTINEL:
            self._closed = True
            if isinstance(payload, BaseException):
                raise payload
            raise StopIteration
        return payload

    def close(self) -> None:
        """Stop the background prefetcher thread and drain queued batches."""
        self._closed = True
        self._stop_event.set()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=2.0)


__all__ = ["ThreadedPrefetchIter"]
