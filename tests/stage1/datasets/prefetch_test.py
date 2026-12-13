from __future__ import annotations

from stepcovnet.stage1.datasets import prefetch


def test_resolve_song_prefetch_workers_bounds() -> None:
    workers = prefetch.resolve_song_prefetch_workers(0)
    assert workers >= 1
    assert prefetch.resolve_song_prefetch_workers(2) == 2
