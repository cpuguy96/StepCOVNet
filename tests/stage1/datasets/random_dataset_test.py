from __future__ import annotations

import concurrent.futures
import inspect

import numpy as np

from stepcovnet.slot48 import dataset_cache
from stepcovnet.stage1.datasets import random_dataset


def test_random_dataset_and_loader_exports() -> None:
    assert callable(random_dataset.build_dataloader)
    assert callable(random_dataset.batch_generator)
    sig = inspect.signature(random_dataset.ItgptRandomChartDataset.__init__)
    assert "charts" in sig.parameters


def test_pack_batch_with_overlap_schedules_lookahead_before_awaiting_songs() -> None:
    events: list[str] = []

    def _make_chart(song_key: str) -> dataset_cache.DdclChart:
        ch = dataset_cache.DdclChart(
            song_key=song_key,
            difficulty="hard",
            meter=8,
            beat_audio=np.zeros((0,), dtype=np.float16),
            stream=np.full((4, 2), 140.0, dtype=np.float32),
            slots=np.zeros((4, 48), dtype=np.float32),
            memlen=0,
        )

        def _load() -> np.ndarray:
            events.append(f"load:{song_key}")
            return np.ones((4, 4, 4), dtype=np.float16)

        ch._beat_audio_loader = _load
        return ch

    charts = [_make_chart("b/s0"), _make_chart("b/s1")]
    ds = random_dataset.ItgptRandomChartDataset(
        charts, max_beats=64, seed=0, batch_size=2
    )
    in_flight: dict[str, concurrent.futures.Future[None]] = {}
    warmed: set[str] = set()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        ds._pack_batch_with_overlap(
            [0, 1],
            pool,
            in_flight,
            warmed,
            on_ready_to_pack=lambda: events.append("lookahead"),
        )
    assert "lookahead" in events
    assert events.index("lookahead") < events.index("load:b/s0")
