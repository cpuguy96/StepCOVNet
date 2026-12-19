from __future__ import annotations

import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet.slot48 import dataset_cache as ddcl_dataset_cache
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1.evaluation import predict


def _make_chart(
    song_key: str, cache: ddcl_dataset_cache.LazyMertBeatCache
) -> ddcl_datasets.DdclChart:
    """Create a minimal lazy DdclChart backed by ``cache``."""
    arr = np.zeros((4, 4, 4), dtype=np.float16)

    def _load() -> np.ndarray:
        return cache.get_or_load(song_key, lambda: arr)[:4]

    _load._lazy_cache = cache  # type: ignore[attr-defined]
    _load._lazy_song_key = song_key  # type: ignore[attr-defined]
    return ddcl_datasets.DdclChart(
        song_key=song_key,
        difficulty="hard",
        meter=8,
        beat_audio=np.empty((0, 4, 4), dtype=np.float16),
        stream=np.ones((4, 48, 3), dtype=np.float32),
        slots=np.zeros((4, 48), dtype=np.float32),
        memlen=0,
        _beat_audio_loader=_load,
    )


class EvalPredictCachePolicyTest(unittest.TestCase):
    """Verify high-RAM CUDA eval keeps val splits warm instead of evicting at >64 songs."""

    def test_should_drop_eval_page_cache_tracks_host_ram_and_lazy_cap(self) -> None:
        # 67-song multi-genre val split on 52 GiB Colab L4 stays warm (<=72).
        self.assertFalse(predict.should_drop_eval_page_cache("cuda", 67, 52.0))
        self.assertFalse(predict.should_drop_eval_page_cache("cuda", 72, 48.0))
        # Larger offline OOD eval without larger LRU cap drops page cache.
        self.assertTrue(predict.should_drop_eval_page_cache("cuda", 120, 52.0))
        # Explicit larger lazy LRU cap keeps matching splits warm.
        self.assertFalse(
            predict.should_drop_eval_page_cache(
                "cuda", 90, 52.0, lazy_cache_max_songs=96
            )
        )
        # 40-47 GiB CUDA matches val_lazy_cache_cap (32); 24-39 GiB matches (8).
        self.assertFalse(predict.should_drop_eval_page_cache("cuda", 32, 44.0))
        self.assertTrue(predict.should_drop_eval_page_cache("cuda", 33, 44.0))
        self.assertFalse(predict.should_drop_eval_page_cache("cuda", 8, 32.0))
        self.assertTrue(predict.should_drop_eval_page_cache("cuda", 9, 32.0))
        # Constrained <=20 GiB hosts always drop page cache to prevent OOM.
        self.assertTrue(predict.should_drop_eval_page_cache("cuda", 16, 16.0))
        # TPU/XLA never drops; CPU drops to bound RSS.
        self.assertFalse(predict.should_drop_eval_page_cache("xla", 200, 16.0))
        self.assertTrue(predict.should_drop_eval_page_cache("cpu", 16, 52.0))

    def test_predict_charts_retains_67_song_val_cache_on_52gb_cuda(self) -> None:
        cache = ddcl_dataset_cache.LazyMertBeatCache(max_songs=72)
        charts = [_make_chart(f"song_{i}", cache) for i in range(67)]

        class _DummyModule(torch.nn.Module):
            def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
                audio = inputs["audio"]
                return torch.zeros(
                    (audio.shape[0], audio.shape[1], 48), dtype=torch.float32
                )

        model = _DummyModule()

        with (
            mock.patch.object(
                ddcl_dataset_cache,
                "read_system_ram_gib",
                return_value=52.0,
                autospec=True,
            ),
            mock.patch.object(
                ddcl_dataset_cache,
                "advise_charts_dontneed",
                autospec=True,
            ) as mock_dontneed,
            mock.patch.object(
                predict,
                "should_drop_eval_page_cache",
                wraps=predict.should_drop_eval_page_cache,
                autospec=True,
            ) as mock_policy,
        ):
            predict.predict_charts_slots_and_holds(
                model,
                charts,
                max_beats=16,
                device=torch.device("cpu"),
                batch_size=4,
            )
            self.assertGreater(mock_policy.call_count, 0)
            self.assertGreater(mock_dontneed.call_count, 0)
            # Confirm lazy_cache_max_songs=72 was forwarded from the chart's LRU.
            _, kwargs = mock_policy.call_args_list[0]
            self.assertEqual(kwargs["lazy_cache_max_songs"], 72)
