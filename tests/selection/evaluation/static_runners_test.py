from __future__ import annotations

import unittest
from typing import cast
from unittest import mock

import torch

from stepcovnet.selection import config, constants
from stepcovnet.selection.evaluation import static_runners


class StaticRunnersTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in static_runners.__all__))
        for sym in static_runners.__all__:
            self.assertTrue(hasattr(static_runners, sym), sym)

    def test_tensor_padding_stats_and_eviction(self) -> None:
        with static_runners.inductor_freezing_context():
            t = torch.ones((1, 3, 2), dtype=torch.float32)
            padded = static_runners.pad_time_tensor(t, 5)
            assert padded is not None
            self.assertEqual(tuple(padded.shape), (1, 5, 2))
            dst = torch.zeros((1, 5, 2), dtype=torch.float32)
            static_runners.copy_padded_time_tensor(dst, t)
            self.assertEqual(float(dst[:, :3].sum()), 6.0)

        cache = {
            "prefill_snapshot": {
                "lstm": (torch.ones((1, 2, 2)), torch.ones((1, 2, 2)))
            },
            "lstm_hidden": (
                torch.zeros((2, 2, 2), dtype=torch.float32),
                torch.zeros((2, 2, 2), dtype=torch.float32),
            ),
        }
        static_runners.reset_static_mutable_state(cache, batch_size=2)
        self.assertEqual(float(cache["lstm_hidden"][0].sum()), 0.0)

        fresh = {
            "prefill_snapshot": {
                "lstm": (torch.full((1, 2, 2), 2.0), torch.full((1, 2, 2), 3.0))
            }
        }
        static_runners.copy_static_song_cache_inputs(cache, fresh, batch_size=2)
        self.assertEqual(float(cache["prefill_snapshot"]["lstm"][0].sum()), 4.0)

        stats = static_runners.get_static_step_runner_stats()
        self.assertIn("hits", stats)
        self.assertIsNone(static_runners.cuda_vram_snapshot(torch.device("cpu")))

        mdl = torch.nn.Linear(2, 2)
        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(training_index_path="idx.json"),
            model=config.SelectionModelConfig(model_type=constants.MODEL_TYPE_ITGPT),
            run=config.SelectionRunConfig(),
        )
        static_runners.STATIC_STEP_RUNNER_CACHE[mdl] = {
            (1, 8, torch.float32, False, 0, 1, False, 4): cast(
                static_runners.StaticMemberStepRunner, object()
            )
        }
        try:
            evicted = static_runners.evict_stale_static_runners(
                [(mdl, exp)], b_cnt=2, bucket_len=16, device=torch.device("cpu")
            )
            self.assertEqual(evicted, 1)
        finally:
            static_runners.STATIC_STEP_RUNNER_CACHE.pop(mdl, None)

        self.assertEqual(
            static_runners.evict_stale_fused_runners(
                None, [(mdl, exp)], device=torch.device("cpu")
            ),
            0,
        )
        host_t, host_arr = static_runners.alloc_pinned_host_pair((2, 4), torch.float32)
        self.assertEqual(tuple(host_t.shape), (2, 4))
        self.assertEqual(host_arr.shape, (2, 4))

    def test_evict_stale_fused_runners_lru2_and_vram_headroom(self) -> None:
        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(training_index_path="idx.json"),
            model=config.SelectionModelConfig(model_type=constants.MODEL_TYPE_ITGPT),
            run=config.SelectionRunConfig(),
        )
        mdl = torch.nn.Linear(2, 2)
        fake_compiled = type("_CompiledRunner", (), {"use_compile": True})()
        k1 = (32, 1024, (id(mdl),))
        k2 = (16, 1536, (id(mdl),))
        k3 = (16, 2048, (id(mdl),))
        static_runners.FUSED_ENSEMBLE_RUNNER_CACHE.clear()
        static_runners.FUSED_ENSEMBLE_RUNNER_CACHE[k1] = fake_compiled
        static_runners.FUSED_ENSEMBLE_RUNNER_CACHE[k2] = fake_compiled
        try:
            # With VRAM headroom, evict_stale_fused_runners keeps LRU-2 (1 prior + active)
            # and does NOT wipe Inductor cache via torch.compiler.reset().
            with (
                mock.patch.object(
                    static_runners,
                    "cuda_vram_snapshot",
                    return_value=(2.0, 2.5, 4.0, 8.0),
                ),
                mock.patch("torch.compiler.reset") as mock_reset,
                mock.patch("torch.cuda.empty_cache"),
            ):
                evicted = static_runners.evict_stale_fused_runners(
                    k3, [(mdl, exp)], device=torch.device("cuda")
                )
            self.assertEqual(evicted, 1)
            self.assertNotIn(k1, static_runners.FUSED_ENSEMBLE_RUNNER_CACHE)
            self.assertIn(k2, static_runners.FUSED_ENSEMBLE_RUNNER_CACHE)
            mock_reset.assert_not_called()

            # Under low VRAM, evicts remaining compiled runner and resets compiler.
            with (
                mock.patch.object(
                    static_runners,
                    "cuda_vram_snapshot",
                    return_value=(6.5, 7.2, 0.5, 8.0),
                ),
                mock.patch("torch.compiler.reset") as mock_reset,
                mock.patch("torch.cuda.empty_cache"),
            ):
                evicted_low = static_runners.evict_stale_fused_runners(
                    k3, [(mdl, exp)], device=torch.device("cuda")
                )
            self.assertEqual(evicted_low, 1)
            self.assertEqual(len(static_runners.FUSED_ENSEMBLE_RUNNER_CACHE), 0)
            mock_reset.assert_called_once()
        finally:
            static_runners.FUSED_ENSEMBLE_RUNNER_CACHE.clear()


if __name__ == "__main__":
    unittest.main()
