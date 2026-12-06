"""Public-API tests for stepcovnet.selection.evaluation.static_runners."""

from __future__ import annotations

import unittest
from typing import cast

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


if __name__ == "__main__":
    unittest.main()
