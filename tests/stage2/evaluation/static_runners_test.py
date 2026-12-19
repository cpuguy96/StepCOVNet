from __future__ import annotations

import unittest
import weakref
from typing import cast
from unittest import mock

import torch

from stepcovnet.stage2 import config, constants
from stepcovnet.stage2.evaluation import static_runners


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

        class _CompiledRunner:
            use_compile = True

        r1 = _CompiledRunner()
        r2 = _CompiledRunner()
        r1_ref = weakref.ref(r1)
        k1 = (32, 1024, (id(mdl),))
        k2 = (16, 1024, (id(mdl),))
        k_same_bucket = (8, 1024, (id(mdl),))
        k_asc_bucket = (32, 1536, (id(mdl),))
        static_runners.FUSED_ENSEMBLE_RUNNER_CACHE.clear()
        static_runners.FUSED_ENSEMBLE_RUNNER_CACHE[k1] = r1
        static_runners.FUSED_ENSEMBLE_RUNNER_CACHE[k2] = r2
        del r1, r2
        try:
            ref_dead_before_gc: list[bool] = []

            def _spy_gc() -> int:
                ref_dead_before_gc.append(r1_ref() is None)
                return 0

            # With ample VRAM headroom (free >= 3.5 GB, reserved <= 65%) and non-smaller
            # bucket_len, keeps LRU-2, drops popped ref BEFORE gc.collect(), and skips reset.
            with (
                mock.patch.object(
                    static_runners,
                    "cuda_vram_snapshot",
                    return_value=(1.5, 2.0, 4.5, 8.0),
                    autospec=True,
                ),
                mock.patch("gc.collect", side_effect=_spy_gc, autospec=True),
                mock.patch("torch.compiler.reset", autospec=True) as mock_reset,
                mock.patch("torch.cuda.empty_cache", autospec=True),
            ):
                evicted = static_runners.evict_stale_fused_runners(
                    k_same_bucket, [(mdl, exp)], device=torch.device("cuda")
                )
            self.assertEqual(evicted, 1)
            self.assertEqual(ref_dead_before_gc, [True])
            self.assertNotIn(k1, static_runners.FUSED_ENSEMBLE_RUNNER_CACHE)
            self.assertIn(k2, static_runners.FUSED_ENSEMBLE_RUNNER_CACHE)
            mock_reset.assert_not_called()

            # Ascending bucket_len (1024 -> 1536) always evicts smaller 1024 runner
            # even with high VRAM headroom, while still skipping torch.compiler.reset().
            with (
                mock.patch.object(
                    static_runners,
                    "cuda_vram_snapshot",
                    return_value=(1.5, 2.0, 4.5, 8.0),
                    autospec=True,
                ),
                mock.patch("torch.compiler.reset", autospec=True) as mock_reset,
                mock.patch("torch.cuda.empty_cache", autospec=True),
            ):
                evicted_asc = static_runners.evict_stale_fused_runners(
                    k_asc_bucket, [(mdl, exp)], device=torch.device("cuda")
                )
            self.assertEqual(evicted_asc, 1)
            self.assertEqual(len(static_runners.FUSED_ENSEMBLE_RUNNER_CACHE), 0)
            mock_reset.assert_not_called()

            # Under tight GPU VRAM (< 3.5 GB free), evicts even same-bucket LRU.
            # Only calls torch.compiler.reset() when critically low (< 1.0 GB or > 85%).
            static_runners.FUSED_ENSEMBLE_RUNNER_CACHE[k2] = _CompiledRunner()
            with (
                mock.patch.object(
                    static_runners,
                    "cuda_vram_snapshot",
                    return_value=(4.5, 5.2, 1.8, 8.0),
                    autospec=True,
                ),
                mock.patch("torch.compiler.reset", autospec=True) as mock_reset,
                mock.patch("torch.cuda.empty_cache", autospec=True),
            ):
                evicted_mid = static_runners.evict_stale_fused_runners(
                    k_same_bucket, [(mdl, exp)], device=torch.device("cuda")
                )
            self.assertEqual(evicted_mid, 1)
            self.assertEqual(len(static_runners.FUSED_ENSEMBLE_RUNNER_CACHE), 0)
            mock_reset.assert_not_called()

            static_runners.FUSED_ENSEMBLE_RUNNER_CACHE[k2] = _CompiledRunner()
            with (
                mock.patch.object(
                    static_runners,
                    "cuda_vram_snapshot",
                    return_value=(6.5, 7.2, 0.5, 8.0),
                    autospec=True,
                ),
                mock.patch("torch.compiler.reset", autospec=True) as mock_reset,
                mock.patch("torch.cuda.empty_cache", autospec=True),
            ):
                evicted_low = static_runners.evict_stale_fused_runners(
                    k_same_bucket, [(mdl, exp)], device=torch.device("cuda")
                )
            self.assertEqual(evicted_low, 1)
            self.assertEqual(len(static_runners.FUSED_ENSEMBLE_RUNNER_CACHE), 0)
            mock_reset.assert_called_once()
        finally:
            static_runners.FUSED_ENSEMBLE_RUNNER_CACHE.clear()

    def test_evict_stale_fused_runners_does_not_double_count_static_evictions(
        self,
    ) -> None:
        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(training_index_path="idx.json"),
            model=config.SelectionModelConfig(model_type=constants.MODEL_TYPE_ITGPT),
            run=config.SelectionRunConfig(),
        )
        mdl = torch.nn.Linear(2, 2)
        k_s1 = (1, 8, torch.float32, False, 0, 1, False, 4)
        k_s2 = (2, 16, torch.float32, False, 0, 1, False, 4)
        k_f1 = (32, 1024, (id(mdl),))
        static_runners.FUSED_ENSEMBLE_RUNNER_CACHE.clear()
        static_runners.STATIC_STEP_RUNNER_CACHE.pop(mdl, None)
        try:
            # Mixed eviction: 1 fused + 2 static -> total 3, stats delta must be 3 (not 5).
            static_runners.FUSED_ENSEMBLE_RUNNER_CACHE[k_f1] = object()
            static_runners.STATIC_STEP_RUNNER_CACHE[mdl] = {
                k_s1: cast(static_runners.StaticMemberStepRunner, object()),
                k_s2: cast(static_runners.StaticMemberStepRunner, object()),
            }
            before = static_runners.STATIC_STEP_RUNNER_STATS["evictions"]
            evicted = static_runners.evict_stale_fused_runners(
                None, [(mdl, exp)], device=torch.device("cpu")
            )
            self.assertEqual(evicted, 3)
            self.assertEqual(
                static_runners.STATIC_STEP_RUNNER_STATS["evictions"] - before, 3
            )

            # Static-only eviction: 0 fused + 2 static -> delta must be 2 (not 4).
            static_runners.STATIC_STEP_RUNNER_CACHE[mdl] = {
                k_s1: cast(static_runners.StaticMemberStepRunner, object()),
                k_s2: cast(static_runners.StaticMemberStepRunner, object()),
            }
            before_static_only = static_runners.STATIC_STEP_RUNNER_STATS["evictions"]
            with mock.patch("gc.collect", autospec=True, return_value=0) as mock_gc:
                evicted_static = static_runners.evict_stale_fused_runners(
                    None, [(mdl, exp)], device=torch.device("cpu")
                )
            self.assertEqual(evicted_static, 2)
            self.assertEqual(
                static_runners.STATIC_STEP_RUNNER_STATS["evictions"]
                - before_static_only,
                2,
            )
            mock_gc.assert_called_once()
        finally:
            static_runners.FUSED_ENSEMBLE_RUNNER_CACHE.clear()
            static_runners.STATIC_STEP_RUNNER_CACHE.pop(mdl, None)

    def test_evict_stale_static_runners_guards_cuda_empty_cache(self) -> None:
        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(training_index_path="idx.json"),
            model=config.SelectionModelConfig(model_type=constants.MODEL_TYPE_ITGPT),
            run=config.SelectionRunConfig(),
        )
        mdl = torch.nn.Linear(2, 2)
        static_runners.STATIC_STEP_RUNNER_CACHE[mdl] = {
            (1, 8, torch.float32, False, 0, 1, False, 4): cast(
                static_runners.StaticMemberStepRunner, object()
            )
        }
        try:
            with (
                mock.patch(
                    "torch.cuda.is_available", autospec=True, return_value=False
                ),
                mock.patch("torch.cuda.empty_cache", autospec=True) as mock_empty,
            ):
                evicted = static_runners.evict_stale_static_runners(
                    [(mdl, exp)], b_cnt=2, bucket_len=16, device=torch.device("cuda")
                )
            self.assertEqual(evicted, 1)
            mock_empty.assert_not_called()
        finally:
            static_runners.STATIC_STEP_RUNNER_CACHE.pop(mdl, None)


if __name__ == "__main__":
    unittest.main()
