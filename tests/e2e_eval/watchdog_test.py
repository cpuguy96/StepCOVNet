"""Public-API tests for stepcovnet.e2e_eval.watchdog."""

from __future__ import annotations

import unittest

import torch

from stepcovnet.e2e_eval import watchdog


class WatchdogTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in watchdog.__all__))
        for sym in watchdog.__all__:
            self.assertTrue(hasattr(watchdog, sym), sym)

    def test_watchdog_counters_on_cpu(self) -> None:
        cpu = torch.device("cpu")
        watchdog.release_cuda_stage_cache(cpu)
        vram_s, alloc_g, res_g, free_g = watchdog.cuda_vram_brief(cpu)
        self.assertEqual(vram_s, "")
        self.assertIsNone(alloc_g)
        self.assertIsNone(res_g)
        self.assertIsNone(free_g)

        wd = watchdog.LivePerfWatchdog()
        wd.record_phase1(
            1,
            2,
            "pack/song",
            beat_s=0.1,
            s1_s=0.2,
            cache_hit=False,
            device=cpu,
            progress=False,
        )
        wd.record_phase2(
            1,
            2,
            "pack/song",
            s2_s=0.5,
            audio_s=0.1,
            max_steps=10,
            n_charts_flat=2,
            bucket_len=1024,
            graph_captures_delta=0,
            nonfinite_delta=0,
            max_streak=2,
            max_fast_jack=0.0,
            device=cpu,
            progress=False,
            max_sec_per_song=10.0,
        )
        summary = wd.summary()
        self.assertEqual(summary["slow_events"], 0)
        self.assertEqual(summary["quality_events"], 0)
