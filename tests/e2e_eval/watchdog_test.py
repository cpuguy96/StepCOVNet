from __future__ import annotations

import types
import unittest
from unittest import mock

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

    def test_watchdog_cache_hit_skips_slow_check_and_flags_quality_anomaly(
        self,
    ) -> None:
        cpu = torch.device("cpu")
        wd = watchdog.LivePerfWatchdog()
        wd.record_phase1(
            1,
            2,
            "pack/cached_song",
            beat_s=20.0,
            s1_s=20.0,
            cache_hit=True,
            device=cpu,
            progress=True,
        )
        self.assertEqual(wd.slow_events, 0)
        self.assertEqual(wd.warm_s1_s, [])

        wd.record_phase2(
            1,
            2,
            "pack/quality_anomaly",
            s2_s=0.5,
            audio_s=10.0,
            max_steps=10,
            n_charts_flat=2,
            bucket_len=1024,
            graph_captures_delta=0,
            nonfinite_delta=1,
            max_streak=2,
            max_fast_jack=0.0,
            device=cpu,
            progress=False,
            max_sec_per_song=10.0,
        )
        self.assertEqual(wd.quality_events, 1)

    def test_watchdog_flags_systematically_slow_cuda_warm_path(self) -> None:
        fake_cuda = types.SimpleNamespace(type="cuda")
        wd = watchdog.LivePerfWatchdog()
        wd.record_phase2(
            1,
            9,
            "pack/first_slow",
            s2_s=121.2,
            audio_s=120.0,
            max_steps=571,
            n_charts_flat=10,
            bucket_len=1024,
            graph_captures_delta=0,
            nonfinite_delta=0,
            max_streak=5,
            max_fast_jack=0.1,
            device=fake_cuda,
            progress=False,
            max_sec_per_song=0.0,
        )
        self.assertEqual(wd.slow_events, 1)
        self.assertEqual(wd.consecutive_slow, 1)
        self.assertEqual(wd.warm_s2_ms_per_step, [])

        with self.assertRaisesRegex(RuntimeError, "consecutive_slow=2"):
            wd.record_phase2(
                2,
                9,
                "pack/second_slow",
                s2_s=121.2,
                audio_s=120.0,
                max_steps=571,
                n_charts_flat=10,
                bucket_len=1024,
                graph_captures_delta=0,
                nonfinite_delta=0,
                max_streak=5,
                max_fast_jack=0.1,
                device=fake_cuda,
                progress=False,
                max_sec_per_song=200.0,
            )

    def test_record_phase1_flushes_cuda_cache_when_free_vram_low(self) -> None:
        fake_cuda = types.SimpleNamespace(type="cuda")
        wd = watchdog.LivePerfWatchdog()
        with (
            mock.patch.object(
                watchdog,
                "cuda_vram_brief",
                return_value=("vram=1.0/6.5G free=0.40/8.00G", 1.0, 6.5, 0.40),
                autospec=True,
            ),
            mock.patch.object(
                watchdog, "release_cuda_stage_cache", autospec=True
            ) as mock_flush,
        ):
            wd.record_phase1(
                1,
                5,
                "pack/low_vram",
                beat_s=1.0,
                s1_s=1.2,
                cache_hit=False,
                device=fake_cuda,
                progress=False,
            )
        mock_flush.assert_called_once_with(fake_cuda)

    def test_watchdog_normalizes_relative_rate_by_batch_charts(self) -> None:
        fake_cuda = types.SimpleNamespace(type="cuda")
        wd = watchdog.LivePerfWatchdog()
        for idx in (1, 2):
            wd.record_phase2(
                idx,
                4,
                f"pack/small_{idx}",
                s2_s=9.75,
                audio_s=90.0,
                max_steps=500,
                n_charts_flat=28,
                bucket_len=1024,
                graph_captures_delta=0,
                nonfinite_delta=0,
                max_streak=5,
                max_fast_jack=0.1,
                device=fake_cuda,
                progress=False,
                max_sec_per_song=0.0,
            )
        wd.record_phase2(
            3,
            4,
            "pack/large_batch_normal",
            s2_s=29.35,
            audio_s=90.0,
            max_steps=500,
            n_charts_flat=70,
            bucket_len=1024,
            graph_captures_delta=0,
            nonfinite_delta=0,
            max_streak=5,
            max_fast_jack=0.1,
            device=fake_cuda,
            progress=False,
            max_sec_per_song=0.0,
        )
        self.assertEqual(wd.slow_events, 0)
        wd.record_phase2(
            4,
            4,
            "pack/true_rate_spike",
            s2_s=35.0,
            audio_s=90.0,
            max_steps=500,
            n_charts_flat=28,
            bucket_len=1024,
            graph_captures_delta=0,
            nonfinite_delta=0,
            max_streak=5,
            max_fast_jack=0.1,
            device=fake_cuda,
            progress=False,
            max_sec_per_song=0.0,
        )
        self.assertEqual(wd.slow_events, 1)

    def test_watchdog_larger_bucket_half_batch_does_not_false_alert(self) -> None:
        fake_cuda = types.SimpleNamespace(type="cuda")
        wd = watchdog.LivePerfWatchdog()
        for idx in (1, 2):
            wd.record_phase2(
                idx,
                3,
                f"pack/l1024_{idx}",
                s2_s=12.0,
                audio_s=90.0,
                max_steps=500,
                n_charts_flat=32,
                bucket_len=1024,
                graph_captures_delta=0,
                nonfinite_delta=0,
                max_streak=5,
                max_fast_jack=0.1,
                device=fake_cuda,
                progress=False,
                max_sec_per_song=0.0,
            )
        # Half-full L=1536 tail batch running at normal 40ms/step (<2.5x of 24ms)
        wd.record_phase2(
            3,
            3,
            "pack/l1536_tail",
            s2_s=40.0,
            audio_s=90.0,
            max_steps=1000,
            n_charts_flat=16,
            bucket_len=1536,
            graph_captures_delta=0,
            nonfinite_delta=0,
            max_streak=5,
            max_fast_jack=0.1,
            device=fake_cuda,
            progress=False,
            max_sec_per_song=0.0,
        )
        self.assertEqual(wd.slow_events, 0)

    def test_watchdog_cuda_error_phase1_slow_low_vram_and_med_step_spike(self) -> None:
        fake_cuda = types.SimpleNamespace(type="cuda")
        with mock.patch.object(
            torch.cuda, "is_available", return_value=False, autospec=True
        ):
            watchdog.release_cuda_stage_cache(fake_cuda)
        with (
            mock.patch.object(
                torch.cuda, "is_available", return_value=True, autospec=True
            ),
            mock.patch.object(
                torch.cuda, "empty_cache", autospec=True
            ) as mock_empty_cache,
        ):
            watchdog.release_cuda_stage_cache(fake_cuda)
        mock_empty_cache.assert_called_once_with()

        gib = 1024**3
        with (
            mock.patch.object(
                torch.cuda, "is_available", return_value=True, autospec=True
            ),
            mock.patch.object(
                torch.cuda, "memory_allocated", return_value=gib, autospec=True
            ),
            mock.patch.object(
                torch.cuda, "memory_reserved", return_value=2 * gib, autospec=True
            ),
            mock.patch.object(
                torch.cuda,
                "mem_get_info",
                return_value=(6 * gib, 8 * gib),
                autospec=True,
            ),
        ):
            vram_s, alloc_g, res_g, free_g = watchdog.cuda_vram_brief(fake_cuda)
        self.assertEqual(vram_s, "vram=1.00/2.00G free=6.00/8.00G")
        self.assertEqual((alloc_g, res_g, free_g), (1.0, 2.0, 6.0))
        with (
            mock.patch.object(
                torch.cuda, "is_available", return_value=True, autospec=True
            ),
            mock.patch.object(
                torch.cuda,
                "memory_allocated",
                side_effect=RuntimeError("no ctx"),
                autospec=True,
            ),
        ):
            self.assertEqual(
                watchdog.cuda_vram_brief(fake_cuda), ("", None, None, None)
            )

        wd = watchdog.LivePerfWatchdog()
        with mock.patch.object(
            watchdog,
            "cuda_vram_brief",
            return_value=("vram=1.0/6.5G free=0.40/8.00G", 1.0, 6.5, 0.40),
            autospec=True,
        ):
            wd.record_phase1(
                1,
                2,
                "pack/slow_p1",
                beat_s=1.0,
                s1_s=20.0,
                cache_hit=False,
                device=fake_cuda,
                progress=True,
            )
            wd.record_phase2(
                1,
                2,
                "pack/capture",
                s2_s=5.0,
                audio_s=90.0,
                max_steps=500,
                n_charts_flat=16,
                bucket_len=1024,
                graph_captures_delta=1,
                nonfinite_delta=0,
                max_streak=5,
                max_fast_jack=0.0,
                device=fake_cuda,
                progress=True,
                max_sec_per_song=0.0,
            )
        self.assertEqual(wd.slow_events, 1)
        self.assertEqual(wd.vram_low_events, 1)

        wd2 = watchdog.LivePerfWatchdog()
        for idx in (1, 2):
            wd2.record_phase2(
                idx,
                3,
                f"pack/warm_{idx}",
                s2_s=6.0,
                audio_s=90.0,
                max_steps=500,
                n_charts_flat=16,
                bucket_len=1024,
                graph_captures_delta=0,
                nonfinite_delta=0,
                max_streak=5,
                max_fast_jack=0.0,
                device=fake_cuda,
                progress=False,
                max_sec_per_song=0.0,
            )
        # New bucket L=1536 triggers med_step fallback (>2.5x of 12ms/step and >25ms/step).
        wd2.record_phase2(
            3,
            3,
            "pack/step_spike",
            s2_s=35.0,
            audio_s=90.0,
            max_steps=500,
            n_charts_flat=16,
            bucket_len=1536,
            graph_captures_delta=0,
            nonfinite_delta=0,
            max_streak=5,
            max_fast_jack=0.0,
            device=fake_cuda,
            progress=False,
            max_sec_per_song=0.0,
        )
        self.assertEqual(wd2.slow_events, 1)

        # Sub-0.5s cached/fast Phase-1 jitter (e.g., 1-chart 0.05s vs 5-chart 0.18s)
        # must NOT fire a spurious slow warning, while a genuine >0.5s spike does.
        wd_fast = watchdog.LivePerfWatchdog()
        for idx, s1_t in enumerate((0.05, 0.05, 0.18), start=1):
            wd_fast.record_phase1(
                idx,
                4,
                f"pack/fast_{idx}",
                beat_s=0.01,
                s1_s=s1_t,
                cache_hit=False,
                device=torch.device("cpu"),
                progress=False,
            )
        self.assertEqual(wd_fast.slow_events, 0)
        wd_fast.record_phase1(
            4,
            4,
            "pack/above_floor",
            beat_s=0.01,
            s1_s=0.55,
            cache_hit=False,
            device=torch.device("cpu"),
            progress=False,
        )
        self.assertEqual(wd_fast.slow_events, 1)

    def test_watchdog_scales_abs_slow_budget_for_superbatches(self) -> None:
        fake_cuda = types.SimpleNamespace(type="cuda")
        with (
            mock.patch.object(
                torch.cuda, "is_available", return_value=True, autospec=True
            ),
            mock.patch.object(
                torch.cuda, "empty_cache", autospec=True
            ) as mock_empty_cache,
            mock.patch.object(
                torch.cuda, "memory_allocated", return_value=1024**3, autospec=True
            ),
            mock.patch.object(
                torch.cuda, "memory_reserved", return_value=2 * 1024**3, autospec=True
            ),
            mock.patch.object(
                torch.cuda,
                "mem_get_info",
                return_value=(4 * 1024**3, 8 * 1024**3),
                autospec=True,
            ),
        ):
            # (a) Small batch (charts=4, 85.0ms/step) still triggers abs_slow + flush.
            wd_small = watchdog.LivePerfWatchdog()
            wd_small.record_phase2(
                1,
                2,
                "pack/small_abs_slow",
                s2_s=8.5,
                audio_s=90.0,
                max_steps=100,
                n_charts_flat=4,
                bucket_len=1024,
                graph_captures_delta=0,
                nonfinite_delta=0,
                max_streak=5,
                max_fast_jack=0.0,
                device=fake_cuda,
                progress=False,
                max_sec_per_song=0.0,
            )
            self.assertEqual(wd_small.slow_events, 1)
            mock_empty_cache.assert_called_once_with()

            # Small batch s2_s > 90s with s2_s/chart > 15s still triggers abs_slow.
            mock_empty_cache.reset_mock()
            wd_small_s2 = watchdog.LivePerfWatchdog()
            wd_small_s2.record_phase2(
                1,
                2,
                "pack/small_s2_slow",
                s2_s=95.0,
                audio_s=90.0,
                max_steps=1900,
                n_charts_flat=6,
                bucket_len=1024,
                graph_captures_delta=0,
                nonfinite_delta=0,
                max_streak=5,
                max_fast_jack=0.0,
                device=fake_cuda,
                progress=False,
                max_sec_per_song=0.0,
            )
            self.assertEqual(wd_small_s2.slow_events, 1)
            mock_empty_cache.assert_called_once_with()

            # (b) Healthy multi-arm superbatch (charts=20, 115ms/step = 5.75ms/step/ch)
            # must NOT false-trigger or flush CUDA cache.
            mock_empty_cache.reset_mock()
            wd_sb = watchdog.LivePerfWatchdog()
            wd_sb.record_phase2(
                1,
                3,
                "pack/superbatch_healthy",
                s2_s=115.0,
                audio_s=90.0,
                max_steps=1000,
                n_charts_flat=20,
                bucket_len=1024,
                graph_captures_delta=0,
                nonfinite_delta=0,
                max_streak=5,
                max_fast_jack=0.0,
                device=fake_cuda,
                progress=False,
                max_sec_per_song=0.0,
            )
            self.assertEqual(wd_sb.slow_events, 0)
            mock_empty_cache.assert_not_called()

            # (b2) Fast large superbatches (charts=60 at 250ms/step = 4.17ms/step/ch
            # and charts=100 at 315ms/step = 3.15ms/step/ch) must NOT warn or flush cache.
            for idx, (label, s2_s, charts) in enumerate(
                [
                    ("pack/superbatch_60_fast", 25.0, 60),
                    ("pack/superbatch_100_fast", 31.5, 100),
                ],
                start=2,
            ):
                wd_sb.record_phase2(
                    idx,
                    6,
                    label,
                    s2_s=s2_s,
                    audio_s=90.0,
                    max_steps=100,
                    n_charts_flat=charts,
                    bucket_len=1024,
                    graph_captures_delta=0,
                    nonfinite_delta=0,
                    max_streak=5,
                    max_fast_jack=0.0,
                    device=fake_cuda,
                    progress=False,
                    max_sec_per_song=0.0,
                )
            self.assertEqual(wd_sb.slow_events, 0)
            mock_empty_cache.assert_not_called()

            # (b3) Genuine stalls at both extremes (charts=100 at 1050ms/step = 10.5ms/step/ch
            # and charts=1 at 85ms/step) DO warn and flush cache.
            for idx, (label, s2_s, charts) in enumerate(
                [
                    ("pack/superbatch_100_stall", 105.0, 100),
                    ("pack/single_chart_stall", 8.5, 1),
                ],
                start=1,
            ):
                mock_empty_cache.reset_mock()
                wd_extreme = watchdog.LivePerfWatchdog()
                wd_extreme.record_phase2(
                    idx,
                    2,
                    label,
                    s2_s=s2_s,
                    audio_s=90.0,
                    max_steps=100,
                    n_charts_flat=charts,
                    bucket_len=1024,
                    graph_captures_delta=0,
                    nonfinite_delta=0,
                    max_streak=5,
                    max_fast_jack=0.0,
                    device=fake_cuda,
                    progress=False,
                    max_sec_per_song=0.0,
                )
                self.assertEqual(wd_extreme.slow_events, 1)
                mock_empty_cache.assert_called_once_with()

            mock_empty_cache.reset_mock()

            # (c) Genuine slowdown on large superbatch (220ms/step = 11ms/step/ch)
            # and s2_s > 300s (15.5s/ch) still trigger abs_slow + flush.
            wd_sb.record_phase2(
                2,
                3,
                "pack/superbatch_abs_slow_ms",
                s2_s=110.0,
                audio_s=90.0,
                max_steps=500,
                n_charts_flat=20,
                bucket_len=1024,
                graph_captures_delta=0,
                nonfinite_delta=0,
                max_streak=5,
                max_fast_jack=0.0,
                device=fake_cuda,
                progress=False,
                max_sec_per_song=0.0,
            )
            self.assertEqual(wd_sb.slow_events, 1)
            mock_empty_cache.assert_called_once_with()

            mock_empty_cache.reset_mock()
            wd_sb.record_phase2(
                3,
                3,
                "pack/superbatch_abs_slow_s2",
                s2_s=310.0,
                audio_s=90.0,
                max_steps=2000,
                n_charts_flat=20,
                bucket_len=1024,
                graph_captures_delta=0,
                nonfinite_delta=0,
                max_streak=5,
                max_fast_jack=0.0,
                device=fake_cuda,
                progress=False,
                max_sec_per_song=0.0,
            )
            self.assertEqual(wd_sb.slow_events, 2)
            mock_empty_cache.assert_called_once_with()

            # (c2) Relative >3x slowdown on large superbatch still triggers even below 200ms/step.
            mock_empty_cache.reset_mock()
            wd_rel = watchdog.LivePerfWatchdog()
            for idx in (1, 2):
                wd_rel.record_phase2(
                    idx,
                    3,
                    f"pack/sb_warm_{idx}",
                    s2_s=30.0,
                    audio_s=90.0,
                    max_steps=1000,
                    n_charts_flat=20,
                    bucket_len=1024,
                    graph_captures_delta=0,
                    nonfinite_delta=0,
                    max_streak=5,
                    max_fast_jack=0.0,
                    device=fake_cuda,
                    progress=False,
                    max_sec_per_song=0.0,
                )
            wd_rel.record_phase2(
                3,
                3,
                "pack/sb_rel_spike",
                s2_s=115.0,
                audio_s=90.0,
                max_steps=1000,
                n_charts_flat=20,
                bucket_len=1024,
                graph_captures_delta=0,
                nonfinite_delta=0,
                max_streak=5,
                max_fast_jack=0.0,
                device=fake_cuda,
                progress=False,
                max_sec_per_song=0.0,
            )
            self.assertEqual(wd_rel.slow_events, 1)
            mock_empty_cache.assert_called_once_with()
