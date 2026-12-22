from __future__ import annotations

import unittest

import numpy as np

from stepcovnet import beat_tracking
from stepcovnet.e2e_eval import diagnostics


class DiagnosticsTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in diagnostics.__all__))
        for sym in diagnostics.__all__:
            self.assertTrue(hasattr(diagnostics, sym), sym)

    def test_attribution_quantization_and_perf_profile(self) -> None:
        attr = diagnostics.compute_stage_attribution(
            {
                "e2e": {
                    "ev_f1_20ms": 0.70,
                    "alignment_quality": 0.85,
                    "playability_quality": 0.90,
                    "density_ratio": 1.0,
                },
                "oracle_grid": {
                    "ev_f1_20ms": 0.95,
                    "alignment_quality": 0.85,
                    "playability_quality": 0.90,
                },
                "oracle_onsets": {
                    "ev_f1_20ms": 1.0,
                    "alignment_quality": 0.90,
                    "playability_quality": 0.92,
                },
            }
        )
        self.assertEqual(attr["attribution_scope"], "full_3mode")
        self.assertEqual(attr["primary_bottleneck"], "beat_tracking")

        grid = beat_tracking.BeatGrid(
            beat_times=np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker="oracle",
        )
        qstats = diagnostics.compute_sm_quantization_stats(
            np.array([0.5, 1.0], dtype=np.float64), grid
        )
        self.assertEqual(qstats["sm_tick_collisions"], 0)

        prof = diagnostics.build_perf_profile(
            total_eval_s=12.0,
            audio_load_s=0.5,
            beat_track_s=1.0,
            stage1_s=2.0,
            stage2_s=7.0,
            scoring_s=0.5,
            cache_hits=3,
            cache_misses=1,
            n_songs=2,
        )
        self.assertEqual(prof["status"], "PASS")

    def test_build_perf_profile_workload_scaled_budget_and_info_note(self) -> None:
        large_healthy = diagnostics.build_perf_profile(
            total_eval_s=672.35,
            audio_load_s=14.61,
            beat_track_s=0.23,
            stage1_s=1.21,
            stage2_s=649.56,
            scoring_s=5.27,
            cache_hits=100,
            cache_misses=0,
            n_songs=40,
            n_charts=104,
            n_stage1_passes=2,
            n_stage2_passes=6,
            live_watchdog={
                "slow_events": 0,
                "vram_low_events": 0,
                "vram_guard_flushes": 0,
                "nonfinite_events": 0,
                "graph_captures": 30,
                "graph_hits": 190,
            },
        )
        self.assertEqual(large_healthy["status"], "PASS")
        self.assertEqual(large_healthy["warnings"], [])
        self.assertEqual(large_healthy["n_chart_decodes"], 624)
        self.assertAlmostEqual(large_healthy["eval_budget_s"], 966.0)
        self.assertAlmostEqual(
            large_healthy["sec_per_chart_decode"], 649.56 / 624.0, places=4
        )
        self.assertTrue(
            any(n.startswith("[PERF INFO]") for n in large_healthy["notes"])
        )

        small_regression = diagnostics.build_perf_profile(
            total_eval_s=95.0,
            audio_load_s=2.0,
            beat_track_s=1.0,
            stage1_s=5.0,
            stage2_s=85.0,
            scoring_s=2.0,
            cache_hits=5,
            cache_misses=0,
            n_songs=5,
            n_charts=10,
            n_stage1_passes=1,
            n_stage2_passes=1,
        )
        self.assertEqual(small_regression["status"], "WARN")
        self.assertAlmostEqual(small_regression["eval_budget_s"], 60.0)
        joined = "\n".join(small_regression["warnings"])
        self.assertIn("eval_total>60s", joined)
        self.assertIn("gen_sec_per_song>15s", joined)
        self.assertIn("sec_per_chart_decode>2.0s", joined)

    def test_build_perf_profile_promotes_watchdog_and_graph_thrashing(self) -> None:
        clean_wd = {
            "slow_events": 0,
            "vram_low_events": 0,
            "vram_guard_flushes": 0,
            "nonfinite_events": 0,
            "graph_captures": 10,
            "graph_hits": 40,
        }
        clean = diagnostics.build_perf_profile(
            total_eval_s=20.0,
            audio_load_s=1.0,
            beat_track_s=0.5,
            stage1_s=1.0,
            stage2_s=15.0,
            scoring_s=0.5,
            cache_hits=10,
            cache_misses=0,
            n_songs=10,
            n_charts=20,
            live_watchdog=clean_wd,
        )
        self.assertEqual(clean["status"], "PASS")
        self.assertEqual(clean["warnings"], [])

        for key in (
            "slow_events",
            "vram_low_events",
            "vram_guard_flushes",
            "nonfinite_events",
        ):
            bad = diagnostics.build_perf_profile(
                total_eval_s=20.0,
                audio_load_s=1.0,
                beat_track_s=0.5,
                stage1_s=1.0,
                stage2_s=15.0,
                scoring_s=0.5,
                cache_hits=10,
                cache_misses=0,
                n_songs=10,
                n_charts=20,
                live_watchdog={**clean_wd, key: 2},
            )
            self.assertEqual(bad["status"], "WARN")
            self.assertTrue(
                any(f"live_watchdog {key}=2" in w for w in bad["warnings"]),
                bad["warnings"],
            )

        thrash = diagnostics.build_perf_profile(
            total_eval_s=20.0,
            audio_load_s=1.0,
            beat_track_s=0.5,
            stage1_s=1.0,
            stage2_s=15.0,
            scoring_s=0.5,
            cache_hits=10,
            cache_misses=0,
            n_songs=10,
            n_charts=20,
            live_watchdog={**clean_wd, "graph_captures": 10, "graph_hits": 2},
        )
        self.assertEqual(thrash["status"], "WARN")
        self.assertTrue(
            any("cuda_graph_thrashing" in w for w in thrash["warnings"]),
            thrash["warnings"],
        )

    def test_check_stage1_silence_fp_multilayer_and_optional_heads(self) -> None:
        import types
        from unittest import mock

        from stepcovnet.stage1 import inference as stage1_inference

        m1 = types.SimpleNamespace(
            n_frames_per_beat=24,
            feature_dim=16,
            secondary_feature_dim=4,
            tertiary_feature_dim=2,
            n_mert_layers=2,
            preserve_primary_layers=True,
            use_spectral48_transient=True,
            use_stems48_transient=True,
            use_spectral48_44k_transient=True,
            use_stems48_44k_transient=True,
            use_beat_this_activations=True,
        )
        m2 = types.SimpleNamespace(
            n_frames_per_beat=24,
            feature_dim=16,
            secondary_feature_dim=0,
            tertiary_feature_dim=0,
            n_mert_layers=2,
            preserve_primary_layers=False,
            use_beat_this_activations=False,
        )
        wrapper = stage1_inference.OnsetEnsembleModelWrapper(
            models=(m1, m2),  # type: ignore[arg-type]
            weights=(0.5, 0.5),
        )
        captured: dict[str, object] = {}

        def _fake_predict(*_a: object, **kw: object) -> np.ndarray:
            captured.update(kw)
            return np.zeros((0,), dtype=np.float64)

        with (
            mock.patch.object(
                stage1_inference,
                "predict_itgpt_onsets_for_mert",
                side_effect=_fake_predict,
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "needs_beat_this_activations",
                return_value=True,
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "single_needs_beat_this_activations",
                return_value=False,
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "needs_stems48_transient",
                return_value=True,
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "needs_spectral48_44k_transient",
                return_value=True,
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "needs_stems48_44k_transient",
                return_value=True,
                autospec=True,
            ),
        ):
            res = diagnostics.check_stage1_silence_fp(
                wrapper,
                s1_density_clamp_band=0.1,
                s1_density_clamp_max_shift=0.5,
                s1_gap4_nms_prob_cap=0.3,
            )
        self.assertTrue(res["passed"])
        self.assertIn("beat_transient_56", captured)
        self.assertIn("beat_transient_48", captured)
        self.assertIn("beat_transient_84", captured)
        self.assertIn("beat_act_by_n_frames", captured)
        self.assertEqual(captured["s1_density_clamp_band"], 0.1)
        self.assertEqual(captured["s1_gap4_nms_prob_cap"], 0.3)

        # Also cover plain non-preserve multi-layer member, distinct cache_key, and
        # two members sharing n_frames_per_beat with beat activations enabled.
        with (
            mock.patch.object(
                stage1_inference,
                "predict_itgpt_onsets_for_mert",
                side_effect=_fake_predict,
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "needs_beat_this_activations",
                return_value=True,
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "single_needs_beat_this_activations",
                return_value=True,
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "resolve_member_ssl_cache_key",
                return_value=".alt_ssl.npy",
                autospec=True,
            ),
        ):
            res2 = diagnostics.check_stage1_silence_fp(wrapper)
        self.assertTrue(res2["passed"])
