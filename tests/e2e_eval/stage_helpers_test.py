from __future__ import annotations

import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet import beat_this_model, beat_tracking
from stepcovnet.e2e_eval import stage1_cache, stage_helpers, types


class StageHelpersTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in stage_helpers.__all__))
        for sym in stage_helpers.__all__:
            self.assertTrue(hasattr(stage_helpers, sym), sym)

    def test_density_sort_key_and_superbatch_grouping(self) -> None:
        ora = beat_tracking.BeatGrid(
            beat_times=np.arange(0.0, 2.0, 0.5, dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker="oracle",
        )
        act_half = beat_tracking.BeatGrid(
            beat_times=np.arange(0.0, 4.0, 1.0, dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=60.0,
            tracker="librosa",
        )
        scaled = stage_helpers.resolve_grid_target_density(
            1.5, oracle_grid=ora, active_grid=act_half
        )
        self.assertAlmostEqual(scaled, 3.0)

        chart = types.E2eChartGroundTruth(
            song_key="pack/s",
            normalized_id="s",
            difficulty="challenge",
            meter=10,
            gt_times_sec=np.array([0.5], dtype=np.float64),
            gt_arrow_codes=np.array([1], dtype=np.int64),
            n_gt_beats=4,
            target_density=1.0,
            gt_beats=np.array([1.0], dtype=np.float64),
        )
        song = types.E2eSongGroup(
            song_key="pack/s",
            normalized_id="s",
            audio_path="s.ogg",
            oracle_grid=ora,
            gt_bpm=120.0,
            charts=(chart,),
        )
        onsets_map = {"e2e": [np.array([0.5, 1.0], dtype=np.float64)]}
        bucket_len, max_onsets, song_key = stage_helpers.song_stage2_sort_key(
            song, onsets_map
        )
        self.assertEqual(bucket_len, 1024)
        self.assertEqual(max_onsets, 2)
        self.assertEqual(song_key, "pack/s")

        groups = stage_helpers.group_phase2_superbatches(
            [(song, {"e2e": ora}, onsets_map)],
            modes=("e2e",),
            n_seeds=1,
            stage2_batch_size=8,
            device=torch.device("cpu"),
        )
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0][0], 1024)

        cache = stage1_cache.E2eStage1Cache(None)
        grid = stage_helpers.resolve_grid_for_mode(
            song,
            mode=types.MODE_ORACLE_GRID,
            decoding=types.E2eDecodingConfig(),
            cache=cache,
            device=torch.device("cpu"),
        )
        self.assertIs(grid, ora)

        captured_kw: dict[str, object] = {}

        def _fake_pack(*_args: object, **kwargs: object) -> tuple[dict, object]:
            captured_kw.update(kwargs)
            return {"challenge:10:0": np.array([0.5], dtype=np.float64)}, ora

        with mock.patch.object(
            beat_tracking,
            "predict_itgpt_pack_from_audio",
            side_effect=_fake_pack,
            autospec=True,
        ):
            stage_helpers.resolve_song_onsets_for_mode(
                song,
                mode=types.MODE_ORACLE_GRID,
                grid=ora,
                onset_model=object(),
                decoding=types.E2eDecodingConfig(
                    subslot_offset_scale=1.0,
                    s1_density_clamp_band=0.04,
                    s1_density_clamp_max_shift=0.9,
                    s1_gap4_nms_prob_cap=0.75,
                    s1_quiet_rel_db=-18.0,
                    s1_quiet_window_sec=0.3,
                ),
                cache=cache,
                device=torch.device("cpu"),
            )
        self.assertEqual(captured_kw.get("subslot_offset_scale"), 1.0)
        self.assertEqual(captured_kw.get("s1_density_clamp_band"), 0.04)
        self.assertEqual(captured_kw.get("s1_density_clamp_max_shift"), 0.9)
        self.assertEqual(captured_kw.get("s1_gap4_nms_prob_cap"), 0.75)
        self.assertEqual(captured_kw.get("s1_quiet_rel_db"), -18.0)
        self.assertEqual(captured_kw.get("s1_quiet_window_sec"), 0.3)

        default_kw: dict[str, object] = {}
        stage_helpers.append_s1_pack_kwargs(default_kw, types.E2eDecodingConfig())
        self.assertNotIn("s1_quiet_rel_db", default_kw)
        self.assertNotIn("s1_quiet_window_sec", default_kw)

        # Stage-1 hold probs are also requested when only s1_hold_rate_control > 0.
        captured_rc_kw: dict[str, object] = {}

        def _fake_pack_rc(*_args: object, **kwargs: object) -> tuple[dict, object]:
            captured_rc_kw.update(kwargs)
            if isinstance(kwargs.get("out_hold_probs"), dict):
                kwargs["out_hold_probs"]["challenge:10:0"] = np.array(
                    [0.3], dtype=np.float32
                )
            return {"challenge:10:0": np.array([0.5], dtype=np.float64)}, ora

        out_hp: list[np.ndarray | None] = []
        with (
            mock.patch.object(
                beat_tracking,
                "onset_model_supports_hold_probs",
                return_value=True,
                autospec=True,
            ),
            mock.patch.object(
                beat_tracking,
                "predict_itgpt_pack_from_audio",
                side_effect=_fake_pack_rc,
                autospec=True,
            ),
        ):
            stage_helpers.resolve_song_onsets_for_mode(
                song,
                mode=types.MODE_E2E,
                grid=ora,
                onset_model=object(),
                decoding=types.E2eDecodingConfig(
                    selection_s1_hold_prior_alpha=0.0,
                    selection_s1_hold_rate_control=0.5,
                ),
                cache=stage1_cache.E2eStage1Cache(None),
                device=torch.device("cpu"),
                out_hold_probs=out_hp,
            )
        self.assertIn("out_hold_probs", captured_rc_kw)
        self.assertEqual(len(out_hp), 1)
        assert out_hp[0] is not None
        np.testing.assert_allclose(out_hp[0], np.array([0.3], dtype=np.float32))

    def test_should_compile_step_inductor_long_seq_and_overrides(self) -> None:
        # Short bucket (< 2048) stays eager unless repeated >= min_bucket_count.
        self.assertFalse(stage_helpers.should_compile_step_inductor(1024, 1))
        self.assertFalse(stage_helpers.should_compile_step_inductor(1024, 2))
        self.assertTrue(stage_helpers.should_compile_step_inductor(1024, 3))
        # Long-sequence bucket (>= 2048) auto-compiles even on single super-batch.
        self.assertTrue(stage_helpers.should_compile_step_inductor(2048, 1))
        self.assertTrue(stage_helpers.should_compile_step_inductor(2560, 1))
        # Configurable threshold and explicit overrides.
        self.assertFalse(
            stage_helpers.should_compile_step_inductor(2048, 1, long_seq_bucket_len=0)
        )
        self.assertFalse(
            stage_helpers.should_compile_step_inductor(2048, 5, override=False)
        )
        self.assertTrue(
            stage_helpers.should_compile_step_inductor(1024, 1, override=True)
        )
        # Large ensembles (>= 6 models) auto-compile at bucket_len >= 1024.
        self.assertTrue(
            stage_helpers.should_compile_step_inductor(1024, 1, ensemble_size=8)
        )
        self.assertFalse(
            stage_helpers.should_compile_step_inductor(
                1024, 1, long_seq_bucket_len=0, ensemble_size=8
            )
        )
        self.assertEqual(
            stage_helpers.resolve_arrow_ensemble_size(
                type("_Ens", (), {"members": [1, 2, 3, 4, 5, 6, 7, 8]})()
            ),
            8,
        )

    def test_set_arrow_model_device_and_release_beat_this_cache(self) -> None:
        class _MiniArrow(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lin = torch.nn.Linear(4, 4)

        m = _MiniArrow()
        wrapper = type("_Wrap", (), {"model": m})()
        # Already on CPU -> returns False (no redundant move).
        self.assertFalse(stage_helpers.set_arrow_model_device(wrapper, "cpu"))
        self.assertFalse(stage_helpers.set_arrow_model_device(object(), "cpu"))
        beat_this_model.load_cached_bundle.cache_clear()
        stage_helpers.release_beat_this_cuda_cache()

    def test_resolve_song_onsets_cache_misses_when_beat_grid_changes(self) -> None:
        ora = beat_tracking.BeatGrid(
            beat_times=np.linspace(0.0, 176.0, 353, dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker="oracle",
        )
        grid_353 = beat_tracking.BeatGrid(
            beat_times=np.linspace(0.0, 176.0, 353, dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker="beat_this",
        )
        grid_408 = beat_tracking.BeatGrid(
            beat_times=np.linspace(0.0, 176.0, 408, dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=138.7,
            tracker="beat_this",
        )
        chart = types.E2eChartGroundTruth(
            song_key="pack/right_osiris",
            normalized_id="right_osiris",
            difficulty="challenge",
            meter=10,
            gt_times_sec=np.array([0.5], dtype=np.float64),
            gt_arrow_codes=np.array([1], dtype=np.int64),
            n_gt_beats=353,
            target_density=1.0,
            gt_beats=np.array([1.0], dtype=np.float64),
        )
        song = types.E2eSongGroup(
            song_key="pack/right_osiris",
            normalized_id="right_osiris",
            audio_path="right_osiris.ogg",
            oracle_grid=ora,
            gt_bpm=120.0,
            charts=(chart,),
        )
        calls: list[int] = []

        def _fake_pack(*_args: object, **kwargs: object) -> tuple[dict, object]:
            used_grid = kwargs["beat_grid"]
            assert isinstance(used_grid, beat_tracking.BeatGrid)
            n_beats = int(used_grid.beat_times.size)
            calls.append(n_beats)
            out_hp = kwargs.get("out_hold_probs")
            if isinstance(out_hp, dict):
                out_hp["challenge:10:0"] = np.array(
                    [0.25 if n_beats == 353 else 0.75], dtype=np.float32
                )
            return (
                {
                    "challenge:10:0": np.array(
                        [0.5 if n_beats == 353 else 0.4], dtype=np.float64
                    )
                },
                used_grid,
            )

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(
                beat_tracking,
                "onset_model_supports_hold_probs",
                return_value=True,
                autospec=True,
            ),
            mock.patch.object(
                beat_tracking,
                "predict_itgpt_pack_from_audio",
                side_effect=_fake_pack,
                autospec=True,
            ),
        ):
            cache = stage1_cache.E2eStage1Cache(tmp, onset_fingerprint="fp1")
            decoding = types.E2eDecodingConfig(selection_s1_hold_prior_alpha=1.0)

            hp_first: list[np.ndarray | None] = []
            onsets_first = stage_helpers.resolve_song_onsets_for_mode(
                song,
                mode=types.MODE_E2E,
                grid=grid_353,
                onset_model=object(),
                decoding=decoding,
                cache=cache,
                device=torch.device("cpu"),
                out_hold_probs=hp_first,
            )
            self.assertEqual(calls, [353])
            np.testing.assert_allclose(onsets_first[0], np.array([0.5]))

            # Repeat with identical 353-beat grid -> cache hit (no new Stage-1 call).
            hp_repeat: list[np.ndarray | None] = []
            onsets_repeat = stage_helpers.resolve_song_onsets_for_mode(
                song,
                mode=types.MODE_E2E,
                grid=grid_353,
                onset_model=object(),
                decoding=decoding,
                cache=cache,
                device=torch.device("cpu"),
                out_hold_probs=hp_repeat,
            )
            self.assertEqual(calls, [353])
            np.testing.assert_allclose(onsets_repeat[0], np.array([0.5]))

            # Switch to 408-beat grid -> cache miss (recomputes instead of stale 353).
            hp_408: list[np.ndarray | None] = []
            onsets_408 = stage_helpers.resolve_song_onsets_for_mode(
                song,
                mode=types.MODE_E2E,
                grid=grid_408,
                onset_model=object(),
                decoding=decoding,
                cache=cache,
                device=torch.device("cpu"),
                out_hold_probs=hp_408,
            )
            self.assertEqual(calls, [353, 408])
            np.testing.assert_allclose(onsets_408[0], np.array([0.4]))
            assert hp_408[0] is not None
            np.testing.assert_allclose(hp_408[0], np.array([0.75], dtype=np.float32))
