from __future__ import annotations

import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet import beat_tracking
from stepcovnet.beat_tracking.beat_this import model as beat_this_model
from stepcovnet.e2e_eval import stage1_cache, stage_helpers, types
from stepcovnet.stage1 import inference as stage1_inference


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
            stage1_inference,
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
                stage1_inference,
                "onset_model_supports_hold_probs",
                return_value=True,
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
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
        # Short bucket (< 2048) stays pure CUDAGraph unless repeated >= min_bucket_count (4).
        self.assertFalse(stage_helpers.should_compile_step_inductor(1024, 1))
        self.assertFalse(stage_helpers.should_compile_step_inductor(1024, 2))
        self.assertFalse(stage_helpers.should_compile_step_inductor(1024, 3))
        self.assertTrue(stage_helpers.should_compile_step_inductor(1024, 4))
        # Singleton long-sequence bucket (bucket_count=1) must not pay unamortized Inductor compile.
        self.assertFalse(stage_helpers.should_compile_step_inductor(2048, 1))
        self.assertFalse(stage_helpers.should_compile_step_inductor(2560, 1))
        self.assertFalse(
            stage_helpers.should_compile_step_inductor(2048, 1, ensemble_size=10)
        )
        self.assertFalse(
            stage_helpers.should_compile_step_inductor(1024, 3, ensemble_size=10)
        )
        # Multi-batch long-sequence buckets (>= 2048, >= 2 super-batches) enable Inductor.
        self.assertTrue(stage_helpers.should_compile_step_inductor(2048, 2))
        self.assertTrue(stage_helpers.should_compile_step_inductor(2560, 2))
        self.assertTrue(
            stage_helpers.should_compile_step_inductor(2048, 2, ensemble_size=10)
        )
        # Compile cost scales with ensemble_size so sub-4096 step buckets stay eager.
        self.assertFalse(
            stage_helpers.should_compile_step_inductor(
                1024, 3, ensemble_size=1, total_steps=2453
            )
        )
        self.assertFalse(
            stage_helpers.should_compile_step_inductor(
                1024, 3, ensemble_size=10, total_steps=2453
            )
        )
        self.assertFalse(
            stage_helpers.should_compile_step_inductor(
                1024, 3, ensemble_size=10, total_steps=2000
            )
        )
        self.assertFalse(
            stage_helpers.should_compile_step_inductor(
                1024, 4, ensemble_size=10, total_steps=400
            )
        )
        self.assertTrue(
            stage_helpers.should_compile_step_inductor(
                1024, 5, ensemble_size=10, total_steps=4800
            )
        )
        self.assertTrue(
            stage_helpers.should_compile_step_inductor(
                1024, 4, ensemble_size=1, total_steps=4096
            )
        )
        self.assertTrue(
            stage_helpers.should_compile_step_inductor(
                2048, 2, ensemble_size=10, total_steps=3200
            )
        )
        self.assertFalse(
            stage_helpers.should_compile_step_inductor(
                1536, 1, ensemble_size=10, total_steps=1535
            )
        )
        # Configurable threshold and explicit overrides.
        self.assertFalse(
            stage_helpers.should_compile_step_inductor(2048, 2, long_seq_bucket_len=0)
        )
        self.assertFalse(
            stage_helpers.should_compile_step_inductor(
                1024, 3, long_seq_bucket_len=0, ensemble_size=8
            )
        )
        self.assertTrue(
            stage_helpers.should_compile_step_inductor(2048, 4, long_seq_bucket_len=0)
        )
        self.assertFalse(
            stage_helpers.should_compile_step_inductor(2048, 5, override=False)
        )
        self.assertFalse(
            stage_helpers.should_compile_step_inductor(
                1024, 5, override=False, ensemble_size=10
            )
        )
        self.assertTrue(
            stage_helpers.should_compile_step_inductor(1024, 1, override=True)
        )
        self.assertTrue(
            stage_helpers.should_compile_step_inductor(2048, 1, override=True)
        )
        self.assertEqual(
            stage_helpers.resolve_arrow_ensemble_size(
                type("_Ens", (), {"members": [1, 2, 3, 4, 5, 6, 7, 8]})()
            ),
            8,
        )

    def test_song_stage2_sort_key_intermediate_512_buckets(self) -> None:
        ora = beat_tracking.BeatGrid(
            beat_times=np.arange(0.0, 2.0, 0.5, dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker="oracle",
        )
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
        for n_onsets, exp_bucket in (
            (1024, 1024),
            (1025, 1536),
            (1535, 1536),
            (1536, 1536),
            (1537, 2048),
            (2049, 2560),
        ):
            b_len, _, _ = stage_helpers.song_stage2_sort_key(
                song, {"e2e": [np.zeros((n_onsets,), dtype=np.float64)]}
            )
            self.assertEqual(b_len, exp_bucket)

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
                stage1_inference,
                "onset_model_supports_hold_probs",
                return_value=True,
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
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

    def test_resolve_phase1_for_songs_prefetches_rms_env_for_next_song(self) -> None:
        import pathlib

        ora = beat_tracking.BeatGrid(
            beat_times=np.arange(0.0, 2.0, 0.5, dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker="oracle",
        )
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
        with tempfile.TemporaryDirectory() as tmp:
            a1 = pathlib.Path(tmp) / "s1.ogg"
            a2 = pathlib.Path(tmp) / "s2.ogg"
            a1.write_bytes(b"stub1")
            a2.write_bytes(b"stub2")
            songs = [
                types.E2eSongGroup(
                    song_key="pack/s1",
                    normalized_id="s1",
                    audio_path=str(a1),
                    oracle_grid=ora,
                    gt_bpm=120.0,
                    charts=(chart,),
                ),
                types.E2eSongGroup(
                    song_key="pack/s2",
                    normalized_id="s2",
                    audio_path=str(a2),
                    oracle_grid=ora,
                    gt_bpm=120.0,
                    charts=(chart,),
                ),
            ]
            seen_prefetched_s2: list[bool] = []
            sentinel_rms = (
                np.array([0.5], dtype=np.float64),
                np.array([0.0], dtype=np.float64),
                0.5,
            )

            def _fake_rms(path: str, **_kw: object):
                return sentinel_rms if str(path) == str(a2) else None

            def _fake_resolve(song_arg, **_kw: object):
                if song_arg.song_key == "pack/s2":
                    p_cache = stage1_inference.get_active_phase1_audio_cache()
                    seen_prefetched_s2.append(
                        p_cache is not None and str(a2) in p_cache["rms_env"]
                    )
                return [np.array([0.5], dtype=np.float64)]

            timings = {"beat_track_s": 0.0, "stage1_s": 0.0, "mode_elapsed:e2e": 0.0}
            with (
                mock.patch.object(
                    stage_helpers.onset_envelope,
                    "load_audio_rms_envelope",
                    side_effect=_fake_rms,
                    autospec=True,
                ),
                mock.patch.object(
                    stage_helpers,
                    "resolve_grid_for_mode",
                    return_value=ora,
                    autospec=True,
                ),
                mock.patch.object(
                    stage_helpers,
                    "resolve_song_onsets_for_mode",
                    side_effect=_fake_resolve,
                    autospec=True,
                ),
            ):
                items = stage_helpers.resolve_phase1_for_songs(
                    songs,
                    modes=(types.MODE_E2E,),
                    decoding=types.E2eDecodingConfig(),
                    onset_model=object(),
                    cache=stage1_cache.E2eStage1Cache(None),
                    device=torch.device("cpu"),
                    timings_targets=(timings,),
                )
            self.assertEqual(len(items), 2)
            self.assertEqual(seen_prefetched_s2, [True])

    def test_resolve_song_onsets_caches_hold_end_probs_backward_compat(self) -> None:
        ora = beat_tracking.BeatGrid(
            beat_times=np.arange(0.0, 2.0, 0.5, dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker="oracle",
        )
        chart = types.E2eChartGroundTruth(
            song_key="pack/s_he",
            normalized_id="s_he",
            difficulty="challenge",
            meter=10,
            gt_times_sec=np.array([0.5, 1.0], dtype=np.float64),
            gt_arrow_codes=np.array([1, 4], dtype=np.int64),
            n_gt_beats=4,
            target_density=1.0,
            gt_beats=np.array([1.0, 2.0], dtype=np.float64),
        )
        song = types.E2eSongGroup(
            song_key="pack/s_he",
            normalized_id="s_he",
            audio_path="s_he.ogg",
            oracle_grid=ora,
            gt_bpm=120.0,
            charts=(chart,),
        )
        pack_calls: list[dict[str, object]] = []

        def _fake_pack(*_args: object, **kwargs: object) -> tuple[dict, object]:
            pack_calls.append(dict(kwargs))
            if isinstance(kwargs.get("out_hold_probs"), dict):
                kwargs["out_hold_probs"]["challenge:10:0"] = np.array(
                    [0.3, 0.4], dtype=np.float32
                )
            if isinstance(kwargs.get("out_hold_end_probs"), dict):
                kwargs["out_hold_end_probs"]["challenge:10:0"] = np.array(
                    [0.85, 0.25], dtype=np.float32
                )
            return {"challenge:10:0": np.array([0.5, 1.0], dtype=np.float64)}, ora

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(
                stage1_inference,
                "onset_model_supports_hold_probs",
                return_value=True,
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "onset_model_supports_hold_end_probs",
                return_value=True,
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "predict_itgpt_pack_from_audio",
                side_effect=_fake_pack,
                autospec=True,
            ),
        ):
            cache = stage1_cache.E2eStage1Cache(tmp, onset_fingerprint="fp_he")
            # 1) Default s1_hold_end_alpha=0.0 populates onsets & hold_probs and, because the
            # model has an active hold_end head, opportunistically caches hold_end_probs
            # (without returning them to the caller).
            hp_0: list[np.ndarray | None] = []
            he_0: list[np.ndarray | None] = []
            stage_helpers.resolve_song_onsets_for_mode(
                song,
                mode=types.MODE_E2E,
                grid=ora,
                onset_model=object(),
                decoding=types.E2eDecodingConfig(s1_hold_end_alpha=0.0),
                cache=cache,
                device=torch.device("cpu"),
                out_hold_probs=hp_0,
                out_hold_end_probs=he_0,
            )
            self.assertEqual(len(pack_calls), 1)
            self.assertIn("out_hold_end_probs", pack_calls[0])
            self.assertEqual(he_0, [None])

            # 2) Enabling s1_hold_end_alpha=1.5 afterwards is a 100% cache HIT
            # (no second Stage-1 pack call).
            hp_1: list[np.ndarray | None] = []
            he_1: list[np.ndarray | None] = []
            stage_helpers.resolve_song_onsets_for_mode(
                song,
                mode=types.MODE_E2E,
                grid=ora,
                onset_model=object(),
                decoding=types.E2eDecodingConfig(s1_hold_end_alpha=1.5),
                cache=cache,
                device=torch.device("cpu"),
                out_hold_probs=hp_1,
                out_hold_end_probs=he_1,
            )
            self.assertEqual(len(pack_calls), 1)
            assert he_1[0] is not None
            np.testing.assert_allclose(
                he_1[0], np.array([0.85, 0.25], dtype=np.float32)
            )

            he_2: list[np.ndarray | None] = []
            stage_helpers.resolve_song_onsets_for_mode(
                song,
                mode=types.MODE_E2E,
                grid=ora,
                onset_model=object(),
                decoding=types.E2eDecodingConfig(s1_hold_end_alpha=1.5),
                cache=cache,
                device=torch.device("cpu"),
                out_hold_end_probs=he_2,
            )
            self.assertEqual(len(pack_calls), 1)
            assert he_2[0] is not None
            np.testing.assert_allclose(
                he_2[0], np.array([0.85, 0.25], dtype=np.float32)
            )

    def _he_cache_fixture(self) -> tuple[types.E2eSongGroup, beat_tracking.BeatGrid]:
        ora = beat_tracking.BeatGrid(
            beat_times=np.arange(0.0, 2.0, 0.5, dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker="oracle",
        )
        chart = types.E2eChartGroundTruth(
            song_key="pack/s_he2",
            normalized_id="s_he2",
            difficulty="challenge",
            meter=10,
            gt_times_sec=np.array([0.5, 1.0], dtype=np.float64),
            gt_arrow_codes=np.array([1, 4], dtype=np.int64),
            n_gt_beats=4,
            target_density=1.0,
            gt_beats=np.array([1.0, 2.0], dtype=np.float64),
        )
        song = types.E2eSongGroup(
            song_key="pack/s_he2",
            normalized_id="s_he2",
            audio_path="s_he2.ogg",
            oracle_grid=ora,
            gt_bpm=120.0,
            charts=(chart,),
        )
        return song, ora

    def test_onset_cache_miss_always_stores_hold_end_probs_when_head_active(
        self,
    ) -> None:
        song, ora = self._he_cache_fixture()
        pack_calls: list[dict[str, object]] = []

        def _fake_pack(*_args: object, **kwargs: object) -> tuple[dict, object]:
            pack_calls.append(dict(kwargs))
            he_out = kwargs.get("out_hold_end_probs")
            if isinstance(he_out, dict):
                he_out["challenge:10:0"] = np.array([0.7, 0.2], dtype=np.float32)
            return {"challenge:10:0": np.array([0.5, 1.0], dtype=np.float64)}, ora

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(
                stage1_inference,
                "onset_model_supports_hold_end_probs",
                return_value=True,
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "predict_itgpt_pack_from_audio",
                side_effect=_fake_pack,
                autospec=True,
            ),
        ):
            cache = stage1_cache.E2eStage1Cache(tmp, onset_fingerprint="fp_he2")
            # Alpha 0.0 and no out_hold_end_probs requested: still collect + persist.
            stage_helpers.resolve_song_onsets_for_mode(
                song,
                mode=types.MODE_E2E,
                grid=ora,
                onset_model=object(),
                decoding=types.E2eDecodingConfig(s1_hold_end_alpha=0.0),
                cache=cache,
                device=torch.device("cpu"),
            )
            self.assertEqual(len(pack_calls), 1)
            self.assertIn("out_hold_end_probs", pack_calls[0])
            stored = cache.load_hold_end_probs(
                song_key=song.song_key,
                difficulty="challenge",
                meter=10,
                target_density=1.0,
                beat_mode=types.MODE_E2E,
                beat_times=ora.beat_times,
            )
            assert stored is not None
            np.testing.assert_allclose(stored, np.array([0.7, 0.2], dtype=np.float32))

            # Later run enabling alpha > 0: full Stage-1 cache HIT, zero model calls.
            he_out: list[np.ndarray | None] = []
            stage_helpers.resolve_song_onsets_for_mode(
                song,
                mode=types.MODE_E2E,
                grid=ora,
                onset_model=object(),
                decoding=types.E2eDecodingConfig(s1_hold_end_alpha=0.6),
                cache=cache,
                device=torch.device("cpu"),
                out_hold_end_probs=he_out,
            )
            self.assertEqual(len(pack_calls), 1)
            assert he_out[0] is not None
            np.testing.assert_allclose(
                he_out[0], np.array([0.7, 0.2], dtype=np.float32)
            )

    def test_onset_cache_miss_skips_hold_end_probs_without_active_head(self) -> None:
        song, ora = self._he_cache_fixture()
        pack_calls: list[dict[str, object]] = []

        def _fake_pack(*_args: object, **kwargs: object) -> tuple[dict, object]:
            pack_calls.append(dict(kwargs))
            return {"challenge:10:0": np.array([0.5, 1.0], dtype=np.float64)}, ora

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(
                stage1_inference,
                "onset_model_supports_hold_end_probs",
                return_value=False,
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "predict_itgpt_pack_from_audio",
                side_effect=_fake_pack,
                autospec=True,
            ),
        ):
            cache = stage1_cache.E2eStage1Cache(tmp, onset_fingerprint="fp_he3")
            stage_helpers.resolve_song_onsets_for_mode(
                song,
                mode=types.MODE_E2E,
                grid=ora,
                onset_model=object(),
                decoding=types.E2eDecodingConfig(s1_hold_end_alpha=0.0),
                cache=cache,
                device=torch.device("cpu"),
            )
            self.assertEqual(len(pack_calls), 1)
            self.assertNotIn("out_hold_end_probs", pack_calls[0])
            self.assertIsNone(
                cache.load_hold_end_probs(
                    song_key=song.song_key,
                    difficulty="challenge",
                    meter=10,
                    target_density=1.0,
                    beat_mode=types.MODE_E2E,
                    beat_times=ora.beat_times,
                )
            )

    def test_oracle_onsets_subsets_ensemble_for_aux_only(self) -> None:
        song, ora = self._he_cache_fixture()
        ens = stage1_inference.OnsetEnsembleModelWrapper(
            models=(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)),
            weights=(0.5, 0.5),
            hold_weights=(0.0, 1.0),
        )
        seen_models: list[object] = []

        def _fake_pack(
            _audio: str, model: object, **_kwargs: object
        ) -> tuple[dict, object]:
            seen_models.append(model)
            return (
                {"challenge:10:0": np.array([0.5, 1.0], dtype=np.float64)},
                ora,
            )

        with (
            mock.patch.object(
                stage1_inference,
                "onset_model_supports_hold_probs",
                return_value=True,
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "predict_itgpt_pack_from_audio",
                side_effect=_fake_pack,
                autospec=True,
            ),
        ):
            hold_out: list[np.ndarray | None] = []
            stage_helpers.resolve_song_onsets_for_mode(
                song,
                mode=types.MODE_ORACLE_ONSETS,
                grid=ora,
                onset_model=ens,
                decoding=types.E2eDecodingConfig(selection_s1_hold_prior_alpha=1.0),
                cache=stage1_cache.E2eStage1Cache(None),
                device=torch.device("cpu"),
                out_hold_probs=hold_out,
            )
        self.assertEqual(len(seen_models), 1)
        sub = seen_models[0]
        self.assertIsInstance(sub, stage1_inference.OnsetEnsembleModelWrapper)
        assert isinstance(sub, stage1_inference.OnsetEnsembleModelWrapper)
        self.assertEqual(len(sub.models), 1)
        self.assertIs(sub.models[0], ens.models[1])

    def test_stage_helpers_remaining_branches(self) -> None:
        import pathlib
        import types as py_types

        ora = beat_tracking.BeatGrid(
            beat_times=np.arange(0.0, 2.0, 0.5, dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker="oracle",
        )
        short_grid = py_types.SimpleNamespace(
            beat_times=np.array([0.0], dtype=np.float64)
        )
        flat_grid = py_types.SimpleNamespace(
            beat_times=np.array([0.0, 0.0], dtype=np.float64)
        )
        self.assertEqual(
            stage_helpers.resolve_grid_target_density(
                1.5,
                oracle_grid=short_grid,
                active_grid=ora,  # type: ignore[arg-type]
            ),
            1.5,
        )
        self.assertEqual(
            stage_helpers.resolve_grid_target_density(
                1.5,
                oracle_grid=flat_grid,
                active_grid=ora,  # type: ignore[arg-type]
            ),
            1.5,
        )

        chart = types.E2eChartGroundTruth(
            song_key="pack/sh",
            normalized_id="sh",
            difficulty="challenge",
            meter=10,
            gt_times_sec=np.array([0.5, 1.0], dtype=np.float64),
            gt_arrow_codes=np.array([1, 4], dtype=np.int64),
            n_gt_beats=4,
            target_density=1.0,
            gt_beats=np.array([1.0, 2.0], dtype=np.float64),
        )
        song = types.E2eSongGroup(
            song_key="pack/sh",
            normalized_id="sh",
            audio_path="sh.ogg",
            oracle_grid=ora,
            gt_bpm=120.0,
            charts=(chart,),
        )

        # ORACLE_ONSETS with all aux heads (cache MISS -> save -> cache HIT) + slot grids cleared.
        def _fake_pack_all(*_a: object, **kw: object) -> tuple[dict, object]:
            if isinstance(kw.get("out_hold_probs"), dict):
                kw["out_hold_probs"]["challenge:10:0"] = np.array(
                    [0.2, 0.8], dtype=np.float32
                )
            if isinstance(kw.get("out_hold_end_probs"), dict):
                kw["out_hold_end_probs"]["challenge:10:0"] = np.array(
                    [0.7, 0.3], dtype=np.float32
                )
            if isinstance(kw.get("out_jump_probs"), dict):
                kw["out_jump_probs"]["challenge:10:0"] = np.array(
                    [0.1, 0.9], dtype=np.float32
                )
            if isinstance(kw.get("out_slot_prob_grids"), dict):
                kw["out_slot_prob_grids"]["challenge:10:0"] = np.full(
                    (4, 48), 0.5, dtype=np.float32
                )
            return {"challenge:10:0": np.array([0.5, 1.0], dtype=np.float64)}, ora

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(
                stage1_inference,
                "onset_model_supports_hold_probs",
                return_value=True,
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "onset_model_supports_hold_end_probs",
                return_value=True,
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "onset_model_supports_jump_probs",
                return_value=True,
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "predict_itgpt_pack_from_audio",
                side_effect=_fake_pack_all,
                autospec=True,
            ) as mock_pack,
        ):
            cache = stage1_cache.E2eStage1Cache(tmp, onset_fingerprint="fp_all")
            dec = types.E2eDecodingConfig(
                selection_s1_hold_prior_alpha=1.0,
                s1_hold_end_alpha=1.0,
                selection_s1_jump_prior_alpha=1.0,
                joint_rerank_lambda=0.3,
            )
            hp_o: list[np.ndarray | None] = []
            he_o: list[np.ndarray | None] = []
            jp_o: list[np.ndarray | None] = []
            sg_o: list[np.ndarray | None] = []
            # ORACLE_ONSETS miss -> computes & saves hold/hold_end/jump, clears slot_grids.
            stage_helpers.resolve_song_onsets_for_mode(
                song,
                mode=types.MODE_ORACLE_ONSETS,
                grid=ora,
                onset_model=object(),
                decoding=dec,
                cache=cache,
                device=torch.device("cpu"),
                out_hold_probs=hp_o,
                out_hold_end_probs=he_o,
                out_jump_probs=jp_o,
                out_slot_prob_grids=sg_o,
            )
            self.assertEqual(sg_o, [None])
            self.assertIsNotNone(hp_o[0])
            self.assertIsNotNone(he_o[0])
            self.assertIsNotNone(jp_o[0])
            self.assertEqual(mock_pack.call_count, 1)

            # Second ORACLE_ONSETS call is a full cache HIT.
            stage_helpers.resolve_song_onsets_for_mode(
                song,
                mode=types.MODE_ORACLE_ONSETS,
                grid=ora,
                onset_model=object(),
                decoding=dec,
                cache=cache,
                device=torch.device("cpu"),
                out_hold_probs=hp_o,
                out_hold_end_probs=he_o,
                out_jump_probs=jp_o,
            )
            self.assertEqual(mock_pack.call_count, 1)

            # MODE_E2E with all aux heads + slot_prob_grids: miss -> saves -> HIT!
            stage_helpers.resolve_song_onsets_for_mode(
                song,
                mode=types.MODE_E2E,
                grid=ora,
                onset_model=object(),
                decoding=dec,
                cache=cache,
                device=torch.device("cpu"),
                out_hold_probs=hp_o,
                out_hold_end_probs=he_o,
                out_jump_probs=jp_o,
                out_slot_prob_grids=sg_o,
            )
            self.assertEqual(mock_pack.call_count, 2)
            self.assertIsNotNone(sg_o[0])
            stage_helpers.resolve_song_onsets_for_mode(
                song,
                mode=types.MODE_E2E,
                grid=ora,
                onset_model=object(),
                decoding=dec,
                cache=cache,
                device=torch.device("cpu"),
                out_hold_probs=hp_o,
                out_hold_end_probs=he_o,
                out_jump_probs=jp_o,
                out_slot_prob_grids=sg_o,
            )
            self.assertEqual(mock_pack.call_count, 2)

            # Cached onsets with missing aux probs triggers query_times_by_difficulty & invalid 1D slot grid dropped.
            cache2 = stage1_cache.E2eStage1Cache(tmp, onset_fingerprint="fp_q")
            cache2.save_onsets(
                np.array([0.5, 1.0], dtype=np.float64),
                song_key=song.song_key,
                difficulty=chart.difficulty,
                meter=chart.meter,
                target_density=chart.target_density,
                beat_mode=types.MODE_E2E,
                beat_times=ora.beat_times,
            )

            def _fake_pack_1d_sg(*_a: object, **kw: object) -> tuple[dict, object]:
                if isinstance(kw.get("out_slot_prob_grids"), dict):
                    kw["out_slot_prob_grids"]["challenge:10:0"] = np.zeros(
                        (4,), dtype=np.float32
                    )
                return {}, ora

            mock_pack.side_effect = _fake_pack_1d_sg
            stage_helpers.resolve_song_onsets_for_mode(
                song,
                mode=types.MODE_E2E,
                grid=ora,
                onset_model=object(),
                decoding=dec,
                cache=cache2,
                device=torch.device("cpu"),
                out_hold_probs=hp_o,
                out_hold_end_probs=he_o,
                out_jump_probs=jp_o,
                out_slot_prob_grids=sg_o,
            )
            self.assertEqual(sg_o, [None])
            self.assertEqual(hp_o, [None])
            self.assertEqual(he_o, [None])
            self.assertEqual(jp_o, [None])

            # ORACLE_ONSETS with want_holds=want_hold_ends=want_jumps=True but pack returns empty dicts.
            cache_ora_e = stage1_cache.E2eStage1Cache(tmp, onset_fingerprint="fp_ora_e")
            mock_pack.side_effect = lambda *_a, **_kw: ({}, ora)
            stage_helpers.resolve_song_onsets_for_mode(
                song,
                mode=types.MODE_ORACLE_ONSETS,
                grid=ora,
                onset_model=object(),
                decoding=dec,
                cache=cache_ora_e,
                device=torch.device("cpu"),
                out_hold_probs=hp_o,
                out_hold_end_probs=he_o,
                out_jump_probs=jp_o,
            )
            self.assertEqual(hp_o, [None])
            self.assertEqual(he_o, [None])
            self.assertEqual(jp_o, [None])

            # ORACLE_ONSETS with no aux outputs passed (out_* = None).
            stage_helpers.resolve_song_onsets_for_mode(
                song,
                mode=types.MODE_ORACLE_ONSETS,
                grid=ora,
                onset_model=object(),
                decoding=types.E2eDecodingConfig(),
                cache=cache_ora_e,
                device=torch.device("cpu"),
            )

            # ORACLE_ONSETS with only hold_end_probs requested (want_holds=False, out_hold_probs=None).
            cache_ora_he = stage1_cache.E2eStage1Cache(
                tmp, onset_fingerprint="fp_ora_he"
            )
            mock_pack.side_effect = _fake_pack_all
            stage_helpers.resolve_song_onsets_for_mode(
                song,
                mode=types.MODE_ORACLE_ONSETS,
                grid=ora,
                onset_model=object(),
                decoding=types.E2eDecodingConfig(s1_hold_end_alpha=1.0),
                cache=cache_ora_he,
                device=torch.device("cpu"),
                out_hold_end_probs=he_o,
            )
            self.assertIsNotNone(he_o[0])

            # ORACLE_ONSETS with cache hit on hold_probs + miss on hold_end/jump, and
            # ORACLE_ONSETS with only hold_probs requested.
            cache_ora_m = stage1_cache.E2eStage1Cache(tmp, onset_fingerprint="fp_ora_m")
            cache_ora_m.save_hold_probs(
                np.array([0.5, 0.5], dtype=np.float32),
                song_key=song.song_key,
                difficulty=chart.difficulty,
                meter=chart.meter,
                target_density=chart.target_density,
                beat_mode=types.MODE_ORACLE_ONSETS,
                beat_times=ora.beat_times,
            )
            stage_helpers.resolve_song_onsets_for_mode(
                song,
                mode=types.MODE_ORACLE_ONSETS,
                grid=ora,
                onset_model=object(),
                decoding=types.E2eDecodingConfig(selection_s1_hold_prior_alpha=1.0),
                cache=cache_ora_m,
                device=torch.device("cpu"),
                out_hold_probs=hp_o,
            )
            self.assertIsNotNone(hp_o[0])
            stage_helpers.resolve_song_onsets_for_mode(
                song,
                mode=types.MODE_ORACLE_ONSETS,
                grid=ora,
                onset_model=object(),
                decoding=dec,
                cache=cache_ora_m,
                device=torch.device("cpu"),
                out_hold_probs=hp_o,
                out_hold_end_probs=he_o,
                out_jump_probs=jp_o,
            )
            self.assertIsNotNone(hp_o[0])

            # Opportunistic hold_end/jump cache when pack returns wrong size (skipped).
            cache3 = stage1_cache.E2eStage1Cache(tmp, onset_fingerprint="fp_opp")
            mock_pack.side_effect = _fake_pack_all
            stage_helpers.resolve_song_onsets_for_mode(
                song,
                mode=types.MODE_E2E,
                grid=ora,
                onset_model=object(),
                decoding=types.E2eDecodingConfig(),
                cache=cache3,
                device=torch.device("cpu"),
            )
            # MODE_E2E with want_slot_grids=True when pack omits slot_prob_grids entry.
            cache_nosg = stage1_cache.E2eStage1Cache(tmp, onset_fingerprint="fp_nosg")
            mock_pack.side_effect = lambda *_a, **_kw: (
                {"challenge:10:0": np.array([0.5, 1.0], dtype=np.float64)},
                ora,
            )
            stage_helpers.resolve_song_onsets_for_mode(
                song,
                mode=types.MODE_E2E,
                grid=ora,
                onset_model=object(),
                decoding=types.E2eDecodingConfig(joint_rerank_lambda=0.3),
                cache=cache_nosg,
                device=torch.device("cpu"),
                out_slot_prob_grids=sg_o,
            )
            self.assertEqual(sg_o, [None])
            self.assertIsNotNone(
                cache3.load_jump_probs(
                    song_key=song.song_key,
                    difficulty=chart.difficulty,
                    meter=chart.meter,
                    target_density=chart.target_density,
                    beat_mode=types.MODE_E2E,
                    beat_times=ora.beat_times,
                )
            )

            # Opportunistic cache skips when aux array is missing or wrong length.
            cache4 = stage1_cache.E2eStage1Cache(tmp, onset_fingerprint="fp_opp_bad")

            def _fake_pack_bad_aux(*_a: object, **kw: object) -> tuple[dict, object]:
                if isinstance(kw.get("out_hold_end_probs"), dict):
                    kw["out_hold_end_probs"]["challenge:10:0"] = np.array(
                        [0.1], dtype=np.float32
                    )
                return {"challenge:10:0": np.array([0.5, 1.0], dtype=np.float64)}, ora

            mock_pack.side_effect = _fake_pack_bad_aux
            stage_helpers.resolve_song_onsets_for_mode(
                song,
                mode=types.MODE_E2E,
                grid=ora,
                onset_model=object(),
                decoding=types.E2eDecodingConfig(),
                cache=cache4,
                device=torch.device("cpu"),
            )
            self.assertIsNone(
                cache4.load_hold_end_probs(
                    song_key=song.song_key,
                    difficulty=chart.difficulty,
                    meter=chart.meter,
                    target_density=chart.target_density,
                    beat_mode=types.MODE_E2E,
                    beat_times=ora.beat_times,
                )
            )
            cache5 = stage1_cache.E2eStage1Cache(tmp, onset_fingerprint="fp_opp_none")
            mock_pack.side_effect = lambda *_a, **_kw: (
                {"challenge:10:0": np.array([0.5, 1.0], dtype=np.float64)},
                ora,
            )
            stage_helpers.resolve_song_onsets_for_mode(
                song,
                mode=types.MODE_E2E,
                grid=ora,
                onset_model=object(),
                decoding=types.E2eDecodingConfig(),
                cache=cache5,
                device=torch.device("cpu"),
            )
            self.assertIsNone(
                cache5.load_hold_end_probs(
                    song_key=song.song_key,
                    difficulty=chart.difficulty,
                    meter=chart.meter,
                    target_density=chart.target_density,
                    beat_mode=types.MODE_E2E,
                    beat_times=ora.beat_times,
                )
            )
            cache6 = stage1_cache.E2eStage1Cache(tmp, onset_fingerprint="fp_opp_jpbad")

            def _fake_pack_bad_jp(*_a: object, **kw: object) -> tuple[dict, object]:
                if isinstance(kw.get("out_jump_probs"), dict):
                    kw["out_jump_probs"]["challenge:10:0"] = np.array(
                        [0.1], dtype=np.float32
                    )
                return {"challenge:10:0": np.array([0.5, 1.0], dtype=np.float64)}, ora

            mock_pack.side_effect = _fake_pack_bad_jp
            stage_helpers.resolve_song_onsets_for_mode(
                song,
                mode=types.MODE_E2E,
                grid=ora,
                onset_model=object(),
                decoding=types.E2eDecodingConfig(),
                cache=cache6,
                device=torch.device("cpu"),
            )
            self.assertIsNone(
                cache6.load_jump_probs(
                    song_key=song.song_key,
                    difficulty=chart.difficulty,
                    meter=chart.meter,
                    target_density=chart.target_density,
                    beat_mode=types.MODE_E2E,
                    beat_times=ora.beat_times,
                )
            )

        # resolve_phase1_for_songs: prefetch SSL + 44k + 22k audio, None onset_model, out_slot_prob_grids_by_song,
        # and pending prefetch cancellation when exiting early.
        with tempfile.TemporaryDirectory() as tmp:
            a1 = pathlib.Path(tmp) / "s1.ogg"
            a2 = pathlib.Path(tmp) / "s2.ogg"
            a1.write_bytes(b"1")
            a2.write_bytes(b"2")
            ssl_sfx = beat_tracking.DEFAULT_MERT_CACHE_SUFFIX
            a2.with_suffix(ssl_sfx).write_bytes(b"ssl")
            s1 = types.E2eSongGroup("p/s1", "s1", str(a1), ora, 120.0, (chart,))
            s2 = types.E2eSongGroup("p/s2", "s2", str(a2), ora, 120.0, (chart,))
            out_sg: dict[str, dict[str, list[np.ndarray | None]]] = {}
            with (
                mock.patch.object(
                    stage_helpers.onset_envelope,
                    "load_audio_rms_envelope",
                    return_value=None,
                    autospec=True,
                ),
                mock.patch.object(
                    stage_helpers.onset_models,
                    "needs_spectral48_44k_transient",
                    return_value=True,
                    autospec=True,
                ),
                mock.patch.object(
                    stage_helpers.onset_models,
                    "needs_spectral48_transient",
                    return_value=True,
                    autospec=True,
                ),
                mock.patch.object(
                    stage_helpers.onset_models,
                    "load_or_extract_mert_for_audio",
                    return_value=np.zeros((2, 4), dtype=np.float32),
                    autospec=True,
                ),
                mock.patch.object(
                    stage_helpers.beat_tracking,
                    "load_mono_audio_cached",
                    return_value=(np.zeros((4,), dtype=np.float32), 22050),
                    autospec=True,
                ),
                mock.patch.object(
                    stage_helpers,
                    "resolve_grid_for_mode",
                    return_value=ora,
                    autospec=True,
                ),
                mock.patch.object(
                    stage_helpers,
                    "resolve_song_onsets_for_mode",
                    return_value=[np.array([0.5, 1.0])],
                    autospec=True,
                ),
            ):
                stage_helpers.resolve_phase1_for_songs(
                    [s1, s2],
                    modes=(types.MODE_E2E,),
                    decoding=types.E2eDecodingConfig(),
                    onset_model=object(),
                    cache=stage1_cache.E2eStage1Cache(None),
                    device=torch.device("cpu"),
                    timings_targets=(
                        {"beat_track_s": 0.0, "stage1_s": 0.0, "mode_elapsed:e2e": 0.0},
                    ),
                    out_slot_prob_grids_by_song=out_sg,
                )
            self.assertIn("p/s1", out_sg)
            # Also cover get_active_phase1_audio_cache returning None and mismatched prefetch path.
            with (
                mock.patch.object(
                    stage_helpers.onset_models,
                    "get_active_phase1_audio_cache",
                    return_value=None,
                    autospec=True,
                ),
                mock.patch.object(
                    stage_helpers,
                    "resolve_grid_for_mode",
                    return_value=ora,
                    autospec=True,
                ),
                mock.patch.object(
                    stage_helpers,
                    "resolve_song_onsets_for_mode",
                    return_value=[np.array([0.5, 1.0])],
                    autospec=True,
                ),
            ):
                stage_helpers.resolve_phase1_for_songs(
                    [s1],
                    modes=(types.MODE_E2E,),
                    decoding=types.E2eDecodingConfig(),
                    onset_model=object(),
                    cache=stage1_cache.E2eStage1Cache(None),
                    device=torch.device("cpu"),
                    timings_targets=(
                        {"beat_track_s": 0.0, "stage1_s": 0.0, "mode_elapsed:e2e": 0.0},
                    ),
                )
            # Also cover onset_model=None and error cancelling pending prefetch.
            with (
                mock.patch.object(
                    stage_helpers.onset_envelope,
                    "load_audio_rms_envelope",
                    return_value=None,
                    autospec=True,
                ),
                mock.patch.object(
                    stage_helpers,
                    "resolve_grid_for_mode",
                    side_effect=RuntimeError("boom"),
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, "boom"),
            ):
                stage_helpers.resolve_phase1_for_songs(
                    [s1, s2],
                    modes=(types.MODE_E2E,),
                    decoding=types.E2eDecodingConfig(),
                    onset_model=None,
                    cache=stage1_cache.E2eStage1Cache(None),
                    device=torch.device("cpu"),
                    timings_targets=(
                        {"beat_track_s": 0.0, "stage1_s": 0.0, "mode_elapsed:e2e": 0.0},
                    ),
                )
