from __future__ import annotations

import unittest
from unittest import mock

import numpy as np
from torch import nn

from stepcovnet import beat_tracking
from stepcovnet.generator import arrow_models, pack_decode, selection_audio
from stepcovnet.stage2 import config as selection_config
from stepcovnet.stage2 import datasets as selection_datasets
from stepcovnet.stage2 import evaluation as selection_eval


class PackDecodeTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in pack_decode.__all__))
        for sym in pack_decode.__all__:
            self.assertTrue(hasattr(pack_decode, sym), sym)

    def test_decode_arrows_and_pack_mocked(self) -> None:
        exp = selection_config.SelectionExperimentConfig(
            dataset=selection_config.SelectionDatasetConfig(
                training_index_path="dummy.json",
                audio_feature_type="none",
            ),
            model=selection_config.SelectionModelConfig(),
            run=selection_config.SelectionRunConfig(),
        )
        wrap = arrow_models.SelectionArrowModelWrapper(
            model=nn.Linear(4, 4), experiment=exp
        )
        pre = selection_audio.PreloadedSelectionAudio(
            sel_pair=(wrap.model, exp),
            sel_ens=None,
            song_audio=None,
            song_audio_map=None,
        )
        grid = beat_tracking.BeatGrid(
            beat_times=np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker="oracle",
        )
        empty_t, empty_c = pack_decode.decode_arrows_for_onsets(
            np.zeros((0,), dtype=np.float64),
            arrow_model=wrap,
            audio_path="song.ogg",
            bpm=120,
            beat_grid=grid,
            difficulty="challenge",
            meter=10,
            target_density=1.0,
            preloaded_audio=pre,
        )
        self.assertEqual(empty_t.size, 0)
        self.assertEqual(empty_c.size, 0)

        with mock.patch.object(
            selection_eval,
            "generate_charts_autoregressive_batched",
            return_value=[np.array([1, 4], dtype=np.int64)],
            autospec=True,
        ):
            res = pack_decode.decode_pack_arrows_for_onsets(
                [(np.array([0.5, 1.0], dtype=np.float64), "challenge", 10, 1.0)],
                arrow_model=wrap,
                audio_path="song.ogg",
                bpm=120,
                beat_grid=grid,
                preloaded_audio=pre,
            )
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0][1].tolist(), [1, 4])

        # Unsorted onsets + aligned Stage-1 hold probs are sorted together and forwarded.
        captured: dict[str, object] = {}

        def _capture_generate(
            model: object,
            charts: list[object],
            experiment: object,
            **kwargs: object,
        ) -> list[np.ndarray]:
            del model, experiment
            captured["charts"] = charts
            captured["kwargs"] = kwargs
            return [np.array([1, 4], dtype=np.int64)]

        with mock.patch.object(
            selection_eval,
            "generate_charts_autoregressive_batched",
            side_effect=_capture_generate,
            autospec=True,
        ):
            pack_decode.decode_pack_arrows_for_onsets(
                [(np.array([1.0, 0.5], dtype=np.float64), "challenge", 10, 1.0)],
                arrow_model=wrap,
                audio_path="song.ogg",
                bpm=120,
                beat_grid=grid,
                preloaded_audio=pre,
                s1_hold_start_probs=[np.array([0.85, 0.15], dtype=np.float32)],
                selection_s1_hold_prior_alpha=1.25,
                selection_s1_hold_prior_center=0.30,
                selection_note_kind_temperature=0.55,
            )
        charts_arg = captured["charts"]
        assert isinstance(charts_arg, list) and len(charts_arg) == 1
        hp = getattr(charts_arg[0], "s1_hold_start_probs", None)
        assert hp is not None
        np.testing.assert_allclose(hp, np.array([0.15, 0.85], dtype=np.float32))
        kw_arg = captured["kwargs"]
        assert isinstance(kw_arg, dict)
        self.assertAlmostEqual(float(kw_arg["s1_hold_prior_alpha"]), 1.25)
        self.assertAlmostEqual(float(kw_arg["s1_hold_prior_center"]), 0.30)
        self.assertAlmostEqual(float(kw_arg["note_kind_temperature"]), 0.55)

        # Solo decode_arrows_for_onsets forwards note_kind_temperature & s1_slot_probs.
        solo_captured: dict[str, object] = {}

        def _capture_solo(
            model: object,
            chart: object,
            experiment: object,
            **kwargs: object,
        ) -> np.ndarray:
            del model, experiment
            solo_captured["chart"] = chart
            solo_captured["kwargs"] = kwargs
            return np.array([1, 4], dtype=np.int64)

        with mock.patch.object(
            selection_eval,
            "generate_chart_autoregressive",
            side_effect=_capture_solo,
            autospec=True,
        ):
            pack_decode.decode_arrows_for_onsets(
                np.array([1.0, 0.5], dtype=np.float64),
                arrow_model=wrap,
                audio_path="song.ogg",
                bpm=120,
                beat_grid=grid,
                difficulty="easy",
                meter=4,
                target_density=1.0,
                preloaded_audio=pre,
                s1_hold_start_probs=np.array([0.80, 0.40], dtype=np.float32),
                s1_slot_probs=np.array([0.95, 0.55], dtype=np.float32),
                selection_s1_hold_prior_per_diff=True,
                selection_s1_slot_prob_gate=0.80,
                selection_note_kind_temperature=0.55,
                selection_rate_control_bands="cp0",
                selection_s1_hold_rate_control=0.6,
                selection_s1_hold_rc_gate=0.05,
            )
        solo_ch = solo_captured["chart"]
        assert isinstance(solo_ch, selection_datasets.SelectionChart)
        solo_kw = solo_captured["kwargs"]
        assert isinstance(solo_kw, dict)
        self.assertAlmostEqual(float(solo_kw["note_kind_temperature"]), 0.55)
        self.assertAlmostEqual(float(solo_kw["s1_hold_prior_center"]), 0.12)
        self.assertAlmostEqual(float(solo_kw["s1_hold_rate_control"]), 0.6)
        self.assertAlmostEqual(float(solo_kw["s1_hold_rc_gate"]), 0.05)
        assert solo_ch.s1_slot_probs is not None
        np.testing.assert_allclose(
            solo_ch.s1_slot_probs,
            np.array([0.55, 0.95], dtype=np.float32),
        )
        assert solo_ch.s1_hold_start_probs is not None
        np.testing.assert_allclose(
            solo_ch.s1_hold_start_probs,
            np.array([0.0, 0.80], dtype=np.float32),
            atol=1e-5,
        )

        # Ensemble per_chart_decoding & per-diff calibration forwarding.
        ens = arrow_models.SelectionEnsembleArrowModelWrapper(
            members=(wrap, wrap), weights=(0.5, 0.5), blend_mode="probs"
        )
        ens_pre = selection_audio.PreloadedSelectionAudio(
            sel_pair=None,
            sel_ens=ens,
            song_audio=None,
            song_audio_map={
                selection_audio.selection_audio_cache_key(exp): None,
            },
        )
        ens_captured: dict[str, object] = {}

        def _capture_ens(
            loaded_models: object,
            charts_per_chart: list[list[object]],
            weights: object,
            **kwargs: object,
        ) -> list[np.ndarray]:
            del loaded_models, weights
            ens_captured["charts"] = charts_per_chart
            ens_captured["kwargs"] = kwargs
            return [np.array([1, 4], dtype=np.int64) for _ in charts_per_chart]

        with mock.patch.object(
            selection_eval,
            "generate_charts_ensemble_autoregressive_batched",
            side_effect=_capture_ens,
            autospec=True,
        ):
            pack_decode.decode_pack_arrows_for_onsets(
                [
                    (np.array([0.5, 1.0], dtype=np.float64), "easy", 4, 1.0),
                    (np.array([0.5, 1.0], dtype=np.float64), "medium", 6, 1.5),
                ],
                arrow_model=ens,
                audio_path="song.ogg",
                bpm=120,
                beat_grid=grid,
                preloaded_audio=ens_pre,
                s1_hold_start_probs=[
                    np.array([0.50, 0.50], dtype=np.float32),
                    np.array([0.50, 0.50], dtype=np.float32),
                ],
                s1_slot_probs=[
                    np.array([0.50, 0.95], dtype=np.float32),
                    np.array([0.90, 0.90], dtype=np.float32),
                ],
                per_chart_decoding=[
                    {
                        "note_kind_temperature": 0.45,
                        "s1_hold_prior_per_diff": True,
                        "s1_slot_prob_gate": 0.80,
                    },
                    {
                        "note_kind_temperature": 0.65,
                        "s1_hold_prior_per_diff": True,
                        "s1_slot_prob_gate": 0.80,
                    },
                ],
            )
        ens_kw = ens_captured["kwargs"]
        assert isinstance(ens_kw, dict)
        pcd = ens_kw["per_chart_decoding"]
        assert isinstance(pcd, list) and len(pcd) == 2
        self.assertAlmostEqual(float(pcd[0]["note_kind_temperature"]), 0.45)
        self.assertAlmostEqual(float(pcd[0]["s1_hold_prior_center"]), 0.12)
        self.assertAlmostEqual(float(pcd[1]["note_kind_temperature"]), 0.65)
        self.assertAlmostEqual(float(pcd[1]["s1_hold_prior_center"]), 0.18)

    def test_decode_pack_deduplicates_ensemble_chart_construction(self) -> None:
        exp = selection_config.SelectionExperimentConfig(
            dataset=selection_config.SelectionDatasetConfig(
                training_index_path="dummy.json",
                audio_feature_type="none",
            ),
            model=selection_config.SelectionModelConfig(),
            run=selection_config.SelectionRunConfig(),
        )
        wrap = arrow_models.SelectionArrowModelWrapper(
            model=nn.Linear(4, 4), experiment=exp
        )
        ens = arrow_models.SelectionEnsembleArrowModelWrapper(
            members=(wrap, wrap, wrap), weights=(0.4, 0.3, 0.3), blend_mode="probs"
        )
        ens_pre = selection_audio.PreloadedSelectionAudio(
            sel_pair=None,
            sel_ens=ens,
            song_audio=None,
            song_audio_map={selection_audio.selection_audio_cache_key(exp): None},
        )
        grid = beat_tracking.BeatGrid(
            beat_times=np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker="oracle",
        )
        onsets = np.array([0.5, 1.0], dtype=np.float64)
        with (
            mock.patch.object(
                selection_audio,
                "build_selection_chart_for_onsets",
                wraps=selection_audio.build_selection_chart_for_onsets,
                autospec=True,
            ) as build_spy,
            mock.patch.object(
                selection_eval,
                "generate_charts_ensemble_autoregressive_batched",
                return_value=[np.array([1, 4], dtype=np.int64)] * 3,
                autospec=True,
            ) as gen_mock,
        ):
            res = pack_decode.decode_pack_arrows_for_onsets(
                [
                    (onsets, "challenge", 10, 1.0),
                    (onsets, "challenge", 10, 1.0),
                    (onsets, "challenge", 10, 1.0),
                ],
                arrow_model=ens,
                audio_path="song.ogg",
                bpm=120,
                beat_grid=grid,
                preloaded_audio=ens_pre,
                selection_weight_int8=True,
            )
        self.assertEqual(len(res), 3)
        # 3 identical chart specs x 3 members sharing audio key -> built once!
        self.assertEqual(build_spy.call_count, 1)
        self.assertTrue(bool(gen_mock.call_args.kwargs["weight_int8"]))

    def test_solo_forwards_jump_priors_stream_damping_and_lookahead_int8(self) -> None:
        exp = selection_config.SelectionExperimentConfig(
            dataset=selection_config.SelectionDatasetConfig(
                training_index_path="dummy.json",
                audio_feature_type="none",
            ),
            model=selection_config.SelectionModelConfig(),
            run=selection_config.SelectionRunConfig(),
        )
        wrap = arrow_models.SelectionArrowModelWrapper(
            model=nn.Linear(4, 4), experiment=exp
        )
        pre = selection_audio.PreloadedSelectionAudio(
            sel_pair=(wrap.model, exp),
            sel_ens=None,
            song_audio=None,
            song_audio_map=None,
        )
        grid = beat_tracking.BeatGrid(
            beat_times=np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker="oracle",
        )
        # 1) decode_pack_arrows_for_onsets (solo, no lookahead) forwards s1_jump_probs,
        # s1_jump_prior_alpha/center, and activates stream_jump_damping from per_chart_decoding.
        captured_batched: dict[str, object] = {}

        def _capture_batched(
            _m: object, charts: list[object], _exp: object, **kwargs: object
        ) -> list[np.ndarray]:
            captured_batched["charts"] = charts
            captured_batched["kwargs"] = kwargs
            captured_batched["stream_damp"] = (
                selection_eval.sampling.get_active_stream_jump_damping()[0]
            )
            return [np.array([1, 4], dtype=np.int64)]

        with mock.patch.object(
            selection_eval,
            "generate_charts_autoregressive_batched",
            side_effect=_capture_batched,
            autospec=True,
        ):
            pack_decode.decode_pack_arrows_for_onsets(
                [(np.array([1.0, 0.5], dtype=np.float64), "challenge", 10, 1.0)],
                arrow_model=wrap,
                audio_path="song.ogg",
                bpm=120,
                beat_grid=grid,
                preloaded_audio=pre,
                s1_jump_probs=[np.array([0.9, 0.2], dtype=np.float32)],
                stage2a_posteriors=[
                    np.array([[1.0, 0.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0, 0.0]])
                ],
                selection_s1_jump_prior_alpha=1.4,
                selection_s1_jump_prior_center=0.35,
                per_chart_decoding=[{"stream_jump_damping": 0.65}],
            )
            with self.assertRaises(ValueError):
                pack_decode.decode_pack_arrows_for_onsets(
                    [(np.array([1.0, 0.5], dtype=np.float64), "challenge", 10, 1.0)],
                    arrow_model=wrap,
                    audio_path="song.ogg",
                    bpm=120,
                    beat_grid=grid,
                    preloaded_audio=pre,
                    stage2a_posteriors=[np.zeros((3, 5), dtype=np.float32)],
                )
        ch0 = captured_batched["charts"][0]  # type: ignore[index]
        assert ch0.s1_jump_probs is not None
        np.testing.assert_allclose(
            ch0.s1_jump_probs, np.array([0.2, 0.9], dtype=np.float32)
        )
        kw0 = captured_batched["kwargs"]
        assert isinstance(kw0, dict)
        self.assertAlmostEqual(float(kw0["s1_jump_prior_alpha"]), 1.4)
        self.assertAlmostEqual(float(kw0["s1_jump_prior_center"]), 0.35)
        self.assertAlmostEqual(float(captured_batched["stream_damp"]), 0.65)

        # 2) decode_pack_arrows_for_onsets (solo, lookahead) forwards weight_int8 & jump priors.
        captured_la: dict[str, object] = {}

        def _capture_la(
            _ms: object, charts: list[list[object]], _ws: object, **kwargs: object
        ) -> list[np.ndarray]:
            captured_la["charts"] = charts
            captured_la["kwargs"] = kwargs
            return [np.array([1, 4], dtype=np.int64)]

        with mock.patch.object(
            selection_eval,
            "generate_charts_ensemble_autoregressive_batched",
            side_effect=_capture_la,
            autospec=True,
        ):
            pack_decode.decode_pack_arrows_for_onsets(
                [(np.array([0.5, 1.0], dtype=np.float64), "challenge", 10, 1.0)],
                arrow_model=wrap,
                audio_path="song.ogg",
                bpm=120,
                beat_grid=grid,
                preloaded_audio=pre,
                s1_jump_probs=[np.array([0.2, 0.9], dtype=np.float32)],
                selection_s1_jump_prior_alpha=1.1,
                selection_s1_jump_prior_center=0.30,
                selection_hold_lookahead=2,
                selection_mbr_beam=4,
                selection_weight_int8=True,
            )
        la_kw = captured_la["kwargs"]
        assert isinstance(la_kw, dict)
        self.assertTrue(bool(la_kw["weight_int8"]))
        self.assertAlmostEqual(float(la_kw["s1_jump_prior_alpha"]), 1.1)
        self.assertAlmostEqual(float(la_kw["s1_jump_prior_center"]), 0.30)

        # 3) decode_arrows_for_onsets forwards s1_jump_probs & s1_jump_prior_alpha/center.
        solo_captured: dict[str, object] = {}

        def _capture_solo_single(
            _m: object, chart: object, _exp: object, **kwargs: object
        ) -> np.ndarray:
            solo_captured["chart"] = chart
            solo_captured["kwargs"] = kwargs
            return np.array([1, 4], dtype=np.int64)

        with mock.patch.object(
            selection_eval,
            "generate_chart_autoregressive",
            side_effect=_capture_solo_single,
            autospec=True,
        ):
            pack_decode.decode_arrows_for_onsets(
                np.array([1.0, 0.5], dtype=np.float64),
                arrow_model=wrap,
                audio_path="song.ogg",
                bpm=120,
                beat_grid=grid,
                difficulty="challenge",
                meter=10,
                target_density=1.0,
                preloaded_audio=pre,
                s1_jump_probs=np.array([0.85, 0.15], dtype=np.float32),
                selection_s1_jump_prior_alpha=1.2,
                selection_s1_jump_prior_center=0.40,
            )
        solo_ch = solo_captured["chart"]
        assert isinstance(solo_ch, selection_datasets.SelectionChart)
        assert solo_ch.s1_jump_probs is not None
        np.testing.assert_allclose(
            solo_ch.s1_jump_probs, np.array([0.15, 0.85], dtype=np.float32)
        )
        solo_kw = solo_captured["kwargs"]
        assert isinstance(solo_kw, dict)
        self.assertAlmostEqual(float(solo_kw["s1_jump_prior_alpha"]), 1.2)
        self.assertAlmostEqual(float(solo_kw["s1_jump_prior_center"]), 0.40)

    def test_pack_decode_isolates_per_chart_motif_prior_alpha(self) -> None:
        exp = selection_config.SelectionExperimentConfig(
            dataset=selection_config.SelectionDatasetConfig(
                training_index_path="dummy.json",
                audio_feature_type="none",
            ),
            model=selection_config.SelectionModelConfig(),
            run=selection_config.SelectionRunConfig(),
        )
        grid = beat_tracking.BeatGrid(
            beat_times=np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker="oracle",
        )
        wrap_solo = arrow_models.SelectionArrowModelWrapper(
            model=nn.Linear(4, 4),
            experiment=exp,
        )
        pre_solo = selection_audio.PreloadedSelectionAudio(
            sel_pair=(wrap_solo.model, exp),
            sel_ens=None,
            song_audio=None,
            song_audio_map=None,
        )
        seen_solo: list[float] = []
        solo_calls = 0

        def _cap_solo(
            _ms: object, charts: list[list[object]], _ws: object, **_kw: object
        ) -> list[np.ndarray]:
            nonlocal solo_calls
            solo_calls += 1
            seen_solo.extend(
                float(getattr(v[0], "motif_prior_alpha", -1.0)) for v in charts
            )
            return [np.array([1, 4], dtype=np.int64) for _ in charts]

        with mock.patch.object(
            selection_eval,
            "generate_charts_ensemble_autoregressive_batched",
            side_effect=_cap_solo,
            autospec=True,
        ):
            pack_decode.decode_pack_arrows_for_onsets(
                [
                    (np.array([0.5, 1.0], dtype=np.float64), "challenge", 10, 1.0),
                    (np.array([0.5, 1.0], dtype=np.float64), "challenge", 10, 1.0),
                ],
                arrow_model=wrap_solo,
                audio_path="song.ogg",
                bpm=120,
                beat_grid=grid,
                preloaded_audio=pre_solo,
                selection_motif_alpha=0.25,
                per_chart_decoding=[
                    {"motif_prior_alpha": 0.0},
                    {"motif_prior_alpha": 1.5},
                ],
            )
        self.assertEqual(solo_calls, 1)
        self.assertEqual(seen_solo, [0.0, 1.5])

        ens_wrap = arrow_models.SelectionEnsembleArrowModelWrapper(
            members=(wrap_solo,), weights=(1.0,), blend_mode="probs"
        )
        akey = selection_audio.selection_audio_cache_key(exp)
        pre_ens = selection_audio.PreloadedSelectionAudio(
            sel_pair=None,
            sel_ens=ens_wrap,
            song_audio=None,
            song_audio_map={akey: None},
        )
        seen_ens: list[float] = []

        def _cap_ens(
            _ms: object, charts: list[list[object]], _ws: object, **_kw: object
        ) -> list[np.ndarray]:
            seen_ens.extend(
                float(getattr(v[0], "motif_prior_alpha", -1.0)) for v in charts
            )
            return [np.array([1, 4], dtype=np.int64) for _ in charts]

        with mock.patch.object(
            selection_eval,
            "generate_charts_ensemble_autoregressive_batched",
            side_effect=_cap_ens,
            autospec=True,
        ):
            pack_decode.decode_pack_arrows_for_onsets(
                [
                    (np.array([0.5, 1.0], dtype=np.float64), "challenge", 10, 1.0),
                    (np.array([0.5, 1.0], dtype=np.float64), "challenge", 10, 1.0),
                ],
                arrow_model=ens_wrap,
                audio_path="song.ogg",
                bpm=120,
                beat_grid=grid,
                preloaded_audio=pre_ens,
                selection_motif_alpha=0.0,
                per_chart_decoding=[
                    {"motif_prior_alpha": 0.0},
                    {"motif_prior_alpha": 1.25},
                ],
            )
        self.assertEqual(seen_ens, [0.0, 1.25])

    def test_pack_decode_solo_prob_alignment_validation(self) -> None:
        exp = selection_config.SelectionExperimentConfig(
            dataset=selection_config.SelectionDatasetConfig(
                training_index_path="dummy.json",
                audio_feature_type="none",
            ),
            model=selection_config.SelectionModelConfig(),
            run=selection_config.SelectionRunConfig(),
        )
        wrap_solo = arrow_models.SelectionArrowModelWrapper(
            model=nn.Linear(4, 4), experiment=exp
        )
        grid = beat_tracking.BeatGrid(
            beat_times=np.arange(0.0, 4.0, 0.5, dtype=np.float64),
            downbeat_times=np.array([0.0, 2.0], dtype=np.float64),
            bpm=120.0,
            tracker=beat_tracking.TRACKER_LIBROSA,
        )
        with self.assertRaisesRegex(ValueError, "length"):
            pack_decode.decode_pack_arrows_for_onsets(
                [(np.array([0.5, 1.0]), "challenge", 10, 1.0)],
                arrow_model=wrap_solo,
                audio_path="song.ogg",
                bpm=120,
                beat_grid=grid,
                s1_hold_start_probs=[np.zeros(2), np.zeros(2)],
            )
        with self.assertRaisesRegex(ValueError, "length"):
            pack_decode.decode_arrows_for_onsets(
                np.array([0.5, 1.0]),
                arrow_model=wrap_solo,
                audio_path="song.ogg",
                bpm=120,
                beat_grid=grid,
                difficulty="challenge",
                meter=10,
                target_density=1.0,
                s1_hold_start_probs=np.zeros(5),
            )

        # Mismatched sequence args in decode_pack_arrows_for_onsets (231..247).
        specs = [(np.array([0.5, 1.0]), "challenge", 10, 1.0)]
        for kw in (
            {"beat_grids": [grid, grid]},
            {"seeds": [1, 2]},
            {"audio_paths": ["a.ogg", "b.ogg"]},
            {"preloaded_audios": []},
            {"per_chart_decoding": [{}, {}]},
        ):
            with self.assertRaisesRegex(ValueError, "length"):
                pack_decode.decode_pack_arrows_for_onsets(
                    specs,
                    arrow_model=wrap_solo,
                    audio_path="song.ogg",
                    bpm=120,
                    beat_grid=grid,
                    **kw,  # type: ignore[arg-type]
                )

        # All-empty onsets return empty results immediately (344).
        empty_res = pack_decode.decode_pack_arrows_for_onsets(
            [(np.zeros(0), "challenge", 10, 1.0)],
            arrow_model=wrap_solo,
            audio_path="song.ogg",
            bpm=120,
            beat_grid=grid,
        )
        self.assertEqual(empty_res[0][0].size, 0)

        # Per-chart s1_hold_prior_jump_guard validated (262).
        with mock.patch.object(
            selection_eval,
            "generate_charts_autoregressive_batched",
            return_value=[np.array([1, 4], dtype=np.int64)],
            autospec=True,
        ):
            out = pack_decode.decode_pack_arrows_for_onsets(
                specs,
                arrow_model=wrap_solo,
                audio_path="song.ogg",
                bpm=120,
                beat_grid=grid,
                preloaded_audio=selection_audio.PreloadedSelectionAudio(
                    sel_pair=(wrap_solo.model, exp),
                    sel_ens=None,
                    song_audio=None,
                    song_audio_map=None,
                ),
                per_chart_decoding=[{"s1_hold_prior_jump_guard": "none"}],
            )
        self.assertEqual(out[0][1].tolist(), [1, 4])

    def test_plan_bucket_aligned_chunks_and_inductor_forwarding(self) -> None:
        from stepcovnet.stage2.evaluation import ensemble_prepare

        self.assertEqual(ensemble_prepare.resolve_batch_bucket_size(1), 16)
        self.assertEqual(ensemble_prepare.resolve_batch_bucket_size(16), 16)
        self.assertEqual(ensemble_prepare.resolve_batch_bucket_size(17), 24)
        self.assertEqual(ensemble_prepare.resolve_batch_bucket_size(24), 24)
        self.assertEqual(ensemble_prepare.resolve_batch_bucket_size(25), 32)
        self.assertEqual(ensemble_prepare.resolve_batch_bucket_size(32), 32)
        self.assertEqual(ensemble_prepare.resolve_batch_bucket_size(33), 48)

        self.assertEqual(pack_decode.plan_bucket_aligned_chunks([], 32), [])
        self.assertEqual(
            pack_decode.plan_bucket_aligned_chunks([100] * 16, 32), [(0, 16)]
        )
        # 5 diffs x N=8 = 40 sorted charts split 16+24 (100% bucket occupancy,
        # 910 serial steps vs 1170 for naive 32+8).
        five_diff_n8 = [150] * 8 + [260] * 8 + [380] * 8 + [520] * 8 + [650] * 8
        chunks_40 = pack_decode.plan_bucket_aligned_chunks(five_diff_n8, 32)
        self.assertEqual(chunks_40, [(0, 16), (16, 40)])
        cost_planned = sum(
            (max(five_diff_n8[a:b]) + 32)
            * (32 + ensemble_prepare.resolve_batch_bucket_size(b - a))
            for a, b in chunks_40
        )
        cost_naive = (max(five_diff_n8[:32]) + 32) * (32 + 32) + (
            max(five_diff_n8[32:]) + 32
        ) * (32 + 16)
        self.assertLess(cost_planned, cost_naive)
        # Uniform-length 40 charts also avoid half-empty 32+8 tail in favor of 16+24 or 24+16.
        chunks_unif = pack_decode.plan_bucket_aligned_chunks([500] * 40, 32)
        self.assertEqual(sorted(b - a for a, b in chunks_unif), [16, 24])
        # 5 diffs x N=4 = 20 charts stay in one 24-bucket pass.
        five_diff_n4 = [150] * 4 + [260] * 4 + [380] * 4 + [520] * 4 + [650] * 4
        self.assertEqual(
            pack_decode.plan_bucket_aligned_chunks(five_diff_n4, 32), [(0, 20)]
        )
        # Equal-cost tie-breaker prefers fewer chunks (1x17 beats 2 chunks at cost=0).
        self.assertEqual(
            pack_decode.plan_bucket_aligned_chunks([0] * 17, 17, chunk_overhead=0),
            [(0, 17)],
        )
        # Unsorted lengths exercise non-increasing max_len update path.
        chunks_unsorted = pack_decode.plan_bucket_aligned_chunks(
            [600, 100, 500] * 7, 16
        )
        self.assertEqual(chunks_unsorted[0][0], 0)
        self.assertEqual(chunks_unsorted[-1][1], 21)

        # Verify decode_pack_arrows_for_onsets uses bucket-aligned 16+24 chunks & forwards compile_step_inductor
        # for both ensemble and solo multi-override paths.
        exp = selection_config.SelectionExperimentConfig(
            dataset=selection_config.SelectionDatasetConfig(
                training_index_path="dummy.json",
                audio_feature_type="none",
            ),
            model=selection_config.SelectionModelConfig(),
            run=selection_config.SelectionRunConfig(),
        )
        wrap = arrow_models.SelectionArrowModelWrapper(
            model=nn.Linear(4, 4), experiment=exp
        )
        ens = arrow_models.SelectionEnsembleArrowModelWrapper(
            members=(wrap,), weights=(1.0,), blend_mode="probs"
        )
        grid = beat_tracking.BeatGrid(
            beat_times=np.arange(0.0, 200.0, 0.5, dtype=np.float64),
            downbeat_times=np.arange(0.0, 200.0, 2.0, dtype=np.float64),
            bpm=120.0,
            tracker="oracle",
        )
        specs_40 = [
            (np.arange(n_st, dtype=np.float64) * 0.25 + 0.5, "challenge", 10, 2.0)
            for n_st in five_diff_n8
        ]
        ens_sizes: list[int] = []
        ens_inductor: list[bool] = []
        ens_seeds: list[list[int]] = []

        def _cap_ens_chunks(
            _ms: object, charts: list[list[object]], _ws: object, **kw: object
        ) -> list[np.ndarray]:
            ens_sizes.append(len(charts))
            ens_inductor.append(bool(kw.get("compile_step_inductor", False)))
            ens_seeds.append(list(kw.get("seeds") or []))  # type: ignore[arg-type]
            return [
                np.ones((len(getattr(ch[0], "times_sec", ())),), dtype=np.int64)
                for ch in charts
            ]

        with mock.patch.object(
            selection_eval,
            "generate_charts_ensemble_autoregressive_batched",
            side_effect=_cap_ens_chunks,
            autospec=True,
        ):
            pack_decode.decode_pack_arrows_for_onsets(
                specs_40,
                arrow_model=ens,
                audio_path="song.ogg",
                bpm=120,
                beat_grid=grid,
                preloaded_audio=selection_audio.PreloadedSelectionAudio(
                    sel_pair=None,
                    sel_ens=ens,
                    song_audio=None,
                    song_audio_map={
                        selection_audio.selection_audio_cache_key(exp): None
                    },
                ),
                compile_step_inductor=True,
                max_batch_size=32,
                seed=100,
            )
        self.assertEqual(ens_sizes, [16, 24])
        self.assertEqual(ens_inductor, [True, True])
        self.assertEqual(ens_seeds, [list(range(100, 116)), list(range(116, 140))])

        solo_sizes: list[int] = []
        solo_inductor: list[bool] = []

        def _cap_solo_chunks(
            _ms: object, charts: list[list[object]], _ws: object, **kw: object
        ) -> list[np.ndarray]:
            solo_sizes.append(len(charts))
            solo_inductor.append(bool(kw.get("compile_step_inductor", False)))
            return [
                np.ones((len(getattr(ch[0], "times_sec", ())),), dtype=np.int64)
                for ch in charts
            ]

        with mock.patch.object(
            selection_eval,
            "generate_charts_ensemble_autoregressive_batched",
            side_effect=_cap_solo_chunks,
            autospec=True,
        ):
            pack_decode.decode_pack_arrows_for_onsets(
                specs_40,
                arrow_model=wrap,
                audio_path="song.ogg",
                bpm=120,
                beat_grid=grid,
                preloaded_audio=selection_audio.PreloadedSelectionAudio(
                    sel_pair=(wrap.model, exp),
                    sel_ens=None,
                    song_audio=None,
                    song_audio_map=None,
                ),
                compile_step_inductor=True,
                max_batch_size=32,
                per_chart_decoding=[
                    {"temperature": 0.9 if i < 20 else 1.0} for i in range(40)
                ],
            )
        self.assertEqual(solo_sizes, [16, 24])
        self.assertEqual(solo_inductor, [True, True])

    def test_order_chunks_for_warm_graph_reuse(self) -> None:
        """Compiled CUDA orders larger buckets first within each bucket_len."""
        # Single chunk or disabled returns input order verbatim.
        self.assertEqual(
            pack_decode.order_chunks_for_warm_graph_reuse(
                [(0, 16), (16, 48)], [200] * 48, enabled=False
            ),
            [(0, 16), (16, 48)],
        )
        self.assertEqual(
            pack_decode.order_chunks_for_warm_graph_reuse(
                [(0, 16)], [200] * 16, enabled=True
            ),
            [(0, 16)],
        )
        # Same L=1024 bucket: [B=16, B=32, B=32] -> [B=32, B=32, B=16].
        lens_1024 = [150] * 16 + [300] * 32 + [450] * 32
        self.assertEqual(
            pack_decode.order_chunks_for_warm_graph_reuse(
                [(0, 16), (16, 48), (48, 80)], lens_1024, enabled=True
            ),
            [(16, 48), (48, 80), (0, 16)],
        )
        # Mixed L=1024 and L=1536: keep L=1024 before L=1536 while ordering B=32 first.
        lens_mixed = [200] * 16 + [500] * 32 + [1100] * 32
        self.assertEqual(
            pack_decode.order_chunks_for_warm_graph_reuse(
                [(0, 16), (16, 48), (48, 80)], lens_mixed, enabled=True
            ),
            [(16, 48), (0, 16), (48, 80)],
        )
