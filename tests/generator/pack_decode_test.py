from __future__ import annotations

import unittest
from unittest import mock

import numpy as np
from torch import nn

from stepcovnet import beat_tracking
from stepcovnet.generator import arrow_models, pack_decode, selection_audio
from stepcovnet.selection import config as selection_config
from stepcovnet.selection import evaluation as selection_eval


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
