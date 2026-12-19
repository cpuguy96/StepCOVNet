from __future__ import annotations

import unittest
from unittest import mock

import numpy as np
import torch
from torch import nn

from stepcovnet import beat_tracking
from stepcovnet.generator import arrow_models, selection_audio
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage2 import config as selection_config


class SelectionAudioTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in selection_audio.__all__))
        for sym in selection_audio.__all__:
            self.assertTrue(hasattr(selection_audio, sym), sym)

    def test_preload_chart_build_and_code_filtering(self) -> None:
        mod = nn.Linear(4, 4)
        exp = selection_config.SelectionExperimentConfig(
            dataset=selection_config.SelectionDatasetConfig(
                training_index_path="dummy.json",
                audio_feature_type="none",
            ),
            model=selection_config.SelectionModelConfig(),
            run=selection_config.SelectionRunConfig(),
        )
        wrap = arrow_models.SelectionArrowModelWrapper(model=mod, experiment=exp)
        pre = selection_audio.preload_selection_audio_for_song("song.ogg", wrap)
        self.assertIsNotNone(pre.sel_pair)
        self.assertIsNone(pre.song_audio)

        grid = beat_tracking.BeatGrid(
            beat_times=np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker="oracle",
        )
        chart = selection_audio.build_selection_chart_for_onsets(
            np.array([0.5, 1.0], dtype=np.float64),
            audio_path="song.ogg",
            bpm=120,
            beat_grid=grid,
            difficulty="challenge",
            meter=10,
            target_density=1.0,
            song_audio=None,
        )
        self.assertEqual(chart.times_sec.shape, (2,))

        times, codes = selection_audio.filter_nonzero_arrow_codes(
            np.array([0.5, 1.0, 1.5]), np.array([0, 1, 4])
        )
        self.assertEqual(times.tolist(), [1.0, 1.5])
        self.assertEqual(codes.tolist(), [1, 4])
        rows = selection_audio.codes_to_note_rows(times, codes)
        self.assertEqual(rows, [("1.0", "0001"), ("1.5", "0010")])

    def test_dual_ssl_load_and_cache_key_differentiation(self) -> None:
        base_ds = selection_config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            audio_feature_type="mert",
            mert_file_suffix=".mert_l2_6_10_16.npy",
        )
        single_exp = selection_config.SelectionExperimentConfig(
            dataset=base_ds,
            model=selection_config.SelectionModelConfig(mert_dim=8),
            run=selection_config.SelectionRunConfig(),
        )
        dual_exp = selection_config.SelectionExperimentConfig(
            dataset=selection_config.SelectionDatasetConfig(
                training_index_path="dummy.json",
                audio_feature_type="mert",
                mert_file_suffix=".mert_l2_6_10_16.npy",
                secondary_mert_file_suffix=".muq.npy",
            ),
            model=selection_config.SelectionModelConfig(mert_dim=14),
            run=selection_config.SelectionRunConfig(),
        )
        self.assertEqual(
            selection_audio.selection_audio_cache_key(single_exp),
            ("mert", ".mert_l2_6_10_16.npy"),
        )
        self.assertEqual(
            selection_audio.selection_audio_cache_key(dual_exp),
            ("mert", ".mert_l2_6_10_16.npy+.muq.npy"),
        )

        p_arr = np.arange(52 * 8, dtype=np.float32).reshape(52, 8)
        s_arr = np.arange(49 * 6, dtype=np.float32).reshape(49, 6) + 500.0
        calls: list[tuple[str, str, bool]] = []

        def fake_loader(
            audio_path: str,
            *,
            mert_cache_suffix: str,
            device: str,
            use_mert_cache: bool,
        ) -> np.ndarray:
            calls.append((mert_cache_suffix, device, use_mert_cache))
            return p_arr if mert_cache_suffix == ".mert_l2_6_10_16.npy" else s_arr

        with mock.patch.object(
            stage1_inference,
            "load_or_extract_mert_for_audio",
            side_effect=fake_loader,
            autospec=True,
        ):
            audio_map = selection_audio.load_selection_song_audio_map(
                "song.ogg",
                [single_exp, dual_exp],
                device=torch.device("cpu"),
                use_mert_cache=True,
            )

        self.assertEqual(len(audio_map), 2)
        single_out = audio_map[("mert", ".mert_l2_6_10_16.npy")]
        dual_out = audio_map[("mert", ".mert_l2_6_10_16.npy+.muq.npy")]
        assert single_out is not None and dual_out is not None
        np.testing.assert_array_equal(single_out, p_arr)
        self.assertEqual(dual_out.shape, (49, 14))
        self.assertEqual(dual_out.dtype, np.float32)
        np.testing.assert_array_equal(
            dual_out, np.concatenate([p_arr[:49], s_arr[:49]], axis=-1)
        )
        self.assertEqual(
            calls,
            [
                (".mert_l2_6_10_16.npy", "cpu", True),
                (".mert_l2_6_10_16.npy", "cpu", True),
                (".muq.npy", "cpu", True),
            ],
        )

        with (
            mock.patch.object(
                stage1_inference,
                "load_or_extract_mert_for_audio",
                side_effect=lambda *_a, mert_cache_suffix, **_kw: (
                    np.zeros((20, 8), dtype=np.float32)
                    if mert_cache_suffix == ".mert_l2_6_10_16.npy"
                    else np.zeros((25, 6), dtype=np.float32)
                ),
                autospec=True,
            ),
            self.assertRaises(ValueError),
        ):
            selection_audio.load_selection_song_audio(
                "song.ogg",
                dual_exp,
                device=torch.device("cpu"),
                use_mert_cache=False,
            )
