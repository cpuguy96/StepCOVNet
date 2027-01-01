from __future__ import annotations

import unittest
from unittest import mock

import numpy as np
import pytest
import torch
from torch import nn

from stepcovnet import beat_tracking
from stepcovnet.generator import arrow_models, selection_audio, selection_decode
from stepcovnet.stage2 import config as selection_config
from stepcovnet.stage2 import constants, models
from stepcovnet.stage2 import evaluation as selection_eval


class SelectionDecodeTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in selection_decode.__all__))
        for sym in selection_decode.__all__:
            self.assertTrue(hasattr(selection_decode, sym), sym)

    def test_precision_resolution_and_single_decode_mocked(self) -> None:
        prec, comp = selection_decode.resolve_selection_precision_and_compile(
            torch.device("cpu"), "auto", None
        )
        self.assertIsNone(prec)
        self.assertFalse(comp)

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
        with mock.patch.object(
            selection_eval,
            "generate_chart_autoregressive",
            return_value=np.array([1, 4], dtype=np.int64),
            autospec=True,
        ):
            rows = selection_decode.predict_selection_arrows_for_onsets(
                np.array([0.5, 1.0], dtype=np.float64),
                selection_model=nn.Linear(4, 4),
                selection_exp=exp,
                audio_path="song.ogg",
                bpm=120,
                beat_grid=grid,
                difficulty="challenge",
                meter=10,
                target_density=1.0,
                song_audio=None,
                greedy=True,
                temperature=1.0,
                top_p=0.95,
                kind_preserving_top_p=True,
                hold_start_bias=0.0,
                repetition_penalty_base=1.0,
                note_kind_rate_control=False,
                seed=42,
            )
        self.assertEqual(rows, [("0.5", "0001"), ("1.0", "0010")])

    def test_solo_and_ensemble_validation_lookahead_and_roll_heads(self) -> None:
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
        mod = nn.Linear(4, 4)
        wrap = arrow_models.SelectionArrowModelWrapper(model=mod, experiment=exp)
        ens = arrow_models.SelectionEnsembleArrowModelWrapper(
            members=(wrap,), weights=(1.0,)
        )
        akey = selection_audio.selection_audio_cache_key(exp)
        onsets = np.array([0.5, 1.0], dtype=np.float64)
        base_kw = {
            "audio_path": "s.ogg",
            "bpm": 120,
            "beat_grid": grid,
            "difficulty": "challenge",
            "meter": 10,
            "target_density": 1.0,
            "greedy": True,
            "temperature": 1.0,
            "top_p": 0.95,
            "kind_preserving_top_p": True,
            "hold_start_bias": 0.0,
            "repetition_penalty_base": 1.0,
            "note_kind_rate_control": False,
            "seed": 7,
        }
        # Solo mismatched prob lengths (60, 69, 78, 238).
        for pkw in (
            {"s1_hold_start_probs": np.zeros(5)},
            {"s1_hold_end_probs": np.zeros(5)},
            {"s1_slot_probs": np.zeros(5)},
            {"s1_jump_probs": np.zeros(5)},
        ):
            with pytest.raises(ValueError, match="length"):
                selection_decode.predict_selection_arrow_codes_for_onsets(
                    onsets,
                    selection_model=mod,
                    selection_exp=exp,
                    song_audio=None,
                    **base_kw,  # type: ignore[arg-type]
                    **pkw,  # type: ignore[arg-type]
                )
        # Solo lookahead (264) + solo roll head (461-476).
        with (
            mock.patch.object(
                selection_eval,
                "generate_chart_ensemble_autoregressive",
                return_value=np.array([128, 1], dtype=np.int64),
                autospec=True,
            ),
            mock.patch.object(
                selection_eval, "model_has_roll_head", return_value=True, autospec=True
            ),
            mock.patch.object(
                selection_eval,
                "predict_chart_roll_probs",
                return_value=np.zeros((2, 4), dtype=np.float32),
                autospec=True,
            ),
        ):
            rows_solo = selection_decode.predict_selection_arrows_for_onsets(
                onsets,
                selection_model=mod,
                selection_exp=exp,
                song_audio=None,
                hold_lookahead=2,
                mbr_beam=2,
                roll_threshold=0.5,
                **base_kw,  # type: ignore[arg-type]
            )
        self.assertEqual(len(rows_solo), 2)

        # Ensemble jump_probs mismatch (139) + valid jump_probs + roll head (334-354).
        with pytest.raises(ValueError, match="length"):
            selection_decode.predict_selection_ensemble_arrow_codes_for_onsets(
                onsets,
                ensemble=ens,
                song_audio_map={akey: None},
                s1_jump_probs=np.zeros(5),
                **base_kw,  # type: ignore[arg-type]
            )
        with (
            mock.patch.object(
                selection_eval,
                "generate_chart_ensemble_autoregressive",
                return_value=np.array([128, 4], dtype=np.int64),
                autospec=True,
            ),
            mock.patch.object(
                selection_eval, "model_has_roll_head", return_value=True, autospec=True
            ),
            mock.patch.object(
                selection_eval,
                "predict_chart_roll_probs",
                return_value=np.zeros((2, 4), dtype=np.float32),
                autospec=True,
            ),
        ):
            rows_ens = selection_decode.predict_selection_ensemble_arrows_for_onsets(
                onsets,
                ensemble=ens,
                song_audio_map={akey: None},
                s1_jump_probs=np.array([0.2, 0.8], dtype=np.float32),
                roll_threshold=0.5,
                **base_kw,  # type: ignore[arg-type]
            )
        self.assertEqual(len(rows_ens), 2)

    def test_single_chart_decode_and_roll_forward_stems48_and_chroma_unmocked(
        self,
    ) -> None:
        import warnings

        torch.manual_seed(17)
        exp = selection_config.SelectionExperimentConfig(
            dataset=selection_config.SelectionDatasetConfig(
                training_index_path="dummy.json",
                audio_feature_type=constants.AUDIO_TYPE_NONE,
                context_len=8,
                use_drum_local_sim_input=True,
                use_chroma_contour_sim_input=True,
            ),
            model=selection_config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_K4_ITGPT,
                d_model=16,
                n_heads=2,
                n_pre_cross_layers=1,
                n_cross_layers=0,
                n_post_cross_layers=1,
                dropout_rate=0.0,
                use_roll_head=True,
            ),
            run=selection_config.SelectionRunConfig(),
        )
        mdl = models.build_selection_model(exp).eval()
        wrap = arrow_models.SelectionArrowModelWrapper(model=mdl, experiment=exp)
        ens = arrow_models.SelectionEnsembleArrowModelWrapper(
            members=(wrap,), weights=(1.0,), blend_mode="probs"
        )
        akey = selection_audio.selection_audio_cache_key(exp)
        onsets = np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64)
        grid = beat_tracking.BeatGrid(
            beat_times=np.array([0.0, 0.5, 1.0, 1.5, 2.0], dtype=np.float64),
            downbeat_times=np.array([0.0, 2.0], dtype=np.float64),
            bpm=120.0,
            tracker="oracle",
        )
        rng = np.random.default_rng(19)
        stems = rng.uniform(0.1, 1.0, size=(5, 48, 36)).astype(np.float16)
        chroma = rng.uniform(0.1, 1.0, size=(12, 200)).astype(np.float32)
        common_kw = {
            "audio_path": "/nonexistent/unseen.mp3",
            "bpm": 120,
            "beat_grid": grid,
            "difficulty": "challenge",
            "meter": 10,
            "target_density": 2.0,
            "greedy": True,
            "temperature": 1.0,
            "top_p": 0.95,
            "kind_preserving_top_p": True,
            "hold_start_bias": 5.0,
            "repetition_penalty_base": 1.0,
            "note_kind_rate_control": False,
            "selection_precision": "fp32",
            "compile_selection_step": False,
            "roll_threshold": 0.5,
            "stems48_44k": stems,
            "disallow_sibling_stems48": False,
            "chroma": chroma,
            "seed": 42,
        }
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            solo_rows = selection_decode.predict_selection_arrows_for_onsets(
                onsets,
                selection_model=mdl,
                selection_exp=exp,
                song_audio=None,
                **common_kw,  # type: ignore[arg-type]
            )
            ens_rows = selection_decode.predict_selection_ensemble_arrows_for_onsets(
                onsets,
                ensemble=ens,
                song_audio_map={akey: None},
                **common_kw,  # type: ignore[arg-type]
            )
        self.assertEqual(
            [w for w in caught if issubclass(w.category, RuntimeWarning)], []
        )
        self.assertGreater(len(solo_rows), 0)
        self.assertGreater(len(ens_rows), 0)
        self.assertTrue(any("2" in row or "4" in row for _, row in solo_rows))
        self.assertTrue(any("2" in row or "4" in row for _, row in ens_rows))
