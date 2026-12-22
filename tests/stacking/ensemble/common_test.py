from __future__ import annotations

import unittest

import numpy as np
import torch

from stepcovnet.stacking.ensemble import common
from stepcovnet.stage2 import config, constants, datasets


def _toy_chart(song_key: str = "s1", n_steps: int = 4) -> datasets.SelectionChart:
    return datasets.SelectionChart(
        song_key=song_key,
        difficulty="Challenge",
        meter=10,
        bpm=140.0,
        density=4.0,
        times_sec=np.linspace(0.0, 0.8, n_steps, dtype=np.float64),
        beats=np.linspace(0.0, 1.5, n_steps, dtype=np.float64),
        arrow_codes=np.ones((n_steps,), dtype=np.int64),
        delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((n_steps,), dtype=np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path="",
    )


class CommonTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in common.__all__))
        for sym in common.__all__:
            self.assertTrue(hasattr(common, sym), sym)

    def test_probs_temperature_and_scoring(self) -> None:
        ds_cfg = config.SelectionDatasetConfig(training_index_path="idx.json")
        self.assertIsInstance(common.dataset_cache_key(ds_cfg, "val"), tuple)
        ds_mert = config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type="mert",
            mert_file_suffix=".mert_l2_6_10_16.npy",
        )
        ds_dual = config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type="mert",
            mert_file_suffix=".mert_l2_6_10_16.npy",
            secondary_mert_file_suffix=".muq.npy",
        )
        self.assertNotEqual(
            common.dataset_cache_key(ds_mert, "val"),
            common.dataset_cache_key(ds_dual, "val"),
        )
        self.assertEqual(
            common.resolve_facade_hook("softmax_np", common.softmax_np),
            common.softmax_np,
        )

        logits = np.zeros((4, constants.N_ARROW_CLASSES), dtype=np.float32)
        logits[:, 1] = 2.0
        probs = common.logits_to_probs(logits)
        self.assertTrue(np.allclose(probs.sum(axis=-1), 1.0, atol=1e-5))
        logp = common.logits_to_log_probs(logits)
        self.assertEqual(logp.shape, logits.shape)

        temp = common.fit_temperature_scalar(logits, np.ones(4, dtype=np.int64))
        self.assertGreater(temp, 0.0)
        self.assertGreater(
            common.mean_ce_chunked(logits, np.ones(4, dtype=np.int64), 2), 0.0
        )

        pen = common.bias_anchor_penalty(
            torch.zeros(2, dtype=torch.float32),
            torch.ones(2, dtype=torch.float32),
            0.1,
        )
        self.assertGreater(float(pen), 0.0)

        ch = _toy_chart()
        rep = common.score_chart_logits_sequence([ch], [logits], dataset_config=None)
        self.assertIn("micro", rep)
        corpora = common.resolve_chart_corpora_safe([ch], ds_cfg)
        assert corpora is not None
        self.assertEqual(len(corpora), 1)

    def test_dataset_cache_key_distinguishes_extra_sources_and_cache_dtype(
        self,
    ) -> None:
        ds_base = config.SelectionDatasetConfig(training_index_path="idx.json")
        ds_extra = config.SelectionDatasetConfig(
            training_index_path="idx.json",
            extra_sources=(("other_idx.json", "other_root"),),
        )
        ds_fp32 = config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_cache_dtype="float32",
        )
        self.assertNotEqual(
            common.dataset_cache_key(ds_base, "val"),
            common.dataset_cache_key(ds_extra, "val"),
        )
        self.assertNotEqual(
            common.dataset_cache_key(ds_base, "val"),
            common.dataset_cache_key(ds_fp32, "val"),
        )

    def test_fit_temperature_scalar_chunked_matches_exact_grid(self) -> None:
        rng = np.random.default_rng(123)
        n_rows = 9000
        targets = rng.integers(
            0, constants.N_ARROW_CLASSES, size=n_rows, dtype=np.int64
        )
        logits = rng.normal(scale=1.5, size=(n_rows, constants.N_ARROW_CLASSES)).astype(
            np.float32
        )
        logits[np.arange(n_rows), targets] += 3.0
        temp = common.fit_temperature_scalar(logits, targets)
        self.assertAlmostEqual(
            common.mean_ce_chunked(logits / temp, targets),
            min(
                common.mean_ce_chunked(logits / t, targets)
                for t in np.linspace(0.50, 2.50, 21)
            ),
            delta=0.01,
        )
        self.assertTrue(0.50 <= temp <= 2.50)

    def test_load_charts_errors_empty_inputs_and_empty_scoring(self) -> None:
        from unittest import mock

        ds_cfg = config.SelectionDatasetConfig(training_index_path="idx.json")
        exp = config.SelectionExperimentConfig(
            dataset=ds_cfg,
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDC, lstm_units=8, lstm_layers=1
            ),
            run=config.SelectionRunConfig(),
        )
        ds_cfg2 = config.SelectionDatasetConfig(training_index_path="idx2.json")
        exp2 = config.SelectionExperimentConfig(
            dataset=ds_cfg2, model=exp.model, run=exp.run
        )
        ch1 = _toy_chart("s1", 4)
        ch2 = _toy_chart("s2", 3)
        ch0 = _toy_chart("s0", 0)
        with (
            mock.patch.object(
                common.datasets,
                "load_selection_split",
                side_effect=[[ch1, ch2], [ch1]],
                autospec=True,
            ),
            self.assertRaisesRegex(ValueError, "loaded 1 charts vs"),
        ):
            common.load_charts_for_models([exp, exp2], split="val")

        with (
            mock.patch.object(
                common.datasets,
                "load_selection_split",
                side_effect=[[ch1], [ch2]],
                autospec=True,
            ),
            self.assertRaisesRegex(ValueError, "Chart mismatch"),
        ):
            common.load_charts_for_models([exp, exp2], split="val")

        with mock.patch.object(
            common.datasets,
            "load_selection_split",
            return_value=[ch1, ch2],
            autospec=True,
        ):
            capped = common.load_charts_for_models([exp], split="val", max_charts=1)
        self.assertEqual(len(capped[0]), 1)

        with mock.patch.object(
            common.evaluation,
            "score_chart_logits",
            return_value={"n_steps": 0.0},
            autospec=True,
        ):
            rep_empty = common.score_chart_logits_sequence(
                [ch0, ch1],
                [
                    np.zeros((0, constants.N_ARROW_CLASSES), dtype=np.float32),
                    np.zeros((4, constants.N_ARROW_CLASSES), dtype=np.float32),
                ],
                dataset_config=None,
            )
        self.assertEqual(rep_empty["micro"]["n_steps"], 0)
        self.assertEqual(
            common.fit_temperature_scalar(
                np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)
            ),
            1.0,
        )
        self.assertEqual(
            common.mean_ce_chunked(
                np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)
            ),
            0.0,
        )


if __name__ == "__main__":
    unittest.main()
