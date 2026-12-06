"""Public-API tests for stepcovnet.selection.ensemble.cache."""

from __future__ import annotations

import pathlib
import tempfile
import unittest

import numpy as np
import torch

from stepcovnet.selection import config, constants, datasets, models
from stepcovnet.selection.ensemble import cache


def _toy_chart(song_key: str = "s_cache", n_steps: int = 4) -> datasets.SelectionChart:
    return datasets.SelectionChart(
        song_key=song_key,
        difficulty="Hard",
        meter=8,
        bpm=130.0,
        density=3.0,
        times_sec=np.linspace(0.0, 0.8, n_steps, dtype=np.float64),
        beats=np.linspace(0.0, 1.5, n_steps, dtype=np.float64),
        arrow_codes=np.ones((n_steps,), dtype=np.int64),
        delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((n_steps,), dtype=np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path="",
    )


class CacheTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in cache.__all__))
        for sym in cache.__all__:
            self.assertTrue(hasattr(cache, sym), sym)

    def test_signature_cache_roundtrip_and_transpose(self) -> None:
        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type=constants.AUDIO_TYPE_NONE,
                context_len=6,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDC,
                lstm_units=8,
                lstm_layers=1,
            ),
            run=config.SelectionRunConfig(),
        )
        ch = _toy_chart(n_steps=4)
        charts, ds_cfg = cache.pick_rich_feature_source([exp], [[ch]])
        self.assertEqual(len(charts), 1)
        self.assertIsNotNone(ds_cfg)

        sig = cache.chart_keys_signature([ch])
        self.assertIsInstance(sig, str)

        arr = np.zeros((4, constants.N_ARROW_CLASSES), dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            ckpt = root / "m.pt"
            mdl = models.build_selection_model(exp).eval()
            models.save_selection_checkpoint(mdl, exp, ckpt, extra={"epoch": 1})
            peeked = cache.peek_checkpoint_experiment(ckpt)
            self.assertEqual(peeked.model.model_type, constants.MODEL_TYPE_DDC)

            cache_path = cache.model_logits_cache_path(
                root,
                ckpt,
                split="val",
                chart_keys_sig=sig,
                k4_tta=False,
                k4_tta_keep_step0=True,
                blend_mode="logits",
            )
            cache.save_cached_model_logits(cache_path, [arr])
            loaded = cache.try_load_cached_model_logits(cache_path, [ch])
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded[0].shape, arr.shape)

            out, _k4_out = cache.collect_single_model_chart_logits(
                mdl,
                exp,
                [ch],
                blend_mode="logits",
                device=torch.device("cpu"),
                k4_tta=False,
                k4_tta_keep_step0=True,
                return_single_view=False,
                eval_chart_batch_size=4,
                ddcl_batch_size=8,
            )
            assert out is not None
            self.assertEqual(out[0].shape, (4, constants.N_ARROW_CLASSES))

        transposed = cache.transpose_model_major_logits([[arr], [arr]], 1)
        self.assertEqual(len(transposed), 1)
        self.assertEqual(len(transposed[0]), 2)


if __name__ == "__main__":
    unittest.main()
