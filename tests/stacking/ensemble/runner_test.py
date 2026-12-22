from __future__ import annotations

import pathlib
import tempfile
import unittest

import numpy as np
import torch

from stepcovnet.stacking.ensemble import runner
from stepcovnet.stage2 import config, constants, datasets, models


def _toy_chart(song_key: str, n_steps: int = 4) -> datasets.SelectionChart:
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


class RunnerTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in runner.__all__))
        for sym in runner.__all__:
            self.assertTrue(hasattr(runner, sym), sym)

    def test_teacher_forced_and_freerun_ensemble(self) -> None:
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
        m1 = models.build_selection_model(exp).eval()
        m2 = models.build_selection_model(exp).eval()
        ch = _toy_chart("s_run")
        dev = torch.device("cpu")

        tf_rep = runner.evaluate_teacher_forced_ensemble(
            [(m1, exp), (m2, exp)],
            [[ch], [ch]],
            [0.5, 0.5],
            blend_mode="logits",
            device=dev,
            k4_tta=False,
        )
        self.assertIn("micro", tf_rep)

        fr_rep = runner.evaluate_freerun_ensemble(
            [(m1, exp), (m2, exp)],
            [[ch], [ch]],
            [0.5, 0.5],
            blend_mode="logits",
            device=dev,
            greedy=True,
            temperature=1.0,
            top_p=0.9,
            enforce_validity=True,
            repetition_penalty_base=1.0,
            seed=42,
        )
        self.assertIn("hard_validity", fr_rep)

        runner.print_corpus_breakdown("  CORPUS:", {"all": tf_rep})

        with tempfile.TemporaryDirectory() as tmp:
            p1 = pathlib.Path(tmp) / "m1.pt"
            p2 = pathlib.Path(tmp) / "m2.pt"
            self.assertTrue(callable(runner.evaluate_selection_ensemble))
            self.assertFalse(p1.exists() and p2.exists())

    def test_evaluate_selection_ensemble_validation_cache_k4_and_freerun(self) -> None:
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
        ch1 = _toy_chart("s1", 4)
        ch2 = _toy_chart("s2", 4)
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            p1 = root / "m1.pt"
            p2 = root / "m2.pt"
            m1 = models.build_selection_model(exp).eval()
            m2 = models.build_selection_model(exp).eval()
            models.save_selection_checkpoint(m1, exp, p1, extra={"epoch": 1})
            models.save_selection_checkpoint(m2, exp, p2, extra={"epoch": 1})

            for kwargs, msg in (
                ({"cache_logits_only": True}, "cache_logits_only"),
                ({"knn_cache_lam": 1.5}, "knn_cache_lam"),
                ({"meta_router_prob_temp_alpha": 1.5}, "meta_router_prob_temp_alpha"),
                ({"meta_router_bias_l2": -1.0}, "meta_router_bias_l2"),
                ({"meta_router_hier_blend": 2.0}, "meta_router_hier_blend"),
                ({"knn_k": 0}, "knn_k"),
                ({"knn_temp": 0.0}, "knn_temp"),
                ({"top16_cand_stacker": "bad"}, "top16_cand_stacker"),
                ({"top16_cand_hgb_mode": "bad"}, "top16_cand_hgb_mode"),
                ({"top16_cand_hgb_weight": 2.0}, "top16_cand_hgb_weight"),
                ({"top16_cand_mlp_hidden": 0}, "top16_cand_mlp_hidden"),
                ({"top16_cand_seq_dim": 0}, "top16_cand_seq_dim"),
                ({"rich_router_feature_version": 9}, "rich_router_feature_version"),
            ):
                with self.assertRaisesRegex(ValueError, msg):
                    runner.evaluate_selection_ensemble(
                        [p1, p2], split="val", device="cpu", **kwargs
                    )

            from unittest import mock

            cache_dir = root / "cache"
            with mock.patch.object(
                runner.datasets,
                "load_selection_split",
                return_value=[ch1, ch2],
                autospec=True,
            ):
                rep_cache = runner.evaluate_selection_ensemble(
                    [p1, p2],
                    split="val",
                    device="cpu",
                    logits_cache_dir=str(cache_dir),
                    cache_logits_only=True,
                    k4_tta=True,
                )
                self.assertEqual(rep_cache["n_cached_written"], 4)
                rep_hit = runner.evaluate_selection_ensemble(
                    [p1, p2],
                    split="val",
                    device="cpu",
                    logits_cache_dir=str(cache_dir),
                    k4_tta=True,
                    oof_temperature=True,
                    oof_causal_song_cal=True,
                    oof_meta_router=True,
                    top16_cand_stacker="lin",
                    top16_cand_mlp_epochs=1,
                    include_freerun=True,
                )
            self.assertIn("eval", rep_hit)
            self.assertIn("k4_tta", rep_hit)
            self.assertIn("k4_tta_oof_meta_router", rep_hit)
            self.assertIn("freerun_constrained", rep_hit)

            # Empty chart inside freerun skips prediction cleanly; 16 charts hits gc.collect().
            ch0 = _toy_chart("s_empty", 0)
            sixteen = [_toy_chart(f"s_{i}", 2) for i in range(16)]
            with mock.patch.object(
                runner.datasets,
                "load_selection_split",
                return_value=[ch0, ch1],
                autospec=True,
            ):
                rep_fr = runner.evaluate_selection_ensemble(
                    [p1, p2],
                    split="val",
                    device="cpu",
                    include_freerun=True,
                    k4_tta=True,
                    k4_tta_only=True,
                )
            with mock.patch.object(
                runner.datasets,
                "load_selection_split",
                return_value=sixteen,
                autospec=True,
            ):
                rep_gc = runner.evaluate_selection_ensemble(
                    [p1, p2],
                    split="val",
                    device="cpu",
                    include_freerun=False,
                )
            self.assertIn("eval", rep_gc)
            self.assertIn("k4_tta", rep_fr)
            self.assertNotIn("eval", rep_fr)
            self.assertIn("freerun_constrained", rep_fr)

            # Cover CUDA gc.collect() + torch.cuda.empty_cache() (512, 514).
            with (
                mock.patch.object(
                    runner.datasets,
                    "load_selection_split",
                    return_value=[ch1],
                    autospec=True,
                ),
                mock.patch.object(
                    runner.runtime,
                    "resolve_device",
                    return_value=torch.device("cuda", 0),
                    autospec=True,
                ),
                mock.patch.object(
                    torch.nn.Module,
                    "to",
                    new=lambda self_m, *a, **kw: self_m,
                ),
                mock.patch.object(
                    torch.Tensor,
                    "to",
                    new=lambda self_t, *a, **kw: self_t,
                ),
                mock.patch.object(
                    runner.torch.cuda, "empty_cache", autospec=True
                ) as m_empty,
            ):
                rep_cuda = runner.evaluate_selection_ensemble(
                    [p1, p2],
                    split="val",
                    device="cuda:0",
                    include_freerun=False,
                )
            self.assertIn("eval", rep_cuda)
            self.assertTrue(m_empty.called)


if __name__ == "__main__":
    unittest.main()
