from __future__ import annotations

import contextlib
import io
import json
import pathlib
import tempfile
import unittest

from stepcovnet.stacking.ensemble import reporting


class EnsembleReportingTests(unittest.TestCase):
    """Unit tests for ``stepcovnet.stacking.ensemble.reporting``."""

    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in reporting.__all__))
        for sym in reporting.__all__:
            self.assertTrue(hasattr(reporting, sym), sym)

    def test_print_ensemble_report_and_write_json(self) -> None:
        buf = io.StringIO()
        cache_rep = {
            "cache_logits_only": True,
            "logits_cache_dir": "/tmp/cache",
            "split": "val",
            "n_charts": 94,
            "n_cached_written": 2,
            "n_cached_hits": 0,
        }
        with contextlib.redirect_stdout(buf):
            reporting.print_ensemble_report(cache_rep)
        self.assertIn("cache_logits_only", buf.getvalue())

        eval_rep = {
            "model_types": ["k4_itgpt", "k4_deltanet"],
            "blend_mode": "probs",
            "weights": [0.6, 0.4],
            "split": "val",
            "eval": {
                "micro": {
                    "n_charts": 2,
                    "n_steps": 100,
                    "loss": 0.75,
                    "ppl": 2.117,
                    "top1_acc": 0.72,
                    "top2_acc": 0.90,
                    "hold_acc": 0.65,
                    "jump_acc": 0.48,
                    "arrow_dist_match": 0.99,
                },
                "macro": {"loss": 0.74, "top1_acc": 0.72, "hold_acc": 0.64},
            },
        }
        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            reporting.print_ensemble_report(eval_rep)
        out = buf2.getvalue()
        self.assertIn("MICRO: loss=0.7500", out)
        self.assertIn("MACRO: loss=0.7400", out)

        with tempfile.TemporaryDirectory() as tmp:
            dst = pathlib.Path(tmp) / "sub" / "report.json"
            reporting.write_report_json(eval_rep, str(dst))
            self.assertEqual(json.loads(dst.read_text(encoding="utf-8")), eval_rep)
            reporting.write_report_json(eval_rep, "")

        rich_rep = {
            "model_types": ["k4_itgpt", "k4_deltanet"],
            "blend_mode": "probs",
            "weights": [0.5, 0.5],
            "split": "val",
            "k4_tta": {
                "micro": {
                    "n_charts": 2,
                    "n_steps": 100,
                    "loss": 0.70,
                    "ppl": 2.01,
                    "top1_acc": 0.75,
                    "top2_acc": 0.91,
                    "hold_acc": 0.68,
                    "jump_acc": 0.50,
                    "arrow_dist_match": 0.99,
                },
                "macro": {"loss": 0.70, "top1_acc": 0.75, "hold_acc": 0.68},
                "causal_song_cal": {
                    "micro": {"loss": 0.68, "top1_acc": 0.76, "hold_acc": 0.69}
                },
            },
            "oof_meta_router": {
                "n_folds": 2,
                "n_songs": 4,
                "rich_features": True,
                "hybrid": False,
                "temp_scale": True,
                "cal_prob": True,
                "mlp": True,
                "top16_cand_stacker": "mlp",
                "top16_cand_seq_neural": True,
                "micro": {"loss": 0.69, "top1_acc": 0.75, "hold_acc": 0.67},
                "macro": {"loss": 0.69, "top1_acc": 0.75},
                "causal_song_cal": {
                    "micro": {"loss": 0.67, "top1_acc": 0.77, "hold_acc": 0.70}
                },
            },
            "freerun_constrained": {
                "hard_validity": 1.0,
                "n_violations": 0,
                "arrow_dist_match": 0.98,
                "note_kind_dist_match": 0.97,
                "playability": {
                    "pred_doublestep_rate": 0.01,
                    "pred_footswitch_rate": 0.02,
                    "pred_crossover_rate": 0.03,
                },
            },
        }
        buf3 = io.StringIO()
        with contextlib.redirect_stdout(buf3):
            reporting.print_ensemble_report(rich_rep)
        out3 = buf3.getvalue()
        self.assertIn("K4-TTA MICRO", out3)
        self.assertIn("+CAUSAL_SONG_CAL", out3)
        self.assertIn("[rich+T+cal_prob+mlp+mlp+seq_neural]", out3)
        self.assertIn("FREERUN constrained", out3)

        both_rep = {
            "model_types": ["k4_itgpt"],
            "blend_mode": "probs",
            "weights": [1.0],
            "split": "val",
            "eval": eval_rep["eval"],
            "k4_tta": {
                "micro": eval_rep["eval"]["micro"],
                "macro": eval_rep["eval"]["macro"],
            },
        }
        buf4 = io.StringIO()
        with contextlib.redirect_stdout(buf4):
            reporting.print_ensemble_report(both_rep)
        self.assertIn("K4-TTA MICRO: loss=0.7500 (+0.0000)", buf4.getvalue())


if __name__ == "__main__":
    unittest.main()
