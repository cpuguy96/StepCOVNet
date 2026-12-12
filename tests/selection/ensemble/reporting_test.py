from __future__ import annotations

import contextlib
import io
import json
import pathlib
import tempfile
import unittest

from stepcovnet.selection.ensemble import reporting


class EnsembleReportingTests(unittest.TestCase):
    """Unit tests for ``stepcovnet.selection.ensemble.reporting``."""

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


if __name__ == "__main__":
    unittest.main()
