"""Mirrored fast unit tests for ``stepcovnet.selection.eval_scoring``."""

from __future__ import annotations

import pathlib
import unittest

from stepcovnet.selection import eval as selection_eval
from stepcovnet.selection import eval_scoring


class EvalScoringModuleTest(unittest.TestCase):
    def test_public_all_and_facade_reexports(self) -> None:
        self.assertTrue(all(not sym.startswith("_") for sym in eval_scoring.__all__))
        for sym in eval_scoring.__all__:
            self.assertTrue(hasattr(eval_scoring, sym), msg=sym)
            self.assertTrue(hasattr(selection_eval, sym), msg=sym)

    def test_safe_ratio_corpus_label_and_capture(self) -> None:
        self.assertEqual(eval_scoring.safe_ratio(3.0, 6.0), 0.5)
        self.assertEqual(eval_scoring.safe_ratio(3.0, 0.0), 0.0)
        self.assertEqual(
            eval_scoring.corpus_label_for_root(pathlib.Path("/tmp/fraxtil_data")),
            "fraxtil",
        )
        self.assertEqual(
            eval_scoring.corpus_label_for_root(pathlib.Path("/tmp/final_data")),
            "final_data",
        )
        self.assertEqual(
            eval_scoring.corpus_label_for_root(pathlib.Path("/tmp/custom_pack")),
            "custom_pack",
        )

        called = 0

        def _fake_run() -> dict[str, object]:
            nonlocal called
            called += 1
            return {"ok": True}

        res, logits = eval_scoring.run_and_capture_teacher_logits([], _fake_run)
        self.assertEqual(res, {"ok": True})
        self.assertEqual(called, 1)
        self.assertEqual(logits, [])
