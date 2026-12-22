from __future__ import annotations

import pathlib
import unittest

from stepcovnet.stage2 import eval as selection_eval
from stepcovnet.stage2 import eval_scoring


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

    def test_infer_corpora_and_empty_freerun_and_breakdown_branches(self) -> None:
        import numpy as np

        from stepcovnet.stage2 import constants, datasets

        ch_no_audio = datasets.SelectionChart(
            song_key="fraxtil/song",
            audio_path="",
            difficulty="challenge",
            meter=10,
            bpm=120.0,
            density=1.0,
            times_sec=np.array([0.5], dtype=np.float64),
            beats=np.array([1.0], dtype=np.float64),
            delta_beat_prev=np.array([0.0], dtype=np.float32),
            delta_beat_next=np.array([0.0], dtype=np.float32),
            beat_phase=np.array([0.0], dtype=np.float32),
            hold_states=np.zeros((1, 4), dtype=np.float32),
            arrow_codes=np.array([1], dtype=np.int64),
        )
        ch_other = datasets.SelectionChart(
            song_key="other/song",
            audio_path="/unmatched/song.ogg",
            difficulty="challenge",
            meter=10,
            bpm=120.0,
            density=1.0,
            times_sec=np.array([0.5], dtype=np.float64),
            beats=np.array([1.0], dtype=np.float64),
            delta_beat_prev=np.array([0.0], dtype=np.float32),
            delta_beat_next=np.array([0.0], dtype=np.float32),
            beat_phase=np.array([0.0], dtype=np.float32),
            hold_states=np.zeros((1, 4), dtype=np.float32),
            arrow_codes=np.array([1], dtype=np.int64),
        )
        from stepcovnet.stage2 import config as s2_cfg

        ds_cfg = s2_cfg.SelectionDatasetConfig(
            training_index_path="/tmp/custom_pack/index.json",
            data_root="/tmp/custom_pack",
            extra_sources=(("/known/index.json", "/known"),),
        )
        corpora = eval_scoring.resolve_chart_corpora([ch_no_audio, ch_other], ds_cfg)
        self.assertEqual(corpora, ["fraxtil", "custom_pack"])

        # Empty pred_codes in score_freerun_subset.
        fr_empty = eval_scoring.score_freerun_subset(
            [ch_no_audio],
            [np.zeros((0,), dtype=np.int64)],
            enforce_validity=False,
        )
        self.assertEqual(fr_empty["n_steps"], 0.0)

        # build_corpus_breakdown with eval_logits=None and k4_logits=None.
        br = eval_scoring.build_corpus_breakdown(
            [ch_no_audio],
            ["fraxtil"],
            eval_logits=None,
            k4_logits=None,
            freerun_unconstrained_codes=None,
            freerun_constrained_codes=None,
            grounding_logits=None,
        )
        self.assertIn("fraxtil", br)
        self.assertNotIn("eval", br["fraxtil"])
        self.assertNotIn("k4_tta", br["fraxtil"])
        _ = constants
