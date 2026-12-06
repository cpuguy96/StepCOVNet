"""Public-API tests for stepcovnet.selection.evaluation.sampling."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from stepcovnet.selection import constants, hold_state
from stepcovnet.selection.evaluation import sampling


class SamplingTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in sampling.__all__))
        for sym in sampling.__all__:
            self.assertTrue(hasattr(sampling, sym), sym)

    def test_validate_cache_and_incremental_support(self) -> None:
        self.assertEqual(sampling.validate_freerun_cache_mode("auto"), "auto")
        self.assertEqual(sampling.validate_freerun_cache_mode("exact"), "exact")
        self.assertEqual(sampling.validate_freerun_cache_mode("off"), "off")
        with self.assertRaises(ValueError):
            sampling.validate_freerun_cache_mode("bogus")

        class _Supported(torch.nn.Module):
            supports_freerun_cache = True

            def forward_step(self, x: torch.Tensor) -> torch.Tensor:
                return x

            def init_freerun_cache(self) -> dict:
                return {}

        self.assertTrue(sampling.supports_incremental_freerun_cache(_Supported()))
        self.assertFalse(
            sampling.supports_incremental_freerun_cache(torch.nn.Linear(2, 2))
        )

    def test_penalties_guards_and_sampling(self) -> None:
        rng = np.random.default_rng(7)
        logits = np.zeros(constants.N_ARROW_CLASSES, dtype=np.float64)
        logits[1] = 4.0
        out_rep = sampling.apply_itgpt_repetition_penalty(
            logits, [1, 2, 1, 2], base=1.5, window=4, min_ngram=2, max_ngram=2
        )
        self.assertEqual(out_rep.shape, logits.shape)

        choice = sampling.sample_from_logits(
            logits,
            rng,
            greedy=False,
            temperature=1.0,
            top_p=0.9,
            kind_preserving_top_p=True,
        )
        self.assertTrue(0 <= choice < constants.N_ARROW_CLASSES)

        holding = np.zeros(4, dtype=bool)
        beats = np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64)
        guarded = sampling.apply_short_hold_chain_guard(
            logits, [1, 2], beats, 2, holding, penalty=2.0
        )
        self.assertEqual(guarded.shape, logits.shape)

        fs = hold_state.FootStanceState()
        crossed = sampling.apply_crossover_penalty(
            logits, fs, penalty=1.0, step_beat=1.0, step_time_sec=0.5
        )
        self.assertEqual(crossed.shape, logits.shape)
        ds = sampling.apply_doublestep_penalty(logits, fs, penalty=1.0)
        self.assertEqual(ds.shape, logits.shape)

    def test_rate_controller_finalize_and_blend(self) -> None:
        spec = sampling.resolve_pad_rate_control_spec("Hard")
        self.assertEqual(len(spec), 3)
        ctrl = sampling.NoteKindRateController.for_difficulty("Challenge")
        raw = np.zeros(constants.N_ARROW_CLASSES, dtype=np.float64)
        holding = np.zeros(4, dtype=bool)
        adjusted = ctrl.apply(raw, holding=holding, delta_beat_next=0.5)
        self.assertEqual(adjusted.shape, raw.shape)
        ctrl.update(64)
        self.assertEqual(ctrl.steps, 1)

        rng = np.random.default_rng(11)
        picked = sampling.finalize_step_choice(
            raw,
            generated=[0],
            holding=holding,
            is_last_step=False,
            rng=rng,
            greedy=True,
            temperature=1.0,
            top_p=0.9,
            kind_preserving_top_p=True,
            hold_start_bias=0.0,
            enforce_validity=True,
            repetition_penalty_base=1.0,
        )
        self.assertTrue(0 <= picked < constants.N_ARROW_CLASSES)

        w = sampling.normalize_ensemble_weights(2, [3.0, 1.0])
        self.assertAlmostEqual(sum(w), 1.0)
        blended = sampling.blend_selection_logits(
            [
                np.zeros((2, constants.N_ARROW_CLASSES)),
                np.ones((2, constants.N_ARROW_CLASSES)),
            ],
            w,
            mode="logits",
        )
        self.assertEqual(blended.shape, (2, constants.N_ARROW_CLASSES))


if __name__ == "__main__":
    unittest.main()
