from __future__ import annotations

import pathlib
import tempfile
import unittest

import torch
from torch import nn

from stepcovnet.stage1 import evaluation, trainers
from stepcovnet.stage1.trainers import common


class CommonTest(unittest.TestCase):
    def test_public_only_all_exports_and_tpu_sync(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in common.__all__))
        for sym in common.__all__:
            self.assertTrue(hasattr(common, sym), sym)
        self.assertTrue(all(not s.startswith("_") for s in trainers.__all__))

        self.assertTrue(common.should_tpu_sync_step(4, 10, 4))
        self.assertFalse(common.should_tpu_sync_step(3, 10, 4))
        self.assertTrue(common.should_tpu_sync_step(10, 10, 4))

    def test_unwrap_move_batch_and_write_report(self) -> None:
        mod = nn.Linear(4, 4)
        self.assertIs(common.unwrap_model(mod), mod)

        batch = (
            {"audio": torch.zeros((1, 2, 4), dtype=torch.float32)},
            torch.zeros((1, 2, 48), dtype=torch.float32),
            torch.ones((1, 2), dtype=torch.bool),
        )
        inputs_d, slots_d, mask_d, hold_d = common.move_batch(
            batch, torch.device("cpu"), audio_dtype=torch.float16
        )
        self.assertEqual(inputs_d["audio"].dtype, torch.float16)
        self.assertEqual(slots_d.shape, (1, 2, 48))
        self.assertEqual(mask_d.shape, (1, 2))
        self.assertIsNone(hold_d)

        report = evaluation.Slot48EvalReport(
            f1_at_05=0.5,
            f1_max=0.6,
            best_threshold=0.5,
            null_f1_at_05=0.1,
            n_charts=1,
            n_beats=2,
            counts_at_05=evaluation.Slot48Counts(1, 0, 1),
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_p = pathlib.Path(tmp) / "eval.json"
            common.write_eval_report(report, out_p, weights="last")
            self.assertTrue(out_p.is_file())

    def test_compile_tpu_callable_eager_on_cpu(self) -> None:
        fn = lambda x: x + 1  # noqa: E731
        self.assertIs(common.compile_tpu_callable(fn, torch.device("cpu")), fn)
