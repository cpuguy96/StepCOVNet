"""Public-API tests for stepcovnet.selection.evaluation.eval_common."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from stepcovnet import runtime
from stepcovnet.selection import config, constants
from stepcovnet.selection.evaluation import eval_common


class EvalCommonTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in eval_common.__all__))
        for sym in eval_common.__all__:
            self.assertTrue(hasattr(eval_common, sym), sym)

    def test_tensor_helpers_and_ratio(self) -> None:
        cpu = torch.device("cpu")
        self.assertIsNone(eval_common.resolve_eval_amp_dtype(cpu, "auto"))
        arr = np.ones((2, 3), dtype=np.float32)
        t = eval_common.to_audio_tensor(arr, cpu, None)
        self.assertEqual(tuple(t.shape), (2, 3))
        padded = eval_common.pad_batch_axis(arr, 4, constant_values=0)
        self.assertEqual(padded.shape, (6, 3))

        self.assertEqual(eval_common.safe_ratio(3.0, 6.0), 0.5)
        self.assertEqual(eval_common.safe_ratio(3.0, 0.0), 0.0)
        self.assertGreater(eval_common.resolve_dual_ema_cache_bytes(cpu), 0)
        self.assertEqual(
            eval_common.resolve_ddcl_eval_batch_size(cpu, None),
            eval_common.DEFAULT_DDCL_HOST_EVAL_BATCH_SIZE,
        )
        self.assertEqual(
            list(eval_common.prefetch_iter([1, 2, 3], maxsize=2)), [1, 2, 3]
        )

    def test_should_pool_swapper_and_finalize_mode_logits(self) -> None:
        mc = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_ITGPT,
            use_mert_attack_sustain=True,
        )
        ds = config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_MERT,
        )
        self.assertTrue(eval_common.should_pool_seq_mert(mc, ds))

        mdl = torch.nn.Linear(3, 2)
        ema = runtime.ModelEMA(mdl, momentum=0.9)
        with eval_common.EmaParamSwapper(mdl, ema) as swapper:
            swapper.restore_raw()
            swapper.swap_to_ema()

        mode_arr = np.zeros((1, 4, constants.N_ARROW_CLASSES), dtype=np.float32)
        final_logits = eval_common.finalize_mode_logits(
            mode_arr,
            (0,),
            k4_tta=False,
            k4_tta_blend_mode="logits",
            k4_tta_keep_step0=True,
        )
        self.assertEqual(final_logits.shape, (4, constants.N_ARROW_CLASSES))

        self.assertEqual(
            eval_common.resolve_facade_hook("safe_ratio", eval_common.safe_ratio),
            eval_common.safe_ratio,
        )


if __name__ == "__main__":
    unittest.main()
