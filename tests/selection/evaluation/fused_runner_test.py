"""Public-API tests for stepcovnet.selection.evaluation.fused_runner."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from stepcovnet.selection import config, constants, models
from stepcovnet.selection.evaluation import fused_runner


class FusedRunnerTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in fused_runner.__all__))
        for sym in fused_runner.__all__:
            self.assertTrue(hasattr(fused_runner, sym), sym)

    def test_run_helpers_and_cache_padded(self) -> None:
        codes = np.array([1, 2, 2, 2, 3], dtype=np.int64)
        self.assertEqual(fused_runner.max_identical_run(codes), 3)
        self.assertEqual(
            fused_runner.max_identical_run(np.array([], dtype=np.int64)), 0
        )

        dev = torch.device("cpu")
        self.assertFalse(
            fused_runner.guard_cuda_vram_headroom([], b_cnt=1, bucket_len=8, device=dev)
        )
        fused_runner.trim_cuda_prefill_pool_if_high(dev)

        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type=constants.AUDIO_TYPE_NONE,
                context_len=6,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_ITGPT,
                d_model=16,
                n_heads=2,
                n_audio_layers=1,
                n_pre_cross_layers=1,
                n_cross_layers=1,
                n_post_cross_layers=1,
            ),
            run=config.SelectionRunConfig(),
        )
        mdl = models.build_selection_model(exp).eval()
        valid_pad_t = torch.ones((1, 8), dtype=torch.long)
        aux_pad_t = torch.zeros((1, 8, 2), dtype=torch.float32)
        cache = fused_runner.init_member_cache_padded(
            mdl,
            exp.dataset,
            exp.model,
            batch_size=1,
            bucket_len=8,
            valid_pad_t=valid_pad_t,
            aux_pad_t=aux_pad_t,
            pre_audio_ctx=None,
            pre_biaudio_ctx=None,
            ddc_pre_step_mert=None,
            ddcl_pre_audio_feats=None,
            device=dev,
            amp_dtype=None,
            act_dtype=torch.float32,
            static_cache=True,
        )
        self.assertIsInstance(cache, dict)

        fused_runner.log_ensemble_collapse_diagnostic(
            codes=np.array([1, 1, 2, 3], dtype=np.int64),
            max_run=2,
            ens_nonfinite=False,
            member_prepared=[
                {
                    "key": "m0",
                    "mc": exp.model,
                    "ds": exp.dataset,
                    "runner": None,
                    "model": mdl,
                }
            ],
            diag_member_tops=[[1, 1]],
            diag_member_stds=[[0.5, 0.4]],
            fused=False,
        )


if __name__ == "__main__":
    unittest.main()
