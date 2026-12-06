from __future__ import annotations

import unittest
import warnings
from unittest import mock

import torch

from stepcovnet.selection import meta_stacker, meta_stacker_cudagraph


class MetaStackerCudaGraphTest(unittest.TestCase):
    def tearDown(self) -> None:
        meta_stacker_cudagraph.clear_meta_cg_cache()

    def test_public_only_all_exports(self) -> None:
        self.assertTrue(
            all(not sym.startswith("_") for sym in meta_stacker_cudagraph.__all__)
        )
        for sym in meta_stacker_cudagraph.__all__:
            self.assertTrue(hasattr(meta_stacker_cudagraph, sym), sym)

    def test_runner_fallback_caches_none_on_capture_error(self) -> None:
        mdl = meta_stacker.CausalEnsembleMetaStacker(
            n_models=2, seq_dim=16, dropout=0.0
        ).eval()
        w_t, nk_onehot, act_frac, rank_norm = mdl._ensure_gpu_meta_buffers(
            torch.device("cpu"), [0.5, 0.5]
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            runner = meta_stacker_cudagraph.get_or_create_meta_cg_runner(
                mdl,
                batch_size=2,
                device=torch.device("cpu"),
                weights_key=(0.5, 0.5),
                w_t=w_t,
                nk_onehot=nk_onehot,
                act_frac=act_frac,
                rank_norm=rank_norm,
                tail_dim=4,
            )
            cg_warnings = [
                w for w in caught if "CUDAGraph capture failed" in str(w.message)
            ]
            self.assertIsNone(runner)
            self.assertEqual(len(cg_warnings), 1)

            # Second lookup with the same key returns cached None without re-capturing.
            runner_2 = meta_stacker_cudagraph.get_or_create_meta_cg_runner(
                mdl,
                batch_size=2,
                device=torch.device("cpu"),
                weights_key=(0.5, 0.5),
                w_t=w_t,
                nk_onehot=nk_onehot,
                act_frac=act_frac,
                rank_norm=rank_norm,
                tail_dim=4,
            )
            self.assertIsNone(runner_2)
            cg_warnings_after = [
                w for w in caught if "CUDAGraph capture failed" in str(w.message)
            ]
            self.assertEqual(len(cg_warnings_after), 1)

    def test_cache_key_hits_when_runner_creation_succeeds(self) -> None:
        mdl = meta_stacker.CausalEnsembleMetaStacker(
            n_models=2, seq_dim=16, dropout=0.0
        ).eval()
        w_t, nk_onehot, act_frac, rank_norm = mdl._ensure_gpu_meta_buffers(
            torch.device("cpu"), [0.5, 0.5]
        )
        sentinel = mock.MagicMock(
            spec=meta_stacker_cudagraph.MetaStackerCudaGraphRunner
        )

        with mock.patch.object(
            meta_stacker_cudagraph,
            "MetaStackerCudaGraphRunner",
            return_value=sentinel,
        ) as ctor:
            r1 = meta_stacker_cudagraph.get_or_create_meta_cg_runner(
                mdl,
                batch_size=3,
                device=torch.device("cpu"),
                weights_key=(0.5, 0.5),
                w_t=w_t,
                nk_onehot=nk_onehot,
                act_frac=act_frac,
                rank_norm=rank_norm,
                tail_dim=4,
            )
            r2 = meta_stacker_cudagraph.get_or_create_meta_cg_runner(
                mdl,
                batch_size=3,
                device=torch.device("cpu"),
                weights_key=(0.5, 0.5),
                w_t=w_t,
                nk_onehot=nk_onehot,
                act_frac=act_frac,
                rank_norm=rank_norm,
                tail_dim=4,
            )
            r3 = meta_stacker_cudagraph.get_or_create_meta_cg_runner(
                mdl,
                batch_size=4,
                device=torch.device("cpu"),
                weights_key=(0.5, 0.5),
                w_t=w_t,
                nk_onehot=nk_onehot,
                act_frac=act_frac,
                rank_norm=rank_norm,
                tail_dim=4,
            )
            self.assertIs(r1, sentinel)
            self.assertIs(r2, sentinel)
            self.assertIs(r3, sentinel)
            self.assertEqual(ctor.call_count, 2)


if __name__ == "__main__":
    unittest.main()
