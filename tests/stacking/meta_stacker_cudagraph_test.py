from __future__ import annotations

import unittest
import warnings
from unittest import mock

import torch

from stepcovnet.stacking import meta_stacker, meta_stacker_cudagraph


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
        sentinel = mock.create_autospec(
            meta_stacker_cudagraph.MetaStackerCudaGraphRunner, instance=True
        )

        with mock.patch.object(
            meta_stacker_cudagraph,
            "MetaStackerCudaGraphRunner",
            return_value=sentinel,
            autospec=True,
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

    def test_ensure_eval_on_device_skips_noop_and_apply_invalidates_cache(self) -> None:
        mdl = meta_stacker.CausalEnsembleMetaStacker(
            n_models=2, seq_dim=16, dropout=0.0
        ).eval()
        cpu = torch.device("cpu")
        ver_before = mdl._apply_version
        with mock.patch.object(mdl, "to", wraps=mdl.to, autospec=True) as spy_to:
            mdl.ensure_eval_on_device(cpu)
            self.assertEqual(spy_to.call_count, 0)
            self.assertEqual(mdl._apply_version, ver_before)

        w_t, nk_onehot, act_frac, rank_norm = mdl._ensure_gpu_meta_buffers(
            cpu, [0.5, 0.5]
        )
        sentinel = mock.create_autospec(
            meta_stacker_cudagraph.MetaStackerCudaGraphRunner, instance=True
        )
        with mock.patch.object(
            meta_stacker_cudagraph,
            "MetaStackerCudaGraphRunner",
            return_value=sentinel,
            autospec=True,
        ):
            meta_stacker_cudagraph.get_or_create_meta_cg_runner(
                mdl,
                batch_size=2,
                device=cpu,
                weights_key=(0.5, 0.5),
                w_t=w_t,
                nk_onehot=nk_onehot,
                act_frac=act_frac,
                rank_norm=rank_norm,
                tail_dim=4,
            )
        self.assertIn(mdl, meta_stacker_cudagraph._META_CG_CACHE)
        mdl.to(cpu)
        self.assertEqual(mdl._apply_version, ver_before + 1)
        self.assertNotIn(mdl, meta_stacker_cudagraph._META_CG_CACHE)


if __name__ == "__main__":
    unittest.main()
