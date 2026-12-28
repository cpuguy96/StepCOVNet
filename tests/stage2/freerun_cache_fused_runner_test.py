from __future__ import annotations

import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet.stacking import meta_stacker
from stepcovnet.stage2 import constants, evaluation, hold_state, models
from tests.stage2._freerun_cache_helpers import (
    _assert_freerun_parity,
    _build_model_and_exp,
    _make_synthetic_chart,
)


class FreerunCacheFusedRunnerTest(unittest.TestCase):
    """Tests for pos-cache bounds, LUT action mask, fused CUDA runner, and meta-stacker step."""

    def test_pos_cache_is_bounded_across_distinct_lengths(self) -> None:
        """Attention _pos_cache stays bounded (<= 2) across varying sequence lengths."""
        film_blk = models._FiLMTransformerBlock(
            d_model=16, n_heads=2, dropout=0.0, is_causal=False, use_film=False
        ).eval()
        cross_blk = models._CrossAttentionBlock(
            d_model=16, n_heads=2, dropout=0.0, use_rel_pos_bias=True
        ).eval()
        for seq_len in (8, 12, 16, 20):
            x = torch.zeros((1, seq_len, 16), dtype=torch.float32)
            film_blk(x)
            cross_blk(x, x)
            self.assertLessEqual(len(film_blk._pos_cache), 2)
            self.assertLessEqual(len(cross_blk._pos_cache), 2)

    def test_valid_action_mask_lut_matches_reference(self) -> None:
        """O(1) valid_action_mask LUT matches 2-foot per-panel StepMania hold rules."""
        digits = constants.ARROW_TO_DIGITS
        pressed = (digits == 1) | (digits == 2)
        released = digits == 3
        for hold_bits in range(16):
            holding = np.array(
                [(hold_bits >> col) & 1 for col in range(constants.N_PANELS)],
                dtype=np.float32,
            )
            still_held = (holding > 0.5)[None, :] & (~released)
            within_two_feet = (
                np.sum(still_held | pressed, axis=-1) <= hold_state.MAX_ACTIVE_PANELS
            )
            for is_last_step in (False, True):
                for allow_empty in (False, True):
                    expected = within_two_feet.copy()
                    for col in range(constants.N_PANELS):
                        col_d = digits[:, col]
                        if holding[col] > 0.5:
                            expected &= (
                                (col_d == 3)
                                if is_last_step
                                else ((col_d == 0) | (col_d == 3))
                            )
                        else:
                            expected &= (
                                ((col_d == 0) | (col_d == 1))
                                if is_last_step
                                else ((col_d == 0) | (col_d == 1) | (col_d == 2))
                            )
                    if not allow_empty:
                        ne = expected.copy()
                        ne[0] = False
                        if np.any(ne):
                            expected = ne
                    actual = hold_state.valid_action_mask(
                        holding, is_last_step=is_last_step, allow_empty=allow_empty
                    )
                    np.testing.assert_array_equal(actual, expected)

    def test_fused_ensemble_step_runner_matches_unfused_on_cuda(self) -> None:
        """Single fused CUDAGraph ensemble runner matches unfused CUDA parity & reuses hits."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        cuda = torch.device("cuda")
        fams = (constants.MODEL_TYPE_ITGPT, constants.MODEL_TYPE_K4_DDCL)
        members_cpu = [
            _build_model_and_exp(mt, context_len=12, seed=910 + i)
            for i, mt in enumerate(fams)
        ]
        members = [(m.to(cuda).eval(), exp) for m, exp in members_cpu]
        torch.manual_seed(777)
        ms = (
            meta_stacker.CausalEnsembleMetaStacker(
                n_models=len(members),
                top_k=16,
                seq_dim=16,
                model_families=fams,
                weights=(0.5, 0.5),
            )
            .to(cuda)
            .eval()
        )
        c1 = _make_synthetic_chart(12, seed=5100, song_key="fused/a")
        c2 = _make_synthetic_chart(14, seed=5101, song_key="fused/b")
        try:
            evaluation._FUSED_ENSEMBLE_RUNNER_CACHE.clear()
            unfused_1 = evaluation.generate_charts_ensemble_autoregressive_batched(
                members,
                [[c1, c1]],
                [0.5, 0.5],
                device=cuda,
                greedy=True,
                meta_stacker=ms,
                precision="fp32",
                compile_step=False,
            )
            caps_before = evaluation.get_static_step_runner_stats()["captures"]
            hits_before = evaluation.get_static_step_runner_stats()["hits"]
            fused_1 = evaluation.generate_charts_ensemble_autoregressive_batched(
                members,
                [[c1, c1]],
                [0.5, 0.5],
                device=cuda,
                greedy=True,
                meta_stacker=ms,
                precision="fp32",
                compile_step=True,
            )
            caps_after = evaluation.get_static_step_runner_stats()["captures"]
            self.assertGreaterEqual(caps_after - caps_before, 2)
            _assert_freerun_parity(
                fused_1[0],
                unfused_1[0],
                model_type=constants.MODEL_TYPE_ITGPT,
                err_msg="fused vs unfused CUDAGraph parity mismatch on song 1",
            )
            fused_2 = evaluation.generate_charts_ensemble_autoregressive_batched(
                members,
                [[c2, c2]],
                [0.5, 0.5],
                device=cuda,
                greedy=True,
                meta_stacker=ms,
                precision="fp32",
                compile_step=True,
            )
            unfused_2 = evaluation.generate_charts_ensemble_autoregressive_batched(
                members,
                [[c2, c2]],
                [0.5, 0.5],
                device=cuda,
                greedy=True,
                meta_stacker=ms,
                precision="fp32",
                compile_step=False,
            )
            hits_after = evaluation.get_static_step_runner_stats()["hits"]
            self.assertGreaterEqual(hits_after - hits_before, 2)
            self.assertTrue(
                all(
                    runner._fuse_tail_in_graph
                    for runner in evaluation._FUSED_ENSEMBLE_RUNNER_CACHE.values()
                )
            )
            _assert_freerun_parity(
                fused_2[0],
                unfused_2[0],
                model_type=constants.MODEL_TYPE_ITGPT,
                err_msg="fused reset_for_song parity mismatch on song 2",
            )
            # Clear B=16, capture B=24 (17 charts), verify eager reuses B=24 for B_raw=18
            # and B_raw=3 (within max_warm_b=32).
            evaluation._FUSED_ENSEMBLE_RUNNER_CACHE.clear()
            fused_b32 = evaluation.generate_charts_ensemble_autoregressive_batched(
                members,
                [[c1, c1] for _ in range(17)],
                [0.5, 0.5],
                device=cuda,
                greedy=True,
                meta_stacker=ms,
                precision="fp32",
                compile_step=True,
            )
            self.assertEqual(len(fused_b32), 17)
            caps_mid = evaluation.get_static_step_runner_stats()["captures"]
            hits_mid = evaluation.get_static_step_runner_stats()["hits"]
            fused_b18 = evaluation.generate_charts_ensemble_autoregressive_batched(
                members,
                [[c2, c2] if idx % 2 == 0 else [c1, c1] for idx in range(18)],
                [0.5, 0.5],
                device=cuda,
                greedy=True,
                meta_stacker=ms,
                precision="fp32",
                compile_step=True,
            )
            stats_b18 = evaluation.get_static_step_runner_stats()
            self.assertEqual(stats_b18["captures"], caps_mid)
            self.assertGreaterEqual(stats_b18["hits"] - hits_mid, 2)
            _assert_freerun_parity(
                fused_b18[0],
                unfused_2[0],
                model_type=constants.MODEL_TYPE_ITGPT,
                err_msg="warm-B24 reuse parity mismatch on B_raw=18",
            )
            small_inputs = [[c2, c2], [c1, c1], [c2, c2]]
            fused_b3 = evaluation.generate_charts_ensemble_autoregressive_batched(
                members,
                small_inputs,
                [0.5, 0.5],
                device=cuda,
                greedy=True,
                meta_stacker=ms,
                precision="fp32",
                compile_step=True,
            )
            stats_end = evaluation.get_static_step_runner_stats()
            self.assertEqual(stats_end["captures"], caps_mid)
            self.assertGreater(stats_end["hits"], stats_b18["hits"])
            self.assertIn(
                24, {int(k[0]) for k in evaluation._FUSED_ENSEMBLE_RUNNER_CACHE}
            )
            for idx_b, (got_arr, exp_arr) in enumerate(
                zip(fused_b3, [unfused_2[0], unfused_1[0], unfused_2[0]], strict=True)
            ):
                _assert_freerun_parity(
                    got_arr,
                    exp_arr,
                    model_type=constants.MODEL_TYPE_ITGPT,
                    err_msg=f"warm-B24 parity mismatch at index {idx_b}",
                )
            # Under compile_step_inductor=True, eager meta_stacker stays fused inside
            # CUDAGraph (_fuse_tail_in_graph=True) and warm B=48 is reused for B_raw=17 (bucket=24).
            evaluation._FUSED_ENSEMBLE_RUNNER_CACHE.clear()
            with mock.patch(
                "torch.compile", side_effect=lambda fn, **kw: fn, autospec=True
            ):
                fused_b48 = evaluation.generate_charts_ensemble_autoregressive_batched(
                    members,
                    [[c1, c1] for _ in range(33)],
                    [0.5, 0.5],
                    device=cuda,
                    greedy=True,
                    meta_stacker=ms,
                    precision="fp32",
                    compile_step=True,
                    compile_step_inductor=True,
                )
                self.assertEqual(len(fused_b48), 33)
                self.assertTrue(
                    all(
                        runner._fuse_tail_in_graph
                        for runner in evaluation._FUSED_ENSEMBLE_RUNNER_CACHE.values()
                    )
                )
                caps_48 = evaluation.get_static_step_runner_stats()["captures"]
                hits_48 = evaluation.get_static_step_runner_stats()["hits"]
                fused_b17 = evaluation.generate_charts_ensemble_autoregressive_batched(
                    members,
                    [[c2, c2] for _ in range(17)],
                    [0.5, 0.5],
                    device=cuda,
                    greedy=True,
                    meta_stacker=ms,
                    precision="fp32",
                    compile_step=True,
                    compile_step_inductor=True,
                )
            stats_48 = evaluation.get_static_step_runner_stats()
            self.assertEqual(stats_48["captures"], caps_48)
            self.assertGreaterEqual(stats_48["hits"] - hits_48, 2)
            _assert_freerun_parity(
                fused_b17[0],
                unfused_2[0],
                model_type=constants.MODEL_TYPE_ITGPT,
                err_msg="warm-B48 Inductor reuse parity mismatch on B_raw=17",
            )
        finally:
            evaluation._FUSED_ENSEMBLE_RUNNER_CACHE.clear()

    def test_fused_runner_recaptures_if_meta_stacker_to_reallocates_seq_gru(
        self,
    ) -> None:
        """Calling meta_stacker.to(cuda) between songs invalidates stale graphs cleanly."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        cuda = torch.device("cuda")
        fams = (constants.MODEL_TYPE_ITGPT, constants.MODEL_TYPE_K4_DDCL)
        members = [
            (m.to(cuda).eval(), exp)
            for i, mt in enumerate(fams)
            for m, exp in [_build_model_and_exp(mt, context_len=12, seed=920 + i)]
        ]
        torch.manual_seed(778)
        ms = (
            meta_stacker.CausalEnsembleMetaStacker(
                n_models=len(members),
                top_k=16,
                seq_dim=16,
                model_families=fams,
                weights=(0.5, 0.5),
            )
            .to(cuda)
            .eval()
        )
        c1 = _make_synthetic_chart(12, seed=5200, song_key="fused/re_a")
        c2 = _make_synthetic_chart(14, seed=5201, song_key="fused/re_b")
        try:
            evaluation._FUSED_ENSEMBLE_RUNNER_CACHE.clear()
            unfused_2 = evaluation.generate_charts_ensemble_autoregressive_batched(
                members,
                [[c2, c2]],
                [0.5, 0.5],
                device=cuda,
                greedy=True,
                meta_stacker=ms,
                precision="fp32",
                compile_step=False,
            )
            ptr_before = int(ms.seq_gru.weight_ih_l0.data_ptr())
            evaluation.generate_charts_ensemble_autoregressive_batched(
                members,
                [[c1, c1]],
                [0.5, 0.5],
                device=cuda,
                greedy=True,
                meta_stacker=ms,
                precision="fp32",
                compile_step=True,
            )
            self.assertEqual(int(ms.seq_gru.weight_ih_l0.data_ptr()), ptr_before)
            caps_before = evaluation.get_static_step_runner_stats()["captures"]
            ms.to(cuda)
            fused_2 = evaluation.generate_charts_ensemble_autoregressive_batched(
                members,
                [[c2, c2]],
                [0.5, 0.5],
                device=cuda,
                greedy=True,
                meta_stacker=ms,
                precision="fp32",
                compile_step=True,
            )
            caps_after = evaluation.get_static_step_runner_stats()["captures"]
            self.assertGreater(caps_after, caps_before)
            _assert_freerun_parity(
                fused_2[0],
                unfused_2[0],
                model_type=constants.MODEL_TYPE_ITGPT,
                err_msg="recapture parity mismatch after explicit meta_stacker.to(cuda)",
            )
        finally:
            evaluation._FUSED_ENSEMBLE_RUNNER_CACHE.clear()

    def test_meta_stacker_single_step_gemm_gru_matches_sequence_gru(self) -> None:
        """Pure-GEMM T=1 GRU eval path matches nn.GRU sequence forward on CPU and CUDA."""
        devs = [torch.device("cpu")]
        if torch.cuda.is_available():
            devs.append(torch.device("cuda"))
        for dev in devs:
            torch.manual_seed(2026)
            ms = (
                meta_stacker.CausalEnsembleMetaStacker(
                    n_models=3,
                    top_k=12,
                    seq_dim=32,
                    model_families=("itgpt_transformer", "k4_ddcl", "k4_gla"),
                    weights=(0.4, 0.35, 0.25),
                )
                .to(dev)
                .eval()
            )
            bsz, seq_len, top_k = 4, 8, 12
            base_lp = torch.randn(
                (bsz, seq_len, top_k), device=dev, dtype=torch.float32
            )
            cand_xf = torch.randn(
                (bsz, seq_len, top_k, ms.n_cand_feats), device=dev, dtype=torch.float32
            )
            step_xf = torch.randn(
                (bsz, seq_len, ms.n_step_feats), device=dev, dtype=torch.float32
            )
            cand_valid = torch.ones((bsz, seq_len, top_k), device=dev, dtype=torch.bool)
            cand_valid[:, :, -1] = False
            with torch.inference_mode():
                seq_out = ms.forward(
                    base_lp, cand_xf, step_xf, cand_valid_mask=cand_valid
                )
                hid: torch.Tensor | None = None
                step_outs: list[torch.Tensor] = []
                for t in range(seq_len):
                    d_t, hid = ms.forward_step(
                        base_lp[:, t, :],
                        cand_xf[:, t, :, :],
                        step_xf[:, t, :],
                        hidden=hid,
                        cand_valid_mask=cand_valid[:, t, :],
                    )
                    step_outs.append(d_t)
                stacked = torch.stack(step_outs, dim=1)
            torch.testing.assert_close(stacked, seq_out, atol=1e-5, rtol=1e-5)

    def test_sample_from_logits_and_pinned_host_pair_parity(self) -> None:
        """Vectorized note-kind sampling matches sum reference & pinned staging works."""
        logits = np.linspace(-2.0, 2.0, constants.N_ARROW_CLASSES, dtype=np.float32)
        logits[1] = 4.5
        kind_src = np.exp(logits.astype(np.float64))
        kind_src /= kind_src.sum()
        expected_kp = np.array(
            [kind_src[list(idx)].sum() for idx in constants.NOTE_KIND_CLASS_INDICES]
        )
        np.testing.assert_allclose(
            evaluation._NOTE_KIND_MASK_MAT @ kind_src, expected_kp, atol=1e-12
        )
        for temp in (1.0, 0.85):
            for kp in (True, False):
                rng_a = np.random.default_rng(123)
                rng_b = np.random.default_rng(123)
                a = evaluation._sample_from_logits(
                    logits,
                    rng_a,
                    greedy=False,
                    temperature=temp,
                    top_p=0.95,
                    kind_preserving_top_p=kp,
                )
                b = evaluation._sample_from_logits(
                    logits,
                    rng_b,
                    greedy=False,
                    temperature=temp,
                    top_p=0.95,
                    kind_preserving_top_p=kp,
                )
                self.assertEqual(a, b)
                self.assertGreaterEqual(a, 0)
                self.assertLess(a, constants.N_ARROW_CLASSES)
        self.assertEqual(
            evaluation._sample_from_logits(
                logits, np.random.default_rng(0), greedy=True
            ),
            1,
        )
        t_host, arr_view = evaluation._alloc_pinned_host_pair((4, 8), torch.float32)
        self.assertEqual(arr_view.shape, (4, 8))
        arr_view[2, 3] = 7.5
        self.assertAlmostEqual(float(t_host[2, 3].item()), 7.5)

    def test_fused_runner_multistream_matches_single_stream_on_cuda(self) -> None:
        """Multi-stream CUDAGraph execution preserves exact bitwise parity with 1-stream."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        cuda = torch.device("cuda")
        fams = (
            constants.MODEL_TYPE_ITGPT,
            constants.MODEL_TYPE_K4_DDCL,
            constants.MODEL_TYPE_ITGPT,
            constants.MODEL_TYPE_K4_DDCL,
        )
        members = [
            (m.to(cuda).eval(), exp)
            for i, mt in enumerate(fams)
            for m, exp in [_build_model_and_exp(mt, context_len=12, seed=940 + i)]
        ]
        torch.manual_seed(779)
        ms = (
            meta_stacker.CausalEnsembleMetaStacker(
                n_models=len(members),
                top_k=16,
                seq_dim=16,
                model_families=fams,
                weights=(0.25, 0.25, 0.25, 0.25),
            )
            .to(cuda)
            .eval()
        )
        ch = _make_synthetic_chart(12, seed=5300, song_key="fused/ms_a")
        try:
            evaluation._FUSED_ENSEMBLE_RUNNER_CACHE.clear()
            orig_cls = evaluation.FusedEnsembleStepRunner
            with mock.patch.object(
                evaluation.fused_runner,
                "FusedEnsembleStepRunner",
                side_effect=lambda *a, **kw: orig_cls(*a, num_streams=1, **kw),
                autospec=True,
            ):
                codes_1s = evaluation.generate_charts_ensemble_autoregressive_batched(
                    members,
                    [[ch, ch, ch, ch]],
                    [0.25, 0.25, 0.25, 0.25],
                    device=cuda,
                    greedy=True,
                    meta_stacker=ms,
                    precision="fp32",
                    compile_step=True,
                )
            evaluation._FUSED_ENSEMBLE_RUNNER_CACHE.clear()
            codes_4s = evaluation.generate_charts_ensemble_autoregressive_batched(
                members,
                [[ch, ch, ch, ch]],
                [0.25, 0.25, 0.25, 0.25],
                device=cuda,
                greedy=True,
                meta_stacker=ms,
                precision="fp32",
                compile_step=True,
            )
            runners = list(evaluation._FUSED_ENSEMBLE_RUNNER_CACHE.values())
            self.assertEqual(len(runners), 1)
            self.assertEqual(runners[0]._num_streams, 4)
            np.testing.assert_array_equal(codes_4s[0], codes_1s[0])
        finally:
            evaluation._FUSED_ENSEMBLE_RUNNER_CACHE.clear()


if __name__ == "__main__":
    unittest.main()
