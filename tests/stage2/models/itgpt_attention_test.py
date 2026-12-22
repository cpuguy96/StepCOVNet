from __future__ import annotations

import unittest

import torch

from stepcovnet.stage2.models.baselines import itgpt_attention


class SelectionModelsItgptAttentionTest(unittest.TestCase):
    def test_tpu_or_sdpa_and_t5_relative_position_bucket(self) -> None:
        q = torch.randn(2, 2, 5, 4)
        k = torch.randn(2, 2, 5, 4)
        v = torch.randn(2, 2, 5, 4)
        out = itgpt_attention._tpu_or_sdpa_attention(
            q, k, v, attn_mask=None, dropout_p=0.0, training=False, is_causal=True
        )
        self.assertEqual(out.shape, (2, 2, 5, 4))

        mask = torch.ones(2, 1, 5, 5, dtype=torch.bool)
        mask[:, :, :, -1] = False
        out_m = itgpt_attention._tpu_or_sdpa_attention(
            q, k, v, attn_mask=mask, dropout_p=0.0, training=False, is_causal=False
        )
        self.assertEqual(out_m.shape, (2, 2, 5, 4))

        rel = torch.arange(-4, 5).unsqueeze(0)
        buckets = itgpt_attention._t5_relative_position_bucket(
            rel, num_buckets=8, max_distance=16
        )
        self.assertEqual(buckets.shape, (1, 9))
        self.assertTrue(torch.all((buckets >= 0) & (buckets < 16)))

    def test_cross_attention_block_full_vs_kv_cached_step_parity(self) -> None:
        torch.manual_seed(2)
        blk = itgpt_attention._CrossAttentionBlock(
            d_model=8,
            n_heads=2,
            dropout=0.0,
            use_rel_pos_bias=True,
            max_len=12,
            num_buckets=8,
        )
        blk.eval()
        queries = torch.randn(2, 5, 8)
        memory = torch.randn(2, 5, 8)
        mem_mask = torch.tensor(
            [[True, True, True, True, False], [True, True, True, False, False]]
        ).view(2, 1, 1, 5)

        full = blk(queries, memory, memory_mask=mem_mask)
        kv = blk.precompute_kv(memory)
        rel_tbl = blk.precompute_rel_bias_table(
            5, 5, device=queries.device, dtype=queries.dtype
        )
        k_arange = torch.arange(5, device=queries.device)
        steps = [
            blk.forward_step(
                queries[:, t : t + 1],
                kv,
                pos_idx=t,
                memory_mask=mem_mask,
                rel_bias_table=rel_tbl,
                k_arange=k_arange,
                max_q_len=5,
            )
            for t in range(5)
        ]
        torch.testing.assert_close(torch.cat(steps, dim=1), full, atol=1e-5, rtol=1e-5)

        self.assertIsNone(
            blk.precompute_rel_bias_table(
                5, 0, device=queries.device, dtype=queries.dtype
            )
        )
        step_no_tbl = blk.forward_step(
            queries[:, 0:1], kv, pos_idx=0, memory_mask=mem_mask
        )
        self.assertEqual(step_no_tbl.shape, (2, 1, 8))
        step_no_mask = blk.forward_step(
            queries[:, 0:1], kv, pos_idx=0, memory_mask=None
        )
        self.assertEqual(step_no_mask.shape, (2, 1, 8))

        blk_norp = itgpt_attention._CrossAttentionBlock(
            d_model=8, n_heads=2, dropout=0.0, use_rel_pos_bias=False
        ).eval()
        self.assertEqual(blk_norp(queries, memory).shape, (2, 5, 8))
        kv_nr = blk_norp.precompute_kv(memory)
        self.assertEqual(
            blk_norp.forward_step(queries[:, 0:1], kv_nr, pos_idx=0).shape, (2, 1, 8)
        )

        # Simulate CUDA eval single-step static KV fast path purely on CPU (fp16 & fp32).
        class _FakeCudaTagTensor(torch.Tensor):
            @property
            def device(self) -> torch.device:  # type: ignore[override]
                return torch.device("cuda", 0)

            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
                del types
                raw_args = tuple(
                    a.as_subclass(torch.Tensor) if isinstance(a, cls) else a
                    for a in args
                )
                raw_kw = {
                    k: (v.as_subclass(torch.Tensor) if isinstance(v, cls) else v)
                    for k, v in (kwargs or {}).items()
                }
                return func(*raw_args, **raw_kw)

        for dt in (torch.float16, torch.float32):
            q_cpu = torch.randn(1, 2, 1, 4, dtype=dt)
            k_new = torch.randn(1, 2, 1, 4, dtype=dt)
            v_new = torch.randn(1, 2, 1, 4, dtype=dt)
            kv_c = {
                "k": torch.zeros(1, 2, 4, 4, dtype=dt),
                "v": torch.zeros(1, 2, 4, 4, dtype=dt),
                "step_of_slot": torch.full((4,), -1, dtype=torch.long),
            }
            out_cuda_sim = itgpt_attention.static_kv_step_attention(
                q_cpu.as_subclass(_FakeCudaTagTensor),
                k_new,
                v_new,
                kv_c,
                pos_idx=0,
                dropout_p=0.0,
                training=False,
            )
            self.assertEqual(out_cuda_sim.shape, (1, 2, 1, 4))
            self.assertEqual(out_cuda_sim.dtype, dt)
            self.assertTrue(torch.isfinite(out_cuda_sim).all())

        # Also simulate CUDA fp16 non-multiple-of-8 head_dim SDPA pad fast path on CPU.
        q_pad = torch.randn(1, 2, 3, 4, dtype=torch.float16)
        k_pad = torch.randn(1, 2, 3, 4, dtype=torch.float16)
        v_pad = torch.randn(1, 2, 3, 4, dtype=torch.float16)
        out_pad = itgpt_attention._tpu_or_sdpa_attention(
            q_pad.as_subclass(_FakeCudaTagTensor),
            k_pad,
            v_pad,
            attn_mask=None,
            dropout_p=0.0,
            training=False,
            is_causal=True,
        )
        self.assertEqual(out_pad.shape, (1, 2, 3, 4))
        self.assertEqual(out_pad.dtype, torch.float16)
        self.assertTrue(torch.isfinite(out_pad).all())

        from unittest import mock

        with mock.patch.object(
            itgpt_attention.runtime, "is_tpu_device", return_value=True, autospec=True
        ):
            out_tpu = itgpt_attention._tpu_or_sdpa_attention(
                torch.randn(1, 2, 3, 4),
                torch.randn(1, 2, 3, 4),
                torch.randn(1, 2, 3, 4),
                attn_mask=None,
                dropout_p=0.1,
                training=True,
                is_causal=False,
            )
            self.assertEqual(out_tpu.shape, (1, 2, 3, 4))

        with mock.patch.object(
            torch.compiler, "is_compiling", return_value=True, autospec=True
        ):
            comp_out = blk(queries, memory, memory_mask=mem_mask)
            self.assertEqual(comp_out.shape, (2, 5, 8))


if __name__ == "__main__":
    unittest.main()
