from __future__ import annotations

import unittest

import torch

from stepcovnet.stage2.models import causal_memory


class SelectionModelsCausalMemoryTest(unittest.TestCase):
    def test_sequence_vs_incremental_static_memory_parity(self) -> None:
        torch.manual_seed(1)
        head = causal_memory.FullSongCausalMemoryHead(
            hidden_dim=8, audio_rhythm_dim=6, mem_dim=8, n_heads=2, dropout=0.0
        )
        head.eval()
        bs, seq_len = 2, 6
        h = torch.randn(bs, seq_len, 8)
        aud = torch.randn(bs, seq_len, 6)
        prev_tokens = torch.randint(0, 256, (bs, seq_len))

        out_seq, delta_seq, next_state = head(h, aud, prev_tokens)
        self.assertEqual(out_seq.shape, (bs, seq_len, 8))
        self.assertEqual(delta_seq.shape, (bs, seq_len, 256))
        self.assertEqual(next_state[0].shape, (bs, 1, 8))
        self.assertEqual(next_state[2].shape, (bs, 2, seq_len - 1, 4))

        # Incremental step-by-step decoding using preallocated static state.
        state = head.init_static_state(
            bs, max_steps=seq_len, device=h.device, dtype=h.dtype
        )
        step_outs = []
        for t in range(seq_len):
            out_t, _delta_t, state = head(
                h[:, t : t + 1],
                aud[:, t : t + 1],
                prev_tokens[:, t : t + 1],
                memory_state=state,
                step_idx=t,
            )
            step_outs.append(out_t[:, 0])
        inc_seq = torch.stack(step_outs, dim=1)
        torch.testing.assert_close(inc_seq, out_seq, atol=1e-5, rtol=1e-5)

        # Head-count divisor loop, validation guards, and legacy static state (has_null_slot0=False).
        mem_div = causal_memory.FullSongCausalMemoryHead(
            hidden_dim=8, audio_rhythm_dim=6, mem_dim=9, n_heads=4
        )
        self.assertEqual(mem_div.n_heads, 3)
        with self.assertRaises(ValueError):
            head(h, aud, prev_tokens, query_last_n=0)
        with self.assertRaises(ValueError):
            head(h, aud, prev_tokens, query_last_only=True, query_last_n=2)
        with self.assertRaises(ValueError):
            head(
                h[:, :1],
                aud[:, :1],
                prev_tokens[:, :1],
                memory_state=state,
                query_last_only=True,
            )
        with self.assertRaises(ValueError):
            head(h, aud, prev_tokens, query_last_n=2, query_h=h[:, :3])

        # Exercise query_last_only, query_last_n, and explicit query_h paths.
        q1_out, q1_delta, _ = head(h, aud, prev_tokens, query_last_only=True)
        self.assertEqual(q1_out.shape, (bs, 1, 8))
        self.assertEqual(q1_delta.shape, (bs, 1, 256))
        qn_out, qn_delta, _ = head(h, aud, prev_tokens, query_last_n=2)
        self.assertEqual(qn_out.shape, (bs, 2, 8))
        self.assertEqual(qn_delta.shape, (bs, 2, 256))
        qh_out, _, _ = head(h, aud, prev_tokens, query_last_n=2, query_h=h[:, -2:])
        torch.testing.assert_close(qh_out, qn_out, atol=1e-5, rtol=1e-5)

        legacy_state = {
            "static": True,
            "has_null_slot0": False,
            "prev_h": torch.zeros(bs, 1, 8),
            "prev_aud": torch.zeros(bs, 1, 6),
            "k_buf": torch.zeros(bs, 2, seq_len, 4),
            "v_buf": torch.zeros(bs, 2, seq_len, 4),
            "arrow_buf": torch.zeros(bs, seq_len, dtype=torch.long),
            "slots": torch.arange(seq_len, dtype=torch.long),
        }
        leg_out, leg_delta, _ = head(
            h[:, :1],
            aud[:, :1],
            prev_tokens[:, :1],
            memory_state=legacy_state,
            step_idx=1,
        )
        self.assertEqual(leg_out.shape, (bs, 1, 8))
        self.assertEqual(leg_delta.shape, (bs, 1, 256))

        # Verify bf16 sequence scores + pointer-copy bmm path matches fp32 closely.
        head_bf = head.to(dtype=torch.bfloat16)
        out_bf, delta_bf, _ = head_bf(
            h.to(torch.bfloat16), aud.to(torch.bfloat16), prev_tokens
        )
        self.assertEqual(out_bf.dtype, torch.bfloat16)
        self.assertEqual(delta_bf.dtype, torch.float32)
        self.assertTrue(torch.all(torch.isfinite(out_bf)))
        self.assertTrue(torch.all(torch.isfinite(delta_bf)))
        torch.testing.assert_close(out_bf.float(), out_seq, atol=3e-2, rtol=3e-2)
        torch.testing.assert_close(delta_bf, delta_seq, atol=3e-2, rtol=3e-2)

    def test_cuda_scatter_add_matches_one_hot_bmm_fwd_bwd_and_compile(self) -> None:
        from unittest import mock

        from stepcovnet.stage2 import constants

        class _FakeCudaTagTensor(torch.Tensor):
            @property
            def device(self) -> torch.device:  # type: ignore[override]
                return torch.device("cuda", 0)

            @classmethod
            def _unwrap(cls, obj: object) -> object:
                if isinstance(obj, cls):
                    return obj.as_subclass(torch.Tensor)
                if isinstance(obj, list):
                    return [cls._unwrap(x) for x in obj]
                if isinstance(obj, tuple):
                    return tuple(cls._unwrap(x) for x in obj)
                return obj

            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
                del types
                raw_args = tuple(cls._unwrap(a) for a in args)
                raw_kw = {k: cls._unwrap(v) for k, v in (kwargs or {}).items()}
                return func(*raw_args, **raw_kw)

        orig_ones = torch.ones

        def _cpu_ones(*args: object, **kwargs: object) -> torch.Tensor:
            dev = kwargs.get("device")
            if isinstance(dev, torch.device) and dev.type == "cuda":
                kwargs["device"] = torch.device("cpu")
            return orig_ones(*args, **kwargs)  # type: ignore[arg-type]

        torch.manual_seed(9)
        bs, seq_len = 2, 8
        head = causal_memory.FullSongCausalMemoryHead(
            hidden_dim=8, audio_rhythm_dim=6, mem_dim=8, n_heads=2, dropout=0.0
        ).eval()
        h_cpu = torch.randn(bs, seq_len, 8, requires_grad=True)
        aud_cpu = torch.randn(bs, seq_len, 6, requires_grad=True)
        prev_tokens = torch.randint(0, constants.N_ARROW_CLASSES, (bs, seq_len))
        # Include non-arrow START/PAD tokens to verify zero-contribution masking.
        prev_tokens[0, 1] = constants.START_TOKEN_ID
        prev_tokens[1, 3] = constants.N_ARROW_CLASSES + 1
        vm = torch.ones(bs, seq_len, dtype=torch.bool)
        vm[1, -2:] = False

        for q_n in (None, 1, 3):
            head.zero_grad(set_to_none=True)
            out_bmm, delta_bmm, _ = head(
                h_cpu, aud_cpu, prev_tokens, valid_mask=vm, query_last_n=q_n
            )
            (out_bmm.square().sum() + delta_bmm.square().sum()).backward()
            g_h_bmm = h_cpu.grad.detach().clone()
            g_a_bmm = aud_cpu.grad.detach().clone()
            g_hw_bmm = head.head_copy_logits.grad.detach().clone()
            g_sc_bmm = head.copy_scale.grad.detach().clone()

            h_cpu.grad = None
            aud_cpu.grad = None
            head.zero_grad(set_to_none=True)
            h_cuda_tag = h_cpu.detach().clone().requires_grad_(True)
            aud_cuda_tag = aud_cpu.detach().clone().requires_grad_(True)
            with mock.patch.object(torch, "ones", _cpu_ones):
                out_sc, delta_sc, _ = head(
                    h_cuda_tag.as_subclass(_FakeCudaTagTensor),
                    aud_cuda_tag,
                    prev_tokens,
                    valid_mask=vm,
                    query_last_n=q_n,
                )
            (out_sc.square().sum() + delta_sc.square().sum()).backward()
            torch.testing.assert_close(out_sc, out_bmm, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(delta_sc, delta_bmm, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(h_cuda_tag.grad, g_h_bmm, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(aud_cuda_tag.grad, g_a_bmm, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(
                head.head_copy_logits.grad, g_hw_bmm, atol=1e-5, rtol=1e-5
            )
            torch.testing.assert_close(
                head.copy_scale.grad, g_sc_bmm, atol=1e-5, rtol=1e-5
            )

        # Verify out-of-place scatter_add is torch.compile-compatible with backward.
        def _scatter_copy(
            p_copy: torch.Tensor, safe_arrows: torch.Tensor
        ) -> torch.Tensor:
            idx = safe_arrows.unsqueeze(1).expand(p_copy.shape[0], p_copy.shape[1], -1)
            return p_copy.new_zeros(
                (p_copy.shape[0], p_copy.shape[1], constants.N_ARROW_CLASSES)
            ).scatter_add(-1, idx, p_copy)

        p_in = torch.rand(bs, seq_len, seq_len - 1, requires_grad=True)
        arr_in = prev_tokens[:, 1:].clamp(0, constants.N_ARROW_CLASSES - 1)
        compiled_sc = torch.compile(_scatter_copy, backend="eager")
        dist_c = compiled_sc(p_in, arr_in)
        dist_c.square().sum().backward()
        g_c = p_in.grad.detach().clone()
        p_ref = p_in.detach().clone().requires_grad_(True)
        oh = torch.nn.functional.one_hot(arr_in, constants.N_ARROW_CLASSES).float()
        dist_r = torch.bmm(p_ref, oh)
        dist_r.square().sum().backward()
        torch.testing.assert_close(dist_c, dist_r, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(g_c, p_ref.grad, atol=1e-6, rtol=1e-6)

        # Verify FullSongCausalMemoryHead directly under bf16 & fp16 autocast
        # (including torch.compile on the head forward pass).
        out_full, delta_full, _ = head(h_cpu, aud_cpu, prev_tokens, valid_mask=vm)
        for ac_dt, tol in ((torch.bfloat16, 4e-2), (torch.float16, 5e-3)):
            with torch.amp.autocast(device_type="cpu", dtype=ac_dt):
                out_ac, delta_ac, _ = head(h_cpu, aud_cpu, prev_tokens, valid_mask=vm)
            self.assertEqual(delta_ac.dtype, torch.float32)
            self.assertTrue(torch.all(torch.isfinite(out_ac)))
            self.assertTrue(torch.all(torch.isfinite(delta_ac)))
            torch.testing.assert_close(out_ac.float(), out_full, atol=tol, rtol=tol)
            torch.testing.assert_close(delta_ac, delta_full, atol=tol, rtol=tol)

        head_c = torch.compile(head, backend="eager")
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            out_hc, delta_hc, _ = head_c(h_cpu, aud_cpu, prev_tokens, valid_mask=vm)
        self.assertEqual(delta_hc.dtype, torch.float32)
        self.assertTrue(torch.all(torch.isfinite(out_hc)))
        self.assertTrue(torch.all(torch.isfinite(delta_hc)))
        torch.testing.assert_close(out_hc.float(), out_full, atol=4e-2, rtol=4e-2)
        torch.testing.assert_close(delta_hc, delta_full, atol=4e-2, rtol=4e-2)


if __name__ == "__main__":
    unittest.main()
