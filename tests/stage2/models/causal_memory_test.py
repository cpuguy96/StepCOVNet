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


if __name__ == "__main__":
    unittest.main()
