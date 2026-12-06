from __future__ import annotations

import unittest

import torch

from stepcovnet.selection.models import causal_memory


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


if __name__ == "__main__":
    unittest.main()
