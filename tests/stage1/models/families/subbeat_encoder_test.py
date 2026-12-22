from __future__ import annotations

import unittest

import torch

from stepcovnet.stage1.models.families import subbeat_encoder


class SubbeatEncoderTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in subbeat_encoder.__all__))
        for sym in subbeat_encoder.__all__:
            self.assertTrue(hasattr(subbeat_encoder, sym), sym)

    def test_transient_encoder_and_skip_head(self) -> None:
        enc = subbeat_encoder.TransientSubBeatEncoder(8, transient_dim=4, kernel_size=3)
        h_sub = torch.randn(2, 24, 8)
        transient = torch.randn(1, 2, 24, 4)
        beat_mask = torch.ones(1, 2)
        out, _ = enc(h_sub, transient, beat_mask)
        self.assertEqual(tuple(out.shape), (2, 24, 8))

        transient48 = torch.randn(1, 2, 48, 4)
        out24, feat24, feat48 = enc.encode_with_slot48(h_sub, transient48, beat_mask)
        self.assertEqual(tuple(out24.shape), (2, 24, 8))
        self.assertEqual(tuple(feat24.shape), (1, 2, 24, 8))
        assert feat48 is not None
        self.assertEqual(tuple(feat48.shape), (1, 2, 48, 8))

        skip = subbeat_encoder.SubBeatSkipHead(
            8,
            12,
            d_skip=4,
            n_frames=24,
            multiscale=False,
            use_film=True,
            cond_dim=8,
            transient_dim=8,
        )
        logits = skip(
            out24.reshape(1, 2, 24, 8),
            torch.randn(1, 2, 12),
            beat_mask,
            torch.randn(1, 8),
            feat24,
            feat48,
        )
        self.assertEqual(tuple(logits.shape), (1, 2, 48))

        h_sub48 = torch.randn(2, 48, 8)
        out48, feat48_main, feat48_slot = enc.encode_with_slot48(
            h_sub48, transient48, beat_mask
        )
        self.assertEqual(tuple(out48.shape), (2, 48, 8))
        self.assertEqual(tuple(feat48_main.shape), (1, 2, 48, 8))
        assert feat48_slot is not None
        skip48 = subbeat_encoder.SubBeatSkipHead(
            8,
            12,
            d_skip=4,
            n_frames=48,
            multiscale=False,
            use_film=True,
            cond_dim=8,
            transient_dim=8,
        )
        logits48 = skip48(
            out48.reshape(1, 2, 48, 8),
            torch.randn(1, 2, 12),
            beat_mask,
            torch.randn(1, 8),
            feat48_main,
            feat48_slot,
        )
        self.assertEqual(tuple(logits48.shape), (1, 2, 48))

        # Validation error branches for frame mismatches and invalid n_frames
        with self.assertRaises(ValueError):
            enc(h_sub, torch.randn(1, 2, 10, 4), beat_mask)
        with self.assertRaises(ValueError):
            enc(h_sub48, torch.randn(1, 2, 10, 4), beat_mask)
        with self.assertRaises(ValueError):
            enc(torch.randn(2, 10, 8), transient, beat_mask)
        with self.assertRaises(ValueError):
            enc.slot48_logit_delta(
                torch.randn(1, 2, 10, 8), torch.randn(1, 2, 48, 8), beat_mask
            )
        with self.assertRaises(ValueError):
            subbeat_encoder.SubBeatSkipHead(8, 12, d_skip=4, n_frames=7)
        with self.assertRaises(ValueError):
            skip(
                torch.randn(1, 2, 10, 8),
                torch.randn(1, 2, 12),
                beat_mask,
            )
        # h_sub48 with 24-frame transient repeats interleave
        out48_r, _ = enc(h_sub48, transient, beat_mask)
        self.assertEqual(tuple(out48_r.shape), (2, 48, 8))
        # Compiled slot48 helpers (stubbed callable avoids slow inductor compile on CPU)
        enc._compiled_encode_slot48 = lambda hs, tr, bm: enc._encode_with_slot48_impl(
            hs, tr, bm
        )
        enc._compiled_slot48_logit_delta = lambda hs, tf, bm: (
            enc._slot48_logit_delta_impl(hs, tf, bm)
        )
        c_out, c_f24, c_f48 = enc.encode_with_slot48(h_sub, transient48, beat_mask)
        assert (
            c_f48 is not None
            and c_out.shape == (2, 24, 8)
            and c_f24.shape == (1, 2, 24, 8)
        )
        c_delta = enc.slot48_logit_delta(c_f24, c_f48, beat_mask)
        self.assertEqual(tuple(c_delta.shape), (1, 2, 48))


if __name__ == "__main__":
    unittest.main()
