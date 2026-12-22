from __future__ import annotations

import types
import unittest

import numpy as np
import torch

from stepcovnet.stage1 import beat_vocab_losses, constants, losses


class BeatVocabLossesModuleTest(unittest.TestCase):
    def test_public_all_and_facade_reexports(self) -> None:
        self.assertTrue(
            all(not sym.startswith("_") for sym in beat_vocab_losses.__all__)
        )
        for sym in beat_vocab_losses.__all__:
            self.assertTrue(hasattr(beat_vocab_losses, sym), msg=sym)
            self.assertTrue(hasattr(losses, sym), msg=sym)

    def test_vocab_mining_losses_and_decode_blend(self) -> None:
        p0 = np.zeros((4, constants.N_SLOTS), dtype=np.float32)
        p0[:, 0] = 1.0
        p0[1, 24] = 1.0
        charts = [types.SimpleNamespace(slot_onsets=p0)]
        vocab = beat_vocab_losses.mine_beat_vocab_patterns(charts, vocab_size=8)
        self.assertEqual(vocab.ndim, 2)
        self.assertEqual(vocab.shape[1], constants.N_SLOTS)

        targets = torch.zeros((1, 4, constants.N_SLOTS), dtype=torch.float32)
        targets[0, :, 0] = 1.0
        targets[0, 1, 24] = 1.0
        mask = torch.ones((1, 4), dtype=torch.float32)
        tgt_idx = beat_vocab_losses.compute_beat_vocab_targets(targets, vocab)
        self.assertEqual(tgt_idx.shape, (1, 4))

        weights = beat_vocab_losses.compute_beat_transition_weights(
            targets, mask, vocab, upweight=2.0, y_vocab=tgt_idx
        )
        self.assertEqual(weights.shape, (1, 4))

        logits = torch.zeros((1, 4, vocab.shape[0] + 1), dtype=torch.float32)
        slot_logits = torch.zeros((1, 4, constants.N_SLOTS), dtype=torch.float32)
        v_loss = beat_vocab_losses.compute_beat_vocab_loss(
            logits,
            slot_logits,
            targets,
            mask,
            vocab,
            consistency_weight=0.1,
            repeat_kl_weight=0.05,
        )
        self.assertGreaterEqual(float(v_loss.item()), 0.0)
        trans_loss = beat_vocab_losses.compute_beat_transition_loss(
            torch.zeros((1, 4)), targets, mask, vocab
        )
        self.assertGreaterEqual(float(trans_loss.item()), 0.0)
        card_loss = beat_vocab_losses.compute_beat_cardinality_loss(
            torch.zeros((1, 4, 6)), targets, mask
        )
        self.assertGreaterEqual(float(card_loss.item()), 0.0)

        blended = beat_vocab_losses.apply_beat_vocab_decode_blend(
            slot_logits, logits, vocab, torch.zeros((1, 4, 8)), blend_weight=0.25
        )
        self.assertEqual(blended.shape, slot_logits.shape)

    def test_beat_vocab_validation_and_single_beat_edge_cases(self) -> None:
        with self.assertRaises(ValueError):
            beat_vocab_losses.mine_beat_vocab_patterns([], vocab_size=0)
        with self.assertRaises(ValueError):
            beat_vocab_losses.mine_beat_vocab_patterns([], vocab_size=2)
        tw = beat_vocab_losses.compute_beat_transition_weights(
            torch.zeros(1, 1, 48),
            torch.ones(1, 1),
            torch.zeros(2, 48),
            upweight=1.0,
        )
        self.assertEqual(tuple(tw.shape), (1, 1))
        tloss = beat_vocab_losses.compute_beat_transition_loss(
            torch.zeros(1, 1),
            torch.zeros(1, 1, 48),
            torch.ones(1, 1),
            torch.zeros(2, 48),
        )
        self.assertEqual(float(tloss.item()), 0.0)
        with self.assertRaises(ValueError):
            beat_vocab_losses.apply_beat_vocab_decode_blend(
                torch.zeros(1, 1, 48),
                torch.zeros(1, 1, 3),
                torch.zeros(2, 48),
                torch.ones(1, 1, 1),
                blend_weight=0.5,
                vocab_temp=0.0,
            )
        z0 = beat_vocab_losses.apply_beat_vocab_decode_blend(
            torch.zeros(1, 1, 48),
            torch.zeros(1, 1, 3),
            torch.zeros(2, 48),
            torch.ones(1, 1, 1),
            blend_weight=0.0,
        )
        self.assertEqual(tuple(z0.shape), (1, 1, 48))
