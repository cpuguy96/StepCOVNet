from __future__ import annotations

import unittest

import numpy as np
import torch
from torch.nn import functional as nn_func

from stepcovnet.selection import (
    constants,
    datasets,
    meta_stacker,
    meta_stacker_training,
)


def _make_chart(codes: list[int]) -> datasets.SelectionChart:
    n_steps = len(codes)
    return datasets.SelectionChart(
        song_key="train_test_song",
        difficulty="hard",
        meter=10,
        bpm=130.0,
        density=2.5,
        times_sec=np.arange(n_steps, dtype=np.float64) * 0.25,
        beats=np.arange(n_steps, dtype=np.float64) * 0.5,
        arrow_codes=np.asarray(codes, dtype=np.int64),
        delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((n_steps,), dtype=np.float32),
        hold_states=np.zeros((n_steps, constants.N_PANELS), dtype=np.float32),
        audio_path="",
        panel_recency=np.ones((n_steps, constants.N_PANELS), dtype=np.float32),
    )


class MetaStackerTrainingTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(
            all(not sym.startswith("_") for sym in meta_stacker_training.__all__)
        )
        for sym in meta_stacker_training.__all__:
            self.assertTrue(hasattr(meta_stacker_training, sym), sym)

    def test_trajectory_weights_and_logits_metrics(self) -> None:
        # Step 0: hold_start on left panel (128), Steps 1-2: empty (0), Step 3: hold_end (192), Step 4: tap (64)
        codes = np.array([128, 0, 0, 192, 64], dtype=np.int64)
        w = meta_stacker_training.compute_trajectory_step_weights(
            codes, hold_span_bonus=0.8
        )
        self.assertEqual(w.shape, (5,))
        self.assertGreater(float(w[0]), 1.0)
        np.testing.assert_allclose(w[1:], [1.0, 1.0, 1.0, 1.0])

        # Verify hs->tap and jmp->tap confusion counts.
        logits = np.full((3, constants.N_ARROW_CLASSES), -5.0, dtype=np.float32)
        logits[0, 64] = 3.0  # predicts tap when target is hold_start (128) -> hs->tap
        logits[1, 64] = 3.0  # predicts tap when target is jump (65) -> jmp->tap
        logits[2, 16] = 3.0  # predicts tap when target is tap (16) -> exact match
        tgts = np.array([128, 65, 16], dtype=np.int64)
        m = meta_stacker_training.compute_logits_metrics(logits, tgts)
        self.assertEqual(m["hs_to_tap"], 1)
        self.assertEqual(m["jmp_to_tap"], 1)
        self.assertAlmostEqual(m["top1_acc"], 1.0 / 3.0, places=5)
        self.assertAlmostEqual(m["kind_acc"], 1.0 / 3.0, places=5)

    def test_loss_default_ce_parity_and_dpo_finite_gradients(self) -> None:
        torch.manual_seed(7)
        mdl = meta_stacker.CausalEnsembleMetaStacker(
            n_models=2,
            top_k=8,
            seq_dim=16,
            model_families=("k4_ddcl", "k4_itgpt"),
            model_backbones=("mert", "muq"),
            use_kind_calibration_features=True,
            weights=(0.5, 0.5),
            dropout=0.0,
        )
        bsz, t_len, k_val = 2, 6, 8
        base_full = torch.randn((bsz, t_len, constants.N_ARROW_CLASSES))
        top_idx = torch.topk(base_full, k=k_val, dim=-1).indices
        base_k = torch.gather(base_full, -1, top_idx)
        cand_xf = torch.randn((bsz, t_len, k_val, mdl.n_cand_feats))
        step_xf = torch.randn((bsz, t_len, mdl.n_step_feats))
        targets = torch.tensor(
            [[128, 0, 192, 65, 64, -100], [64, 16, 4, 1, -100, -100]],
            dtype=torch.long,
        )

        # Default config matches exact unweighted cross_entropy.
        delta = mdl(base_k, cand_xf, step_xf)
        full_logits = mdl.apply_full_logits(base_full, top_idx, delta)
        loss_default = meta_stacker_training.compute_meta_stacker_loss(
            full_logits, base_full, targets
        )
        loss_ref = nn_func.cross_entropy(
            full_logits.reshape(-1, constants.N_ARROW_CLASSES),
            targets.reshape(-1),
            ignore_index=-100,
        )
        torch.testing.assert_close(loss_default, loss_ref)

        # Cost-weighted + kind-CE + tap confusion + DPO yields finite non-zero gradients.
        loss_cfg = meta_stacker_training.MetaStackerLossConfig(
            hs_target_weight=1.5,
            jmp_target_weight=1.3,
            hold_span_bonus=0.5,
            kind_ce_weight=0.25,
            dpo_weight=0.35,
            dpo_beta=1.5,
            hs_dpo_weight=1.5,
            jmp_dpo_weight=1.2,
            other_dpo_weight=0.1,
            tap_confusion_penalty=0.2,
        )
        traj_w = torch.ones((bsz, t_len), dtype=torch.float32)
        traj_w[0, 0] = 1.4
        mdl.zero_grad()
        delta_2 = mdl(base_k, cand_xf, step_xf)
        full_2 = mdl.apply_full_logits(base_full, top_idx, delta_2)
        loss_dpo = meta_stacker_training.compute_meta_stacker_loss(
            full_2, base_full, targets, loss_cfg=loss_cfg, traj_weights=traj_w
        )
        self.assertTrue(torch.isfinite(loss_dpo))
        loss_dpo.backward()
        grads = [p.grad for p in mdl.parameters() if p.grad is not None]
        self.assertTrue(len(grads) > 0)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))
        self.assertTrue(any(float(g.abs().sum()) > 0.0 for g in grads))

        # All-ignored target batch produces finite zero loss safely.
        all_ign = torch.full_like(targets, -100)
        z_loss = meta_stacker_training.compute_meta_stacker_loss(
            full_2.detach(), base_full, all_ign, loss_cfg=loss_cfg
        )
        self.assertEqual(float(z_loss.item()), 0.0)

    def test_rollout_chart_item_scheduled_sampling_masks_illegal_gt(self) -> None:
        # GT: step 0 hold_start (128), step 1 hold_end (192), step 2 tap (64), step 3 tap (16).
        # Model strongly favors single tap (64), so with ss_prob=1.0 it drops step 0 hold_start,
        # making GT hold_end (192) at step 1 illegal and masked to -100.
        chart = _make_chart([128, 192, 64, 16])
        logits_m1 = np.full((4, constants.N_ARROW_CLASSES), -6.0, dtype=np.float32)
        logits_m1[:, 64] = 4.0
        logits_m2 = logits_m1.copy()
        mdl = meta_stacker.CausalEnsembleMetaStacker(
            n_models=2,
            top_k=8,
            seq_dim=16,
            model_families=("k4_ddcl", "k4_itgpt"),
            model_backbones=("mert", "muq"),
            use_kind_calibration_features=True,
            weights=(0.5, 0.5),
            dropout=0.0,
        ).eval()
        rng = np.random.default_rng(13)
        item = meta_stacker_training.build_rollout_chart_item(
            mdl,
            [logits_m1, logits_m2],
            chart,
            scheduled_sampling_prob=1.0,
            rng=rng,
            sample_stochastic=False,
            hold_span_bonus=0.5,
        )
        self.assertEqual(item["targets"][0], 128)
        self.assertEqual(item["targets"][1], -100)
        self.assertEqual(item["targets"][2], 64)
        self.assertEqual(item["targets"][3], 16)
        self.assertGreater(float(item["traj_weights"][0]), 1.0)


if __name__ == "__main__":
    unittest.main()
