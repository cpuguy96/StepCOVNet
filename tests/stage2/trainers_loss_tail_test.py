from __future__ import annotations

import unittest

import torch

from stepcovnet.stage2 import config, constants, trainers_loss_tail


class TrainersLossTailTests(unittest.TestCase):
    """Direct public-API tests for ``stepcovnet.stage2.trainers_loss_tail``."""

    def test_public_only_all_exports(self) -> None:
        self.assertTrue(
            all(not sym.startswith("_") for sym in trainers_loss_tail.__all__)
        )
        for sym in trainers_loss_tail.__all__:
            self.assertTrue(hasattr(trainers_loss_tail, sym), sym)

    def test_compile_step_tail_fn_noop_on_cpu(self) -> None:
        fn = trainers_loss_tail.compute_rdrop_tail
        self.assertIs(
            trainers_loss_tail.compile_step_tail_fn(
                fn, torch.device("cpu"), enable=True
            ),
            fn,
        )
        self.assertIs(
            trainers_loss_tail.compile_step_tail_fn(
                fn, torch.device("cpu"), enable=False
            ),
            fn,
        )

    def test_k4_batch_mirror_involution_and_fused_rdrop_parity(self) -> None:
        torch.manual_seed(0)
        ds_cfg = config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            use_hold_state_input=True,
            use_panel_recency_input=True,
            use_foot_stance_input=True,
            use_motif_input=False,
        )
        mirror = trainers_loss_tail.K4BatchMirror(ds_cfg, torch.device("cpu"))
        targets = torch.tensor([[64, 128, -100, 16]], dtype=torch.long)
        for mode in (1, 2, 3):
            twice = mirror.mirror_targets(mirror.mirror_targets(targets, mode), mode)
            torch.testing.assert_close(twice, targets)

        logits_cat = torch.randn(4, 3, constants.N_ARROW_CLASSES)
        targets_cat = torch.randint(0, constants.N_ARROW_CLASSES, (4, 3))
        kl_targets = targets_cat[:2]
        cls_perm = mirror.cls_perms[1]

        t_ref, s0_ref = trainers_loss_tail.compute_loss_tail(
            logits_cat,
            targets_cat,
            future_logits=None,
            future_targets_t=None,
            horizon_weights=None,
            vq_loss=None,
            label_smoothing=0.0,
            polyloss_eps=0.5,
            logit_bias_t=None,
            panel_aux_w=0.15,
            note_kind_aux_w=0.2,
            note_kind_class_weights=None,
            kd_w=0.0,
            teacher_probs_t=None,
            kd_temperature=1.0,
        )
        kl_ref = trainers_loss_tail.compute_rdrop_tail(
            logits_cat[:2], logits_cat[2:], kl_targets, cls_perm, 0.5
        )
        t_fused, s0_fused = trainers_loss_tail.compute_fused_rdrop_loss_tail(
            logits_cat,
            targets_cat,
            kl_targets,
            cls_perm,
            0.5,
            future_logits=None,
            future_targets_t=None,
            horizon_weights=None,
            vq_loss=None,
            label_smoothing=0.0,
            polyloss_eps=0.5,
            logit_bias_t=None,
            panel_aux_w=0.15,
            note_kind_aux_w=0.2,
            note_kind_class_weights=None,
            kd_w=0.0,
            teacher_probs_t=None,
            kd_temperature=1.0,
        )
        torch.testing.assert_close(t_fused, t_ref + kl_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(s0_fused, s0_ref, atol=1e-5, rtol=1e-5)

    def test_aleatoric_future_logits_vq_and_fused_aux_heads(self) -> None:
        from stepcovnet.core import hold_duration
        from stepcovnet.stage2 import aleatoric_kd

        torch.manual_seed(1)
        logits = torch.randn(4, 3, constants.N_ARROW_CLASSES)
        targets = torch.randint(0, constants.N_ARROW_CLASSES, (4, 3))
        fut_logits = [torch.randn(4, 3, constants.N_ARROW_CLASSES)]
        fut_targets = torch.randint(0, constants.N_ARROW_CLASSES, (4, 3))
        vq = torch.tensor(0.25)
        ale_opts = {
            "config": aleatoric_kd.AleatoricKdConfig(),
            "n_teachers": 2,
        }
        ale_batch = {
            "idx": torch.tensor([[[0, 1]] * 3] * 4, dtype=torch.long),
            "prob": torch.full((4, 3, 2), 0.5, dtype=torch.float32),
            "jsd": torch.full((4, 3), 0.1, dtype=torch.float32),
            "ent": torch.full((4, 3), 0.5, dtype=torch.float32),
        }
        t_ale, s0_ale = trainers_loss_tail.compute_loss_tail(
            logits,
            targets,
            future_logits=fut_logits,
            future_targets_t=fut_targets,
            horizon_weights=[1.0, 0.5],
            vq_loss=vq,
            label_smoothing=0.0,
            polyloss_eps=0.5,
            logit_bias_t=None,
            panel_aux_w=0.0,
            note_kind_aux_w=0.0,
            note_kind_class_weights=None,
            kd_w=0.0,
            teacher_probs_t=None,
            kd_temperature=1.0,
            aleatoric_batch=ale_batch,
            aleatoric_opts=ale_opts,
        )
        self.assertTrue(torch.isfinite(t_ale))
        self.assertTrue(torch.isfinite(s0_ale))

        # Fused R-Drop path with hold_dur and roll heads + mirror_motif_cands empty/nonempty.
        hd_logits = torch.randn(4, 3, hold_duration.HOLD_DUR_NUM_BUCKETS)
        hd_targets = torch.zeros((4, 3), dtype=torch.long)
        roll_logits = torch.randn(4, 3, constants.N_PANELS)
        roll_targets = torch.zeros((4, 3, constants.N_PANELS))
        t_f, _ = trainers_loss_tail.compute_fused_rdrop_loss_tail(
            logits,
            targets,
            targets[:2],
            None,
            0.5,
            future_logits=None,
            future_targets_t=None,
            horizon_weights=None,
            vq_loss=None,
            label_smoothing=0.0,
            polyloss_eps=0.5,
            logit_bias_t=None,
            panel_aux_w=0.1,
            note_kind_aux_w=0.1,
            note_kind_class_weights=None,
            kd_w=0.0,
            teacher_probs_t=None,
            kd_temperature=1.0,
            hold_dur_logits=hd_logits,
            hold_dur_targets_t=hd_targets,
            hold_dur_w=0.2,
            roll_logits=roll_logits,
            roll_targets_t=roll_targets,
            roll_w=0.2,
            roll_pos_w=1.5,
        )
        self.assertTrue(torch.isfinite(t_f))

        ds_cfg = config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            use_motif_input=True,
            motif_version=2,
            use_foot_stance_input=True,
        )
        mirror = trainers_loss_tail.K4BatchMirror(ds_cfg, torch.device("cpu"))
        aux_v2 = torch.zeros(2, 3, ds_cfg.aux_dim)
        self.assertEqual(mirror.mirror_aux(aux_v2, 2).shape, aux_v2.shape)
        self.assertEqual(mirror.mirror_motif_cands({}, 1), {})
        cands = {
            "motif_cand_feats": torch.randn(2, 3, 2, 55),
            "motif_cand_targets": torch.randn(2, 3, 2, 4),
        }
        mir_c = mirror.mirror_motif_cands(cands, 1)
        self.assertEqual(mir_c["motif_cand_feats"].shape, (2, 3, 2, 55))
        self.assertEqual(mir_c["motif_cand_targets"].shape, (2, 3, 2, 4))
        self.assertIn(
            "motif_cand_targets",
            mirror.mirror_motif_cands(
                {"motif_cand_targets": cands["motif_cand_targets"]}, 1
            ),
        )
        self.assertIn(
            "motif_cand_feats",
            mirror.mirror_motif_cands(
                {"motif_cand_feats": cands["motif_cand_feats"]}, 1
            ),
        )
        # motif_version=1 skips block-2 slice in mirror_aux.
        ds_cfg_v1 = config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            use_motif_input=True,
            motif_version=1,
        )
        m_v1 = trainers_loss_tail.K4BatchMirror(ds_cfg_v1, torch.device("cpu"))
        aux_v1 = torch.zeros(2, 3, ds_cfg_v1.aux_dim)
        self.assertEqual(m_v1.mirror_aux(aux_v1, 1).shape, aux_v1.shape)


if __name__ == "__main__":
    unittest.main()
