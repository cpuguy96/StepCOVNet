from __future__ import annotations

import unittest

import torch

from stepcovnet.selection import config, constants, trainers_loss_tail


class TrainersLossTailTests(unittest.TestCase):
    """Direct public-API tests for ``stepcovnet.selection.trainers_loss_tail``."""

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


if __name__ == "__main__":
    unittest.main()
