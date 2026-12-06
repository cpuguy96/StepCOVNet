from __future__ import annotations

import unittest

import numpy as np
import torch

from stepcovnet.selection import (
    config,
    constants,
    models,
    trainers_step,
)


class SelectionTrainersStepTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in trainers_step.__all__))
        for s in trainers_step.__all__:
            self.assertTrue(hasattr(trainers_step, s), s)

    def test_valid_mask_loss_tails_and_k4_mirror(self) -> None:
        vm_full = torch.ones((2, 4), dtype=torch.bool)
        vm_partial = torch.tensor(
            [[True, True, False, False], [True, False, False, False]]
        )
        self.assertIsNone(
            trainers_step.resolve_train_valid_mask(
                {"valid_mask": vm_full},
                need_valid=False,
                is_tpu=False,
                target_device=torch.device("cpu"),
            )
        )
        self.assertIsNone(
            trainers_step.resolve_train_valid_mask(
                {"valid_mask": vm_full},
                need_valid=True,
                is_tpu=False,
                target_device=torch.device("cpu"),
            )
        )
        self.assertIsNotNone(
            trainers_step.resolve_train_valid_mask(
                {"valid_mask": vm_partial},
                need_valid=True,
                is_tpu=False,
                target_device=torch.device("cpu"),
            )
        )

        logits = torch.randn((2, 4, 256), requires_grad=True)
        logits2 = torch.randn((2, 4, 256))
        targets = torch.randint(0, 256, (2, 4))
        t_loss, s0_loss = trainers_step.compute_loss_tail(
            logits,
            targets,
            future_logits=None,
            future_targets_t=None,
            horizon_weights=None,
            vq_loss=None,
            label_smoothing=0.0,
            polyloss_eps=0.0,
            logit_bias_t=None,
            panel_aux_w=0.1,
            note_kind_aux_w=0.0,
            note_kind_class_weights=None,
            kd_w=0.0,
            teacher_probs_t=None,
            kd_temperature=1.0,
        )
        self.assertTrue(torch.isfinite(t_loss))
        self.assertTrue(torch.isfinite(s0_loss))

        ds_cfg = config.SelectionDatasetConfig(
            training_index_path="idx.json",
            use_hold_state_input=True,
            use_panel_recency_input=True,
            use_foot_stance_input=True,
        )
        mirror = trainers_step.K4BatchMirror(ds_cfg, torch.device("cpu"))
        aux = torch.randn((2, 4, ds_cfg.aux_dim))
        mir_aux = mirror.mirror_aux(aux, 1)
        self.assertEqual(mir_aux.shape, aux.shape)
        self.assertTrue(torch.allclose(mirror.mirror_aux(mir_aux, 1), aux))

        kl = trainers_step.compute_rdrop_tail(
            logits, logits2, targets, mirror.cls_perms[1], 0.5
        )
        self.assertGreaterEqual(float(kl.item()), 0.0)

        compiled = trainers_step.compile_step_tail_fn(
            trainers_step.compute_rdrop_tail, torch.device("cpu"), enable=False
        )
        self.assertIs(compiled, trainers_step.compute_rdrop_tail)

    def test_forward_and_compute_batch_losses_single_and_rdrop(self) -> None:
        torch.manual_seed(71)
        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json", audio_feature_type="none"
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_ITGPT,
                d_model=16,
                n_heads=2,
                n_pre_cross_layers=1,
                n_post_cross_layers=1,
                dropout_rate=0.0,
                prophetnet_horizons=1,
            ),
            run=config.SelectionRunConfig(rdrop_kl_weight=0.2, fuse_rdrop_batch=True),
        )
        mdl = models.build_selection_model(exp)
        aux_dim = exp.dataset.aux_dim
        prev_t = torch.randint(0, 256, (2, 6))
        aux_t = torch.rand((2, 6, aux_dim))
        targets_t = torch.randint(0, 256, (2, 6))

        tot_single, ce_single = trainers_step.compute_batch_losses(
            mdl,
            is_ddcl=False,
            is_itgpt=True,
            prev_t=prev_t,
            aux_t=aux_t,
            step_aux_t=aux_t,
            targets_t=targets_t,
            ddcl_kwargs={},
            valid_t=None,
            aud_t=None,
            teacher_probs_t=None,
            motif_cand_kwargs={},
            future_targets_t=None,
            logit_bias_t=None,
            mc_cfg=exp.model,
            run_cfg=exp.run,
            global_step=0,
            total_opt_steps=10,
            loss_tail_fn=trainers_step.compute_loss_tail,
            rdrop_tail_fn=trainers_step.compute_rdrop_tail,
            rdrop_w=0.0,
            k4_mirror=None,
            rdrop_rng=np.random.default_rng(0),
        )
        self.assertTrue(torch.isfinite(tot_single))
        self.assertTrue(torch.isfinite(ce_single))

        mirror = trainers_step.K4BatchMirror(exp.dataset, torch.device("cpu"))
        tot_rdrop, ce_rdrop = trainers_step.compute_batch_losses(
            mdl,
            is_ddcl=False,
            is_itgpt=True,
            prev_t=prev_t,
            aux_t=aux_t,
            step_aux_t=aux_t,
            targets_t=targets_t,
            ddcl_kwargs={},
            valid_t=None,
            aud_t=None,
            teacher_probs_t=None,
            motif_cand_kwargs={},
            future_targets_t=None,
            logit_bias_t=None,
            mc_cfg=exp.model,
            run_cfg=exp.run,
            global_step=1,
            total_opt_steps=10,
            loss_tail_fn=trainers_step.compute_loss_tail,
            rdrop_tail_fn=trainers_step.compute_rdrop_tail,
            rdrop_w=0.2,
            k4_mirror=mirror,
            rdrop_rng=np.random.default_rng(1),
        )
        self.assertTrue(torch.isfinite(tot_rdrop))
        self.assertTrue(torch.isfinite(ce_rdrop))


if __name__ == "__main__":
    unittest.main()
