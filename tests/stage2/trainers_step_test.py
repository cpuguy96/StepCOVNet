from __future__ import annotations

import unittest
from unittest import mock

import numpy as np
import torch
from torch.nn import functional as nn_func

from stepcovnet import runtime
from stepcovnet.stage2 import (
    config,
    constants,
    losses,
    models,
    trainers_setup,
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
                need_valid=False,
                is_tpu=False,
                target_device=torch.device("cpu"),
                keep_mask_for_compile=True,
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
        kept_compile = trainers_step.resolve_train_valid_mask(
            {"valid_mask": vm_full},
            need_valid=True,
            is_tpu=False,
            target_device=torch.device("cpu"),
            keep_mask_for_compile=True,
        )
        self.assertIsNotNone(kept_compile)
        assert kept_compile is not None
        self.assertTrue(torch.equal(kept_compile, vm_full))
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

    def test_fused_rdrop_polyloss_parity_and_single_log_softmax(self) -> None:
        torch.manual_seed(2026)
        b_sz, seq_len, n_cls = 3, 8, constants.N_ARROW_CLASSES
        cls_perm = torch.tensor(constants.MIRROR_TABLES[2], dtype=torch.long)
        nk_weights = (1.0, 1.6, 1.6, 1.0, 1.0)

        for shape in ((2 * b_sz, seq_len, n_cls), (2 * b_sz, n_cls)):
            logits_base = torch.randn(shape, dtype=torch.float32)
            targets_cat = torch.randint(0, n_cls, shape[:-1])
            if targets_cat.ndim == 2:
                targets_cat[:, -2:] = -100
            else:
                targets_cat[-1] = -100
            kl_targets = targets_cat[:b_sz]
            teacher_probs = torch.softmax(torch.randn(shape), dim=-1)
            teacher_probs[0] = 0.0
            logit_bias = torch.randn(n_cls) * 0.1

            for ls, eps, bias, kd_t, perm in (
                (0.0, 0.5, None, 1.0, None),
                (0.0, 0.5, None, 1.25, cls_perm),
                (0.05, 0.5, None, 1.25, cls_perm),
                (0.0, 0.5, logit_bias, 1.25, cls_perm),
            ):
                with self.subTest(
                    shape=shape, ls=ls, eps=eps, has_bias=bias is not None, kd_t=kd_t
                ):
                    logits_ref = logits_base.clone().requires_grad_(True)
                    t_ref, s0_ref = trainers_step.compute_loss_tail(
                        logits_ref,
                        targets_cat,
                        future_logits=None,
                        future_targets_t=None,
                        horizon_weights=None,
                        vq_loss=None,
                        label_smoothing=ls,
                        polyloss_eps=eps,
                        logit_bias_t=bias,
                        panel_aux_w=0.15,
                        note_kind_aux_w=0.2,
                        note_kind_class_weights=nk_weights,
                        kd_w=0.65,
                        teacher_probs_t=teacher_probs,
                        kd_temperature=kd_t,
                    )
                    kl_ref = trainers_step.compute_rdrop_tail(
                        logits_ref[:b_sz], logits_ref[b_sz:], kl_targets, perm, 0.5
                    )
                    loss_ref = t_ref + kl_ref
                    loss_ref.backward()

                    logits_fused = logits_base.clone().requires_grad_(True)
                    loss_fused, s0_fused = trainers_step.compute_fused_rdrop_loss_tail(
                        logits_fused,
                        targets_cat,
                        kl_targets,
                        perm,
                        0.5,
                        future_logits=None,
                        future_targets_t=None,
                        horizon_weights=None,
                        vq_loss=None,
                        label_smoothing=ls,
                        polyloss_eps=eps,
                        logit_bias_t=bias,
                        panel_aux_w=0.15,
                        note_kind_aux_w=0.2,
                        note_kind_class_weights=nk_weights,
                        kd_w=0.65,
                        teacher_probs_t=teacher_probs,
                        kd_temperature=kd_t,
                    )
                    loss_fused.backward()

                    self.assertLess(float((loss_ref - loss_fused).abs().item()), 1e-6)
                    self.assertLess(float((s0_ref - s0_fused).abs().item()), 1e-6)
                    assert logits_ref.grad is not None and logits_fused.grad is not None
                    self.assertLess(
                        float((logits_ref.grad - logits_fused.grad).abs().max().item()),
                        1e-5,
                    )

        # Verify shared log_softmax call count: 1 call for T=1.0, 2 calls for T=1.25.
        logits_3d = torch.randn(2 * b_sz, seq_len, n_cls)
        targets_3d = torch.randint(0, n_cls, (2 * b_sz, seq_len))
        teacher_3d = torch.softmax(torch.randn(2 * b_sz, seq_len, n_cls), dim=-1)
        with mock.patch.object(
            nn_func, "log_softmax", wraps=nn_func.log_softmax, autospec=True
        ) as spy_ls:
            trainers_step.compute_fused_rdrop_loss_tail(
                logits_3d,
                targets_3d,
                targets_3d[:b_sz],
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
                note_kind_class_weights=nk_weights,
                kd_w=0.65,
                teacher_probs_t=teacher_3d,
                kd_temperature=1.0,
            )
            self.assertEqual(spy_ls.call_count, 1)

        with mock.patch.object(
            nn_func, "log_softmax", wraps=nn_func.log_softmax, autospec=True
        ) as spy_ls_temp:
            trainers_step.compute_fused_rdrop_loss_tail(
                logits_3d,
                targets_3d,
                targets_3d[:b_sz],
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
                note_kind_class_weights=nk_weights,
                kd_w=0.65,
                teacher_probs_t=teacher_3d,
                kd_temperature=1.25,
            )
            # 3 calls: fused student log_softmax + temp-scaled student + log-space teacher.
            self.assertEqual(spy_ls_temp.call_count, 3)

        # Verify bfloat16 + all-ignored padding + fullgraph compile parity.
        logits_bf16 = logits_3d.to(torch.bfloat16).requires_grad_(True)
        logits_bf16_c = logits_bf16.detach().clone().requires_grad_(True)
        compiled_tail = torch.compile(
            trainers_step.compute_fused_rdrop_loss_tail,
            backend="aot_eager",
            fullgraph=True,
        )
        l_eager, s_eager = trainers_step.compute_fused_rdrop_loss_tail(
            logits_bf16,
            targets_3d,
            targets_3d[:b_sz],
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
            note_kind_class_weights=nk_weights,
            kd_w=0.65,
            teacher_probs_t=teacher_3d,
            kd_temperature=1.25,
        )
        l_comp, s_comp = compiled_tail(
            logits_bf16_c,
            targets_3d,
            targets_3d[:b_sz],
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
            note_kind_class_weights=nk_weights,
            kd_w=0.65,
            teacher_probs_t=teacher_3d,
            kd_temperature=1.25,
        )
        self.assertLess(float((l_eager - l_comp).abs().item()), 1e-6)
        self.assertLess(float((s_eager - s_comp).abs().item()), 1e-6)

        all_pad = torch.full_like(targets_3d, -100)
        logits_pad = logits_3d.clone().requires_grad_(True)
        l_pad, s_pad = trainers_step.compute_fused_rdrop_loss_tail(
            logits_pad,
            all_pad,
            all_pad[:b_sz],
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
            note_kind_class_weights=nk_weights,
            kd_w=0.0,
            teacher_probs_t=None,
            kd_temperature=1.25,
        )
        self.assertEqual(float(l_pad.item()), 0.0)
        self.assertEqual(float(s_pad.item()), 0.0)
        l_pad.backward()
        assert logits_pad.grad is not None
        self.assertEqual(float(logits_pad.grad.abs().max().item()), 0.0)

        with self.assertRaises(ValueError):
            trainers_step.compute_fused_rdrop_loss_tail(
                logits_3d,
                targets_3d,
                targets_3d[:b_sz],
                None,
                0.5,
                future_logits=None,
                future_targets_t=None,
                horizon_weights=None,
                vq_loss=None,
                label_smoothing=0.0,
                polyloss_eps=-0.1,
                logit_bias_t=None,
                panel_aux_w=0.0,
                note_kind_aux_w=0.0,
                note_kind_class_weights=None,
                kd_w=0.0,
                teacher_probs_t=None,
                kd_temperature=1.0,
            )

    def test_polyloss_compute_selection_loss_single_log_softmax(self) -> None:
        torch.manual_seed(99)
        logits = torch.randn((2, 8, constants.N_ARROW_CLASSES), requires_grad=True)
        targets = torch.randint(0, constants.N_ARROW_CLASSES, (2, 8))
        targets[:, -1] = -100
        with mock.patch.object(
            nn_func, "log_softmax", wraps=nn_func.log_softmax, autospec=True
        ) as spy_ls:
            tot, s0 = losses.compute_selection_loss(
                logits, targets, label_smoothing=0.05, polyloss_eps=0.5
            )
        self.assertEqual(spy_ls.call_count, 1)
        tot.backward()
        assert logits.grad is not None
        self.assertTrue(torch.isfinite(tot))
        self.assertTrue(torch.isfinite(s0))

        # Independent mathematical check against double-precision softmax + NLL + PolyLoss-1.
        with torch.no_grad():
            probs = torch.softmax(logits.detach().double(), dim=-1)
            log_p = torch.log(probs)
            valid = targets != -100
            safe_t = torch.where(valid, targets, torch.zeros_like(targets))
            log_pt = log_p.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1)
            p_t = probs.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1)
            ce_step = 0.95 * (-log_pt) + 0.05 * (-log_p.mean(dim=-1))
            ref_s0 = ce_step[valid].mean()
            ref_tot = (ce_step + 0.5 * (1.0 - p_t))[valid].mean()
        self.assertLess(float(abs(s0.item() - ref_s0.item())), 5e-6)
        self.assertLess(float(abs(tot.item() - ref_tot.item())), 5e-6)

    def test_mode_d_optimizer_and_ema_step_parity(self) -> None:
        torch.manual_seed(11)
        run_cfg = config.SelectionRunConfig(learning_rate=1e-3, weight_decay=0.01)
        mdl_a = torch.nn.Sequential(
            torch.nn.Linear(8, 12), torch.nn.LayerNorm(12), torch.nn.Linear(12, 4)
        )
        mdl_b = torch.nn.Sequential(
            torch.nn.Linear(8, 12), torch.nn.LayerNorm(12), torch.nn.Linear(12, 4)
        )
        mdl_b.load_state_dict(mdl_a.state_dict())

        fake_tpu = mock.create_autospec(torch.device, instance=True)
        fake_tpu.type = "tpu"
        opt_a = trainers_setup.build_adamw_optimizer(mdl_a, run_cfg, fake_tpu)
        self.assertTrue(opt_a.defaults.get("foreach", False))
        opt_b = torch.optim.AdamW(
            mdl_b.parameters(),
            lr=run_cfg.learning_rate,
            weight_decay=run_cfg.weight_decay,
        )
        ema_a = runtime.ModelEMA(mdl_a, momentum=0.995)
        ref_shadow = {
            n: p.detach().clone().float()
            for n, p in mdl_a.named_parameters()
            if p.requires_grad
        }
        compiled_ema_kernel = torch.compile(
            runtime.ema_update_kernel, backend="aot_eager", fullgraph=True
        )
        ema_compiled = runtime.ModelEMA(mdl_b, momentum=0.995)

        for _ in range(3):
            x = torch.randn(4, 8)
            opt_a.zero_grad(set_to_none=True)
            opt_b.zero_grad(set_to_none=True)
            mdl_a(x).square().mean().backward()
            mdl_b(x).square().mean().backward()
            runtime.clip_grad_norm(mdl_a.parameters(), 1.0, torch.device("cpu"))
            torch.nn.utils.clip_grad_norm_(mdl_b.parameters(), 1.0)

            with (
                mock.patch.object(runtime, "synchronize", autospec=True) as spy_sync,
                mock.patch.object(
                    runtime, "_try_tpu_compiled_adam_step", autospec=True
                ) as spy_comp_opt,
            ):
                # Mode D calls optimizer.step() directly on TPU when compile_tpu=False.
                runtime.optimizer_step(
                    opt_a, fake_tpu, barrier=False, compile_tpu=False
                )
                spy_comp_opt.assert_not_called()
                spy_sync.assert_not_called()
            opt_b.step()

            ema_a.update(mdl_a)
            shadows_c = [
                ema_compiled.shadow[n]
                for n, p in mdl_b.named_parameters()
                if p.requires_grad
            ]
            srcs_c = [p.detach() for p in mdl_b.parameters() if p.requires_grad]
            compiled_ema_kernel(0.995, *shadows_c, *srcs_c)
            for n, p in mdl_a.named_parameters():
                if p.requires_grad:
                    ref_shadow[n].lerp_(p.detach().float(), 1.0 - 0.995)

        for p_a, p_b in zip(mdl_a.parameters(), mdl_b.parameters(), strict=True):
            torch.testing.assert_close(p_a, p_b, atol=1e-6, rtol=1e-6)
        for n, ref in ref_shadow.items():
            torch.testing.assert_close(ema_a.shadow[n], ref, atol=0.0, rtol=0.0)
            torch.testing.assert_close(
                ema_compiled.shadow[n], ref, atol=1e-6, rtol=1e-6
            )


if __name__ == "__main__":
    unittest.main()
