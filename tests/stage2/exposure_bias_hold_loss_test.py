from __future__ import annotations

import ast
import pathlib
import tempfile
import unittest
from typing import Any
from unittest import mock

import numpy as np
import torch
from torch.nn import functional as nn_func

from stepcovnet.stage2 import (
    config,
    constants,
    hold_losses,
    hold_state,
    losses,
    models,
    scheduled_sampling,
    trainers,
    trainers_step,
)
from stepcovnet.stage2.datasets import aux_features, loader, sequence_batch
from tests.stage2._fixtures import _SMALL_MERT_DIM, _write_synthetic_selection_dataset


class ExposureBiasHoldLossTest(unittest.TestCase):
    def test_run_config_defaults_and_validation(self) -> None:
        self.assertIs(
            losses.selection_hold_legality_loss,
            hold_losses.selection_hold_legality_loss,
        )
        self.assertIs(
            losses.selection_hold_end_active_loss,
            hold_losses.selection_hold_end_active_loss,
        )
        cfg = config.SelectionRunConfig()
        self.assertEqual(cfg.train_ss_prob, 0.0)
        self.assertEqual(cfg.train_ss_warmup_epochs, 4)
        self.assertEqual(cfg.stage1_dt_jitter_sec, 0.0)
        self.assertEqual(cfg.hold_legal_loss_weight, 0.0)
        self.assertEqual(cfg.hold_end_active_loss_weight, 0.0)
        self.assertEqual(cfg.hold_end_pos_weight, 1.0)

        cfg_one = config.SelectionRunConfig(train_ss_prob=1.0, train_ss_warmup_epochs=0)
        self.assertEqual(cfg_one.train_ss_prob, 1.0)
        self.assertEqual(cfg_one.train_ss_warmup_epochs, 0)

        bad_cases: tuple[dict[str, Any], ...] = (
            {"train_ss_prob": -0.1},
            {"train_ss_prob": 1.1},
            {"train_ss_warmup_epochs": -1},
            {"stage1_dt_jitter_sec": -0.01},
            {"hold_legal_loss_weight": -0.1},
            {"hold_end_active_loss_weight": -0.1},
            {"hold_end_pos_weight": 0.0},
            {"hold_end_pos_weight": -1.0},
        )
        for bad_kwargs in bad_cases:
            with self.subTest(bad_kwargs=bad_kwargs), self.assertRaises(ValueError):
                config.SelectionRunConfig(**bad_kwargs)

    def test_cummax_hold_refresh_bit_exact_on_corrupted_sequences(self) -> None:
        rng = np.random.default_rng(1234)
        # Corrupted sequence with orphan releases (3), repeated starts (2), taps (1),
        # and empty (0) transitions across all 4 panels.
        codes = rng.integers(0, constants.N_ARROW_CLASSES, size=(40,), dtype=np.int64)
        # Inject explicit edge patterns at the front.
        codes[0] = 2 * 64 + 3 * 16 + 1 * 4 + 2  # L=start, D=orphan_end, U=tap, R=start
        codes[1] = 2 * 64 + 0 * 16 + 3 * 4 + 3  # L=double_start, U=orphan_end, R=end
        codes[2] = 1 * 64 + 2 * 16 + 0 * 4 + 0  # L=tap while holding, D=start
        codes[3] = 3 * 64 + 3 * 16 + 2 * 4 + 0  # L=end, D=end, U=start
        gt_hold = hold_state.compute_causal_hold_states(codes)

        # Case 1: full sequence from start=0 with START_TOKEN_ID at t=0 + right padding.
        ctx = 48
        prev_seq = np.full((ctx,), constants.BLANK_TOKEN_ID, dtype=np.int64)
        prev_seq[0] = constants.START_TOKEN_ID
        prev_seq[1:40] = codes[:39]
        out_full = scheduled_sampling.compute_causal_hold_states_torch(
            torch.from_numpy(prev_seq).unsqueeze(0)
        )
        np.testing.assert_array_equal(out_full[0, :40].numpy(), gt_hold)
        np.testing.assert_array_equal(
            out_full[0, 40:].numpy(), np.zeros((8, 4), dtype=np.float32)
        )

        # Case 2: mid-chart slices (start > 0) initialized from gt_hold[start].
        for start in (1, 5, 17):
            length = 16
            prev_win = codes[start - 1 : start + length - 1]
            init_h = torch.from_numpy(gt_hold[start]).unsqueeze(0)
            out_win = scheduled_sampling.compute_causal_hold_states_torch(
                torch.from_numpy(prev_win).unsqueeze(0),
                init_hold=init_h,
            )
            np.testing.assert_array_equal(
                out_win[0].numpy(), gt_hold[start : start + length]
            )

        # Case 3: DDCL left-padded window (BLANKs, then START_TOKEN_ID, then codes).
        ddcl_prev = np.full((16,), constants.BLANK_TOKEN_ID, dtype=np.int64)
        ddcl_prev[5] = constants.START_TOKEN_ID
        ddcl_prev[6:] = codes[:10]
        out_ddcl = scheduled_sampling.compute_causal_hold_states_torch(
            torch.from_numpy(ddcl_prev).unsqueeze(0)
        )
        np.testing.assert_array_equal(
            out_ddcl[0, :5].numpy(), np.zeros((5, 4), dtype=np.float32)
        )
        np.testing.assert_array_equal(out_ddcl[0, 5:].numpy(), gt_hold[:11])

        # Case 4: seq_len == 1.
        out_single = scheduled_sampling.compute_causal_hold_states_torch(
            torch.tensor([[constants.START_TOKEN_ID]]),
            init_hold=torch.tensor([[1.0, 0.0, 1.0, 0.0]]),
        )
        np.testing.assert_array_equal(
            out_single.numpy(), np.array([[[1.0, 0.0, 1.0, 0.0]]], dtype=np.float32)
        )

    def test_k4_mirror_equivariance_hold_refresh_and_losses(self) -> None:
        ds_cfg = config.SelectionDatasetConfig(
            training_index_path="idx.json",
            use_hold_state_input=True,
        )
        mirror = trainers_step.K4BatchMirror(ds_cfg, torch.device("cpu"))
        torch.manual_seed(99)
        prev_t = torch.randint(0, constants.N_ARROW_CLASSES, (3, 10))
        prev_t[:, 0] = constants.START_TOKEN_ID
        prev_t[2, 7:] = constants.BLANK_TOKEN_ID
        init_hold = torch.tensor(
            [[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
        )
        base_hold = scheduled_sampling.compute_causal_hold_states_torch(
            prev_t, init_hold=init_hold
        )

        logits = torch.randn((3, 10, constants.N_ARROW_CLASSES), requires_grad=True)
        targets = torch.randint(0, constants.N_ARROW_CLASSES, (3, 10))
        targets[2, 7:] = -100

        base_legal = hold_losses.selection_hold_legality_loss(
            logits, targets, base_hold
        )
        base_end = hold_losses.selection_hold_end_active_loss(
            logits, targets, base_hold, pos_weight=2.5
        )
        for m in (1, 2, 3):
            p_perm = mirror.panel_perms[m]
            c_perm = mirror.cls_perms[m]
            prev_m = mirror.tok_perms[m][prev_t]
            hold_m = scheduled_sampling.compute_causal_hold_states_torch(
                prev_m, init_hold=init_hold[:, p_perm]
            )
            self.assertTrue(torch.equal(hold_m, base_hold[:, :, p_perm]))

            # MIRROR_TABLES[m] is an involution: logits[..., c_perm] puts class c's
            # logit at mirrored class c_m.
            logits_m = logits[..., c_perm]
            targets_m = mirror.mirror_targets(targets, m)
            legal_m = hold_losses.selection_hold_legality_loss(
                logits_m, targets_m, hold_m
            )
            end_m = hold_losses.selection_hold_end_active_loss(
                logits_m, targets_m, hold_m, pos_weight=2.5
            )
            self.assertLess(float((base_legal - legal_m).abs().item()), 1e-5)
            self.assertLess(float((base_end - end_m).abs().item()), 1e-5)

    def test_hold_legality_and_active_end_gradient_directions_and_compat(self) -> None:
        # Legality test: 1 valid step + 1 ignored step.
        # Panel 0 holding=1 (only 0, 3 legal; 1, 2 illegal).
        # Panel 1 holding=0 (only 0, 1, 2 legal; 3 illegal).
        hold_prior = torch.tensor([[[1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]]])
        targets = torch.tensor([[0, -100]])

        logits = torch.zeros((1, 2, constants.N_ARROW_CLASSES), requires_grad=True)
        loss_legal = hold_losses.selection_hold_legality_loss(
            logits, targets, hold_prior
        )
        loss_legal.backward()
        assert logits.grad is not None
        # Ignored position must have exact zero grad.
        self.assertTrue(torch.all(logits.grad[0, 1] == 0.0))

        # Check panel-0 state marginals: class (s0*64) isolates panel 0 with other panels=0.
        # On panel 0 (holding=1): states {1, 2} must have POSITIVE grad (penalized),
        # states {0, 3} must have NEGATIVE grad (rewarded).
        digits = constants.ARROW_TO_DIGITS
        p0_legal = (digits[:, 0] == 0) | (digits[:, 0] == 3)
        p0_illegal = (digits[:, 0] == 1) | (digits[:, 0] == 2)
        g0 = logits.grad[0, 0]
        self.assertLess(float(g0[p0_legal].sum().item()), 0.0)
        self.assertGreater(float(g0[p0_illegal].sum().item()), 0.0)

        # On panel 1 (holding=0): state {3} must have POSITIVE grad (penalized).
        p1_illegal = digits[:, 1] == 3
        self.assertGreater(float(g0[p1_illegal].sum().item()), 0.0)

        # Active hold-end release CE test:
        # Step 0: panel 0 holding=1, target = release (3*64 = 192).
        # Panel 1..3 holding=0 (must be masked out).
        hold_prior_end = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]])
        tgt_release = torch.tensor([[3 * 64]])
        z1 = torch.zeros((1, 1, constants.N_ARROW_CLASSES), requires_grad=True)
        l_w1 = hold_losses.selection_hold_end_active_loss(
            z1, tgt_release, hold_prior_end, pos_weight=1.0
        )
        l_w1.backward()
        assert z1.grad is not None
        z2 = torch.zeros((1, 1, constants.N_ARROW_CLASSES), requires_grad=True)
        l_w2 = hold_losses.selection_hold_end_active_loss(
            z2, tgt_release, hold_prior_end, pos_weight=2.0
        )
        l_w2.backward()
        assert z2.grad is not None
        # Release class (panel 0 == 3) pushed up (negative grad), continue (panel 0 == 0) pushed down.
        self.assertLess(float(z1.grad[0, 0, digits[:, 0] == 3].sum().item()), 0.0)
        self.assertGreater(float(z1.grad[0, 0, digits[:, 0] == 0].sum().item()), 0.0)
        # Positive class gradient scales linearly with pos_weight.
        self.assertTrue(torch.allclose(z2.grad, 2.0 * z1.grad, atol=1e-6))

        # When hold_prior == 0 everywhere, active hold-end loss and grad are exact 0.
        z0 = torch.randn((1, 1, constants.N_ARROW_CLASSES), requires_grad=True)
        l_inactive = hold_losses.selection_hold_end_active_loss(
            z0, tgt_release, torch.zeros_like(hold_prior_end), pos_weight=2.0
        )
        l_inactive.backward()
        assert z0.grad is not None
        self.assertEqual(float(l_inactive.item()), 0.0)
        self.assertTrue(torch.all(z0.grad == 0.0))

        # Zero-weight exact backward compat + single log_softmax call count.
        torch.manual_seed(7)
        logits_cat = torch.randn((4, 6, constants.N_ARROW_CLASSES))
        targets_cat = torch.randint(0, constants.N_ARROW_CLASSES, (4, 6))
        hold_cat = (torch.rand((4, 6, 4)) > 0.5).float()
        cls_perm = torch.tensor(constants.MIRROR_TABLES[1], dtype=torch.long)

        l_ref, s0_ref = trainers_step.compute_loss_tail(
            logits_cat[:2],
            targets_cat[:2],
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
        )
        l_zero, s0_zero = trainers_step.compute_loss_tail(
            logits_cat[:2],
            targets_cat[:2],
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
            hold_prior_t=hold_cat[:2],
            hold_legal_w=0.0,
            hold_end_active_w=0.0,
            hold_end_pos_w=2.0,
        )
        self.assertTrue(torch.equal(l_ref, l_zero))
        self.assertTrue(torch.equal(s0_ref, s0_zero))

        # Single log_softmax check in both compute_loss_tail and compute_fused_rdrop_loss_tail.
        teacher = torch.softmax(torch.randn_like(logits_cat), dim=-1)
        with mock.patch.object(
            nn_func, "log_softmax", wraps=nn_func.log_softmax, autospec=True
        ) as spy_ls:
            trainers_step.compute_loss_tail(
                logits_cat[:2],
                targets_cat[:2],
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
                kd_w=0.5,
                teacher_probs_t=teacher[:2],
                kd_temperature=1.0,
                hold_prior_t=hold_cat[:2],
                hold_legal_w=0.25,
                hold_end_active_w=0.35,
                hold_end_pos_w=2.0,
            )
            self.assertEqual(spy_ls.call_count, 1)

        with mock.patch.object(
            nn_func, "log_softmax", wraps=nn_func.log_softmax, autospec=True
        ) as spy_fused:
            trainers_step.compute_fused_rdrop_loss_tail(
                logits_cat,
                targets_cat,
                targets_cat[:2],
                cls_perm,
                0.3,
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
                kd_w=0.5,
                teacher_probs_t=teacher,
                kd_temperature=1.0,
                hold_prior_t=hold_cat,
                hold_legal_w=0.25,
                hold_end_active_w=0.35,
                hold_end_pos_w=2.0,
            )
            self.assertEqual(spy_fused.call_count, 1)

    def test_torch_compile_fullgraph_and_zero_item_calls(self) -> None:
        # Verify zero .item() calls in new pure-tensor modules.
        repo_root = pathlib.Path(__file__).resolve().parents[2]
        for rel in (
            "src/stepcovnet/stage2/hold_losses.py",
            "src/stepcovnet/stage2/scheduled_sampling.py",
        ):
            tree = ast.parse((repo_root / rel).read_text(encoding="utf-8"))
            item_calls = [
                n
                for n in ast.walk(tree)
                if isinstance(n, ast.Attribute) and n.attr == "item"
            ]
            self.assertEqual(item_calls, [], msg=f"unexpected .item() in {rel}")

        def _ss_and_refresh(
            logits_p1: torch.Tensor,
            prev_t: torch.Tensor,
            aux_t: torch.Tensor,
            targets_t: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            prev_ss, _aux_ss, step_aux_ss, new_hold = (
                scheduled_sampling.apply_scheduled_sampling_and_hold_refresh(
                    logits_p1,
                    prev_t,
                    aux_t,
                    aux_t,
                    targets_t,
                    eff_ss_p=0.5,
                    is_ddcl=False,
                    is_itgpt=True,
                    hold_state_slice=(3, 7),
                )
            )
            return prev_ss, step_aux_ss, new_hold

        compiled_ss = torch.compile(
            _ss_and_refresh, backend="aot_eager", fullgraph=True
        )
        torch.manual_seed(11)
        logits_p1 = torch.randn((2, 8, constants.N_ARROW_CLASSES))
        prev_t = torch.randint(0, constants.N_ARROW_CLASSES, (2, 8))
        prev_t[:, 0] = constants.START_TOKEN_ID
        aux_t = torch.zeros((2, 8, 9))
        targets_t = torch.randint(0, constants.N_ARROW_CLASSES, (2, 8))
        p_out, sa_out, h_out = compiled_ss(logits_p1, prev_t, aux_t, targets_t)
        self.assertEqual(p_out.shape, (2, 8))
        self.assertEqual(sa_out.shape, (2, 8, 9))
        self.assertEqual(h_out.shape, (2, 8, 4))

        compiled_tail = torch.compile(
            trainers_step.compute_fused_rdrop_loss_tail,
            backend="aot_eager",
            fullgraph=True,
        )
        logits_cat = torch.randn((4, 8, constants.N_ARROW_CLASSES), requires_grad=True)
        logits_cat_c = logits_cat.detach().clone().requires_grad_(True)
        targets_cat = torch.randint(0, constants.N_ARROW_CLASSES, (4, 8))
        hold_cat = (torch.rand((4, 8, 4)) > 0.5).float()
        cls_perm = torch.tensor(constants.MIRROR_TABLES[2], dtype=torch.long)
        l_e, s_e = trainers_step.compute_fused_rdrop_loss_tail(
            logits_cat,
            targets_cat,
            targets_cat[:2],
            cls_perm,
            0.25,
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
            hold_prior_t=hold_cat,
            hold_legal_w=0.2,
            hold_end_active_w=0.3,
            hold_end_pos_w=2.0,
        )
        l_c, s_c = compiled_tail(
            logits_cat_c,
            targets_cat,
            targets_cat[:2],
            cls_perm,
            0.25,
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
            hold_prior_t=hold_cat,
            hold_legal_w=0.2,
            hold_end_active_w=0.3,
            hold_end_pos_w=2.0,
        )
        l_e.backward()
        l_c.backward()
        self.assertLess(float((l_e - l_c).abs().item()), 1e-6)
        self.assertLess(float((s_e - s_c).abs().item()), 1e-6)
        assert logits_cat.grad is not None and logits_cat_c.grad is not None
        self.assertLess(
            float((logits_cat.grad - logits_cat_c.grad).abs().max().item()), 1e-5
        )

    def test_scheduled_sampling_changes_step_behavior_and_ddcl_sequence_models(
        self,
    ) -> None:
        self.assertEqual(scheduled_sampling.scheduled_sampling_prob(0, 0.4, 4), 0.1)
        self.assertEqual(scheduled_sampling.scheduled_sampling_prob(3, 0.4, 4), 0.4)
        self.assertEqual(scheduled_sampling.scheduled_sampling_prob(5, 0.4, 4), 0.4)
        self.assertEqual(scheduled_sampling.scheduled_sampling_prob(0, 0.4, 0), 0.4)

        torch.manual_seed(42)
        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type="none",
                use_hold_state_input=True,
                context_len=8,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_ITGPT,
                d_model=16,
                n_heads=2,
                n_pre_cross_layers=1,
                n_post_cross_layers=1,
                dropout_rate=0.0,
                prophetnet_horizons=1,
                history_dropout_max=0.0,
            ),
            run=config.SelectionRunConfig(
                hold_legal_loss_weight=0.2,
                hold_end_active_loss_weight=0.3,
                hold_end_pos_weight=2.0,
            ),
        )
        mdl = models.build_selection_model(exp)
        mdl.eval()
        prev_t = torch.randint(0, constants.N_ARROW_CLASSES, (2, 8))
        prev_t[:, 0] = constants.START_TOKEN_ID
        aux_t = torch.zeros((2, 8, exp.dataset.aux_dim))
        targets_t = torch.randint(0, constants.N_ARROW_CLASSES, (2, 8))

        seen_prevs: list[torch.Tensor] = []
        seen_step_aux: list[torch.Tensor] = []
        orig_forward = mdl.forward

        def _spy_forward(
            prev_in: torch.Tensor, aux_in: torch.Tensor, **kwargs: Any
        ) -> dict[str, Any]:
            seen_prevs.append(prev_in.detach().clone())
            sa = kwargs.get("step_aux")
            if isinstance(sa, torch.Tensor):
                seen_step_aux.append(sa.detach().clone())
            return orig_forward(prev_in, aux_in, **kwargs)

        with mock.patch.object(mdl, "forward", side_effect=_spy_forward, autospec=True):
            l_tf, _ = trainers_step.compute_batch_losses(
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
                eff_ss_p=0.0,
                hold_state_slice=exp.dataset.hold_state_slice,
                apply_history_dropout=True,
            )
            l_ss, _ = trainers_step.compute_batch_losses(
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
                rdrop_w=0.0,
                k4_mirror=None,
                rdrop_rng=np.random.default_rng(0),
                eff_ss_p=1.0,
                hold_state_slice=exp.dataset.hold_state_slice,
                apply_history_dropout=True,
            )
        # Step 1 (eff_ss_p=0.0): 1 forward pass with clean prev_t.
        # Step 2 (eff_ss_p=1.0): Pass-1 clean prev_t, then Pass-2 mixed prev_ss!
        self.assertEqual(len(seen_prevs), 3)
        self.assertTrue(torch.equal(seen_prevs[0], prev_t))
        self.assertTrue(torch.equal(seen_prevs[1], prev_t))
        self.assertFalse(torch.equal(seen_prevs[2][:, 1:], prev_t[:, 1:]))
        self.assertTrue(torch.equal(seen_prevs[2][:, 0], prev_t[:, 0]))
        expected_hold = scheduled_sampling.compute_causal_hold_states_torch(
            seen_prevs[2], init_hold=aux_t[:, 0, 3:7]
        )
        self.assertTrue(torch.equal(seen_step_aux[2][:, :, 3:7], expected_hold))
        self.assertNotEqual(float(l_tf.item()), float(l_ss.item()))

        # Exercise multi-target DDCL SS + K4-RDrop fused path.
        ddcl_exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type="none",
                use_hold_state_input=True,
                context_len=8,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_K4_DDCL,
                lstm_units=16,
                fc_dims=(16, 16),
                lstm_dropout=0.0,
                fc_dropout=0.0,
            ),
            run=config.SelectionRunConfig(
                rdrop_kl_weight=0.2,
                k4_rdrop=True,
                fuse_rdrop_batch=True,
                hold_legal_loss_weight=0.1,
                hold_end_active_loss_weight=0.2,
                hold_end_pos_weight=2.0,
            ),
        )
        ddcl_mdl = models.build_selection_model(ddcl_exp)
        ddcl_mirror = trainers_step.K4BatchMirror(ddcl_exp.dataset, torch.device("cpu"))
        ddcl_targets = torch.randint(0, constants.N_ARROW_CLASSES, (2, 4))
        tot_ddcl, ce_ddcl = trainers_step.compute_batch_losses(
            ddcl_mdl,
            is_ddcl=True,
            is_itgpt=False,
            prev_t=prev_t,
            aux_t=aux_t,
            step_aux_t=aux_t,
            targets_t=ddcl_targets,
            ddcl_kwargs={},
            valid_t=None,
            aud_t=None,
            teacher_probs_t=None,
            motif_cand_kwargs={},
            future_targets_t=None,
            logit_bias_t=None,
            mc_cfg=ddcl_exp.model,
            run_cfg=ddcl_exp.run,
            global_step=0,
            total_opt_steps=10,
            loss_tail_fn=trainers_step.compute_loss_tail,
            rdrop_tail_fn=trainers_step.compute_rdrop_tail,
            rdrop_w=0.2,
            k4_mirror=ddcl_mirror,
            rdrop_rng=np.random.default_rng(5),
            eff_ss_p=1.0,
            hold_state_slice=ddcl_exp.dataset.hold_state_slice,
        )
        self.assertTrue(torch.isfinite(tot_ddcl))
        self.assertTrue(torch.isfinite(ce_ddcl))

    def test_stage1_dt_jitter_and_clean_cache_preservation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ds_cfg = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=3,
                context_len=12,
                batch_size=4,
                mirror_augment=False,
                use_beat_phase=True,
            )
            chart = loader.load_selection_split(ds_cfg, split="train")[0]
            clean_times = chart.times_sec.copy()
            clean_dprev = chart.delta_beat_prev.copy()
            clean_dnext = chart.delta_beat_next.copy()
            clean_bphase = chart.beat_phase.copy()
            clean_aux_before = aux_features.build_aux_features(chart, ds_cfg).copy()

            batch_clean_a = sequence_batch.sample_sequence_batch(
                [chart],
                ds_cfg,
                np.random.default_rng(17),
                pool_step_mert=True,
                stage1_dt_jitter_sec=0.0,
            )
            batch_clean_b = sequence_batch.sample_sequence_batch(
                [chart],
                ds_cfg,
                np.random.default_rng(17),
                pool_step_mert=True,
            )
            for k in batch_clean_a:
                np.testing.assert_array_equal(batch_clean_a[k], batch_clean_b[k])

            sigma = 0.02
            for pool_mert in (False, True):
                batch_jit = sequence_batch.sample_sequence_batch(
                    [chart],
                    ds_cfg,
                    np.random.default_rng(17),
                    pool_step_mert=pool_mert,
                    stage1_dt_jitter_sec=sigma,
                )
                self.assertFalse(
                    np.allclose(
                        batch_jit["aux"][:, :, :3], batch_clean_a["aux"][:, :, :3]
                    )
                )
                # Chart arrays and cached clean aux must remain completely untouched.
                np.testing.assert_array_equal(chart.times_sec, clean_times)
                np.testing.assert_array_equal(chart.delta_beat_prev, clean_dprev)
                np.testing.assert_array_equal(chart.delta_beat_next, clean_dnext)
                np.testing.assert_array_equal(chart.beat_phase, clean_bphase)
                clean_aux_after = aux_features.build_aux_features(chart, ds_cfg)
                np.testing.assert_array_equal(clean_aux_after, clean_aux_before)

            # Pooled MERT dt-jitter must stay on the O(1) precomputed cache and
            # never trigger raw song-audio disk reloads (prevents Dual-SSL LRU
            # thrashing on TPU/L4 runs).
            chart.get_ddcl_mert_pooled(radius=ds_cfg.audio_radius)
            with mock.patch.object(
                chart,
                "load_song_audio",
                side_effect=AssertionError("dt jitter bypassed pooled MERT cache"),
                autospec=True,
            ):
                batch_cached = sequence_batch.sample_sequence_batch(
                    [chart],
                    ds_cfg,
                    np.random.default_rng(17),
                    pool_step_mert=True,
                    stage1_dt_jitter_sec=sigma,
                )
            self.assertIn("step_audio", batch_cached)
            self.assertFalse(
                np.allclose(
                    batch_cached["aux"][:, :, :3], batch_clean_a["aux"][:, :, :3]
                )
            )

    def test_train_selection_e2e_with_pivot1_knobs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            out_dir = root / "out_ss"
            exp = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(idx_path),
                    data_root=str(root),
                    audio_feature_type="mert",
                    audio_radius=3,
                    context_len=12,
                    batch_size=2,
                    use_hold_state_input=True,
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_ITGPT,
                    d_model=16,
                    n_heads=2,
                    n_audio_layers=1,
                    n_pre_cross_layers=1,
                    n_post_cross_layers=1,
                    cnn_hidden=4,
                    dropout_rate=0.0,
                    use_rvq=False,
                    prophetnet_horizons=1,
                    history_dropout_max=0.2,
                    history_dropout_warmup_steps=2,
                    mert_dim=_SMALL_MERT_DIM,
                ),
                run=config.SelectionRunConfig(
                    epoch=2,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    model_output_dir=str(out_dir),
                    train_ss_prob=0.5,
                    train_ss_warmup_epochs=2,
                    stage1_dt_jitter_sec=0.015,
                    hold_legal_loss_weight=0.1,
                    hold_end_active_loss_weight=0.1,
                    hold_end_pos_weight=2.0,
                ),
            )
            summary = trainers.train_selection(exp, device="cpu", precision="fp32")
            self.assertTrue(np.isfinite(summary["best_val_loss"]))
            self.assertEqual(summary["epochs_completed"], 2)

    def test_hold_losses_reject_non_positive_pos_weight(self) -> None:
        panel_lp = torch.zeros((1, 4, 4))
        panel_t = torch.zeros((1, 4), dtype=torch.long)
        hold_p = torch.zeros((1, 4))
        valid_f = torch.ones((1,))
        with self.assertRaisesRegex(ValueError, "pos_weight"):
            hold_losses.selection_hold_end_active_loss_from_panel_lp(
                panel_lp, panel_t, hold_p, valid_f, pos_weight=0.0
            )
        with self.assertRaisesRegex(ValueError, "pos_weight"):
            hold_losses.selection_roll_bce_loss(
                torch.zeros((1, 4)),
                torch.zeros((1,), dtype=torch.long),
                torch.zeros((1, 4)),
                pos_weight=0.0,
            )


if __name__ == "__main__":
    unittest.main()
