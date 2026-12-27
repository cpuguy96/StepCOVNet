from __future__ import annotations

import typing
import unittest
from typing import Any
from unittest import mock

import numpy as np
import torch
import torch._dynamo as dynamo

from stepcovnet.stage2 import config, constants, models, trainers_step


class ScheduledSamplingEvalModeTest(unittest.TestCase):
    """Verify Pass-1 SS runs deterministically in eval mode and restores train mode."""

    def test_eval_mode_context_restores_training_state_including_on_error(self) -> None:
        mdl = torch.nn.Dropout(p=0.5)
        mdl.train(True)
        with trainers_step.eval_mode_context(mdl):
            self.assertFalse(mdl.training)
        self.assertTrue(mdl.training)

        with self.assertRaises(RuntimeError), trainers_step.eval_mode_context(mdl):
            self.assertFalse(mdl.training)
            raise RuntimeError("boom")
        self.assertTrue(mdl.training)

        mdl.eval()
        with trainers_step.eval_mode_context(mdl):
            self.assertFalse(mdl.training)
        self.assertFalse(mdl.training)

    def test_pass1_ss_deterministic_on_high_dropout_ddcl_and_itgpt(self) -> None:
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
                lstm_dropout=0.5,
                fc_dropout=0.5,
            ),
            run=config.SelectionRunConfig(),
        )
        ddcl_mdl = models.build_selection_model(ddcl_exp)
        ddcl_mdl.train(True)
        prev_t = torch.randint(0, constants.N_ARROW_CLASSES, (2, 8))
        prev_t[:, 0] = constants.START_TOKEN_ID
        aux_t = torch.zeros((2, 8, ddcl_exp.dataset.aux_dim))
        targets_t = torch.randint(0, constants.N_ARROW_CLASSES, (2, 4))

        pass1_logits: list[torch.Tensor] = []
        pass_modes: list[bool] = []
        orig_forward = ddcl_mdl.forward

        def _spy_forward(
            prev_in: torch.Tensor, aux_in: torch.Tensor, **kwargs: Any
        ) -> dict[str, Any]:
            pass_modes.append(bool(ddcl_mdl.training))
            out = orig_forward(prev_in, aux_in, **kwargs)
            if not ddcl_mdl.training:
                pass1_logits.append(out["logits"].detach().clone())
            return out

        with mock.patch.object(
            ddcl_mdl, "forward", side_effect=_spy_forward, autospec=True
        ):
            for seed in (11, 22):
                torch.manual_seed(seed)
                loss, _ = trainers_step.compute_batch_losses(
                    ddcl_mdl,
                    is_ddcl=True,
                    is_itgpt=False,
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
                    mc_cfg=ddcl_exp.model,
                    run_cfg=ddcl_exp.run,
                    global_step=0,
                    total_opt_steps=10,
                    loss_tail_fn=trainers_step.compute_loss_tail,
                    rdrop_tail_fn=trainers_step.compute_rdrop_tail,
                    rdrop_w=0.0,
                    k4_mirror=None,
                    rdrop_rng=np.random.default_rng(0),
                    eff_ss_p=0.5,
                    hold_state_slice=ddcl_exp.dataset.hold_state_slice,
                )
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(ddcl_mdl.training)

        self.assertEqual(pass_modes, [False, True, False, True])
        self.assertEqual(len(pass1_logits), 2)
        torch.testing.assert_close(pass1_logits[0], pass1_logits[1], atol=0.0, rtol=0.0)

        # Also verify exception during Pass-1 restores model.training == True.
        with mock.patch.object(
            ddcl_mdl, "forward", side_effect=RuntimeError("pass1_err"), autospec=True
        ):
            with self.assertRaises(RuntimeError):
                trainers_step.compute_batch_losses(
                    ddcl_mdl,
                    is_ddcl=True,
                    is_itgpt=False,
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
                    mc_cfg=ddcl_exp.model,
                    run_cfg=ddcl_exp.run,
                    global_step=0,
                    total_opt_steps=10,
                    loss_tail_fn=trainers_step.compute_loss_tail,
                    rdrop_tail_fn=trainers_step.compute_rdrop_tail,
                    rdrop_w=0.0,
                    k4_mirror=None,
                    rdrop_rng=np.random.default_rng(0),
                    eff_ss_p=0.5,
                    hold_state_slice=ddcl_exp.dataset.hold_state_slice,
                )
            self.assertTrue(ddcl_mdl.training)

        # K4_ITGPT with dropout_rate=0.5 also runs deterministic Pass-1 in eval mode.
        it_exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type="none",
                use_hold_state_input=True,
                context_len=8,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_K4_ITGPT,
                d_model=16,
                n_heads=2,
                n_pre_cross_layers=1,
                n_post_cross_layers=1,
                dropout_rate=0.5,
                prophetnet_horizons=1,
                history_dropout_max=0.0,
            ),
            run=config.SelectionRunConfig(),
        )
        it_mdl = models.build_selection_model(it_exp)
        it_mdl.train(True)
        it_targets = torch.randint(0, constants.N_ARROW_CLASSES, (2, 8))
        it_p1: list[torch.Tensor] = []
        orig_it_fwd = it_mdl.forward

        def _spy_it(
            prev_in: torch.Tensor, aux_in: torch.Tensor, **kwargs: Any
        ) -> dict[str, Any]:
            out = orig_it_fwd(prev_in, aux_in, **kwargs)
            if not it_mdl.training:
                it_p1.append(out["logits"].detach().clone())
            return out

        with mock.patch.object(it_mdl, "forward", side_effect=_spy_it, autospec=True):
            for seed in (33, 44):
                torch.manual_seed(seed)
                trainers_step.compute_batch_losses(
                    it_mdl,
                    is_ddcl=False,
                    is_itgpt=True,
                    prev_t=prev_t,
                    aux_t=aux_t,
                    step_aux_t=aux_t,
                    targets_t=it_targets,
                    ddcl_kwargs={},
                    valid_t=None,
                    aud_t=None,
                    teacher_probs_t=None,
                    motif_cand_kwargs={},
                    future_targets_t=None,
                    logit_bias_t=None,
                    mc_cfg=it_exp.model,
                    run_cfg=it_exp.run,
                    global_step=0,
                    total_opt_steps=10,
                    loss_tail_fn=trainers_step.compute_loss_tail,
                    rdrop_tail_fn=trainers_step.compute_rdrop_tail,
                    rdrop_w=0.0,
                    k4_mirror=None,
                    rdrop_rng=np.random.default_rng(0),
                    eff_ss_p=0.5,
                    hold_state_slice=it_exp.dataset.hold_state_slice,
                )
                self.assertTrue(it_mdl.training)
        self.assertEqual(len(it_p1), 2)
        torch.testing.assert_close(it_p1[0], it_p1[1], atol=0.0, rtol=0.0)

    def test_torch_compile_zero_recompiles_after_warmup_with_eval_mode_context(
        self,
    ) -> None:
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
                lstm_dropout=0.5,
                fc_dropout=0.5,
            ),
            run=config.SelectionRunConfig(),
        )
        mdl = models.build_selection_model(ddcl_exp)
        mdl.train(True)
        compiled_mdl = typing.cast(
            torch.nn.Module, torch.compile(mdl, backend="aot_eager")
        )
        prev_t = torch.randint(0, constants.N_ARROW_CLASSES, (2, 8))
        prev_t[:, 0] = constants.START_TOKEN_ID
        aux_t = torch.zeros((2, 8, ddcl_exp.dataset.aux_dim))
        targets_t = torch.randint(0, constants.N_ARROW_CLASSES, (2, 4))

        for step in range(4):
            loss, _ = trainers_step.compute_batch_losses(
                compiled_mdl,
                is_ddcl=True,
                is_itgpt=False,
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
                mc_cfg=ddcl_exp.model,
                run_cfg=ddcl_exp.run,
                global_step=step,
                total_opt_steps=10,
                loss_tail_fn=trainers_step.compute_loss_tail,
                rdrop_tail_fn=trainers_step.compute_rdrop_tail,
                rdrop_w=0.0,
                k4_mirror=None,
                rdrop_rng=np.random.default_rng(0),
                eff_ss_p=0.5,
                hold_state_slice=ddcl_exp.dataset.hold_state_slice,
            )
            loss.backward()
            self.assertTrue(compiled_mdl.training)
            if step == 1:
                dynamo.utils.counters.clear()

        self.assertEqual(dict(dynamo.utils.counters.get("recompiles", {})), {})
        self.assertEqual(dict(dynamo.utils.counters.get("graph_break", {})), {})


if __name__ == "__main__":
    unittest.main()
