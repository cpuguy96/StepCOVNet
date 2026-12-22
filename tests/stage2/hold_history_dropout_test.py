from __future__ import annotations

import unittest

import numpy as np
import torch

from stepcovnet.stage2 import (
    config,
    constants,
    models,
    scheduled_sampling,
    trainers_step,
)


class HoldHistoryDropoutTest(unittest.TestCase):
    """Verify tap-only hold_history_dropout_prob mapping, legality, and trainer wiring."""

    def test_config_validation_and_default(self) -> None:
        self.assertEqual(config.SelectionModelConfig().hold_history_dropout_prob, 0.0)
        self.assertEqual(
            config.SelectionModelConfig(
                hold_history_dropout_prob=0.35
            ).hold_history_dropout_prob,
            0.35,
        )
        for bad in (-0.01, 1.01):
            with self.assertRaises(ValueError):
                config.SelectionModelConfig(hold_history_dropout_prob=bad)

    def test_hold_tables_mapping(self) -> None:
        hold_to_tap, pure_he = scheduled_sampling.get_hold_tables(torch.device("cpu"))
        # 2000 (128) -> 1000 (64); 2100 (144) -> 1100 (80); 2200 (160) -> 1100 (80)
        self.assertEqual(int(hold_to_tap[128]), 64)
        self.assertEqual(int(hold_to_tap[144]), 80)
        self.assertEqual(int(hold_to_tap[160]), 80)
        # Pure HoldEnd 3000 (192) -> START_TOKEN_ID; HoldEnd+Tap 3100 (208) -> 0100 (16)
        self.assertEqual(int(hold_to_tap[192]), constants.START_TOKEN_ID)
        self.assertTrue(bool(pure_he[192]))
        self.assertEqual(int(hold_to_tap[208]), 16)
        self.assertFalse(bool(pure_he[208]))
        # HoldEnd+HoldStart 3200 (224) -> 0100 (16); Tap 1000 (64) & Jump 1100 (80) unchanged
        self.assertEqual(int(hold_to_tap[224]), 16)
        self.assertEqual(int(hold_to_tap[64]), 64)
        self.assertEqual(int(hold_to_tap[80]), 80)

        # Non-CPU device table caching (hit + miss) using a fake device object.
        from stepcovnet.stage2 import hold_history_dropout

        class _FakeDev:
            type = "cuda"

            def __str__(self) -> str:
                return "fake_cuda:0"

        orig_to = torch.Tensor.to
        hold_history_dropout._HOLD_TABLES_DEVICE_CACHE.clear()
        try:
            with unittest.mock.patch.object(
                torch.Tensor,
                "to",
                new=lambda self_t, *a, **kw: orig_to(self_t, "cpu"),
            ):
                t1 = hold_history_dropout.get_hold_tables(_FakeDev())  # type: ignore[arg-type]
                t2 = hold_history_dropout.get_hold_tables(_FakeDev())  # type: ignore[arg-type]
            self.assertIs(t1, t2)
        finally:
            hold_history_dropout._HOLD_TABLES_DEVICE_CACHE.clear()

        # apply_hold_history_dropout with hold_state_slice=None.
        prev_t = torch.tensor([[constants.START_TOKEN_ID, 128]], dtype=torch.long)
        aux_t = torch.ones((1, 2, 4), dtype=torch.float32)
        tgt_t = torch.tensor([[128, 16]], dtype=torch.long)
        _, sa_ns, _, t_ns, _, _ = scheduled_sampling.apply_hold_history_dropout(
            prev_t,
            aux_t,
            {},
            tgt_t,
            hold_history_dropout_prob=1.0,
            hold_state_slice=None,
        )
        self.assertEqual(sa_ns.shape, aux_t.shape)
        self.assertEqual(t_ns.shape, tgt_t.shape)

    def test_zero_prob_is_noop_and_full_prob_masks_only_active_hold_steps(self) -> None:
        start = constants.START_TOKEN_ID
        # t=0: prev=START, tgt=2000 (HoldStart L)     -> orig_hold=0, supervised
        # t=1: prev=2000,  tgt=0100 (Tap D during L)  -> orig_hold[L]=1, masked (-100)
        # t=2: prev=0100,  tgt=3000 (HoldEnd L)       -> orig_hold[L]=1, masked (-100)
        # t=3: prev=3000,  tgt=0001 (Tap R after L)   -> orig_hold=0, supervised
        # t=4: prev=0001,  tgt=0200 (HoldStart D)     -> orig_hold=0, supervised on tap-only history
        prev_t = torch.tensor([[start, 128, 16, 192, 1]], dtype=torch.long)
        targets_t = torch.tensor([[128, 16, 192, 1, 32]], dtype=torch.long)
        hold_dur_t = torch.tensor([[2, -100, -100, -100, 3]], dtype=torch.long)
        aux = torch.ones((1, 5, 6), dtype=torch.float32)
        orig_h = scheduled_sampling.compute_causal_hold_states_torch(prev_t)
        aux[:, :, 2:6] = orig_h
        cand = {
            "motif_cand_feats": torch.ones((1, 5, 2, 3), dtype=torch.float32),
            "motif_cand_valid": torch.ones((1, 5, 2), dtype=torch.bool),
        }

        res0 = scheduled_sampling.apply_hold_history_dropout(
            prev_t,
            aux,
            cand,
            targets_t,
            hold_history_dropout_prob=0.0,
            hold_state_slice=(2, 6),
            hold_dur_targets_t=hold_dur_t,
            hold_prior_t=orig_h,
        )
        self.assertTrue(torch.equal(res0[0], prev_t))
        self.assertTrue(torch.equal(res0[3], targets_t))

        p_out, a_out, c_out, t_out, hd_out, hp_out = (
            scheduled_sampling.apply_hold_history_dropout(
                prev_t,
                aux,
                cand,
                targets_t,
                hold_history_dropout_prob=1.0,
                hold_state_slice=(2, 6),
                hold_dur_targets_t=hold_dur_t,
                hold_prior_t=orig_h,
            )
        )
        self.assertEqual(p_out[0].tolist(), [start, 64, 16, start, 1])
        self.assertTrue(torch.all(a_out[:, :, 2:6] == 0.0))
        self.assertIsNotNone(hp_out)
        assert hp_out is not None
        self.assertTrue(torch.all(hp_out == 0.0))
        self.assertTrue(torch.all(a_out[0, 3] == 0.0))
        self.assertFalse(bool(c_out["motif_cand_valid"][0, 3].any()))
        self.assertEqual(t_out[0].tolist(), [128, -100, -100, 1, 32])
        self.assertIsNotNone(hd_out)
        assert hd_out is not None
        self.assertEqual(hd_out[0].tolist(), [2, -100, -100, -100, 3])

    def test_nonzero_init_hold_masks_prefix_until_release(self) -> None:
        start = constants.START_TOKEN_ID
        # Chunk begins mid-hold on panel L (init_hold=[1,0,0,0]), releases at t=0 (tgt=3000),
        # prev[1]=3000 releases panel L, then t=1..2 are normal taps/hold-starts.
        prev_t = torch.tensor([[start, 192, 16]], dtype=torch.long)
        targets_t = torch.tensor([[192, 16, 32]], dtype=torch.long)
        aux = torch.ones((1, 3, 6), dtype=torch.float32)
        init_h = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        orig_h = scheduled_sampling.compute_causal_hold_states_torch(
            prev_t, init_hold=init_h
        )
        aux[:, :, 2:6] = orig_h
        p_out, a_out, _, t_out, _, _ = scheduled_sampling.apply_hold_history_dropout(
            prev_t,
            aux,
            {},
            targets_t,
            hold_history_dropout_prob=1.0,
            hold_state_slice=(2, 6),
        )
        self.assertEqual(p_out[0].tolist(), [start, start, 16])
        self.assertTrue(torch.all(a_out[:, :, 2:6] == 0.0))
        # t=0 had active init_hold[L]=1 -> masked; t=1,2 had hold=0 -> supervised!
        self.assertEqual(t_out[0].tolist(), [-100, 16, 32])

    def test_trainers_step_runs_cleanly_with_hold_history_dropout(self) -> None:
        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type="none",
                use_hold_state_input=True,
                context_len=5,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_K4_ITGPT,
                d_model=16,
                n_heads=2,
                n_pre_cross_layers=1,
                n_post_cross_layers=1,
                dropout_rate=0.0,
                prophetnet_horizons=1,
                use_hold_duration_head=True,
                history_dropout_max=0.0,
                hold_history_dropout_prob=1.0,
            ),
            run=config.SelectionRunConfig(
                rdrop_kl_weight=0.5,
                hold_legal_loss_weight=0.1,
                hold_dur_loss_weight=0.5,
            ),
        )
        mdl = models.build_selection_model(exp)
        mdl.train(True)
        start = constants.START_TOKEN_ID
        prev_t = torch.tensor([[start, 128, 16, 192, 1]], dtype=torch.long)
        targets_t = torch.tensor([[128, 16, 192, 1, 32]], dtype=torch.long)
        hd_t = torch.tensor([[2, -100, -100, -100, 3]], dtype=torch.long)
        aux_t = torch.zeros((1, 5, exp.dataset.aux_dim), dtype=torch.float32)
        h_slice = exp.dataset.hold_state_slice
        self.assertIsNotNone(h_slice)
        assert h_slice is not None
        h_lo, h_hi = h_slice
        aux_t[:, :, h_lo:h_hi] = scheduled_sampling.compute_causal_hold_states_torch(
            prev_t
        )
        total_loss, s0_loss = trainers_step.compute_batch_losses(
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
            rdrop_w=0.5,
            k4_mirror=None,
            rdrop_rng=np.random.default_rng(0),
            hold_state_slice=exp.dataset.hold_state_slice,
            apply_history_dropout=True,
            hold_dur_targets_t=hd_t,
        )
        self.assertTrue(torch.isfinite(total_loss))
        self.assertTrue(torch.isfinite(s0_loss))
        total_loss.backward()

    def test_zero_prob_preserves_rng_and_seq_len_1_masks_nonzero_init_hold(
        self,
    ) -> None:
        start = constants.START_TOKEN_ID
        prev_t = torch.tensor([[start]], dtype=torch.long)
        targets_t = torch.tensor([[192]], dtype=torch.long)
        aux = torch.ones((1, 1, 6), dtype=torch.float32)
        init_h = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        orig_h = scheduled_sampling.compute_causal_hold_states_torch(
            prev_t, init_hold=init_h
        )
        aux[:, :, 2:6] = orig_h

        rng_before = torch.get_rng_state()
        scheduled_sampling.apply_hold_history_dropout(
            prev_t,
            aux,
            {},
            targets_t,
            hold_history_dropout_prob=0.0,
            hold_state_slice=(2, 6),
            hold_prior_t=orig_h,
        )
        self.assertTrue(torch.equal(rng_before, torch.get_rng_state()))

        _, a_out, _, t_out, _, hp_out = scheduled_sampling.apply_hold_history_dropout(
            prev_t,
            aux,
            {},
            targets_t,
            hold_history_dropout_prob=1.0,
            hold_state_slice=(2, 6),
            hold_prior_t=orig_h,
        )
        self.assertTrue(torch.all(a_out[:, :, 2:6] == 0.0))
        self.assertIsNotNone(hp_out)
        assert hp_out is not None
        self.assertTrue(torch.all(hp_out == 0.0))
        self.assertEqual(t_out[0].tolist(), [-100])

    def test_history_dropout_ordering_preserves_legal_hold_prior_and_blanked_steps(
        self,
    ) -> None:
        """Regression test for P1 #1/#2: hold_history_dropout runs before history_dropout_max."""
        from stepcovnet.stage2 import hold_losses

        start = constants.START_TOKEN_ID
        prev_t = torch.tensor([[start, 128, 16, 192, 1]], dtype=torch.long)
        targets_t = torch.tensor([[128, 16, 192, 1, 32]], dtype=torch.long)
        aux_t = torch.ones((1, 5, 6), dtype=torch.float32)
        orig_h = scheduled_sampling.compute_causal_hold_states_torch(prev_t)
        aux_t[:, :, 2:6] = orig_h

        for hdrop_p in (0.0001, 1.0):
            for jdrop_p in (0.0, 1.0):
                # Force deterministic seq_drop=False (via tiny p + seed) or True (p=1.0)
                torch.manual_seed(0)
                p1, sa1, _, t1, _, hp1 = scheduled_sampling.apply_hold_history_dropout(
                    prev_t,
                    aux_t,
                    {},
                    targets_t,
                    hold_history_dropout_prob=hdrop_p,
                    hold_state_slice=(2, 6),
                    hold_prior_t=orig_h,
                )
                # Then apply 100% history_dropout_max (drops t=1..4 -> START and zeroes step_aux)
                p2, sa2, _ = scheduled_sampling.apply_itgpt_history_dropout(
                    p1,
                    sa1,
                    {},
                    history_dropout_max=1.0,
                    history_dropout_warmup_steps=1,
                    global_step=1,
                    jump_history_dropout_prob=jdrop_p,
                    hold_state_slice=(2, 6),
                )
                # P1 #2: blanked positions t=1..4 must stay 0 in step_aux (including hold_state_slice)
                self.assertEqual(p2[0, 1:].tolist(), [start, start, start, start])
                self.assertTrue(torch.all(sa2[0, 1:, :] == 0.0))
                # P1 #1: perfect GT logits must have 0.0 hold_legal_loss against hp1 & t1
                perfect_logits = torch.full((1, 5, 256), -30.0, dtype=torch.float32)
                for t_i in range(5):
                    tgt_c = int(targets_t[0, t_i])
                    perfect_logits[0, t_i, tgt_c] = 30.0
                assert hp1 is not None
                legal_loss = hold_losses.selection_hold_legality_loss(
                    perfect_logits, t1, hp1
                )
                self.assertAlmostEqual(float(legal_loss.item()), 0.0, places=5)

        # Standalone defensive check: seq_drop=False leaves pre-zeroed step_aux and hold_prior untouched
        pre_blanked_prev = torch.tensor([[start, start, 16, 192, 1]], dtype=torch.long)
        pre_blanked_aux = aux_t.clone()
        pre_blanked_aux[:, 1, :] = 0.0
        torch.manual_seed(0)
        _, sa_keep, _, t_keep, _, hp_keep = (
            scheduled_sampling.apply_hold_history_dropout(
                pre_blanked_prev,
                pre_blanked_aux,
                {},
                targets_t,
                hold_history_dropout_prob=1e-9,
                hold_state_slice=(2, 6),
                hold_prior_t=orig_h,
            )
        )
        self.assertTrue(torch.all(sa_keep[:, 1, :] == 0.0))
        self.assertTrue(hp_keep is not None and torch.equal(hp_keep, orig_h))
        self.assertTrue(torch.equal(t_keep, targets_t))

    def test_trainers_step_ordering_locks_hold_dropout_before_history_dropout(
        self,
    ) -> None:
        """End-to-end regression test through compute_batch_losses locking call order."""
        from stepcovnet.stage2 import hold_losses

        start = constants.START_TOKEN_ID
        prev_t = torch.tensor([[start, 128, 16, 192, 1]], dtype=torch.long)
        targets_t = torch.tensor([[128, 16, 192, 1, 32]], dtype=torch.long)
        orig_h = scheduled_sampling.compute_causal_hold_states_torch(prev_t)
        perfect_logits = torch.full((1, 5, 256), -30.0, dtype=torch.float32)
        for t_i in range(5):
            perfect_logits[0, t_i, int(targets_t[0, t_i])] = 30.0

        seen_step_aux: list[torch.Tensor] = []
        seen_tail: list[tuple[torch.Tensor, torch.Tensor | None]] = []

        class _CaptureModel(torch.nn.Module):
            def forward(
                self,
                prev_in: torch.Tensor,
                aux_in: torch.Tensor,
                **kwargs: object,
            ) -> dict[str, torch.Tensor]:
                sa = kwargs.get("step_aux", aux_in)
                assert isinstance(sa, torch.Tensor)
                seen_step_aux.append(sa.detach().clone())
                return {"logits": perfect_logits.clone().requires_grad_(True)}

        def _capture_tail(
            logits: torch.Tensor,
            tgts: torch.Tensor,
            **kwargs: object,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            hp = kwargs.get("hold_prior_t")
            assert hp is None or isinstance(hp, torch.Tensor)
            seen_tail.append(
                (
                    tgts.detach().clone(),
                    hp.detach().clone() if hp is not None else None,
                )
            )
            zero = logits.sum() * 0.0
            return zero, zero

        for hdrop_p in (1e-9, 1.0):
            for jdrop_p in (0.0, 1.0):
                seen_step_aux.clear()
                seen_tail.clear()
                exp = config.SelectionExperimentConfig(
                    dataset=config.SelectionDatasetConfig(
                        training_index_path="idx.json",
                        audio_feature_type="none",
                        use_hold_state_input=True,
                        context_len=5,
                    ),
                    model=config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_K4_ITGPT,
                        d_model=16,
                        n_heads=2,
                        n_pre_cross_layers=1,
                        n_post_cross_layers=1,
                        dropout_rate=0.0,
                        prophetnet_horizons=1,
                        history_dropout_max=0.999999,
                        history_dropout_warmup_steps=1,
                        jump_history_dropout_prob=jdrop_p,
                        hold_history_dropout_prob=hdrop_p,
                    ),
                    run=config.SelectionRunConfig(
                        rdrop_kl_weight=0.0,
                        hold_legal_loss_weight=0.1,
                        hold_end_active_loss_weight=0.15,
                    ),
                )
                h_slice = exp.dataset.hold_state_slice
                assert h_slice is not None
                h_lo, h_hi = h_slice
                aux_t = torch.ones((1, 5, exp.dataset.aux_dim), dtype=torch.float32)
                aux_t[:, :, h_lo:h_hi] = orig_h

                torch.manual_seed(0)
                trainers_step.compute_batch_losses(
                    _CaptureModel(),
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
                    loss_tail_fn=_capture_tail,
                    rdrop_tail_fn=trainers_step.compute_rdrop_tail,
                    rdrop_w=0.0,
                    k4_mirror=None,
                    rdrop_rng=np.random.default_rng(0),
                    hold_state_slice=h_slice,
                    apply_history_dropout=True,
                )
                self.assertEqual(len(seen_step_aux), 1)
                self.assertEqual(len(seen_tail), 1)
                # P1 #2: all history_dropout_max=1.0 positions stay 0.0 in step_aux
                self.assertTrue(torch.all(seen_step_aux[0][0, 1:, :] == 0.0))
                # P1 #1: zero contradictory hold_legal_loss on perfect GT logits
                tgts_cap, hp_cap = seen_tail[0]
                self.assertIsNotNone(hp_cap)
                assert hp_cap is not None
                legal_loss = hold_losses.selection_hold_legality_loss(
                    perfect_logits, tgts_cap, hp_cap
                )
                self.assertAlmostEqual(float(legal_loss.item()), 0.0, places=5)


if __name__ == "__main__":
    unittest.main()
