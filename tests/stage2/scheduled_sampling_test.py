from __future__ import annotations

import ast
import pathlib
import unittest
from typing import Any
from unittest import mock

import numpy as np
import torch

from stepcovnet.stage2 import (
    config,
    constants,
    models,
    scheduled_sampling,
    trainers_step,
)

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_CANARY_CONFIG_PATH = (
    _REPO_ROOT
    / "configs"
    / "stage2"
    / "k4_deltanet_muq_512d12l_hdur_jumpdrop_clean_octave_multigenre_l4.json"
)


def _legacy_apply_itgpt_history_dropout(
    prev_t: torch.Tensor,
    step_aux_t: torch.Tensor,
    motif_cand_kwargs: dict[str, torch.Tensor],
    *,
    history_dropout_max: float,
    history_dropout_warmup_steps: int,
    global_step: int,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    warm = max(1, int(history_dropout_warmup_steps))
    drop_p = float(history_dropout_max) * min(1.0, float(global_step) / float(warm))
    if drop_p <= 0.0 or int(prev_t.shape[1]) <= 1:
        return prev_t, step_aux_t, motif_cand_kwargs
    drop_mask = torch.rand(prev_t.shape, device=prev_t.device) < drop_p
    drop_mask[:, 0] = False
    drop_mask = drop_mask & (prev_t != constants.START_TOKEN_ID)
    prev_out = prev_t.masked_fill(drop_mask, constants.START_TOKEN_ID)
    step_aux_out = step_aux_t.masked_fill(drop_mask.unsqueeze(-1), 0.0)
    if "motif_cand_feats" not in motif_cand_kwargs:
        return prev_out, step_aux_out, motif_cand_kwargs
    cand_out = dict(motif_cand_kwargs)
    cand_out["motif_cand_feats"] = motif_cand_kwargs["motif_cand_feats"].masked_fill(
        drop_mask[:, :, None, None], 0.0
    )
    cand_out["motif_cand_valid"] = motif_cand_kwargs["motif_cand_valid"] & (
        ~drop_mask.unsqueeze(-1)
    )
    return prev_out, step_aux_out, cand_out


def _legacy_apply_ss(
    logits_p1: torch.Tensor,
    prev_t: torch.Tensor,
    aux_t: torch.Tensor,
    step_aux_t: torch.Tensor,
    targets_t: torch.Tensor,
    *,
    eff_ss_p: float,
    is_ddcl: bool,
    is_itgpt: bool,
    hold_state_slice: tuple[int, int] | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    pred_toks = scheduled_sampling.sample_gumbel_tokens(logits_p1)
    ss_p = float(eff_ss_p)
    if not is_ddcl:
        seq_len = int(prev_t.shape[1])
        pred_shifted = prev_t.clone()
        if seq_len > 1:
            pred_shifted[:, 1:] = pred_toks[:, :-1]
        ss_mask = (
            (torch.rand(prev_t.shape, device=prev_t.device) < ss_p)
            & (prev_t != constants.START_TOKEN_ID)
            & (prev_t != constants.BLANK_TOKEN_ID)
        )
        ss_mask[:, 0] = False
        prev_ss = torch.where(ss_mask, pred_shifted, prev_t)
    else:
        k_tgt = int(targets_t.shape[1])
        ctx_len = int(prev_t.shape[1])
        tail_prev = prev_t[:, -k_tgt:]
        pred_tail = tail_prev.clone()
        pred_tail[:, 1:] = pred_toks[:, :-1]
        tail_mask = (
            (torch.rand(tail_prev.shape, device=prev_t.device) < ss_p)
            & (tail_prev != constants.START_TOKEN_ID)
            & (tail_prev != constants.BLANK_TOKEN_ID)
        )
        tail_mask[:, 0] = False
        new_tail = torch.where(tail_mask, pred_tail, tail_prev)
        prev_ss = (
            torch.cat([prev_t[:, :-k_tgt], new_tail], dim=1)
            if k_tgt < ctx_len
            else new_tail
        )
    init_hold = (
        aux_t[:, 0, hold_state_slice[0] : hold_state_slice[1]]
        if hold_state_slice is not None
        else None
    )
    new_hold = scheduled_sampling.compute_causal_hold_states_torch(
        prev_ss, init_hold=init_hold
    )
    if hold_state_slice is not None:
        h_lo, h_hi = hold_state_slice
        step_aux_ss = step_aux_t.clone()
        step_aux_ss[:, :, h_lo:h_hi] = new_hold.to(step_aux_ss.dtype)
        if is_ddcl or not is_itgpt:
            aux_ss = step_aux_ss if step_aux_t is aux_t else aux_t.clone()
            if aux_ss is not step_aux_ss:
                aux_ss[:, :, h_lo:h_hi] = new_hold.to(aux_ss.dtype)
        else:
            aux_ss = aux_t
    else:
        aux_ss = aux_t
        step_aux_ss = step_aux_t
    return prev_ss, aux_ss, step_aux_ss, new_hold


class ScheduledSamplingPhase2CATest(unittest.TestCase):
    def test_get_jump_tables_exact_mappings(self) -> None:
        is_jump, taps, prob_vec = scheduled_sampling.get_jump_tables(
            torch.device("cpu")
        )
        self.assertEqual(is_jump.shape, (constants.VOCAB_SIZE,))
        self.assertEqual(taps.shape, (constants.VOCAB_SIZE, 2))
        self.assertEqual(prob_vec.shape, (constants.N_ARROW_CLASSES,))
        self.assertEqual(is_jump.dtype, torch.bool)
        self.assertEqual(taps.dtype, torch.int64)
        self.assertEqual(prob_vec.dtype, torch.float32)

        # L+R jump: [1,0,0,1] = 65 -> left=64 (L), right=1 (R)
        self.assertTrue(bool(is_jump[65]))
        self.assertEqual(taps[65].tolist(), [64, 1])
        self.assertEqual(float(prob_vec[65]), 1.0)

        # D+U jump: [0,1,1,0] = 20 -> left=16 (D), right=4 (U)
        self.assertTrue(bool(is_jump[20]))
        self.assertEqual(taps[20].tolist(), [16, 4])

        # Hand L+D+U: [1,1,1,0] = 84 -> left=64 (L), right=4 (U)
        self.assertTrue(bool(is_jump[84]))
        self.assertEqual(taps[84].tolist(), [64, 4])

        # Jump + hold_end: [1,3,0,1] = 113 -> included because n_tap>=2 & ~has_hs
        self.assertTrue(bool(is_jump[113]))
        self.assertEqual(taps[113].tolist(), [64, 1])

        # Jump-hold (has_hs): [1,2,0,0] = 96 and [1,1,2,0] = 88 excluded
        self.assertFalse(bool(is_jump[96]))
        self.assertFalse(bool(is_jump[88]))
        self.assertEqual(float(prob_vec[88]), 0.0)

        # Single tap and empty excluded; identity in taps LUT
        self.assertFalse(bool(is_jump[64]))
        self.assertEqual(taps[64].tolist(), [64, 64])
        self.assertFalse(bool(is_jump[0]))
        self.assertFalse(bool(is_jump[constants.START_TOKEN_ID]))
        self.assertFalse(bool(is_jump[constants.BLANK_TOKEN_ID]))
        self.assertEqual(
            taps[constants.START_TOKEN_ID].tolist(),
            [constants.START_TOKEN_ID, constants.START_TOKEN_ID],
        )

    def test_zero_new_knobs_are_bit_exact_and_preserve_rng(self) -> None:
        prev_t = torch.tensor(
            [
                [constants.START_TOKEN_ID, 65, 64, 20, 17, 1, 80, 0],
                [constants.START_TOKEN_ID, 5, 68, 16, 4, 84, 69, 64],
            ],
            dtype=torch.long,
        )
        step_aux = torch.randn((2, 8, 9))
        motif_kw = {
            "motif_cand_feats": torch.randn((2, 8, 4, 6)),
            "motif_cand_valid": torch.ones((2, 8, 4), dtype=torch.bool),
        }

        torch.manual_seed(123)
        p_ref, sa_ref, mc_ref = _legacy_apply_itgpt_history_dropout(
            prev_t,
            step_aux,
            motif_kw,
            history_dropout_max=0.3,
            history_dropout_warmup_steps=10,
            global_step=10,
        )
        rng_ref = torch.get_rng_state()

        torch.manual_seed(123)
        p_new, sa_new, mc_new = scheduled_sampling.apply_itgpt_history_dropout(
            prev_t,
            step_aux,
            motif_kw,
            history_dropout_max=0.3,
            history_dropout_warmup_steps=10,
            global_step=10,
            jump_history_dropout_prob=0.0,
            hold_state_slice=(2, 6),
        )
        rng_new = torch.get_rng_state()

        self.assertTrue(torch.equal(p_ref, p_new))
        self.assertTrue(torch.equal(sa_ref, sa_new))
        self.assertTrue(
            torch.equal(mc_ref["motif_cand_feats"], mc_new["motif_cand_feats"])
        )
        self.assertTrue(
            torch.equal(mc_ref["motif_cand_valid"], mc_new["motif_cand_valid"])
        )
        self.assertTrue(torch.equal(rng_ref, rng_new))

        logits = torch.randn((2, 8, constants.N_ARROW_CLASSES))
        targets = torch.randint(0, constants.N_ARROW_CLASSES, (2, 8))
        for is_ddcl in (False, True):
            tgt_case = targets[:, -4:] if is_ddcl else targets
            log_case = logits[:, -4:, :] if is_ddcl else logits
            torch.manual_seed(456)
            ref_out = _legacy_apply_ss(
                log_case,
                prev_t,
                step_aux,
                step_aux,
                tgt_case,
                eff_ss_p=0.25,
                is_ddcl=is_ddcl,
                is_itgpt=not is_ddcl,
                hold_state_slice=(2, 6),
            )
            rng_ref = torch.get_rng_state()

            torch.manual_seed(456)
            new_out = scheduled_sampling.apply_scheduled_sampling_and_hold_refresh(
                log_case,
                prev_t,
                step_aux,
                step_aux,
                tgt_case,
                eff_ss_p=0.25,
                is_ddcl=is_ddcl,
                is_itgpt=not is_ddcl,
                hold_state_slice=(2, 6),
                jump_phrase_ss_boost=0.0,
            )
            rng_new = torch.get_rng_state()
            for a, b in zip(ref_out, new_out, strict=True):
                self.assertTrue(torch.equal(a, b))
            self.assertTrue(torch.equal(rng_ref, rng_new))

    def test_jump_history_dropout_constituent_taps_and_zero_mask(self) -> None:
        torch.manual_seed(7)
        # Position 0 is START (never dropped). Position 1 is tap (untouched).
        # Positions 2..15 are L+R jump (65) across 128 sequences -> 1,792 jumps.
        prev_t = torch.full((128, 16), 65, dtype=torch.long)
        prev_t[:, 0] = constants.START_TOKEN_ID
        prev_t[:, 1] = 64  # single tap L
        step_aux = torch.ones((128, 16, 8), dtype=torch.float32)
        step_aux_orig = step_aux.clone()
        motif_feats = torch.ones((128, 16, 2, 4), dtype=torch.float32)
        motif_valid = torch.ones((128, 16, 2), dtype=torch.bool)
        motif_kw = {
            "motif_cand_feats": motif_feats,
            "motif_cand_valid": motif_valid,
        }

        p_out, sa_out, mc_out = scheduled_sampling.apply_itgpt_history_dropout(
            prev_t,
            step_aux,
            motif_kw,
            history_dropout_max=0.0,
            history_dropout_warmup_steps=100,
            global_step=0,
            jump_history_dropout_prob=1.0,
            hold_state_slice=None,
        )
        # Caller inputs must not be mutated.
        self.assertTrue(torch.equal(step_aux, step_aux_orig))
        self.assertTrue(torch.equal(motif_kw["motif_cand_valid"], motif_valid))

        # Pos 0 and non-jump pos 1 untouched.
        self.assertTrue(bool((p_out[:, 0] == constants.START_TOKEN_ID).all()))
        self.assertTrue(bool((p_out[:, 1] == 64).all()))

        jumps = p_out[:, 2:]
        is_left = jumps == 64
        is_right = jumps == 1
        is_zero = jumps == constants.START_TOKEN_ID
        self.assertTrue(bool((is_left | is_right | is_zero).all()))
        tap_frac = float((is_left | is_right).float().mean())
        right_given_tap = float(is_right.sum()) / float((is_left | is_right).sum())
        self.assertGreater(tap_frac, 0.43)
        self.assertLess(tap_frac, 0.57)
        self.assertGreater(right_given_tap, 0.42)
        self.assertLess(right_given_tap, 0.58)

        # Zeroed positions zero step_aux + motif; tap-corrupted positions keep them.
        self.assertTrue(bool((sa_out[:, 2:][is_zero] == 0.0).all()))
        self.assertTrue(bool((sa_out[:, 2:][is_left | is_right] == 1.0).all()))
        self.assertTrue(bool((mc_out["motif_cand_feats"][:, 2:][is_zero] == 0.0).all()))
        self.assertTrue(
            bool((mc_out["motif_cand_feats"][:, 2:][is_left | is_right] == 1.0).all())
        )
        self.assertTrue(bool((~mc_out["motif_cand_valid"][:, 2:][is_zero]).all()))
        self.assertTrue(
            bool((mc_out["motif_cand_valid"][:, 2:][is_left | is_right]).all())
        )

    def test_jump_history_dropout_refreshes_hold_state_and_keeps_std_drops_zero(
        self,
    ) -> None:
        torch.manual_seed(19)
        # Active hold on panel 1 (D) at t=0; t=1 is jump+hold_end [1,3,0,1] = 113.
        prev_t = torch.tensor(
            [[constants.START_TOKEN_ID, 113, 64, 65]], dtype=torch.long
        )
        step_aux = torch.ones((1, 4, 6), dtype=torch.float32)
        step_aux[:, 0, 2:6] = torch.tensor([0.0, 1.0, 0.0, 0.0])

        p_out, sa_out, _ = scheduled_sampling.apply_itgpt_history_dropout(
            prev_t,
            step_aux,
            {},
            history_dropout_max=0.0,
            history_dropout_warmup_steps=10,
            global_step=10,
            jump_history_dropout_prob=1.0,
            hold_state_slice=(2, 6),
        )
        # When 113 at t=1 is corrupted to tap or START, hold_end disappears so panel 1 stays held at t>=2.
        self.assertNotEqual(int(p_out[0, 1]), 113)
        self.assertEqual(sa_out[0, 2, 2:6].tolist(), [0.0, 1.0, 0.0, 0.0])

        # With standard history_dropout_max=1.0 too, dropped rows stay strictly zeroed.
        p_both, sa_both, _ = scheduled_sampling.apply_itgpt_history_dropout(
            prev_t,
            step_aux,
            {},
            history_dropout_max=1.0,
            history_dropout_warmup_steps=1,
            global_step=10,
            jump_history_dropout_prob=1.0,
            hold_state_slice=(2, 6),
        )
        self.assertTrue(bool((p_both[:, 1:] == constants.START_TOKEN_ID).all()))
        self.assertTrue(bool((sa_both[:, 1:] == 0.0).all()))

    def test_phrase_burst_ss_boost_non_ddcl_and_ddcl(self) -> None:
        torch.manual_seed(99)
        batch, seq_len = 256, 8
        prev_t = torch.full((batch, seq_len), 64, dtype=torch.long)
        prev_t[:, 0] = constants.START_TOKEN_ID
        aux_t = torch.zeros((batch, seq_len, 8), dtype=torch.float32)

        # Force sampled Pass-1 predictions to always be token 1 (R tap != 64)
        # except at pos 4 where logits give P(jump 65) = 1.0 -> triggers boost.
        # targets_t[:, 1] = 65 -> pos 2 triggers boost via targets_t[t-1].
        # targets_t[:, 6] = -100 -> padding safety check.
        logits_p1 = torch.full((batch, seq_len, constants.N_ARROW_CLASSES), -20.0)
        logits_p1[:, :, 1] = 20.0
        logits_p1[:, 4, 1] = -20.0
        logits_p1[:, 4, 65] = 20.0
        targets_t = torch.full((batch, seq_len), 64, dtype=torch.long)
        targets_t[:, 1] = 65
        targets_t[:, 6] = -100

        prev_ss, _, _, _ = scheduled_sampling.apply_scheduled_sampling_and_hold_refresh(
            logits_p1,
            prev_t,
            aux_t,
            aux_t,
            targets_t,
            eff_ss_p=0.10,
            is_ddcl=False,
            is_itgpt=True,
            hold_state_slice=(2, 6),
            jump_phrase_ss_boost=0.50,
            jump_prob_threshold=0.15,
        )
        replaced = prev_ss != prev_t
        self.assertFalse(bool(replaced[:, 0].any()))
        # Pos 2 (after GT jump at t=1) and pos 4 (P_p1(jump) >= 0.15) boosted to 0.60.
        self.assertGreater(float(replaced[:, 2].float().mean()), 0.50)
        self.assertGreater(float(replaced[:, 4].float().mean()), 0.50)
        # Pos 1, 3, 6 stay at base 0.10.
        self.assertLess(float(replaced[:, 1].float().mean()), 0.18)
        self.assertLess(float(replaced[:, 3].float().mean()), 0.18)
        self.assertLess(float(replaced[:, 6].float().mean()), 0.18)

        # Clamping check: 0.90 + 0.50 -> 1.00 on boosted step.
        prev_clamp, _, _, _ = (
            scheduled_sampling.apply_scheduled_sampling_and_hold_refresh(
                logits_p1,
                prev_t,
                aux_t,
                aux_t,
                targets_t,
                eff_ss_p=0.90,
                is_ddcl=False,
                is_itgpt=True,
                hold_state_slice=None,
                jump_phrase_ss_boost=0.50,
            )
        )
        self.assertTrue(bool((prev_clamp[:, 2] != prev_t[:, 2]).all()))
        self.assertTrue(bool((prev_clamp[:, 4] != prev_t[:, 4]).all()))

        # DDCL multi-step (B, K) boost check.
        k_tgt = 4
        targets_ddcl = torch.full((batch, k_tgt), 64, dtype=torch.long)
        targets_ddcl[:, 1] = 65  # boosts tail index 2
        logits_ddcl = torch.full((batch, k_tgt, constants.N_ARROW_CLASSES), -20.0)
        logits_ddcl[:, :, 1] = 20.0
        logits_ddcl[:, 3, 1] = -20.0
        logits_ddcl[:, 3, 65] = 20.0  # boosts tail index 3
        prev_ddcl, _, _, _ = (
            scheduled_sampling.apply_scheduled_sampling_and_hold_refresh(
                logits_ddcl,
                prev_t,
                aux_t,
                aux_t,
                targets_ddcl,
                eff_ss_p=0.10,
                is_ddcl=True,
                is_itgpt=False,
                hold_state_slice=(2, 6),
                jump_phrase_ss_boost=0.50,
            )
        )
        tail_rep = prev_ddcl[:, -k_tgt:] != prev_t[:, -k_tgt:]
        self.assertFalse(bool(tail_rep[:, 0].any()))
        self.assertGreater(float(tail_rep[:, 2].float().mean()), 0.50)
        self.assertGreater(float(tail_rep[:, 3].float().mean()), 0.50)
        self.assertLess(float(tail_rep[:, 1].float().mean()), 0.18)

    def test_zero_item_zero_einsum_and_torch_compile_fullgraph(self) -> None:
        src_path = (
            _REPO_ROOT / "src" / "stepcovnet" / "stage2" / "scheduled_sampling.py"
        )
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        forbidden = [
            n.attr
            for n in ast.walk(tree)
            if isinstance(n, ast.Attribute) and n.attr in {"item", "einsum"}
        ]
        self.assertEqual(forbidden, [])

        def _compiled_jdrop(
            prev_t: torch.Tensor,
            step_aux_t: torch.Tensor,
            feats: torch.Tensor,
            valid: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            p_o, sa_o, mc_o = scheduled_sampling.apply_itgpt_history_dropout(
                prev_t,
                step_aux_t,
                {"motif_cand_feats": feats, "motif_cand_valid": valid},
                history_dropout_max=0.1,
                history_dropout_warmup_steps=1,
                global_step=10,
                jump_history_dropout_prob=0.5,
                hold_state_slice=(2, 6),
            )
            return p_o, sa_o, mc_o["motif_cand_feats"], mc_o["motif_cand_valid"]

        def _compiled_ss_boost(
            logits_p1: torch.Tensor,
            prev_t: torch.Tensor,
            aux_t: torch.Tensor,
            targets_t: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            p_o, _, sa_o, h_o = (
                scheduled_sampling.apply_scheduled_sampling_and_hold_refresh(
                    logits_p1,
                    prev_t,
                    aux_t,
                    aux_t,
                    targets_t,
                    eff_ss_p=0.15,
                    is_ddcl=False,
                    is_itgpt=True,
                    hold_state_slice=(2, 6),
                    jump_phrase_ss_boost=0.25,
                )
            )
            return p_o, sa_o, h_o

        prev_t = torch.tensor(
            [
                [constants.START_TOKEN_ID, 65, 20, 64, 17, 1, 80, 5],
                [constants.START_TOKEN_ID, 16, 68, 4, 84, 69, 65, 64],
            ],
            dtype=torch.long,
        )
        aux_t = torch.randn((2, 8, 8))
        feats = torch.randn((2, 8, 4, 6))
        valid = torch.ones((2, 8, 4), dtype=torch.bool)
        logits = torch.randn((2, 8, constants.N_ARROW_CLASSES))
        targets = torch.randint(0, constants.N_ARROW_CLASSES, (2, 8))

        jdrop_c = torch.compile(_compiled_jdrop, backend="aot_eager", fullgraph=True)
        ss_c = torch.compile(_compiled_ss_boost, backend="aot_eager", fullgraph=True)

        torch.manual_seed(31)
        out_e = _compiled_jdrop(prev_t, aux_t, feats, valid)
        torch.manual_seed(31)
        out_c = jdrop_c(prev_t, aux_t, feats, valid)
        for a, b in zip(out_e, out_c, strict=True):
            self.assertTrue(torch.equal(a, b))

        torch.manual_seed(37)
        ss_e = _compiled_ss_boost(logits, prev_t, aux_t, targets)
        torch.manual_seed(37)
        ss_co = ss_c(logits, prev_t, aux_t, targets)
        for a, b in zip(ss_e, ss_co, strict=True):
            self.assertTrue(torch.equal(a, b))

    def test_config_defaults_and_bounds_and_canary_json(self) -> None:
        self.assertEqual(config.SelectionModelConfig().jump_history_dropout_prob, 0.0)
        self.assertEqual(config.SelectionRunConfig().jump_phrase_ss_boost, 0.0)
        self.assertEqual(
            config.SelectionModelConfig(
                jump_history_dropout_prob=1.0
            ).jump_history_dropout_prob,
            1.0,
        )
        self.assertEqual(
            config.SelectionRunConfig(jump_phrase_ss_boost=1.0).jump_phrase_ss_boost,
            1.0,
        )
        for bad in (-0.01, 1.01):
            with self.assertRaises(ValueError):
                config.SelectionModelConfig(jump_history_dropout_prob=bad)
            with self.assertRaises(ValueError):
                config.SelectionRunConfig(jump_phrase_ss_boost=bad)

        canary = config.SelectionExperimentConfig.from_json(_CANARY_CONFIG_PATH)
        self.assertEqual(canary.model.model_type, constants.MODEL_TYPE_K4_DELTANET)
        self.assertAlmostEqual(canary.model.jump_history_dropout_prob, 0.4)
        self.assertAlmostEqual(canary.run.jump_phrase_ss_boost, 0.25)
        self.assertAlmostEqual(canary.run.polyloss_eps, 0.5)

    def test_compute_batch_losses_wires_jumpdrop_and_boost_when_base_zero(
        self,
    ) -> None:
        exp = config.SelectionExperimentConfig(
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
                dropout_rate=0.0,
                prophetnet_horizons=1,
                history_dropout_max=0.0,
                jump_history_dropout_prob=0.0,
            ),
            run=config.SelectionRunConfig(),
        )
        mdl = models.build_selection_model(exp)
        mdl.train(True)
        prev_t = torch.full((2, 8), 65, dtype=torch.long)
        prev_t[:, 0] = constants.START_TOKEN_ID
        aux_t = torch.zeros((2, 8, exp.dataset.aux_dim))
        targets_t = torch.full((2, 8), 65, dtype=torch.long)

        seen_prev: list[torch.Tensor] = []
        orig_fwd = mdl.forward

        def _spy(
            p_in: torch.Tensor, a_in: torch.Tensor, **kwargs: Any
        ) -> dict[str, Any]:
            seen_prev.append(p_in.detach().clone())
            return orig_fwd(p_in, a_in, **kwargs)

        with mock.patch.object(mdl, "forward", side_effect=_spy, autospec=True):
            # Base: both 0.0 -> single forward, clean prev_t.
            trainers_step.compute_batch_losses(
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
                eff_jump_ss_boost=0.0,
                hold_state_slice=exp.dataset.hold_state_slice,
                apply_history_dropout=True,
            )
            self.assertEqual(len(seen_prev), 1)
            self.assertTrue(torch.equal(seen_prev[0], prev_t))

            # Enable jump_history_dropout_prob=1.0 AND eff_jump_ss_boost=0.5 with base=0.0.
            seen_prev.clear()
            exp.model.jump_history_dropout_prob = 1.0
            torch.manual_seed(5)
            trainers_step.compute_batch_losses(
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
                eff_jump_ss_boost=0.5,
                hold_state_slice=exp.dataset.hold_state_slice,
                apply_history_dropout=True,
            )
            # Pass-1 SS ran + Pass-2 saw jump-corrupted history.
            self.assertEqual(len(seen_prev), 2)
            self.assertFalse(torch.equal(seen_prev[1][:, 1:], prev_t[:, 1:]))

    def test_scheduled_sampling_device_caches_and_edge_branches(self) -> None:
        class _FakeDev:
            type = "cuda"

            def __str__(self) -> str:
                return "fake_cuda_ss:0"

        orig_to = torch.Tensor.to
        scheduled_sampling._ARROW_DIGITS_DEVICE_CACHE.clear()
        scheduled_sampling._JUMP_TABLES_DEVICE_CACHE.clear()
        try:
            with mock.patch.object(
                torch.Tensor,
                "to",
                new=lambda self_t, *a, **kw: orig_to(self_t, "cpu"),
            ):
                d1 = scheduled_sampling.get_arrow_digits_table(_FakeDev())  # type: ignore[arg-type]
                d2 = scheduled_sampling.get_arrow_digits_table(_FakeDev())  # type: ignore[arg-type]
                j1 = scheduled_sampling.get_jump_tables(_FakeDev())  # type: ignore[arg-type]
                j2 = scheduled_sampling.get_jump_tables(_FakeDev())  # type: ignore[arg-type]
            self.assertIs(d1, d2)
            self.assertIs(j1, j2)
        finally:
            scheduled_sampling._ARROW_DIGITS_DEVICE_CACHE.clear()
            scheduled_sampling._JUMP_TABLES_DEVICE_CACHE.clear()

        # seq_len == 1 with jump_phrase_ss_boost > 0.
        prev_1 = torch.tensor([[constants.START_TOKEN_ID]], dtype=torch.long)
        aux_1 = torch.zeros((1, 1, 4), dtype=torch.float32)
        logits_1 = torch.zeros((1, 1, constants.N_ARROW_CLASSES), dtype=torch.float32)
        tgt_1 = torch.tensor([[1]], dtype=torch.long)
        p_out, _, _, _ = scheduled_sampling.apply_scheduled_sampling_and_hold_refresh(
            logits_1,
            prev_1,
            aux_1,
            aux_1.clone(),
            tgt_1,
            eff_ss_p=0.5,
            is_ddcl=False,
            is_itgpt=False,
            hold_state_slice=(0, 4),
            jump_phrase_ss_boost=0.5,
        )
        self.assertEqual(p_out.shape, (1, 1))

        # is_ddcl=True with 1D targets_t skips tail replacement.
        p_ddcl, _, _, _ = scheduled_sampling.apply_scheduled_sampling_and_hold_refresh(
            logits_1[:, 0, :],
            prev_1,
            aux_1,
            aux_1.clone(),
            torch.tensor([1], dtype=torch.long),
            eff_ss_p=0.5,
            is_ddcl=True,
            is_itgpt=False,
            hold_state_slice=(0, 4),
        )
        self.assertTrue(torch.equal(p_ddcl, prev_1))

        # resolve_hold_prior without hold_state_slice & DDCL 1D targets.
        hp_seq = scheduled_sampling.resolve_hold_prior(
            hold_seq=None,
            prev_t=prev_1,
            aux_t=aux_1,
            targets_t=torch.tensor([1], dtype=torch.long),
            is_ddcl=True,
            hold_state_slice=None,
        )
        self.assertEqual(hp_seq.shape, (1, 4))


if __name__ == "__main__":
    unittest.main()
