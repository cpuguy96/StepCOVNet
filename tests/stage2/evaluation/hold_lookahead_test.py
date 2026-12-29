from __future__ import annotations

import math
import unittest

import numpy as np
import torch

from stepcovnet.core import metrics
from stepcovnet.e2e_eval import scoring as e2e_scoring
from stepcovnet.generator import pack_decode, selection_audio
from stepcovnet.stacking import meta_stacker
from stepcovnet.stage2 import config, constants, datasets, models
from stepcovnet.stage2.evaluation import ensemble_generate, hold_lookahead, sampling


def _code(digits_str: str) -> int:
    mapping = {
        "".join(str(int(d)) for d in constants.ARROW_TO_DIGITS[c]): c
        for c in range(constants.N_ARROW_CLASSES)
    }
    return int(mapping[digits_str])


def _toy_chart(
    song_key: str = "song_la",
    n_steps: int = 8,
    difficulty: str = "Challenge",
) -> datasets.SelectionChart:
    return datasets.SelectionChart(
        song_key=song_key,
        difficulty=difficulty,
        meter=10,
        bpm=140.0,
        density=4.0,
        times_sec=np.linspace(0.0, 1.4, n_steps, dtype=np.float64),
        beats=np.linspace(0.0, 3.5, n_steps, dtype=np.float64),
        arrow_codes=np.full((n_steps,), _code("1000"), dtype=np.int64),
        delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((n_steps,), dtype=np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path="",
    )


class _ToyHoldLookaheadModel(torch.nn.Module):
    """Tiny causal model where ``H=2`` lookahead rescues a hold-start at step 0."""

    supports_freerun_cache = True

    def __init__(self) -> None:
        super().__init__()
        self.tap_l = _code("1000")
        self.tap_d = _code("0100")
        self.tap_u = _code("0010")
        self.hold_l = _code("2000")
        self.rel_l = _code("3000")
        self.tap_r = _code("0001")
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def init_freerun_cache(
        self,
        aux: torch.Tensor,
        *,
        audio_ctx: torch.Tensor | None = None,
        biaudio_ctx: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        audio_valid_mask: torch.Tensor | None = None,
        max_cache_len: int | None = None,
        max_steps: int | None = None,
        static_cache: bool = False,
        dtype: torch.dtype | None = None,
    ) -> dict[str, object]:
        _ = (
            audio_ctx,
            biaudio_ctx,
            valid_mask,
            audio_valid_mask,
            max_cache_len,
            max_steps,
            dtype,
        )
        return {
            "audio_ctx": torch.zeros((int(aux.shape[0]), 1, 2)),
            "static_cache": bool(static_cache),
        }

    def forward_step(
        self,
        prev_token: torch.Tensor,
        aux_step: torch.Tensor,
        cache: dict[str, object],
        *,
        step_idx: int = 0,
        **_kw: object,
    ) -> tuple[dict[str, torch.Tensor], dict[str, object]]:
        _ = aux_step
        b = int(prev_token.shape[0])
        logits = torch.full((b, constants.N_ARROW_CLASSES), -8.0, dtype=torch.float32)
        for bi in range(b):
            pt = int(prev_token[bi, 0].item())
            if step_idx == 0:
                logits[bi, self.tap_l] = 3.0
                logits[bi, self.hold_l] = 2.85
            elif step_idx == 1:
                if pt == self.hold_l:
                    logits[bi, self.rel_l] = 6.0
                    logits[bi, 0] = -1.0
                else:
                    logits[bi, self.tap_l] = 1.0
                    logits[bi, self.tap_d] = 1.0
                    logits[bi, self.tap_u] = 1.0
                    logits[bi, self.tap_r] = 1.0
            else:
                logits[bi, self.tap_r] = 2.0
        return {"logits": logits}, dict(cache)


def _tiny_exp(model_type: str) -> config.SelectionExperimentConfig:
    is_ddcl = model_type in constants.DDCL_MODEL_TYPES
    return config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            context_len=8,
            ddcl_audio_steps=2 if is_ddcl else 1,
        ),
        model=config.SelectionModelConfig(
            model_type=model_type,
            lstm_units=16 if is_ddcl else 8,
            lstm_layers=1,
            d_model=16,
            n_heads=2,
            n_layers=1,
            use_causal_song_memory=(model_type == constants.MODEL_TYPE_K4_ITGPT),
        ),
        run=config.SelectionRunConfig(),
    )


class HoldLookaheadTest(unittest.TestCase):
    def test_public_only_all_exports_and_validation(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in hold_lookahead.__all__))
        for sym in hold_lookahead.__all__:
            self.assertTrue(hasattr(hold_lookahead, sym), sym)

        self.assertEqual(
            sampling.validate_hold_lookahead_options(2, 4, hold_lookahead_margin=1.5),
            (2, 4, 1.5, "mbr"),
        )
        with self.assertRaises(ValueError):
            sampling.validate_hold_lookahead_options(-1, 4)
        with self.assertRaises(ValueError):
            sampling.validate_hold_lookahead_options(True, 4)
        with self.assertRaises(ValueError):
            sampling.validate_hold_lookahead_options(2, 0)
        with self.assertRaises(ValueError):
            sampling.validate_hold_lookahead_options(2, 4, hold_lookahead_margin=-0.1)
        with self.assertRaises(ValueError):
            sampling.validate_hold_lookahead_options(
                2, 4, hold_lookahead_margin=math.nan
            )
        with self.assertRaises(ValueError):
            sampling.validate_hold_lookahead_options(2, 4, mbr_mode="bogus")

    def test_decode_logits_constrained_hold_mbr_rescues_hold_and_zero_violations(
        self,
    ) -> None:
        tap_l = _code("1000")
        hold_l = _code("2000")
        rel_l = _code("3000")
        tap_r = _code("0001")

        logits = np.full((3, constants.N_ARROW_CLASSES), -10.0, dtype=np.float32)
        # Step 0: tap_l slightly beats hold_l locally.
        logits[0, tap_l] = 3.0
        logits[0, hold_l] = 2.6
        # Step 1: rel_l is strongly preferred when holding L, else tap_r is weak.
        logits[1, rel_l] = 6.0
        logits[1, tap_r] = 1.0
        # Step 2: tap_r wins cleanly.
        logits[2, tap_r] = 4.0

        greedy_codes = hold_lookahead.decode_logits_constrained_hold_mbr(
            logits, horizon=0, beam_width=4
        )
        self.assertEqual(greedy_codes.tolist(), [tap_l, tap_r, tap_r])

        mbr_codes = hold_lookahead.decode_logits_constrained_hold_mbr(
            logits, horizon=2, beam_width=4, use_marginal=True
        )
        self.assertEqual(mbr_codes.tolist(), [hold_l, rel_l, tap_r])

        map_codes = hold_lookahead.decode_logits_constrained_hold_mbr(
            logits,
            horizon=2,
            beam_width=4,
            use_marginal=False,
            diverse_hold_states=True,
        )
        self.assertEqual(map_codes.tolist(), [hold_l, rel_l, tap_r])

        # Adversarial random logits must still produce 0 hold violations.
        rng = np.random.default_rng(123)
        adv_logits = rng.normal(0.0, 3.0, size=(32, constants.N_ARROW_CLASSES)).astype(
            np.float32
        )
        adv_logits[:, constants.IS_HOLD_START_CLASS] += 6.0
        adv_codes = hold_lookahead.decode_logits_constrained_hold_mbr(
            adv_logits,
            horizon=2,
            beam_width=4,
            beats=np.linspace(0.0, 15.5, 32),
            times_sec=np.linspace(0.0, 6.2, 32),
            hold_chain_penalty=3.0,
            crossover_penalty=2.0,
            doublestep_penalty=3.0,
            repetition_penalty_base=1.07,
            note_kind_temperature=0.5,
        )
        viols, _, _ = metrics.compute_chart_validity_violations(adv_codes)
        self.assertEqual(viols, 0)

    def test_gather_freerun_cache_across_all_model_families(self) -> None:
        dev = torch.device("cpu")
        for mtype in constants.VALID_MODEL_TYPES:
            exp = _tiny_exp(mtype)
            mdl = models.build_selection_model(exp).eval()
            b = 2
            aux = torch.zeros((b, 4, exp.dataset.aux_dim), dtype=torch.float32)
            if mtype in (
                constants.MODEL_TYPE_DDC,
                constants.MODEL_TYPE_DDCL,
                constants.MODEL_TYPE_K4_DDCL,
                constants.MODEL_TYPE_ITGPT,
            ):
                cache = mdl.init_freerun_cache(b, max_steps=4, static_cache=False)
            else:
                cache = mdl.init_freerun_cache(aux, max_steps=4, static_cache=False)
            gathered = hold_lookahead.gather_freerun_cache(
                mdl, exp, cache, [0, 1, 0, 1], device=dev
            )
            prev_t = torch.full((4, 1), constants.START_TOKEN_ID, dtype=torch.long)
            step_aux = torch.zeros((4, 1, exp.dataset.aux_dim), dtype=torch.float32)
            out, nxt = mdl.forward_step(prev_t, step_aux, gathered, step_idx=0)
            self.assertEqual(tuple(out["logits"].shape[:1]), (4,), mtype)
            self.assertEqual(tuple(out["logits"].shape[-1:]), (256,), mtype)
            self.assertIsInstance(nxt, dict)

    def test_autoregressive_ensemble_lookahead_rescues_hold_and_matches_single_batched(
        self,
    ) -> None:
        dev = torch.device("cpu")
        exp = _tiny_exp(constants.MODEL_TYPE_ITGPT)
        toy_mdl = _ToyHoldLookaheadModel().eval()
        ch = _toy_chart("toy_hold", n_steps=3)

        greedy_b = ensemble_generate.generate_charts_ensemble_autoregressive_batched(
            [(toy_mdl, exp)],
            [[ch]],
            [1.0],
            blend_mode="logits",
            device=dev,
            greedy=True,
            hold_lookahead=0,
        )
        self.assertEqual(greedy_b[0][0], toy_mdl.tap_l)

        mbr_b = ensemble_generate.generate_charts_ensemble_autoregressive_batched(
            [(toy_mdl, exp)],
            [[ch]],
            [1.0],
            blend_mode="logits",
            device=dev,
            greedy=True,
            hold_lookahead=2,
            mbr_beam=4,
            mbr_use_marginal=True,
        )
        mbr_s = ensemble_generate.generate_chart_ensemble_autoregressive(
            [(toy_mdl, exp)],
            [ch],
            [1.0],
            blend_mode="logits",
            device=dev,
            greedy=True,
            hold_lookahead=2,
            mbr_beam=4,
            mbr_use_marginal=True,
        )
        map_b = ensemble_generate.generate_charts_ensemble_autoregressive_batched(
            [(toy_mdl, exp)],
            [[ch]],
            [1.0],
            blend_mode="logits",
            device=dev,
            greedy=True,
            hold_lookahead=2,
            mbr_beam=4,
            mbr_use_marginal=False,
        )
        self.assertEqual(
            mbr_b[0].tolist(), [toy_mdl.hold_l, toy_mdl.rel_l, toy_mdl.tap_r]
        )
        self.assertEqual(
            map_b[0].tolist(), [toy_mdl.hold_l, toy_mdl.rel_l, toy_mdl.tap_r]
        )
        np.testing.assert_array_equal(mbr_b[0], mbr_s)

    def test_ensemble_batched_default_off_parity_and_per_chart_and_metastacker(
        self,
    ) -> None:
        torch.manual_seed(0)
        dev = torch.device("cpu")
        # Pair non-K4 ITGPT with K4-GLA so step 0 has a non-zero top-1 margin
        # instead of an exact 4-way Klein-4 mirror tie (where 1-ULP B=1 vs B=2
        # BLAS rounding flips greedy argmax between exact D<->U mirrors).
        exp1 = _tiny_exp(constants.MODEL_TYPE_ITGPT)
        exp2 = _tiny_exp(constants.MODEL_TYPE_K4_GLA)
        m1 = models.build_selection_model(exp1).eval()
        m2 = models.build_selection_model(exp2).eval()
        ms = meta_stacker.CausalEnsembleMetaStacker(
            n_models=2, top_k=8, seq_dim=16
        ).eval()

        ch1 = _toy_chart("c1", n_steps=6)
        ch2 = _toy_chart("c2", n_steps=4)

        base_a = ensemble_generate.generate_charts_ensemble_autoregressive_batched(
            [(m1, exp1), (m2, exp2)],
            [[ch1, ch1], [ch2, ch2]],
            [0.6, 0.4],
            device=dev,
            greedy=True,
            meta_stacker=ms,
            seeds=[42, 43],
            crossover_penalty=1.5,
            doublestep_penalty=3.0,
        )
        base_b = ensemble_generate.generate_charts_ensemble_autoregressive_batched(
            [(m1, exp1), (m2, exp2)],
            [[ch1, ch1], [ch2, ch2]],
            [0.6, 0.4],
            device=dev,
            greedy=True,
            meta_stacker=ms,
            seeds=[42, 43],
            hold_lookahead=0,
            mbr_beam=4,
            crossover_penalty=1.5,
            doublestep_penalty=3.0,
        )
        for a, b in zip(base_a, base_b, strict=True):
            np.testing.assert_array_equal(a, b)

        la_codes = ensemble_generate.generate_charts_ensemble_autoregressive_batched(
            [(m1, exp1), (m2, exp2)],
            [[ch1, ch1], [ch2, ch2]],
            [0.6, 0.4],
            device=dev,
            greedy=True,
            meta_stacker=ms,
            seeds=[42, 43],
            hold_lookahead=2,
            mbr_beam=4,
            crossover_penalty=1.5,
            doublestep_penalty=3.0,
        )
        for arr in la_codes:
            viols, _, _ = metrics.compute_chart_validity_violations(arr)
            self.assertEqual(viols, 0)

        # Mixed per_chart_decoding: chart 0 uses H=0 (matches base_a[0]), chart 1 uses H=2.
        mixed = ensemble_generate.generate_charts_ensemble_autoregressive_batched(
            [(m1, exp1), (m2, exp2)],
            [[ch1, ch1], [ch2, ch2]],
            [0.6, 0.4],
            device=dev,
            greedy=True,
            meta_stacker=ms,
            seeds=[42, 43],
            crossover_penalty=1.5,
            doublestep_penalty=3.0,
            per_chart_decoding=[
                {"hold_lookahead": 0},
                {"hold_lookahead": 2, "mbr_beam": 4},
            ],
        )
        np.testing.assert_array_equal(mixed[0], base_a[0])
        np.testing.assert_array_equal(mixed[1], la_codes[1])

    def test_generator_pack_decode_lookahead_plumbing(self) -> None:
        exp = _tiny_exp(constants.MODEL_TYPE_ITGPT)
        toy_mdl = _ToyHoldLookaheadModel().eval()
        onsets = np.array([0.0, 0.5, 1.0], dtype=np.float64)
        preloaded = selection_audio.PreloadedSelectionAudio(
            sel_pair=(toy_mdl, exp),
            sel_ens=None,
            song_audio=None,
            song_audio_map=None,
        )
        times_greedy, codes_greedy = pack_decode.decode_arrows_for_onsets(
            onsets,
            arrow_model=(toy_mdl, exp),
            audio_path="",
            bpm=120,
            beat_grid=None,
            difficulty="challenge",
            meter=10,
            target_density=2.0,
            preloaded_audio=preloaded,
            selection_greedy=True,
            selection_hold_lookahead=0,
        )
        times_la, codes_la = pack_decode.decode_arrows_for_onsets(
            onsets,
            arrow_model=(toy_mdl, exp),
            audio_path="",
            bpm=120,
            beat_grid=None,
            difficulty="challenge",
            meter=10,
            target_density=2.0,
            preloaded_audio=preloaded,
            selection_greedy=True,
            selection_hold_lookahead=2,
            selection_mbr_beam=4,
            selection_mbr_mode="mbr",
        )
        self.assertEqual(times_greedy.shape, (3,))
        self.assertEqual(times_la.shape, (3,))
        self.assertEqual(int(codes_greedy[0]), toy_mdl.tap_l)
        self.assertEqual(
            codes_la.tolist(), [toy_mdl.hold_l, toy_mdl.rel_l, toy_mdl.tap_r]
        )

    def test_decode_logits_constrained_hold_mbr_blocks_streak_ge_7_and_preserves_hold_release(
        self,
    ) -> None:
        tap_l = _code("1000")
        tap_r = _code("0001")
        hold_d = _code("0200")
        rel_d = _code("0300")

        # 12 steps strongly preferring tap_l: default streak_penalty blocks >= 7.
        logits = np.full((12, constants.N_ARROW_CLASSES), -8.0, dtype=np.float32)
        logits[:, tap_l] = float(math.log(0.999))
        logits[:, tap_r] = -3.0

        unpenalized = hold_lookahead.decode_logits_constrained_hold_mbr(
            logits, horizon=2, beam_width=4, streak_penalty=0.0
        )
        self.assertEqual(e2e_scoring.max_same_panel_streak(unpenalized), 12)

        for horizon, use_marginal in ((0, True), (2, True), (2, False)):
            decoded = hold_lookahead.decode_logits_constrained_hold_mbr(
                logits, horizon=horizon, beam_width=4, use_marginal=use_marginal
            )
            self.assertLessEqual(
                e2e_scoring.max_same_panel_streak(decoded),
                6,
                msg=f"horizon={horizon}, use_marginal={use_marginal}",
            )

        # Valid hold release (0300) after 6 tap_l steps is preserved with 0 violations.
        hold_logits = np.full((9, constants.N_ARROW_CLASSES), -8.0, dtype=np.float32)
        hold_logits[0, hold_d] = 4.0
        hold_logits[1:7, tap_l] = float(math.log(0.999))
        hold_logits[1:7, tap_r] = -3.0
        hold_logits[7, rel_d] = 5.0
        hold_logits[8, tap_r] = 4.0

        hold_codes = hold_lookahead.decode_logits_constrained_hold_mbr(
            hold_logits, horizon=2, beam_width=4, use_marginal=True
        )
        viols, _, _ = metrics.compute_chart_validity_violations(hold_codes)
        self.assertEqual(viols, 0)
        self.assertEqual(int(hold_codes[0]), hold_d)
        self.assertEqual(int(hold_codes[7]), rel_d)
        self.assertLessEqual(e2e_scoring.max_same_panel_streak(hold_codes), 6)

    def test_hold_lookahead_respects_streak_penalty_and_s1_jump_prior(self) -> None:
        class _StreakJumpLookaheadModel(torch.nn.Module):
            supports_freerun_cache = True

            def __init__(self) -> None:
                super().__init__()
                self.tap_l = _code("1000")
                self.tap_r = _code("0001")
                self.hold_l = _code("2000")
                self.jump_lr = _code("1001")
                self.dummy = torch.nn.Parameter(torch.zeros(1))

            def init_freerun_cache(
                self, aux: torch.Tensor, **_kw: object
            ) -> dict[str, object]:
                return {"audio_ctx": torch.zeros((int(aux.shape[0]), 1, 2))}

            def forward_step(
                self,
                prev_token: torch.Tensor,
                aux_step: torch.Tensor,
                cache: dict[str, object],
                *,
                step_idx: int = 0,
                **_kw: object,
            ) -> tuple[dict[str, torch.Tensor], dict[str, object]]:
                _ = (aux_step, prev_token)
                b = int(prev_token.shape[0])
                logits = torch.full(
                    (b, constants.N_ARROW_CLASSES), -8.0, dtype=torch.float32
                )
                if step_idx < 6:
                    logits[:, self.tap_l] = 4.0
                elif step_idx == 6:
                    # Streak of 6 tap_l prior to step 6:
                    # tap_l (4.0) vs hold_l (3.9) diverge on next_hold_bits so lookahead triggers!
                    # With streak_penalty=0.0, tap_l wins over tap_r (3.5).
                    logits[:, self.tap_l] = 4.0
                    logits[:, self.hold_l] = 3.9
                    logits[:, self.tap_r] = 3.5
                    logits[:, self.jump_lr] = 0.0
                else:
                    logits[:, self.tap_r] = 3.0
                return {"logits": logits}, dict(cache)

        dev = torch.device("cpu")
        exp = _tiny_exp(constants.MODEL_TYPE_ITGPT)
        mdl = _StreakJumpLookaheadModel().eval()
        ch = _toy_chart("streak_jump", n_steps=9)
        ch.s1_jump_probs = np.zeros((9,), dtype=np.float32)
        ch.s1_jump_probs[6] = 1.0

        # 1) streak_penalty=0.0 must allow tap_l at step 6 even when hold_lookahead=2 triggers.
        for fn_mode in ("batched", "single"):
            if fn_mode == "batched":
                codes_no_streak = (
                    ensemble_generate.generate_charts_ensemble_autoregressive_batched(
                        [(mdl, exp)],
                        [[ch]],
                        [1.0],
                        blend_mode="logits",
                        device=dev,
                        greedy=True,
                        repetition_penalty_base=1.0,
                        streak_penalty=0.0,
                        hold_lookahead=2,
                        mbr_beam=4,
                    )[0]
                )
            else:
                codes_no_streak = (
                    ensemble_generate.generate_chart_ensemble_autoregressive(
                        [(mdl, exp)],
                        [ch],
                        [1.0],
                        blend_mode="logits",
                        device=dev,
                        greedy=True,
                        repetition_penalty_base=1.0,
                        streak_penalty=0.0,
                        hold_lookahead=2,
                        mbr_beam=4,
                    )
                )
            self.assertEqual(
                int(codes_no_streak[6]),
                mdl.tap_l,
                f"{fn_mode} lookahead ignored streak_penalty=0.0",
            )

            # 2) Strong s1_jump_prior_alpha must boost jump_lr at step 6 even when lookahead is active.
            if fn_mode == "batched":
                codes_jump = (
                    ensemble_generate.generate_charts_ensemble_autoregressive_batched(
                        [(mdl, exp)],
                        [[ch]],
                        [1.0],
                        blend_mode="logits",
                        device=dev,
                        greedy=True,
                        repetition_penalty_base=1.0,
                        s1_jump_prior_alpha=10.0,
                        s1_jump_prior_center=0.0,
                        hold_lookahead=2,
                        mbr_beam=4,
                    )[0]
                )
            else:
                codes_jump = ensemble_generate.generate_chart_ensemble_autoregressive(
                    [(mdl, exp)],
                    [ch],
                    [1.0],
                    blend_mode="logits",
                    device=dev,
                    greedy=True,
                    repetition_penalty_base=1.0,
                    s1_jump_prior_alpha=10.0,
                    s1_jump_prior_center=0.0,
                    hold_lookahead=2,
                    mbr_beam=4,
                )
            self.assertEqual(
                int(codes_jump[6]),
                mdl.jump_lr,
                f"{fn_mode} lookahead dropped s1_jump_prior_alpha",
            )

    def test_batched_lookahead_with_stage2a_meta_stacker(self) -> None:
        torch.manual_seed(0)
        dev = torch.device("cpu")
        exp1 = _tiny_exp(constants.MODEL_TYPE_K4_ITGPT)
        exp2 = _tiny_exp(constants.MODEL_TYPE_K4_GLA)
        m1 = models.build_selection_model(exp1).eval()
        m2 = models.build_selection_model(exp2).eval()
        ms = meta_stacker.CausalEnsembleMetaStacker(
            n_models=2, top_k=8, seq_dim=16, stage1_aux_mode="stage2a"
        ).eval()

        ch1 = _toy_chart("c1_s2a", n_steps=6)
        ch2 = _toy_chart("c2_s2a", n_steps=5)
        ch1.stage2a_posteriors = np.full((6, 5), -1.0, dtype=np.float32)
        ch2.stage2a_posteriors = np.full((5, 5), -1.0, dtype=np.float32)

        out = ensemble_generate.generate_charts_ensemble_autoregressive_batched(
            [(m1, exp1), (m2, exp2)],
            [[ch1, ch1], [ch2, ch2]],
            [0.6, 0.4],
            device=dev,
            greedy=True,
            meta_stacker=ms,
            hold_lookahead=2,
            mbr_beam=3,
        )
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0].shape, (6,))
        self.assertEqual(out[1].shape, (5,))


if __name__ == "__main__":
    unittest.main()
