from __future__ import annotations

import unittest
from typing import Any
from unittest import mock

import numpy as np
import torch

from stepcovnet.core import metrics
from stepcovnet.e2e_eval import eval_cli as e2e_eval_cli
from stepcovnet.e2e_eval import superbatch, types
from stepcovnet.stacking import meta_stacker
from stepcovnet.stage2 import config, constants, datasets, hold_state, models
from stepcovnet.stage2.evaluation import (
    ensemble_generate,
    ensemble_prepare,
    ensemble_runners,
    hold_lookahead,
    hold_lookahead_state,
    static_runners,
)


def _code(digits_str: str) -> int:
    mapping = {
        "".join(str(int(d)) for d in constants.ARROW_TO_DIGITS[c]): c
        for c in range(constants.N_ARROW_CLASSES)
    }
    return int(mapping[digits_str])


def _toy_chart(
    song_key: str = "cg_la",
    n_steps: int = 8,
    *,
    s1_hold_end_probs: np.ndarray | None = None,
) -> datasets.SelectionChart:
    return datasets.SelectionChart(
        song_key=song_key,
        difficulty="Challenge",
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
        s1_hold_end_probs=s1_hold_end_probs,
    )


def _tiny_exp(
    model_type: str,
    *,
    context_len: int = 8,
    use_causal_song_memory: bool = False,
) -> config.SelectionExperimentConfig:
    is_ddcl = model_type in constants.DDCL_MODEL_TYPES
    return config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            context_len=context_len,
            ddcl_audio_steps=2 if is_ddcl else 1,
        ),
        model=config.SelectionModelConfig(
            model_type=model_type,
            lstm_units=16 if is_ddcl else 8,
            lstm_layers=1,
            d_model=16,
            n_heads=2,
            n_layers=1,
            use_causal_song_memory=use_causal_song_memory,
        ),
        run=config.SelectionRunConfig(),
    )


class _ToyStaticRunnerStub:
    """Minimal CPU stand-in for ``StaticMemberStepRunner`` using ``static_cache=True``."""

    def __init__(self, model: torch.nn.Module, cache: dict[str, Any]) -> None:
        self.model = model
        self.cache = cache

    def run_step(
        self,
        t_idx: int,
        prev_tok_t: torch.Tensor,
        aux_step_t: torch.Tensor,
        *,
        cf_t: torch.Tensor | None = None,
        ct_t: torch.Tensor | None = None,
        cv_t: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _ = (cf_t, ct_t, cv_t)
        out, nxt = self.model.forward_step(  # type: ignore[operator]
            prev_tok_t, aux_step_t, self.cache, step_idx=t_idx
        )
        self.cache = nxt
        lt = out["logits"]
        return lt[:, -1] if lt.ndim == 3 else lt


class _CountingLookaheadModel(torch.nn.Module):
    """Toy causal model tracking main vs rollout calls and favoring hold rescue."""

    supports_freerun_cache = True

    def __init__(
        self,
        *,
        tap_l_bias: float = 0.0,
        hold_l_bias: float = 0.0,
        rel_l_logit: float = 6.0,
    ) -> None:
        super().__init__()
        self.tap_l = _code("1000")
        self.tap_d = _code("0100")
        self.tap_u = _code("0010")
        self.hold_l = _code("2000")
        self.rel_l = _code("3000")
        self.tap_r = _code("0001")
        self.jump_lr = _code("1001")
        self.tap_l_bias = float(tap_l_bias)
        self.hold_l_bias = float(hold_l_bias)
        self.rel_l_logit = float(rel_l_logit)
        self.dummy = torch.nn.Parameter(torch.zeros(1))
        self.step_calls: list[tuple[int, int]] = []

    def init_freerun_cache(
        self,
        aux: torch.Tensor,
        *,
        static_cache: bool = False,
        **_kw: object,
    ) -> dict[str, object]:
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
        self.step_calls.append((int(step_idx), b))
        logits = torch.full((b, constants.N_ARROW_CLASSES), -8.0, dtype=torch.float32)
        for bi in range(b):
            pt = int(prev_token[bi, 0].item())
            if step_idx == 0:
                logits[bi, self.tap_l] = 3.0 + self.tap_l_bias
                logits[bi, self.hold_l] = 2.6 + self.hold_l_bias
            elif step_idx == 1:
                if pt == self.hold_l:
                    logits[bi, self.rel_l] = self.rel_l_logit
                    if self.rel_l_logit <= 2.6:
                        for code in (
                            self.tap_l,
                            self.tap_d,
                            self.tap_u,
                            self.tap_r,
                            self.jump_lr,
                        ):
                            logits[bi, code] = 2.0
                    else:
                        logits[bi, self.tap_r] = 3.0
                else:
                    for code in (
                        self.tap_l,
                        self.tap_d,
                        self.tap_u,
                        self.tap_r,
                        self.jump_lr,
                    ):
                        logits[bi, code] = 2.0
            else:
                logits[bi, self.tap_r] = 2.0
        return {"logits": logits}, dict(cache)


class HoldLookaheadCudaGraphTest(unittest.TestCase):
    """Tests for static-cache lookahead parity, top-M surrogates, and hold_end."""

    def test_static_cache_gather_matches_dynamic_across_all_families(self) -> None:
        dev = torch.device("cpu")
        torch.manual_seed(2026)
        b = 2
        n_steps = 8
        specs = [(mtype, False) for mtype in constants.VALID_MODEL_TYPES] + [
            (constants.MODEL_TYPE_K4_ITGPT, True),
            (constants.MODEL_TYPE_K4_DDCL, True),
        ]
        for mtype, use_mem in specs:
            exp = _tiny_exp(mtype, context_len=4, use_causal_song_memory=use_mem)
            mdl = models.build_selection_model(exp).eval()
            aux = torch.randn((b, n_steps, exp.dataset.aux_dim), dtype=torch.float32)
            cache_arg: Any = (
                b
                if mtype
                in (
                    constants.MODEL_TYPE_DDC,
                    constants.MODEL_TYPE_DDCL,
                    constants.MODEL_TYPE_K4_DDCL,
                    constants.MODEL_TYPE_ITGPT,
                )
                else aux
            )
            c_kw: dict[str, Any] = {"max_steps": n_steps}
            if mtype != constants.MODEL_TYPE_DDC:
                c_kw["max_cache_len"] = 4
            dyn_c = mdl.init_freerun_cache(cache_arg, **c_kw, static_cache=False)
            stat_c = mdl.init_freerun_cache(cache_arg, **c_kw, static_cache=True)

            # Advance both caches identically past ring-buffer wraparound (t = 0..4).
            for t in range(5):
                tok_t = torch.full((b, 1), 1 + t, dtype=torch.long)
                aux_t = aux[:, t : t + 1, :]
                out_d, dyn_c = mdl.forward_step(tok_t, aux_t, dyn_c, step_idx=t)
                out_s, stat_c = mdl.forward_step(tok_t, aux_t, stat_c, step_idx=t)
                torch.testing.assert_close(
                    out_s["logits"], out_d["logits"], atol=1e-5, rtol=1e-5
                )

            g_dyn = hold_lookahead.gather_freerun_cache(
                mdl, exp, dyn_c, [0, 1, 0, 1], device=dev
            )
            g_stat = hold_lookahead.gather_freerun_cache(
                mdl, exp, stat_c, [0, 1, 0, 1], device=dev, step_idx=4
            )
            self.assertFalse(bool(g_stat.get("static_cache", False)))

            # Rollout steps tau = 5, 6 must match dynamic cache and leave stat_c intact.
            for tau in (5, 6):
                beam_tok = torch.tensor([[1], [16], [64], [255]], dtype=torch.long)
                beam_aux = aux[[0, 1, 0, 1], tau : tau + 1, :]
                ro_d, g_dyn = mdl.forward_step(beam_tok, beam_aux, g_dyn, step_idx=tau)
                ro_s, g_stat = mdl.forward_step(
                    beam_tok, beam_aux, g_stat, step_idx=tau
                )
                torch.testing.assert_close(
                    ro_s["logits"],
                    ro_d["logits"],
                    atol=1e-5,
                    rtol=1e-5,
                    msg=f"Rollout mismatch for {mtype} (mem={use_mem}) at tau={tau}",
                )

            # Main static cache at step t=5 must remain untouched by the lookahead rollout.
            tok_5 = torch.full((b, 1), 6, dtype=torch.long)
            aux_5 = aux[:, 5:6, :]
            main_d, dyn_c = mdl.forward_step(tok_5, aux_5, dyn_c, step_idx=5)
            main_s, stat_c = mdl.forward_step(tok_5, aux_5, stat_c, step_idx=5)
            torch.testing.assert_close(
                main_s["logits"],
                main_d["logits"],
                atol=1e-5,
                rtol=1e-5,
                msg=f"Static cache polluted by rollout for {mtype} (mem={use_mem})",
            )

    def test_compile_step_preserved_and_static_cache_lookahead_equivalence(
        self,
    ) -> None:
        dev = torch.device("cpu")
        torch.manual_seed(99)
        fams = (constants.MODEL_TYPE_ITGPT, constants.MODEL_TYPE_K4_DDCL)
        exps = [_tiny_exp(mt, context_len=6) for mt in fams]
        mdls = [models.build_selection_model(exp).eval() for exp in exps]
        members = list(zip(mdls, exps, strict=True))
        ms = meta_stacker.CausalEnsembleMetaStacker(
            n_models=2,
            top_k=8,
            seq_dim=16,
            model_families=fams,
            weights=(0.6, 0.4),
        ).eval()
        ch1 = _toy_chart("eq1", n_steps=6)
        ch2 = _toy_chart("eq2", n_steps=5)

        # Verify compile_step=True is NOT forced to False when hold_lookahead > 0.
        seen_compile_flags: list[bool] = []
        orig_prepare = ensemble_prepare.prepare_ensemble_batch

        def _spy_prepare(*args: Any, **kwargs: Any) -> Any:
            seen_compile_flags.append(bool(kwargs.get("compile_step")))
            return orig_prepare(*args, **kwargs)

        with mock.patch.object(
            ensemble_prepare,
            "prepare_ensemble_batch",
            side_effect=_spy_prepare,
            autospec=True,
        ):
            ref_codes = (
                ensemble_generate.generate_charts_ensemble_autoregressive_batched(
                    members,
                    [[ch1, ch1], [ch2, ch2]],
                    [0.6, 0.4],
                    device=dev,
                    greedy=True,
                    meta_stacker=ms,
                    compile_step=True,
                    hold_lookahead=2,
                    mbr_beam=4,
                    hold_lookahead_margin=2.5,
                )
            )
        self.assertEqual(seen_compile_flags, [True])

        # Verify static-cache runner lookahead on CPU matches dynamic-cache reference.
        orig_setup = ensemble_runners.setup_ensemble_runners

        def _static_stub_setup(
            prep: Any,
            *,
            loaded_models: Any,
            weights: Any,
            blend_mode: str,
            meta_stacker: Any,
            device: torch.device,
            compile_step: bool,
            compile_step_inductor: bool,
        ) -> tuple[None, bool]:
            _ = (
                loaded_models,
                weights,
                blend_mode,
                meta_stacker,
                compile_step,
                compile_step_inductor,
            )
            for mp in prep.member_prepared:
                m_obj = mp["model"]
                s_cache = m_obj.init_freerun_cache(
                    prep.b_cnt,
                    max_cache_len=int(mp["ds"].context_len),
                    max_steps=prep.bucket_len,
                    static_cache=True,
                    device=device,
                )
                mp["runner"] = _ToyStaticRunnerStub(m_obj, s_cache)
                mp["dyn_cache"] = None
            return None, False

        with mock.patch.object(
            ensemble_runners,
            "setup_ensemble_runners",
            side_effect=_static_stub_setup,
            autospec=True,
        ):
            stat_codes = (
                ensemble_generate.generate_charts_ensemble_autoregressive_batched(
                    members,
                    [[ch1, ch1], [ch2, ch2]],
                    [0.6, 0.4],
                    device=dev,
                    greedy=True,
                    meta_stacker=ms,
                    compile_step=True,
                    hold_lookahead=2,
                    mbr_beam=4,
                    hold_lookahead_margin=2.5,
                )
            )
        _ = orig_setup
        for got, exp_arr in zip(stat_codes, ref_codes, strict=True):
            np.testing.assert_array_equal(got, exp_arr)
            viols, _, _ = metrics.compute_chart_validity_violations(got)
            self.assertEqual(viols, 0)

        if torch.cuda.is_available():
            cuda = torch.device("cuda")
            cuda_members = [(m.to(cuda).eval(), e) for m, e in members]
            cuda_ms = ms.to(cuda).eval()
            static_runners.FUSED_ENSEMBLE_RUNNER_CACHE.clear()
            cuda_kw: dict[str, Any] = {
                "device": cuda,
                "greedy": True,
                "meta_stacker": cuda_ms,
                "precision": "fp32",
                "hold_lookahead": 2,
                "mbr_beam": 4,
                "hold_lookahead_margin": 2.5,
            }
            try:
                dyn_cuda = (
                    ensemble_generate.generate_charts_ensemble_autoregressive_batched(
                        cuda_members,
                        [[ch1, ch1], [ch2, ch2]],
                        [0.6, 0.4],
                        compile_step=False,
                        **cuda_kw,
                    )
                )
                caps_before = static_runners.get_static_step_runner_stats()["captures"]
                cg_cuda = (
                    ensemble_generate.generate_charts_ensemble_autoregressive_batched(
                        cuda_members,
                        [[ch1, ch1], [ch2, ch2]],
                        [0.6, 0.4],
                        compile_step=True,
                        **cuda_kw,
                    )
                )
                caps_after = static_runners.get_static_step_runner_stats()["captures"]
                self.assertGreater(caps_after, caps_before)
                for got_c, ref_c in zip(cg_cuda, dyn_cuda, strict=True):
                    np.testing.assert_array_equal(got_c, ref_c)
            finally:
                static_runners.FUSED_ENSEMBLE_RUNNER_CACHE.clear()

    def test_top_m_surrogate_selection_cli_and_rollout_filtering(self) -> None:
        self.assertEqual(hold_lookahead.validate_hold_lookahead_top_m(0), 0)
        self.assertEqual(hold_lookahead.validate_hold_lookahead_top_m(3), 3)
        with self.assertRaises(ValueError):
            hold_lookahead.validate_hold_lookahead_top_m(-1)
        with self.assertRaises(ValueError):
            hold_lookahead.validate_hold_lookahead_top_m(True)

        idx_all, w_all = hold_lookahead.select_lookahead_surrogate_members(
            [0.1, 0.5, 0.05, 0.35], 0
        )
        self.assertEqual(idx_all, (0, 1, 2, 3))
        self.assertEqual(w_all, (0.1, 0.5, 0.05, 0.35))

        idx_2, w_2 = hold_lookahead.select_lookahead_surrogate_members(
            [0.1, 0.5, 0.05, 0.35], 2
        )
        self.assertEqual(idx_2, (1, 3))
        self.assertAlmostEqual(sum(w_2), 1.0, places=9)
        self.assertAlmostEqual(w_2[0], 0.5 / 0.85, places=9)
        self.assertAlmostEqual(w_2[1], 0.35 / 0.85, places=9)

        # CLI & sweep overrides wire --selection_hold_lookahead_top_m cleanly.
        parser = e2e_eval_cli.build_parser()
        args = parser.parse_args(
            [
                "--training_index_paths",
                "idx.json",
                "--selection_hold_lookahead",
                "2",
                "--selection_hold_lookahead_top_m",
                "2",
            ]
        )
        self.assertEqual(args.selection_hold_lookahead_top_m, 2)
        ovr = superbatch._cand_decoding_overrides(
            types.E2eDecodingConfig(selection_hold_lookahead_top_m=3)
        )
        self.assertEqual(ovr["hold_lookahead_top_m"], 3)

        dev = torch.device("cpu")
        exp = _tiny_exp(constants.MODEL_TYPE_ITGPT)
        weights = [0.05, 0.45, 0.10, 0.40]
        # Low-weight members 0 and 2 prefer tap_l; high-weight members 1 and 3 rescue hold_l.
        m0 = _CountingLookaheadModel(tap_l_bias=0.5, rel_l_logit=-2.0).eval()
        m1 = _CountingLookaheadModel(hold_l_bias=0.1, rel_l_logit=7.0).eval()
        m2 = _CountingLookaheadModel(tap_l_bias=0.5, rel_l_logit=-2.0).eval()
        m3 = _CountingLookaheadModel(hold_l_bias=0.1, rel_l_logit=7.0).eval()
        loaded = [(m0, exp), (m1, exp), (m2, exp), (m3, exp)]
        ch = _toy_chart("topm", n_steps=4)
        topm_kw: dict[str, Any] = {
            "blend_mode": "logits",
            "device": dev,
            "greedy": True,
            "hold_lookahead": 2,
            "mbr_beam": 4,
            "hold_lookahead_margin": 2.5,
        }
        out_all = ensemble_generate.generate_charts_ensemble_autoregressive_batched(
            loaded, [[ch, ch, ch, ch]], weights, hold_lookahead_top_m=0, **topm_kw
        )
        self.assertTrue(
            all(any(bs > 1 for _, bs in m.step_calls) for m in (m0, m1, m2, m3))
        )
        out_m4 = ensemble_generate.generate_charts_ensemble_autoregressive_batched(
            loaded, [[ch, ch, ch, ch]], weights, hold_lookahead_top_m=4, **topm_kw
        )
        np.testing.assert_array_equal(out_all[0], out_m4[0])

        for m_obj in (m0, m1, m2, m3):
            m_obj.step_calls.clear()

        out_m2 = ensemble_generate.generate_charts_ensemble_autoregressive_batched(
            loaded, [[ch, ch, ch, ch]], weights, hold_lookahead_top_m=2, **topm_kw
        )
        # Main loop calls all 4 members with B=1; lookahead rollout (B > 1) ONLY runs m1 and m3.
        self.assertTrue(all(bs == 1 for _, bs in m0.step_calls))
        self.assertTrue(all(bs == 1 for _, bs in m2.step_calls))
        self.assertTrue(any(bs > 1 for _, bs in m1.step_calls))
        self.assertTrue(any(bs > 1 for _, bs in m3.step_calls))
        self.assertEqual(int(out_m2[0][0]), m1.hold_l)
        self.assertEqual(int(out_m2[0][1]), m1.rel_l)
        viols, _, _ = metrics.compute_chart_validity_violations(out_m2[0])
        self.assertEqual(viols, 0)

    def test_s1_hold_end_alpha_boosts_hold_end_during_lookahead_rollouts(self) -> None:
        hold_l = _code("2000")
        rel_l = _code("3000")
        tap_r = _code("0001")
        he_probs = np.array([0.1, 0.95, 0.1], dtype=np.float32)
        ch = _toy_chart("he_la", n_steps=3, s1_hold_end_probs=he_probs)

        raw_logits = np.full((constants.N_ARROW_CLASSES,), -6.0, dtype=np.float32)
        raw_logits[rel_l] = 3.0
        raw_logits[tap_r] = 3.2

        score_kw: dict[str, Any] = {
            "chart": ch,
            "t_idx": 1,
            "n_steps": 3,
            "foot_state": hold_state.FootStanceState(),
            "rate_ctrl": None,
            "hold_start_bias": 0.0,
            "enforce_validity": True,
            "repetition_penalty_base": 1.0,
            "hold_chain_penalty": 0.0,
            "crossover_penalty": 0.0,
            "doublestep_penalty": 0.0,
            "s1_hold_prior_alpha": 0.0,
            "s1_hold_prior_center": 0.25,
            "note_kind_temperature": 1.0,
            "s1_hold_end_center": 0.55,
        }
        # 1) Direct score_chart_step_logprobs verification when holding vs free.
        lp_zero, _ = hold_lookahead_state.score_chart_step_logprobs(
            raw_logits,
            generated=[hold_l],
            holding=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            s1_hold_end_alpha=0.0,
            **score_kw,
        )
        lp_pos, _ = hold_lookahead_state.score_chart_step_logprobs(
            raw_logits,
            generated=[hold_l],
            holding=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            s1_hold_end_alpha=2.0,
            **score_kw,
        )
        self.assertGreater(
            lp_pos[rel_l] - lp_pos[tap_r], lp_zero[rel_l] - lp_zero[tap_r]
        )
        self.assertGreater(lp_pos[rel_l], lp_pos[tap_r])

        # No active hold -> s1_hold_end_alpha > 0 is an exact no-op.
        lp_free_0, _ = hold_lookahead_state.score_chart_step_logprobs(
            raw_logits,
            generated=[_code("1000")],
            holding=np.zeros((4,), dtype=np.float32),
            s1_hold_end_alpha=0.0,
            **score_kw,
        )
        lp_free_pos, _ = hold_lookahead_state.score_chart_step_logprobs(
            raw_logits,
            generated=[_code("1000")],
            holding=np.zeros((4,), dtype=np.float32),
            s1_hold_end_alpha=2.0,
            **score_kw,
        )
        np.testing.assert_allclose(lp_free_pos, lp_free_0, atol=1e-12)

        # 2) Full autoregressive lookahead rollout rescue driven by s1_hold_end_alpha > 0.
        dev = torch.device("cpu")
        exp = _tiny_exp(constants.MODEL_TYPE_ITGPT)
        mdl = _CountingLookaheadModel(tap_l_bias=0.5, rel_l_logit=2.5).eval()
        he_kw: dict[str, Any] = {
            "blend_mode": "logits",
            "device": dev,
            "greedy": True,
            "hold_lookahead": 2,
            "mbr_beam": 4,
            "mbr_use_marginal": False,
            "hold_lookahead_margin": 2.5,
            "s1_hold_end_center": 0.55,
        }
        no_he = ensemble_generate.generate_charts_ensemble_autoregressive_batched(
            [(mdl, exp)], [[ch]], [1.0], s1_hold_end_alpha=0.0, **he_kw
        )
        with_he = ensemble_generate.generate_charts_ensemble_autoregressive_batched(
            [(mdl, exp)], [[ch]], [1.0], s1_hold_end_alpha=4.0, **he_kw
        )
        self.assertEqual(int(no_he[0][0]), mdl.tap_l)
        self.assertEqual(with_he[0].tolist(), [hold_l, rel_l, tap_r])


if __name__ == "__main__":
    unittest.main()
