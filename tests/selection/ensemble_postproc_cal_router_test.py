"""Unit tests for PR #17-#20 calibrated HGB/MLP routers and hierarchical family routing."""

from __future__ import annotations

import functools
import json
import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np

from scripts import eval_selection_ensemble
from stepcovnet.selection import constants, datasets, hold_state
from tests.selection._ensemble_postproc_helpers import (
    _make_valid_hold_chart,
    setup_oof_ensemble_env,
)


class EnsemblePostprocCalRouterTest(unittest.TestCase):
    """Unit tests for PR #17-#20 calibrated HGB/MLP routers and hierarchical family routing."""

    _shared_tmp: tempfile.TemporaryDirectory[str]
    _ckpt_root: pathlib.Path
    _ckpt_paths: list[pathlib.Path]
    _logits_cache_dir: pathlib.Path

    @classmethod
    def setUpClass(cls) -> None:
        """Build shared 2-chart/2-checkpoint fixture for OOF ensemble tests."""
        super().setUpClass()
        (
            cls._shared_tmp,
            cls._ckpt_root,
            cls._ckpt_paths,
            cls._logits_cache_dir,
        ) = setup_oof_ensemble_env()

    @classmethod
    def tearDownClass(cls) -> None:
        """Clean up shared dummy checkpoint directory."""
        cls._shared_tmp.cleanup()
        super().tearDownClass()

    def test_pr20_slsqp_prior_bias_l2_and_hierarchical_family_router(self) -> None:
        """PR #20 SLSQP prior, bias L2, and hierarchical family router preserve parity and causality."""
        rng = np.random.default_rng(2020)
        charts = [
            _make_valid_hold_chart(f"pr20_song_{i}", 12, seed=400 + i) for i in range(4)
        ]
        # 6 models across 2 families: 2 noisy distractors + 1 phase-specialist per family.
        model_families = ["ddcl_lstm"] * 3 + ["itgpt_transformer"] * 3
        per_chart: list[list[np.ndarray]] = []
        for ch in charts:
            m_list: list[np.ndarray] = []
            for m_i in range(6):
                z = rng.normal(
                    scale=0.65, size=(ch.n_steps, constants.N_ARROW_CLASSES)
                ).astype(np.float32)
                for t in range(ch.n_steps):
                    tgt = int(ch.arrow_codes[t])
                    even_phase = float(ch.beat_phase[t]) < 0.5
                    if m_i == 2:
                        z[t, tgt] += 3.0 if even_phase else 0.6
                    elif m_i == 5:
                        z[t, tgt] += 0.6 if even_phase else 3.0
                    else:
                        z[t, (tgt + 3 + m_i) % constants.N_ARROW_CLASSES] += 1.4
                m_list.append(z)
            per_chart.append(m_list)

        prior = [1.0 / 6.0] * 6
        # 1) Legacy defaults match explicit PR #20 no-op defaults bit-for-bit.
        rep_legacy = eval_selection_ensemble.evaluate_oof_meta_router(
            charts[:2],
            per_chart[:2],
            prior,
            n_folds=2,
            rich_features=False,
            hybrid=False,
        )
        rep_explicit = eval_selection_ensemble.evaluate_oof_meta_router(
            charts[:2],
            per_chart[:2],
            prior,
            n_folds=2,
            rich_features=False,
            hybrid=False,
            slsqp_prior=False,
            bias_l2_reg=0.0,
            hierarchical_families=False,
            hier_blend=1.0,
        )
        self.assertAlmostEqual(
            rep_legacy["micro"]["loss"], rep_explicit["micro"]["loss"], delta=1e-7
        )
        self.assertAlmostEqual(
            rep_legacy["micro"]["top1_acc"],
            rep_explicit["micro"]["top1_acc"],
            delta=1e-7,
        )

        # 2) SLSQP prior + bias L2 beats uniform prior under heavy W regularization,
        # and hierarchical family routing beats unregularized flat O(M^2) routing.
        rep_unif_heavy = eval_selection_ensemble.evaluate_oof_meta_router(
            charts,
            per_chart,
            prior,
            n_folds=2,
            l2_reg=5.0,
            rich_features=False,
            slsqp_prior=False,
            bias_l2_reg=2.0,
        )
        rep_slsqp_heavy = eval_selection_ensemble.evaluate_oof_meta_router(
            charts,
            per_chart,
            prior,
            n_folds=2,
            l2_reg=5.0,
            rich_features=False,
            slsqp_prior=True,
            bias_l2_reg=2.0,
        )
        self.assertLess(
            rep_slsqp_heavy["micro"]["loss"], rep_unif_heavy["micro"]["loss"] - 0.3
        )

        rep_flat_overfit = eval_selection_ensemble.evaluate_oof_meta_router(
            charts,
            per_chart,
            prior,
            n_folds=2,
            l2_reg=1e-5,
            rich_features=True,
            hybrid=False,
        )
        rep_hier = eval_selection_ensemble.evaluate_oof_meta_router(
            charts,
            per_chart,
            prior,
            n_folds=2,
            l2_reg=0.02,
            rich_features=True,
            hybrid=True,
            model_families=model_families,
            slsqp_prior=True,
            bias_l2_reg=0.10,
            hierarchical_families=True,
            hier_blend=1.0,
        )
        self.assertTrue(rep_hier["slsqp_prior"])
        self.assertAlmostEqual(rep_hier["bias_l2_reg"], 0.10)
        self.assertTrue(rep_hier["hierarchical_families"])
        self.assertEqual(rep_hier["family_names"], ["ddcl_lstm", "itgpt_transformer"])
        self.assertLess(
            rep_hier["micro"]["loss"], rep_flat_overfit["micro"]["loss"] - 0.1
        )

        # Verify convex intra-family weights (non-negative, sum == 1.0) in every fold.
        self.assertEqual(len(rep_hier["fold_family_weights"]), 2)
        for fold_map in rep_hier["fold_family_weights"]:
            for w_vec in fold_map.values():
                self.assertTrue(all(w >= 0.0 for w in w_vec))
                self.assertAlmostEqual(sum(w_vec), 1.0, delta=1e-4)
            # Strong specialist (index 2) must dominate noisy distractors in each family.
            self.assertGreater(fold_map["ddcl_lstm"][2], 0.80)
            self.assertGreater(fold_map["itgpt_transformer"][2], 0.80)

        # Blended hier_blend=0.5 also works cleanly.
        rep_blend = eval_selection_ensemble.evaluate_oof_meta_router(
            charts,
            per_chart,
            prior,
            n_folds=2,
            l2_reg=0.05,
            rich_features=True,
            hybrid=True,
            model_families=model_families,
            slsqp_prior=True,
            bias_l2_reg=0.10,
            hierarchical_families=True,
            hier_blend=0.5,
        )
        self.assertAlmostEqual(rep_blend["hier_blend"], 0.5)
        self.assertLess(
            rep_blend["micro"]["loss"], rep_flat_overfit["micro"]["loss"] - 0.05
        )

        # 3) Strict fold-local SLSQP isolation & <= 1e-6 prefix causality on fold 0.
        tr_idx = [1, 2]
        va_idx = [0, 3]
        uncal_orig = [
            [eval_selection_ensemble._logits_to_probs(a) for a in ms]
            for ms in per_chart
        ]
        fam_names = ["ddcl_lstm", "itgpt_transformer"]
        fam_groups = [[0, 1, 2], [3, 4, 5]]
        fl_o, fp_o, ff_o, fbias_o, wf_o = (
            eval_selection_ensemble._build_hierarchical_family_fold_inputs(
                ref_charts=charts,
                f_charts=charts,
                per_chart_model_logits=per_chart,
                chart_uncal_probs=uncal_orig,
                tr_idx=tr_idx,
                va_idx=va_idx,
                fam_names=fam_names,
                fam_groups=fam_groups,
                prior_weights=prior,
                collapse_mode="probs",
                rich_features=True,
                dataset_config=None,
            )
        )
        va_orig, *_ = eval_selection_ensemble._eval_single_oof_fold(
            ref_charts=charts,
            per_chart_model_logits=fl_o,
            chart_uncal_probs=fp_o,
            chart_feats=ff_o,
            tr_idx=tr_idx,
            va_idx=va_idx,
            prior_bias=fbias_o,
            l2_reg=0.05,
            bias_l2_reg=0.10,
            slsqp_prior=True,
            blend_mode="probs",
            rich_features=True,
            temp_scale=False,
            hybrid=True,
            mlp=False,
            mlp_hidden_dim=32,
            mlp_dropout=0.25,
            mlp_residual_scale=None,
            seed=42,
            note_kind=False,
            eff_prob_alpha=0.0,
            oof_temperature=False,
        )

        t_cut = 6
        charts_mut = list(charts)
        ch0 = charts[0]
        codes_mut = ch0.arrow_codes.copy()
        codes_mut[t_cut + 1 :] = 0
        charts_mut[0] = datasets.SelectionChart(
            song_key=ch0.song_key,
            difficulty=ch0.difficulty,
            meter=ch0.meter,
            bpm=ch0.bpm,
            density=ch0.density,
            times_sec=ch0.times_sec,
            beats=ch0.beats,
            arrow_codes=codes_mut,
            delta_beat_prev=ch0.delta_beat_prev,
            delta_beat_next=ch0.delta_beat_next,
            beat_phase=ch0.beat_phase,
            hold_states=hold_state.compute_causal_hold_states(codes_mut),
            audio_path="",
            panel_recency=ch0.panel_recency,
            foot_stance=ch0.foot_stance,
        )
        pc_mut = [[m.copy() for m in ms] for ms in per_chart]
        for m in pc_mut[0]:
            m[t_cut + 1 :] += 4.0
        uncal_mut = [
            [eval_selection_ensemble._logits_to_probs(a) for a in ms] for ms in pc_mut
        ]
        fl_m, fp_m, ff_m, fbias_m, wf_m = (
            eval_selection_ensemble._build_hierarchical_family_fold_inputs(
                ref_charts=charts_mut,
                f_charts=charts_mut,
                per_chart_model_logits=pc_mut,
                chart_uncal_probs=uncal_mut,
                tr_idx=tr_idx,
                va_idx=va_idx,
                fam_names=fam_names,
                fam_groups=fam_groups,
                prior_weights=prior,
                collapse_mode="probs",
                rich_features=True,
                dataset_config=None,
            )
        )
        self.assertEqual(wf_m, wf_o)
        va_mut, *_ = eval_selection_ensemble._eval_single_oof_fold(
            ref_charts=charts_mut,
            per_chart_model_logits=fl_m,
            chart_uncal_probs=fp_m,
            chart_feats=ff_m,
            tr_idx=tr_idx,
            va_idx=va_idx,
            prior_bias=fbias_m,
            l2_reg=0.05,
            bias_l2_reg=0.10,
            slsqp_prior=True,
            blend_mode="probs",
            rich_features=True,
            temp_scale=False,
            hybrid=True,
            mlp=False,
            mlp_hidden_dim=32,
            mlp_dropout=0.25,
            mlp_residual_scale=None,
            seed=42,
            note_kind=False,
            eff_prob_alpha=0.0,
            oof_temperature=False,
        )
        np.testing.assert_allclose(
            va_mut[0][: t_cut + 1], va_orig[0][: t_cut + 1], atol=1e-6
        )

        # 4) Validation guards & CLI end-to-end verification.
        with self.assertRaises(ValueError):
            eval_selection_ensemble.evaluate_oof_meta_router(
                charts, per_chart, prior, bias_l2_reg=-0.1
            )
        with self.assertRaises(ValueError):
            eval_selection_ensemble.evaluate_oof_meta_router(
                charts, per_chart, prior, hier_blend=1.5
            )
        with self.assertRaises(ValueError):
            eval_selection_ensemble.evaluate_oof_meta_router(
                charts,
                per_chart,
                prior,
                hierarchical_families=True,
                model_families=None,
            )

        with tempfile.TemporaryDirectory() as tmp:
            out_json = pathlib.Path(tmp) / "pr20_cli.json"
            rc = eval_selection_ensemble.main(
                [
                    "--checkpoints",
                    str(self._ckpt_paths[0]),
                    str(self._ckpt_paths[1]),
                    "--logits_cache_dir",
                    str(self._logits_cache_dir),
                    "--split",
                    "val",
                    "--device",
                    "cpu",
                    "--skip_freerun",
                    "--oof_meta_router",
                    "--meta_router_l2",
                    "0.05",
                    "--meta_router_slsqp_prior",
                    "--meta_router_bias_l2",
                    "0.1",
                    "--meta_router_hierarchical_families",
                    "--meta_router_hier_blend",
                    "0.75",
                    "--meta_router_folds",
                    "2",
                    "--output_json",
                    str(out_json),
                ]
            )
            self.assertEqual(rc, 0)
            rep_cli = json.loads(out_json.read_text(encoding="utf-8"))
            omr = rep_cli["oof_meta_router"]
            self.assertTrue(omr["slsqp_prior"])
            self.assertAlmostEqual(omr["bias_l2_reg"], 0.1)
            self.assertAlmostEqual(omr["hier_blend"], 0.75)
            # Dummy helper uses two ddcl_convlstm checkpoints (1 unique family -> safe fallback).
            self.assertFalse(omr["hierarchical_families"])

    def test_pr28_cand_weighted_family_feats_and_mlp_hidden(self) -> None:
        """Verify PR #28 fold-local SLSQP family features, zero leakage, and --cand_mlp_hidden."""
        parser = eval_selection_ensemble._build_parser()
        default_args = parser.parse_args(["--checkpoints", "a.pt"])
        self.assertFalse(default_args.cand_weighted_family_feats)
        self.assertEqual(default_args.top16_cand_mlp_hidden, 32)
        alias_args = parser.parse_args(
            [
                "--checkpoints",
                "a.pt",
                "--cand_weighted_family_feats",
                "--top16_cand_mlp_hidden",
                "64",
            ]
        )
        self.assertTrue(alias_args.cand_weighted_family_feats)
        self.assertEqual(alias_args.top16_cand_mlp_hidden, 64)

        rng = np.random.default_rng(2801)
        charts = [
            _make_valid_hold_chart(f"pr28_song_{i}", 10, seed=700 + i) for i in range(3)
        ]
        model_families = ["ddcl", "ddcl", "ddcl", "ddcl", "itgpt", "itgpt"]
        per_chart: list[list[np.ndarray]] = []
        base_logits: list[np.ndarray] = []
        for ch in charts:
            n = ch.n_steps
            good_ddcl = rng.normal(0.0, 0.25, (n, 256)).astype(np.float32)
            good_itgpt = rng.normal(0.0, 0.25, (n, 256)).astype(np.float32)
            good_ddcl[np.arange(n), ch.arrow_codes] += 2.6
            good_itgpt[np.arange(n), ch.arrow_codes] += 2.4
            weak_models = [
                rng.normal(0.0, 0.6, (n, 256)).astype(np.float32) for _ in range(4)
            ]
            # Put strong ddcl at slot 0, 3 noisy ddcl models at slots 1..3,
            # strong itgpt at slot 4, weak itgpt at slot 5.
            m_list = [
                good_ddcl,
                weak_models[0],
                weak_models[1],
                weak_models[2],
                good_itgpt,
                weak_models[3],
            ]
            per_chart.append(m_list)
            base_logits.append(
                eval_selection_ensemble.blend_logits(
                    m_list,
                    np.asarray([0.45, 0.02, 0.02, 0.02, 0.45, 0.04], dtype=np.float32),
                    mode="probs",
                )
            )

        # 1) Exact parity (atol=1e-7) when flags are at defaults.
        legacy_out = eval_selection_ensemble._apply_oof_top16_cand_stacker(
            charts[:2],
            base_logits[:2],
            per_chart[:2],
            mode="blend",
            n_folds=2,
            cand_v3=True,
            model_families=model_families,
            seed=42,
        )
        explicit_default = eval_selection_ensemble._apply_oof_top16_cand_stacker(
            charts[:2],
            base_logits[:2],
            per_chart[:2],
            mode="blend",
            n_folds=2,
            cand_v3=True,
            cand_weighted_family_feats=False,
            model_families=model_families,
            cand_mlp_hidden=32,
            seed=42,
        )
        for arr_a, arr_b in zip(legacy_out, explicit_default, strict=True):
            np.testing.assert_allclose(arr_a, arr_b, atol=1e-7)

        # 2) Fold-local SLSQP weighting suppresses weak within-family models cleanly.
        weighted_out = eval_selection_ensemble._apply_oof_top16_cand_stacker(
            charts,
            base_logits,
            per_chart,
            mode="blend_hgb",
            n_folds=3,
            apply_valid_action_mask=True,
            cand_v3=True,
            cand_weighted_family_feats=True,
            model_families=model_families,
            cand_mlp_hidden=64,
            cand_mlp_epochs=1,
            cand_mlp_cosine=True,
            cand_hgb_mode="sqrth_cal",
            cand_hgb_n_rounds=1,
            cand_hgb_max_iter=2,
            seed=42,
        )
        unweighted_out = eval_selection_ensemble._apply_oof_top16_cand_stacker(
            charts,
            base_logits,
            per_chart,
            mode="blend_hgb",
            n_folds=3,
            apply_valid_action_mask=True,
            cand_v3=True,
            cand_weighted_family_feats=False,
            model_families=model_families,
            cand_mlp_hidden=64,
            cand_mlp_epochs=1,
            cand_mlp_cosine=True,
            cand_hgb_mode="sqrth_cal",
            cand_hgb_n_rounds=1,
            cand_hgb_max_iter=2,
            seed=42,
        )
        for arr in weighted_out:
            self.assertTrue(np.all(np.isfinite(arr)))
        max_delta = max(
            float(np.max(np.abs(w - u)))
            for w, u in zip(weighted_out, unweighted_out, strict=True)
        )
        self.assertGreater(max_delta, 1e-3)
        base_rep = eval_selection_ensemble._score_chart_logits_sequence(
            charts, base_logits
        )
        w_rep = eval_selection_ensemble._score_chart_logits_sequence(
            charts, weighted_out
        )
        self.assertLess(w_rep["micro"]["loss"], base_rep["micro"]["loss"])

        # 3) Zero OOF leakage & strict prefix causality: mutating song 0 future
        # steps (> t_cut) leaves fold-0 predictions for song 0[:t_cut+1] identical.
        t_cut = 5
        charts_mut = list(charts)
        ch0 = charts[0]
        codes_mut = ch0.arrow_codes.copy()
        codes_mut[t_cut + 1 :] = 0
        charts_mut[0] = datasets.SelectionChart(
            song_key=ch0.song_key,
            difficulty=ch0.difficulty,
            meter=ch0.meter,
            bpm=ch0.bpm,
            density=ch0.density,
            times_sec=ch0.times_sec,
            beats=ch0.beats,
            arrow_codes=codes_mut,
            delta_beat_prev=ch0.delta_beat_prev,
            delta_beat_next=ch0.delta_beat_next,
            beat_phase=ch0.beat_phase,
            hold_states=hold_state.compute_causal_hold_states(codes_mut),
            audio_path="",
            panel_recency=ch0.panel_recency,
            foot_stance=ch0.foot_stance,
        )
        bl_mut = [arr.copy() for arr in base_logits]
        bl_mut[0][t_cut + 1 :] += 4.0
        pc_mut = [[m.copy() for m in ms] for ms in per_chart]
        for m in pc_mut[0]:
            m[t_cut + 1 :] += 4.0
        w_mut = eval_selection_ensemble._apply_oof_top16_cand_stacker(
            charts_mut,
            bl_mut,
            pc_mut,
            mode="blend_hgb",
            n_folds=3,
            apply_valid_action_mask=True,
            cand_v3=True,
            cand_weighted_family_feats=True,
            model_families=model_families,
            cand_mlp_hidden=64,
            cand_mlp_epochs=1,
            cand_mlp_cosine=True,
            cand_hgb_mode="sqrth_cal",
            cand_hgb_n_rounds=1,
            cand_hgb_max_iter=2,
            seed=42,
        )
        np.testing.assert_allclose(
            w_mut[0][: t_cut + 1], weighted_out[0][: t_cut + 1], atol=1e-6
        )

        # 4) End-to-end CLI verification with --cand_weighted_family_feats + --cand_mlp_hidden.
        with tempfile.TemporaryDirectory() as tmp:
            out_json = pathlib.Path(tmp) / "pr28_cli.json"
            fast_cal_hgb = functools.partial(
                eval_selection_ensemble._fit_single_cal_hgb_oof,
                n_rounds=1,
                max_iter=2,
            )
            with mock.patch.object(
                eval_selection_ensemble,
                "_fit_single_cal_hgb_oof",
                fast_cal_hgb,
            ):
                rc = eval_selection_ensemble.main(
                    [
                        "--checkpoints",
                        str(self._ckpt_paths[0]),
                        str(self._ckpt_paths[1]),
                        "--logits_cache_dir",
                        str(self._logits_cache_dir),
                        "--split",
                        "val",
                        "--device",
                        "cpu",
                        "--skip_freerun",
                        "--oof_meta_router",
                        "--apply_valid_action_mask",
                        "--top16_cand_stacker",
                        "blend_hgb",
                        "--top16_cand_v3",
                        "--cand_weighted_family_feats",
                        "--top16_cand_mlp_hidden",
                        "64",
                        "--top16_cand_mlp_epochs",
                        "1",
                        "--top16_cand_mlp_cosine",
                        "--top16_cand_hgb_mode",
                        "dual_cal",
                        "--meta_router_folds",
                        "2",
                        "--output_json",
                        str(out_json),
                    ]
                )
            self.assertEqual(rc, 0)
            rep_cli = json.loads(out_json.read_text(encoding="utf-8"))
            omr = rep_cli["oof_meta_router"]
            self.assertTrue(omr["cand_weighted_family_feats"])
            self.assertEqual(omr["top16_cand_mlp_hidden"], 64)


if __name__ == "__main__":
    unittest.main()
