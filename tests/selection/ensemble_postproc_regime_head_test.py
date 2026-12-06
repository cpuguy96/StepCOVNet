"""Unit tests for PR #28-#30 weighted family features, regime routing, and head blending."""

from __future__ import annotations

import functools
import json
import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np

from scripts import eval_selection_ensemble
from stepcovnet.selection import datasets, hold_state
from tests.selection._ensemble_postproc_helpers import (
    _make_valid_hold_chart,
    setup_oof_ensemble_env,
)


class EnsemblePostprocRegimeHeadTest(unittest.TestCase):
    """Unit tests for PR #28-#30 weighted family features, regime routing, and head blending."""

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

    def test_pr30_regime_feats_and_slsqp_head_blend(self) -> None:
        """Verify PR #30 step-regime scalars, fold-local SLSQP head blend, and parity."""
        parser = eval_selection_ensemble._build_parser()
        default_args = parser.parse_args(["--checkpoints", "a.pt"])
        self.assertFalse(default_args.top16_cand_regime_feats)
        self.assertFalse(default_args.top16_cand_slsqp_heads)
        enabled_args = parser.parse_args(
            [
                "--checkpoints",
                "a.pt",
                "--top16_cand_regime_feats",
                "--top16_cand_slsqp_heads",
            ]
        )
        self.assertTrue(enabled_args.top16_cand_regime_feats)
        self.assertTrue(enabled_args.top16_cand_slsqp_heads)

        rng = np.random.default_rng(3001)
        charts = [
            _make_valid_hold_chart(f"pr30_song_{i}", 12, seed=800 + i) for i in range(3)
        ]
        model_families = ["ddcl", "ddcl", "itgpt", "itgpt"]
        per_chart: list[list[np.ndarray]] = []
        base_logits: list[np.ndarray] = []
        for ch in charts:
            n = ch.n_steps
            m_list: list[np.ndarray] = []
            for m_i in range(4):
                l_m = rng.normal(0.0, 0.35, (n, 256)).astype(np.float32)
                bonus = 2.6 if m_i in (0, 2) else 0.4
                l_m[np.arange(n), ch.arrow_codes] += bonus
                m_list.append(l_m)
            per_chart.append(m_list)
            base_logits.append(
                eval_selection_ensemble.blend_logits(
                    m_list,
                    np.asarray([0.4, 0.1, 0.4, 0.1], dtype=np.float32),
                    mode="probs",
                )
            )

        # 1) Default flags match explicit False within atol=1e-7.
        x_base, _, base_lp_all, _, _ = (
            eval_selection_ensemble._build_top16_cand_features(
                charts,
                base_logits,
                per_chart,
                cand_v3=True,
                model_families=model_families,
            )
        )
        x_reg, _, _, _, _ = eval_selection_ensemble._build_top16_cand_features(
            charts,
            base_logits,
            per_chart,
            cand_v3=True,
            cand_regime_feats=True,
            model_families=model_families,
        )
        self.assertEqual(x_reg.shape[2], x_base.shape[2] + 3)
        np.testing.assert_allclose(x_reg[:, :, :-3], x_base, atol=1e-7)

        # Verify exact values of the 3 step-regime scalars on chart 0.
        n0 = charts[0].n_steps
        p0 = eval_selection_ensemble._logits_to_probs(base_logits[0])
        exp_prog = np.linspace(0.0, 1.0, n0, dtype=np.float32)
        exp_ent = (
            -np.sum(p0 * np.log(np.clip(p0, 1e-12, 1.0)), axis=-1) / np.log(256.0)
        ).astype(np.float32)
        lp0 = np.sort(np.log(np.clip(p0, 1e-9, 1.0)), axis=-1)[:, ::-1]
        exp_margin = (lp0[:, 0] - lp0[:, 1]).astype(np.float32)
        np.testing.assert_allclose(x_reg[:n0, 0, -3], exp_prog, atol=1e-6)
        np.testing.assert_allclose(x_reg[:n0, 3, -2], exp_ent, atol=1e-6)
        np.testing.assert_allclose(x_reg[:n0, 5, -1], exp_margin, atol=1e-6)
        self.assertTrue(
            np.allclose(
                base_lp_all[:n0, charts[0].arrow_codes[0]], lp0[0, 0], atol=10.0
            )
        )

        # Strict prefix causality: mutating future steps (> t_cut) in chart 0 leaves
        # CandV3 + regime features at t <= t_cut identical (atol=1e-6).
        t_cut = 5
        ch0 = charts[0]
        codes_mut = ch0.arrow_codes.copy()
        codes_mut[t_cut + 1 :] = 0
        charts_mut = list(charts)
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
        x_mut, _, _, _, _ = eval_selection_ensemble._build_top16_cand_features(
            charts_mut,
            bl_mut,
            pc_mut,
            cand_v3=True,
            cand_regime_feats=True,
            model_families=model_families,
        )
        np.testing.assert_allclose(x_mut[: t_cut + 1], x_reg[: t_cut + 1], atol=1e-6)

        # 2) Fold-local SLSQP head blending: zero val-fold target leakage & gain.
        gt_arrows = np.concatenate([c.arrow_codes for c in charts])
        fold_of_step = np.concatenate(
            [np.full(c.n_steps, idx, dtype=np.int64) for idx, c in enumerate(charts)]
        )
        n_tot = len(gt_arrows)
        head_good = rng.normal(0.0, 0.2, (n_tot, 256)).astype(np.float32)
        head_good[np.arange(n_tot), gt_arrows] += 3.5
        head_bad = rng.normal(0.0, 0.8, (n_tot, 256)).astype(np.float32)
        blended_heads = eval_selection_ensemble._blend_oof_cand_heads_slsqp(
            [head_good, head_bad], gt_arrows, fold_of_step, 3
        )
        gt_mut_f0 = gt_arrows.copy()
        gt_mut_f0[fold_of_step == 0] = (gt_mut_f0[fold_of_step == 0] + 17) % 256
        blended_mut_f0 = eval_selection_ensemble._blend_oof_cand_heads_slsqp(
            [head_good, head_bad], gt_mut_f0, fold_of_step, 3
        )
        np.testing.assert_allclose(
            blended_mut_f0[fold_of_step == 0],
            blended_heads[fold_of_step == 0],
            atol=1e-7,
        )
        fixed_probs = 0.35 * eval_selection_ensemble._logits_to_probs(
            head_good
        ) + 0.65 * eval_selection_ensemble._logits_to_probs(head_bad)
        fixed_nll = float(
            -np.log(
                np.clip(fixed_probs[np.arange(n_tot), gt_arrows], 1e-12, 1.0)
            ).mean()
        )
        slsqp_probs = eval_selection_ensemble._logits_to_probs(blended_heads)
        slsqp_nll = float(
            -np.log(
                np.clip(slsqp_probs[np.arange(n_tot), gt_arrows], 1e-12, 1.0)
            ).mean()
        )
        self.assertLess(slsqp_nll, fixed_nll - 0.5)

        # 3) Default parity on _apply_oof_top16_cand_stacker + combined blend_hgb upgrade.
        legacy_def = eval_selection_ensemble._apply_oof_top16_cand_stacker(
            charts[:2],
            base_logits[:2],
            per_chart[:2],
            mode="blend_hgb",
            n_folds=2,
            cand_v3=True,
            model_families=model_families,
            cand_mlp_epochs=1,
            cand_hgb_mode="sqrth_cal",
            cand_hgb_n_rounds=1,
            cand_hgb_max_iter=2,
            seed=42,
        )
        explicit_def = eval_selection_ensemble._apply_oof_top16_cand_stacker(
            charts[:2],
            base_logits[:2],
            per_chart[:2],
            mode="blend_hgb",
            n_folds=2,
            cand_v3=True,
            cand_regime_feats=False,
            cand_slsqp_heads=False,
            model_families=model_families,
            cand_mlp_epochs=1,
            cand_hgb_mode="sqrth_cal",
            cand_hgb_n_rounds=1,
            cand_hgb_max_iter=2,
            seed=42,
        )
        for arr_a, arr_b in zip(legacy_def, explicit_def, strict=True):
            np.testing.assert_allclose(arr_a, arr_b, atol=1e-7)

        upgraded = eval_selection_ensemble._apply_oof_top16_cand_stacker(
            charts,
            base_logits,
            per_chart,
            mode="blend_hgb",
            n_folds=3,
            apply_valid_action_mask=True,
            cand_v3=True,
            cand_weighted_family_feats=True,
            cand_regime_feats=True,
            cand_slsqp_heads=True,
            model_families=model_families,
            cand_mlp_hidden=48,
            cand_mlp_epochs=1,
            cand_mlp_cosine=True,
            cand_hgb_mode="dual_cal",
            cand_hgb_n_rounds=1,
            cand_hgb_max_iter=2,
            seed=42,
        )
        for arr in upgraded:
            self.assertTrue(np.all(np.isfinite(arr)))
        base_rep = eval_selection_ensemble._score_chart_logits_sequence(
            charts, base_logits
        )
        up_rep = eval_selection_ensemble._score_chart_logits_sequence(charts, upgraded)
        self.assertLess(up_rep["micro"]["loss"], base_rep["micro"]["loss"])

        # 4) End-to-end CLI verification.
        with tempfile.TemporaryDirectory() as tmp:
            out_json = pathlib.Path(tmp) / "pr30_cli.json"
            fast_single_hgb = functools.partial(
                eval_selection_ensemble._fit_single_cal_hgb_oof,
                n_rounds=1,
                max_iter=2,
            )
            with mock.patch.object(
                eval_selection_ensemble,
                "_fit_single_cal_hgb_oof",
                fast_single_hgb,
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
                        "--top16_cand_regime_feats",
                        "--top16_cand_slsqp_heads",
                        "--top16_cand_mlp_hidden",
                        "48",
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
            self.assertTrue(omr["top16_cand_regime_feats"])
            self.assertTrue(omr["top16_cand_slsqp_heads"])
            self.assertTrue(omr["cand_weighted_family_feats"])
            self.assertEqual(omr["top16_cand_mlp_hidden"], 48)


if __name__ == "__main__":
    unittest.main()
