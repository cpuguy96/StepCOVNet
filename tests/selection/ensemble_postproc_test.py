"""Unit tests for PR #13 ensemble post-processing, kNN cache, and OOF temperature."""

from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

import numpy as np

from scripts import eval_selection_ensemble
from stepcovnet.selection import constants, datasets, hold_state
from tests.selection._ensemble_postproc_helpers import (
    _make_valid_hold_chart,
    setup_oof_ensemble_env,
)
from tests.selection.meta_router_mlp_test import (
    _make_synthetic_chart,
)


class EnsemblePostprocTest(unittest.TestCase):
    """Unit tests for PR #13 ensemble post-processing, kNN cache, and OOF temperature."""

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

    def test_defaults_bit_exact_unchanged(self) -> None:
        """Default post-proc flags leave ensemble and meta-router bit-exact."""
        ckpt_paths = self._ckpt_paths
        rep_default = eval_selection_ensemble.evaluate_selection_ensemble(
            ckpt_paths,
            weights=[0.5, 0.5],
            blend_mode="probs",
            split="val",
            device="cpu",
            include_freerun=False,
            logits_cache_dir=self._logits_cache_dir,
        )
        rep_explicit = eval_selection_ensemble.evaluate_selection_ensemble(
            ckpt_paths,
            weights=[0.5, 0.5],
            blend_mode="probs",
            split="val",
            device="cpu",
            include_freerun=False,
            logits_cache_dir=self._logits_cache_dir,
            meta_router_note_kind=False,
            meta_router_cal_prob=False,
            meta_router_prob_temp_alpha=0.0,
            apply_valid_action_mask=False,
            knn_cache_lam=0.0,
            oof_temperature=False,
            oof_causal_song_cal=False,
            top16_cand_stacker="none",
            top16_cand_v3=False,
        )
        self.assertEqual(rep_default["eval"]["micro"], rep_explicit["eval"]["micro"])
        self.assertNotIn("causal_song_cal", rep_default["eval"])

        charts = [_make_synthetic_chart(f"song_{i}", 12, seed=i + 1) for i in range(2)]
        rng = np.random.default_rng(5)
        per_chart = [
            [
                rng.normal(size=(c.n_steps, constants.N_ARROW_CLASSES)).astype(
                    np.float32
                )
                for _ in range(2)
            ]
            for c in charts
        ]
        for mode in ("probs", "logits"):
            rep_a = eval_selection_ensemble.evaluate_oof_meta_router(
                charts, per_chart, [0.5, 0.5], n_folds=2, blend_mode=mode
            )
            rep_b = eval_selection_ensemble.evaluate_oof_meta_router(
                charts,
                per_chart,
                [0.5, 0.5],
                n_folds=2,
                blend_mode=mode,
                note_kind=False,
                cal_prob=False,
                prob_temp_alpha=0.0,
                apply_valid_action_mask=False,
                knn_cache_lam=0.0,
                oof_temperature=False,
                oof_causal_song_cal=False,
                top16_cand_stacker="none",
                top16_cand_v3=False,
            )
            self.assertEqual(rep_a["micro"], rep_b["micro"])

    def test_apply_valid_action_mask_zeroes_illegal_mass_and_causal(self) -> None:
        """Masking removes illegal hold mass cleanly and preserves prefix causality."""
        ch = _make_valid_hold_chart("hold_song", 24, seed=19)
        rng = np.random.default_rng(77)
        logits = rng.normal(scale=0.5, size=(ch.n_steps, constants.N_ARROW_CLASSES))
        # Put high mass on hold-illegal transitions (e.g. step=3 release when free, step=1 tap while holding).
        for t in range(ch.n_steps):
            legal = hold_state.valid_action_mask(
                ch.hold_states[t], is_last_step=(t == ch.n_steps - 1)
            )
            logits[t, ~legal] += 4.0
            logits[t, ch.arrow_codes[t]] += 2.0
        logits = logits.astype(np.float32)

        raw_score = eval_selection_ensemble._score_chart_logits_sequence([ch], [logits])
        masked_list = eval_selection_ensemble._postproc_chart_logits_sequence(
            [ch], [logits], apply_valid_action_mask=True
        )
        masked_logits = masked_list[0]
        masked_score = eval_selection_ensemble._score_chart_logits_sequence(
            [ch], [masked_logits]
        )

        # Illegal classes must hold near-zero probability mass and NLL must improve.
        masked_probs = eval_selection_ensemble._logits_to_probs(masked_logits)
        for t in range(ch.n_steps):
            legal = hold_state.valid_action_mask(
                ch.hold_states[t], is_last_step=(t == ch.n_steps - 1)
            )
            self.assertLess(float(masked_probs[t, ~legal].sum()), 1e-8)
        self.assertLess(masked_score["micro"]["loss"], raw_score["micro"]["loss"])

        # Prefix causality check: mutating steps > t_cut leaves steps <= t_cut exact.
        t_cut = 10
        logits_mut = logits.copy()
        logits_mut[t_cut + 1 :] = rng.normal(
            size=(ch.n_steps - t_cut - 1, constants.N_ARROW_CLASSES)
        ).astype(np.float32)
        codes_mut = ch.arrow_codes.copy()
        codes_mut[t_cut + 1 :] = 1
        ch_mut = _make_valid_hold_chart("hold_song", 24, seed=19)
        ch_mut = eval_selection_ensemble.datasets.SelectionChart(
            song_key=ch.song_key,
            difficulty=ch.difficulty,
            meter=ch.meter,
            bpm=ch.bpm,
            density=ch.density,
            times_sec=ch.times_sec,
            beats=ch.beats,
            arrow_codes=codes_mut,
            delta_beat_prev=ch.delta_beat_prev,
            delta_beat_next=ch.delta_beat_next,
            beat_phase=ch.beat_phase,
            hold_states=hold_state.compute_causal_hold_states(codes_mut),
            audio_path="",
            panel_recency=ch.panel_recency,
            foot_stance=ch.foot_stance,
        )
        masked_mut = eval_selection_ensemble._postproc_chart_logits_sequence(
            [ch_mut], [logits_mut], apply_valid_action_mask=True
        )[0]
        np.testing.assert_allclose(
            masked_mut[: t_cut + 1], masked_logits[: t_cut + 1], atol=1e-6
        )

    def test_meta_router_note_kind_specializes_and_lowers_oof_nll(self) -> None:
        """5-way Note-Kind gate routes single taps vs jumps/holds to specialist models."""
        charts: list[datasets.SelectionChart] = []
        per_chart: list[list[np.ndarray]] = []
        single_pool = [1, 4, 16, 64]
        for s_idx in range(4):
            ch = _make_valid_hold_chart(f"nk_song_{s_idx}", 16, seed=100 + s_idx)
            charts.append(ch)
            n = ch.n_steps
            m0 = np.full((n, constants.N_ARROW_CLASSES), -2.0, dtype=np.float32)
            m1 = np.full((n, constants.N_ARROW_CLASSES), -2.0, dtype=np.float32)
            for t in range(n):
                tgt = int(ch.arrow_codes[t])
                is_single = int(constants.ARROW_TO_NOTE_KIND[tgt]) == 0
                if is_single:
                    alt_s = single_pool[(single_pool.index(tgt) + 1) % len(single_pool)]
                    m0[t, tgt] = 4.0
                    m1[t, alt_s] = 4.0
                else:
                    # Both models see hold/jump mass, but m1 predicts exact hold/jump target.
                    alt_nk = 8 if tgt != 8 else 128
                    m1[t, tgt] = 4.0
                    m0[t, alt_nk] = 4.0
            per_chart.append([m0, m1])

        for hybrid, blend_mode in (
            (False, "probs"),
            (True, "logits"),
        ):
            rep_base = eval_selection_ensemble.evaluate_oof_meta_router(
                charts,
                per_chart,
                [0.5, 0.5],
                n_folds=2,
                l2_reg=0.005,
                blend_mode=blend_mode,
                hybrid=hybrid,
                note_kind=False,
            )
            rep_nk = eval_selection_ensemble.evaluate_oof_meta_router(
                charts,
                per_chart,
                [0.5, 0.5],
                n_folds=2,
                l2_reg=0.005,
                blend_mode=blend_mode,
                hybrid=hybrid,
                note_kind=True,
            )
            self.assertTrue(rep_nk["note_kind"])
            self.assertLess(
                rep_nk["micro"]["loss"],
                rep_base["micro"]["loss"] - 0.1,
                f"Expected note_kind gain in hybrid={hybrid}, blend_mode={blend_mode}",
            )
            self.assertGreater(
                rep_nk["micro"]["top1_acc"],
                rep_base["micro"]["top1_acc"] + 0.1,
            )

    def test_top16_cand_stacker_lin_and_mlp_causality_and_oof_gain(self) -> None:
        """Top-16 candidate stacker (lin & mlp) improves OOF NLL cleanly & causally."""
        rng = np.random.default_rng(123)
        charts: list[datasets.SelectionChart] = []
        base_logits: list[np.ndarray] = []
        per_chart: list[list[np.ndarray]] = []
        for s_idx in range(4):
            ch = _make_valid_hold_chart(f"cand_song_{s_idx}", 20, seed=200 + s_idx)
            charts.append(ch)
            n = ch.n_steps
            b_l = rng.normal(scale=0.1, size=(n, constants.N_ARROW_CLASSES)).astype(
                np.float32
            )
            m0 = b_l.copy()
            m1 = b_l.copy()
            for t in range(n):
                tgt = int(ch.arrow_codes[t])
                decoy = 1 if tgt != 1 else 4
                # Base slightly prefers wrong decoy unless candidate residual sees m1 - base!
                b_l[t, decoy] += 2.2
                b_l[t, tgt] += 1.6
                m0[t, decoy] += 2.6
                m1[t, tgt] += 3.5
            base_logits.append(b_l)
            per_chart.append([m0, m1])

        none_out = eval_selection_ensemble._apply_oof_top16_cand_stacker(
            charts, base_logits, per_chart, mode="none"
        )
        for a, b in zip(none_out, base_logits, strict=True):
            np.testing.assert_array_equal(a, b)

        base_score = eval_selection_ensemble._score_chart_logits_sequence(
            charts, base_logits
        )
        for mode in ("lin", "mlp", "blend"):
            stacked = eval_selection_ensemble._apply_oof_top16_cand_stacker(
                charts,
                base_logits,
                per_chart,
                mode=mode,
                n_folds=2,
                apply_valid_action_mask=True,
                cand_mlp_epochs=4,
                seed=19,
            )
            stacked_score = eval_selection_ensemble._score_chart_logits_sequence(
                charts, stacked
            )
            self.assertLess(
                stacked_score["micro"]["loss"],
                base_score["micro"]["loss"] - 0.5,
                f"top16_cand_stacker={mode} did not cut OOF loss",
            )
            self.assertGreater(
                stacked_score["micro"]["top1_acc"],
                base_score["micro"]["top1_acc"] + 0.3,
            )

        # Evaluate via evaluate_oof_meta_router integration (CLI below exercises blend).
        rep_mr = eval_selection_ensemble.evaluate_oof_meta_router(
            charts,
            per_chart,
            [0.5, 0.5],
            n_folds=2,
            apply_valid_action_mask=True,
            top16_cand_stacker="lin",
        )
        self.assertEqual(rep_mr["top16_cand_stacker"], "lin")
        self.assertLess(rep_mr["micro"]["loss"], base_score["micro"]["loss"] - 0.5)

        # Verify v2 feature count (42 for M=2: 20 v1/model + 22 MotifV3+/stance/s2n/kNN)
        # and strict prefix causality: mutating autoregressive targets/logits at > t_cut
        # leaves features at <= t_cut bit-exact.
        t_cut = 10
        x_ref, idx_ref, _, _, _ = eval_selection_ensemble._build_top16_cand_features(
            [charts[0]], [base_logits[0]], [per_chart[0]]
        )
        self.assertEqual(x_ref.shape, (charts[0].n_steps, 16, 42))
        ch0 = charts[0]
        codes_mut = ch0.arrow_codes.copy()
        codes_mut[t_cut + 1 :] = 64
        ch_mut = datasets.SelectionChart(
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
            foot_stance=hold_state.compute_causal_foot_stance(
                codes_mut, ch0.beats, ch0.times_sec
            ),
        )
        bl_mut = base_logits[0].copy()
        bl_mut[t_cut + 1 :] += 3.0
        pc_mut = [arr.copy() for arr in per_chart[0]]
        for arr in pc_mut:
            arr[t_cut + 1 :] -= 2.0
        x_mut, idx_mut, _, _, _ = eval_selection_ensemble._build_top16_cand_features(
            [ch_mut], [bl_mut], [pc_mut]
        )
        np.testing.assert_array_equal(idx_mut[: t_cut + 1], idx_ref[: t_cut + 1])
        np.testing.assert_allclose(x_mut[: t_cut + 1], x_ref[: t_cut + 1], atol=1e-6)

        # CLI smoke check with --top16_cand_stacker blend --apply_valid_action_mask.
        with tempfile.TemporaryDirectory() as tmp:
            out_json = pathlib.Path(tmp) / "cand_blend_cli.json"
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
                    "--apply_valid_action_mask",
                    "--oof_meta_router",
                    "--top16_cand_stacker",
                    "blend",
                    "--top16_cand_mlp_epochs",
                    "3",
                    "--meta_router_folds",
                    "2",
                    "--output_json",
                    str(out_json),
                ]
            )
            self.assertEqual(rc, 0)
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertIn("eval", rep)
            self.assertEqual(rep["oof_meta_router"]["top16_cand_stacker"], "blend")

    def test_knn_cache_lam_strict_prefix_causality_and_boost(self) -> None:
        """Causal kNN retrieval ignores steps > t and reinforces repeated prior steps."""
        ch = _make_valid_hold_chart("knn_song", 24, seed=55)
        n = ch.n_steps
        rng = np.random.default_rng(12)
        logits = rng.normal(scale=0.1, size=(n, constants.N_ARROW_CLASSES)).astype(
            np.float32
        )

        out = eval_selection_ensemble._postproc_chart_logits_sequence(
            [ch], [logits], knn_cache_lam=0.25, knn_k=8, knn_temp=0.05
        )[0]

        # Perturb all autoregressive future fields (> t_cut) while keeping
        # Stage-1 non-autoregressive placement fields fixed.
        t_cut = 8
        codes_mut = ch.arrow_codes.copy()
        codes_mut[t_cut + 1 :] = 16
        ch_mut = datasets.SelectionChart(
            song_key=ch.song_key,
            difficulty=ch.difficulty,
            meter=ch.meter,
            bpm=ch.bpm,
            density=ch.density,
            times_sec=ch.times_sec,
            beats=ch.beats,
            arrow_codes=codes_mut,
            delta_beat_prev=ch.delta_beat_prev,
            delta_beat_next=ch.delta_beat_next,
            beat_phase=ch.beat_phase,
            hold_states=hold_state.compute_causal_hold_states(codes_mut),
            audio_path="",
            panel_recency=ch.panel_recency,
            foot_stance=hold_state.compute_causal_foot_stance(
                codes_mut, ch.beats, ch.times_sec
            ),
        )
        logits_mut = logits.copy()
        logits_mut[t_cut + 1 :] += 5.0
        out_mut = eval_selection_ensemble._postproc_chart_logits_sequence(
            [ch_mut], [logits_mut], knn_cache_lam=0.25, knn_k=8, knn_temp=0.05
        )[0]
        np.testing.assert_allclose(out_mut[: t_cut + 1], out[: t_cut + 1], atol=1e-6)

        # Also check CLI end-to-end with knn_cache_lam + apply_valid_action_mask.
        with tempfile.TemporaryDirectory() as tmp:
            out_json = pathlib.Path(tmp) / "postproc_cli.json"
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
                    "--apply_valid_action_mask",
                    "--knn_cache_lam",
                    "0.05",
                    "--knn_k",
                    "8",
                    "--knn_temp",
                    "0.05",
                    "--output_json",
                    str(out_json),
                ]
            )
            self.assertEqual(rc, 0)
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertIn("eval", rep)

    def test_oof_temperature_reduces_overconfident_nll(self) -> None:
        """OOF scalar temperature scaling cuts NLL on overconfident synthetic logits."""
        rng = np.random.default_rng(91)
        charts = [
            _make_valid_hold_chart(f"cal_song_{i}", 30, seed=20 + i) for i in range(5)
        ]
        per_chart: list[list[np.ndarray]] = []
        raw_blended: list[np.ndarray] = []
        for ch in charts:
            base = rng.normal(scale=0.5, size=(ch.n_steps, constants.N_ARROW_CLASSES))
            for t in range(ch.n_steps):
                # 75% accurate at base scale 1.0 -> strongly overconfident when multiplied by 5.0.
                tgt = int(ch.arrow_codes[t])
                if t % 4 != 0:
                    base[t, tgt] += 3.0
                else:
                    base[t, (tgt + 1) % constants.N_ARROW_CLASSES] += 3.0
            overconf = (base * 5.0).astype(np.float32)
            raw_blended.append(overconf)
            per_chart.append([overconf, overconf.copy()])

        unscaled_score = eval_selection_ensemble._score_chart_logits_sequence(
            charts, raw_blended
        )
        scaled_list, fold_temps = (
            eval_selection_ensemble._apply_oof_temperature_scaling(
                charts, raw_blended, n_folds=5
            )
        )
        scaled_score = eval_selection_ensemble._score_chart_logits_sequence(
            charts, scaled_list
        )
        self.assertTrue(all(t_val > 1.5 for t_val in fold_temps))
        self.assertLess(
            scaled_score["micro"]["loss"],
            unscaled_score["micro"]["loss"] - 0.5,
        )

        # Verify evaluate_oof_meta_router(..., oof_temperature=True) also calibrates cleanly.
        rep_uncal = eval_selection_ensemble.evaluate_oof_meta_router(
            charts,
            per_chart,
            [0.5, 0.5],
            n_folds=3,
            blend_mode="logits",
            oof_temperature=False,
        )
        rep_cal = eval_selection_ensemble.evaluate_oof_meta_router(
            charts,
            per_chart,
            [0.5, 0.5],
            n_folds=3,
            blend_mode="logits",
            oof_temperature=True,
        )
        self.assertIn("fold_oof_temperatures", rep_cal)
        self.assertLess(rep_cal["micro"]["loss"], rep_uncal["micro"]["loss"] - 0.5)


if __name__ == "__main__":
    unittest.main()
