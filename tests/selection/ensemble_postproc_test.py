"""Unit tests for PR #13 ensemble post-processing & note-kind routing."""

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
from tests.selection.meta_router_mlp_test import (
    _make_synthetic_chart,
    _write_two_dummy_ddcl_checkpoints,
)


def _make_valid_hold_chart(
    song_key: str,
    n_steps: int,
    seed: int,
) -> datasets.SelectionChart:
    """Create a synthetic chart with valid hold lifecycles (2 -> 0 -> 3) and taps."""
    rng = np.random.default_rng(seed)
    times = np.linspace(0.5, 0.5 * n_steps, n_steps, dtype=np.float64)
    beats = times * 2.0
    codes = np.zeros((n_steps,), dtype=np.int64)
    holding = np.zeros((constants.N_PANELS,), dtype=bool)
    taps = np.array([1, 4, 16, 64, 5], dtype=np.int64)
    for t in range(n_steps):
        if t == n_steps - 1:
            # Release all active holds cleanly on final step.
            digits = np.where(holding, 3, 1 if not np.any(holding) else 0)
            if not np.any(digits):
                digits[0] = 1
            code = int(64 * digits[0] + 16 * digits[1] + 4 * digits[2] + digits[3])
        elif np.any(holding):
            digits = np.where(holding, 3, 0)
            code = int(64 * digits[0] + 16 * digits[1] + 4 * digits[2] + digits[3])
        elif t % 5 == 1 and t + 1 < n_steps:
            code = 2  # Panel 3 hold start
        else:
            code = int(rng.choice(taps))
        codes[t] = code
        code_digits = constants.ARROW_TO_DIGITS[code]
        holding = (holding & (code_digits == 0)) | (code_digits == 2)

    dp = np.full((n_steps,), 1.0, dtype=np.float32)
    dp[0] = 0.0
    dn = np.full((n_steps,), 1.0, dtype=np.float32)
    dn[-1] = 0.0
    bp = np.mod(beats, 1.0).astype(np.float32)
    hs = hold_state.compute_causal_hold_states(codes)
    pr = hold_state.compute_causal_panel_recency(codes, beats)
    fs = hold_state.compute_causal_foot_stance(codes, beats, times)
    return datasets.SelectionChart(
        song_key=song_key,
        difficulty="hard",
        meter=8,
        bpm=120.0,
        density=2.0,
        times_sec=times,
        beats=beats,
        arrow_codes=codes,
        delta_beat_prev=dp,
        delta_beat_next=dn,
        beat_phase=bp,
        hold_states=hs,
        audio_path="",
        panel_recency=pr,
        foot_stance=fs,
    )


class EnsemblePostprocTest(unittest.TestCase):
    """Tests for valid_action_mask, note-kind routing, kNN-LM, and OOF temp."""

    _shared_tmp: tempfile.TemporaryDirectory[str]
    _ckpt_root: pathlib.Path
    _ckpt_paths: list[pathlib.Path]
    _logits_cache_dir: pathlib.Path

    @classmethod
    def setUpClass(cls) -> None:
        """Build one shared 2-chart/2-checkpoint fixture for CLI and eval tests."""
        super().setUpClass()
        cls._shared_tmp = tempfile.TemporaryDirectory()
        root, ckpt_paths = _write_two_dummy_ddcl_checkpoints(
            pathlib.Path(cls._shared_tmp.name)
        )
        idx_path = root / "training_index_standard.json"
        idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
        for ent in idx_data["entries"]:
            ent["split"] = "val"
            ent["num_steps"] = 10
            ch_path = root / ent["chart_relpath"]
            pack = json.loads(ch_path.read_text(encoding="utf-8"))
            ch = pack["charts"][0]
            ch["times_sec"] = ch["times_sec"][:10]
            ch["arrow_rows"] = ch["arrow_rows"][:10]
            ch["column_codes"] = ch["column_codes"][:10]
            ch["summary"]["num_steps"] = 10
            ch_path.write_text(json.dumps(pack), encoding="utf-8")
        idx_path.write_text(json.dumps(idx_data), encoding="utf-8")
        cls._ckpt_root = root
        cls._ckpt_paths = ckpt_paths
        cls._logits_cache_dir = root / "logits_cache"
        eval_selection_ensemble.evaluate_selection_ensemble(
            ckpt_paths,
            split="val",
            device="cpu",
            include_freerun=False,
            logits_cache_dir=cls._logits_cache_dir,
            cache_logits_only=True,
        )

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

    def test_meta_router_cal_prob_calibrates_probs_and_hybrid_fold_isolated(
        self,
    ) -> None:
        """--meta_router_cal_prob calibrates per-model probs without val leakage."""
        rng = np.random.default_rng(133)
        charts = [
            _make_valid_hold_chart(f"cp_song_{i}", 16, seed=40 + i) for i in range(4)
        ]
        per_chart: list[list[np.ndarray]] = []
        for ch in charts:
            z0 = rng.normal(scale=0.3, size=(ch.n_steps, constants.N_ARROW_CLASSES))
            z1 = rng.normal(scale=0.3, size=(ch.n_steps, constants.N_ARROW_CLASSES))
            for t in range(ch.n_steps):
                tgt = int(ch.arrow_codes[t])
                decoy_a = (tgt + 1) % constants.N_ARROW_CLASSES
                decoy_b = (tgt + 2) % constants.N_ARROW_CLASSES
                # Complementary specialists (favor arithmetic prob over geometric logp)
                # plus shared 10% overconfident errors (favor T_m calibration).
                if t % 10 == 0:
                    z0[t, decoy_a] += 3.0
                    z1[t, decoy_a] += 3.0
                elif t % 2 == 0:
                    z0[t, tgt] += 3.0
                    z1[t, decoy_b] += 3.0
                else:
                    z0[t, decoy_b] += 3.0
                    z1[t, tgt] += 3.0
            per_chart.append(
                [(z0 * 5.0).astype(np.float32), (z1 * 5.0).astype(np.float32)]
            )

        rep_probs_on: dict[str, object] | None = None
        rep_hybrid_on: dict[str, object] | None = None
        for use_hybrid in (False, True):
            rep_off = eval_selection_ensemble.evaluate_oof_meta_router(
                charts,
                per_chart,
                [0.5, 0.5],
                n_folds=2,
                blend_mode="probs",
                hybrid=use_hybrid,
                cal_prob=False,
            )
            rep_on = eval_selection_ensemble.evaluate_oof_meta_router(
                charts,
                per_chart,
                [0.5, 0.5],
                n_folds=2,
                blend_mode="probs",
                hybrid=use_hybrid,
                cal_prob=True,
            )
            if use_hybrid:
                rep_hybrid_on = rep_on
            else:
                rep_probs_on = rep_on
            self.assertFalse(rep_off["cal_prob"])
            self.assertEqual(rep_off["prob_temp_alpha"], 0.0)
            self.assertTrue(rep_on["cal_prob"])
            self.assertEqual(rep_on["prob_temp_alpha"], 1.0)
            self.assertIn("fold_temperatures", rep_on)
            self.assertTrue(all(t_m[0] > 1.5 for t_m in rep_on["fold_temperatures"]))
            min_gain = 0.01 if use_hybrid else 0.15
            self.assertLess(
                rep_on["micro"]["loss"], rep_off["micro"]["loss"] - min_gain
            )

        assert rep_probs_on is not None and rep_hybrid_on is not None
        # Fractional damping prob_temp_alpha=0.4 yields damped T_eff strictly
        # between 1.0 (uncalibrated) and full T_m^* (alpha=1.0) in probs mode.
        rep_half = eval_selection_ensemble.evaluate_oof_meta_router(
            charts,
            per_chart,
            [0.5, 0.5],
            n_folds=2,
            blend_mode="probs",
            hybrid=False,
            prob_temp_alpha=0.4,
        )
        self.assertTrue(rep_half["cal_prob"])
        self.assertAlmostEqual(rep_half["prob_temp_alpha"], 0.4)
        self.assertLess(
            rep_half["micro"]["loss"],
            rep_probs_on["micro"]["loss"] + 0.5,  # type: ignore[index]
        )
        for t_full, t_damped in zip(
            rep_probs_on["fold_temperatures"],  # type: ignore[arg-type]
            rep_half["fold_temperatures"],
            strict=True,
        ):
            for tf_m, td_m in zip(t_full, t_damped, strict=True):
                expected = round(1.0 + 0.4 * (tf_m - 1.0), 4)
                self.assertAlmostEqual(td_m, expected, delta=0.002)

        # Strict fold isolation: mutating song 0 must not alter fold 0's temperatures.
        per_chart_mut = [[arr.copy() for arr in pair] for pair in per_chart]
        per_chart_mut[0][0][:] = 0.0
        per_chart_mut[0][1][:] = 0.0
        rep_mut0 = eval_selection_ensemble.evaluate_oof_meta_router(
            charts,
            per_chart_mut,
            [0.5, 0.5],
            n_folds=2,
            blend_mode="probs",
            hybrid=True,
            cal_prob=True,
        )
        self.assertEqual(
            rep_hybrid_on["fold_temperatures"][0],  # type: ignore[index]
            rep_mut0["fold_temperatures"][0],
        )

    def test_top16_cand_v3_causality_and_hgb_blend_hgb(self) -> None:
        """CandV3 adds strictly causal features and hgb/blend_hgb improve OOF NLL."""
        rng = np.random.default_rng(707)
        charts = [
            _make_valid_hold_chart(f"v3_song_{i}", 16, seed=80 + i) for i in range(4)
        ]
        per_chart: list[list[np.ndarray]] = []
        base_logits: list[np.ndarray] = []
        for ch in charts:
            n = ch.n_steps
            m0 = rng.normal(scale=0.3, size=(n, constants.N_ARROW_CLASSES)).astype(
                np.float32
            )
            m1 = rng.normal(scale=0.3, size=(n, constants.N_ARROW_CLASSES)).astype(
                np.float32
            )
            for t in range(n):
                tgt = int(ch.arrow_codes[t])
                decoy = (tgt + 1) % constants.N_ARROW_CLASSES
                # Put decoy slightly above tgt in base logits, while M0/M1 disagreement
                # cleanly distinguishes tgt in Top-16 for both MLP and HGB trees.
                m0[t, decoy] += 2.3
                m1[t, decoy] += 2.3
                m0[t, tgt] += 3.0 if t % 2 == 0 else 1.2
                m1[t, tgt] += 1.2 if t % 2 == 0 else 3.0
            per_chart.append([m0, m1])
            base_logits.append((0.5 * m0 + 0.5 * m1).astype(np.float32))

        fams = ["ddc_lstm", "ddcl_convlstm"]
        x_v3, idx_v3, _, _, _ = eval_selection_ensemble._build_top16_cand_features(
            charts[:1],
            base_logits[:1],
            per_chart[:1],
            cand_v3=True,
            model_families=fams,
        )
        # 42 v2 columns + 32 v3 columns = 74 columns for M=2.
        self.assertEqual(x_v3.shape, (charts[0].n_steps, 16, 74))
        self.assertTrue(np.all(np.isfinite(x_v3)))
        # Verify k4_model_orbit_agree (col -2) lies in [0, 1] and detects mirror agreement.
        k4_orbit_agree = x_v3[:, :, -2]
        self.assertTrue(np.all((k4_orbit_agree >= 0.0) & (k4_orbit_agree <= 1.0)))

        # Prefix causality check on CandV3 (note_kind stats, causal hs/jmp rate, K4 margin).
        t_cut = 8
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
            [ch_mut],
            [bl_mut],
            [pc_mut],
            cand_v3=True,
            model_families=fams,
        )
        np.testing.assert_array_equal(idx_mut[: t_cut + 1], idx_v3[: t_cut + 1])
        np.testing.assert_allclose(x_mut[: t_cut + 1], x_v3[: t_cut + 1], atol=1e-6)

        base_score = eval_selection_ensemble._score_chart_logits_sequence(
            charts, base_logits
        )
        for mode in ("hgb", "blend_hgb"):
            out_charts = eval_selection_ensemble._apply_oof_top16_cand_stacker(
                charts,
                base_logits,
                per_chart,
                mode=mode,
                n_folds=2,
                apply_valid_action_mask=True,
                seed=23,
                cand_v3=True,
                model_families=fams,
                cand_mlp_epochs=2,
                cand_hgb_n_rounds=1,
                cand_hgb_max_iter=6 if mode == "hgb" else 4,
            )
            stacked_score = eval_selection_ensemble._score_chart_logits_sequence(
                charts, out_charts
            )
            self.assertLess(
                stacked_score["micro"]["loss"],
                base_score["micro"]["loss"] - 0.5,
                f"top16_cand_stacker={mode} with cand_v3 did not cut OOF loss",
            )
            self.assertGreater(
                stacked_score["micro"]["top1_acc"],
                base_score["micro"]["top1_acc"] + 0.3,
            )

        # Graceful guard when sklearn is unavailable.
        with mock.patch.object(
            eval_selection_ensemble, "HistGradientBoostingRegressor", None
        ):
            with self.assertRaises(ImportError):
                eval_selection_ensemble._apply_oof_top16_cand_stacker(
                    charts,
                    base_logits,
                    per_chart,
                    mode="hgb",
                    n_folds=2,
                    cand_v3=True,
                )
            blend_no_sk = eval_selection_ensemble._apply_oof_top16_cand_stacker(
                charts,
                base_logits,
                per_chart,
                mode="blend",
                n_folds=2,
                cand_v3=True,
                cand_mlp_epochs=1,
            )
            self.assertEqual(len(blend_no_sk), len(charts))

        # CLI end-to-end with --meta_router_cal_prob + --top16_cand_v3 + blend_hgb.
        with tempfile.TemporaryDirectory() as tmp:
            out_json = pathlib.Path(tmp) / "pr14_cli.json"
            fast_hgb = functools.partial(
                eval_selection_ensemble._score_cand_stacker_hgb_oof,
                n_rounds=1,
                max_iter=3,
            )
            with mock.patch.object(
                eval_selection_ensemble, "_score_cand_stacker_hgb_oof", fast_hgb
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
                        "--meta_router_hybrid",
                        "--meta_router_cal_prob",
                        "--meta_router_prob_temp_alpha",
                        "0.4",
                        "--apply_valid_action_mask",
                        "--top16_cand_stacker",
                        "blend_hgb",
                        "--top16_cand_v3",
                        "--top16_cand_mlp_epochs",
                        "1",
                        "--meta_router_folds",
                        "2",
                        "--output_json",
                        str(out_json),
                    ]
                )
            self.assertEqual(rc, 0)
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(rep["oof_meta_router"]["cal_prob"])
            self.assertAlmostEqual(rep["oof_meta_router"]["prob_temp_alpha"], 0.4)
            self.assertTrue(rep["oof_meta_router"]["top16_cand_v3"])
            self.assertEqual(rep["oof_meta_router"]["top16_cand_stacker"], "blend_hgb")

    def test_oof_causal_song_cal_improves_per_song_and_strictly_causal(self) -> None:
        """Causal 0..t-1 Newton song cal improves per-song NLL with zero future leakage."""
        rng = np.random.default_rng(909)
        charts = [
            _make_valid_hold_chart(f"song_cal_{i}", 24, seed=120 + i) for i in range(4)
        ]
        per_chart: list[list[np.ndarray]] = []
        base_logits: list[np.ndarray] = []
        kind_of_cls = np.asarray(constants.ARROW_TO_NOTE_KIND, dtype=np.int64)
        hold_mask = (kind_of_cls == 2) | (kind_of_cls == 3)
        for idx_c, ch in enumerate(charts):
            z = rng.normal(scale=0.3, size=(ch.n_steps, constants.N_ARROW_CLASSES))
            for t in range(ch.n_steps):
                tgt = int(ch.arrow_codes[t])
                decoy = (tgt + 1) % constants.N_ARROW_CLASSES
                if t % 5 != 0:
                    z[t, tgt] += 2.6
                else:
                    z[t, decoy] += 2.6
            # Penalize hold classes consistently and vary song-level temperature mismatch.
            z[:, hold_mask] -= 1.8
            scale = 3.5 if (idx_c % 2 == 0) else 0.45
            scaled = (z * scale).astype(np.float32)
            base_logits.append(scaled)
            per_chart.append([scaled, scaled.copy()])

        base_rep = eval_selection_ensemble._score_chart_logits_sequence(
            charts, base_logits
        )
        cal_logits, cal_meta = eval_selection_ensemble._apply_oof_causal_song_cal(
            charts, base_logits, n_folds=2
        )
        cal_rep = eval_selection_ensemble._score_chart_logits_sequence(
            charts, cal_logits
        )
        self.assertLess(cal_rep["micro"]["loss"], base_rep["micro"]["loss"] - 0.1)
        self.assertEqual(len(cal_meta["chosen_lam_b"]), 2)
        self.assertEqual(len(cal_meta["chosen_lam_nk"]), 2)

        # Step t=0 must have zero causal calibration offset (matches log_probs of base_logits[0]).
        p0 = eval_selection_ensemble._logits_to_probs(base_logits[0][:1])
        lp0 = np.log(np.clip(p0, 1e-12, 1.0)).astype(np.float32)
        np.testing.assert_allclose(cal_logits[0][:1], lp0, atol=1e-6)

        # Strict prefix causality & fold isolation: mutating song 0 steps > t_cut
        # leaves cal_logits[0][: t_cut + 1] AND fold 0 chosen lambdas identical.
        t_cut = 12
        charts_mut = list(charts)
        ch0 = charts[0]
        codes_mut = ch0.arrow_codes.copy()
        codes_mut[t_cut + 1 :] = 64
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
        cal_mut, meta_mut = eval_selection_ensemble._apply_oof_causal_song_cal(
            charts_mut, bl_mut, n_folds=5
        )
        self.assertEqual(meta_mut["chosen_lam_b"][0], cal_meta["chosen_lam_b"][0])
        self.assertEqual(meta_mut["chosen_lam_nk"][0], cal_meta["chosen_lam_nk"][0])
        np.testing.assert_allclose(
            cal_mut[0][: t_cut + 1], cal_logits[0][: t_cut + 1], atol=1e-6
        )

        # Side-by-side integration in evaluate_oof_meta_router + CLI main().
        rep_base = eval_selection_ensemble.evaluate_oof_meta_router(
            charts, per_chart, [0.5, 0.5], n_folds=2, oof_causal_song_cal=False
        )
        rep_with = eval_selection_ensemble.evaluate_oof_meta_router(
            charts, per_chart, [0.5, 0.5], n_folds=2, oof_causal_song_cal=True
        )
        self.assertFalse(rep_base["oof_causal_song_cal"])
        self.assertNotIn("causal_song_cal", rep_base)
        self.assertEqual(rep_with["micro"], rep_base["micro"])
        self.assertTrue(rep_with["oof_causal_song_cal"])
        self.assertIn("causal_song_cal", rep_with)
        self.assertLess(
            rep_with["causal_song_cal"]["micro"]["loss"],
            rep_with["micro"]["loss"] - 0.1,
        )

        with tempfile.TemporaryDirectory() as tmp:
            out_json = pathlib.Path(tmp) / "pr16_cli.json"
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
                    "--oof_causal_song_cal",
                    "--meta_router_folds",
                    "2",
                    "--output_json",
                    str(out_json),
                ]
            )
            self.assertEqual(rc, 0)
            rep_cli = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertIn("causal_song_cal", rep_cli["eval"])
            self.assertIn("causal_song_cal", rep_cli["oof_meta_router"])

    def test_pr17_calibrated_fast_hgb_mlp48_cos_causality_and_cli(self) -> None:
        """PR #17 fast unweighted calibrated HGB + mlp48_cos preserve parity, causality, and CLI."""
        rng = np.random.default_rng(1717)
        charts = [
            _make_valid_hold_chart(f"pr17_song_{i}", 10, seed=300 + i) for i in range(4)
        ]
        per_chart: list[list[np.ndarray]] = []
        base_logits: list[np.ndarray] = []
        model_families = ["ddcl_lstm", "itgpt_transformer", "gla_hybrid"]
        for ch in charts:
            m_list: list[np.ndarray] = []
            for m_i in range(3):
                z = rng.normal(
                    scale=0.25, size=(ch.n_steps, constants.N_ARROW_CLASSES)
                ).astype(np.float32)
                for t in range(ch.n_steps):
                    tgt = int(ch.arrow_codes[t])
                    decoy = (tgt + 1) % constants.N_ARROW_CLASSES
                    if m_i == 0:
                        z[t, decoy] += 2.6
                        z[t, tgt] += 1.4
                    else:
                        # Models 1 & 2 strongly favor GT while decoy leads base logits slightly.
                        z[t, tgt] += 3.8 if m_i == 1 else 3.2
                        z[t, decoy] += 0.5
                m_list.append(z)
            per_chart.append(m_list)
            # Base intentionally favors decoy unless stacker combines model-2/3 agreement.
            base = (0.75 * m_list[0] + 0.125 * m_list[1] + 0.125 * m_list[2]).astype(
                np.float32
            )
            base_logits.append(base)

        # Legacy defaults reproduce PR #14b bit-for-bit.
        def_charts = [
            _make_valid_hold_chart(f"pr17_def_{i}", 4, seed=350 + i) for i in range(2)
        ]
        def_pc = [[arr[:4] for arr in per_chart[i]] for i in range(2)]
        def_bl = [base_logits[i][:4] for i in range(2)]
        legacy_default = eval_selection_ensemble._apply_oof_top16_cand_stacker(
            def_charts,
            def_bl,
            def_pc,
            mode="blend",
            n_folds=2,
            cand_v3=False,
            model_families=model_families,
            seed=42,
        )
        explicit_default = eval_selection_ensemble._apply_oof_top16_cand_stacker(
            def_charts,
            def_bl,
            def_pc,
            mode="blend",
            n_folds=2,
            cand_v3=False,
            model_families=model_families,
            seed=42,
            cand_mlp_hidden=32,
            cand_mlp_epochs=12,
            cand_mlp_cosine=False,
            cand_hgb_mode="newton_raw",
            cand_hgb_weight=0.20,
            cand_hgb_geo=False,
        )
        for arr_a, arr_b in zip(legacy_default, explicit_default, strict=True):
            np.testing.assert_allclose(arr_a, arr_b, atol=1e-7)

        base_rep2 = eval_selection_ensemble._score_chart_logits_sequence(
            charts[:2], base_logits[:2]
        )
        for h_mode in ("sqrth_cal", "grad_cal", "dual_cal"):
            out_h = eval_selection_ensemble._apply_oof_top16_cand_stacker(
                charts[:2],
                base_logits[:2],
                per_chart[:2],
                mode="hgb",
                n_folds=2,
                apply_valid_action_mask=True,
                cand_v3=False,
                model_families=model_families,
                cand_hgb_mode=h_mode,
                cand_hgb_n_rounds=1,
                cand_hgb_max_iter=2,
                seed=42,
            )
            for arr in out_h:
                self.assertTrue(np.all(np.isfinite(arr)))
            rep_h = eval_selection_ensemble._score_chart_logits_sequence(
                charts[:2], out_h
            )
            self.assertLess(rep_h["micro"]["loss"], base_rep2["micro"]["loss"] - 0.1)

        out_geo = eval_selection_ensemble._apply_oof_top16_cand_stacker(
            charts[:2],
            base_logits[:2],
            per_chart[:2],
            mode="blend_hgb",
            n_folds=2,
            apply_valid_action_mask=True,
            cand_v3=True,
            model_families=model_families,
            cand_mlp_hidden=48,
            cand_mlp_epochs=1,
            cand_mlp_cosine=True,
            cand_hgb_mode="sqrth_cal",
            cand_hgb_weight=0.35,
            cand_hgb_geo=True,
            cand_hgb_n_rounds=1,
            cand_hgb_max_iter=2,
            seed=42,
        )
        rep_geo = eval_selection_ensemble._score_chart_logits_sequence(
            charts[:2], out_geo
        )
        self.assertLess(rep_geo["micro"]["loss"], base_rep2["micro"]["loss"] - 0.2)

        # Strict prefix causality & song-fold isolation: mutating song 0 steps > t_cut
        # must leave fold-0 predictions for song 0[:t_cut+1] identical (<= 1e-6).
        t_cut = 5
        charts_mut = list(charts[:2])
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
        bl_mut = [arr.copy() for arr in base_logits[:2]]
        bl_mut[0][t_cut + 1 :] += 3.5
        pc_mut = [[m.copy() for m in ms] for ms in per_chart[:2]]
        for m in pc_mut[0]:
            m[t_cut + 1 :] += 3.5
        out_mut = eval_selection_ensemble._apply_oof_top16_cand_stacker(
            charts_mut,
            bl_mut,
            pc_mut,
            mode="blend_hgb",
            n_folds=2,
            apply_valid_action_mask=True,
            cand_v3=True,
            model_families=model_families,
            cand_mlp_hidden=48,
            cand_mlp_epochs=1,
            cand_mlp_cosine=True,
            cand_hgb_mode="sqrth_cal",
            cand_hgb_weight=0.35,
            cand_hgb_geo=True,
            cand_hgb_n_rounds=1,
            cand_hgb_max_iter=2,
            seed=42,
        )
        np.testing.assert_allclose(
            out_mut[0][: t_cut + 1], out_geo[0][: t_cut + 1], atol=1e-6
        )

        # Validation guards.
        with self.assertRaises(ValueError):
            eval_selection_ensemble.evaluate_selection_ensemble(
                ["unused.pt"], top16_cand_hgb_mode="bad_mode"
            )
        with self.assertRaises(ValueError):
            eval_selection_ensemble.evaluate_selection_ensemble(
                ["unused.pt"], top16_cand_hgb_weight=1.5
            )
        with self.assertRaises(ValueError):
            eval_selection_ensemble.evaluate_selection_ensemble(
                ["unused.pt"], top16_cand_mlp_hidden=0
            )

        # End-to-end CLI verification.
        with tempfile.TemporaryDirectory() as tmp:
            out_json = pathlib.Path(tmp) / "pr17_cli.json"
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
                        "--top16_cand_mlp_hidden",
                        "48",
                        "--top16_cand_mlp_epochs",
                        "1",
                        "--top16_cand_mlp_cosine",
                        "--top16_cand_hgb_mode",
                        "dual_cal",
                        "--top16_cand_hgb_weight",
                        "0.35",
                        "--top16_cand_hgb_geo",
                        "--meta_router_folds",
                        "2",
                        "--output_json",
                        str(out_json),
                    ]
                )
            self.assertEqual(rc, 0)
            rep_cli = json.loads(out_json.read_text(encoding="utf-8"))
            omr = rep_cli["oof_meta_router"]
            self.assertEqual(omr["top16_cand_mlp_hidden"], 48)
            self.assertEqual(omr["top16_cand_mlp_epochs"], 1)
            self.assertTrue(omr["top16_cand_mlp_cosine"])
            self.assertEqual(omr["top16_cand_hgb_mode"], "dual_cal")
            self.assertAlmostEqual(omr["top16_cand_hgb_weight"], 0.35)
            self.assertTrue(omr["top16_cand_hgb_geo"])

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
