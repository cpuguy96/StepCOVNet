"""Unit tests for PR #37 strictly causal chart-sequence Top-16 meta-stacker."""

from __future__ import annotations

import contextlib
import io
import unittest

import numpy as np
import torch

from stepcovnet.selection import config, constants, datasets, hold_state
from stepcovnet.selection.ensemble import cand_features, cand_seq, cand_stacker, runner
from stepcovnet.selection.ensemble import cli as ensemble_cli
from stepcovnet.selection.ensemble import common as ensemble_common


def _make_seq_chart(
    song_key: str,
    arrow_codes: np.ndarray,
    *,
    audio_path: str = "",
    difficulty: str = "hard",
) -> datasets.SelectionChart:
    """Build a synthetic SelectionChart with causal hold/recency/stance state."""
    n_steps = int(arrow_codes.shape[0])
    times = np.linspace(0.5, 0.5 * max(1, n_steps), n_steps, dtype=np.float64)
    beats = times * 2.0
    dp = np.full((n_steps,), 1.0, dtype=np.float32)
    if n_steps > 0:
        dp[0] = 0.0
    dn = np.full((n_steps,), 1.0, dtype=np.float32)
    if n_steps > 0:
        dn[-1] = 0.0
    bp = np.mod(beats, 1.0).astype(np.float32)
    codes = np.asarray(arrow_codes, dtype=np.int64)
    hs = hold_state.compute_causal_hold_states(codes)
    pr = hold_state.compute_causal_panel_recency(codes, beats)
    fs = hold_state.compute_causal_foot_stance(codes, beats, times)
    return datasets.SelectionChart(
        song_key=song_key,
        difficulty=difficulty,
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
        audio_path=audio_path,
        panel_recency=pr,
        foot_stance=fs,
    )


def _make_five_song_inputs(
    *,
    n_songs: int = 5,
    n_steps: int = 24,
    seed: int = 42,
) -> tuple[
    list[datasets.SelectionChart],
    list[np.ndarray],
    list[list[np.ndarray]],
]:
    """Build synthetic multi-song charts and 2-model ensemble logits."""
    rng = np.random.default_rng(seed)
    charts: list[datasets.SelectionChart] = []
    base_logits: list[np.ndarray] = []
    per_chart_models: list[list[np.ndarray]] = []
    taps = np.array([1, 4, 16, 64, 5, 17, 20, 65], dtype=np.int64)
    for s_idx in range(n_songs):
        codes = rng.choice(taps, size=n_steps).astype(np.int64)
        audio_path = (
            f"/data/fraxtil/song_{s_idx}/audio.ogg"
            if s_idx % 2 == 0
            else f"/data/final_data/song_{s_idx}/audio.ogg"
        )
        ch = _make_seq_chart(f"song_{s_idx:02d}", codes, audio_path=audio_path)
        m0 = rng.normal(0.0, 0.5, size=(n_steps, constants.N_ARROW_CLASSES)).astype(
            np.float32
        )
        m1 = rng.normal(0.0, 0.5, size=(n_steps, constants.N_ARROW_CLASSES)).astype(
            np.float32
        )
        row_idx = np.arange(n_steps)
        m0[row_idx, codes] += 1.4
        m1[row_idx, codes] += 1.1
        b = (0.5 * m0 + 0.5 * m1).astype(np.float32)
        charts.append(ch)
        base_logits.append(b)
        per_chart_models.append([m0, m1])
    return charts, base_logits, per_chart_models


class SeqMetaStackerTest(unittest.TestCase):
    """Tests for strictly causal chart-sequence Top-16 neural meta-stacker."""

    def test_strict_causality_under_future_mutation(self) -> None:
        """Mutating steps > t must change step <= t logits by <= 1e-6."""
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(11)
            net = cand_seq.SeqCandResidualNet(8, 12, seq_dim=32, dropout=0.2)
            # Populate last head linear with non-zero weights so residual is active.
            last_lin = net.head[-1]
            assert isinstance(last_lin, torch.nn.Linear)
            torch.nn.init.normal_(last_lin.weight, std=0.1)
            torch.nn.init.normal_(last_lin.bias, std=0.05)
            net.eval()

            b_sz, t_len, k_val = 2, 14, 16
            base_lp = torch.randn(b_sz, t_len, k_val)
            cand_xf = torch.randn(b_sz, t_len, k_val, 8)
            step_xf = torch.randn(b_sz, t_len, 12)
            valid_mask = torch.ones((b_sz, t_len, k_val), dtype=torch.bool)
            valid_mask[:, :, -1] = False

            t_cut = 6
            base_mut = base_lp.clone()
            cand_mut = cand_xf.clone()
            step_mut = step_xf.clone()
            mask_mut = valid_mask.clone()
            base_mut[:, t_cut:, :] += 3.5
            cand_mut[:, t_cut:, :, :] -= 2.2
            step_mut[:, t_cut:, :] += 4.1
            mask_mut[:, t_cut:, :2] = False

            with torch.no_grad():
                out_a = net(base_lp, cand_xf, step_xf, cand_valid_mask=valid_mask)
                out_b = net(base_mut, cand_mut, step_mut, cand_valid_mask=mask_mut)

            max_diff = float((out_a[:, :t_cut, :] - out_b[:, :t_cut, :]).abs().max())
            self.assertLessEqual(max_diff, 1e-6)

        # End-to-end OOF pipeline check: mutating validation steps >= t_cut must
        # not alter predictions at steps < t_cut of that validation chart.
        charts, base_l, m_logits = _make_five_song_inputs(
            n_songs=3, n_steps=12, seed=19
        )
        va_ci = 1
        t_cut = 5
        m_logits_mut = [[arr.copy() for arr in pair] for pair in m_logits]
        base_mut_list = [arr.copy() for arr in base_l]
        m_logits_mut[va_ci][0][t_cut:] += 5.0
        m_logits_mut[va_ci][1][t_cut:] -= 3.0
        base_mut_list[va_ci][t_cut:] += 4.0

        out_orig = cand_stacker.apply_oof_top16_cand_stacker(
            charts,
            base_l,
            m_logits,
            mode="none",
            n_folds=3,
            cand_seq_neural=True,
            cand_seq_epochs=2,
            cand_seq_dim=16,
            cand_seq_device="cpu",
            seed=7,
        )
        out_mut = cand_stacker.apply_oof_top16_cand_stacker(
            charts,
            base_mut_list,
            m_logits_mut,
            mode="none",
            n_folds=3,
            cand_seq_neural=True,
            cand_seq_epochs=2,
            cand_seq_dim=16,
            cand_seq_device="cpu",
            seed=7,
        )
        prefix_diff = float(
            np.max(np.abs(out_orig[va_ci][:t_cut] - out_mut[va_ci][:t_cut]))
        )
        self.assertLessEqual(prefix_diff, 1e-6)

    def test_zero_fold_leakage_across_five_fold_song_split(self) -> None:
        """Mutating a validation fold's targets must not leak into its predictions."""
        charts, base_l, m_logits = _make_five_song_inputs(
            n_songs=5, n_steps=12, seed=31
        )
        unique_songs = sorted({c.song_key for c in charts})
        song_to_fold = {sk: idx % 5 for idx, sk in enumerate(unique_songs)}
        fold_of_step = np.concatenate(
            [
                np.full(c.n_steps, song_to_fold[c.song_key], dtype=np.int64)
                for c in charts
            ]
        )
        x_cand, top_idx, base_lp_all, gt_k, has_gt = (
            cand_features.build_top16_cand_features(charts, base_l, m_logits)
        )
        step_ctx = cand_features.build_cand_seq_step_context(charts, x_cand, m_logits)

        target_fold = 1
        va_mask = fold_of_step == target_fold
        gt_k_mut = gt_k.copy()
        has_gt_mut = has_gt.copy()
        gt_k_mut[va_mask] = (gt_k_mut[va_mask] + 3) % top_idx.shape[1]
        has_gt_mut[va_mask] = ~has_gt_mut[va_mask]

        lp_orig = cand_seq.score_cand_seq_neural_oof(
            charts,
            x_cand,
            step_ctx,
            top_idx,
            base_lp_all,
            gt_k,
            has_gt,
            fold_of_step,
            5,
            seed=13,
            epochs=2,
            seq_dim=16,
            seq_device="cpu",
        )
        lp_mut = cand_seq.score_cand_seq_neural_oof(
            charts,
            x_cand,
            step_ctx,
            top_idx,
            base_lp_all,
            gt_k_mut,
            has_gt_mut,
            fold_of_step,
            5,
            seed=13,
            epochs=2,
            seq_dim=16,
            seq_device="cpu",
        )
        # Fold 1 predictions depend strictly on folds != 1 training data.
        fold_diff = float(np.max(np.abs(lp_orig[va_mask] - lp_mut[va_mask])))
        self.assertLessEqual(fold_diff, 1e-6)

        # Also verify SLSQP fold-local head blending never leaks validation targets.
        gt_arrows = np.concatenate([c.arrow_codes for c in charts])
        gt_arrows_mut = gt_arrows.copy()
        gt_arrows_mut[va_mask] = 64
        blend_orig = cand_seq.blend_oof_cand_heads_slsqp(
            [base_lp_all, lp_orig], gt_arrows, fold_of_step, 5
        )
        blend_mut = cand_seq.blend_oof_cand_heads_slsqp(
            [base_lp_all, lp_orig], gt_arrows_mut, fold_of_step, 5
        )
        slsqp_diff = float(np.max(np.abs(blend_orig[va_mask] - blend_mut[va_mask])))
        self.assertLessEqual(slsqp_diff, 1e-6)

    def test_beats_step_independent_baseline_on_sequence_task(self) -> None:
        """Sequential GRU meta-stacker solves t-1 -> t dependency over step-wise MLP."""
        rng = np.random.default_rng(101)
        n_songs = 8
        n_steps = 24
        charts: list[datasets.SelectionChart] = []
        base_logits: list[np.ndarray] = []
        per_chart_models: list[list[np.ndarray]] = []
        # Step t itself gives identical symmetric logits for class 1 (Right) vs
        # class 4 (Up), so step-independent stackers sit near chance (ln 2 ~ 0.693).
        # Step t-1 emits an unambiguous disagreement vs agreement cue between
        # models m0 and m1 depending on step t's true bit.
        for s_idx in range(n_songs):
            seq_bits = rng.integers(0, 2, size=n_steps)
            codes = np.where(seq_bits == 1, 4, 1).astype(np.int64)
            ch = _make_seq_chart(f"seq_song_{s_idx:02d}", codes)
            m0 = np.full((n_steps, constants.N_ARROW_CLASSES), -8.0, dtype=np.float32)
            m1 = np.full((n_steps, constants.N_ARROW_CLASSES), -8.0, dtype=np.float32)
            for t in range(n_steps):
                if t + 1 < n_steps and seq_bits[t + 1] == 1:
                    # High disagreement at step t signals next step = class 4 (Up).
                    m0[t, 1] = 6.0
                    m0[t, 4] = 0.0
                    m1[t, 1] = 0.0
                    m1[t, 4] = 6.0
                else:
                    # Agreement at step t signals next step = class 1 (Right).
                    m0[t, 1] = 3.0
                    m0[t, 4] = 3.0
                    m1[t, 1] = 3.0
                    m1[t, 4] = 3.0
            b = (0.5 * m0 + 0.5 * m1).astype(np.float32)
            charts.append(ch)
            base_logits.append(b)
            per_chart_models.append([m0, m1])

        step_mlp_out = cand_stacker.apply_oof_top16_cand_stacker(
            charts,
            base_logits,
            per_chart_models,
            mode="mlp",
            n_folds=4,
            cand_mlp_hidden=16,
            cand_mlp_epochs=8,
            seed=42,
        )
        seq_gru_out = cand_stacker.apply_oof_top16_cand_stacker(
            charts,
            base_logits,
            per_chart_models,
            mode="none",
            n_folds=4,
            cand_seq_neural=True,
            cand_seq_epochs=22,
            cand_seq_dim=24,
            cand_seq_device="cpu",
            seed=42,
        )

        # Evaluate on t >= 1 where t-1 cue exists.
        eval_charts = [
            _make_seq_chart(ch.song_key, ch.arrow_codes[1:]) for ch in charts
        ]
        mlp_rep = ensemble_common.score_chart_logits_sequence(
            eval_charts, [lg[1:] for lg in step_mlp_out]
        )
        seq_rep = ensemble_common.score_chart_logits_sequence(
            eval_charts, [lg[1:] for lg in seq_gru_out]
        )
        self.assertLess(seq_rep["micro"]["loss"], mlp_rep["micro"]["loss"] - 0.15)
        self.assertGreater(
            seq_rep["micro"]["top1_acc"], mlp_rep["micro"]["top1_acc"] + 0.20
        )
        self.assertGreater(seq_rep["micro"]["top1_acc"], 0.85)

    def test_defaults_and_corpus_reporting(self) -> None:
        """Default flag off preserves exact parity; corpus breakdown logs 49v/45v."""
        args = ensemble_cli.build_parser().parse_args(["--checkpoints", "a.pt", "b.pt"])
        self.assertFalse(args.top16_cand_seq_neural)
        self.assertEqual(args.top16_cand_seq_epochs, 30)
        self.assertEqual(args.top16_cand_seq_dim, 64)
        self.assertEqual(args.top16_cand_seq_device, "auto")

        seq_args = ensemble_cli.build_parser().parse_args(
            [
                "--checkpoints",
                "a.pt",
                "b.pt",
                "--top16_cand_seq_neural",
                "--top16_cand_seq_epochs",
                "12",
                "--top16_cand_seq_dim",
                "32",
                "--top16_cand_seq_device",
                "cpu",
            ]
        )
        self.assertTrue(seq_args.top16_cand_seq_neural)
        self.assertEqual(seq_args.top16_cand_seq_epochs, 12)
        self.assertEqual(seq_args.top16_cand_seq_dim, 32)
        self.assertEqual(seq_args.top16_cand_seq_device, "cpu")

        charts, base_l, m_logits = _make_five_song_inputs(n_songs=6, n_steps=16, seed=9)
        unchanged = cand_stacker.apply_oof_top16_cand_stacker(
            charts, base_l, m_logits, mode="none", cand_seq_neural=False
        )
        for a, b in zip(base_l, unchanged, strict=True):
            np.testing.assert_array_equal(a, b)

        ds_cfg = config.SelectionDatasetConfig(training_index_path="")
        rep_no_ds = ensemble_common.score_chart_logits_sequence(charts, base_l)
        self.assertNotIn("by_corpus", rep_no_ds)

        rep_with_ds = ensemble_common.score_chart_logits_sequence(
            charts, base_l, dataset_config=ds_cfg
        )
        self.assertIn("by_corpus", rep_with_ds)
        self.assertIn("final_data", rep_with_ds["by_corpus"])
        self.assertIn("fraxtil", rep_with_ds["by_corpus"])
        for corp in ("final_data", "fraxtil"):
            self.assertIn("loss", rep_with_ds["by_corpus"][corp]["micro"])
            self.assertIn("ppl", rep_with_ds["by_corpus"][corp]["micro"])
            self.assertIn("top1_acc", rep_with_ds["by_corpus"][corp]["micro"])
            self.assertIn("hold_acc", rep_with_ds["by_corpus"][corp]["micro"])
            self.assertIn("jump_acc", rep_with_ds["by_corpus"][corp]["micro"])
            self.assertIn("top1_acc", rep_with_ds["by_corpus"][corp]["macro"])

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            runner.print_corpus_breakdown("  ", rep_with_ds)
        printed = buf.getvalue()
        self.assertIn("final_data(49v)", printed)
        self.assertIn("fraxtil(45v)", printed)


if __name__ == "__main__":
    unittest.main()
