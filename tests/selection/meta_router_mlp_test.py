"""Unit and integration tests for residual MLP OOF meta-router and --cache_logits_only."""

from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from scripts import eval_selection_ensemble
from stepcovnet.selection import config, constants, datasets, hold_state, models


def _make_synthetic_chart(
    song_key: str,
    n_steps: int,
    seed: int,
) -> datasets.SelectionChart:
    """Create a minimal synthetic SelectionChart for meta-router tests."""
    rng = np.random.default_rng(seed)
    times = np.linspace(0.5, 0.5 * n_steps, n_steps, dtype=np.float64)
    beats = times * 2.0
    codes = rng.choice(
        np.array([1, 4, 16, 64, 5, 68], dtype=np.int64), size=n_steps
    ).astype(np.int64)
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


def _write_two_dummy_ddcl_checkpoints(
    root: pathlib.Path,
) -> tuple[pathlib.Path, list[pathlib.Path]]:
    """Create tiny dataset + 2 real DDCL checkpoints for ensemble cache tests."""
    from tests.selection.selection_test import _write_synthetic_selection_dataset

    idx_path = _write_synthetic_selection_dataset(root, with_mel=False, with_mert=False)
    ds_cfg = config.SelectionDatasetConfig(
        training_index_path=str(idx_path),
        data_root=str(root),
        audio_feature_type="none",
        context_len=8,
        ddcl_audio_steps=2,
        batch_size=2,
        use_beat_phase=True,
        use_hold_state_input=True,
    )
    mc_cfg = config.SelectionModelConfig(
        model_type=constants.MODEL_TYPE_DDCL,
        lstm_units=16,
        lstm_layers=1,
        lstm_dropout=0.0,
        fc_dims=(16, 16),
        fc_dropout=0.0,
    )
    exp = config.SelectionExperimentConfig(
        dataset=ds_cfg,
        model=mc_cfg,
        run=config.SelectionRunConfig(model_output_dir=str(root / "ckpts")),
    )
    ckpt_paths: list[pathlib.Path] = []
    for seed in (11, 22):
        torch.manual_seed(seed)
        mdl = models.build_selection_model(exp)
        p = root / f"model_{seed}.pt"
        models.save_selection_checkpoint(mdl, exp, p)
        ckpt_paths.append(p)
    return root, ckpt_paths


class MetaRouterMlpAndCacheOnlyTest(unittest.TestCase):
    """Tests for regularized residual MLP OOF meta-router and --cache_logits_only."""

    def test_residual_zero_init_and_exact_linear_parity(self) -> None:
        """Verify zero-init residual MLP starts linear and residual_scale=0 matches linear."""
        rng = np.random.default_rng(7)
        w_lin = rng.normal(scale=0.1, size=(6, 3)).astype(np.float32)
        b_lin = np.log(np.array([0.4, 0.35, 0.25], dtype=np.float32))
        mlp = eval_selection_ensemble._ResidualMlpMetaRouter(
            w_lin, b_lin, hidden_dim=16, dropout=0.25
        )
        mlp.eval()
        x_t = torch.from_numpy(rng.normal(size=(12, 6)).astype(np.float32))
        with torch.no_grad():
            np.testing.assert_allclose(
                mlp(x_t, residual_scale=1.0).numpy(),
                mlp.linear_logits(x_t).numpy(),
                atol=1e-7,
                rtol=1e-7,
            )

        charts = [_make_synthetic_chart(f"song_{i}", 16, 100 + i) for i in range(4)]
        fake_logits = [
            [
                rng.normal(
                    scale=0.7, size=(c.n_steps, constants.N_ARROW_CLASSES)
                ).astype(np.float32)
                for _ in range(3)
            ]
            for c in charts
        ]
        for mode, use_hybrid, use_temp in (
            ("probs", False, False),
            ("logits", False, True),
            ("probs", True, False),
        ):
            with self.subTest(mode=mode, hybrid=use_hybrid, temp_scale=use_temp):
                rep_lin = eval_selection_ensemble.evaluate_oof_meta_router(
                    charts,
                    fake_logits,
                    [0.4, 0.35, 0.25],
                    n_folds=2,
                    blend_mode=mode,
                    rich_features=True,
                    temp_scale=use_temp,
                    hybrid=use_hybrid,
                    mlp=False,
                )
                rep_res0 = eval_selection_ensemble.evaluate_oof_meta_router(
                    charts,
                    fake_logits,
                    [0.4, 0.35, 0.25],
                    n_folds=2,
                    blend_mode=mode,
                    rich_features=True,
                    temp_scale=use_temp,
                    hybrid=use_hybrid,
                    mlp=True,
                    mlp_hidden_dim=16,
                    mlp_dropout=0.25,
                    mlp_residual_scale=0.0,
                )
                self.assertFalse(rep_lin["mlp"])
                self.assertTrue(rep_res0["mlp"])
                for sec in ("micro", "macro"):
                    for k, ref_v in rep_lin[sec].items():
                        if isinstance(ref_v, int):
                            self.assertEqual(rep_res0[sec][k], ref_v)
                        else:
                            self.assertAlmostEqual(rep_res0[sec][k], ref_v, delta=1e-6)

    def test_mlp_meta_router_improves_nonlinear_regime_and_has_zero_leakage(
        self,
    ) -> None:
        """Verify inner-CV residual MLP stays finite, beats linear on XOR signal, and never leaks across songs."""
        rng = np.random.default_rng(123)
        n_songs = 6
        n_steps = 20
        charts: list[datasets.SelectionChart] = []
        logits_by_chart: list[list[np.ndarray]] = []
        for s_i in range(n_songs):
            times = np.linspace(0.5, 0.5 * n_steps, n_steps, dtype=np.float64)
            # Alternate early/late beat phase AND fast/slow gaps so interaction is nonlinear.
            beats = np.cumsum(np.where(np.arange(n_steps) % 2 == 0, 0.25, 1.0)).astype(
                np.float64
            )
            ch = _make_synthetic_chart(f"song_{s_i}", n_steps, 500 + s_i)
            dp = np.full((n_steps,), 0.25, dtype=np.float32)
            dn = np.full((n_steps,), 0.25, dtype=np.float32)
            # Four balanced quadrants of (dp_hi, dn_hi); XOR = (dp_hi != dn_hi).
            dp[n_steps // 2 :] = 1.5
            dn[1::2] = 1.5
            ch = datasets.SelectionChart(
                song_key=ch.song_key,
                difficulty=ch.difficulty,
                meter=ch.meter,
                bpm=ch.bpm,
                density=ch.density,
                times_sec=times,
                beats=beats,
                arrow_codes=ch.arrow_codes,
                delta_beat_prev=dp,
                delta_beat_next=dn,
                beat_phase=ch.beat_phase,
                hold_states=ch.hold_states,
                audio_path="",
                panel_recency=ch.panel_recency,
                foot_stance=ch.foot_stance,
            )
            charts.append(ch)
            xor_mask = (dp > 1.0) ^ (dn > 1.0)
            m0 = rng.normal(
                scale=0.05, size=(n_steps, constants.N_ARROW_CLASSES)
            ).astype(np.float32)
            m1 = rng.normal(
                scale=0.05, size=(n_steps, constants.N_ARROW_CLASSES)
            ).astype(np.float32)
            idx = np.arange(n_steps)
            wrong = (ch.arrow_codes + 1) % constants.N_ARROW_CLASSES
            m0[idx[xor_mask], ch.arrow_codes[xor_mask]] += 4.0
            m0[idx[~xor_mask], wrong[~xor_mask]] += 4.0
            m1[idx[~xor_mask], ch.arrow_codes[~xor_mask]] += 4.0
            m1[idx[xor_mask], wrong[xor_mask]] += 4.0
            logits_by_chart.append([m0, m1])

        rep_lin = eval_selection_ensemble.evaluate_oof_meta_router(
            charts,
            logits_by_chart,
            [0.5, 0.5],
            n_folds=3,
            l2_reg=0.005,
            blend_mode="probs",
            rich_features=False,
            mlp=False,
        )
        rep_mlp = eval_selection_ensemble.evaluate_oof_meta_router(
            charts,
            logits_by_chart,
            [0.5, 0.5],
            n_folds=3,
            l2_reg=0.005,
            blend_mode="probs",
            rich_features=False,
            mlp=True,
            mlp_hidden_dim=16,
            mlp_dropout=0.1,
            seed=42,
        )
        self.assertTrue(np.isfinite(rep_mlp["micro"]["loss"]))
        self.assertLess(rep_mlp["micro"]["loss"], rep_lin["micro"]["loss"] - 0.05)

        # Verify hybrid + rich + mlp + logits mode runs cleanly without NaNs.
        rep_hyb = eval_selection_ensemble.evaluate_oof_meta_router(
            charts,
            logits_by_chart,
            [0.5, 0.5],
            n_folds=2,
            l2_reg=0.01,
            rich_features=True,
            hybrid=True,
            mlp=True,
            mlp_hidden_dim=16,
            mlp_dropout=0.25,
            seed=42,
        )
        self.assertTrue(rep_hyb["hybrid"])
        self.assertTrue(rep_hyb["mlp"])
        self.assertTrue(np.isfinite(rep_hyb["micro"]["loss"]))
        self.assertIn("mlp_scale_prob", rep_hyb["hybrid_inner_cv_params"][0])

        # Song-grouped OOF zero leakage check: corrupting fold-0 validation song ("song_0")
        # must leave fold-1 ("song_1") and fold-2 ("song_2") predictions 100% identical
        # when fold-0 is held out? Wait: permuting/corrupting song_0 alters training folds
        # for song_1/song_2, whereas corrupting song_0 MUST NOT alter song_0's OWN trained
        # gate weights! Verify fold-0 model weights depend zero on song_0!
        charts_mod = list(charts)
        charts_mod[0] = datasets.SelectionChart(
            song_key=charts[0].song_key,
            difficulty=charts[0].difficulty,
            meter=charts[0].meter,
            bpm=charts[0].bpm,
            density=charts[0].density,
            times_sec=charts[0].times_sec,
            beats=charts[0].beats,
            arrow_codes=np.full_like(charts[0].arrow_codes, 128),
            delta_beat_prev=charts[0].delta_beat_prev,
            delta_beat_next=charts[0].delta_beat_next,
            beat_phase=charts[0].beat_phase,
            hold_states=charts[0].hold_states,
            audio_path="",
            panel_recency=charts[0].panel_recency,
            foot_stance=charts[0].foot_stance,
        )
        seen_fold0_gates: list[np.ndarray] = []
        orig_pred = eval_selection_ensemble._predict_fold_gate_weights

        def _capture_first(
            x_mat: np.ndarray, gate_model: eval_selection_ensemble._FoldGateModel
        ) -> np.ndarray:
            out = orig_pred(x_mat, gate_model)
            if len(seen_fold0_gates) < 2:
                seen_fold0_gates.append(out.copy())
            return out

        for src_charts in (charts, charts_mod):
            seen_fold0_gates.clear()
            with mock.patch.object(
                eval_selection_ensemble,
                "_predict_fold_gate_weights",
                side_effect=_capture_first,
            ):
                eval_selection_ensemble.evaluate_oof_meta_router(
                    src_charts,
                    logits_by_chart,
                    [0.5, 0.5],
                    n_folds=2,
                    mlp=True,
                    mlp_hidden_dim=16,
                    mlp_residual_scale=0.5,
                    seed=77,
                )
            if src_charts is charts:
                g_ref = seen_fold0_gates[0]
            else:
                np.testing.assert_allclose(seen_fold0_gates[0], g_ref, atol=1e-7)

    def test_cache_logits_only_populates_and_exits_cleanly(self) -> None:
        """Verify --cache_logits_only requires --logits_cache_dir, writes caches, and skips blending."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _, ckpt_paths = _write_two_dummy_ddcl_checkpoints(root)
            with self.assertRaises(ValueError):
                eval_selection_ensemble.evaluate_selection_ensemble(
                    ckpt_paths,
                    cache_logits_only=True,
                    logits_cache_dir="",
                )

            cache_dir = root / "cache"
            out_json = root / "cache_only.json"
            with mock.patch.object(
                eval_selection_ensemble,
                "evaluate_oof_meta_router",
                side_effect=AssertionError("cache_logits_only must skip OOF router"),
            ):
                rc = eval_selection_ensemble.main(
                    [
                        "--checkpoints",
                        str(ckpt_paths[0]),
                        str(ckpt_paths[1]),
                        "--logits_cache_dir",
                        str(cache_dir),
                        "--cache_logits_only",
                        "--k4_tta",
                        "--device",
                        "cpu",
                        "--output_json",
                        str(out_json),
                    ]
                )
            self.assertEqual(rc, 0)
            rep_write = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(rep_write["cache_logits_only"])
            self.assertEqual(rep_write["n_cached_written"], 4)
            self.assertEqual(rep_write["n_cached_hits"], 0)
            self.assertEqual(len(list(cache_dir.glob("*.npz"))), 4)
            self.assertNotIn("eval", rep_write)
            self.assertNotIn("oof_meta_router", rep_write)

            # Second pass hits all 4 caches with zero checkpoint loads.
            with mock.patch.object(
                models,
                "load_selection_checkpoint",
                side_effect=AssertionError("warm cache pass must not load checkpoints"),
            ):
                rep_hit = eval_selection_ensemble.evaluate_selection_ensemble(
                    ckpt_paths,
                    logits_cache_dir=cache_dir,
                    cache_logits_only=True,
                    k4_tta=True,
                    device="cpu",
                )
            self.assertEqual(rep_hit["n_cached_written"], 0)
            self.assertEqual(rep_hit["n_cached_hits"], 4)


if __name__ == "__main__":
    unittest.main()
