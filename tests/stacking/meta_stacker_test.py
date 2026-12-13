from __future__ import annotations

import pathlib
import tempfile
import unittest

import numpy as np
import torch

from stepcovnet.core import metrics
from stepcovnet.selection import (
    config as sel_config,
)
from stepcovnet.selection import (
    constants as sel_constants,
)
from stepcovnet.selection import (
    datasets as sel_datasets,
)
from stepcovnet.selection import evaluation, hold_state
from stepcovnet.stacking import meta_stacker


def _make_dummy_chart(n_steps: int = 16) -> sel_datasets.SelectionChart:
    rng = np.random.default_rng(7)
    codes = rng.choice([64, 16, 4, 1, 65], size=(n_steps,)).astype(np.int64)
    times = np.arange(n_steps, dtype=np.float64) * 0.25
    beats = np.arange(n_steps, dtype=np.float64) * 0.5
    return sel_datasets.SelectionChart(
        song_key="dummy_meta_song",
        difficulty="hard",
        meter=9,
        bpm=120.0,
        density=2.0,
        times_sec=times,
        beats=beats,
        arrow_codes=codes,
        delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((n_steps,), dtype=np.float32),
        hold_states=np.zeros((n_steps, sel_constants.N_PANELS), dtype=np.float32),
        audio_path="",
        panel_recency=np.ones((n_steps, sel_constants.N_PANELS), dtype=np.float32),
    )


class MetaStackerTest(unittest.TestCase):
    """Verify causal feature parity, GRU causality, roundtrip, and free-run."""

    def test_chart_vs_step_cand_features_exact_parity(self) -> None:
        chart = _make_dummy_chart(14)
        rng = np.random.default_rng(19)
        n_models = 4
        weights = [0.4, 0.3, 0.2, 0.1]
        families = ["k4_ddcl", "k4_ddcl", "k4_itgpt", "k4_gla"]
        raw_logits = [
            rng.normal(
                0.0, 1.5, size=(chart.n_steps, sel_constants.N_ARROW_CLASSES)
            ).astype(np.float32)
            for _ in range(n_models)
        ]

        (
            top_idx_seq,
            base_lp_k_seq,
            cand_xf_seq,
            step_xf_seq,
            cand_valid_seq,
            base_lp_full_seq,
        ) = meta_stacker.build_chart_cand_features(
            raw_logits,
            chart,
            weights=weights,
            model_families=families,
            top_k=16,
            scores_are_logits=True,
        )

        holding = np.zeros((sel_constants.N_PANELS,), dtype=np.float32)
        foot_state = hold_state.FootStanceState()
        for t in range(chart.n_steps):
            progress = float(t) / float(chart.n_steps - 1)
            step_feats = meta_stacker.build_step_cand_features(
                [m[t] for m in raw_logits],
                weights=weights,
                model_families=families,
                holding=holding,
                is_last_step=(t == chart.n_steps - 1),
                progress=progress,
                delta_beat_prev=float(chart.delta_beat_prev[t]),
                delta_beat_next=float(chart.delta_beat_next[t]),
                difficulty=chart.difficulty,
                foot_state=foot_state,
                step_beat=float(chart.beats[t]),
                step_time_sec=float(chart.times_sec[t]),
                top_k=16,
                scores_are_logits=True,
            )
            np.testing.assert_array_equal(step_feats.top_idx, top_idx_seq[t])
            np.testing.assert_array_equal(step_feats.cand_valid, cand_valid_seq[t])
            np.testing.assert_allclose(
                step_feats.base_lp_topk, base_lp_k_seq[t], atol=1e-5
            )
            np.testing.assert_allclose(
                step_feats.base_lp_full, base_lp_full_seq[t], atol=1e-5
            )
            np.testing.assert_allclose(step_feats.cand_xf, cand_xf_seq[t], atol=1e-5)
            np.testing.assert_allclose(step_feats.step_xf, step_xf_seq[t], atol=1e-5)

            code = int(chart.arrow_codes[t])
            holding = hold_state.update_hold_state(holding, code)
            foot_state = hold_state.update_foot_stance_state(
                foot_state, code, float(chart.beats[t]), float(chart.times_sec[t])
            )

    def test_causality_step_parity_zero_init_and_roundtrip(self) -> None:
        torch.manual_seed(11)
        chart = _make_dummy_chart(12)
        n_models = 3
        top_k = 12
        weights = (0.5, 0.3, 0.2)
        families = ("k4_ddcl", "k4_itgpt", "k4_gla")

        mdl = meta_stacker.CausalEnsembleMetaStacker(
            n_models=n_models,
            top_k=top_k,
            seq_dim=24,
            model_families=families,
            weights=weights,
            dropout=0.1,
        )
        mdl.eval()

        rng = np.random.default_rng(29)
        step_logits = [
            rng.normal(0.0, 1.0, size=(sel_constants.N_ARROW_CLASSES,)).astype(
                np.float32
            )
            for _ in range(n_models)
        ]
        ref_feats = meta_stacker.build_step_cand_features(
            step_logits,
            weights=weights,
            model_families=families,
            holding=np.zeros((sel_constants.N_PANELS,), dtype=np.float32),
            is_last_step=False,
            progress=0.0,
            delta_beat_prev=0.5,
            delta_beat_next=0.5,
            difficulty="hard",
            top_k=top_k,
            scores_are_logits=True,
        )
        # Zero-init head + alpha=1.0 equals weighted base log-probs identically.
        zero_out, _ = mdl.refine_step_logits(
            step_logits,
            holding=np.zeros((sel_constants.N_PANELS,), dtype=np.float32),
            is_last_step=False,
            progress=0.0,
            delta_beat_prev=0.5,
            delta_beat_next=0.5,
            difficulty="hard",
        )
        np.testing.assert_allclose(zero_out, ref_feats.base_lp_full, atol=1e-5)

        # Activate residual head + non-trivial normalization to verify forward/step & causality.
        with torch.no_grad():
            last_lin = mdl.head[-1]
            assert isinstance(last_lin, torch.nn.Linear)
            torch.nn.init.normal_(last_lin.weight, mean=0.0, std=0.2)
            torch.nn.init.normal_(last_lin.bias, mean=0.0, std=0.05)
            mdl.alpha.fill_(1.08)
        mdl.set_normalization(
            rng.normal(0.0, 0.2, size=(mdl.n_cand_feats,)).astype(np.float32),
            rng.uniform(0.5, 2.0, size=(mdl.n_cand_feats,)).astype(np.float32),
            rng.normal(0.0, 0.2, size=(mdl.n_step_feats,)).astype(np.float32),
            rng.uniform(0.5, 2.0, size=(mdl.n_step_feats,)).astype(np.float32),
        )

        raw_seq = [
            rng.normal(
                0.0, 1.0, size=(chart.n_steps, sel_constants.N_ARROW_CLASSES)
            ).astype(np.float32)
            for _ in range(n_models)
        ]
        _, b_lp_k, c_xf, s_xf, c_val, _ = meta_stacker.build_chart_cand_features(
            raw_seq,
            chart,
            weights=weights,
            model_families=families,
            top_k=top_k,
            scores_are_logits=True,
        )
        t_bk = torch.from_numpy(b_lp_k[None])
        t_cx = torch.from_numpy(c_xf[None])
        t_sx = torch.from_numpy(s_xf[None])
        t_cv = torch.from_numpy(c_val[None])
        seq_delta = mdl(t_bk, t_cx, t_sx, cand_valid_mask=t_cv)

        hidden: torch.Tensor | None = None
        for t in range(chart.n_steps):
            step_delta, hidden = mdl.forward_step(
                t_bk[:, t],
                t_cx[:, t],
                t_sx[:, t],
                hidden=hidden,
                cand_valid_mask=t_cv[:, t],
            )
            torch.testing.assert_close(
                step_delta, seq_delta[:, t], atol=1e-5, rtol=1e-5
            )

        # Strict causality: perturbing future steps >= 6 cannot affect steps <= 5.
        t_cx_fut = t_cx.clone()
        t_sx_fut = t_sx.clone()
        t_cx_fut[:, 6:] += 5.0
        t_sx_fut[:, 6:] -= 3.0
        fut_delta = mdl(t_bk, t_cx_fut, t_sx_fut, cand_valid_mask=t_cv)
        torch.testing.assert_close(
            fut_delta[:, :6], seq_delta[:, :6], atol=1e-6, rtol=1e-6
        )

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_p = pathlib.Path(tmp) / "meta_test.pt"
            meta_stacker.save_meta_stacker_checkpoint(ckpt_p, mdl, extra={"epoch": 12})
            self.assertTrue(meta_stacker.is_meta_stacker_checkpoint(ckpt_p))
            self.assertFalse(
                meta_stacker.is_meta_stacker_checkpoint(ckpt_p.with_name("missing.pt"))
            )
            reloaded, extra = meta_stacker.load_meta_stacker_checkpoint(ckpt_p)
            self.assertEqual(extra.get("epoch"), 12)
            rel_delta = reloaded(t_bk, t_cx, t_sx, cand_valid_mask=t_cv)
            torch.testing.assert_close(rel_delta, seq_delta, atol=1e-6, rtol=1e-6)

    def test_ensemble_autoregressive_with_meta_stacker(self) -> None:
        class _TinyDdc(torch.nn.Module):
            def forward(self, prev_t, aux_t, hidden=None, **_kwargs):  # noqa: ARG002
                logits = torch.zeros(
                    (prev_t.shape[0], prev_t.shape[1], sel_constants.N_ARROW_CLASSES),
                    dtype=torch.float32,
                    device=prev_t.device,
                )
                logits[..., 64] = 2.0
                logits[..., 16] = 1.8
                logits[..., 4] = 1.5
                logits[..., 1] = 1.6
                return {"logits": logits, "hidden": None}

        chart = _make_dummy_chart(20)
        exp = sel_config.SelectionExperimentConfig(
            dataset=sel_config.SelectionDatasetConfig(
                training_index_path="unused",
                audio_feature_type=sel_constants.AUDIO_TYPE_NONE,
                use_hold_state_input=True,
                use_panel_recency_input=True,
                use_difficulty_input=True,
                use_density_input=True,
            ),
            model=sel_config.SelectionModelConfig(
                model_type=sel_constants.MODEL_TYPE_DDC
            ),
            run=sel_config.SelectionRunConfig(),
        )
        m1, m2 = _TinyDdc(), _TinyDdc()
        meta = meta_stacker.CausalEnsembleMetaStacker(
            n_models=2,
            top_k=16,
            seq_dim=16,
            model_families=("ddc_lstm", "ddc_lstm"),
            weights=(0.6, 0.4),
        )
        meta.eval()
        codes = evaluation.generate_chart_ensemble_autoregressive(
            [(m1, exp), (m2, exp)],
            [chart, chart],
            [0.6, 0.4],
            device=torch.device("cpu"),
            greedy=False,
            temperature=1.0,
            top_p=0.95,
            enforce_validity=True,
            note_kind_rate_control=True,
            crossover_penalty=1.0,
            meta_stacker=meta,
            seed=42,
        )
        self.assertEqual(codes.shape, (chart.n_steps,))
        viol, _, _ = metrics.compute_chart_validity_violations(codes)
        self.assertEqual(viol, 0)

        bad_meta = meta_stacker.CausalEnsembleMetaStacker(
            n_models=3, top_k=16, seq_dim=16
        )
        with self.assertRaises(ValueError):
            evaluation.generate_chart_ensemble_autoregressive(
                [(m1, exp), (m2, exp)],
                [chart, chart],
                [0.6, 0.4],
                device=torch.device("cpu"),
                meta_stacker=bad_meta,
            )

    def test_kind_calibration_gpu_cpu_parity_causality_and_v1_compat(self) -> None:
        torch.manual_seed(23)
        chart = _make_dummy_chart(10)
        n_models = 4
        top_k = 12
        weights = (0.35, 0.25, 0.25, 0.15)
        families = ("k4_ddcl", "k4_itgpt", "k4_ddcl", "k4_gla")
        backbones = ("mert", "mert", "muq", "muq")

        mdl = meta_stacker.CausalEnsembleMetaStacker(
            n_models=n_models,
            top_k=top_k,
            seq_dim=24,
            model_families=families,
            model_backbones=backbones,
            use_kind_calibration_features=True,
            weights=weights,
            dropout=0.0,
        ).eval()
        rng = np.random.default_rng(73)
        with torch.no_grad():
            last_lin = mdl.head[-1]
            assert isinstance(last_lin, torch.nn.Linear)
            torch.nn.init.normal_(last_lin.weight, mean=0.0, std=0.15)
            torch.nn.init.normal_(last_lin.bias, mean=0.0, std=0.03)
            mdl.alpha.fill_(1.05)
        mdl.set_normalization(
            rng.normal(0.0, 0.2, size=(mdl.n_cand_feats,)).astype(np.float32),
            rng.uniform(0.5, 1.8, size=(mdl.n_cand_feats,)).astype(np.float32),
            rng.normal(0.0, 0.2, size=(mdl.n_step_feats,)).astype(np.float32),
            rng.uniform(0.5, 1.8, size=(mdl.n_step_feats,)).astype(np.float32),
        )

        raw_seq = [
            rng.normal(
                0.0, 1.5, size=(chart.n_steps, sel_constants.N_ARROW_CLASSES)
            ).astype(np.float32)
            for _ in range(n_models)
        ]
        _, b_lp_k, c_xf, s_xf, c_val, _ = meta_stacker.build_chart_cand_features(
            raw_seq,
            chart,
            weights=weights,
            model_families=families,
            model_backbones=backbones,
            use_kind_calibration_features=True,
            top_k=top_k,
            scores_are_logits=True,
        )
        seq_delta = mdl(
            torch.from_numpy(b_lp_k[None]),
            torch.from_numpy(c_xf[None]),
            torch.from_numpy(s_xf[None]),
            cand_valid_mask=torch.from_numpy(c_val[None]),
        )
        # Future token perturbation at t >= 5 cannot affect steps < 5.
        c_xf_fut = c_xf.copy()
        s_xf_fut = s_xf.copy()
        c_xf_fut[5:] += 4.0
        s_xf_fut[5:] -= 2.5
        fut_delta = mdl(
            torch.from_numpy(b_lp_k[None]),
            torch.from_numpy(c_xf_fut[None]),
            torch.from_numpy(s_xf_fut[None]),
            cand_valid_mask=torch.from_numpy(c_val[None]),
        )
        torch.testing.assert_close(
            fut_delta[:, :5], seq_delta[:, :5], atol=1e-6, rtol=1e-6
        )

        # Verify CPU refine_step_logits matches batched tensor path across full sequence.
        holding = np.zeros((sel_constants.N_PANELS,), dtype=np.float32)
        foot_state = hold_state.FootStanceState()
        diff_onehot = np.zeros(
            (len(sel_constants.DIFFICULTY_LABELS),), dtype=np.float32
        )
        diff_onehot[meta_stacker.difficulty_to_index(chart.difficulty)] = 1.0
        h_cpu: torch.Tensor | None = None
        h_bat: torch.Tensor | None = None
        for t in range(chart.n_steps):
            progress = float(t) / float(chart.n_steps - 1)
            step_l = [m[t] for m in raw_seq]
            out_cpu, h_cpu = mdl.refine_step_logits(
                step_l,
                holding=holding,
                is_last_step=(t == chart.n_steps - 1),
                progress=progress,
                delta_beat_prev=float(chart.delta_beat_prev[t]),
                delta_beat_next=float(chart.delta_beat_next[t]),
                difficulty=chart.difficulty,
                foot_state=foot_state,
                step_beat=float(chart.beats[t]),
                step_time_sec=float(chart.times_sec[t]),
                hidden=h_cpu,
            )
            step_stack = torch.from_numpy(np.stack(step_l, axis=0)[None])
            out_bat, h_bat = mdl.refine_step_logits_batched(
                step_stack,
                holding=holding[None],
                is_last_step=np.array([t == chart.n_steps - 1], dtype=bool),
                progress=np.array([progress], dtype=np.float32),
                delta_beat_prev=np.array([chart.delta_beat_prev[t]], dtype=np.float32),
                delta_beat_next=np.array([chart.delta_beat_next[t]], dtype=np.float32),
                diff_onehot=diff_onehot[None],
                foot_states=[foot_state],
                step_beats=np.array([chart.beats[t]], dtype=np.float64),
                step_times_sec=np.array([chart.times_sec[t]], dtype=np.float64),
                hidden=h_bat,
                use_cudagraph=False,
            )
            np.testing.assert_allclose(
                out_cpu, out_bat[0].numpy(), atol=1e-4, rtol=1e-4
            )
            code = int(chart.arrow_codes[t])
            holding = hold_state.update_hold_state(holding, code)
            foot_state = hold_state.update_foot_stance_state(
                foot_state, code, float(chart.beats[t]), float(chart.times_sec[t])
            )

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_kc = pathlib.Path(tmp) / "meta_kc.pt"
            meta_stacker.save_meta_stacker_checkpoint(ckpt_kc, mdl)
            reloaded_kc, _ = meta_stacker.load_meta_stacker_checkpoint(ckpt_kc)
            self.assertTrue(reloaded_kc.use_kind_calibration_features)
            self.assertEqual(reloaded_kc.model_backbones, backbones)

            # Verify legacy v1 checkpoint without new config keys loads cleanly.
            legacy_mdl = meta_stacker.CausalEnsembleMetaStacker(
                n_models=3, top_k=12, seq_dim=16, weights=(0.5, 0.3, 0.2)
            ).eval()
            legacy_p = pathlib.Path(tmp) / "legacy_v1.pt"
            torch.save(
                {
                    "format": meta_stacker.META_STACKER_FORMAT,
                    "config": {
                        "n_models": 3,
                        "top_k": 12,
                        "seq_dim": 16,
                        "model_families": ["f1", "f2", "f3"],
                        "weights": [0.5, 0.3, 0.2],
                        "dropout": 0.3,
                    },
                    "state_dict": legacy_mdl.state_dict(),
                },
                legacy_p,
            )
            loaded_v1, _ = meta_stacker.load_meta_stacker_checkpoint(legacy_p)
            self.assertFalse(loaded_v1.use_kind_calibration_features)
            self.assertEqual(loaded_v1.model_backbones, ())
            self.assertEqual(loaded_v1.n_cand_feats, meta_stacker.cand_feature_dim(3))


if __name__ == "__main__":
    unittest.main()
