from __future__ import annotations

import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet.stacking import meta_stacker, meta_stacker_training
from stepcovnet.stage2 import constants, datasets, hold_state


def _make_dummy_chart(
    n_steps: int = 12, song_key: str = "pack/song"
) -> datasets.SelectionChart:
    beats = np.arange(n_steps, dtype=np.float64) * 0.5
    times = beats * 0.5
    codes = np.array(
        [64, 16, 4, 1, 80, 128, 192, 64, 16, 4, 1, 64][:n_steps], dtype=np.int64
    )
    db_prev = np.zeros((n_steps,), dtype=np.float32)
    db_next = np.zeros((n_steps,), dtype=np.float32)
    if n_steps > 1:
        db_prev[1:] = 0.5
        db_next[:-1] = 0.5
    return datasets.SelectionChart(
        song_key=song_key,
        difficulty="hard",
        meter=9,
        bpm=120.0,
        density=2.0,
        audio_path=pathlib.Path("dummy.ogg"),
        times_sec=times,
        beats=beats,
        arrow_codes=codes,
        delta_beat_prev=db_prev,
        delta_beat_next=db_next,
        beat_phase=np.mod(beats, 1.0).astype(np.float32),
        hold_states=np.zeros((n_steps, constants.N_PANELS), dtype=np.float32),
    )


class MetaStackerStage1AuxTest(unittest.TestCase):
    def test_step_vs_chart_parity_for_jump_and_jump_hold(self) -> None:
        rng = np.random.default_rng(7)
        chart = _make_dummy_chart(10)
        n_models = 3
        logits = [
            rng.normal(
                0.0, 1.0, size=(chart.n_steps, constants.N_ARROW_CLASSES)
            ).astype(np.float32)
            for _ in range(n_models)
        ]
        s1_aux = rng.uniform(0.01, 0.95, size=(chart.n_steps, 3)).astype(np.float32)
        weights = (0.5, 0.3, 0.2)
        fams = ("k4_itgpt", "k4_deltanet", "k4_ddcl")

        for mode in ("none", "jump", "jump_hold", "stage2a"):
            if mode == "stage2a":
                raw_k = rng.normal(size=(chart.n_steps, 4)).astype(np.float32)
                lp4 = raw_k - np.log(np.sum(np.exp(raw_k), axis=-1, keepdims=True))
                ha = rng.normal(size=(chart.n_steps, 1)).astype(np.float32) * 2.0
                aux_in: np.ndarray | None = np.concatenate([lp4, ha], axis=-1).astype(
                    np.float32
                )
            elif mode != "none":
                aux_in = s1_aux
            else:
                aux_in = None
            top_idx, base_k, cand_xf, step_xf, cand_valid, base_full = (
                meta_stacker.build_chart_cand_features(
                    logits,
                    chart,
                    weights=weights,
                    model_families=fams,
                    stage1_aux_mode=mode,
                    stage1_aux_probs=aux_in,
                    top_k=12,
                    scores_are_logits=True,
                )
            )
            self.assertEqual(
                cand_xf.shape[-1],
                meta_stacker.cand_feature_dim(n_models, stage1_aux_mode=mode),
            )
            self.assertEqual(
                step_xf.shape[-1],
                meta_stacker.step_feature_dim(n_models, stage1_aux_mode=mode),
            )

            holding = np.zeros((constants.N_PANELS,), dtype=np.float32)
            foot_state = hold_state.FootStanceState()
            for t in range(chart.n_steps):
                step_feats = meta_stacker.build_step_cand_features(
                    [m[t] for m in logits],
                    weights=weights,
                    model_families=fams,
                    stage1_aux_mode=mode,
                    stage1_aux_probs=aux_in[t] if aux_in is not None else None,
                    holding=holding,
                    is_last_step=(t == chart.n_steps - 1),
                    progress=float(t) / float(max(1, chart.n_steps - 1)),
                    delta_beat_prev=float(chart.delta_beat_prev[t]),
                    delta_beat_next=float(chart.delta_beat_next[t]),
                    difficulty=chart.difficulty,
                    foot_state=foot_state,
                    step_beat=float(chart.beats[t]),
                    step_time_sec=float(chart.times_sec[t]),
                    top_k=12,
                    scores_are_logits=True,
                )
                np.testing.assert_array_equal(top_idx[t], step_feats.top_idx)
                np.testing.assert_allclose(
                    base_k[t], step_feats.base_lp_topk, atol=1e-5
                )
                np.testing.assert_allclose(cand_xf[t], step_feats.cand_xf, atol=1e-5)
                np.testing.assert_allclose(step_xf[t], step_feats.step_xf, atol=1e-5)
                np.testing.assert_array_equal(cand_valid[t], step_feats.cand_valid)
                np.testing.assert_allclose(
                    base_full[t], step_feats.base_lp_full, atol=1e-5
                )
                code = int(chart.arrow_codes[t])
                holding = hold_state.update_hold_state(holding, code)
                foot_state = hold_state.update_foot_stance_state(
                    foot_state, code, float(chart.beats[t]), float(chart.times_sec[t])
                )

    def test_cpu_vs_batched_refine_and_checkpoint_roundtrip(self) -> None:
        rng = np.random.default_rng(13)
        n_models = 3
        weights = (0.5, 0.3, 0.2)
        fams = ("k4_itgpt", "k4_deltanet", "k4_ddcl")
        for mode in ("jump", "jump_hold", "stage2a"):
            torch.manual_seed(101)
            mdl = meta_stacker.CausalEnsembleMetaStacker(
                n_models=n_models,
                top_k=12,
                seq_dim=24,
                model_families=fams,
                stage1_aux_mode=mode,
                weights=weights,
                dropout=0.0,
            )
            # Non-zero final layer so residual depends on features
            with torch.no_grad():
                last_lin = mdl.head[-1]
                assert isinstance(last_lin, torch.nn.Linear)
                last_lin.weight.fill_(0.05)
                last_lin.bias.fill_(0.01)
            mdl.eval()

            step_logits = [
                rng.normal(0.0, 1.0, size=(constants.N_ARROW_CLASSES,)).astype(
                    np.float32
                )
                for _ in range(n_models)
            ]
            s1_aux = (
                np.array([-0.4, -2.5, -1.3, -2.8, 1.4], dtype=np.float32)
                if mode == "stage2a"
                else np.array([0.72, 0.18, 0.04], dtype=np.float32)
            )
            holding = np.zeros((constants.N_PANELS,), dtype=np.float32)
            diff_oh = np.zeros((len(constants.DIFFICULTY_LABELS),), dtype=np.float32)
            diff_oh[3] = 1.0

            cpu_out, _ = mdl.refine_step_logits(
                step_logits,
                holding=holding,
                is_last_step=False,
                progress=0.3,
                delta_beat_prev=0.5,
                delta_beat_next=0.5,
                difficulty="hard",
                stage1_aux_probs=s1_aux,
            )
            batched_logits = torch.from_numpy(np.stack(step_logits, axis=0)[None, :, :])
            batched_out, _ = mdl.refine_step_logits_batched(
                batched_logits,
                holding=holding[None, :],
                is_last_step=np.array([False]),
                progress=np.array([0.3], dtype=np.float32),
                delta_beat_prev=np.array([0.5], dtype=np.float32),
                delta_beat_next=np.array([0.5], dtype=np.float32),
                diff_onehot=diff_oh[None, :],
                stage1_aux_probs=s1_aux[None, :],
                use_cudagraph=False,
            )
            np.testing.assert_allclose(
                cpu_out, batched_out[0].detach().cpu().numpy(), atol=1e-4
            )

            # Checkpoint roundtrip preserves stage1_aux_mode
            with tempfile.TemporaryDirectory() as tmp:
                ckpt = pathlib.Path(tmp) / f"ms_{mode}.pt"
                meta_stacker.save_meta_stacker_checkpoint(ckpt, mdl)
                reloaded, _ = meta_stacker.load_meta_stacker_checkpoint(ckpt)
                self.assertEqual(reloaded.stage1_aux_mode, mode)
                reloaded_out, _ = reloaded.refine_step_logits(
                    step_logits,
                    holding=holding,
                    is_last_step=False,
                    progress=0.3,
                    delta_beat_prev=0.5,
                    delta_beat_next=0.5,
                    difficulty="hard",
                    stage1_aux_probs=s1_aux,
                )
                np.testing.assert_allclose(cpu_out, reloaded_out, atol=1e-5)

    def test_train_fold_with_s1_aux_and_jitter_rollout(self) -> None:
        rng = np.random.default_rng(29)
        n_models = 2
        weights = (0.6, 0.4)
        fams = ("k4_itgpt", "k4_deltanet")
        for mode in ("jump", "jump_hold", "stage2a"):
            items = []
            for idx in range(4):
                ch = _make_dummy_chart(10, song_key=f"pack/song_{idx}")
                m_list = [
                    rng.normal(
                        0.0, 1.0, size=(ch.n_steps, constants.N_ARROW_CLASSES)
                    ).astype(np.float32)
                    for _ in range(n_models)
                ]
                if mode == "stage2a":
                    raw_k = rng.normal(size=(ch.n_steps, 4)).astype(np.float32)
                    lp4 = raw_k - np.log(np.sum(np.exp(raw_k), axis=-1, keepdims=True))
                    ha = rng.normal(size=(ch.n_steps, 1)).astype(np.float32)
                    s1_aux = np.concatenate([lp4, ha], axis=-1).astype(np.float32)
                else:
                    s1_aux = rng.uniform(0.0, 1.0, size=(ch.n_steps, 3)).astype(
                        np.float32
                    )
                top_idx, base_k, cand_xf, step_xf, cand_valid, base_full = (
                    meta_stacker.build_chart_cand_features(
                        m_list,
                        ch,
                        weights=weights,
                        model_families=fams,
                        stage1_aux_mode=mode,
                        stage1_aux_probs=s1_aux,
                        top_k=8,
                        scores_are_logits=True,
                    )
                )
                targets = np.asarray(ch.arrow_codes, dtype=np.int64)
                items.append(
                    {
                        "chart_idx": idx,
                        "song_key": ch.song_key,
                        "chart": ch,
                        "per_model_logits": m_list,
                        "stage1_aux_probs": s1_aux,
                        "top_idx": top_idx,
                        "base_lp_topk": base_k,
                        "cand_xf": cand_xf,
                        "step_xf": step_xf,
                        "cand_valid": cand_valid,
                        "base_lp_full": base_full,
                        "targets": targets,
                        "traj_weights": meta_stacker_training.compute_trajectory_step_weights(
                            targets
                        ),
                    }
                )
            val_out, by_ep, mdl = meta_stacker_training.train_meta_stacker_fold(
                items[:3],
                items[3:],
                n_models=n_models,
                top_k=8,
                seq_dim=16,
                model_families=fams,
                model_backbones=(),
                use_kind_calibration_features=False,
                stage1_aux_mode=mode,
                weights=weights,
                epochs=2,
                lr=1e-3,
                weight_decay=1e-2,
                dropout=0.1,
                batch_charts=2,
                seed=42,
                device=torch.device("cpu"),
                rollout_ss_prob=0.2,
                rollout_chart_frac=0.5,
                stage1_jitter_cfg=meta_stacker_training.Stage1JitterConfig(
                    dt_jitter_sec=0.015,
                    onset_drop_prob=0.1,
                    onset_insert_prob=0.1,
                ),
            )
            self.assertEqual(mdl.stage1_aux_mode, mode)
            self.assertEqual(len(by_ep), 2)
            self.assertEqual(val_out[0].shape, (10, constants.N_ARROW_CLASSES))
            self.assertTrue(np.all(np.isfinite(val_out[0])))

    def test_extract_stage2a_posteriors_for_charts_handles_empty_and_real(self) -> None:
        from stepcovnet.stage2 import kind_planner

        ch_empty = _make_dummy_chart(0, "empty_s2a")
        ch_real = _make_dummy_chart(6, "real_s2a")
        fake_post = np.full((6, 5), -1.0, dtype=np.float32)
        with mock.patch.object(
            kind_planner,
            "predict_chart_kind_posteriors_for_gt_chart",
            return_value=fake_post,
            autospec=True,
        ) as mock_pred:
            out = meta_stacker.extract_stage2a_posteriors_for_charts(
                [ch_empty, ch_real],
                planner_ckpt_path="fake_planner.pt",
                device="cpu",
            )
        self.assertEqual(mock_pred.call_count, 1)
        self.assertEqual(out[0].shape, (0, 5))
        self.assertEqual(out[1].shape, (6, 5))
        np.testing.assert_allclose(out[1], fake_post)


if __name__ == "__main__":
    unittest.main()
