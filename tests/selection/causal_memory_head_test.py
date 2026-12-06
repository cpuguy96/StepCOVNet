"""Full-song causal memory head integration tests."""

from __future__ import annotations

import dataclasses
import pathlib
import tempfile
import unittest

import numpy as np
import torch

from stepcovnet.selection import (
    config,
    constants,
    datasets,
    evaluation,
    hold_state,
    models,
    trainers,
)
from tests.selection._fixtures import (
    _SMALL_MERT_DIM,
    _slice_selection_chart,
    _write_synthetic_selection_dataset,
)


class FullSongCausalMemoryHeadTest(unittest.TestCase):
    """Unit and integration tests for FullSongCausalMemoryHead (PR #4)."""

    def test_causal_song_memory_config_and_unit_causality_k4_incremental(self) -> None:
        """Verify defaults, strict <=1e-6 causality, K4 equivariance, and L=1 KV parity."""
        mc_def = config.SelectionModelConfig()
        self.assertFalse(mc_def.use_causal_song_memory)
        self.assertEqual(mc_def.causal_song_memory_dim, 64)

        exp_ddcl = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(training_index_path="dummy.csv"),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                use_causal_song_memory=True,
                causal_song_memory_dim=32,
            ),
            run=config.SelectionRunConfig(),
        )
        ddcl_mem = models.build_selection_model(exp_ddcl)
        self.assertIsInstance(ddcl_mem, models.DdclSelectionModel)
        self.assertIsNotNone(ddcl_mem.causal_song_memory_head)

        exp_it = dataclasses.replace(
            exp_ddcl,
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_ITGPT,
                d_model=32,
                n_heads=4,
                use_causal_song_memory=True,
                causal_song_memory_dim=48,
            ),
        )
        loaded_exp = config.SelectionExperimentConfig.from_dict(exp_it.as_dict())
        self.assertTrue(loaded_exp.model.use_causal_song_memory)
        self.assertEqual(loaded_exp.model.causal_song_memory_dim, 48)

        torch.manual_seed(17)
        head = models.FullSongCausalMemoryHead(
            hidden_dim=16, audio_rhythm_dim=10, mem_dim=24, n_heads=4, dropout=0.0
        )
        head.eval()
        # Make gates active so both context and copy_delta are non-trivial.
        with torch.no_grad():
            head.copy_gate_proj.bias.fill_(1.5)
            head.attn_gate.weight.normal_(std=0.2)

        bs, seq_len = 2, 12
        h = torch.randn(bs, seq_len, 16)
        aud = torch.randn(bs, seq_len, 10)
        arrows = torch.randint(0, constants.N_ARROW_CLASSES, (bs, seq_len))
        prev_toks = torch.full(
            (bs, seq_len), constants.START_TOKEN_ID, dtype=torch.long
        )
        prev_toks[:, 1:] = arrows[:, :-1]

        with torch.no_grad():
            h_out, copy_delta, _ = head(h, aud, prev_toks)
            # Step t=0 attends strictly to null slot -> zero copy bias.
            torch.testing.assert_close(
                copy_delta[:, 0], torch.zeros_like(copy_delta[:, 0]), atol=1e-7, rtol=0
            )
            self.assertGreater(float(copy_delta[:, 1:].abs().max()), 1e-4)

            # 1. Strict causality <= 1e-6 when mutating steps > k (incl. arrow_k!).
            k = 5
            h_fut = h.clone()
            h_fut[:, k + 1 :] += 3.0
            aud_fut = aud.clone()
            aud_fut[:, k + 1 :] -= 2.5
            prev_fut = prev_toks.clone()
            prev_fut[:, k + 1 :] = (
                prev_fut[:, k + 1 :] + 37
            ) % constants.N_ARROW_CLASSES
            h_out_fut, copy_fut, _ = head(h_fut, aud_fut, prev_fut)
            torch.testing.assert_close(
                h_out[:, : k + 1], h_out_fut[:, : k + 1], atol=1e-6, rtol=1e-6
            )
            torch.testing.assert_close(
                copy_delta[:, : k + 1], copy_fut[:, : k + 1], atol=1e-6, rtol=1e-6
            )

            # 2. Exact Klein-4 equivariance across all 4 mirror modes and 256 classes.
            for m in constants.MIRROR_MODES:
                mir_tbl = torch.from_numpy(constants.MIRROR_TABLES[m]).long()
                prev_m = prev_toks.clone()
                prev_m[:, 1:] = mir_tbl[prev_toks[:, 1:]]
                h_out_m, copy_m, _ = head(h, aud, prev_m)
                torch.testing.assert_close(h_out_m, h_out, atol=1e-6, rtol=1e-6)
                expected_copy_m = copy_delta.new_zeros(copy_delta.shape)
                expected_copy_m[:, :, mir_tbl] = copy_delta
                torch.testing.assert_close(
                    copy_m, expected_copy_m, atol=1e-6, rtol=1e-6
                )

            # 3. Incremental L=1 KV-cache parity <= 1e-6 vs full sequence forward.
            mem_state = None
            h_steps: list[torch.Tensor] = []
            c_steps: list[torch.Tensor] = []
            for t in range(seq_len):
                ht, ct, mem_state = head(
                    h[:, t : t + 1],
                    aud[:, t : t + 1],
                    prev_toks[:, t : t + 1],
                    memory_state=mem_state,
                )
                h_steps.append(ht)
                c_steps.append(ct)
            torch.testing.assert_close(
                torch.cat(h_steps, dim=1), h_out, atol=1e-6, rtol=1e-6
            )
            torch.testing.assert_close(
                torch.cat(c_steps, dim=1), copy_delta, atol=1e-6, rtol=1e-6
            )

    def test_causal_song_memory_e2e_ddc_and_itgpt_causality_k4_and_freerun(
        self,
    ) -> None:
        """Train & verify DDC and ITGPT w/ use_causal_song_memory end-to-end."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            base_ds = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=2,
                context_len=32,
                batch_size=2,
                use_beat_phase=True,
                use_hold_state_input=True,
                use_motif_input=True,
                motif_version=3,
                motif_min_lag_beats=1.0,
                motif_min_sim=0.0,
                motif_top_k=4,
                motif_fallback_min_lag_beats=0.5,
                use_motif_v3_rhythm_context=True,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
                use_future_rhythm_lookahead=True,
            )
            specs = [
                (
                    "ddc_csm",
                    base_ds,
                    config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_DDC,
                        lstm_units=32,
                        lstm_layers=1,
                        dropout_rate=0.0,
                        use_motif_v3_attention=True,
                        use_motif_v3_pointer_copy=True,
                        motif_v3_dim=24,
                        use_biaudio_encoder=True,
                        biaudio_layers=1,
                        use_ddc_step_mert=True,
                        mert_dim=_SMALL_MERT_DIM,
                        ddc_step_mert_dim=16,
                        ddc_step_mert_dropout=0.0,
                        use_causal_song_memory=True,
                        causal_song_memory_dim=24,
                    ),
                ),
                (
                    "itgpt_csm",
                    dataclasses.replace(base_ds, use_motif_v3_prev_cont=True),
                    config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_ITGPT,
                        d_model=32,
                        n_heads=4,
                        n_audio_layers=1,
                        n_pre_cross_layers=1,
                        n_cross_layers=1,
                        n_post_cross_layers=1,
                        dropout_rate=0.0,
                        audio_dropout=0.0,
                        use_rvq=False,
                        use_abs_pos=True,
                        use_aligned_audio_fusion=True,
                        use_factored_step_input=True,
                        prophetnet_horizons=1,
                        history_dropout_max=0.0,
                        history_dropout_warmup_steps=1,
                        mert_dim=_SMALL_MERT_DIM,
                        use_motif_v3_attention=True,
                        use_motif_v3_pointer_copy=True,
                        motif_v3_dim=24,
                        use_biaudio_encoder=True,
                        biaudio_layers=1,
                        use_causal_song_memory=True,
                        causal_song_memory_dim=24,
                    ),
                ),
            ]
            for name, ds_cfg, mc_cfg in specs:
                with self.subTest(model=name):
                    exp = config.SelectionExperimentConfig(
                        dataset=ds_cfg,
                        model=mc_cfg,
                        run=config.SelectionRunConfig(
                            epoch=1,
                            steps_per_epoch=2,
                            eval_every_epochs=1,
                            mixed_precision=False,
                            model_output_dir=str(root / name),
                        ),
                    )
                    summary = trainers.train_selection(
                        exp, device="cpu", precision="fp32"
                    )
                    self.assertTrue(np.isfinite(summary["best_val_loss"]))
                    trained, loaded_exp, _ = models.load_selection_checkpoint(
                        root / name / "best.pt", device="cpu"
                    )
                    trained.eval()
                    val_ch = datasets.load_selection_split(
                        loaded_exp.dataset, split="val"
                    )[0]
                    n = val_ch.n_steps
                    dev = torch.device("cpu")

                    # 1. Strict causality <= 1e-6 via predict_chart_logits.
                    k = min(8, n // 2)
                    fut_codes = val_ch.arrow_codes.copy()
                    fut_codes[k:] = (fut_codes[k:] + 13) % constants.N_ARROW_CLASSES
                    ch_fut = dataclasses.replace(
                        val_ch,
                        arrow_codes=fut_codes,
                        hold_states=hold_state.compute_causal_hold_states(fut_codes),
                        panel_recency=None,
                        foot_stance=None,
                    )
                    tf_logits = evaluation.predict_chart_logits(
                        trained, val_ch, loaded_exp, device=dev, precision="fp32"
                    )
                    tf_fut = evaluation.predict_chart_logits(
                        trained, ch_fut, loaded_exp, device=dev, precision="fp32"
                    )
                    np.testing.assert_allclose(
                        tf_logits[: k + 1], tf_fut[: k + 1], atol=1e-6, rtol=1e-6
                    )

                    # 2. Teacher-forced vs incremental step-by-step parity <= 1e-5.
                    state = evaluation._init_ensemble_member_state(
                        trained, loaded_exp, val_ch, device=dev
                    )
                    holding = np.zeros((constants.N_PANELS,), dtype=np.float32)
                    last_active = np.zeros((constants.N_PANELS,), dtype=np.float64)
                    has_active = np.zeros((constants.N_PANELS,), dtype=bool)
                    foot_st = hold_state.FootStanceState()
                    inc_logits = np.zeros_like(tf_logits)
                    for t in range(n):
                        inc_logits[t] = evaluation._step_ensemble_member_logits(
                            state,
                            t,
                            generated=val_ch.arrow_codes[:t],
                            holding=holding,
                            last_active_beat=last_active,
                            has_active=has_active,
                            device=dev,
                            foot_state=foot_st,
                        )
                        code_t = int(val_ch.arrow_codes[t])
                        holding = hold_state.update_hold_state(holding, code_t)
                        last_active, has_active = hold_state.update_panel_recency_state(
                            last_active, has_active, code_t, float(val_ch.beats[t])
                        )
                        foot_st = hold_state.update_foot_stance_state(
                            foot_st,
                            code_t,
                            float(val_ch.beats[t]),
                            float(val_ch.times_sec[t]),
                        )
                    np.testing.assert_allclose(
                        tf_logits, inc_logits, atol=1e-5, rtol=1e-5
                    )

                    # 3. Batched vs unbatched free-run parity (heterogeneous lengths).
                    mixed_charts = [
                        _slice_selection_chart(val_ch, 15),
                        _slice_selection_chart(val_ch, 24),
                        _slice_selection_chart(val_ch, 0),
                        _slice_selection_chart(val_ch, 9),
                    ]
                    for greedy in (True, False):
                        ref_seqs = evaluation.generate_charts_autoregressive_batched(
                            trained,
                            mixed_charts,
                            loaded_exp,
                            device=dev,
                            batch_size=1,
                            greedy=greedy,
                            enforce_validity=True,
                            seed=55,
                            precision="fp32",
                        )
                        bat_seqs = evaluation.generate_charts_autoregressive_batched(
                            trained,
                            mixed_charts,
                            loaded_exp,
                            device=dev,
                            batch_size=3,
                            greedy=greedy,
                            enforce_validity=True,
                            seed=55,
                            precision="fp32",
                        )
                        for r_seq, b_seq in zip(ref_seqs, bat_seqs, strict=True):
                            np.testing.assert_array_equal(b_seq, r_seq)
                    fr = evaluation.evaluate_freerun_charts(
                        trained,
                        mixed_charts,
                        loaded_exp,
                        device=dev,
                        batch_size=4,
                        greedy=True,
                        enforce_validity=True,
                    )
                    self.assertEqual(fr["hard_validity"], 1.0)

                    # 4. K4-TTA equivariance.
                    val_lr = dataclasses.replace(
                        val_ch,
                        arrow_codes=hold_state.mirror_arrow_codes(
                            val_ch.arrow_codes, 1
                        ),
                        hold_states=hold_state.mirror_panel_features(
                            val_ch.hold_states, 1
                        ),
                        panel_recency=(
                            hold_state.mirror_panel_features(val_ch.panel_recency, 1)
                            if val_ch.panel_recency is not None
                            else None
                        ),
                        foot_stance=(
                            hold_state.mirror_foot_stance_features(
                                val_ch.foot_stance, 1
                            )
                            if val_ch.foot_stance is not None
                            else None
                        ),
                    )
                    k4_orig = evaluation.predict_chart_logits_k4_tta(
                        trained, val_ch, loaded_exp, device=dev, precision="fp32"
                    )
                    k4_lr = evaluation.predict_chart_logits_k4_tta(
                        trained, val_lr, loaded_exp, device=dev, precision="fp32"
                    )
                    np.testing.assert_allclose(
                        k4_orig,
                        hold_state.mirror_class_distribution(k4_lr, 1),
                        atol=1e-4,
                    )


if __name__ == "__main__":
    unittest.main()
