"""DDC bottleneck MERT and batched evaluation integration tests."""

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
    models,
    trainers,
)
from tests.selection._fixtures import (
    _SMALL_MERT_DIM,
    _slice_selection_chart,
    _write_synthetic_selection_dataset,
)


class DdcBottleneckMertAndBatchedEvalTest(unittest.TestCase):
    """Tests for Breakthrough PR #5: bottlenecked DDC step-MERT & batched val eval."""

    def test_ddc_step_mert_bottleneck_parity_and_roundtrip(self) -> None:
        """Verify bottlenecked step-MERT projection, param savings, grads, and FR."""
        with self.assertRaises(ValueError):
            config.SelectionModelConfig(ddc_step_mert_bottleneck_dim=-1)

        ds_768 = config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            data_root=".",
            audio_feature_type="mert",
            audio_radius=3,
            context_len=16,
            use_motif_input=True,
            motif_version=3,
        )
        mc_leg = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_DDC,
            lstm_units=32,
            lstm_layers=1,
            dropout_rate=0.0,
            use_ddc_step_mert=True,
            mert_dim=768,
            ddc_step_mert_dim=128,
            ddc_step_mert_bottleneck_dim=0,
            ddc_step_mert_dropout=0.3,
        )
        m_leg = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_768, model=mc_leg, run=config.SelectionRunConfig()
            )
        )
        self.assertIsInstance(m_leg.step_mert_proj, torch.nn.Linear)
        self.assertIsNotNone(m_leg.step_mert_drop)
        self.assertEqual(
            m_leg.lstm.input_size, constants.BAG_OF_ARROWS_DIM + ds_768.aux_dim + 128
        )

        mc_bn = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_DDC,
            lstm_units=32,
            lstm_layers=1,
            dropout_rate=0.0,
            use_ddc_step_mert=True,
            mert_dim=768,
            ddc_step_mert_dim=128,
            ddc_step_mert_bottleneck_dim=64,
            ddc_step_mert_dropout=0.4,
        )
        m_bn = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_768, model=mc_bn, run=config.SelectionRunConfig()
            )
        )
        self.assertIsInstance(m_bn.step_mert_proj, torch.nn.Sequential)
        self.assertIsNone(m_bn.step_mert_drop)
        # Linear(1536 -> 64) + LayerNorm(64) + GELU + Dropout(0.4) -> 98,496 params (~0.1M).
        self.assertEqual(
            sum(p.numel() for p in m_bn.step_mert_proj.parameters()),
            2 * 768 * 64 + 64 + 2 * 64,
        )
        self.assertEqual(
            m_bn.lstm.input_size, constants.BAG_OF_ARROWS_DIM + ds_768.aux_dim + 64
        )
        self.assertLess(m_bn.lstm.input_size, m_leg.lstm.input_size)

        # Verify causal step-t output invariance when future step audio changes.
        prev_t = torch.randint(0, constants.VOCAB_SIZE, (2, 8))
        aux_t = torch.randn(2, 8, ds_768.aux_dim)
        aud_a = torch.randn(2, 8, 2, 768)
        aud_b = aud_a.clone()
        aud_b[:, 5:, :, :] = torch.randn(2, 3, 2, 768)
        m_bn.eval()
        out_a = m_bn(prev_t, aux_t, step_audio=aud_a)["logits"]
        out_b = m_bn(prev_t, aux_t, step_audio=aud_b)["logits"]
        torch.testing.assert_close(out_a[:, :5], out_b[:, :5], atol=1e-6, rtol=1e-6)

        # Verify backward gradients reach step_mert_proj.
        m_bn.train()
        loss = m_bn(prev_t, aux_t, step_audio=aud_a)["logits"].sum()
        loss.backward()
        proj_grads = [
            p.grad for p in m_bn.step_mert_proj.parameters() if p.grad is not None
        ]
        self.assertGreater(len(proj_grads), 0)
        self.assertTrue(all(torch.isfinite(g).all() for g in proj_grads))

        # Verify full train -> checkpoint save/load -> K4-TTA -> free-run round-trip.
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ds_sm = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=3,
                context_len=16,
                batch_size=4,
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
            mc_sm = config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDC,
                lstm_units=32,
                lstm_layers=1,
                dropout_rate=0.0,
                use_motif_v3_attention=True,
                use_motif_v3_pointer_copy=True,
                motif_v3_dim=16,
                use_biaudio_encoder=True,
                biaudio_layers=1,
                use_ddc_step_mert=True,
                mert_dim=_SMALL_MERT_DIM,
                ddc_step_mert_dim=64,
                ddc_step_mert_bottleneck_dim=16,
                ddc_step_mert_dropout=0.4,
            )
            out_dir = root / "ddc_bn"
            summary = trainers.train_selection(
                config.SelectionExperimentConfig(
                    dataset=ds_sm,
                    model=mc_sm,
                    run=config.SelectionRunConfig(
                        epoch=1,
                        steps_per_epoch=2,
                        eval_every_epochs=1,
                        mixed_precision=False,
                        model_output_dir=str(out_dir),
                        seed=91,
                    ),
                ),
                device="cpu",
                precision="fp32",
            )
            self.assertTrue(np.isfinite(summary["best_val_loss"]))
            loaded_m, loaded_exp, _ = models.load_selection_checkpoint(
                out_dir / "best.pt", device="cpu"
            )
            self.assertEqual(loaded_exp.model.ddc_step_mert_bottleneck_dim, 16)
            val_charts = datasets.load_selection_split(loaded_exp.dataset, split="val")
            fr = evaluation.evaluate_freerun_charts(
                loaded_m,
                val_charts,
                loaded_exp,
                device=torch.device("cpu"),
                greedy=True,
                enforce_validity=True,
                batch_size=2,
            )
            self.assertEqual(fr["hard_validity"], 1.0)

    def test_evaluate_selection_charts_batched_heterogeneous_parity(self) -> None:
        """Verify batched evaluate_selection_charts matches batch_size=1 within 1e-5."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            base_ds = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=3,
                context_len=16,
                batch_size=4,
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
                    "ddc_bn_eval",
                    base_ds,
                    config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_DDC,
                        lstm_units=32,
                        lstm_layers=1,
                        dropout_rate=0.0,
                        use_motif_v3_attention=True,
                        use_motif_v3_pointer_copy=True,
                        motif_v3_dim=16,
                        use_biaudio_encoder=True,
                        biaudio_layers=1,
                        use_ddc_step_mert=True,
                        mert_dim=_SMALL_MERT_DIM,
                        ddc_step_mert_bottleneck_dim=16,
                        ddc_step_mert_dropout=0.4,
                    ),
                ),
                (
                    "itgpt_eval",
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
                        motif_v3_dim=16,
                        use_biaudio_encoder=True,
                        biaudio_layers=1,
                    ),
                ),
            ]
            dev = torch.device("cpu")
            for name, ds_cfg, mc_cfg in specs:
                with self.subTest(model=name):
                    out_dir = root / name
                    trainers.train_selection(
                        config.SelectionExperimentConfig(
                            dataset=ds_cfg,
                            model=mc_cfg,
                            run=config.SelectionRunConfig(
                                epoch=1,
                                steps_per_epoch=2,
                                eval_every_epochs=1,
                                mixed_precision=False,
                                model_output_dir=str(out_dir),
                                seed=95,
                            ),
                        ),
                        device="cpu",
                        precision="fp32",
                    )
                    m_eval, exp_eval, _ = models.load_selection_checkpoint(
                        out_dir / "best.pt", device="cpu"
                    )
                    m_eval.eval()
                    val_ch = datasets.load_selection_split(
                        exp_eval.dataset, split="val"
                    )[0]
                    # Heterogeneous lengths: empty (0), short (9, 15), full/long (21, 24)
                    # covering padding, chunked batching, and ITGPT > ctx fallback.
                    mixed_charts = [
                        _slice_selection_chart(val_ch, 15),
                        _slice_selection_chart(val_ch, 24),
                        _slice_selection_chart(val_ch, 0),
                        _slice_selection_chart(val_ch, 9),
                        _slice_selection_chart(val_ch, 21),
                    ]
                    for use_k4 in (False, True):
                        rep_ref = evaluation.evaluate_selection_charts(
                            m_eval,
                            mixed_charts,
                            exp_eval,
                            device=dev,
                            k4_tta=use_k4,
                            k4_tta_keep_step0=use_k4,
                            precision="fp32",
                            eval_chart_batch_size=1,
                        )
                        rep_bat = evaluation.evaluate_selection_charts(
                            m_eval,
                            mixed_charts,
                            exp_eval,
                            device=dev,
                            k4_tta=use_k4,
                            k4_tta_keep_step0=use_k4,
                            precision="fp32",
                            eval_chart_batch_size=8,
                        )
                        for sec in ("micro", "macro"):
                            for key, ref_val in rep_ref[sec].items():
                                if isinstance(ref_val, int):
                                    self.assertEqual(rep_bat[sec][key], ref_val)
                                else:
                                    self.assertAlmostEqual(
                                        rep_bat[sec][key],
                                        ref_val,
                                        delta=1e-3 if key == "ppl" else 1e-5,
                                    )

    def test_causal_song_memory_with_k4_rdrop_and_batched_eval_parity(self) -> None:
        """Verify FullSongCausalMemoryHead + bottleneck MERT + k4_rdrop + batched eval."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ds_cfg = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=3,
                context_len=16,
                batch_size=4,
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
            for use_biaudio in (False, True):
                with self.subTest(use_biaudio=use_biaudio):
                    out_dir = root / f"ddc_mem_bi{int(use_biaudio)}"
                    mc_cfg = config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_DDC,
                        lstm_units=32,
                        lstm_layers=1,
                        dropout_rate=0.1,
                        use_motif_v3_attention=True,
                        use_motif_v3_pointer_copy=True,
                        motif_v3_dim=16,
                        use_biaudio_encoder=use_biaudio,
                        biaudio_layers=1,
                        use_ddc_step_mert=True,
                        mert_dim=_SMALL_MERT_DIM,
                        ddc_step_mert_bottleneck_dim=16,
                        ddc_step_mert_dropout=0.2,
                        use_causal_song_memory=True,
                        causal_song_memory_dim=16,
                    )
                    summary = trainers.train_selection(
                        config.SelectionExperimentConfig(
                            dataset=ds_cfg,
                            model=mc_cfg,
                            run=config.SelectionRunConfig(
                                epoch=2,
                                steps_per_epoch=2,
                                eval_every_epochs=1,
                                mixed_precision=False,
                                rdrop_kl_weight=0.5,
                                k4_rdrop=True,
                                ema_decay=0.9,
                                eval_ema_from_epoch=2,
                                save_resume_every_epochs=2,
                                model_output_dir=str(out_dir),
                                seed=99,
                            ),
                        ),
                        device="cpu",
                        precision="fp32",
                    )
                    self.assertTrue(np.isfinite(summary["best_val_loss"]))
                    self.assertTrue(np.isfinite(summary["best_ema_val_loss"]))

                    m_eval, exp_eval, _ = models.load_selection_checkpoint(
                        out_dir / "best.pt", device="cpu"
                    )
                    m_eval.eval()
                    val_ch = datasets.load_selection_split(
                        exp_eval.dataset, split="val"
                    )[0]
                    mixed_charts = [
                        _slice_selection_chart(val_ch, 15),
                        _slice_selection_chart(val_ch, 24),
                        _slice_selection_chart(val_ch, 0),
                        _slice_selection_chart(val_ch, 9),
                        _slice_selection_chart(val_ch, 21),
                    ]
                    dev = torch.device("cpu")
                    for use_k4 in (False, True):
                        rep_ref = evaluation.evaluate_selection_charts(
                            m_eval,
                            mixed_charts,
                            exp_eval,
                            device=dev,
                            k4_tta=use_k4,
                            k4_tta_keep_step0=use_k4,
                            precision="fp32",
                            eval_chart_batch_size=1,
                        )
                        rep_bat = evaluation.evaluate_selection_charts(
                            m_eval,
                            mixed_charts,
                            exp_eval,
                            device=dev,
                            k4_tta=use_k4,
                            k4_tta_keep_step0=use_k4,
                            precision="fp32",
                            eval_chart_batch_size=8,
                        )
                        for sec in ("micro", "macro"):
                            for key, ref_val in rep_ref[sec].items():
                                if isinstance(ref_val, int):
                                    self.assertEqual(rep_bat[sec][key], ref_val)
                                else:
                                    self.assertAlmostEqual(
                                        rep_bat[sec][key],
                                        ref_val,
                                        delta=1e-3 if key == "ppl" else 1e-5,
                                    )

    def test_causal_song_memory_bmm_scatter_parity_and_bf16_autocast(self) -> None:
        """Verify bmm matches scatter_add within 1e-6 and runs under CPU bf16 autocast."""
        import unittest.mock as _mock

        torch.manual_seed(123)
        mem = models.FullSongCausalMemoryHead(
            hidden_dim=32, audio_rhythm_dim=12, mem_dim=16, n_heads=4, dropout=0.0
        )
        mem.eval()
        # Include repeated arrow IDs, boundary 0/255, and START_TOKEN_ID in batch.
        prev_toks = torch.tensor(
            [
                [constants.START_TOKEN_ID, 5, 5, 17, 255, 5, 0, 17],
                [constants.START_TOKEN_ID, 12, 12, 12, 4, 200, 12, 4],
            ],
            dtype=torch.long,
        )
        h_seq = torch.randn(2, 8, 32)
        aud_seq = torch.randn(2, 8, 12)
        valid_m = torch.tensor(
            [[True] * 8, [True, True, True, True, True, True, False, False]]
        )

        # Capture real (p_copy, arrow_one_hot) tensors passed to torch.bmm in L=8 & L=1.
        bmm_calls: list[tuple[torch.Tensor, torch.Tensor]] = []
        orig_bmm = torch.bmm

        def _spy_bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            bmm_calls.append((a.detach().clone(), b.detach().clone()))
            return orig_bmm(a, b)

        with _mock.patch.object(models.torch, "bmm", side_effect=_spy_bmm):
            _h_out, delta_full, _ = mem(h_seq, aud_seq, prev_toks, valid_mask=valid_m)
            # Incremental L=1 steps (t=0, t=1, t=2).
            _, _, st0 = mem(h_seq[:, 0:1], aud_seq[:, 0:1], prev_toks[:, 0:1])
            _, _, st1 = mem(
                h_seq[:, 1:2], aud_seq[:, 1:2], prev_toks[:, 1:2], memory_state=st0
            )
            _, _, _ = mem(
                h_seq[:, 2:3], aud_seq[:, 2:3], prev_toks[:, 2:3], memory_state=st1
            )

        self.assertEqual(delta_full.dtype, torch.float32)
        self.assertGreaterEqual(len(bmm_calls), 3)
        # Verify exact <= 1e-6 equivalence vs reference scatter_add for full + L=1 calls.
        expected_past = [
            prev_toks[:, 1:],
            prev_toks[:, 1:2],
            prev_toks[:, 1:3],
        ]
        for (p_copy, one_hot), past_arr in zip(bmm_calls, expected_past, strict=True):
            safe_arr = past_arr.clamp(0, constants.N_ARROW_CLASSES - 1)
            ref_scatter = p_copy.new_zeros(
                (p_copy.shape[0], p_copy.shape[1], constants.N_ARROW_CLASSES)
            ).scatter_add(
                -1,
                safe_arr.unsqueeze(1).expand(-1, p_copy.shape[1], -1),
                p_copy,
            )
            actual_bmm = orig_bmm(p_copy, one_hot)
            torch.testing.assert_close(actual_bmm, ref_scatter, atol=1e-6, rtol=1e-6)

        # Verify CPU bfloat16 autocast end-to-end (train, k4_tta=False eval, L=1 free-run).
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ds_base = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=3,
                context_len=16,
                batch_size=4,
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
            bf16_specs = [
                (
                    "ddc_mem_bf16",
                    ds_base,
                    config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_DDC,
                        lstm_units=32,
                        lstm_layers=1,
                        dropout_rate=0.0,
                        use_motif_v3_attention=True,
                        use_motif_v3_pointer_copy=True,
                        motif_v3_dim=16,
                        use_biaudio_encoder=True,
                        biaudio_layers=1,
                        use_ddc_step_mert=True,
                        mert_dim=_SMALL_MERT_DIM,
                        ddc_step_mert_bottleneck_dim=16,
                        use_causal_song_memory=True,
                        causal_song_memory_dim=16,
                    ),
                ),
                (
                    "itgpt_mem_bf16",
                    dataclasses.replace(ds_base, use_motif_v3_prev_cont=True),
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
                        use_abs_pos=False,
                        use_aligned_audio_fusion=True,
                        use_factored_step_input=True,
                        prophetnet_horizons=1,
                        history_dropout_max=0.0,
                        history_dropout_warmup_steps=1,
                        mert_dim=_SMALL_MERT_DIM,
                        use_motif_v3_attention=True,
                        use_motif_v3_pointer_copy=True,
                        motif_v3_dim=16,
                        use_biaudio_encoder=True,
                        biaudio_layers=1,
                        use_causal_song_memory=True,
                        causal_song_memory_dim=16,
                    ),
                ),
            ]
            dev = torch.device("cpu")
            for name, ds_cfg, mc_cfg in bf16_specs:
                with self.subTest(model=name):
                    exp = config.SelectionExperimentConfig(
                        dataset=ds_cfg, model=mc_cfg, run=config.SelectionRunConfig()
                    )
                    m_bf16 = models.build_selection_model(exp)
                    m_bf16.train()
                    val_ch = datasets.load_selection_split(ds_cfg, split="val")[0]
                    n = val_ch.n_steps
                    codes0 = val_ch.get_mirrored_arrow_codes(0)
                    prev0 = np.empty((1, n), dtype=np.int64)
                    prev0[0, 0] = constants.START_TOKEN_ID
                    prev0[0, 1:] = codes0[:-1]
                    aux0 = datasets.build_aux_features(val_ch, ds_cfg, mirror_mode=0)[
                        np.newaxis
                    ]
                    cf0, ct0, cv0 = val_ch.get_motif_v3_candidates(
                        ds_cfg,
                        mirror_mode=0,
                        top_k=config.effective_motif_top_k(ds_cfg, mc_cfg),
                    )
                    if mc_cfg.model_type == constants.MODEL_TYPE_DDC:
                        aud_t = torch.from_numpy(
                            val_ch.get_ddcl_mert_pooled(radius=ds_cfg.audio_radius)[
                                np.newaxis
                            ]
                        )
                    else:
                        aud_t = torch.from_numpy(
                            datasets.gather_step_audio_windows(
                                val_ch.load_song_audio(),
                                val_ch.times_sec,
                                radius=ds_cfg.audio_radius,
                            )[np.newaxis]
                        )
                    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                        out_tr = m_bf16(
                            torch.from_numpy(prev0),
                            torch.from_numpy(aux0),
                            step_audio=aud_t,
                            motif_cand_feats=torch.from_numpy(cf0[np.newaxis]),
                            motif_cand_targets=torch.from_numpy(ct0[np.newaxis]),
                            motif_cand_valid=torch.from_numpy(cv0[np.newaxis]),
                        )
                        loss_tr = out_tr["logits"].sum()
                    loss_tr.backward()
                    self.assertEqual(out_tr["logits"].dtype, torch.float32)
                    self.assertTrue(torch.isfinite(out_tr["logits"]).all())

                    m_bf16.eval()
                    rep_bf16 = evaluation.evaluate_selection_charts(
                        m_bf16,
                        [val_ch],
                        exp,
                        device=dev,
                        k4_tta=False,
                        precision="bf16",
                    )
                    self.assertTrue(np.isfinite(rep_bf16["micro"]["loss"]))

                    if mc_cfg.model_type == constants.MODEL_TYPE_DDC:
                        # Explicit L=1 free-run decoding under CPU bfloat16 autocast.
                        fr_seq = evaluation.generate_chart_autoregressive(
                            m_bf16,
                            val_ch,
                            exp,
                            device=dev,
                            greedy=True,
                            enforce_validity=True,
                            precision="bf16",
                        )
                        self.assertEqual(fr_seq.shape, (n,))


if __name__ == "__main__":
    unittest.main()
