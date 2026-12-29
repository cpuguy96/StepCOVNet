from __future__ import annotations

import dataclasses
import inspect
import os
import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet.stage2 import (
    config,
    constants,
    datasets,
    evaluation,
    hold_state,
    models,
    trainers,
)
from tests.stage2._fixtures import (
    _SMALL_DDCL_MERT_HIDDEN,
    _SMALL_MERT_DIM,
    _write_synthetic_selection_dataset,
)


class DdcStepMertTest(unittest.TestCase):
    def test_config_defaults_validation_and_legacy_ddc_unchanged(self) -> None:
        """Default use_ddc_step_mert=False preserves legacy DDC & MERT validation."""
        mc_def = config.SelectionModelConfig()
        self.assertFalse(mc_def.use_ddc_step_mert)
        self.assertEqual(mc_def.ddc_step_mert_dim, 128)
        self.assertAlmostEqual(mc_def.ddc_step_mert_dropout, 0.3)

        with self.assertRaises(ValueError):
            config.SelectionModelConfig(use_ddc_step_mert=True, ddc_step_mert_dim=0)
        with self.assertRaises(ValueError):
            config.SelectionModelConfig(
                use_ddc_step_mert=True, ddc_step_mert_dropout=1.0
            )
        with self.assertRaises(ValueError):
            config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path="idx.json", audio_feature_type="none"
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDC, use_ddc_step_mert=True
                ),
                run=config.SelectionRunConfig(),
            )
        with self.assertRaises(ValueError):
            config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path="idx.json", audio_feature_type="mel"
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDC, use_ddc_step_mert=True
                ),
                run=config.SelectionRunConfig(),
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            legacy_exp = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(idx_path),
                    data_root=str(root),
                    audio_feature_type="mert",
                    audio_radius=2,
                    context_len=16,
                    batch_size=2,
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDC,
                    lstm_units=32,
                    lstm_layers=2,
                    mert_dim=_SMALL_MERT_DIM,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=1,
                    eval_every_epochs=1,
                    mixed_precision=False,
                ),
            )
            legacy_mdl = models.build_selection_model(legacy_exp)
            assert isinstance(legacy_mdl, models.DdcSelectionModel)
            self.assertFalse(legacy_mdl.use_ddc_step_mert)
            self.assertIsNone(legacy_mdl.step_mert_norm)
            val_charts = datasets.load_selection_split(legacy_exp.dataset, split="val")
            rng = np.random.default_rng(11)
            batch_no_aud = datasets.sample_sequence_batch(
                val_charts,
                legacy_exp.dataset,
                rng,
                batch_size=2,
                include_step_audio=False,
            )
            self.assertNotIn("step_audio", batch_no_aud)
            out_legacy = legacy_mdl(
                torch.from_numpy(batch_no_aud["prev_tokens"]),
                torch.from_numpy(batch_no_aud["aux"]),
            )
            self.assertEqual(
                out_legacy["logits"].shape, (2, 16, constants.N_ARROW_CLASSES)
            )

            # Roundtrip with use_ddc_step_mert=True
            cfg_path = root / "ddc_mert.json"
            mert_exp = config.SelectionExperimentConfig(
                dataset=legacy_exp.dataset,
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDC,
                    lstm_units=32,
                    lstm_layers=2,
                    mert_dim=_SMALL_MERT_DIM,
                    use_ddc_step_mert=True,
                    ddc_step_mert_dim=24,
                    ddc_step_mert_dropout=0.2,
                ),
                run=legacy_exp.run,
            )
            mert_exp.to_json(cfg_path)
            loaded = config.SelectionExperimentConfig.from_json(cfg_path)
            self.assertTrue(loaded.model.use_ddc_step_mert)
            self.assertEqual(loaded.model.ddc_step_mert_dim, 24)
            self.assertAlmostEqual(loaded.model.ddc_step_mert_dropout, 0.2)

    def test_ddc_step_mert_biaudio_motif_v3_prev_cont_causality_parity_k4_and_grounding(
        self,
    ) -> None:
        """Verify DDC step MERT + BiAudio + Motif v3 prev_cont causality, parity, K4, grounding."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            out_dir = root / "ddc_step_mert"
            exp = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(idx_path),
                    data_root=str(root),
                    audio_feature_type="mert",
                    audio_radius=3,
                    context_len=32,
                    batch_size=2,
                    use_beat_phase=True,
                    use_hold_state_input=True,
                    use_panel_recency_input=True,
                    use_difficulty_input=True,
                    use_density_input=True,
                    use_mert_accent_input=True,
                    use_motif_input=True,
                    motif_version=3,
                    motif_min_lag_beats=1.0,
                    motif_min_sim=0.0,
                    motif_top_k=4,
                    motif_fallback_min_lag_beats=0.5,
                    use_motif_v3_prev_cont=True,
                    use_foot_stance_input=True,
                    use_sustain_to_next_input=True,
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDC,
                    lstm_units=32,
                    lstm_layers=2,
                    dropout_rate=0.0,
                    use_ddc_aux_head_skip=True,
                    ddc_aux_head_skip_dim=24,
                    mert_dim=_SMALL_MERT_DIM,
                    use_ddc_step_mert=True,
                    ddc_step_mert_dim=24,
                    ddc_step_mert_dropout=0.0,
                    use_motif_v3_attention=True,
                    use_motif_v3_pointer_copy=True,
                    motif_v3_dim=24,
                    use_biaudio_encoder=True,
                    biaudio_layers=2,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    model_output_dir=str(out_dir),
                ),
            )
            summary = trainers.train_selection(exp, device="cpu", precision="fp32")
            self.assertTrue(np.isfinite(summary["best_val_loss"]))

            trained, loaded_exp, _ = models.load_selection_checkpoint(
                out_dir / "best.pt", device="cpu"
            )
            assert isinstance(trained, models.DdcSelectionModel)
            self.assertTrue(trained.use_ddc_step_mert)
            self.assertIsNotNone(trained.biaudio_encoder)
            trained.eval()

            val_charts = datasets.load_selection_split(loaded_exp.dataset, split="val")
            ch_gt = val_charts[0]
            n = ch_gt.n_steps

            # sample_sequence_batch with pool_step_mert=True gathers compact (B, L, 2, D).
            rng = np.random.default_rng(77)
            seq_b = datasets.sample_sequence_batch(
                val_charts,
                loaded_exp.dataset,
                rng,
                batch_size=2,
                include_step_audio=True,
                pool_step_mert=True,
            )
            self.assertEqual(seq_b["step_audio"].shape, (2, 32, 2, _SMALL_MERT_DIM))
            self.assertEqual(
                seq_b["motif_cand_feats"].shape,
                (2, 32, 6, constants.MOTIF_V3_CAND_DIM),
            )

            # (a) Strict <= 1e-6 arrow/foot/motif causality across future steps >= k.
            k = min(8, n // 2)
            prev_t = torch.from_numpy(seq_b["prev_tokens"])
            aux_t = torch.from_numpy(seq_b["aux"])
            aud_t = torch.from_numpy(seq_b["step_audio"]).float()
            valid_m = torch.from_numpy(seq_b["valid_mask"])
            cf_t = torch.from_numpy(seq_b["motif_cand_feats"])
            ct_t = torch.from_numpy(seq_b["motif_cand_targets"])
            cv_t = torch.from_numpy(seq_b["motif_cand_valid"])

            prev_fut = prev_t.clone()
            prev_fut[:, k:] = (prev_fut[:, k:] + 9) % constants.N_ARROW_CLASSES
            aux_fut = aux_t.clone()
            if loaded_exp.dataset.foot_stance_slice is not None:
                f_lo, f_hi = loaded_exp.dataset.foot_stance_slice
                aux_fut[:, k:, f_lo:f_hi] += 1.0
            cf_fut = cf_t.clone()
            cf_fut[:, k:, :, :] += 1.5
            with torch.no_grad():
                out_a = trained(
                    prev_t,
                    aux_t,
                    step_audio=aud_t,
                    valid_mask=valid_m,
                    motif_cand_feats=cf_t,
                    motif_cand_targets=ct_t,
                    motif_cand_valid=cv_t,
                )["logits"]
                out_b = trained(
                    prev_fut,
                    aux_fut,
                    step_audio=aud_t,
                    valid_mask=valid_m,
                    motif_cand_feats=cf_fut,
                    motif_cand_targets=ct_t,
                    motif_cand_valid=cv_t,
                )["logits"]
                torch.testing.assert_close(
                    out_a[:, :k], out_b[:, :k], atol=1e-6, rtol=1e-6
                )

            # (b) <= 1e-5 teacher-forced vs incremental parity & free-run independence.
            tf_logits = evaluation.predict_chart_logits(
                trained, ch_gt, loaded_exp, device=torch.device("cpu")
            )
            state = evaluation._init_ensemble_member_state(
                trained, loaded_exp, ch_gt, device=torch.device("cpu")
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
                    generated=ch_gt.arrow_codes[:t],
                    holding=holding,
                    last_active_beat=last_active,
                    has_active=has_active,
                    device=torch.device("cpu"),
                    foot_state=foot_st,
                )
                code_t = int(ch_gt.arrow_codes[t])
                holding = hold_state.update_hold_state(holding, code_t)
                last_active, has_active = hold_state.update_panel_recency_state(
                    last_active, has_active, code_t, float(ch_gt.beats[t])
                )
                foot_st = hold_state.update_foot_stance_state(
                    foot_st, code_t, float(ch_gt.beats[t]), float(ch_gt.times_sec[t])
                )
            np.testing.assert_allclose(tf_logits, inc_logits, atol=1e-5, rtol=1e-5)

            ch_zero = dataclasses.replace(
                ch_gt, arrow_codes=np.zeros_like(ch_gt.arrow_codes)
            )
            np.testing.assert_array_equal(
                evaluation.generate_chart_autoregressive(
                    trained, ch_gt, loaded_exp, device=torch.device("cpu"), greedy=True
                ),
                evaluation.generate_chart_autoregressive(
                    trained,
                    ch_zero,
                    loaded_exp,
                    device=torch.device("cpu"),
                    greedy=True,
                ),
            )

            # (c) K4-TTA Klein-4 equivariance (atol=1e-4).
            ch_gt_lr = dataclasses.replace(
                ch_gt,
                arrow_codes=hold_state.mirror_arrow_codes(ch_gt.arrow_codes, 1),
                hold_states=hold_state.mirror_panel_features(ch_gt.hold_states, 1),
                panel_recency=(
                    hold_state.mirror_panel_features(ch_gt.panel_recency, 1)
                    if ch_gt.panel_recency is not None
                    else None
                ),
                foot_stance=(
                    hold_state.mirror_foot_stance_features(ch_gt.foot_stance, 1)
                    if ch_gt.foot_stance is not None
                    else None
                ),
            )
            k4_orig = evaluation.predict_chart_logits_k4_tta(
                trained, ch_gt, loaded_exp, device=torch.device("cpu")
            )
            k4_lr = evaluation.predict_chart_logits_k4_tta(
                trained, ch_gt_lr, loaded_exp, device=torch.device("cpu")
            )
            np.testing.assert_allclose(
                k4_orig, hold_state.mirror_class_distribution(k4_lr, 1), atol=1e-4
            )

            # (d) audio_corruption="shuffle" and "zeros" change logits (not audio-blind).
            shuf_logits = evaluation.predict_chart_logits(
                trained,
                ch_gt,
                loaded_exp,
                device=torch.device("cpu"),
                audio_corruption=constants.GROUNDING_SHUFFLE,
                corruption_seed=5,
            )
            zero_logits = evaluation.predict_chart_logits(
                trained,
                ch_gt,
                loaded_exp,
                device=torch.device("cpu"),
                audio_corruption=constants.GROUNDING_ZEROS,
            )
            self.assertGreater(float(np.max(np.abs(tf_logits - shuf_logits))), 1e-4)
            self.assertGreater(float(np.max(np.abs(tf_logits - zero_logits))), 1e-4)

    def test_ddcl_biaudio_encoder_causality_shape_and_forward_parity(self) -> None:
        """Verify DdclSelectionModel use_biaudio_encoder: shapes, <=1e-6 causality, <=1e-5 parity."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ds_cfg = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=2,
                context_len=16,
                ddcl_audio_steps=4,
                batch_size=2,
                use_beat_phase=True,
                use_hold_state_input=True,
                use_panel_recency_input=True,
                use_difficulty_input=True,
                use_density_input=True,
                use_mert_accent_input=True,
                use_motif_input=True,
                motif_version=2,
                motif_min_lag_beats=1.0,
                motif_min_sim=0.0,
                motif_fallback_min_lag_beats=0.5,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
            )
            base_mc = config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                lstm_units=16,
                lstm_layers=1,
                fc_dims=(16, 16),
                fc_dropout=0.0,
                lstm_dropout=0.0,
                mert_dim=_SMALL_MERT_DIM,
                ddcl_mert_hidden_dim=_SMALL_DDCL_MERT_HIDDEN,
                use_biaudio_encoder=False,
            )
            base_exp = config.SelectionExperimentConfig(
                dataset=ds_cfg, model=base_mc, run=config.SelectionRunConfig()
            )
            base_mdl = models.build_selection_model(base_exp)
            assert isinstance(base_mdl, models.DdclSelectionModel)
            self.assertFalse(base_mdl.use_biaudio_encoder)
            self.assertIsNone(base_mdl.biaudio_encoder)

            bi_mc = dataclasses.replace(
                base_mc, use_biaudio_encoder=True, biaudio_layers=2
            )
            bi_exp = config.SelectionExperimentConfig(
                dataset=ds_cfg,
                model=bi_mc,
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    model_output_dir=str(root / "ddcl_biaudio"),
                ),
            )
            trainers.train_selection(bi_exp, device="cpu", precision="fp32")
            bi_mdl, loaded_exp, _ = models.load_selection_checkpoint(
                root / "ddcl_biaudio" / "best.pt", device="cpu"
            )
            assert isinstance(bi_mdl, models.DdclSelectionModel)
            self.assertTrue(bi_mdl.use_biaudio_encoder)
            assert bi_mdl.biaudio_encoder is not None
            self.assertEqual(len(bi_mdl.biaudio_encoder.blocks), 2)
            self.assertEqual(
                bi_mdl.biaudio_encoder.audio_aux_dim, len(ds_cfg.audio_aux_indices)
            )
            bi_mdl.eval()

            val_charts = datasets.load_selection_split(loaded_exp.dataset, split="val")
            ch_gt = val_charts[0]
            n = ch_gt.n_steps
            batch = datasets.build_ddcl_step_examples(
                ch_gt, np.arange(n, dtype=np.int64), loaded_exp.dataset
            )
            prev_t = torch.from_numpy(batch["prev_tokens"])
            aux_t = torch.from_numpy(batch["aux"])
            past_t = torch.from_numpy(batch["past_audio"]).float()
            fut_t = torch.from_numpy(batch["future_audio"]).float()
            valid_m = prev_t != constants.BLANK_TOKEN_ID

            with torch.no_grad():
                direct_out = bi_mdl(
                    prev_t, aux_t, past_audio=past_t, future_audio=fut_t
                )["logits"]
                self.assertEqual(direct_out.shape, (n, constants.N_ARROW_CLASSES))

                # 1. BiAudio encoder strictly ignores all label-derived aux slices (<= 1e-6).
                aux_mut = aux_t.clone()
                for sl in (
                    loaded_exp.dataset.hold_state_slice,
                    loaded_exp.dataset.panel_recency_slice,
                    loaded_exp.dataset.motif_slice,
                    loaded_exp.dataset.foot_stance_slice,
                ):
                    assert sl is not None
                    aux_mut[:, :, sl[0] : sl[1]] += 5.0
                bi_a = bi_mdl.encode_biaudio_context(aux_t, valid_mask=valid_m)
                bi_b = bi_mdl.encode_biaudio_context(aux_mut, valid_mask=valid_m)
                self.assertEqual(bi_a.shape, (n, loaded_exp.dataset.context_len, 64))
                torch.testing.assert_close(bi_a, bi_b, atol=1e-6, rtol=1e-6)

            # 2. Strict <= 1e-6 future-arrow causality on chart predictions up to step k.
            k = n // 2
            fut_codes = ch_gt.arrow_codes.copy()
            fut_codes[k:] = (fut_codes[k:] + 13) % constants.N_ARROW_CLASSES
            ch_fut = dataclasses.replace(
                ch_gt,
                arrow_codes=fut_codes,
                hold_states=hold_state.compute_causal_hold_states(fut_codes),
                panel_recency=hold_state.compute_causal_panel_recency(
                    fut_codes, ch_gt.beats
                ),
                foot_stance=hold_state.compute_causal_foot_stance(
                    fut_codes, ch_gt.beats, ch_gt.times_sec
                ),
            )
            tf_orig = evaluation.predict_chart_logits(
                bi_mdl, ch_gt, loaded_exp, device=torch.device("cpu")
            )
            tf_fut = evaluation.predict_chart_logits(
                bi_mdl, ch_fut, loaded_exp, device=torch.device("cpu")
            )
            np.testing.assert_allclose(tf_orig[: k + 1], tf_fut[: k + 1], atol=1e-6)

            # 3. Direct batched forward == predict_chart_logits == incremental step-by-step (<= 1e-5).
            np.testing.assert_allclose(
                direct_out.numpy(), tf_orig, atol=1e-5, rtol=1e-5
            )
            state = evaluation._init_ensemble_member_state(
                bi_mdl, loaded_exp, ch_gt, device=torch.device("cpu")
            )
            holding = np.zeros((constants.N_PANELS,), dtype=np.float32)
            last_active = np.zeros((constants.N_PANELS,), dtype=np.float64)
            has_active = np.zeros((constants.N_PANELS,), dtype=bool)
            foot_st = hold_state.FootStanceState()
            inc_logits = np.zeros_like(tf_orig)
            for t in range(n):
                inc_logits[t] = evaluation._step_ensemble_member_logits(
                    state,
                    t,
                    generated=ch_gt.arrow_codes[:t],
                    holding=holding,
                    last_active_beat=last_active,
                    has_active=has_active,
                    device=torch.device("cpu"),
                    foot_state=foot_st,
                )
                code_t = int(ch_gt.arrow_codes[t])
                holding = hold_state.update_hold_state(holding, code_t)
                last_active, has_active = hold_state.update_panel_recency_state(
                    last_active, has_active, code_t, float(ch_gt.beats[t])
                )
                foot_st = hold_state.update_foot_stance_state(
                    foot_st, code_t, float(ch_gt.beats[t]), float(ch_gt.times_sec[t])
                )
            np.testing.assert_allclose(tf_orig, inc_logits, atol=1e-5, rtol=1e-5)

    def test_ddcl_mert_pooled_cache_parity_and_motif_v3_prewarm(self) -> None:
        """Verify pre-pooled MERT chart cache parity <=1e-5, mirror invariance, and Motif-v3 prewarm."""
        default_cap = (
            inspect.signature(datasets.precompute_selection_aux)
            .parameters["max_aux_cache_bytes"]
            .default
        )
        self.assertGreaterEqual(int(default_cap), 2 * 1024 * 1024 * 1024)

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ds_v3_f16 = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_cache_dtype="float16",
                audio_radius=3,
                context_len=16,
                ddcl_audio_steps=4,
                batch_size=2,
                use_beat_phase=True,
                use_hold_state_input=True,
                use_panel_recency_input=True,
                use_difficulty_input=True,
                use_density_input=True,
                use_mert_accent_input=True,
                use_motif_input=True,
                motif_version=3,
                motif_min_lag_beats=1.0,
                motif_min_sim=0.0,
                motif_top_k=4,
                motif_fallback_min_lag_beats=0.5,
                use_motif_v3_prev_cont=True,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
            )
            self.assertEqual(ds_v3_f16.aux_dim, 125)
            charts_f16 = datasets.load_selection_split(ds_v3_f16, split="train")
            ch = charts_f16[0]

            # Count song audio loads to confirm zero redundant MERT reloads after prewarm.
            orig_loader = ch._song_audio_loader
            assert orig_loader is not None
            load_calls = 0

            def _counting_loader() -> np.ndarray:
                nonlocal load_calls
                load_calls += 1
                return orig_loader()

            ch._song_audio_loader = _counting_loader

            with mock.patch.dict(
                os.environ,
                {"STEPCOVNET_AUX_CACHE_DIR": str(root / "aux_cache")},
            ):
                datasets.precompute_selection_aux(
                    [ch],
                    ds_v3_f16,
                    include_motif_v3=True,
                    motif_v3_top_k=4,
                    include_ddcl_mert_pooled=True,
                )
            self.assertEqual(len(ch._aux_cache), 4)
            self.assertEqual(len(ch._motif_v3_cand_cache), 4)
            self.assertIsNotNone(ch._mert_accent_cache)
            self.assertIsNotNone(ch._sustain_to_next_cache)
            self.assertIsNotNone(ch._motif_index_cache)
            self.assertIsNotNone(ch._ddcl_mert_pooled_cache)
            assert ch._ddcl_mert_pooled_cache is not None
            self.assertEqual(ch._ddcl_mert_pooled_cache[0], 3)
            self.assertEqual(ch._ddcl_mert_pooled_cache[1].dtype, np.float16)
            self.assertEqual(
                ch._ddcl_mert_pooled_cache[1].shape, (ch.n_steps, 2, _SMALL_MERT_DIM)
            )
            loads_after_prewarm = load_calls
            self.assertGreaterEqual(loads_after_prewarm, 1)

            # Warm batches across all 4 mirror modes must hit cache with 0 audio loads.
            step_idx = np.array([0, 1, ch.n_steps - 2, ch.n_steps - 1], dtype=np.int64)
            for mode in constants.MIRROR_MODES:
                b_cached = datasets.build_ddcl_step_examples(
                    ch, step_idx, ds_v3_f16, mirror_mode=mode, pool_ddcl_mert=True
                )
                self.assertEqual(b_cached["past_audio"].dtype, np.float16)
                self.assertEqual(
                    b_cached["motif_cand_feats"].shape,
                    (len(step_idx), 6, constants.MOTIF_V3_CAND_DIM),
                )
            self.assertEqual(load_calls, loads_after_prewarm)

            # Exact <= 1e-5 parity between cached pooled float32 and direct window pooling.
            ds_f32 = dataclasses.replace(ds_v3_f16, audio_cache_dtype="float32")
            charts_f32 = datasets.load_selection_split(ds_f32, split="val")
            ch32 = charts_f32[0]
            song_arr = ch32.load_song_audio()
            assert song_arr is not None
            ref_pooled = datasets.gather_ddcl_mert_pooled_windows(
                song_arr, ch32.times_sec, radius=ds_f32.audio_radius
            )
            cached_pooled = ch32.get_ddcl_mert_pooled(radius=ds_f32.audio_radius)
            np.testing.assert_allclose(cached_pooled, ref_pooled, atol=1e-6, rtol=1e-6)

            edge_idx = np.array(
                [0, 1, ch32.n_steps - 2, ch32.n_steps - 1], dtype=np.int64
            )
            b_fast = datasets.build_ddcl_step_examples(
                ch32, edge_idx, ds_f32, mirror_mode=2, pool_ddcl_mert=True
            )
            b_raw = datasets.build_ddcl_step_examples(
                ch32, edge_idx, ds_f32, mirror_mode=2, pool_ddcl_mert=False
            )
            exp_ddcl = config.SelectionExperimentConfig(
                dataset=ds_f32,
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDCL,
                    lstm_units=16,
                    lstm_layers=1,
                    fc_dims=(16, 16),
                    fc_dropout=0.0,
                    lstm_dropout=0.0,
                    mert_dim=_SMALL_MERT_DIM,
                    ddcl_mert_hidden_dim=_SMALL_DDCL_MERT_HIDDEN,
                ),
                run=config.SelectionRunConfig(),
            )
            mdl = models.build_selection_model(exp_ddcl)
            mdl.eval()
            with torch.no_grad():
                l_fast = mdl(
                    torch.from_numpy(b_fast["prev_tokens"]),
                    torch.from_numpy(b_fast["aux"]),
                    past_audio=torch.from_numpy(b_fast["past_audio"]),
                    future_audio=torch.from_numpy(b_fast["future_audio"]),
                )["logits"]
                l_raw = mdl(
                    torch.from_numpy(b_raw["prev_tokens"]),
                    torch.from_numpy(b_raw["aux"]),
                    past_audio=torch.from_numpy(b_raw["past_audio"]),
                    future_audio=torch.from_numpy(b_raw["future_audio"]),
                )["logits"]
                self.assertLessEqual((l_fast - l_raw).abs().max().item(), 1e-5)


if __name__ == "__main__":
    unittest.main()
