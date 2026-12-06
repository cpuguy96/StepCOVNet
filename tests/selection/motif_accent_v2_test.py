from __future__ import annotations

import dataclasses
import os
import pathlib
import tempfile
import unittest

import numpy as np
import torch

from scripts import eval_selection_ensemble
from stepcovnet.selection import (
    config,
    constants,
    datasets,
    evaluation,
    models,
    trainers,
)
from tests.selection._selection_test_helpers import (
    _SMALL_DDCL_MERT_HIDDEN,
    _SMALL_MERT_DIM,
    _write_synthetic_selection_dataset,
)


class MotifAccentV2IntegrationTest(unittest.TestCase):
    def test_config_slices_validation_and_json_roundtrip(self) -> None:
        ds = config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type="mert",
            use_beat_phase=True,
            use_hold_state_input=True,
            use_panel_recency_input=True,
            use_difficulty_input=True,
            use_density_input=True,
            use_mert_accent_input=True,
            use_motif_input=True,
            motif_min_lag_beats=4.0,
            motif_min_sim=0.80,
            motif_dropout_prob=0.25,
        )
        # 2 + 1 + 4 + 4 + 2 + 1 + 6 + 40 = 60
        self.assertEqual(ds.aux_dim, 60)
        self.assertEqual(ds.mert_accent_slice, (14, 20))
        self.assertEqual(ds.motif_slice, (20, 60))
        # Bidirectional audio_aux_indices includes mert_accent (non-causal)
        # and excludes causal hold_state, panel_recency, and motif slices.
        aud_idx = set(ds.audio_aux_indices)
        for col in range(14, 20):
            self.assertIn(col, aud_idx)
        for col in range(20, 60):
            self.assertNotIn(col, aud_idx)

        exp = config.SelectionExperimentConfig(
            dataset=ds,
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                use_ddcl_future_rhythm=True,
                use_ddcl_target_aux_skip=True,
            ),
            run=config.SelectionRunConfig(),
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "cfg.json"
            exp.to_json(p)
            loaded = config.SelectionExperimentConfig.from_json(p)
            self.assertTrue(loaded.dataset.use_mert_accent_input)
            self.assertTrue(loaded.dataset.use_motif_input)
            self.assertAlmostEqual(loaded.dataset.motif_min_sim, 0.80)
            self.assertAlmostEqual(loaded.dataset.motif_dropout_prob, 0.25)
            self.assertTrue(loaded.model.use_ddcl_target_aux_skip)

        with self.assertRaises(ValueError):
            config.SelectionDatasetConfig(
                training_index_path="idx.json", motif_min_lag_beats=0.0
            )
        with self.assertRaises(ValueError):
            config.SelectionDatasetConfig(
                training_index_path="idx.json", motif_min_sim=1.0
            )
        with self.assertRaises(ValueError):
            config.SelectionDatasetConfig(
                training_index_path="idx.json", motif_dropout_prob=1.5
            )
        with self.assertRaises(ValueError):
            config.SelectionDatasetConfig(
                training_index_path="idx.json", motif_version=4
            )
        with self.assertRaises(ValueError):
            config.SelectionDatasetConfig(training_index_path="idx.json", motif_top_k=0)
        with self.assertRaises(ValueError):
            config.SelectionDatasetConfig(
                training_index_path="idx.json", motif_fallback_min_lag_beats=-1.0
            )
        with self.assertRaises(ValueError):
            config.SelectionModelConfig(ddcl_target_aux_skip_dim=0)

        # Motif v2 config width & JSON roundtrip.
        ds_v2 = config.SelectionDatasetConfig(
            training_index_path="idx.json",
            use_beat_phase=True,
            use_hold_state_input=True,
            use_panel_recency_input=True,
            use_difficulty_input=True,
            use_density_input=True,
            use_mert_accent_input=True,
            use_motif_input=True,
            motif_version=2,
            motif_top_k=5,
            motif_fallback_min_lag_beats=2.0,
        )
        self.assertEqual(ds_v2.motif_feature_dim, constants.MOTIF_V2_FEATURE_DIM)
        self.assertEqual(ds_v2.aux_dim, 104)
        self.assertEqual(ds_v2.motif_slice, (20, 104))
        self.assertEqual(ds_v2.active_motif_top_k, 5)
        self.assertAlmostEqual(ds_v2.active_motif_fallback_min_lag_beats or 0.0, 2.0)

        exp_v2 = config.SelectionExperimentConfig(
            dataset=ds_v2,
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                use_ddcl_future_rhythm=True,
                use_ddcl_target_aux_skip=True,
                ddcl_target_aux_skip_dim=128,
            ),
            run=config.SelectionRunConfig(),
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "cfg_v2.json"
            exp_v2.to_json(p)
            loaded_v2 = config.SelectionExperimentConfig.from_json(p)
            self.assertEqual(loaded_v2.dataset.motif_version, 2)
            self.assertEqual(loaded_v2.dataset.motif_top_k, 5)
            self.assertAlmostEqual(loaded_v2.dataset.motif_fallback_min_lag_beats, 2.0)
            self.assertEqual(loaded_v2.model.ddcl_target_aux_skip_dim, 128)

    def test_ddcl_motif_accent_train_eval_grounding_freerun_and_ensemble(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            index_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            out_dir = root / "ddcl_motif_accent"
            exp = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(index_path),
                    data_root=str(root),
                    audio_feature_type="mert",
                    audio_radius=3,
                    context_len=16,
                    ddcl_audio_steps=4,
                    use_beat_phase=True,
                    use_hold_state_input=True,
                    use_panel_recency_input=True,
                    use_difficulty_input=True,
                    use_density_input=True,
                    use_mert_accent_input=True,
                    use_motif_input=True,
                    motif_min_lag_beats=2.0,
                    motif_min_sim=0.5,
                    motif_dropout_prob=0.5,
                    batch_size=4,
                    audio_cache_dtype="float16",
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDCL,
                    lstm_units=16,
                    lstm_layers=1,
                    convlstm_filters=(4, 8),
                    fc_dims=(16, 16),
                    fc_dropout=0.0,
                    lstm_dropout=0.0,
                    use_ddcl_future_rhythm=True,
                    use_ddcl_target_aux_skip=True,
                    mert_dim=_SMALL_MERT_DIM,
                    ddcl_mert_hidden_dim=_SMALL_DDCL_MERT_HIDDEN,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    note_kind_aux_loss_weight=0.2,
                    note_kind_class_weights=(1.0, 1.5, 1.5, 1.0, 1.0),
                    model_output_dir=str(out_dir),
                ),
            )
            val_charts = datasets.load_selection_split(exp.dataset, split="val")
            aux_clean = datasets.build_aux_features(val_charts[0], exp.dataset)
            aux_zeros = datasets.build_aux_features(
                val_charts[0], exp.dataset, audio_corruption="zeros"
            )
            self.assertEqual(aux_clean.shape[1], exp.dataset.aux_dim)
            acc_sl = exp.dataset.mert_accent_slice
            mot_sl = exp.dataset.motif_slice
            assert acc_sl is not None and mot_sl is not None
            np.testing.assert_array_equal(aux_zeros[:, acc_sl[0] : acc_sl[1]], 0.0)
            np.testing.assert_array_equal(aux_zeros[:, mot_sl[0] : mot_sl[1]], 0.0)

            # Verify cached clean lookup returns identical object on second call.
            acc_1 = val_charts[0].get_mert_accent_features(radius=3)
            acc_2 = val_charts[0].get_mert_accent_features(radius=3)
            self.assertIs(acc_1, acc_2)
            idx_1 = val_charts[0].get_motif_index(min_lag_beats=2.0, min_sim=0.5)
            idx_2 = val_charts[0].get_motif_index(min_lag_beats=2.0, min_sim=0.5)
            self.assertIs(idx_1, idx_2)

            summary = trainers.train_selection(exp, device="cpu", precision="fp32")
            self.assertTrue(np.isfinite(summary["best_val_loss"]))

            # Verify motif_dropout_prob=1.0 actually zeroes motif columns during
            # training so target_aux_proj[:, mot_lo:mot_hi] receives zero gradient.
            exp_drop0 = config.SelectionExperimentConfig.from_dict(exp.as_dict())
            exp_drop0.dataset.motif_min_sim = 0.0
            exp_drop0.dataset.motif_dropout_prob = 0.0
            exp_drop0.run.weight_decay = 0.0
            exp_drop0.run.model_output_dir = str(root / "ddcl_md0")
            exp_drop1 = config.SelectionExperimentConfig.from_dict(exp.as_dict())
            exp_drop1.dataset.motif_min_sim = 0.0
            exp_drop1.dataset.motif_dropout_prob = 1.0
            exp_drop1.run.weight_decay = 0.0
            exp_drop1.run.model_output_dir = str(root / "ddcl_md1")
            trainers.train_selection(exp_drop0, device="cpu", precision="fp32")
            trainers.train_selection(exp_drop1, device="cpu", precision="fp32")
            m0, _, _ = models.load_selection_checkpoint(
                root / "ddcl_md0" / "last.pt", device="cpu"
            )
            m1, _, _ = models.load_selection_checkpoint(
                root / "ddcl_md1" / "last.pt", device="cpu"
            )
            assert isinstance(m0, models.DdclSelectionModel)
            assert isinstance(m1, models.DdclSelectionModel)
            self.assertIsNotNone(m0.target_aux_proj)
            assert m0.target_aux_proj is not None and m1.target_aux_proj is not None
            self.assertEqual(m0.target_aux_proj.weight.shape, (64, exp.dataset.aux_dim))
            self.assertFalse(
                torch.allclose(
                    m0.target_aux_proj.weight[:, mot_sl[0] : mot_sl[1]],
                    m1.target_aux_proj.weight[:, mot_sl[0] : mot_sl[1]],
                )
            )

            # Full grounding + free-run generation check.
            trained, loaded_exp, _ = models.load_selection_checkpoint(
                out_dir / "best.pt", device="cpu"
            )
            g_rep = evaluation.diagnose_selection_grounding(
                trained, val_charts, loaded_exp, device=torch.device("cpu")
            )
            self.assertTrue(np.isfinite(g_rep["modes"]["none"]["micro"]["loss"]))
            self.assertTrue(np.isfinite(g_rep["modes"]["zeros"]["micro"]["loss"]))

            # Free-run generation must NOT depend on chart.arrow_codes (causal only!).
            ch_gt = val_charts[0]
            ch_zero_arrows = dataclasses.replace(
                ch_gt, arrow_codes=np.zeros_like(ch_gt.arrow_codes)
            )
            gen_a = evaluation.generate_chart_autoregressive(
                trained, ch_gt, loaded_exp, device=torch.device("cpu"), greedy=True
            )
            gen_b = evaluation.generate_chart_autoregressive(
                trained,
                ch_zero_arrows,
                loaded_exp,
                device=torch.device("cpu"),
                greedy=True,
            )
            np.testing.assert_array_equal(gen_a, gen_b)

            # Ensemble free-run with motif-enabled checkpoint runs cleanly.
            ens_state = eval_selection_ensemble._init_member_state(
                trained, loaded_exp, ch_zero_arrows, device=torch.device("cpu")
            )
            self.assertIsNotNone(ens_state.motif_idx)
            ens_logits = eval_selection_ensemble._step_member_logits(
                ens_state,
                0,
                generated=[],
                holding=np.zeros((constants.N_PANELS,), dtype=np.float32),
                last_active_beat=np.zeros((constants.N_PANELS,), dtype=np.float64),
                has_active=np.zeros((constants.N_PANELS,), dtype=bool),
                device=torch.device("cpu"),
            )
            self.assertEqual(ens_logits.shape, (constants.N_ARROW_CLASSES,))
            self.assertTrue(np.all(np.isfinite(ens_logits)))

    def test_ddcl_motif_v2_train_eval_freerun_and_ensemble(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            index_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            out_dir = root / "ddcl_motif_v2"
            exp = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(index_path),
                    data_root=str(root),
                    audio_feature_type="mert",
                    audio_radius=3,
                    context_len=16,
                    ddcl_audio_steps=4,
                    use_beat_phase=True,
                    use_hold_state_input=True,
                    use_panel_recency_input=True,
                    use_difficulty_input=True,
                    use_density_input=True,
                    use_mert_accent_input=True,
                    use_motif_input=True,
                    motif_version=2,
                    motif_min_lag_beats=4.0,
                    motif_min_sim=0.5,
                    motif_top_k=5,
                    motif_fallback_min_lag_beats=2.0,
                    motif_dropout_prob=0.25,
                    batch_size=4,
                    audio_cache_dtype="float16",
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDCL,
                    lstm_units=16,
                    lstm_layers=1,
                    convlstm_filters=(4, 8),
                    fc_dims=(16, 16),
                    fc_dropout=0.0,
                    lstm_dropout=0.0,
                    use_ddcl_future_rhythm=True,
                    use_ddcl_target_aux_skip=True,
                    ddcl_target_aux_skip_dim=128,
                    mert_dim=_SMALL_MERT_DIM,
                    ddcl_mert_hidden_dim=_SMALL_DDCL_MERT_HIDDEN,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    note_kind_aux_loss_weight=0.2,
                    note_kind_class_weights=(1.0, 1.5, 1.5, 1.0, 1.0),
                    model_output_dir=str(out_dir),
                ),
            )
            summary = trainers.train_selection(exp, device="cpu", precision="fp32")
            self.assertTrue(np.isfinite(summary["best_val_loss"]))

            trained, loaded_exp, _ = models.load_selection_checkpoint(
                out_dir / "best.pt", device="cpu"
            )
            assert isinstance(trained, models.DdclSelectionModel)
            assert trained.target_aux_proj is not None
            self.assertEqual(trained.target_aux_proj.weight.shape, (128, 104))
            self.assertEqual(loaded_exp.dataset.motif_version, 2)

            val_charts = datasets.load_selection_split(loaded_exp.dataset, split="val")
            ch_gt = val_charts[0]
            aux_v2_a = datasets.build_aux_features(
                ch_gt, loaded_exp.dataset, mirror_mode=1
            )
            aux_v2_b = datasets.build_aux_features(
                ch_gt, loaded_exp.dataset, mirror_mode=1
            )
            self.assertIs(aux_v2_a, aux_v2_b)
            ch_zero = dataclasses.replace(
                ch_gt, arrow_codes=np.zeros_like(ch_gt.arrow_codes)
            )
            self.assertEqual(len(ch_zero._aux_cache), 0)
            aux_zero_clean = datasets.build_aux_features(
                ch_zero, loaded_exp.dataset, mirror_mode=1
            )
            self.assertIsNot(aux_v2_a, aux_zero_clean)
            gen_a = evaluation.generate_chart_autoregressive(
                trained, ch_gt, loaded_exp, device=torch.device("cpu"), greedy=True
            )
            gen_b = evaluation.generate_chart_autoregressive(
                trained, ch_zero, loaded_exp, device=torch.device("cpu"), greedy=True
            )
            np.testing.assert_array_equal(gen_a, gen_b)

            ens_state = eval_selection_ensemble._init_member_state(
                trained, loaded_exp, ch_zero, device=torch.device("cpu")
            )
            assert ens_state.motif_idx is not None
            self.assertIsNotNone(ens_state.motif_idx.cand_idx)
            ens_logits = eval_selection_ensemble._step_member_logits(
                ens_state,
                0,
                generated=[],
                holding=np.zeros((constants.N_PANELS,), dtype=np.float32),
                last_active_beat=np.zeros((constants.N_PANELS,), dtype=np.float64),
                has_active=np.zeros((constants.N_PANELS,), dtype=bool),
                device=torch.device("cpu"),
            )
            self.assertEqual(ens_logits.shape, (constants.N_ARROW_CLASSES,))
            self.assertTrue(np.all(np.isfinite(ens_logits)))

    def test_itgpt_mert_motif_v2_aux_head_skip_causal_no_leak_and_freerun(
        self,
    ) -> None:
        """ITGPT Motif v2 + aux_head_skip is strictly causal and leak-free."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            out_dir = root / "itgpt_v2_out"
            exp = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(idx_path),
                    data_root=str(root),
                    audio_feature_type="mert",
                    audio_radius=2,
                    context_len=16,
                    batch_size=2,
                    use_beat_phase=True,
                    use_hold_state_input=True,
                    use_panel_recency_input=True,
                    use_density_input=True,
                    use_difficulty_input=True,
                    use_mert_accent_input=True,
                    use_motif_input=True,
                    motif_version=2,
                    motif_top_k=5,
                    motif_fallback_min_lag_beats=2.0,
                    motif_dropout_prob=0.25,
                ),
                model=config.SelectionModelConfig(
                    model_type="itgpt_transformer",
                    d_model=32,
                    n_heads=4,
                    n_audio_layers=1,
                    n_pre_cross_layers=1,
                    n_cross_layers=1,
                    n_post_cross_layers=1,
                    dropout_rate=0.0,
                    audio_dropout=0.0,
                    use_rvq=False,
                    use_mert_attack_sustain=True,
                    use_abs_pos=False,
                    use_aligned_audio_fusion=True,
                    use_factored_step_input=True,
                    use_itgpt_aux_head_skip=True,
                    itgpt_aux_head_skip_dim=64,
                    prophetnet_horizons=1,
                    history_dropout_max=0.0,
                    history_dropout_warmup_steps=1,
                    mert_dim=_SMALL_MERT_DIM,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    rdrop_kl_weight=0.5,
                    panel_aux_loss_weight=0.15,
                    note_kind_aux_loss_weight=0.2,
                    note_kind_class_weights=(1.0, 1.5, 1.5, 1.0, 1.0),
                    model_output_dir=str(out_dir),
                ),
            )
            summary = trainers.train_selection(exp, device="cpu", precision="fp32")
            self.assertTrue(np.isfinite(summary["best_val_loss"]))

            trained, loaded_exp, _ = models.load_selection_checkpoint(
                out_dir / "best.pt", device="cpu"
            )
            assert isinstance(trained, models.ItgptSelectionModel)
            self.assertIsNotNone(trained.aux_head_skip)
            self.assertEqual(loaded_exp.dataset.aux_dim, 104)

            # Default config keeps aux_head_skip disabled for backward compatibility.
            default_model = models.ItgptSelectionModel(
                aux_dim=104,
                audio_feature_type="mert",
                context_len=16,
                audio_radius=2,
                d_model=32,
                n_heads=4,
                n_audio_layers=1,
                n_pre_cross_layers=1,
                n_cross_layers=1,
                n_post_cross_layers=1,
                use_rvq=False,
            )
            self.assertIsNone(default_model.aux_head_skip)

            # Audio encoder must ignore motif, hold_state, and panel_recency slices.
            trained.eval()
            torch.manual_seed(0)
            prev_t = torch.randint(0, constants.VOCAB_SIZE, (1, 12), dtype=torch.long)
            aux_a = torch.randn((1, 12, 104), dtype=torch.float32)
            aux_b = aux_a.clone()
            for sl in (
                loaded_exp.dataset.hold_state_slice,
                loaded_exp.dataset.panel_recency_slice,
                loaded_exp.dataset.motif_slice,
            ):
                assert sl is not None
                aux_b[:, :, sl[0] : sl[1]] += 7.5
            step_aud = torch.randn((1, 12, 5, _SMALL_MERT_DIM), dtype=torch.float32)
            valid_m = torch.ones((1, 12), dtype=torch.bool)
            with torch.no_grad():
                ctx_a, _ = trained.encode_audio_context(
                    step_aud, aux_a, valid_mask=valid_m
                )
                ctx_b, _ = trained.encode_audio_context(
                    step_aud, aux_b, valid_mask=valid_m
                )
                torch.testing.assert_close(ctx_a, ctx_b, atol=0.0, rtol=0.0)

                # Strict causality: mutating step_aux / prev_tokens after k=5
                # must leave logits[:, :6] bit-exact identical.
                prev_fut = prev_t.clone()
                prev_fut[:, 6:] = (prev_fut[:, 6:] + 13) % constants.VOCAB_SIZE
                aux_fut = aux_a.clone()
                aux_fut[:, 6:, :] += 5.0
                out_a = trained(
                    prev_t,
                    aux_a,
                    step_aux=aux_a,
                    audio_ctx=ctx_a,
                    valid_mask=valid_m,
                )["logits"]
                out_fut = trained(
                    prev_fut,
                    aux_a,
                    step_aux=aux_fut,
                    audio_ctx=ctx_a,
                    valid_mask=valid_m,
                )["logits"]
                torch.testing.assert_close(
                    out_a[:, :6], out_fut[:, :6], atol=1e-6, rtol=1e-6
                )

            val_charts = datasets.load_selection_split(loaded_exp.dataset, split="val")
            ch_gt = val_charts[0]
            ch_zero = dataclasses.replace(
                ch_gt, arrow_codes=np.zeros_like(ch_gt.arrow_codes)
            )
            gen_a = evaluation.generate_chart_autoregressive(
                trained, ch_gt, loaded_exp, device=torch.device("cpu"), greedy=True
            )
            gen_b = evaluation.generate_chart_autoregressive(
                trained, ch_zero, loaded_exp, device=torch.device("cpu"), greedy=True
            )
            np.testing.assert_array_equal(gen_a, gen_b)

            ens_state = eval_selection_ensemble._init_member_state(
                trained, loaded_exp, ch_zero, device=torch.device("cpu")
            )
            ens_logits = eval_selection_ensemble._step_member_logits(
                ens_state,
                0,
                generated=[],
                holding=np.zeros((constants.N_PANELS,), dtype=np.float32),
                last_active_beat=np.zeros((constants.N_PANELS,), dtype=np.float64),
                has_active=np.zeros((constants.N_PANELS,), dtype=bool),
                device=torch.device("cpu"),
            )
            self.assertEqual(ens_logits.shape, (constants.N_ARROW_CLASSES,))
            self.assertTrue(np.all(np.isfinite(ens_logits)))

    def test_mert_mirror_dir_and_posix_mmap_zero_copy(self) -> None:
        """STEPCOVNET_MERT_MIRROR_DIR resolves float16 2D MERT via read-only mmap."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "final_data"
            root.mkdir()
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True
            )
            mirror_root = pathlib.Path(tmp) / "ext4_mirror"
            for src_npy in root.rglob("*.mert.npy"):
                rel = src_npy.relative_to(root)
                dst = mirror_root / root.name / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                arr = np.load(src_npy)
                if arr.ndim == 3:
                    arr = arr.mean(axis=1)
                np.save(dst, arr.astype(np.float16))

            ds_cfg = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=2,
                context_len=16,
                audio_cache_dtype="float16",
                lazy_audio_cache_size=8,
            )
            old_env = os.environ.get("STEPCOVNET_MERT_MIRROR_DIR")
            try:
                os.environ["STEPCOVNET_MERT_MIRROR_DIR"] = str(mirror_root)
                charts = datasets.load_selection_split(ds_cfg, split="train")
                aud = charts[0].load_song_audio()
                assert aud is not None
                self.assertEqual(aud.dtype, np.float16)
                self.assertEqual(aud.ndim, 2)
                self.assertFalse(aud.flags.writeable)
                if os.name == "posix":
                    self.assertIsInstance(aud, np.memmap)
                win = datasets.gather_step_audio_windows(
                    aud, charts[0].times_sec[:8], radius=2
                )
                self.assertEqual(win.dtype, np.float16)
                self.assertEqual(win.shape, (8, 5, constants.MERT_DIM))
            finally:
                if old_env is None:
                    os.environ.pop("STEPCOVNET_MERT_MIRROR_DIR", None)
                else:
                    os.environ["STEPCOVNET_MERT_MIRROR_DIR"] = old_env

    def test_ddc_motif_v2_aux_head_skip_causal_and_skip_step_audio(self) -> None:
        """Verify DDC aux-head skip causality, incremental parity, and no step_audio."""
        with tempfile.TemporaryDirectory() as tmp:
            idx_path = _write_synthetic_selection_dataset(
                pathlib.Path(tmp), with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ds_cfg = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=tmp,
                audio_feature_type=constants.AUDIO_TYPE_MERT,
                audio_radius=2,
                context_len=16,
                use_beat_phase=True,
                use_hold_state_input=True,
                use_panel_recency_input=True,
                use_difficulty_input=True,
                use_density_input=True,
                use_mert_accent_input=True,
                use_motif_input=True,
                motif_version=2,
                motif_top_k=3,
                motif_fallback_min_lag_beats=2.0,
                batch_size=2,
            )
            mc_cfg = config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDC,
                lstm_units=32,
                lstm_layers=2,
                dropout_rate=0.0,
                use_bag_of_arrows=True,
                use_ddc_aux_head_skip=True,
                ddc_aux_head_skip_dim=24,
            )
            exp = config.SelectionExperimentConfig(
                dataset=ds_cfg,
                model=mc_cfg,
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    model_output_dir=str(pathlib.Path(tmp) / "out_ddc_v2"),
                ),
            )
            charts = datasets.load_selection_split(ds_cfg, split="train")
            rng = np.random.default_rng(7)
            batch_no_aud = datasets.sample_sequence_batch(
                charts, ds_cfg, rng, batch_size=2, include_step_audio=False
            )
            self.assertNotIn("step_audio", batch_no_aud)

            model = models.build_selection_model(exp)
            self.assertIsNotNone(model.aux_head_skip)
            model.eval()

            prev_t = torch.from_numpy(batch_no_aud["prev_tokens"][:1, :10])
            aux_t = torch.from_numpy(batch_no_aud["aux"][:1, :10])
            with torch.no_grad():
                full_logits = model(prev_t, aux_t)["logits"]

                # Strict causality: perturbing t=5..9 must not alter t=0..4
                aux_pert = aux_t.clone()
                aux_pert[:, 5:, :] = aux_pert[:, 5:, :] + 3.5
                prev_pert = prev_t.clone()
                prev_pert[:, 5:] = 7
                pert_logits = model(prev_pert, aux_pert)["logits"]
                self.assertTrue(
                    torch.allclose(full_logits[:, :5], pert_logits[:, :5], atol=1e-5)
                )

                # Incremental hidden-state parity step-by-step
                hidden = None
                inc_steps = []
                for t in range(10):
                    out_t = model(
                        prev_t[:, t : t + 1], aux_t[:, t : t + 1], hidden=hidden
                    )
                    hidden = out_t["hidden"]
                    inc_steps.append(out_t["logits"])
                inc_logits = torch.cat(inc_steps, dim=1)
                self.assertTrue(torch.allclose(full_logits, inc_logits, atol=1e-5))

            # Full train + free-run smoke test
            trainers.train_selection(exp, device=torch.device("cpu"))
            gen = evaluation.generate_chart_autoregressive(
                model,
                charts[0],
                exp,
                device=torch.device("cpu"),
                greedy=True,
                enforce_validity=True,
            )
            self.assertEqual(gen.shape, (charts[0].n_steps,))


if __name__ == "__main__":
    unittest.main()
