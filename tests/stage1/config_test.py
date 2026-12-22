from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

from stepcovnet.stage1 import config


class ItgptConfigTest(unittest.TestCase):
    def test_round_trip_json(self):
        experiment = config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(
                training_index_path="data/literature_fraxtil_exp/training_index_standard.json",
                max_beats=64,
                exclude_normalized_ids=["bad_song"],
                audio_feature_type="mert",
                n_frames_per_beat=24,
                mert_cache_suffix=".mert_l2_6_10.npy",
                secondary_mert_cache_suffix=".muq.npy",
                preserve_primary_layers=True,
                lazy_mert_cache_size=128,
            ),
            model=config.ItgptModelConfig(
                d_model=32,
                n_heads=4,
                n_enc_layers=1,
                beat_aux_head=True,
                use_song_progress=True,
                model_arch="bigla_conformer",
                use_audio_context=True,
                use_subbeat_skip=False,
                drop_path_rate=0.15,
                use_rope=False,
                use_abs_pos=True,
                conformer_interval=2,
                gla_chunk_size=32,
                n_bigru_layers=4,
                gru_hidden=96,
            ),
            run=config.ItgptRunConfig(
                epoch=10,
                weight_decay=0.0,
                eval_slot_f1_every=16,
                lr_schedule="cosine",
                warmup_epochs=2,
                min_learning_rate=1e-6,
                label_smoothing=0.02,
                dice_loss_weight=0.25,
                dice_slot_scope="fine_subdiv",
                bce_pos_weight=1.35,
                gradient_accumulation_steps=4,
                use_ema=True,
                ema_momentum=0.995,
                beat_aux_loss_weight=0.15,
                rdrop_kl_weight=2.0,
                silence_negative_prob=0.05,
                early_stopping_patience=4,
                backup_every_epochs=2,
                chart_density_loss_weight=0.5,
                beat_count_loss_weight=0.25,
                soft_ece_loss_weight=0.2,
                soft_ece_min_prob=0.15,
                soft_ece_max_prob=0.85,
                hold_event_end_active_loss_weight=0.5,
                hold_event_end_active_neg_weight=4.0,
                positive_only_smoothing=True,
                subdiv_quarter_pos_weight=0.95,
                subdiv_16th_off_pos_weight=1.20,
                subdiv_24th_pos_weight=1.40,
                subdiv_swung16_pos_weight=5.0,
                grid_weight_24th=1.5,
                grid_weight_swung16=1.0,
                subdiv_confusion_neg_weight=2.5,
                kd_teacher_probs_path="teacher_probs.npz",
                kd_loss_weight=0.35,
                kd_temperature=1.5,
                kd_mask_rare_fn_slots=True,
                kd_mask_rare_fn_threshold=0.40,
                tpu_sync_every_steps=4,
            ),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = pathlib.Path(tmpdir) / "cfg.json"
            path.write_text(json.dumps(experiment.as_dict()), encoding="utf-8")
            loaded = config.ItgptExperimentConfig.from_json(path)
        self.assertEqual(loaded.dataset.max_beats, 64)
        self.assertEqual(loaded.dataset.exclude_normalized_ids, ["bad_song"])
        self.assertEqual(loaded.dataset.audio_feature_type, "mert")
        self.assertEqual(loaded.dataset.n_frames_per_beat, 24)
        self.assertEqual(loaded.dataset.mert_cache_suffix, ".mert_l2_6_10.npy")
        self.assertEqual(loaded.dataset.secondary_mert_cache_suffix, ".muq.npy")
        self.assertTrue(loaded.dataset.preserve_primary_layers)
        self.assertFalse(
            config.ItgptDatasetConfig(
                training_index_path="x.json"
            ).preserve_primary_layers
        )
        self.assertEqual(loaded.dataset.lazy_mert_cache_size, 128)
        self.assertEqual(
            config.ItgptDatasetConfig(
                training_index_path="x.json"
            ).lazy_mert_cache_size,
            0,
        )
        self.assertEqual(loaded.model.d_model, 32)
        self.assertEqual(loaded.model.n_heads, 4)
        self.assertTrue(loaded.model.beat_aux_head)
        self.assertFalse(config.ItgptModelConfig().beat_aux_head)
        self.assertTrue(loaded.model.use_song_progress)
        self.assertFalse(config.ItgptModelConfig().use_song_progress)
        self.assertEqual(loaded.model.model_arch, "bigla_conformer")
        self.assertEqual(config.ItgptModelConfig().model_arch, "itgpt")
        self.assertTrue(loaded.model.use_audio_context)
        self.assertFalse(config.ItgptModelConfig().use_audio_context)
        self.assertFalse(loaded.model.use_subbeat_skip)
        self.assertTrue(config.ItgptModelConfig().use_subbeat_skip)
        self.assertAlmostEqual(loaded.model.drop_path_rate, 0.15)
        self.assertAlmostEqual(config.ItgptModelConfig().drop_path_rate, 0.0)
        self.assertFalse(loaded.model.use_rope)
        self.assertTrue(config.ItgptModelConfig().use_rope)
        self.assertTrue(loaded.model.use_abs_pos)
        self.assertFalse(config.ItgptModelConfig().use_abs_pos)
        self.assertEqual(loaded.model.conformer_interval, 2)
        self.assertEqual(config.ItgptModelConfig().conformer_interval, 3)
        self.assertEqual(loaded.model.gla_chunk_size, 32)
        self.assertEqual(config.ItgptModelConfig().gla_chunk_size, 16)
        self.assertEqual(loaded.model.n_bigru_layers, 4)
        self.assertEqual(config.ItgptModelConfig().n_bigru_layers, 3)
        self.assertEqual(loaded.model.gru_hidden, 96)
        self.assertEqual(config.ItgptModelConfig().gru_hidden, 160)
        self.assertEqual(loaded.run.weight_decay, 0.0)
        self.assertEqual(loaded.run.eval_slot_f1_every, 16)
        self.assertEqual(loaded.run.lr_schedule, "cosine")
        self.assertEqual(loaded.run.warmup_epochs, 2)
        self.assertAlmostEqual(loaded.run.min_learning_rate, 1e-6)
        self.assertAlmostEqual(loaded.run.label_smoothing, 0.02)
        self.assertAlmostEqual(config.ItgptRunConfig().label_smoothing, 0.0)
        self.assertAlmostEqual(loaded.run.dice_loss_weight, 0.25)
        self.assertAlmostEqual(config.ItgptRunConfig().dice_loss_weight, 0.0)
        self.assertEqual(loaded.run.dice_slot_scope, "fine_subdiv")
        self.assertEqual(config.ItgptRunConfig().dice_slot_scope, "all")
        self.assertAlmostEqual(loaded.run.bce_pos_weight, 1.35)
        self.assertAlmostEqual(config.ItgptRunConfig().bce_pos_weight, 1.0)
        self.assertEqual(loaded.run.gradient_accumulation_steps, 4)
        self.assertEqual(config.ItgptRunConfig().gradient_accumulation_steps, 1)
        self.assertTrue(loaded.run.use_ema)
        self.assertAlmostEqual(loaded.run.ema_momentum, 0.995)
        self.assertFalse(config.ItgptRunConfig().use_ema)
        self.assertAlmostEqual(loaded.run.beat_aux_loss_weight, 0.15)
        self.assertAlmostEqual(config.ItgptRunConfig().beat_aux_loss_weight, 0.0)
        self.assertAlmostEqual(loaded.run.rdrop_kl_weight, 2.0)
        self.assertAlmostEqual(config.ItgptRunConfig().rdrop_kl_weight, 0.0)
        self.assertAlmostEqual(loaded.run.silence_negative_prob, 0.05)
        self.assertAlmostEqual(config.ItgptRunConfig().silence_negative_prob, 0.0)
        self.assertEqual(loaded.run.early_stopping_patience, 4)
        self.assertEqual(config.ItgptRunConfig().early_stopping_patience, 0)
        self.assertEqual(loaded.run.backup_every_epochs, 2)
        self.assertEqual(config.ItgptRunConfig().backup_every_epochs, 0)
        self.assertAlmostEqual(loaded.run.chart_density_loss_weight, 0.5)
        self.assertAlmostEqual(config.ItgptRunConfig().chart_density_loss_weight, 0.0)
        self.assertAlmostEqual(loaded.run.beat_count_loss_weight, 0.25)
        self.assertAlmostEqual(config.ItgptRunConfig().beat_count_loss_weight, 0.0)
        self.assertAlmostEqual(loaded.run.soft_ece_loss_weight, 0.2)
        self.assertAlmostEqual(config.ItgptRunConfig().soft_ece_loss_weight, 0.0)
        self.assertAlmostEqual(loaded.run.soft_ece_min_prob, 0.15)
        self.assertAlmostEqual(config.ItgptRunConfig().soft_ece_min_prob, 0.0)
        self.assertAlmostEqual(loaded.run.soft_ece_max_prob, 0.85)
        self.assertAlmostEqual(config.ItgptRunConfig().soft_ece_max_prob, 1.0)
        self.assertAlmostEqual(loaded.run.hold_event_end_active_loss_weight, 0.5)
        self.assertAlmostEqual(
            config.ItgptRunConfig().hold_event_end_active_loss_weight, 0.0
        )
        self.assertAlmostEqual(loaded.run.hold_event_end_active_neg_weight, 4.0)
        self.assertAlmostEqual(
            config.ItgptRunConfig().hold_event_end_active_neg_weight, 1.0
        )
        self.assertTrue(loaded.run.positive_only_smoothing)
        self.assertFalse(config.ItgptRunConfig().positive_only_smoothing)
        self.assertAlmostEqual(loaded.run.subdiv_quarter_pos_weight, 0.95)
        self.assertAlmostEqual(config.ItgptRunConfig().subdiv_quarter_pos_weight, 1.0)
        self.assertAlmostEqual(loaded.run.subdiv_16th_off_pos_weight, 1.20)
        self.assertAlmostEqual(config.ItgptRunConfig().subdiv_16th_off_pos_weight, 1.0)
        self.assertAlmostEqual(loaded.run.subdiv_24th_pos_weight, 1.40)
        self.assertAlmostEqual(config.ItgptRunConfig().subdiv_24th_pos_weight, 1.0)
        self.assertAlmostEqual(loaded.run.subdiv_swung16_pos_weight, 5.0)
        self.assertAlmostEqual(config.ItgptRunConfig().subdiv_swung16_pos_weight, 1.0)
        self.assertAlmostEqual(loaded.run.grid_weight_24th, 1.5)
        self.assertIsNone(config.ItgptRunConfig().grid_weight_24th)
        self.assertAlmostEqual(loaded.run.grid_weight_swung16, 1.0)
        self.assertIsNone(config.ItgptRunConfig().grid_weight_swung16)
        self.assertAlmostEqual(loaded.run.subdiv_confusion_neg_weight, 2.5)
        self.assertAlmostEqual(config.ItgptRunConfig().subdiv_confusion_neg_weight, 1.0)
        self.assertEqual(loaded.run.kd_teacher_probs_path, "teacher_probs.npz")
        self.assertEqual(config.ItgptRunConfig().kd_teacher_probs_path, "")
        self.assertAlmostEqual(loaded.run.kd_loss_weight, 0.35)
        self.assertAlmostEqual(config.ItgptRunConfig().kd_loss_weight, 0.0)
        self.assertAlmostEqual(loaded.run.kd_temperature, 1.5)
        self.assertTrue(loaded.run.kd_mask_rare_fn_slots)
        self.assertFalse(config.ItgptRunConfig().kd_mask_rare_fn_slots)
        self.assertAlmostEqual(loaded.run.kd_mask_rare_fn_threshold, 0.40)
        self.assertAlmostEqual(config.ItgptRunConfig().kd_mask_rare_fn_threshold, 0.35)
        self.assertEqual(loaded.run.tpu_sync_every_steps, 4)
        self.assertEqual(config.ItgptRunConfig().tpu_sync_every_steps, 1)
        self.assertFalse(loaded.run.mixed_precision)
        self.assertFalse(loaded.run.jit_compile)

    def test_rejects_heads_not_dividing_width(self):
        with self.assertRaises(ValueError):
            config.ItgptModelConfig(d_model=32, n_heads=3)

    def test_rejects_invalid_sizes(self):
        with self.assertRaises(ValueError):
            config.ItgptDatasetConfig(training_index_path="x.json", batch_size=0)
        with self.assertRaises(ValueError):
            config.ItgptDatasetConfig(training_index_path="x.json", max_beats=32)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(epoch=0)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(learning_rate=0.0)
        with self.assertRaises(ValueError):
            config.ItgptModelConfig(d_model=0)
        with self.assertRaises(ValueError):
            config.ItgptModelConfig(n_enc_layers=0)
        with self.assertRaises(ValueError):
            config.ItgptModelConfig(cnn_hidden=0)
        with self.assertRaises(ValueError):
            config.ItgptModelConfig(dropout_rate=1.0)
        with self.assertRaises(ValueError):
            config.ItgptDatasetConfig(
                training_index_path="x.json", audio_feature_type="invalid"
            )
        with self.assertRaises(ValueError):
            config.ItgptDatasetConfig(
                training_index_path="x.json",
                audio_feature_type="mert",
                n_frames_per_beat=16,
            )
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(weight_decay=-0.1)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(eval_slot_f1_every=-1)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(lr_schedule="linear")
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(warmup_epochs=-1)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(epoch=4, lr_schedule="cosine", warmup_epochs=4)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(min_learning_rate=-1e-6)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(learning_rate=1e-4, min_learning_rate=2e-4)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(label_smoothing=-0.01)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(label_smoothing=1.0)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(dice_loss_weight=-0.1)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(dice_slot_scope="invalid_scope")
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(bce_pos_weight=0.0)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(bce_pos_weight=-0.5)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(gradient_accumulation_steps=0)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(ema_momentum=1.0)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(ema_momentum=0.0)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(beat_aux_loss_weight=-0.1)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(rdrop_kl_weight=-0.1)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(silence_negative_prob=-0.01)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(silence_negative_prob=1.0)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(early_stopping_patience=-1)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(backup_every_epochs=-1)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(chart_density_loss_weight=-0.1)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(beat_count_loss_weight=-0.1)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(soft_ece_loss_weight=-0.1)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(soft_ece_min_prob=-0.1)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(soft_ece_max_prob=1.1)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(soft_ece_min_prob=0.8, soft_ece_max_prob=0.2)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(hold_event_end_active_loss_weight=-0.1)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(hold_event_end_active_neg_weight=0.5)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(subdiv_quarter_pos_weight=0.0)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(subdiv_16th_off_pos_weight=-1.0)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(subdiv_24th_pos_weight=0.0)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(subdiv_swung16_pos_weight=0.0)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(grid_weight_24th=0.0)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(grid_weight_swung16=-0.5)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(subdiv_confusion_neg_weight=0.5)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(kd_loss_weight=-0.1)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(kd_temperature=0.0)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(kd_mask_rare_fn_threshold=-0.1)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(kd_mask_rare_fn_threshold=1.1)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(kd_density_gate_low=-0.1)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(kd_density_gate_low=0.6, kd_density_gate_high=0.0)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(kd_density_gate_low=1.8, kd_density_gate_high=1.2)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(kd_density_gate_min_scale=1.2)
        valid_gate = config.ItgptRunConfig(
            kd_density_gate_low=0.6,
            kd_density_gate_high=1.8,
            kd_density_gate_min_scale=0.1,
        )
        self.assertAlmostEqual(valid_gate.kd_density_gate_low, 0.6)
        self.assertAlmostEqual(valid_gate.kd_density_gate_high, 1.8)
        self.assertAlmostEqual(valid_gate.kd_density_gate_min_scale, 0.1)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(tpu_sync_every_steps=0)
        with self.assertRaises(ValueError):
            config.ItgptDatasetConfig(
                training_index_path="x.json", mert_cache_suffix="bad_suffix"
            )
        with self.assertRaises(ValueError):
            config.ItgptModelConfig(model_arch="unknown_arch")
        with self.assertRaises(ValueError):
            config.ItgptModelConfig(drop_path_rate=1.0)
        with self.assertRaises(ValueError):
            config.ItgptModelConfig(conformer_interval=-1)
        with self.assertRaises(ValueError):
            config.ItgptModelConfig(gla_chunk_size=0)
        with self.assertRaises(ValueError):
            config.ItgptModelConfig(n_bigru_layers=0)
        with self.assertRaises(ValueError):
            config.ItgptModelConfig(gru_hidden=1)
        with self.assertRaises(ValueError):
            config.ItgptModelConfig(chunk_phase_aug_max_shift=-1)
        for bad_jitter in (-1, 5, True, False, 1.5):
            with self.assertRaises(ValueError):
                config.ItgptModelConfig(
                    beat_grid_jitter_max_frames=bad_jitter  # type: ignore[arg-type]
                )
        for good_jitter in (0, 1, 2, 3, 4):
            self.assertEqual(
                config.ItgptModelConfig(
                    beat_grid_jitter_max_frames=good_jitter
                ).beat_grid_jitter_max_frames,
                good_jitter,
            )
        with self.assertRaises(ValueError):
            config.ItgptModelConfig(subbeat_skip_dim=3)
        with self.assertRaises(ValueError):
            config.ItgptModelConfig(self_cond_prob=-0.1)
        with self.assertRaises(ValueError):
            config.ItgptModelConfig(self_cond_prob=1.1)
        with self.assertRaises(ValueError):
            config.ItgptModelConfig(self_cond_dropout=1.0)
        with self.assertRaises(ValueError):
            config.ItgptModelConfig(self_cond_mask_top_ratio=-0.1)
        with self.assertRaises(ValueError):
            config.ItgptModelConfig(self_cond_mask_top_ratio=1.0)
        with self.assertRaises(ValueError):
            config.ItgptModelConfig(beat_vocab_size=-1)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(beat_vocab_loss_weight=-0.1)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(beat_vocab_consistency_weight=-0.1)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(beat_cardinality_loss_weight=-0.1)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(self_cond_masked_loss_weight=0.9)
        for bad_sc in (-0.1, 1.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                config.ItgptRunConfig(self_cond_phrase_block_prob=bad_sc)
            with self.assertRaises(ValueError):
                config.ItgptRunConfig(self_cond_hard_anchor_prob=bad_sc)
        self.assertEqual(
            config.ItgptRunConfig(
                self_cond_phrase_block_prob=0.35, self_cond_hard_anchor_prob=0.25
            ).self_cond_phrase_block_prob,
            0.35,
        )
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(beat_transition_loss_weight=-0.1)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(beat_vocab_focal_gamma=-0.1)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(beat_transition_upweight=-0.1)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(beat_repeat_kl_weight=-0.1)

    def test_wave2_and_wave4_model_fields_roundtrip_and_backward_compat(self) -> None:
        exp = config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(training_index_path="train.json"),
            model=config.ItgptModelConfig(
                model_arch="unet_bigla",
                chunk_phase_aug_max_shift=15,
                beat_grid_jitter_max_frames=2,
                subbeat_skip_dim=96,
                subbeat_skip_multiscale=True,
                subbeat_skip_film=True,
                self_cond_prob=0.5,
                self_cond_dropout=0.2,
                self_cond_mask_top_ratio=0.35,
                beat_vocab_size=126,
                beat_cardinality_head=True,
                beat_transition_head=True,
            ),
            run=config.ItgptRunConfig(
                beat_vocab_loss_weight=0.25,
                beat_vocab_consistency_weight=0.10,
                beat_cardinality_loss_weight=0.15,
                self_cond_masked_loss_weight=1.5,
                beat_transition_loss_weight=0.20,
                beat_vocab_focal_gamma=1.0,
                beat_transition_upweight=0.35,
                beat_repeat_kl_weight=0.10,
            ),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = pathlib.Path(tmpdir) / "wave2.json"
            cfg_path.write_text(json.dumps(exp.as_dict()), encoding="utf-8")
            loaded = config.ItgptExperimentConfig.from_json(cfg_path)
            self.assertEqual(loaded.model.model_arch, "unet_bigla")
            self.assertEqual(loaded.model.chunk_phase_aug_max_shift, 15)
            self.assertEqual(loaded.model.beat_grid_jitter_max_frames, 2)
            self.assertEqual(loaded.model.subbeat_skip_dim, 96)
            self.assertTrue(loaded.model.subbeat_skip_multiscale)
            self.assertTrue(loaded.model.subbeat_skip_film)
            self.assertAlmostEqual(loaded.model.self_cond_prob, 0.5)
            self.assertAlmostEqual(loaded.model.self_cond_dropout, 0.2)
            self.assertAlmostEqual(loaded.model.self_cond_mask_top_ratio, 0.35)
            self.assertEqual(loaded.model.beat_vocab_size, 126)
            self.assertTrue(loaded.model.beat_cardinality_head)
            self.assertTrue(loaded.model.beat_transition_head)
            self.assertAlmostEqual(loaded.run.beat_vocab_loss_weight, 0.25)
            self.assertAlmostEqual(loaded.run.beat_vocab_consistency_weight, 0.10)
            self.assertAlmostEqual(loaded.run.beat_cardinality_loss_weight, 0.15)
            self.assertAlmostEqual(loaded.run.self_cond_masked_loss_weight, 1.5)
            self.assertAlmostEqual(loaded.run.beat_transition_loss_weight, 0.20)
            self.assertAlmostEqual(loaded.run.beat_vocab_focal_gamma, 1.0)
            self.assertAlmostEqual(loaded.run.beat_transition_upweight, 0.35)
            self.assertAlmostEqual(loaded.run.beat_repeat_kl_weight, 0.10)

            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
            raw["model"]["model_arch"] = "itgpt_v2"
            for key in (
                "chunk_phase_aug_max_shift",
                "beat_grid_jitter_max_frames",
                "subbeat_skip_dim",
                "subbeat_skip_multiscale",
                "subbeat_skip_film",
                "self_cond_prob",
                "self_cond_dropout",
                "self_cond_mask_top_ratio",
                "beat_vocab_size",
                "beat_cardinality_head",
                "beat_transition_head",
            ):
                raw["model"].pop(key, None)
            for key in (
                "beat_vocab_loss_weight",
                "beat_vocab_consistency_weight",
                "beat_cardinality_loss_weight",
                "self_cond_masked_loss_weight",
                "beat_transition_loss_weight",
                "beat_vocab_focal_gamma",
                "beat_transition_upweight",
                "beat_repeat_kl_weight",
            ):
                raw["run"].pop(key, None)
            wave1_path = pathlib.Path(tmpdir) / "wave1.json"
            wave1_path.write_text(json.dumps(raw), encoding="utf-8")
            wave1_loaded = config.ItgptExperimentConfig.from_json(wave1_path)
            self.assertEqual(wave1_loaded.model.chunk_phase_aug_max_shift, 0)
            self.assertEqual(wave1_loaded.model.beat_grid_jitter_max_frames, 0)
            self.assertEqual(wave1_loaded.model.subbeat_skip_dim, 64)
            self.assertFalse(wave1_loaded.model.subbeat_skip_multiscale)
            self.assertFalse(wave1_loaded.model.subbeat_skip_film)
            self.assertAlmostEqual(wave1_loaded.model.self_cond_prob, 0.0)
            self.assertAlmostEqual(wave1_loaded.model.self_cond_dropout, 0.40)
            self.assertAlmostEqual(wave1_loaded.model.self_cond_mask_top_ratio, 0.0)
            self.assertEqual(wave1_loaded.model.beat_vocab_size, 0)
            self.assertFalse(wave1_loaded.model.beat_cardinality_head)
            self.assertFalse(wave1_loaded.model.beat_transition_head)
            self.assertAlmostEqual(wave1_loaded.run.beat_vocab_loss_weight, 0.0)
            self.assertAlmostEqual(wave1_loaded.run.beat_vocab_consistency_weight, 0.0)
            self.assertAlmostEqual(wave1_loaded.run.beat_cardinality_loss_weight, 0.0)
            self.assertAlmostEqual(wave1_loaded.run.self_cond_masked_loss_weight, 1.0)
            self.assertAlmostEqual(wave1_loaded.run.beat_transition_loss_weight, 0.0)
            self.assertAlmostEqual(wave1_loaded.run.beat_vocab_focal_gamma, 0.0)
            self.assertAlmostEqual(wave1_loaded.run.beat_transition_upweight, 0.0)
            self.assertAlmostEqual(wave1_loaded.run.beat_repeat_kl_weight, 0.0)

    def test_deltanet_conformer_defaults_chunk_size_32_on_from_dict(self) -> None:
        for arch in ("deltanet_conformer", "unet_deltanet"):
            with self.subTest(arch=arch):
                defaulted = config.ItgptModelConfig.from_dict({"model_arch": arch})
                self.assertEqual(defaulted.model_arch, arch)
                self.assertEqual(defaulted.gla_chunk_size, 32)
                explicit = config.ItgptModelConfig.from_dict(
                    {"model_arch": arch, "gla_chunk_size": 16}
                )
                self.assertEqual(explicit.gla_chunk_size, 16)

    def test_wave18_subdiv_grouped_scope_round_trip(self) -> None:
        exp = config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(training_index_path="x.json"),
            run=config.ItgptRunConfig(dice_slot_scope="subdiv_grouped"),
        )
        round_trip = config.ItgptExperimentConfig.from_dict(exp.as_dict())
        self.assertEqual(round_trip.run.dice_slot_scope, "subdiv_grouped")

        with self.assertRaises(ValueError):
            config.ItgptDatasetConfig(
                training_index_path="x.json",
                audio_feature_type="logmel",
                tertiary_mert_cache_suffix=".t.npy",
            )
        with self.assertRaises(ValueError):
            config.ItgptDatasetConfig(
                training_index_path="x.json",
                audio_feature_type="mert",
                n_frames_per_beat=24,
                tertiary_mert_cache_suffix=".t.npy",
            )
        with_sb = config.ItgptDatasetConfig(
            training_index_path="x.json",
            struct_bar_cache_suffix=".sb.npy",
        )
        self.assertEqual(with_sb.struct_bar_cache_suffix, ".sb.npy")
        no_sb = config.ItgptDatasetConfig(
            training_index_path="x.json",
            struct_bar_cache_suffix="",
        )
        self.assertEqual(no_sb.struct_bar_cache_suffix, "")


if __name__ == "__main__":
    unittest.main()
