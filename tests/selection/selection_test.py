"""Unit and integration tests for ``stepcovnet.selection`` (core contracts & pipeline)."""

from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

import numpy as np
import torch

from stepcovnet import metrics
from stepcovnet.selection import (
    config,
    constants,
    datasets,
    evaluation,
    hold_state,
    losses,
    models,
    trainers,
)
from stepcovnet.selection import (
    eval as selection_eval,
)
from stepcovnet.selection import (
    train as selection_train,
)
from tests.selection._fixtures import (
    _SMALL_DDCL_MERT_HIDDEN as _SMALL_DDCL_MERT_HIDDEN,
)
from tests.selection._fixtures import (
    _SMALL_MERT_DIM as _SMALL_MERT_DIM,
)
from tests.selection._fixtures import (
    _arrow_code as _arrow_code,
)
from tests.selection._fixtures import (
    _slice_selection_chart as _slice_selection_chart,
)
from tests.selection._fixtures import (
    _write_synthetic_selection_dataset as _write_synthetic_selection_dataset,
)


class SelectionConstantsAndHoldStateTest(unittest.TestCase):
    def test_mirror_symmetries_are_involutions_and_preserve_special_tokens(self):
        codes = np.array(
            [
                _arrow_code("1000"),
                _arrow_code("0200"),
                _arrow_code("0030"),
                _arrow_code("1002"),
                constants.START_TOKEN_ID,
                constants.BLANK_TOKEN_ID,
            ],
            dtype=np.int64,
        )
        # Mode 1: L<->R swaps col 0 and col 3
        lr = hold_state.mirror_arrow_codes(codes, 1)
        self.assertEqual(lr[0], _arrow_code("0001"))
        self.assertEqual(lr[1], _arrow_code("0200"))
        self.assertEqual(lr[3], _arrow_code("2001"))
        self.assertEqual(lr[4], constants.START_TOKEN_ID)
        self.assertEqual(lr[5], constants.BLANK_TOKEN_ID)
        # Every mode is its own inverse
        for mode in constants.MIRROR_MODES:
            twice = hold_state.mirror_arrow_codes(
                hold_state.mirror_arrow_codes(codes, mode), mode
            )
            np.testing.assert_array_equal(twice, codes)
        with self.assertRaises(ValueError):
            hold_state.mirror_arrow_codes(codes, 9)

    def test_causal_hold_state_and_valid_mask_guarantee_zero_violations(self):
        seq = np.array(
            [_arrow_code("2000"), _arrow_code("0100"), _arrow_code("3000")],
            dtype=np.int64,
        )
        states = hold_state.compute_causal_hold_states(seq)
        np.testing.assert_array_equal(states[0], [0, 0, 0, 0])
        np.testing.assert_array_equal(states[1], [1, 0, 0, 0])
        np.testing.assert_array_equal(states[2], [1, 0, 0, 0])

        # Random logits decoded with valid_action_mask must produce 0 violations!
        rng = np.random.default_rng(7)
        holding = np.zeros(4, dtype=np.float32)
        emitted: list[int] = []
        n_steps = 80
        for t in range(n_steps):
            logits = rng.normal(size=(constants.N_ARROW_CLASSES,)).astype(np.float32)
            legal = hold_state.valid_action_mask(
                holding, is_last_step=(t == n_steps - 1)
            )
            masked = np.where(legal, logits, -1e9)
            code = int(np.argmax(masked))
            emitted.append(code)
            holding = hold_state.update_hold_state(holding, code)

        violations, _ends, examples = metrics.compute_chart_validity_violations(
            np.asarray(emitted, dtype=np.int64)
        )
        self.assertEqual(violations, 0, f"Unexpected violations: {examples}")
        erg = hold_state.compute_sequence_ergonomics(
            np.asarray(emitted, dtype=np.int64),
            np.full(n_steps, 0.5, dtype=np.float32),
        )
        self.assertEqual(erg["hard_validity"], 1.0)
        self.assertEqual(erg["n_violations"], 0.0)


class SelectionConfigAndLossesTest(unittest.TestCase):
    def test_config_roundtrip_and_validation(self):
        for cfg_name in (
            "ddc_selection_fraxtil_orig.json",
            "ddcl_selection_fraxtil_orig.json",
            "itgpt_selection_fraxtil_orig.json",
        ):
            cfg_path = pathlib.Path("configs/selection") / cfg_name
            loaded = config.SelectionExperimentConfig.from_json(cfg_path)
            with tempfile.TemporaryDirectory() as tmp:
                out_json = pathlib.Path(tmp) / "roundtrip.json"
                loaded.to_json(out_json)
                reloaded = config.SelectionExperimentConfig.from_json(out_json)
                self.assertEqual(loaded.as_dict(), reloaded.as_dict())

        with self.assertRaises(ValueError):
            config.SelectionDatasetConfig(
                training_index_path="x", audio_feature_type="bad"
            )
        with self.assertRaises(ValueError):
            config.SelectionModelConfig(model_type="bad_arch")
        with self.assertRaises(ValueError):
            config.SelectionModelConfig(mert_dim=0)
        with self.assertRaises(ValueError):
            config.SelectionModelConfig(ddcl_mert_hidden_dim=0)
        with self.assertRaises(ValueError):
            config.SelectionRunConfig(lr_schedule="invalid")

    def test_prophetnet_curriculum_weights_and_loss(self):
        w_start = losses.prophetnet_horizon_weights(0, 100, 4)
        w_mid = losses.prophetnet_horizon_weights(50, 100, 4)
        w_end = losses.prophetnet_horizon_weights(100, 100, 4)
        self.assertEqual(w_start, [1.0, 0.0, 0.0, 0.0])
        self.assertEqual(w_end, [1.0, 1.0, 1.0, 1.0])
        self.assertGreater(w_mid[1], w_mid[2])
        self.assertGreater(w_mid[2], w_mid[3])

        logits = torch.randn(2, 8, constants.N_ARROW_CLASSES, requires_grad=True)
        fut = [torch.randn(2, 8, constants.N_ARROW_CLASSES) for _ in range(3)]
        targets = torch.randint(0, constants.N_ARROW_CLASSES, (2, 8))
        targets[:, -2:] = -100
        vq = torch.tensor(0.25)
        total, step0 = losses.compute_selection_loss(
            logits,
            targets,
            future_logits=fut,
            horizon_weights=w_mid,
            vq_loss=vq,
        )
        self.assertGreater(float(total.item()), float(step0.item()))
        total.backward()
        self.assertIsNotNone(logits.grad)


class SelectionModelsAndPipelineTest(unittest.TestCase):
    def test_ddc_train_eval_grounding_and_freerun_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            index_path = _write_synthetic_selection_dataset(root, with_mel=False)
            out_dir = root / "out_ddc"
            exp = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(index_path),
                    data_root=str(root),
                    audio_feature_type="none",
                    context_len=16,
                    batch_size=2,
                    use_beat_phase=True,
                    use_hold_state_input=True,
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDC,
                    lstm_units=32,
                    lstm_layers=2,
                    dropout_rate=0.1,
                ),
                run=config.SelectionRunConfig(
                    epoch=2,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    use_ema=True,
                    lr_schedule="cosine",
                    model_output_dir=str(out_dir),
                ),
            )
            summary = trainers.train_selection(exp, device="cpu", precision="fp32")
            self.assertIn("best_val_acc", summary)
            self.assertTrue((out_dir / "best.pt").is_file())
            self.assertTrue((out_dir / "best_acc.pt").is_file())
            self.assertTrue((out_dir / "last.pt").is_file())

            # Reload via CLI eval + free-run validity check
            eval_json = root / "eval.json"
            rc = selection_eval.main(
                [
                    "--checkpoint",
                    str(out_dir / "best.pt"),
                    "--split",
                    "val",
                    "--device",
                    "cpu",
                    "--diagnose_grounding",
                    "--diagnose_freerun",
                    "--freerun_greedy",
                    "--output_json",
                    str(eval_json),
                ]
            )
            self.assertEqual(rc, 0)
            rep = json.loads(eval_json.read_text(encoding="utf-8"))
            self.assertEqual(rep["freerun_constrained"]["hard_validity"], 1.0)
            self.assertEqual(rep["freerun_constrained"]["n_violations"], 0.0)
            # No-audio DDC must have 0.0 grounding delta
            self.assertEqual(rep["grounding"]["deltas"]["top1_drop_shuffle"], 0.0)

    def test_ddcl_convlstm_and_cnn_and_mert_forward_train_eval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            index_path = _write_synthetic_selection_dataset(
                root, with_mel=True, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            for audio_type, use_cnn in (("mel", False), ("mel", True), ("mert", False)):
                out_dir = root / f"out_ddcl_{audio_type}_{int(use_cnn)}"
                exp = config.SelectionExperimentConfig(
                    dataset=config.SelectionDatasetConfig(
                        training_index_path=str(index_path),
                        data_root=str(root),
                        audio_feature_type=audio_type,
                        audio_radius=7,
                        context_len=16,
                        ddcl_audio_steps=4,
                        batch_size=4,
                    ),
                    model=config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_DDCL,
                        lstm_units=32,
                        lstm_layers=2,
                        convlstm_filters=(4, 8),
                        fc_dims=(64, 32),
                        use_cnn_audio=use_cnn,
                        mert_dim=_SMALL_MERT_DIM,
                        ddcl_mert_hidden_dim=_SMALL_DDCL_MERT_HIDDEN,
                    ),
                    run=config.SelectionRunConfig(
                        epoch=1,
                        steps_per_epoch=2,
                        eval_every_epochs=1,
                        mixed_precision=False,
                        model_output_dir=str(out_dir),
                    ),
                )
                trainers.train_selection(exp, device="cpu", precision="fp32")
                model, loaded_exp, _extra = models.load_selection_checkpoint(
                    out_dir / "best.pt", device="cpu"
                )
                val_charts = datasets.load_selection_split(
                    loaded_exp.dataset, split="val"
                )
                g_rep = evaluation.diagnose_selection_grounding(
                    model, val_charts, loaded_exp, device=torch.device("cpu")
                )
                self.assertIn("top1_drop_shuffle", g_rep["deltas"])
                fr = evaluation.evaluate_freerun_charts(
                    model,
                    val_charts,
                    loaded_exp,
                    device=torch.device("cpu"),
                    greedy=True,
                    enforce_validity=True,
                )
                self.assertEqual(fr["hard_validity"], 1.0)

    def test_itgpt_transformer_rvq_small_and_mert_train_and_sliding_eval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            index_path = _write_synthetic_selection_dataset(
                root, with_mel=True, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            for audio_type, use_small in (
                ("mel", False),
                ("mel", True),
                ("mert", False),
            ):
                out_dir = root / f"out_itgpt_{audio_type}_{int(use_small)}"
                exp = config.SelectionExperimentConfig(
                    dataset=config.SelectionDatasetConfig(
                        training_index_path=str(index_path),
                        data_root=str(root),
                        audio_feature_type=audio_type,
                        audio_radius=10,
                        context_len=12,  # < 24 steps so sliding-window eval is exercised!
                        batch_size=2,
                    ),
                    model=config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_ITGPT,
                        d_model=64,
                        n_heads=4,
                        n_audio_layers=1,
                        n_pre_cross_layers=1,
                        n_cross_layers=1,
                        n_post_cross_layers=1,
                        cnn_hidden=8,
                        dropout_rate=0.1,
                        use_rvq=True,
                        rvq_num_quantizers=2,
                        rvq_codebook_size=16,
                        use_small_audio_encoder=use_small,
                        prophetnet_horizons=4,
                        history_dropout_max=0.2,
                        history_dropout_warmup_steps=2,
                        mert_dim=_SMALL_MERT_DIM,
                    ),
                    run=config.SelectionRunConfig(
                        epoch=1,
                        steps_per_epoch=2,
                        eval_every_epochs=1,
                        mixed_precision=False,
                        model_output_dir=str(out_dir),
                    ),
                )
                cfg_path = root / f"cfg_{audio_type}_{int(use_small)}.json"
                exp.to_json(cfg_path)
                rc = selection_train.main(
                    [
                        "--config",
                        str(cfg_path),
                        "--device",
                        "cpu",
                        "--precision",
                        "fp32",
                    ]
                )
                self.assertEqual(rc, 0)
                model, loaded_exp, _extra = models.load_selection_checkpoint(
                    out_dir / "best.pt", device="cpu"
                )
                val_charts = datasets.load_selection_split(
                    loaded_exp.dataset, split="val"
                )
                # Exercise sliding-window eval (> context_len=12) and nucleus+rep-penalty freerun.
                rep = evaluation.evaluate_selection_charts(
                    model, val_charts, loaded_exp, device=torch.device("cpu")
                )
                self.assertEqual(rep["micro"]["n_steps"], 24)
                fr = evaluation.evaluate_freerun_charts(
                    model,
                    val_charts,
                    loaded_exp,
                    device=torch.device("cpu"),
                    greedy=False,
                    temperature=1.0,
                    top_p=0.9,
                    enforce_validity=True,
                    repetition_penalty_base=1.07,
                )
                self.assertEqual(fr["hard_validity"], 1.0)
                self.assertEqual(fr["n_violations"], 0.0)

    def test_dataset_config_audio_aux_indices(self):
        ds0 = config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            use_beat_phase=False,
            use_hold_state_input=False,
            use_difficulty_input=False,
        )
        self.assertIsNone(ds0.hold_state_slice)
        self.assertEqual(ds0.audio_aux_indices, (0, 1))

        ds1 = config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            use_beat_phase=False,
            use_hold_state_input=True,
            use_difficulty_input=False,
        )
        self.assertEqual(ds1.hold_state_slice, (2, 6))
        self.assertEqual(ds1.audio_aux_indices, (0, 1))

        ds2 = config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            use_beat_phase=True,
            use_hold_state_input=True,
            use_difficulty_input=True,
        )
        self.assertEqual(ds2.hold_state_slice, (3, 7))
        self.assertEqual(ds2.audio_aux_indices, (0, 1, 2, 7, 8))

    def test_itgpt_aligned_fusion_hold_state_causality_and_prefix_parity(self):
        torch.manual_seed(0)
        ds = config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            audio_feature_type="mert",
            audio_radius=3,
            context_len=16,
            use_beat_phase=False,
            use_hold_state_input=True,
            use_difficulty_input=False,
        )
        mc = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_ITGPT,
            d_model=64,
            n_heads=4,
            n_audio_layers=1,
            n_pre_cross_layers=2,
            n_cross_layers=1,
            n_post_cross_layers=2,
            dropout_rate=0.0,
            use_rvq=False,
            use_aligned_audio_fusion=True,
            use_factored_step_input=True,
            prophetnet_horizons=4,
        )
        exp = config.SelectionExperimentConfig(
            dataset=ds, model=mc, run=config.SelectionRunConfig()
        )
        model = models.build_selection_model(exp)
        assert isinstance(model, models.ItgptSelectionModel)
        model.eval()

        seq_len = 10
        prev_tokens = torch.randint(0, 64, (2, seq_len))
        aux_a = torch.zeros((2, seq_len, ds.aux_dim), dtype=torch.float32)
        aux_a[..., 0] = 0.5
        aux_a[..., 1] = 0.5
        aux_a[:, 3, 2:6] = 1.0  # hold state at step 3
        step_audio = torch.randn((2, seq_len, 2 * ds.audio_radius + 1, 1024))

        # Mutate hold states strictly AFTER step 4 (steps 5..9): must NOT leak to <=4!
        aux_b = aux_a.clone()
        aux_b[:, 5:, 2:6] = 1.0 - aux_b[:, 5:, 2:6]
        prev_b = prev_tokens.clone()
        prev_b[:, 5:] = (prev_b[:, 5:] + 7) % 64

        with torch.no_grad():
            ctx_a, _ = model.encode_audio_context(step_audio, aux_a)
            ctx_b, _ = model.encode_audio_context(step_audio, aux_b)
            # Bidirectional audio context must be 100% invariant to hold-state columns.
            self.assertTrue(torch.allclose(ctx_a, ctx_b, atol=1e-6))

            out_a = model(
                prev_tokens, aux_a, step_audio=step_audio, return_future=False
            )
            out_b = model(prev_b, aux_b, step_audio=step_audio, return_future=False)
            self.assertTrue(
                torch.allclose(
                    out_a["logits"][:, :5], out_b["logits"][:, :5], atol=1e-5
                )
            )

            # Prefix decoding with pre-encoded full audio_ctx must match full forward!
            out_prefix = model(
                prev_tokens[:, :5],
                aux_a[:, :5],
                audio_ctx=ctx_a,
                return_future=False,
            )
            self.assertTrue(
                torch.allclose(out_prefix["logits"], out_a["logits"][:, :5], atol=1e-5)
            )

    def test_density_and_panel_recency_mirror_causality_and_freerun_parity(self):
        codes = np.array(
            [
                _arrow_code("1000"),  # beat 0: panel 0 tap
                _arrow_code("0200"),  # beat 1: panel 1 hold start
                _arrow_code("0000"),  # beat 2: empty (panel 1 still holding)
                _arrow_code("0300"),  # beat 4: panel 1 release (not a press!)
                _arrow_code("1000"),  # beat 20: >16 beats since beat 0 -> saturated 1.0
            ],
            dtype=np.int64,
        )
        beats = np.array([0.0, 1.0, 2.0, 4.0, 20.0], dtype=np.float64)
        rec = hold_state.compute_causal_panel_recency(codes, beats)
        denom = np.log1p(16.0)
        # Step 0: all panels never active -> 1.0 saturated
        np.testing.assert_allclose(rec[0], [1.0, 1.0, 1.0, 1.0], atol=1e-6)
        # Step 1 (beat 1): panel 0 active at beat 0 (dt=1.0), others never active
        np.testing.assert_allclose(
            rec[1], [np.log1p(1.0) / denom, 1.0, 1.0, 1.0], atol=1e-6
        )
        # Step 2 (beat 2): panel 0 dt=2.0, panel 1 dt=1.0
        np.testing.assert_allclose(
            rec[2],
            [np.log1p(2.0) / denom, np.log1p(1.0) / denom, 1.0, 1.0],
            atol=1e-6,
        )
        # Step 3 (beat 4): panel 0 dt=4.0, panel 1 dt=3.0 (release at step 3 doesn't affect step 3)
        np.testing.assert_allclose(
            rec[3],
            [np.log1p(4.0) / denom, np.log1p(3.0) / denom, 1.0, 1.0],
            atol=1e-6,
        )
        # Step 4 (beat 20): panel 0 dt=20->clipped 16 (1.0), panel 1 dt=19->1.0 (release did NOT reset)
        np.testing.assert_allclose(rec[4], [1.0, 1.0, 1.0, 1.0], atol=1e-6)

        # 4-way mirror equivariance
        for mode in constants.MIRROR_MODES:
            mirrored_codes = hold_state.mirror_arrow_codes(codes, mode)
            rec_from_mirrored = hold_state.compute_causal_panel_recency(
                mirrored_codes, beats
            )
            rec_permuted = hold_state.mirror_panel_features(rec, mode)
            np.testing.assert_allclose(rec_from_mirrored, rec_permuted, atol=1e-6)

        # Config slices, audio_aux_indices exclusion, density clamping, and JSON roundtrip
        ds = config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            use_beat_phase=True,
            use_hold_state_input=True,
            use_panel_recency_input=True,
            use_difficulty_input=True,
            use_density_input=True,
        )
        self.assertEqual(ds.aux_dim, 14)
        self.assertEqual(ds.hold_state_slice, (3, 7))
        self.assertEqual(ds.panel_recency_slice, (7, 11))
        self.assertEqual(ds.audio_aux_indices, (0, 1, 2, 11, 12, 13))

        chart = datasets.SelectionChart(
            song_key="pack/test",
            difficulty="hard",
            meter=10,
            bpm=150.0,
            density=12.0,  # > 8.0 -> clamps to 1.0
            times_sec=beats * 0.5,
            beats=beats,
            arrow_codes=codes,
            delta_beat_prev=np.zeros(5, dtype=np.float32),
            delta_beat_next=np.zeros(5, dtype=np.float32),
            beat_phase=np.zeros(5, dtype=np.float32),
            hold_states=hold_state.compute_causal_hold_states(codes),
            audio_path="",
            panel_recency=rec,
        )
        aux_m1 = datasets.build_aux_features(chart, ds, mirror_mode=1)
        self.assertEqual(aux_m1.shape, (5, 14))
        np.testing.assert_allclose(aux_m1[:, -1], 1.0, atol=1e-6)
        np.testing.assert_allclose(
            aux_m1[:, 7:11],
            hold_state.mirror_panel_features(rec, 1),
            atol=1e-6,
        )

        # Free-run parity: capture aux rows fed to a recording model during
        # generate_chart_autoregressive and verify exact match with causal
        # hold_states & panel_recency computed on the generated codes.
        class _RecordingItgpt(torch.nn.Module):
            def __init__(self, base: models.ItgptSelectionModel) -> None:
                super().__init__()
                self.base = base
                self.seen_last_aux: list[np.ndarray] = []

            def forward(self, prev_tokens, aux, **kwargs):
                self.seen_last_aux.append(aux[0, -1].detach().cpu().numpy().copy())
                return self.base(prev_tokens, aux, **kwargs)

        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="dummy.json",
                audio_feature_type="none",
                context_len=16,
                use_beat_phase=True,
                use_hold_state_input=True,
                use_panel_recency_input=True,
                use_difficulty_input=True,
                use_density_input=True,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_ITGPT,
                d_model=64,
                n_heads=4,
                n_audio_layers=1,
                n_pre_cross_layers=1,
                n_cross_layers=1,
                n_post_cross_layers=1,
                dropout_rate=0.0,
            ),
            run=config.SelectionRunConfig(),
        )
        base_m = models.build_selection_model(exp)
        assert isinstance(base_m, models.ItgptSelectionModel)
        rec_m = _RecordingItgpt(base_m)
        gen_codes = evaluation.generate_chart_autoregressive(
            rec_m,
            chart,
            exp,
            device=torch.device("cpu"),
            greedy=True,
            enforce_validity=True,
        )
        expected_hold = hold_state.compute_causal_hold_states(gen_codes)
        expected_rec = hold_state.compute_causal_panel_recency(gen_codes, chart.beats)
        observed_aux = np.stack(rec_m.seen_last_aux, axis=0)
        np.testing.assert_allclose(observed_aux[:, 3:7], expected_hold, atol=1e-6)
        np.testing.assert_allclose(observed_aux[:, 7:11], expected_rec, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
