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
from tests.selection._selection_test_helpers import (
    _arrow_code,
    _write_synthetic_selection_dataset,
)


class SelectionCausalityAndFeaturesTest(unittest.TestCase):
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

    def test_itgpt_panel_recency_strict_causality_and_audio_exclusion(self):
        torch.manual_seed(11)
        ds = config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            audio_feature_type="mert",
            audio_radius=3,
            context_len=16,
            use_beat_phase=True,
            use_hold_state_input=True,
            use_panel_recency_input=True,
            use_difficulty_input=True,
            use_density_input=True,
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
        )
        exp = config.SelectionExperimentConfig(
            dataset=ds, model=mc, run=config.SelectionRunConfig()
        )
        model = models.build_selection_model(exp)
        assert isinstance(model, models.ItgptSelectionModel)
        model.eval()

        n = 10
        beats = np.arange(n, dtype=np.float64) * 0.5
        codes_a = np.array(
            [_arrow_code(r) for r in ("1000", "0200", "0010", "0300", "0001") * 2],
            dtype=np.int64,
        )
        # Mutate arrow_codes[t:] starting at t = 5 (steps 5..9).
        codes_b = codes_a.copy()
        codes_b[5:] = np.array(
            [_arrow_code(r) for r in ("0001", "2000", "0100", "3000", "0010")],
            dtype=np.int64,
        )

        def _make_chart(codes_arr: np.ndarray) -> datasets.SelectionChart:
            return datasets.SelectionChart(
                song_key="pack/causal",
                difficulty="hard",
                meter=9,
                bpm=140.0,
                density=4.0,
                times_sec=beats * 0.4,
                beats=beats,
                arrow_codes=codes_arr,
                delta_beat_prev=np.full(n, 0.5, dtype=np.float32),
                delta_beat_next=np.full(n, 0.5, dtype=np.float32),
                beat_phase=np.mod(beats, 1.0).astype(np.float32),
                hold_states=hold_state.compute_causal_hold_states(codes_arr),
                audio_path="",
                panel_recency=hold_state.compute_causal_panel_recency(codes_arr, beats),
            )

        def _to_tensors(
            chart: datasets.SelectionChart,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            prev_seq = np.empty((n,), dtype=np.int64)
            prev_seq[0] = constants.START_TOKEN_ID
            prev_seq[1:] = chart.arrow_codes[:-1]
            aux_seq = datasets.build_aux_features(chart, ds, mirror_mode=0)
            return (
                torch.from_numpy(prev_seq[np.newaxis, :]),
                torch.from_numpy(aux_seq[np.newaxis, :, :]),
            )

        prev_a, aux_a = _to_tensors(_make_chart(codes_a))
        prev_b, aux_b = _to_tensors(_make_chart(codes_b))
        step_audio = torch.randn((1, n, 2 * ds.audio_radius + 1, constants.MERT_DIM))

        with torch.no_grad():
            ctx_a, _ = model.encode_audio_context(step_audio, aux_a)
            ctx_b, _ = model.encode_audio_context(step_audio, aux_b)
            # Bidirectional audio context must be 100% invariant to hold + recency.
            self.assertTrue(torch.allclose(ctx_a, ctx_b, atol=1e-6))

            out_a = model(prev_a, aux_a, step_audio=step_audio, return_future=False)
            out_b = model(prev_b, aux_b, step_audio=step_audio, return_future=False)
            # Predictions at steps <= 5 (indices 0..5) cannot see codes[5:].
            self.assertTrue(
                torch.allclose(
                    out_a["logits"][:, :6], out_b["logits"][:, :6], atol=1e-6
                )
            )

    def test_ddcl_future_rhythm_lookahead_causality_and_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            index_path = _write_synthetic_selection_dataset(
                root, with_mel=True, with_mert=False
            )
            for audio_type in ("none", "mel"):
                out_dir = root / f"out_ddcl_fr_{audio_type}"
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
                        use_ddcl_future_rhythm=True,
                    ),
                    run=config.SelectionRunConfig(
                        epoch=1,
                        steps_per_epoch=2,
                        eval_every_epochs=1,
                        mixed_precision=False,
                        model_output_dir=str(out_dir),
                    ),
                )
                # Config roundtrip preserves use_ddcl_future_rhythm
                self.assertEqual(
                    config.SelectionExperimentConfig.from_dict(exp.as_dict()).as_dict(),
                    exp.as_dict(),
                )
                trainers.train_selection(exp, device="cpu", precision="fp32")
                model, loaded_exp, _ = models.load_selection_checkpoint(
                    out_dir / "best.pt", device="cpu"
                )
                self.assertTrue(loaded_exp.model.use_ddcl_future_rhythm)
                val_charts = datasets.load_selection_split(
                    loaded_exp.dataset, split="val"
                )
                rng = np.random.default_rng(1)
                batch = datasets.sample_ddcl_batch(
                    val_charts,
                    loaded_exp.dataset,
                    rng,
                    batch_size=3,
                    include_future_rhythm=True,
                )
                self.assertIn("future_rhythm", batch)
                self.assertEqual(batch["future_rhythm"].shape, (3, 4, 3))

                # Mutating future arrow_codes[t:] must NOT change future_rhythm or step t logits
                chart = val_charts[0]
                t_check = 6
                ex_orig = datasets.build_ddcl_step_examples(
                    chart,
                    np.array([t_check], dtype=np.int64),
                    loaded_exp.dataset,
                    include_future_rhythm=True,
                )
                mutated_codes = chart.arrow_codes.copy()
                mutated_codes[t_check:] = _arrow_code("1111")
                chart_mut = dataclasses.replace(
                    chart,
                    arrow_codes=mutated_codes,
                    hold_states=hold_state.compute_causal_hold_states(mutated_codes),
                )
                ex_mut = datasets.build_ddcl_step_examples(
                    chart_mut,
                    np.array([t_check], dtype=np.int64),
                    loaded_exp.dataset,
                    include_future_rhythm=True,
                )
                np.testing.assert_allclose(
                    ex_orig["future_rhythm"], ex_mut["future_rhythm"], atol=1e-6
                )
                model.eval()
                with torch.no_grad():
                    kw_a = {"future_rhythm": torch.from_numpy(ex_orig["future_rhythm"])}
                    kw_b = {"future_rhythm": torch.from_numpy(ex_mut["future_rhythm"])}
                    if "past_audio" in ex_orig:
                        kw_a["past_audio"] = torch.from_numpy(ex_orig["past_audio"])
                        kw_a["future_audio"] = torch.from_numpy(ex_orig["future_audio"])
                        kw_b["past_audio"] = torch.from_numpy(ex_mut["past_audio"])
                        kw_b["future_audio"] = torch.from_numpy(ex_mut["future_audio"])
                    logits_a = model(
                        torch.from_numpy(ex_orig["prev_tokens"]),
                        torch.from_numpy(ex_orig["aux"]),
                        **kw_a,
                    )["logits"]
                    logits_b = model(
                        torch.from_numpy(ex_mut["prev_tokens"]),
                        torch.from_numpy(ex_mut["aux"]),
                        **kw_b,
                    )["logits"]
                    self.assertTrue(torch.allclose(logits_a, logits_b, atol=1e-6))

                rep = evaluation.evaluate_selection_charts(
                    model, val_charts, loaded_exp, device=torch.device("cpu")
                )
                self.assertEqual(rep["micro"]["n_steps"], 24)
                fr = evaluation.evaluate_freerun_charts(
                    model,
                    val_charts,
                    loaded_exp,
                    device=torch.device("cpu"),
                    greedy=True,
                    enforce_validity=True,
                )
                self.assertEqual(fr["hard_validity"], 1.0)

    def test_itgpt_mert_attack_sustain_and_no_abs_pos(self):
        torch.manual_seed(7)
        ds = config.SelectionDatasetConfig(
            training_index_path="dummy.json",
            audio_feature_type="mert",
            audio_radius=4,
            context_len=16,
        )
        mc = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_ITGPT,
            d_model=64,
            n_heads=4,
            n_audio_layers=1,
            n_pre_cross_layers=1,
            n_cross_layers=1,
            n_post_cross_layers=1,
            dropout_rate=0.0,
            use_mert_attack_sustain=True,
            use_abs_pos=False,
        )
        exp = config.SelectionExperimentConfig(
            dataset=ds, model=mc, run=config.SelectionRunConfig()
        )
        model = models.build_selection_model(exp)
        assert isinstance(model, models.ItgptSelectionModel)
        model.eval()
        self.assertIsNone(model.step_pos)
        self.assertIsNone(model.audio_pos)
        assert model.audio_encoder is not None
        self.assertTrue(model.audio_encoder.use_mert_attack_sustain)

        # Attack vs sustain asymmetry: swapping pre-onset vs post-onset frames changes output
        win = 2 * ds.audio_radius + 1
        mert_a = torch.zeros((1, 4, win, constants.MERT_DIM))
        mert_a[:, :, : ds.audio_radius, :] = 1.0
        mert_b = torch.zeros((1, 4, win, constants.MERT_DIM))
        mert_b[:, :, ds.audio_radius + 1 :, :] = 1.0
        with torch.no_grad():
            enc_a, vq_a = model.audio_encoder(mert_a)
            enc_b, _ = model.audio_encoder(mert_b)
            self.assertEqual(enc_a.shape, (1, 4, 64))
            self.assertEqual(float(vq_a.item()), 0.0)
            self.assertFalse(torch.allclose(enc_a, enc_b, atol=1e-4))

        # Train + reload checkpoint roundtrip
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            index_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True
            )
            out_dir = root / "itgpt_mert_as_noabs"
            exp.dataset = config.SelectionDatasetConfig(
                training_index_path=str(index_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=4,
                context_len=16,
                batch_size=2,
            )
            exp.run = config.SelectionRunConfig(
                epoch=1,
                steps_per_epoch=1,
                eval_every_epochs=1,
                mixed_precision=False,
                model_output_dir=str(out_dir),
            )
            trainers.train_selection(exp, device="cpu", precision="fp32")
            reloaded, loaded_exp, _ = models.load_selection_checkpoint(
                out_dir / "best.pt", device="cpu"
            )
            assert isinstance(reloaded, models.ItgptSelectionModel)
            self.assertIsNone(reloaded.step_pos)
            self.assertIsNone(reloaded.audio_pos)
            self.assertTrue(loaded_exp.model.use_mert_attack_sustain)
            self.assertFalse(loaded_exp.model.use_abs_pos)


if __name__ == "__main__":
    unittest.main()
