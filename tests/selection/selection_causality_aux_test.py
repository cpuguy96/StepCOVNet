"""Selection panel-recency causality, lookahead, R-Drop, and marginal aux tests."""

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
    losses,
    models,
    trainers,
)
from stepcovnet.selection import (
    train as selection_train,
)
from tests.selection._fixtures import (
    _arrow_code,
    _write_synthetic_selection_dataset,
)


class SelectionCausalityAndAuxLossTest(unittest.TestCase):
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

    def test_init_weights_cli_exact_and_partial_transfer(self):
        parser = selection_train._build_parser()
        parsed = parser.parse_args(
            ["--config", "c.json", "--init_weights", "models/pre.pt"]
        )
        self.assertEqual(parsed.init_weights, "models/pre.pt")

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            index_path = _write_synthetic_selection_dataset(root, with_mel=False)
            pre_dir = root / "pre"
            pre_exp = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(index_path),
                    data_root=str(root),
                    audio_feature_type="none",
                    context_len=16,
                    batch_size=2,
                    use_beat_phase=True,
                    use_hold_state_input=False,
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_ITGPT,
                    d_model=64,
                    n_heads=4,
                    n_audio_layers=1,
                    n_pre_cross_layers=1,
                    n_cross_layers=1,
                    n_post_cross_layers=1,
                    dropout_rate=0.1,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=1,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    model_output_dir=str(pre_dir),
                ),
            )
            trainers.train_selection(pre_exp, device="cpu", precision="fp32")
            pre_ckpt = pre_dir / "best.pt"
            pre_model, _, _ = models.load_selection_checkpoint(pre_ckpt, device="cpu")

            # Exact transfer loading via CLI --init_weights
            exact_dir = root / "exact_ft"
            exact_cfg_path = root / "exact_ft.json"
            exact_exp = config.SelectionExperimentConfig.from_dict(pre_exp.as_dict())
            exact_exp.run.model_output_dir = str(exact_dir)
            exact_exp.run.epoch = 1
            exact_exp.to_json(exact_cfg_path)
            rc = selection_train.main(
                [
                    "--config",
                    str(exact_cfg_path),
                    "--init_weights",
                    str(pre_ckpt),
                    "--device",
                    "cpu",
                    "--precision",
                    "fp32",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((exact_dir / "best.pt").is_file())

            # Partial transfer loading when aux_dim changes (adding hold + recency + density)
            part_dir = root / "partial_ft"
            part_exp = config.SelectionExperimentConfig.from_dict(pre_exp.as_dict())
            part_exp.dataset = config.SelectionDatasetConfig(
                training_index_path=str(index_path),
                data_root=str(root),
                audio_feature_type="none",
                context_len=16,
                batch_size=2,
                use_beat_phase=True,
                use_hold_state_input=True,
                use_panel_recency_input=True,
                use_density_input=True,
            )
            part_exp.run.model_output_dir = str(part_dir)
            part_exp.run.use_ema = True
            part_exp.run.init_weights_path = str(pre_ckpt)

            # Verify _load_init_weights copies matching tensors while skipping extra_proj shape mismatch
            target_m = models.build_selection_model(part_exp)
            trainers._load_init_weights(target_m, str(pre_ckpt))
            self.assertTrue(
                torch.equal(
                    target_m.state_dict()["step_emb.weight"],
                    pre_model.state_dict()["step_emb.weight"],
                )
            )
            self.assertEqual(
                target_m.state_dict()["step_aux_enc.extra_proj.weight"].shape,
                (32, part_exp.dataset.aux_dim - 2),
            )
            trainers.train_selection(part_exp, device="cpu", precision="fp32")
            self.assertTrue((part_dir / "best.pt").is_file())

            with self.assertRaises(FileNotFoundError):
                trainers._load_init_weights(target_m, str(root / "missing.pt"))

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

    def test_rdrop_kl_loss_and_training(self):
        with self.assertRaises(ValueError):
            config.SelectionRunConfig(rdrop_kl_weight=-0.1)

        logits1 = torch.randn(2, 6, constants.N_ARROW_CLASSES, requires_grad=True)
        logits2 = torch.randn(2, 6, constants.N_ARROW_CLASSES, requires_grad=True)
        targets = torch.randint(0, constants.N_ARROW_CLASSES, (2, 6))
        targets[:, -2:] = -100

        # Identical logits -> 0 KL
        kl_zero = losses.selection_rdrop_kl(logits1, logits1.detach(), targets)
        self.assertAlmostEqual(float(kl_zero.item()), 0.0, places=6)

        # Symmetric & positive
        kl_ab = losses.selection_rdrop_kl(logits1, logits2, targets)
        kl_ba = losses.selection_rdrop_kl(logits2, logits1, targets)
        self.assertGreater(float(kl_ab.item()), 0.0)
        self.assertAlmostEqual(float(kl_ab.item()), float(kl_ba.item()), places=5)

        # Masked positions (-100) must not affect KL or receive gradient
        logits2_masked = logits2.detach().clone()
        logits2_masked[:, -2:, :] += 50.0
        kl_masked = losses.selection_rdrop_kl(logits1, logits2_masked, targets)
        self.assertAlmostEqual(float(kl_ab.item()), float(kl_masked.item()), places=5)
        kl_ab.backward()
        assert logits1.grad is not None
        self.assertEqual(float(logits1.grad[:, -2:, :].abs().max().item()), 0.0)

        # All-ignored targets -> clean 0 without NaN
        all_ignored = torch.full((2, 6), -100, dtype=torch.long)
        kl_empty = losses.selection_rdrop_kl(logits1, logits2, all_ignored)
        self.assertEqual(float(kl_empty.item()), 0.0)

        # End-to-end training with rdrop_kl_weight > 0.0
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            index_path = _write_synthetic_selection_dataset(root, with_mel=False)
            out_dir = root / "itgpt_rdrop"
            exp = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(index_path),
                    data_root=str(root),
                    audio_feature_type="none",
                    context_len=16,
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
                    dropout_rate=0.2,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    rdrop_kl_weight=1.0,
                    model_output_dir=str(out_dir),
                ),
            )
            summary = trainers.train_selection(exp, device="cpu", precision="fp32")
            self.assertTrue(np.isfinite(summary["best_val_loss"]))
            self.assertTrue((out_dir / "best.pt").is_file())

    def test_panel_marginal_aux_loss_and_training(self):
        with self.assertRaises(ValueError):
            config.SelectionRunConfig(panel_aux_loss_weight=-0.1)

        # Uniform logits -> marginal CE per panel equals log(4)
        uniform_logits = torch.zeros(2, 5, constants.N_ARROW_CLASSES)
        targets = torch.tensor(
            [
                [
                    _arrow_code("1000"),
                    _arrow_code("0200"),
                    _arrow_code("1100"),
                    -100,
                    -100,
                ],
                [_arrow_code("0030"), _arrow_code("0001"), -100, -100, -100],
            ],
            dtype=torch.long,
        )
        loss_u = losses.selection_panel_marginal_ce(uniform_logits, targets)
        self.assertAlmostEqual(float(loss_u.item()), float(np.log(4.0)), places=5)

        # Peaked logits on exact target class -> marginal CE approaches 0 and
        # masked positions (-100) receive zero gradient
        peaked_logits = torch.zeros(2, 5, constants.N_ARROW_CLASSES, requires_grad=True)
        with torch.no_grad():
            bias = torch.zeros(2, 5, constants.N_ARROW_CLASSES)
            for b in range(2):
                for t in range(5):
                    code = int(targets[b, t].item())
                    if code >= 0:
                        bias[b, t, code] = 20.0
                    else:
                        bias[b, t, 0] = 20.0
        logits_in = (peaked_logits + bias).requires_grad_(True)
        logits_in.retain_grad()
        loss_p = losses.selection_panel_marginal_ce(logits_in, targets)
        self.assertLess(float(loss_p.item()), 1e-4)
        loss_p.backward()
        assert logits_in.grad is not None
        self.assertEqual(float(logits_in.grad[targets == -100].abs().max().item()), 0.0)

        # All-ignored targets -> clean 0 without NaN
        all_ignored = torch.full((2, 5), -100, dtype=torch.long)
        loss_empty = losses.selection_panel_marginal_ce(uniform_logits, all_ignored)
        self.assertEqual(float(loss_empty.item()), 0.0)

        # End-to-end training with panel_aux_loss_weight > 0.0 and R-Drop together
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            index_path = _write_synthetic_selection_dataset(root, with_mel=False)
            out_dir = root / "itgpt_panel_aux"
            exp = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(index_path),
                    data_root=str(root),
                    audio_feature_type="none",
                    context_len=16,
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
                    dropout_rate=0.1,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    rdrop_kl_weight=0.5,
                    panel_aux_loss_weight=0.2,
                    model_output_dir=str(out_dir),
                ),
            )
            summary = trainers.train_selection(exp, device="cpu", precision="fp32")
            self.assertTrue(np.isfinite(summary["best_val_loss"]))
            self.assertTrue((out_dir / "best.pt").is_file())


if __name__ == "__main__":
    unittest.main()
