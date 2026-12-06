from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

import numpy as np
import torch

from scripts import eval_selection_ensemble
from stepcovnet.selection import (
    config,
    constants,
    losses,
    models,
    trainers,
)
from stepcovnet.selection import (
    train as selection_train,
)
from tests.selection._selection_test_helpers import (
    _SMALL_MERT_DIM,
    _arrow_code,
    _write_synthetic_selection_dataset,
)


class SelectionLossesTransferAndEnsembleTest(unittest.TestCase):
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

    def test_eval_selection_ensemble_heterogeneous_ddcl_and_itgpt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            index_path = _write_synthetic_selection_dataset(
                root, with_mel=True, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ddcl_dir = root / "ens_ddcl"
            ddcl_exp = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(index_path),
                    data_root=str(root),
                    audio_feature_type="mel",
                    audio_radius=7,
                    context_len=16,
                    ddcl_audio_steps=4,
                    batch_size=4,
                    use_hold_state_input=True,
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDCL,
                    lstm_units=16,
                    lstm_layers=1,
                    convlstm_filters=(4, 8),
                    fc_dims=(32, 16),
                    use_ddcl_future_rhythm=True,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=1,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    model_output_dir=str(ddcl_dir),
                ),
            )
            ddcl_dir.mkdir(parents=True, exist_ok=True)
            torch.manual_seed(11)
            models.save_selection_checkpoint(
                models.build_selection_model(ddcl_exp), ddcl_exp, ddcl_dir / "best.pt"
            )

            itgpt_dir = root / "ens_itgpt"
            itgpt_exp = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(index_path),
                    data_root=str(root),
                    audio_feature_type="mert",
                    audio_radius=4,
                    context_len=16,
                    batch_size=2,
                    use_hold_state_input=True,
                    use_panel_recency_input=True,
                    use_density_input=True,
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_ITGPT,
                    d_model=32,
                    n_heads=4,
                    n_audio_layers=1,
                    n_pre_cross_layers=1,
                    n_cross_layers=1,
                    n_post_cross_layers=1,
                    dropout_rate=0.0,
                    use_mert_attack_sustain=True,
                    use_abs_pos=False,
                    mert_dim=_SMALL_MERT_DIM,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=1,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    model_output_dir=str(itgpt_dir),
                ),
            )
            itgpt_dir.mkdir(parents=True, exist_ok=True)
            torch.manual_seed(12)
            models.save_selection_checkpoint(
                models.build_selection_model(itgpt_exp),
                itgpt_exp,
                itgpt_dir / "best.pt",
            )

            out_probs = root / "ens_probs.json"
            rc_probs = eval_selection_ensemble.main(
                [
                    "--checkpoints",
                    str(ddcl_dir / "best.pt"),
                    str(itgpt_dir / "best.pt"),
                    "--weights",
                    "0.4",
                    "0.6",
                    "--blend_mode",
                    "probs",
                    "--split",
                    "val",
                    "--device",
                    "cpu",
                    "--freerun_greedy",
                    "--output_json",
                    str(out_probs),
                ]
            )
            self.assertEqual(rc_probs, 0)
            rep = json.loads(out_probs.read_text(encoding="utf-8"))
            self.assertEqual(
                rep["model_types"],
                [constants.MODEL_TYPE_DDCL, constants.MODEL_TYPE_ITGPT],
            )
            self.assertEqual(rep["eval"]["micro"]["n_steps"], 24)
            self.assertEqual(rep["freerun_constrained"]["hard_validity"], 1.0)
            self.assertEqual(rep["freerun_constrained"]["n_violations"], 0.0)
            self.assertIn("playability", rep["freerun_constrained"])
            self.assertIn(
                "pred_doublestep_rate", rep["freerun_constrained"]["playability"]
            )
            self.assertIn("hold_durations", rep["freerun_constrained"]["playability"])

            rep_logits = eval_selection_ensemble.evaluate_selection_ensemble(
                [ddcl_dir / "best.pt", itgpt_dir / "best.pt"],
                blend_mode="logits",
                split="val",
                device="cpu",
                include_freerun=False,
            )
            self.assertEqual(rep_logits["blend_mode"], "logits")
            self.assertNotIn("freerun_constrained", rep_logits)

    def test_note_kind_marginal_aux_loss_and_ddcl_ctx128_training(self) -> None:
        """5-way note-kind LUT, marginal CE math, config validation, and DDCL smoke."""
        counts = [
            int(np.sum(np.equal(constants.ARROW_TO_NOTE_KIND, k))) for k in range(5)
        ]
        self.assertEqual(counts, [4, 11, 175, 65, 1])
        self.assertEqual(sum(counts), constants.N_ARROW_CLASSES)
        self.assertEqual(int(constants.ARROW_TO_NOTE_KIND[_arrow_code("1000")]), 0)
        self.assertEqual(int(constants.ARROW_TO_NOTE_KIND[_arrow_code("1100")]), 1)
        self.assertEqual(int(constants.ARROW_TO_NOTE_KIND[_arrow_code("2000")]), 2)
        self.assertEqual(int(constants.ARROW_TO_NOTE_KIND[_arrow_code("2030")]), 2)
        self.assertEqual(int(constants.ARROW_TO_NOTE_KIND[_arrow_code("0030")]), 3)
        self.assertEqual(int(constants.ARROW_TO_NOTE_KIND[_arrow_code("0000")]), 4)

        with self.assertRaises(ValueError):
            config.SelectionRunConfig(note_kind_aux_loss_weight=-0.1)
        with self.assertRaises(ValueError):
            config.SelectionRunConfig(note_kind_class_weights=(1.0, 1.0))
        with self.assertRaises(ValueError):
            config.SelectionRunConfig(note_kind_class_weights=(1.0, 0.0, 1.0, 1.0, 1.0))

        # Uniform logits -> loss for target class of kind k is exact -log(count_k / 256).
        uniform = torch.zeros(1, 5, constants.N_ARROW_CLASSES)
        kind_targets = torch.tensor(
            [
                [
                    _arrow_code("1000"),
                    _arrow_code("1100"),
                    _arrow_code("2000"),
                    _arrow_code("0030"),
                    _arrow_code("0000"),
                ]
            ],
            dtype=torch.long,
        )
        loss_u = losses.selection_note_kind_marginal_ce(uniform, kind_targets)
        expected_u = float(np.mean([-np.log(c / 256.0) for c in counts]))
        self.assertAlmostEqual(float(loss_u.item()), expected_u, places=5)

        # Uniform weight scaling [2,2,2,2,2] equals unweighted loss.
        loss_u_scaled = losses.selection_note_kind_marginal_ce(
            uniform, kind_targets, class_weights=(2.0, 2.0, 2.0, 2.0, 2.0)
        )
        self.assertAlmostEqual(float(loss_u_scaled.item()), expected_u, places=5)

        # Splitting probability evenly across two jump classes yields ~0 note-kind loss
        # and ignored (-100) positions receive zero gradient.
        split_logits = torch.full((1, 2, constants.N_ARROW_CLASSES), -30.0)
        split_logits[0, 0, _arrow_code("1001")] = 0.0
        split_logits[0, 0, _arrow_code("0110")] = 0.0
        split_logits = split_logits.requires_grad_(True)
        split_targets = torch.tensor([[_arrow_code("1100"), -100]], dtype=torch.long)
        loss_split = losses.selection_note_kind_marginal_ce(split_logits, split_targets)
        self.assertLess(float(loss_split.item()), 1e-6)
        loss_split.backward()
        assert split_logits.grad is not None
        self.assertEqual(float(split_logits.grad[0, 1].abs().max().item()), 0.0)

        all_ignored = torch.full((1, 3), -100, dtype=torch.long)
        loss_empty = losses.selection_note_kind_marginal_ce(
            uniform[:, :3, :], all_ignored
        )
        self.assertEqual(float(loss_empty.item()), 0.0)

        # Config serialization round-trip and checked-in ctx128 configs load cleanly.
        for cfg_name in (
            "configs/selection/ddcl_mert_allpad_large_ctx128_nkaux_cos56.json",
            "configs/selection/ddcl_mert_allpad_large_ctx128_eval_final_pad.json",
            "configs/selection/ddcl_mert_allpad_large_ctx128_eval_fraxtil.json",
        ):
            loaded = config.SelectionExperimentConfig.from_json(cfg_name)
            self.assertEqual(loaded.dataset.context_len, 128)
            self.assertAlmostEqual(loaded.run.note_kind_aux_loss_weight, 0.2)
            self.assertEqual(
                loaded.run.note_kind_class_weights, (1.0, 1.5, 1.5, 1.0, 1.0)
            )
            rt = config.SelectionExperimentConfig.from_dict(loaded.as_dict())
            self.assertEqual(rt.run.note_kind_class_weights, (1.0, 1.5, 1.5, 1.0, 1.0))

        # End-to-end 1-epoch DDCL smoke with context_len=128 and note-kind aux loss.
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            index_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=False
            )
            out_dir = root / "ddcl_nkaux_ctx128"
            exp = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(index_path),
                    data_root=str(root),
                    audio_feature_type="none",
                    context_len=128,
                    ddcl_audio_steps=4,
                    ddcl_target_steps=8,
                    batch_size=2,
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDCL,
                    lstm_units=16,
                    lstm_layers=1,
                    convlstm_filters=(4, 8),
                    fc_dims=(32, 16),
                    fc_dropout=0.0,
                    lstm_dropout=0.0,
                    use_ddcl_future_rhythm=True,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=1,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    panel_aux_loss_weight=0.15,
                    note_kind_aux_loss_weight=0.2,
                    note_kind_class_weights=(1.0, 1.5, 1.5, 1.0, 1.0),
                    model_output_dir=str(out_dir),
                ),
            )
            summary = trainers.train_selection(exp, device="cpu", precision="fp32")
            self.assertTrue(np.isfinite(summary["best_val_loss"]))
            self.assertTrue((out_dir / "best_acc.pt").is_file())


if __name__ == "__main__":
    unittest.main()
