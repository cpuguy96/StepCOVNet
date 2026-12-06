"""Selection EMA decay and step-0 Klein-4 TTA integration tests."""

from __future__ import annotations

import dataclasses
import json
import pathlib
import shutil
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
from stepcovnet.selection import (
    eval as selection_eval,
)
from stepcovnet.selection.ensemble import cli as ensemble_cli
from stepcovnet.selection.ensemble import oof_router
from tests.selection._fixtures import (
    _SMALL_DDCL_MERT_HIDDEN,
    _SMALL_MERT_DIM,
    _write_synthetic_selection_dataset,
)


class EmaDecayAndStep0K4TtaTest(unittest.TestCase):
    def test_ema_decay_validation_dual_eval_and_resume(self) -> None:
        """ema_decay > 0 maintains shadow weights, saves best_ema/last_ema, and resumes."""
        self.assertEqual(config.SelectionRunConfig().ema_decay, 0.0)
        with self.assertRaises(ValueError):
            config.SelectionRunConfig(ema_decay=-0.1)
        with self.assertRaises(ValueError):
            config.SelectionRunConfig(ema_decay=1.0)

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            out_dir = root / "ema_run"
            exp = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(idx_path),
                    data_root=str(root),
                    audio_feature_type="mert",
                    audio_radius=2,
                    context_len=16,
                    batch_size=4,
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDC,
                    lstm_units=16,
                    lstm_layers=1,
                    dropout_rate=0.0,
                    audio_dropout=0.0,
                    mert_dim=_SMALL_MERT_DIM,
                ),
                run=config.SelectionRunConfig(
                    epoch=2,
                    steps_per_epoch=3,
                    eval_every_epochs=1,
                    learning_rate=5e-3,
                    ema_decay=0.9,
                    mixed_precision=False,
                    model_output_dir=str(out_dir),
                ),
            )
            summary = trainers.train_selection(exp, device="cpu", precision="fp32")
            for fname in (
                "best.pt",
                "best_acc.pt",
                "best_ema.pt",
                "last.pt",
                "last_ema.pt",
                "resume_state.pt",
                "val_metrics.json",
            ):
                self.assertTrue((out_dir / fname).is_file(), f"missing {fname}")

            self.assertIn("best_ema_val_loss", summary)
            self.assertIn("best_ema_val_acc", summary)
            self.assertTrue(np.isfinite(summary["best_ema_val_loss"]))
            self.assertLessEqual(
                summary["best_val_loss"], summary["best_ema_val_loss"] + 1e-6
            )

            m_best_ema, _, extra_ema = models.load_selection_checkpoint(
                out_dir / "best_ema.pt", device="cpu"
            )
            self.assertTrue(extra_ema.get("ema"))
            m_last, _, _ = models.load_selection_checkpoint(
                out_dir / "last.pt", device="cpu"
            )
            m_last_ema, _, extra_last_ema = models.load_selection_checkpoint(
                out_dir / "last_ema.pt", device="cpu"
            )
            self.assertTrue(extra_last_ema.get("ema"))
            max_diff = max(
                float((p1 - p2).abs().max().item())
                for p1, p2 in zip(
                    m_last.parameters(), m_last_ema.parameters(), strict=True
                )
            )
            self.assertGreater(max_diff, 1e-6)
            del m_best_ema

            # Resume for epoch 3 and confirm clean resume state propagation.
            exp_resume = dataclasses.replace(
                exp, run=dataclasses.replace(exp.run, epoch=3, resume=True)
            )
            sum_resumed = trainers.train_selection(
                exp_resume, device="cpu", precision="fp32"
            )
            self.assertTrue(np.isfinite(sum_resumed["best_ema_val_loss"]))
            _, _, extra_last3 = models.load_selection_checkpoint(
                out_dir / "last_ema.pt", device="cpu"
            )
            self.assertEqual(extra_last3.get("epoch"), 3)

    def test_k4_tta_keep_step0_across_eval_and_ensemble(self) -> None:
        """--k4_tta_keep_step0 preserves m=0 identity logits at t=0 and K4 at t>=1."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ckpt_paths: list[pathlib.Path] = []
            for idx_m, mtype in enumerate(
                (constants.MODEL_TYPE_DDC, constants.MODEL_TYPE_DDCL)
            ):
                out_dir = root / f"ckpt_{idx_m}"
                exp = config.SelectionExperimentConfig(
                    dataset=config.SelectionDatasetConfig(
                        training_index_path=str(idx_path),
                        data_root=str(root),
                        audio_feature_type="mert",
                        audio_radius=3,
                        context_len=16,
                        ddcl_audio_steps=4,
                        batch_size=4,
                    ),
                    model=config.SelectionModelConfig(
                        model_type=mtype,
                        lstm_units=16,
                        lstm_layers=1,
                        convlstm_filters=(4, 8),
                        fc_dims=(16, 16),
                        fc_dropout=0.0,
                        lstm_dropout=0.0,
                        dropout_rate=0.0,
                        audio_dropout=0.0,
                        mert_dim=_SMALL_MERT_DIM,
                        ddcl_mert_hidden_dim=_SMALL_DDCL_MERT_HIDDEN,
                    ),
                    run=config.SelectionRunConfig(
                        epoch=1,
                        steps_per_epoch=2,
                        eval_every_epochs=1,
                        mixed_precision=False,
                        model_output_dir=str(out_dir),
                        seed=20 + idx_m,
                    ),
                )
                out_dir.mkdir(parents=True, exist_ok=True)
                torch.manual_seed(50 + idx_m)
                models.save_selection_checkpoint(
                    models.build_selection_model(exp), exp, out_dir / "best.pt"
                )
                ckpt_paths.append(out_dir / "best.pt")

            mdl, exp_loaded, _ = models.load_selection_checkpoint(
                ckpt_paths[0], device="cpu"
            )
            val_charts = datasets.load_selection_split(exp_loaded.dataset, split="val")
            chart = val_charts[0]

            lg_m0 = evaluation.predict_chart_logits(
                mdl, chart, exp_loaded, device=torch.device("cpu"), mirror_mode=0
            )
            lg_k4_all = evaluation.predict_chart_logits_k4_tta(
                mdl, chart, exp_loaded, device=torch.device("cpu"), keep_step0=False
            )
            lg_k4_s0 = evaluation.predict_chart_logits_k4_tta(
                mdl, chart, exp_loaded, device=torch.device("cpu"), keep_step0=True
            )
            np.testing.assert_allclose(lg_k4_s0[0], lg_m0[0], atol=1e-6)
            np.testing.assert_allclose(lg_k4_s0[1:], lg_k4_all[1:], atol=1e-6)
            self.assertGreater(float(np.max(np.abs(lg_k4_s0[0] - lg_k4_all[0]))), 1e-4)

            eval_s0_json = root / "eval_k4_s0.json"
            self.assertEqual(
                selection_eval.main(
                    [
                        "--checkpoint",
                        str(ckpt_paths[0]),
                        "--split",
                        "val",
                        "--device",
                        "cpu",
                        "--k4_tta",
                        "--k4_tta_keep_step0",
                        "--output_json",
                        str(eval_s0_json),
                    ]
                ),
                0,
            )
            rep_eval = json.loads(eval_s0_json.read_text(encoding="utf-8"))
            self.assertIn("k4_tta", rep_eval)
            self.assertTrue(np.isfinite(rep_eval["k4_tta"]["micro"]["loss"]))

            ens_s0_json = root / "ens_k4_s0.json"
            self.assertEqual(
                ensemble_cli.main(
                    [
                        "--checkpoints",
                        str(ckpt_paths[0]),
                        str(ckpt_paths[1]),
                        "--split",
                        "val",
                        "--device",
                        "cpu",
                        "--skip_freerun",
                        "--k4_tta",
                        "--k4_tta_keep_step0",
                        "--output_json",
                        str(ens_s0_json),
                    ]
                ),
                0,
            )
            rep_ens = json.loads(ens_s0_json.read_text(encoding="utf-8"))
            self.assertIn("k4_tta", rep_ens)
            self.assertEqual(rep_ens["k4_tta"]["micro"]["n_steps"], 24)

    def test_oof_meta_router_hybrid_inner_cv_and_cli(self) -> None:
        """--meta_router_hybrid runs inner song-grouped CV (alpha_logp, T_ens) cleanly."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            idx_payload = json.loads(idx_path.read_text(encoding="utf-8"))
            base_val_entry = dict(idx_payload["entries"][1])
            for extra_i in range(2, 6):
                new_id = f"song_val_{extra_i}"
                dst_dir = root / "pack" / new_id
                shutil.copytree(root / "pack" / "song_val", dst_dir)
                for fname in (
                    "song_val.chart.json",
                    "song_val.mert.npy",
                    "song_val.ogg",
                ):
                    (dst_dir / fname).rename(
                        dst_dir / fname.replace("song_val", new_id)
                    )
                cpath = dst_dir / f"{new_id}.chart.json"
                cpayload = json.loads(cpath.read_text(encoding="utf-8"))
                cpayload["normalized_id"] = new_id
                cpayload["source_pack_relpath"] = f"pack/{new_id}"
                cpayload["audio_filename"] = f"{new_id}.ogg"
                cpayload["audio_resolved_relpath"] = f"pack/{new_id}/{new_id}.ogg"
                cpath.write_text(json.dumps(cpayload), encoding="utf-8")
                entry = dict(base_val_entry)
                entry.update(
                    {
                        "normalized_id": new_id,
                        "output_relpath": f"pack/{new_id}",
                        "chart_relpath": f"pack/{new_id}/{new_id}.chart.json",
                        "audio_relpath": f"pack/{new_id}/{new_id}.ogg",
                    }
                )
                idx_payload["entries"].append(entry)
            idx_path.write_text(json.dumps(idx_payload), encoding="utf-8")

            ckpt_paths: list[pathlib.Path] = []
            for idx_m, mtype in enumerate(
                (constants.MODEL_TYPE_DDC, constants.MODEL_TYPE_DDCL)
            ):
                out_dir = root / f"ckpt_{idx_m}"
                exp = config.SelectionExperimentConfig(
                    dataset=config.SelectionDatasetConfig(
                        training_index_path=str(idx_path),
                        data_root=str(root),
                        audio_feature_type="mert",
                        audio_radius=3,
                        context_len=16,
                        ddcl_audio_steps=4,
                        batch_size=4,
                    ),
                    model=config.SelectionModelConfig(
                        model_type=mtype,
                        lstm_units=16,
                        lstm_layers=1,
                        convlstm_filters=(4, 8),
                        fc_dims=(16, 16),
                        fc_dropout=0.0,
                        lstm_dropout=0.0,
                        dropout_rate=0.0,
                        audio_dropout=0.0,
                        mert_dim=_SMALL_MERT_DIM,
                        ddcl_mert_hidden_dim=_SMALL_DDCL_MERT_HIDDEN,
                    ),
                    run=config.SelectionRunConfig(
                        epoch=1,
                        steps_per_epoch=2,
                        eval_every_epochs=1,
                        mixed_precision=False,
                        model_output_dir=str(out_dir),
                        seed=30 + idx_m,
                    ),
                )
                out_dir.mkdir(parents=True, exist_ok=True)
                torch.manual_seed(50 + idx_m)
                models.save_selection_checkpoint(
                    models.build_selection_model(exp), exp, out_dir / "best.pt"
                )
                ckpt_paths.append(out_dir / "best.pt")

            hyb_json = root / "ens_hybrid.json"
            self.assertEqual(
                ensemble_cli.main(
                    [
                        "--checkpoints",
                        str(ckpt_paths[0]),
                        str(ckpt_paths[1]),
                        "--weights",
                        "0.55",
                        "0.45",
                        "--split",
                        "val",
                        "--device",
                        "cpu",
                        "--skip_freerun",
                        "--k4_tta",
                        "--k4_tta_keep_step0",
                        "--oof_meta_router",
                        "--meta_router_folds",
                        "5",
                        "--meta_router_rich_features",
                        "--meta_router_hybrid",
                        "--output_json",
                        str(hyb_json),
                    ]
                ),
                0,
            )
            rep_hyb = json.loads(hyb_json.read_text(encoding="utf-8"))
            for key in ("oof_meta_router", "k4_tta_oof_meta_router"):
                self.assertIn(key, rep_hyb)
                rk = rep_hyb[key]
                self.assertTrue(rk["hybrid"])
                self.assertTrue(rk["rich_features"])
                self.assertEqual(rk["blend_mode"], "hybrid")
                self.assertEqual(rk["n_songs"], 5)
                self.assertEqual(rk["n_folds"], 5)
                self.assertEqual(rk["micro"]["n_steps"], 120)
                self.assertTrue(np.isfinite(rk["micro"]["loss"]))
                self.assertEqual(len(rk["fold_temperatures"]), 5)
                self.assertEqual(len(rk["hybrid_inner_cv_params"]), 5)
                for hp in rk["hybrid_inner_cv_params"]:
                    self.assertTrue(0.0 <= hp["alpha_logp"] <= 1.0)
                    self.assertTrue(0.85 <= hp["t_ens"] <= 1.15)

            # Edge case: 2-song dataset -> 1 train song per outer fold fallback.
            val_charts = datasets.load_selection_split(
                config.SelectionDatasetConfig(
                    training_index_path=str(idx_path),
                    data_root=str(root),
                    audio_feature_type="mert",
                    audio_radius=3,
                ),
                split="val",
            )[:2]
            rng = np.random.default_rng(9)
            fake_logits = [
                [
                    rng.normal(size=(c.n_steps, constants.N_ARROW_CLASSES)).astype(
                        np.float32
                    )
                    for _ in range(2)
                ]
                for c in val_charts
            ]
            rep_2song = oof_router.evaluate_oof_meta_router(
                val_charts,
                fake_logits,
                [0.5, 0.5],
                n_folds=2,
                rich_features=True,
                hybrid=True,
            )
            self.assertTrue(rep_2song["hybrid"])
            self.assertEqual(rep_2song["n_folds"], 2)
            self.assertTrue(np.isfinite(rep_2song["micro"]["loss"]))


if __name__ == "__main__":
    unittest.main()
