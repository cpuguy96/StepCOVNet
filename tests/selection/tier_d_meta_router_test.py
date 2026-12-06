from __future__ import annotations

import dataclasses
import json
import pathlib
import shutil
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
    _write_synthetic_selection_dataset,
)


class TierDSpeedupsAndMetaRouterTest(unittest.TestCase):
    def test_mert_load_avoids_mmap_for_float32_and_3d_cast(self) -> None:
        """float32 2D and 3D .mert.npy caches load sequentially when casting to float16."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "final_data"
            root.mkdir()
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=32
            )
            train_npy = root / "pack" / "song_train" / "song_train.mert.npy"
            val_npy = root / "pack" / "song_val" / "song_val.mert.npy"
            train_expected = np.load(train_npy).astype(np.float16)

            # Overwrite val with a 3D (frames, layers, dim) float32 array.
            val_3d = np.stack(
                [np.load(val_npy), np.load(val_npy) * 0.5], axis=1
            ).astype(np.float32)
            np.save(val_npy, val_3d)
            val_expected = val_3d.mean(axis=1).astype(np.float16)

            ds_cfg = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=2,
                context_len=16,
                audio_cache_dtype="float16",
                lazy_audio_cache_size=4,
            )
            train_charts = datasets.load_selection_split(ds_cfg, split="train")
            val_charts = datasets.load_selection_split(ds_cfg, split="val")

            aud_train = train_charts[0].load_song_audio()
            aud_val = val_charts[0].load_song_audio()
            assert aud_train is not None and aud_val is not None
            self.assertNotIsInstance(aud_train, np.memmap)
            self.assertNotIsInstance(aud_val, np.memmap)
            self.assertEqual(aud_train.dtype, np.float16)
            self.assertEqual(aud_val.dtype, np.float16)
            self.assertEqual(aud_train.ndim, 2)
            self.assertEqual(aud_val.ndim, 2)
            self.assertFalse(aud_train.flags.writeable)
            self.assertFalse(aud_val.flags.writeable)
            np.testing.assert_array_equal(aud_train, train_expected)
            np.testing.assert_allclose(aud_val, val_expected, atol=1e-2)

    def test_ddcl_pre_pooled_mert_exact_parity_and_freerun(self) -> None:
        """Pre-pooled (2, D) DDCL MERT matches unpooled (2*R+1, D) within <= 1e-5."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=32
            )
            out_dir = root / "ddcl_mert_pool"
            exp_f32 = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(idx_path),
                    data_root=str(root),
                    audio_feature_type="mert",
                    audio_radius=7,
                    context_len=16,
                    ddcl_audio_steps=4,
                    batch_size=4,
                    audio_cache_dtype="float32",
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDCL,
                    lstm_units=16,
                    lstm_layers=1,
                    convlstm_filters=(4, 8),
                    fc_dims=(16, 16),
                    fc_dropout=0.0,
                    lstm_dropout=0.0,
                    dropout_rate=0.0,
                    audio_dropout=0.0,
                    mert_dim=32,
                    ddcl_mert_hidden_dim=16,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    model_output_dir=str(out_dir),
                ),
            )
            trainers.train_selection(exp_f32, device="cpu", precision="fp32")
            model, _, _ = models.load_selection_checkpoint(
                out_dir / "best.pt", device="cpu"
            )
            model.eval()
            val_charts = datasets.load_selection_split(exp_f32.dataset, split="val")
            chart = val_charts[0]

            # 1. sample_ddcl_batch parity (clean & shuffled grounding).
            rng_p = np.random.default_rng(7)
            rng_u = np.random.default_rng(7)
            b_pooled = datasets.sample_ddcl_batch(
                val_charts, exp_f32.dataset, rng_p, pool_ddcl_mert=True
            )
            b_unpooled = datasets.sample_ddcl_batch(
                val_charts,
                exp_f32.dataset,
                rng_u,
                pool_ddcl_mert=False,
            )
            self.assertEqual(b_pooled["past_audio"].shape, (4, 4, 2, 32))
            self.assertEqual(b_pooled["future_audio"].shape, (4, 4, 2, 32))
            self.assertEqual(b_unpooled["past_audio"].shape, (4, 4, 15, 32))
            self.assertEqual(b_unpooled["future_audio"].shape, (4, 4, 15, 32))

            def _run_ddcl(b: dict[str, np.ndarray]) -> torch.Tensor:
                with torch.no_grad():
                    return model(
                        torch.from_numpy(b["prev_tokens"]),
                        torch.from_numpy(b["aux"]),
                        past_audio=torch.from_numpy(b["past_audio"]),
                        future_audio=torch.from_numpy(b["future_audio"]),
                    )["logits"]

            logits_b_p = _run_ddcl(b_pooled)
            logits_b_u = _run_ddcl(b_unpooled)
            diff_batch = (logits_b_p - logits_b_u).abs().max().item()
            self.assertLessEqual(diff_batch, 1e-5)

            # 2. build_ddcl_step_examples parity under audio_corruption="shuffle" + full chart.
            indices = np.arange(chart.n_steps, dtype=np.int64)
            ex_p = datasets.build_ddcl_step_examples(
                chart,
                indices,
                exp_f32.dataset,
                audio_corruption="shuffle",
                corruption_seed=42,
                pool_ddcl_mert=True,
            )
            ex_u = datasets.build_ddcl_step_examples(
                chart,
                indices,
                exp_f32.dataset,
                audio_corruption="shuffle",
                corruption_seed=42,
                pool_ddcl_mert=False,
            )
            logits_p = _run_ddcl(ex_p)
            logits_u = _run_ddcl(ex_u)
            self.assertLessEqual((logits_p - logits_u).abs().max().item(), 1e-5)

            # 3. evaluate_selection_charts uses pooled windows seamlessly.
            rep_eval = evaluation.evaluate_selection_charts(
                model, val_charts, exp_f32, device=torch.device("cpu")
            )
            ex_clean_u = datasets.build_ddcl_step_examples(
                chart, indices, exp_f32.dataset, pool_ddcl_mert=False
            )
            logits_clean_u = _run_ddcl(ex_clean_u)
            loss_u = torch.nn.functional.cross_entropy(
                logits_clean_u, torch.from_numpy(ex_clean_u["targets"])
            ).item()
            self.assertAlmostEqual(rep_eval["micro"]["loss"], loss_u, places=5)

            # 4. Autoregressive generation works and produces finite output.
            gen = evaluation.generate_chart_autoregressive(
                model, chart, exp_f32, device=torch.device("cpu"), greedy=True
            )
            self.assertEqual(gen.shape, (chart.n_steps,))

            # 5. float16 cache dtype preserves float16 and stays close to unpooled.
            ds_f16 = dataclasses.replace(exp_f32.dataset, audio_cache_dtype="float16")
            charts_f16 = datasets.load_selection_split(ds_f16, split="val")
            b16_p = datasets.build_ddcl_step_examples(
                charts_f16[0], indices[:4], ds_f16, pool_ddcl_mert=True
            )
            b16_u = datasets.build_ddcl_step_examples(
                charts_f16[0], indices[:4], ds_f16, pool_ddcl_mert=False
            )
            self.assertEqual(b16_p["past_audio"].dtype, np.float16)
            self.assertEqual(b16_p["future_audio"].dtype, np.float16)
            self.assertEqual(b16_p["past_audio"].shape, (4, 4, 2, 32))
            l16_p = _run_ddcl(b16_p)
            l16_u = _run_ddcl(b16_u)
            self.assertLessEqual((l16_p - l16_u).abs().max().item(), 1e-3)

    def test_eval_selection_ensemble_oof_meta_router(self) -> None:
        """eval_selection_ensemble --oof_meta_router runs song-grouped OOF CV."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=True, with_mert=True, mert_dim=32
            )
            # Duplicate song_val into song_val_2 so val split has 2 distinct song_keys.
            val_dir_2 = root / "pack" / "song_val_2"
            shutil.copytree(root / "pack" / "song_val", val_dir_2)
            for fname in (
                "song_val.chart.json",
                "song_val.ddc_mel.npy",
                "song_val.mert.npy",
                "song_val.ogg",
            ):
                (val_dir_2 / fname).rename(
                    val_dir_2 / fname.replace("song_val", "song_val_2")
                )
            chart_json_path = val_dir_2 / "song_val_2.chart.json"
            chart_payload = json.loads(chart_json_path.read_text(encoding="utf-8"))
            chart_payload["normalized_id"] = "song_val_2"
            chart_payload["source_pack_relpath"] = "pack/song_val_2"
            chart_payload["audio_filename"] = "song_val_2.ogg"
            chart_payload["audio_resolved_relpath"] = "pack/song_val_2/song_val_2.ogg"
            chart_json_path.write_text(json.dumps(chart_payload), encoding="utf-8")

            idx_payload = json.loads(idx_path.read_text(encoding="utf-8"))
            val_entry = dict(idx_payload["entries"][1])
            val_entry.update(
                {
                    "normalized_id": "song_val_2",
                    "output_relpath": "pack/song_val_2",
                    "chart_relpath": "pack/song_val_2/song_val_2.chart.json",
                    "audio_relpath": "pack/song_val_2/song_val_2.ogg",
                }
            )
            idx_payload["entries"].append(val_entry)
            idx_path.write_text(json.dumps(idx_payload), encoding="utf-8")

            ckpt_paths: list[pathlib.Path] = []
            for idx_m, mtype in enumerate(
                (constants.MODEL_TYPE_DDCL, constants.MODEL_TYPE_DDC)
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
                        mert_dim=32,
                        ddcl_mert_hidden_dim=16,
                    ),
                    run=config.SelectionRunConfig(
                        epoch=1,
                        steps_per_epoch=2,
                        eval_every_epochs=1,
                        mixed_precision=False,
                        model_output_dir=str(out_dir),
                        seed=10 + idx_m,
                    ),
                )
                out_dir.mkdir(parents=True, exist_ok=True)
                models.save_selection_checkpoint(
                    models.build_selection_model(exp), exp, out_dir / "best.pt"
                )
                ckpt_paths.append(out_dir / "best.pt")

            base_json = root / "ens_base.json"
            router_json = root / "ens_router.json"
            k4_router_json = root / "ens_k4_router.json"
            base_args = [
                "--checkpoints",
                str(ckpt_paths[0]),
                str(ckpt_paths[1]),
                "--weights",
                "0.6",
                "0.4",
                "--logits_cache_dir",
                str(root / "lcache"),
                "--split",
                "val",
                "--device",
                "cpu",
                "--skip_freerun",
            ]
            self.assertEqual(
                eval_selection_ensemble.main(
                    [*base_args, "--output_json", str(base_json)]
                ),
                0,
            )
            rep_base = json.loads(base_json.read_text(encoding="utf-8"))
            self.assertNotIn("oof_meta_router", rep_base)
            self.assertNotIn("k4_tta_oof_meta_router", rep_base)

            self.assertEqual(
                eval_selection_ensemble.main(
                    [
                        *base_args,
                        "--oof_meta_router",
                        "--meta_router_folds",
                        "2",
                        "--meta_router_l2",
                        "0.01",
                        "--output_json",
                        str(router_json),
                    ]
                ),
                0,
            )
            rep_router = json.loads(router_json.read_text(encoding="utf-8"))
            self.assertIn("oof_meta_router", rep_router)
            router = rep_router["oof_meta_router"]
            self.assertEqual(router["n_songs"], 2)
            self.assertEqual(router["n_folds"], 2)
            self.assertEqual(router["by_difficulty"]["hard"]["n_charts"], 2)
            self.assertEqual(router["micro"]["n_steps"], 48)
            self.assertTrue(np.isfinite(router["micro"]["loss"]))
            self.assertFalse(router["rich_features"])
            self.assertFalse(router["temp_scale"])
            self.assertNotIn("fold_temperatures", router)

            self.assertEqual(
                eval_selection_ensemble.main(
                    [
                        *base_args,
                        "--k4_tta",
                        "--oof_meta_router",
                        "--meta_router_folds",
                        "2",
                        "--output_json",
                        str(k4_router_json),
                    ]
                ),
                0,
            )
            rep_k4_router = json.loads(k4_router_json.read_text(encoding="utf-8"))
            self.assertIn("oof_meta_router", rep_k4_router)
            self.assertIn("k4_tta_oof_meta_router", rep_k4_router)
            self.assertEqual(rep_k4_router["k4_tta_oof_meta_router"]["n_songs"], 2)
            self.assertEqual(
                rep_k4_router["k4_tta_oof_meta_router"]["micro"]["n_steps"], 48
            )

            # Verify --meta_router_rich_features + --meta_router_temp_scale on probs & logits.
            rich_probs_json = root / "ens_rich_probs.json"
            self.assertEqual(
                eval_selection_ensemble.main(
                    [
                        *base_args,
                        "--blend_mode",
                        "probs",
                        "--oof_meta_router",
                        "--meta_router_folds",
                        "2",
                        "--meta_router_rich_features",
                        "--meta_router_temp_scale",
                        "--output_json",
                        str(rich_probs_json),
                    ]
                ),
                0,
            )
            rep_rich_probs = json.loads(rich_probs_json.read_text(encoding="utf-8"))
            r_probs = rep_rich_probs["oof_meta_router"]
            self.assertTrue(r_probs["rich_features"])
            self.assertTrue(r_probs["temp_scale"])
            self.assertEqual(r_probs["blend_mode"], "probs")
            self.assertEqual(len(r_probs["fold_temperatures"]), 2)
            for temps in r_probs["fold_temperatures"]:
                self.assertEqual(len(temps), 2)
                self.assertTrue(all(0.5 <= t <= 2.5 for t in temps))
            self.assertEqual(r_probs["micro"]["n_steps"], 48)
            self.assertTrue(np.isfinite(r_probs["micro"]["loss"]))

            rich_logits_json = root / "ens_rich_logits.json"
            self.assertEqual(
                eval_selection_ensemble.main(
                    [
                        *base_args,
                        "--blend_mode",
                        "logits",
                        "--k4_tta",
                        "--oof_meta_router",
                        "--meta_router_folds",
                        "2",
                        "--meta_router_rich_features",
                        "--meta_router_temp_scale",
                        "--output_json",
                        str(rich_logits_json),
                    ]
                ),
                0,
            )
            rep_rich_logits = json.loads(rich_logits_json.read_text(encoding="utf-8"))
            for key in ("oof_meta_router", "k4_tta_oof_meta_router"):
                self.assertIn(key, rep_rich_logits)
                rk = rep_rich_logits[key]
                self.assertTrue(rk["rich_features"])
                self.assertTrue(rk["temp_scale"])
                self.assertEqual(rk["blend_mode"], "logits")
                self.assertEqual(len(rk["fold_temperatures"]), 2)
                self.assertEqual(rk["micro"]["n_steps"], 48)
                self.assertTrue(np.isfinite(rk["micro"]["loss"]))

            # Direct shape & finiteness check on base vs rich feature builders.
            val_charts = datasets.load_selection_split(
                config.SelectionDatasetConfig(
                    training_index_path=str(idx_path),
                    data_root=str(root),
                    audio_feature_type="mert",
                    audio_radius=3,
                ),
                split="val",
            )
            uniform_p = np.full(
                (val_charts[0].n_steps, constants.N_ARROW_CLASSES),
                1.0 / constants.N_ARROW_CLASSES,
                dtype=np.float32,
            )
            f_base = eval_selection_ensemble._build_meta_router_features(
                val_charts[0], [uniform_p, uniform_p], rich_features=False
            )
            f_rich = eval_selection_ensemble._build_meta_router_features(
                val_charts[0],
                [uniform_p, uniform_p],
                rich_features=True,
                dataset_config=config.SelectionDatasetConfig(
                    training_index_path=str(idx_path),
                    data_root=str(root),
                    audio_feature_type="mert",
                    audio_radius=3,
                ),
            )
            self.assertEqual(f_base.shape, (24, 11))
            self.assertEqual(f_rich.shape, (24, 65))
            self.assertTrue(np.all(np.isfinite(f_rich)))


if __name__ == "__main__":
    unittest.main()
