"""Selection RSI speedup parity integration tests."""

from __future__ import annotations

import json
import pathlib
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from scripts import cache_selection_teacher_logits, eval_selection_ensemble
from stepcovnet.selection import (
    config,
    constants,
    datasets,
    evaluation,
    models,
)
from tests.selection._fixtures import (
    _SMALL_DDCL_MERT_HIDDEN,
    _SMALL_MERT_DIM,
    _write_synthetic_selection_dataset,
)


class RsiSpeedupParityTest(unittest.TestCase):
    def test_eval_ensemble_model_major_m0_reuse_logits_cache_and_k4_only(self) -> None:
        """Verify <= 1e-5 parity for model-major m=0 reuse, --logits_cache_dir, and --k4_tta_only."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            idx_payload = json.loads(idx_path.read_text(encoding="utf-8"))
            dst_dir = root / "pack" / "song_val_2"
            shutil.copytree(root / "pack" / "song_val", dst_dir)
            for fname in ("song_val.chart.json", "song_val.mert.npy", "song_val.ogg"):
                (dst_dir / fname).rename(
                    dst_dir / fname.replace("song_val", "song_val_2")
                )
            cpath = dst_dir / "song_val_2.chart.json"
            cpayload = json.loads(cpath.read_text(encoding="utf-8"))
            cpayload["normalized_id"] = "song_val_2"
            cpayload["source_pack_relpath"] = "pack/song_val_2"
            cpayload["audio_filename"] = "song_val_2.ogg"
            cpayload["audio_resolved_relpath"] = "pack/song_val_2/song_val_2.ogg"
            cpath.write_text(json.dumps(cpayload), encoding="utf-8")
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
                        seed=40 + idx_m,
                    ),
                )
                out_dir.mkdir(parents=True, exist_ok=True)
                torch.manual_seed(50 + idx_m)
                models.save_selection_checkpoint(
                    models.build_selection_model(exp), exp, out_dir / "best.pt"
                )
                ckpt_paths.append(out_dir / "best.pt")

            # 1. Direct m=0 reuse parity against standalone predict_chart_logits[_k4_tta].
            mdl0, exp0, _ = models.load_selection_checkpoint(
                ckpt_paths[0], device="cpu"
            )
            val_charts = datasets.load_selection_split(exp0.dataset, split="val")
            s_col, k4_col = eval_selection_ensemble._collect_single_model_chart_logits(
                mdl0,
                exp0,
                val_charts,
                blend_mode="probs",
                device=torch.device("cpu"),
                k4_tta=True,
                k4_tta_keep_step0=True,
                return_single_view=True,
            )
            assert s_col is not None and k4_col is not None
            for c_i, ch in enumerate(val_charts):
                ref_s = evaluation.predict_chart_logits(
                    mdl0, ch, exp0, device=torch.device("cpu"), mirror_mode=0
                )
                ref_k4 = evaluation.predict_chart_logits_k4_tta(
                    mdl0,
                    ch,
                    exp0,
                    device=torch.device("cpu"),
                    blend_mode="probs",
                    keep_step0=True,
                )
                np.testing.assert_allclose(s_col[c_i], ref_s, atol=1e-5, rtol=1e-5)
                np.testing.assert_allclose(k4_col[c_i], ref_k4, atol=1e-5, rtol=1e-5)

            # 2. Uncached vs cached (--logits_cache_dir) + zero-reload cache hit proof.
            rep_uncached = eval_selection_ensemble.evaluate_selection_ensemble(
                ckpt_paths,
                weights=[0.6, 0.4],
                blend_mode="probs",
                split="val",
                device="cpu",
                include_freerun=False,
                k4_tta=True,
                k4_tta_keep_step0=True,
                oof_meta_router=True,
                meta_router_folds=2,
            )
            cache_dir = root / "logits_cache"
            rep_cached_write = eval_selection_ensemble.evaluate_selection_ensemble(
                ckpt_paths,
                weights=[0.6, 0.4],
                blend_mode="probs",
                split="val",
                device="cpu",
                include_freerun=False,
                k4_tta=True,
                k4_tta_keep_step0=True,
                logits_cache_dir=cache_dir,
                oof_meta_router=True,
                meta_router_folds=2,
            )
            self.assertEqual(len(list(cache_dir.glob("*.npz"))), 4)
            with mock.patch.object(
                models,
                "load_selection_checkpoint",
                side_effect=AssertionError("cache hit must not reload checkpoints"),
            ):
                rep_cached_hit = eval_selection_ensemble.evaluate_selection_ensemble(
                    ckpt_paths,
                    weights=[0.6, 0.4],
                    blend_mode="probs",
                    split="val",
                    device="cpu",
                    include_freerun=False,
                    k4_tta=True,
                    k4_tta_keep_step0=True,
                    logits_cache_dir=cache_dir,
                    oof_meta_router=True,
                    meta_router_folds=2,
                )

            for key in ("eval", "k4_tta", "oof_meta_router", "k4_tta_oof_meta_router"):
                self.assertAlmostEqual(
                    rep_uncached[key]["micro"]["loss"],
                    rep_cached_write[key]["micro"]["loss"],
                    places=6,
                )
                self.assertAlmostEqual(
                    rep_uncached[key]["micro"]["loss"],
                    rep_cached_hit[key]["micro"]["loss"],
                    places=6,
                )

            # 3. max_charts=1 gets a distinct cache key and never collides.
            rep_cap1 = eval_selection_ensemble.evaluate_selection_ensemble(
                ckpt_paths,
                weights=[0.6, 0.4],
                blend_mode="probs",
                split="val",
                device="cpu",
                max_charts=1,
                include_freerun=False,
                k4_tta=True,
                logits_cache_dir=cache_dir,
            )
            self.assertEqual(rep_cap1["eval"]["micro"]["n_charts"], 1)
            self.assertEqual(rep_cap1["eval"]["micro"]["n_steps"], 24)

            # 4. --k4_tta_only skips single-view eval/router and matches K4 metrics.
            k4_only_json = root / "ens_k4_only.json"
            self.assertEqual(
                eval_selection_ensemble.main(
                    [
                        "--checkpoints",
                        str(ckpt_paths[0]),
                        str(ckpt_paths[1]),
                        "--weights",
                        "0.6",
                        "0.4",
                        "--split",
                        "val",
                        "--device",
                        "cpu",
                        "--skip_freerun",
                        "--k4_tta",
                        "--k4_tta_keep_step0",
                        "--k4_tta_only",
                        "--logits_cache_dir",
                        str(cache_dir),
                        "--oof_meta_router",
                        "--meta_router_folds",
                        "2",
                        "--output_json",
                        str(k4_only_json),
                    ]
                ),
                0,
            )
            rep_k4_only = json.loads(k4_only_json.read_text(encoding="utf-8"))
            self.assertNotIn("eval", rep_k4_only)
            self.assertNotIn("oof_meta_router", rep_k4_only)
            for key in ("k4_tta", "k4_tta_oof_meta_router"):
                self.assertAlmostEqual(
                    rep_k4_only[key]["micro"]["loss"],
                    rep_uncached[key]["micro"]["loss"],
                    places=6,
                )

    def test_cache_teacher_logits_streaming_and_no_amp_parity(self) -> None:
        """Model-major streaming teacher caching matches manual K4 ensemble blend."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ckpt_paths: list[pathlib.Path] = []
            for idx_m, mtype in enumerate(
                (constants.MODEL_TYPE_DDC, constants.MODEL_TYPE_DDCL)
            ):
                out_dir = root / f"t_ckpt_{idx_m}"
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
                        seed=50 + idx_m,
                    ),
                )
                out_dir.mkdir(parents=True, exist_ok=True)
                torch.manual_seed(50 + idx_m)
                models.save_selection_checkpoint(
                    models.build_selection_model(exp), exp, out_dir / "best.pt"
                )
                ckpt_paths.append(out_dir / "best.pt")

            loaded = [
                models.load_selection_checkpoint(p, device="cpu")[:2]
                for p in ckpt_paths
            ]
            val_chart = datasets.load_selection_split(
                loaded[0][1].dataset, split="val"
            )[0]

            for blend_mode in ("probs", "logits"):
                per_model = [
                    evaluation.predict_chart_logits_k4_tta(
                        mdl,
                        val_chart,
                        exp,
                        device=torch.device("cpu"),
                        blend_mode=blend_mode,
                    )
                    for mdl, exp in loaded
                ]
                ref_logits = evaluation.blend_selection_logits(
                    per_model, [0.6, 0.4], mode=blend_mode
                )
                ref_loss = evaluation.score_chart_logits(
                    ref_logits, val_chart.arrow_codes
                )
                ref_probs = cache_selection_teacher_logits._logits_to_probs(
                    ref_logits, temperature=1.5
                )

                out_npz = root / f"teacher_{blend_mode}.npz"
                out_json = root / f"teacher_{blend_mode}.json"
                rc = cache_selection_teacher_logits.main(
                    [
                        "--checkpoints",
                        str(ckpt_paths[0]),
                        str(ckpt_paths[1]),
                        "--weights",
                        "0.6",
                        "0.4",
                        "--blend_mode",
                        blend_mode,
                        "--k4_tta",
                        "--split",
                        "val",
                        "--top_k",
                        "32",
                        "--temperature",
                        "1.5",
                        "--device",
                        "cpu",
                        "--no_amp",
                        "--output",
                        str(out_npz),
                        "--output_json",
                        str(out_json),
                    ]
                )
                self.assertEqual(rc, 0)
                rep = json.loads(out_json.read_text(encoding="utf-8"))
                self.assertEqual(rep["amp"], "fp32")
                self.assertAlmostEqual(
                    rep["teacher_micro"]["loss"],
                    ref_loss["loss_sum"] / ref_loss["n_steps"],
                    places=5,
                )
                bundle = datasets.load_teacher_kd_bundle(out_npz)
                entry = bundle.get(val_chart.song_key, val_chart.difficulty)
                assert entry is not None
                expanded = datasets.gather_teacher_probs(
                    entry, np.arange(val_chart.n_steps, dtype=np.int64), mirror_mode=0
                )
                # Verify top-K mass & values match float16 quantization closely.
                top_idx = entry.top_k_indices
                assert top_idx is not None
                np.testing.assert_allclose(
                    np.take_along_axis(expanded, top_idx, axis=-1),
                    np.take_along_axis(ref_probs, top_idx, axis=-1),
                    atol=2e-3,
                )

            # Verify default use_amp=True path executes cleanly as well.
            rep_amp = cache_selection_teacher_logits.cache_selection_teacher_logits(
                ckpt_paths,
                root / "teacher_amp.npz",
                weights=[0.6, 0.4],
                k4_tta=True,
                split="val",
                device="cpu",
                use_amp=True,
            )
            self.assertTrue(np.isfinite(rep_amp["teacher_micro"]["loss"]))


if __name__ == "__main__":
    unittest.main()
