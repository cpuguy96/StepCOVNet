from __future__ import annotations

import dataclasses
import json
import pathlib
import tempfile
import time
import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet.stacking.ensemble import cli as ensemble_cli
from stepcovnet.stacking.ensemble import runner
from stepcovnet.stage2 import (
    constants,
    datasets,
    evaluation,
    models,
    teacher_cache,
    teacher_cache_cli,
)
from tests.stage2._cache_teacher_helpers import _make_experiment
from tests.stage2.selection_test import (
    _SMALL_MERT_DIM,
    _slice_selection_chart,
    _write_synthetic_selection_dataset,
)


class BatchedTeacherLogitsTest(unittest.TestCase):
    """Unit tests for batched multi-chart teacher logit caching & ensemble CLI parity."""

    def test_predict_charts_logits_batched_parity_ddc_ddcl_itgpt(self) -> None:
        """Verify fp32 parity (< 1e-4) vs single-chart calls across all 3 families."""
        torch.manual_seed(101)
        device = torch.device("cpu")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            for model_type in (
                constants.MODEL_TYPE_DDC,
                constants.MODEL_TYPE_DDCL,
                constants.MODEL_TYPE_ITGPT,
            ):
                exp = _make_experiment(idx_path, root, model_type, ctx=16)
                raw_charts = datasets.load_selection_split(exp.dataset, split="val")
                base_a = raw_charts[0]
                base_b = raw_charts[min(1, len(raw_charts) - 1)]
                mixed_charts = [
                    _slice_selection_chart(base_a, 11),
                    _slice_selection_chart(base_a, 0),
                    _slice_selection_chart(base_b, 27),
                    _slice_selection_chart(base_b, 5),
                    _slice_selection_chart(base_a, 16),
                ]
                model = models.build_selection_model(exp).to(device)
                model.eval()

                self.assertEqual(
                    evaluation.predict_charts_logits_batched(
                        model, [], exp, device=device
                    ),
                    [],
                )

                # 1. Single-view (k4_tta=False)
                batched_single = evaluation.predict_charts_logits_batched(
                    model,
                    mixed_charts,
                    exp,
                    device=device,
                    k4_tta=False,
                    eval_chart_batch_size=16,
                    ddcl_batch_size=32,
                    precision="fp32",
                )
                ref_single = [
                    evaluation.predict_chart_logits(
                        model, ch, exp, device=device, precision="fp32"
                    )
                    for ch in mixed_charts
                ]
                self.assertEqual(len(batched_single), len(mixed_charts))
                for c_i, (got, ref) in enumerate(
                    zip(batched_single, ref_single, strict=True)
                ):
                    self.assertEqual(got.shape, ref.shape)
                    self.assertEqual(got.dtype, np.float32)
                    if got.shape[0] > 0:
                        max_diff = float(np.max(np.abs(got - ref)))
                        self.assertLess(
                            max_diff,
                            1e-4,
                            f"{model_type} k4=False chart {c_i} diff={max_diff}",
                        )

                # 2. K4-TTA (probs blend)
                batched_k4 = evaluation.predict_charts_logits_batched(
                    model,
                    mixed_charts,
                    exp,
                    device=device,
                    k4_tta=True,
                    blend_mode="probs",
                    eval_chart_batch_size=8,
                    ddcl_batch_size=32,
                    precision="fp32",
                )
                ref_k4 = [
                    evaluation.predict_chart_logits_k4_tta(
                        model,
                        ch,
                        exp,
                        device=device,
                        blend_mode="probs",
                        precision="fp32",
                    )
                    for ch in mixed_charts
                ]
                for c_i, (got, ref) in enumerate(zip(batched_k4, ref_k4, strict=True)):
                    self.assertEqual(got.shape, ref.shape)
                    if got.shape[0] > 0:
                        max_diff = float(np.max(np.abs(got - ref)))
                        self.assertLess(
                            max_diff,
                            1e-4,
                            f"{model_type} k4=True probs chart {c_i} diff={max_diff}",
                        )

                # 3. K4-TTA (logits blend + keep_step0=True) & single+k4 m=0 reuse
                pair_single, pair_k4 = (
                    evaluation.predict_charts_logits_single_and_k4_batched(
                        model,
                        mixed_charts,
                        exp,
                        device=device,
                        blend_mode="logits",
                        k4_tta_keep_step0=True,
                        eval_chart_batch_size=8,
                        ddcl_batch_size=32,
                        precision="fp32",
                    )
                )
                ref_k4_step0 = [
                    evaluation.predict_chart_logits_k4_tta(
                        model,
                        ch,
                        exp,
                        device=device,
                        blend_mode="logits",
                        keep_step0=True,
                        precision="fp32",
                    )
                    for ch in mixed_charts
                ]
                for c_i, (got_s, got_k4, r_s, r_k4) in enumerate(
                    zip(pair_single, pair_k4, ref_single, ref_k4_step0, strict=True)
                ):
                    if r_s.shape[0] > 0:
                        self.assertLess(
                            float(np.max(np.abs(got_s - r_s))),
                            1e-4,
                            f"{model_type} reused m=0 chart {c_i}",
                        )
                        self.assertLess(
                            float(np.max(np.abs(got_k4 - r_k4))),
                            1e-4,
                            f"{model_type} k4 keep_step0 chart {c_i}",
                        )

    def test_cache_selection_teacher_logits_batched_cli_parity_and_timing(
        self,
    ) -> None:
        """Verify CLI cache_selection_teacher_logits parity (bs=1 vs batched) + timing."""
        torch.manual_seed(202)
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ckpt_paths: list[pathlib.Path] = []
            for model_type in (
                constants.MODEL_TYPE_DDC,
                constants.MODEL_TYPE_DDCL,
                constants.MODEL_TYPE_ITGPT,
            ):
                exp = _make_experiment(idx_path, root, model_type, ctx=16)
                mdl = models.build_selection_model(exp)
                ckpt_p = root / f"teacher_{model_type}.pt"
                models.save_selection_checkpoint(mdl, exp, ckpt_p, extra={"epoch": 1})
                ckpt_paths.append(ckpt_p)

            out_bs1 = root / "kd_bs1.npz"
            out_batched = root / "kd_batched.npz"
            rep_json = root / "kd_batched.json"
            ckpt_strs = [str(p) for p in ckpt_paths]

            t0 = time.perf_counter()
            rc_1 = teacher_cache_cli.main(
                [
                    "--checkpoints",
                    *ckpt_strs,
                    "--k4_tta",
                    "--split",
                    "val",
                    "--top_k",
                    "256",
                    "--batch_size",
                    "1",
                    "--ddcl_batch_size",
                    "16",
                    "--device",
                    "cpu",
                    "--no_amp",
                    "--output",
                    str(out_bs1),
                ]
            )
            t_bs1 = time.perf_counter() - t0
            self.assertEqual(rc_1, 0)

            t1 = time.perf_counter()
            rc_b = teacher_cache_cli.main(
                [
                    "--checkpoints",
                    *ckpt_strs,
                    "--k4_tta",
                    "--split",
                    "val",
                    "--top_k",
                    "256",
                    "--batch_size",
                    "16",
                    "--ddcl_batch_size",
                    "512",
                    "--device",
                    "cpu",
                    "--no_amp",
                    "--output",
                    str(out_batched),
                    "--output_json",
                    str(rep_json),
                ]
            )
            t_batched = time.perf_counter() - t1
            self.assertEqual(rc_b, 0)

            rep = json.loads(rep_json.read_text(encoding="utf-8"))
            self.assertEqual(rep["batch_size"], 16)
            self.assertEqual(rep["ddcl_batch_size"], 512)
            self.assertGreater(t_bs1, 0.0)
            self.assertGreater(t_batched, 0.0)

            bundle_1 = datasets.load_teacher_kd_bundle(out_bs1)
            bundle_b = datasets.load_teacher_kd_bundle(out_batched)
            self.assertEqual(set(bundle_1.charts.keys()), set(bundle_b.charts.keys()))
            for key, entry_1 in bundle_1.charts.items():
                entry_b = bundle_b.charts[key]
                diff = float(
                    np.max(
                        np.abs(
                            entry_1.probs.astype(np.float32)
                            - entry_b.probs.astype(np.float32)
                        )
                    )
                )
                self.assertLess(
                    diff,
                    1e-3,
                    f"KD cached distribution mismatch on {key}: max_diff={diff}",
                )

    def test_eval_selection_ensemble_cache_logits_only_and_k4_parity(self) -> None:
        """Verify --cache_logits_only + full ensemble eval parity with batched logits."""
        torch.manual_seed(303)
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ckpt_paths: list[pathlib.Path] = []
            for model_type in (
                constants.MODEL_TYPE_DDCL,
                constants.MODEL_TYPE_ITGPT,
            ):
                exp = _make_experiment(idx_path, root, model_type, ctx=16)
                mdl = models.build_selection_model(exp)
                ckpt_p = root / f"ens_{model_type}.pt"
                models.save_selection_checkpoint(mdl, exp, ckpt_p, extra={"epoch": 1})
                ckpt_paths.append(ckpt_p)

            cache_dir = root / "ens_cache"
            cache_json = root / "cache_only.json"
            rc_cache = ensemble_cli.main(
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
                    "--batch_size",
                    "16",
                    "--ddcl_batch_size",
                    "512",
                    "--logits_cache_dir",
                    str(cache_dir),
                    "--cache_logits_only",
                    "--output_json",
                    str(cache_json),
                ]
            )
            self.assertEqual(rc_cache, 0)
            cache_rep = json.loads(cache_json.read_text(encoding="utf-8"))
            self.assertTrue(cache_rep["cache_logits_only"])
            self.assertEqual(cache_rep["n_cached_written"], 4)
            self.assertEqual(cache_rep["n_cached_hits"], 0)

            with mock.patch.object(
                models,
                "load_selection_checkpoint",
                side_effect=AssertionError("cache hit must not reload checkpoints"),
                autospec=True,
            ):
                rep_cached = runner.evaluate_selection_ensemble(
                    ckpt_paths,
                    weights=[0.5, 0.5],
                    blend_mode="probs",
                    split="val",
                    device="cpu",
                    include_freerun=False,
                    k4_tta=True,
                    k4_tta_keep_step0=True,
                    logits_cache_dir=cache_dir,
                )

            rep_bs1 = runner.evaluate_selection_ensemble(
                ckpt_paths,
                weights=[0.5, 0.5],
                blend_mode="probs",
                split="val",
                device="cpu",
                include_freerun=False,
                k4_tta=True,
                k4_tta_keep_step0=True,
                eval_chart_batch_size=1,
                ddcl_batch_size=16,
            )
            self.assertAlmostEqual(
                rep_cached["eval"]["micro"]["loss"],
                rep_bs1["eval"]["micro"]["loss"],
                places=4,
            )
            self.assertAlmostEqual(
                rep_cached["k4_tta"]["micro"]["loss"],
                rep_bs1["k4_tta"]["micro"]["loss"],
                places=4,
            )
            self.assertEqual(
                rep_cached["k4_tta"]["micro"]["top1_acc"],
                rep_bs1["k4_tta"]["micro"]["top1_acc"],
            )

    def test_cache_selection_teacher_logits_shares_split_across_lazy_cache_sizes(
        self,
    ) -> None:
        """Differing lazy_audio_cache_size must share one loaded split cache."""
        torch.manual_seed(404)
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            exp_a = _make_experiment(idx_path, root, constants.MODEL_TYPE_DDC, ctx=16)
            exp_a = dataclasses.replace(
                exp_a,
                dataset=dataclasses.replace(exp_a.dataset, lazy_audio_cache_size=420),
            )
            exp_b = dataclasses.replace(
                exp_a,
                dataset=dataclasses.replace(exp_a.dataset, lazy_audio_cache_size=160),
            )
            self.assertEqual(
                teacher_cache.dataset_cache_key(exp_a.dataset, "val"),
                teacher_cache.dataset_cache_key(exp_b.dataset, "val"),
            )
            ds_dual = dataclasses.replace(
                exp_a.dataset, secondary_mert_file_suffix=".muq.npy"
            )
            self.assertNotEqual(
                teacher_cache.dataset_cache_key(exp_a.dataset, "val"),
                teacher_cache.dataset_cache_key(ds_dual, "val"),
            )

            ckpt_a = root / "teacher_420.pt"
            ckpt_b = root / "teacher_160.pt"
            models.save_selection_checkpoint(
                models.build_selection_model(exp_a), exp_a, ckpt_a
            )
            models.save_selection_checkpoint(
                models.build_selection_model(exp_b), exp_b, ckpt_b
            )

            out_npz = root / "shared_kd.npz"
            orig_load = datasets.load_selection_split
            with mock.patch.object(
                datasets, "load_selection_split", wraps=orig_load, autospec=True
            ) as load_spy:
                summary = teacher_cache_cli.cache_selection_teacher_logits(
                    [ckpt_a, ckpt_b],
                    split="val",
                    top_k=32,
                    device="cpu",
                    use_amp=False,
                    output_path=out_npz,
                )
            self.assertEqual(load_spy.call_count, 1)
            self.assertGreater(summary["n_charts"], 0)

    def test_cache_selection_teacher_logits_forwards_ddcl_target_steps_and_logs(
        self,
    ) -> None:
        """Auto ddcl_target_steps=0 uses exp.dataset.ddcl_target_steps and logs progress."""
        import contextlib
        import io

        torch.manual_seed(505)
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            exp = _make_experiment(idx_path, root, constants.MODEL_TYPE_DDCL, ctx=16)
            exp = dataclasses.replace(
                exp,
                dataset=dataclasses.replace(exp.dataset, ddcl_target_steps=4),
            )
            ckpt = root / "teacher_ddcl_t4.pt"
            models.save_selection_checkpoint(
                models.build_selection_model(exp), exp, ckpt
            )

            seen_tgt: list[int] = []
            orig_pred = evaluation.predict_charts_logits_batched

            def _spy_pred(*args, **kwargs):
                seen_tgt.append(int(kwargs.get("ddcl_target_steps", 1)))
                return orig_pred(*args, **kwargs)

            buf = io.StringIO()
            with (
                mock.patch.object(
                    evaluation,
                    "predict_charts_logits_batched",
                    side_effect=_spy_pred,
                    autospec=True,
                ),
                contextlib.redirect_stdout(buf),
            ):
                teacher_cache_cli.cache_selection_teacher_logits(
                    [ckpt],
                    split="val",
                    top_k=32,
                    device="cpu",
                    use_amp=False,
                    output_path=root / "auto.npz",
                    ddcl_target_steps=0,
                )
                teacher_cache_cli.cache_selection_teacher_logits(
                    [ckpt],
                    split="val",
                    top_k=32,
                    device="cpu",
                    use_amp=False,
                    output_path=root / "one.npz",
                    ddcl_target_steps=1,
                )
            self.assertEqual(seen_tgt, [4, 1])
            self.assertIn("[cache teacher KD] [1/1] ddcl_convlstm", buf.getvalue())
            self.assertIn("ddcl_tgt=4 done in", buf.getvalue())

    def test_teacher_cache_cli_errors_and_merge_dispatch(self) -> None:
        with self.assertRaises(SystemExit):
            teacher_cache_cli.main(["--output", "out.npz"])
        with self.assertRaises(SystemExit):
            teacher_cache_cli.main(
                [
                    "--checkpoints",
                    "a.pt",
                    "--merge_shards",
                    "s.npz",
                    "--output",
                    "out.npz",
                ]
            )
        with mock.patch.object(
            teacher_cache_cli,
            "merge_teacher_bundles",
            return_value={
                "split": "train",
                "n_charts": 0,
                "n_steps": 0,
                "k4_tta": False,
                "top_k": 16,
                "bytes": 0,
                "output_path": "merged.npz",
                "teacher_micro": {
                    "loss": 0.0,
                    "ppl": 1.0,
                    "top1_acc": 0.0,
                    "top2_acc": 0.0,
                    "hold_acc": 0.0,
                },
            },
            autospec=True,
        ) as mock_merge:
            rc = teacher_cache_cli.main(
                ["--merge_shards", "s1.npz", "--output", "merged.npz"]
            )
        self.assertEqual(rc, 0)
        mock_merge.assert_called_once()


if __name__ == "__main__":
    unittest.main()
