"""Unit tests for PR #10 batched multi-chart teacher logit caching & ensemble eval."""

from __future__ import annotations

import dataclasses
import json
import pathlib
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np
import torch

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import cache_selection_teacher_logits  # noqa: E402
import eval_selection_ensemble  # noqa: E402

from stepcovnet.selection import (  # noqa: E402
    config,
    constants,
    datasets,
    evaluation,
    models,
)
from tests.selection.selection_test import (  # noqa: E402
    _SMALL_DDCL_MERT_HIDDEN,
    _SMALL_MERT_DIM,
    _slice_selection_chart,
    _write_synthetic_selection_dataset,
)


def _build_small_model_config(model_type: str) -> config.SelectionModelConfig:
    """Create a tiny model config for CPU parity tests."""
    if model_type == constants.MODEL_TYPE_DDCL:
        return config.SelectionModelConfig(
            model_type=model_type,
            convlstm_filters=(4, 4),
            fc_dims=(16, 16),
            fc_dropout=0.0,
            lstm_dropout=0.0,
            mert_dim=_SMALL_MERT_DIM,
            ddcl_mert_hidden_dim=_SMALL_DDCL_MERT_HIDDEN,
            use_ddcl_future_rhythm=True,
            use_motif_v3_attention=True,
            motif_v3_dim=8,
        )
    if model_type == constants.MODEL_TYPE_DDC:
        return config.SelectionModelConfig(
            model_type=model_type,
            lstm_units=16,
            lstm_layers=1,
            dropout_rate=0.0,
            mert_dim=_SMALL_MERT_DIM,
            use_ddc_step_mert=True,
            ddc_step_mert_dim=8,
            ddc_step_mert_bottleneck_dim=4,
            ddc_step_mert_dropout=0.0,
            use_motif_v3_attention=True,
            motif_v3_dim=8,
        )
    return config.SelectionModelConfig(
        model_type=model_type,
        d_model=16,
        n_heads=2,
        n_audio_layers=1,
        n_pre_cross_layers=1,
        n_cross_layers=1,
        n_post_cross_layers=1,
        cnn_hidden=8,
        dropout_rate=0.0,
        audio_dropout=0.0,
        mert_dim=_SMALL_MERT_DIM,
        use_motif_v3_attention=True,
        motif_v3_dim=8,
    )


def _make_experiment(
    idx_path: pathlib.Path,
    root: pathlib.Path,
    model_type: str,
    *,
    ctx: int = 16,
) -> config.SelectionExperimentConfig:
    """Create a tiny SelectionExperimentConfig backed by a synthetic dataset."""
    ds = config.SelectionDatasetConfig(
        training_index_path=str(idx_path),
        data_root=str(root),
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        audio_radius=2,
        context_len=ctx,
        ddcl_audio_steps=4,
        use_motif_input=True,
        motif_version=3,
        motif_min_lag_beats=1.0,
        motif_min_sim=0.0,
        motif_top_k=4,
    )
    return config.SelectionExperimentConfig(
        dataset=ds,
        model=_build_small_model_config(model_type),
        run=config.SelectionRunConfig(seed=17),
    )


class BatchedTeacherLogitsTest(unittest.TestCase):
    """Parity and speedup tests for ``predict_charts_logits_batched`` and scripts."""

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
            rc_1 = cache_selection_teacher_logits.main(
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
            rc_b = cache_selection_teacher_logits.main(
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
            rc_cache = eval_selection_ensemble.main(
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
            ):
                rep_cached = eval_selection_ensemble.evaluate_selection_ensemble(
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

            rep_bs1 = eval_selection_ensemble.evaluate_selection_ensemble(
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
                cache_selection_teacher_logits._dataset_cache_key(exp_a.dataset, "val"),
                cache_selection_teacher_logits._dataset_cache_key(exp_b.dataset, "val"),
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
                datasets, "load_selection_split", wraps=orig_load
            ) as load_spy:
                summary = cache_selection_teacher_logits.cache_selection_teacher_logits(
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
                    evaluation, "predict_charts_logits_batched", side_effect=_spy_pred
                ),
                contextlib.redirect_stdout(buf),
            ):
                cache_selection_teacher_logits.cache_selection_teacher_logits(
                    [ckpt],
                    split="val",
                    top_k=32,
                    device="cpu",
                    use_amp=False,
                    output_path=root / "auto.npz",
                    ddcl_target_steps=0,
                )
                cache_selection_teacher_logits.cache_selection_teacher_logits(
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

    def test_resolve_lazy_audio_cache_size_caps_below_24gib(self) -> None:
        self.assertEqual(
            cache_selection_teacher_logits._resolve_lazy_audio_cache_size(16, 420), 16
        )

        def _sysconf_low(name: str) -> int:
            return 4096 if name == "SC_PAGE_SIZE" else (15 * 1024**3) // 4096

        with mock.patch.object(
            cache_selection_teacher_logits.os, "sysconf", side_effect=_sysconf_low
        ):
            self.assertEqual(
                cache_selection_teacher_logits._resolve_lazy_audio_cache_size(0, 420),
                48,
            )

        def _sysconf_high(name: str) -> int:
            return 4096 if name == "SC_PAGE_SIZE" else (53 * 1024**3) // 4096

        with mock.patch.object(
            cache_selection_teacher_logits.os, "sysconf", side_effect=_sysconf_high
        ):
            self.assertEqual(
                cache_selection_teacher_logits._resolve_lazy_audio_cache_size(0, 420),
                420,
            )

    def test_predict_charts_logits_batched_long_itgpt_uses_window_batching(
        self,
    ) -> None:
        """Long n > ctx ITGPT / K4-ITGPT charts batch windows across charts on CPU/CUDA."""
        torch.manual_seed(606)
        device = torch.device("cpu")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            for model_type in (
                constants.MODEL_TYPE_ITGPT,
                constants.MODEL_TYPE_K4_ITGPT,
            ):
                exp = _make_experiment(idx_path, root, model_type, ctx=8)
                raw_charts = datasets.load_selection_split(exp.dataset, split="val")
                base_a = raw_charts[0]
                base_b = raw_charts[min(1, len(raw_charts) - 1)]
                mixed_charts = [
                    _slice_selection_chart(base_a, 13),
                    _slice_selection_chart(base_b, 27),
                    _slice_selection_chart(base_a, 5),
                    _slice_selection_chart(base_b, 19),
                ]
                model = models.build_selection_model(exp).to(device).eval()

                orig_win = evaluation._dispatch_itgpt_charts_window_batched
                win_calls = 0
                single_calls = 0

                def _spy_win(*args, _orig=orig_win, **kwargs):
                    nonlocal win_calls
                    win_calls += 1
                    return _orig(*args, **kwargs)

                def _spy_single(*_args, **_kwargs):
                    nonlocal single_calls
                    single_calls += 1

                with (
                    mock.patch.object(
                        evaluation,
                        "_dispatch_itgpt_charts_window_batched",
                        side_effect=_spy_win,
                    ),
                    mock.patch.object(
                        evaluation, "_emit_single_pair_logits", side_effect=_spy_single
                    ),
                ):
                    got_single = evaluation.predict_charts_logits_batched(
                        model,
                        mixed_charts,
                        exp,
                        device=device,
                        k4_tta=False,
                        eval_chart_batch_size=8,
                        precision="fp32",
                    )
                    got_k4 = evaluation.predict_charts_logits_batched(
                        model,
                        mixed_charts,
                        exp,
                        device=device,
                        k4_tta=True,
                        blend_mode="probs",
                        eval_chart_batch_size=8,
                        precision="fp32",
                    )
                self.assertEqual(win_calls, 2)
                self.assertEqual(single_calls, 0)

                ref_single = [
                    evaluation.predict_chart_logits(
                        model, ch, exp, device=device, precision="fp32"
                    )
                    for ch in mixed_charts
                ]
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
                for got, ref in zip(got_single, ref_single, strict=True):
                    np.testing.assert_allclose(got, ref, atol=1e-4, rtol=1e-4)
                for got, ref in zip(got_k4, ref_k4, strict=True):
                    np.testing.assert_allclose(got, ref, atol=1e-4, rtol=1e-4)

    def test_aux_cache_retained_on_high_ram_and_cleared_on_low_ram(self) -> None:
        torch.manual_seed(707)
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            exp = _make_experiment(idx_path, root, constants.MODEL_TYPE_DDC, ctx=8)
            ckpt1 = root / "m1.pt"
            ckpt2 = root / "m2.pt"
            models.save_selection_checkpoint(
                models.build_selection_model(exp), exp, ckpt1
            )
            models.save_selection_checkpoint(
                models.build_selection_model(exp), exp, ckpt2
            )

            captured_charts: list[datasets.SelectionChart] = []
            orig_load = datasets.load_selection_split

            def _spy_load(*args, **kwargs):
                res = orig_load(*args, **kwargs)
                captured_charts.extend(res)
                return res

            with (
                mock.patch.object(
                    cache_selection_teacher_logits,
                    "_is_low_ram_host",
                    return_value=False,
                ),
                mock.patch.object(
                    datasets, "load_selection_split", side_effect=_spy_load
                ),
            ):
                cache_selection_teacher_logits.cache_selection_teacher_logits(
                    [ckpt1, ckpt2],
                    split="val",
                    top_k=16,
                    device="cpu",
                    use_amp=False,
                    max_charts=1,
                    output_path=root / "hi.npz",
                )
            self.assertGreater(
                sum(len(ch._aux_cache) for ch in captured_charts if ch.n_steps > 0), 0
            )

            captured_charts.clear()
            with (
                mock.patch.object(
                    cache_selection_teacher_logits,
                    "_is_low_ram_host",
                    return_value=True,
                ),
                mock.patch.object(
                    datasets, "load_selection_split", side_effect=_spy_load
                ),
            ):
                cache_selection_teacher_logits.cache_selection_teacher_logits(
                    [ckpt1, ckpt2],
                    split="val",
                    top_k=16,
                    device="cpu",
                    use_amp=False,
                    max_charts=1,
                    output_path=root / "lo.npz",
                )
            self.assertEqual(
                sum(len(ch._aux_cache) for ch in captured_charts if ch.n_steps > 0), 0
            )

    def test_cache_selection_teacher_logits_groups_by_audio_radius(self) -> None:
        torch.manual_seed(808)
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            base_exp = _make_experiment(idx_path, root, constants.MODEL_TYPE_DDC, ctx=8)
            radii = [7, 5, 7]
            weights = [0.5, 0.3, 0.2]
            ckpts: list[pathlib.Path] = []
            for idx, r in enumerate(radii):
                exp_r = dataclasses.replace(
                    base_exp,
                    dataset=dataclasses.replace(base_exp.dataset, audio_radius=r),
                )
                ckpt_p = root / f"m_{idx}_r{r}.pt"
                models.save_selection_checkpoint(
                    models.build_selection_model(exp_r), exp_r, ckpt_p
                )
                ckpts.append(ckpt_p)

            loaded_radii: list[int] = []
            orig_load_ckpt = models.load_selection_checkpoint

            def _spy_load_ckpt(path, *args, **kwargs):
                mdl, exp_l, extra = orig_load_ckpt(path, *args, **kwargs)
                loaded_radii.append(int(exp_l.dataset.audio_radius))
                return mdl, exp_l, extra

            grouped_npz = root / "grouped.npz"
            ref_npz = root / "ref.npz"
            with mock.patch.object(
                models, "load_selection_checkpoint", side_effect=_spy_load_ckpt
            ):
                summary_grouped = (
                    cache_selection_teacher_logits.cache_selection_teacher_logits(
                        ckpts,
                        weights=weights,
                        split="val",
                        top_k=64,
                        device="cpu",
                        use_amp=False,
                        max_charts=2,
                        output_path=grouped_npz,
                    )
                )

            transitions = sum(
                1
                for a, b in zip(loaded_radii, loaded_radii[1:], strict=False)
                if a != b
            )
            self.assertEqual(loaded_radii, [5, 7, 7])
            self.assertLessEqual(transitions, 1)
            self.assertEqual(summary_grouped["checkpoints"], [str(p) for p in ckpts])
            self.assertEqual(summary_grouped["weights"], weights)

            with mock.patch.object(
                cache_selection_teacher_logits,
                "_peek_checkpoint_audio_radius",
                return_value=-1,
            ):
                cache_selection_teacher_logits.cache_selection_teacher_logits(
                    ckpts,
                    weights=weights,
                    split="val",
                    top_k=64,
                    device="cpu",
                    use_amp=False,
                    max_charts=2,
                    output_path=ref_npz,
                )

            dg = np.load(grouped_npz)
            dr = np.load(ref_npz)
            for i in range(int(summary_grouped["n_charts"])):
                pg = np.zeros((dr[f"idx_{i}"].shape[0], 256), dtype=np.float32)
                pr = np.zeros_like(pg)
                np.put_along_axis(
                    pg,
                    dg[f"idx_{i}"].astype(np.int64),
                    dg[f"prob_{i}"].astype(np.float32),
                    axis=1,
                )
                np.put_along_axis(
                    pr,
                    dr[f"idx_{i}"].astype(np.int64),
                    dr[f"prob_{i}"].astype(np.float32),
                    axis=1,
                )
                np.testing.assert_allclose(pg, pr, atol=1e-3, rtol=1e-3)

    def test_precompute_selection_aux_parallel_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            exp = _make_experiment(idx_path, root, constants.MODEL_TYPE_DDCL, ctx=8)
            ds = dataclasses.replace(
                exp.dataset,
                use_mert_accent_input=True,
                use_motif_input=True,
                lazy_audio_cache_size=32,
            )
            c1 = datasets.load_selection_split(ds, split="val")
            c2 = datasets.load_selection_split(ds, split="val")
            datasets.precompute_selection_aux(
                c1,
                ds,
                max_aux_cache_bytes=0,
                include_ddcl_mert_pooled=True,
                num_workers=1,
            )
            datasets.precompute_selection_aux(
                c2,
                ds,
                max_aux_cache_bytes=0,
                include_ddcl_mert_pooled=True,
                num_workers=4,
            )
            for a, b in zip(c1, c2, strict=True):
                assert (
                    a._mert_accent_cache is not None
                    and b._mert_accent_cache is not None
                )
                np.testing.assert_array_equal(
                    a._mert_accent_cache[1], b._mert_accent_cache[1]
                )
                assert (
                    a._motif_index_cache is not None
                    and b._motif_index_cache is not None
                )
                mi_a, mi_b = a._motif_index_cache[1], b._motif_index_cache[1]
                for fld in dataclasses.fields(mi_a):
                    va, vb = getattr(mi_a, fld.name), getattr(mi_b, fld.name)
                    if va is None:
                        self.assertIsNone(vb)
                    else:
                        np.testing.assert_array_equal(va, vb)
                assert (
                    a._ddcl_mert_pooled_cache is not None
                    and b._ddcl_mert_pooled_cache is not None
                )
                np.testing.assert_array_equal(
                    a._ddcl_mert_pooled_cache[1], b._ddcl_mert_pooled_cache[1]
                )

    def test_merge_teacher_bundles_exact_parity_with_unsharded(self) -> None:
        torch.manual_seed(909)
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            base_exp = _make_experiment(idx_path, root, constants.MODEL_TYPE_DDC, ctx=8)
            cfg_json = root / "cfg.json"
            base_exp.to_json(cfg_json)
            weights = [0.5, 0.3, 0.2]
            ckpts: list[pathlib.Path] = []
            for idx in range(3):
                ckpt_p = root / f"m_{idx}.pt"
                models.save_selection_checkpoint(
                    models.build_selection_model(base_exp), base_exp, ckpt_p
                )
                ckpts.append(ckpt_p)

            full_npz = root / "full.npz"
            s_full = cache_selection_teacher_logits.cache_selection_teacher_logits(
                ckpts,
                full_npz,
                weights=weights,
                split="val",
                dataset_config_path=cfg_json,
                top_k=64,
                device="cpu",
                use_amp=False,
                max_charts=2,
            )

            sh1_npz = root / "sh1.npz"
            sh2_npz = root / "sh2.npz"
            s1 = cache_selection_teacher_logits.cache_selection_teacher_logits(
                ckpts[:2],
                sh1_npz,
                weights=weights[:2],
                split="val",
                dataset_config_path=cfg_json,
                top_k=256,
                device="cpu",
                use_amp=False,
                max_charts=2,
            )
            s2 = cache_selection_teacher_logits.cache_selection_teacher_logits(
                ckpts[2:],
                sh2_npz,
                weights=weights[2:],
                split="val",
                dataset_config_path=cfg_json,
                top_k=256,
                device="cpu",
                use_amp=False,
                max_charts=2,
            )
            sh1_json = root / "sh1.json"
            sh2_json = root / "sh2.json"
            sh1_json.write_text(json.dumps(s1), encoding="utf-8")
            sh2_json.write_text(json.dumps(s2), encoding="utf-8")

            merged_npz = root / "merged.npz"
            s_merged = cache_selection_teacher_logits.merge_teacher_bundles(
                [sh1_npz, sh2_npz],
                merged_npz,
                shard_weights=[sum(weights[:2]), sum(weights[2:])],
                shard_summaries=[sh1_json, sh2_json],
                dataset_config_path=cfg_json,
                split="val",
                top_k=64,
                max_charts=2,
            )
            self.assertEqual(s_merged["checkpoints"], s_full["checkpoints"])
            np.testing.assert_allclose(
                s_merged["weights"], s_full["weights"], atol=1e-6
            )
            for k_m in ("loss", "ppl", "top1_acc", "top2_acc", "hold_acc"):
                v_m = float(s_merged["teacher_micro"][k_m])
                v_f = float(s_full["teacher_micro"][k_m])
                self.assertLessEqual(
                    abs(v_m - v_f),
                    max(1e-3, 5e-4 * abs(v_f)),
                    f"{k_m}: {v_m} vs {v_f}",
                )
            df = np.load(full_npz)
            dm = np.load(merged_npz)
            for i in range(int(s_full["n_charts"])):
                pf = np.zeros((df[f"idx_{i}"].shape[0], 256), dtype=np.float32)
                pm = np.zeros_like(pf)
                np.put_along_axis(
                    pf,
                    df[f"idx_{i}"].astype(np.int64),
                    df[f"prob_{i}"].astype(np.float32),
                    axis=1,
                )
                np.put_along_axis(
                    pm,
                    dm[f"idx_{i}"].astype(np.int64),
                    dm[f"prob_{i}"].astype(np.float32),
                    axis=1,
                )
                both = (pf > 0.0) & (pm > 0.0)
                self.assertGreater(int(both.sum()), 0)
                np.testing.assert_allclose(pf[both], pm[both], atol=1e-4, rtol=1e-4)

            full256_npz = root / "full256.npz"
            merged256_npz = root / "merged256.npz"
            cache_selection_teacher_logits.cache_selection_teacher_logits(
                ckpts,
                full256_npz,
                weights=weights,
                split="val",
                dataset_config_path=cfg_json,
                top_k=256,
                device="cpu",
                use_amp=False,
                max_charts=2,
            )
            cache_selection_teacher_logits.merge_teacher_bundles(
                [sh1_npz, sh2_npz],
                merged256_npz,
                shard_weights=[sum(weights[:2]), sum(weights[2:])],
                top_k=256,
                max_charts=2,
            )
            df256 = np.load(full256_npz)
            dm256 = np.load(merged256_npz)
            for i in range(int(s_full["n_charts"])):
                np.testing.assert_allclose(
                    df256[f"prob_{i}"].astype(np.float32),
                    dm256[f"prob_{i}"].astype(np.float32),
                    atol=5e-4,
                    rtol=5e-4,
                )

    def test_resolve_effective_ddcl_target_steps_caps_attn_and_boosts_lstm(
        self,
    ) -> None:
        """Pure-LSTM DDCL auto-scales to min(64, ctx//4); attn/TPU/itgpt stay capped."""
        fn = cache_selection_teacher_logits._resolve_effective_ddcl_target_steps
        cuda_dev = torch.device("cuda", 0)

        def _make_cfg(
            *,
            model_type: str,
            ctx: int = 512,
            trained_t: int = 8,
            ddcl_attn_layers: int = 0,
        ) -> config.SelectionExperimentConfig:
            return config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path="unused.json",
                    context_len=ctx,
                    ddcl_target_steps=trained_t,
                ),
                model=config.SelectionModelConfig(
                    model_type=model_type,
                    ddcl_attn_layers=ddcl_attn_layers,
                ),
                run=config.SelectionRunConfig(seed=17),
            )

        # Pure-LSTM DDCL (convlstm and k4_ddcl) scales to min(64, ctx//4) == 64.
        for mt in (constants.MODEL_TYPE_DDCL, constants.MODEL_TYPE_K4_DDCL):
            self.assertEqual(
                fn(0, _make_cfg(model_type=mt, ctx=512, trained_t=8), cuda_dev),
                64,
            )
        # Smaller context ctx=320: min(64, 320 // 4) == 64.
        self.assertEqual(
            fn(
                0,
                _make_cfg(
                    model_type=constants.MODEL_TYPE_K4_DDCL,
                    ctx=320,
                    trained_t=8,
                ),
                cuda_dev,
            ),
            64,
        )
        # Attention-augmented DDCL (ddcl_attn_layers > 0) stays strictly at trained_t.
        self.assertEqual(
            fn(
                0,
                _make_cfg(
                    model_type=constants.MODEL_TYPE_K4_DDCL,
                    ctx=384,
                    trained_t=8,
                    ddcl_attn_layers=2,
                ),
                cuda_dev,
            ),
            8,
        )
        # Single-step trained DDCL stays at 1.
        self.assertEqual(
            fn(
                0,
                _make_cfg(
                    model_type=constants.MODEL_TYPE_DDCL,
                    ctx=512,
                    trained_t=1,
                ),
                cuda_dev,
            ),
            1,
        )
        # Explicit CLI override (> 0) wins even with ddcl_attn_layers > 0.
        self.assertEqual(
            fn(
                16,
                _make_cfg(
                    model_type=constants.MODEL_TYPE_K4_DDCL,
                    ctx=384,
                    trained_t=8,
                    ddcl_attn_layers=2,
                ),
                cuda_dev,
            ),
            16,
        )
        # Non-DDCL (k4_itgpt) always resolves to 1 when requested == 0.
        self.assertEqual(
            fn(
                0,
                _make_cfg(
                    model_type=constants.MODEL_TYPE_K4_ITGPT,
                    ctx=256,
                    trained_t=8,
                ),
                cuda_dev,
            ),
            1,
        )


if __name__ == "__main__":
    unittest.main()
