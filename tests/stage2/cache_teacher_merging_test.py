from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet.stage2 import (
    config,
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


class TeacherCacheMergingTest(unittest.TestCase):
    """Unit tests for lazy cache sizing, window batching, sharded merging, and DDCL target steps."""

    def test_resolve_lazy_audio_cache_size_caps_below_24gib(self) -> None:
        self.assertEqual(teacher_cache_cli.resolve_lazy_audio_cache_size(16, 420), 16)

        def _sysconf_low(name: str) -> int:
            return 4096 if name == "SC_PAGE_SIZE" else (15 * 1024**3) // 4096

        with mock.patch.object(os, "sysconf", side_effect=_sysconf_low, autospec=True):
            self.assertEqual(
                teacher_cache_cli.resolve_lazy_audio_cache_size(0, 420),
                48,
            )

        def _sysconf_high(name: str) -> int:
            return 4096 if name == "SC_PAGE_SIZE" else (53 * 1024**3) // 4096

        with mock.patch.object(os, "sysconf", side_effect=_sysconf_high, autospec=True):
            self.assertEqual(
                teacher_cache_cli.resolve_lazy_audio_cache_size(0, 420),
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
                        autospec=True,
                    ),
                    mock.patch.object(
                        evaluation,
                        "_emit_single_pair_logits",
                        side_effect=_spy_single,
                        autospec=True,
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
                    teacher_cache_cli,
                    "is_low_ram_host",
                    return_value=False,
                    autospec=True,
                ),
                mock.patch.object(
                    datasets,
                    "load_selection_split",
                    side_effect=_spy_load,
                    autospec=True,
                ),
            ):
                teacher_cache_cli.cache_selection_teacher_logits(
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
                    teacher_cache_cli,
                    "is_low_ram_host",
                    return_value=True,
                    autospec=True,
                ),
                mock.patch.object(
                    datasets,
                    "load_selection_split",
                    side_effect=_spy_load,
                    autospec=True,
                ),
            ):
                teacher_cache_cli.cache_selection_teacher_logits(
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
                models,
                "load_selection_checkpoint",
                side_effect=_spy_load_ckpt,
                autospec=True,
            ):
                summary_grouped = teacher_cache_cli.cache_selection_teacher_logits(
                    ckpts,
                    weights=weights,
                    split="val",
                    top_k=64,
                    device="cpu",
                    use_amp=False,
                    max_charts=2,
                    output_path=grouped_npz,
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
                teacher_cache,
                "peek_checkpoint_audio_radius",
                return_value=-1,
                autospec=True,
            ):
                teacher_cache_cli.cache_selection_teacher_logits(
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
            s_full = teacher_cache_cli.cache_selection_teacher_logits(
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
            s1 = teacher_cache_cli.cache_selection_teacher_logits(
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
            s2 = teacher_cache_cli.cache_selection_teacher_logits(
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
            s_merged = teacher_cache_cli.merge_teacher_bundles(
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
            teacher_cache_cli.cache_selection_teacher_logits(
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
            teacher_cache_cli.merge_teacher_bundles(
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
        fn = evaluation.resolve_effective_ddcl_target_steps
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

    def test_cache_selection_teacher_logits_evicts_aux_cache_on_radius_switch_and_skips_ddcl_pooled_for_non_ddcl(
        self,
    ) -> None:
        torch.manual_seed(909)
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            base_itgpt = _make_experiment(
                idx_path, root, constants.MODEL_TYPE_K4_ITGPT, ctx=8
            )
            base_ddcl = _make_experiment(
                idx_path, root, constants.MODEL_TYPE_K4_DDCL, ctx=8
            )
            exp_r5 = dataclasses.replace(
                base_itgpt,
                dataset=dataclasses.replace(base_itgpt.dataset, audio_radius=5),
            )
            exp_r7 = dataclasses.replace(
                base_ddcl,
                dataset=dataclasses.replace(base_ddcl.dataset, audio_radius=7),
            )
            ckpt_r5 = root / "m_itgpt_r5.pt"
            ckpt_r7 = root / "m_ddcl_r7.pt"
            models.save_selection_checkpoint(
                models.build_selection_model(exp_r5), exp_r5, ckpt_r5
            )
            models.save_selection_checkpoint(
                models.build_selection_model(exp_r7), exp_r7, ckpt_r7
            )

            precompute_calls: list[tuple[int, int, int, bool]] = []
            orig_precompute = datasets.precompute_selection_aux

            def _spy_precompute(charts, ds_cfg, **kwargs):
                aux_before = sum(len(ch._aux_cache) for ch in charts if ch.n_steps > 0)
                v3_before = sum(
                    len(ch._motif_v3_cand_cache) for ch in charts if ch.n_steps > 0
                )
                precompute_calls.append(
                    (
                        int(ds_cfg.audio_radius),
                        aux_before,
                        v3_before,
                        bool(kwargs.get("include_ddcl_mert_pooled", False)),
                    )
                )
                out = orig_precompute(charts, ds_cfg, **kwargs)
                for ch in charts:
                    if ch.n_steps > 0:
                        ch._motif_v3_cand_cache[("dummy", int(ds_cfg.audio_radius))] = (
                            np.zeros((1,), dtype=np.float32),
                            np.zeros((1,), dtype=np.int64),
                            np.zeros((1,), dtype=np.bool_),
                        )
                return out

            with (
                mock.patch.object(
                    teacher_cache, "is_low_ram_host", return_value=False, autospec=True
                ),
                mock.patch.object(
                    datasets,
                    "precompute_selection_aux",
                    side_effect=_spy_precompute,
                    autospec=True,
                ),
            ):
                summary = teacher_cache_cli.cache_selection_teacher_logits(
                    [ckpt_r5, ckpt_r7],
                    weights=[0.6, 0.4],
                    split="val",
                    top_k=32,
                    device="cpu",
                    use_amp=False,
                    max_charts=2,
                    output_path=root / "evict_test.npz",
                )

            self.assertEqual(summary["n_charts"], 1)
            # First call (radius=5, non-DDCL) skips ddcl_mert_pooled; second call
            # (radius=7, DDCL) sees aux_before == 0 and v3_before == 0 because all
            # stale r5 caches were evicted before precomputing r7.
            self.assertEqual(precompute_calls, [(5, 0, 0, False), (7, 0, 0, True)])

    def test_song_chunked_group_sharing_parity_and_bounded_chunks(self) -> None:
        torch.manual_seed(101)
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            base_exp = _make_experiment(idx_path, root, constants.MODEL_TYPE_DDC, ctx=8)
            exp_r5 = dataclasses.replace(
                base_exp,
                dataset=dataclasses.replace(base_exp.dataset, audio_radius=5),
            )
            ckpts: list[pathlib.Path] = []
            for idx in range(2):
                p = root / f"shared_{idx}.pt"
                models.save_selection_checkpoint(
                    models.build_selection_model(exp_r5), exp_r5, p
                )
                ckpts.append(p)

            shared_npz = root / "shared.npz"
            solo_npz = root / "solo.npz"
            orig_predict = teacher_cache.evaluation.predict_charts_logits_batched
            seen_chunks: list[list[datasets.SelectionChart]] = []

            def _spy_predict(mdl, chunk_charts, *args, **kwargs):
                seen_chunks.append(list(chunk_charts))
                for ch in chunk_charts:
                    ch._motif_v3_cand_cache[("spy",)] = (
                        np.zeros((1,), dtype=np.float32),
                        np.zeros((1,), dtype=np.int64),
                        np.zeros((1,), dtype=np.bool_),
                    )
                return orig_predict(mdl, chunk_charts, *args, **kwargs)

            with mock.patch.object(
                teacher_cache.evaluation,
                "predict_charts_logits_batched",
                side_effect=_spy_predict,
                autospec=True,
            ):
                s_shared = teacher_cache_cli.cache_selection_teacher_logits(
                    ckpts,
                    weights=[0.6, 0.4],
                    split="train",
                    top_k=32,
                    device="cpu",
                    use_amp=False,
                    lazy_audio_cache_size=1,
                    output_path=shared_npz,
                )
            # Every completed song chunk must evict _motif_v3_cand_cache + _aux_cache
            # so multi-chunk runs never leak host RAM into SIGKILL (137).
            if len({ch.song_key for chs in seen_chunks for ch in chs}) > 1:
                for chs in seen_chunks:
                    for ch in chs:
                        self.assertEqual(len(ch._motif_v3_cand_cache), 0)
                        self.assertEqual(len(ch._aux_cache), 0)
            with mock.patch.object(
                teacher_cache,
                "peek_checkpoint_audio_radius",
                return_value=-1,
                autospec=True,
            ):
                s_solo = teacher_cache_cli.cache_selection_teacher_logits(
                    ckpts,
                    weights=[0.6, 0.4],
                    split="train",
                    top_k=32,
                    device="cpu",
                    use_amp=False,
                    lazy_audio_cache_size=0,
                    output_path=solo_npz,
                )
            self.assertEqual(s_shared["n_charts"], s_solo["n_charts"])
            ds = np.load(shared_npz)
            dr = np.load(solo_npz)
            for i in range(int(s_shared["n_charts"])):
                np.testing.assert_array_equal(ds[f"idx_{i}"], dr[f"idx_{i}"])
                np.testing.assert_allclose(
                    ds[f"prob_{i}"].astype(np.float32),
                    dr[f"prob_{i}"].astype(np.float32),
                    atol=1e-3,
                )

    def test_ddcl_pooled_precomputes_per_song_chunk_on_low_ram_host(self) -> None:
        torch.manual_seed(202)
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            exp_ddcl = _make_experiment(
                idx_path, root, constants.MODEL_TYPE_K4_DDCL, ctx=8
            )
            ckpt = root / "ddcl.pt"
            models.save_selection_checkpoint(
                models.build_selection_model(exp_ddcl), exp_ddcl, ckpt
            )
            precompute_sizes: list[int] = []
            orig_pre = datasets.precompute_selection_aux

            def _spy_pre(charts, ds_cfg, **kwargs):
                precompute_sizes.append(len(charts))
                return orig_pre(charts, ds_cfg, **kwargs)

            with (
                mock.patch.object(
                    teacher_cache, "is_low_ram_host", return_value=True, autospec=True
                ),
                mock.patch.object(
                    datasets,
                    "precompute_selection_aux",
                    side_effect=_spy_pre,
                    autospec=True,
                ),
            ):
                summary = teacher_cache_cli.cache_selection_teacher_logits(
                    [ckpt],
                    split="train",
                    top_k=32,
                    device="cpu",
                    use_amp=False,
                    lazy_audio_cache_size=1,
                    output_path=root / "ddcl_chunked.npz",
                )
            self.assertGreater(summary["n_charts"], 0)
            self.assertTrue(len(precompute_sizes) >= 1)
            self.assertTrue(all(sz <= summary["n_charts"] for sz in precompute_sizes))


if __name__ == "__main__":
    unittest.main()
