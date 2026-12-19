from __future__ import annotations

import dataclasses
import functools
import inspect
import pathlib
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet import runtime
from stepcovnet.stage2 import config, constants, datasets, evaluation, models, trainers
from stepcovnet.stage2 import eval as selection_eval
from tests.stage2._ddcl_gpu_eval_helpers import _make_chart, _make_ddcl_exp


class DdclGpuUnfoldPackedTest(unittest.TestCase):
    """Unit tests for multi-target DDCL unfolding, cross-chart packing, and trainer wiring."""

    def test_multi_target_ddcl_target_steps_and_trainer_forwarding(self) -> None:
        """PR #42: ddcl_target_steps=4/8 unfold parity & in-loop trainer forwarding."""
        self.assertEqual(
            inspect.signature(evaluation.evaluate_selection_charts)
            .parameters["ddcl_target_steps"]
            .default,
            1,
        )
        self.assertEqual(
            inspect.signature(evaluation.evaluate_selection_charts_with_ema)
            .parameters["ddcl_target_steps"]
            .default,
            1,
        )

        lengths = [3, 8, 13]
        rng = np.random.default_rng(77)
        for model_type, attn_layers in (
            (constants.MODEL_TYPE_DDCL, 0),
            (constants.MODEL_TYPE_K4_DDCL, 2),
        ):
            torch.manual_seed(4201 + attn_layers)
            exp = _make_ddcl_exp(
                model_type=model_type,
                audio_feature_type=constants.AUDIO_TYPE_MERT,
                context_len=12,
                ddcl_audio_steps=4,
                ddcl_attn_layers=attn_layers,
                ddcl_attn_heads=8,
            )
            model = models.build_selection_model(exp).eval()
            charts = [
                _make_chart(
                    f"mt_{model_type}_{i}",
                    ln,
                    600 + i,
                    song_audio=rng.normal(0.0, 1.0, size=(120, 16)).astype(np.float32),
                )
                for i, ln in enumerate(lengths)
            ]

            for k_tgt in (4, 8):
                out_list: list[np.ndarray | None] = [None] * len(charts)

                def _on_mt(
                    c_idx: int,
                    _ch: datasets.SelectionChart,
                    final_lg: np.ndarray,
                    _m0: np.ndarray,
                    dst: list[np.ndarray | None] = out_list,
                ) -> None:
                    dst[c_idx] = final_lg

                evaluation._dispatch_ddcl_charts_flattened(
                    model,
                    [(i, ch) for i, ch in enumerate(charts)],
                    exp,
                    device=torch.device("cpu"),
                    audio_corruption=constants.GROUNDING_NONE,
                    seed=42,
                    k4_tta=False,
                    k4_tta_blend_mode="probs",
                    k4_tta_keep_step0=True,
                    eval_amp=None,
                    use_tpu=False,
                    ddcl_batch_size=32,
                    on_chart_logits=_on_mt,
                    ddcl_target_steps=k_tgt,
                    _use_unfold_path=True,
                )
                for ch, got in zip(charts, out_list, strict=True):
                    assert got is not None
                    n = int(ch.n_steps)
                    self.assertEqual(got.shape, (n, constants.N_ARROW_CLASSES))
                    self.assertTrue(np.all(np.isfinite(got)))

                    # Compare against manual direct model(..., target_steps=k_eff) calls.
                    k_eff = min(k_tgt, n, exp.dataset.context_len)
                    full_blocks = n // k_eff
                    rem = n % k_eff
                    anchors = [(j + 1) * k_eff - 1 for j in range(full_blocks)] + (
                        [n - 1] if rem > 0 else []
                    )
                    manual = np.empty((n, constants.N_ARROW_CLASSES), dtype=np.float32)
                    with torch.no_grad():
                        for g_i, anch in enumerate(anchors):
                            t_grid = np.arange(
                                anch - k_eff + 1, anch + 1, dtype=np.int64
                            )
                            hist_d = datasets.build_ddcl_step_examples(
                                ch,
                                np.array([anch], dtype=np.int64),
                                exp.dataset,
                                mirror_mode=0,
                                include_future_rhythm=True,
                                include_motif_v3=True,
                                motif_v3_top_k=config.effective_motif_top_k(
                                    exp.dataset, exp.model
                                ),
                            )
                            step_d = datasets.build_ddcl_step_examples(
                                ch,
                                t_grid,
                                exp.dataset,
                                mirror_mode=0,
                                include_future_rhythm=True,
                                include_motif_v3=True,
                                motif_v3_top_k=config.effective_motif_top_k(
                                    exp.dataset, exp.model
                                ),
                            )
                            pred = (
                                model(
                                    torch.from_numpy(hist_d["prev_tokens"]),
                                    torch.from_numpy(hist_d["aux"]),
                                    past_audio=torch.from_numpy(
                                        step_d["past_audio"]
                                    ).unsqueeze(0),
                                    future_audio=torch.from_numpy(
                                        step_d["future_audio"]
                                    ).unsqueeze(0),
                                    future_rhythm=torch.from_numpy(
                                        step_d["future_rhythm"]
                                    ).unsqueeze(0),
                                    motif_cand_feats=torch.from_numpy(
                                        step_d["motif_cand_feats"]
                                    ).unsqueeze(0),
                                    motif_cand_targets=torch.from_numpy(
                                        step_d["motif_cand_targets"]
                                    ).unsqueeze(0),
                                    motif_cand_valid=torch.from_numpy(
                                        step_d["motif_cand_valid"]
                                    ).unsqueeze(0),
                                    target_steps=k_eff,
                                )["logits"][0]
                                .numpy()
                                .astype(np.float32)
                            )
                            if g_i < full_blocks:
                                manual[g_i * k_eff : (g_i + 1) * k_eff] = pred
                            else:
                                manual[n - rem : n] = pred[-rem:]
                    self.assertLessEqual(float(np.max(np.abs(got - manual))), 1e-5)

        # Dual-EMA parity at ddcl_target_steps=4 with k4_tta=True.
        ema = runtime.ModelEMA(model, momentum=0.9)
        orig_dispatch = evaluation._dispatch_ddcl_charts_flattened
        with mock.patch.object(
            evaluation,
            "_dispatch_ddcl_charts_flattened",
            side_effect=functools.partial(orig_dispatch, _use_unfold_path=True),
            autospec=True,
        ):
            raw_mt, ema_mt = evaluation.evaluate_selection_charts_with_ema(
                model,
                charts[:2],
                exp,
                ema=ema,
                device=torch.device("cpu"),
                k4_tta=True,
                k4_tta_keep_step0=True,
                eval_chart_batch_size=8,
                ddcl_target_steps=4,
            )
        self.assertTrue(np.isfinite(raw_mt["micro"]["loss"]))
        self.assertTrue(np.isfinite(ema_mt["micro"]["loss"]))

        # Verify trainers.train_selection forwards ddcl_target_steps=ds.ddcl_target_steps.
        seen_target_steps: list[int] = []
        orig_eval_fn = evaluation.evaluate_selection_charts
        orig_ema_fn = evaluation.evaluate_selection_charts_with_ema

        def _spy_eval(*args: object, **kwargs: object) -> dict[str, object]:
            seen_target_steps.append(int(kwargs.get("ddcl_target_steps", -1)))
            return orig_eval_fn(*args, **kwargs)  # type: ignore[arg-type]

        def _spy_ema(
            *args: object, **kwargs: object
        ) -> tuple[dict[str, object], dict[str, object]]:
            seen_target_steps.append(int(kwargs.get("ddcl_target_steps", -1)))
            return orig_ema_fn(*args, **kwargs)  # type: ignore[arg-type]

        with tempfile.TemporaryDirectory() as tmpdir:
            tr_ds = dataclasses.replace(exp.dataset, ddcl_target_steps=4, batch_size=4)
            tr_exp = config.SelectionExperimentConfig(
                dataset=tr_ds,
                model=exp.model,
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    model_output_dir=str(pathlib.Path(tmpdir) / "mt_run"),
                    log_dir=str(pathlib.Path(tmpdir) / "mt_logs"),
                    use_ema=True,
                    eval_ema_from_epoch=1,
                    eval_every_epochs=1,
                    mixed_precision=False,
                ),
            )
            with (
                mock.patch.object(
                    datasets,
                    "load_selection_split",
                    side_effect=[charts[:2], charts[2:]],
                    autospec=True,
                ),
                mock.patch.object(
                    evaluation,
                    "evaluate_selection_charts",
                    side_effect=_spy_eval,
                    autospec=True,
                ),
                mock.patch.object(
                    evaluation,
                    "evaluate_selection_charts_with_ema",
                    side_effect=_spy_ema,
                    autospec=True,
                ),
            ):
                trainers.train_selection(tr_exp, device="cpu")
        self.assertEqual(seen_target_steps, [4])

    def test_packed_unfold_ddcl_cross_chart_batching_parity(self) -> None:
        """Cross-chart anchor packing matches un-packed unfold & direct model calls."""
        lengths = [3, 7, 10, 15, 17]
        rng = np.random.default_rng(177)
        for model_type, attn_layers in (
            (constants.MODEL_TYPE_DDCL, 0),
            (constants.MODEL_TYPE_K4_DDCL, 2),
        ):
            torch.manual_seed(5301 + attn_layers)
            exp = _make_ddcl_exp(
                model_type=model_type,
                audio_feature_type=constants.AUDIO_TYPE_MERT,
                context_len=12,
                ddcl_audio_steps=4,
                ddcl_attn_layers=attn_layers,
                ddcl_attn_heads=8,
            )
            model = models.build_selection_model(exp).eval()
            charts = [
                _make_chart(
                    f"packed_{model_type}_{i}",
                    ln,
                    700 + i,
                    song_audio=rng.normal(0.0, 1.0, size=(120, 16)).astype(np.float32),
                )
                for i, ln in enumerate(lengths)
            ]
            pairs = [(i, ch) for i, ch in enumerate(charts)]

            for k4_tta in (False, True):
                packed_out: list[np.ndarray | None] = [None] * len(charts)
                ref_out: list[np.ndarray | None] = [None] * len(charts)

                def _collector(
                    dst: list[np.ndarray | None],
                ):
                    def _cb(
                        ch_idx: int,
                        _ch: datasets.SelectionChart,
                        final_lg: np.ndarray,
                        _m0: np.ndarray,
                    ) -> None:
                        dst[ch_idx] = final_lg

                    return _cb

                # Small ddcl_batch_size forces cross-chart packing and multiple flushes.
                evaluation._dispatch_ddcl_charts_flattened(
                    model,
                    pairs,
                    exp,
                    device=torch.device("cpu"),
                    audio_corruption=constants.GROUNDING_NONE,
                    seed=42,
                    k4_tta=k4_tta,
                    k4_tta_blend_mode="probs",
                    k4_tta_keep_step0=True,
                    eval_amp=None,
                    use_tpu=False,
                    ddcl_batch_size=8 if k4_tta else 4,
                    on_chart_logits=_collector(packed_out),
                    ddcl_target_steps=4,
                    _use_unfold_path=True,
                )
                evaluation._dispatch_ddcl_charts_flattened(
                    model,
                    pairs,
                    exp,
                    device=torch.device("cpu"),
                    audio_corruption=constants.GROUNDING_NONE,
                    seed=42,
                    k4_tta=False,
                    k4_tta_blend_mode="probs",
                    k4_tta_keep_step0=True,
                    eval_amp=None,
                    use_tpu=False,
                    ddcl_batch_size=1024,
                    on_chart_logits=_collector(ref_out),
                    ddcl_target_steps=4,
                    _use_unfold_path=True,
                )
                for c_idx, got in enumerate(packed_out):
                    assert got is not None
                    if not k4_tta:
                        ref = ref_out[c_idx]
                        assert ref is not None
                        np.testing.assert_allclose(got, ref, atol=1e-4, rtol=1e-4)
                    self.assertEqual(
                        got.shape, (lengths[c_idx], constants.N_ARROW_CLASSES)
                    )
                    self.assertTrue(np.all(np.isfinite(got)))

                # Verify K4-TTA packed output matches un-packed per-chart unfold.
                if k4_tta:
                    modes = constants.MIRROR_MODES
                    for c_idx, ch in enumerate(charts):
                        payload = evaluation._build_ddcl_gpu_chart_payload(
                            c_idx,
                            ch,
                            exp,
                            modes=modes,
                            device=torch.device("cpu"),
                            eval_amp=None,
                            audio_corruption=constants.GROUNDING_NONE,
                            seed=42,
                            include_motif_v3=True,
                            motif_v3_k=config.effective_motif_top_k(
                                exp.dataset, exp.model
                            ),
                        )
                        assert payload is not None
                        unpacked: list[np.ndarray] = []
                        evaluation._eval_ddcl_unfolded_chart(
                            model,
                            payload,
                            ctx=exp.dataset.context_len,
                            k_steps=exp.dataset.ddcl_audio_steps,
                            step_bs=256,
                            modes=modes,
                            device=torch.device("cpu"),
                            eval_amp=None,
                            k4_tta=True,
                            k4_tta_blend_mode="probs",
                            k4_tta_keep_step0=True,
                            on_chart_logits=lambda _i, _c, lg, _m0, dst=unpacked: (
                                dst.append(lg)
                            ),
                            ddcl_target_steps=4,
                        )
                        expected = unpacked[0]
                        got = packed_out[c_idx]
                        assert got is not None
                        np.testing.assert_allclose(got, expected, atol=1e-4, rtol=1e-4)

        # Verify <10 GiB CUDA caps all DDCL models (including lstm_units=1024) to 128 rows.
        props_8g = types.SimpleNamespace(total_memory=8 * 1024**3)
        mc_1024 = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_DDCL,
            lstm_units=1024,
            ddcl_attn_layers=0,
        )
        with (
            mock.patch.object(
                torch.cuda, "is_available", return_value=True, autospec=True
            ),
            mock.patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=props_8g,
                autospec=True,
            ),
        ):
            self.assertEqual(
                evaluation._resolve_ddcl_unfold_anchor_batch_size(
                    torch.device("cuda"), 1024, 4, model_config=mc_1024
                ),
                32,
            )
        self.assertEqual(
            evaluation._resolve_ddcl_unfold_anchor_batch_size(
                torch.device("cpu"), 1024, 1, k_eff=8
            ),
            4
            * evaluation._resolve_ddcl_unfold_anchor_batch_size(
                torch.device("cpu"), 1024, 1, k_eff=32
            ),
        )

    def test_resolve_effective_ddcl_target_steps_and_trainer_eval_wiring(
        self,
    ) -> None:
        """Shared resolve_effective_ddcl_target_steps wires cleanly into train/eval."""
        fn = evaluation.resolve_effective_ddcl_target_steps
        cuda_dev = torch.device("cuda", 0)
        base_lstm = _make_ddcl_exp(
            model_type=constants.MODEL_TYPE_K4_DDCL,
            context_len=512,
            ddcl_attn_layers=0,
        )
        self.assertEqual(
            fn(
                0,
                dataclasses.replace(
                    base_lstm,
                    dataset=dataclasses.replace(base_lstm.dataset, ddcl_target_steps=8),
                ),
                cuda_dev,
            ),
            64,
        )
        self.assertEqual(
            fn(
                0,
                dataclasses.replace(
                    base_lstm,
                    dataset=dataclasses.replace(
                        base_lstm.dataset, context_len=384, ddcl_target_steps=8
                    ),
                    model=dataclasses.replace(base_lstm.model, ddcl_attn_layers=2),
                ),
                cuda_dev,
            ),
            8,
        )
        self.assertEqual(fn(0, base_lstm, cuda_dev), 1)
        self.assertEqual(
            fn(
                0,
                dataclasses.replace(
                    base_lstm,
                    dataset=dataclasses.replace(base_lstm.dataset, ddcl_target_steps=8),
                    model=dataclasses.replace(
                        base_lstm.model, model_type=constants.MODEL_TYPE_K4_ITGPT
                    ),
                ),
                cuda_dev,
            ),
            1,
        )
        self.assertEqual(fn(16, base_lstm, cuda_dev), 16)

        rng = np.random.default_rng(123)
        charts = [
            _make_chart(
                f"wire_{i}",
                10,
                900 + i,
                song_audio=rng.normal(0.0, 1.0, size=(80, 16)).astype(np.float32),
            )
            for i in range(4)
        ]

        # 1) Verify trainers.train_selection forwards 8 for pure-LSTM (ctx=32, t=4)
        #    and forwards 4 for ddcl_attn_layers=2.
        for attn_layers, expected_t in ((0, 8), (2, 4)):
            exp = _make_ddcl_exp(
                model_type=constants.MODEL_TYPE_K4_DDCL,
                context_len=32,
                ddcl_audio_steps=4,
                ddcl_attn_layers=attn_layers,
                ddcl_attn_heads=8,
            )
            tr_ds = dataclasses.replace(exp.dataset, ddcl_target_steps=4, batch_size=4)
            seen_target_steps: list[int] = []
            orig_eval_fn = evaluation.evaluate_selection_charts

            def _spy_eval(
                *args: object,
                dst: list[int] = seen_target_steps,
                orig_fn: object = orig_eval_fn,
                **kwargs: object,
            ) -> dict[str, object]:
                dst.append(int(kwargs.get("ddcl_target_steps", -1)))
                return orig_fn(*args, **kwargs)  # type: ignore[operator]

            with tempfile.TemporaryDirectory() as tmpdir:
                tr_exp = config.SelectionExperimentConfig(
                    dataset=tr_ds,
                    model=exp.model,
                    run=config.SelectionRunConfig(
                        epoch=1,
                        steps_per_epoch=1,
                        model_output_dir=str(pathlib.Path(tmpdir) / "run"),
                        log_dir=str(pathlib.Path(tmpdir) / "logs"),
                        use_ema=False,
                        eval_every_epochs=1,
                        mixed_precision=False,
                    ),
                )
                with (
                    mock.patch.object(
                        datasets,
                        "load_selection_split",
                        side_effect=[charts[:2], charts[2:]],
                        autospec=True,
                    ),
                    mock.patch.object(
                        evaluation,
                        "evaluate_selection_charts",
                        side_effect=_spy_eval,
                        autospec=True,
                    ),
                ):
                    trainers.train_selection(tr_exp, device="cpu")
            self.assertEqual(seen_target_steps, [expected_t])

        # 2) Verify selection_eval._evaluate_loaded_model + evaluate_selection_charts_k4_and_m0
        #    + diagnose_selection_grounding forward resolved ddcl_target_steps=8 (ctx=32, t=4 -> 8).
        eval_exp = _make_ddcl_exp(
            model_type=constants.MODEL_TYPE_DDCL,
            context_len=32,
            ddcl_audio_steps=4,
            ddcl_attn_layers=0,
        )
        eval_exp = dataclasses.replace(
            eval_exp,
            dataset=dataclasses.replace(eval_exp.dataset, ddcl_target_steps=4),
        )
        mdl = models.build_selection_model(eval_exp).eval()
        seen_k4_m0: list[int] = []
        seen_grounding: list[int] = []
        orig_k4_m0 = evaluation.evaluate_selection_charts_k4_and_m0
        orig_grounding = evaluation.diagnose_selection_grounding

        def _spy_k4_m0(*args: object, **kwargs: object) -> object:
            seen_k4_m0.append(int(kwargs.get("ddcl_target_steps", -1)))
            return orig_k4_m0(*args, **kwargs)  # type: ignore[arg-type]

        def _spy_grounding(*args: object, **kwargs: object) -> dict[str, object]:
            seen_grounding.append(int(kwargs.get("ddcl_target_steps", -1)))
            return orig_grounding(*args, **kwargs)  # type: ignore[arg-type]

        with (
            mock.patch.object(
                evaluation,
                "evaluate_selection_charts_k4_and_m0",
                side_effect=_spy_k4_m0,
                autospec=True,
            ),
            mock.patch.object(
                evaluation,
                "diagnose_selection_grounding",
                side_effect=_spy_grounding,
                autospec=True,
            ),
        ):
            rep = selection_eval._evaluate_loaded_model(
                mdl,
                charts[:2],
                eval_exp,
                checkpoint_label="wire_test.pt",
                checkpoint_extra={},
                split="val",
                device=torch.device("cpu"),
                seed=42,
                precision="fp32",
                diagnose_grounding=True,
                diagnose_freerun=False,
                freerun_batch_size=8,
                freerun_greedy=False,
                freerun_rep_penalty=0.0,
                k4_tta=True,
                k4_tta_blend_mode="probs",
                k4_tta_keep_step0=False,
                corpus_breakdown=False,
            )
        self.assertTrue(np.isfinite(rep["eval"]["micro"]["loss"]))
        self.assertEqual(seen_k4_m0, [8])
        self.assertEqual(seen_grounding, [8])


if __name__ == "__main__":
    unittest.main()
