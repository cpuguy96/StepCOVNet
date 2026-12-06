"""Selection ensemble evaluation, padded eval window, and TPU static shape tests."""

from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
from unittest import mock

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
from stepcovnet.selection.ensemble import cli as ensemble_cli
from stepcovnet.selection.ensemble import runner
from tests.selection._fixtures import (
    _SMALL_DDCL_MERT_HIDDEN,
    _SMALL_MERT_DIM,
    _arrow_code,
    _write_synthetic_selection_dataset,
)


class SelectionEnsembleAndTpuEvalTest(unittest.TestCase):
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
            rc_probs = ensemble_cli.main(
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

            rep_logits = runner.evaluate_selection_ensemble(
                [ddcl_dir / "best.pt", itgpt_dir / "best.pt"],
                blend_mode="logits",
                split="val",
                device="cpu",
                include_freerun=False,
            )
            self.assertEqual(rep_logits["blend_mode"], "logits")
            self.assertNotIn("freerun_constrained", rep_logits)

    def test_itgpt_padded_eval_window_matches_unpadded_logits(self) -> None:
        """Right-padding an ITGPT eval window to static ctx preserves valid logits."""
        torch.manual_seed(7)
        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="unused.json",
                audio_feature_type="mert",
                audio_radius=2,
                context_len=16,
                use_beat_phase=True,
                use_hold_state_input=True,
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
                audio_dropout=0.0,
                use_aligned_audio_fusion=True,
                use_factored_step_input=True,
                use_mert_attack_sustain=False,
                use_abs_pos=False,
            ),
            run=config.SelectionRunConfig(),
        )
        model = models.build_selection_model(exp)
        model.eval()
        win_len = 7
        prev = np.array([constants.START_TOKEN_ID, 1, 2, 4, 8, 3, 12], dtype=np.int64)
        aux = (
            np.random.default_rng(11)
            .normal(size=(win_len, exp.dataset.aux_dim))
            .astype(np.float32)
        )
        aud = (
            np.random.default_rng(12)
            .normal(
                size=(win_len, 2 * exp.dataset.audio_radius + 1, constants.MERT_DIM)
            )
            .astype(np.float32)
        )

        with torch.no_grad():
            unpadded = evaluation._run_itgpt_window(
                model,
                prev,
                aux,
                aud,
                ctx=16,
                device=torch.device("cpu"),
                pad_to_ctx=False,
                amp_dtype=None,
            )
            padded = evaluation._run_itgpt_window(
                model,
                prev,
                aux,
                aud,
                ctx=16,
                device=torch.device("cpu"),
                pad_to_ctx=True,
                amp_dtype=None,
            )
        self.assertEqual(unpadded.shape, (win_len, constants.N_ARROW_CLASSES))
        self.assertEqual(padded.shape, (win_len, constants.N_ARROW_CLASSES))
        np.testing.assert_allclose(padded, unpadded, atol=1e-4, rtol=1e-4)

    def test_tpu_explicit_attention_and_static_losses_match_standard_paths(self):
        """TPU explicit attention matches SDPA and masked static losses handle all-ignore."""

        from torch.nn import functional as nn_func  # noqa: PLC0415

        torch.manual_seed(13)
        q = torch.randn((2, 4, 12, 16))
        k = torch.randn((2, 4, 12, 16))
        v = torch.randn((2, 4, 12, 16))
        bias = torch.randn((1, 4, 12, 12))
        ref = nn_func.scaled_dot_product_attention(
            q, k, v, attn_mask=bias, dropout_p=0.0, is_causal=False
        )
        with mock.patch(
            "stepcovnet.selection.models.runtime.is_tpu_device", return_value=True
        ):
            tpu_out = models._tpu_or_sdpa_attention(
                q, k, v, attn_mask=bias, dropout_p=0.0, training=False
            )
        torch.testing.assert_close(tpu_out, ref, atol=1e-5, rtol=1e-5)

        logits_a = torch.randn((2, 5, constants.N_ARROW_CLASSES), requires_grad=True)
        logits_b = torch.randn((2, 5, constants.N_ARROW_CLASSES), requires_grad=True)
        all_ignored = torch.full((2, 5), -100, dtype=torch.long)
        ce_ign = losses.selection_cross_entropy(logits_a, all_ignored)
        kl_ign = losses.selection_rdrop_kl(logits_a, logits_b, all_ignored)
        paux_ign = losses.selection_panel_marginal_ce(logits_a, all_ignored)
        self.assertEqual(float(ce_ign.item()), 0.0)
        self.assertEqual(float(kl_ign.item()), 0.0)
        self.assertEqual(float(paux_ign.item()), 0.0)
        (ce_ign + kl_ign + paux_ign).backward()
        assert logits_a.grad is not None
        self.assertTrue(torch.isfinite(logits_a.grad).all())

    def test_tpu_eval_static_shapes_itgpt_mask_and_ddcl_tail_pad(self) -> None:
        """TPU eval always passes fixed valid_mask for ITGPT and pads DDCL tail batches."""
        import contextlib  # noqa: PLC0415

        torch.manual_seed(21)
        exp_itgpt = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="unused.json",
                audio_feature_type="none",
                context_len=8,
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
                audio_dropout=0.0,
                use_abs_pos=False,
            ),
            run=config.SelectionRunConfig(),
        )
        base_itgpt = models.build_selection_model(exp_itgpt)
        base_itgpt.eval()
        seen_masks: list[tuple[torch.Tensor | None, tuple[int, ...]]] = []

        class _MaskSpy(torch.nn.Module):
            def __init__(self, inner: torch.nn.Module) -> None:
                super().__init__()
                self.inner = inner

            def forward(self, prev_tokens, aux, valid_mask=None, **kwargs):
                seen_masks.append((valid_mask, tuple(prev_tokens.shape)))
                return self.inner(prev_tokens, aux, valid_mask=valid_mask, **kwargs)

        spy = _MaskSpy(base_itgpt)
        spy.eval()
        for win_len in (5, 8):
            prev = np.full((win_len,), constants.START_TOKEN_ID, dtype=np.int64)
            aux = np.zeros((win_len, exp_itgpt.dataset.aux_dim), dtype=np.float32)
            with torch.no_grad():
                evaluation._run_itgpt_window(
                    spy,
                    prev,
                    aux,
                    None,
                    ctx=8,
                    device=torch.device("cpu"),
                    pad_to_ctx=True,
                    amp_dtype=None,
                )
        self.assertEqual(len(seen_masks), 2)
        mask_short, shape_short = seen_masks[0]
        mask_full, shape_full = seen_masks[1]
        assert mask_short is not None and mask_full is not None
        self.assertEqual(shape_short, (1, 8))
        self.assertEqual(shape_full, (1, 8))
        self.assertEqual(tuple(mask_short.shape), (1, 8))
        self.assertEqual(tuple(mask_full.shape), (1, 8))
        self.assertTrue(
            bool(mask_short[0, :5].all()) and not bool(mask_short[0, 5:].any())
        )
        self.assertTrue(bool(mask_full.all()))

        exp_ddcl = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="unused.json",
                audio_feature_type="none",
                context_len=8,
                ddcl_audio_steps=4,
                use_beat_phase=True,
                use_hold_state_input=True,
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
            run=config.SelectionRunConfig(),
        )
        ddcl_base = models.build_selection_model(exp_ddcl)
        ddcl_base.eval()
        codes = np.array([1, 2, 4, 8, 1, 2, 4, 8, 3, 12], dtype=np.int64)
        beats = np.arange(codes.size, dtype=np.float64) * 0.5
        chart = datasets.SelectionChart(
            song_key="pack/ddcl_tpu_pad",
            difficulty="challenge",
            meter=10,
            bpm=120.0,
            density=2.0,
            times_sec=beats * 0.5,
            beats=beats,
            arrow_codes=codes,
            delta_beat_prev=np.ones(codes.size, dtype=np.float32) * 0.5,
            delta_beat_next=np.ones(codes.size, dtype=np.float32) * 0.5,
            beat_phase=np.zeros(codes.size, dtype=np.float32),
            hold_states=hold_state.compute_causal_hold_states(codes),
            audio_path="",
        )
        ref_logits = evaluation.predict_chart_logits(
            ddcl_base, chart, exp_ddcl, device=torch.device("cpu"), ddcl_batch_size=4
        )
        seen_batch_sizes: list[int] = []

        class _DdclSpy(torch.nn.Module):
            def __init__(self, inner: torch.nn.Module) -> None:
                super().__init__()
                self.inner = inner

            def forward(self, prev_tokens, aux, **kwargs):
                seen_batch_sizes.append(int(prev_tokens.shape[0]))
                return self.inner(prev_tokens, aux, **kwargs)

        ddcl_spy = _DdclSpy(ddcl_base)
        ddcl_spy.eval()
        with (
            mock.patch(
                "stepcovnet.selection.evaluation.runtime.is_tpu_device",
                return_value=True,
            ),
            mock.patch(
                "stepcovnet.selection.evaluation.runtime.autocast_context",
                side_effect=lambda *_args, **_kwargs: contextlib.nullcontext(),
            ),
        ):
            tpu_logits = evaluation.predict_chart_logits(
                ddcl_spy, chart, exp_ddcl, device=torch.device("cpu"), ddcl_batch_size=4
            )
        self.assertEqual(seen_batch_sizes, [4, 4, 4])
        self.assertEqual(tpu_logits.shape, ref_logits.shape)
        np.testing.assert_allclose(tpu_logits, ref_logits, atol=1e-5, rtol=1e-5)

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

    def test_audio_cache_dtype_float16_preserved_through_batch_and_train_eval(
        self,
    ) -> None:
        """float16 RAM cache stays float16 through CPU gather and works on fp32 train/eval."""
        times = np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float64)
        song_fp16 = np.ones((250, 8), dtype=np.float16)
        song_fp32 = np.ones((250, 8), dtype=np.float32)
        win16 = datasets.gather_step_audio_windows(song_fp16, times, radius=2)
        win32 = datasets.gather_step_audio_windows(song_fp32, times, radius=2)
        self.assertEqual(win16.dtype, np.float16)
        self.assertEqual(win32.dtype, np.float32)
        self.assertEqual(
            datasets.gather_step_audio_windows(song_fp16, times[:0], radius=2).dtype,
            np.float16,
        )
        self.assertEqual(datasets.corrupt_step_audio(win16, "zeros").dtype, np.float16)
        self.assertEqual(
            datasets.corrupt_step_audio(win16, "shuffle").dtype, np.float16
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            index_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            # Check DDCL & ITGPT with float16 MERT cache -> float16 batches -> clean fp32 train/eval/gen.
            for model_type, out_name, extra_mc in (
                (
                    constants.MODEL_TYPE_DDCL,
                    "ddcl_fp16_cache",
                    {
                        "lstm_units": 16,
                        "lstm_layers": 1,
                        "convlstm_filters": (4, 8),
                        "fc_dims": (16, 16),
                        "fc_dropout": 0.0,
                        "lstm_dropout": 0.0,
                        "mert_dim": _SMALL_MERT_DIM,
                        "ddcl_mert_hidden_dim": _SMALL_DDCL_MERT_HIDDEN,
                    },
                ),
                (
                    constants.MODEL_TYPE_ITGPT,
                    "itgpt_fp16_cache",
                    {
                        "d_model": 16,
                        "n_heads": 2,
                        "n_audio_layers": 1,
                        "n_pre_cross_layers": 1,
                        "n_cross_layers": 1,
                        "n_post_cross_layers": 1,
                        "dropout_rate": 0.0,
                        "audio_dropout": 0.0,
                        "use_aligned_audio_fusion": True,
                        "use_abs_pos": False,
                        "mert_dim": _SMALL_MERT_DIM,
                    },
                ),
            ):
                out_dir = root / out_name
                exp = config.SelectionExperimentConfig(
                    dataset=config.SelectionDatasetConfig(
                        training_index_path=str(index_path),
                        data_root=str(root),
                        audio_feature_type="mert",
                        audio_radius=3,
                        context_len=16,
                        ddcl_audio_steps=4,
                        batch_size=4,
                        audio_cache_dtype="float16",
                    ),
                    model=config.SelectionModelConfig(
                        model_type=model_type, **extra_mc
                    ),
                    run=config.SelectionRunConfig(
                        epoch=1,
                        steps_per_epoch=1,
                        eval_every_epochs=1,
                        mixed_precision=False,
                        model_output_dir=str(out_dir),
                    ),
                )
                val_charts = datasets.load_selection_split(exp.dataset, split="val")
                if model_type == constants.MODEL_TYPE_DDCL:
                    batch = datasets.build_ddcl_step_examples(
                        val_charts[0], np.array([0, 1], dtype=np.int64), exp.dataset
                    )
                    self.assertEqual(batch["past_audio"].dtype, np.float16)
                    self.assertEqual(batch["future_audio"].dtype, np.float16)
                summary = trainers.train_selection(exp, device="cpu", precision="fp32")
                self.assertTrue(np.isfinite(summary["best_val_loss"]))
                trained, _, _ = models.load_selection_checkpoint(
                    out_dir / "best.pt", device="cpu"
                )
                rep = evaluation.evaluate_selection_charts(
                    trained, val_charts, exp, device=torch.device("cpu")
                )
                self.assertTrue(np.isfinite(rep["micro"]["loss"]))
                gen = evaluation.generate_chart_autoregressive(
                    trained, val_charts[0], exp, device=torch.device("cpu"), greedy=True
                )
                self.assertEqual(gen.shape, (val_charts[0].n_steps,))


if __name__ == "__main__":
    unittest.main()
