from __future__ import annotations

import dataclasses
import pathlib
import tempfile
import unittest
from typing import Any
from unittest import mock

import numpy as np
import torch

from stepcovnet.stage2 import config, constants, datasets, evaluation, models, trainers
from tests.stage2._fixtures import (
    _SMALL_DDCL_MERT_HIDDEN,
    _SMALL_MERT_DIM,
    _slice_selection_chart,
    _write_synthetic_selection_dataset,
)


class RsiSpeedupPr6DdclEvalAndCollationTest(unittest.TestCase):
    """Parity tests for flattened DDCL val batching, v3 cache cap, and pre-allocated collation."""

    def test_ddcl_flattened_eval_parity_and_chunk_packing(self) -> None:
        """Verify flattened DDCL val batching matches batch_size=1 within 1e-5."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=True, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            mert_ds = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=3,
                context_len=16,
                ddcl_audio_steps=4,
                batch_size=4,
                use_beat_phase=True,
                use_hold_state_input=True,
                use_panel_recency_input=True,
                use_difficulty_input=True,
                use_density_input=True,
                use_mert_accent_input=True,
                use_motif_input=True,
                motif_version=3,
                motif_top_k=4,
                motif_min_lag_beats=1.0,
                motif_min_sim=0.0,
                use_motif_v3_prev_cont=True,
                use_motif_v3_rhythm_context=True,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
                use_future_rhythm_lookahead=True,
            )
            mert_mc = config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                lstm_units=32,
                lstm_layers=1,
                lstm_dropout=0.0,
                ddcl_mert_hidden_dim=_SMALL_DDCL_MERT_HIDDEN,
                fc_dims=(32, 32),
                fc_dropout=0.0,
                use_ddcl_future_rhythm=True,
                use_ddcl_target_aux_skip=True,
                ddcl_target_aux_skip_dim=16,
                use_motif_v3_attention=True,
                use_motif_v3_pointer_copy=True,
                motif_v3_dim=16,
                use_biaudio_encoder=True,
                biaudio_layers=1,
                mert_dim=_SMALL_MERT_DIM,
            )
            mel_ds = dataclasses.replace(
                mert_ds,
                audio_feature_type="mel",
                use_mert_accent_input=False,
                use_sustain_to_next_input=False,
            )
            mel_mc = dataclasses.replace(
                mert_mc,
                convlstm_filters=(4, 8),
                mert_dim=constants.MERT_DIM,
            )

            dev = torch.device("cpu")
            for tag, ds_cfg, mc_cfg in (
                ("mert", mert_ds, mert_mc),
                ("mel", mel_ds, mel_mc),
            ):
                with self.subTest(audio=tag):
                    exp_eval = config.SelectionExperimentConfig(
                        dataset=ds_cfg,
                        model=mc_cfg,
                        run=config.SelectionRunConfig(
                            epoch=1,
                            steps_per_epoch=2,
                            eval_every_epochs=1,
                            mixed_precision=False,
                            model_output_dir=str(root / f"ddcl_{tag}"),
                            seed=103,
                        ),
                    )
                    torch.manual_seed(103)
                    m_eval = models.build_selection_model(exp_eval)
                    m_eval.eval()
                    val_ch = datasets.load_selection_split(
                        exp_eval.dataset, split="val"
                    )[0]
                    # 141 total non-empty steps across 7 charts + 1 empty chart (> 128 CPU chunk).
                    mixed_charts = [
                        _slice_selection_chart(val_ch, 15),
                        _slice_selection_chart(val_ch, 24),
                        _slice_selection_chart(val_ch, 0),
                        _slice_selection_chart(val_ch, 9),
                        _slice_selection_chart(val_ch, 21),
                        _slice_selection_chart(val_ch, 24),
                        _slice_selection_chart(val_ch, 24),
                        _slice_selection_chart(val_ch, 24),
                    ]
                    for use_k4, corr in (
                        (False, constants.GROUNDING_NONE),
                        (True, constants.GROUNDING_NONE),
                        (False, constants.GROUNDING_SHUFFLE),
                    ):
                        rep_ref = evaluation.evaluate_selection_charts(
                            m_eval,
                            mixed_charts,
                            exp_eval,
                            device=dev,
                            audio_corruption=corr,
                            seed=77,
                            k4_tta=use_k4,
                            k4_tta_keep_step0=use_k4,
                            precision="fp32",
                            eval_chart_batch_size=1,
                        )
                        fwd_shapes: list[int] = []
                        orig_forward = m_eval.forward

                        def _spy_forward(
                            *args: Any,
                            _orig: Any = orig_forward,
                            _shapes: list[int] = fwd_shapes,
                            **kwargs: Any,
                        ) -> dict[str, torch.Tensor]:
                            _shapes.append(int(args[0].shape[0]))
                            return _orig(*args, **kwargs)

                        with mock.patch.object(
                            m_eval, "forward", side_effect=_spy_forward, autospec=True
                        ):
                            rep_flat = evaluation.evaluate_selection_charts(
                                m_eval,
                                mixed_charts,
                                exp_eval,
                                device=dev,
                                audio_corruption=corr,
                                seed=77,
                                k4_tta=use_k4,
                                k4_tta_keep_step0=use_k4,
                                precision="fp32",
                                eval_chart_batch_size=16,
                            )
                        expected_fwd = 5 if use_k4 else 2
                        self.assertEqual(len(fwd_shapes), expected_fwd)
                        for sec in ("micro", "macro"):
                            for key, ref_val in rep_ref[sec].items():
                                if isinstance(ref_val, int):
                                    self.assertEqual(rep_flat[sec][key], ref_val)
                                else:
                                    self.assertAlmostEqual(
                                        rep_flat[sec][key],
                                        ref_val,
                                        delta=1e-3 if key == "ppl" else 1e-5,
                                    )

                    # Also verify TPU fixed-shape (128) tail padding path produces exact parity.
                    tpu_shapes: list[int] = []
                    orig_fwd2 = m_eval.forward

                    def _spy_tpu_forward(
                        *args: Any,
                        _orig: Any = orig_fwd2,
                        _shapes: list[int] = tpu_shapes,
                        **kwargs: Any,
                    ) -> dict[str, torch.Tensor]:
                        _shapes.append(int(args[0].shape[0]))
                        return _orig(*args, **kwargs)

                    rep_ref_tpu = evaluation.evaluate_selection_charts(
                        m_eval,
                        mixed_charts,
                        exp_eval,
                        device=dev,
                        k4_tta=True,
                        k4_tta_keep_step0=True,
                        precision="fp32",
                        eval_chart_batch_size=1,
                    )
                    with (
                        mock.patch.object(
                            evaluation.runtime,
                            "is_tpu_device",
                            return_value=True,
                            autospec=True,
                        ),
                        mock.patch.object(
                            evaluation.runtime,
                            "compile_for_device",
                            side_effect=lambda mod, *_a, **_kw: mod,
                            autospec=True,
                        ),
                        mock.patch.object(
                            m_eval,
                            "forward",
                            side_effect=_spy_tpu_forward,
                            autospec=True,
                        ),
                    ):
                        rep_tpu_flat = evaluation.evaluate_selection_charts(
                            m_eval,
                            mixed_charts,
                            exp_eval,
                            device=dev,
                            k4_tta=True,
                            k4_tta_keep_step0=True,
                            precision="fp32",
                            eval_chart_batch_size=16,
                        )
                    self.assertEqual(tpu_shapes, [128, 128, 128, 128, 128])
                    for sec in ("micro", "macro"):
                        for key, ref_val in rep_ref_tpu[sec].items():
                            if isinstance(ref_val, int):
                                self.assertEqual(rep_tpu_flat[sec][key], ref_val)
                            else:
                                self.assertAlmostEqual(
                                    rep_tpu_flat[sec][key],
                                    ref_val,
                                    delta=1e-3 if key == "ppl" else 1e-5,
                                )


class EarlyStoppingPatienceTest(unittest.TestCase):
    """Tests for opt-in early_stopping_patience and early_stopping_min_epochs."""

    def test_early_stopping_config_disabled_and_triggered(self) -> None:
        """Verify validation, full-run patience=0 parity, and clean early exit."""
        rc_def = config.SelectionRunConfig()
        self.assertEqual(rc_def.early_stopping_patience, 0)
        self.assertEqual(rc_def.early_stopping_min_epochs, 0)
        with self.assertRaises(ValueError):
            config.SelectionRunConfig(early_stopping_patience=-1)
        with self.assertRaises(ValueError):
            config.SelectionRunConfig(early_stopping_min_epochs=-1)

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ds_cfg = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=1,
                context_len=8,
                batch_size=2,
            )
            mc_cfg = config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDC,
                lstm_units=8,
                lstm_layers=1,
                dropout_rate=0.0,
            )

            import gc
            import unittest.mock as _mock

            def _make_report(loss_val: float, acc_val: float) -> dict:
                micro = {
                    "loss": loss_val,
                    "ppl": float(np.exp(loss_val)),
                    "top1_acc": acc_val,
                    "top2_acc": acc_val,
                    "top3_acc": acc_val,
                    "top5_acc": acc_val,
                    "hold_acc": acc_val,
                    "step_acc": acc_val,
                }
                return {"micro": micro, "macro": dict(micro)}

            # 1. early_stopping_patience=0 runs all epochs even when metrics worsen.
            flat_reports = [_make_report(3.0 + 0.1 * i, 0.2) for i in range(10)]
            call_i = [0]

            def _flat_eval(*args, **kwargs):
                rep = flat_reports[min(call_i[0], len(flat_reports) - 1)]
                call_i[0] += 1
                return rep

            out_full = root / "full_run"
            with (
                _mock.patch.object(gc, "collect", return_value=0, autospec=True),
                _mock.patch.object(
                    evaluation,
                    "evaluate_selection_charts",
                    side_effect=_flat_eval,
                    autospec=True,
                ),
            ):
                sum_full = trainers.train_selection(
                    config.SelectionExperimentConfig(
                        dataset=ds_cfg,
                        model=mc_cfg,
                        run=config.SelectionRunConfig(
                            epoch=3,
                            steps_per_epoch=1,
                            eval_every_epochs=1,
                            mixed_precision=False,
                            save_resume_every_epochs=10,
                            early_stopping_patience=0,
                            model_output_dir=str(out_full),
                            seed=31,
                        ),
                    ),
                    device="cpu",
                    precision="fp32",
                )
            self.assertFalse(sum_full["early_stopped"])
            self.assertEqual(sum_full["epochs_completed"], 3)
            self.assertEqual(call_i[0], 3)
            _, _, last_extra_full = models.load_selection_checkpoint(
                out_full / "last.pt", device="cpu"
            )
            self.assertEqual(last_extra_full["epoch"], 3)

            # 2. early_stopping_patience=2 stops cleanly at Ep 3 (< 6) & saves all artifacts.
            # Ep1 (raw 2.0/0.40, ema 1.9/0.42) -> best;
            # Ep2 (raw 2.1/0.41, ema 2.0/0.40) -> bad #1 (>= min_epochs 2);
            # Ep3 (raw 2.2/0.39, ema 2.1/0.38) -> bad #2 == patience -> stop!
            es_reports = [
                _make_report(2.0, 0.40),
                _make_report(1.9, 0.42),
                _make_report(2.1, 0.41),
                _make_report(2.0, 0.40),
                _make_report(2.2, 0.39),
                _make_report(2.1, 0.38),
            ]
            es_idx = [0]

            def _es_eval(*args, **kwargs):
                rep = es_reports[min(es_idx[0], len(es_reports) - 1)]
                es_idx[0] += 1
                return rep

            def _es_eval_pair(*args, **kwargs):
                return _es_eval(*args, **kwargs), _es_eval(*args, **kwargs)

            out_es = root / "es_run"
            with (
                _mock.patch.object(gc, "collect", return_value=0, autospec=True),
                _mock.patch.object(
                    evaluation,
                    "evaluate_selection_charts_with_ema",
                    side_effect=_es_eval_pair,
                    autospec=True,
                ),
            ):
                sum_es = trainers.train_selection(
                    config.SelectionExperimentConfig(
                        dataset=ds_cfg,
                        model=mc_cfg,
                        run=config.SelectionRunConfig(
                            epoch=6,
                            steps_per_epoch=1,
                            eval_every_epochs=1,
                            mixed_precision=False,
                            ema_decay=0.9,
                            eval_ema_from_epoch=1,
                            save_resume_every_epochs=10,
                            early_stopping_patience=2,
                            early_stopping_min_epochs=2,
                            model_output_dir=str(out_es),
                            seed=33,
                        ),
                    ),
                    device="cpu",
                    precision="fp32",
                )
            self.assertTrue(sum_es["early_stopped"])
            self.assertEqual(sum_es["epochs_completed"], 3)
            self.assertEqual(es_idx[0], 6)
            for fname in (
                "best.pt",
                "best_acc.pt",
                "best_ema.pt",
                "last.pt",
                "last_ema.pt",
                "resume_state.pt",
                "val_metrics.json",
            ):
                self.assertTrue((out_es / fname).exists(), fname)
            _, _, last_extra_es = models.load_selection_checkpoint(
                out_es / "last.pt", device="cpu"
            )
            self.assertEqual(last_extra_es["epoch"], 3)
            res_state = torch.load(
                out_es / "resume_state.pt", map_location="cpu", weights_only=False
            )
            self.assertEqual(res_state["epoch"], 3)
            self.assertEqual(res_state["es_bad_evals"], 2)

            # 3. Accuracy improvement resets patience even if loss does not improve.
            acc_reports = [
                _make_report(2.0, 0.40),
                _make_report(2.1, 0.45),  # acc improved -> reset!
                _make_report(2.1, 0.44),  # bad #1 -> stop at ep 3 with patience=1
            ]
            acc_idx = [0]

            def _acc_eval(*args, **kwargs):
                rep = acc_reports[min(acc_idx[0], len(acc_reports) - 1)]
                acc_idx[0] += 1
                return rep

            out_acc = root / "acc_reset_run"
            with (
                _mock.patch.object(gc, "collect", return_value=0, autospec=True),
                _mock.patch.object(
                    evaluation,
                    "evaluate_selection_charts",
                    side_effect=_acc_eval,
                    autospec=True,
                ),
            ):
                sum_acc = trainers.train_selection(
                    config.SelectionExperimentConfig(
                        dataset=ds_cfg,
                        model=mc_cfg,
                        run=config.SelectionRunConfig(
                            epoch=5,
                            steps_per_epoch=1,
                            eval_every_epochs=1,
                            mixed_precision=False,
                            save_resume_every_epochs=10,
                            early_stopping_patience=1,
                            early_stopping_min_epochs=1,
                            model_output_dir=str(out_acc),
                            seed=37,
                        ),
                    ),
                    device="cpu",
                    precision="fp32",
                )
            self.assertTrue(sum_acc["early_stopped"])
            self.assertEqual(sum_acc["epochs_completed"], 3)

    def test_ddc_compact_biaudio_dim_backward_compat_and_config(self) -> None:
        """Verify DDC biaudio_dim=0 backward compat & compact biaudio_dim=128."""
        ds_cfg = config.SelectionDatasetConfig(
            training_index_path="unused.json",
            audio_feature_type=constants.AUDIO_TYPE_MERT,
            audio_radius=2,
            context_len=16,
            use_hold_state_input=True,
            use_motif_input=True,
            motif_version=3,
            motif_top_k=4,
        )
        mc_def = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_DDC,
            lstm_units=256,
            lstm_layers=2,
            use_biaudio_encoder=True,
            biaudio_layers=2,
            use_ddc_step_mert=True,
            mert_dim=16,
            ddc_step_mert_bottleneck_dim=16,
            use_causal_song_memory=True,
            causal_song_memory_dim=16,
        )
        self.assertEqual(mc_def.biaudio_dim, 0)
        run_def = config.SelectionRunConfig()
        exp_def = config.SelectionExperimentConfig(
            dataset=ds_cfg, model=mc_def, run=run_def
        )
        torch.manual_seed(7)
        m_def = models.build_selection_model(exp_def).train()
        assert isinstance(m_def, models.DdcSelectionModel)
        assert m_def.biaudio_encoder is not None
        assert m_def.biaudio_proj is not None
        self.assertEqual(m_def.biaudio_encoder.d_model, 256)
        self.assertEqual(m_def.biaudio_proj.in_features, 256)
        self.assertEqual(m_def.biaudio_proj.out_features, 256)

        mc_compact = dataclasses.replace(mc_def, biaudio_dim=128)
        exp_compact = config.SelectionExperimentConfig.from_dict(
            config.SelectionExperimentConfig(
                dataset=ds_cfg, model=mc_compact, run=run_def
            ).as_dict()
        )
        self.assertEqual(exp_compact.model.biaudio_dim, 128)
        torch.manual_seed(7)
        m_compact = models.build_selection_model(exp_compact).train()
        assert isinstance(m_compact, models.DdcSelectionModel)
        assert m_compact.biaudio_encoder is not None
        assert m_compact.biaudio_proj is not None
        self.assertEqual(m_compact.biaudio_encoder.d_model, 128)
        self.assertEqual(m_compact.biaudio_proj.in_features, 128)
        self.assertEqual(m_compact.biaudio_proj.out_features, 256)
        self.assertLess(
            sum(p.numel() for p in m_compact.parameters()),
            sum(p.numel() for p in m_def.parameters()),
        )

        prev = torch.randint(0, constants.N_ARROW_CLASSES, (2, 16))
        targets = torch.randint(0, constants.N_ARROW_CLASSES, (2, 16))
        aux = torch.randn(2, 16, ds_cfg.aux_dim)
        step_audio = torch.randn(2, 16, 2, 16)
        out = m_compact(prev, aux, step_audio=step_audio)
        self.assertEqual(out["logits"].shape, (2, 16, constants.N_ARROW_CLASSES))
        out["logits"].reshape(-1, constants.N_ARROW_CLASSES).gather(
            1, targets.reshape(-1, 1)
        ).sum().backward()
        self.assertIsNotNone(m_compact.biaudio_proj.weight.grad)

        c11_path = (
            pathlib.Path(__file__).resolve().parents[2]
            / "configs"
            / "stage2"
            / "ddc_mert_allpad_1024u_3l_ctx256_mertbn64_biaudio_causalmem_motifv3plus_futrhythm_k4rdrop_mtp2_ema_kdv4_s42_cos32.json"
        )
        c11_exp = config.SelectionExperimentConfig.from_json(c11_path)
        self.assertEqual(c11_exp.model.biaudio_dim, 128)
        c11_model = models.build_selection_model(c11_exp)
        c11_params = sum(p.numel() for p in c11_model.parameters())
        self.assertLess(c11_params, 28_000_000)


if __name__ == "__main__":
    unittest.main()
