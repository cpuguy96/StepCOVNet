"""Selection PR3 speedup and Klein-4 R-Drop integration tests."""

from __future__ import annotations

import dataclasses
import pathlib
import tempfile
import unittest

import numpy as np
import torch

from scripts import cache_selection_teacher_logits
from stepcovnet.selection import (
    config,
    constants,
    datasets,
    evaluation,
    losses,
    models,
    trainers,
)
from tests.selection._fixtures import (
    _SMALL_DDCL_MERT_HIDDEN,
    _SMALL_MERT_DIM,
    _write_synthetic_selection_dataset,
)


class RsiSpeedupPr3AndK4RdropTest(unittest.TestCase):
    """Tests for RSI PR #3 (DDCL batching, val prewarm, eval_precision, K4 R-Drop)."""

    def test_ddcl_batch_size_resolution_and_parity(self) -> None:
        """Verify ddcl_batch_size=None resolves cleanly and preserves exact parity."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ds_ddcl = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=3,
                context_len=16,
                ddcl_audio_steps=4,
                batch_size=4,
            )
            mc_ddcl = config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                lstm_units=16,
                lstm_layers=1,
                lstm_dropout=0.0,
                fc_dims=(16, 16),
                fc_dropout=0.0,
                mert_dim=_SMALL_MERT_DIM,
                ddcl_mert_hidden_dim=_SMALL_DDCL_MERT_HIDDEN,
            )
            ddcl_dir = root / "ddcl_ckpt"
            trainers.train_selection(
                config.SelectionExperimentConfig(
                    dataset=ds_ddcl,
                    model=mc_ddcl,
                    run=config.SelectionRunConfig(
                        epoch=1,
                        steps_per_epoch=2,
                        eval_every_epochs=1,
                        mixed_precision=False,
                        model_output_dir=str(ddcl_dir),
                        seed=73,
                    ),
                ),
                device="cpu",
                precision="fp32",
            )
            ddcl_model, ddcl_exp, _ = models.load_selection_checkpoint(
                ddcl_dir / "best.pt", device="cpu"
            )
            ddcl_model.eval()
            val_charts = datasets.load_selection_split(ddcl_exp.dataset, split="val")
            chart = val_charts[0]
            cpu_dev = torch.device("cpu")

            d_def = evaluation.predict_chart_logits(
                ddcl_model, chart, ddcl_exp, device=cpu_dev
            )
            d_b4 = evaluation.predict_chart_logits(
                ddcl_model, chart, ddcl_exp, device=cpu_dev, ddcl_batch_size=4
            )
            d_b512 = evaluation.predict_chart_logits(
                ddcl_model, chart, ddcl_exp, device=cpu_dev, ddcl_batch_size=512
            )
            np.testing.assert_allclose(d_def, d_b4, atol=1e-6)
            np.testing.assert_allclose(d_def, d_b512, atol=1e-6)

            k4_def = evaluation.predict_chart_logits_k4_tta(
                ddcl_model, chart, ddcl_exp, device=cpu_dev, keep_step0=True
            )
            k4_512 = evaluation.predict_chart_logits_k4_tta(
                ddcl_model,
                chart,
                ddcl_exp,
                device=cpu_dev,
                ddcl_batch_size=512,
                keep_step0=True,
            )
            np.testing.assert_allclose(k4_def, k4_512, atol=1e-6)

            # Verify evaluate_selection_charts forwards precision cleanly on CPU.
            rep_fp32 = evaluation.evaluate_selection_charts(
                ddcl_model, val_charts, ddcl_exp, device=cpu_dev, precision="fp32"
            )
            rep_auto = evaluation.evaluate_selection_charts(
                ddcl_model, val_charts, ddcl_exp, device=cpu_dev, precision="auto"
            )
            self.assertAlmostEqual(
                rep_fp32["micro"]["loss"], rep_auto["micro"]["loss"], places=6
            )

            # Verify CUDA default batch-size branch (1024) triggers on device.type=="cuda".
            import unittest.mock as _mock

            seen_bs: list[int] = []

            def _record_bs(ch_arg, step_idx_arg, *args, **kwargs):
                seen_bs.append(int(len(step_idx_arg)))
                raise StopIteration()

            fake_cuda = _mock.MagicMock(spec=torch.device)
            fake_cuda.type = "cuda"
            fake_chart = _mock.MagicMock()
            fake_chart.n_steps = 1200
            with (
                _mock.patch.object(
                    evaluation.runtime, "is_tpu_device", return_value=False
                ),
                _mock.patch.object(
                    evaluation, "_resolve_eval_amp_dtype", return_value=None
                ),
                _mock.patch.object(
                    datasets,
                    "build_ddcl_step_examples",
                    side_effect=_record_bs,
                ),
                self.assertRaises(StopIteration),
            ):
                evaluation.predict_chart_logits(
                    ddcl_model, fake_chart, ddcl_exp, device=fake_cuda
                )
            self.assertEqual(seen_bs, [1024])

    def test_k4_batch_mirror_exact_parity_and_k4_rdrop_training(self) -> None:
        """Verify _K4BatchMirror equivariance, k4_rdrop, val prewarm, and run knobs."""
        with self.assertRaises(ValueError):
            config.SelectionRunConfig(eval_ema_from_epoch=0)
        with self.assertRaises(ValueError):
            config.SelectionRunConfig(save_resume_every_epochs=0)
        with self.assertRaises(ValueError):
            config.SelectionRunConfig(eval_precision="fp8")

        rc_empty = config.SelectionRunConfig(eval_precision="  ")
        self.assertIsNone(rc_empty.eval_precision)
        rc = config.SelectionRunConfig(
            k4_rdrop=True,
            eval_ema_from_epoch=2,
            save_resume_every_epochs=3,
            eval_precision="AUTO",
        )
        self.assertTrue(rc.k4_rdrop)
        self.assertEqual(rc.eval_ema_from_epoch, 2)
        self.assertEqual(rc.save_resume_every_epochs, 3)
        self.assertEqual(rc.eval_precision, "auto")

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ds_cfg = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=3,
                context_len=16,
                ddcl_audio_steps=4,
                batch_size=4,
                use_motif_input=True,
                motif_version=3,
                motif_min_lag_beats=1.0,
                motif_min_sim=0.0,
                motif_top_k=4,
                motif_fallback_min_lag_beats=0.5,
                use_motif_v3_rhythm_context=True,
                use_motif_v3_prev_cont=True,
                use_hold_state_input=True,
                use_panel_recency_input=True,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
                use_future_rhythm_lookahead=True,
            )
            charts = datasets.load_selection_split(ds_cfg, split="val")
            chart = charts[0]
            mirror_helper = trainers._K4BatchMirror(ds_cfg, torch.device("cpu"))

            aux0 = datasets.build_aux_features(chart, ds_cfg, mirror_mode=0)
            self.assertIsNotNone(aux0)
            cf0, ct0, cv0 = chart.get_motif_v3_candidates(
                ds_cfg, mirror_mode=0, top_k=ds_cfg.motif_top_k
            )
            self.assertIsNotNone(cf0)
            codes0 = chart.get_mirrored_arrow_codes(0)
            prev0 = np.empty((len(codes0),), dtype=np.int64)
            prev0[0] = constants.START_TOKEN_ID
            if len(codes0) > 1:
                prev0[1:] = codes0[:-1]
            tgt0 = codes0

            for m in (1, 2, 3):
                codes_gt = chart.get_mirrored_arrow_codes(m)
                prev_gt = np.empty((len(codes_gt),), dtype=np.int64)
                prev_gt[0] = constants.START_TOKEN_ID
                if len(codes_gt) > 1:
                    prev_gt[1:] = codes_gt[:-1]
                tgt_gt = codes_gt
                prev_m = mirror_helper.tok_perms[m][
                    torch.from_numpy(prev0).unsqueeze(0)
                ].squeeze(0)
                np.testing.assert_array_equal(prev_m.numpy(), prev_gt)

                tgt_m = mirror_helper.mirror_targets(
                    torch.from_numpy(tgt0).unsqueeze(0), m
                ).squeeze(0)
                np.testing.assert_array_equal(tgt_m.numpy(), tgt_gt)

                aux_gt = datasets.build_aux_features(chart, ds_cfg, mirror_mode=m)
                aux_m = mirror_helper.mirror_aux(
                    torch.from_numpy(aux0).unsqueeze(0), m
                ).squeeze(0)
                np.testing.assert_allclose(aux_m.numpy(), aux_gt, atol=1e-6, rtol=1e-6)

                cf_gt, ct_gt, cv_gt = chart.get_motif_v3_candidates(
                    ds_cfg, mirror_mode=m, top_k=ds_cfg.motif_top_k
                )
                mir_cands = mirror_helper.mirror_motif_cands(
                    {
                        "motif_cand_feats": torch.from_numpy(cf0).unsqueeze(0),
                        "motif_cand_targets": torch.from_numpy(ct0).unsqueeze(0),
                        "motif_cand_valid": torch.from_numpy(cv0).unsqueeze(0),
                    },
                    m,
                )
                np.testing.assert_allclose(
                    mir_cands["motif_cand_feats"].squeeze(0).numpy(),
                    cf_gt,
                    atol=1e-6,
                    rtol=1e-6,
                )
                np.testing.assert_array_equal(
                    mir_cands["motif_cand_targets"].squeeze(0).numpy(), ct_gt
                )
                np.testing.assert_array_equal(
                    mir_cands["motif_cand_valid"].squeeze(0).numpy(), cv_gt
                )

                rng = np.random.default_rng(100 + m)
                orig_logits = torch.from_numpy(
                    rng.standard_normal(
                        (1, len(codes0), constants.N_ARROW_CLASSES)
                    ).astype(np.float32)
                )
                mirrored_logits = orig_logits[..., mirror_helper.cls_perms[m]]
                unmirrored = mirror_helper.unmirror_logits(mirrored_logits, m)
                np.testing.assert_allclose(
                    unmirrored.numpy(), orig_logits.numpy(), atol=1e-6
                )

            dummy_l1 = torch.randn(2, 4, constants.N_ARROW_CLASSES)
            dummy_l2 = torch.randn(2, 4, constants.N_ARROW_CLASSES)
            all_masked = torch.full((2, 4), -100, dtype=torch.long)
            self.assertEqual(
                float(
                    losses.selection_rdrop_kl(
                        dummy_l1, dummy_l2, targets=all_masked, ignore_index=-100
                    ).item()
                ),
                0.0,
            )

            t_dir = root / "teacher_base"
            trainers.train_selection(
                config.SelectionExperimentConfig(
                    dataset=dataclasses.replace(ds_cfg, use_motif_v3_prev_cont=False),
                    model=config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_DDCL,
                        lstm_units=16,
                        lstm_layers=1,
                        lstm_dropout=0.0,
                        fc_dims=(16, 16),
                        fc_dropout=0.0,
                        mert_dim=_SMALL_MERT_DIM,
                        ddcl_mert_hidden_dim=_SMALL_DDCL_MERT_HIDDEN,
                    ),
                    run=config.SelectionRunConfig(
                        epoch=1,
                        steps_per_epoch=2,
                        eval_every_epochs=1,
                        mixed_precision=False,
                        model_output_dir=str(t_dir),
                        seed=81,
                    ),
                ),
                device="cpu",
                precision="fp32",
            )
            teacher_npz = root / "teacher_k4.npz"
            cache_selection_teacher_logits.cache_selection_teacher_logits(
                [t_dir / "best.pt"],
                teacher_npz,
                split="train",
                k4_tta=False,
                device="cpu",
                use_amp=False,
            )

            import unittest.mock as _mock

            orig_eval = evaluation.evaluate_selection_charts
            orig_eval_ema = evaluation.evaluate_selection_charts_with_ema
            orig_prewarm = datasets.precompute_selection_aux

            for m_name, ds_cur, mc_cur in (
                (
                    "ddcl_k4_rdrop",
                    dataclasses.replace(ds_cfg, use_motif_v3_prev_cont=False),
                    config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_DDCL,
                        lstm_units=16,
                        lstm_layers=1,
                        lstm_dropout=0.2,
                        fc_dims=(16, 16),
                        fc_dropout=0.2,
                        mert_dim=_SMALL_MERT_DIM,
                        ddcl_mert_hidden_dim=_SMALL_DDCL_MERT_HIDDEN,
                        use_motif_v3_attention=True,
                        use_motif_v3_pointer_copy=True,
                        motif_v3_dim=16,
                        use_biaudio_encoder=True,
                        biaudio_layers=1,
                    ),
                ),
                (
                    "itgpt_k4_rdrop",
                    ds_cfg,
                    config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_ITGPT,
                        d_model=16,
                        n_heads=2,
                        n_audio_layers=1,
                        n_pre_cross_layers=1,
                        n_cross_layers=1,
                        n_post_cross_layers=1,
                        dropout_rate=0.2,
                        audio_dropout=0.1,
                        use_rvq=False,
                        use_abs_pos=False,
                        use_aligned_audio_fusion=True,
                        use_factored_step_input=True,
                        prophetnet_horizons=1,
                        history_dropout_max=0.0,
                        history_dropout_warmup_steps=1,
                        mert_dim=_SMALL_MERT_DIM,
                        use_motif_v3_attention=True,
                        use_motif_v3_pointer_copy=True,
                        motif_v3_dim=16,
                        use_biaudio_encoder=True,
                        biaudio_layers=1,
                    ),
                ),
            ):
                with self.subTest(model=m_name):
                    out_dir = root / m_name
                    eval_precisions: list[str | None] = []
                    prewarm_calls: list[bool] = []

                    def _count_eval(
                        *args,
                        _precs: list[str | None] = eval_precisions,
                        **kwargs,
                    ):
                        _precs.append(kwargs.get("precision"))
                        return orig_eval(*args, **kwargs)

                    def _count_eval_ema(
                        *args,
                        _precs: list[str | None] = eval_precisions,
                        **kwargs,
                    ):
                        _precs.append(kwargs.get("precision"))
                        return orig_eval_ema(*args, **kwargs)

                    def _track_prewarm(
                        charts_arg,
                        ds_arg,
                        _calls: list[bool] = prewarm_calls,
                        **kwargs,
                    ):
                        _calls.append(bool(ds_arg.mirror_augment))
                        self.assertGreater(len(charts_arg), 0)
                        ret = orig_prewarm(charts_arg, ds_arg, **kwargs)
                        self.assertGreater(len(charts_arg[0]._aux_cache), 0)
                        return ret

                    with (
                        _mock.patch.object(
                            evaluation,
                            "evaluate_selection_charts",
                            side_effect=_count_eval,
                        ),
                        _mock.patch.object(
                            evaluation,
                            "evaluate_selection_charts_with_ema",
                            side_effect=_count_eval_ema,
                        ),
                        _mock.patch.object(
                            datasets,
                            "precompute_selection_aux",
                            side_effect=_track_prewarm,
                        ),
                    ):
                        summary = trainers.train_selection(
                            config.SelectionExperimentConfig(
                                dataset=ds_cur,
                                model=mc_cur,
                                run=config.SelectionRunConfig(
                                    epoch=2,
                                    steps_per_epoch=2,
                                    eval_every_epochs=1,
                                    mixed_precision=False,
                                    eval_precision="auto",
                                    rdrop_kl_weight=0.5,
                                    k4_rdrop=True,
                                    kd_teacher_logits_path=str(teacher_npz),
                                    kd_kl_weight=0.5,
                                    ema_decay=0.9,
                                    eval_ema_from_epoch=2,
                                    save_resume_every_epochs=3,
                                    model_output_dir=str(out_dir),
                                    seed=83,
                                ),
                            ),
                            device="cpu",
                            precision="fp32",
                        )

                    self.assertEqual(len(prewarm_calls), 2)
                    self.assertFalse(prewarm_calls[1])
                    self.assertEqual(eval_precisions, ["auto", "auto"])
                    self.assertTrue(np.isfinite(summary["best_val_loss"]))
                    self.assertTrue(np.isfinite(summary["best_ema_val_loss"]))
                    self.assertTrue((out_dir / "best_ema.pt").exists())
                    self.assertTrue((out_dir / "resume_state.pt").exists())


if __name__ == "__main__":
    unittest.main()
