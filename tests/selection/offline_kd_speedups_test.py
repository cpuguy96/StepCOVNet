from __future__ import annotations

import dataclasses
import json
import pathlib
import tempfile
import unittest

import numpy as np
import torch

from scripts import cache_selection_teacher_logits, eval_selection_ensemble
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.ddcl import slots as ddcl_slots
from stepcovnet.selection import (
    config,
    constants,
    datasets,
    evaluation,
    hold_state,
    losses,
    models,
    motif,
    trainers,
)
from stepcovnet.selection import (
    eval as selection_eval,
)
from tests.selection._selection_test_helpers import (
    _SMALL_DDCL_MERT_HIDDEN,
    _SMALL_MERT_DIM,
    _arrow_code,
    _write_synthetic_selection_dataset,
)


class OfflineKdAndSpeedupsTest(unittest.TestCase):
    def test_kd_run_config_defaults_validation_and_roundtrip(self) -> None:
        default_run = config.SelectionRunConfig()
        self.assertEqual(default_run.kd_teacher_logits_path, "")
        self.assertEqual(default_run.kd_kl_weight, 0.0)
        self.assertEqual(default_run.kd_temperature, 1.5)

        with self.assertRaises(ValueError):
            config.SelectionRunConfig(kd_kl_weight=-0.1)
        with self.assertRaises(ValueError):
            config.SelectionRunConfig(kd_temperature=0.0)
        with self.assertRaises(ValueError):
            config.SelectionRunConfig(kd_temperature=-1.0)

        custom = config.SelectionRunConfig(
            kd_teacher_logits_path="models/kd/teacher.npz",
            kd_kl_weight=0.5,
            kd_temperature=2.0,
        )
        reloaded = config.SelectionRunConfig.from_dict(custom.as_dict())
        self.assertEqual(reloaded.as_dict(), custom.as_dict())

    def test_kd_kl_loss_temperature_scaling_and_padding_mask(self) -> None:
        torch.manual_seed(0)
        logits = torch.randn(2, 6, constants.N_ARROW_CLASSES, requires_grad=True)
        teacher_probs = torch.softmax(
            torch.randn(2, 6, constants.N_ARROW_CLASSES), dim=-1
        )
        targets = torch.randint(0, constants.N_ARROW_CLASSES, (2, 6))
        targets[:, 4:] = -100  # pad last two steps
        teacher_probs[:, 4:, :] = 0.0

        # Exact zero KL when student logits match teacher distribution.
        exact_logits = torch.log(teacher_probs[:, :4, :].clamp(min=1e-12))
        zero_kl = losses.selection_kd_kl(
            exact_logits, teacher_probs[:, :4, :], targets[:, :4], temperature=1.5
        )
        self.assertAlmostEqual(float(zero_kl.item()), 0.0, places=5)

        loss_a = losses.selection_kd_kl(logits, teacher_probs, targets, temperature=1.5)
        loss_a.backward()
        assert logits.grad is not None
        grad_valid = logits.grad[:, :4, :].clone()
        grad_pad = logits.grad[:, 4:, :].clone()
        torch.testing.assert_close(
            grad_pad, torch.zeros_like(grad_pad), atol=0.0, rtol=0.0
        )

        # Mutating padded logits and padded teacher probs must NOT alter loss or valid grads.
        logits_mut = logits.detach().clone()
        logits_mut[:, 4:, :] += 25.0
        logits_mut.requires_grad_(True)
        teacher_mut = teacher_probs.clone()
        teacher_mut[:, 4:, :] = 1.0 / float(constants.N_ARROW_CLASSES)
        loss_b = losses.selection_kd_kl(
            logits_mut, teacher_mut, targets, temperature=1.5
        )
        loss_b.backward()
        assert logits_mut.grad is not None
        torch.testing.assert_close(
            loss_a.detach(), loss_b.detach(), atol=1e-7, rtol=1e-7
        )
        torch.testing.assert_close(
            logits_mut.grad[:, :4, :], grad_valid, atol=1e-7, rtol=1e-7
        )

        # Missing-chart rows (all-zero teacher_probs) produce zero loss without NaN.
        zero_teacher = torch.zeros_like(teacher_probs)
        loss_missing = losses.selection_kd_kl(
            logits.detach(), zero_teacher, targets, temperature=1.5
        )
        self.assertEqual(float(loss_missing.item()), 0.0)

        # Verify T^2 scaling matches manual KL(p_T || q_T) * T^2.
        t_val = 2.0
        z_valid = logits.detach()[:, :4, :]
        p_valid = teacher_probs[:, :4, :]
        p_t = p_valid.pow(1.0 / t_val)
        p_t = p_t / p_t.sum(dim=-1, keepdim=True)
        log_q_t = torch.log_softmax(z_valid / t_val, dim=-1)
        expected = (
            torch.sum(p_t * (torch.log(p_t.clamp(min=1e-12)) - log_q_t), dim=-1)
            * (t_val * t_val)
        ).mean()
        actual = losses.selection_kd_kl(
            z_valid, p_valid, targets[:, :4], temperature=t_val
        )
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)

    def test_mirror_class_distribution_and_batch_kd_equivariance(self) -> None:
        rng = np.random.default_rng(11)
        probs = rng.dirichlet(
            np.ones(constants.N_ARROW_CLASSES, dtype=np.float64), size=8
        )
        probs = probs.astype(np.float32)

        # Strict elementwise equivariance across all 4 mirror modes and all 256 classes.
        for mode in constants.MIRROR_MODES:
            mirrored = hold_state.mirror_class_distribution(probs, mode)
            for c in range(constants.N_ARROW_CLASSES):
                c_m = int(constants.MIRROR_TABLES[mode, c])
                np.testing.assert_allclose(mirrored[:, c_m], probs[:, c], atol=1e-7)

        # Batch-level equivariance through compact top-K teacher bundle & mirror_augment.
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(root, with_mel=False)
            ds_base = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="none",
                context_len=32,  # > 24 steps so padded tail is also verified
                batch_size=2,
                mirror_augment=True,
            )
            train_charts = datasets.load_selection_split(ds_base, split="train")
            chart = train_charts[0]
            n = chart.n_steps
            secondary = (chart.arrow_codes + 17) % constants.N_ARROW_CLASSES
            top_idx = np.zeros((n, 4), dtype=np.uint8)
            top_probs = np.zeros((n, 4), dtype=np.float16)
            top_idx[:, 0] = chart.arrow_codes.astype(np.uint8)
            top_idx[:, 1] = secondary.astype(np.uint8)
            top_idx[:, 2] = ((chart.arrow_codes + 31) % 256).astype(np.uint8)
            top_idx[:, 3] = ((chart.arrow_codes + 53) % 256).astype(np.uint8)
            top_probs[:, 0] = np.float16(0.80)
            top_probs[:, 1] = np.float16(0.12)
            top_probs[:, 2] = np.float16(0.05)
            top_probs[:, 3] = np.float16(0.02)

            bundle = datasets.TeacherKdBundle(
                charts={
                    (
                        chart.song_key,
                        chart.difficulty,
                    ): datasets.TeacherChartDistribution(
                        n_steps=n, probs=top_probs, top_k_indices=top_idx
                    )
                },
                top_k=4,
            )

            for mode in constants.MIRROR_MODES:
                ds_m = dataclasses.replace(ds_base, mirror_modes=(mode,))
                batch_seq = datasets.sample_sequence_batch(
                    train_charts,
                    ds_m,
                    np.random.default_rng(42),
                    teacher_bundle=bundle,
                )
                tp = batch_seq["teacher_probs"]
                tgt = batch_seq["targets"]
                self.assertEqual(tp.shape, (2, 32, constants.N_ARROW_CLASSES))
                # Valid positions 0..n-1 must peak at mirrored target and secondary class.
                for step_i in range(n):
                    self.assertAlmostEqual(
                        float(tp[0, step_i, int(tgt[0, step_i])]), 0.80, places=2
                    )
                    sec_m = int(constants.MIRROR_TABLES[mode, int(secondary[step_i])])
                    self.assertAlmostEqual(float(tp[0, step_i, sec_m]), 0.12, places=2)
                    self.assertAlmostEqual(float(tp[0, step_i].sum()), 1.0, places=4)
                # Padded positions n..31 must remain zero.
                np.testing.assert_array_equal(tp[:, n:, :], 0.0)

                # DDCL step batch must also permute teacher_probs identically.
                ddcl_ex = datasets.build_ddcl_step_examples(
                    chart,
                    np.arange(n, dtype=np.int64),
                    ds_m,
                    mirror_mode=mode,
                    teacher_bundle=bundle,
                )
                for step_i in range(n):
                    self.assertAlmostEqual(
                        float(
                            ddcl_ex["teacher_probs"][
                                step_i, int(ddcl_ex["targets"][step_i])
                            ]
                        ),
                        0.80,
                        places=2,
                    )

    def test_cache_selection_teacher_logits_k4_tta_and_kd_training_e2e(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=True, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            # Train two diverse teachers (DDCL + ITGPT) on synthetic dataset.
            ddcl_dir = root / "teacher_ddcl"
            itgpt_dir = root / "teacher_itgpt"
            exp_ddcl = config.SelectionExperimentConfig(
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
                    model_type=constants.MODEL_TYPE_DDCL,
                    lstm_units=16,
                    lstm_layers=1,
                    convlstm_filters=(4, 8),
                    fc_dims=(32, 16),
                    fc_dropout=0.0,
                    lstm_dropout=0.0,
                    mert_dim=_SMALL_MERT_DIM,
                    ddcl_mert_hidden_dim=_SMALL_DDCL_MERT_HIDDEN,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    model_output_dir=str(ddcl_dir),
                ),
            )
            exp_itgpt = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(idx_path),
                    data_root=str(root),
                    audio_feature_type="mert",
                    audio_radius=3,
                    context_len=16,
                    batch_size=2,
                    use_motif_input=True,
                    motif_version=2,
                    motif_min_sim=0.5,
                    motif_top_k=3,
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_ITGPT,
                    d_model=16,
                    n_heads=2,
                    n_audio_layers=1,
                    n_pre_cross_layers=1,
                    n_cross_layers=1,
                    n_post_cross_layers=1,
                    dropout_rate=0.0,
                    use_rvq=False,
                    use_aligned_audio_fusion=True,
                    use_factored_step_input=True,
                    prophetnet_horizons=1,
                    history_dropout_max=0.0,
                    mert_dim=_SMALL_MERT_DIM,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    model_output_dir=str(itgpt_dir),
                ),
            )
            ddcl_dir.mkdir(parents=True, exist_ok=True)
            itgpt_dir.mkdir(parents=True, exist_ok=True)
            torch.manual_seed(21)
            models.save_selection_checkpoint(
                models.build_selection_model(exp_ddcl), exp_ddcl, ddcl_dir / "best.pt"
            )
            torch.manual_seed(22)
            models.save_selection_checkpoint(
                models.build_selection_model(exp_itgpt),
                exp_itgpt,
                itgpt_dir / "best.pt",
            )

            # Verify K4-TTA is invariant to mirroring the input chart itself!
            mdl_t, exp_t, _ = models.load_selection_checkpoint(
                itgpt_dir / "best.pt", device="cpu"
            )
            tr_charts = datasets.load_selection_split(exp_t.dataset, split="train")
            ch0 = tr_charts[0]
            k4_orig = evaluation.predict_chart_logits_k4_tta(
                mdl_t, ch0, exp_t, device=torch.device("cpu")
            )
            ch0_lr = dataclasses.replace(
                ch0,
                arrow_codes=hold_state.mirror_arrow_codes(ch0.arrow_codes, 1),
                hold_states=hold_state.mirror_panel_features(ch0.hold_states, 1),
                panel_recency=(
                    hold_state.mirror_panel_features(ch0.panel_recency, 1)
                    if ch0.panel_recency is not None
                    else None
                ),
            )
            k4_lr = evaluation.predict_chart_logits_k4_tta(
                mdl_t, ch0_lr, exp_t, device=torch.device("cpu")
            )
            k4_lr_unmirrored = hold_state.mirror_class_distribution(k4_lr, 1)
            np.testing.assert_allclose(k4_orig, k4_lr_unmirrored, atol=1e-4)

            # Cache multi-teacher K4-TTA bundle in both .npz (top-K=16) and .pt (full 256).
            npz_path = root / "teacher_k4_top16.npz"
            pt_path = root / "teacher_k4_full.pt"
            npz_json = root / "cache_report.json"
            rc = cache_selection_teacher_logits.main(
                [
                    "--checkpoints",
                    str(ddcl_dir / "best.pt"),
                    str(itgpt_dir / "best.pt"),
                    "--weights",
                    "0.4",
                    "0.6",
                    "--k4_tta",
                    "--split",
                    "train",
                    "--top_k",
                    "16",
                    "--device",
                    "cpu",
                    "--output",
                    str(npz_path),
                    "--output_json",
                    str(npz_json),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(npz_path.is_file())
            self.assertTrue(npz_json.is_file())
            rep_npz = json.loads(npz_json.read_text(encoding="utf-8"))
            self.assertTrue(rep_npz["k4_tta"])
            self.assertEqual(rep_npz["top_k"], 16)
            self.assertEqual(rep_npz["n_charts"], 1)

            rep_pt = cache_selection_teacher_logits.cache_selection_teacher_logits(
                [ddcl_dir / "best.pt", itgpt_dir / "best.pt"],
                pt_path,
                weights=[0.4, 0.6],
                k4_tta=True,
                split="train",
                top_k=constants.N_ARROW_CLASSES,
                device="cpu",
            )
            self.assertEqual(rep_pt["top_k"], constants.N_ARROW_CLASSES)
            bundle_npz = datasets.load_teacher_kd_bundle(npz_path)
            bundle_pt = datasets.load_teacher_kd_bundle(pt_path)
            self.assertEqual(bundle_npz.top_k, 16)
            self.assertEqual(bundle_pt.top_k, 256)
            self.assertTrue(bundle_npz.k4_tta)
            self.assertIsNotNone(bundle_npz.get(ch0.song_key, ch0.difficulty))
            self.assertIsNotNone(bundle_pt.get(ch0.song_key, ch0.difficulty))

            # Train student ITGPT (from .npz top-K) and DDCL (from .pt full) with KD!
            stu_itgpt_dir = root / "student_itgpt_kd"
            stu_itgpt = config.SelectionExperimentConfig.from_dict(exp_itgpt.as_dict())
            stu_itgpt.run = config.SelectionRunConfig(
                epoch=1,
                steps_per_epoch=2,
                eval_every_epochs=1,
                mixed_precision=False,
                kd_teacher_logits_path=str(npz_path),
                kd_kl_weight=0.5,
                kd_temperature=1.5,
                model_output_dir=str(stu_itgpt_dir),
            )
            sum_it = trainers.train_selection(stu_itgpt, device="cpu", precision="fp32")
            self.assertTrue(np.isfinite(sum_it["best_val_loss"]))

            stu_ddcl_dir = root / "student_ddcl_kd"
            stu_ddcl = config.SelectionExperimentConfig.from_dict(exp_ddcl.as_dict())
            stu_ddcl.run = config.SelectionRunConfig(
                epoch=1,
                steps_per_epoch=2,
                eval_every_epochs=1,
                mixed_precision=False,
                kd_teacher_logits_path=str(pt_path),
                kd_kl_weight=0.5,
                kd_temperature=1.5,
                model_output_dir=str(stu_ddcl_dir),
            )
            sum_ddcl = trainers.train_selection(
                stu_ddcl, device="cpu", precision="fp32"
            )
            self.assertTrue(np.isfinite(sum_ddcl["best_val_loss"]))

            # Missing teacher path when kd_kl_weight > 0 raises ValueError.
            bad_exp = config.SelectionExperimentConfig.from_dict(exp_ddcl.as_dict())
            bad_exp.run = config.SelectionRunConfig(
                epoch=1,
                steps_per_epoch=1,
                mixed_precision=False,
                kd_kl_weight=0.2,
                kd_teacher_logits_path="",
                model_output_dir=str(root / "bad_kd"),
            )
            with self.assertRaises(ValueError):
                trainers.train_selection(bad_exp, device="cpu", precision="fp32")

    def test_vectorized_hold_recency_beats_and_motif_match_scalar_within_1e6(
        self,
    ) -> None:
        rng = np.random.default_rng(99)
        for n_steps in (0, 1, 25, 180):
            codes = rng.integers(
                0, constants.N_ARROW_CLASSES, size=n_steps, dtype=np.int64
            )
            if n_steps > 5:
                # Include out-of-range tokens and explicit hold start/release pairs.
                codes[0] = _arrow_code("2000")
                codes[2] = _arrow_code("3000")
                codes[3] = constants.START_TOKEN_ID
            beats = np.cumsum(rng.choice([0.25, 0.5, 0.75, 1.0], size=n_steps))

            # Scalar reference hold_state and panel_recency
            ref_hs = np.zeros((n_steps, constants.N_PANELS), dtype=np.float32)
            holding = np.zeros((constants.N_PANELS,), dtype=np.float32)
            ref_pr = np.ones((n_steps, constants.N_PANELS), dtype=np.float32)
            last_b = np.zeros((constants.N_PANELS,), dtype=np.float64)
            has_b = np.zeros((constants.N_PANELS,), dtype=bool)
            for t in range(n_steps):
                ref_hs[t] = holding
                ref_pr[t] = hold_state.panel_recency_features(
                    last_b, has_b, float(beats[t])
                )
                holding = hold_state.update_hold_state(holding, int(codes[t]))
                last_b, has_b = hold_state.update_panel_recency_state(
                    last_b, has_b, int(codes[t]), float(beats[t])
                )

            fast_hs = hold_state.compute_causal_hold_states(codes)
            fast_pr = hold_state.compute_causal_panel_recency(codes, beats)
            np.testing.assert_allclose(fast_hs, ref_hs, atol=1e-6)
            np.testing.assert_allclose(fast_pr, ref_pr, atol=1e-6)

        # Multi-segment BPM _compute_chart_beats parity
        segs = [
            prep_models.BpmSegment(start_beat=0.0, bpm=120.0),
            prep_models.BpmSegment(start_beat=8.0, bpm=180.0),
            prep_models.BpmSegment(start_beat=20.0, bpm=96.0),
        ]
        times = np.linspace(-0.2, 25.0, 120)
        ref_beats = np.asarray(
            [ddcl_slots.time_to_beat(float(t), 0.15, segs) for t in times],
            dtype=np.float64,
        )
        fast_beats = datasets._compute_chart_beats(times, 0.15, segs)
        np.testing.assert_allclose(fast_beats, ref_beats, atol=1e-9)

        # Motif v1 & v2 vectorized sequence vs scalar motif_features_for_step across repeating MERT
        n = 160
        m_codes = rng.integers(0, constants.N_ARROW_CLASSES, size=n, dtype=np.int64)
        m_beats = np.arange(n, dtype=np.float64) * 0.5
        m_times = m_beats * 0.5
        bp = np.mod(m_beats, 1.0).astype(np.float32)
        dp = np.full(n, 0.5, dtype=np.float32)
        dp[0] = 0.0
        dn = np.full(n, 0.5, dtype=np.float32)
        dn[-1] = 0.0
        phrase = rng.normal(size=(400, 32)).astype(np.float16)
        mert = np.tile(phrase, (int(m_times[-1] * 100) // 400 + 2, 1))
        midx = motif.compute_causal_motif_index(
            mert,
            m_times,
            m_beats,
            bp,
            dp,
            dn,
            120.0,
            min_lag_beats=4.0,
            min_sim=0.5,
            top_k=5,
            fallback_min_lag_beats=2.0,
        )
        for ver in (1, 2):
            seq = motif.compute_motif_features_sequence(
                m_codes, midx, min_sim=0.5, version=ver
            )
            step_stack = np.stack(
                [
                    motif.motif_features_for_step(
                        t, m_codes, midx, min_sim=0.5, version=ver
                    )
                    for t in range(n)
                ],
                axis=0,
            )
            np.testing.assert_allclose(seq, step_stack, atol=1e-6)

    def test_eval_k4_tta_cli_and_grand3f_heterogeneous_caching(self) -> None:
        """Verify --k4_tta on eval CLIs and 4-model heterogeneous Grand3F caching."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ckpt_paths: list[pathlib.Path] = []
            # 1 & 2: Two DDCL-MERT models (analogous to D7-XL + D6 with different radii)
            for name, radius in (("d7", 3), ("d6", 2)):
                out_d = root / name
                exp_d = config.SelectionExperimentConfig(
                    dataset=config.SelectionDatasetConfig(
                        training_index_path=str(idx_path),
                        data_root=str(root),
                        audio_feature_type="mert",
                        audio_radius=radius,
                        context_len=16,
                        ddcl_audio_steps=4,
                        batch_size=4,
                        use_motif_input=True,
                        motif_version=2,
                        motif_min_sim=0.5,
                        motif_top_k=3,
                    ),
                    model=config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_DDCL,
                        lstm_units=16,
                        lstm_layers=1,
                        convlstm_filters=(4, 8),
                        fc_dims=(32, 16),
                        fc_dropout=0.0,
                        lstm_dropout=0.0,
                        mert_dim=_SMALL_MERT_DIM,
                        ddcl_mert_hidden_dim=_SMALL_DDCL_MERT_HIDDEN,
                    ),
                    run=config.SelectionRunConfig(
                        epoch=1,
                        steps_per_epoch=1,
                        eval_every_epochs=1,
                        mixed_precision=False,
                        model_output_dir=str(out_d),
                    ),
                )
                out_d.mkdir(parents=True, exist_ok=True)
                models.save_selection_checkpoint(
                    models.build_selection_model(exp_d), exp_d, out_d / "best.pt"
                )
                ckpt_paths.append(out_d / "best.pt")

            # 3: DDC model (analogous to C5v2)
            out_ddc = root / "c5"
            exp_ddc = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(idx_path),
                    data_root=str(root),
                    audio_feature_type="mert",
                    audio_radius=3,
                    context_len=16,
                    batch_size=2,
                    use_motif_input=True,
                    motif_version=2,
                    motif_min_sim=0.5,
                    motif_top_k=3,
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDC,
                    lstm_units=16,
                    lstm_layers=1,
                    dropout_rate=0.0,
                    use_ddc_aux_head_skip=True,
                    ddc_aux_head_skip_dim=16,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=1,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    model_output_dir=str(out_ddc),
                ),
            )
            out_ddc.mkdir(parents=True, exist_ok=True)
            models.save_selection_checkpoint(
                models.build_selection_model(exp_ddc), exp_ddc, out_ddc / "best.pt"
            )
            ckpt_paths.append(out_ddc / "best.pt")

            # 4: ITGPT model (analogous to I3)
            out_it = root / "i3"
            exp_it = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(idx_path),
                    data_root=str(root),
                    audio_feature_type="mert",
                    audio_radius=3,
                    context_len=16,
                    batch_size=2,
                    use_motif_input=True,
                    motif_version=2,
                    motif_min_sim=0.5,
                    motif_top_k=3,
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_ITGPT,
                    d_model=16,
                    n_heads=2,
                    n_audio_layers=1,
                    n_pre_cross_layers=1,
                    n_cross_layers=1,
                    n_post_cross_layers=1,
                    dropout_rate=0.0,
                    use_rvq=False,
                    use_aligned_audio_fusion=True,
                    use_factored_step_input=True,
                    prophetnet_horizons=1,
                    history_dropout_max=0.0,
                    mert_dim=_SMALL_MERT_DIM,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=1,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    model_output_dir=str(out_it),
                ),
            )
            out_it.mkdir(parents=True, exist_ok=True)
            models.save_selection_checkpoint(
                models.build_selection_model(exp_it), exp_it, out_it / "best.pt"
            )
            ckpt_paths.append(out_it / "best.pt")

            # Single-model eval CLI: default has no k4_tta, --k4_tta populates report["k4_tta"].
            eval_base_json = root / "eval_base.json"
            eval_k4_json = root / "eval_k4.json"
            self.assertEqual(
                selection_eval.main(
                    [
                        "--checkpoint",
                        str(ckpt_paths[0]),
                        "--split",
                        "val",
                        "--device",
                        "cpu",
                        "--output_json",
                        str(eval_base_json),
                    ]
                ),
                0,
            )
            rep_base = json.loads(eval_base_json.read_text(encoding="utf-8"))
            self.assertNotIn("k4_tta", rep_base)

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
                        "--output_json",
                        str(eval_k4_json),
                    ]
                ),
                0,
            )
            rep_k4 = json.loads(eval_k4_json.read_text(encoding="utf-8"))
            self.assertIn("k4_tta", rep_k4)
            self.assertEqual(rep_k4["eval"]["micro"], rep_base["eval"]["micro"])
            self.assertEqual(rep_k4["k4_tta"]["micro"]["n_steps"], 24)

            # Ensemble eval CLI: default has no k4_tta, --k4_tta populates report["k4_tta"].
            ens_base_json = root / "ens_base.json"
            ens_k4_json = root / "ens_k4.json"
            ens_args = [
                "--checkpoints",
                *[str(p) for p in ckpt_paths],
                "--weights",
                "0.35",
                "0.25",
                "0.20",
                "0.20",
                "--split",
                "val",
                "--device",
                "cpu",
                "--skip_freerun",
            ]
            self.assertEqual(
                eval_selection_ensemble.main(
                    [*ens_args, "--output_json", str(ens_base_json)]
                ),
                0,
            )
            rep_ens_base = json.loads(ens_base_json.read_text(encoding="utf-8"))
            self.assertNotIn("k4_tta", rep_ens_base)

            self.assertEqual(
                eval_selection_ensemble.main(
                    [*ens_args, "--k4_tta", "--output_json", str(ens_k4_json)]
                ),
                0,
            )
            rep_ens_k4 = json.loads(ens_k4_json.read_text(encoding="utf-8"))
            self.assertIn("k4_tta", rep_ens_k4)
            self.assertEqual(
                rep_ens_k4["model_types"],
                ["ddcl_convlstm", "ddcl_convlstm", "ddc_lstm", "itgpt_transformer"],
            )
            self.assertEqual(rep_ens_k4["k4_tta"]["micro"]["n_steps"], 24)

            # 4-model heterogeneous Grand3F caching with --k4_tta --top_k 32.
            grand_npz = root / "grand3f_k4_top32.npz"
            rc = cache_selection_teacher_logits.main(
                [
                    "--checkpoints",
                    *[str(p) for p in ckpt_paths],
                    "--weights",
                    "0.35",
                    "0.25",
                    "0.20",
                    "0.20",
                    "--k4_tta",
                    "--split",
                    "train",
                    "--top_k",
                    "32",
                    "--device",
                    "cpu",
                    "--output",
                    str(grand_npz),
                ]
            )
            self.assertEqual(rc, 0)
            bundle = datasets.load_teacher_kd_bundle(grand_npz)
            self.assertEqual(bundle.top_k, 32)
            self.assertTrue(bundle.k4_tta)
            entry = bundle.get("pack/song_train", "hard")
            assert entry is not None
            self.assertEqual(entry.n_steps, 24)
            self.assertEqual(entry.probs.shape, (24, 32))


if __name__ == "__main__":
    unittest.main()
