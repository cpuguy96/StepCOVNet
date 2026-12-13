from __future__ import annotations

import dataclasses
import pathlib
import tempfile
import unittest
import unittest.mock as _mock

import numpy as np
import torch

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]

from stepcovnet.stage2 import (
    config,
    constants,
    datasets,
    evaluation,
    losses,
    models,
    teacher_cache_cli,
    trainers,
    trainers_setup,
    trainers_step,
)
from tests.stage2.selection_test import (
    _SMALL_DDCL_MERT_HIDDEN,
    _SMALL_MERT_DIM,
    _write_synthetic_selection_dataset,
)


class TpuSpeedupPr8aTest(unittest.TestCase):
    """Tests for off-thread TPU bf16 audio cast, 2B fused R-Drop, and I8fast."""

    def test_fuse_rdrop_batch_exact_parity_across_models_and_k4(self) -> None:
        """Verify fuse_rdrop_batch=True matches False <= 1e-6 at dropout=0."""
        self.assertFalse(config.SelectionRunConfig().fuse_rdrop_batch)
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            base_ds = config.SelectionDatasetConfig(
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
                motif_dropout_prob=0.0,
                use_motif_v3_rhythm_context=True,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
                use_future_rhythm_lookahead=True,
            )

            # Build a tiny teacher bundle for KD + R-Drop / K4-RDrop parity tests.
            t_dir = root / "teacher_base"
            trainers.train_selection(
                config.SelectionExperimentConfig(
                    dataset=base_ds,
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
                        seed=10,
                    ),
                ),
                device="cpu",
                precision="fp32",
            )
            teacher_npz = root / "teacher.npz"
            teacher_cache_cli.cache_selection_teacher_logits(
                [t_dir / "best.pt"],
                teacher_npz,
                split="train",
                k4_tta=False,
                device="cpu",
                use_amp=False,
            )

            cases = [
                (
                    "itgpt_std_rdrop",
                    False,
                    dataclasses.replace(base_ds, use_motif_v3_prev_cont=True),
                    config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_ITGPT,
                        d_model=16,
                        n_heads=2,
                        n_audio_layers=1,
                        n_pre_cross_layers=1,
                        n_cross_layers=1,
                        n_post_cross_layers=1,
                        dropout_rate=0.0,
                        audio_dropout=0.0,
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
                        use_causal_song_memory=True,
                        causal_song_memory_dim=16,
                    ),
                ),
                (
                    "itgpt_k4_rdrop",
                    True,
                    dataclasses.replace(base_ds, use_motif_v3_prev_cont=True),
                    config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_ITGPT,
                        d_model=16,
                        n_heads=2,
                        n_audio_layers=1,
                        n_pre_cross_layers=1,
                        n_cross_layers=1,
                        n_post_cross_layers=1,
                        dropout_rate=0.0,
                        audio_dropout=0.0,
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
                        use_causal_song_memory=True,
                        causal_song_memory_dim=16,
                    ),
                ),
                (
                    "ddc_k4_rdrop",
                    True,
                    base_ds,
                    config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_DDC,
                        lstm_units=16,
                        lstm_layers=1,
                        dropout_rate=0.0,
                        use_motif_v3_attention=True,
                        use_motif_v3_pointer_copy=True,
                        motif_v3_dim=16,
                        use_biaudio_encoder=True,
                        biaudio_layers=1,
                        use_ddc_step_mert=True,
                        mert_dim=_SMALL_MERT_DIM,
                        ddc_step_mert_bottleneck_dim=8,
                        ddc_step_mert_dropout=0.0,
                        use_causal_song_memory=True,
                        causal_song_memory_dim=16,
                    ),
                ),
                (
                    "ddcl_k4_rdrop",
                    True,
                    base_ds,
                    config.SelectionModelConfig(
                        model_type=constants.MODEL_TYPE_DDCL,
                        lstm_units=16,
                        lstm_layers=1,
                        lstm_dropout=0.0,
                        fc_dims=(16, 16),
                        fc_dropout=0.0,
                        mert_dim=_SMALL_MERT_DIM,
                        ddcl_mert_hidden_dim=_SMALL_DDCL_MERT_HIDDEN,
                        use_ddcl_future_rhythm=True,
                        use_motif_v3_attention=True,
                        use_motif_v3_pointer_copy=True,
                        motif_v3_dim=16,
                        use_biaudio_encoder=True,
                        biaudio_layers=1,
                    ),
                ),
            ]

            for name, use_k4, ds_cur, mc_cur in cases:
                with self.subTest(case=name):
                    out_seq = root / f"{name}_seq"
                    out_fus = root / f"{name}_fused"
                    base_run: dict = {
                        "epoch": 2,
                        "steps_per_epoch": 2,
                        "eval_every_epochs": 1,
                        "mixed_precision": False,
                        "rdrop_kl_weight": 0.6,
                        "k4_rdrop": use_k4,
                        "kd_teacher_logits_path": str(teacher_npz),
                        "kd_kl_weight": 0.5,
                        "panel_aux_loss_weight": 0.15,
                        "note_kind_aux_loss_weight": 0.2,
                        "note_kind_class_weights": (1.0, 1.5, 1.5, 1.0, 1.0),
                        "seed": 55,
                    }
                    # 1. Exact <= 1e-6 forward loss + gradient parity on fused 2*B vs 2xB.
                    exp_seq = config.SelectionExperimentConfig(
                        dataset=ds_cur,
                        model=mc_cur,
                        run=config.SelectionRunConfig(
                            **base_run,
                            fuse_rdrop_batch=False,
                            model_output_dir=str(out_seq),
                        ),
                    )
                    m_a = models.build_selection_model(exp_seq)
                    m_b = models.build_selection_model(exp_seq)
                    m_b.load_state_dict(m_a.state_dict())
                    m_a.train()
                    m_b.train()

                    t_charts = datasets.load_selection_split(ds_cur, split="train")
                    t_weights = datasets.chart_sampling_weights(t_charts)
                    batch = next(
                        trainers._iter_prefetched_batches(
                            t_charts,
                            ds_cur,
                            np.random.default_rng(17),
                            t_weights,
                            steps_per_epoch=1,
                            is_ddcl=(mc_cur.model_type == constants.MODEL_TYPE_DDCL),
                            include_future_rhythm=mc_cur.use_ddcl_future_rhythm,
                            include_step_audio=(
                                mc_cur.model_type == constants.MODEL_TYPE_ITGPT
                                or mc_cur.use_ddc_step_mert
                            ),
                            pool_step_mert=(
                                mc_cur.model_type == constants.MODEL_TYPE_DDC
                                and mc_cur.use_ddc_step_mert
                            ),
                            include_motif_v3=config.uses_motif_v3(ds_cur, mc_cur),
                            motif_v3_top_k=config.effective_motif_top_k(ds_cur, mc_cur),
                            pin_memory=False,
                        )
                    )
                    prev_t = batch["prev_tokens"]
                    aux_t = batch["aux"]
                    targets_t = batch["targets"]
                    ddcl_kw = {
                        k: batch[k]
                        for k in ("past_audio", "future_audio", "future_rhythm")
                        if k in batch
                    }
                    valid_t = batch.get("valid_mask")
                    aud_t = (
                        batch["step_audio"].float() if "step_audio" in batch else None
                    )
                    cand_kw = {
                        k: batch[k]
                        for k in (
                            "motif_cand_feats",
                            "motif_cand_targets",
                            "motif_cand_valid",
                        )
                        if k in batch
                    }
                    k4_h = (
                        trainers._K4BatchMirror(ds_cur, torch.device("cpu"))
                        if use_k4
                        else None
                    )
                    m_mode = 2 if use_k4 else 0
                    prev2 = (
                        k4_h.tok_perms[m_mode][
                            prev_t.clamp(0, constants.VOCAB_SIZE - 1)
                        ]
                        if k4_h is not None
                        else prev_t
                    )
                    aux2 = k4_h.mirror_aux(aux_t, m_mode) if k4_h is not None else aux_t
                    tgt2 = (
                        k4_h.mirror_targets(targets_t, m_mode)
                        if k4_h is not None
                        else targets_t
                    )
                    cand2 = (
                        k4_h.mirror_motif_cands(cand_kw, m_mode)
                        if k4_h is not None
                        else cand_kw
                    )
                    kl_tgt = (
                        torch.where(
                            (prev_t[:, -1] == constants.START_TOKEN_ID)
                            if mc_cur.model_type == constants.MODEL_TYPE_DDCL
                            else (prev_t == constants.START_TOKEN_ID),
                            torch.full_like(targets_t, -100),
                            targets_t,
                        )
                        if k4_h is not None
                        else targets_t
                    )

                    common_kw: dict = {
                        "is_ddcl": (mc_cur.model_type == constants.MODEL_TYPE_DDCL),
                        "is_itgpt": (mc_cur.model_type == constants.MODEL_TYPE_ITGPT),
                        "ddcl_kwargs": ddcl_kw,
                        "valid_t": valid_t,
                        "aud_t": aud_t,
                        "teacher_probs_t": None,
                        "mc_cfg": mc_cur,
                        "run_cfg": exp_seq.run,
                        "global_step": 0,
                        "total_opt_steps": 4,
                    }
                    l1, loss1, _ = trainers._forward_step_loss(
                        m_a,
                        prev_t=prev_t,
                        aux_t=aux_t,
                        step_aux_t=aux_t,
                        targets_t=targets_t,
                        motif_cand_kwargs=cand_kw,
                        **common_kw,
                    )
                    l2_m, loss2, _ = trainers._forward_step_loss(
                        m_a,
                        prev_t=prev2,
                        aux_t=aux2,
                        step_aux_t=aux2,
                        targets_t=tgt2,
                        motif_cand_kwargs=cand2,
                        **common_kw,
                    )
                    l2 = (
                        k4_h.unmirror_logits(l2_m, m_mode) if k4_h is not None else l2_m
                    )
                    seq_loss = 0.5 * (loss1 + loss2) + 0.6 * losses.selection_rdrop_kl(
                        l1, l2, kl_tgt
                    )
                    seq_loss.backward()

                    b_sz = int(prev_t.shape[0])
                    l_cat, fus_base, _ = trainers._forward_step_loss(
                        m_b,
                        is_ddcl=(mc_cur.model_type == constants.MODEL_TYPE_DDCL),
                        is_itgpt=(mc_cur.model_type == constants.MODEL_TYPE_ITGPT),
                        prev_t=torch.cat([prev_t, prev2], dim=0),
                        aux_t=torch.cat([aux_t, aux2], dim=0),
                        step_aux_t=torch.cat([aux_t, aux2], dim=0),
                        targets_t=torch.cat([targets_t, tgt2], dim=0),
                        ddcl_kwargs={
                            k: torch.cat([v, v], dim=0) for k, v in ddcl_kw.items()
                        },
                        valid_t=torch.cat([valid_t, valid_t], dim=0)
                        if valid_t is not None
                        else None,
                        aud_t=torch.cat([aud_t, aud_t], dim=0)
                        if aud_t is not None
                        else None,
                        teacher_probs_t=None,
                        motif_cand_kwargs={
                            k: torch.cat([cand_kw[k], cand2[k]], dim=0) for k in cand_kw
                        },
                        mc_cfg=mc_cur,
                        run_cfg=exp_seq.run,
                        global_step=0,
                        total_opt_steps=4,
                    )
                    fl1 = l_cat[:b_sz]
                    fl2 = (
                        k4_h.unmirror_logits(l_cat[b_sz:], m_mode)
                        if k4_h is not None
                        else l_cat[b_sz:]
                    )
                    fus_loss = fus_base + 0.6 * losses.selection_rdrop_kl(
                        fl1, fl2, kl_tgt
                    )
                    fus_loss.backward()

                    torch.testing.assert_close(
                        fl1.detach(), l1.detach(), atol=1e-6, rtol=1e-6
                    )
                    torch.testing.assert_close(
                        fl2.detach(), l2.detach(), atol=1e-6, rtol=1e-6
                    )
                    torch.testing.assert_close(
                        fus_loss.detach(), seq_loss.detach(), atol=1e-6, rtol=1e-6
                    )
                    for (pn, pa), (_, pb) in zip(
                        m_a.named_parameters(), m_b.named_parameters(), strict=True
                    ):
                        if pa.grad is not None or pb.grad is not None:
                            self.assertIsNotNone(pa.grad, pn)
                            self.assertIsNotNone(pb.grad, pn)
                            torch.testing.assert_close(
                                pb.grad, pa.grad, atol=1e-6, rtol=1e-6, msg=pn
                            )

                    # 2. Full train_selection loop parity with thread-safe rdrop_rng.
                    sum_seq = trainers.train_selection(
                        exp_seq, device="cpu", precision="fp32"
                    )
                    sum_fus = trainers.train_selection(
                        config.SelectionExperimentConfig(
                            dataset=ds_cur,
                            model=mc_cur,
                            run=config.SelectionRunConfig(
                                **base_run,
                                fuse_rdrop_batch=True,
                                model_output_dir=str(out_fus),
                            ),
                        ),
                        device="cpu",
                        precision="fp32",
                    )
                    self.assertAlmostEqual(
                        sum_fus["best_val_loss"],
                        sum_seq["best_val_loss"],
                        delta=1e-5,
                    )
                    m_seq, exp_val, _ = models.load_selection_checkpoint(
                        out_seq / "last.pt", device="cpu"
                    )
                    m_fus, _, _ = models.load_selection_checkpoint(
                        out_fus / "last.pt", device="cpu"
                    )
                    val_ch = datasets.load_selection_split(
                        exp_val.dataset, split="val"
                    )[0]
                    log_seq = evaluation.predict_chart_logits(
                        m_seq, val_ch, exp_val, device=torch.device("cpu")
                    )
                    log_fus = evaluation.predict_chart_logits(
                        m_fus, val_ch, exp_val, device=torch.device("cpu")
                    )
                    np.testing.assert_allclose(log_fus, log_seq, atol=1e-4, rtol=1e-4)

    def test_tpu_bf16_audio_prefetch_and_tpu_wiring(self) -> None:
        """Verify _iter_prefetched_batches casts audio to bf16 off-thread on TPU."""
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
                batch_size=2,
            )
            charts = datasets.load_selection_split(ds_cfg, split="train")
            weights = datasets.chart_sampling_weights(charts)

            # Sequence / ITGPT step_audio -> bfloat16 in background thread.
            batches_seq = list(
                trainers._iter_prefetched_batches(
                    charts,
                    ds_cfg,
                    np.random.default_rng(7),
                    weights,
                    steps_per_epoch=2,
                    is_ddcl=False,
                    include_step_audio=True,
                    pin_memory=False,
                    prefetch_size=6,
                    tpu_bf16_audio=True,
                )
            )
            self.assertEqual(len(batches_seq), 2)
            for b in batches_seq:
                self.assertEqual(b["step_audio"].dtype, torch.bfloat16)
                self.assertEqual(b["prev_tokens"].dtype, torch.int64)
                self.assertEqual(b["aux"].dtype, torch.float32)

            # DDCL past_audio & future_audio -> bfloat16 in background thread.
            batches_ddcl = list(
                trainers._iter_prefetched_batches(
                    charts,
                    ds_cfg,
                    np.random.default_rng(7),
                    weights,
                    steps_per_epoch=2,
                    is_ddcl=True,
                    pin_memory=False,
                    prefetch_size=6,
                    tpu_bf16_audio=True,
                )
            )
            self.assertEqual(len(batches_ddcl), 2)
            for b in batches_ddcl:
                self.assertEqual(b["past_audio"].dtype, torch.bfloat16)
                self.assertEqual(b["future_audio"].dtype, torch.bfloat16)

            # Verify train_selection forwards prefetch_size=6 and tpu_bf16_audio=True on TPU.
            captured_kwargs: list[dict] = []
            orig_prefetch = trainers._iter_prefetched_batches

            def _spy_prefetch(*args, **kwargs):
                captured_kwargs.append(dict(kwargs))
                return orig_prefetch(*args, **kwargs)

            mc_cfg = config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDC,
                lstm_units=16,
                lstm_layers=1,
                dropout_rate=0.0,
                use_ddc_step_mert=True,
                mert_dim=_SMALL_MERT_DIM,
                ddc_step_mert_bottleneck_dim=8,
            )
            with (
                _mock.patch.object(
                    trainers.runtime, "is_tpu_device", return_value=True
                ),
                _mock.patch.object(
                    trainers.runtime, "resolve_amp_dtype", return_value=torch.bfloat16
                ),
                _mock.patch.object(trainers.runtime, "prepare_model_for_tpu"),
                _mock.patch.object(trainers.runtime, "synchronize"),
                _mock.patch.object(
                    trainers.runtime,
                    "optimizer_step",
                    side_effect=lambda opt, dev, **kw: opt.step(),
                ),
                _mock.patch.object(
                    trainers, "_iter_prefetched_batches", side_effect=_spy_prefetch
                ),
                _mock.patch.object(
                    evaluation,
                    "evaluate_selection_charts",
                    return_value={
                        "micro": {
                            "loss": 2.0,
                            "ppl": 7.389,
                            "top1_acc": 0.5,
                            "top2_acc": 0.5,
                            "hold_acc": 0.5,
                            "step_acc": 0.5,
                        },
                        "macro": {"top1_acc": 0.5},
                    },
                ),
            ):
                trainers.train_selection(
                    config.SelectionExperimentConfig(
                        dataset=ds_cfg,
                        model=mc_cfg,
                        run=config.SelectionRunConfig(
                            epoch=1,
                            steps_per_epoch=1,
                            eval_every_epochs=1,
                            mixed_precision=True,
                            model_output_dir=str(root / "tpu_mock"),
                            seed=13,
                        ),
                    ),
                    device="cpu",
                )
            self.assertEqual(len(captured_kwargs), 1)
            self.assertEqual(captured_kwargs[0]["prefetch_size"], 6)
            self.assertTrue(captured_kwargs[0]["tpu_bf16_audio"])

    def test_i8fast_configs_valid_and_build_models(self) -> None:
        """Verify I8fast bs32 and bs24 configs parse and build cleanly."""
        cfg_dir = _REPO_ROOT / "configs" / "archive" / "stage2"
        for stem, bs, spe in (
            (
                "itgpt_mert_allpad_large_ctx256_motifv3plus_futrhythm_causalmem_biaudio_k4rdrop_ema_kdv3_bs32_cos30",
                32,
                90,
            ),
            (
                "itgpt_mert_allpad_large_ctx256_motifv3plus_futrhythm_causalmem_biaudio_k4rdrop_ema_kdv3_bs24_cos30",
                24,
                120,
            ),
        ):
            with self.subTest(stem=stem):
                exp = config.SelectionExperimentConfig.from_json(
                    cfg_dir / f"{stem}.json"
                )
                self.assertEqual(exp.dataset.batch_size, bs)
                self.assertEqual(exp.run.steps_per_epoch, spe)
                self.assertEqual(exp.run.epoch, 30)
                self.assertTrue(exp.run.k4_rdrop)
                self.assertTrue(exp.run.fuse_rdrop_batch)
                self.assertEqual(exp.run.early_stopping_patience, 5)
                self.assertEqual(exp.run.early_stopping_min_epochs, 12)
                self.assertEqual(exp.run.eval_ema_from_epoch, 6)
                self.assertEqual(exp.run.save_resume_every_epochs, 6)
                m = models.build_selection_model(exp)
                self.assertEqual(sum(p.numel() for p in m.parameters()), 26212416)
                for suf in ("_eval_final_pad", "_eval_fraxtil"):
                    ev = config.SelectionExperimentConfig.from_json(
                        cfg_dir / f"{stem}{suf}.json"
                    )
                    self.assertFalse(ev.dataset.mirror_augment)
                    self.assertEqual(ev.run.kd_kl_weight, 0.0)

    def test_selection_tpu_step_uses_compiled_clip_and_eager_opt(self) -> None:
        """Verify Stage-2 TPU path calls runtime.clip_grad_norm and compile_tpu=False."""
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
                batch_size=2,
            )
            mc_cfg = config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDC,
                lstm_units=16,
                lstm_layers=1,
                dropout_rate=0.0,
                use_ddc_step_mert=True,
                mert_dim=_SMALL_MERT_DIM,
                ddc_step_mert_bottleneck_dim=8,
            )
            captured_opt_kwargs: list[dict] = []

            def _spy_opt(opt, dev, **kw):
                captured_opt_kwargs.append(dict(kw))
                opt.step()

            with (
                _mock.patch.object(
                    trainers.runtime, "is_tpu_device", return_value=True
                ),
                _mock.patch.object(
                    trainers.runtime, "resolve_amp_dtype", return_value=torch.bfloat16
                ),
                _mock.patch.object(trainers.runtime, "prepare_model_for_tpu"),
                _mock.patch.object(trainers.runtime, "synchronize"),
                _mock.patch.object(
                    trainers.runtime,
                    "clip_grad_norm",
                    wraps=trainers.runtime.clip_grad_norm,
                ) as spy_clip,
                _mock.patch.object(
                    trainers.runtime, "optimizer_step", side_effect=_spy_opt
                ) as spy_opt,
                _mock.patch.object(
                    evaluation,
                    "evaluate_selection_charts",
                    return_value={
                        "micro": {
                            "loss": 2.0,
                            "ppl": 7.389,
                            "top1_acc": 0.5,
                            "top2_acc": 0.5,
                            "hold_acc": 0.5,
                            "step_acc": 0.5,
                        },
                        "macro": {"top1_acc": 0.5},
                    },
                ),
            ):
                trainers.train_selection(
                    config.SelectionExperimentConfig(
                        dataset=ds_cfg,
                        model=mc_cfg,
                        run=config.SelectionRunConfig(
                            epoch=1,
                            steps_per_epoch=2,
                            eval_every_epochs=1,
                            clipnorm=1.5,
                            mixed_precision=True,
                            model_output_dir=str(root / "tpu_step_mock"),
                            seed=17,
                        ),
                    ),
                    device="cpu",
                )
            self.assertEqual(spy_clip.call_count, 2)
            for call in spy_clip.call_args_list:
                self.assertEqual(call.args[1], 1.5)
            self.assertEqual(spy_opt.call_count, 2)
            for kw in captured_opt_kwargs:
                self.assertFalse(kw["compile_tpu"])

    def test_fused_rdrop_loss_tail_exact_parity(self) -> None:
        """Verify compute_fused_rdrop_loss_tail matches two-pass tail <= 1e-5."""
        torch.manual_seed(77)
        b_sz, seq_len, n_cls = 4, 12, constants.N_ARROW_CLASSES
        logits_base = torch.randn(2 * b_sz, seq_len, n_cls)
        targets_cat = torch.randint(0, n_cls, (2 * b_sz, seq_len))
        targets_cat[:, -2:] = -100
        kl_targets = targets_cat[:b_sz]
        teacher_probs = torch.softmax(torch.randn(2 * b_sz, seq_len, n_cls), dim=-1)
        cls_perm = torch.tensor(constants.MIRROR_TABLES[1], dtype=torch.long)

        for perm in (None, cls_perm):
            logits_ref = logits_base.clone().requires_grad_(True)
            t_ref, s0_ref = trainers_step.compute_loss_tail(
                logits_ref,
                targets_cat,
                future_logits=None,
                future_targets_t=None,
                horizon_weights=None,
                vq_loss=None,
                label_smoothing=0.0,
                polyloss_eps=0.0,
                logit_bias_t=None,
                panel_aux_w=0.15,
                note_kind_aux_w=0.2,
                note_kind_class_weights=None,
                kd_w=0.6,
                teacher_probs_t=teacher_probs,
                kd_temperature=1.0,
            )
            kl_ref = trainers_step.compute_rdrop_tail(
                logits_ref[:b_sz], logits_ref[b_sz:], kl_targets, perm, 0.5
            )
            loss_ref = t_ref + kl_ref
            loss_ref.backward()

            logits_fused = logits_base.clone().requires_grad_(True)
            loss_fused, s0_fused = trainers_step.compute_fused_rdrop_loss_tail(
                logits_fused,
                targets_cat,
                kl_targets,
                perm,
                0.5,
                future_logits=None,
                future_targets_t=None,
                horizon_weights=None,
                vq_loss=None,
                label_smoothing=0.0,
                polyloss_eps=0.0,
                logit_bias_t=None,
                panel_aux_w=0.15,
                note_kind_aux_w=0.2,
                note_kind_class_weights=None,
                kd_w=0.6,
                teacher_probs_t=teacher_probs,
                kd_temperature=1.0,
            )
            loss_fused.backward()

            self.assertLess(float((loss_ref - loss_fused).abs().item()), 1e-5)
            self.assertLess(float((s0_ref - s0_fused).abs().item()), 1e-5)
            assert logits_ref.grad is not None and logits_fused.grad is not None
            self.assertLess(
                float((logits_ref.grad - logits_fused.grad).abs().max().item()), 1e-5
            )

    def test_iter_prefetched_batches_tpu_bf16_cand_cast(self) -> None:
        """Verify iter_prefetched_batches pre-casts motif_cand_feats to bfloat16."""
        raw_batch = {
            "prev_tokens": np.zeros((2, 8), dtype=np.int64),
            "motif_cand_feats": np.ones(
                (2, 8, 4, constants.MOTIF_V3_CAND_PLUS_DIM), dtype=np.float32
            ),
            "step_audio": np.ones((2, 8, 2, 16), dtype=np.float32),
        }
        with _mock.patch.object(
            datasets, "sample_sequence_batch", return_value=raw_batch
        ):
            ds_cfg = config.SelectionDatasetConfig(
                training_index_path="unused.json",
                context_len=8,
                batch_size=2,
            )
            batches = list(
                trainers_setup.iter_prefetched_batches(
                    [],
                    ds_cfg,
                    np.random.default_rng(0),
                    np.ones((1,), dtype=np.float64),
                    steps_per_epoch=1,
                    is_ddcl=False,
                    include_motif_v3=True,
                    pin_memory=False,
                    tpu_bf16_audio=True,
                    tpu_bf16_cand=True,
                )
            )
        self.assertEqual(len(batches), 1)
        self.assertEqual(batches[0]["step_audio"].dtype, torch.bfloat16)
        self.assertEqual(batches[0]["motif_cand_feats"].dtype, torch.bfloat16)


if __name__ == "__main__":
    unittest.main()
