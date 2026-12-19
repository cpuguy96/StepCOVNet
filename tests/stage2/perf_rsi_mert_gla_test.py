from __future__ import annotations

import dataclasses
import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet.stage2 import config, constants, datasets, evaluation, models, trainers
from stepcovnet.stage2.models.families import gla as gla_model
from tests.stage2._perf_rsi_helpers import _write_tiny_mert_dataset


class PerfRsiMertGlaTest(unittest.TestCase):
    """Tests for MERT prepool GLA fp16/bf16 compile and R-Drop audio dedup parity."""

    def test_pr23_mert_attack_sustain_prepool_gla_bf16_and_compile_model(self) -> None:
        """Verify PR #23 11->2 MERT pooling parity, GLA bf16/fp16 scan, & compile_model."""
        # 1) SelectionRunConfig.compile_model round-trip and eager fallback.
        default_run = config.SelectionRunConfig()
        self.assertFalse(default_run.compile_model)
        rt_run = config.SelectionRunConfig.from_dict({"compile_model": True})
        self.assertTrue(rt_run.compile_model)
        self.assertTrue(rt_run.as_dict()["compile_model"])

        # 2) GLA chunked vs recurrent parity and finiteness in bf16 + fp16 + causality <= 1e-6.
        torch.manual_seed(23)
        gla = gla_model.ChunkedGatedLinearAttention(
            d_model=32, n_heads=4, chunk_size=8, dropout=0.0
        ).train()
        x = torch.randn(2, 19, 32, requires_grad=True)
        vm = torch.ones((2, 19), dtype=torch.bool)
        vm[1, 14:] = False

        for amp_dt in (torch.bfloat16, torch.float16):
            gla.eval()
            with torch.no_grad(), torch.autocast(device_type="cpu", dtype=amp_dt):
                y_chunk = gla(x, valid_mask=vm)
                y_rec = gla.forward_recurrent(x, valid_mask=vm)
            self.assertTrue(torch.isfinite(y_chunk).all())
            self.assertTrue(torch.isfinite(y_rec).all())
            torch.testing.assert_close(
                y_chunk.float(), y_rec.float(), atol=5e-2, rtol=5e-2
            )
            gla.train()
            x_tr = x.detach().clone().requires_grad_(True)
            with torch.autocast(device_type="cpu", dtype=amp_dt):
                loss = gla(x_tr, valid_mask=vm).float().sum()
            loss.backward()
            assert x_tr.grad is not None
            self.assertTrue(torch.isfinite(x_tr.grad).all())

        # Strict <= 1e-6 causality on GLA.
        gla.eval()
        x_mut = x.detach().clone()
        x_mut[:, 9:] = torch.randn(2, 10, 32)
        with torch.no_grad():
            y0 = gla(x, valid_mask=vm)
            ym = gla(x_mut, valid_mask=vm)
        self.assertLessEqual(float((ym[:, :9] - y0[:, :9]).abs().max().item()), 1e-6)

        # 3) Exact win_len=11 vs pre-pooled win_len=2 parity across all 3 seq families.
        ds_cfg = config.SelectionDatasetConfig(
            training_index_path="unused.json",
            audio_feature_type=constants.AUDIO_TYPE_MERT,
            audio_radius=5,
            context_len=12,
        )
        b, seq_len, mert_d = 2, 12, 16
        raw_audio = torch.randn(b, seq_len, 11, mert_d, dtype=torch.float32)
        mid = 11 // 2
        pooled_audio = torch.stack(
            [
                raw_audio[:, :, : mid + 1, :].mean(dim=2),
                raw_audio[:, :, mid:, :].mean(dim=2),
            ],
            dim=2,
        )
        prev_t = torch.randint(0, constants.N_ARROW_CLASSES, (b, seq_len))
        prev_t[:, 0] = constants.START_TOKEN_ID
        aux_t = torch.randn(b, seq_len, ds_cfg.aux_dim)

        for mtype in (
            constants.MODEL_TYPE_ITGPT,
            constants.MODEL_TYPE_GLA,
            constants.MODEL_TYPE_K4_GLA,
        ):
            torch.manual_seed(71)
            mc = config.SelectionModelConfig(
                model_type=mtype,
                d_model=64,
                n_heads=4,
                n_layers=2,
                n_pre_cross_layers=1,
                n_cross_layers=1,
                n_post_cross_layers=1,
                n_audio_layers=1,
                gla_chunk_size=8,
                gla_local_window=8,
                gla_local_every=2,
                mert_dim=mert_d,
                use_rvq=False,
                use_mert_attack_sustain=True,
                dropout_rate=0.0,
                audio_dropout=0.0,
            )
            mdl = models.build_selection_model(
                config.SelectionExperimentConfig(
                    dataset=ds_cfg, model=mc, run=default_run
                )
            ).eval()
            with torch.no_grad():
                out_raw = mdl(prev_t, aux_t, step_audio=raw_audio)["logits"]
                out_pool = mdl(prev_t, aux_t, step_audio=pooled_audio)["logits"]
            torch.testing.assert_close(out_pool, out_raw, atol=1e-5, rtol=1e-5)

            with torch.no_grad():
                out_raw_16 = mdl(prev_t, aux_t, step_audio=raw_audio.half().float())[
                    "logits"
                ]
                out_pool_16 = mdl(
                    prev_t, aux_t, step_audio=pooled_audio.half().float()
                )["logits"]
            torch.testing.assert_close(out_pool_16, out_raw_16, atol=2e-3, rtol=2e-3)

        # 4) sample_sequence_batch, eval, & train_selection compile fallback e2e check.
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_tiny_mert_dataset(root, n_steps=10, mert_dim=16)
            ds_mert = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(idx_path.parent),
                audio_feature_type=constants.AUDIO_TYPE_MERT,
                audio_radius=5,
                context_len=8,
                mirror_augment=False,
                mirror_modes=(0,),
                batch_size=2,
            )
            mc_k4 = config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_K4_GLA,
                d_model=64,
                n_heads=4,
                n_layers=2,
                n_audio_layers=1,
                gla_chunk_size=8,
                gla_local_window=8,
                gla_local_every=2,
                mert_dim=16,
                use_rvq=False,
                use_mert_attack_sustain=True,
                dropout_rate=0.0,
                audio_dropout=0.0,
            )
            tr_charts = datasets.load_selection_split(ds_mert, split="train")
            seq_batch = datasets.sample_sequence_batch(
                tr_charts,
                ds_mert,
                np.random.default_rng(7),
                pool_step_mert=True,
            )
            self.assertEqual(seq_batch["step_audio"].shape[2:], (2, 16))
            cached_as = tr_charts[0].get_step_mert_attack_sustain(radius=5)
            self.assertEqual(cached_as.shape[1:], (2, 16))

            exp = config.SelectionExperimentConfig(
                dataset=ds_mert,
                model=mc_k4,
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=1,
                    eval_every_epochs=1,
                    mixed_precision=False,
                    eval_precision="fp32",
                    compile_model=True,
                    model_output_dir=str(root / "k4_compile_fb"),
                ),
            )
            with mock.patch.object(
                trainers.runtime,
                "compile_for_device",
                side_effect=RuntimeError("mock compile fail"),
                autospec=True,
            ) as mock_comp:
                trainers.train_selection(exp, device="cpu", precision="fp32")
            self.assertTrue(mock_comp.call_args.kwargs.get("enable"))

            reloaded, _, _ = models.load_selection_checkpoint(
                root / "k4_compile_fb" / "best.pt", device="cpu"
            )
            val_charts = datasets.load_selection_split(ds_mert, split="val")
            rep_pooled = evaluation.evaluate_selection_charts(
                reloaded, val_charts, exp, device=torch.device("cpu")
            )
            with mock.patch.object(
                evaluation, "_should_pool_seq_mert", return_value=False, autospec=True
            ):
                rep_raw = evaluation.evaluate_selection_charts(
                    reloaded, val_charts, exp, device=torch.device("cpu")
                )
            self.assertAlmostEqual(
                float(rep_pooled["micro"]["loss"]),
                float(rep_raw["micro"]["loss"]),
                places=5,
            )

    def test_pr25_rdrop_dedup_audio_parity_causality_and_tpu_flags(self) -> None:
        """Verify PR #25 B->2B R-Drop audio/BiAudio dedup across ITGPT/GLA/K4-GLA."""
        ds_cfg = config.SelectionDatasetConfig(
            training_index_path="unused.json",
            audio_feature_type=constants.AUDIO_TYPE_MERT,
            audio_radius=5,
            context_len=12,
            use_hold_state_input=True,
            use_panel_recency_input=True,
            use_foot_stance_input=True,
            use_motif_input=True,
            motif_version=3,
            use_motif_v3_rhythm_context=True,
            use_sustain_to_next_input=True,
            use_future_rhythm_lookahead=True,
        )
        b, seq_len, mert_d, k_cap = 2, 12, 16, 4
        mirror = trainers._K4BatchMirror(ds_cfg, torch.device("cpu"))
        prev0 = torch.randint(0, constants.N_ARROW_CLASSES, (b, seq_len))
        prev0[:, 0] = constants.START_TOKEN_ID
        aux0 = torch.randn(b, seq_len, ds_cfg.aux_dim)
        prev1 = mirror.tok_perms[1][prev0]
        aux1 = mirror.mirror_aux(aux0, 1)
        prev_cat = torch.cat([prev0, prev1], dim=0)
        aux_cat = torch.cat([aux0, aux1], dim=0)
        vm_cat = torch.ones((2 * b, seq_len), dtype=torch.bool)
        vm_cat[1, 10:] = False
        vm_cat[3, 10:] = False
        step_aud_b = torch.randn(b, seq_len, 2, mert_d)
        step_aud_2b = torch.cat([step_aud_b, step_aud_b], dim=0)

        cf0 = torch.randn(b, seq_len, k_cap, constants.MOTIF_V3_CAND_PLUS_DIM)
        cf0[..., 0] = 1.0
        mir_tbl = torch.tensor(constants.MIRROR_TABLES, dtype=torch.long)
        base_c = torch.randint(0, constants.N_ARROW_CLASSES, (b, seq_len, k_cap))
        ct0 = mir_tbl[:, base_c].permute(1, 2, 3, 0).contiguous()
        cands1 = mirror.mirror_motif_cands(
            {"motif_cand_feats": cf0, "motif_cand_targets": ct0}, 1
        )
        cf_cat = torch.cat([cf0, cands1["motif_cand_feats"]], dim=0)
        ct_cat = torch.cat([ct0, cands1["motif_cand_targets"]], dim=0)
        cv_cat = torch.ones((2 * b, seq_len, k_cap), dtype=torch.bool)

        for mtype in (
            constants.MODEL_TYPE_ITGPT,
            constants.MODEL_TYPE_GLA,
            constants.MODEL_TYPE_K4_GLA,
        ):
            torch.manual_seed(95)
            mc = config.SelectionModelConfig(
                model_type=mtype,
                d_model=64,
                n_heads=4,
                n_layers=2,
                n_pre_cross_layers=1,
                n_cross_layers=1,
                n_post_cross_layers=1,
                n_audio_layers=1,
                gla_chunk_size=8,
                gla_local_window=8,
                gla_local_every=2,
                mert_dim=mert_d,
                use_rvq=False,
                use_mert_attack_sustain=True,
                use_biaudio_encoder=True,
                biaudio_layers=1,
                use_causal_song_memory=True,
                causal_song_memory_dim=16,
                use_motif_v3_attention=True,
                use_motif_v3_pointer_copy=True,
                motif_v3_dim=16,
                dropout_rate=0.0,
                audio_dropout=0.0,
            )
            mdl = models.build_selection_model(
                config.SelectionExperimentConfig(
                    dataset=ds_cfg, model=mc, run=config.SelectionRunConfig()
                )
            ).eval()

            with torch.no_grad():
                out_ref = mdl(
                    prev_cat,
                    aux_cat,
                    step_audio=step_aud_2b,
                    valid_mask=vm_cat,
                    motif_cand_feats=cf_cat,
                    motif_cand_targets=ct_cat,
                    motif_cand_valid=cv_cat,
                    rdrop_dedup_audio=False,
                )
                aud_call_bs: list[int] = []
                bi_call_bs: list[int] = []
                orig_aud = mdl.encode_audio_context
                orig_bi = mdl.encode_biaudio_context

                def _spy_aud(
                    sa: torch.Tensor,
                    ax: torch.Tensor,
                    _rec: list[int] = aud_call_bs,
                    _fn: object = orig_aud,
                    **kw: object,
                ) -> object:
                    _rec.append(int(sa.shape[0]))
                    return _fn(sa, ax, **kw)  # type: ignore[operator]

                def _spy_bi(
                    ax: torch.Tensor,
                    _rec: list[int] = bi_call_bs,
                    _fn: object = orig_bi,
                    **kw: object,
                ) -> object:
                    _rec.append(int(ax.shape[0]))
                    return _fn(ax, **kw)  # type: ignore[operator]

                with (
                    mock.patch.object(
                        mdl, "encode_audio_context", side_effect=_spy_aud, autospec=True
                    ),
                    mock.patch.object(
                        mdl,
                        "encode_biaudio_context",
                        side_effect=_spy_bi,
                        autospec=True,
                    ),
                ):
                    out_dedup = mdl(
                        prev_cat,
                        aux_cat,
                        step_audio=step_aud_b,
                        valid_mask=vm_cat,
                        motif_cand_feats=cf_cat,
                        motif_cand_targets=ct_cat,
                        motif_cand_valid=cv_cat,
                        rdrop_dedup_audio=True,
                    )
            self.assertEqual(aud_call_bs, [b])
            self.assertEqual(bi_call_bs, [b])
            torch.testing.assert_close(
                out_dedup["logits"], out_ref["logits"], atol=1e-5, rtol=1e-5
            )
            torch.testing.assert_close(
                out_dedup["vq_loss"], out_ref["vq_loss"], atol=1e-5, rtol=1e-5
            )

            # Causality <= 1e-6 under rdrop_dedup_audio=True.
            prev_mut = prev_cat.clone()
            prev_mut[:, 6:] = torch.randint(
                0, constants.N_ARROW_CLASSES, (2 * b, seq_len - 6)
            )
            step_aux_mut = aux_cat.clone()
            non_aud = [
                i for i in range(ds_cfg.aux_dim) if i not in ds_cfg.audio_aux_indices
            ]
            step_aux_mut[:, 6:, non_aud] = torch.randn(2 * b, seq_len - 6, len(non_aud))
            with torch.no_grad():
                out_mut = mdl(
                    prev_mut,
                    aux_cat,
                    step_aux=step_aux_mut,
                    step_audio=step_aud_b,
                    valid_mask=vm_cat,
                    motif_cand_feats=cf_cat,
                    motif_cand_targets=ct_cat,
                    motif_cand_valid=cv_cat,
                    rdrop_dedup_audio=True,
                )
            self.assertLessEqual(
                float(
                    (out_mut["logits"][:, :6] - out_dedup["logits"][:, :6])
                    .abs()
                    .max()
                    .item()
                ),
                1e-6,
            )

            # Independent decoder dropout between halves + finite encoder grads in train().
            mc_tr = dataclasses.replace(mc, dropout_rate=0.3, audio_dropout=0.3)
            mdl_tr = models.build_selection_model(
                config.SelectionExperimentConfig(
                    dataset=ds_cfg, model=mc_tr, run=config.SelectionRunConfig()
                )
            ).train()
            same_prev = torch.cat([prev0, prev0], dim=0)
            same_aux = torch.cat([aux0, aux0], dim=0)
            out_tr = mdl_tr(
                same_prev,
                same_aux,
                step_audio=step_aud_b,
                rdrop_dedup_audio=True,
            )
            self.assertGreater(
                float((out_tr["logits"][:b] - out_tr["logits"][b:]).abs().max().item()),
                1e-4,
            )
            out_tr["logits"].sum().backward()
            assert mdl_tr.audio_encoder is not None
            assert mdl_tr.biaudio_encoder is not None
            self.assertTrue(
                any(
                    p.grad is not None and torch.isfinite(p.grad).all()
                    for p in mdl_tr.audio_encoder.parameters()
                )
            )
            self.assertTrue(
                any(
                    p.grad is not None and torch.isfinite(p.grad).all()
                    for p in mdl_tr.biaudio_encoder.parameters()
                )
            )

        # E2E train_selection w/ mocked TPU + tpu_sync_every_steps=8, tpu_compile_step_tail=True, compile_model=True
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_tiny_mert_dataset(root, n_steps=10, mert_dim=16)
            ds_mert = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(idx_path.parent),
                audio_feature_type=constants.AUDIO_TYPE_MERT,
                audio_radius=5,
                context_len=8,
                mirror_augment=True,
                mirror_modes=(0,),
                batch_size=2,
            )
            for mtype, k4_rd in (
                (constants.MODEL_TYPE_K4_GLA, False),
                (constants.MODEL_TYPE_ITGPT, True),
            ):
                exp = config.SelectionExperimentConfig(
                    dataset=ds_mert,
                    model=config.SelectionModelConfig(
                        model_type=mtype,
                        d_model=64,
                        n_heads=4,
                        n_layers=2,
                        n_pre_cross_layers=1,
                        n_cross_layers=1,
                        n_post_cross_layers=1,
                        n_audio_layers=1,
                        gla_chunk_size=8,
                        gla_local_window=8,
                        gla_local_every=2,
                        mert_dim=16,
                        use_rvq=False,
                        use_mert_attack_sustain=True,
                        use_biaudio_encoder=True,
                        biaudio_layers=1,
                        dropout_rate=0.0,
                        audio_dropout=0.0,
                    ),
                    run=config.SelectionRunConfig(
                        epoch=1,
                        steps_per_epoch=2,
                        eval_every_epochs=1,
                        rdrop_kl_weight=0.5,
                        k4_rdrop=k4_rd,
                        fuse_rdrop_batch=True,
                        mixed_precision=False,
                        eval_precision="fp32",
                        tpu_sync_every_steps=8,
                        tpu_compile_step_tail=True,
                        compile_model=True,
                        model_output_dir=str(root / f"pr25_{mtype}"),
                    ),
                )
                with (
                    mock.patch.object(
                        trainers.runtime,
                        "is_tpu_device",
                        return_value=True,
                        autospec=True,
                    ),
                    mock.patch.object(trainers.runtime, "synchronize", autospec=True),
                    mock.patch.object(trainers.runtime, "mark_step", autospec=True),
                    mock.patch.object(
                        trainers.runtime,
                        "compile_for_device",
                        side_effect=lambda m, _d, **_kw: m,
                        autospec=True,
                    ),
                    mock.patch.object(
                        trainers,
                        "_compile_step_tail_fn",
                        side_effect=lambda fn, _d, **_kw: fn,
                        autospec=True,
                    ),
                ):
                    summary = trainers.train_selection(
                        exp, device="cpu", precision="fp32"
                    )
                self.assertTrue(np.isfinite(summary["best_val_loss"]))


if __name__ == "__main__":
    unittest.main()
