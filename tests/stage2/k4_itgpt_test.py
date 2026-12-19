from __future__ import annotations

import dataclasses
import pathlib
import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet import runtime
from stepcovnet.stage2 import config, constants, datasets, models, trainers
from stepcovnet.stage2.models.families import gla as gla_model
from stepcovnet.stage2.models.families import k4_itgpt_model


def _repo_root() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parents[2]


def _make_full_feature_dataset_cfg(
    **overrides: object,
) -> config.SelectionDatasetConfig:
    params: dict[str, object] = {
        "training_index_path": "unused.json",
        "audio_feature_type": constants.AUDIO_TYPE_MERT,
        "audio_radius": 2,
        "context_len": 16,
        "mirror_augment": True,
        "mirror_modes": (0,),
        "use_beat_phase": True,
        "use_hold_state_input": True,
        "use_panel_recency_input": True,
        "use_density_input": True,
        "use_difficulty_input": True,
        "use_mert_accent_input": True,
        "use_motif_input": True,
        "motif_version": 3,
        "use_motif_v3_prev_cont": True,
        "use_motif_v3_rhythm_context": True,
        "use_future_rhythm_lookahead": True,
        "use_foot_stance_input": True,
        "use_sustain_to_next_input": True,
    }
    params.update(overrides)
    return config.SelectionDatasetConfig(**params)  # type: ignore[arg-type]


class K4StreamItgptTest(unittest.TestCase):
    """Verify k4_itgpt causality, exact K4 equivariance, AMP, configs, and routing."""

    def test_k4_itgpt_causality_equivariance_rdrop_and_amp(self) -> None:
        """Verify <=1e-6 causality, <2e-5 K4 equivariance, rdrop dedup, & bf16/fp32."""
        ds_cfg = _make_full_feature_dataset_cfg(context_len=16)
        mc_384 = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_K4_ITGPT,
            d_model=384,
            n_heads=8,
            n_audio_layers=1,
            n_pre_cross_layers=2,
            n_cross_layers=1,
            n_post_cross_layers=1,
            mert_dim=16,
            use_rvq=False,
            use_aligned_audio_fusion=True,
            use_factored_step_input=True,
            use_itgpt_aux_head_skip=True,
            itgpt_aux_head_skip_dim=64,
            use_mert_attack_sustain=True,
            use_abs_pos=False,
            prophetnet_horizons=1,
            use_motif_v3_attention=True,
            use_motif_v3_pointer_copy=True,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            use_causal_song_memory=True,
            use_k4_equivariant_head=True,
        )
        m384 = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_cfg, model=mc_384, run=config.SelectionRunConfig()
            )
        )
        assert isinstance(m384, k4_itgpt_model.K4StreamItgptSelectionModel)
        self.assertEqual(m384.stream_dim, 96)
        self.assertEqual(m384.stream_heads, 4)
        self.assertEqual(m384.d_audio, 256)
        self.assertEqual(m384.audio_heads, 8)
        self.assertTrue(models.is_attention_seq_model(m384))

        torch.manual_seed(42)
        mc = dataclasses.replace(
            mc_384,
            d_model=64,
            n_heads=4,
            n_pre_cross_layers=2,
            n_cross_layers=1,
            n_post_cross_layers=1,
            prophetnet_horizons=2,
            dropout_rate=0.0,
            audio_dropout=0.0,
        )
        model = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_cfg, model=mc, run=config.SelectionRunConfig()
            )
        ).eval()
        assert isinstance(model, k4_itgpt_model.K4StreamItgptSelectionModel)
        self.assertEqual(model.stream_dim, 16)
        self.assertEqual(model.d_audio, 64)

        b, seq_len, k_cap = 2, 16, 4
        cand_dim = constants.MOTIF_V3_CAND_PLUS_DIM
        prev_tokens = torch.randint(0, constants.N_ARROW_CLASSES, (b, seq_len))
        prev_tokens[:, 0] = constants.START_TOKEN_ID
        aux = torch.randn(b, seq_len, ds_cfg.aux_dim)
        # MERT attack/sustain fast path uses 2-frame pre-pooled audio windows.
        step_audio = torch.randn(b, seq_len, 2, 16)
        cf = torch.randn(b, seq_len, k_cap, cand_dim)
        cf[..., 0] = 1.0
        base_c = torch.randint(0, constants.N_ARROW_CLASSES, (b, seq_len, k_cap))
        mir_tbl = torch.tensor(constants.MIRROR_TABLES, dtype=torch.long)
        ct = mir_tbl[:, base_c].permute(1, 2, 3, 0).contiguous()
        cv = torch.ones((b, seq_len, k_cap), dtype=torch.bool)
        vm = torch.ones((b, seq_len), dtype=torch.bool)
        vm[1, 13:] = False

        with torch.no_grad():
            out0 = model(
                prev_tokens,
                aux,
                step_audio=step_audio,
                valid_mask=vm,
                audio_valid_mask=vm,
                motif_cand_feats=cf,
                motif_cand_targets=ct,
                motif_cand_valid=cv,
            )

        # 1) Strict autoregressive causality <= 1e-6: mutate t >= 8.
        k_split = 8
        prev_mut = prev_tokens.clone()
        prev_mut[:, k_split:] = torch.randint(
            0, constants.N_ARROW_CLASSES, (b, seq_len - k_split)
        )
        step_aux_mut = aux.clone()
        non_audio_cols = [
            i for i in range(ds_cfg.aux_dim) if i not in ds_cfg.audio_aux_indices
        ]
        step_aux_mut[:, k_split:, non_audio_cols] = torch.randn(
            b, seq_len - k_split, len(non_audio_cols)
        )
        cf_mut = cf.clone()
        cf_mut[:, k_split:] = torch.randn(b, seq_len - k_split, k_cap, cand_dim)
        cf_mut[:, k_split:, :, 0] = 1.0
        ct_mut = ct.clone()
        ct_mut[:, k_split:] = ct[:, k_split:].flip(dims=(2,))
        cv_mut = cv.clone()
        cv_mut[:, k_split:, 2:] = False

        with torch.no_grad():
            out_mut = model(
                prev_mut,
                aux,
                step_aux=step_aux_mut,
                step_audio=step_audio,
                valid_mask=vm,
                audio_valid_mask=vm,
                motif_cand_feats=cf_mut,
                motif_cand_targets=ct_mut,
                motif_cand_valid=cv_mut,
            )
        causal_err = float(
            (out_mut["logits"][:, :k_split] - out0["logits"][:, :k_split])
            .abs()
            .max()
            .item()
        )
        self.assertLessEqual(causal_err, 1e-6)

        # 2) Exact K4 equivariance < 2e-5 across all m in {0, 1, 2, 3}.
        mirror = trainers._K4BatchMirror(ds_cfg, torch.device("cpu"))
        tta_accum = out0["logits"].clone() * 0.0
        for m in constants.MIRROR_MODES:
            if m == 0:
                p_m, a_m, cf_m, ct_m = prev_tokens, aux, cf, ct
                cls_perm = torch.arange(constants.N_ARROW_CLASSES, dtype=torch.long)
            else:
                p_m = mirror.tok_perms[m][prev_tokens]
                a_m = mirror.mirror_aux(aux, m)
                cands_m = mirror.mirror_motif_cands(
                    {"motif_cand_feats": cf, "motif_cand_targets": ct}, m
                )
                cf_m = cands_m["motif_cand_feats"]
                ct_m = cands_m["motif_cand_targets"]
                cls_perm = mirror.cls_perms[m]
            with torch.no_grad():
                out_m = model(
                    p_m,
                    a_m,
                    step_audio=step_audio,
                    valid_mask=vm,
                    audio_valid_mask=vm,
                    motif_cand_feats=cf_m,
                    motif_cand_targets=ct_m,
                    motif_cand_valid=cv,
                )
            unmirrored = out_m["logits"][..., cls_perm]
            err = float((unmirrored - out0["logits"]).abs().max().item())
            self.assertLess(err, 2e-5, f"K4 equivariance failed for m={m}: err={err}")
            fut_err = float(
                (out_m["future_logits"][0][..., cls_perm] - out0["future_logits"][0])
                .abs()
                .max()
                .item()
            )
            self.assertLess(fut_err, 2e-5)
            tta_accum = tta_accum + unmirrored * 0.25
        self.assertLess(float((tta_accum - out0["logits"]).abs().max().item()), 2e-5)

        # 3) rdrop_dedup_audio parity & finite bfloat16 / float32 fwd+bwd.
        dup_prev = torch.cat([prev_tokens, prev_tokens], dim=0)
        dup_aux = torch.cat([aux, aux], dim=0)
        dup_aud = torch.cat([step_audio, step_audio], dim=0)
        dup_vm = torch.cat([vm, vm], dim=0)
        dup_cf = torch.cat([cf, cf], dim=0)
        dup_ct = torch.cat([ct, ct], dim=0)
        dup_cv = torch.cat([cv, cv], dim=0)
        with torch.no_grad():
            ref_rdrop = model(
                dup_prev,
                dup_aux,
                step_audio=dup_aud,
                valid_mask=dup_vm,
                audio_valid_mask=dup_vm,
                motif_cand_feats=dup_cf,
                motif_cand_targets=dup_ct,
                motif_cand_valid=dup_cv,
                rdrop_dedup_audio=False,
            )["logits"]
            dedup_rdrop = model(
                dup_prev,
                dup_aux,
                step_audio=dup_aud,
                valid_mask=dup_vm,
                audio_valid_mask=dup_vm,
                motif_cand_feats=dup_cf,
                motif_cand_targets=dup_ct,
                motif_cand_valid=dup_cv,
                rdrop_dedup_audio=True,
            )["logits"]
        self.assertLess(float((ref_rdrop - dedup_rdrop).abs().max().item()), 1e-6)

        model.train()
        for dtype in (torch.float32, torch.bfloat16):
            model.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type="cpu", dtype=dtype, enabled=(dtype == torch.bfloat16)
            ):
                out_tr = model(
                    prev_tokens,
                    aux,
                    step_audio=step_audio,
                    valid_mask=vm,
                    audio_valid_mask=vm,
                    motif_cand_feats=cf,
                    motif_cand_targets=ct,
                    motif_cand_valid=cv,
                )
                loss = out_tr["logits"].float().square().mean() + sum(
                    fl.float().square().mean() for fl in out_tr["future_logits"]
                )
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            for name, param in model.named_parameters():
                if param.requires_grad:
                    self.assertIsNotNone(param.grad, f"missing grad for {name}")
                    assert param.grad is not None
                    self.assertTrue(torch.isfinite(param.grad).all(), name)

        # Incremental pre-encoded audio_ctx + audio_valid_mask check (T_aud > L_cur).
        model.eval()
        with torch.no_grad():
            pre_audio, _ = model.encode_audio_context(step_audio, aux, valid_mask=vm)
            pre_bi = model.encode_biaudio_context(
                aux, audio_ctx=pre_audio, valid_mask=vm
            )
            inc_out = model(
                prev_tokens[:, :6],
                aux[:, :6],
                audio_ctx=pre_audio,
                biaudio_ctx=pre_bi,
                audio_valid_mask=vm,
                return_future=False,
                motif_cand_feats=cf[:, :6],
                motif_cand_targets=ct[:, :6],
                motif_cand_valid=cv[:, :6],
            )
            self.assertLess(
                float((inc_out["logits"] - out0["logits"][:, :6]).abs().max().item()),
                1e-6,
            )

        with self.assertRaises(ValueError):
            config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_K4_ITGPT, d_model=66
            )

    def test_wave10_configs_and_6th_family_routing(self) -> None:
        """Verify Wave-10 configs validate/build and ensemble detects 6th family."""
        root = _repo_root()
        specs = (
            (
                "k4_itgpt_mert_allpad_384d_8l_ctx256_motifv3plus_futrhythm_causalmem_biaudio_rdrop05_ema_kdv5_s42_bs24_s180_cos32.json",
                constants.MODEL_TYPE_K4_ITGPT,
                256,
                24,
                180,
                32,
                False,
            ),
            (
                "k4_gla_mert_allpad_320d_9l_ctx512_motifv3plus_futrhythm_causalmem_biaudio_rdrop05_ema_kdv5_s42_bs16_s150_cos40.json",
                constants.MODEL_TYPE_K4_GLA,
                512,
                16,
                150,
                40,
                True,
            ),
        )
        for name, mtype, ctx, bs, steps, epochs, use_compile in specs:
            exp = config.SelectionExperimentConfig.from_json(
                root / "configs" / "stage2" / name
            )
            self.assertEqual(exp.model.model_type, mtype)
            self.assertEqual(exp.dataset.context_len, ctx)
            self.assertEqual(exp.dataset.batch_size, bs)
            self.assertEqual(exp.model.prophetnet_horizons, 1)
            self.assertEqual(exp.run.steps_per_epoch, steps)
            self.assertEqual(exp.run.epoch, epochs)
            self.assertTrue(exp.run.fuse_rdrop_batch)
            self.assertEqual(exp.run.compile_model, use_compile)
            self.assertEqual(pathlib.Path(exp.run.model_output_dir).name, name[:-5])
            ds_smoke = dataclasses.replace(
                exp.dataset, audio_feature_type=constants.AUDIO_TYPE_NONE
            )
            mc_smoke = dataclasses.replace(exp.model, d_model=64, n_heads=4)
            mdl = models.build_selection_model(
                config.SelectionExperimentConfig(
                    dataset=ds_smoke, model=mc_smoke, run=exp.run
                )
            )
            if mtype == constants.MODEL_TYPE_K4_ITGPT:
                assert isinstance(mdl, k4_itgpt_model.K4StreamItgptSelectionModel)
                self.assertEqual(exp.run.tpu_sync_every_steps, 6)
                self.assertTrue(exp.run.tpu_compile_step_tail)
            else:
                assert isinstance(mdl, gla_model.K4StreamGlaSelectionModel)

        from stepcovnet.stacking.ensemble import oof_router

        rng = np.random.default_rng(7)
        families = [
            constants.MODEL_TYPE_DDCL,
            constants.MODEL_TYPE_DDC,
            constants.MODEL_TYPE_ITGPT,
            constants.MODEL_TYPE_GLA,
            constants.MODEL_TYPE_K4_GLA,
            constants.MODEL_TYPE_K4_ITGPT,
        ]
        charts: list[datasets.SelectionChart] = []
        per_chart_logits: list[list[np.ndarray]] = []
        for si in range(4):
            n_steps = 8
            codes = rng.integers(0, 16, size=(n_steps,), dtype=np.int64)
            beats = np.linspace(0.0, 3.5, n_steps, dtype=np.float32)
            charts.append(
                datasets.SelectionChart(
                    song_key=f"song_{si}",
                    difficulty="hard",
                    meter=9,
                    bpm=120.0,
                    density=2.0,
                    times_sec=np.linspace(0.25, 2.0, n_steps, dtype=np.float32),
                    beats=beats,
                    arrow_codes=codes,
                    delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
                    delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
                    beat_phase=(beats % 1.0).astype(np.float32),
                    hold_states=np.zeros((n_steps, 4), dtype=np.float32),
                    audio_path="",
                )
            )
            per_chart_logits.append(
                [
                    rng.normal(size=(n_steps, constants.N_ARROW_CLASSES)).astype(
                        np.float32
                    )
                    for _ in families
                ]
            )
        report = oof_router.evaluate_oof_meta_router(
            charts,
            per_chart_logits,
            [1.0 / len(families)] * len(families),
            n_folds=2,
            model_families=families,
            hierarchical_families=True,
        )
        self.assertEqual(sorted(families), report["family_names"])
        self.assertIn(constants.MODEL_TYPE_K4_ITGPT, report["family_names"])
        self.assertEqual(len(report["family_names"]), 6)

    def test_causal_sdpa_and_tpu_attention_parity(self) -> None:
        """Verify is_causal=True matches explicit lower-triangular mask on CPU & TPU."""
        torch.manual_seed(101)
        b, h, s, d = 2, 4, 12, 16
        q = torch.randn(b, h, s, d)
        k = torch.randn(b, h, s, d)
        v = torch.randn(b, h, s, d)
        pos = torch.arange(s)
        explicit_mask = (pos[:, None] >= pos[None, :]).view(1, 1, s, s)

        ref = models._tpu_or_sdpa_attention(
            q, k, v, attn_mask=explicit_mask, dropout_p=0.0, training=False
        )
        sdpa_causal = models._tpu_or_sdpa_attention(
            q, k, v, attn_mask=None, dropout_p=0.0, training=False, is_causal=True
        )
        self.assertLess(float((sdpa_causal - ref).abs().max().item()), 1e-5)

        with mock.patch.object(
            runtime, "is_tpu_device", return_value=True, autospec=True
        ):
            tpu_explicit = models._tpu_or_sdpa_attention(
                q, k, v, attn_mask=explicit_mask, dropout_p=0.0, training=False
            )
            tpu_causal = models._tpu_or_sdpa_attention(
                q, k, v, attn_mask=None, dropout_p=0.0, training=False, is_causal=True
            )
            self.assertLess(float((tpu_causal - tpu_explicit).abs().max().item()), 1e-5)

        inv_freq = torch.ones((4,), dtype=torch.float32)
        self.assertIsNone(
            k4_itgpt_model._build_rope_cos_sin(0, inv_freq, torch.device("cpu"))
        )
        self.assertIsNone(
            k4_itgpt_model._build_rope_cos_sin(
                4, torch.empty((0,), dtype=torch.float32), torch.device("cpu")
            )
        )
        cs = k4_itgpt_model._build_rope_cos_sin(8, inv_freq, torch.device("cpu"))
        self.assertIsNotNone(cs)

    def test_k4_itgpt_unmasked_valid_mask_and_cross_kv_dedup_parity(self) -> None:
        """Verify valid_mask=None and deduped cross-attn K/V match legacy forward & grads."""
        torch.manual_seed(102)
        ds_cfg = _make_full_feature_dataset_cfg(context_len=12)
        mc = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_K4_ITGPT,
            d_model=64,
            n_heads=4,
            n_audio_layers=1,
            n_pre_cross_layers=1,
            n_cross_layers=1,
            n_post_cross_layers=1,
            mert_dim=16,
            use_rvq=False,
            use_aligned_audio_fusion=True,
            use_factored_step_input=True,
            use_itgpt_aux_head_skip=True,
            itgpt_aux_head_skip_dim=32,
            use_mert_attack_sustain=True,
            use_abs_pos=False,
            prophetnet_horizons=1,
            dropout_rate=0.0,
            audio_dropout=0.0,
            use_motif_v3_attention=True,
            use_motif_v3_pointer_copy=True,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            use_causal_song_memory=True,
            use_k4_equivariant_head=True,
        )
        model = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_cfg, model=mc, run=config.SelectionRunConfig()
            )
        ).eval()
        assert isinstance(model, k4_itgpt_model.K4StreamItgptSelectionModel)

        b, seq_len, k_cap = 4, 12, 4
        prev_tokens = torch.randint(0, constants.N_ARROW_CLASSES, (b, seq_len))
        prev_tokens[:, 0] = constants.START_TOKEN_ID
        aux_half = torch.randn(b // 2, seq_len, ds_cfg.aux_dim)
        aux = torch.cat((aux_half, aux_half), dim=0)
        aud_half = torch.randn(b // 2, seq_len, 2, 16)
        step_audio = torch.cat((aud_half, aud_half), dim=0)
        vm_ones = torch.ones((b, seq_len), dtype=torch.bool)
        cf = torch.randn(b, seq_len, k_cap, constants.MOTIF_V3_CAND_PLUS_DIM)
        ct = torch.randint(0, constants.N_ARROW_CLASSES, (b, seq_len, k_cap, 4))
        cv = torch.ones((b, seq_len, k_cap), dtype=torch.bool)

        model.zero_grad(set_to_none=True)
        out_ones = model(
            prev_tokens,
            aux,
            step_audio=step_audio,
            valid_mask=vm_ones,
            return_future=False,
            motif_cand_feats=cf,
            motif_cand_targets=ct,
            motif_cand_valid=cv,
            rdrop_dedup_audio=True,
        )
        out_ones["logits"].sum().backward()
        grads_ones = {
            n: p.grad.detach().clone()
            for n, p in model.named_parameters()
            if p.grad is not None
        }

        model.zero_grad(set_to_none=True)
        out_none = model(
            prev_tokens,
            aux,
            step_audio=step_audio,
            valid_mask=None,
            return_future=False,
            motif_cand_feats=cf,
            motif_cand_targets=ct,
            motif_cand_valid=cv,
            rdrop_dedup_audio=True,
        )
        out_none["logits"].sum().backward()
        self.assertLess(
            float((out_none["logits"] - out_ones["logits"]).abs().max().item()), 1e-5
        )
        for name, param in model.named_parameters():
            if name in grads_ones and param.grad is not None:
                diff = float((param.grad - grads_ones[name]).abs().max().item())
                self.assertLess(diff, 1e-5, f"grad mismatch for {name}: {diff}")

        # Direct _K4ItgptCrossBlock deduped (B, T, D_g) vs legacy (B*4, T, D_g) parity.
        for use_rel in (True, False):
            blk = k4_itgpt_model._K4ItgptCrossBlock(
                16, 4, dropout=0.0, use_rel_pos_bias=use_rel
            ).eval()
            q_in = torch.randn(b, seq_len, 4, 16, requires_grad=True)
            kv_half = torch.randn(b // 2, seq_len, 16)
            kv_b = torch.cat((kv_half, kv_half), dim=0)
            kv_4 = kv_b.repeat_interleave(4, dim=0)
            mm = torch.ones((b, 1, 1, seq_len), dtype=torch.bool)
            mm[1, 0, 0, -2:] = False
            mm[3, 0, 0, -2:] = False
            mm_4 = mm.repeat_interleave(4, dim=0)

            y_leg = blk(q_in, kv_4, memory_mask=mm_4)
            y_leg.sum().backward()
            assert q_in.grad is not None
            gq_leg = q_in.grad.detach().clone()
            gw_leg = blk.k_proj.weight.grad.detach().clone()  # type: ignore[union-attr]

            for dedup_rdrop in (False, True):
                q_in.grad = None
                blk.zero_grad(set_to_none=True)
                y_fast = blk(q_in, kv_b, memory_mask=mm, rdrop_dedup_audio=dedup_rdrop)
                y_fast.sum().backward()
                assert q_in.grad is not None
                self.assertLess(float((y_fast - y_leg).abs().max().item()), 1e-5)
                self.assertLess(float((q_in.grad - gq_leg).abs().max().item()), 1e-5)
                assert blk.k_proj.weight.grad is not None
                self.assertLess(
                    float((blk.k_proj.weight.grad - gw_leg).abs().max().item()), 1e-4
                )

    def test_resolve_train_valid_mask_fast_path(self) -> None:
        """Verify non-TPU all-valid batches skip valid_mask while padded & TPU keep it."""
        cpu = torch.device("cpu")
        all_true = {"valid_mask": torch.ones((2, 8), dtype=torch.bool)}
        padded = {"valid_mask": torch.ones((2, 8), dtype=torch.bool)}
        padded["valid_mask"][1, -2:] = False

        self.assertIsNone(
            trainers._resolve_train_valid_mask(
                all_true, need_valid=False, is_tpu=False, target_device=cpu
            )
        )
        self.assertIsNone(
            trainers._resolve_train_valid_mask(
                all_true, need_valid=True, is_tpu=False, target_device=cpu
            )
        )
        kept_pad = trainers._resolve_train_valid_mask(
            padded, need_valid=True, is_tpu=False, target_device=cpu
        )
        self.assertIsNotNone(kept_pad)
        kept_tpu = trainers._resolve_train_valid_mask(
            all_true, need_valid=True, is_tpu=True, target_device=cpu
        )
        self.assertIsNotNone(kept_tpu)

    def test_k4_itgpt_tpu_path_forward_and_backward_parity(self) -> None:
        """Verify TPU fast paths match CPU SDPA/eager logits and grads <= 1e-5."""
        torch.manual_seed(204)
        ds_cfg = _make_full_feature_dataset_cfg(context_len=12)
        mc = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_K4_ITGPT,
            d_model=64,
            n_heads=4,
            n_audio_layers=1,
            n_pre_cross_layers=1,
            n_cross_layers=1,
            n_post_cross_layers=1,
            mert_dim=16,
            use_rvq=False,
            use_aligned_audio_fusion=True,
            use_factored_step_input=True,
            use_itgpt_aux_head_skip=True,
            itgpt_aux_head_skip_dim=32,
            use_mert_attack_sustain=True,
            use_abs_pos=False,
            prophetnet_horizons=1,
            dropout_rate=0.0,
            audio_dropout=0.0,
            use_motif_v3_attention=True,
            use_motif_v3_pointer_copy=True,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            use_causal_song_memory=True,
            use_k4_equivariant_head=True,
        )
        model = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_cfg, model=mc, run=config.SelectionRunConfig()
            )
        ).train()
        assert isinstance(model, k4_itgpt_model.K4StreamItgptSelectionModel)

        b, seq_len, k_cap = 4, 12, 4
        prev_tokens = torch.randint(0, constants.N_ARROW_CLASSES, (b, seq_len))
        prev_tokens[:, 0] = constants.START_TOKEN_ID
        aux_half = torch.randn(b // 2, seq_len, ds_cfg.aux_dim)
        aux = torch.cat((aux_half, aux_half), dim=0)
        aud_half = torch.randn(b // 2, seq_len, 2, 16)
        step_audio = torch.cat((aud_half, aud_half), dim=0)
        valid_mask = torch.ones((b, seq_len), dtype=torch.bool)
        valid_mask[1, -2:] = False
        valid_mask[3, -2:] = False
        cf = torch.randn(b, seq_len, k_cap, constants.MOTIF_V3_CAND_PLUS_DIM)
        ct = torch.randint(0, constants.N_ARROW_CLASSES, (b, seq_len, k_cap, 4))
        cv = torch.ones((b, seq_len, k_cap), dtype=torch.bool)

        model.zero_grad(set_to_none=True)
        out_cpu = model(
            prev_tokens,
            aux,
            step_audio=step_audio,
            valid_mask=valid_mask,
            return_future=False,
            motif_cand_feats=cf,
            motif_cand_targets=ct,
            motif_cand_valid=cv,
            rdrop_dedup_audio=True,
        )
        out_cpu["logits"].mean().backward()
        grads_cpu = {
            n: p.grad.detach().clone()
            for n, p in model.named_parameters()
            if p.grad is not None
        }

        with mock.patch.object(
            runtime, "is_tpu_device", return_value=True, autospec=True
        ):
            model.zero_grad(set_to_none=True)
            out_tpu = model(
                prev_tokens,
                aux,
                step_audio=step_audio,
                valid_mask=valid_mask,
                return_future=False,
                motif_cand_feats=cf,
                motif_cand_targets=ct,
                motif_cand_valid=cv,
                rdrop_dedup_audio=True,
            )
            out_tpu["logits"].mean().backward()

        self.assertLess(
            float((out_tpu["logits"] - out_cpu["logits"]).abs().max().item()), 1e-5
        )
        for name, param in model.named_parameters():
            if name in grads_cpu and param.grad is not None:
                diff = float((param.grad - grads_cpu[name]).abs().max().item())
                self.assertLess(diff, 1e-5, f"TPU grad mismatch for {name}: {diff}")


if __name__ == "__main__":
    unittest.main()
