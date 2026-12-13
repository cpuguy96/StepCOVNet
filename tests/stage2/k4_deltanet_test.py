from __future__ import annotations

import pathlib
import tempfile
import unittest

import numpy as np
import torch

from stepcovnet.stage2 import config, constants, evaluation, models, trainers
from stepcovnet.stage2.models.families import deltanet
from stepcovnet.stage2.models.families import gla as gla_model
from tests.stage2._freerun_cache_helpers import _make_ds_cfg, _make_synthetic_chart
from tests.stage2._k4_gla_helpers import _make_full_feature_dataset_cfg


def _make_k4_deltanet_model_cfg(
    *,
    d_model: int = 64,
    n_layers: int = 6,
    gla_chunk_size: int = 16,
    gla_local_every: int = 3,
    k4_gla_cross_every: int = 3,
) -> config.SelectionModelConfig:
    return config.SelectionModelConfig(
        model_type=constants.MODEL_TYPE_K4_DELTANET,
        d_model=d_model,
        n_heads=4,
        n_layers=n_layers,
        n_audio_layers=1,
        gla_chunk_size=gla_chunk_size,
        gla_local_window=8,
        gla_local_every=gla_local_every,
        k4_gla_cross_every=k4_gla_cross_every,
        mert_dim=16,
        dropout_rate=0.0,
        audio_dropout=0.0,
        use_rvq=False,
        use_aligned_audio_fusion=True,
        use_factored_step_input=True,
        use_itgpt_aux_head_skip=True,
        itgpt_aux_head_skip_dim=32,
        use_mert_attack_sustain=True,
        use_abs_pos=False,
        prophetnet_horizons=1,
        use_motif_v3_attention=True,
        use_motif_v3_pointer_copy=True,
        use_biaudio_encoder=True,
        biaudio_layers=1,
        use_causal_song_memory=True,
        causal_song_memory_dim=32,
        use_k4_equivariant_head=True,
    )


class K4DeltaNetTest(unittest.TestCase):
    """Unit tests for k4_deltanet config, causality, K4 equivariance, and freerun."""

    def test_tpu_config_loads_validates_and_builds_deltanet_mixers(self) -> None:
        """TPU V5E1 k4_deltanet config loads cleanly and builds DeltaNet blocks."""
        repo_root = pathlib.Path(__file__).resolve().parents[2]
        cfg_path = (
            repo_root
            / "configs"
            / "selection"
            / "k4_deltanet_cross3_muq_allpad_384d_9l_ctx256_c32_local3_hdrop15_poly05_nkwt_kdv8_s42_tpu.json"
        )
        self.assertTrue(cfg_path.is_file(), f"Missing {cfg_path}")
        exp = config.SelectionExperimentConfig.from_json(cfg_path)
        self.assertEqual(exp.model.model_type, constants.MODEL_TYPE_K4_DELTANET)
        self.assertIn(exp.model.model_type, constants.EXACT_K4_MODEL_TYPES)
        self.assertIn(exp.model.model_type, evaluation.SEQ_ATTN_MODEL_TYPES)
        self.assertEqual(exp.model.d_model, 384)
        self.assertEqual(exp.model.n_layers, 9)
        self.assertEqual(exp.model.gla_local_every, 3)
        self.assertEqual(exp.model.k4_gla_cross_every, 3)
        self.assertEqual(exp.model.gla_chunk_size, 32)
        self.assertEqual(exp.dataset.context_len, 256)
        self.assertEqual(exp.dataset.batch_size, 24)
        self.assertEqual(exp.dataset.mert_file_suffix, ".muq.npy")
        self.assertEqual(exp.run.steps_per_epoch, 150)
        self.assertEqual(exp.run.eval_every_epochs, 4)
        self.assertEqual(exp.run.tpu_sync_every_steps, 6)
        self.assertTrue(exp.run.tpu_compile_step_tail)
        self.assertIn("allpad_kd_teacher_v8", exp.run.kd_teacher_logits_path)
        self.assertEqual(pathlib.Path(exp.run.model_output_dir).name, cfg_path.stem)

        # Config dict round-trip.
        roundtrip = config.SelectionExperimentConfig.from_dict(exp.as_dict())
        self.assertEqual(roundtrip.as_dict(), exp.as_dict())

        mdl = models.build_selection_model(exp)
        self.assertIsInstance(mdl, gla_model.K4StreamGlaSelectionModel)
        assert isinstance(mdl, gla_model.K4StreamGlaSelectionModel)
        self.assertTrue(mdl.use_deltanet)
        self.assertTrue(models.is_attention_seq_model(mdl))
        self.assertEqual(len(mdl.layers), 9)
        self.assertEqual(len(mdl.cross_layers), 3)
        for li, blk in enumerate(mdl.layers):
            if li % 3 == 2:
                self.assertIsInstance(blk.mixer, gla_model._LocalCausalAttention)
            else:
                self.assertIsInstance(blk.mixer, deltanet.ChunkedGatedDeltaNet)

        with self.assertRaises(ValueError):
            config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_K4_DELTANET, d_model=12
            )

    def test_k4_deltanet_equivariance_causality_and_checkpoint_roundtrip(self) -> None:
        """Verify strict causality, exact K4 equivariance, and checkpoint reload."""
        torch.manual_seed(42)
        ds_cfg = _make_full_feature_dataset_cfg(context_len=38)
        mc = _make_k4_deltanet_model_cfg(d_model=64, n_layers=6, gla_chunk_size=16)
        exp = config.SelectionExperimentConfig(
            dataset=ds_cfg, model=mc, run=config.SelectionRunConfig()
        )
        model = models.build_selection_model(exp).eval()
        assert isinstance(model, gla_model.K4StreamGlaSelectionModel)

        b, seq_len, k_cap = 2, 38, 4
        cand_dim = constants.MOTIF_V3_CAND_PLUS_DIM
        prev_tokens = torch.randint(0, constants.N_ARROW_CLASSES, (b, seq_len))
        prev_tokens[:, 0] = constants.START_TOKEN_ID
        aux = torch.randn(b, seq_len, ds_cfg.aux_dim)
        step_audio = torch.randn(b, seq_len, 2, 16)
        cf = torch.randn(b, seq_len, k_cap, cand_dim)
        cf[..., 0] = 1.0
        base_c = torch.randint(0, constants.N_ARROW_CLASSES, (b, seq_len, k_cap))
        mir_tbl = torch.tensor(constants.MIRROR_TABLES, dtype=torch.long)
        ct = mir_tbl[:, base_c].permute(1, 2, 3, 0).contiguous()
        cv = torch.ones((b, seq_len, k_cap), dtype=torch.bool)
        vm = torch.ones((b, seq_len), dtype=torch.bool)
        vm[1, 33:] = False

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

        # Strict causality: mutating steps >= k_split cannot change logits < k_split.
        k_split = 19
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

        # Exact Klein-4 equivariance across all 4 mirror modes.
        mirror = trainers._K4BatchMirror(ds_cfg, torch.device("cpu"))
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

        # Checkpoint save/load round-trip preserves exact weights and logits.
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = pathlib.Path(tmp) / "k4_deltanet.pt"
            models.save_selection_checkpoint(model, exp, ckpt, extra={"epoch": 1})
            reloaded, reloaded_exp, _ = models.load_selection_checkpoint(
                ckpt, device="cpu"
            )
            self.assertEqual(reloaded_exp.as_dict(), exp.as_dict())
            with torch.no_grad():
                out_reloaded = reloaded(
                    prev_tokens,
                    aux,
                    step_audio=step_audio,
                    valid_mask=vm,
                    audio_valid_mask=vm,
                    motif_cand_feats=cf,
                    motif_cand_targets=ct,
                    motif_cand_valid=cv,
                )["logits"]
            self.assertEqual(
                float((out_reloaded - out0["logits"]).abs().max().item()), 0.0
            )

    def test_k4_deltanet_freerun_cache_and_fused_runner_single_vs_batched_parity(
        self,
    ) -> None:
        """Verify freerun dynamic/static cache parity & FusedEnsembleStepRunner parity."""
        prev_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            torch.manual_seed(207)
            cpu = torch.device("cpu")
            ds_cfg = _make_ds_cfg(context_len=16)
            mc = _make_k4_deltanet_model_cfg(
                d_model=64, n_layers=3, gla_chunk_size=4, k4_gla_cross_every=1
            )
            exp = config.SelectionExperimentConfig(
                dataset=ds_cfg, model=mc, run=config.SelectionRunConfig()
            )
            model = models.build_selection_model(exp).eval()
            assert isinstance(model, gla_model.K4StreamGlaSelectionModel)

            # 1) Step-by-step dynamic & static cache parity vs uncached full forward.
            b, seq_len = 2, 10
            prev_tokens = torch.randint(0, constants.N_ARROW_CLASSES, (b, seq_len))
            prev_tokens[:, 0] = constants.START_TOKEN_ID
            aux = torch.randn(b, seq_len, ds_cfg.aux_dim)
            step_audio = torch.randn(b, seq_len, 2, 16)
            vm = torch.ones((b, seq_len), dtype=torch.bool)

            with torch.no_grad():
                full_logits = model(
                    prev_tokens, aux, step_audio=step_audio, valid_mask=vm
                )["logits"]
                for static_cache in (False, True):
                    cache = model.init_freerun_cache(
                        aux,
                        step_audio=step_audio,
                        valid_mask=vm,
                        max_steps=seq_len,
                        static_cache=static_cache,
                    )
                    step_logits: list[torch.Tensor] = []
                    for t in range(seq_len):
                        out_t, cache = model.forward_step(
                            prev_tokens[:, t : t + 1],
                            aux[:, t : t + 1],
                            cache,
                            step_idx=t,
                        )
                        step_logits.append(out_t["logits"])
                    stacked = torch.cat(step_logits, dim=1)
                    err = float((stacked - full_logits).abs().max().item())
                    self.assertLess(
                        err,
                        1e-4,
                        f"freerun parity failed (static={static_cache}): err={err}",
                    )

            # 2) Static state reset preserves buffer pointers & gives exact replay parity.
            stat_cache = model.init_freerun_cache(
                aux,
                step_audio=step_audio,
                valid_mask=vm,
                max_steps=seq_len,
                static_cache=True,
            )
            dn_ptrs = [
                s["state"].data_ptr()
                for s in stat_cache["layer_states"]
                if isinstance(s, dict) and "state" in s
            ]
            self.assertGreater(len(dn_ptrs), 0)
            first_roll: list[torch.Tensor] = []
            with torch.no_grad():
                for t in range(seq_len):
                    out_t, stat_cache = model.forward_step(
                        prev_tokens[:, t : t + 1],
                        aux[:, t : t + 1],
                        stat_cache,
                        step_idx=t,
                    )
                    first_roll.append(out_t["logits"])
                evaluation.reset_static_mutable_state(stat_cache, batch_size=b)
                second_roll: list[torch.Tensor] = []
                for t in range(seq_len):
                    out_t, stat_cache = model.forward_step(
                        prev_tokens[:, t : t + 1],
                        aux[:, t : t + 1],
                        stat_cache,
                        step_idx=t,
                    )
                    second_roll.append(out_t["logits"])
            self.assertEqual(
                [
                    s["state"].data_ptr()
                    for s in stat_cache["layer_states"]
                    if isinstance(s, dict) and "state" in s
                ],
                dn_ptrs,
            )
            self.assertEqual(
                float(
                    (torch.cat(first_roll, dim=1) - torch.cat(second_roll, dim=1))
                    .abs()
                    .max()
                    .item()
                ),
                0.0,
            )

            # 3) Single vs batched freerun parity across mixed lengths.
            charts = [
                _make_synthetic_chart(12, seed=501, song_key="dn_s0"),
                _make_synthetic_chart(9, seed=502, song_key="dn_s1"),
                _make_synthetic_chart(11, seed=503, song_key="dn_s2"),
            ]
            seeds = [77 + idx for idx in range(len(charts))]
            serial = [
                evaluation.generate_chart_ensemble_autoregressive(
                    [(model, exp)],
                    [c],
                    [1.0],
                    device=cpu,
                    greedy=True,
                    enforce_validity=True,
                    seed=seeds[idx],
                    compile_step=False,
                )
                for idx, c in enumerate(charts)
            ]
            batched = evaluation.generate_charts_ensemble_autoregressive_batched(
                [(model, exp)],
                [[c] for c in charts],
                [1.0],
                device=cpu,
                greedy=True,
                enforce_validity=True,
                seeds=seeds,
                compile_step=False,
            )
            # K4StreamGlaSelectionModel + K4EquivariantHead is strictly Klein-4
            # equivariant: from a K4-invariant START_TOKEN and initial aux, all
            # 4 mirror rollouts in an orbit have mathematically identical step-0
            # logits, so 1 ULP GEMV vs GEMM rounding can select a different K4
            # mirror element. Check exact equality up to Klein-4 group action.
            mirror_np = np.asarray(constants.MIRROR_TABLES)
            for idx, (s_codes, b_codes) in enumerate(zip(serial, batched, strict=True)):
                matched_k4 = any(
                    np.array_equal(b_codes, mirror_np[m, s_codes]) for m in range(4)
                )
                self.assertTrue(
                    matched_k4,
                    f"freerun serial vs batched mismatch (even modulo K4) at {idx}: "
                    f"batched={b_codes.tolist()} serial={s_codes.tolist()}",
                )
        finally:
            torch.set_num_threads(prev_threads)


if __name__ == "__main__":
    unittest.main()
