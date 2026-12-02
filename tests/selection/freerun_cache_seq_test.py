"""Unit tests for PR #38: free-run incremental KV/GLA caching in seq models."""

from __future__ import annotations

import dataclasses
import unittest

import torch

from stepcovnet.selection import (
    config,
    constants,
    gla_model,
    k4_itgpt_model,
    models,
    trainers,
)


def _make_ds_cfg(context_len: int = 16) -> config.SelectionDatasetConfig:
    return config.SelectionDatasetConfig(
        training_index_path="unused.json",
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        audio_radius=2,
        context_len=context_len,
        mirror_augment=True,
        mirror_modes=(0,),
        use_beat_phase=True,
        use_hold_state_input=True,
        use_panel_recency_input=True,
        use_density_input=True,
        use_difficulty_input=True,
        use_mert_accent_input=True,
        use_motif_input=True,
        motif_version=3,
        use_motif_v3_prev_cont=True,
        use_motif_v3_rhythm_context=True,
        use_future_rhythm_lookahead=True,
        use_foot_stance_input=True,
        use_sustain_to_next_input=True,
    )


def _make_base_model_cfg(model_type: str) -> config.SelectionModelConfig:
    return config.SelectionModelConfig(
        model_type=model_type,
        d_model=64,
        n_heads=4,
        n_audio_layers=1,
        n_layers=3,
        gla_chunk_size=4,
        gla_local_window=4,
        gla_local_every=3,
        k4_gla_cross_every=1 if model_type == constants.MODEL_TYPE_K4_GLA else 0,
        n_pre_cross_layers=2,
        n_cross_layers=2,
        n_post_cross_layers=1,
        mert_dim=16,
        use_rvq=False,
        use_aligned_audio_fusion=True,
        use_factored_step_input=True,
        use_itgpt_aux_head_skip=True,
        itgpt_aux_head_skip_dim=32,
        use_mert_attack_sustain=True,
        use_abs_pos=True,
        prophetnet_horizons=1,
        use_motif_v3_attention=True,
        use_motif_v3_pointer_copy=True,
        use_biaudio_encoder=True,
        biaudio_layers=1,
        use_causal_song_memory=True,
        use_k4_equivariant_head=(model_type != constants.MODEL_TYPE_GLA),
        dropout_rate=0.0,
        audio_dropout=0.0,
    )


def _make_synthetic_inputs(
    ds_cfg: config.SelectionDatasetConfig,
    batch_size: int,
    seq_len: int,
    *,
    k_cap: int = 4,
    seed: int = 123,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    gen = torch.Generator().manual_seed(seed)
    prev_tokens = torch.randint(
        0, constants.N_ARROW_CLASSES, (batch_size, seq_len), generator=gen
    )
    prev_tokens[:, 0] = constants.START_TOKEN_ID
    aux = torch.randn((batch_size, seq_len, ds_cfg.aux_dim), generator=gen)
    step_audio = torch.randn((batch_size, seq_len, 2, 16), generator=gen)
    cand_dim = constants.MOTIF_V3_CAND_PLUS_DIM
    cand_feats = torch.randn((batch_size, seq_len, k_cap, cand_dim), generator=gen)
    cand_feats[..., 0] = 1.0
    base_c = torch.randint(
        0, constants.N_ARROW_CLASSES, (batch_size, seq_len, k_cap), generator=gen
    )
    mir_tbl = torch.tensor(constants.MIRROR_TABLES, dtype=torch.long)
    cand_targets = mir_tbl[:, base_c].permute(1, 2, 3, 0).contiguous()
    cand_valid = torch.ones((batch_size, seq_len, k_cap), dtype=torch.bool)
    return prev_tokens, aux, step_audio, cand_feats, cand_targets, cand_valid


class FreerunCacheSeqTest(unittest.TestCase):
    """Verify exact fp32 parity, batch slicing, sliding KV trim, & K4 equivariance."""

    def _assert_step_parity(
        self,
        model: torch.nn.Module,
        ds_cfg: config.SelectionDatasetConfig,
        *,
        batch_size: int = 2,
        seq_len: int = 10,
        seed: int = 7,
    ) -> None:
        prev_tokens, aux, step_audio, cf, ct, cv = _make_synthetic_inputs(
            ds_cfg, batch_size, seq_len, seed=seed
        )
        with torch.no_grad():
            full_out = model(
                prev_tokens,
                aux,
                step_audio=step_audio,
                motif_cand_feats=cf,
                motif_cand_targets=ct,
                motif_cand_valid=cv,
            )
            audio_ctx, _ = model.encode_audio_context(step_audio, aux)
            biaudio_ctx = model.encode_biaudio_context(aux, audio_ctx=audio_ctx)

            cache = model.init_freerun_cache(aux, step_audio=step_audio)
            step_logits: list[torch.Tensor] = []
            for t in range(seq_len):
                step_out, cache = model.forward_step(
                    prev_tokens[:, t : t + 1],
                    aux[:, t : t + 1, :],
                    cache,
                    step_idx=t,
                    motif_cand_feats=cf[:, t : t + 1],
                    motif_cand_targets=ct[:, t : t + 1],
                    motif_cand_valid=cv[:, t : t + 1],
                )
                logits_t = step_out["logits"]
                self.assertEqual(
                    logits_t.shape, (batch_size, 1, constants.N_ARROW_CLASSES)
                )
                self.assertEqual(logits_t.dtype, torch.float32)

                prefix_out = model(
                    prev_tokens[:, : t + 1],
                    aux[:, : t + 1, :],
                    audio_ctx=audio_ctx,
                    biaudio_ctx=biaudio_ctx,
                    motif_cand_feats=cf[:, : t + 1],
                    motif_cand_targets=ct[:, : t + 1],
                    motif_cand_valid=cv[:, : t + 1],
                )
                prefix_err = float(
                    (logits_t[:, 0, :] - prefix_out["logits"][:, t, :])
                    .abs()
                    .max()
                    .item()
                )
                self.assertLess(
                    prefix_err,
                    1e-4,
                    f"{type(model).__name__} prefix parity failed at t={t}: err={prefix_err}",
                )
                step_logits.append(logits_t)

            stacked = torch.cat(step_logits, dim=1)
            full_err = float((stacked - full_out["logits"]).abs().max().item())
            self.assertLess(
                full_err,
                1e-4,
                f"{type(model).__name__} full parity failed: err={full_err}",
            )

    def test_parity_gla_k4_gla_and_k4_itgpt(self) -> None:
        """All 3 sequence models match uncached forward within 1e-4 in fp32 eval."""
        ds_cfg = _make_ds_cfg(context_len=16)
        cases = [
            (constants.MODEL_TYPE_GLA, gla_model.GlaHybridSelectionModel, 101),
            (constants.MODEL_TYPE_K4_GLA, gla_model.K4StreamGlaSelectionModel, 202),
            (
                constants.MODEL_TYPE_K4_ITGPT,
                k4_itgpt_model.K4StreamItgptSelectionModel,
                303,
            ),
        ]
        for model_type, expected_cls, seed in cases:
            with self.subTest(model_type=model_type):
                torch.manual_seed(seed)
                mc = _make_base_model_cfg(model_type)
                model = models.build_selection_model(
                    config.SelectionExperimentConfig(
                        dataset=ds_cfg, model=mc, run=config.SelectionRunConfig()
                    )
                ).eval()
                self.assertIsInstance(model, expected_cls)
                self._assert_step_parity(
                    model, ds_cfg, batch_size=2, seq_len=10, seed=seed
                )

    def test_slice_freerun_cache_descending_lengths(self) -> None:
        """slice_freerun_cache matches full uncached logits across [12, 8, 5] batch trim."""
        ds_cfg = _make_ds_cfg(context_len=16)
        lengths = [12, 8, 5]
        max_len = max(lengths)
        for idx, model_type in enumerate(
            (
                constants.MODEL_TYPE_GLA,
                constants.MODEL_TYPE_K4_GLA,
                constants.MODEL_TYPE_K4_ITGPT,
            )
        ):
            with self.subTest(model_type=model_type):
                torch.manual_seed(400 + idx)
                mc = _make_base_model_cfg(model_type)
                model = models.build_selection_model(
                    config.SelectionExperimentConfig(
                        dataset=ds_cfg, model=mc, run=config.SelectionRunConfig()
                    )
                ).eval()
                prev_tokens, aux, step_audio, cf, ct, cv = _make_synthetic_inputs(
                    ds_cfg, batch_size=3, seq_len=max_len, seed=500 + idx
                )
                with torch.no_grad():
                    ref_logits = model(
                        prev_tokens,
                        aux,
                        step_audio=step_audio,
                        motif_cand_feats=cf,
                        motif_cand_targets=ct,
                        motif_cand_valid=cv,
                    )["logits"]

                    cache = model.init_freerun_cache(aux, step_audio=step_audio)
                    active_b = 3
                    for t in range(max_len):
                        target_b = sum(1 for length in lengths if t < length)
                        if target_b < active_b:
                            cache = model.slice_freerun_cache(cache, target_b)
                            active_b = target_b
                        step_out, cache = model.forward_step(
                            prev_tokens[:active_b, t : t + 1],
                            aux[:active_b, t : t + 1, :],
                            cache,
                            step_idx=t,
                            motif_cand_feats=cf[:active_b, t : t + 1],
                            motif_cand_targets=ct[:active_b, t : t + 1],
                            motif_cand_valid=cv[:active_b, t : t + 1],
                        )
                        err = float(
                            (step_out["logits"][:, 0, :] - ref_logits[:active_b, t, :])
                            .abs()
                            .max()
                            .item()
                        )
                        self.assertLess(
                            err,
                            1e-4,
                            f"{model_type} slice parity failed at t={t}, active_b={active_b}: err={err}",
                        )

    def test_k4_itgpt_sliding_kv_truncation(self) -> None:
        """max_cache_len=8 over 14 steps keeps logits finite and KV length <= 8."""
        ds_cfg = _make_ds_cfg(context_len=16)
        torch.manual_seed(601)
        mc = _make_base_model_cfg(constants.MODEL_TYPE_K4_ITGPT)
        model = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_cfg, model=mc, run=config.SelectionRunConfig()
            )
        ).eval()
        assert isinstance(model, k4_itgpt_model.K4StreamItgptSelectionModel)

        max_cache_len = 8
        total_steps = 14
        prev_tokens, aux, step_audio, cf, ct, cv = _make_synthetic_inputs(
            ds_cfg, batch_size=2, seq_len=total_steps, seed=602
        )
        with torch.no_grad():
            cache = model.init_freerun_cache(
                aux, step_audio=step_audio, max_cache_len=max_cache_len
            )
            for t in range(total_steps):
                step_out, cache = model.forward_step(
                    prev_tokens[:, t : t + 1],
                    aux[:, t : t + 1, :],
                    cache,
                    step_idx=t,
                    motif_cand_feats=cf[:, t : t + 1],
                    motif_cand_targets=ct[:, t : t + 1],
                    motif_cand_valid=cv[:, t : t + 1],
                )
                logits_t = step_out["logits"]
                self.assertEqual(logits_t.shape, (2, 1, constants.N_ARROW_CLASSES))
                self.assertTrue(torch.isfinite(logits_t).all().item())
                expected_len = min(t + 1, max_cache_len)
                for key in ("pre_states", "cross_interleaved_states", "post_states"):
                    for k_tensor, v_tensor in cache[key]:
                        self.assertEqual(int(k_tensor.shape[-2]), expected_len)
                        self.assertEqual(int(v_tensor.shape[-2]), expected_len)
                        self.assertLessEqual(int(k_tensor.shape[-2]), max_cache_len)

    def test_k4_forward_step_exact_equivariance(self) -> None:
        """forward_step maintains exact K4 equivariance (< 2e-5) for k4_gla & k4_itgpt."""
        ds_cfg = _make_ds_cfg(context_len=16)
        mirror = trainers._K4BatchMirror(ds_cfg, torch.device("cpu"))
        seq_len = 8
        for idx, model_type in enumerate(
            (constants.MODEL_TYPE_K4_GLA, constants.MODEL_TYPE_K4_ITGPT)
        ):
            with self.subTest(model_type=model_type):
                torch.manual_seed(700 + idx)
                mc = dataclasses.replace(_make_base_model_cfg(model_type))
                model = models.build_selection_model(
                    config.SelectionExperimentConfig(
                        dataset=ds_cfg, model=mc, run=config.SelectionRunConfig()
                    )
                ).eval()
                prev_tokens, aux, step_audio, cf, ct, cv = _make_synthetic_inputs(
                    ds_cfg, batch_size=2, seq_len=seq_len, seed=800 + idx
                )

                mode_logits: dict[int, torch.Tensor] = {}
                with torch.no_grad():
                    for m in constants.MIRROR_MODES:
                        if m == 0:
                            p_m, a_m, cf_m, ct_m = prev_tokens, aux, cf, ct
                        else:
                            p_m = mirror.tok_perms[m][prev_tokens]
                            a_m = mirror.mirror_aux(aux, m)
                            cands_m = mirror.mirror_motif_cands(
                                {"motif_cand_feats": cf, "motif_cand_targets": ct}, m
                            )
                            cf_m = cands_m["motif_cand_feats"]
                            ct_m = cands_m["motif_cand_targets"]

                        cache = model.init_freerun_cache(a_m, step_audio=step_audio)
                        steps: list[torch.Tensor] = []
                        for t in range(seq_len):
                            out_t, cache = model.forward_step(
                                p_m[:, t : t + 1],
                                a_m[:, t : t + 1, :],
                                cache,
                                step_idx=t,
                                motif_cand_feats=cf_m[:, t : t + 1],
                                motif_cand_targets=ct_m[:, t : t + 1],
                                motif_cand_valid=cv[:, t : t + 1],
                            )
                            steps.append(out_t["logits"])
                        mode_logits[m] = torch.cat(steps, dim=1)

                ref = mode_logits[0]
                for m in constants.MIRROR_MODES[1:]:
                    unmirrored = mode_logits[m][..., mirror.cls_perms[m]]
                    err = float((unmirrored - ref).abs().max().item())
                    self.assertLess(
                        err,
                        2e-5,
                        f"{model_type} forward_step K4 equivariance failed for m={m}: err={err}",
                    )


if __name__ == "__main__":
    unittest.main()
