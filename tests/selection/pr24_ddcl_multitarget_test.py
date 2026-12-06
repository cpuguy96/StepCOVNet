"""Tests for PR #24 multi-target DDCL batching, causality, and throughput."""

from __future__ import annotations

import contextlib
import dataclasses
import io
import pathlib
import tempfile
import time
import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet.selection import (
    config,
    constants,
    datasets,
    losses,
    models,
    trainers,
)
from tests.selection._perf_rsi_helpers import (
    _write_tiny_mert_dataset,
)


class Pr24DdclMultiTargetTest(unittest.TestCase):
    """Tests for PR #24 multi-target DDCL training parity and throughput."""

    def test_pr24_config_and_multi_target_batch_parity_and_padding(self) -> None:
        """Verify ddcl_target_steps validation, padding near step 0, and K=1 parity."""
        ds_def = config.SelectionDatasetConfig(training_index_path="unused.json")
        self.assertEqual(ds_def.ddcl_target_steps, 1)
        with self.assertRaises(ValueError):
            config.SelectionDatasetConfig(
                training_index_path="unused.json", ddcl_target_steps=0
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_tiny_mert_dataset(root, n_steps=18, mert_dim=16)
            ds1 = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                audio_feature_type=constants.AUDIO_TYPE_MERT,
                audio_radius=2,
                ddcl_audio_steps=4,
                context_len=16,
                ddcl_steps_per_chart=1,
                ddcl_target_steps=1,
                batch_size=6,
                mirror_augment=True,
                mirror_modes=(0, 1, 2, 3),
                use_hold_state_input=True,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
                use_motif_input=True,
                motif_version=3,
                motif_top_k=4,
                use_future_rhythm_lookahead=True,
            )
            ds4 = dataclasses.replace(ds1, ddcl_target_steps=4)
            loaded = datasets.load_selection_split(ds1, split="train")
            weights = datasets.chart_sampling_weights(loaded)
            datasets.precompute_selection_aux(
                loaded, ds1, include_ddcl_mert_pooled=True
            )
            kd_entries = {
                (ch.song_key, ch.difficulty): datasets.TeacherChartDistribution(
                    n_steps=ch.n_steps,
                    probs=np.full((ch.n_steps, 16), 1.0 / 16.0, dtype=np.float16),
                    top_k_indices=np.tile(
                        np.arange(16, dtype=np.uint8), (ch.n_steps, 1)
                    ),
                )
                for ch in loaded
            }
            tb = datasets.TeacherKdBundle(charts=kd_entries, top_k=16, temperature=1.25)

            batch1 = datasets.sample_ddcl_batch(
                loaded,
                ds1,
                np.random.default_rng(123),
                batch_size=6,
                chart_weights=weights,
                include_future_rhythm=True,
                teacher_bundle=tb,
                include_motif_v3=True,
                mtp_horizons=2,
            )
            batch4 = datasets.sample_ddcl_batch(
                loaded,
                ds4,
                np.random.default_rng(123),
                batch_size=6,
                chart_weights=weights,
                include_future_rhythm=True,
                teacher_bundle=tb,
                include_motif_v3=True,
                mtp_horizons=2,
            )
            self.assertEqual(batch4["prev_tokens"].shape, (6, 16))
            self.assertEqual(batch4["aux"].shape, (6, 16, ds4.aux_dim))
            self.assertEqual(batch4["targets"].shape, (6, 4))
            self.assertEqual(batch4["future_targets"].shape, (6, 4, 2))
            self.assertEqual(batch4["past_audio"].shape, (6, 4, 4, 2, 16))
            self.assertEqual(batch4["future_audio"].shape, (6, 4, 4, 2, 16))
            self.assertEqual(batch4["future_rhythm"].shape, (6, 4, 4, 3))
            self.assertEqual(batch4["teacher_probs"].shape, (6, 4, 256))
            self.assertEqual(batch4["motif_cand_feats"].shape[:2], (6, 4))

            np.testing.assert_array_equal(batch4["prev_tokens"], batch1["prev_tokens"])
            np.testing.assert_allclose(batch4["aux"], batch1["aux"], atol=1e-6)
            np.testing.assert_array_equal(batch4["targets"][:, -1], batch1["targets"])
            np.testing.assert_array_equal(
                batch4["future_targets"][:, -1], batch1["future_targets"]
            )
            np.testing.assert_allclose(
                batch4["past_audio"][:, -1], batch1["past_audio"], atol=1e-6
            )
            np.testing.assert_allclose(
                batch4["future_audio"][:, -1], batch1["future_audio"], atol=1e-6
            )
            np.testing.assert_allclose(
                batch4["future_rhythm"][:, -1], batch1["future_rhythm"], atol=1e-6
            )
            np.testing.assert_allclose(
                batch4["teacher_probs"][:, -1], batch1["teacher_probs"], atol=1e-6
            )
            np.testing.assert_allclose(
                batch4["motif_cand_feats"][:, -1],
                batch1["motif_cand_feats"],
                atol=1e-6,
            )

            # Explicit early-step padding verification at anchor t_end=1 with K=4:
            # slots [-3, -2, -1, 0] correspond to t=[-2, -1, 0, 1], so first two are -100.
            pad_buf: dict[str, np.ndarray] = {}
            datasets._fill_ddcl_multi_target_examples(
                loaded[0],
                np.array([1], dtype=np.int64),
                ds4,
                out_bufs=pad_buf,
                offset=0,
                total_rows=1,
                k_tgt=4,
                include_future_rhythm=True,
                teacher_bundle=tb,
                use_v3=True,
                eff_v3_k=4,
                cand_slots=4,
                cand_dim=config.effective_motif_v3_cand_dim(ds4),
                mtp_horizons=2,
            )
            self.assertTrue((pad_buf["targets"][0, :2] == -100).all())
            self.assertTrue((pad_buf["targets"][0, 2:] >= 0).all())
            self.assertTrue((pad_buf["future_targets"][0, :2] == -100).all())
            self.assertTrue(np.all(pad_buf["past_audio"][0, :2] == 0))
            self.assertTrue(np.all(pad_buf["future_audio"][0, :2] == 0))
            self.assertTrue(np.all(pad_buf["future_rhythm"][0, :2] == 0))
            self.assertTrue(np.all(pad_buf["teacher_probs"][0, :2] == 0))
            self.assertTrue(np.all(pad_buf["motif_cand_feats"][0, :2] == 0))
            self.assertFalse(np.any(pad_buf["motif_cand_valid"][0, :2]))

    def test_pr24_model_forward_parity_and_prefix_causality(self) -> None:
        """Verify forward(..., K)[:, -1] == forward(..., 1) <= 1e-5 and prefix causality."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_tiny_mert_dataset(root, n_steps=20, mert_dim=16)
            ds1 = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                audio_feature_type=constants.AUDIO_TYPE_MERT,
                audio_radius=2,
                ddcl_audio_steps=4,
                context_len=16,
                ddcl_target_steps=1,
                batch_size=3,
                mirror_augment=False,
                use_hold_state_input=True,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
                use_motif_input=True,
                motif_version=3,
                motif_top_k=4,
                use_future_rhythm_lookahead=True,
            )
            ds4 = dataclasses.replace(ds1, ddcl_target_steps=4)
            loaded = datasets.load_selection_split(ds1, split="train")
            datasets.precompute_selection_aux(
                loaded, ds1, include_ddcl_mert_pooled=True
            )
            mc = config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                lstm_units=24,
                lstm_layers=1,
                mert_dim=16,
                ddcl_mert_hidden_dim=16,
                fc_dims=(24, 24),
                use_ddcl_future_rhythm=True,
                use_ddcl_target_aux_skip=True,
                ddcl_target_aux_skip_dim=16,
                use_biaudio_encoder=True,
                biaudio_layers=1,
                use_causal_song_memory=True,
                causal_song_memory_dim=24,
                use_k4_equivariant_head=True,
                use_motif_v3_attention=True,
                use_motif_v3_pointer_copy=True,
                motif_v3_dim=16,
                mtp_horizons=2,
            )
            exp = config.SelectionExperimentConfig(
                dataset=ds4,
                model=mc,
                run=config.SelectionRunConfig(mixed_precision=False),
            )
            torch.manual_seed(7)
            model = models.build_selection_model(exp)
            self.assertIsInstance(model, models.DdclSelectionModel)
            model.eval()

            # Direct FullSongCausalMemoryHead query_last_n parity check.
            assert model.causal_song_memory_head is not None
            mem = model.causal_song_memory_head
            torch.manual_seed(9)
            h_mem_in = torch.randn(2, 10, 24)
            aud_mem_in = torch.randn(2, 10, mem.audio_rhythm_dim)
            toks_mem = torch.randint(0, constants.N_ARROW_CLASSES, (2, 10))
            with torch.no_grad():
                h_full, d_full, _ = mem(h_mem_in, aud_mem_in, toks_mem)
                h_qn, d_qn, _ = mem(h_mem_in, aud_mem_in, toks_mem, query_last_n=4)
            self.assertLessEqual(
                float((h_qn - h_full[:, -4:, :]).abs().max().item()), 1e-6
            )
            self.assertLessEqual(
                float((d_qn - d_full[:, -4:, :]).abs().max().item()), 1e-6
            )

            batch1 = datasets.sample_ddcl_batch(
                loaded,
                ds1,
                np.random.default_rng(42),
                batch_size=3,
                include_future_rhythm=True,
                include_motif_v3=True,
                mtp_horizons=2,
            )
            batch4 = datasets.sample_ddcl_batch(
                loaded,
                ds4,
                np.random.default_rng(42),
                batch_size=3,
                include_future_rhythm=True,
                include_motif_v3=True,
                mtp_horizons=2,
            )
            with torch.no_grad():
                out1 = model(
                    torch.from_numpy(batch1["prev_tokens"]),
                    torch.from_numpy(batch1["aux"]),
                    past_audio=torch.from_numpy(batch1["past_audio"]),
                    future_audio=torch.from_numpy(batch1["future_audio"]),
                    future_rhythm=torch.from_numpy(batch1["future_rhythm"]),
                    motif_cand_feats=torch.from_numpy(batch1["motif_cand_feats"]),
                    motif_cand_targets=torch.from_numpy(batch1["motif_cand_targets"]),
                    motif_cand_valid=torch.from_numpy(batch1["motif_cand_valid"]),
                    return_future=True,
                )
                out4 = model(
                    torch.from_numpy(batch4["prev_tokens"]),
                    torch.from_numpy(batch4["aux"]),
                    past_audio=torch.from_numpy(batch4["past_audio"]),
                    future_audio=torch.from_numpy(batch4["future_audio"]),
                    future_rhythm=torch.from_numpy(batch4["future_rhythm"]),
                    motif_cand_feats=torch.from_numpy(batch4["motif_cand_feats"]),
                    motif_cand_targets=torch.from_numpy(batch4["motif_cand_targets"]),
                    motif_cand_valid=torch.from_numpy(batch4["motif_cand_valid"]),
                    return_future=True,
                    target_steps=4,
                )
            self.assertEqual(out4["logits"].shape, (3, 4, constants.N_ARROW_CLASSES))
            self.assertLessEqual(
                float((out4["logits"][:, -1, :] - out1["logits"]).abs().max().item()),
                1e-5,
            )
            for fl4, fl1 in zip(
                out4["future_logits"], out1["future_logits"], strict=True
            ):
                self.assertEqual(fl4.shape, (3, 4, constants.N_ARROW_CLASSES))
                self.assertLessEqual(
                    float((fl4[:, -1, :] - fl1).abs().max().item()), 1e-5
                )

            # Arrow prefix causality check with BiAudio active: mutating prev_tokens[:, -1]
            # must not alter logits[:, :3, :] (zeros <= 1e-6).
            prev_mut = torch.from_numpy(batch4["prev_tokens"]).clone()
            prev_mut[:, -1] = (prev_mut[:, -1] + 7) % constants.N_ARROW_CLASSES
            with torch.no_grad():
                out4_mut = model(
                    prev_mut,
                    torch.from_numpy(batch4["aux"]),
                    past_audio=torch.from_numpy(batch4["past_audio"]),
                    future_audio=torch.from_numpy(batch4["future_audio"]),
                    future_rhythm=torch.from_numpy(batch4["future_rhythm"]),
                    motif_cand_feats=torch.from_numpy(batch4["motif_cand_feats"]),
                    motif_cand_targets=torch.from_numpy(batch4["motif_cand_targets"]),
                    motif_cand_valid=torch.from_numpy(batch4["motif_cand_valid"]),
                    return_future=True,
                )
            self.assertLessEqual(
                float(
                    (out4_mut["logits"][:, :3, :] - out4["logits"][:, :3, :])
                    .abs()
                    .max()
                    .item()
                ),
                1e-6,
            )

            # Strict full-input prefix causality check without BiAudio: mutating last slot
            # across all tensors leaves slots [:3] unchanged (<= 1e-6).
            exp_causal = dataclasses.replace(
                exp, model=dataclasses.replace(mc, use_biaudio_encoder=False)
            )
            torch.manual_seed(11)
            m_causal = models.build_selection_model(exp_causal)
            m_causal.eval()
            aux_mut = torch.from_numpy(batch4["aux"]).clone()
            aux_mut[:, -1, :] += 2.5
            pa_mut = torch.from_numpy(batch4["past_audio"]).clone()
            pa_mut[:, -1] += 1.0
            fa_mut = torch.from_numpy(batch4["future_audio"]).clone()
            fa_mut[:, -1] += 1.0
            fr_mut = torch.from_numpy(batch4["future_rhythm"]).clone()
            fr_mut[:, -1] += 1.0
            cf_mut = torch.from_numpy(batch4["motif_cand_feats"]).clone()
            cf_mut[:, -1] += 1.0
            with torch.no_grad():
                base_c = m_causal(
                    torch.from_numpy(batch4["prev_tokens"]),
                    torch.from_numpy(batch4["aux"]),
                    past_audio=torch.from_numpy(batch4["past_audio"]),
                    future_audio=torch.from_numpy(batch4["future_audio"]),
                    future_rhythm=torch.from_numpy(batch4["future_rhythm"]),
                    motif_cand_feats=torch.from_numpy(batch4["motif_cand_feats"]),
                    motif_cand_targets=torch.from_numpy(batch4["motif_cand_targets"]),
                    motif_cand_valid=torch.from_numpy(batch4["motif_cand_valid"]),
                )
                mut_c = m_causal(
                    prev_mut,
                    aux_mut,
                    past_audio=pa_mut,
                    future_audio=fa_mut,
                    future_rhythm=fr_mut,
                    motif_cand_feats=cf_mut,
                    motif_cand_targets=torch.from_numpy(batch4["motif_cand_targets"]),
                    motif_cand_valid=torch.from_numpy(batch4["motif_cand_valid"]),
                )
            self.assertLessEqual(
                float(
                    (mut_c["logits"][:, :3, :] - base_c["logits"][:, :3, :])
                    .abs()
                    .max()
                    .item()
                ),
                1e-6,
            )

    def test_pr24_losses_and_e2e_k4_rdrop_kd_mtp2_training(self) -> None:
        """Verify 3D DDCL MTP loss alignment and E2E K4-RDrop + KD + MTP-2 train step."""
        torch.manual_seed(5)
        b, k, h = 2, 4, 2
        logits = torch.randn(b, k, constants.N_ARROW_CLASSES)
        fut_logits = [torch.randn(b, k, constants.N_ARROW_CLASSES) for _ in range(h)]
        targets = torch.randint(0, constants.N_ARROW_CLASSES, (b, k))
        targets[0, 0] = -100
        fut_targets = torch.randint(0, constants.N_ARROW_CLASSES, (b, k, h))
        fut_targets[0, 0, :] = -100
        fut_targets[1, -1, 1] = -100
        w = [1.0, 0.25, 0.25]

        tot_3d, s0_3d = losses.compute_selection_loss(
            logits,
            targets,
            future_logits=fut_logits,
            future_targets=fut_targets,
            horizon_weights=w,
            label_smoothing=0.05,
            polyloss_eps=0.5,
        )
        tot_2d, s0_2d = losses.compute_selection_loss(
            logits.view(b * k, -1),
            targets.view(b * k),
            future_logits=[fl.view(b * k, -1) for fl in fut_logits],
            future_targets=fut_targets.view(b * k, h),
            horizon_weights=w,
            label_smoothing=0.05,
            polyloss_eps=0.5,
        )
        self.assertLessEqual(float((tot_3d - tot_2d).abs().item()), 1e-6)
        self.assertLessEqual(float((s0_3d - s0_2d).abs().item()), 1e-6)

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_tiny_mert_dataset(root, n_steps=20, mert_dim=16)
            ds_cfg = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                audio_feature_type=constants.AUDIO_TYPE_MERT,
                audio_radius=2,
                ddcl_audio_steps=4,
                ddcl_steps_per_chart=2,
                ddcl_target_steps=4,
                context_len=16,
                batch_size=3,
                mirror_augment=True,
                mirror_modes=(0, 1, 2, 3),
                use_hold_state_input=True,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
                use_motif_input=True,
                motif_version=3,
                motif_top_k=4,
                use_future_rhythm_lookahead=True,
            )
            loaded = datasets.load_selection_split(ds_cfg, split="train")
            tb = datasets.TeacherKdBundle(
                charts={
                    (ch.song_key, ch.difficulty): datasets.TeacherChartDistribution(
                        n_steps=ch.n_steps,
                        probs=np.full((ch.n_steps, 16), 1.0 / 16.0, dtype=np.float16),
                        top_k_indices=np.tile(
                            np.arange(16, dtype=np.uint8), (ch.n_steps, 1)
                        ),
                    )
                    for ch in loaded
                },
                top_k=16,
                temperature=1.25,
            )
            out_dir = root / "pr24_e2e"
            exp = config.SelectionExperimentConfig(
                dataset=ds_cfg,
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDCL,
                    lstm_units=16,
                    lstm_layers=1,
                    mert_dim=16,
                    ddcl_mert_hidden_dim=12,
                    fc_dims=(16, 16),
                    use_ddcl_future_rhythm=True,
                    use_ddcl_target_aux_skip=True,
                    ddcl_target_aux_skip_dim=12,
                    use_biaudio_encoder=True,
                    biaudio_layers=1,
                    use_causal_song_memory=True,
                    causal_song_memory_dim=16,
                    use_k4_equivariant_head=True,
                    use_motif_v3_attention=True,
                    use_motif_v3_pointer_copy=True,
                    motif_v3_dim=12,
                    mtp_horizons=2,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    use_ema=True,
                    mixed_precision=False,
                    eval_precision="fp32",
                    rdrop_kl_weight=0.5,
                    k4_rdrop=True,
                    fuse_rdrop_batch=True,
                    mtp_loss_weight=0.5,
                    panel_aux_loss_weight=0.1,
                    note_kind_aux_loss_weight=0.1,
                    kd_teacher_logits_path="mock_kd.npz",
                    kd_kl_weight=0.4,
                    kd_temperature=1.25,
                    model_output_dir=str(out_dir),
                ),
            )
            with (
                mock.patch.object(
                    trainers.datasets, "load_teacher_kd_bundle", return_value=tb
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                summary = trainers.train_selection(exp, device="cpu", precision="fp32")
            self.assertTrue(np.isfinite(summary["best_val_loss"]))
            self.assertTrue((out_dir / "best.pt").exists())

    def test_pr24_multi_target_throughput_speedup(self) -> None:
        """Benchmark DDCL K=8 multi-target vs K=1 single-target ms/target on CPU."""
        torch.manual_seed(3)
        ctx = 32
        k_tgt = 8
        total_targets = 32
        ds_cfg = config.SelectionDatasetConfig(
            training_index_path="unused.json",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            context_len=ctx,
            ddcl_target_steps=k_tgt,
        )
        mc = config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_DDCL,
            lstm_units=48,
            lstm_layers=2,
            fc_dims=(48, 48),
            use_biaudio_encoder=True,
            biaudio_layers=2,
            use_causal_song_memory=True,
            causal_song_memory_dim=48,
        )
        model = models.build_selection_model(
            config.SelectionExperimentConfig(
                dataset=ds_cfg,
                model=mc,
                run=config.SelectionRunConfig(mixed_precision=False),
            )
        )
        model.train()

        prev1 = torch.randint(0, constants.N_ARROW_CLASSES, (total_targets, ctx))
        aux1 = torch.randn(total_targets, ctx, ds_cfg.aux_dim)
        tgt1 = torch.randint(0, constants.N_ARROW_CLASSES, (total_targets,))

        b_k = total_targets // k_tgt
        prevk = prev1[:b_k]
        auxk = aux1[:b_k]
        tgtk = tgt1[:total_targets].view(b_k, k_tgt)

        # Warmup
        for _ in range(2):
            losses.selection_cross_entropy(
                model(prev1, aux1)["logits"], tgt1
            ).backward()
            losses.selection_cross_entropy(
                model(prevk, auxk, target_steps=k_tgt)["logits"], tgtk
            ).backward()
        model.zero_grad(set_to_none=True)

        n_iters = 5
        t0 = time.perf_counter()
        for _ in range(n_iters):
            model.zero_grad(set_to_none=True)
            loss = losses.selection_cross_entropy(model(prev1, aux1)["logits"], tgt1)
            loss.backward()
        k1_ms = (time.perf_counter() - t0) * 1000.0 / float(n_iters * total_targets)

        t1 = time.perf_counter()
        for _ in range(n_iters):
            model.zero_grad(set_to_none=True)
            loss = losses.selection_cross_entropy(
                model(prevk, auxk, target_steps=k_tgt)["logits"], tgtk
            )
            loss.backward()
        kk_ms = (time.perf_counter() - t1) * 1000.0 / float(n_iters * total_targets)

        self.assertLess(kk_ms, k1_ms)


if __name__ == "__main__":
    unittest.main()
