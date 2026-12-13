from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

import numpy as np
import torch

from stepcovnet import runtime
from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.dataset_prep import training_index
from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.slot48 import slots as ddcl_slots
from stepcovnet.stage1 import config, constants, datasets, losses, trainers
from stepcovnet.stage1.models import families as arch_families
from stepcovnet.stage1.models.baselines import encoders
from stepcovnet.stage1.models.baselines import itgpt as models
from tests.stage1._arch_families_helpers import _small_model_kwargs


def _make_dual_48f_inputs(
    *,
    batch_size: int = 2,
    n_beats: int = 16,
    n_real: int | None = None,
    feature_dim: int = 28,
    n_frames: int = constants.N_SLOTS,
    n_mert_layers: int = 1,
    with_transient: bool = True,
) -> dict[str, torch.Tensor]:
    rng = np.random.default_rng(77)
    real_beats = n_beats if n_real is None else int(n_real)
    tail = (
        (n_frames, n_mert_layers, feature_dim)
        if n_mert_layers > 1
        else (n_frames, feature_dim)
    )
    audio = np.zeros((batch_size, n_beats, *tail), dtype=np.float32)
    audio[:, :real_beats] = rng.normal(
        0.0, 0.5, size=(batch_size, real_beats, *tail)
    ).astype(np.float32)
    beat_mask = np.zeros((batch_size, n_beats), dtype=np.float32)
    beat_mask[:, :real_beats] = 1.0
    out: dict[str, torch.Tensor] = {
        "audio": torch.from_numpy(audio),
        "bpm": torch.full((batch_size, 1), 132.0, dtype=torch.float32),
        "difficulty": torch.full((batch_size, 1), 1.6, dtype=torch.float32),
        "beat_mask": torch.from_numpy(beat_mask),
    }
    if with_transient:
        tr = np.zeros(
            (
                batch_size,
                n_beats,
                constants.N_SLOTS,
                ddcl_constants.TRANSIENT_FEATURE_DIM,
            ),
            dtype=np.float32,
        )
        tr[:, :real_beats] = rng.normal(
            0.0,
            0.3,
            size=(
                batch_size,
                real_beats,
                constants.N_SLOTS,
                ddcl_constants.TRANSIENT_FEATURE_DIM,
            ),
        ).astype(np.float32)
        out["transient"] = torch.from_numpy(tr)
    return out


def _write_mini_dual_ssl_dataset(
    root: pathlib.Path, *, n_beats: int = 8, prim_dim: int = 16, sec_dim: int = 12
) -> pathlib.Path:
    entries: list[training_index.TrainingIndexEntry] = []
    bpm = 120.0
    beat_sec = 60.0 / bpm
    for split_name, song_id, seed in (
        (training_index.SPLIT_TRAIN, "moonshot_train", 11),
        (training_index.SPLIT_VAL, "moonshot_val", 29),
    ):
        song_dir = root / "test_pack" / song_id
        song_dir.mkdir(parents=True, exist_ok=True)
        audio_path = song_dir / f"{song_id}.wav"
        audio_path.write_bytes(b"RIFF")

        n_frames_100hz = int((n_beats + 1) * beat_sec * 100) + 5
        rng = np.random.default_rng(seed)
        prim = rng.normal(0.0, 0.25, size=(n_frames_100hz, prim_dim)).astype(np.float16)
        sec = rng.normal(0.0, 0.25, size=(n_frames_100hz, sec_dim)).astype(np.float16)
        np.save(audio_path.with_suffix(".mert_l2_6_10_16.npy"), prim)
        np.save(audio_path.with_suffix(".muq.npy"), sec)
        spec48 = rng.normal(
            0.0,
            0.1,
            size=(n_beats, constants.N_SLOTS, ddcl_constants.TRANSIENT_FEATURE_DIM),
        ).astype(np.float16)
        np.save(audio_path.with_suffix(".spectral48.npy"), spec48)

        times = [
            0.0,
            (1.0 + 12.25 / 48.0) * beat_sec,
            (2.0 + 5.75 / 48.0) * beat_sec,
            (3.0 + 18.0 / 48.0) * beat_sec,
        ]
        chart_blk = prep_models.ParsedChart(
            summary=prep_models.ChartSummary(
                stepstype="dance-single",
                difficulty="hard",
                difficulty_kind="standard",
                meter=10,
                chart_name="",
                credit="test",
                num_steps=len(times),
            ),
            times_sec=times,
            arrow_rows=["1000", "0100", "0010", "0001"],
            column_codes=[64] * len(times),
        )
        pack = prep_models.ParsedSongPack(
            schema_version=prep_constants.SCHEMA_VERSION,
            normalized_bundle="test_pack",
            normalized_id=song_id,
            source_pack_relpath="test_pack",
            source_simfile=f"{song_id}.sm",
            metadata=prep_models.SimfileMetadata(
                title=song_id,
                artist="Test",
                subtitle="",
                music_filename=f"{song_id}.wav",
                offset_sec=0.0,
                initial_bpm=bpm,
                bpm_segments=[prep_models.BpmSegment(start_beat=0.0, bpm=bpm)],
                selectable=True,
            ),
            charts=[chart_blk],
            default_chart_index=0,
            available_charts=[],
            audio_filename=f"{song_id}.wav",
            audio_source="music_tag",
            audio_resolved_relpath=f"test_pack/{song_id}/{song_id}.wav",
            warnings=[],
        )
        chart_path = song_dir / f"{song_id}.chart.json"
        chart_path.write_text(json.dumps(pack.as_dict()), encoding="utf-8")
        entries.append(
            training_index.TrainingIndexEntry(
                split=split_name,
                normalized_bundle="test_pack",
                normalized_id=song_id,
                chart_index=0,
                output_relpath=f"test_pack/{song_id}",
                difficulty="hard",
                meter=10,
                num_steps=len(times),
                audio_relpath=f"test_pack/{song_id}/{song_id}.wav",
                chart_relpath=f"test_pack/{song_id}/{song_id}.chart.json",
            )
        )
    idx_path = root / "training_index.json"
    idx_obj = training_index.TrainingIndex(
        schema_version=prep_constants.SCHEMA_VERSION,
        output_dir=str(root),
        split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
        split_seed=42,
        val_fraction=0.1,
        created_at="2026-12-06T00:00:00Z",
        counts=training_index.counts_from_entries(entries),
        entries=entries,
    )
    training_index.save_training_index(idx_obj, idx_path)
    return idx_path


class MoonshotS1Test(unittest.TestCase):
    """Strict unit tests for Stage-1 Moonshot #2 features."""

    def test_default_off_parity_configs_models_and_losses(self) -> None:
        m_cfg = config.ItgptModelConfig()
        r_cfg = config.ItgptRunConfig()
        self.assertFalse(m_cfg.use_frame_ssl_attention)
        self.assertFalse(m_cfg.subslot_offset_head)
        self.assertAlmostEqual(r_cfg.asl_gamma_pos, 0.0)
        self.assertAlmostEqual(r_cfg.asl_gamma_neg, 0.0)
        self.assertAlmostEqual(r_cfg.asl_clip, 0.0)
        self.assertAlmostEqual(r_cfg.subslot_offset_loss_weight, 0.0)

        with self.assertRaises(ValueError):
            config.ItgptRunConfig(asl_gamma_pos=-0.1)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(asl_gamma_neg=-0.1)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(asl_clip=1.0)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(subslot_offset_loss_weight=-0.1)

        # ItgptPlacementLoss defaults produce bit-identical output to explicit 0.0.
        crit_def = losses.ItgptPlacementLoss(
            bce_pos_weight=1.14, label_smoothing=0.02, positive_only_smoothing=True
        )
        crit_zero = losses.ItgptPlacementLoss(
            bce_pos_weight=1.14,
            label_smoothing=0.02,
            positive_only_smoothing=True,
            asl_gamma_pos=0.0,
            asl_gamma_neg=0.0,
            asl_clip=0.0,
        )
        logits = torch.randn(2, 6, constants.N_SLOTS)
        targets = (torch.rand(2, 6, constants.N_SLOTS) > 0.85).float()
        mask = torch.ones(2, 6)
        torch.testing.assert_close(
            crit_def(logits, targets, mask),
            crit_zero(logits, targets, mask),
            atol=0.0,
            rtol=0.0,
        )

        # All Stage-1 families keep bit-identical state_dict & model_config when OFF.
        for arch in (
            constants.MODEL_ARCH_ITGPT,
            *arch_families.ARCH_REGISTRY.keys(),
        ):
            with self.subTest(arch=arch):
                if arch == constants.MODEL_ARCH_ITGPT:
                    runtime.set_seed(0)
                    m_base = models.build_itgpt_placement_model(
                        d_model=16,
                        n_heads=2,
                        n_enc_layers=1,
                        cnn_hidden=4,
                        audio_feature_type="mert",
                        n_frames_per_beat=24,
                        feature_dim=16,
                    )
                    runtime.set_seed(0)
                    m_exp = models.build_itgpt_placement_model(
                        d_model=16,
                        n_heads=2,
                        n_enc_layers=1,
                        cnn_hidden=4,
                        audio_feature_type="mert",
                        n_frames_per_beat=24,
                        feature_dim=16,
                        use_frame_ssl_attention=False,
                        subslot_offset_head=False,
                    )
                else:
                    kw = _small_model_kwargs(arch)
                    runtime.set_seed(0)
                    m_base = arch_families.build_arch_model(arch, **kw)
                    runtime.set_seed(0)
                    m_exp = arch_families.build_arch_model(
                        arch,
                        **kw,
                        use_frame_ssl_attention=False,
                        subslot_offset_head=False,
                    )
                self.assertEqual(
                    list(m_base.state_dict().keys()),
                    list(m_exp.state_dict().keys()),
                )
                self.assertNotIn("use_frame_ssl_attention", m_base.model_config())
                self.assertNotIn("subslot_offset_head", m_base.model_config())
                self.assertIsNone(m_base.offset_head)

    def test_frame_ssl_attention_step0_parity_3d_fallback_and_grad(self) -> None:
        # 4D single-SSL and Dual-SSL exact step-0 parity with static scalar weights.
        for sec_dim in (0, 6):
            with self.subTest(sec_dim=sec_dim):
                runtime.set_seed(11)
                enc_static = encoders.ItgptBeatMertEncoder(
                    16,
                    24,
                    dropout_rate=0.0,
                    n_mert_layers=4,
                    secondary_feature_dim=sec_dim,
                    use_frame_ssl_attention=False,
                ).eval()
                runtime.set_seed(11)
                enc_attn = encoders.ItgptBeatMertEncoder(
                    16,
                    24,
                    dropout_rate=0.0,
                    n_mert_layers=4,
                    secondary_feature_dim=sec_dim,
                    use_frame_ssl_attention=True,
                ).eval()
                assert enc_attn.layer_gate is not None
                self.assertEqual(
                    float(enc_attn.layer_gate.weight.abs().max().item()), 0.0
                )
                self.assertEqual(
                    float(enc_attn.layer_gate.bias.abs().max().item()), 0.0
                )
                x_4d = torch.randn(3, 12, 4, 16)
                with torch.no_grad():
                    y_static = enc_static(x_4d)
                    y_attn = enc_attn(x_4d)
                torch.testing.assert_close(y_static, y_attn, atol=1e-6, rtol=1e-6)

                # Zero-audio grounding stays exact zero.
                with torch.no_grad():
                    y_zero = enc_attn(torch.zeros_like(x_4d))
                self.assertEqual(float(y_zero.abs().max().item()), 0.0)

                # Non-zero gradient flows into layer_gate at step 0.
                enc_attn.train()
                loss = enc_attn(x_4d).square().mean()
                loss.backward()
                assert enc_attn.layer_gate.weight.grad is not None
                assert enc_attn.layer_gate.bias.grad is not None
                self.assertGreater(
                    float(enc_attn.layer_gate.weight.grad.abs().max().item()), 0.0
                )
                self.assertGreater(
                    float(enc_attn.layer_gate.bias.grad.abs().max().item()), 0.0
                )

        # Safe fallback when input is already 3D (L=1 / MuQ or 3D fused Dual-SSL).
        enc_l1 = encoders.ItgptBeatMertEncoder(
            16,
            24,
            dropout_rate=0.0,
            n_mert_layers=1,
            secondary_feature_dim=6,
            use_frame_ssl_attention=True,
        ).eval()
        self.assertIsNone(enc_l1.layer_gate)
        x_3d = torch.randn(3, 48, 16)
        with torch.no_grad():
            y_3d = enc_l1(x_3d)
        self.assertEqual(tuple(y_3d.shape), (3, 48, 24))

        # Even if n_mert_layers > 1, a 3D input falls back without crashing.
        enc_l4 = encoders.ItgptBeatMertEncoder(
            16, 24, dropout_rate=0.0, n_mert_layers=4, use_frame_ssl_attention=True
        ).eval()
        with torch.no_grad():
            y_3d_fb = enc_l4(x_3d)
        self.assertEqual(tuple(y_3d_fb.shape), (3, 48, 24))

    def test_asl_gradient_monotonicity_and_clip_threshold(self) -> None:
        crit = losses.ItgptPlacementLoss(
            asl_gamma_pos=0.0, asl_gamma_neg=2.0, asl_clip=0.05
        )
        # Negative slots across probabilities: 0.02 (<=0.05), 0.20, 0.50, 0.80.
        probs = torch.tensor([[[0.02, 0.20, 0.50, 0.80]]], dtype=torch.float32)
        logits_vals = torch.logit(probs)
        logits = logits_vals.repeat(1, 1, constants.N_SLOTS // 4).requires_grad_(True)
        targets = torch.zeros_like(logits)
        mask = torch.ones((1, 1), dtype=torch.float32)

        loss = crit(logits, targets, mask)
        loss.backward()
        assert logits.grad is not None
        g = logits.grad[0, 0, :4]
        # Grid weights at slots [0, 1, 2, 3]: slot 0 is quarter (GRID_WEIGHT_16TH),
        # while slots [1, 2, 3] are all micro slots with identical grid weight.
        self.assertAlmostEqual(float(g[0].item()), 0.0, places=7)
        self.assertGreater(float(g[1].item()), 0.0)
        self.assertGreater(float(g[2].item()), float(g[1].item()))
        self.assertGreater(float(g[3].item()), float(g[2].item()))

        # Verify positive focusing monotonicity when asl_gamma_pos > 0.
        crit_pos = losses.ItgptPlacementLoss(
            asl_gamma_pos=2.0, asl_gamma_neg=2.0, asl_clip=0.05
        )
        # Slots [1, 2, 3] share identical micro grid weight.
        probs_p = torch.tensor([[[0.5, 0.20, 0.50, 0.80]]], dtype=torch.float32)
        logits_p = (
            torch.logit(probs_p)
            .repeat(1, 1, constants.N_SLOTS // 4)
            .requires_grad_(True)
        )
        targets_p = torch.ones_like(logits_p)
        crit_pos(logits_p, targets_p, mask).backward()
        assert logits_p.grad is not None
        gp = logits_p.grad[0, 0, 1:4].abs()
        self.assertGreater(float(gp[0].item()), float(gp[1].item()))
        self.assertGreater(float(gp[1].item()), float(gp[2].item()))

    def test_subslot_target_offset_range_sign_and_step0_parity(self) -> None:
        bpm = 120.0
        beat_sec = 60.0 / bpm
        n_beats = 6
        segments = (prep_models.BpmSegment(start_beat=0.0, bpm=bpm),)
        # Beat 0 slot 0: exact (0.0 -> residual 0.0).
        # Beat 1 slot 12: late (+0.25 slots -> +0.25 residual).
        # Beat 2 slot 24: early relative to slot 24 (-0.25 slots -> -0.25 residual;
        #   placed in slot 23 by floor, round_slot=24, residual=-0.25).
        # Beat 3 slot 36: +0.49 slots -> +0.49 residual.
        times = np.array(
            [
                0.0,
                (1.0 + 12.25 / 48.0) * beat_sec,
                (2.0 + 23.75 / 48.0) * beat_sec,
                (3.0 + 36.49 / 48.0) * beat_sec,
            ],
            dtype=np.float64,
        )
        slot_matrix = ddcl_slots.times_to_slot_matrix(times, 0.0, segments)
        slot_matrix = np.pad(slot_matrix, ((0, n_beats - slot_matrix.shape[0]), (0, 0)))
        chart = ddcl_datasets.DdclChart(
            song_key="test/offset",
            difficulty="hard",
            meter=9,
            beat_audio=np.ones((n_beats, 48, 16), dtype=np.float32),
            stream=ddcl_slots.stream_features(n_beats, 9, segments),
            slots=slot_matrix,
            memlen=0,
            offset_sec=0.0,
            bpm_segments=segments,
            gt_times_sec=times,
        )
        offsets = datasets.compute_subslot_offset_targets(chart)
        self.assertEqual(offsets.shape, (n_beats, constants.N_SLOTS))
        self.assertGreaterEqual(float(offsets.min()), -0.5)
        self.assertLessEqual(float(offsets.max()), 0.5)
        self.assertAlmostEqual(float(offsets[0, 0]), 0.0, places=5)
        self.assertAlmostEqual(float(offsets[1, 12]), 0.25, places=5)
        self.assertAlmostEqual(float(offsets[2, 23]), -0.25, places=5)
        self.assertAlmostEqual(float(offsets[3, 36]), 0.49, places=5)
        # Negative slots remain exact zero.
        neg_mask = chart.slots <= 0.5
        self.assertEqual(float(np.abs(offsets[neg_mask]).max()), 0.0)

        # pack_chart / pack_charts_tensors default off vs include_subslot_offsets=True
        in_def, _, _ = datasets.pack_chart(chart, max_beats=64)
        self.assertNotIn("_subslot_offsets", in_def)
        in_off, sl_t, mk_t = datasets.pack_chart_tensors(
            chart, max_beats=64, include_subslot_offsets=True
        )
        self.assertIn("_subslot_offsets", in_off)
        self.assertEqual(tuple(in_off["_subslot_offsets"].shape), (1, 64, 48))
        self.assertEqual(tuple(sl_t.shape), (1, 64, 48))
        self.assertEqual(tuple(mk_t.shape), (1, 64))
        # Padded beats have zero offset.
        self.assertEqual(
            float(in_off["_subslot_offsets"][0, n_beats:].abs().max().item()), 0.0
        )

        # Step-0 logit parity and offset_head range/grad on Stage1Conformer.
        kw = _small_model_kwargs(constants.MODEL_ARCH_CONFORMER)
        kw["n_frames_per_beat"] = 48
        kw["feature_dim"] = 28
        kw["secondary_feature_dim"] = 12
        runtime.set_seed(5)
        m_no_off = arch_families.build_arch_model(
            constants.MODEL_ARCH_CONFORMER, **kw, subslot_offset_head=False
        ).eval()
        runtime.set_seed(5)
        m_off = arch_families.build_arch_model(
            constants.MODEL_ARCH_CONFORMER, **kw, subslot_offset_head=True
        ).eval()
        m_off.load_state_dict(m_no_off.state_dict(), strict=False)
        batch_in = _make_dual_48f_inputs(batch_size=2, n_beats=16, n_real=10)
        with torch.no_grad():
            logits_no, aux_no = m_no_off.forward_with_aux(batch_in)
            logits_off, aux_off = m_off.forward_with_aux(batch_in)
        self.assertIsNone(aux_no)
        assert aux_off is not None and "subslot_offset" in aux_off
        torch.testing.assert_close(logits_no, logits_off, atol=0.0, rtol=0.0)
        self.assertEqual(float(aux_off["subslot_offset"].abs().max().item()), 0.0)

        # Bounded [-0.5, +0.5] and non-zero gradient via compute_subslot_offset_loss.
        m_off.train()
        _, aux_tr = m_off.forward_with_aux(batch_in)
        assert aux_tr is not None
        tgt_slots = torch.zeros((2, 16, 48), dtype=torch.float32)
        tgt_slots[:, 0, 0] = 1.0
        tgt_off = torch.zeros((2, 16, 48), dtype=torch.float32)
        tgt_off[:, 0, 0] = 0.25
        off_loss = losses.compute_subslot_offset_loss(
            aux_tr["subslot_offset"], tgt_off, tgt_slots, batch_in["beat_mask"]
        )
        off_loss.backward()
        assert (
            m_off.offset_head is not None and m_off.offset_head.weight.grad is not None
        )
        self.assertGreater(float(m_off.offset_head.weight.grad.abs().max().item()), 0.0)

    def test_conformer_48f_dual_ssl_e2e_and_warmstart_compat(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            idx_path = _write_mini_dual_ssl_dataset(
                root, n_beats=8, prim_dim=16, sec_dim=12
            )
            base_exp = config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(
                    training_index_path=str(idx_path),
                    data_root=str(root),
                    batch_size=1,
                    max_beats=64,
                    audio_feature_type="mert",
                    n_frames_per_beat=48,
                    mert_cache_suffix=".mert_l2_6_10_16.npy",
                    secondary_mert_cache_suffix=".muq.npy",
                    transient_cache_suffix=".spectral48.npy",
                    difficulty_source="density",
                    mert_cache_dtype="float16",
                ),
                model=config.ItgptModelConfig(
                    model_arch="conformer",
                    d_model=32,
                    n_heads=2,
                    n_enc_layers=2,
                    cnn_hidden=8,
                    dropout_rate=0.0,
                    drop_path_rate=0.0,
                    subbeat_skip_dim=16,
                    use_audio_context=True,
                    use_transient_stream=True,
                    use_acoustic_novelty=True,
                    use_global_song_style=True,
                ),
                run=config.ItgptRunConfig(
                    epoch=1,
                    steps_per_epoch=1,
                    validation_steps=1,
                    learning_rate=1e-3,
                    model_output_dir=str(root / "base_out"),
                    callback_root_dir="",
                    model_name="base_conformer",
                    resume=False,
                ),
            )
            base_model = trainers.build_model(
                base_exp, feature_dim=28, secondary_feature_dim=12
            )
            base_ckpt = root / "base.pt"
            trainers.save_checkpoint(
                base_model,
                base_ckpt,
                extra={
                    "epoch": 4,
                    "mert_cache_suffix": ".mert_l2_6_10_16.npy",
                    "secondary_mert_cache_suffix": ".muq.npy",
                },
            )

            # Warm-start a Moonshot model (with offset_head) from baseline checkpoint.
            moon_exp = config.ItgptExperimentConfig(
                dataset=base_exp.dataset,
                model=config.ItgptModelConfig(
                    model_arch="conformer",
                    d_model=32,
                    n_heads=2,
                    n_enc_layers=2,
                    cnn_hidden=8,
                    dropout_rate=0.0,
                    drop_path_rate=0.0,
                    subbeat_skip_dim=16,
                    use_audio_context=True,
                    use_transient_stream=True,
                    use_acoustic_novelty=True,
                    use_global_song_style=True,
                    use_frame_ssl_attention=True,
                    subslot_offset_head=True,
                ),
                run=config.ItgptRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    validation_steps=1,
                    learning_rate=1e-3,
                    asl_gamma_neg=2.0,
                    asl_clip=0.05,
                    subslot_offset_loss_weight=0.5,
                    init_weights_path=str(base_ckpt),
                    model_output_dir=str(root / "moon_out"),
                    callback_root_dir="",
                    model_name="moon_conformer",
                    resume=False,
                ),
            )
            moon_target = trainers.build_model(
                moon_exp, feature_dim=28, secondary_feature_dim=12
            )
            loaded_ep = trainers.load_init_weights(moon_target, base_ckpt)
            self.assertEqual(loaded_ep, 4)

            # Also verify 4D warm-start with beat_mert.layer_gate. prefix.
            m4_base = arch_families.build_arch_model(
                "conformer",
                d_model=16,
                n_heads=2,
                n_layers=1,
                cnn_hidden=4,
                audio_feature_type="mert",
                n_frames_per_beat=48,
                feature_dim=16,
                n_mert_layers=4,
                use_frame_ssl_attention=False,
                subslot_offset_head=False,
            )
            m4_ckpt = root / "m4_base.pt"
            trainers.save_checkpoint(m4_base, m4_ckpt, extra={"epoch": 2})
            m4_moon = arch_families.build_arch_model(
                "conformer",
                d_model=16,
                n_heads=2,
                n_layers=1,
                cnn_hidden=4,
                audio_feature_type="mert",
                n_frames_per_beat=48,
                feature_dim=16,
                n_mert_layers=4,
                use_frame_ssl_attention=True,
                subslot_offset_head=True,
            )
            self.assertEqual(trainers.load_init_weights(m4_moon, m4_ckpt), 2)

            # End-to-end mini train_placement + checkpoint load roundtrip.
            trained = trainers.train_placement(moon_exp, device="cpu", precision="fp32")
            self.assertTrue(trained.use_frame_ssl_attention)
            self.assertTrue(trained.subslot_offset_head)
            saved_ckpt = root / "moon_out" / "moon_conformer.pt"
            self.assertTrue(saved_ckpt.is_file())
            reloaded = trainers.load_placement_model(saved_ckpt, device="cpu")
            self.assertTrue(reloaded.use_frame_ssl_attention)
            self.assertTrue(reloaded.subslot_offset_head)
            self.assertIsNotNone(reloaded.offset_head)

    def test_shipped_moonshot_config_loads_and_builds(self) -> None:
        cfg_path = (
            pathlib.Path(__file__).resolve().parents[2]
            / "configs"
            / "stage1"
            / "s1_conformer_dual_ssl_48f_moonshot_allpad.json"
        )
        self.assertTrue(cfg_path.is_file())
        exp = config.ItgptExperimentConfig.from_json(cfg_path)
        self.assertEqual(exp.dataset.n_frames_per_beat, 48)
        self.assertEqual(exp.dataset.mert_cache_suffix, ".mert_l2_6_10_16.npy")
        self.assertEqual(exp.dataset.secondary_mert_cache_suffix, ".muq.npy")
        self.assertEqual(exp.model.model_arch, "conformer")
        self.assertTrue(exp.model.use_frame_ssl_attention)
        self.assertTrue(exp.model.subslot_offset_head)
        self.assertAlmostEqual(exp.run.asl_gamma_pos, 0.0)
        self.assertAlmostEqual(exp.run.asl_gamma_neg, 2.0)
        self.assertAlmostEqual(exp.run.asl_clip, 0.05)
        self.assertAlmostEqual(exp.run.subslot_offset_loss_weight, 0.5)
        self.assertEqual(
            exp.run.model_name, "s1_conformer_dual_ssl_48f_moonshot_allpad"
        )
        built = trainers.build_model(exp, feature_dim=2048, secondary_feature_dim=1024)
        self.assertTrue(built.use_frame_ssl_attention)
        self.assertTrue(built.subslot_offset_head)
        self.assertIsNotNone(built.offset_head)
        self.assertTrue(built.model_config()["use_frame_ssl_attention"])
        self.assertTrue(built.model_config()["subslot_offset_head"])


if __name__ == "__main__":
    unittest.main()
