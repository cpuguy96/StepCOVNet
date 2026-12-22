from __future__ import annotations

import dataclasses
import json
import pathlib
import tempfile
import unittest

import numpy as np
import torch

from stepcovnet import beat_tracking, runtime
from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.dataset_prep import training_index
from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.slot48 import eval as slot48_eval
from stepcovnet.slot48 import features as ddcl_features
from stepcovnet.stage1 import (
    config,
    constants,
    datasets,
    evaluation,
    loss_weights,
    losses,
    trainers,
)
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage1.models import families as arch_families
from stepcovnet.stage1.models.baselines import encoders
from stepcovnet.stage1.models.baselines import itgpt as models
from tests.stage1._arch_families_helpers import _small_model_kwargs


def _write_single_song_pack(
    root: pathlib.Path,
    *,
    song_id: str,
    split_name: str,
    n_beats: int,
    prim_dim: int,
    sec_dim: int,
    with_spectral48: bool,
    prim_layers: int = 1,
) -> tuple[pathlib.Path, list[training_index.TrainingIndexEntry]]:
    """Create one synthetic song pack with 100 Hz primary MERT + secondary MuQ."""
    song_dir = root / "test_pack" / song_id
    song_dir.mkdir(parents=True, exist_ok=True)
    bpm = 120.0
    beat_sec = 60.0 / bpm
    audio_path = song_dir / f"{song_id}.wav"
    audio_path.write_bytes(b"RIFF")

    n_prim_frames = int((n_beats + 1) * beat_sec * 100) + 7
    n_sec_frames = int((n_beats + 1) * beat_sec * 100) + 3
    rng = np.random.default_rng(7 if split_name == training_index.SPLIT_TRAIN else 19)
    prim_shape = (
        (n_prim_frames, prim_layers, prim_dim)
        if int(prim_layers) > 1
        else (n_prim_frames, prim_dim)
    )
    prim_arr = rng.normal(0.0, 0.25, size=prim_shape).astype(np.float16)
    sec_arr = rng.normal(0.0, 0.25, size=(n_sec_frames, sec_dim)).astype(np.float16)
    np.save(audio_path.with_suffix(".mert_l2_6_10_16.npy"), prim_arr)
    np.save(audio_path.with_suffix(".muq.npy"), sec_arr)

    if with_spectral48:
        spec48 = rng.normal(
            0.0,
            0.1,
            size=(n_beats, constants.N_SLOTS, ddcl_constants.TRANSIENT_FEATURE_DIM),
        ).astype(np.float16)
        np.save(audio_path.with_suffix(".spectral48.npy"), spec48)

    times = [
        0.0,
        0.125 * beat_sec,
        0.25 * beat_sec,
        1.0 * beat_sec,
        (2.0 + 6.0 / 48.0) * beat_sec,
        (3.0 + 18.0 / 48.0) * beat_sec,
        (11.0 + 30.0 / 48.0) * beat_sec,
    ]
    arrow_rows = ["1000", "0100", "0010", "0001", "1000", "0100", "0010"]
    chart_easy = prep_models.ParsedChart(
        summary=prep_models.ChartSummary(
            stepstype="dance-single",
            difficulty="easy",
            difficulty_kind="standard",
            meter=6,
            chart_name="",
            credit="test",
            num_steps=len(times),
        ),
        times_sec=times,
        arrow_rows=arrow_rows,
        column_codes=[64] * len(times),
    )
    chart_hard = prep_models.ParsedChart(
        summary=prep_models.ChartSummary(
            stepstype="dance-single",
            difficulty="hard",
            difficulty_kind="standard",
            meter=11,
            chart_name="",
            credit="test",
            num_steps=len(times),
        ),
        times_sec=times,
        arrow_rows=arrow_rows,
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
        charts=[chart_easy, chart_hard],
        default_chart_index=0,
        available_charts=[],
        audio_filename=f"{song_id}.wav",
        audio_source="music_tag",
        audio_resolved_relpath=f"test_pack/{song_id}/{song_id}.wav",
        warnings=[],
    )
    chart_path = song_dir / f"{song_id}.chart.json"
    chart_path.write_text(json.dumps(pack.as_dict()), encoding="utf-8")

    entries = [
        training_index.TrainingIndexEntry(
            split=split_name,
            normalized_bundle="test_pack",
            normalized_id=song_id,
            chart_index=c_idx,
            output_relpath=f"test_pack/{song_id}",
            difficulty=c_blk.summary.difficulty,
            meter=c_blk.summary.meter,
            num_steps=c_blk.summary.num_steps,
            audio_relpath=f"test_pack/{song_id}/{song_id}.wav",
            chart_relpath=f"test_pack/{song_id}/{song_id}.chart.json",
        )
        for c_idx, c_blk in enumerate((chart_easy, chart_hard))
    ]
    return audio_path, entries


def _write_dual_ssl_dataset(
    root: pathlib.Path,
    *,
    n_beats: int = 12,
    prim_dim: int = 16,
    sec_dim: int = 12,
    with_spectral48: bool = True,
    prim_layers: int = 1,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Create disjoint train and val song packs with MERT + MuQ caches."""
    train_audio, train_entries = _write_single_song_pack(
        root,
        song_id="dual_song_train",
        split_name=training_index.SPLIT_TRAIN,
        n_beats=n_beats,
        prim_dim=prim_dim,
        sec_dim=sec_dim,
        with_spectral48=with_spectral48,
        prim_layers=prim_layers,
    )
    _, val_entries = _write_single_song_pack(
        root,
        song_id="dual_song_val",
        split_name=training_index.SPLIT_VAL,
        n_beats=n_beats,
        prim_dim=prim_dim,
        sec_dim=sec_dim,
        with_spectral48=with_spectral48,
        prim_layers=prim_layers,
    )
    entries = train_entries + val_entries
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
    return idx_path, train_audio


def _make_dual_48f_inputs(
    *,
    batch_size: int = 2,
    n_beats: int = 16,
    n_real: int | None = None,
    feature_dim: int = 32,
    n_frames: int = constants.N_SLOTS,
    with_transient: bool = True,
) -> dict[str, torch.Tensor]:
    rng = np.random.default_rng(123)
    real_beats = n_beats if n_real is None else int(n_real)
    audio = np.zeros((batch_size, n_beats, n_frames, feature_dim), dtype=np.float32)
    audio[:, :real_beats] = rng.normal(
        0.0, 0.5, size=(batch_size, real_beats, n_frames, feature_dim)
    ).astype(np.float32)
    beat_mask = np.zeros((batch_size, n_beats), dtype=np.float32)
    beat_mask[:, :real_beats] = 1.0
    out: dict[str, torch.Tensor] = {
        "audio": torch.from_numpy(audio),
        "bpm": torch.full((batch_size, 1), 135.0, dtype=torch.float32),
        "difficulty": torch.full((batch_size, 1), 1.5, dtype=torch.float32),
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


class DualSslAnd48fTest(unittest.TestCase):
    """Strict unit tests for Dual-SSL fusion, 48-fpb support, and 32nd weights."""

    def test_subdiv_32nd_pos_weight_loss_and_config(self) -> None:
        default_w = loss_weights.subdivision_pos_weights(bce_pos_weight=1.5)
        for idx in constants.INDICES_32ND:
            self.assertAlmostEqual(float(default_w[idx].item()), 1.5, places=6)

        w32 = loss_weights.subdivision_pos_weights(
            bce_pos_weight=1.5,
            quarter_pos_weight=0.8,
            off16_pos_weight=1.2,
            triplet24_pos_weight=1.4,
            subdiv_32nd_pos_weight=2.5,
        )
        self.assertAlmostEqual(float(w32[0].item()), 1.5 * 0.8, places=6)
        self.assertAlmostEqual(float(w32[12].item()), 1.5 * 1.2, places=6)
        self.assertAlmostEqual(float(w32[8].item()), 1.5 * 1.4, places=6)
        for idx in constants.INDICES_32ND:
            self.assertAlmostEqual(float(w32[idx].item()), 1.5 * 2.5, places=6)
        self.assertAlmostEqual(float(w32[1].item()), 1.5, places=6)

        crit_base = losses.ItgptPlacementLoss(bce_pos_weight=1.0)
        crit_32 = losses.ItgptPlacementLoss(
            bce_pos_weight=1.0, subdiv_32nd_pos_weight=3.0
        )
        logits = torch.zeros((1, 2, constants.N_SLOTS), dtype=torch.float32)
        mask = torch.ones((1, 2), dtype=torch.float32)
        t_quarter = torch.zeros_like(logits)
        t_quarter[0, 0, 0] = 1.0
        torch.testing.assert_close(
            crit_base(logits, t_quarter, mask), crit_32(logits, t_quarter, mask)
        )
        t_32nd = torch.zeros_like(logits)
        t_32nd[0, 0, constants.INDICES_32ND[0]] = 1.0
        self.assertGreater(
            float(crit_32(logits, t_32nd, mask).item()),
            float(crit_base(logits, t_32nd, mask).item()),
        )

        with self.assertRaises(ValueError):
            losses.ItgptPlacementLoss(subdiv_32nd_pos_weight=0.0)
        with self.assertRaises(ValueError):
            config.ItgptRunConfig(subdiv_32nd_pos_weight=-0.5)
        self.assertAlmostEqual(config.ItgptRunConfig().subdiv_32nd_pos_weight, 1.0)

    def test_backward_compatibility_defaults_24f_single_ssl(self) -> None:
        exp_default = config.ItgptDatasetConfig(
            training_index_path="x.json",
            audio_feature_type="mert",
            n_frames_per_beat=24,
        )
        self.assertEqual(exp_default.n_frames_per_beat, 24)
        self.assertEqual(exp_default.secondary_mert_cache_suffix, "")
        with self.assertRaises(ValueError):
            config.ItgptDatasetConfig(
                training_index_path="x.json",
                audio_feature_type="logmel",
                secondary_mert_cache_suffix=".muq.npy",
            )
        with self.assertRaises(ValueError):
            config.ItgptDatasetConfig(
                training_index_path="x.json",
                audio_feature_type="mert",
                n_frames_per_beat=16,
            )

        for arch in (
            arch_families.ARCH_CONFORMER,
            arch_families.ARCH_BIGLA_CONFORMER,
            arch_families.ARCH_DELTANET_CONFORMER,
            arch_families.ARCH_ITGPT_V2,
            arch_families.ARCH_STAGE1_AXIAL_2D,
            arch_families.ARCH_STAGE1_SELECTIVE_SSM,
            arch_families.ARCH_SUBBEAT_UNET_BIGRU,
            arch_families.ARCH_UNET_BIGLA,
            arch_families.ARCH_UNET_DELTANET,
        ):
            with self.subTest(arch=arch):
                m = arch_families.build_arch_model(arch, **_small_model_kwargs(arch))
                self.assertEqual(m.n_frames_per_beat, constants.CNN_FRAMES_OUT)
                self.assertEqual(m.secondary_feature_dim, 0)
                cfg = m.model_config()
                self.assertEqual(cfg["n_frames_per_beat"], 24)
                self.assertNotIn("secondary_feature_dim", cfg)
                assert m.beat_mert is not None
                self.assertIsNone(m.beat_mert.sec_norm)
                self.assertIsNone(m.beat_mert.sec_proj0)
                self.assertIsNone(m.beat_mert.fusion_gate)

        # Single-SSL state dict keys and outputs remain 100% bit-identical.
        runtime.set_seed(0)
        enc_default = encoders.ItgptBeatMertEncoder(16, 24, dropout_rate=0.0).eval()
        runtime.set_seed(0)
        enc_explicit = encoders.ItgptBeatMertEncoder(
            16, 24, dropout_rate=0.0, secondary_feature_dim=0
        ).eval()
        self.assertEqual(
            list(enc_default.state_dict().keys()),
            list(enc_explicit.state_dict().keys()),
        )
        x = torch.randn(2, 24, 16)
        with torch.no_grad():
            torch.testing.assert_close(
                enc_default(x), enc_explicit(x), atol=0.0, rtol=0.0
            )

    def test_dual_ssl_encoder_fusion_and_grad_flow(self) -> None:
        with self.assertRaises(ValueError):
            encoders.ItgptBeatMertEncoder(16, 24, secondary_feature_dim=-1)
        with self.assertRaises(ValueError):
            encoders.ItgptBeatMertEncoder(16, 24, secondary_feature_dim=16)

        enc = encoders.ItgptBeatMertEncoder(
            28,
            32,
            dropout_rate=0.0,
            mert_time_mask_max_frames=4,
            mert_channel_dropout=0.1,
            mert_time_mask_preserve_downbeat=True,
            secondary_feature_dim=12,
        )
        self.assertEqual(enc.primary_feature_dim, 16)
        self.assertEqual(enc.secondary_feature_dim, 12)
        assert enc.sec_norm is not None
        assert enc.sec_proj0 is not None
        assert enc.fusion_gate is not None

        enc.train()
        x = torch.randn(4, constants.N_SLOTS, 28)
        out = enc(x)
        self.assertEqual(tuple(out.shape), (4, constants.N_SLOTS, 32))
        self.assertTrue(torch.isfinite(out).all())
        out.square().mean().backward()
        for name, param in enc.named_parameters():
            self.assertIsNotNone(param.grad, msg=f"missing grad for {name}")
            self.assertTrue(torch.isfinite(param.grad).all(), msg=name)

    def test_ddcl_features_dual_ssl_48f_and_layer_fusion(self) -> None:
        beat_times = np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64)
        prim_2d = np.arange(200 * 16, dtype=np.float32).reshape(200, 16)
        sec_2d = np.arange(190 * 12, dtype=np.float16).reshape(190, 12)
        fused = ddcl_features.beats_to_dual_ssl_tensor(
            prim_2d,
            sec_2d,
            beat_times,
            n_frames=constants.N_SLOTS,
            out_dtype=np.float16,
        )
        self.assertEqual(fused.shape, (3, constants.N_SLOTS, 28))
        self.assertEqual(fused.dtype, np.float16)

        # Mixed rank (4D stacked layers + 3D combined) reduces layers cleanly.
        prim_4d = np.ones((3, constants.N_SLOTS, 4, 16), dtype=np.float32)
        sec_3d = np.full((3, constants.N_SLOTS, 12), 2.0, dtype=np.float32)
        mixed_fused = ddcl_features.fuse_beat_ssl_tensors(prim_4d, sec_3d)
        self.assertEqual(mixed_fused.shape, (3, constants.N_SLOTS, 28))
        np.testing.assert_allclose(mixed_fused[..., :16], 1.0)
        np.testing.assert_allclose(mixed_fused[..., 16:], 2.0)

        with self.assertRaises(ValueError):
            ddcl_features.fuse_beat_ssl_tensors(
                np.zeros((3, 24, 16)), np.zeros((3, 48, 12))
            )

    def test_all_arch_families_48f_dual_ssl_parity_and_padding_invariance(self) -> None:
        f48_arches = (
            arch_families.ARCH_CONFORMER,
            arch_families.ARCH_BIGLA_CONFORMER,
            arch_families.ARCH_DELTANET_CONFORMER,
            arch_families.ARCH_ITGPT_V2,
            arch_families.ARCH_STAGE1_AXIAL_2D,
            arch_families.ARCH_STAGE1_SELECTIVE_SSM,
            arch_families.ARCH_SUBBEAT_UNET_BIGRU,
            arch_families.ARCH_UNET_BIGLA,
            arch_families.ARCH_UNET_DELTANET,
        )
        for arch in f48_arches:
            with self.subTest(arch=arch):
                torch.manual_seed(0)
                kw = _small_model_kwargs(
                    arch,
                    feature_dim=32,
                    secondary_feature_dim=12,
                    n_frames_per_beat=constants.N_SLOTS,
                    use_audio_context=True,
                    use_transient_stream=True,
                    use_acoustic_novelty=True,
                    beat_aux_head=True,
                    hold_event_head=True,
                    beat_vocab_size=8,
                    beat_transition_head=True,
                )
                if arch != arch_families.ARCH_SUBBEAT_UNET_BIGRU:
                    kw["drop_path_rate"] = 0.0
                if arch in (
                    arch_families.ARCH_CONFORMER,
                    arch_families.ARCH_BIGLA_CONFORMER,
                    arch_families.ARCH_DELTANET_CONFORMER,
                    arch_families.ARCH_STAGE1_AXIAL_2D,
                    arch_families.ARCH_STAGE1_SELECTIVE_SSM,
                    arch_families.ARCH_UNET_DELTANET,
                ):
                    kw["use_global_song_style"] = True
                model = arch_families.build_arch_model(arch, **kw)
                self.assertEqual(model.n_frames_per_beat, constants.N_SLOTS)
                self.assertEqual(model.secondary_feature_dim, 12)

                model.train()
                inp = _make_dual_48f_inputs(
                    batch_size=1,
                    n_beats=64 if arch == arch_families.ARCH_ITGPT_V2 else 16,
                    n_real=10,
                    feature_dim=32,
                    n_frames=constants.N_SLOTS,
                )
                logits, aux = model.forward_with_aux(inp)
                self.assertEqual(
                    tuple(logits.shape),
                    (1, inp["audio"].shape[1], constants.N_SLOTS),
                )
                self.assertTrue(torch.isfinite(logits).all())
                assert aux is not None
                self.assertIn("beat_vocab_logits", aux)
                self.assertIn("hold_start_logits", aux)
                loss = logits.square().mean() + sum(
                    v.square().mean() for v in aux.values()
                )
                loss.backward()
                for name, p in model.named_parameters():
                    if p.requires_grad:
                        self.assertIsNotNone(p.grad, msg=f"{arch}: missing grad {name}")

                # Tail-padding invariance check in eval mode.
                model.eval()
                inp_short = _make_dual_48f_inputs(
                    batch_size=1,
                    n_beats=64 if arch == arch_families.ARCH_ITGPT_V2 else 12,
                    n_real=10,
                    feature_dim=32,
                    n_frames=constants.N_SLOTS,
                )
                inp_long = _make_dual_48f_inputs(
                    batch_size=1,
                    n_beats=64 if arch == arch_families.ARCH_ITGPT_V2 else 20,
                    n_real=10,
                    feature_dim=32,
                    n_frames=constants.N_SLOTS,
                )
                inp_long_perturbed = {
                    k: (v.clone() if torch.is_tensor(v) else v)
                    for k, v in inp_long.items()
                }
                inp_long_perturbed["audio"][:, 10:] = 1234.0
                with torch.no_grad():
                    out_short = model.forward_logits(inp_short)[:, :10]
                    out_long = model.forward_logits(inp_long)[:, :10]
                    out_long_perturbed = model.forward_logits(inp_long_perturbed)[
                        :, :10
                    ]
                # Exact zero leakage under extreme tail perturbation; cross-length
                # float32 GEMM summation order varies by ~1.7e-5 (bigla_conformer).
                torch.testing.assert_close(
                    out_long, out_long_perturbed, atol=0.0, rtol=0.0
                )
                torch.testing.assert_close(out_short, out_long, atol=5e-5, rtol=1e-4)

        # Legacy ItgptPlacementModel remains 24f for MERT.
        with self.assertRaises(ValueError):
            models.build_itgpt_placement_model(
                d_model=32,
                n_heads=4,
                audio_feature_type="mert",
                n_frames_per_beat=constants.N_SLOTS,
            )

    def test_datasets_eager_and_lazy_dual_ssl_48f_and_checkpoint_roundtrip(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            idx_path, _ = _write_dual_ssl_dataset(
                root, n_beats=12, prim_dim=16, sec_dim=12
            )

            for lazy_size in (0, 4):
                with self.subTest(lazy_size=lazy_size):
                    d_cfg = config.ItgptDatasetConfig(
                        training_index_path=str(idx_path),
                        data_root=str(root),
                        batch_size=2,
                        max_beats=64,
                        audio_feature_type="mert",
                        n_frames_per_beat=48,
                        mert_cache_suffix=".mert_l2_6_10_16.npy",
                        secondary_mert_cache_suffix=".muq.npy",
                        transient_cache_suffix=".spectral48.npy",
                        difficulty_source="density",
                        lazy_mert_cache_size=lazy_size,
                        mert_cache_dtype="float16",
                    )
                    charts = datasets.load_split_charts(d_cfg, "train")
                    self.assertEqual(len(charts), 2)
                    self.assertEqual(
                        datasets.resolve_secondary_feature_dim(charts, d_cfg), 12
                    )
                    self.assertEqual(charts[0].beat_audio.shape, (12, 48, 28))
                    self.assertEqual(charts[0].beat_audio.dtype, np.float16)
                    assert charts[0].transient_features is not None
                    self.assertEqual(charts[0].transient_features.shape, (12, 48, 32))
                    # 32nd-note slots [6, 18] are populated in targets.
                    self.assertEqual(float(charts[0].slots[2, 6]), 1.0)
                    self.assertEqual(float(charts[0].slots[3, 18]), 1.0)

                    # Audio grounding corruptions work identically on fused Dual-SSL charts.
                    z_chart = slot48_eval.corrupt_chart_audio(charts[0], "zeros")
                    self.assertEqual(float(np.abs(z_chart.beat_audio).max()), 0.0)
                    s_chart = slot48_eval.corrupt_chart_audio(
                        charts[0], "shuffle", seed=0
                    )
                    self.assertEqual(
                        s_chart.beat_audio.shape, charts[0].beat_audio.shape
                    )

            # End-to-end mini train_placement + checkpoint load + slot48/grounding eval.
            exp = config.ItgptExperimentConfig(
                dataset=config.ItgptDatasetConfig(
                    training_index_path=str(idx_path),
                    data_root=str(root),
                    batch_size=2,
                    max_beats=64,
                    audio_feature_type="mert",
                    n_frames_per_beat=48,
                    mert_cache_suffix=".mert_l2_6_10_16.npy",
                    secondary_mert_cache_suffix=".muq.npy",
                    transient_cache_suffix=".spectral48.npy",
                    difficulty_source="density",
                    lazy_mert_cache_size=4,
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
                    subbeat_skip_multiscale=True,
                    subbeat_skip_film=True,
                    use_audio_context=True,
                    use_transient_stream=True,
                    use_acoustic_novelty=True,
                    use_global_song_style=True,
                    beat_aux_head=True,
                    hold_event_head=True,
                    beat_vocab_size=4,
                    beat_cardinality_head=True,
                    beat_transition_head=True,
                ),
                run=config.ItgptRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    validation_steps=1,
                    learning_rate=1e-3,
                    eval_slot_f1_every=1,
                    subdiv_32nd_pos_weight=2.0,
                    beat_aux_loss_weight=0.1,
                    hold_event_loss_weight=0.1,
                    beat_vocab_loss_weight=0.1,
                    beat_cardinality_loss_weight=0.1,
                    beat_transition_loss_weight=0.1,
                    timing_kernel_dice_weight=0.1,
                    timing_emd_loss_weight=0.05,
                    timing_peak_sharpness_weight=0.05,
                    model_output_dir=str(root / "out"),
                    callback_root_dir="",
                    model_name="dual48_smoke",
                    resume=False,
                ),
            )
            trained = trainers.train_placement(exp, device="cpu", precision="fp32")
            self.assertEqual(trained.n_frames_per_beat, 48)
            self.assertEqual(trained.secondary_feature_dim, 12)
            ckpt_path = root / "out" / "dual48_smoke.pt"
            self.assertTrue(ckpt_path.is_file())

            reloaded = trainers.load_placement_model(ckpt_path, device="cpu")
            self.assertEqual(reloaded.n_frames_per_beat, 48)
            self.assertEqual(reloaded.secondary_feature_dim, 12)
            self.assertEqual(reloaded.mert_cache_suffix, ".mert_l2_6_10_16.npy")
            self.assertEqual(reloaded.secondary_mert_cache_suffix, ".muq.npy")

            val_charts = datasets.load_split_charts(exp.dataset, "val")
            p_trained = evaluation.predict_chart_slots(
                trained, val_charts[0], max_beats=64
            )
            p_reloaded = evaluation.predict_chart_slots(
                reloaded, val_charts[0], max_beats=64
            )
            np.testing.assert_allclose(p_trained, p_reloaded, atol=1e-5)

            grounding = evaluation.evaluate_audio_grounding(
                reloaded, val_charts, max_beats=64, device=torch.device("cpu")
            )
            self.assertEqual(grounding.n_charts, 2)

    def test_shipped_colab_dual_ssl_48f_config_loads_and_builds(self) -> None:
        cfg_path = (
            pathlib.Path(__file__).resolve().parents[2]
            / "configs"
            / "stage1"
            / "s1_conformer_dual_ssl_48f_allpad.json"
        )
        self.assertTrue(cfg_path.is_file())
        exp = config.ItgptExperimentConfig.from_json(cfg_path)
        self.assertEqual(exp.dataset.n_frames_per_beat, 48)
        self.assertEqual(exp.dataset.mert_cache_suffix, ".mert_l2_6_10_16.npy")
        self.assertEqual(exp.dataset.secondary_mert_cache_suffix, ".muq.npy")
        self.assertEqual(exp.dataset.transient_cache_suffix, ".spectral48.npy")
        self.assertEqual(exp.model.model_arch, "conformer")
        self.assertFalse(exp.dataset.preserve_primary_layers)
        self.assertTrue(exp.run.jit_compile)
        self.assertAlmostEqual(exp.run.subdiv_32nd_pos_weight, 2.0)
        self.assertIn("stage1_kd_teacher_v5", exp.run.kd_teacher_probs_path)

        built = trainers.build_model(exp, feature_dim=2048, secondary_feature_dim=1024)
        self.assertEqual(built.n_frames_per_beat, 48)
        self.assertEqual(built.feature_dim, 2048)
        self.assertEqual(built.secondary_feature_dim, 1024)
        self.assertFalse(built.preserve_primary_layers)
        self.assertNotIn("preserve_primary_layers", built.model_config())
        self.assertEqual(built.model_config()["secondary_feature_dim"], 1024)
        self.assertEqual(built.model_config()["n_frames_per_beat"], 48)

    def test_preserve_primary_layers_roundtrip_grounding_and_beat_tracking_parity(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            n_beats, n_layers, prim_dim, sec_dim = 12, 4, 8, 6
            idx_path, _ = _write_dual_ssl_dataset(
                root,
                n_beats=n_beats,
                prim_dim=prim_dim,
                sec_dim=sec_dim,
                with_spectral48=False,
                prim_layers=n_layers,
            )
            val_audio_path = root / "test_pack" / "dual_song_val" / "dual_song_val.wav"
            beat_sec = 0.5
            beat_grid = beat_tracking.BeatGrid(
                beat_times=np.arange(n_beats, dtype=np.float64) * beat_sec,
                downbeat_times=np.arange(0, n_beats, 4, dtype=np.float64) * beat_sec,
                bpm=120.0,
                tracker="beat_this",
            )

            for preserve in (True, False):
                with self.subTest(preserve_primary_layers=preserve):
                    out_dir = root / f"out_{int(preserve)}"
                    exp = config.ItgptExperimentConfig(
                        dataset=config.ItgptDatasetConfig(
                            training_index_path=str(idx_path),
                            data_root=str(root),
                            batch_size=2,
                            max_beats=64,
                            audio_feature_type="mert",
                            n_frames_per_beat=48,
                            mert_cache_suffix=".mert_l2_6_10_16.npy",
                            secondary_mert_cache_suffix=".muq.npy",
                            preserve_primary_layers=preserve,
                            difficulty_source="density",
                            lazy_mert_cache_size=4,
                            mert_cache_dtype="float32",
                        ),
                        model=config.ItgptModelConfig(
                            model_arch="conformer",
                            d_model=24,
                            n_heads=2,
                            n_enc_layers=1,
                            cnn_hidden=4,
                            dropout_rate=0.0,
                            drop_path_rate=0.0,
                            subbeat_skip_dim=12,
                            use_audio_context=True,
                            use_acoustic_novelty=True,
                            use_frame_ssl_attention=True,
                        ),
                        run=config.ItgptRunConfig(
                            epoch=1,
                            steps_per_epoch=2,
                            validation_steps=1,
                            learning_rate=1e-3,
                            eval_slot_f1_every=1,
                            model_output_dir=str(out_dir),
                            callback_root_dir="",
                            model_name="packed4d_smoke",
                            resume=False,
                        ),
                    )
                    val_charts = datasets.load_split_charts(exp.dataset, "val")
                    f_dim, m_layers, s_dim = datasets.resolve_ssl_feature_layout(
                        val_charts, exp.dataset
                    )
                    expected_channels = (
                        n_layers * prim_dim + sec_dim
                        if preserve
                        else prim_dim + sec_dim
                    )
                    self.assertEqual(
                        val_charts[0].beat_audio.shape,
                        (n_beats, constants.N_SLOTS, expected_channels),
                    )
                    self.assertEqual(
                        (f_dim, m_layers, s_dim),
                        (
                            prim_dim + sec_dim,
                            n_layers if preserve else 1,
                            sec_dim,
                        ),
                    )

                    trained = trainers.train_placement(
                        exp, device="cpu", precision="fp32"
                    )
                    self.assertEqual(trained.feature_dim, prim_dim + sec_dim)
                    self.assertEqual(trained.secondary_feature_dim, sec_dim)
                    self.assertEqual(trained.n_mert_layers, n_layers if preserve else 1)
                    self.assertEqual(bool(trained.preserve_primary_layers), preserve)
                    if preserve:
                        self.assertTrue(
                            trained.model_config()["preserve_primary_layers"]
                        )
                    else:
                        self.assertNotIn(
                            "preserve_primary_layers", trained.model_config()
                        )

                    for ckpt_name in (
                        "packed4d_smoke.pt",
                        "best_slot_f1.pt",
                        "best.pt",
                    ):
                        ckpt_path = out_dir / ckpt_name
                        self.assertTrue(ckpt_path.is_file(), ckpt_name)
                        reloaded = trainers.load_placement_model(
                            ckpt_path, device="cpu"
                        )
                        self.assertEqual(
                            bool(getattr(reloaded, "preserve_primary_layers", False)),
                            preserve,
                        )
                        self.assertEqual(
                            reloaded.mert_cache_suffix, ".mert_l2_6_10_16.npy"
                        )
                        self.assertEqual(
                            reloaded.secondary_mert_cache_suffix, ".muq.npy"
                        )

                    reloaded = trainers.load_placement_model(
                        out_dir / "packed4d_smoke.pt", device="cpu"
                    )
                    p_trained = evaluation.predict_chart_slots(
                        trained, val_charts[0], max_beats=64
                    )
                    p_reloaded = evaluation.predict_chart_slots(
                        reloaded, val_charts[0], max_beats=64
                    )
                    np.testing.assert_allclose(p_trained, p_reloaded, atol=1e-6)

                    grounding = evaluation.evaluate_audio_grounding(
                        reloaded,
                        val_charts,
                        max_beats=64,
                        device=torch.device("cpu"),
                        none_predictions=[
                            p_reloaded,
                            evaluation.predict_chart_slots(
                                reloaded, val_charts[1], max_beats=64
                            ),
                        ],
                    )
                    self.assertEqual(grounding.n_charts, 2)
                    self.assertTrue(
                        np.isfinite(grounding.conditions["none"].slot_f1_at_05)
                    )

                    bt_primary, bt_by_nf, bt_by_sfx_nf = (
                        stage1_inference.prepare_beat_ssl_for_onset_model(
                            str(val_audio_path),
                            beat_grid,
                            reloaded,
                            mert_layers=(2, 6, 10, 16),
                            mert_cache_suffix=".mert_l2_6_10_16.npy",
                            device="cpu",
                            use_mert_cache=True,
                        )
                    )
                    self.assertEqual(
                        bt_primary.shape,
                        (n_beats, constants.N_SLOTS, expected_channels),
                    )
                    np.testing.assert_allclose(
                        bt_primary, val_charts[0].beat_audio, atol=1e-6
                    )
                    self.assertIn(48, bt_by_nf)
                    self.assertIn((".mert_l2_6_10_16.npy+.muq.npy", 48), bt_by_sfx_nf)

                    bt_chart = dataclasses.replace(val_charts[0], beat_audio=bt_primary)
                    p_beat_tracking = evaluation.predict_chart_slots(
                        reloaded, bt_chart, max_beats=64
                    )
                    np.testing.assert_allclose(p_beat_tracking, p_reloaded, atol=1e-6)

    def test_t4_dual_ssl_48f_configs_cap_cache_and_disable_t4_inductor(self) -> None:
        repo_root = pathlib.Path(__file__).resolve().parents[2]
        for cfg_name in (
            "s1_conformer_dual_ssl_48f_kdv6_t4.json",
            "s1_bigla_conformer_dual_ssl_48f_kdv6_t4.json",
            "s1_unet_deltanet_dual_ssl_48f_kdv6_t4.json",
        ):
            exp = config.ItgptExperimentConfig.from_json(
                repo_root / "configs" / "stage1" / cfg_name
            )
            self.assertGreater(exp.dataset.lazy_mert_cache_size, 0, cfg_name)
            self.assertLessEqual(exp.dataset.lazy_mert_cache_size, 24, cfg_name)
            self.assertFalse(exp.run.jit_compile, cfg_name)
            if cfg_name == "s1_unet_deltanet_dual_ssl_48f_kdv6_t4.json":
                self.assertEqual(exp.dataset.batch_size, 2, cfg_name)
                self.assertEqual(exp.run.gradient_accumulation_steps, 2, cfg_name)
                self.assertEqual(exp.dataset.lazy_mert_cache_size, 16, cfg_name)

    def test_predict_charts_lazy_eval_preserves_locality_and_parity(self) -> None:
        from stepcovnet.stage1.evaluation import predict as eval_predict
        from stepcovnet.stage1.evaluation import shared_prefix as eval_shared_prefix

        exp = config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(
                training_index_path="idx.json",
                max_beats=128,
                audio_feature_type="mert",
                n_frames_per_beat=48,
                mert_cache_suffix=".mert_l2_6_10_16.npy",
                secondary_mert_cache_suffix=".muq.npy",
            ),
            model=config.ItgptModelConfig(
                model_arch="conformer",
                d_model=24,
                n_heads=2,
                n_enc_layers=1,
                cnn_hidden=4,
                dropout_rate=0.0,
                drop_path_rate=0.0,
                subbeat_skip_dim=12,
            ),
        )
        mdl = trainers.build_model(exp, feature_dim=16, secondary_feature_dim=8)
        mdl.eval()
        rng = np.random.default_rng(19)
        eager_charts: list[ddcl_datasets.DdclChart] = []
        lazy_charts: list[ddcl_datasets.DdclChart] = []
        eval_cache = ddcl_datasets.LazyMertBeatCache(max_songs=4)
        load_counts: dict[str, int] = {}

        song_audios = [
            rng.normal(0.0, 1.0, size=(72, 48, 16)).astype(np.float16) for _ in range(4)
        ]

        # Interleave 4 songs across different beat buckets so naive bucket-first
        # evaluation with max_songs=4 would visit across buckets.
        for d_idx in range(2):
            for s_idx in range(4):
                nb = 24 if d_idx == 0 else 72
                sk = f"pack/song_{s_idx}"
                song_audio = song_audios[s_idx]
                slots = np.zeros((nb, constants.N_SLOTS), dtype=np.float32)
                stream = np.zeros((nb, ddcl_constants.STREAM_DIM), dtype=np.float32)
                stream[:, 1] = 140.0 + s_idx

                def _load_song(
                    _sk: str = sk,
                    _arr: np.ndarray = song_audio,
                ) -> np.ndarray:
                    load_counts[_sk] = load_counts.get(_sk, 0) + 1
                    return _arr

                def _resolve(
                    _sk: str = sk,
                    _nb: int = nb,
                    _fn=_load_song,
                ) -> np.ndarray:
                    return eval_cache.get_or_load(_sk, _fn)[:_nb]

                eager_charts.append(
                    ddcl_datasets.DdclChart(
                        song_key=sk,
                        difficulty=f"d{d_idx}",
                        meter=5 + d_idx,
                        beat_audio=song_audio[:nb],
                        stream=stream,
                        slots=slots,
                        memlen=0,
                    )
                )
                lazy_charts.append(
                    ddcl_datasets.DdclChart(
                        song_key=sk,
                        difficulty=f"d{d_idx}",
                        meter=5 + d_idx,
                        beat_audio=np.empty(0, dtype=np.float16),
                        stream=stream,
                        slots=slots,
                        memlen=0,
                        _beat_audio_loader=_resolve,
                    )
                )

        eager_preds, _, _ = eval_predict.predict_charts_slots_and_holds(
            mdl, eager_charts, max_beats=128, batch_size=2
        )
        lazy_preds, _, _ = eval_predict.predict_charts_slots_and_holds(
            mdl, lazy_charts, max_beats=128, batch_size=2
        )
        self.assertEqual(load_counts, {f"pack/song_{i}": 1 for i in range(4)})
        for ep, lp in zip(eager_preds, lazy_preds, strict=True):
            np.testing.assert_allclose(lp, ep, atol=1e-5)

        # Shared song_key + n_beats lazy charts share the underlying buffer base.
        same_a, same_b = (
            lazy_charts[0],
            dataclasses.replace(lazy_charts[0], difficulty="d9"),
        )
        self.assertTrue(eval_shared_prefix._charts_share_audio_inputs([same_a, same_b]))


if __name__ == "__main__":
    unittest.main()
