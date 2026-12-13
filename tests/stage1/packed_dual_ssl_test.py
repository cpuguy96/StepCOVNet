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
from stepcovnet.slot48 import features as ddcl_features
from stepcovnet.stage1 import config, constants, datasets
from stepcovnet.stage1.models import families as arch_families
from stepcovnet.stage1.models.baselines import encoders
from stepcovnet.stage1.models.baselines import itgpt as models
from stepcovnet.stage1.trainers import checkpoints
from tests.stage1._arch_families_helpers import _small_model_kwargs


def _write_4d_primary_3d_secondary_pack(
    root: pathlib.Path,
    *,
    n_beats: int = 8,
    n_layers: int = 4,
    prim_dim: int = 8,
    sec_dim: int = 6,
) -> pathlib.Path:
    song_id = "packed_song"
    song_dir = root / "test_pack" / song_id
    song_dir.mkdir(parents=True, exist_ok=True)
    bpm = 120.0
    beat_sec = 60.0 / bpm
    audio_path = song_dir / f"{song_id}.wav"
    audio_path.write_bytes(b"RIFF")

    n_frames_100hz = int((n_beats + 1) * beat_sec * 100) + 5
    rng = np.random.default_rng(37)
    prim = rng.normal(0.0, 0.3, size=(n_frames_100hz, n_layers, prim_dim)).astype(
        np.float16
    )
    sec = rng.normal(0.0, 0.3, size=(n_frames_100hz, sec_dim)).astype(np.float16)
    np.save(audio_path.with_suffix(".mert_l2_6_10_16.npy"), prim)
    np.save(audio_path.with_suffix(".muq.npy"), sec)

    times = [0.0, 0.5 * beat_sec, 2.0 * beat_sec]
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
        arrow_rows=["1000", "0100", "0010"],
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
    entry = training_index.TrainingIndexEntry(
        split=training_index.SPLIT_TRAIN,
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
    idx_path = root / "training_index.json"
    idx_obj = training_index.TrainingIndex(
        schema_version=prep_constants.SCHEMA_VERSION,
        output_dir=str(root),
        split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
        split_seed=42,
        val_fraction=0.1,
        created_at="2026-12-06T00:00:00Z",
        counts=training_index.counts_from_entries([entry]),
        entries=[entry],
    )
    training_index.save_training_index(idx_obj, idx_path)
    return idx_path


class PackedDualSslTest(unittest.TestCase):
    """Tests for packed 4D-primary + 3D-secondary Dual-SSL layout."""

    def test_fuse_beat_ssl_tensors_preserve_primary_layers_and_default_off(
        self,
    ) -> None:
        rng = np.random.default_rng(7)
        prim = rng.normal(0.0, 1.0, size=(3, 48, 4, 8)).astype(np.float16)
        sec = rng.normal(0.0, 1.0, size=(3, 48, 6)).astype(np.float16)

        # Default OFF: mean-pools 4D prim -> (3, 48, 8 + 6).
        fused_default = ddcl_features.fuse_beat_ssl_tensors(prim, sec)
        self.assertEqual(fused_default.shape, (3, 48, 14))
        self.assertEqual(fused_default.dtype, np.float16)

        # Packed ON: flattens 4D prim -> (3, 48, 4*8 + 6) without broadcasting sec.
        fused_packed = ddcl_features.fuse_beat_ssl_tensors(
            prim, sec, preserve_primary_layers=True
        )
        self.assertEqual(fused_packed.shape, (3, 48, 38))
        self.assertEqual(fused_packed.dtype, np.float16)
        np.testing.assert_array_equal(fused_packed[..., :32], prim.reshape(3, 48, 32))
        np.testing.assert_array_equal(fused_packed[..., 32:], sec)

        # Mismatched 4D secondary (L_sec=2 != L_prim=4) with preserve_primary_layers=True.
        sec_2l = rng.normal(0.0, 1.0, size=(3, 48, 2, 6)).astype(np.float32)
        fused_mismatched = ddcl_features.fuse_beat_ssl_tensors(
            prim, sec_2l, dtype=np.float32, preserve_primary_layers=True
        )
        self.assertEqual(fused_mismatched.shape, (3, 48, 38))
        np.testing.assert_allclose(
            fused_mismatched[..., 32:], sec_2l.mean(axis=2), atol=1e-6
        )

    def test_datasets_load_split_charts_eager_and_lazy_packed_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_4d_primary_3d_secondary_pack(root)
            cfg_off = config.ItgptDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type=ddcl_constants.AUDIO_FEATURE_MERT,
                n_frames_per_beat=48,
                mert_cache_suffix=".mert_l2_6_10_16.npy",
                secondary_mert_cache_suffix=".muq.npy",
                mert_cache_dtype=ddcl_constants.MERT_CACHE_DTYPE_FLOAT16,
                preserve_primary_layers=False,
            )
            charts_off = datasets.load_split_charts(cfg_off, training_index.SPLIT_TRAIN)
            self.assertEqual(charts_off[0].beat_audio.shape, (3, 48, 14))
            self.assertEqual(
                datasets.resolve_secondary_feature_dim(charts_off, cfg_off), 6
            )

            cfg_on = config.ItgptDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type=ddcl_constants.AUDIO_FEATURE_MERT,
                n_frames_per_beat=48,
                mert_cache_suffix=".mert_l2_6_10_16.npy",
                secondary_mert_cache_suffix=".muq.npy",
                mert_cache_dtype=ddcl_constants.MERT_CACHE_DTYPE_FLOAT16,
                preserve_primary_layers=True,
            )
            charts_on = datasets.load_split_charts(cfg_on, training_index.SPLIT_TRAIN)
            self.assertEqual(charts_on[0].beat_audio.shape, (3, 48, 4 * 8 + 6))
            self.assertEqual(
                datasets.resolve_secondary_feature_dim(charts_on, cfg_on), 6
            )

            cfg_lazy = config.ItgptDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type=ddcl_constants.AUDIO_FEATURE_MERT,
                n_frames_per_beat=48,
                mert_cache_suffix=".mert_l2_6_10_16.npy",
                secondary_mert_cache_suffix=".muq.npy",
                mert_cache_dtype=ddcl_constants.MERT_CACHE_DTYPE_FLOAT16,
                lazy_mert_cache_size=4,
                preserve_primary_layers=True,
            )
            charts_lazy = datasets.load_split_charts(
                cfg_lazy, training_index.SPLIT_TRAIN
            )
            self.assertEqual(charts_lazy[0].beat_audio.shape, (3, 48, 4 * 8 + 6))
            np.testing.assert_array_equal(
                charts_lazy[0].beat_audio, charts_on[0].beat_audio
            )

    def test_encoder_and_model_packed_parity_and_layer_gate_grad(self) -> None:
        n_layers, d1, d2 = 4, 8, 6
        x_prim = torch.randn(3, 24, n_layers, d1)
        x_sec = torch.randn(3, 24, d2)
        x_unpacked_4d = torch.cat(
            [x_prim, x_sec.unsqueeze(-2).expand(-1, -1, n_layers, -1)], dim=-1
        )
        x_packed_3d = torch.cat([x_prim.reshape(3, 24, n_layers * d1), x_sec], dim=-1)

        for use_attn in (False, True):
            with self.subTest(use_frame_ssl_attention=use_attn):
                runtime.set_seed(13)
                enc = encoders.ItgptBeatMertEncoder(
                    feature_dim=d1 + d2,
                    d_model=16,
                    dropout_rate=0.0,
                    n_mert_layers=n_layers,
                    secondary_feature_dim=d2,
                    use_frame_ssl_attention=use_attn,
                ).eval()
                if use_attn:
                    assert enc.layer_gate is not None
                    with torch.no_grad():
                        enc.layer_gate.weight.normal_(0.0, 0.25)
                        enc.layer_gate.bias.normal_(0.0, 0.1)
                with torch.no_grad():
                    y_unpacked = enc(x_unpacked_4d)
                    y_packed = enc(x_packed_3d)
                torch.testing.assert_close(y_packed, y_unpacked, atol=1e-6, rtol=1e-6)

        # Gradient flow into layer_gate, layer_logits, and fusion_gate on packed 3D.
        enc_grad = encoders.ItgptBeatMertEncoder(
            feature_dim=d1 + d2,
            d_model=16,
            dropout_rate=0.0,
            n_mert_layers=n_layers,
            secondary_feature_dim=d2,
            use_frame_ssl_attention=True,
            mert_time_mask_max_frames=4,
            mert_channel_dropout=0.1,
        ).train()
        enc_grad(x_packed_3d).square().mean().backward()
        assert enc_grad.layer_gate is not None
        assert enc_grad.layer_gate.weight.grad is not None
        assert (
            enc_grad.layer_logits is not None and enc_grad.layer_logits.grad is not None
        )
        assert (
            enc_grad.fusion_gate is not None
            and enc_grad.fusion_gate.weight.grad is not None
        )
        self.assertGreater(
            float(enc_grad.layer_gate.weight.grad.abs().max().item()), 0.0
        )
        self.assertGreater(float(enc_grad.layer_logits.grad.abs().max().item()), 0.0)
        self.assertGreater(
            float(enc_grad.fusion_gate.weight.grad.abs().max().item()), 0.0
        )

        # End-to-end ItgptPlacementModel parity between 5D unpacked and 4D packed inputs.
        runtime.set_seed(21)
        mdl = models.build_itgpt_placement_model(
            d_model=16,
            n_heads=2,
            n_enc_layers=1,
            cnn_hidden=4,
            dropout_rate=0.0,
            audio_feature_type=ddcl_constants.AUDIO_FEATURE_MERT,
            n_frames_per_beat=constants.CNN_FRAMES_OUT,
            feature_dim=d1 + d2,
            n_mert_layers=n_layers,
            secondary_feature_dim=d2,
            use_frame_ssl_attention=True,
        ).eval()
        assert mdl.beat_mert is not None and mdl.beat_mert.layer_gate is not None
        with torch.no_grad():
            mdl.beat_mert.layer_gate.weight.normal_(0.0, 0.2)
        b_size, n_beats = 2, constants.CHUNK_ALIGN
        prim_b = torch.randn(b_size, n_beats, constants.CNN_FRAMES_OUT, n_layers, d1)
        sec_b = torch.randn(b_size, n_beats, constants.CNN_FRAMES_OUT, d2)
        in_unpacked = {
            "audio": torch.cat(
                [prim_b, sec_b.unsqueeze(-2).expand(-1, -1, -1, n_layers, -1)], dim=-1
            ),
            "bpm": torch.full((b_size, 1), 130.0),
            "difficulty": torch.full((b_size, 1), 10.0),
        }
        in_packed = {
            "audio": torch.cat(
                [
                    prim_b.reshape(
                        b_size, n_beats, constants.CNN_FRAMES_OUT, n_layers * d1
                    ),
                    sec_b,
                ],
                dim=-1,
            ),
            "bpm": in_unpacked["bpm"],
            "difficulty": in_unpacked["difficulty"],
        }
        with torch.no_grad():
            logits_unpacked = mdl.forward_logits(in_unpacked)
            logits_packed = mdl.forward_logits(in_packed)
        torch.testing.assert_close(logits_packed, logits_unpacked, atol=1e-5, rtol=1e-5)

        # Orthogonal BaseStage1PlacementModel families: packed 4D parity + preserve flag roundtrip.
        for arch in (
            arch_families.ARCH_CONFORMER,
            arch_families.ARCH_BIGLA_CONFORMER,
            arch_families.ARCH_STAGE1_AXIAL_2D,
            arch_families.ARCH_UNET_BIGLA,
        ):
            with self.subTest(arch=arch):
                runtime.set_seed(31)
                kw = _small_model_kwargs(
                    arch,
                    feature_dim=d1 + d2,
                    n_mert_layers=n_layers,
                    secondary_feature_dim=d2,
                    n_frames_per_beat=constants.N_SLOTS,
                    use_frame_ssl_attention=True,
                    preserve_primary_layers=True,
                )
                if arch != arch_families.ARCH_SUBBEAT_UNET_BIGRU:
                    kw["drop_path_rate"] = 0.0
                arch_mdl = arch_families.build_arch_model(arch, **kw).eval()
                assert (
                    arch_mdl.beat_mert is not None
                    and arch_mdl.beat_mert.layer_gate is not None
                )
                with torch.no_grad():
                    arch_mdl.beat_mert.layer_gate.weight.normal_(0.0, 0.2)
                self.assertTrue(arch_mdl.preserve_primary_layers)
                self.assertTrue(arch_mdl.model_config()["preserve_primary_layers"])
                prim_48 = torch.randn(b_size, n_beats, constants.N_SLOTS, n_layers, d1)
                sec_48 = torch.randn(b_size, n_beats, constants.N_SLOTS, d2)
                in_unpacked_48 = {
                    "audio": torch.cat(
                        [
                            prim_48,
                            sec_48.unsqueeze(-2).expand(-1, -1, -1, n_layers, -1),
                        ],
                        dim=-1,
                    ),
                    "bpm": in_unpacked["bpm"],
                    "difficulty": in_unpacked["difficulty"],
                }
                in_packed_48 = {
                    "audio": torch.cat(
                        [
                            prim_48.reshape(
                                b_size, n_beats, constants.N_SLOTS, n_layers * d1
                            ),
                            sec_48,
                        ],
                        dim=-1,
                    ),
                    "bpm": in_unpacked["bpm"],
                    "difficulty": in_unpacked["difficulty"],
                }
                with torch.no_grad():
                    y_u = arch_mdl.forward_logits(in_unpacked_48)
                    y_p = arch_mdl.forward_logits(in_packed_48)
                torch.testing.assert_close(y_p, y_u, atol=1e-5, rtol=1e-5)

                with tempfile.TemporaryDirectory() as tmp:
                    ckpt = pathlib.Path(tmp) / f"{arch}.pt"
                    checkpoints.save_checkpoint(
                        arch_mdl,
                        ckpt,
                        extra={
                            "mert_cache_suffix": ".mert_l2_6_10_16.npy",
                            "secondary_mert_cache_suffix": ".muq.npy",
                            "preserve_primary_layers": True,
                        },
                    )
                    reloaded = checkpoints.load_placement_model(
                        ckpt, device=torch.device("cpu")
                    )
                    self.assertTrue(reloaded.preserve_primary_layers)
                    with torch.no_grad():
                        y_r = reloaded.forward_logits(in_packed_48)
                    torch.testing.assert_close(y_r, y_p, atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
