from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet import beat_tracking, runtime
from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.dataset_prep import training_index
from stepcovnet.e2e_eval import diagnostics as e2e_diagnostics
from stepcovnet.slot48 import features as ddcl_features
from stepcovnet.ssl import features as ssl_features
from stepcovnet.stage1 import (
    config,
    datasets,
    eval_cli,
    evaluation,
    teacher_cache,
    teacher_cache_io,
    trainers,
)
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage1.models import families as arch_families
from stepcovnet.stage1.models.baselines import encoders
from tests.stage1._arch_families_helpers import _small_model_kwargs


def _write_tri_ssl_song_pack(
    root: pathlib.Path,
    *,
    song_id: str,
    split_name: str,
    n_beats: int,
    prim_dim: int,
    sec_dim: int,
    tert_dim: int,
    prim_layers: int = 1,
    write_tert_file: bool = True,
) -> tuple[pathlib.Path, list[training_index.TrainingIndexEntry]]:
    song_dir = root / "test_pack" / song_id
    song_dir.mkdir(parents=True, exist_ok=True)
    bpm = 120.0
    beat_sec = 60.0 / bpm
    audio_path = song_dir / f"{song_id}.wav"
    audio_path.write_bytes(b"RIFF")

    base_frames = int((n_beats + 1) * beat_sec * 100)
    rng = np.random.default_rng(11 if split_name == training_index.SPLIT_TRAIN else 29)
    # Differing 100 Hz frame lengths across the 3 SSL sidecars.
    n_prim = base_frames + 9
    n_sec = base_frames + 3
    n_tert = max(1, base_frames - 4)
    prim_shape = (
        (n_prim, prim_layers, prim_dim) if prim_layers > 1 else (n_prim, prim_dim)
    )
    np.save(
        audio_path.with_suffix(".mert_l2_6_10_16.npy"),
        rng.normal(0.0, 0.25, size=prim_shape).astype(np.float16),
    )
    np.save(
        audio_path.with_suffix(".muq.npy"),
        rng.normal(0.0, 0.25, size=(n_sec, sec_dim)).astype(np.float16),
    )
    if write_tert_file:
        np.save(
            audio_path.with_suffix(".omar_rq.npy"),
            rng.normal(0.0, 0.25, size=(n_tert, tert_dim)).astype(np.float16),
        )

    times = [0.0, 0.25 * beat_sec, 1.0 * beat_sec, 2.5 * beat_sec]
    arrows = ["1000", "0100", "0010", "0001"]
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
        arrow_rows=arrows,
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
        arrow_rows=arrows,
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
    (song_dir / f"{song_id}.chart.json").write_text(
        json.dumps(pack.as_dict()), encoding="utf-8"
    )
    entries = [
        training_index.TrainingIndexEntry(
            split=split_name,
            normalized_bundle="test_pack",
            normalized_id=song_id,
            chart_index=idx,
            output_relpath=f"test_pack/{song_id}",
            difficulty=blk.summary.difficulty,
            meter=blk.summary.meter,
            num_steps=blk.summary.num_steps,
            audio_relpath=f"test_pack/{song_id}/{song_id}.wav",
            chart_relpath=f"test_pack/{song_id}/{song_id}.chart.json",
        )
        for idx, blk in enumerate((chart_easy, chart_hard))
    ]
    return audio_path, entries


def _write_tri_ssl_dataset(
    root: pathlib.Path,
    *,
    n_beats: int = 8,
    prim_dim: int = 8,
    sec_dim: int = 6,
    tert_dim: int = 10,
    prim_layers: int = 1,
) -> tuple[pathlib.Path, pathlib.Path]:
    train_audio, train_entries = _write_tri_ssl_song_pack(
        root,
        song_id="tri_train",
        split_name=training_index.SPLIT_TRAIN,
        n_beats=n_beats,
        prim_dim=prim_dim,
        sec_dim=sec_dim,
        tert_dim=tert_dim,
        prim_layers=prim_layers,
    )
    val_audio, val_entries = _write_tri_ssl_song_pack(
        root,
        song_id="tri_val",
        split_name=training_index.SPLIT_VAL,
        n_beats=n_beats,
        prim_dim=prim_dim,
        sec_dim=sec_dim,
        tert_dim=tert_dim,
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
        created_at="2026-12-08T00:00:00Z",
        counts=training_index.counts_from_entries(entries),
        entries=entries,
    )
    training_index.save_training_index(idx_obj, idx_path)
    return idx_path, val_audio


class TriSslSupportTest(unittest.TestCase):
    def test_config_roundtrip_and_validation(self) -> None:
        default_ds = config.ItgptDatasetConfig(training_index_path="idx.json")
        self.assertEqual(default_ds.tertiary_mert_cache_suffix, "")

        exp = config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type="mert",
                n_frames_per_beat=48,
                mert_cache_suffix=".mert_l2_6_10_16.npy",
                secondary_mert_cache_suffix=".muq.npy",
                tertiary_mert_cache_suffix=".omar_rq.npy",
            ),
            model=config.ItgptModelConfig(
                d_model=16, n_heads=2, n_enc_layers=1, model_arch="stage1_axial_2d"
            ),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = pathlib.Path(tmpdir) / "tri_cfg.json"
            path.write_text(json.dumps(exp.as_dict()), encoding="utf-8")
            loaded = config.ItgptExperimentConfig.from_json(path)
        self.assertEqual(loaded.dataset.tertiary_mert_cache_suffix, ".omar_rq.npy")

        with self.assertRaises(ValueError):
            config.ItgptDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type="logmel",
                secondary_mert_cache_suffix=".muq.npy",
                tertiary_mert_cache_suffix=".omar_rq.npy",
            )
        with self.assertRaises(ValueError):
            config.ItgptDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type="mert",
                tertiary_mert_cache_suffix=".omar_rq.npy",
            )
        with self.assertRaises(ValueError):
            config.ItgptDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type="mert",
                secondary_mert_cache_suffix=".muq.npy",
                tertiary_mert_cache_suffix="omar_rq.pt",
            )

    def test_feature_loading_alignment_and_concatenation_eager_and_lazy(self) -> None:
        beat_times = np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64)
        p = np.ones((155, 8), dtype=np.float32)
        s = np.full((148, 6), 2.0, dtype=np.float16)
        t = np.full((142, 10), 3.0, dtype=np.float32)
        fused = ddcl_features.beats_to_multi_ssl_tensor(
            [p, s, t], beat_times, n_frames=48, out_dtype=np.float16
        )
        self.assertEqual(fused.shape, (3, 48, 24))
        self.assertEqual(fused.dtype, np.float16)
        np.testing.assert_allclose(fused[..., :8], 1.0)
        np.testing.assert_allclose(fused[:2, ..., 8:14], 2.0)
        np.testing.assert_allclose(fused[2, :47, 8:14], 2.0)
        np.testing.assert_allclose(fused[2, 47, 8:14], 0.0)
        np.testing.assert_allclose(fused[:2, ..., 14:], 3.0)
        np.testing.assert_allclose(fused[2, 41:, 14:], 0.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            idx_path, _ = _write_tri_ssl_dataset(
                root, n_beats=8, prim_dim=8, sec_dim=6, tert_dim=10, prim_layers=2
            )
            for lazy_size in (0, 4):
                for preserve in (False, True):
                    d_cfg = config.ItgptDatasetConfig(
                        training_index_path=str(idx_path),
                        data_root=str(root),
                        batch_size=2,
                        max_beats=64,
                        audio_feature_type="mert",
                        n_frames_per_beat=48,
                        mert_cache_suffix=".mert_l2_6_10_16.npy",
                        secondary_mert_cache_suffix=".muq.npy",
                        tertiary_mert_cache_suffix=".omar_rq.npy",
                        preserve_primary_layers=preserve,
                        lazy_mert_cache_size=lazy_size,
                        mert_cache_dtype="float16",
                    )
                    charts = datasets.load_split_charts(d_cfg, "train")
                    self.assertEqual(len(charts), 2)
                    self.assertEqual(
                        datasets.resolve_secondary_feature_dim(charts, d_cfg), 6
                    )
                    self.assertEqual(
                        datasets.resolve_tertiary_feature_dim(charts, d_cfg), 10
                    )
                    expected_channels = 2 * 8 + 6 + 10 if preserve else 8 + 6 + 10
                    self.assertEqual(
                        charts[0].beat_audio.shape,
                        (charts[0].n_beats, 48, expected_channels),
                    )

    def test_stage1_models_forward_backward_and_compile_fullgraph(self) -> None:
        runtime.set_seed(0)
        enc_dual = encoders.ItgptBeatMertEncoder(
            14, 16, dropout_rate=0.0, secondary_feature_dim=6
        ).eval()
        runtime.set_seed(0)
        enc_explicit = encoders.ItgptBeatMertEncoder(
            14, 16, dropout_rate=0.0, secondary_feature_dim=6, tertiary_feature_dim=0
        ).eval()
        self.assertEqual(
            list(enc_dual.state_dict().keys()), list(enc_explicit.state_dict().keys())
        )
        x_dual = torch.randn(2, 24, 14)
        with torch.no_grad():
            torch.testing.assert_close(
                enc_dual(x_dual), enc_explicit(x_dual), atol=0.0, rtol=0.0
            )

        enc_tri = encoders.ItgptBeatMertEncoder(
            24,
            16,
            dropout_rate=0.0,
            mert_time_mask_max_frames=2,
            mert_channel_dropout=0.1,
            secondary_feature_dim=6,
            tertiary_feature_dim=10,
        )
        compiled_enc = torch.compile(enc_tri, backend="aot_eager", fullgraph=True)
        x_tri = torch.randn(2, 48, 24)
        out_tri = compiled_enc(x_tri)
        self.assertEqual(out_tri.shape, (2, 48, 16))
        out_tri.square().mean().backward()
        for name, param in enc_tri.named_parameters():
            self.assertIsNotNone(param.grad, msg=f"missing grad for {name}")

        enc_packed = encoders.ItgptBeatMertEncoder(
            24,
            16,
            dropout_rate=0.0,
            n_mert_layers=2,
            secondary_feature_dim=6,
            tertiary_feature_dim=10,
            use_frame_ssl_attention=True,
            mert_time_mask_max_frames=4,
            mert_channel_dropout=0.1,
        )
        # Eager train pass covers tri-SSL time masking & channel dropout lines
        out_packed_tr = enc_packed(torch.randn(2, 48, 2 * 8 + 6 + 10))
        self.assertEqual(out_packed_tr.shape, (2, 48, 16))
        enc_packed.eval()
        compiled_packed = torch.compile(enc_packed, backend="aot_eager", fullgraph=True)
        with torch.no_grad():
            out_packed = compiled_packed(torch.randn(2, 48, 2 * 8 + 6 + 10))
        self.assertEqual(out_packed.shape, (2, 48, 16))

        for arch in (
            arch_families.ARCH_STAGE1_AXIAL_2D,
            arch_families.ARCH_UNET_DELTANET,
            arch_families.ARCH_BIGLA_CONFORMER,
        ):
            kw = _small_model_kwargs(
                arch,
                feature_dim=24,
                secondary_feature_dim=6,
                tertiary_feature_dim=10,
                n_frames_per_beat=48,
            )
            mdl = arch_families.build_arch_model(arch, **kw)
            self.assertEqual(mdl.model_config()["tertiary_feature_dim"], 10)
            inputs = {
                "audio": torch.randn(1, 8, 48, 24),
                "bpm": torch.tensor([120.0]),
                "difficulty": torch.tensor([10.0]),
                "beat_mask": torch.ones((1, 8), dtype=torch.bool),
            }
            logits = mdl.forward_logits(inputs)
            self.assertEqual(logits.shape, (1, 8, 48))
            logits.square().mean().backward()

    def test_checkpoint_roundtrip_e2e_prepare_and_raw_audio_extraction(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            idx_path, val_audio = _write_tri_ssl_dataset(
                root, n_beats=8, prim_dim=8, sec_dim=6, tert_dim=10
            )
            out_dir = root / "out"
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
                    tertiary_mert_cache_suffix=".omar_rq.npy",
                    difficulty_source="density",
                    lazy_mert_cache_size=4,
                    mert_cache_dtype="float32",
                ),
                model=config.ItgptModelConfig(
                    model_arch="bigla_conformer",
                    d_model=16,
                    n_heads=2,
                    n_enc_layers=1,
                    cnn_hidden=4,
                    dropout_rate=0.0,
                    drop_path_rate=0.0,
                    subbeat_skip_dim=8,
                ),
                run=config.ItgptRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    validation_steps=1,
                    learning_rate=1e-3,
                    eval_slot_f1_every=1,
                    model_output_dir=str(out_dir),
                    callback_root_dir="",
                    model_name="tri_smoke",
                    resume=False,
                ),
            )
            trained = trainers.train_placement(exp, device="cpu", precision="fp32")
            self.assertEqual(trained.tertiary_feature_dim, 10)
            reloaded = trainers.load_placement_model(
                out_dir / "best_slot_f1.pt", device="cpu"
            )
            self.assertEqual(reloaded.tertiary_feature_dim, 10)
            self.assertEqual(reloaded.secondary_mert_cache_suffix, ".muq.npy")
            self.assertEqual(reloaded.tertiary_mert_cache_suffix, ".omar_rq.npy")
            self.assertEqual(
                stage1_inference.resolve_member_ssl_cache_key(reloaded, ".mert.npy"),
                ".mert_l2_6_10_16.npy+.muq.npy+.omar_rq.npy",
            )
            tc_reloaded = teacher_cache.load_stage1_model(
                out_dir / "best_slot_f1.pt", device=torch.device("cpu")
            )
            self.assertEqual(
                getattr(tc_reloaded, "tertiary_mert_cache_suffix", ""), ".omar_rq.npy"
            )

            # Silence gate works with Tri-SSL ensemble member.
            silence = e2e_diagnostics.check_stage1_silence_fp(
                stage1_inference.OnsetEnsembleModelWrapper(
                    models=(reloaded,), weights=(1.0,)
                ),
                device="cpu",
            )
            self.assertTrue(silence["checked"])

            # Verify eval_cli and teacher_cache (both checkpoint caching and bundle blend).
            cfg_path = root / "exp.json"
            cfg_path.write_text(json.dumps(exp.as_dict()), encoding="utf-8")
            eval_out = root / "eval_val.json"
            self.assertEqual(
                eval_cli.main(
                    [
                        "--config",
                        str(cfg_path),
                        "--model_path",
                        str(out_dir / "best_slot_f1.pt"),
                        "--output",
                        str(eval_out),
                        "--device",
                        "cpu",
                    ]
                ),
                0,
            )
            self.assertTrue(eval_out.is_file())

            bundle_path = root / "bundle.npz"
            teacher_cache.run_cache_teacher_probs(
                config_path=cfg_path,
                split="val",
                checkpoints=[out_dir / "best_slot_f1.pt"],
                output_path=bundle_path,
                device="cpu",
                precision="fp32",
            )
            self.assertTrue(bundle_path.is_file())

            val_charts = datasets.load_split_charts(exp.dataset, "val")
            with mock.patch.object(
                datasets,
                "load_split_charts",
                wraps=datasets.load_split_charts,
                autospec=True,
            ) as mock_load:
                teacher_cache_io.run_input_bundles_blend(
                    input_bundles=[bundle_path],
                    config_path=cfg_path,
                    split="val",
                    weights=[1.0],
                    blend_mode="probs",
                )
                self.assertEqual(
                    mock_load.call_args.args[0].tertiary_mert_cache_suffix, ""
                )

            # Verify raw-audio on-the-fly extraction when .omar_rq.npy is missing on disk.
            val_audio.with_suffix(".omar_rq.npy").unlink()
            grid = beat_tracking.BeatGrid(
                beat_times=np.arange(8, dtype=np.float64) * 0.5,
                downbeat_times=np.arange(0, 8, 4, dtype=np.float64) * 0.5,
                bpm=120.0,
                tracker="beat_this",
            )
            with mock.patch.object(
                ssl_features,
                "load_or_extract_ssl_features_cached",
                return_value=np.full((450, 10), 0.25, dtype=np.float32),
                autospec=True,
            ) as mock_extract:
                bt_primary, _, bt_by_sfx_nf = (
                    stage1_inference.prepare_beat_ssl_for_onset_model(
                        str(val_audio),
                        grid,
                        reloaded,
                        mert_layers=(2, 6, 10, 16),
                        mert_cache_suffix=".mert_l2_6_10_16.npy",
                        device="cpu",
                        use_mert_cache=True,
                    )
                )
            mock_extract.assert_called_once()
            self.assertEqual(
                mock_extract.call_args.kwargs["cache_suffix"], ".omar_rq.npy"
            )
            self.assertEqual(bt_primary.shape, (8, 48, 24))
            self.assertIn(
                (".mert_l2_6_10_16.npy+.muq.npy+.omar_rq.npy", 48), bt_by_sfx_nf
            )
            p_val = evaluation.predict_chart_slots(
                reloaded, val_charts[0], max_beats=64
            )
            self.assertEqual(p_val.shape, (val_charts[0].n_beats, 48))
