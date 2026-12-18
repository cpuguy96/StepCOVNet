from __future__ import annotations

import dataclasses
import json
import pathlib
import random

import numpy as np
import pytest
import soundfile as sf
import torch

from stepcovnet.baselines.ddcl import config as ddcl_config
from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.dataset_prep import training_index
from stepcovnet.dataset_prep import (
    transient_extract_cli as extract_transient_features,
)
from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.slot48 import eval as slot48_eval
from stepcovnet.stage1 import audio_context, config, datasets, trainers
from stepcovnet.stage1.models import families as arch_families


def _write_synthetic_song(
    root: pathlib.Path,
    *,
    bundle: str = "test_pack",
    song_id: str = "click_song",
    n_beats: int = 16,
    bpm: float = 120.0,
    silence: bool = False,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Create a synthetic WAV + .chart.json pair and return ``(audio, chart)``."""
    song_dir = root / bundle / song_id
    song_dir.mkdir(parents=True, exist_ok=True)
    sr = 22050
    beat_sec = 60.0 / bpm
    duration_sec = float(n_beats) * beat_sec + 0.5
    n_samples = int(sr * duration_sec)
    if silence:
        y = np.zeros(n_samples, dtype=np.float32)
    else:
        t = np.arange(n_samples, dtype=np.float32) / float(sr)
        y = 0.08 * np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)
        for beat in range(n_beats):
            start = int(beat * beat_sec * sr)
            if start + 150 < n_samples:
                y[start : start + 150] += 0.85 * np.exp(
                    -np.arange(150, dtype=np.float32) / 18.0
                )
    audio_path = song_dir / f"{song_id}.wav"
    sf.write(audio_path, y, sr)

    times = [float(b) * beat_sec for b in range(n_beats)]
    chart_block = prep_models.ParsedChart(
        summary=prep_models.ChartSummary(
            stepstype="dance-single",
            difficulty="challenge",
            difficulty_kind="standard",
            meter=10,
            chart_name="",
            credit="test",
            num_steps=n_beats,
        ),
        times_sec=times,
        arrow_rows=["1000"] * n_beats,
        column_codes=[64] * n_beats,
    )
    pack = prep_models.ParsedSongPack(
        schema_version=prep_constants.SCHEMA_VERSION,
        normalized_bundle=bundle,
        normalized_id=song_id,
        source_pack_relpath=bundle,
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
        charts=[chart_block],
        default_chart_index=0,
        available_charts=[],
        audio_filename=f"{song_id}.wav",
        audio_source="music_tag",
        audio_resolved_relpath=f"{bundle}/{song_id}/{song_id}.wav",
        warnings=[],
    )
    chart_path = song_dir / f"{song_id}.chart.json"
    chart_path.write_text(json.dumps(pack.as_dict()), encoding="utf-8")
    return audio_path, chart_path


def test_extract_transient_features_cli_and_zeros(tmp_path: pathlib.Path) -> None:
    """Extractor produces (n_beats, 24, 32) float16 sidecars and exact zeros on silence."""
    audio_sig, _ = _write_synthetic_song(tmp_path, song_id="clicks", n_beats=16)
    audio_sil, _ = _write_synthetic_song(
        tmp_path, song_id="silent", n_beats=8, silence=True
    )

    rc = extract_transient_features.main(
        ["--data_dir", str(tmp_path), "--workers", "1"]
    )
    assert rc == 0

    sig_npy = audio_sig.with_suffix(ddcl_constants.TRANSIENT_CACHE_SUFFIX)
    sil_npy = audio_sil.with_suffix(ddcl_constants.TRANSIENT_CACHE_SUFFIX)
    assert sig_npy.is_file() and sil_npy.is_file()

    arr_sig = np.load(sig_npy, allow_pickle=False)
    arr_sil = np.load(sil_npy, allow_pickle=False)
    assert arr_sig.shape == (16, 24, 32) and arr_sig.dtype == np.float16
    assert arr_sil.shape == (8, 24, 32) and arr_sil.dtype == np.float16
    assert np.all(np.isfinite(arr_sig))
    assert float(np.max(np.abs(arr_sil))) == 0.0

    # Beat-start clicks should show stronger onset flux / percussive energy at frame 0 than mid-beat frame 12.
    beat_slice = arr_sig[2:14].astype(np.float32)
    assert beat_slice[:, 0, 8:16].mean() > beat_slice[:, 12, 8:16].mean()
    assert beat_slice[:, 0, 20:22].mean() > beat_slice[:, 12, 20:22].mean()

    # --skip_existing succeeds cleanly.
    assert (
        extract_transient_features.main(
            ["--data_dir", str(tmp_path), "--workers", "1", "--skip_existing"]
        )
        == 0
    )


def test_transient_dataset_packing_grounding_and_silence_aug(
    tmp_path: pathlib.Path,
) -> None:
    """Transient sidecars load, pack, zero/shuffle identically, and augment silence-neg."""
    with pytest.raises(ValueError, match="transient_cache_suffix"):
        ddcl_config.DdclDatasetConfig(
            training_index_path="idx.json",
            transient_cache_suffix="bad_suffix",
        )
    with pytest.raises(ValueError, match="transient_cache_suffix"):
        config.ItgptDatasetConfig(
            training_index_path="idx.json",
            transient_cache_suffix="bad_suffix",
        )

    audio_path, _ = _write_synthetic_song(tmp_path, song_id="song_a", n_beats=12)
    assert (
        extract_transient_features.main(["--data_dir", str(tmp_path), "--workers", "1"])
        == 0
    )
    # Build minimal training_index.json for dataset loader.
    idx_entry = training_index.TrainingIndexEntry(
        split="train",
        normalized_bundle="test_pack",
        normalized_id="song_a",
        chart_index=0,
        output_relpath="test_pack/song_a",
        difficulty="challenge",
        meter=10,
        num_steps=12,
        audio_relpath="test_pack/song_a/song_a.wav",
        chart_relpath="test_pack/song_a/song_a.chart.json",
    )
    idx_path = tmp_path / "training_index.json"
    idx_obj = training_index.TrainingIndex(
        schema_version=prep_constants.SCHEMA_VERSION,
        output_dir=str(tmp_path),
        split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
        split_seed=42,
        val_fraction=0.1,
        created_at="2026-12-04T00:00:00Z",
        counts=training_index.TrainingIndexCounts(
            songs={"train": 1, "val": 0},
            rows={"train": 1, "val": 0},
        ),
        entries=[idx_entry],
    )
    idx_path.write_text(json.dumps(dataclasses.asdict(idx_obj)), encoding="utf-8")

    # Mock MERT cache so loader runs without Mel disk write / heavy feature extraction.
    mert_path = audio_path.with_suffix(".mert.npy")
    np.save(mert_path, np.ones((400, 16), dtype=np.float16))

    d_cfg = config.ItgptDatasetConfig(
        training_index_path=str(idx_path),
        data_root=str(tmp_path),
        audio_feature_type=ddcl_constants.AUDIO_FEATURE_MERT,
        n_frames_per_beat=24,
        mert_cache_suffix=".mert.npy",
        transient_cache_suffix=ddcl_constants.TRANSIENT_CACHE_SUFFIX,
    )
    charts = datasets.load_split_charts(d_cfg, "train")
    assert len(charts) == 1
    chart = charts[0]
    assert chart.transient_features is not None
    assert chart.transient_features.shape == (chart.n_beats, 24, 32)

    inputs_t, _, mask_t = datasets.pack_charts_tensors(charts, max_beats=64)
    assert "transient" in inputs_t
    assert inputs_t["transient"].shape == (1, 64, 24, 32)
    assert float(inputs_t["transient"][0, chart.n_beats :].abs().max()) == 0.0

    # Zero and shuffle grounding parity on slot48_eval.corrupt_chart_audio.
    chart_z = slot48_eval.corrupt_chart_audio(chart, "zeros", seed=123)
    assert chart_z.transient_features is not None
    assert float(np.max(np.abs(chart_z.transient_features))) == 0.0

    # Give each beat unique audio + transient signatures to verify exact identical permutation.
    unique_audio = np.broadcast_to(
        np.arange(chart.n_beats, dtype=np.float32)[:, None, None],
        chart.beat_audio.shape,
    ).copy()
    unique_tr = np.broadcast_to(
        (np.arange(chart.n_beats, dtype=np.float32) + 100.0)[:, None, None],
        (chart.n_beats, 24, 32),
    ).copy()
    chart_u = dataclasses.replace(
        chart, beat_audio=unique_audio, transient_features=unique_tr
    )
    chart_s = slot48_eval.corrupt_chart_audio(chart_u, "shuffle", seed=99)
    assert chart_s.transient_features is not None
    perm = chart_s.beat_audio[:, 0, 0].astype(np.int64)
    expected_tr = unique_tr[perm]
    assert np.array_equal(chart_s.transient_features, expected_tr)

    # Silence-negative augmentation zeroes transient on identical beats/spans.
    rng = random.Random(7)
    slots_t = torch.ones(1, 64, 48)
    aug_inputs, _, _, _ = trainers._apply_silence_negative_aug_impl(
        inputs_t,
        slots_t,
        None,
        mask_t,
        rng,
        1.0,
    )
    zero_beats = aug_inputs["audio"].abs().amax(dim=(2, 3)) == 0.0
    assert torch.all(aug_inputs["transient"][zero_beats].abs() == 0.0)


def test_extract_acoustic_novelty_properties_and_compile() -> None:
    """Multi-lag novelty is zero on silence, mask-invariant, motif-sensitive, and compile-safe."""
    torch.manual_seed(0)
    bsz, t_real, t_pad = 2, 20, 28
    audio = torch.randn(bsz, t_real, 24, 16)
    # Create identical beats at t=4 and t=8, with louder energy at t=8.
    base_beat = torch.randn(24, 16)
    audio[0, 4] = base_beat
    audio[0, 8] = 2.0 * base_beat

    mask_real = torch.ones(bsz, t_real, dtype=torch.bool)
    nov_real = audio_context.extract_acoustic_novelty(audio, mask_real)
    assert nov_real.shape == (bsz, t_real, audio_context.NOVELTY_CONTEXT_DIM)
    assert torch.isfinite(nov_real).all()

    # Exact zero on zero audio.
    nov_zero = audio_context.extract_acoustic_novelty(
        torch.zeros_like(audio), mask_real
    )
    assert float(nov_zero.abs().max()) == 0.0

    # Tail-padding invariance with arbitrary garbage in padded slots.
    audio_pad = torch.cat(
        [audio, torch.randn(bsz, t_pad - t_real, 24, 16) * 50.0], dim=1
    )
    mask_pad = torch.cat(
        [mask_real, torch.zeros(bsz, t_pad - t_real, dtype=torch.bool)], dim=1
    )
    nov_pad = audio_context.extract_acoustic_novelty(audio_pad, mask_pad)
    assert torch.allclose(nov_pad[:, :t_real], nov_real, atol=1e-5, rtol=1e-5)
    assert float(nov_pad[:, t_real:].abs().max()) == 0.0

    # Past-lag cosine similarity & energy ratio at (t=8, lag=4 -> idx 3*5=15).
    # For lag k in (1,2,4,8,16): lag=4 is k_idx=2 -> sim_past channel = 2*5 + 0 = 10, ratio_past = 14.
    assert float(nov_real[0, 8, 10]) > 0.3  # positive lag-4 past cosine sim
    assert float(nov_real[0, 4, 11]) > 0.3  # positive lag-4 future cosine sim
    assert float(nov_real[0, 8, 14]) > 0.1  # positive lag-4 energy log-ratio (2x amp)

    compiled_fn = torch.compile(
        audio_context.extract_acoustic_novelty, backend="eager", fullgraph=True
    )
    nov_comp = compiled_fn(audio_pad, mask_pad)
    assert torch.allclose(nov_comp, nov_pad, atol=1e-6)


@pytest.mark.parametrize(
    "arch",
    [
        arch_families.ARCH_ITGPT_V2,
        arch_families.ARCH_SUBBEAT_UNET_BIGRU,
        arch_families.ARCH_CONFORMER,
        arch_families.ARCH_BIGLA_CONFORMER,
        arch_families.ARCH_DELTANET_CONFORMER,
        arch_families.ARCH_UNET_BIGLA,
        arch_families.ARCH_UNET_DELTANET,
        arch_families.ARCH_STAGE1_AXIAL_2D,
        arch_families.ARCH_STAGE1_SELECTIVE_SSM,
    ],
)
def test_all_stage1_families_transient_and_novelty_invariance(arch: str) -> None:
    """Verify zeros exactness, mask invariance, backward-compat model_config, and gradients."""
    torch.manual_seed(42)
    kwargs: dict[str, object] = {
        "feature_dim": 16,
        "cnn_hidden": 8,
        "cond_dim": 16,
        "dropout_rate": 0.0,
    }
    if arch in (
        arch_families.ARCH_SUBBEAT_UNET_BIGRU,
        arch_families.ARCH_UNET_BIGLA,
        arch_families.ARCH_UNET_DELTANET,
    ):
        kwargs.update({"d_sub24": 16, "d_sub6": 24, "d_beat": 32})
        if arch == arch_families.ARCH_SUBBEAT_UNET_BIGRU:
            kwargs["gru_layers"] = 1
        else:
            kwargs.update({"n_heads": 2, "n_layers": 2, "drop_path_rate": 0.0})
    elif arch == arch_families.ARCH_ITGPT_V2:
        kwargs.update(
            {
                "d_model": 32,
                "n_heads": 2,
                "n_enc_layers": 2,
                "d_skip": 16,
                "drop_path_rate": 0.0,
            }
        )
    else:
        kwargs.update(
            {
                "d_model": 32,
                "n_heads": 2,
                "n_layers": 2,
                "d_skip": 16,
                "drop_path_rate": 0.0,
            }
        )

    base = arch_families.build_arch_model(arch, **kwargs)
    assert "use_transient_stream" not in base.model_config()
    assert "use_acoustic_novelty" not in base.model_config()

    enh = arch_families.build_arch_model(
        arch,
        use_transient_stream=True,
        use_acoustic_novelty=True,
        **kwargs,
    )
    enh_cfg = enh.model_config()
    assert enh_cfg["use_transient_stream"] is True
    assert enh_cfg["use_acoustic_novelty"] is True

    # Copy shared parameters and randomize new transient/novelty weights (non-zero!).
    base_state = base.state_dict()
    enh.load_state_dict(base_state, strict=False)
    with torch.no_grad():
        for name, param in enh.named_parameters():
            if any(tag in name for tag in ("transient_", "novelty_proj")):
                param.uniform_(-0.25, 0.25)

    base.eval()
    enh.eval()

    bsz, t_real, t_pad = 2, 12, 20
    zero_inputs = {
        "audio": torch.zeros(bsz, t_pad, 24, 16),
        "transient": torch.zeros(bsz, t_pad, 24, 32),
        "bpm": torch.full((bsz, 1), 135.0),
        "difficulty": torch.full((bsz, 1), 9.0),
        "beat_mask": torch.cat(
            [
                torch.ones(bsz, t_real),
                torch.zeros(bsz, t_pad - t_real),
            ],
            dim=1,
        ),
    }
    with torch.no_grad():
        base_zero_logits, _ = base.forward_with_aux(zero_inputs)
        enh_zero_logits, _ = enh.forward_with_aux(zero_inputs)
    # Exact 0.00e+00 drift on zero inputs even with non-zero trained transient/novelty weights!
    assert float((enh_zero_logits - base_zero_logits).abs().max()) == 0.0

    # Tail-padding invariance with random garbage in padded beats.
    real_audio = torch.randn(bsz, t_real, 24, 16)
    real_tr = torch.randn(bsz, t_real, 24, 32)
    mask_real = torch.ones(bsz, t_real)
    in_short = {
        "audio": real_audio,
        "transient": real_tr,
        "bpm": zero_inputs["bpm"],
        "difficulty": zero_inputs["difficulty"],
        "beat_mask": mask_real,
    }
    in_long = {
        "audio": torch.cat(
            [real_audio, torch.randn(bsz, t_pad - t_real, 24, 16) * 10.0], dim=1
        ),
        "transient": torch.cat(
            [real_tr, torch.randn(bsz, t_pad - t_real, 24, 32) * 10.0], dim=1
        ),
        "bpm": zero_inputs["bpm"],
        "difficulty": zero_inputs["difficulty"],
        "beat_mask": zero_inputs["beat_mask"],
    }
    if arch == arch_families.ARCH_ITGPT_V2:
        # Compare lengths that share zero extra right-padding modulo CHUNK_ALIGN=64 (12 vs 20 both pad to 64).
        pass
    with torch.no_grad():
        logits_short, _ = enh.forward_with_aux(in_short)
        logits_long, _ = enh.forward_with_aux(in_long)
    assert torch.allclose(logits_short, logits_long[:, :t_real], atol=1e-4, rtol=1e-4)

    # Non-zero transient + audio trains cleanly with finite gradients on new modules.
    enh.train()
    logits_train, _ = enh.forward_with_aux(in_long)
    loss = logits_train[:, :t_real].square().mean()
    loss.backward()
    assert enh.novelty_proj is not None and enh.novelty_proj.weight.grad is not None
    assert float(enh.novelty_proj.weight.grad.abs().max()) > 0.0
    assert enh.transient_stem is not None
    assert enh.transient_stem.res_scale.grad is not None


def test_trainer_config_builder_rejects_legacy_transient_stream() -> None:
    """Verify legacy itgpt rejects use_transient_stream=True."""
    legacy_exp = config.ItgptExperimentConfig(
        dataset=config.ItgptDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=ddcl_constants.AUDIO_FEATURE_MERT,
            n_frames_per_beat=24,
        ),
        model=config.ItgptModelConfig(
            model_arch="itgpt",
            use_transient_stream=True,
        ),
    )
    with pytest.raises(ValueError, match="use_transient_stream"):
        trainers.build_model(legacy_exp, feature_dim=16)


@pytest.mark.parametrize(
    "arch",
    [
        arch_families.ARCH_UNET_DELTANET,
        arch_families.ARCH_DELTANET_CONFORMER,
    ],
)
def test_trainer_config_builder_and_compile_fullgraph(arch: str) -> None:
    """Verify build_model_from_config wiring and fullgraph torch.compile."""
    exp = config.ItgptExperimentConfig(
        dataset=config.ItgptDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=ddcl_constants.AUDIO_FEATURE_MERT,
            n_frames_per_beat=24,
            transient_cache_suffix=ddcl_constants.TRANSIENT_CACHE_SUFFIX,
        ),
        model=config.ItgptModelConfig(
            model_arch=arch,
            d_model=32,
            n_heads=2,
            n_enc_layers=2,
            cnn_hidden=8,
            dropout_rate=0.0,
            use_audio_context=True,
            use_transient_stream=True,
            use_acoustic_novelty=True,
        ),
    )
    model = trainers.build_model(exp, feature_dim=16)
    assert model.use_transient_stream is True
    assert model.use_acoustic_novelty is True
    model.eval()

    inputs = {
        "audio": torch.randn(1, 16, 24, 16),
        "transient": torch.randn(1, 16, 24, 32),
        "bpm": torch.full((1, 1), 120.0),
        "difficulty": torch.full((1, 1), 8.0),
        "beat_mask": torch.ones(1, 16),
    }
    try:
        compiled = torch.compile(model, backend="eager", fullgraph=True)
        with torch.no_grad():
            eager_out = model(inputs)
            comp_out = compiled(inputs)
        assert torch.allclose(eager_out, comp_out, atol=1e-5, rtol=1e-5)
    finally:
        torch._dynamo.reset()


def test_align_transient_features_to_beats_empty_and_impulse_max() -> None:
    """Verify impulse channels take bin max and sparse/empty bins interpolate cleanly."""
    n_stft = 80
    frame_times = np.arange(n_stft, dtype=np.float64) * 0.01  # 10 ms hop
    feats = np.zeros((n_stft, 32), dtype=np.float32)
    # Put a sharp spike on impulse ch 8 inside beat 1 bin 0 [0.40, 0.425) at t=0.41s (idx 41)
    # and a steady ramp on energy ch 0 across empty/nonempty bins.
    feats[:, 0] = np.linspace(0.0, 8.0, n_stft, dtype=np.float32)
    feats[41, 8] = 5.0
    beat_times = np.array([0.0, 0.4, 0.8, 1.2], dtype=np.float64)
    aligned = extract_transient_features.align_transient_features_to_beats(
        feats, frame_times, beat_times, n_frames_per_beat=16
    )
    assert aligned.shape == (3, 16, 32)
    assert aligned.dtype == np.float16
    # Beat 1 bin 0 covers [0.40, 0.425) -> includes frame 41 (0.41s) with spike 5.0
    assert float(aligned[1, 0, 8]) == pytest.approx(5.0, abs=1e-2)
    # Beat 2 bin 0 covers [0.80, 0.825) -> beyond frame_times[-1]=0.79 -> zeroed
    assert float(aligned[2, 0, 0]) == 0.0
