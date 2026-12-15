from __future__ import annotations

import dataclasses
import json
import pathlib
import random

import numpy as np
import pytest
import soundfile as sf
import torch

from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.dataset_prep import (
    spectral48_extract_cli as extract_beat_sync_48slot_features,
)
from stepcovnet.dataset_prep import training_index
from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.slot48 import spectral48
from stepcovnet.stage1 import config, datasets, trainers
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
    beat_sec = 60.0 / abs(bpm)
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


def _small_arch_kwargs(arch: str) -> dict[str, object]:
    kwargs: dict[str, object] = {
        "feature_dim": 16,
        "cnn_hidden": 8,
        "cond_dim": 16,
        "dropout_rate": 0.0,
    }
    if arch == arch_families.ARCH_UNET_DELTANET:
        kwargs.update(
            {
                "d_sub24": 16,
                "d_sub6": 24,
                "d_beat": 32,
                "n_heads": 2,
                "n_layers": 2,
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
    return kwargs


def test_extract_spectral48_cli_zeros_clicks_and_corrupt_skip(
    tmp_path: pathlib.Path,
) -> None:
    """Extractor emits (n_beats, 48, 32) float16, exact 0 on silence, and skips bad charts."""
    audio_sig, _ = _write_synthetic_song(tmp_path, song_id="clicks", n_beats=16)
    audio_sil, _ = _write_synthetic_song(
        tmp_path, song_id="silent", n_beats=8, silence=True
    )
    audio_neg, _ = _write_synthetic_song(
        tmp_path, song_id="neg_bpm", n_beats=8, bpm=-120.0
    )
    bad_dir = tmp_path / "test_pack" / "corrupt_json"
    bad_dir.mkdir(parents=True, exist_ok=True)
    (bad_dir / "corrupt_json.chart.json").write_text("{bad json", encoding="utf-8")

    with pytest.raises(SystemExit):
        extract_beat_sync_48slot_features.main([])

    rc = extract_beat_sync_48slot_features.main(
        ["--data_dir", str(tmp_path), "--workers", "1"]
    )
    assert rc == 0

    sig_npy = audio_sig.with_suffix(
        extract_beat_sync_48slot_features.SPECTRAL48_CACHE_SUFFIX
    )
    sil_npy = audio_sil.with_suffix(
        extract_beat_sync_48slot_features.SPECTRAL48_CACHE_SUFFIX
    )
    neg_npy = audio_neg.with_suffix(
        extract_beat_sync_48slot_features.SPECTRAL48_CACHE_SUFFIX
    )
    assert sig_npy.is_file() and sil_npy.is_file()
    assert not neg_npy.exists()

    arr_sig = np.load(sig_npy, allow_pickle=False)
    arr_sil = np.load(sil_npy, allow_pickle=False)
    assert arr_sig.shape == (16, 48, 32) and arr_sig.dtype == np.float16
    assert arr_sil.shape == (8, 48, 32) and arr_sil.dtype == np.float16
    assert np.all(np.isfinite(arr_sig))
    assert float(np.max(np.abs(arr_sil))) == 0.0

    # Beat-start clicks should trigger sharp flux (8..16), complex-domain onset (24..28),
    # and temporal RMS diff / peak sharpness (30..32) stronger at slot 0 than slot 24.
    beat_slice = arr_sig[2:14].astype(np.float32)
    assert beat_slice[:, 0, 8:16].mean() > beat_slice[:, 24, 8:16].mean()
    assert beat_slice[:, 0, 24:28].mean() > beat_slice[:, 24, 24:28].mean()
    assert beat_slice[:, 0, 30:32].mean() > beat_slice[:, 24, 30:32].mean()

    assert (
        extract_beat_sync_48slot_features.main(
            ["--data_dir", str(tmp_path), "--workers", "1", "--skip_existing"]
        )
        == 0
    )

    assert (
        extract_beat_sync_48slot_features.extract_spectral48_frame_features
        is spectral48.extract_spectral48_frame_features
    )
    assert (
        extract_beat_sync_48slot_features.align_spectral48_features_to_beats
        is spectral48.align_spectral48_features_to_beats
    )
    assert (
        extract_beat_sync_48slot_features.compute_beat_synced_spectral48_features
        is spectral48.compute_beat_synced_spectral48_features
    )

    with pytest.raises(ValueError, match="beat_times"):
        extract_beat_sync_48slot_features.align_spectral48_features_to_beats(
            np.ones((4, 32), dtype=np.float32),
            np.arange(4, dtype=np.float64) * 0.01,
            np.array([0.0], dtype=np.float64),
        )


def test_spectral48_dataset_loading_grounding_and_silence_aug(
    tmp_path: pathlib.Path,
) -> None:
    """Spectral48 sidecars load, pack, zero/shuffle identically (24f & 48f), and aug."""
    audio_path, _ = _write_synthetic_song(tmp_path, song_id="song_48", n_beats=12)
    idx_entry = training_index.TrainingIndexEntry(
        split="train",
        normalized_bundle="test_pack",
        normalized_id="song_48",
        chart_index=0,
        output_relpath="test_pack/song_48",
        difficulty="challenge",
        meter=10,
        num_steps=12,
        audio_relpath="test_pack/song_48/song_48.wav",
        chart_relpath="test_pack/song_48/song_48.chart.json",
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

    assert (
        extract_beat_sync_48slot_features.main(
            ["--training_index_path", str(idx_path), "--workers", "1"]
        )
        == 0
    )

    mert_path = audio_path.with_suffix(".mert.npy")
    np.save(mert_path, np.ones((400, 16), dtype=np.float16))

    d_cfg = config.ItgptDatasetConfig(
        training_index_path=str(idx_path),
        data_root=str(tmp_path),
        audio_feature_type=ddcl_constants.AUDIO_FEATURE_MERT,
        n_frames_per_beat=24,
        mert_cache_suffix=".mert.npy",
        transient_cache_suffix=extract_beat_sync_48slot_features.SPECTRAL48_CACHE_SUFFIX,
    )
    charts = datasets.load_split_charts(d_cfg, "train")
    assert len(charts) == 1
    chart = charts[0]
    assert chart.transient_features is not None
    assert chart.transient_features.shape == (chart.n_beats, 48, 32)
    assert chart.transient_features.dtype == np.float16

    inputs_t, _, mask_t = datasets.pack_charts_tensors(charts, max_beats=64)
    assert "transient" in inputs_t
    assert inputs_t["transient"].shape == (1, 64, 48, 32)
    assert float(inputs_t["transient"][0, chart.n_beats :].abs().max()) == 0.0

    # Verify corrupt_chart_audio zeros & shuffles both 48-frame and 24-frame transients.
    for n_sub in (48, 24):
        unique_audio = np.broadcast_to(
            np.arange(chart.n_beats, dtype=np.float32)[:, None, None],
            chart.beat_audio.shape,
        ).copy()
        unique_tr = np.broadcast_to(
            (np.arange(chart.n_beats, dtype=np.float32) + 50.0)[:, None, None],
            (chart.n_beats, n_sub, 32),
        ).copy()
        chart_u = dataclasses.replace(
            chart, beat_audio=unique_audio, transient_features=unique_tr
        )
        chart_z = datasets.corrupt_chart_audio(chart_u, "zeros", seed=123)
        assert chart_z.transient_features is not None
        assert chart_z.transient_features.shape == (chart.n_beats, n_sub, 32)
        assert float(np.max(np.abs(chart_z.transient_features))) == 0.0

        chart_s = datasets.corrupt_chart_audio(chart_u, "shuffle", seed=99)
        assert chart_s.transient_features is not None
        perm = chart_s.beat_audio[:, 0, 0].astype(np.int64)
        assert np.array_equal(chart_s.transient_features, unique_tr[perm])

    # Shape mismatch guard in pack_charts_tensors.
    chart_24 = dataclasses.replace(
        chart, transient_features=np.ones((chart.n_beats, 24, 32), dtype=np.float16)
    )
    with pytest.raises(ValueError, match="Mismatched transient_features"):
        datasets.pack_charts_tensors([chart, chart_24], max_beats=64)

    # Silence-negative augmentation zeroes 48-slot transient identically.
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


@pytest.mark.parametrize(
    "arch",
    [
        arch_families.ARCH_STAGE1_AXIAL_2D,
        arch_families.ARCH_STAGE1_SELECTIVE_SSM,
        arch_families.ARCH_UNET_DELTANET,
        arch_families.ARCH_DELTANET_CONFORMER,
        arch_families.ARCH_BIGLA_CONFORMER,
        arch_families.ARCH_CONFORMER,
    ],
)
def test_all_six_families_spectral48_silence_invariance_and_slot_resolution(
    arch: str,
) -> None:
    """Verify exact 0.0 silence drift, mask invariance, 24f compat, and 48-slot grads."""
    torch.manual_seed(17)
    kwargs = _small_arch_kwargs(arch)
    base = arch_families.build_arch_model(arch, **kwargs)
    enh = arch_families.build_arch_model(
        arch,
        use_transient_stream=True,
        use_acoustic_novelty=True,
        **kwargs,
    )
    enh.load_state_dict(base.state_dict(), strict=False)
    with torch.no_grad():
        for name, param in enh.named_parameters():
            if any(tag in name for tag in ("transient_", "novelty_proj", "slot48_")):
                param.uniform_(-0.25, 0.25)

    base.eval()
    enh.eval()

    bsz, t_real, t_pad = 2, 12, 20
    zero_inputs_48 = {
        "audio": torch.zeros(bsz, t_pad, 24, 16),
        "transient": torch.zeros(bsz, t_pad, 48, 32),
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
        base_zero_logits, _ = base.forward_with_aux(zero_inputs_48)
        enh_zero_logits, _ = enh.forward_with_aux(zero_inputs_48)
    assert float((enh_zero_logits - base_zero_logits).abs().max()) == 0.0

    # Tail-padding invariance with arbitrary garbage in padded beats.
    real_audio = torch.randn(bsz, t_real, 24, 16)
    real_tr48 = torch.randn(bsz, t_real, 48, 32)
    in_short = {
        "audio": real_audio,
        "transient": real_tr48,
        "bpm": zero_inputs_48["bpm"],
        "difficulty": zero_inputs_48["difficulty"],
        "beat_mask": torch.ones(bsz, t_real),
    }
    in_long = {
        "audio": torch.cat(
            [real_audio, torch.randn(bsz, t_pad - t_real, 24, 16) * 10.0], dim=1
        ),
        "transient": torch.cat(
            [real_tr48, torch.randn(bsz, t_pad - t_real, 48, 32) * 10.0], dim=1
        ),
        "bpm": zero_inputs_48["bpm"],
        "difficulty": zero_inputs_48["difficulty"],
        "beat_mask": zero_inputs_48["beat_mask"],
    }
    with torch.no_grad():
        logits_short, _ = enh.forward_with_aux(in_short)
        logits_long, _ = enh.forward_with_aux(in_long)
    assert torch.allclose(logits_short, logits_long[:, :t_real], atol=1e-4, rtol=1e-4)

    # Backwards compatibility with 24-frame transient inputs.
    in_24 = {
        **in_short,
        "transient": torch.randn(bsz, t_real, 24, 32),
    }
    with torch.no_grad():
        logits_24, _ = enh.forward_with_aux(in_24)
    assert logits_24.shape == (bsz, t_real, 48)
    assert torch.isfinite(logits_24).all()

    # Invalid transient frame count raises ValueError.
    with pytest.raises(ValueError, match="24 or 48"):
        enh.forward_with_aux(
            {**in_short, "transient": torch.randn(bsz, t_real, 12, 32)}
        )

    # Gradient check on native 48-slot parameters.
    enh.train()
    logits_train, _ = enh.forward_with_aux(in_long)
    loss = logits_train[:, :t_real].square().mean()
    loss.backward()
    assert enh.transient_stem is not None
    assert enh.transient_stem.slot48_logit_head.weight.grad is not None
    assert float(enh.transient_stem.slot48_logit_head.weight.grad.abs().max()) > 0.0
    assert enh.transient_stem.slot48_dw_conv.weight.grad is not None
    assert float(enh.transient_stem.slot48_dw_conv.weight.grad.abs().max()) > 0.0


@pytest.mark.parametrize(
    "arch",
    [
        arch_families.ARCH_STAGE1_AXIAL_2D,
        arch_families.ARCH_STAGE1_SELECTIVE_SSM,
        arch_families.ARCH_UNET_DELTANET,
        arch_families.ARCH_DELTANET_CONFORMER,
        arch_families.ARCH_BIGLA_CONFORMER,
        arch_families.ARCH_CONFORMER,
    ],
)
def test_all_six_families_spectral48_compile_fullgraph(arch: str) -> None:
    """All 6 modern families compile with fullgraph=True on 48-slot inputs."""
    torch.manual_seed(0)
    kwargs = dict(_small_arch_kwargs(arch))
    kwargs["cnn_hidden"] = 4
    kwargs["cond_dim"] = 8
    kwargs["n_layers"] = 2
    if arch == arch_families.ARCH_UNET_DELTANET:
        kwargs.update(
            {
                "d_sub24": 8,
                "d_sub6": 12,
                "d_beat": 16,
                "conformer_interval": 2,
                "gla_chunk_size": 4,
            }
        )
    else:
        kwargs["d_model"] = 16
        kwargs["d_skip"] = 8
        if arch in (
            arch_families.ARCH_STAGE1_AXIAL_2D,
            arch_families.ARCH_DELTANET_CONFORMER,
            arch_families.ARCH_BIGLA_CONFORMER,
        ):
            kwargs["conformer_interval"] = 2
            kwargs["gla_chunk_size"] = 4
        elif arch == arch_families.ARCH_STAGE1_SELECTIVE_SSM:
            kwargs["ssm_d_state"] = 4
            kwargs["ssm_chunk_size"] = 4
    model = arch_families.build_arch_model(
        arch,
        use_transient_stream=True,
        use_acoustic_novelty=True,
        **kwargs,
    )
    model.eval()
    inputs = {
        "audio": torch.randn(1, 8, 24, 16),
        "transient": torch.randn(1, 8, 48, 32),
        "bpm": torch.full((1, 1), 120.0),
        "difficulty": torch.full((1, 1), 8.0),
        "beat_mask": torch.ones(1, 8),
    }
    try:
        compiled = torch.compile(model, backend="eager", fullgraph=True)
        with torch.no_grad():
            eager_out = model(inputs)
            comp_out = compiled(inputs)
        assert torch.allclose(eager_out, comp_out, atol=1e-5, rtol=1e-5)
    finally:
        torch._dynamo.reset()


def test_legacy_transient_checkpoint_load_placement_model_backwards_compat(
    tmp_path: pathlib.Path,
) -> None:
    """trainers.load_placement_model loads legacy 24f transient checkpoints with strict=True."""
    torch.manual_seed(11)
    kwargs = _small_arch_kwargs(arch_families.ARCH_CONFORMER)
    model = arch_families.build_arch_model(
        arch_families.ARCH_CONFORMER,
        use_transient_stream=True,
        use_acoustic_novelty=True,
        **kwargs,
    )
    model.eval()
    legacy_state = {
        key: val
        for key, val in model.state_dict().items()
        if not key.startswith("transient_stem.slot48_")
    }
    ckpt_path = tmp_path / "legacy_24f.pt"
    torch.save(
        {"model_config": model.model_config(), "state_dict": legacy_state},
        ckpt_path,
    )

    loaded = trainers.load_placement_model(ckpt_path, device="cpu")
    in_24 = {
        "audio": torch.randn(1, 12, 24, 16),
        "transient": torch.randn(1, 12, 24, 32),
        "bpm": torch.full((1, 1), 125.0),
        "difficulty": torch.full((1, 1), 8.0),
        "beat_mask": torch.ones(1, 12),
    }
    with torch.no_grad():
        assert torch.allclose(loaded(in_24), model(in_24), atol=1e-6, rtol=1e-6)

    # Genuinely truncated state_dicts (missing only part of slot48_*) must still fail strict load.
    partial_state = {
        key: val
        for key, val in model.state_dict().items()
        if key != "transient_stem.slot48_logit_head.weight"
    }
    with pytest.raises(RuntimeError, match="Missing key"):
        model.load_state_dict(partial_state, strict=True)


def test_spectral48_preloaded_waveform_and_song_median_log_mel(
    tmp_path: pathlib.Path,
) -> None:
    """Preloaded y= matches file-loaded STFT extraction and _song_median_log_mel works."""
    import librosa

    audio_path, _ = _write_synthetic_song(tmp_path, song_id="preload_check", n_beats=10)
    feats_file, times_file = spectral48.extract_spectral48_frame_features(
        audio_path, device="cpu"
    )
    y_mono, loaded_sr = librosa.load(audio_path, sr=spectral48.SPECTRAL48_SR, mono=True)
    feats_mem, times_mem = spectral48.extract_spectral48_frame_features(
        audio_path, sr=int(loaded_sr), y=y_mono, device="cpu"
    )
    np.testing.assert_allclose(times_mem, times_file, atol=1e-12)
    np.testing.assert_allclose(feats_mem, feats_file, atol=1e-6)

    rng = np.random.default_rng(19)
    s_pow = np.abs(rng.standard_normal((257, 32))).astype(np.float32) ** 2
    out_np = spectral48._song_median_log_mel(s_pow, sr=22050, n_fft=512, n_mels=8)
    out_t = spectral48._song_median_log_mel_torch(
        torch.from_numpy(s_pow), sr=22050, n_fft=512, n_mels=8
    ).numpy()
    assert out_np.shape == (32, 8) and out_np.dtype == np.float32
    np.testing.assert_allclose(out_np, out_t, atol=1e-6)


def test_spectral48_44k_upper_band_hihat_and_silence() -> None:
    sr = spectral48.SPECTRAL48_44K_SR
    silent = np.zeros(sr * 2, dtype=np.float32)
    f_sil, t_sil = spectral48.extract_spectral48_44k_frame_features(
        "unused.wav", y=silent, device="cpu"
    )
    assert f_sil.shape[1] == spectral48.SPECTRAL48_44K_FEATURE_DIM == 48
    assert np.all(f_sil == 0.0)
    beat_times = np.array([0.0, 0.5, 1.0, 1.5, 2.0], dtype=np.float64)
    aligned_sil = spectral48.align_spectral48_features_to_beats(
        f_sil, t_sil, beat_times
    )
    assert aligned_sil.shape == (4, 48, 48)
    assert np.all(aligned_sil == 0.0)

    # First half: 100 Hz 808 kick only; second half: 12.5 kHz hi-hat above 22.05 kHz Nyquist!
    t = np.arange(sr * 2, dtype=np.float32) / float(sr)
    y = np.zeros_like(t)
    y[(t >= 0.1) & (t < 0.9)] = 0.5 * np.sin(
        2.0 * np.pi * 100.0 * t[(t >= 0.1) & (t < 0.9)]
    )
    y[(t >= 1.1) & (t < 1.9)] = 0.5 * np.sin(
        2.0 * np.pi * 12500.0 * t[(t >= 1.1) & (t < 1.9)]
    )
    aligned = spectral48.compute_beat_synced_spectral48_44k_features(
        "unused.wav", beat_times, y=y, device="cpu"
    )
    assert aligned.shape == (4, 48, 48)
    assert aligned.dtype == np.float16
    assert np.all(np.isfinite(aligned))
    # Channel 38 is 10-16 kHz log-energy (strictly above legacy 11.025 kHz Nyquist).
    assert (
        float(np.mean(aligned[2:4, :, 38])) > float(np.mean(aligned[0:2, :, 38])) * 3.0
    )


def test_spectral48_44k_extract_cli_and_stage1_loader(tmp_path: pathlib.Path) -> None:
    audio_path, chart_path = _write_synthetic_song(
        tmp_path, song_id="fullband_cli", n_beats=8
    )
    assert (
        extract_beat_sync_48slot_features.main(
            ["--data_dir", str(tmp_path), "--workers", "1", "--fullband_44k"]
        )
        == 0
    )
    out_path = audio_path.with_suffix(spectral48.SPECTRAL48_44K_CACHE_SUFFIX)
    assert out_path.is_file()
    arr = np.load(out_path, allow_pickle=False)
    assert arr.ndim == 3 and arr.shape[1] == 48 and arr.shape[2] == 48
    assert arr.dtype == np.float16
    assert chart_path.is_file()


def test_spectral48_44k_chunked_complex_flux_matches_unchunked() -> None:
    """Chunked 8192-frame complex-domain flux must match unchunked across seam."""
    sr = spectral48.SPECTRAL48_44K_SR
    hop = spectral48.SPECTRAL48_44K_HOP_LENGTH
    n_sharp = spectral48.SPECTRAL48_44K_N_FFT_SHARP
    rng = np.random.default_rng(123)
    # 25s at 44.1 kHz / hop=128 -> ~8614 frames, crossing the 8192-frame seam.
    y = rng.standard_normal(sr * 25).astype(np.float32) * 0.2
    feats, _ = spectral48.extract_spectral48_44k_frame_features(
        "unused.wav", y=y, device="cpu"
    )
    assert feats.shape[0] > 8192 and feats.shape[1] == 48

    # Recompute complex-domain flux channels (cols 40..43) unchunked on a slice
    # spanning the 8192-frame boundary and verify exact agreement.
    y_t = torch.from_numpy(y)
    win = torch.hann_window(n_sharp, periodic=True, dtype=torch.float32)
    stft = torch.stft(
        y_t,
        n_fft=n_sharp,
        hop_length=hop,
        win_length=n_sharp,
        window=win,
        center=True,
        pad_mode="constant",
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    mag = stft.abs()
    phi = torch.angle(stft.to(torch.complex128))
    mag_prev = torch.cat([mag[:, :1], mag[:, :-1]], dim=1)
    phi_prev = torch.cat([phi[:, :1], phi[:, :-1]], dim=1)
    phi_prev2 = torch.cat([phi[:, :2], phi[:, :-2]], dim=1)
    s_pred = mag_prev.to(torch.complex128) * torch.exp(
        1j * (2.0 * phi_prev - phi_prev2)
    )
    cd_dev = (stft.to(torch.complex128) - s_pred).abs().to(torch.float32)
    mel_fb_4 = torch.from_numpy(
        spectral48._cached_mel_filterbank(
            sr, n_sharp, spectral48.SPECTRAL48_N_COMPLEX_BANDS
        )
    ).to(dtype=torch.float32)
    cd_4 = torch.matmul(mel_fb_4, cd_dev).transpose(0, 1)
    cd_sum = cd_4.sum(dim=1)
    med_cd = float(torch.median(cd_sum[cd_sum > 1e-12]).item())
    cd_scale = float(spectral48.SPECTRAL48_N_COMPLEX_BANDS) / max(med_cd, 1e-12)
    ref_cd = torch.log1p(torch.clamp(cd_4, min=0.0) * cd_scale).numpy()
    np.testing.assert_allclose(feats[8188:8198, 40:44], ref_cd[8188:8198], atol=1e-6)
