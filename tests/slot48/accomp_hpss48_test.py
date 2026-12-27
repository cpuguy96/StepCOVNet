from __future__ import annotations

import json
import pathlib
from unittest import mock

import numpy as np
import pytest
import soundfile as sf
import torch

from stepcovnet.slot48 import (
    accomp_hpss48,
    accomp_hpss48_extract_cli,
    stems48,
)


def test_median_filter_and_hpss_chunk_boundary_exactness() -> None:
    empty = torch.zeros((0, 10), dtype=torch.float32)
    assert accomp_hpss48._hpss_percussive_magnitude(empty).shape == (0, 10)

    tiny = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float32)
    assert torch.equal(
        accomp_hpss48._median_filter_1d_reflect(tiny, kernel_size=1, dim=1), tiny
    )
    # pad > length triggers replicate fallback safely.
    rep = accomp_hpss48._median_filter_1d_reflect(tiny, kernel_size=17, dim=1)
    assert rep.shape == tiny.shape
    rep_f = accomp_hpss48._median_filter_1d_reflect(tiny, kernel_size=17, dim=0)
    assert rep_f.shape == tiny.shape

    gen = torch.Generator().manual_seed(7)
    mag = torch.rand((64, 97), generator=gen, dtype=torch.float32)
    full = accomp_hpss48._hpss_percussive_magnitude(
        mag, kernel_size=17, margin=2.0, chunk_frames=10_000
    )
    chunked = accomp_hpss48._hpss_percussive_magnitude(
        mag, kernel_size=17, margin=2.0, chunk_frames=23
    )
    assert torch.allclose(full, chunked, atol=1e-6, rtol=1e-6)


def test_compute_from_stems_silence_validation_and_vocal_exclusion() -> None:
    assert stems48._ACCOMP_HPSS48_FEATURE_DIM == accomp_hpss48.ACCOMP_HPSS48_FEATURE_DIM
    assert (
        stems48._ACCOMP_HPSS48_IMPULSE_INDICES
        == accomp_hpss48.ACCOMP_HPSS48_IMPULSE_CHANNEL_INDICES
    )
    with pytest.raises(ValueError, match="shape"):
        accomp_hpss48.compute_accomp_hpss48_frame_features_from_stems(
            torch.zeros((2, 100), dtype=torch.float32)
        )

    f_empty, t_empty = accomp_hpss48.compute_accomp_hpss48_frame_features_from_stems(
        torch.zeros((4, 0), dtype=torch.float32)
    )
    assert f_empty.shape == (1, 4) and np.all(f_empty == 0.0)
    assert t_empty.shape == (1,)

    sr = accomp_hpss48.ACCOMP_HPSS48_SR
    f_sil, _ = accomp_hpss48.compute_accomp_hpss48_frame_features_from_stems(
        torch.zeros((4, sr // 2), dtype=torch.float32)
    )
    assert np.all(f_sil == 0.0)

    # Cancelled drums + bass == 0 with non-zero vocal still produces strict zeros.
    t_half = np.arange(sr // 2, dtype=np.float32) / float(sr)
    tone = (0.5 * np.sin(2.0 * np.pi * 440.0 * t_half)).astype(np.float32)
    f_cancel, _ = accomp_hpss48.compute_accomp_hpss48_frame_features_from_stems(
        torch.from_numpy(np.stack([tone, -tone, np.zeros_like(tone), tone], axis=0))
    )
    assert np.all(f_cancel == 0.0)

    # Low sample rate where 500-12000 Hz bands have no bins returns exact zeros.
    f_low_sr, t_low_sr = accomp_hpss48.compute_accomp_hpss48_frame_features_from_stems(
        torch.from_numpy(
            np.stack([tone, np.zeros_like(tone), np.zeros_like(tone), tone], axis=0)
        ),
        sr=400,
    )
    assert f_low_sr.shape == (t_low_sr.shape[0], 4) and np.all(f_low_sr == 0.0)

    # Near-zero audio just above sample floor whose STFT mag stays below floor.
    tiny_stems = torch.zeros((4, sr // 4), dtype=torch.float32)
    tiny_stems[0, 512] = 2e-6
    with mock.patch.object(
        torch,
        "stft",
        return_value=torch.zeros((513, 8), dtype=torch.complex64),
        autospec=True,
    ):
        f_tiny, t_tiny = accomp_hpss48.compute_accomp_hpss48_frame_features_from_stems(
            tiny_stems
        )
    assert f_tiny.shape == (t_tiny.shape[0], 4) and np.all(f_tiny == 0.0)

    # Mid-band (1.2 kHz) burst at 0.25 s + high-band (5 kHz) bell at 0.5 s + vocal.
    t = np.arange(sr, dtype=np.float32) / float(sr)
    mid_env = np.exp(-np.maximum(t - 0.25, 0.0) / 0.015) * (t >= 0.25)
    mid_hit = (0.6 * mid_env * np.sin(2.0 * np.pi * 1200.0 * t)).astype(np.float32)
    bell_env = np.exp(-np.maximum(t - 0.5, 0.0) / 0.015) * (t >= 0.5)
    bell = (0.6 * bell_env * np.sin(2.0 * np.pi * 5000.0 * t)).astype(np.float32)
    pad = (0.15 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    vocal_a = (0.9 * np.sin(2.0 * np.pi * 1800.0 * t)).astype(np.float32)
    vocal_b = (0.0 * t).astype(np.float32)

    stems_with_vox = torch.from_numpy(np.stack([bell, pad, mid_hit, vocal_a], axis=0))
    stems_no_vox = torch.from_numpy(np.stack([bell, pad, mid_hit, vocal_b], axis=0))
    f_a, times_a = accomp_hpss48.compute_accomp_hpss48_frame_features_from_stems(
        stems_with_vox
    )
    f_b, _ = accomp_hpss48.compute_accomp_hpss48_frame_features_from_stems(stems_no_vox)
    f_fp16, _ = accomp_hpss48.compute_accomp_hpss48_frame_features_from_stems(
        stems_with_vox.to(dtype=torch.float16)
    )

    # Vocals stem (index 3) is strictly excluded; fp16 input casts cleanly to fp32.
    assert np.allclose(f_a, f_b, atol=1e-6)
    assert np.allclose(f_a, f_fp16, atol=5e-3)
    assert np.all(np.isfinite(f_a))
    # Verify band-sliced HPSS matches full-band HPSS bit-for-bit.
    win = torch.hann_window(accomp_hpss48.ACCOMP_HPSS48_N_FFT, dtype=torch.float32)
    accomp_ref = stems_with_vox[:3].sum(dim=0)
    mag_full = torch.stft(
        accomp_ref,
        n_fft=accomp_hpss48.ACCOMP_HPSS48_N_FFT,
        hop_length=accomp_hpss48.ACCOMP_HPSS48_HOP_LENGTH,
        win_length=accomp_hpss48.ACCOMP_HPSS48_N_FFT,
        window=win,
        center=True,
        pad_mode="constant",
        normalized=False,
        onesided=True,
        return_complex=True,
    ).abs()
    freqs = torch.fft.rfftfreq(accomp_hpss48.ACCOMP_HPSS48_N_FFT, d=1.0 / float(sr))
    hi_mask = (freqs >= accomp_hpss48.ACCOMP_HPSS48_HI_BAND_HZ[0]) & (
        freqs <= accomp_hpss48.ACCOMP_HPSS48_HI_BAND_HZ[1]
    )
    mag_p_full = accomp_hpss48._hpss_percussive_magnitude(mag_full)
    fmean = mag_full.mean(dim=0)
    act = fmean >= (0.05 * float(fmean.max().item()))
    med_s = max(float(fmean[act].median().item()), 1e-6)
    log_p_full = torch.log1p(torch.clamp(mag_p_full / med_s, min=0.0))
    ref_hi_e = log_p_full[hi_mask].mean(dim=0).numpy()
    assert np.allclose(f_a[:, 3], ref_hi_e, atol=1e-6)

    # Channel semantics: ch 0 peaks at 0.25 s, ch 1/2 peak at 0.5 s, ch 2 >= ch 1, ch 3 > 0.
    mid_peak = int(np.argmax(f_a[:, 0]))
    hi_peak = int(np.argmax(f_a[:, 2]))
    assert abs(float(times_a[mid_peak]) - 0.25) < 0.03
    assert abs(float(times_a[hi_peak]) - 0.5) < 0.03
    assert float(f_a[hi_peak, 2]) > float(np.median(f_a[:, 2])) * 3.0
    assert np.all(f_a[:, 2] >= f_a[:, 1] - 1e-6)
    assert float(f_a[hi_peak, 3]) > 0.0


def test_extract_reuses_stems_sep_cache_and_handles_oom(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sr = accomp_hpss48.ACCOMP_HPSS48_SR
    t = np.arange(sr, dtype=np.float32) / float(sr)
    wav = (0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    audio_file = tmp_path / "song.wav"
    sf.write(str(audio_file), wav, sr)

    sep_calls = {"n": 0}

    def _fake_sep(
        wav_44k: torch.Tensor, device: torch.device, *, batch_size: int = 8
    ) -> torch.Tensor:
        del device, batch_size
        sep_calls["n"] += 1
        mono = wav_44k.mean(dim=0, keepdim=True)
        return mono.repeat(4, 1) * 0.25

    monkeypatch.setattr(stems48, "separate_four_stems", _fake_sep)
    stems48.clear_stems_separation_cache()

    stems48.extract_stems48_44k_frame_features(audio_file, device="cpu")
    feats, f_times = accomp_hpss48.extract_accomp_hpss48_frame_features(
        audio_file, device="cpu"
    )
    assert sep_calls["n"] == 1
    assert feats.shape == (f_times.shape[0], 4)

    beat_times = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    aligned = accomp_hpss48.compute_beat_synced_accomp_hpss48_features(
        audio_file, beat_times, device="cpu"
    )
    assert aligned.shape == (2, 48, 4)
    assert aligned.dtype == np.float16
    assert sep_calls["n"] == 1

    # None return from load_or_separate_four_stems -> zero fallback.
    with mock.patch.object(
        stems48, "load_or_separate_four_stems", return_value=None, autospec=True
    ):
        f_none, t_none = accomp_hpss48.extract_accomp_hpss48_frame_features(
            audio_file, device="cpu"
        )
    assert f_none.shape == (1, 4) and t_none.shape == (1,)

    # CUDA OOM fallback to CPU + non-OOM RuntimeError propagation.
    fake_stems = torch.zeros((4, 2048), dtype=torch.float32)
    calls = {"n": 0}

    def _oom_then_ok(stems_t: torch.Tensor, **kwargs):
        del stems_t, kwargs
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("CUDA out of memory")
        return np.zeros((4, 4), dtype=np.float32), np.arange(4, dtype=np.float64)

    with (
        mock.patch.object(
            stems48,
            "load_or_separate_four_stems",
            return_value=(fake_stems[0], fake_stems, torch.device("cuda")),
            autospec=True,
        ),
        mock.patch.object(
            accomp_hpss48,
            "compute_accomp_hpss48_frame_features_from_stems",
            side_effect=_oom_then_ok,
            autospec=True,
        ),
        mock.patch.object(torch.cuda, "is_available", return_value=True, autospec=True),
        mock.patch.object(torch.cuda, "empty_cache", autospec=True) as mock_empty,
    ):
        f_oom, _ = accomp_hpss48.extract_accomp_hpss48_frame_features(
            audio_file, device="cuda"
        )
    assert calls["n"] == 2 and f_oom.shape == (4, 4)
    mock_empty.assert_called_once()

    with (
        mock.patch.object(
            stems48,
            "load_or_separate_four_stems",
            return_value=(fake_stems[0], fake_stems, torch.device("cpu")),
            autospec=True,
        ),
        mock.patch.object(
            accomp_hpss48,
            "compute_accomp_hpss48_frame_features_from_stems",
            side_effect=RuntimeError("boom"),
            autospec=True,
        ),
        pytest.raises(RuntimeError, match="boom"),
    ):
        accomp_hpss48.extract_accomp_hpss48_frame_features(audio_file, device="cpu")


def test_accomp_hpss48_extract_cli_end_to_end(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from stepcovnet.dataset_prep import constants as prep_constants
    from stepcovnet.dataset_prep import models as prep_models

    assert accomp_hpss48_extract_cli._resolve_device("cpu") == torch.device("cpu")
    with mock.patch.object(
        torch.cuda, "is_available", return_value=False, autospec=True
    ):
        assert accomp_hpss48_extract_cli._resolve_device("auto") == torch.device("cpu")

    with pytest.raises(SystemExit):
        accomp_hpss48_extract_cli.main([])

    sr = accomp_hpss48.ACCOMP_HPSS48_SR
    t = np.arange(sr, dtype=np.float32) / float(sr)

    def _write_song(
        song_id: str,
        *,
        wav: np.ndarray,
        bpm: float = 120.0,
        times: list[float] | None = None,
    ) -> tuple[pathlib.Path, pathlib.Path]:
        sdir = tmp_path / "pack" / song_id
        sdir.mkdir(parents=True, exist_ok=True)
        audio_p = sdir / f"{song_id}.wav"
        sf.write(str(audio_p), wav, sr)
        charts = (
            []
            if times is None
            else [
                prep_models.ParsedChart(
                    summary=prep_models.ChartSummary(
                        "dance-single", "challenge", "standard", 10, "", "", len(times)
                    ),
                    times_sec=times,
                    arrow_rows=["1000"] * len(times),
                    column_codes=[64] * len(times),
                )
            ]
        )
        pack = prep_models.ParsedSongPack(
            schema_version=prep_constants.SCHEMA_VERSION,
            normalized_bundle="pack",
            normalized_id=song_id,
            source_pack_relpath=f"pack/{song_id}",
            source_simfile=f"{song_id}.sm",
            metadata=prep_models.SimfileMetadata(
                title=song_id,
                artist="A",
                subtitle="",
                music_filename=audio_p.name,
                offset_sec=0.0,
                initial_bpm=bpm,
                bpm_segments=[prep_models.BpmSegment(0.0, bpm)],
                selectable=True,
                timing_segments=[prep_models.TimingSegment(0.0, 0.0, bpm)]
                if bpm > 0
                else [],
            ),
            charts=charts,
            default_chart_index=0,
            available_charts=[],
            audio_filename=audio_p.name,
            audio_source="copied",
            audio_resolved_relpath=audio_p.name,
            warnings=[],
        )
        chart_p = sdir / f"{song_id}.chart.json"
        chart_p.write_text(json.dumps(pack.as_dict()), encoding="utf-8")
        return audio_p, chart_p

    audio_path, chart_path = _write_song(
        "song1",
        wav=(
            0.4
            * np.exp(-np.maximum(t - 0.5, 0.0) / 0.02)
            * (t >= 0.5)
            * np.sin(2.0 * np.pi * 4000.0 * t)
        ).astype(np.float32),
        times=[0.0, 0.5, 1.0],
    )
    audio2, _ = _write_song(
        "song2",
        wav=np.zeros(sr // 2, dtype=np.float32),
        times=None,
    )

    monkeypatch.setattr(
        stems48,
        "separate_four_stems",
        lambda wav_44k, device, *, batch_size=8: (
            wav_44k.mean(dim=0, keepdim=True).repeat(4, 1) * 0.25
        ),
    )
    stems48.clear_stems_separation_cache()

    rc = accomp_hpss48_extract_cli.main(
        ["--data_dir", str(tmp_path), "--device", "cpu", "--limit", "1"]
    )
    assert rc == 0
    out1 = audio_path.with_suffix(".accomp_hpss48.npy")
    assert out1.is_file()
    arr1 = np.load(out1)
    assert arr1.ndim == 3 and arr1.shape[1:] == (48, 4) and arr1.dtype == np.float16
    assert np.all(np.isfinite(arr1)) and float(arr1.max()) > 0.0

    # Second pass with --skip_existing skips song1 and processes song2 (silent -> zeros).
    rc2 = accomp_hpss48_extract_cli.main(
        ["--data_dir", str(tmp_path), "--device", "cpu", "--skip_existing"]
    )
    assert rc2 == 0
    out2 = audio2.with_suffix(".accomp_hpss48.npy")
    assert out2.is_file()
    arr2 = np.load(out2)
    assert arr2.shape == (1, 48, 4) and np.all(arr2 == 0.0)

    # Third pass via --training_index_paths with --skip_existing has 0 pending.
    from stepcovnet.dataset_prep import training_index

    idx_path = tmp_path / "training_index.json"
    entries = [
        training_index.TrainingIndexEntry(
            split="val",
            normalized_bundle="pack",
            normalized_id="song1",
            chart_index=0,
            output_relpath="pack/song1",
            difficulty="challenge",
            meter=10,
            num_steps=3,
            audio_relpath="pack/song1/song1.wav",
            chart_relpath="pack/song1/song1.chart.json",
        )
    ]
    idx = training_index.TrainingIndex(
        schema_version=prep_constants.SCHEMA_VERSION,
        output_dir=str(tmp_path),
        split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
        split_seed=1,
        val_fraction=0.1,
        created_at="2026-12-26T00:00:00Z",
        counts=training_index.counts_from_entries(entries),
        entries=entries,
    )
    training_index.save_training_index(idx, idx_path)
    rc3 = accomp_hpss48_extract_cli.main(
        [
            "--training_index_paths",
            str(idx_path),
            "--device",
            "cpu",
            "--skip_existing",
        ]
    )
    assert rc3 == 0

    with pytest.raises(SystemExit):
        accomp_hpss48_extract_cli.main(
            ["--data_dir", str(tmp_path), "--shard_index", "2", "--num_shards", "2"]
        )
    rc_shard = accomp_hpss48_extract_cli.main(
        [
            "--data_dir",
            str(tmp_path),
            "--device",
            "cpu",
            "--shard_index",
            "0",
            "--num_shards",
            "2",
            "--skip_existing",
        ]
    )
    assert rc_shard == 0

    # Malformed chart JSON missing required keys raises KeyError -> caught cleanly.
    key_err_chart = tmp_path / "missing_keys.chart.json"
    key_err_chart.write_text(
        json.dumps({"schema_version": prep_constants.SCHEMA_VERSION}), encoding="utf-8"
    )
    shape_k, _dt_k, err_k = accomp_hpss48_extract_cli._process_one_song(
        audio_path=str(audio_path),
        chart_path=str(key_err_chart),
        out_path=tmp_path / "k.npy",
        n_slots=48,
        device=torch.device("cpu"),
        batch_chunks=4,
    )
    assert shape_k is None and err_k is not None

    # Exercise skip/error branches directly in _process_one_song and main().
    _write_song(
        "song3",
        wav=np.zeros(sr // 4, dtype=np.float32),
        bpm=-120.0,
        times=[0.0, 0.5],
    )
    with mock.patch.object(
        accomp_hpss48_extract_cli.os.path,
        "relpath",
        side_effect=ValueError("cross-drive"),
        autospec=True,
    ):
        rc_skip = accomp_hpss48_extract_cli.main(
            ["--data_dir", str(tmp_path), "--device", "cpu", "--skip_existing"]
        )
    assert rc_skip == 0

    shape, _dt, err = accomp_hpss48_extract_cli._process_one_song(
        audio_path=str(tmp_path / "missing.wav"),
        chart_path=str(chart_path),
        out_path=tmp_path / "m.npy",
        n_slots=48,
        device=torch.device("cpu"),
        batch_chunks=4,
    )
    assert shape is None and err == "missing audio file"

    bad_chart = tmp_path / "bad.chart.json"
    bad_chart.write_text("{not json", encoding="utf-8")
    shape_b, _dt_b, err_b = accomp_hpss48_extract_cli._process_one_song(
        audio_path=str(audio_path),
        chart_path=str(bad_chart),
        out_path=tmp_path / "b.npy",
        n_slots=48,
        device=torch.device("cpu"),
        batch_chunks=4,
    )
    assert shape_b is None and err_b is not None

    # Batch > prefetch_depth (2) and > 5 songs covers prefetch replenishment,
    # non-logged progress index (idx=6), and RuntimeError skip inside _process_one_song.
    batch_root = tmp_path / "batch7"
    tiny_wav = np.full(sr // 10, 0.2, dtype=np.float32)
    for idx in range(7):
        s_id = f"b{idx:02d}"
        sdir = batch_root / "pack" / s_id
        sdir.mkdir(parents=True, exist_ok=True)
        ap = sdir / f"{s_id}.wav"
        sf.write(str(ap), tiny_wav, sr)
        _, cp = _write_song(f"tmp_b{idx:02d}", wav=tiny_wav, times=[0.0, 0.5])
        doc = json.loads(cp.read_text(encoding="utf-8"))
        doc["normalized_id"] = s_id
        doc["metadata"]["music_filename"] = ap.name
        doc["audio_filename"] = ap.name
        doc["audio_resolved_relpath"] = ap.name
        (sdir / f"{s_id}.chart.json").write_text(json.dumps(doc), encoding="utf-8")

    call_n = {"n": 0}

    def _fake_beat_hpss(*_a, **_kw) -> np.ndarray:
        call_n["n"] += 1
        if call_n["n"] == 1:
            raise RuntimeError("boom during hpss")
        return np.zeros((2, 48, 4), dtype=np.float16)

    with mock.patch.object(
        accomp_hpss48,
        "compute_beat_synced_accomp_hpss48_features",
        side_effect=_fake_beat_hpss,
        autospec=True,
    ):
        rc_batch = accomp_hpss48_extract_cli.main(
            ["--data_dir", str(batch_root), "--device", "cpu"]
        )
    assert rc_batch == 0
    assert call_n["n"] == 7
