from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import subprocess
import sys
from unittest import mock

import numpy as np
import pytest
import soundfile as sf
import torch

from stepcovnet.beat_tracking import beat_grid as beat_grid_mod
from stepcovnet.core import audio_cache as core_audio_cache
from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.generator import presets
from stepcovnet.slot48 import spectral48, stems48, superflux48, superflux48_extract_cli
from stepcovnet.stage1 import config as s1_config
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage1.inference import (
    audio_cache,
    ensemble,
    member_cache,
    predict_audio,
)
from stepcovnet.stage1.trainers import drumless_aug


def _write_test_wav(path: pathlib.Path, sr: int = 22050, dur_sec: float = 2.0) -> None:
    t = np.arange(int(sr * dur_sec), dtype=np.float32) / float(sr)
    vib = 0.05 * np.sin(
        2.0 * np.pi * (440.0 + 12.0 * np.sin(2.0 * np.pi * 6.0 * t)) * t
    )
    env1 = np.where(
        (t >= 0.5) & (t < 0.75), np.exp(-15.0 * np.maximum(0.0, t - 0.5)), 0.0
    )
    env2 = np.where(
        (t >= 1.0) & (t < 1.25), np.exp(-15.0 * np.maximum(0.0, t - 1.0)), 0.0
    )
    sig = (
        vib
        + 0.6 * env1 * np.sin(2.0 * np.pi * 880.0 * t)
        + 0.6 * env2 * np.sin(2.0 * np.pi * 3500.0 * t)
    )
    sf.write(str(path), sig.astype(np.float32), sr)


def _write_song_dir(
    root: pathlib.Path,
    song_id: str,
    *,
    write_wav: bool = True,
    bpm: float = 120.0,
    times: list[float] | None = None,
) -> tuple[pathlib.Path, pathlib.Path]:
    sdir = root / "pack" / song_id
    sdir.mkdir(parents=True, exist_ok=True)
    wav = sdir / f"{song_id}.wav"
    if write_wav:
        _write_test_wav(wav)
    chart_times = [0.0, 0.5, 1.0] if times is None else times
    charts = (
        [
            prep_models.ParsedChart(
                summary=prep_models.ChartSummary(
                    "dance-single",
                    "challenge",
                    "standard",
                    10,
                    "",
                    "",
                    len(chart_times),
                ),
                times_sec=chart_times,
                arrow_rows=["1000"] * len(chart_times),
                column_codes=[64] * len(chart_times),
            )
        ]
        if chart_times
        else []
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
            music_filename=wav.name,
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
        audio_filename=wav.name,
        audio_source="copied",
        audio_resolved_relpath=wav.name,
        warnings=[],
    )
    chart_json = sdir / f"{song_id}.chart.json"
    chart_json.write_text(json.dumps(pack.as_dict()), encoding="utf-8")
    return wav, chart_json


def test_superflux48_silence_gain_and_waveform_variants(
    tmp_path: pathlib.Path,
) -> None:
    """Silent audio returns exact zeros; active audio is mastering-gain invariant."""
    f_sil, t_sil = superflux48.compute_superflux48_frame_features_from_waveform(
        np.zeros(22050, dtype=np.float32)
    )
    assert f_sil.shape == (1, 4)
    assert np.all(f_sil == 0.0)
    assert t_sil.shape == (1,)

    # Very short clip (<= lag frames) still returns valid zero-diff shape
    f_short, _ = superflux48.compute_superflux48_frame_features_from_waveform(
        np.ones(64, dtype=np.float32) * 0.5,
        n_fft=64,
        hop_length=64,
    )
    assert f_short.shape[1] == 4
    assert np.all(np.isfinite(f_short))

    sr = superflux48.SUPERFLUX48_SR
    t = np.arange(sr * 2, dtype=np.float32) / float(sr)
    env = np.where(t >= 0.5, np.exp(-12.0 * np.maximum(0.0, t - 0.5)), 0.0)
    sig = (
        env
        * (
            np.sin(2.0 * np.pi * 120.0 * t)
            + np.sin(2.0 * np.pi * 880.0 * t)
            + np.sin(2.0 * np.pi * 4000.0 * t)
        )
    ).astype(np.float32)

    f1, t1 = superflux48.compute_superflux48_frame_features_from_waveform(sig)
    f2, t2 = superflux48.compute_superflux48_frame_features_from_waveform(sig * 0.1)
    assert f1.shape[1] == 4
    assert np.all(f1 >= 0.0)
    assert np.all(np.isfinite(f1))
    assert np.allclose(f1, f2, atol=1e-4)
    assert np.array_equal(t1, t2)
    for ch in range(4):
        assert float(f1[:, ch].max()) > 0.05

    # Stereo numpy & stereo/mono torch & non-cuda/cpu device fallback
    f_np_st, _ = superflux48.compute_superflux48_frame_features_from_waveform(
        np.stack([sig, sig], axis=0), device="meta"
    )
    assert np.allclose(f1, f_np_st, atol=1e-4)
    f_pt_1d, _ = superflux48.compute_superflux48_frame_features_from_waveform(
        torch.from_numpy(sig)
    )
    assert np.allclose(f1, f_pt_1d, atol=1e-4)
    f_pt_st, _ = superflux48.compute_superflux48_frame_features_from_waveform(
        torch.stack([torch.from_numpy(sig), torch.from_numpy(sig)], dim=0)
    )
    assert np.allclose(f1, f_pt_st, atol=1e-4)

    # Hann-tapered Nyquist tone (11025 Hz > fmax=10000 Hz) has zero in-band mel energy
    nyq = (
        1e-5 * np.hanning(4096) * np.where(np.arange(4096) % 2 == 0, 1.0, -1.0)
    ).astype(np.float32)
    f_nyq, t_nyq = superflux48.compute_superflux48_frame_features_from_waveform(nyq)
    assert f_nyq.shape[1] == 4 and np.all(f_nyq == 0.0) and len(t_nyq) == f_nyq.shape[0]

    # Preloaded waveform with resampling via extract_superflux48_frame_features
    f_resamp, _ = superflux48.extract_superflux48_frame_features(
        tmp_path / "unused.wav",
        y=np.stack([sig, sig], axis=0),
        y_sr=44100,
        device="cpu",
    )
    assert f_resamp.shape[1] == 4
    assert np.all(np.isfinite(f_resamp))
    f_same_sr, _ = superflux48.extract_superflux48_frame_features(
        tmp_path / "unused.wav",
        y=sig,
        y_sr=superflux48.SUPERFLUX48_SR,
        device="cpu",
    )
    assert np.allclose(f1, f_same_sr, atol=1e-4)


def test_superflux48_beat_alignment_cache_and_wiring(tmp_path: pathlib.Path) -> None:
    """Extraction, phase-1/sidecar cache, tr_dim=92 dispatch, drumless_aug & presets work."""
    wav = tmp_path / "song.wav"
    _write_test_wav(wav)
    beat_times = np.array([0.0, 0.5, 1.0, 1.5, 2.0], dtype=np.float64)
    aligned = superflux48.compute_beat_synced_superflux48_features(wav, beat_times)
    assert aligned.shape == (4, 48, 4)
    assert aligned.dtype == np.float16
    assert np.all(np.isfinite(aligned))
    assert float(aligned.max()) > 0.05

    class _DummyStem:
        def __init__(self, dim: int) -> None:
            self.transient_dim = dim

    class _DummyModel:
        def __init__(self, dim: int) -> None:
            self.use_transient_stream = True
            self.transient_stem = _DummyStem(dim)

    class _DummyEnsemble:
        def __init__(self, members: list[_DummyModel]) -> None:
            self.models = members

    m88 = _DummyModel(88)
    m92 = _DummyModel(92)
    ens = _DummyEnsemble([m88, m92])
    assert not audio_cache.needs_superflux48_transient(m88)
    assert not audio_cache.needs_superflux48_transient(
        type("_NonIterEns", (), {"models": "not-an-ensemble"})()
    )
    assert audio_cache.needs_superflux48_transient(m92)
    assert audio_cache.needs_superflux48_transient(ens)
    assert audio_cache.needs_accomp_hpss48_transient(m92)
    assert audio_cache.needs_stems48_44k_transient(m92)
    assert audio_cache.needs_spectral48_44k_transient(m92)

    grid = beat_grid_mod.BeatGrid(
        beat_times=beat_times[:-1],
        downbeat_times=beat_times[:1],
        bpm=120.0,
        tracker="oracle",
    )
    assert audio_cache.extract_optional_superflux48(str(wav), grid, m88) is None
    with core_audio_cache.song_phase1_cache_scope():
        opt1 = audio_cache.extract_optional_superflux48(str(wav), grid, m92)
        opt2 = audio_cache.extract_optional_superflux48(str(wav), grid, m92)
    assert opt1 is not None and opt2 is not None
    assert opt1.shape == (4, 48, 4) and opt1.dtype == np.float32
    assert np.allclose(opt1, opt2)

    # Direct uncached path, scoped disk cache, and bad-shape oracle sidecar fallback
    direct = audio_cache.resolve_beat_synced_superflux48(
        str(wav), grid, use_mert_cache=False, dtype=np.float32
    )
    assert np.allclose(opt1, direct, atol=1e-4)
    cache_dir = tmp_path / "mcache"
    with member_cache.member_cache_scope(cache_dir):
        disk1 = audio_cache.resolve_beat_synced_superflux48(
            str(wav), grid, use_mert_cache=False, dtype=np.float32
        )
        disk2 = audio_cache.resolve_beat_synced_superflux48(
            str(wav), grid, use_mert_cache=False, dtype=np.float32
        )
    assert np.allclose(disk1, disk2)
    assert list((cache_dir / "superflux48_frames").glob("*.npz"))

    # Sidecar reuse on oracle grid + missing/bad-shape sidecar + non-file fallback
    missing_sidecar_fb = audio_cache.resolve_beat_synced_superflux48(
        str(wav), grid, use_mert_cache=True, is_oracle_grid=True, dtype=np.float32
    )
    assert missing_sidecar_fb.shape == (4, 48, 4)
    sidecar = wav.with_suffix(".superflux48.npy")
    np.save(sidecar, np.full((2, 48, 4), 1.5, dtype=np.float16))
    bad_shape_fb = audio_cache.resolve_beat_synced_superflux48(
        str(wav), grid, use_mert_cache=True, is_oracle_grid=True, dtype=np.float32
    )
    assert bad_shape_fb.shape == (4, 48, 4) and not np.allclose(bad_shape_fb, 1.5)
    np.save(sidecar, np.full((4, 48, 4), 1.5, dtype=np.float16))
    reused = audio_cache.resolve_beat_synced_superflux48(
        str(wav), grid, use_mert_cache=True, is_oracle_grid=True, dtype=np.float32
    )
    assert np.allclose(reused, 1.5)
    with mock.patch.object(
        superflux48,
        "compute_beat_synced_superflux48_features",
        return_value=np.full((4, 48, 4), 0.75, dtype=np.float16),
        autospec=True,
    ):
        patched_fb = audio_cache.resolve_beat_synced_superflux48(
            str(tmp_path / "missing.wav"),
            grid,
            use_mert_cache=False,
            dtype=np.float32,
        )
    assert np.allclose(patched_fb, 0.75)

    t88 = np.ones((4, 48, 88), dtype=np.float32)
    t92 = np.full((4, 48, 92), 2.0, dtype=np.float32)
    assert (
        ensemble.resolve_member_transient(
            m88, beat_transient=None, beat_transient_88=t88, beat_transient_92=t92
        )
        is t88
    )
    assert (
        ensemble.resolve_member_transient(
            m92, beat_transient=None, beat_transient_88=t88, beat_transient_92=t92
        )
        is t92
    )

    # drumless_aug supports tr_dim=92 (keeping superflux channels 88:92 untouched)
    tr92 = torch.ones((1, 12, 48, 92), dtype=torch.float32)
    tr92[:, :, :, 48 + 5] = 0.05
    mask = torch.ones((1, 12), dtype=torch.bool)
    lw = drumless_aug.compute_drumless_beat_weights(
        {"transient": tr92}, mask, weight=2.0
    )
    assert lw is not None and torch.allclose(lw, torch.full_like(lw, 2.0))
    dropped = drumless_aug.apply_stems_drum_dropout_aug(
        {"transient": tr92}, mask, prob=1.0, training=True
    )
    assert torch.all(dropped["transient"][:, :, :, 88:92] == 1.0)

    # impulse_channels_for_transient_dim(92) extends dim=88 with all 4 SuperFlux channels
    imp88 = stems48.impulse_channels_for_transient_dim(88)
    imp92 = stems48.impulse_channels_for_transient_dim(92)
    assert imp92 == imp88 + (88, 89, 90, 91)

    # Preset capability inference includes superflux48 + accomp_hpss48 for sf92 paths
    champ = presets.load_preset("champion")
    assert "superflux48" not in presets.infer_preset_capabilities(champ)
    m0 = dataclasses.replace(
        champ.stage1.models[0],
        path="models/release/stage1/s1_conf_44k_sf92/best.pt",
    )
    champ_sf = dataclasses.replace(
        champ,
        stage1=dataclasses.replace(champ.stage1, models=(m0, *champ.stage1.models[1:])),
    )
    caps = presets.infer_preset_capabilities(champ_sf)
    assert "superflux48" in caps and "accomp_hpss48" in caps


def test_superflux48_cli_inprocess_and_subprocess(tmp_path: pathlib.Path) -> None:
    """In-process & subprocess CLI extract, skip, shard, limit, and validate cleanly."""
    wav1, _ = _write_song_dir(tmp_path, "song1")
    wav2, _ = _write_song_dir(tmp_path, "song2")
    wav3, _ = _write_song_dir(tmp_path, "song3")
    wav_miss, chart_miss = _write_song_dir(tmp_path, "song_missing", write_wav=False)
    wav_empty, chart_empty = _write_song_dir(tmp_path, "song_empty", times=[])
    wav_nobpm, chart_nobpm = _write_song_dir(tmp_path, "song_nobpm", bpm=0.0)
    wav_bad, bad_json = _write_song_dir(tmp_path, "song_corrupt")
    bad_json.write_text("{not-json", encoding="utf-8")

    # Direct worker edge cases (missing audio, zero-beat fallback, invalid BPM skip, corrupt JSON)
    _, s_miss, _, err_miss = superflux48_extract_cli._process_one_song_worker(
        (
            str(wav_miss),
            str(chart_miss),
            str(wav_miss.with_suffix(".superflux48.npy")),
            48,
        )
    )
    assert s_miss is None and err_miss == "missing audio file"
    _, s_emp, _, err_emp = superflux48_extract_cli._process_one_song_worker(
        (
            str(wav_empty),
            str(chart_empty),
            str(wav_empty.with_suffix(".superflux48.npy")),
            48,
        )
    )
    assert s_emp == (1, 48, 4) and err_emp is None
    _, s_nb, _, err_nb = superflux48_extract_cli._process_one_song_worker(
        (
            str(wav_nobpm),
            str(chart_nobpm),
            str(wav_nobpm.with_suffix(".superflux48.npy")),
            48,
        )
    )
    assert s_nb is None and err_nb is not None
    _, s_bad, _, err_bad = superflux48_extract_cli._process_one_song_worker(
        (str(wav_bad), str(bad_json), str(wav_bad.with_suffix(".superflux48.npy")), 48)
    )
    assert s_bad is None and err_bad is not None

    # Missing required --data_dir / --training_index raises SystemExit
    with pytest.raises(SystemExit):
        superflux48_extract_cli.main([])

    # Subprocess smoke test on 1 song via --limit
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/extract_superflux48_features.py",
            "--data_dir",
            str(tmp_path),
            "--workers",
            "1",
            "--limit",
            "1",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "DONE" in proc.stdout
    assert wav1.with_suffix(".superflux48.npy").is_file()

    # In-process workers=1 covers _process_one_song_worker ok + missing/empty/corrupt paths
    rc_single = superflux48_extract_cli.main(
        ["--data_dir", str(tmp_path), "--workers", "1", "--skip_existing"]
    )
    assert rc_single == 0
    for wav_p in (wav2, wav3):
        arr = np.load(wav_p.with_suffix(".superflux48.npy"))
        assert arr.ndim == 3 and arr.shape[1:] == (48, 4) and arr.dtype == np.float16
    assert not wav_bad.with_suffix(".superflux48.npy").is_file()

    # Multi-worker ProcessPoolExecutor covers parallel fan-out cleanly
    wav3.with_suffix(".superflux48.npy").unlink()
    rc = superflux48_extract_cli.main(
        ["--data_dir", str(tmp_path), "--workers", "2", "--skip_existing"]
    )
    assert rc == 0
    assert wav3.with_suffix(".superflux48.npy").is_file()

    # Sharding + skip_existing when all done (pending=0)
    rc2 = superflux48_extract_cli.main(
        [
            "--data_dir",
            str(tmp_path),
            "--workers",
            "1",
            "--skip_existing",
            "--shard_index",
            "0",
            "--num_shards",
            "2",
        ]
    )
    assert rc2 == 0

    with pytest.raises(SystemExit):
        superflux48_extract_cli.main(
            ["--data_dir", str(tmp_path), "--shard_index", "2", "--num_shards", "2"]
        )

    cfg = s1_config.ItgptDatasetConfig(
        training_index_path="idx.json",
        data_root="data",
        superflux_cache_suffix=".superflux48.npy",
    )
    assert cfg.superflux_cache_suffix == ".superflux48.npy"
    with pytest.raises(ValueError, match="superflux_cache_suffix"):
        s1_config.ItgptDatasetConfig(
            training_index_path="idx.json",
            data_root="data",
            superflux_cache_suffix="bad_suffix",
        )


def test_superflux48_out_of_band_cuda_oom_cli_edge_paths_and_pack_92(
    tmp_path: pathlib.Path,
) -> None:
    """Cover ultrasonic silence, CUDA OOM fallback, CLI limit/pending=0/relpath, and tr92 pack."""
    # Sub-power impulse passes amp floor (>1e-9) yet stays <= power floor (1e-12) -> line 150;
    # low-amplitude DC passes power floor yet stays <= mel peak floor (1e-12) -> line 166.
    sr = superflux48.SUPERFLUX48_SR
    tiny_imp = np.zeros(sr // 4, dtype=np.float32)
    tiny_imp[sr // 8] = 1e-8
    imp_feats, imp_times = superflux48.compute_superflux48_frame_features_from_waveform(
        tiny_imp, sr=sr
    )
    assert imp_feats.shape == (imp_times.size, 4)
    assert float(np.abs(imp_feats).max()) == 0.0

    ultra = np.full(sr // 2, 1e-7, dtype=np.float32)
    u_feats, u_times = superflux48.compute_superflux48_frame_features_from_waveform(
        ultra, sr=sr
    )
    assert u_feats.shape == (u_times.size, 4)
    assert float(np.abs(u_feats).max()) == 0.0

    # CUDA dispatch: happy path, OOM -> CPU fallback, and non-OOM RuntimeError re-raise.
    dummy_out = (np.zeros((3, 4), dtype=np.float32), np.zeros(3, dtype=np.float64))
    with mock.patch.object(
        superflux48,
        "compute_superflux48_frame_features_from_waveform",
        return_value=dummy_out,
        autospec=True,
    ) as mock_wf:
        f_ok, _ = superflux48.extract_superflux48_frame_features(
            "ignored.wav", y=ultra, y_sr=sr, device="cuda"
        )
        assert f_ok.shape == (3, 4)
        assert mock_wf.call_count == 1

    with (
        mock.patch.object(
            superflux48,
            "compute_superflux48_frame_features_from_waveform",
            side_effect=[RuntimeError("CUDA out of memory"), dummy_out],
            autospec=True,
        ) as mock_oom,
        mock.patch.object(
            spectral48, "clear_cuda_cache_for_device", autospec=True
        ) as mock_clear,
    ):
        f_fb, _ = superflux48.extract_superflux48_frame_features(
            "ignored.wav", y=ultra, y_sr=sr, device="cuda"
        )
        assert f_fb.shape == (3, 4)
        assert mock_oom.call_count == 2
        assert mock_clear.call_count == 1

    with (
        mock.patch.object(
            superflux48,
            "compute_superflux48_frame_features_from_waveform",
            side_effect=RuntimeError("unexpected backend error"),
            autospec=True,
        ),
        pytest.raises(RuntimeError, match="unexpected backend error"),
    ):
        superflux48.extract_superflux48_frame_features(
            "ignored.wav", y=ultra, y_sr=sr, device="cuda"
        )

    # CLI in-process --limit, pending=0 skip_existing, 5-song log stride, and relpath ValueError.
    clean_dir = tmp_path / "clean_batch"
    for i in range(5):
        _write_song_dir(clean_dir, f"track_{i}")
    assert (
        superflux48_extract_cli.main(
            ["--data_dir", str(clean_dir), "--workers", "1", "--limit", "1"]
        )
        == 0
    )
    with mock.patch.object(
        os.path, "relpath", side_effect=ValueError("cross-drive"), autospec=True
    ):
        assert (
            superflux48_extract_cli.main(
                ["--data_dir", str(clean_dir), "--workers", "1"]
            )
            == 0
        )
    assert (
        superflux48_extract_cli.main(
            ["--data_dir", str(clean_dir), "--workers", "1", "--skip_existing"]
        )
        == 0
    )

    # predict_audio forwards beat_transient_92 cleanly to predict_itgpt_onsets_for_mert.
    audio = tmp_path / "t92.wav"
    sf.write(audio, np.zeros(sr * 2, dtype=np.float32), sr)
    grid = beat_grid_mod.BeatGrid(
        beat_times=np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64),
        downbeat_times=np.array([0.0], dtype=np.float64),
        bpm=120.0,
        tracker=beat_grid_mod.TRACKER_BEAT_THIS,
    )

    class _M92(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n_frames_per_beat = 48
            self.use_transient_stream = True
            self.transient_stem = type("_Stem", (), {"transient_dim": 92})()

    m92 = _M92()
    beat_mert = np.zeros((4, 48, 4), dtype=np.float32)
    with (
        mock.patch.object(
            stage1_inference,
            "prepare_beat_ssl_for_onset_model",
            return_value=(beat_mert, {48: beat_mert}, {}),
            autospec=True,
        ),
        mock.patch.object(
            predict_audio.audio_cache,
            "extract_optional_spectral48_44k",
            return_value=np.ones((4, 48, 48), dtype=np.float32),
            autospec=True,
        ),
        mock.patch.object(
            predict_audio.audio_cache,
            "extract_optional_stems48_44k",
            return_value=np.full((4, 48, 36), 2.0, dtype=np.float32),
            autospec=True,
        ),
        mock.patch.object(
            predict_audio.audio_cache,
            "extract_optional_accomp_hpss48",
            return_value=np.full((4, 48, 4), 3.0, dtype=np.float32),
            autospec=True,
        ),
        mock.patch.object(
            predict_audio.audio_cache,
            "extract_optional_superflux48",
            return_value=np.full((4, 48, 4), 4.0, dtype=np.float32),
            autospec=True,
        ),
        mock.patch.object(
            stage1_inference,
            "predict_itgpt_onsets_for_mert",
            return_value=np.array([], dtype=np.float64),
            autospec=True,
        ) as mock_mert,
    ):
        predict_audio.predict_itgpt_onsets_from_audio(
            str(audio), m92, beat_grid=grid, device="cpu", filter_silence=False
        )
        tr92_out = mock_mert.call_args.kwargs["beat_transient_92"]
        assert tr92_out.shape == (4, 48, 92)
        np.testing.assert_allclose(tr92_out[:, :, 88:92], 4.0)
