from __future__ import annotations

import json
import pathlib
import zipfile

import numpy as np
import pytest

from stepcovnet import beat_tracking
from stepcovnet.e2e_eval.sweeps import s1_cpu_sweep_io
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage1.inference import phrase_consistency


def _sample_song(
    tmp_path: pathlib.Path,
    *,
    include_offsets: bool = True,
    include_rms: bool = True,
    min_time_sec: float | None = None,
    allowed_slots: tuple[int, ...] | None = tuple(
        sorted(stage1_inference.SLOTS_16TH_24TH)
    ),
) -> s1_cpu_sweep_io.CachedSongRawS1:
    n_beats = 16
    beat_times = np.arange(n_beats, dtype=np.float64) * 0.5
    downbeat_times = np.arange(0, n_beats, 4, dtype=np.float64) * 0.5
    grid = beat_tracking.BeatGrid(
        beat_times=beat_times,
        downbeat_times=downbeat_times,
        bpm=120.0,
        tracker=beat_tracking.TRACKER_LIBROSA,
    )
    rng = np.random.default_rng(11)
    feats = rng.normal(size=(n_beats, 2, 4)).astype(np.float32)
    lag_sims, valid_row = phrase_consistency.precompute_beat_lag_similarities(
        feats, max_lag=8
    )
    probs = np.full((n_beats, 48), 0.1, dtype=np.float32)
    probs[:8, 0] = 0.9
    offsets = (
        np.full((n_beats, 48), 0.125, dtype=np.float32) if include_offsets else None
    )
    # Exact onset_envelope.load_audio_rms_envelope order: (rms_values, rms_times, ref_rms)
    t_rms = np.linspace(0.0, 8.0, 129, dtype=np.float64) + 1e-7
    rms_vals = np.linspace(0.02, 0.45, 129, dtype=np.float64)
    rms_env = (rms_vals, t_rms, 0.40) if include_rms else None
    chart = s1_cpu_sweep_io.CachedChartRawS1(
        difficulty="challenge",
        meter=10,
        target_density=1.0,
        probs=probs,
        offsets=offsets,
        eff_allowed_slots=allowed_slots,
        target_n_steps=8,
        gt_times_sec=beat_times[:8],
    )
    return s1_cpu_sweep_io.CachedSongRawS1(
        song_key="pack/song_io",
        audio_path=str(tmp_path / "song_io.ogg"),
        adj_grid=grid,
        min_time_sec=min_time_sec,
        lag_sims=lag_sims,
        valid_row=valid_row,
        rms_env=rms_env,
        charts=(chart,),
    )


def test_parse_lags_spec_and_beat_grid_digest() -> None:
    assert s1_cpu_sweep_io.parse_lags_spec("4, 8,16") == (4, 8, 16)
    with pytest.raises(ValueError, match="comma-separated"):
        s1_cpu_sweep_io.parse_lags_spec(" , ")
    with pytest.raises(ValueError, match="> 0"):
        s1_cpu_sweep_io.parse_lags_spec("0,4,8")
    d1 = s1_cpu_sweep_io.beat_grid_digest([0.0, 0.5, 1.0])
    d2 = s1_cpu_sweep_io.beat_grid_digest([0.0, 0.5, 1.001])
    assert len(d1) == 24 and d1 != d2


def test_compute_raw_s1_fingerprint_handles_data_root_and_struct_bar(
    tmp_path: pathlib.Path,
) -> None:
    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    ckpt = ckpt_dir / "s1.pt"
    ckpt.write_bytes(b"weights")
    (ckpt_dir / "config.json").write_text(
        json.dumps({"model": {"use_struct_bar": True}}), encoding="utf-8"
    )
    fp_auto = s1_cpu_sweep_io.compute_raw_s1_fingerprint(
        onset_paths=["ckpts/s1.pt", "missing.pt"],
        onset_weights=[0.7, 0.3],
        beat_tracker="auto",
        snap_beats=True,
        mode="e2e",
        data_root=tmp_path,
    )
    fp_explicit_same = s1_cpu_sweep_io.compute_raw_s1_fingerprint(
        onset_paths=["ckpts/s1.pt", "missing.pt"],
        onset_weights=[0.7, 0.3],
        beat_tracker="auto",
        snap_beats=True,
        mode="e2e",
        struct_bar_flags=[True, False],
        data_root=tmp_path,
    )
    fp_diff_sb = s1_cpu_sweep_io.compute_raw_s1_fingerprint(
        onset_paths=["ckpts/s1.pt", "missing.pt"],
        onset_weights=[0.7, 0.3],
        beat_tracker="auto",
        snap_beats=True,
        mode="e2e",
        struct_bar_flags=[False, False],
        data_root=tmp_path,
    )
    fp_diff_mode = s1_cpu_sweep_io.compute_raw_s1_fingerprint(
        onset_paths=["ckpts/s1.pt", "missing.pt"],
        onset_weights=[0.7, 0.3],
        beat_tracker="auto",
        snap_beats=True,
        mode="oracle_grid",
        struct_bar_flags=[True, False],
        data_root=tmp_path,
    )
    assert len(fp_auto) == 16
    assert fp_auto == fp_explicit_same
    assert fp_auto != fp_diff_sb
    assert fp_auto != fp_diff_mode


def test_npz_roundtrip_preserves_float64_rms_order_and_rejects_bad_schema(
    tmp_path: pathlib.Path,
) -> None:
    for inc_off, inc_rms, min_t, slots in (
        (True, True, 0.25, tuple(sorted(stage1_inference.SLOTS_16TH_24TH))),
        (False, False, None, None),
    ):
        song = _sample_song(
            tmp_path,
            include_offsets=inc_off,
            include_rms=inc_rms,
            min_time_sec=min_t,
            allowed_slots=slots,
        )
        out_p = tmp_path / f"song_{inc_off}_{inc_rms}.npz"
        s1_cpu_sweep_io.save_raw_s1_song_npz(out_p, song)

        with zipfile.ZipFile(out_p, "r") as zf:
            names = set(zf.namelist())
            assert "allow_pickle.npy" not in names
            if inc_rms:
                assert {"rms_values.npy", "rms_times.npy"}.issubset(names)

        loaded = s1_cpu_sweep_io.load_raw_s1_song_npz(out_p)
        assert loaded.song_key == song.song_key
        assert loaded.min_time_sec == min_t
        assert (loaded.charts[0].offsets is None) == (not inc_off)
        assert loaded.charts[0].eff_allowed_slots == slots
        assert np.array_equal(loaded.charts[0].probs, song.charts[0].probs)
        assert np.array_equal(loaded.lag_sims, song.lag_sims)
        if inc_rms:
            assert loaded.rms_env is not None and song.rms_env is not None
            assert loaded.rms_env[0].dtype == np.float64
            assert loaded.rms_env[1].dtype == np.float64
            assert np.array_equal(loaded.rms_env[0], song.rms_env[0])
            assert np.array_equal(loaded.rms_env[1], song.rms_env[1])
            assert loaded.rms_env[2] == pytest.approx(song.rms_env[2])
        else:
            assert loaded.rms_env is None

    # Schema mismatch raises ValueError cleanly.
    bad_schema_p = tmp_path / "v1_old.npz"
    np.savez(
        bad_schema_p,
        meta_json=np.frombuffer(
            json.dumps({"schema": "raw_s1_sweep_v1"}).encode("utf-8"), dtype=np.uint8
        ),
    )
    with pytest.raises(ValueError, match="Unsupported raw Stage-1 cache schema"):
        s1_cpu_sweep_io.load_raw_s1_song_npz(bad_schema_p)


def test_save_raw_s1_song_npz_cleans_temp_on_failure(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    song = _sample_song(tmp_path)
    out_p = tmp_path / "fail.npz"

    def _boom(*_a: object, **_kw: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(np, "savez", _boom)
    with pytest.raises(OSError, match="disk full"):
        s1_cpu_sweep_io.save_raw_s1_song_npz(out_p, song)
    assert list(tmp_path.glob("*.tmp.npz")) == []
