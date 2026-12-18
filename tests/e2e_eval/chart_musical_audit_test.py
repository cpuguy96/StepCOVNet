from __future__ import annotations

import pathlib
import wave

import librosa
import numpy as np
import pytest

from stepcovnet.e2e_eval import chart_musical_audit


def _write_wav(path: pathlib.Path, y: np.ndarray, sr: int = 22050) -> pathlib.Path:
    clipped = np.clip(y, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def _write_sm(
    path: pathlib.Path,
    *,
    bpms: str,
    charts: list[tuple[str, int, list[list[str]]]],
) -> pathlib.Path:
    lines = [
        "#TITLE:Synthetic;",
        "#ARTIST:Test;",
        "#MUSIC:none.ogg;",
        "#OFFSET:0.000;",
        f"#BPMS:{bpms};",
        "#STOPS:;",
        "",
    ]
    for diff, meter, measures in charts:
        lines.extend(
            [
                "#NOTES:",
                "     dance-single:",
                "     :",
                f"     {diff}:",
                f"     {meter}:",
                "     0,0,0,0,0:",
            ]
        )
        for m_idx, rows in enumerate(measures):
            lines.extend(rows)
            lines.append("," if m_idx < len(measures) - 1 else ";")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def test_clean_simfile_produces_zero_flags(tmp_path: pathlib.Path) -> None:
    measures = [["1000", "0100", "0010", "0001"] for _ in range(4)]
    sm = _write_sm(
        tmp_path / "clean.sm",
        bpms="0.000=140.000",
        charts=[
            ("Beginner", 2, measures),
            ("Challenge", 10, measures),
        ],
    )
    rep = chart_musical_audit.audit_simfile_path(sm, with_audio=False)
    assert rep.flags == ()
    assert rep.fast_single_jacks == 0
    assert rep.fast_jump_overlaps == 0


def test_detects_bridge_bpm_duplicate_meters_and_fast_jacks(
    tmp_path: pathlib.Path,
) -> None:
    # 180 BPM 8th notes => 166.7ms spacing; repeated 0010 -> 0010 triggers fast_single_jacks,
    # and 1000 -> 1001 triggers fast_jump_overlaps.
    jack_measure = ["0010", "0010", "0100", "0100", "1000", "1001", "0001", "0101"]
    sm = _write_sm(
        tmp_path / "broken.sm",
        bpms="0.000=180.000,129.000=77.539,130.000=205.000",
        charts=[
            ("Hard", 8, [jack_measure]),
            ("Challenge", 8, [jack_measure]),
        ],
    )
    rep = chart_musical_audit.audit_simfile_path(sm, with_audio=False)
    joined = " ".join(rep.flags)
    assert "short_bpm_seg" in joined
    assert "non_strict_meters" in joined
    assert "fast_single_jacks" in joined
    assert "fast_jump_overlaps" in joined
    text = chart_musical_audit.format_audit_report([rep])
    assert "FLAGS:" in text


def test_band_peaks_avoids_librosa_double_centering_lag() -> None:
    """Precomputed STFT band peaks must not suffer librosa's +40ms center=True shift."""
    sr = 22050
    hop = 220
    y = np.zeros(sr * 6, dtype=np.float32)
    rng = np.random.default_rng(7)
    burst = rng.standard_normal(int(0.08 * sr)).astype(np.float32) * np.exp(
        -np.linspace(0.0, 6.0, int(0.08 * sr), dtype=np.float32)
    )
    imp_times = np.arange(1.0, 5.1, 0.5)
    for t_sec in imp_times:
        i0 = int(round(float(t_sec) * sr))
        y[i0 : i0 + len(burst)] += burst

    spec = np.abs(librosa.stft(y, n_fft=1024, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=1024)
    pks = chart_musical_audit._band_peaks(
        spec, freqs, sr=sr, hop_length=hop, f_lo=5000.0, f_hi=11000.0, delta=1.0
    )
    assert pks.size >= imp_times.size
    errs_ms = [float(pks[np.argmin(np.abs(pks - t))] - t) * 1000.0 for t in imp_times]
    med_err_ms = float(np.median(errs_ms))
    # With center=True, med_err_ms regresses to ~+24 ms on impulses (+35 ms on music).
    assert abs(med_err_ms) <= 20.0
    assert chart_musical_audit._coverage_pct(pks, imp_times, tol_sec=0.035) >= 90.0


def test_isolated_high_energy_floor_filters_quiet_shaker_keeps_loud_hihats(
    tmp_path: pathlib.Path,
) -> None:
    """Sub-5% background high-band shimmer is filtered while loud uncovered highs flag."""
    sr = 22050
    dur = 20.0
    t = np.arange(int(sr * dur), dtype=np.float32) / float(sr)
    # Steady 250 Hz low-mid bed across the track (leaves headroom < 1.0 to avoid clipping).
    bed = 0.50 * np.sin(2.0 * np.pi * 250.0 * t)
    burst_len = int(0.05 * sr)
    tb = np.arange(burst_len, dtype=np.float32) / float(sr)
    # Smooth Hann-windowed 7.5 kHz tone burst so spectral energy stays strictly in 5-11 kHz.
    hi_burst = np.sin(2.0 * np.pi * 7500.0 * tb) * np.hanning(burst_len).astype(
        np.float32
    )

    # 36 isolated high-band ticks at .25/.75 s (strictly between 120 BPM quarter-note beats).
    tick_times = np.arange(1.25, 19.25, 0.5)
    y_quiet = bed.copy()
    y_loud = bed.copy()
    for ts in tick_times:
        i0 = int(round(float(ts) * sr))
        y_quiet[i0 : i0 + burst_len] += 0.03 * hi_burst
        y_loud[i0 : i0 + burst_len] += 0.45 * hi_burst

    wav_quiet = _write_wav(tmp_path / "quiet_shaker.wav", y_quiet, sr=sr)
    wav_loud = _write_wav(tmp_path / "loud_hihat.wav", y_loud, sr=sr)

    # Simple 120 BPM chart placing notes on 0.5 s + k*2.0 s (misses every .25/.75 s tick).
    measures = [["0000", "1000", "0000", "0000"] for _ in range(10)]
    sm = _write_sm(
        tmp_path / "song.sm",
        bpms="0.000=120.000",
        charts=[("Challenge", 9, measures)],
    )

    rep_quiet_default = chart_musical_audit.audit_simfile_path(
        sm, audio_path=wav_quiet, with_audio=True
    )
    rep_quiet_unfiltered = chart_musical_audit.audit_simfile_path(
        sm, audio_path=wav_quiet, with_audio=True, min_high_energy_frac=0.0
    )
    rep_loud = chart_musical_audit.audit_simfile_path(
        sm, audio_path=wav_loud, with_audio=True
    )

    assert rep_quiet_unfiltered.isolated_high_count >= 30
    assert rep_quiet_default.isolated_high_count == 0
    assert not any("low_high_band_cov" in f for f in rep_quiet_default.flags)

    assert rep_loud.isolated_high_count >= 30
    assert any("low_high_band_cov" in f for f in rep_loud.flags)


def test_acoustic_halftime_flag_distinguishes_true_80bpm_from_doubled_160bpm(
    tmp_path: pathlib.Path,
) -> None:
    """Acoustic verification clears true 80 BPM grooves while flagging true half-time."""
    sr = 22050
    dur = 16.0
    n_samples = int(sr * dur)
    burst_len = int(0.06 * sr)
    tb = np.arange(burst_len, dtype=np.float32) / float(sr)
    kick = 0.8 * np.sin(2.0 * np.pi * 80.0 * tb) * np.exp(-tb * 45.0)
    rng = np.random.default_rng(11)
    snare = (
        0.75 * rng.standard_normal(burst_len).astype(np.float32) * np.exp(-tb * 55.0)
    )

    # True 80 BPM groove (beat = 0.75 s): kick on even beats, snare on odd beats, silent half-beats.
    y_true80 = np.zeros(n_samples, dtype=np.float32)
    for idx in range(int(dur / 0.75)):
        i0 = int(round(idx * 0.75 * sr))
        if i0 + burst_len >= n_samples:
            break
        y_true80[i0 : i0 + burst_len] += kick if idx % 2 == 0 else snare

    # True 160 BPM groove (beat = 0.375 s) mis-tracked at 80 BPM: percussive pulse on every 0.375 s beat.
    y_half160 = np.zeros(n_samples, dtype=np.float32)
    for idx in range(int(dur / 0.375)):
        i0 = int(round(idx * 0.375 * sr))
        if i0 + burst_len >= n_samples:
            break
        y_half160[i0 : i0 + burst_len] += kick + 0.5 * snare

    wav_true80 = _write_wav(tmp_path / "true80.wav", y_true80, sr=sr)
    wav_half160 = _write_wav(tmp_path / "half160.wav", y_half160, sr=sr)

    measures = [["1000", "0100", "0010", "0001"] for _ in range(5)]
    sm = _write_sm(
        tmp_path / "groove.sm",
        bpms="0.000=80.000",
        charts=[("Challenge", 8, measures)],
    )

    rep_true80 = chart_musical_audit.audit_simfile_path(
        sm, audio_path=wav_true80, with_audio=True
    )
    rep_half160 = chart_musical_audit.audit_simfile_path(
        sm, audio_path=wav_half160, with_audio=True
    )
    rep_no_audio = chart_musical_audit.audit_simfile_path(sm, with_audio=False)

    assert not any("half_time" in f for f in rep_true80.flags)
    assert any("half_time(80.0bpm)" in f for f in rep_half160.flags)
    assert any("half_time(80.0bpm)" in f for f in rep_no_audio.flags)


def test_audit_output_dir_forwarding_and_edge_cases(tmp_path: pathlib.Path) -> None:
    """Verify audit_output_dir forwards min_high_energy_frac and edge inputs are safe."""
    # Empty STFT guard in _band_peaks.
    empty_spec = np.zeros((513, 0), dtype=np.float32)
    freqs = librosa.fft_frequencies(sr=22050, n_fft=1024)
    assert (
        chart_musical_audit._band_peaks(
            empty_spec,
            freqs,
            sr=22050,
            hop_length=220,
            f_lo=5000.0,
            f_hi=11000.0,
            delta=1.0,
        ).size
        == 0
    )

    # Sub-60 BPM flags half_time even with audio; empty audio falls back cleanly.
    song_dir = tmp_path / "pack"
    song_dir.mkdir()
    empty_wav = _write_wav(song_dir / "none.wav", np.zeros(0, dtype=np.float32))
    measures = [["1000", "0100", "0010", "0001"] for _ in range(2)]
    sm_sub = _write_sm(
        song_dir / "sub55.sm",
        bpms="0.000=55.000",
        charts=[("Challenge", 6, measures)],
    )
    rep_sub = chart_musical_audit.audit_simfile_path(
        sm_sub, audio_path=empty_wav, with_audio=True
    )
    assert any("half_time(55.0bpm)" in f for f in rep_sub.flags)

    # Non-positive BPM does not emit bogus half_time without audio.
    sm_neg = _write_sm(
        tmp_path / "neg.sm",
        bpms="0.000=-120.000",
        charts=[("Challenge", 8, measures)],
    )
    rep_neg = chart_musical_audit.audit_simfile_path(sm_neg, with_audio=False)
    assert not any("half_time" in f for f in rep_neg.flags)

    # Non-finite / out-of-range min_high_energy_frac raises ValueError.
    with pytest.raises(ValueError, match="min_high_energy_frac"):
        chart_musical_audit.audit_output_dir(
            song_dir, with_audio=True, min_high_energy_frac=float("nan")
        )
    reports = chart_musical_audit.audit_output_dir(
        song_dir, with_audio=True, min_high_energy_frac=0.0
    )
    assert len(reports) == 1
    assert reports[0].song_name == "pack"
