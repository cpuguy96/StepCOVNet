from __future__ import annotations

import pathlib
import wave

import librosa
import numpy as np
import pytest

from stepcovnet.e2e_eval.audits import chart_musical_audit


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


def test_chart_musical_audit_remaining_branches(tmp_path: pathlib.Path) -> None:
    import types
    from unittest import mock

    # find_sibling_audio: explicit music_tag hit, fallback ext glob, and miss.
    sdir = tmp_path / "song_dir"
    sdir.mkdir()
    sm = sdir / "chart.sm"
    sm.write_text("", encoding="utf-8")
    assert chart_musical_audit.find_sibling_audio(sm, music_tag="missing.ogg") is None
    tag_audio = sdir / "custom.wav"
    tag_audio.write_bytes(b"x")
    assert (
        chart_musical_audit.find_sibling_audio(sm, music_tag="custom.wav") == tag_audio
    )
    assert chart_musical_audit.find_sibling_audio(sm, music_tag="nope.ogg") == tag_audio

    # _parse_bpms edge cases: bad token, unparseable value, iterable of objects & tuples.
    assert chart_musical_audit._parse_bpms(
        types.SimpleNamespace(bpms="noeq,0=bad,4=120")
    ) == [(4.0, 120.0)]
    assert chart_musical_audit._parse_bpms(
        types.SimpleNamespace(bpms=[types.SimpleNamespace(beat=0, value=100), (4, 140)])
    ) == [(0.0, 100.0), (4.0, 140.0)]
    assert chart_musical_audit._parse_bpms(types.SimpleNamespace(bpms=None)) == []

    # _band_peaks guards: empty band mask, short envelope, constant envelope.
    spec = np.ones((16, 4), dtype=np.float32)
    freqs = np.linspace(0.0, 1000.0, 16)
    assert (
        chart_musical_audit._band_peaks(
            spec, freqs, sr=22050, hop_length=220, f_lo=5000.0, f_hi=6000.0, delta=1.0
        ).size
        == 0
    )
    assert (
        chart_musical_audit._band_peaks(
            spec, freqs, sr=22050, hop_length=220, f_lo=0.0, f_hi=500.0, delta=1.0
        ).size
        == 0
    )
    flat_spec = np.ones((16, 32), dtype=np.float32)
    assert (
        chart_musical_audit._band_peaks(
            flat_spec, freqs, sr=22050, hop_length=220, f_lo=0.0, f_hi=500.0, delta=1.0
        ).size
        == 0
    )

    # _extract_active_rows skips out-of-range column and all-zero row.
    fake_chart = types.SimpleNamespace(difficulty="Challenge", meter=10)
    fake_notes = [
        types.SimpleNamespace(
            note=types.SimpleNamespace(
                beat=0.0, column=0, note_type=types.SimpleNamespace(value="1")
            ),
            time=0.5,
        ),
        types.SimpleNamespace(
            note=types.SimpleNamespace(
                beat=0.0, column=9, note_type=types.SimpleNamespace(value="1")
            ),
            time=0.5,
        ),
        types.SimpleNamespace(
            note=types.SimpleNamespace(
                beat=1.0, column=0, note_type=types.SimpleNamespace(value="0")
            ),
            time=1.0,
        ),
    ]
    with mock.patch.object(
        chart_musical_audit.simfile_parser,
        "time_chart_notes",
        return_value=fake_notes,
        autospec=True,
    ):
        extracted = chart_musical_audit._extract_active_rows(object(), fake_chart)
    assert extracted == [(0.0, 0.5, "1000")]

    # Fast BPM (>220), late_start, early_end, quiet_notes, and energy_density_corr.
    sr = 22050
    dur = 28.0
    t = np.arange(int(sr * dur), dtype=np.float32) / float(sr)
    # Loud mid section (13..25s), very quiet intro/outro so intro/outro/quiet flags fire.
    env = np.where((t >= 13.0) & (t <= 25.0), 0.7, 0.001).astype(np.float32)
    y = env * np.sin(2.0 * np.pi * 440.0 * t)
    wav = _write_wav(tmp_path / "env.wav", y, sr=sr)
    # At 240 BPM, 1 measure = 1s; notes at 12..16s leave quiet intro note + early_end (25-16=9s>6s).
    measures_fast = [
        ["1000", "0100", "0010", "0001"] if i >= 12 and i < 16 else ["0000"] * 4
        for i in range(18)
    ]
    sm_fast = _write_sm(
        tmp_path / "fast.sm",
        bpms="0.000=240.000",
        charts=[("Challenge", 12, measures_fast)],
    )
    rep_fast = chart_musical_audit.audit_simfile_path(
        sm_fast, audio_path=wav, with_audio=True
    )
    assert rep_fast.to_dict()["song_name"] == rep_fast.song_name
    joined_fast = " ".join(rep_fast.flags)
    assert "very_fast_grid" in joined_fast
    assert "early_end" in joined_fast
    # Notes strictly inside quiet tail trigger quiet_notes + late_start.
    # At 240 BPM, 1 measure = 1s -> measures 25..26 -> t=25..27s (intro_gap=25-13=12s; use 26..27 for >12s).
    measures_q = [["0000"] * 4 for _ in range(26)] + [["1000", "0100", "0010", "0001"]]
    sm_q = _write_sm(
        tmp_path / "quiet.sm",
        bpms="0.000=240.000",
        charts=[("Challenge", 12, measures_q)],
    )
    rep_q = chart_musical_audit.audit_simfile_path(
        sm_q, audio_path=wav, with_audio=True
    )
    joined_q = " ".join(rep_q.flags)
    assert "late_start" in joined_q
    assert "quiet_notes" in joined_q

    # Energy-density correlation branch (>=5 active 4s windows with variance in both).
    # At 120 BPM, 1 measure = 2s; 14 measures = 28s.
    env2 = (0.2 + 0.6 * (np.floor(t / 4.0) % 2)).astype(np.float32)
    y2 = env2 * np.sin(2.0 * np.pi * 440.0 * t)
    wav2 = _write_wav(tmp_path / "corr.wav", y2, sr=sr)
    measures_corr = [
        ["1000", "0100", "0010", "0001"]
        if (i // 2) % 2 == 1
        else ["1000", "0000", "0000", "0000"]
        for i in range(14)
    ]
    sm_corr = _write_sm(
        tmp_path / "corr.sm",
        bpms="0.000=120.000",
        charts=[("Challenge", 10, measures_corr)],
    )
    rep_corr = chart_musical_audit.audit_simfile_path(
        sm_corr, audio_path=wav2, with_audio=True
    )
    assert rep_corr.energy_density_corr is not None
    assert rep_corr.energy_density_corr > 0.35

    # Sub-60 BPM with non-empty audio hits line 302 directly.
    sm_sub = _write_sm(
        tmp_path / "sub55.sm",
        bpms="0.000=55.000",
        charts=[("Challenge", 6, [["1000", "0100", "0010", "0001"]])],
    )
    rep_sub = chart_musical_audit.audit_simfile_path(
        sm_sub, audio_path=wav, with_audio=True
    )
    assert any("half_time(55.0bpm)" in f for f in rep_sub.flags)

    # Halftime BPM (80) with empty & very short (0.05s) audio envelopes skips acoustic verification safely.
    empty_wav = _write_wav(tmp_path / "empty.wav", np.zeros(0, dtype=np.float32), sr=sr)
    short_wav = _write_wav(
        tmp_path / "short.wav", np.zeros(int(sr * 0.05), dtype=np.float32), sr=sr
    )
    sm_ht = _write_sm(
        tmp_path / "ht.sm",
        bpms="0.000=80.000",
        charts=[("Challenge", 8, [["1000", "0100", "0010", "0001"]])],
    )
    for w_p in (empty_wav, short_wav):
        rep_ht = chart_musical_audit.audit_simfile_path(
            sm_ht, audio_path=w_p, with_audio=True
        )
        assert any("half_time" in f for f in rep_ht.flags)

    # Empty 44.1 kHz load for halftime verification hits y_ht.size == 0 branch,
    # and single-frame RMS hits empty 4s window continue branch.
    orig_load = chart_musical_audit.librosa.load

    def _empty_44k(path: str, **kw: object) -> tuple[np.ndarray, int]:
        if kw.get("sr") == 44100:
            return np.zeros(0, dtype=np.float32), 44100
        return orig_load(path, **kw)  # type: ignore[arg-type]

    with (
        mock.patch.object(
            chart_musical_audit.librosa, "load", side_effect=_empty_44k, autospec=True
        ),
        mock.patch.object(
            chart_musical_audit.librosa.feature,
            "rms",
            return_value=np.array([[0.5]], dtype=np.float32),
            autospec=True,
        ),
    ):
        rep_ht_e = chart_musical_audit.audit_simfile_path(
            sm_ht, audio_path=wav, with_audio=True
        )
        assert any("half_time" in f for f in rep_ht_e.flags)

    # find_sibling_audio without music_tag.
    assert chart_musical_audit.find_sibling_audio(sm) == tag_audio
    # _parse_bpms empty iterable and non-str non-iterable.
    assert chart_musical_audit._parse_bpms(types.SimpleNamespace(bpms=[])) == []
    assert chart_musical_audit._parse_bpms(types.SimpleNamespace(bpms=123)) == []

    # format_audit_report with clean audio report (no flags, with kick_cov_pct).
    txt = chart_musical_audit.format_audit_report(
        [
            chart_musical_audit.ChartMusicalAuditReport(
                sm_path="a.sm",
                song_name="clean_audio",
                audio_path="a.wav",
                bpms=((0.0, 120.0),),
                meters=(8,),
                audited_difficulty="Challenge",
                n_rows=4,
                jump_pct=0.0,
                hold_pct=0.0,
                triplet_count=0,
                fast_single_jacks=0,
                fast_single_jack_pct=0.0,
                fast_jump_overlaps=0,
                fast_jump_overlap_pct=0.0,
                max_mid_gap_sec=0.5,
                kick_cov_pct=80.0,
                mid_cov_pct=70.0,
                isolated_high_cov_pct=90.0,
                isolated_high_count=5,
                energy_density_corr=0.6,
                intro_gap_sec=1.0,
                outro_gap_sec=1.0,
                quiet_note_count=0,
                flags=(),
            )
        ]
    )
    assert "cov[K=80.0%" in txt
    assert "FLAGS:" not in txt


def test_detects_pack_hygiene_title_prefix_missing_media_and_stray_files(
    tmp_path: pathlib.Path,
) -> None:
    out_root = tmp_path / "output"
    pack_root = out_root / "Pack"
    song_dir = pack_root / "Hatsune Miku - Popipo"
    song_dir2 = pack_root / "Second Song"
    song_dir.mkdir(parents=True)
    song_dir2.mkdir(parents=True)
    (pack_root / "_gt_comparison_report.json").write_text("{}", encoding="utf-8")
    (song_dir / "debug.log").write_text("log", encoding="utf-8")
    (tmp_path / "outside.png").write_bytes(b"PNG")
    sm = song_dir / "song.sm"
    sm.write_text(
        "\ufeff#TITLE:Hatsune Miku - Popipo;\n"
        "#ARTIST:Hatsune Miku;\n"
        "#BANNER:missing_banner.jpg;\n"
        "#BACKGROUND:../../../outside.png;\n"
        "#LYRICSPATH:missing.lrc;\n"
        "#BGCHANGES:// header comment\n"
        "0.000=missing.avi=1.000=0=0=0=StretchNoLoop====,\n"
        "nan=ignored.avi=1.000=0=0=0,\n"
        "99999=-nosongbg-=1.000=0=0=0;\n"
        "#MUSIC:none.ogg;\n"
        "#OFFSET:0.000;\n"
        "#BPMS:0.000=150.000;\n"
        "#STOPS:;\n\n"
        "#NOTES:\n"
        "     dance-single:\n"
        "     :\n"
        "     Challenge:\n"
        "     10:\n"
        "     0,0,0,0,0:\n"
        "1000\n0100\n0010\n0001\n;\n",
        encoding="utf-8",
    )
    _write_sm(
        song_dir2 / "second.sm",
        bpms="0.000=140.000",
        charts=[("Challenge", 10, [["1000", "0100", "0010", "0001"]])],
    )
    # Auditing parent output/ root must catch stray files inside intermediate output/Pack/
    # and attach the pack-level flag once (never duplicated onto the second song).
    reps = chart_musical_audit.audit_output_dir(out_root, with_audio=False)
    assert len(reps) == 2
    joined = " ".join(reps[0].flags)
    assert "title_artist_prefix(Hatsune Miku - Popipo)" in joined
    assert "missing_media(BANNER:missing_banner.jpg)" in joined
    assert "missing_media(BACKGROUND:../../../outside.png)" in joined
    assert "missing_media(LYRICSPATH:missing.lrc)" in joined
    assert "missing_media(BGCHANGES:missing.avi)" in joined
    assert "ignored.avi" not in joined
    assert "stray_pack_files(debug.log)" in joined
    assert "stray_pack_files(Pack/_gt_comparison_report.json)" in joined
    assert reps[1].flags == ()


def test_clean_pack_hygiene_with_bom_case_variant_and_bgchanges_comments(
    tmp_path: pathlib.Path,
) -> None:
    song_dir = tmp_path / "output" / "Pack" / "Sub-Zero"
    (song_dir / "sub").mkdir(parents=True)
    (song_dir / "sub" / "banner.jpg").write_bytes(b"JPG")
    (song_dir / "video.avi").write_bytes(b"AVI")
    (song_dir / "song.lrc").write_text("[00:01.00]hi\n", encoding="utf-8")
    (tmp_path / "secret.png").write_bytes(b"SECRET")
    (song_dir / "escape_link.png").symlink_to(tmp_path / "secret.png")
    sm = song_dir / "song.sm"
    sm.write_text(
        "\ufeff#TITLE:Sub-Zero;\n"
        "#ARTIST:Sub;\n"
        "#BANNER:SUB\\Banner.JPG;\n"
        "#LYRICSPATH:./song.lrc;\n"
        "#BGCHANGES:// header comment\n"
        "0.000=video.avi=1.000=0=0=0=StretchNoLoop====, // note, key=val\n"
        "99999=-nosongbg-=1.000=0=0=0;\n"
        "#MUSIC:none.ogg;\n"
        "#OFFSET:0.000;\n"
        "#BPMS:0.000=140.000;\n"
        "#STOPS:;\n\n"
        "#notes:\n"
        "     dance-single:\n"
        "     :\n"
        "     Challenge:\n"
        "     10:\n"
        "     0,0,0,0,0:\n"
        "1000\n0100\n0010\n0001\n;\n",
        encoding="utf-8",
    )
    reps = chart_musical_audit.audit_output_dir(tmp_path / "output", with_audio=False)
    assert len(reps) == 1
    assert reps[0].flags == ()

    # Symlink escape, Windows drive-letter, drive-relative, UNC, and null-byte paths
    # must all be rejected cleanly as missing_media without crashing.
    sm_esc = song_dir / "song.sm"
    sm_esc.write_text(
        sm_esc.read_text(encoding="utf-8").replace(
            "#BANNER:SUB\\Banner.JPG;",
            "#BANNER:escape_link.png;\n#BACKGROUND:C:/secret.png;\n#JACKET:C:secret.png;\n#CDTITLE:\\\\srv\\share\\x.png;",
        ),
        encoding="utf-8",
    )
    reps_esc = chart_musical_audit.audit_output_dir(
        tmp_path / "output", with_audio=False
    )
    joined_esc = " ".join(reps_esc[0].flags)
    assert "missing_media(BANNER:escape_link.png)" in joined_esc
    assert "missing_media(BACKGROUND:C:/secret.png)" in joined_esc
    assert "missing_media(JACKET:C:secret.png)" in joined_esc
    assert "missing_media(CDTITLE:\\\\srv\\share\\x.png)" in joined_esc

    # Empty/missing directories and unreadable simfile paths return cleanly.
    empty_dir = tmp_path / "empty_out"
    empty_dir.mkdir()
    assert chart_musical_audit.audit_output_dir(empty_dir, with_audio=False) == []
    assert chart_musical_audit._list_stray_files(tmp_path / "missing_dir") == []
    assert chart_musical_audit._audit_pack_hygiene(tmp_path / "missing.sm") == []


def test_audit_flags_two_panel_trill_collapse(tmp_path: pathlib.Path) -> None:
    trill_measures = [["1000", "0001", "1000", "0001"] for _ in range(4)]
    sm_trill = _write_sm(
        tmp_path / "trill.sm",
        bpms="0.000=160.000",
        charts=[("Challenge", 10, trill_measures)],
    )
    rep = chart_musical_audit.audit_simfile_path(sm_trill, with_audio=False)
    assert rep.two_panel_trill_pct == pytest.approx(100.0)
    assert any(f.startswith("two_panel_trill_collapse(") for f in rep.flags)


def test_audit_populates_reference_free_musicality_metrics_and_pack_summary(
    tmp_path: pathlib.Path,
) -> None:
    sr = 22050
    dur = 20.0
    t = np.arange(int(sr * dur), dtype=np.float32) / float(sr)
    # Sustained 440 Hz tone on measures 1..3 hold spans, quiet bed elsewhere,
    # and sharp percussive transients on jump beats.
    y = 0.02 * np.sin(2.0 * np.pi * 220.0 * t)
    for ts, te in ((2.0, 3.0), (4.0, 5.0), (6.0, 7.0)):
        m = (t >= ts) & (t <= te)
        y[m] += 0.55 * np.sin(2.0 * np.pi * 440.0 * t[m])
    rng = np.random.default_rng(19)
    burst = rng.standard_normal(int(0.04 * sr)).astype(np.float32) * 0.8
    for jt in (8.0, 10.0, 12.0, 14.0):
        i0 = int(round(jt * sr))
        y[i0 : i0 + len(burst)] += burst

    song_a = tmp_path / "song_a"
    song_b = tmp_path / "song_b"
    song_a.mkdir()
    song_b.mkdir()
    wav_a = _write_wav(song_a / "track.wav", y, sr=sr)
    _write_wav(song_b / "track.wav", y, sr=sr)

    # 120 BPM => 2s/measure, 0.5s/beat. Holds at 2..3s, 4..5s, 6..7s; jumps at 8, 10, 12, 14s.
    measures = [
        ["1000", "0100", "0010", "0001"],  # 0..2s
        ["2000", "0000", "3000", "0100"],  # 2..4s (hold 2..3s)
        ["0200", "0000", "0300", "0010"],  # 4..6s (hold 4..5s)
        ["0020", "0000", "0030", "0001"],  # 6..8s (hold 6..7s)
        ["1001", "0100", "0010", "0001"],  # 8..10s (jump @ 8s)
        ["1001", "0100", "0010", "0001"],  # 10..12s (jump @ 10s)
        ["1001", "0100", "0010", "0001"],  # 12..14s (jump @ 12s)
        ["1001", "0100", "0010", "0001"],  # 14..16s (jump @ 14s)
    ]
    sm_a = _write_sm(
        song_a / "song_a.sm",
        bpms="0.000=120.000",
        charts=[("Challenge", 10, measures)],
    )
    _write_sm(
        song_b / "song_b.sm",
        bpms="0.000=120.000",
        charts=[("Challenge", 10, measures)],
    )
    rep_audio = chart_musical_audit.audit_simfile_path(
        sm_a, audio_path=wav_a, with_audio=True
    )
    assert rep_audio.max_unpunctuated_tap_run >= 4
    assert rep_audio.viterbi_flow_score > 0.5
    assert rep_audio.jump_accent_lift is not None and rep_audio.jump_accent_lift > 0.5
    assert rep_audio.hold_sustain_db is not None and rep_audio.hold_sustain_db > 3.0

    rep_no_audio = chart_musical_audit.audit_simfile_path(sm_a, with_audio=False)
    assert rep_no_audio.max_unpunctuated_tap_run == rep_audio.max_unpunctuated_tap_run
    assert rep_no_audio.viterbi_flow_cost == pytest.approx(rep_audio.viterbi_flow_cost)
    assert rep_no_audio.jump_accent_lift is None
    assert rep_no_audio.hold_sustain_db is None

    reps = chart_musical_audit.audit_output_dir(tmp_path, with_audio=True)
    formatted = chart_musical_audit.format_audit_report(reps)
    assert "musicality[" in formatted
    assert "jump_z=" in formatted
    assert "hold_db=" in formatted
    assert "Pack musicality mean:" in formatted

    # Verify exact parity between audit_simfile_path and scoring.score_generated_chart
    # even when scoring receives raw sequences containing "0030" hold-end rows.
    from stepcovnet.e2e_eval import scoring
    from stepcovnet.musicality import audio as musicality_audio
    from stepcovnet.musicality import metrics as musicality_metrics

    raw_rows_with_ends = [
        (m_i * 4.0 + r_i, (m_i * 4.0 + r_i) * 0.5, row_str)
        for m_i, meas in enumerate(measures)
        for r_i, row_str in enumerate(meas)
        if row_str != "0000"
    ]
    code_map = {"0": 0, "1": 1, "2": 2, "3": 3, "4": 2}
    raw_codes = np.asarray(
        [
            sum(code_map[ch] * (4 ** (3 - c)) for c, ch in enumerate(r_str))
            for _, _, r_str in raw_rows_with_ends
        ],
        dtype=np.int64,
    )
    raw_beats = np.asarray([b for b, _, _ in raw_rows_with_ends], dtype=np.float64)
    raw_times = np.asarray([t_s for _, t_s, _ in raw_rows_with_ends], dtype=np.float64)
    feats = musicality_audio.extract_audio_features_for_musicality(wav_a)
    assert feats is not None
    score_rec = scoring.score_generated_chart(
        raw_times,
        raw_codes,
        raw_times,
        raw_codes,
        pred_beats=raw_beats,
        gt_beats=raw_beats,
        audio_features=feats,
    )
    for field in musicality_metrics.MUSICALITY_METRIC_FIELDS:
        aud_val = getattr(rep_audio, field)
        sc_val = score_rec[field]
        if aud_val is None:
            assert sc_val is None, field
        else:
            assert sc_val == pytest.approx(aud_val, rel=1e-4, abs=1e-4), field

    # Verify pitch_lift and motif_lift formatting on full report summary.
    enriched = [
        chart_musical_audit.ChartMusicalAuditReport(
            sm_path="a.sm",
            song_name="song_full",
            audio_path="a.wav",
            bpms=((0.0, 120.0),),
            meters=(10,),
            audited_difficulty="Challenge",
            n_rows=32,
            jump_pct=5.0,
            hold_pct=5.0,
            triplet_count=0,
            fast_single_jacks=0,
            fast_single_jack_pct=0.0,
            fast_jump_overlaps=0,
            fast_jump_overlap_pct=0.0,
            max_mid_gap_sec=0.5,
            pitch_repeat_jack_lift=0.04,
            motif_k4_lift=0.12,
            jump_accent_lift=0.8,
            hold_sustain_db=0.9,
        ),
        rep_no_audio,
    ]
    fmt_full = chart_musical_audit.format_audit_report(enriched)
    assert "pitch_lift=+4.00pp" in fmt_full
    assert "motif_lift=+12.00pp" in fmt_full


def test_audit_flags_fast_hold_jacks_and_excessive_single_jacks(
    tmp_path: pathlib.Path,
) -> None:
    """Audit flags >=3 rapid hold-coincident jacks and >=15% single-panel jack spam."""
    # 180 BPM -> 8th note = 166.7ms (<180ms). Hold D while tapping L 4x (3 fast hold jacks),
    # then pure-3 release clears the hold so subsequent taps do not count as hold jacks.
    sm_hj = tmp_path / "hold_jacks.sm"
    _write_sm(
        sm_hj,
        bpms="0.000=180.000",
        charts=[
            (
                "Challenge",
                12,
                [
                    ["0200", "1000", "1000", "1000", "1000", "0300", "0001", "0100"],
                    ["0010", "1000", "0001", "0100", "0010", "1000", "0001", "0100"],
                ],
            )
        ],
    )
    rep_hj = chart_musical_audit.audit_simfile_path(sm_hj, with_audio=False)
    assert rep_hj.fast_hold_jacks == 3
    assert any(f.startswith("fast_hold_jacks(3/") for f in rep_hj.flags)
    assert any(f.startswith("excessive_single_jacks(") for f in rep_hj.flags)

    # 150 BPM -> 8th note = 200ms (>180ms, <=450ms): 0 fast jacks, yet >15% 450ms jack spam.
    sm_sp = tmp_path / "popipo_spam.sm"
    _write_sm(
        sm_sp,
        bpms="0.000=150.000",
        charts=[
            (
                "Challenge",
                10,
                [
                    ["1000", "1000", "1000", "0001", "0001", "0001", "0100", "0010"],
                    ["0100", "0010", "1000", "0001", "0100", "0010", "1000", "0001"],
                ],
            )
        ],
    )
    rep_sp = chart_musical_audit.audit_simfile_path(sm_sp, with_audio=False)
    assert rep_sp.fast_single_jacks == 0
    assert rep_sp.fast_hold_jacks == 0
    assert rep_sp.single_jack_450_pct >= 15.0
    assert any(f.startswith("excessive_single_jacks(") for f in rep_sp.flags)

    # Simultaneous 1300 release+tap clears open hold before fast-jack check, and 2 hold jacks do not flag.
    sm_ok = tmp_path / "hold_jacks_ok.sm"
    _write_sm(
        sm_ok,
        bpms="0.000=180.000",
        charts=[
            (
                "Challenge",
                12,
                [
                    ["0400", "1000", "1000", "1000", "1300", "0001", "0100", "0010"],
                    ["1000", "0100", "0010", "0001", "1000", "0100", "0010", "0001"],
                ],
            )
        ],
    )
    rep_ok = chart_musical_audit.audit_simfile_path(sm_ok, with_audio=False)
    assert rep_ok.fast_hold_jacks == 2
    assert not any(f.startswith("fast_hold_jacks(") for f in rep_ok.flags)


def test_audit_flags_unplayable_pad_hands_and_quads(tmp_path: pathlib.Path) -> None:
    """Audit flags >=3 simultaneous active panels (hold+jump, triples, quads)."""
    sm_bad = tmp_path / "hands.sm"
    _write_sm(
        sm_bad,
        bpms="0.000=120.000",
        charts=[
            (
                "Challenge",
                12,
                [
                    ["2000", "0110", "3000", "1111"],
                    ["1000", "0100", "0010", "0001"],
                ],
            )
        ],
    )
    rep_bad = chart_musical_audit.audit_simfile_path(sm_bad, with_audio=False)
    assert rep_bad.hand_count == 2
    assert rep_bad.quad_count == 1
    assert any(f.startswith("unplayable_pad_hands(2/") for f in rep_bad.flags)
    assert "unplayable_pad_quads(1)" in rep_bad.flags
    formatted = chart_musical_audit.format_audit_report([rep_bad])
    assert "unplayable_pad_hands(2/" in formatted
    assert "unplayable_pad_quads(1)" in formatted

    # Roll head ('4') + jump and 2-holds + tap are also counted as unplayable hands.
    sm_roll_2h = tmp_path / "roll_2h_hands.sm"
    _write_sm(
        sm_roll_2h,
        bpms="0.000=120.000",
        charts=[
            (
                "Challenge",
                12,
                [
                    ["4000", "0110", "3000", "2002"],
                    ["0100", "3003", "1000", "0001"],
                ],
            )
        ],
    )
    rep_r2h = chart_musical_audit.audit_simfile_path(sm_roll_2h, with_audio=False)
    assert rep_r2h.hand_count == 2
    assert rep_r2h.quad_count == 0
    assert any(f.startswith("unplayable_pad_hands(2/") for f in rep_r2h.flags)
    assert not any("unplayable_pad_quads" in f for f in rep_r2h.flags)

    # Clean release + jump (2000 -> 3110) stays <= 2 active panels -> 0 hand flags.
    sm_clean = tmp_path / "clean_rel_jmp.sm"
    _write_sm(
        sm_clean,
        bpms="0.000=120.000",
        charts=[("Challenge", 10, [["2000", "3110", "1000", "0001"]])],
    )
    rep_clean = chart_musical_audit.audit_simfile_path(sm_clean, with_audio=False)
    assert rep_clean.hand_count == 0
    assert rep_clean.quad_count == 0
    assert not any("unplayable_pad_" in f for f in rep_clean.flags)
