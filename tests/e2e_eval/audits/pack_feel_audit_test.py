from __future__ import annotations

import pathlib
import types
import wave

import librosa
import numpy as np
import pytest

from stepcovnet.e2e_eval.audits import chart_musical_audit, pack_feel_audit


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
        "#TITLE:FeelTest;",
        "#ARTIST:Unit;",
        "#MUSIC:none.wav;",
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


def test_sustained_loud_edges_and_median_db_guards() -> None:
    empty = np.zeros(0, dtype=np.float64)
    assert pack_feel_audit.first_sustained_loud_sec(empty, empty) == 0.0
    assert pack_feel_audit.last_sustained_loud_sec(empty, empty) == 0.0

    t_short = np.array([0.0, 0.1, 0.2], dtype=np.float64)
    db_quiet = np.array([-40.0, -40.0, -40.0], dtype=np.float64)
    assert pack_feel_audit.first_sustained_loud_sec(db_quiet, t_short) == 0.0
    assert pack_feel_audit.last_sustained_loud_sec(db_quiet, t_short) == 0.2

    # Mismatched rms_db / rms_t lengths truncate cleanly without IndexError.
    assert pack_feel_audit.first_sustained_loud_sec(
        np.array([-40.0, -5.0, -5.0, -5.0], dtype=np.float64), t_short
    ) == pytest.approx(0.1)
    assert pack_feel_audit.last_sustained_loud_sec(
        np.array([-40.0, -5.0, -40.0, -2.0], dtype=np.float64), t_short
    ) == pytest.approx(0.1)

    t_long = np.linspace(0.0, 5.0, 501)
    # Single spike at 1.0s, sustained loud block at 2.0..3.5s, isolated spike at 4.5s.
    db_long = np.full_like(t_long, -40.0)
    db_long[100] = -2.0
    db_long[200:351] = -3.0
    db_long[450] = -2.0
    assert pack_feel_audit.first_sustained_loud_sec(db_long, t_long) == pytest.approx(
        1.8, abs=0.25
    )
    assert pack_feel_audit.last_sustained_loud_sec(db_long, t_long) == pytest.approx(
        3.7, abs=0.25
    )

    # Only isolated spikes (< sustain fill) fall back to argmax / last loud index.
    db_spike = np.full_like(t_long, -40.0)
    db_spike[120] = -2.0
    db_spike[420] = -2.0
    assert pack_feel_audit.first_sustained_loud_sec(db_spike, t_long) == pytest.approx(
        t_long[120]
    )
    assert pack_feel_audit.last_sustained_loud_sec(db_spike, t_long) == pytest.approx(
        t_long[420]
    )

    # _median_segment_db edge branches: empty, reversed, no samples in range, non-finite.
    assert pack_feel_audit._median_segment_db(empty, empty, 0.0, 1.0) == -80.0
    assert pack_feel_audit._median_segment_db(db_long, t_long, 3.0, 2.0) == -80.0
    assert pack_feel_audit._median_segment_db(db_long, t_long, 10.0, 12.0) == -80.0
    db_nan = np.full_like(t_long, np.nan)
    assert pack_feel_audit._median_segment_db(db_nan, t_long, 1.0, 2.0) == -80.0


def test_detect_loud_dropouts_intro_and_mid_song() -> None:
    # Guards when inputs are missing or too short.
    assert pack_feel_audit.detect_loud_dropout_flags(np.array([1.0]), None, None) == (
        0.0,
        0.0,
        [],
    )
    t_rms = np.linspace(0.0, 40.0, 4001)
    db_loud = np.full_like(t_rms, -3.0)
    # Quiet break in [26..30s] should NOT trigger mid_song_dropout.
    db_loud[(t_rms >= 26.0) & (t_rms <= 30.0)] = -30.0
    # Intro gap: 1.0 -> 3.0 (2.0s) and 3.5 -> 4.7 (1.2s, shorter so 2.0s wins);
    # Dense filler up to 19s keeps no other intro gap >= 1.0s;
    # Mid gap: 20.0 -> 23.0 (3.0s, loud), 26.0 -> 30.0 (4.0s, quiet), 31.0 -> 35.0 (4.0s, loud wins).
    note_times = np.array(
        [
            1.0,
            3.0,
            3.5,
            4.7,
            5.5,
            6.3,
            7.1,
            7.9,
            8.7,
            9.5,
            10.3,
            11.1,
            11.9,
            12.7,
            13.5,
            14.3,
            15.1,
            15.9,
            16.7,
            17.5,
            18.3,
            19.0,
            20.0,
            23.0,
            26.0,
            30.0,
            31.0,
            35.0,
        ]
    )
    in_g, mid_g, flags = pack_feel_audit.detect_loud_dropout_flags(
        note_times, db_loud, t_rms
    )
    assert in_g == pytest.approx(2.0)
    assert mid_g == pytest.approx(4.0)
    joined = " ".join(flags)
    assert "intro_dropout(1.00-3.00s=2.00s@-3.0dB)" in joined
    assert "mid_song_dropout(31.00-35.00s=4.00s@-3.0dB)" in joined

    # Active hold covering >= 50% of a gap suppresses false dropout flags,
    # whereas a tiny hold (< 50%) does not.
    in_h, mid_h, flags_h = pack_feel_audit.detect_loud_dropout_flags(
        note_times,
        db_loud,
        t_rms,
        hold_intervals=[(1.0, 3.0), (31.0, 35.0), (20.0, 20.5)],
    )
    assert in_h == pytest.approx(1.2)
    assert mid_h == pytest.approx(3.0)
    assert any("mid_song_dropout(20.00-23.00s=3.00s" in f for f in flags_h)
    assert pack_feel_audit._gap_covered_by_hold(5.0, 5.0, [(4.0, 6.0)]) is False


def test_detect_jump_drought_and_very_low_jumps() -> None:
    # Easy difficulty or short chart skipped.
    short_rows = [(float(i), float(i) * 0.5, "1000") for i in range(40)]
    assert pack_feel_audit.detect_jump_drought_flags(
        short_rows, difficulty="Challenge"
    ) == (0.0, [])
    long_easy = [(float(i), float(i) * 0.5, "1000") for i in range(150)]
    assert pack_feel_audit.detect_jump_drought_flags(long_easy, difficulty="Easy") == (
        0.0,
        [],
    )

    # Challenge chart with 130 rows, 1 jump at step 10 (0.77% < 1.5%), then 119 rows (59.0s) with 0 jumps.
    rows_drought = [
        (float(i), float(i) * 0.5, "1001" if i == 10 else "1000") for i in range(130)
    ]
    dur, flags = pack_feel_audit.detect_jump_drought_flags(
        rows_drought, difficulty="Challenge"
    )
    assert dur >= 50.0
    joined = " ".join(flags)
    assert "very_low_jumps(0.8%)" in joined
    assert "jump_drought(" in joined

    # Fast stream of 120 taps in 18s (run_len >= drought_min_rows but dur < drought_min_sec):
    # only very_low_jumps triggers, NOT jump_drought.
    rows_fast = [(float(i), float(i) * 0.15, "1000") for i in range(120)]
    dur_fast, flags_fast = pack_feel_audit.detect_jump_drought_flags(
        rows_fast, difficulty="Challenge"
    )
    assert dur_fast == 0.0
    assert flags_fast == ["very_low_jumps(0.0%)"]

    # Healthy Challenge chart with regular jumps every 10 steps (~10%, no long drought).
    rows_ok = [
        (float(i), float(i) * 0.5, "1001" if i % 10 == 0 else "1000")
        for i in range(140)
    ]
    assert pack_feel_audit.detect_jump_drought_flags(
        rows_ok, difficulty="Challenge"
    ) == (0.0, [])


def test_detect_repeated_percussion_crossover_separates_jacks_from_streams() -> None:
    sr = 22050
    hop = 220
    dur = 8.0
    y = np.zeros(int(sr * dur), dtype=np.float32)
    burst_len = int(0.06 * sr)
    tb = np.arange(burst_len, dtype=np.float32) / float(sr)
    # Identical sharp percussive hit repeated 8 times every 0.25s from 1.0..2.75s.
    hit = (
        0.5 * np.sin(2.0 * np.pi * 600.0 * tb) + 0.4 * np.sin(2.0 * np.pi * 1800.0 * tb)
    ) * np.exp(-tb * 40.0)
    hit_times = [1.0 + 0.25 * k for k in range(8)]
    for t_s in hit_times:
        i0 = int(round(t_s * sr))
        y[i0 : i0 + burst_len] += hit.astype(np.float32)

    spec = np.abs(librosa.stft(y, n_fft=1024, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=1024)

    # Rotating stream over identical hits -> flagged!
    stream_panels = ["1000", "0100", "0010", "0001", "1000", "0100", "0010", "0001"]
    stream_rows = [(float(k), t_s, stream_panels[k]) for k, t_s in enumerate(hit_times)]
    n_stream, f_stream = pack_feel_audit.detect_repeated_percussion_crossover_flags(
        stream_rows, spec=spec, freqs=freqs, sr=sr, hop_length=hop
    )
    assert n_stream == 1
    assert any(f.startswith("repeated_percussion_crossover(1runs") for f in f_stream)

    # Repeated single-panel jack over identical hits -> 0 flags!
    jack_rows = [(float(k), t_s, "1000") for k, t_s in enumerate(hit_times)]
    assert pack_feel_audit.detect_repeated_percussion_crossover_flags(
        jack_rows, spec=spec, freqs=freqs, sr=sr, hop_length=hop
    ) == (0, [])

    # Short run of 3 matching edges (< min_edges=5) should not flag.
    short_stream = stream_rows[:4] + [
        (float(k), 4.0 + 0.5 * k, "1000") for k in range(4)
    ]
    assert pack_feel_audit.detect_repeated_percussion_crossover_flags(
        short_stream, spec=spec, freqs=freqs, sr=sr, hop_length=hop
    ) == (0, [])

    # Guard branches: None spec, empty band, silent spec, 1-bin spec.
    assert pack_feel_audit.detect_repeated_percussion_crossover_flags(
        stream_rows, spec=None, freqs=freqs, sr=sr, hop_length=hop
    ) == (0, [])
    assert pack_feel_audit.detect_repeated_percussion_crossover_flags(
        stream_rows,
        spec=spec,
        freqs=np.linspace(0.0, 100.0, spec.shape[0]),
        sr=sr,
        hop_length=hop,
    ) == (0, [])
    assert pack_feel_audit.detect_repeated_percussion_crossover_flags(
        stream_rows,
        spec=np.zeros_like(spec),
        freqs=freqs,
        sr=sr,
        hop_length=hop,
    ) == (0, [])
    one_bin_freqs = np.array([500.0])
    assert pack_feel_audit.detect_repeated_percussion_crossover_flags(
        stream_rows,
        spec=np.ones((1, 20), dtype=np.float32),
        freqs=one_bin_freqs,
        sr=sr,
        hop_length=hop,
    ) == (0, [])


def test_cross_difficulty_audit_and_end_to_end_simfile_integration(
    tmp_path: pathlib.Path,
) -> None:
    sr = 22050
    dur = 20.0
    t = np.arange(int(sr * dur), dtype=np.float32) / float(sr)
    y = (0.6 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    wav = _write_wav(tmp_path / "loud.wav", y, sr=sr)

    # At 120 BPM, 1 measure = 2s.
    # Challenge starts at 0.0s (measure 0); Hard starts at 6.0s (measure 3 -> +6.0s lag!)
    # and also has a 4.0s loud intro gap (measure 4..5 empty -> 8.0..12.0s).
    # Easy has MORE rows than Medium (non_monotonic_density).
    chal_m = [["1000", "0100", "0010", "0001"] for _ in range(8)]
    hard_m = (
        [["0000"] * 4 for _ in range(3)]
        + [["1000", "0100", "0010", "0001"]]
        + [["0000"] * 4 for _ in range(2)]
        + [["1000", "0100", "0010", "0001"] for _ in range(2)]
    )
    easy_m = [["1000", "0100", "0010", "0001"] for _ in range(4)]
    med_m = [["1000", "0000", "0000", "0000"] for _ in range(2)]
    sm = _write_sm(
        tmp_path / "xdiff.sm",
        bpms="0.000=120.000",
        charts=[
            ("Easy", 3, easy_m),
            ("Medium", 5, med_m),
            ("Hard", 8, hard_m),
            ("Challenge", 10, chal_m),
        ],
    )
    rep = chart_musical_audit.audit_simfile_path(sm, audio_path=wav, with_audio=True)
    joined = " ".join(rep.flags)
    assert "non_monotonic_density(easy=16>medium=2)" in joined
    assert "cross_diff_late_start(Hard=6.00s vs Challenge=0.00s,+6.00s)" in joined
    assert "hard_intro_dropout(" in joined
    assert rep.hard_start_lag_sec == pytest.approx(6.0)

    # Non-dance-single chart ignored cleanly in _extract_rows_by_difficulty.
    fake_parsed = types.SimpleNamespace(
        charts=[
            types.SimpleNamespace(stepstype="dance-double", difficulty="Challenge"),
            types.SimpleNamespace(stepstype="dance-single", difficulty=""),
        ]
    )
    assert (
        pack_feel_audit._extract_rows_by_difficulty(fake_parsed, lambda _p, _c: [])
        == {}
    )
    assert pack_feel_audit._find_chart_by_difficulty(fake_parsed, "challenge") is None
    assert pack_feel_audit.extract_hold_intervals(None, None) == []
    assert pack_feel_audit.audit_cross_difficulty_feel(
        fake_parsed, extract_rows_fn=lambda _p, _c: []
    ) == (None, [])

    # Sustained hold/roll across a 4.0s gap prevents false mid_song_dropout.
    hold_m = (
        [["1000", "0100", "0010", "0001"] for _ in range(9)]
        + [
            ["2000", "0000", "0000", "0000"],
            ["0000"] * 4,
            ["3000", "0000", "0000", "0000"],
        ]
        + [["4000", "0000", "3000", "1000"]]
        + [["0000", "3000", "0000", "0000"]]  # orphan tail ignored
    )
    sm_hold = _write_sm(
        tmp_path / "sustained_hold.sm",
        bpms="0.000=120.000",
        charts=[("Hard", 8, hold_m), ("Challenge", 10, hold_m)],
    )
    rep_hold = chart_musical_audit.audit_simfile_path(
        sm_hold, audio_path=wav, with_audio=True
    )
    assert rep_hold.mid_song_dropout_sec == 0.0
    assert rep_hold.hard_start_lag_sec == pytest.approx(0.0)
    assert not any("mid_song_dropout" in f for f in rep_hold.flags)
    parsed_hold = chart_musical_audit.simfile_parser.load_simfile_path(
        sm_hold, encodings=("utf-8",)
    )
    assert (
        len(pack_feel_audit.extract_hold_intervals(parsed_hold, parsed_hold.charts[1]))
        == 2
    )
    assert (
        pack_feel_audit._find_chart_by_difficulty(parsed_hold, "challenge")
        is parsed_hold.charts[1]
    )

    # Gap starting at 17.5s and ending at 22.5s (midpoint 20.0s > 18.0s) is mid_song_dropout.
    rms_t = np.linspace(0.0, 30.0, 3001, dtype=np.float64)
    rms_db = np.full_like(rms_t, -4.0)
    dense_intro = np.arange(1.0, 18.0, 0.5, dtype=np.float64)
    ig, mg, g_flags = pack_feel_audit.detect_loud_dropout_flags(
        np.concatenate([dense_intro, np.array([22.5, 25.0], dtype=np.float64)]),
        rms_db=rms_db,
        rms_t=rms_t,
    )
    assert ig == 0.0
    assert mg == pytest.approx(5.0)
    assert any("mid_song_dropout" in f for f in g_flags)
    assert not any("intro_dropout" in f for f in g_flags)

    # Unclosed holds before EOF extend to last_t; unclosed hold at last note ignored.
    unclosed_m = [
        ["2000", "0000", "0000", "0000"],
        ["0000", "0000", "0000", "0000"],
        ["0000", "0000", "0000", "0100"],
        ["0000", "0000", "0000", "0020"],
    ]
    sm_unclosed = _write_sm(
        tmp_path / "unclosed_hold.sm",
        bpms="0.000=120.000",
        charts=[("Challenge", 10, unclosed_m)],
    )
    parsed_u = chart_musical_audit.simfile_parser.load_simfile_path(
        sm_unclosed, encodings=("utf-8",)
    )
    ivs = pack_feel_audit.extract_hold_intervals(parsed_u, parsed_u.charts[0])
    assert len(ivs) == 1 and ivs[0][1] > ivs[0][0]

    # Early candidate-run bailout skips chroma_stft when no >=5-edge single run exists.
    sparse_rows = [(float(i), float(i) * 1.0, "1000") for i in range(10)]
    spec_ok = np.ones((129, 40), dtype=np.float32)
    freqs_ok = np.linspace(0.0, 11025.0, 129, dtype=np.float64)
    assert pack_feel_audit.detect_repeated_percussion_crossover_flags(
        sparse_rows, spec=spec_ok, freqs=freqs_ok, sr=22050, hop_length=512
    ) == (0, [])

    # Mixed run: short loud prefix (< min_edges) + silent gap (is_rep_edge False)
    # + >=5 loud identical alternating tail -> hits both False-edge and short-run branches.
    mixed_rows = [
        (float(i), 0.25 * float(i), ("1000", "0100", "0010", "0001")[i % 4])
        for i in range(12)
    ]
    n_frames = int(round(4.0 * 22050 / 512)) + 16
    spec_mix = np.ones((129, n_frames), dtype=np.float32)
    gap_fi = int(round(0.25 * 3 * 22050 / 512))
    spec_mix[:, max(0, gap_fi - 3) : min(n_frames, gap_fi + 4)] = 0.0
    n_mix, flags_mix = pack_feel_audit.detect_repeated_percussion_crossover_flags(
        mixed_rows, spec=spec_mix, freqs=freqs_ok, sr=22050, hop_length=512
    )
    assert n_mix == 1 and any("repeated_percussion_crossover" in f for f in flags_mix)
