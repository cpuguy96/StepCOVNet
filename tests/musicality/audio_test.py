from __future__ import annotations

import pathlib
import wave

import librosa
import numpy as np
import pytest

from stepcovnet.musicality import audio as musicality_audio
from stepcovnet.stage2 import constants


def _code(row: str) -> int:
    mapping = {"0": 0, "1": 1, "2": 2, "3": 3, "4": 2}
    return sum(mapping[ch] * (4 ** (3 - idx)) for idx, ch in enumerate(row))


def _write_wav(
    path: pathlib.Path, arr: np.ndarray, *, sr: int = 22050, channels: int = 1
) -> pathlib.Path:
    pcm = (np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def test_extract_audio_features_handles_valid_stereo_resample_and_corrupt(
    tmp_path: pathlib.Path,
) -> None:
    assert musicality_audio.extract_audio_features_for_musicality(None) is None
    assert (
        musicality_audio.extract_audio_features_for_musicality(tmp_path / "missing.wav")
        is None
    )
    assert (
        musicality_audio.extract_audio_features_for_musicality(
            tmp_path / "missing.wav", sr=0
        )
        is None
    )

    bad_wav = tmp_path / "corrupt.wav"
    bad_wav.write_bytes(b"not a wav")
    assert musicality_audio.extract_audio_features_for_musicality(bad_wav) is None

    bad_m4a = tmp_path / "corrupt.m4a"
    bad_m4a.write_bytes(b"not an m4a")
    assert musicality_audio.extract_audio_features_for_musicality(bad_m4a) is None

    empty_wav = _write_wav(tmp_path / "empty.wav", np.zeros(0, dtype=np.float32))
    assert musicality_audio.extract_audio_features_for_musicality(empty_wav) is None

    # Stereo 44.1 kHz wav exercises stereo downmix + resample path cleanly.
    sr_in = 44100
    t = np.arange(sr_in * 2, dtype=np.float32) / float(sr_in)
    mono = 0.4 * np.sin(2.0 * np.pi * 440.0 * t)
    stereo = np.stack([mono, mono], axis=1).reshape(-1)
    stereo_wav = _write_wav(tmp_path / "stereo44k.wav", stereo, sr=sr_in, channels=2)
    feats = musicality_audio.extract_audio_features_for_musicality(
        stereo_wav, sr=22050, hop_length=220
    )
    assert feats is not None
    assert feats.sr == 22050
    assert feats.chroma.shape[0] == 12
    assert feats.onset_z.size == feats.chroma.shape[1]
    assert feats.rms_db.size == feats.chroma.shape[1]

    # build_audio_features_from_spec handles flat/empty/NaN spec, rms_db=None, and NaN rms_to_db.
    assert musicality_audio.rms_to_db(np.zeros(0, dtype=np.float64)).size == 0
    rms_nan = musicality_audio.rms_to_db(np.array([0.5, float("nan"), 0.25]))
    assert np.isfinite(rms_nan[0]) and np.isnan(rms_nan[1]) and np.isfinite(rms_nan[2])
    assert np.all(np.isnan(musicality_audio.rms_to_db(np.array([float("nan")]))))
    spec_ones = np.ones((513, 20), dtype=np.float64)
    flat = musicality_audio.build_audio_features_from_spec(
        spec_ones, None, sr=22050, hop_length=220, spec_pow=spec_ones**2
    )
    assert flat.chroma.dtype == np.float32
    assert flat.onset_z.dtype == np.float32
    assert np.all(flat.onset_z == 0.0)
    assert flat.rms_db.size == 0
    empty_feats = musicality_audio.build_audio_features_from_spec(
        np.zeros((513, 0), dtype=np.float64), None, sr=22050, hop_length=220
    )
    assert empty_feats.chroma.shape == (12, 0)
    nan_spec = spec_ones.copy()
    nan_spec[0, 0] = float("nan")
    nan_feats = musicality_audio.build_audio_features_from_spec(
        nan_spec, None, sr=22050, hop_length=220
    )
    assert nan_feats.chroma.shape == (12, 0)


def test_pitch_repeat_jack_lift_separates_aligned_vs_inverse_and_is_k4_invariant() -> (
    None
):
    sr, hop = 22050, 220
    fps = sr / hop
    n_frames = int(12.0 * fps)
    chroma = np.zeros((12, n_frames), dtype=np.float64)

    times = np.arange(20, dtype=np.float64) * 0.25 + 0.5
    aligned_codes: list[int] = []
    anti_codes: list[int] = []
    panels = [_code("1000"), _code("0100"), _code("0010"), _code("0001")]
    for i, t_val in enumerate(times):
        f0 = int(round(t_val * fps))
        f1 = min(n_frames, f0 + 12)
        pitch_bin = (i // 2) % 12
        chroma[pitch_bin, f0:f1] = 1.0
        aligned_codes.append(panels[(i // 2) % 4])
        anti_codes.append(panels[((i + 1) // 2) % 4])

    sp_a, dp_a, lift_a = musicality_audio.compute_pitch_repeat_jack_lift(
        aligned_codes, times, chroma, sr=sr, hop_length=hop
    )
    sp_b, dp_b, lift_b = musicality_audio.compute_pitch_repeat_jack_lift(
        anti_codes, times, chroma, sr=sr, hop_length=hop
    )
    assert sp_a == pytest.approx(1.0)
    assert dp_a == pytest.approx(0.0)
    assert lift_a == pytest.approx(1.0)
    assert sp_b == pytest.approx(0.0)
    assert dp_b == pytest.approx(1.0)
    assert lift_b == pytest.approx(-1.0)

    for mode in constants.MIRROR_MODES:
        mir = [int(constants.MIRROR_TABLES[mode, c]) for c in aligned_codes]
        assert musicality_audio.compute_pitch_repeat_jack_lift(
            mir, times, chroma, sr=sr, hop_length=hop
        ) == (sp_a, dp_a, lift_a)

    # Unsorted times produce identical pitch-repeat lift to sorted times.
    assert musicality_audio.compute_pitch_repeat_jack_lift(
        list(reversed(aligned_codes)), times[::-1], chroma, sr=sr, hop_length=hop
    ) == (pytest.approx(1.0), pytest.approx(0.0), pytest.approx(1.0))

    # Interleaved hold-end ("0030") rows and non-finite timestamps must not break pairs.
    inter_codes: list[int] = []
    inter_times: list[float] = []
    for c_val, t_val in zip(aligned_codes, times.tolist(), strict=True):
        inter_codes.extend([c_val, _code("0030")])
        inter_times.extend([t_val, t_val + 0.05])
    inter_codes.append(_code("1000"))
    inter_times.append(float("nan"))
    assert musicality_audio.compute_pitch_repeat_jack_lift(
        inter_codes, inter_times, chroma, sr=sr, hop_length=hop
    ) == (pytest.approx(1.0), pytest.approx(0.0), pytest.approx(1.0))

    # Out-of-bounds timestamps (< 0 and > audio_dur) must not edge-clip to fabricate sim=1.0.
    oob_times = np.concatenate(
        [np.full(8, -1.0), np.arange(8, dtype=np.float64) * 0.25 + 50.0]
    )
    assert musicality_audio.compute_pitch_repeat_jack_lift(
        [_code("1000")] * 16, oob_times, chroma, sr=sr, hop_length=hop
    ) == (None, None, None)

    # NaN chroma frames are skipped safely.
    nan_chroma = chroma.copy()
    nan_chroma[0, :] = float("nan")
    assert musicality_audio.compute_pitch_repeat_jack_lift(
        aligned_codes, times, nan_chroma, sr=sr, hop_length=hop
    ) == (None, None, None)

    # Degenerate guards (empty, too short, empty chroma, non-single/out-of-band, length mismatch).
    assert musicality_audio.compute_pitch_repeat_jack_lift(
        [], [], chroma, sr=sr, hop_length=hop
    ) == (None, None, None)
    assert musicality_audio.compute_pitch_repeat_jack_lift(
        [1], [0.0], chroma, sr=sr, hop_length=hop
    ) == (None, None, None)
    assert musicality_audio.compute_pitch_repeat_jack_lift(
        [_code("0030"), _code("0000")], [0.5, 0.75], chroma, sr=sr, hop_length=hop
    ) == (None, None, None)
    assert musicality_audio.compute_pitch_repeat_jack_lift(
        aligned_codes, times, np.zeros((12, 0)), sr=sr, hop_length=hop
    ) == (None, None, None)
    assert musicality_audio.compute_pitch_repeat_jack_lift(
        [_code("1001")] * 10, times[:10], chroma, sr=sr, hop_length=hop
    ) == (None, None, None)
    with pytest.raises(ValueError, match="length mismatch"):
        musicality_audio.compute_pitch_repeat_jack_lift(
            [1, 4], [0.5], chroma, sr=sr, hop_length=hop
        )


def test_motif_k4_consistency_measures_mirrored_chorus_reuse_vs_unrelated_phrases() -> (
    None
):
    sr, hop = 22050, 220
    fps = sr / hop
    n_frames = int(20.0 * fps)
    chroma = np.zeros((12, n_frames), dtype=np.float64)
    p0_codes = [
        _code("1000"),
        _code("0100"),
        _code("0010"),
        _code("0001"),
        _code("1000"),
        _code("0001"),
        _code("0100"),
        _code("0010"),
    ]
    p1_codes = [_code("0100")] * 8
    p2_codes = [int(constants.MIRROR_TABLES[1, c]) for c in p0_codes]
    p3_codes = [_code("1001")] * 8

    beats_list: list[float] = []
    times_list: list[float] = []
    codes_list: list[int] = []
    for p_idx, p_codes in enumerate((p0_codes, p1_codes, p2_codes, p3_codes)):
        b_start = p_idx * 8.0
        t_start = b_start * 0.5
        t_end = (b_start + 8.0) * 0.5
        f0 = int(round(t_start * fps))
        f1 = int(round(t_end * fps))
        if p_idx in (0, 2):
            for s in range(16):
                sf0 = f0 + int((f1 - f0) * s / 16)
                sf1 = f0 + int((f1 - f0) * (s + 1) / 16)
                chroma[(s % 4), sf0:sf1] = 1.0
        elif p_idx == 1:
            chroma[5, f0:f1] = 1.0
        else:
            chroma[9, f0:f1] = 1.0
        for k, code in enumerate(p_codes):
            b = b_start + float(k)
            beats_list.append(b)
            times_list.append(b * 0.5)
            codes_list.append(code)

    sim, lift = musicality_audio.compute_motif_k4_consistency(
        codes_list, beats_list, times_list, chroma, sr=sr, hop_length=hop
    )
    assert sim == pytest.approx(1.0)
    assert lift == pytest.approx(1.0)

    for mode in constants.MIRROR_MODES:
        mir = [int(constants.MIRROR_TABLES[mode, c]) for c in codes_list]
        assert musicality_audio.compute_motif_k4_consistency(
            mir, beats_list, times_list, chroma, sr=sr, hop_length=hop
        ) == (sim, lift)

    assert musicality_audio.compute_motif_k4_consistency(
        [1, 2], [0.0, 1.0], [0.0, 0.5], chroma, sr=sr, hop_length=hop
    ) == (None, None)
    assert musicality_audio.compute_motif_k4_consistency(
        codes_list[:16], beats_list[:16], times_list[:16], chroma, sr=sr, hop_length=hop
    ) == (None, None)
    assert musicality_audio.compute_motif_k4_consistency(
        codes_list, beats_list, times_list, np.zeros_like(chroma), sr=sr, hop_length=hop
    ) == (None, None)

    ext_b = (
        list(beats_list)
        + [32.0, 33.0]
        + [40.0 + k * 0.1 for k in range(6)]
        + [48.0 + k for k in range(8)]
    )
    ext_t = (
        list(times_list)
        + [16.0, 16.5]
        + [20.0 + k * 0.05 for k in range(6)]
        + [24.0 + 0.5 * k for k in range(8)]
    )
    ext_c = (
        list(codes_list) + [_code("1000")] * 2 + [_code("1000")] * 6 + list(p0_codes)
    )
    ext_chroma = np.zeros((12, int(30.0 * fps)), dtype=np.float64)
    ext_chroma[:, :n_frames] = chroma
    f48_0, f48_1 = int(round(24.0 * fps)), int(round(28.0 * fps))
    for s in range(16):
        sf0 = f48_0 + int((f48_1 - f48_0) * s / 16)
        sf1 = f48_0 + int((f48_1 - f48_0) * (s + 1) / 16)
        ext_chroma[(s % 4), sf0:sf1] = 0.80
        ext_chroma[11, sf0:sf1] = 0.60
    sim_ext, lift_ext = musicality_audio.compute_motif_k4_consistency(
        ext_c, ext_b, ext_t, ext_chroma, sr=sr, hop_length=hop
    )
    assert sim_ext == pytest.approx(1.0)
    assert lift_ext is not None

    off_beats = list(beats_list)
    for idx in range(16, 24):
        off_beats[idx] = 16.0 + (idx - 16) * 0.5 + 0.25
    sim_off, _ = musicality_audio.compute_motif_k4_consistency(
        codes_list, off_beats, times_list, chroma, sr=sr, hop_length=hop
    )
    assert sim_off == pytest.approx(0.0)

    # Negative lead-in beats & unsorted order must match positive sorted beats identically.
    neg_beats = [b - 16.0 for b in beats_list]
    perm = list(reversed(range(len(codes_list))))
    sim_neg, lift_neg = musicality_audio.compute_motif_k4_consistency(
        [codes_list[i] for i in perm],
        [neg_beats[i] for i in perm],
        [times_list[i] for i in perm],
        chroma,
        sr=sr,
        hop_length=hop,
    )
    assert sim_neg == pytest.approx(1.0)
    assert lift_neg == pytest.approx(1.0)

    # Tiny phrase_beats must not OverflowError; huge beat spans & NaN return (None, None).
    assert musicality_audio.compute_motif_k4_consistency(
        codes_list,
        beats_list,
        times_list,
        chroma,
        sr=sr,
        hop_length=hop,
        phrase_beats=1e-320,
    ) == (None, None)
    huge_beats = list(beats_list)
    huge_beats[-1] = 1e9
    assert musicality_audio.compute_motif_k4_consistency(
        codes_list, huge_beats, times_list, chroma, sr=sr, hop_length=hop
    ) == (None, None)
    nan_beats = [float("nan")] * len(beats_list)
    assert musicality_audio.compute_motif_k4_consistency(
        codes_list, nan_beats, times_list, chroma, sr=sr, hop_length=hop
    ) == (None, None)
    assert musicality_audio.compute_motif_k4_consistency(
        codes_list,
        beats_list,
        [t + 999.0 for t in times_list],
        chroma,
        sr=sr,
        hop_length=hop,
    ) == (None, None)
    nan_ch = chroma.copy()
    nan_ch[0, :] = float("nan")
    assert musicality_audio.compute_motif_k4_consistency(
        codes_list, beats_list, times_list, nan_ch, sr=sr, hop_length=hop
    ) == (None, None)
    assert musicality_audio.compute_motif_k4_consistency(
        codes_list,
        beats_list,
        times_list,
        chroma,
        sr=sr,
        hop_length=hop,
        phrase_beats=0.0,
    ) == (None, None)
    with pytest.raises(ValueError, match="length mismatch"):
        musicality_audio.compute_motif_k4_consistency(
            codes_list[:-1], beats_list, times_list, chroma, sr=sr, hop_length=hop
        )


def test_accent_and_hold_alignment_guards_and_signal() -> None:
    sr, hop = 22050, 220
    dur = 12.0
    t = np.arange(int(sr * dur), dtype=np.float32) / float(sr)
    y = 0.02 * np.sin(2.0 * np.pi * 220.0 * t)
    hold_spans = [(1.0, 1.8), (3.0, 3.8), (5.0, 5.8), (6.0, 6.1)]
    for ts, te in hold_spans[:3]:
        m = (t >= ts) & (t <= te)
        y[m] += 0.55 * np.sin(2.0 * np.pi * 440.0 * t[m])
    jump_times = [7.0, 8.0, 9.0, 10.0]
    rng = np.random.default_rng(13)
    burst = rng.standard_normal(int(0.04 * sr)).astype(np.float32) * 0.8
    for jt in jump_times:
        i0 = int(round(jt * sr))
        y[i0 : i0 + len(burst)] += burst

    spec = np.abs(librosa.stft(y, n_fft=1024, hop_length=hop))
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop)[0]
    rms_db = 20.0 * np.log10(rms / (float(np.max(rms)) + 1e-10) + 1e-10)
    feats = musicality_audio.build_audio_features_from_spec(
        spec, rms_db, sr=sr, hop_length=hop
    )

    tap_times = [0.5 + 0.5 * i for i in range(12)]
    all_times = sorted(tap_times + jump_times)
    jump_set = set(jump_times)
    codes = [_code("1001") if tv in jump_set else _code("1000") for tv in all_times]

    jump_lift, hold_sustain = musicality_audio.compute_accent_and_hold_alignment(
        codes, all_times, hold_spans, feats.onset_z, feats.rms_db, sr=sr, hop_length=hop
    )
    assert jump_lift is not None and jump_lift > 1.0
    assert hold_sustain is not None and hold_sustain > 5.0

    assert musicality_audio.compute_accent_and_hold_alignment(
        codes, all_times, hold_spans, feats.onset_z, feats.rms_db, sr=0, hop_length=hop
    ) == (None, None)
    assert musicality_audio.compute_accent_and_hold_alignment(
        codes[:2],
        all_times[:2],
        hold_spans[:1],
        feats.onset_z,
        feats.rms_db,
        sr=sr,
        hop_length=hop,
    ) == (None, None)

    # Non-finite, out-of-bounds, "0030" rows, ultra-short holds, and NaN audio windows.
    padded_c = list(codes) + [
        _code("0030"),
        _code("1001"),
        _code("1000"),
        _code("1000"),
    ]
    padded_t = list(all_times) + [2.0, float("nan"), -1.0, 99.0]
    padded_spans = list(hold_spans) + [
        (float("nan"), 2.0),
        (1.0, float("inf")),
        (-0.5, 0.5),
        (11.96, 12.5),
        (2.0, 2.02),
    ]
    j_pad, h_pad = musicality_audio.compute_accent_and_hold_alignment(
        padded_c,
        padded_t,
        padded_spans,
        feats.onset_z,
        feats.rms_db,
        sr=sr,
        hop_length=hop,
        min_hold_sec=0.0,
    )
    assert j_pad == pytest.approx(jump_lift)
    assert h_pad is not None and h_pad > 3.0

    # Short holds < 0.06s are rejected even when min_hold_sec=0 or NaN (no window inversion).
    _, h_tiny = musicality_audio.compute_accent_and_hold_alignment(
        codes,
        all_times,
        [(1.0, 1.02), (2.0, 2.03), (3.0, 3.04)],
        feats.onset_z,
        feats.rms_db,
        sr=sr,
        hop_length=hop,
        min_hold_sec=float("nan"),
    )
    assert h_tiny is None

    nan_oz = np.full_like(feats.onset_z, float("nan"))
    nan_rms = np.full_like(feats.rms_db, float("nan"))
    assert musicality_audio.compute_accent_and_hold_alignment(
        codes, all_times, hold_spans, nan_oz, nan_rms, sr=sr, hop_length=hop
    ) == (None, None)
    with pytest.raises(ValueError, match="length mismatch"):
        musicality_audio.compute_accent_and_hold_alignment(
            codes[:-1],
            all_times,
            hold_spans,
            feats.onset_z,
            feats.rms_db,
            sr=sr,
            hop_length=hop,
        )


def test_extract_audio_features_disk_cache_atomic_hit_corrupt_and_invalidation(
    tmp_path: pathlib.Path,
) -> None:
    sr = 22050
    t = np.arange(sr * 2, dtype=np.float32) / float(sr)
    wav_path = _write_wav(
        tmp_path / "cached_song.wav",
        0.35 * np.sin(2.0 * np.pi * 440.0 * t),
        sr=sr,
    )
    cache_dir = tmp_path / "cache"
    feats1 = musicality_audio.extract_audio_features_for_musicality(
        wav_path, sr=sr, hop_length=220, cache_dir=cache_dir
    )
    assert feats1 is not None
    cached_files = list((cache_dir / "musicality_audio").glob("*.npz"))
    assert len(cached_files) == 1
    assert not list((cache_dir / "musicality_audio").glob("*.tmp.npz"))

    # Cache hit reproduces exact arrays without recomputing STFT.
    feats2 = musicality_audio.extract_audio_features_for_musicality(
        wav_path, sr=sr, hop_length=220, cache_dir=cache_dir
    )
    assert feats2 is not None
    np.testing.assert_array_equal(feats2.chroma, feats1.chroma)
    np.testing.assert_array_equal(feats2.onset_z, feats1.onset_z)
    np.testing.assert_array_equal(feats2.rms_db, feats1.rms_db)

    # Corrupt cache file cleanly falls back to recomputing and atomically repairs it.
    cached_files[0].write_bytes(b"corrupted-npz-bytes")
    feats3 = musicality_audio.extract_audio_features_for_musicality(
        wav_path, sr=sr, hop_length=220, cache_dir=cache_dir
    )
    assert feats3 is not None
    np.testing.assert_array_equal(feats3.chroma, feats1.chroma)
    repaired = musicality_audio._load_cached_musicality_audio(
        cached_files[0], sr=sr, hop_length=220
    )
    assert repaired is not None
    np.testing.assert_array_equal(repaired.rms_db, feats1.rms_db)

    # Modifying file size/content invalidates key and writes a fresh cache entry.
    t_long = np.arange(sr * 3, dtype=np.float32) / float(sr)
    _write_wav(
        wav_path,
        0.4 * np.sin(2.0 * np.pi * 660.0 * t_long),
        sr=sr,
    )
    feats4 = musicality_audio.extract_audio_features_for_musicality(
        wav_path, sr=sr, hop_length=220, cache_dir=cache_dir
    )
    assert feats4 is not None
    assert feats4.chroma.shape[1] > feats1.chroma.shape[1]
    assert len(list((cache_dir / "musicality_audio").glob("*.npz"))) == 2

    # Read-only cache dir falls back cleanly without crashing or raising OSError.
    ro_parent = tmp_path / "readonly_cache"
    ro_parent.write_bytes(b"not-a-dir")
    feats_ro = musicality_audio.extract_audio_features_for_musicality(
        wav_path, sr=sr, hop_length=220, cache_dir=ro_parent
    )
    assert feats_ro is not None
    np.testing.assert_array_equal(feats_ro.chroma, feats4.chroma)

    # Concurrent disk cache writers produce identical arrays with zero leftover temp files.
    import concurrent.futures

    conc_dir = tmp_path / "concurrent_cache"
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(
            pool.map(
                lambda _i: musicality_audio.extract_audio_features_for_musicality(
                    wav_path, sr=sr, hop_length=220, cache_dir=conc_dir
                ),
                range(8),
            )
        )
    assert all(r is not None for r in results)
    for r in results:
        assert r is not None
        np.testing.assert_array_equal(r.chroma, feats4.chroma)
    assert len(list((conc_dir / "musicality_audio").glob("*.npz"))) == 1
    assert not list((conc_dir / "musicality_audio").glob("*.tmp.npz"))


def test_match_phrase_beats_k4_dense_duplicates_and_huge_timestamps_zero_warnings() -> (
    None
):
    import warnings

    # Outward walk past used_j and leftmost tie-break on duplicate beat offsets.
    bi = np.array([0.0, 0.0, 1.0, 2.0, 3.0], dtype=np.float64)
    ci = np.array(
        [_code("1000"), _code("0100"), _code("0010"), _code("0001"), _code("1000")],
        dtype=np.int64,
    )
    # Two steps at beat 0.0 (exact duplicate), plus a dense pair near beat 1.0.
    bj = np.array([0.0, 0.0, 0.98, 1.02, 2.0, 3.0], dtype=np.float64)
    cj = np.array(
        [
            _code("1000"),
            _code("0100"),
            _code("0010"),
            _code("0001"),
            _code("0001"),
            _code("1000"),
        ],
        dtype=np.int64,
    )
    score_dup = musicality_audio._match_phrase_beats_k4(bi, ci, bj, cj, beat_tol=0.1)
    assert score_dup == pytest.approx(1.0)

    # Outward right-walk past an already-used nearest candidate finds next unused within tol.
    bi_dense = np.array([1.00, 1.01, 2.0, 3.0], dtype=np.float64)
    bj_dense = np.array([1.00, 1.04, 2.0, 3.0], dtype=np.float64)
    c4 = np.array(
        [_code("1000"), _code("0100"), _code("0010"), _code("0001")], dtype=np.int64
    )
    assert musicality_audio._match_phrase_beats_k4(
        bi_dense, c4, bj_dense, c4, beat_tol=0.1
    ) == pytest.approx(1.0)

    # Huge finite out-of-bounds timestamps (1e308) emit zero RuntimeWarning in vectorized paths.
    sr, hop = 22050, 220
    n_frames = 200
    chroma = np.ones((12, n_frames), dtype=np.float32)
    onset_z = np.zeros(n_frames, dtype=np.float32)
    rms_db = np.zeros(n_frames, dtype=np.float32)
    huge_times = np.array([0.2, 0.4, 1e308, -1e308], dtype=np.float64)
    codes4 = [_code("1000"), _code("1000"), _code("0100"), _code("1001")]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        musicality_audio.compute_pitch_repeat_jack_lift(
            codes4, huge_times, chroma, sr=sr, hop_length=hop
        )
        musicality_audio.compute_accent_and_hold_alignment(
            codes4,
            huge_times,
            [(1e308, 1e308 + 0.5), (-1e308, 1e308), (1e308, -1e308)],
            onset_z,
            rms_db,
            sr=sr,
            hop_length=hop,
        )
    runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert runtime_warns == []

    # Non-zero first beat with tiny phrase_beats=1e-320 must return (None, None), never OverflowError.
    assert musicality_audio.compute_motif_k4_consistency(
        [_code("1000")] * 24,
        [1.0 + float(i) for i in range(24)],
        [0.5 + 0.5 * float(i) for i in range(24)],
        chroma,
        sr=sr,
        hop_length=hop,
        phrase_beats=1e-320,
    ) == (None, None)

    # Short phrases (<4 notes) return 0.0; duplicate equal-beat tie-break walks across used_j.
    assert (
        musicality_audio._match_phrase_beats_k4(
            np.array([0.0, 1.0], dtype=np.float64),
            np.array([1, 4], dtype=np.int64),
            np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64),
            c4,
            beat_tol=0.1,
        )
        == 0.0
    )
    # bj has 3 notes at beat 1.0 (indices 0,1,2) so matching bi=[1.05, 1.06, 2.0, 3.0]
    # exercises c_left duplicate tie-break walk (including a used duplicate).
    bi_tie = np.array([1.05, 1.06, 1.07, 2.0, 3.0], dtype=np.float64)
    bj_tie = np.array([1.0, 1.0, 1.0, 2.0, 3.0], dtype=np.float64)
    c5 = np.array(
        [_code("1000"), _code("0100"), _code("0010"), _code("0001"), _code("1000")],
        dtype=np.int64,
    )
    assert musicality_audio._match_phrase_beats_k4(
        bi_tie, c5, bj_tie, c5, beat_tol=0.2
    ) == pytest.approx(1.0)


def test_musicality_audio_ffmpeg_and_cache_error_branches(
    tmp_path: pathlib.Path,
) -> None:
    import os
    import shutil
    import subprocess
    from unittest import mock

    fake_m4a = tmp_path / "song.m4a"
    fake_m4a.write_bytes(b"fake")
    sr = 22050
    pcm_f32 = (
        0.3 * np.sin(2.0 * np.pi * 440.0 * np.arange(sr, dtype=np.float32) / float(sr))
    ).astype("<f4")

    # 1) ffmpeg missing -> None; SubprocessError -> None; non-zero exit -> None; valid stdout -> ok.
    with mock.patch.object(shutil, "which", return_value=None, autospec=True):
        assert musicality_audio._load_mono_audio(fake_m4a, sr) is None
    with (
        mock.patch.object(
            shutil, "which", return_value="/usr/bin/ffmpeg", autospec=True
        ),
        mock.patch.object(
            subprocess,
            "run",
            side_effect=subprocess.SubprocessError("boom"),
            autospec=True,
        ),
    ):
        assert musicality_audio._load_mono_audio(fake_m4a, sr) is None
    with (
        mock.patch.object(
            shutil, "which", return_value="/usr/bin/ffmpeg", autospec=True
        ),
        mock.patch.object(
            subprocess,
            "run",
            return_value=subprocess.CompletedProcess([], 1, stdout=b"", stderr=b""),
            autospec=True,
        ),
    ):
        assert musicality_audio._load_mono_audio(fake_m4a, sr) is None
    with (
        mock.patch.object(
            shutil, "which", return_value="/usr/bin/ffmpeg", autospec=True
        ),
        mock.patch.object(
            subprocess,
            "run",
            return_value=subprocess.CompletedProcess(
                [], 0, stdout=pcm_f32.tobytes(), stderr=b""
            ),
            autospec=True,
        ),
    ):
        loaded = musicality_audio._load_mono_audio(fake_m4a, sr)
        assert loaded is not None and loaded[0].size == sr and loaded[1] == sr

    # 2) Cache path OSError, invalid npz meta shape, and os.fdopen OSError cleanup.
    assert (
        musicality_audio._musicality_audio_cache_path(
            tmp_path / "missing.wav", tmp_path / "cache", sr=sr, hop_length=220
        )
        is None
    )
    bad_meta_npz = tmp_path / "bad_meta.npz"
    np.savez(
        bad_meta_npz,
        chroma=np.zeros((12, 4), dtype=np.float32),
        onset_z=np.zeros(4, dtype=np.float32),
        rms_db=np.zeros(4, dtype=np.float32),
        meta=np.asarray([11025, 220], dtype=np.int64),
    )
    assert (
        musicality_audio._load_cached_musicality_audio(
            bad_meta_npz, sr=sr, hop_length=220
        )
        is None
    )
    dummy_feats = musicality_audio.MusicalityAudioFeatures(
        chroma=np.zeros((12, 4), dtype=np.float32),
        onset_z=np.zeros(4, dtype=np.float32),
        rms_db=np.zeros(4, dtype=np.float32),
        sr=sr,
        hop_length=220,
    )
    target_npz = tmp_path / "fd_fail" / "x.npz"
    with mock.patch.object(
        os, "fdopen", side_effect=OSError("fdopen failed"), autospec=True
    ):
        musicality_audio._save_cached_musicality_audio(target_npz, dummy_feats)
    assert not target_npz.exists()
    assert not list((tmp_path / "fd_fail").glob("*.tmp.npz"))

    # extract_audio_features_for_musicality gracefully handles unresolvable cache path.
    wav_ok = _write_wav(tmp_path / "ok.wav", pcm_f32, sr=sr)
    with mock.patch.object(
        pathlib.Path,
        "resolve",
        side_effect=OSError("resolve failed"),
        autospec=True,
    ):
        res_nocache = musicality_audio.extract_audio_features_for_musicality(
            wav_ok, sr=sr, hop_length=220, cache_dir=tmp_path / "c2"
        )
    assert res_nocache is not None
