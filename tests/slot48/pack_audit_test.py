from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest
import soundfile as sf

from stepcovnet.dataset_prep import (
    constants as prep_constants,
)
from stepcovnet.dataset_prep import (
    models,
    training_index,
)
from stepcovnet.slot48 import pack_audit


def _write_test_wav(
    path: pathlib.Path,
    *,
    sr: int = 44100,
    duration_sec: float = 6.0,
    beat_offset_sec: float = 0.0,
    include_hf_15khz: bool = True,
    tone_hz: float = 2000.0,
) -> None:
    t = np.arange(int(sr * duration_sec), dtype=np.float32) / float(sr)
    # 120 BPM clicks (every 0.5s) shifted by beat_offset_sec.
    y = np.zeros_like(t)
    for k in range(int(duration_sec * 2)):
        t_click = k * 0.5 + beat_offset_sec
        idx = int(round(t_click * sr))
        if 0 <= idx < y.size - 200:
            env = np.exp(-np.arange(200, dtype=np.float32) / 35.0)
            y[idx : idx + 200] += (
                0.5
                * env
                * np.sin(
                    2.0 * np.pi * tone_hz * np.arange(200, dtype=np.float32) / float(sr)
                )
            )
    if include_hf_15khz:
        y += 0.15 * np.sin(2.0 * np.pi * 15000.0 * t)
    y += 0.15 * np.sin(2.0 * np.pi * tone_hz * t)
    sf.write(str(path), y.astype(np.float32), sr)


def _write_prepared_song(
    root: pathlib.Path,
    bundle: str,
    song_id: str,
    *,
    title: str,
    artist: str = "Artist",
    beat_offset_sec: float = 0.0,
    include_hf_15khz: bool = True,
    meter: int = 9,
    tone_hz: float = 2000.0,
) -> training_index.TrainingIndexEntry:
    sdir = root / bundle / song_id
    sdir.mkdir(parents=True, exist_ok=True)
    audio_p = sdir / f"{song_id}.wav"
    _write_test_wav(
        audio_p,
        beat_offset_sec=beat_offset_sec,
        include_hf_15khz=include_hf_15khz,
        tone_hz=tone_hz,
    )
    times = [0.5 * k for k in range(1, 11)]
    pack = models.ParsedSongPack(
        schema_version=prep_constants.SCHEMA_VERSION,
        normalized_bundle=bundle,
        normalized_id=song_id,
        source_pack_relpath=f"{bundle}/{song_id}",
        source_simfile=f"{song_id}.sm",
        metadata=models.SimfileMetadata(
            title=title,
            artist=artist,
            subtitle="",
            music_filename=audio_p.name,
            offset_sec=0.0,
            initial_bpm=120.0,
            bpm_segments=[models.BpmSegment(0.0, 120.0)],
            selectable=True,
            timing_segments=[models.TimingSegment(0.0, 0.0, 120.0)],
        ),
        charts=[
            models.ParsedChart(
                summary=models.ChartSummary(
                    stepstype="dance-single",
                    difficulty="hard",
                    difficulty_kind="standard",
                    meter=meter,
                    chart_name="",
                    credit="",
                    num_steps=len(times),
                ),
                times_sec=times,
                arrow_rows=["1000"] * len(times),
                column_codes=[64] * len(times),
            )
        ],
        default_chart_index=0,
        available_charts=[],
        audio_filename=audio_p.name,
        audio_source="music_tag",
        audio_resolved_relpath=audio_p.name,
        warnings=[],
    )
    models.chart_json_path(root, bundle, song_id).write_text(
        json.dumps(pack.as_dict()), encoding="utf-8"
    )
    return training_index.TrainingIndexEntry(
        split="train",
        normalized_bundle=bundle,
        normalized_id=song_id,
        chart_index=0,
        output_relpath=f"{bundle}/{song_id}",
        difficulty="hard",
        meter=meter,
        num_steps=len(times),
        audio_relpath=f"{bundle}/{song_id}/{audio_p.name}",
        chart_relpath=f"{bundle}/{song_id}/{song_id}.chart.json",
    )


def test_audio_bandwidth_gate_rejects_lowpassed_audio(tmp_path: pathlib.Path) -> None:
    full_p = tmp_path / "full.wav"
    lowp_p = tmp_path / "lowpassed.wav"
    _write_test_wav(full_p, sr=44100, include_hf_15khz=True)
    _write_test_wav(lowp_p, sr=44100, include_hf_15khz=False)

    sr_f, db_f, ok_f = pack_audit.audit_audio_bandwidth(full_p)
    sr_l, db_l, ok_l = pack_audit.audit_audio_bandwidth(lowp_p)
    assert sr_f == 44100 and ok_f and db_f > -20.0
    assert sr_l == 44100 and not ok_l and db_l < -48.0


def test_pack_audit_detects_itg2_shift_and_protected_overlap(
    tmp_path: pathlib.Path,
) -> None:
    prot_root = tmp_path / "protected"
    _write_prepared_song(prot_root, "allpad", "known_hit", title="Known Hit Song")

    cand_root = tmp_path / "candidate"
    entries = [
        # 3 clean ITG2 (-9ms -> audio clicks arrive +9ms after GT beat) songs
        _write_prepared_song(
            cand_root,
            "itg_pack",
            "track_1",
            title="Track One",
            beat_offset_sec=0.009,
            tone_hz=1850.0,
        ),
        _write_prepared_song(
            cand_root,
            "itg_pack",
            "track_2",
            title="Track Two",
            beat_offset_sec=0.009,
            tone_hz=2050.0,
        ),
        _write_prepared_song(
            cand_root,
            "itg_pack",
            "track_3",
            title="Track Three",
            beat_offset_sec=0.009,
            tone_hz=2250.0,
        ),
        # 1 overlap song with protected corpus -> must be rejected
        _write_prepared_song(
            cand_root,
            "itg_pack",
            "dup_hit",
            title="Known Hit Song",
            beat_offset_sec=0.009,
        ),
        # 1 low-bandwidth song -> must be rejected
        _write_prepared_song(
            cand_root,
            "itg_pack",
            "low_bw",
            title="Muddy MP3",
            beat_offset_sec=0.009,
            include_hf_15khz=False,
        ),
    ]
    idx = training_index.TrainingIndex(
        schema_version=prep_constants.SCHEMA_VERSION,
        output_dir=str(cand_root),
        split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
        split_seed=42,
        val_fraction=0.0,
        created_at="2026-12-14T00:00:00Z",
        counts=training_index.counts_from_entries(entries),
        entries=entries,
    )
    training_index.save_training_index(idx, cand_root / "training_index.json")

    clean_idx_path = cand_root / "training_index_clean.json"
    pack_stats, song_results = pack_audit.audit_prepared_corpus_packs(
        cand_root,
        protected_roots=[prot_root],
        apply_sync_shift=True,
        output_clean_index=clean_idx_path,
    )
    assert len(pack_stats) == 1
    ps = pack_stats[0]
    assert ps.sync_classification == "itg2_minus9ms"
    assert ps.shifted_to_null is True
    assert ps.n_songs_kept == 3
    assert ps.n_songs_rejected == 2

    by_id = {r.song_id: r for r in song_results}
    assert "protected_overlap" in by_id["dup_hit"].rejected_reasons
    assert "low_bandwidth_audio" in by_id["low_bw"].rejected_reasons

    # Verify +0.009s conversion was applied cleanly to kept track_1.
    shifted_raw = json.loads(
        models.chart_json_path(cand_root, "itg_pack", "track_1").read_text(
            encoding="utf-8"
        )
    )
    assert shifted_raw["metadata"]["offset_sec"] == pytest.approx(-0.009)
    assert shifted_raw["metadata"]["timing_segments"][0][
        "start_time_sec"
    ] == pytest.approx(0.009)
    assert shifted_raw["charts"][0]["times_sec"][0] == pytest.approx(0.509)
    clean_loaded = training_index.load_training_index(clean_idx_path)
    assert len(clean_loaded.entries) == 3


def test_collect_protected_song_keys_file_ref_dedupe_and_empty_title(
    tmp_path: pathlib.Path,
) -> None:
    prot_root = tmp_path / "prot"
    e1 = _write_prepared_song(
        prot_root, "pack", "untitled_a", title="", artist="Konami"
    )
    e2 = _write_prepared_song(
        prot_root,
        "pack",
        "other_song",
        title="Other Song",
        artist="ArtistB",
        tone_hz=2200.0,
    )
    # Multi-chart entries for the same song should be deduped and explicit index path respected.
    e1_dup = training_index.TrainingIndexEntry(
        split="train",
        normalized_bundle=e1.normalized_bundle,
        normalized_id=e1.normalized_id,
        chart_index=1,
        output_relpath=e1.output_relpath,
        difficulty="challenge",
        meter=12,
        num_steps=10,
        audio_relpath=e1.audio_relpath,
        chart_relpath=e1.chart_relpath,
    )
    custom_idx_dir = tmp_path / "manifests"
    custom_idx_dir.mkdir()
    custom_idx_path = custom_idx_dir / "custom_protected.json"
    idx = training_index.TrainingIndex(
        schema_version=prep_constants.SCHEMA_VERSION,
        output_dir=str(prot_root),
        split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
        split_seed=42,
        val_fraction=0.0,
        created_at="2026-12-14T00:00:00Z",
        counts=training_index.counts_from_entries([e1, e1_dup, e2]),
        entries=[e1, e1_dup, e2],
    )
    training_index.save_training_index(idx, custom_idx_path)

    paths = pack_audit._iter_protected_chart_paths(custom_idx_path)
    assert len(paths) == 2
    ids, titles, hashes = pack_audit.collect_protected_song_keys([custom_idx_path])
    assert "untitled_a" in ids
    assert "other_song" in ids
    assert "othersong" in titles
    # Empty title must NOT register "konami::" and cause false collisions on other untitled songs.
    assert "konami::" not in titles
    assert len(hashes) == 2


def test_pack_audit_remaining_branches_and_edge_cases(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import soundfile as _sf

    # Missing protected root skipped; corrupt index falls back to rglob; corrupt/non-dict JSON skipped.
    bad_root = tmp_path / "bad_prot"
    bad_root.mkdir()
    (bad_root / "training_index.json").write_text("{bad", encoding="utf-8")
    (bad_root / "corrupt.chart.json").write_text("{bad", encoding="utf-8")
    (bad_root / "list.chart.json").write_text("[]", encoding="utf-8")
    ok_song = bad_root / "ok"
    ok_song.mkdir()
    (ok_song / "a.chart.json").write_text(
        json.dumps(
            {
                "normalized_id": "x",
                "metadata": {"title": "ab", "artist": "cdefgh"},
                "audio_filename": "missing.wav",
            }
        ),
        encoding="utf-8",
    )
    (ok_song / "b.chart.json").write_text(
        json.dumps(
            {
                "normalized_id": "",
                "metadata": "not_dict",
                "audio_filename": "",
            }
        ),
        encoding="utf-8",
    )
    # Small and large files trigger both _file_sha256 branches.
    small_p = ok_song / "small.bin"
    small_p.write_bytes(b"tiny")
    assert len(pack_audit._file_sha256(small_p)) == 64
    big_p = ok_song / "big.bin"
    big_p.write_bytes(b"x" * (65536 * 2 + 10))
    assert len(pack_audit._file_sha256(big_p)) == 64

    # _iter_protected_chart_paths falls back to rglob when manifest entries have empty chart_relpath.
    empty_rel_idx = tmp_path / "empty_rel" / "training_index.json"
    empty_rel_idx.parent.mkdir()
    e_empty_rel = training_index.TrainingIndexEntry(
        split="train",
        normalized_bundle="b",
        normalized_id="s",
        chart_index=0,
        output_relpath="b/s",
        difficulty="hard",
        meter=8,
        num_steps=1,
        audio_relpath="b/s/s.ogg",
        chart_relpath="",
    )
    training_index.save_training_index(
        training_index.TrainingIndex(
            schema_version=prep_constants.SCHEMA_VERSION,
            output_dir=str(empty_rel_idx.parent),
            split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
            split_seed=1,
            val_fraction=0.0,
            created_at="2026-12-14T00:00:00Z",
            counts=training_index.counts_from_entries([e_empty_rel]),
            entries=[e_empty_rel],
        ),
        empty_rel_idx,
    )
    assert pack_audit._iter_protected_chart_paths(empty_rel_idx) == []

    ids, titles, hashes = pack_audit.collect_protected_song_keys(
        [tmp_path / "does_not_exist", bad_root]
    )
    assert "x" in ids
    assert "cdefgh::ab" in titles
    assert hashes == set()

    # Bandwidth error paths: unreadable file, too short, low sample rate, silent mid band, missing HF band.
    unreadable = tmp_path / "unreadable.wav"
    unreadable.write_bytes(b"not audio")
    orig_load = pack_audit.librosa.load
    monkeypatch.setattr(
        pack_audit.librosa,
        "load",
        lambda *_a, **_k: (_ for _ in ()).throw(OSError("decode error")),
    )
    assert pack_audit.audit_audio_bandwidth(unreadable)[2] is False
    monkeypatch.setattr(pack_audit.librosa, "load", orig_load)
    short_p = tmp_path / "short.wav"
    _sf.write(str(short_p), np.zeros(512, dtype=np.float32), 44100)
    assert pack_audit.audit_audio_bandwidth(short_p)[2] is False
    silent_p = tmp_path / "silent.wav"
    _sf.write(str(silent_p), np.zeros(4410, dtype=np.float32), 44100)
    assert pack_audit.audit_audio_bandwidth(silent_p)[2] is False
    lowsr_p = tmp_path / "lowsr.wav"
    _sf.write(str(lowsr_p), np.ones(4096, dtype=np.float32) * 0.1, 16000)
    assert pack_audit.audit_audio_bandwidth(lowsr_p)[2] is False
    # Missing HF band when fft_frequencies doesn't reach 14 kHz.
    orig_freqs = pack_audit.librosa.fft_frequencies
    monkeypatch.setattr(
        pack_audit.librosa,
        "fft_frequencies",
        lambda **_k: np.linspace(0.0, 8000.0, 1025),
    )
    good_tmp = tmp_path / "good_tmp.wav"
    _write_test_wav(good_tmp, sr=44100, duration_sec=1.0, include_hf_15khz=True)
    assert pack_audit.audit_audio_bandwidth(good_tmp)[2] is False
    monkeypatch.setattr(pack_audit.librosa, "fft_frequencies", orig_freqs)

    # audit_audio_bandwidth when sf.info fails but librosa.load succeeds.
    good_p = tmp_path / "good.wav"
    _write_test_wav(good_p, sr=44100, duration_sec=2.0, include_hf_15khz=True)
    orig_info = pack_audit.sf.info
    monkeypatch.setattr(
        pack_audit.sf,
        "info",
        lambda _p: (_ for _ in ()).throw(RuntimeError("no info")),
    )
    sr_fb, _db_fb, ok_fb = pack_audit.audit_audio_bandwidth(good_p)
    assert sr_fb == 44100 and ok_fb is True
    monkeypatch.setattr(pack_audit.sf, "info", orig_info)

    # estimate_song_flux_peak_ms edge cases: empty/bad bpm, short max_time, <8 beats, short feats, zero flux, flat peak.
    def _dummy_pack(times: list[float], bpm: float = 120.0) -> models.ParsedSongPack:
        return models.ParsedSongPack(
            schema_version=prep_constants.SCHEMA_VERSION,
            normalized_bundle="b",
            normalized_id="s",
            source_pack_relpath="b/s",
            source_simfile="s.sm",
            metadata=models.SimfileMetadata(
                title="T",
                artist="A",
                subtitle="",
                music_filename="s.wav",
                offset_sec=0.0,
                initial_bpm=bpm,
                bpm_segments=[models.BpmSegment(0.0, bpm)],
                selectable=True,
                timing_segments=[models.TimingSegment(0.0, 0.0, bpm)]
                if bpm > 0
                else [],
            ),
            charts=[
                models.ParsedChart(
                    summary=models.ChartSummary(
                        "dance-single", "hard", "standard", 8, "", "", len(times)
                    ),
                    times_sec=times,
                    arrow_rows=["1000"] * len(times),
                    column_codes=[64] * len(times),
                ),
                models.ParsedChart(
                    summary=models.ChartSummary(
                        "dance-single", "easy", "standard", 3, "", "", 0
                    ),
                    times_sec=[],
                    arrow_rows=[],
                    column_codes=[],
                ),
            ],
            default_chart_index=0,
            available_charts=[],
            audio_filename="s.wav",
            audio_source="music_tag",
            audio_resolved_relpath="s.wav",
            warnings=[],
        )

    assert (
        pack_audit.estimate_song_flux_peak_ms(good_p, _dummy_pack([1.0], bpm=0.0))
        is None
    )
    assert pack_audit.estimate_song_flux_peak_ms(good_p, _dummy_pack([1.0])) is None
    assert pack_audit.estimate_song_flux_peak_ms(good_p, _dummy_pack([3.0])) is None

    monkeypatch.setattr(
        pack_audit.spectral48,
        "extract_spectral48_frame_features",
        lambda *_a, **_k: (np.zeros((4, 32), dtype=np.float32), np.arange(4) * 0.01),
    )
    assert pack_audit.estimate_song_flux_peak_ms(good_p, _dummy_pack([5.0])) is None

    # Peak at edge (peak_i == 0) skips quadratic interpolation; near-flat peak hits abs(denom) <= 1e-12.
    t_frames = np.arange(2000, dtype=np.float64) * (64.0 / 22050.0)
    monkeypatch.setattr(
        pack_audit.spectral48,
        "extract_spectral48_frame_features",
        lambda *_a, **_k: (np.ones((2000, 32), dtype=np.float32), t_frames),
    )
    assert pack_audit.estimate_song_flux_peak_ms(good_p, _dummy_pack([5.0])) is not None
    tiny_peak = np.zeros((2000, 32), dtype=np.float64)
    for b_idx in range(1, 10):
        c = int(np.searchsorted(t_frames, b_idx * 0.5))
        tiny_peak[c - 1, 8] = 1.0 - 1e-13
        tiny_peak[c, 8] = 1.0
        tiny_peak[c + 1, 8] = 1.0
    monkeypatch.setattr(
        pack_audit.spectral48,
        "extract_spectral48_frame_features",
        lambda *_a, **_k: (tiny_peak, t_frames),
    )
    assert pack_audit.estimate_song_flux_peak_ms(good_p, _dummy_pack([5.0])) is not None

    monkeypatch.setattr(
        pack_audit.spectral48,
        "extract_spectral48_frame_features",
        lambda *_a, **_k: (np.zeros((2000, 32), dtype=np.float32), t_frames),
    )
    assert pack_audit.estimate_song_flux_peak_ms(good_p, _dummy_pack([5.0])) is None

    # Missing training_index.json raises ValueError.
    with pytest.raises(ValueError, match="training_index.json"):
        pack_audit.audit_prepared_corpus_packs(tmp_path / "no_idx")

    # apply_itg2_to_null_shift_pack with chart-level timing segments.
    shift_p = tmp_path / "shift.chart.json"
    sp = _dummy_pack([1.0])
    sp.charts[0].timing_segments = [models.TimingSegment(0.0, 0.0, 120.0)]
    shift_p.write_text(json.dumps(sp.as_dict()), encoding="utf-8")
    pack_audit.apply_itg2_to_null_shift_pack(shift_p, shift_sec=0.01)
    assert json.loads(shift_p.read_text(encoding="utf-8"))["charts"][0][
        "timing_segments"
    ][0]["start_time_sec"] == pytest.approx(0.01)

    # audit_prepared_corpus_packs: missing files, internal_duplicate, no_valid_charts,
    # extreme_single_meter, null_0ms, drifting_or_misaligned.
    cdir = tmp_path / "corpus"
    e_miss = training_index.TrainingIndexEntry(
        split="train",
        normalized_bundle="null_b",
        normalized_id="missing_s",
        chart_index=0,
        output_relpath="null_b/missing_s",
        difficulty="hard",
        meter=8,
        num_steps=1,
        audio_relpath="null_b/missing_s/missing_s.wav",
        chart_relpath="null_b/missing_s/missing_s.chart.json",
    )
    e_dup1 = _write_prepared_song(
        cdir, "null_b", "dup_one", title="Duplicate Title", meter=8
    )
    e_dup2 = _write_prepared_song(
        cdir, "null_b", "dup_two", title="Duplicate Title", meter=8
    )
    e_ext = _write_prepared_song(
        cdir, "null_b", "extreme_s", title="Extreme Chart", meter=20
    )
    e_empty = _write_prepared_song(
        cdir, "null_b", "empty_s", title="Empty Chart", meter=8
    )
    empty_cp = models.chart_json_path(cdir, "null_b", "empty_s")
    raw_empty = json.loads(empty_cp.read_text(encoding="utf-8"))
    raw_empty["charts"][0]["summary"]["num_steps"] = 0
    empty_cp.write_text(json.dumps(raw_empty), encoding="utf-8")

    # Separate drifting bundle with 3 songs having extreme flux peaks.
    d1 = _write_prepared_song(cdir, "drift_b", "d1", title="Drift One", tone_hz=1700.0)
    d2 = _write_prepared_song(cdir, "drift_b", "d2", title="Drift Two", tone_hz=1900.0)
    d3 = _write_prepared_song(
        cdir, "drift_b", "d3", title="Drift Three", tone_hz=2100.0
    )
    n1 = _write_prepared_song(cdir, "null_b", "n1", title="Hi", tone_hz=2300.0)
    n2 = _write_prepared_song(cdir, "null_b", "n2", title="Null Two", tone_hz=2500.0)
    n_short = _write_prepared_song(cdir, "tiny_b", "t1", title="Tiny", tone_hz=2700.0)
    i1 = _write_prepared_song(cdir, "itg_nos", "i1", title="Itg One", tone_hz=2900.0)
    i2 = _write_prepared_song(cdir, "itg_nos", "i2", title="Itg Two", tone_hz=3100.0)
    i3 = _write_prepared_song(cdir, "itg_nos", "i3", title="Itg Three", tone_hz=3300.0)

    entries = [
        e_miss,
        e_dup1,
        e_dup2,
        e_ext,
        e_empty,
        d1,
        d2,
        d3,
        n1,
        n2,
        n_short,
        i1,
        i2,
        i3,
    ]
    idx = training_index.TrainingIndex(
        schema_version=prep_constants.SCHEMA_VERSION,
        output_dir=str(cdir),
        split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
        split_seed=1,
        val_fraction=0.0,
        created_at="2026-12-14T00:00:00Z",
        counts=training_index.counts_from_entries(entries),
        entries=entries,
    )
    training_index.save_training_index(idx, cdir / "training_index.json")

    def _fake_flux(audio_p: pathlib.Path, _pack: models.ParsedSongPack) -> float | None:
        s = str(audio_p)
        if "drift_b" in s:
            return 30.0
        if "itg_nos" in s:
            return 9.0
        if "tiny_b" in s:
            return None
        return 0.5

    monkeypatch.setattr(pack_audit, "estimate_song_flux_peak_ms", _fake_flux)
    pstats, sres = pack_audit.audit_prepared_corpus_packs(cdir, apply_sync_shift=False)
    by_b = {p.bundle: p for p in pstats}
    assert by_b["null_b"].sync_classification == "null_0ms"
    assert by_b["drift_b"].sync_classification == "drifting_or_misaligned"
    assert by_b["tiny_b"].sync_classification == "insufficient_data"
    assert by_b["itg_nos"].sync_classification == "itg2_minus9ms"
    assert by_b["itg_nos"].shifted_to_null is False
    assert by_b["drift_b"].n_songs_kept == 0
    by_id = {r.song_id: r for r in sres}
    assert "missing_files" in by_id["missing_s"].rejected_reasons
    assert "internal_duplicate" in by_id["dup_two"].rejected_reasons
    assert "extreme_single_meter" in by_id["extreme_s"].rejected_reasons
    assert "no_valid_charts" in by_id["empty_s"].rejected_reasons
