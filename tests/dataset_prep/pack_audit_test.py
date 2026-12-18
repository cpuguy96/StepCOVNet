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
    pack_audit,
    training_index,
)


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
