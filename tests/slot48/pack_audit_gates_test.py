from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest
import soundfile as sf

from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.dataset_prep import models, training_index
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
    y = np.zeros_like(t)
    for k in range(int(duration_sec * 2)):
        idx = int(round((k * 0.5 + beat_offset_sec) * sr))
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


def test_pack_audit_ergonomics_song_sync_outlier_and_single_diff_cap(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cdir = tmp_path / "v2_corpus"
    entries: list[training_index.TrainingIndexEntry] = []

    for i in range(3):
        e = _write_prepared_song(
            cdir,
            "pack_ok",
            f"multi_{i}",
            title=f"Multi Song {i}",
            meter=8,
            tone_hz=1700.0 + 150.0 * i,
        )
        cp = models.chart_json_path(cdir, "pack_ok", f"multi_{i}")
        raw = json.loads(cp.read_text(encoding="utf-8"))
        ch2 = json.loads(json.dumps(raw["charts"][0]))
        ch2["summary"]["difficulty"] = "challenge"
        ch2["summary"]["meter"] = 11
        raw["charts"].append(ch2)
        cp.write_text(json.dumps(raw), encoding="utf-8")
        entries.append(e)
        entries.append(
            training_index.TrainingIndexEntry(
                split="train",
                normalized_bundle="pack_ok",
                normalized_id=f"multi_{i}",
                chart_index=1,
                output_relpath=e.output_relpath,
                difficulty="challenge",
                meter=11,
                num_steps=e.num_steps,
                audio_relpath=e.audio_relpath,
                chart_relpath=e.chart_relpath,
            )
        )

    entries.append(
        _write_prepared_song(
            cdir, "pack_ok", "single_a", title="Single Alpha", tone_hz=2300.0
        )
    )
    entries.append(
        _write_prepared_song(
            cdir, "pack_ok", "single_b", title="Single Beta", tone_hz=2450.0
        )
    )
    entries.append(
        _write_prepared_song(
            cdir, "pack_ok", "outlier_sync", title="Sync Outlier", tone_hz=2600.0
        )
    )
    e_kb = _write_prepared_song(
        cdir, "pack_ok", "kb_hands", title="Keyboard Hands", tone_hz=2750.0
    )
    kb_cp = models.chart_json_path(cdir, "pack_ok", "kb_hands")
    raw_kb = json.loads(kb_cp.read_text(encoding="utf-8"))
    raw_kb["charts"][0]["arrow_rows"] = ["1111"] * 10
    kb_cp.write_text(json.dumps(raw_kb), encoding="utf-8")
    entries.append(e_kb)

    e_emp = _write_prepared_song(
        cdir, "pack_ok", "empty_noerg", title="Empty NoErg", tone_hz=2900.0
    )
    emp_cp = models.chart_json_path(cdir, "pack_ok", "empty_noerg")
    raw_emp = json.loads(emp_cp.read_text(encoding="utf-8"))
    raw_emp["charts"][0]["summary"]["num_steps"] = 0
    emp_cp.write_text(json.dumps(raw_emp), encoding="utf-8")
    entries.append(e_emp)
    entries.append(
        _write_prepared_song(
            cdir,
            "pack_ok",
            "ext_noerg",
            title="Extreme NoErg",
            meter=20,
            tone_hz=3050.0,
        )
    )

    idx = training_index.TrainingIndex(
        schema_version=prep_constants.SCHEMA_VERSION,
        output_dir=str(cdir),
        split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
        split_seed=7,
        val_fraction=0.0,
        created_at="2026-12-28T00:00:00Z",
        counts=training_index.counts_from_entries(entries),
        entries=entries,
    )
    training_index.save_training_index(idx, cdir / "training_index.json")

    def _fake_flux(audio_p: pathlib.Path, _pack: models.ParsedSongPack) -> float:
        return 25.0 if "outlier_sync" in str(audio_p) else 0.0

    monkeypatch.setattr(pack_audit, "estimate_song_flux_peak_ms", _fake_flux)

    clean_out = cdir / "training_index_clean.json"
    pstats, sres = pack_audit.audit_prepared_corpus_packs(
        cdir,
        max_song_sync_outlier_ms=15.0,
        max_single_diff_share=0.25,
        output_clean_index=clean_out,
    )
    by_id = {r.song_id: r for r in sres}
    assert "keyboard_hands" in by_id["kb_hands"].rejected_reasons
    assert "song_sync_outlier" in by_id["outlier_sync"].rejected_reasons
    capped = [
        sid
        for sid in ("single_a", "single_b")
        if "single_diff_cap_exceeded" in by_id[sid].rejected_reasons
    ]
    kept_singles = [
        sid for sid in ("single_a", "single_b") if by_id[sid].rejected_reasons == ()
    ]
    assert len(capped) == 1 and len(kept_singles) == 1
    assert pstats[0].n_songs_kept == 4
    clean_idx = training_index.load_training_index(clean_out)
    assert {e.normalized_id for e in clean_idx.entries} == {
        "multi_0",
        "multi_1",
        "multi_2",
        kept_singles[0],
    }

    _, sres_off = pack_audit.audit_prepared_corpus_packs(
        cdir,
        enforce_pad_ergonomics=False,
        max_song_sync_outlier_ms=0.0,
    )
    by_id_off = {r.song_id: r for r in sres_off}
    assert by_id_off["kb_hands"].rejected_reasons == ()
    assert by_id_off["outlier_sync"].rejected_reasons == ()
    assert "no_valid_charts" in by_id_off["empty_noerg"].rejected_reasons
    assert "extreme_single_meter" in by_id_off["ext_noerg"].rejected_reasons


def test_pack_audit_phase_isolation_edit_charts_and_no_overflow_shift(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cdir = tmp_path / "cand_phases"
    entries: list[training_index.TrainingIndexEntry] = []

    for i, (sid, title) in enumerate(
        [
            ("a_shared", "Shared Clean Track"),
            ("a_two", "Drift Song Two"),
            ("a_three", "Drift Song Three"),
        ]
    ):
        entries.append(
            _write_prepared_song(
                cdir,
                "a_drift",
                sid,
                title=title,
                artist="SharedArt",
                tone_hz=1600.0 + 100.0 * i,
            )
        )

    e_b_shared = _write_prepared_song(
        cdir,
        "b_itg",
        "b_shared",
        title="Shared Clean Track",
        artist="SharedArt",
        tone_hz=2000.0,
    )
    cp_bs = models.chart_json_path(cdir, "b_itg", "b_shared")
    raw_bs = json.loads(cp_bs.read_text(encoding="utf-8"))
    ch_ed = json.loads(json.dumps(raw_bs["charts"][0]))
    ch_ed["summary"]["difficulty"] = "edit"
    raw_bs["charts"].append(ch_ed)
    cp_bs.write_text(json.dumps(raw_bs), encoding="utf-8")
    entries.append(e_b_shared)
    entries.append(
        training_index.TrainingIndexEntry(
            split="train",
            normalized_bundle="b_itg",
            normalized_id="b_shared",
            chart_index=1,
            output_relpath=e_b_shared.output_relpath,
            difficulty="edit",
            meter=9,
            num_steps=10,
            audio_relpath=e_b_shared.audio_relpath,
            chart_relpath=e_b_shared.chart_relpath,
        )
    )

    for i in range(2):
        e_m = _write_prepared_song(
            cdir,
            "b_itg",
            f"b_multi_{i}",
            title=f"Multi Clean {i}",
            artist="",
            tone_hz=2200.0 + 150.0 * i,
        )
        cp_m = models.chart_json_path(cdir, "b_itg", f"b_multi_{i}")
        raw_m = json.loads(cp_m.read_text(encoding="utf-8"))
        ch2 = json.loads(json.dumps(raw_m["charts"][0]))
        ch2["summary"]["difficulty"] = "challenge"
        raw_m["charts"].append(ch2)
        cp_m.write_text(json.dumps(raw_m), encoding="utf-8")
        entries.append(e_m)
        entries.append(
            training_index.TrainingIndexEntry(
                split="train",
                normalized_bundle="b_itg",
                normalized_id=f"b_multi_{i}",
                chart_index=1,
                output_relpath=e_m.output_relpath,
                difficulty="challenge",
                meter=9,
                num_steps=10,
                audio_relpath=e_m.audio_relpath,
                chart_relpath=e_m.chart_relpath,
            )
        )

    entries.append(
        _write_prepared_song(
            cdir,
            "b_itg",
            "b_multi_dup",
            title="Multi Clean 0",
            artist="",
            tone_hz=2600.0,
        )
    )
    entries.append(
        _write_prepared_song(
            cdir, "b_itg", "b_short_noart", title="Yo", artist="", tone_hz=2700.0
        )
    )
    entries.append(
        _write_prepared_song(
            cdir,
            "b_itg",
            "b_bad_bw",
            title="Bad BW Polluter",
            include_hf_15khz=False,
            tone_hz=2800.0,
        )
    )
    entries.append(
        training_index.TrainingIndexEntry(
            split="train",
            normalized_bundle="b_itg",
            normalized_id="no_relpath_miss",
            chart_index=0,
            output_relpath="b_itg/no_relpath_miss",
            difficulty="hard",
            meter=8,
            num_steps=1,
            audio_relpath="b_itg/no_relpath_miss/no_relpath_miss.wav",
            chart_relpath="",
        )
    )

    idx = training_index.TrainingIndex(
        schema_version=prep_constants.SCHEMA_VERSION,
        output_dir=str(cdir),
        split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
        split_seed=1,
        val_fraction=0.0,
        created_at="2026-12-28T00:00:00Z",
        counts=training_index.counts_from_entries(entries),
        entries=entries,
    )
    training_index.save_training_index(idx, cdir / "training_index.json")

    def _fake_flux(audio_p: pathlib.Path, _pack: models.ParsedSongPack) -> float:
        s = str(audio_p)
        if "a_drift" in s:
            return 30.0
        if "b_bad_bw" in s:
            return 90.0
        return 9.0

    monkeypatch.setattr(pack_audit, "estimate_song_flux_peak_ms", _fake_flux)

    clean_out = cdir / "clean.json"
    pstats, sres = pack_audit.audit_prepared_corpus_packs(
        cdir,
        max_single_diff_share=0.0,
        apply_sync_shift=True,
        output_clean_index=clean_out,
    )
    by_b = {p.bundle: p for p in pstats}
    by_id = {r.song_id: r for r in sres}

    assert by_b["a_drift"].sync_classification == "drifting_or_misaligned"
    assert "pack_drifting_sync" in by_id["a_shared"].rejected_reasons
    assert by_b["b_itg"].sync_classification == "itg2_minus9ms"
    assert by_b["b_itg"].shifted_to_null is True
    assert by_id["b_bad_bw"].flux_peak_ms is None
    assert "internal_duplicate" not in by_id["b_shared"].rejected_reasons
    assert by_id["b_shared"].n_charts == 1
    assert "single_diff_cap_exceeded" in by_id["b_shared"].rejected_reasons
    assert json.loads(cp_bs.read_text(encoding="utf-8"))["metadata"][
        "offset_sec"
    ] == pytest.approx(0.0)
    assert json.loads(
        models.chart_json_path(cdir, "b_itg", "b_multi_0").read_text(encoding="utf-8")
    )["metadata"]["offset_sec"] == pytest.approx(-0.009)
    assert "internal_duplicate" in by_id["b_multi_dup"].rejected_reasons


def test_pack_audit_corrupt_chart_strict_protected_empty_clean_and_real_flux(
    tmp_path: pathlib.Path,
) -> None:
    # 1. Real unmocked estimate_song_flux_peak_ms accuracy (eliminated -1.45 ms bias)
    flux_root = tmp_path / "flux_acc"
    _write_prepared_song(
        flux_root, "p_null", "s_null", title="Null Zero", beat_offset_sec=0.0
    )
    _write_prepared_song(
        flux_root, "p_itg2", "s_itg2", title="ITG2 Nine", beat_offset_sec=0.009
    )
    pack_null = models.ParsedSongPack.from_dict(
        json.loads(
            models.chart_json_path(flux_root, "p_null", "s_null").read_text(
                encoding="utf-8"
            )
        )
    )
    pack_itg2 = models.ParsedSongPack.from_dict(
        json.loads(
            models.chart_json_path(flux_root, "p_itg2", "s_itg2").read_text(
                encoding="utf-8"
            )
        )
    )
    pk_null = pack_audit.estimate_song_flux_peak_ms(
        flux_root / "p_null" / "s_null" / "s_null.wav", pack_null
    )
    pk_itg2 = pack_audit.estimate_song_flux_peak_ms(
        flux_root / "p_itg2" / "s_itg2" / "s_itg2.wav", pack_itg2
    )
    assert pk_null is not None and pk_itg2 is not None
    # Relative shift must preserve +9.0 ms within < 1.0 ms (sub-frame parabolic accuracy)
    assert (pk_itg2 - pk_null) == pytest.approx(9.0, abs=1.0)
    assert abs(pk_null) <= 3.0
    assert abs(pk_itg2 - 9.0) <= 3.0

    # 2. Corrupt chart JSON -> rejected cleanly as "corrupt_chart_json", and 0 kept
    #    songs must NOT write an invalid empty training_index_clean.json.
    cdir = tmp_path / "corrupt_only"
    e_bad = _write_prepared_song(cdir, "p_bad", "s_bad", title="Broken")
    models.chart_json_path(cdir, "p_bad", "s_bad").write_text(
        "{not-json", encoding="utf-8"
    )
    idx = training_index.TrainingIndex(
        schema_version=prep_constants.SCHEMA_VERSION,
        output_dir=str(cdir),
        split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
        split_seed=1,
        val_fraction=0.0,
        created_at="2026-12-28T00:00:00Z",
        counts=training_index.counts_from_entries([e_bad]),
        entries=[e_bad],
    )
    training_index.save_training_index(idx, cdir / "training_index.json")

    with pytest.raises(FileNotFoundError, match="not found"):
        pack_audit.audit_prepared_corpus_packs(
            cdir, protected_roots=[tmp_path / "missing_prot"]
        )

    clean_out = cdir / "clean_empty.json"
    pstats, sres = pack_audit.audit_prepared_corpus_packs(
        cdir, output_clean_index=clean_out
    )
    assert sres[0].rejected_reasons == ("corrupt_chart_json",)
    assert pstats[0].n_songs_kept == 0
    assert not clean_out.exists()

    # 3. Non-finite guards: NaN BPM returns None (no int(nan) crash), NaN audio
    #    returns finite -120.0 dB, and non-finite thresholds fail loud.
    nan_pack = models.ParsedSongPack.from_dict(pack_null.as_dict())
    nan_pack.metadata.timing_segments[0].bpm = float("nan")
    assert (
        pack_audit.estimate_song_flux_peak_ms(
            flux_root / "p_null" / "s_null" / "s_null.wav", nan_pack
        )
        is None
    )
    with pytest.raises(ValueError, match="min_hf_ratio_db"):
        pack_audit.audit_audio_bandwidth(
            flux_root / "p_null" / "s_null" / "s_null.wav",
            min_hf_ratio_db=float("nan"),
        )
    with pytest.raises(ValueError, match="min_hf_ratio_db"):
        pack_audit.audit_prepared_corpus_packs(cdir, min_hf_ratio_db=float("inf"))
    with pytest.raises(ValueError, match="max_song_sync_outlier_ms"):
        pack_audit.audit_prepared_corpus_packs(
            cdir, max_song_sync_outlier_ms=float("nan")
        )


def test_pack_audit_val_before_train_dedup_nan_audio_and_unverified_flux_shift(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # NaN audio buffer must never produce NaN ratio_db
    wav_p = tmp_path / "nan.wav"
    _write_test_wav(wav_p)
    monkeypatch.setattr(
        pack_audit.librosa,
        "load",
        lambda *_a, **_kw: (np.full(4096, np.nan, dtype=np.float32), 44100),
    )
    sr_nan, db_nan, ok_nan = pack_audit.audit_audio_bandwidth(wav_p)
    assert sr_nan == 44100 and db_nan == -120.0 and not ok_nan
    monkeypatch.undo()

    # Custom non-OSError decode exception (e.g. audioread.NoBackendError) must fail cleanly
    class _BackendError(Exception):
        pass

    monkeypatch.setattr(
        pack_audit.librosa,
        "load",
        lambda *_a, **_kw: (_ for _ in ()).throw(_BackendError("no backend")),
    )
    assert pack_audit.audit_audio_bandwidth(wav_p) == (44100, -120.0, False)
    monkeypatch.undo()

    monkeypatch.setattr(
        pack_audit.spectral48,
        "extract_spectral48_frame_features",
        lambda *_a, **_kw: (_ for _ in ()).throw(_BackendError("no backend")),
    )
    e_probe = _write_prepared_song(tmp_path / "probe", "p", "s", title="Probe")
    probe_pack = models.ParsedSongPack.from_dict(
        json.loads(
            (tmp_path / "probe" / e_probe.chart_relpath).read_text(encoding="utf-8")
        )
    )
    assert pack_audit.estimate_song_flux_peak_ms(wav_p, probe_pack) is None
    monkeypatch.undo()

    # val copy (1 chart) MUST beat train copy (2 charts) during Phase 3 dedup,
    # and kept song with flux_peak_ms=None in an ITG2 pack must NOT be shifted.
    cdir = tmp_path / "val_priority"
    entries: list[training_index.TrainingIndexEntry] = []
    # Train copy in bundle a_train with 2 charts
    e_tr = _write_prepared_song(
        cdir,
        "a_train",
        "dup_song_tr",
        title="Shared Val Track",
        artist="ArtV",
        tone_hz=1700.0,
    )
    cp_tr = models.chart_json_path(cdir, "a_train", "dup_song_tr")
    raw_tr = json.loads(cp_tr.read_text(encoding="utf-8"))
    ch2 = json.loads(json.dumps(raw_tr["charts"][0]))
    ch2["summary"]["difficulty"] = "challenge"
    raw_tr["charts"].append(ch2)
    cp_tr.write_text(json.dumps(raw_tr), encoding="utf-8")
    entries.append(e_tr)
    entries.append(
        training_index.TrainingIndexEntry(
            split="train",
            normalized_bundle="a_train",
            normalized_id="dup_song_tr",
            chart_index=1,
            output_relpath=e_tr.output_relpath,
            difficulty="challenge",
            meter=9,
            num_steps=e_tr.num_steps,
            audio_relpath=e_tr.audio_relpath,
            chart_relpath=e_tr.chart_relpath,
        )
    )
    # 3 ITG2 songs + 1 unverified-flux song in b_val (including val copy of Shared Val Track)
    e_val = _write_prepared_song(
        cdir,
        "b_val",
        "dup_song_val",
        title="Shared Val Track",
        artist="ArtV",
        tone_hz=1900.0,
    )
    entries.append(
        training_index.TrainingIndexEntry(
            split="val",
            normalized_bundle=e_val.normalized_bundle,
            normalized_id=e_val.normalized_id,
            chart_index=e_val.chart_index,
            output_relpath=e_val.output_relpath,
            difficulty=e_val.difficulty,
            meter=e_val.meter,
            num_steps=e_val.num_steps,
            audio_relpath=e_val.audio_relpath,
            chart_relpath=e_val.chart_relpath,
        )
    )
    for i in range(2):
        entries.append(
            _write_prepared_song(
                cdir,
                "b_val",
                f"itg_ok_{i}",
                title=f"ITG Ok {i}",
                tone_hz=2100.0 + 150.0 * i,
            )
        )
    entries.append(
        _write_prepared_song(
            cdir, "b_val", "itg_noflux", title="No Flux Song", tone_hz=2500.0
        )
    )
    training_index.save_training_index(
        training_index.TrainingIndex(
            schema_version=prep_constants.SCHEMA_VERSION,
            output_dir=str(cdir),
            split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
            split_seed=1,
            val_fraction=0.1,
            created_at="2026-12-28T00:00:00Z",
            counts=training_index.counts_from_entries(entries),
            entries=entries,
        ),
        cdir / "training_index.json",
    )

    def _flux_stub(audio_p: pathlib.Path, _pack: models.ParsedSongPack) -> float | None:
        return None if "itg_noflux" in str(audio_p) else 9.0

    monkeypatch.setattr(pack_audit, "estimate_song_flux_peak_ms", _flux_stub)
    _, sres = pack_audit.audit_prepared_corpus_packs(
        cdir, apply_sync_shift=True, workers=2
    )
    by_id = {r.song_id: r for r in sres}
    assert by_id["dup_song_val"].rejected_reasons == ()
    assert "internal_duplicate" in by_id["dup_song_tr"].rejected_reasons
    # Verified ITG2 songs shifted -0.009; unverified flux=None song untouched at 0.0!
    assert json.loads(
        models.chart_json_path(cdir, "b_val", "dup_song_val").read_text(
            encoding="utf-8"
        )
    )["metadata"]["offset_sec"] == pytest.approx(-0.009)
    assert json.loads(
        models.chart_json_path(cdir, "b_val", "itg_noflux").read_text(encoding="utf-8")
    )["metadata"]["offset_sec"] == pytest.approx(0.0)
