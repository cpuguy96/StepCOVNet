from __future__ import annotations

import json
import pathlib

import pytest

from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.dataset_prep import models, training_index
from stepcovnet.slot48 import pack_audit_keys


def _write_song(
    root: pathlib.Path,
    bundle: str,
    song_id: str,
    *,
    title: str,
    artist: str = "Artist",
    audio_bytes: bytes | None = None,
) -> training_index.TrainingIndexEntry:
    sdir = root / bundle / song_id
    sdir.mkdir(parents=True, exist_ok=True)
    ap = sdir / f"{song_id}.wav"
    ap.write_bytes(audio_bytes if audio_bytes is not None else song_id.encode("ascii"))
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
            music_filename=ap.name,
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
                    meter=8,
                    chart_name="",
                    credit="",
                    num_steps=2,
                ),
                times_sec=[0.5, 1.0],
                arrow_rows=["1000", "0100"],
                column_codes=[64, 16],
                timing_segments=[models.TimingSegment(0.0, 0.0, 120.0)],
            )
        ],
        default_chart_index=0,
        available_charts=[],
        audio_filename=ap.name,
        audio_source="music_tag",
        audio_resolved_relpath=ap.name,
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
        meter=8,
        num_steps=2,
        audio_relpath=f"{bundle}/{song_id}/{ap.name}",
        chart_relpath=f"{bundle}/{song_id}/{song_id}.chart.json",
    )


def test_full_file_sha256_distinguishes_middle_bytes(tmp_path: pathlib.Path) -> None:
    p1 = tmp_path / "a.bin"
    p2 = tmp_path / "b.bin"
    header = b"H" * 70000
    tail = b"T" * 70000
    p1.write_bytes(header + b"MID_AAA" + tail)
    p2.write_bytes(header + b"MID_BBB" + tail)
    assert pack_audit_keys.compute_file_sha256(
        p1
    ) != pack_audit_keys.compute_file_sha256(p2)


def test_collect_protected_preserves_holdouts_and_matches_title_keys(
    tmp_path: pathlib.Path,
) -> None:
    root = tmp_path / "prot"
    e = _write_song(root, "voc", "zombie_maker", title="Zombie Maker", artist="DECO27")
    idx = training_index.TrainingIndex(
        schema_version=prep_constants.SCHEMA_VERSION,
        output_dir=str(root),
        split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
        split_seed=1,
        val_fraction=0.0,
        created_at="2026-12-28T00:00:00Z",
        counts=training_index.counts_from_entries([e]),
        entries=[e],
    )
    training_index.save_training_index(idx, root / "training_index.json")

    ids, titles, hashes = pack_audit_keys.collect_protected_song_keys([root])
    assert "zombie_maker" in ids
    assert "deco27::zombiemaker" in titles
    assert len(hashes) == 1

    assert pack_audit_keys.matches_title_keys("Home", "ArtA", {"arta::home"})
    assert not pack_audit_keys.matches_title_keys(
        "Home", "ArtB", {"home", "arta::home"}
    )
    assert pack_audit_keys.matches_title_keys("Home", "", {"home"})
    assert pack_audit_keys.matches_title_keys(
        "LongUniqueSong", "Other", {"longuniquesong"}
    )

    # CJK, Korean, and accented titles must NOT collapse to empty slugs
    t_ja, at_ja = pack_audit_keys.normalize_title_key(
        "スパイラルブレイカー", "初音ミク"
    )
    assert t_ja == "スパイラルブレイカー"
    assert at_ja == "初音ミク::スパイラルブレイカー"
    assert pack_audit_keys.matches_title_keys(
        "スパイラルブレイカー", "別アーティスト", {t_ja}
    )
    assert pack_audit_keys.normalize_title_key("사랑해", "가수")[0] == "사랑해"
    assert pack_audit_keys.normalize_title_key("Café_Été!", "Årtist") == (
        "caféété",
        "årtist::caféété",
    )
    # Short 2-char title with artist adds at_slug ("m::hi") but not bare t_slug
    root_short = tmp_path / "prot_short"
    _write_song(root_short, "p", "s_hi", title="Hi", artist="M")
    _write_song(root_short, "p", "s_blank_en", title="Freedom", artist="")
    _write_song(root_short, "p", "s_blank_ja", title="千本桜", artist="")
    _write_song(root_short, "p", "s_blank_tiny", title="Yo", artist="")
    _, short_titles, _ = pack_audit_keys.collect_protected_song_keys(
        [root_short], workers=2
    )
    assert "m::hi" in short_titles
    assert "hi" not in short_titles
    # Blank-artist protected songs (4-7 ASCII or 1-3 CJK) block artist-tagged copies!
    assert "::freedom" in short_titles
    assert "::千本桜" in short_titles
    assert "::yo" not in short_titles
    assert pack_audit_keys.matches_title_keys("Freedom", "SomeArtist", short_titles)
    assert pack_audit_keys.matches_title_keys("千本桜", "黒うさP", short_titles)
    assert not pack_audit_keys.matches_title_keys("", "SomeArtist", short_titles)


def test_collect_protected_strict_fail_loud_and_lenient_warning(
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    missing = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError, match="not found"):
        pack_audit_keys.collect_protected_song_keys([missing], strict=True)

    # Corrupt training_index.json -> raises under strict=True, warns under strict=False
    bad_idx_root = tmp_path / "bad_idx"
    bad_idx_root.mkdir()
    (bad_idx_root / "training_index.json").write_text("{not-json", encoding="utf-8")
    with pytest.raises(ValueError, match="Failed to load protected manifest"):
        pack_audit_keys.collect_protected_song_keys([bad_idx_root], strict=True)

    # Corrupt chart JSON and non-dict JSON -> raise under strict=True, skip under strict=False
    bad_chart_root = tmp_path / "bad_chart"
    bad_chart_root.mkdir()
    (bad_chart_root / "corrupt.chart.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(ValueError, match="Unreadable protected chart JSON"):
        pack_audit_keys.collect_protected_song_keys([bad_chart_root], strict=True)

    nondict_root = tmp_path / "nondict"
    nondict_root.mkdir()
    (nondict_root / "arr.chart.json").write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="not a JSON object"):
        pack_audit_keys.collect_protected_song_keys([nondict_root], strict=True)

    # strict=False logs warnings and skips all malformed/missing roots cleanly
    with caplog.at_level("WARNING"):
        ids, titles, hashes = pack_audit_keys.collect_protected_song_keys(
            [missing, bad_idx_root, bad_chart_root, nondict_root], strict=False
        )
    assert (ids, titles, hashes) == (set(), set(), set())
    assert "Skipping missing protected corpus root" in caplog.text
    assert "falling back to rglob" in caplog.text
    assert "Skipping unreadable protected chart" in caplog.text


def test_apply_itg2_to_null_shift_pack_shifts_timing_and_cleans_tmp(
    tmp_path: pathlib.Path,
) -> None:
    _write_song(tmp_path, "p", "s1", title="Shift Me")
    cp = models.chart_json_path(tmp_path, "p", "s1")
    pack_audit_keys.apply_itg2_to_null_shift_pack(cp)
    assert not list(cp.parent.glob("*.tmp"))
    shifted = json.loads(cp.read_text(encoding="utf-8"))
    assert shifted["metadata"]["offset_sec"] == pytest.approx(-0.009)
    assert shifted["metadata"]["timing_segments"][0]["start_time_sec"] == pytest.approx(
        0.009
    )
    assert shifted["charts"][0]["timing_segments"][0][
        "start_time_sec"
    ] == pytest.approx(0.009)
    assert shifted["charts"][0]["times_sec"][0] == pytest.approx(0.509)
