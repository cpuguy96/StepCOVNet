from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest

from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.dataset_prep import models, training_index
from stepcovnet.slot48 import corpus_manifest


def _write_song(
    root: pathlib.Path,
    bundle: str,
    song_id: str,
    *,
    split: str = "train",
    title: str | None = None,
    artist: str = "Artist",
    bpm: float = 128.0,
    diffs: tuple[str, ...] = ("beginner", "easy", "medium", "hard", "challenge"),
    credit: str = "CharterOne",
    first_time: float = 1.0,
    audio_bytes: bytes | None = None,
    create_all_features: bool = False,
) -> list[training_index.TrainingIndexEntry]:
    sdir = root / bundle / song_id
    sdir.mkdir(parents=True, exist_ok=True)
    audio_p = sdir / f"{song_id}.wav"
    audio_p.write_bytes(
        audio_bytes
        if audio_bytes is not None
        else (b"RIFF" + f"{bundle}:{song_id}".encode("ascii") * 4)
    )

    charts: list[models.ParsedChart] = []
    entries: list[training_index.TrainingIndexEntry] = []
    for c_idx, diff in enumerate(diffs):
        times = [first_time + 0.5 * k for k in range(10)]
        rows = ["2000", "3000", "1001"] + ["1000", "0100"] * 3 + ["0010"]
        charts.append(
            models.ParsedChart(
                summary=models.ChartSummary(
                    stepstype="dance-single",
                    difficulty=diff,
                    difficulty_kind="standard",
                    meter=2 * (c_idx + 1),
                    chart_name="",
                    credit=credit if c_idx == 0 else f"OtherCharter{c_idx}",
                    num_steps=len(times),
                ),
                times_sec=times,
                arrow_rows=rows,
                column_codes=[int(r, 4) for r in rows],
            )
        )
        entries.append(
            training_index.TrainingIndexEntry(
                split=split,
                normalized_bundle=bundle,
                normalized_id=song_id,
                chart_index=c_idx,
                output_relpath=f"{bundle}/{song_id}",
                difficulty=diff,
                meter=2 * (c_idx + 1),
                num_steps=len(times),
                audio_relpath=f"{bundle}/{song_id}/{audio_p.name}",
                chart_relpath=f"{bundle}/{song_id}/{song_id}.chart.json",
            )
        )

    pack = models.ParsedSongPack(
        schema_version=prep_constants.SCHEMA_VERSION,
        normalized_bundle=bundle,
        normalized_id=song_id,
        source_pack_relpath=f"{bundle}/{song_id}",
        source_simfile=f"{song_id}.sm",
        metadata=models.SimfileMetadata(
            title=title if title is not None else song_id,
            artist=artist,
            subtitle="",
            music_filename=audio_p.name,
            offset_sec=0.0,
            initial_bpm=bpm,
            bpm_segments=[models.BpmSegment(0.0, bpm)],
            selectable=True,
            timing_segments=[models.TimingSegment(0.0, 0.0, bpm)],
        ),
        charts=charts,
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
    if create_all_features:
        for suffix in corpus_manifest.CANONICAL_FEATURE_SUFFIXES:
            np.save(sdir / f"{song_id}{suffix}", np.zeros((2, 2), dtype=np.float16))
    return entries


def _save_index(
    root: pathlib.Path,
    entries: list[training_index.TrainingIndexEntry],
    filename: str = "training_index.json",
) -> pathlib.Path:
    idx = training_index.TrainingIndex(
        schema_version=prep_constants.SCHEMA_VERSION,
        output_dir=str(root),
        split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
        split_seed=42,
        val_fraction=0.1,
        created_at="2026-12-28T00:00:00Z",
        counts=training_index.counts_from_entries(entries),
        entries=entries,
    )
    out = root / filename
    training_index.save_training_index(idx, out)
    return out


def test_parse_source_specs_and_errors() -> None:
    specs = corpus_manifest.parse_source_specs(
        ["pad=data/pad/training_index.json", "data/mg/training_index_clean.json"]
    )
    assert [(s.label, s.index_path.name, s.data_root.name) for s in specs] == [
        ("pad", "training_index.json", "pad"),
        ("mg", "training_index_clean.json", "mg"),
    ]
    with pytest.raises(ValueError, match="empty"):
        corpus_manifest.parse_source_specs(["   "])
    with pytest.raises(ValueError, match="Malformed"):
        corpus_manifest.parse_source_specs(["=foo.json"])
    with pytest.raises(ValueError, match="Malformed"):
        corpus_manifest.parse_source_specs(["lbl="])


def test_build_unified_manifest_zero_leakage_sha256_splits_and_subsets(
    tmp_path: pathlib.Path,
) -> None:
    src1 = tmp_path / "src1"
    src2 = tmp_path / "src2"
    prot = tmp_path / "protected"

    ood_audio = b"RIFF_UNIQUE_SECRET_OOD_AUDIO_PAYLOAD_12345"
    prot_entries = _write_song(
        prot,
        "ood_pack",
        "ood_song",
        title="Secret OOD Track",
        artist="OODArtist",
        audio_bytes=ood_audio,
    )
    _save_index(prot, prot_entries)

    e1: list[training_index.TrainingIndexEntry] = []
    # Song 1: clean, all features, generic short title "Home" by ArtistOne
    e1.extend(
        _write_song(
            src1,
            "pack_a",
            "home_one",
            title="Home",
            artist="ArtistOne",
            bpm=100.0,
            credit="Alice",
            create_all_features=True,
        )
    )
    # Song 2: same generic title "Home" by DIFFERENT artist ArtistTwo -> MUST BE KEPT!
    e1.extend(
        _write_song(
            src1,
            "pack_a",
            "home_two",
            title="Home",
            artist="ArtistTwo",
            bpm=160.0,
            diffs=("challenge",),
            credit="Alice",
            first_time=10.0,
            create_all_features=False,
        )
    )
    # Song 3: short 2-char title "Hi" by ArtistOne + blank-artist title "UntitledLong"
    e1.extend(
        _write_song(
            src1,
            "pack_a",
            "hi_a",
            title="Hi",
            artist="ArtistOne",
            diffs=("hard",),
            credit="Alice",
        )
    )
    e1.extend(
        _write_song(
            src1,
            "pack_a",
            "noart_a",
            title="BlankArtistSong",
            artist="",
            diffs=("hard",),
            credit="",
        )
    )
    # Song 4: subset manifest includes ONLY chart_index=1 (OtherCharter1), NOT chart_index=0 (Alice)
    subset_full = _write_song(
        src1,
        "pack_a",
        "subset_s",
        title="Subset Track",
        artist="SubArtist",
        diffs=("easy", "hard"),
        credit="Alice",
    )
    e1.append(subset_full[1])  # only chart_index=1 ("hard", OtherCharter1)
    # Cross-split song appears in train here and val in src2 -> val MUST win!
    e1.extend(
        _write_song(
            src1,
            "pack_a",
            "shared_val",
            split="train",
            title="Shared Val Song",
            artist="SharedArt",
        )
    )
    # Excluded bundle, excluded song id, edit difficulty, corrupt chart, empty chart_relpath, & missing file
    e1.extend(_write_song(src1, "mizuki_s_simfiles", "kb_1", title="Keyboard Song"))
    e1.extend(_write_song(src1, "pack_a", "extra_excl", title="Excluded By ID"))
    e1.extend(_write_song(src1, "pack_a", "edit_only", title="Edit", diffs=("edit",)))
    corrupt_e = _write_song(src1, "pack_a", "corrupt_s", title="Corrupt")
    models.chart_json_path(src1, "pack_a", "corrupt_s").write_text(
        "{broken", encoding="utf-8"
    )
    e1.extend(corrupt_e)
    norel_e = _write_song(
        src1, "pack_a", "norel_s", title="NoRel Track", artist="NoRelArt"
    )
    e1.append(
        training_index.TrainingIndexEntry(
            split=norel_e[0].split,
            normalized_bundle=norel_e[0].normalized_bundle,
            normalized_id=norel_e[0].normalized_id,
            chart_index=0,
            output_relpath=norel_e[0].output_relpath,
            difficulty=norel_e[0].difficulty,
            meter=norel_e[0].meter,
            num_steps=norel_e[0].num_steps,
            audio_relpath=norel_e[0].audio_relpath,
            chart_relpath="",
        )
    )
    e1.append(
        training_index.TrainingIndexEntry(
            split="train",
            normalized_bundle="pack_a",
            normalized_id="ghost_song",
            chart_index=0,
            output_relpath="pack_a/ghost_song",
            difficulty="hard",
            meter=8,
            num_steps=10,
            audio_relpath="pack_a/ghost_song/ghost_song.wav",
            chart_relpath="pack_a/ghost_song/ghost_song.chart.json",
        )
    )
    idx1 = _save_index(src1, e1)

    e2: list[training_index.TrainingIndexEntry] = []
    # Renamed/re-titled copy of OOD song with IDENTICAL audio SHA-256 -> MUST BE BLOCKED!
    e2.extend(
        _write_song(
            src2,
            "pack_b",
            "renamed_ood",
            title="X",
            artist="Anon",
            audio_bytes=ood_audio,
        )
    )
    # Protected OOD song leaking into VAL split -> MUST ALSO BE BLOCKED!
    e2.extend(
        _write_song(
            src2,
            "pack_b",
            "val_leak_ood",
            split="val",
            title="Secret OOD Track",
            artist="OODArtist",
        )
    )
    # Short-title same-artist internal dupe of ("ArtistOne", "Hi") -> deduplicated!
    e2.extend(_write_song(src2, "pack_b", "hi_dup", title="Hi", artist="ArtistOne"))
    # Blank-artist bare-title dupe of "BlankArtistSong" -> deduplicated!
    e2.extend(
        _write_song(src2, "pack_b", "noart_dup", title="BlankArtistSong", artist="")
    )
    # Short title with blank artist (not added to seen_title_keys, kept!)
    e2.extend(_write_song(src2, "pack_b", "tiny_noart", title="Yo", artist=""))
    # Val copy of shared_val + train copy with different ID/title but IDENTICAL audio SHA -> blocked!
    val_audio = b"RIFF_UNIQUE_VAL_SPLIT_AUDIO_99999"
    e2.extend(
        _write_song(
            src2,
            "pack_b",
            "shared_val",
            split="val",
            title="Shared Val Song",
            artist="SharedArt",
            audio_bytes=val_audio,
        )
    )
    e2.extend(
        _write_song(
            src2,
            "pack_b",
            "train_sha_copy_of_val",
            split="train",
            title="Completely Different Name",
            artist="OtherArt",
            audio_bytes=val_audio,
        )
    )
    idx2 = _save_index(src2, e2)

    specs = [
        corpus_manifest.CorpusSourceSpec("s1", idx1, src1),
        corpus_manifest.CorpusSourceSpec("s2", idx2, src2),
    ]
    # Direct Python API must fail loud on missing protected_roots or unknown genre bucket
    with pytest.raises(FileNotFoundError, match="not found"):
        corpus_manifest.build_unified_manifest(
            specs, protected_roots=(tmp_path / "missing_prot",)
        )
    with pytest.raises(ValueError, match="Unknown genre bucket"):
        corpus_manifest.build_unified_manifest(
            specs, pack_genre_map={"pack_a": "invalid_bucket"}
        )

    payload, dash = corpus_manifest.build_unified_manifest(
        specs,
        exclude_bundles=("mizuki_s_simfiles",),
        exclude_normalized_ids=("extra_excl",),
        protected_roots=(prot,),
        pack_genre_map={"pack_a": "electronic_itg", "pack_b": "pop_vocaloid_anime"},
        max_pack_share=0.60,
        max_charter_share=0.60,
        balance_genres=True,
        target_songs=10,
        check_features=True,
    )

    songs_by_id = {s["song_id"]: s for s in payload["songs"]}  # type: ignore[index]
    # Renamed audio-SHA OOD leak, val OOD leak, excluded ID, and val-SHA train copy all blocked
    assert "renamed_ood" not in songs_by_id
    assert "val_leak_ood" not in songs_by_id
    assert "extra_excl" not in songs_by_id
    assert "train_sha_copy_of_val" not in songs_by_id
    assert "corrupt_s" not in songs_by_id
    # Empty chart_relpath fallback resolves via models.chart_json_path
    assert "norel_s" in songs_by_id
    # Same-title different-artist both kept; short-title same-artist dupe blocked
    assert "home_one" in songs_by_id and "home_two" in songs_by_id
    assert "hi_a" in songs_by_id and "hi_dup" not in songs_by_id
    assert "noart_a" in songs_by_id and "noart_dup" not in songs_by_id
    assert "tiny_noart" in songs_by_id
    # Cross-split priority: shared_val stayed strictly in val (zero train leak)
    assert songs_by_id["shared_val"]["split"] == "val"
    # Subset song evaluated diversity strictly on chart_index=1 (OtherCharter1, 1 chart)
    assert songs_by_id["subset_s"]["charter"] == "othercharter1"
    assert songs_by_id["subset_s"]["n_charts"] == 1
    assert payload["counts"]["skipped_missing_files"] == 2  # type: ignore[index]
    assert dash.train_songs == 7
    assert dash.val_songs == 1
    # Feature parity: only home_one has all 8 features -> 6 train songs missing each suffix
    assert all(v == 6 for v in dash.missing_feature_counts.values())
    train_weights = [
        float(s["sample_weight"])
        for s in payload["songs"]  # type: ignore[index]
        if s["split"] == "train"
    ]
    assert sum(train_weights) / len(train_weights) == pytest.approx(1.0, abs=1e-4)
    assert dash.max_pack_weighted_share <= 0.60 + 1e-4
    assert dash.max_charter_weighted_share <= 0.60 + 1e-4
