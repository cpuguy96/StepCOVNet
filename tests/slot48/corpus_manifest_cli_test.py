from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import pytest

from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.dataset_prep import models, training_index
from stepcovnet.slot48 import corpus_manifest_cli


def _create_min_corpus(
    root: pathlib.Path,
    bundle: str,
    song_id: str,
    *,
    title: str | None = None,
) -> pathlib.Path:
    sdir = root / bundle / song_id
    sdir.mkdir(parents=True, exist_ok=True)
    audio_p = sdir / f"{song_id}.wav"
    audio_p.write_bytes(b"RIFF" + song_id.encode("ascii") * 4)
    times = [1.0 + 0.5 * k for k in range(6)]
    rows = ["1000", "0100", "0010", "0001", "2000", "3000"]
    pack = models.ParsedSongPack(
        schema_version=prep_constants.SCHEMA_VERSION,
        normalized_bundle=bundle,
        normalized_id=song_id,
        source_pack_relpath=f"{bundle}/{song_id}",
        source_simfile=f"{song_id}.sm",
        metadata=models.SimfileMetadata(
            title=title or song_id,
            artist="Artist",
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
                    meter=7,
                    chart_name="",
                    credit="Author",
                    num_steps=len(times),
                ),
                times_sec=times,
                arrow_rows=rows,
                column_codes=[int(r, 4) for r in rows],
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
    entries = [
        training_index.TrainingIndexEntry(
            split="train",
            normalized_bundle=bundle,
            normalized_id=song_id,
            chart_index=0,
            output_relpath=f"{bundle}/{song_id}",
            difficulty="hard",
            meter=7,
            num_steps=len(times),
            audio_relpath=f"{bundle}/{song_id}/{audio_p.name}",
            chart_relpath=f"{bundle}/{song_id}/{song_id}.chart.json",
        )
    ]
    idx = training_index.TrainingIndex(
        schema_version=prep_constants.SCHEMA_VERSION,
        output_dir=str(root),
        split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
        split_seed=42,
        val_fraction=0.0,
        created_at="2026-12-28T00:00:00Z",
        counts=training_index.counts_from_entries(entries),
        entries=entries,
    )
    idx_p = root / "training_index.json"
    training_index.save_training_index(idx, idx_p)
    return idx_p


def test_cli_main_writes_manifest_and_validates_genre_map(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    idx_p = _create_min_corpus(tmp_path / "c1", "pack_x", "song_x")
    gmap_p = tmp_path / "genres.json"
    gmap_p.write_text(json.dumps({"pack_x": "rock_metal_punk"}), encoding="utf-8")
    out_m = tmp_path / "out" / "manifest.json"
    out_r = tmp_path / "out" / "report.json"

    rc = corpus_manifest_cli.main(
        [
            "--sources",
            f"c1={idx_p}",
            "--pack_genre_map",
            str(gmap_p),
            "--strict_caps",
            "--balance_genres",
            "--target_songs",
            "50",
            "--output_manifest",
            str(out_m),
            "--report_json",
            str(out_r),
        ]
    )
    assert rc == 0
    assert "Unified Corpus Quota Dashboard" in capsys.readouterr().out
    assert json.loads(out_m.read_text(encoding="utf-8"))["counts"]["train_songs"] == 1
    assert json.loads(out_r.read_text(encoding="utf-8"))["genre_bucket_counts"] == {
        "rock_metal_punk": 1
    }

    assert corpus_manifest_cli.main(["--sources", f"c1={idx_p}"]) == 0

    bad_gmap = tmp_path / "bad.json"
    bad_gmap.write_text(json.dumps(["not_a_dict"]), encoding="utf-8")
    with pytest.raises(ValueError, match="pack_genre_map"):
        corpus_manifest_cli.main(
            ["--sources", f"c1={idx_p}", "--pack_genre_map", str(bad_gmap)]
        )

    typo_gmap = tmp_path / "typo.json"
    typo_gmap.write_text(json.dumps({"pack_x": "invalid_bucket"}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown genre bucket"):
        corpus_manifest_cli.main(
            ["--sources", f"c1={idx_p}", "--pack_genre_map", str(typo_gmap)]
        )


def test_launcher_script_unmocked_subprocess_full_flags(tmp_path: pathlib.Path) -> None:
    idx_p = _create_min_corpus(tmp_path / "c2", "pack_y", "song_y")
    prot_root = tmp_path / "prot"
    _create_min_corpus(prot_root, "ood", "other_ood", title="Protected Song")
    out_m = tmp_path / "nested" / "manifest.json"
    out_r = tmp_path / "nested" / "report.json"
    script = (
        pathlib.Path(__file__).resolve().parents[2]
        / "scripts"
        / "build_unified_corpus_manifest.py"
    )
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--sources",
            f"c2={idx_p}",
            "--protected_roots",
            str(prot_root),
            "--check_features",
            "--output_manifest",
            str(out_m),
            "--report_json",
            str(out_r),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Unified Corpus Quota Dashboard" in proc.stdout
    assert "Canonical 8-feature parity: missing=" in proc.stdout
    assert out_m.is_file() and out_r.is_file()
