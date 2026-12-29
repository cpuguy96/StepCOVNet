from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
import unittest.mock

import numpy as np
import soundfile as sf

from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.dataset_prep import models, training_index
from stepcovnet.slot48 import pack_audit, pack_audit_cli, pack_ergonomics


def _write_real_wav(
    path: pathlib.Path,
    *,
    sr: int = 44100,
    beat_offset_sec: float = 0.0,
    tone_hz: float = 2000.0,
) -> None:
    duration_sec = 6.0
    t = np.arange(int(sr * duration_sec), dtype=np.float32) / float(sr)
    y = 0.15 * np.sin(2.0 * np.pi * tone_hz * t) + 0.15 * np.sin(
        2.0 * np.pi * 15000.0 * t
    )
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
    sf.write(str(path), y.astype(np.float32), sr)


def _add_real_song(
    root: pathlib.Path,
    entries: list[training_index.TrainingIndexEntry],
    *,
    bundle: str,
    song_id: str,
    title: str,
    artist: str,
    diffs: tuple[str, ...],
    beat_offset_sec: float,
    tone_hz: float,
) -> None:
    sdir = root / bundle / song_id
    sdir.mkdir(parents=True, exist_ok=True)
    ap = sdir / f"{song_id}.wav"
    _write_real_wav(ap, beat_offset_sec=beat_offset_sec, tone_hz=tone_hz)
    times = [0.5 * k for k in range(1, 11)]
    rows = ["1000", "0100", "0010", "0001"] * 2 + ["1000", "0100"]
    charts: list[models.ParsedChart] = []
    for c_idx, diff in enumerate(diffs):
        meter = 8 + 3 * c_idx
        charts.append(
            models.ParsedChart(
                summary=models.ChartSummary(
                    stepstype="dance-single",
                    difficulty=diff,
                    difficulty_kind="standard",
                    meter=meter,
                    chart_name="",
                    credit="Author",
                    num_steps=len(times),
                ),
                times_sec=times,
                arrow_rows=rows,
                column_codes=[int(r, 4) for r in rows],
            )
        )
        entries.append(
            training_index.TrainingIndexEntry(
                split="train",
                normalized_bundle=bundle,
                normalized_id=song_id,
                chart_index=c_idx,
                output_relpath=f"{bundle}/{song_id}",
                difficulty=diff,
                meter=meter,
                num_steps=len(times),
                audio_relpath=f"{bundle}/{song_id}/{ap.name}",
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
        charts=charts,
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


def _create_real_itg2_corpus(cand_root: pathlib.Path, prot_root: pathlib.Path) -> None:
    prot_entries: list[training_index.TrainingIndexEntry] = []
    _add_real_song(
        prot_root,
        prot_entries,
        bundle="ood_pack",
        song_id="ood_track",
        title="Protected OOD Anthem",
        artist="OODArtist",
        diffs=("hard",),
        beat_offset_sec=0.0,
        tone_hz=1500.0,
    )
    training_index.save_training_index(
        training_index.TrainingIndex(
            schema_version=prep_constants.SCHEMA_VERSION,
            output_dir=str(prot_root),
            split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
            split_seed=1,
            val_fraction=0.0,
            created_at="2026-12-28T00:00:00Z",
            counts=training_index.counts_from_entries(prot_entries),
            entries=prot_entries,
        ),
        prot_root / "training_index.json",
    )

    entries: list[training_index.TrainingIndexEntry] = []
    for i in range(3):
        _add_real_song(
            cand_root,
            entries,
            bundle="pack_itg2",
            song_id=f"multi_{i}",
            title=f"ITG2 Multi Song {i}",
            artist=f"Artist {i}",
            diffs=("hard", "challenge"),
            beat_offset_sec=0.009,
            tone_hz=1800.0 + 200.0 * i,
        )
    _add_real_song(
        cand_root,
        entries,
        bundle="pack_itg2",
        song_id="single_a",
        title="ITG2 Single Alpha",
        artist="Artist A",
        diffs=("hard",),
        beat_offset_sec=0.009,
        tone_hz=2500.0,
    )
    _add_real_song(
        cand_root,
        entries,
        bundle="pack_itg2",
        song_id="single_b",
        title="ITG2 Single Beta",
        artist="Artist B",
        diffs=("hard",),
        beat_offset_sec=0.009,
        tone_hz=2700.0,
    )
    _add_real_song(
        cand_root,
        entries,
        bundle="pack_itg2",
        song_id="outlier_25ms",
        title="Shifted Outlier Track",
        artist="Artist Out",
        diffs=("hard", "challenge"),
        beat_offset_sec=0.034,
        tone_hz=2900.0,
    )
    _add_real_song(
        cand_root,
        entries,
        bundle="pack_itg2",
        song_id="prot_leak",
        title="Protected OOD Anthem",
        artist="OODArtist",
        diffs=("hard",),
        beat_offset_sec=0.009,
        tone_hz=3100.0,
    )
    _add_real_song(
        cand_root,
        entries,
        bundle="pack_itg2",
        song_id="excl_song",
        title="Explicitly Excluded Track",
        artist="Artist X",
        diffs=("hard",),
        beat_offset_sec=0.009,
        tone_hz=3300.0,
    )
    training_index.save_training_index(
        training_index.TrainingIndex(
            schema_version=prep_constants.SCHEMA_VERSION,
            output_dir=str(cand_root),
            split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
            split_seed=42,
            val_fraction=0.0,
            created_at="2026-12-28T00:00:00Z",
            counts=training_index.counts_from_entries(entries),
            entries=entries,
        ),
        cand_root / "training_index.json",
    )


class PackAuditCliTest(unittest.TestCase):
    def test_main_forwards_all_flags_and_creates_report_parent(self) -> None:
        stats = [
            pack_audit.PackSyncStats(
                bundle="pack_a",
                n_songs_total=2,
                n_songs_kept=2,
                n_songs_rejected=0,
                median_flux_peak_ms=9.1,
                iqr_flux_peak_ms=1.2,
                sync_classification="itg2_minus9ms",
                shifted_to_null=True,
            ),
            pack_audit.PackSyncStats(
                bundle="pack_b",
                n_songs_total=1,
                n_songs_kept=0,
                n_songs_rejected=1,
                median_flux_peak_ms=None,
                iqr_flux_peak_ms=None,
                sync_classification="insufficient_data",
                shifted_to_null=False,
            ),
        ]
        songs = [
            pack_audit.SongAuditResult(
                bundle="pack_a",
                song_id="s1",
                title="S1",
                artist="A1",
                source_sr=44100,
                hf_ratio_db=-10.0,
                flux_peak_ms=9.1,
                n_charts=1,
                min_meter=8,
                max_meter=8,
                rejected_reasons=(),
                diversity=pack_ergonomics.SongDiversityMetrics(
                    bundle="pack_a",
                    song_id="s1",
                    initial_bpm=128.0,
                    bpm_bucket="105_145",
                    n_standard_diffs=1,
                    difficulties=("hard",),
                    has_full_5diffs=False,
                    has_multi_diff_ge3=False,
                    is_single_diff=True,
                    charter="author",
                    total_steps=100,
                    first_note_beat=4.0,
                    is_immediate_intro=True,
                    mean_hold_start_rate=0.05,
                    hold_style_bucket="low_lt6",
                    mean_jump_rate=0.04,
                    has_triplets=False,
                    has_32nds=False,
                    max_hand_press_rate=0.0,
                    max_fast_jack_100ms_rate=0.0,
                    max_dump_sub80ms_rate=0.0,
                ),
            )
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            clean_idx = root / "clean.json"
            report_p = root / "nested_logs" / "report.json"
            with unittest.mock.patch(
                "stepcovnet.slot48.pack_audit_cli.pack_audit.audit_prepared_corpus_packs",
                return_value=(stats, songs),
                autospec=True,
            ) as mocked:
                rc = pack_audit_cli.main(
                    [
                        "--data_root",
                        str(root),
                        "--protected_roots",
                        str(root / "prot"),
                        "--exclude_normalized_ids",
                        "news_39",
                        "--min_sr",
                        "48000",
                        "--min_hf_ratio_db",
                        "-42.5",
                        "--max_single_meter_only",
                        "14",
                        "--no_pad_ergonomics",
                        "--max_hand_rate",
                        "0.02",
                        "--max_fast_jack_100ms_rate",
                        "0.05",
                        "--max_dump_sub80ms_rate",
                        "0.40",
                        "--max_song_sync_outlier_ms",
                        "0",
                        "--max_single_diff_share",
                        "0.15",
                        "--apply_sync_shift",
                        "--output_clean_index",
                        str(clean_idx),
                        "--report_json",
                        str(report_p),
                        "--workers",
                        "4",
                    ]
                )
            self.assertEqual(rc, 0)
            kwargs = mocked.call_args.kwargs
            self.assertEqual(kwargs["workers"], 4)
            self.assertEqual(kwargs["exclude_normalized_ids"], ["news_39"])
            self.assertEqual(kwargs["min_sr"], 48000)
            self.assertEqual(kwargs["min_hf_ratio_db"], -42.5)
            self.assertEqual(kwargs["max_single_meter_only"], 14)
            self.assertFalse(kwargs["enforce_pad_ergonomics"])
            self.assertEqual(kwargs["max_hand_rate"], 0.02)
            self.assertEqual(kwargs["max_fast_jack_100ms_rate"], 0.05)
            self.assertEqual(kwargs["max_dump_sub80ms_rate"], 0.40)
            self.assertIsNone(kwargs["max_song_sync_outlier_ms"])
            self.assertEqual(kwargs["max_single_diff_share"], 0.15)
            payload = json.loads(report_p.read_text(encoding="utf-8"))
            self.assertEqual(len(payload["packs"]), 2)
            self.assertEqual(len(payload["songs"]), 1)

            with unittest.mock.patch(
                "stepcovnet.slot48.pack_audit_cli.pack_audit.audit_prepared_corpus_packs",
                return_value=(stats, []),
                autospec=True,
            ):
                self.assertEqual(pack_audit_cli.main(["--data_root", str(root)]), 0)
            with self.assertRaises(ValueError):
                pack_audit_cli.main(
                    ["--data_root", str(root), "--max_song_sync_outlier_ms", "nan"]
                )

    def test_unmocked_launcher_subprocess(self) -> None:
        script = (
            pathlib.Path(__file__).resolve().parents[2]
            / "scripts"
            / "audit_and_ingest_packs.py"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            base = pathlib.Path(tmpdir)
            cand_root = base / "cand"
            prot_root = base / "prot"
            _create_real_itg2_corpus(cand_root, prot_root)
            report_p = base / "sublogs" / "audit.json"
            clean_p = cand_root / "training_index_clean.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--data_root",
                    str(cand_root),
                    "--protected_roots",
                    str(prot_root),
                    "--exclude_normalized_ids",
                    "excl_song",
                    "--max_song_sync_outlier_ms",
                    "15.0",
                    "--max_single_diff_share",
                    "0.25",
                    "--apply_sync_shift",
                    "--output_clean_index",
                    str(clean_p),
                    "--report_json",
                    str(report_p),
                    "--workers",
                    "2",
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("Pack Audit Summary: 4/8 songs kept", proc.stdout)
            self.assertIn("[SHIFTED +9ms]", proc.stdout)
            self.assertIn("Kept Diversity (4 songs):", proc.stdout)
            self.assertTrue(report_p.is_file())
            self.assertTrue(clean_p.is_file())

            report = json.loads(report_p.read_text(encoding="utf-8"))
            self.assertEqual(len(report["packs"]), 1)
            pack_rep = report["packs"][0]
            self.assertEqual(pack_rep["sync_classification"], "itg2_minus9ms")
            self.assertTrue(pack_rep["shifted_to_null"])
            self.assertEqual(pack_rep["n_songs_kept"], 4)
            self.assertAlmostEqual(pack_rep["median_flux_peak_ms"], 9.0, delta=3.0)

            songs_by_id = {s["song_id"]: s for s in report["songs"]}
            self.assertIn(
                "song_sync_outlier", songs_by_id["outlier_25ms"]["rejected_reasons"]
            )
            self.assertIn(
                "protected_overlap", songs_by_id["prot_leak"]["rejected_reasons"]
            )
            self.assertIn(
                "protected_overlap", songs_by_id["excl_song"]["rejected_reasons"]
            )
            capped_singles = [
                sid
                for sid in ("single_a", "single_b")
                if "single_diff_cap_exceeded" in songs_by_id[sid]["rejected_reasons"]
            ]
            kept_singles = [
                sid
                for sid in ("single_a", "single_b")
                if not songs_by_id[sid]["rejected_reasons"]
            ]
            self.assertEqual(len(capped_singles), 1)
            self.assertEqual(len(kept_singles), 1)

            clean_idx = training_index.load_training_index(clean_p)
            kept_ids = {"multi_0", "multi_1", "multi_2", kept_singles[0]}
            self.assertEqual({e.normalized_id for e in clean_idx.entries}, kept_ids)
            self.assertEqual(len(clean_idx.entries), 7)

            # Surviving kept songs were shifted -0.009 on disk; rejected songs untouched!
            for sid in kept_ids:
                cp = models.chart_json_path(cand_root, "pack_itg2", sid)
                shifted = json.loads(cp.read_text(encoding="utf-8"))
                self.assertAlmostEqual(
                    shifted["metadata"]["offset_sec"], -0.009, places=6
                )
                self.assertAlmostEqual(
                    shifted["charts"][0]["times_sec"][0], 0.509, places=6
                )
            for sid in ("outlier_25ms", capped_singles[0], "prot_leak", "excl_song"):
                cp = models.chart_json_path(cand_root, "pack_itg2", sid)
                unshifted = json.loads(cp.read_text(encoding="utf-8"))
                self.assertAlmostEqual(
                    unshifted["metadata"]["offset_sec"], 0.0, places=6
                )
