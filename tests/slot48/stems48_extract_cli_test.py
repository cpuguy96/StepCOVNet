from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
import unittest.mock

import numpy as np

from stepcovnet.dataset_prep import (
    constants,
    models,
    training_index,
)
from stepcovnet.slot48 import stems48_extract_cli


def _write_song(
    root: pathlib.Path,
    bundle: str,
    song_id: str,
    *,
    bpm: float = 120.0,
    times: list[float] | None = None,
    with_audio: bool = True,
) -> training_index.TrainingIndexEntry:
    sdir = root / bundle / song_id
    sdir.mkdir(parents=True, exist_ok=True)
    audio_p = sdir / f"{song_id}.ogg"
    if with_audio:
        audio_p.write_bytes(b"audio")
    t_list = [0.5, 1.0] if times is None else times
    pack = models.ParsedSongPack(
        schema_version=constants.SCHEMA_VERSION,
        normalized_bundle=bundle,
        normalized_id=song_id,
        source_pack_relpath=f"{bundle}/{song_id}",
        source_simfile=f"{song_id}.ssc",
        metadata=models.SimfileMetadata(
            title=song_id,
            artist="A",
            subtitle="",
            music_filename=audio_p.name,
            offset_sec=0.0,
            initial_bpm=bpm,
            bpm_segments=[models.BpmSegment(0.0, bpm)],
            selectable=True,
            timing_segments=[models.TimingSegment(0.0, 0.0, bpm)] if bpm > 0 else [],
        ),
        charts=[
            models.ParsedChart(
                summary=models.ChartSummary(
                    "dance-single", "hard", "standard", 8, "", "", len(t_list)
                ),
                times_sec=t_list,
                arrow_rows=["1000"] * len(t_list),
                column_codes=[64] * len(t_list),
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
        meter=8,
        num_steps=len(t_list),
        audio_relpath=f"{bundle}/{song_id}/{audio_p.name}",
        chart_relpath=f"{bundle}/{song_id}/{song_id}.chart.json",
    )


class Stems48ExtractCliTest(unittest.TestCase):
    def test_main_and_filtering_branches(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            e_ok = _write_song(root, "keep_b", "ok_song")
            e_exc = _write_song(root, "drop_b", "drop_song")
            e_empty = _write_song(root, "keep_b", "empty_song", times=[])
            e_bad_bpm = _write_song(root, "keep_b", "bad_bpm", bpm=0.0)
            e_miss = _write_song(root, "keep_b", "miss_audio", with_audio=False)
            e_val = _write_song(root, "keep_b", "val_song")
            e_val.split = "val"
            entries = [e_ok, e_exc, e_empty, e_bad_bpm, e_miss, e_val]
            idx = training_index.TrainingIndex(
                schema_version=constants.SCHEMA_VERSION,
                output_dir=str(root),
                split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
                split_seed=1,
                val_fraction=0.1,
                created_at="2026-12-14T00:00:00Z",
                counts=training_index.counts_from_entries(entries),
                entries=entries,
            )
            idx_p = root / "training_index.json"
            training_index.save_training_index(idx, idx_p)

            # Error when neither index nor data_dir provided.
            with self.assertRaises(SystemExit):
                stems48_extract_cli.main([])
            # Error when index path does not exist.
            with self.assertRaises(SystemExit):
                stems48_extract_cli.main(
                    ["--training_index_paths", str(root / "missing")]
                )

            # Filtering that yields zero pending jobs returns 0 cleanly (also covers duplicate index ref).
            self.assertEqual(
                stems48_extract_cli.main(
                    [
                        "--training_index_paths",
                        "  ",
                        str(idx_p),
                        str(idx_p),
                        "--include_bundles",
                        "nonexistent",
                    ]
                ),
                0,
            )

            # Extract standard stems48 via public stems48 mock (including fullband,
            # empty beat_times, bad BPM, missing audio, and exception).
            with (
                unittest.mock.patch(
                    "stepcovnet.slot48.stems48_extract_cli.stems48.compute_beat_synced_stems48_features",
                    return_value=np.zeros((2, 4, 24), dtype=np.float16),
                    autospec=True,
                ),
                unittest.mock.patch(
                    "stepcovnet.slot48.stems48_extract_cli.stems48.compute_beat_synced_stems48_44k_features",
                    return_value=np.zeros((2, 4, 36), dtype=np.float16),
                    autospec=True,
                ),
            ):
                rc = stems48_extract_cli.main(
                    [
                        "--training_index_paths",
                        str(idx_p),
                        "--split",
                        "train",
                        "--include_bundles",
                        "keep_b",
                        "--exclude_bundles",
                        "drop_b",
                        "--device",
                        "cpu",
                        "--n_slots_per_beat",
                        "4",
                    ]
                )
                self.assertEqual(rc, 0)
                self.assertTrue(
                    (root / "keep_b" / "ok_song" / "ok_song.stems48.npy").is_file()
                )
                self.assertTrue(
                    (
                        root / "keep_b" / "empty_song" / "empty_song.stems48.npy"
                    ).is_file()
                )

                # skip_existing skips already-written ok_song; limit=1 stops early.
                rc2 = stems48_extract_cli.main(
                    [
                        "--training_index_paths",
                        str(idx_p),
                        "--exclude_bundles",
                        "drop_b",
                        "--skip_existing",
                        "--limit",
                        "1",
                        "--device",
                        "auto",
                    ]
                )
                self.assertEqual(rc2, 0)

                # fullband_44k with explicit data_dir fallback and relpath ValueError.
                with unittest.mock.patch(
                    "stepcovnet.slot48.stems48_extract_cli.os.path.relpath",
                    side_effect=ValueError("cross drive"),
                    autospec=True,
                ):
                    rc3 = stems48_extract_cli.main(
                        [
                            "--data_dir",
                            str(root / "keep_b" / "ok_song"),
                            "--fullband_44k",
                            "--sr",
                            "44100",
                            "--hop_length",
                            "128",
                            "--cache_suffix",
                            ".custom_stems.npy",
                        ]
                    )
                    self.assertEqual(rc3, 0)

            # Exception inside stems48 extraction is caught and logged as SKIP.
            with unittest.mock.patch(
                "stepcovnet.slot48.stems48_extract_cli.stems48.compute_beat_synced_stems48_features",
                side_effect=RuntimeError("boom"),
                autospec=True,
            ):
                rc4 = stems48_extract_cli.main(
                    [
                        "--data_dir",
                        str(root / "keep_b" / "ok_song"),
                        "--device",
                        "cpu",
                    ]
                )
                self.assertEqual(rc4, 0)

            # Also verify duplicate song skipped when already in jobs_by_audio and
            # empty training_index_paths with data_dir triggers fallback.
            rc5 = stems48_extract_cli.main(
                [
                    "--training_index_paths",
                    str(idx_p),
                    "--include_bundles",
                    "none",
                    "--data_dir",
                    str(root / "keep_b" / "ok_song"),
                    "--skip_existing",
                ]
            )
            self.assertEqual(rc5, 0)
