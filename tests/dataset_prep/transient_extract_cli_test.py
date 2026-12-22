from __future__ import annotations

import concurrent.futures
import json
import pathlib
import tempfile
import unittest
import unittest.mock

import numpy as np
import soundfile as sf

from stepcovnet.dataset_prep import (
    constants,
    models,
    training_index,
    transient_extract_cli,
)


def _write_song(
    root: pathlib.Path,
    bundle: str,
    song_id: str,
    *,
    times: list[float] | None = None,
    silent: bool = False,
    with_audio: bool = True,
) -> training_index.TrainingIndexEntry:
    sdir = root / bundle / song_id
    sdir.mkdir(parents=True, exist_ok=True)
    audio_p = sdir / f"{song_id}.wav"
    if with_audio:
        sr = 22050
        n = int(sr * 0.3)
        if silent:
            y = np.zeros(n, dtype=np.float32)
        else:
            t = np.arange(n, dtype=np.float32) / sr
            y = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
            y[1000:1200] += 0.4
        sf.write(str(audio_p), y, sr)
    t_list = [0.05, 0.2] if times is None else times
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
            initial_bpm=120.0,
            bpm_segments=[models.BpmSegment(0.0, 120.0)],
            selectable=True,
            timing_segments=[models.TimingSegment(0.0, 0.0, 120.0)],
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


class _FakePool:
    def __init__(self, max_workers: int) -> None:
        self.max_workers = max_workers

    def __enter__(self) -> _FakePool:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def map(self, fn, items):
        return [fn(item) for item in items]


class TransientExtractCliTest(unittest.TestCase):
    def test_extract_and_align_features_all_branches(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            _write_song(root, "b", "tone")
            _write_song(root, "b", "silent", silent=True)

            feats, ft = transient_extract_cli.extract_transient_frame_features(
                root / "b" / "tone" / "tone.wav"
            )
            self.assertEqual(
                feats.shape[1], transient_extract_cli.TRANSIENT_FEATURE_DIM
            )
            self.assertEqual(feats.shape[0], ft.shape[0])

            s_feats, s_ft = transient_extract_cli.extract_transient_frame_features(
                root / "b" / "silent" / "silent.wav"
            )
            np.testing.assert_array_equal(s_feats, np.zeros((1, 32), dtype=np.float32))
            self.assertEqual(s_ft.shape, (1,))

            # rms/zcr padding branches when shorter than n_frames.
            short_vec = np.ones((1, 2), dtype=np.float32)
            with (
                unittest.mock.patch(
                    "stepcovnet.dataset_prep.transient_extract_cli.librosa.feature.rms",
                    return_value=short_vec,
                    autospec=True,
                ),
                unittest.mock.patch(
                    "stepcovnet.dataset_prep.transient_extract_cli.librosa.feature.zero_crossing_rate",
                    return_value=short_vec,
                    autospec=True,
                ),
            ):
                p_feats, _ = transient_extract_cli.extract_transient_frame_features(
                    root / "b" / "tone" / "tone.wav"
                )
            self.assertEqual(p_feats.shape[1], 32)

            # align_transient_features_to_beats validation + empty + 1-frame + multi-frame + max_w>64.
            with self.assertRaises(ValueError):
                transient_extract_cli.align_transient_features_to_beats(
                    feats, ft, np.array([0.0])
                )
            zero_out = transient_extract_cli.align_transient_features_to_beats(
                np.zeros((2, 32), dtype=np.float32),
                np.array([0.0, 0.1]),
                np.array([0.0, 0.5]),
                n_frames_per_beat=4,
            )
            self.assertEqual(zero_out.shape, (1, 4, 32))
            one_frame = transient_extract_cli.align_transient_features_to_beats(
                np.ones((1, 32), dtype=np.float32),
                np.array([0.25]),
                np.array([0.0, 1.0]),
                n_frames_per_beat=4,
            )
            self.assertEqual(one_frame.shape, (1, 4, 32))
            interp = transient_extract_cli.align_transient_features_to_beats(
                np.ones((2, 32), dtype=np.float32),
                np.array([0.0, 1.0]),
                np.array([0.0, 1.0]),
                n_frames_per_beat=8,
            )
            self.assertEqual(interp.shape, (1, 8, 32))
            # All bins empty (frame_times outside beat range)
            all_empty = transient_extract_cli.align_transient_features_to_beats(
                np.ones((2, 32), dtype=np.float32),
                np.array([10.0, 11.0]),
                np.array([0.0, 0.5]),
                n_frames_per_beat=4,
            )
            self.assertEqual(all_empty.shape, (1, 4, 32))
            # _resolve_song_beat_times ignores shorter second chart
            two_chart = models.ParsedSongPack.from_dict(
                json.loads(
                    (root / "b" / "tone" / "tone.chart.json").read_text(
                        encoding="utf-8"
                    )
                )
            )
            two_chart.charts.append(
                models.ParsedChart(
                    summary=models.ChartSummary(
                        "dance-single", "easy", "standard", 3, "", "", 1
                    ),
                    times_sec=[0.01],
                    arrow_rows=["1000"],
                    column_codes=[64],
                )
            )
            self.assertIsNotNone(
                transient_extract_cli._resolve_song_beat_times(two_chart)
            )
            wide_f = np.ones((200, 32), dtype=np.float32)
            wide_t = np.linspace(0.0, 1.0, 200)
            wide_out = transient_extract_cli.align_transient_features_to_beats(
                wide_f, wide_t, np.array([0.0, 1.0]), n_frames_per_beat=2
            )
            self.assertEqual(wide_out.shape, (1, 2, 32))

            beat_arr = transient_extract_cli.compute_beat_aligned_transient_features(
                root / "b" / "tone" / "tone.wav",
                np.array([0.0, 0.25]),
                n_frames_per_beat=4,
            )
            self.assertEqual(beat_arr.shape, (1, 4, 32))

    def test_main_serial_parallel_errors_and_filters(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            with self.assertRaises(SystemExit):
                transient_extract_cli.main([])
            with self.assertRaises(SystemExit):
                transient_extract_cli.main(
                    ["--training_index_path", str(root / "missing")]
                )
            with self.assertRaises(SystemExit):
                transient_extract_cli.main(["--data_dir", str(root)])

            e1 = _write_song(root, "b", "song_a")
            e2 = _write_song(root, "b", "song_b", times=[])
            _write_song(root, "b", "no_audio", with_audio=False)
            e_val = _write_song(root, "b", "song_v")
            e_val.split = "val"
            entries = [e1, e2, e_val]
            idx = training_index.TrainingIndex(
                schema_version=constants.SCHEMA_VERSION,
                output_dir=str(root),
                split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
                split_seed=1,
                val_fraction=0.2,
                created_at="2026-12-14T00:00:00Z",
                counts=training_index.counts_from_entries(entries),
                entries=entries,
            )
            idx_p = root / "training_index.json"
            training_index.save_training_index(idx, idx_p)

            # Serial run via data_dir with limit=1
            self.assertEqual(
                transient_extract_cli.main(
                    [
                        "--data_dir",
                        str(root),
                        "--workers",
                        "1",
                        "--n_frames_per_beat",
                        "4",
                        "--limit",
                        "1",
                    ]
                ),
                0,
            )
            # Parallel run via training_index_path and fake pool, plus relpath fallback.
            with (
                unittest.mock.patch.object(
                    concurrent.futures, "ProcessPoolExecutor", _FakePool
                ),
                unittest.mock.patch(
                    "stepcovnet.dataset_prep.transient_extract_cli.os.path.relpath",
                    side_effect=ValueError("cross drive"),
                    autospec=True,
                ),
            ):
                self.assertEqual(
                    transient_extract_cli.main(
                        [
                            "--training_index_path",
                            str(idx_p),
                            "--split",
                            "train",
                            "--workers",
                            "2",
                            "--n_frames_per_beat",
                            "4",
                        ]
                    ),
                    0,
                )
            # skip_existing when all sidecars exist returns 0 immediately.
            self.assertEqual(
                transient_extract_cli.main(
                    [
                        "--training_index_path",
                        str(idx_p),
                        "--split",
                        "train",
                        "--skip_existing",
                    ]
                ),
                0,
            )
            # Failure paths (serial and parallel) raise RuntimeError.
            with (
                unittest.mock.patch(
                    "stepcovnet.dataset_prep.transient_extract_cli.compute_beat_aligned_transient_features",
                    side_effect=RuntimeError("bad audio"),
                    autospec=True,
                ),
                unittest.mock.patch(
                    "stepcovnet.dataset_prep.transient_extract_cli.os.path.relpath",
                    side_effect=ValueError("cross drive"),
                    autospec=True,
                ),
                self.assertRaises(RuntimeError),
            ):
                transient_extract_cli.main(
                    [
                        "--training_index_path",
                        str(idx_p),
                        "--split",
                        "train",
                        "--workers",
                        "1",
                    ]
                )
            with (
                unittest.mock.patch.object(
                    concurrent.futures, "ProcessPoolExecutor", _FakePool
                ),
                unittest.mock.patch(
                    "stepcovnet.dataset_prep.transient_extract_cli.compute_beat_aligned_transient_features",
                    side_effect=RuntimeError("bad audio"),
                    autospec=True,
                ),
                self.assertRaises(RuntimeError),
            ):
                transient_extract_cli.main(
                    [
                        "--training_index_path",
                        str(idx_p),
                        "--split",
                        "train",
                        "--workers",
                        "2",
                    ]
                )
