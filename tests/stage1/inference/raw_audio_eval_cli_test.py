from __future__ import annotations

import json
import types
from unittest import mock

import numpy as np
import pytest

from stepcovnet.beat_tracking import beat_grid
from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.dataset_prep import training_index
from stepcovnet.stage1.inference import raw_audio_eval_cli


def test_raw_audio_eval_cli_main_and_modes_end_to_end(tmp_path) -> None:
    out_dir = tmp_path / "data"
    song_dir = out_dir / "pack" / "song1"
    song_dir.mkdir(parents=True)
    audio = song_dir / "song1.ogg"
    audio.write_bytes(b"ogg")
    chart_json = song_dir / "chart.json"
    chart_doc = {
        "schema_version": prep_constants.SCHEMA_VERSION,
        "normalized_bundle": "pack",
        "normalized_id": "song1",
        "source_pack_relpath": "pack",
        "source_simfile": "song1.sm",
        "default_chart_index": 0,
        "available_charts": [],
        "audio_filename": "song1.ogg",
        "audio_source": "music_tag",
        "audio_resolved_relpath": "pack/song1/song1.ogg",
        "warnings": [],
        "metadata": {
            "title": "Song 1",
            "artist": "Art",
            "subtitle": "",
            "music_filename": "song1.ogg",
            "offset_sec": 0.0,
            "initial_bpm": 0.0,
            "bpm_segments": [{"start_beat": 0.0, "bpm": 120.0}],
            "selectable": True,
        },
        "charts": [
            {
                "summary": {
                    "stepstype": "dance-single",
                    "difficulty": "hard",
                    "difficulty_kind": "standard",
                    "meter": 8,
                    "chart_name": "",
                    "credit": "",
                    "num_steps": 2,
                },
                "times_sec": [0.5, 1.0],
                "arrow_rows": ["1000", "0100"],
                "column_codes": [0, 1],
            }
        ],
    }
    chart_json.write_text(json.dumps(chart_doc), encoding="utf-8")
    idx_path = tmp_path / "index.json"
    entry = training_index.TrainingIndexEntry(
        normalized_bundle="pack",
        normalized_id="song1",
        audio_relpath="pack/song1/song1.ogg",
        chart_relpath="pack/song1/chart.json",
        chart_index=0,
        output_relpath="pack/song1",
        num_steps=2,
        difficulty="hard",
        meter=8,
        split="val",
    )
    idx_obj = training_index.TrainingIndex(
        schema_version=prep_constants.SCHEMA_VERSION,
        output_dir=str(out_dir),
        split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
        split_seed=0,
        val_fraction=0.5,
        created_at="2026-01-01T00:00:00Z",
        counts=training_index.counts_from_entries([entry]),
        entries=[entry],
    )
    training_index.save_training_index(idx_obj, idx_path)
    out_report = tmp_path / "rep.json"
    grid = beat_grid.BeatGrid(
        beat_times=np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64),
        downbeat_times=np.array([0.0], dtype=np.float64),
        bpm=120.0,
        tracker=beat_grid.TRACKER_BEAT_THIS,
    )
    fake_model = types.SimpleNamespace(n_frames_per_beat=24, max_beats=16)

    with (
        mock.patch.object(
            raw_audio_eval_cli.wsl_gpu, "bootstrap_gpu_script", autospec=True
        ),
        mock.patch.object(
            raw_audio_eval_cli.wsl_gpu, "guard_pytorch_gpu_job", autospec=True
        ),
        mock.patch.object(
            raw_audio_eval_cli.itgpt_trainers,
            "load_placement_model",
            return_value=fake_model,
            autospec=True,
        ),
        mock.patch.object(
            raw_audio_eval_cli.stage1_inference,
            "load_or_extract_mert_for_audio",
            return_value=np.ones((200, 4), dtype=np.float32),
            autospec=True,
        ),
        mock.patch.object(
            raw_audio_eval_cli.stage1_inference,
            "needs_spectral48_transient",
            return_value=True,
            autospec=True,
        ),
        mock.patch.object(
            raw_audio_eval_cli.spectral48,
            "extract_spectral48_frame_features",
            return_value=(np.ones((20, 32), dtype=np.float32), np.linspace(0, 2, 20)),
            autospec=True,
        ),
        mock.patch.object(
            raw_audio_eval_cli.beat_tracking,
            "estimate_beats",
            return_value=grid,
            autospec=True,
        ),
        mock.patch.object(
            raw_audio_eval_cli.beat_tracking,
            "regularize_beat_grid",
            return_value=grid,
            autospec=True,
        ),
        mock.patch.object(
            raw_audio_eval_cli.beat_tracking,
            "snap_beats_to_onsets",
            return_value=grid,
            autospec=True,
        ),
        mock.patch.object(
            raw_audio_eval_cli.stage1_inference,
            "predict_itgpt_onsets_for_mert",
            return_value=np.array([0.5, 1.0], dtype=np.float64),
            autospec=True,
        ),
    ):
        rc = raw_audio_eval_cli.main(
            [
                "--model_path",
                "m.pt",
                "--training_index_path",
                str(idx_path),
                "--split",
                "val",
                "--modes",
                "oracle",
                "beat_this_raw",
                "beat_this_reg",
                "beat_this_full",
                "librosa",
                "--device",
                "cpu",
                "--output",
                str(out_report),
            ]
        )
        assert rc == 0
        assert out_report.is_file()
        data = json.loads(out_report.read_text(encoding="utf-8"))
        assert "beat_this_full" in data["modes"]
        assert "librosa" in data["modes"]

        # Unsupported mode raises ValueError
        song_grp = raw_audio_eval_cli.SongEvalGroup(
            song_key="pack/song1",
            audio_path=str(audio),
            oracle_grid=grid,
            gt_bpm=120.0,
            charts=(
                raw_audio_eval_cli.SongEvalChart(
                    song_key="pack/song1",
                    difficulty="Hard",
                    meter=8,
                    gt_times_sec=np.array([0.5], dtype=np.float64),
                    n_gt_beats=4,
                    target_density=0.25,
                ),
            ),
        )
        with pytest.raises(ValueError, match="Unsupported mode"):
            raw_audio_eval_cli.evaluate_raw_audio_modes(
                [song_grp], fake_model, modes=("unknown_mode",), device="cpu"
            )
        # Cover no --output and --exclude_normalized_ids
        rc2 = raw_audio_eval_cli.main(
            [
                "--model_path",
                "m.pt",
                "--training_index_path",
                str(idx_path),
                "--split",
                "val",
                "--modes",
                "oracle",
                "--exclude_normalized_ids",
                "nonexistent",
                "--device",
                "cpu",
            ]
        )
        assert rc2 == 0
    # Empty pred_times & far-off pred_times cover _signed_timing_stats_ms early exits
    with (
        mock.patch.object(
            raw_audio_eval_cli.stage1_inference,
            "load_or_extract_mert_for_audio",
            return_value=np.ones((200, 4), dtype=np.float32),
            autospec=True,
        ),
        mock.patch.object(
            raw_audio_eval_cli.stage1_inference,
            "needs_spectral48_transient",
            return_value=False,
            autospec=True,
        ),
        mock.patch.object(
            raw_audio_eval_cli.stage1_inference,
            "predict_itgpt_onsets_for_mert",
            return_value=np.array([], dtype=np.float64),
            autospec=True,
        ),
    ):
        rep_empty = raw_audio_eval_cli.evaluate_raw_audio_modes(
            [song_grp], fake_model, modes=("oracle",), device="cpu"
        )
        assert "oracle" in rep_empty["modes"]
    with (
        mock.patch.object(
            raw_audio_eval_cli.stage1_inference,
            "load_or_extract_mert_for_audio",
            return_value=np.ones((200, 4), dtype=np.float32),
            autospec=True,
        ),
        mock.patch.object(
            raw_audio_eval_cli.stage1_inference,
            "needs_spectral48_transient",
            return_value=False,
            autospec=True,
        ),
        mock.patch.object(
            raw_audio_eval_cli.stage1_inference,
            "predict_itgpt_onsets_for_mert",
            return_value=np.array([99.0], dtype=np.float64),
            autospec=True,
        ),
    ):
        rep_far = raw_audio_eval_cli.evaluate_raw_audio_modes(
            [song_grp], fake_model, modes=("oracle",), device="cpu"
        )
        assert "oracle" in rep_far["modes"]
    # Zero-BPM song, positive initial_bpm song, & empty-gt chart in _load_song_groups (196, 198->201, 207, 213)
    pos_song_dir = out_dir / "pack" / "song_pos"
    pos_song_dir.mkdir(parents=True)
    (pos_song_dir / "song_pos.ogg").write_bytes(b"ogg")
    pos_chart_doc = json.loads(json.dumps(chart_doc))
    pos_chart_doc["metadata"]["initial_bpm"] = 120.0
    (pos_song_dir / "chart.json").write_text(
        json.dumps(pos_chart_doc), encoding="utf-8"
    )
    bad_song_dir = out_dir / "pack" / "song_bad"
    bad_song_dir.mkdir(parents=True)
    bad_audio = bad_song_dir / "song_bad.ogg"
    bad_audio.write_bytes(b"ogg")
    bad_chart_doc = json.loads(json.dumps(chart_doc))
    bad_chart_doc["metadata"]["bpm_segments"] = [{"start_beat": 0.0, "bpm": 0.0}]
    (bad_song_dir / "chart.json").write_text(
        json.dumps(bad_chart_doc), encoding="utf-8"
    )
    empty_song_dir = out_dir / "pack" / "song_empty"
    empty_song_dir.mkdir(parents=True)
    (empty_song_dir / "song_empty.ogg").write_bytes(b"ogg")
    empty_chart_doc = json.loads(json.dumps(chart_doc))
    empty_chart_doc["charts"][0]["times_sec"] = []
    empty_chart_doc["charts"][0]["arrow_rows"] = []
    empty_chart_doc["charts"][0]["column_codes"] = []
    (empty_song_dir / "chart.json").write_text(
        json.dumps(empty_chart_doc), encoding="utf-8"
    )
    idx_path2 = tmp_path / "index2.json"
    entries2 = [
        entry,
        training_index.TrainingIndexEntry(
            normalized_bundle="pack",
            normalized_id="song_pos",
            audio_relpath="pack/song_pos/song_pos.ogg",
            chart_relpath="pack/song_pos/chart.json",
            chart_index=0,
            output_relpath="pack/song_pos",
            num_steps=2,
            difficulty="hard",
            meter=8,
            split="val",
        ),
        training_index.TrainingIndexEntry(
            normalized_bundle="pack",
            normalized_id="song_bad",
            audio_relpath="pack/song_bad/song_bad.ogg",
            chart_relpath="pack/song_bad/chart.json",
            chart_index=0,
            output_relpath="pack/song_bad",
            num_steps=0,
            difficulty="hard",
            meter=8,
            split="val",
        ),
        training_index.TrainingIndexEntry(
            normalized_bundle="pack",
            normalized_id="song_empty",
            audio_relpath="pack/song_empty/song_empty.ogg",
            chart_relpath="pack/song_empty/chart.json",
            chart_index=0,
            output_relpath="pack/song_empty",
            num_steps=0,
            difficulty="hard",
            meter=8,
            split="val",
        ),
    ]
    training_index.save_training_index(
        training_index.TrainingIndex(
            schema_version=prep_constants.SCHEMA_VERSION,
            output_dir=str(out_dir),
            split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
            split_seed=0,
            val_fraction=0.5,
            created_at="2026-01-01T00:00:00Z",
            counts=training_index.counts_from_entries(entries2),
            entries=entries2,
        ),
        idx_path2,
    )
    with (
        mock.patch.object(
            raw_audio_eval_cli.wsl_gpu, "bootstrap_gpu_script", autospec=True
        ),
        mock.patch.object(
            raw_audio_eval_cli.wsl_gpu, "guard_pytorch_gpu_job", autospec=True
        ),
        mock.patch.object(
            raw_audio_eval_cli.itgpt_trainers,
            "load_placement_model",
            return_value=fake_model,
            autospec=True,
        ),
        mock.patch.object(
            raw_audio_eval_cli.stage1_inference,
            "load_or_extract_mert_for_audio",
            return_value=np.ones((200, 4), dtype=np.float32),
            autospec=True,
        ),
        mock.patch.object(
            raw_audio_eval_cli.stage1_inference,
            "needs_spectral48_transient",
            return_value=False,
            autospec=True,
        ),
        mock.patch.object(
            raw_audio_eval_cli.stage1_inference,
            "predict_itgpt_onsets_for_mert",
            return_value=np.array([0.5, 1.0], dtype=np.float64),
            autospec=True,
        ),
    ):
        assert (
            raw_audio_eval_cli.main(
                [
                    "--model_path",
                    "m.pt",
                    "--training_index_path",
                    str(idx_path2),
                    "--split",
                    "val",
                    "--modes",
                    "oracle",
                    "--device",
                    "cpu",
                ]
            )
            == 0
        )
    # Far-off oracle beat_times covers _signed_timing_stats_ms line 292
    far_grid = beat_grid.BeatGrid(
        beat_times=np.array([99.0, 99.5], dtype=np.float64),
        downbeat_times=np.array([99.0], dtype=np.float64),
        bpm=120.0,
        tracker="oracle",
    )
    grp_far_bt = raw_audio_eval_cli.SongEvalGroup(
        song_key="pack/far_bt",
        audio_path=str(audio),
        oracle_grid=far_grid,
        gt_bpm=120.0,
        charts=song_grp.charts,
    )
    with (
        mock.patch.object(
            raw_audio_eval_cli.stage1_inference,
            "load_or_extract_mert_for_audio",
            return_value=np.ones((200, 4), dtype=np.float32),
            autospec=True,
        ),
        mock.patch.object(
            raw_audio_eval_cli.stage1_inference,
            "needs_spectral48_transient",
            return_value=False,
            autospec=True,
        ),
        mock.patch.object(
            raw_audio_eval_cli.beat_tracking,
            "estimate_beats",
            return_value=grid,
            autospec=True,
        ),
        mock.patch.object(
            raw_audio_eval_cli.stage1_inference,
            "predict_itgpt_onsets_for_mert",
            return_value=np.array([0.5], dtype=np.float64),
            autospec=True,
        ),
    ):
        raw_audio_eval_cli.evaluate_raw_audio_modes(
            [grp_far_bt], fake_model, modes=("librosa",), device="cpu"
        )
