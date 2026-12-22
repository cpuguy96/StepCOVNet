from __future__ import annotations

import json
import pathlib
from unittest import mock

import pytest

from stepcovnet.dataset_prep import index_cli, training_index


def _make_index(out_dir: pathlib.Path) -> training_index.TrainingIndex:
    entries = (
        training_index.TrainingIndexEntry(
            split=training_index.SPLIT_TRAIN,
            normalized_bundle="b",
            normalized_id="s1",
            chart_index=0,
            output_relpath="b/s1",
            difficulty="challenge",
            meter=10,
            num_steps=4,
            audio_relpath="b/s1/a.ogg",
            chart_relpath="b/s1/c.json",
        ),
        training_index.TrainingIndexEntry(
            split=training_index.SPLIT_VAL,
            normalized_bundle="b",
            normalized_id="s2",
            chart_index=0,
            output_relpath="b/s2",
            difficulty="challenge",
            meter=10,
            num_steps=4,
            audio_relpath="b/s2/a.ogg",
            chart_relpath="b/s2/c.json",
        ),
    )
    return training_index.TrainingIndex(
        schema_version=1,
        output_dir=str(out_dir),
        split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
        split_seed=42,
        val_fraction=0.5,
        created_at="2026-12-22T00:00:00Z",
        counts=training_index.counts_from_entries(entries),
        entries=entries,
    )


def test_index_cli_success_overwrite_and_error(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    idx = _make_index(tmp_path)
    idx_path = training_index.training_index_path(tmp_path)

    with (
        mock.patch.object(
            training_index,
            "build_training_index",
            return_value=idx,
            autospec=True,
        ),
        mock.patch.object(
            training_index,
            "save_training_index",
            side_effect=lambda i: (
                idx_path.write_text(
                    json.dumps(training_index.index_to_dict(i)), encoding="utf-8"
                ),
                idx_path,
            )[1],
            autospec=True,
        ),
    ):
        rc = index_cli.main(["--output-dir", str(tmp_path), "--val-fraction", "0.5"])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["split_policy"] == training_index.SPLIT_POLICY_STRATIFIED_SONG_V1
    assert summary["counts"]["rows"] == {"train": 1, "val": 1}

    rc_exists = index_cli.main(["--output-dir", str(tmp_path)])
    assert rc_exists == 1
    assert "--overwrite" in capsys.readouterr().err

    with (
        mock.patch.object(
            training_index,
            "build_training_index",
            return_value=idx,
            autospec=True,
        ),
        mock.patch.object(
            training_index,
            "save_training_index",
            return_value=idx_path,
            autospec=True,
        ),
    ):
        rc_ow = index_cli.main(["--output-dir", str(tmp_path), "--overwrite"])
    assert rc_ow == 0

    with mock.patch.object(
        training_index,
        "build_training_index",
        side_effect=ValueError("bad fraction"),
        autospec=True,
    ):
        rc_err = index_cli.main(["--output-dir", str(tmp_path), "--overwrite"])
    assert rc_err == 1
    assert "bad fraction" in capsys.readouterr().err
