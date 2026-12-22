from __future__ import annotations

import json
import pathlib
from unittest import mock

import pytest

from stepcovnet.dataset_prep import index_subset_cli, training_index


def _make_subset(out_dir: pathlib.Path) -> training_index.TrainingIndex:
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
        split_policy=training_index.SUBSET_POLICY_LADDER_V1,
        split_seed=7,
        val_fraction=0.5,
        created_at="2026-12-22T00:00:00Z",
        counts=training_index.counts_from_entries(entries),
        entries=entries,
        source_sha256="abc123",
    )


def test_index_subset_cli_paths_errors_and_success(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    expected = str(tmp_path / "training_index_custom_2t_1v.json")
    assert (
        index_subset_cli.default_subset_path(str(tmp_path), 2, 1, "custom") == expected
    )

    rc_missing = index_subset_cli.main(["--source", str(tmp_path / "missing_dir")])
    assert rc_missing == 1
    assert "source manifest not found" in capsys.readouterr().err

    src_manifest = training_index.training_index_path(tmp_path)
    subset = _make_subset(tmp_path)
    training_index.save_training_index(subset, src_manifest)

    # Passing directory resolves to default training_index.json inside it.
    with mock.patch.object(
        training_index,
        "build_training_index_subset",
        return_value=subset,
        autospec=True,
    ):
        rc_dir = index_subset_cli.main(
            [
                "--source",
                str(tmp_path),
                "--train-rows",
                "1",
                "--val-rows",
                "1",
                "--seed",
                "7",
            ]
        )
    assert rc_dir == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["mert_files_needed"] == 2
    default_out = pathlib.Path(summary["path"])
    assert default_out.is_file()

    # Refuses overwrite without flag, allows with --overwrite.
    with mock.patch.object(
        training_index,
        "build_training_index_subset",
        return_value=subset,
        autospec=True,
    ):
        rc_no_ow = index_subset_cli.main(
            ["--source", str(src_manifest), "--train-rows", "1", "--val-rows", "1"]
        )
    assert rc_no_ow == 1
    assert "--overwrite" in capsys.readouterr().err

    explicit_out = tmp_path / "explicit.json"
    with mock.patch.object(
        training_index,
        "build_training_index_subset",
        return_value=subset,
        autospec=True,
    ):
        rc_ow = index_subset_cli.main(
            [
                "--source",
                str(src_manifest),
                "--output",
                str(explicit_out),
                "--train-rows",
                "1",
                "--val-rows",
                "1",
                "--overwrite",
            ]
        )
    assert rc_ow == 0
    assert explicit_out.is_file()

    with mock.patch.object(
        training_index,
        "build_training_index_subset",
        side_effect=ValueError("too many rows"),
        autospec=True,
    ):
        rc_val = index_subset_cli.main(["--source", str(src_manifest)])
    assert rc_val == 1
    assert "too many rows" in capsys.readouterr().err
