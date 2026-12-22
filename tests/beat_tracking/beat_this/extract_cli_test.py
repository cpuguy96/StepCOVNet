from __future__ import annotations

import os
import pathlib
import sys
from unittest import mock

import numpy as np
import pytest

from stepcovnet.beat_tracking.beat_this import extract_cli
from stepcovnet.beat_tracking.beat_this import model as beat_this_model
from stepcovnet.core import wsl_gpu
from stepcovnet.dataset_prep import pairing
from stepcovnet.ssl import features as ssl_features


def test_public_all_exports_and_output_path() -> None:
    assert extract_cli.__all__
    for sym in extract_cli.__all__:
        assert hasattr(extract_cli, sym), sym

    out = extract_cli.output_path("/tmp/song.ogg", cache_suffix=".bt_act.npy")
    assert out == pathlib.Path("/tmp/song.bt_act.npy")

    with pytest.raises(ValueError, match="cache_suffix"):
        extract_cli.output_path("/tmp/song.ogg", cache_suffix="bt_act.npy")
    with pytest.raises(ValueError, match="cache_suffix"):
        extract_cli.output_path("/tmp/song.ogg", cache_suffix=".bt_act.npz")


def test_main_skip_existing_and_split_filters(tmp_path: pathlib.Path) -> None:
    audio = tmp_path / "song.wav"
    audio.write_bytes(b"")
    cached = extract_cli.output_path(str(audio), cache_suffix=".bt_act.npy")
    cached.write_bytes(b"ok")

    with (
        mock.patch.object(wsl_gpu, "bootstrap_gpu_script", autospec=True),
        mock.patch.object(
            pairing,
            "list_unique_audio_paths",
            return_value=([str(audio)], str(tmp_path)),
            autospec=True,
        ) as list_mock,
    ):
        rc = extract_cli.main(
            [
                "--training_index",
                str(tmp_path / "idx.json"),
                "--split",
                "train",
                "--cache_suffix",
                ".bt_act.npy",
                "--device",
                "cpu",
                "--skip_existing",
            ]
        )
    assert rc == 0
    assert list_mock.call_args.kwargs["split"] == "train"


def test_main_extracts_pending_with_gpu_guard_and_default_argv(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = tmp_path / "song.wav"
    audio.write_bytes(b"")
    acts = np.zeros((10, 2), dtype=np.float32)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "extract_beat_this_features.py",
            "--training_index",
            str(tmp_path / "idx.json"),
            "--data_root",
            str(tmp_path),
            "--device",
            "cuda",
            "--no_float16",
        ],
    )
    with (
        mock.patch.object(wsl_gpu, "bootstrap_gpu_script", autospec=True),
        mock.patch.object(wsl_gpu, "guard_gpu_device_job", autospec=True) as guard_mock,
        mock.patch.object(
            pairing,
            "list_unique_audio_paths",
            return_value=([str(audio)], str(tmp_path)),
            autospec=True,
        ),
        mock.patch.object(
            os.path, "relpath", side_effect=ValueError("cross-drive"), autospec=True
        ),
        mock.patch.object(beat_this_model, "load_beat_this_model", autospec=True),
        mock.patch.object(
            beat_this_model,
            "predict_frame_activations_from_audio",
            return_value=acts,
            autospec=True,
        ) as pred_mock,
        mock.patch.object(
            ssl_features, "save_mert_features_atomic", autospec=True
        ) as save_mock,
    ):
        rc = extract_cli.main()

    assert rc == 0
    guard_mock.assert_called_once()
    assert pred_mock.call_args.kwargs["float16"] is False
    save_mock.assert_called_once()


def test_main_raises_on_song_failure(tmp_path: pathlib.Path) -> None:
    audio = tmp_path / "bad.wav"
    audio.write_bytes(b"")

    with (
        mock.patch.object(wsl_gpu, "bootstrap_gpu_script", autospec=True),
        mock.patch.object(
            pairing,
            "list_unique_audio_paths",
            return_value=([str(audio)], str(tmp_path)),
            autospec=True,
        ),
        mock.patch.object(beat_this_model, "load_beat_this_model", autospec=True),
        mock.patch.object(
            beat_this_model,
            "predict_frame_activations_from_audio",
            side_effect=OSError("decode failed"),
            autospec=True,
        ),
        pytest.raises(RuntimeError, match="1 songs"),
    ):
        extract_cli.main(
            [
                "--training_index",
                str(tmp_path / "idx.json"),
                "--device",
                "cpu",
            ]
        )
