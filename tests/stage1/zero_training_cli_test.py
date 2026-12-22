from __future__ import annotations

import json
import pathlib
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch

from stepcovnet.core import wsl_gpu
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import (
    config,
    datasets,
    evaluation,
    trainers,
    zero_training,
    zero_training_cli,
)


def _make_chart(
    song_key: str, n_beats: int = 8, meter: int = 10
) -> ddcl_datasets.DdclChart:
    slots = np.zeros((n_beats, 48), dtype=np.float32)
    slots[::2, 0] = 1.0
    beat_audio = np.zeros((n_beats, 4), dtype=np.float32)
    stream = np.zeros((n_beats, 4), dtype=np.float32)
    return ddcl_datasets.DdclChart(
        song_key=song_key,
        difficulty="challenge",
        meter=meter,
        beat_audio=beat_audio,
        stream=stream,
        slots=slots,
        memlen=4,
    )


def test_parse_kv_and_section_summary() -> None:
    assert zero_training_cli.parse_kv(" m0 = path/to.pt ") == ("m0", "path/to.pt")
    for bad in ("noequals", "=val", "name="):
        with pytest.raises(ValueError):
            zero_training_cli.parse_kv(bad)

    c_short = _make_chart("b/s1", n_beats=1)
    c_long = _make_chart("b/s2", n_beats=12)
    summary = zero_training_cli.section_f1_summary(
        [c_short, c_long], [c_short.slots, c_long.slots]
    )
    assert set(summary) == {"intro", "body", "outro"}
    assert summary["body"]["f1"] == pytest.approx(1.0)


def test_zero_training_cli_main_end_to_end(tmp_path: pathlib.Path) -> None:
    charts = [_make_chart("b/s1", 8, 8), _make_chart("b/s2", 8, 12)]
    fake_probs = [np.clip(c.slots * 0.9 + 0.05, 0.01, 0.99) for c in charts]
    fake_exp = SimpleNamespace(dataset=SimpleNamespace(max_beats=16))
    fake_model = torch.nn.Linear(4, 4)
    out_json = tmp_path / "diag.json"

    with (
        mock.patch.object(wsl_gpu, "guard_pytorch_gpu_job", autospec=True),
        mock.patch.object(
            config.ItgptExperimentConfig,
            "from_json",
            return_value=fake_exp,
            autospec=True,
        ),
        mock.patch.object(
            datasets, "load_split_charts", return_value=charts, autospec=True
        ),
        mock.patch.object(
            trainers, "load_placement_model", return_value=fake_model, autospec=True
        ),
        mock.patch.object(
            zero_training, "soup_model", return_value=fake_model, autospec=True
        ),
        mock.patch.object(
            zero_training,
            "shift_mert_frames",
            side_effect=lambda c, _k: c,
            autospec=True,
        ),
        mock.patch.object(
            evaluation,
            "predict_chart_slots",
            side_effect=lambda _m, c, max_beats: fake_probs[charts.index(c)],
            autospec=True,
        ),
        mock.patch.object(
            torch.cuda, "is_available", return_value=False, autospec=True
        ),
    ):
        rc = zero_training_cli.main(
            [
                "--config",
                "cfg.json",
                "--models",
                "m1=m1.pt",
                "--soup",
                "sp=m1.pt,m2.pt",
                "--ensemble",
                "ens=m1+sp",
                "--tta_shifts=-1,1",
                "--output",
                str(out_json),
            ]
        )

    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert "m1" in payload["results"]
    assert "sp" in payload["results"]
    assert "ens[prob]" in payload["results"]
    assert "ens[logit]" in payload["results"]
    assert payload["tta"]["base_model"] == "m1"

    # Unknown ensemble member raises ValueError.
    with (
        mock.patch.object(wsl_gpu, "guard_pytorch_gpu_job", autospec=True),
        mock.patch.object(
            config.ItgptExperimentConfig,
            "from_json",
            return_value=fake_exp,
            autospec=True,
        ),
        mock.patch.object(
            datasets, "load_split_charts", return_value=charts, autospec=True
        ),
        mock.patch.object(
            torch.cuda, "is_available", return_value=False, autospec=True
        ),
        pytest.raises(ValueError, match="unknown models"),
    ):
        zero_training_cli.main(
            [
                "--config",
                "cfg.json",
                "--ensemble",
                "bad=nope",
                "--output",
                str(out_json),
            ]
        )

    # CUDA cache release branch when CUDA is reported available.
    with (
        mock.patch.object(wsl_gpu, "guard_pytorch_gpu_job", autospec=True),
        mock.patch.object(
            config.ItgptExperimentConfig,
            "from_json",
            return_value=fake_exp,
            autospec=True,
        ),
        mock.patch.object(
            datasets, "load_split_charts", return_value=charts, autospec=True
        ),
        mock.patch.object(
            trainers, "load_placement_model", return_value=fake_model, autospec=True
        ),
        mock.patch.object(
            evaluation,
            "predict_chart_slots",
            side_effect=lambda _m, c, max_beats: fake_probs[charts.index(c)],
            autospec=True,
        ),
        mock.patch.object(torch.cuda, "is_available", return_value=True, autospec=True),
        mock.patch.object(torch.cuda, "empty_cache", autospec=True) as mock_empty,
    ):
        rc_cuda = zero_training_cli.main(
            [
                "--config",
                "cfg.json",
                "--models",
                "m1=m1.pt",
                "--tta_shifts=0",
                "--output",
                str(out_json),
            ]
        )
    assert rc_cuda == 0
    assert mock_empty.call_count >= 1

    # No models skips TTA cleanly.
    with (
        mock.patch.object(wsl_gpu, "guard_pytorch_gpu_job", autospec=True),
        mock.patch.object(
            config.ItgptExperimentConfig,
            "from_json",
            return_value=fake_exp,
            autospec=True,
        ),
        mock.patch.object(
            datasets, "load_split_charts", return_value=charts, autospec=True
        ),
        mock.patch.object(
            torch.cuda, "is_available", return_value=False, autospec=True
        ),
    ):
        rc_empty = zero_training_cli.main(
            ["--config", "cfg.json", "--output", str(out_json)]
        )
    assert rc_empty == 0
    assert json.loads(out_json.read_text(encoding="utf-8"))["tta"] == {}
