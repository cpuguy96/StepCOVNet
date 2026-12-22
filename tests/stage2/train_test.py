from __future__ import annotations

import pathlib
from unittest import mock

from stepcovnet.stage2 import config, train


def test_train_main_forwards_all_cli_overrides(tmp_path: pathlib.Path) -> None:
    cfg = config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(training_index_path="unused.json"),
        model=config.SelectionModelConfig(d_model=16),
        run=config.SelectionRunConfig(epoch=1, steps_per_epoch=1, resume=True),
    )
    cfg_path = tmp_path / "exp.json"
    cfg_path.write_text("{}", encoding="utf-8")
    out_dir = tmp_path / "out"
    with (
        mock.patch.object(
            config.SelectionExperimentConfig,
            "from_json",
            return_value=cfg,
            autospec=True,
        ),
        mock.patch.object(train.trainers, "train_selection", autospec=True) as mock_tr,
    ):
        rc = train.main(
            [
                "--config",
                str(cfg_path),
                "--epochs",
                "3",
                "--steps_per_epoch",
                "4",
                "--batch_size",
                "2",
                "--model_output_dir",
                str(out_dir),
                "--fresh",
                "--init_weights",
                "init.pt",
                "--device",
                "cpu",
                "--precision",
                "fp32",
            ]
        )
    assert rc == 0
    assert cfg.run.epoch == 3
    assert cfg.run.steps_per_epoch == 4
    assert cfg.dataset.batch_size == 2
    assert cfg.run.model_output_dir == str(out_dir)
    assert cfg.run.resume is False
    assert cfg.run.init_weights_path == "init.pt"
    mock_tr.assert_called_once()

    # Defaults path (no optional override flags supplied).
    cfg_def = config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(training_index_path="unused.json"),
        model=config.SelectionModelConfig(d_model=16),
        run=config.SelectionRunConfig(epoch=2, steps_per_epoch=3, resume=True),
    )
    with (
        mock.patch.object(
            config.SelectionExperimentConfig,
            "from_json",
            return_value=cfg_def,
            autospec=True,
        ),
        mock.patch.object(
            train.trainers, "train_selection", autospec=True
        ) as mock_tr_def,
    ):
        rc_def = train.main(["--config", str(cfg_path)])
    assert rc_def == 0
    assert cfg_def.run.epoch == 2
    assert cfg_def.run.resume is True
    mock_tr_def.assert_called_once()
