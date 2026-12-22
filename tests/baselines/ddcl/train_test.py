from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
from unittest import mock

from stepcovnet.baselines.ddcl import config
from stepcovnet.baselines.ddcl import train as ddcl_train


class DdclTrainEntrypointTest(unittest.TestCase):
    def test_main_loads_config_and_invokes_trainer(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            experiment = config.DdclExperimentConfig(
                dataset=config.DdclDatasetConfig(
                    training_index_path=str(pathlib.Path(tmpdir) / "idx.json"),
                ),
                run=config.DdclRunConfig(resume=True),
            )
            cfg_path = pathlib.Path(tmpdir) / "cfg.json"
            cfg_path.write_text(json.dumps(experiment.as_dict()), encoding="utf-8")
            with mock.patch.object(
                ddcl_train.trainers,
                "train_placement",
                autospec=True,
            ) as mock_train:
                rc = ddcl_train.main(
                    ["--config", str(cfg_path), "--device", "cpu", "--fresh"]
                )
            self.assertEqual(rc, 0)
            mock_train.assert_called_once()
            self.assertFalse(mock_train.call_args.args[0].run.resume)
            self.assertEqual(mock_train.call_args.kwargs["device"], "cpu")


if __name__ == "__main__":
    unittest.main()
