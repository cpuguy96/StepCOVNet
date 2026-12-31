from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np

from stepcovnet.stage1 import config
from stepcovnet.stage1 import eval as s1_eval
from stepcovnet.stage1.evaluation import types as s1_eval_types
from tests.stage1._evaluation_test_helpers import _mert_grounding_chart


class Stage1EvalEntrypointTest(unittest.TestCase):
    def _write_cfg(
        self, tmp: pathlib.Path
    ) -> tuple[pathlib.Path, config.ItgptExperimentConfig]:
        cfg_path = tmp / "cfg.json"
        cfg_path.write_text("{}", encoding="utf-8")
        exp = config.ItgptExperimentConfig(
            dataset=config.ItgptDatasetConfig(training_index_path="idx.json"),
            run=config.ItgptRunConfig(
                model_output_dir=str(tmp / "out"), model_name="m"
            ),
        )
        return cfg_path, exp

    def test_main_default_eval_and_grounding_and_breakdown_paths(self) -> None:
        chart = _mert_grounding_chart(n_beats=8)
        fake_pred = np.full((8, 48), 0.25, dtype=np.float32)
        fake_report = mock.create_autospec(
            s1_eval_types.Slot48EvalReport, instance=True
        )
        fake_grounding = mock.create_autospec(
            s1_eval_types.AudioGroundingReport, instance=True
        )
        fake_grounding.as_dict.return_value = {"metric": "audio_grounding_ablation"}
        fake_breakdown = mock.create_autospec(
            s1_eval.diagnostics.ErrorBreakdownReport, instance=True
        )
        fake_breakdown.as_dict.return_value = {"metric": "error_breakdown"}
        fake_breakdown.format_text.return_value = "breakdown text"
        fake_model = object()

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            cfg_path, exp = self._write_cfg(tmp)
            model_file = tmp / "out" / "best.pt"
            model_file.parent.mkdir(parents=True, exist_ok=True)
            model_file.write_bytes(b"pt")

            with (
                mock.patch.object(
                    s1_eval.runtime,
                    "resolve_device",
                    return_value=s1_eval.runtime.resolve_device("cpu"),
                    autospec=True,
                ),
                mock.patch.object(
                    s1_eval.config.ItgptExperimentConfig,
                    "from_json",
                    return_value=exp,
                    autospec=True,
                ),
                mock.patch.object(
                    s1_eval.trainers,
                    "load_placement_model",
                    return_value=fake_model,
                    autospec=True,
                ),
                mock.patch.object(
                    s1_eval.datasets,
                    "load_split_charts",
                    return_value=[chart],
                    autospec=True,
                ),
                mock.patch.object(
                    s1_eval.evaluation,
                    "predict_charts_slots_and_holds",
                    return_value=([fake_pred], None, None),
                    autospec=True,
                ) as spy_pred,
                mock.patch.object(
                    s1_eval.evaluation,
                    "evaluate_slot48",
                    return_value=fake_report,
                    autospec=True,
                ) as spy_slot48,
                mock.patch.object(
                    s1_eval.evaluation,
                    "report_as_dict",
                    return_value={"f1_at_05": 0.42},
                    autospec=True,
                ),
                mock.patch.object(
                    s1_eval.evaluation,
                    "evaluate_audio_grounding",
                    return_value=fake_grounding,
                    autospec=True,
                ) as spy_grounding,
                mock.patch.object(
                    s1_eval.diagnostics,
                    "error_breakdown_from_predictions",
                    return_value=fake_breakdown,
                    autospec=True,
                ),
            ):
                # 1. Default eval_val_slot48.json
                rc = s1_eval.main(["--config", str(cfg_path), "--device", "cpu"])
                self.assertEqual(rc, 0)
                self.assertEqual(spy_slot48.call_args.kwargs["batch_size"], 4)
                slot_out = (
                    pathlib.Path(exp.run.model_output_dir) / "eval_val_slot48.json"
                )
                self.assertEqual(json.loads(slot_out.read_text())["f1_at_05"], 0.42)

                # 2. Grounding only
                rc = s1_eval.main(
                    [
                        "--config",
                        str(cfg_path),
                        "--device",
                        "cpu",
                        "--batch_size",
                        "6",
                        "--diagnose_grounding",
                    ]
                )
                self.assertEqual(rc, 0)
                self.assertEqual(spy_pred.call_args.kwargs["batch_size"], 6)
                self.assertEqual(spy_grounding.call_args.kwargs["batch_size"], 6)
                g_out = (
                    pathlib.Path(exp.run.model_output_dir) / "eval_val_grounding.json"
                )
                self.assertEqual(json.loads(g_out.read_text())["framework"], "pytorch")

                # 3. Error breakdown with explicit --breakdown_output
                bd_explicit = tmp / "explicit_bd.json"
                rc = s1_eval.main(
                    [
                        "--config",
                        str(cfg_path),
                        "--device",
                        "cpu",
                        "--error_breakdown",
                        "--breakdown_output",
                        str(bd_explicit),
                    ]
                )
                self.assertEqual(rc, 0)
                self.assertTrue(bd_explicit.is_file())

                # 4. Error breakdown with --output (no grounding)
                bd_out = tmp / "custom_bd.json"
                rc = s1_eval.main(
                    [
                        "--config",
                        str(cfg_path),
                        "--device",
                        "cpu",
                        "--error_breakdown",
                        "--output",
                        str(bd_out),
                    ]
                )
                self.assertEqual(rc, 0)
                self.assertTrue(bd_out.is_file())

                # 5. Grounding + error breakdown with --output (writes sibling eval_val_breakdown.json)
                g_custom = tmp / "sub" / "g.json"
                rc = s1_eval.main(
                    [
                        "--config",
                        str(cfg_path),
                        "--device",
                        "cpu",
                        "--diagnose_grounding",
                        "--error_breakdown",
                        "--output",
                        str(g_custom),
                    ]
                )
                self.assertEqual(rc, 0)
                self.assertTrue((tmp / "sub" / "eval_val_breakdown.json").is_file())

                # 6. Error breakdown with default path
                rc = s1_eval.main(
                    ["--config", str(cfg_path), "--device", "cpu", "--error_breakdown"]
                )
                self.assertEqual(rc, 0)
                self.assertTrue(
                    (
                        pathlib.Path(exp.run.model_output_dir)
                        / "eval_val_breakdown.json"
                    ).is_file()
                )
