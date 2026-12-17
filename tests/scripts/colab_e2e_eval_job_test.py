from __future__ import annotations

import importlib.util
import pathlib
import unittest


def _load_module():
    path = (
        pathlib.Path(__file__).resolve().parents[2]
        / "scripts"
        / "colab_e2e_eval_job.py"
    )
    spec = importlib.util.spec_from_file_location("colab_e2e_eval_job", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class ColabE2eEvalJobTest(unittest.TestCase):
    """Verify nested preset_overrides merge without wiping sibling decoding flags."""

    def test_deep_merge_preserves_sibling_decoding_and_extra_kwargs(self) -> None:
        mod = _load_module()
        preset = {
            "stage1": {
                "models": [{"path": "old.pt", "weight": 1.0}],
                "threshold": 0.5,
                "extra_kwargs": {"snap_beats": True, "beat_tracker": "auto"},
            },
            "stage2": {
                "models": [{"path": "s2_old.pt", "weight": 1.0}],
                "decoding": {
                    "selection_mbr_beam": 4,
                    "selection_doublestep_penalty": 3.0,
                    "selection_s1_hold_prior_alpha": 2.4,
                    "selection_s1_hold_prior_center": 0.48,
                },
            },
        }
        overrides = {
            "stage1": {
                "models": [{"path": "new.pt", "weight": 1.0}],
                "extra_kwargs": {"snap_beats": False},
            },
            "stage2": {
                "decoding": {"selection_s1_hold_prior_center": 0.38},
            },
        }
        merged = mod._deep_merge_dict(preset, overrides)
        self.assertEqual(
            merged["stage1"]["models"], [{"path": "new.pt", "weight": 1.0}]
        )
        self.assertEqual(
            merged["stage1"]["extra_kwargs"],
            {"snap_beats": False, "beat_tracker": "auto"},
        )
        self.assertEqual(
            merged["stage2"]["decoding"],
            {
                "selection_mbr_beam": 4,
                "selection_doublestep_penalty": 3.0,
                "selection_s1_hold_prior_alpha": 2.4,
                "selection_s1_hold_prior_center": 0.38,
            },
        )

    def test_build_eval_cmd_forwards_suite_seeds_without_duplicating_extra_args(
        self,
    ) -> None:
        mod = _load_module()
        preset = {
            "stage1": {"models": [{"path": "s1.pt", "weight": 1.0}]},
            "stage2": {"models": [{"path": "s2.pt", "weight": 1.0}]},
        }
        suite = {
            "name": "allpad_2seed",
            "training_index_paths": ["data/final_data/training_index.json"],
            "split": "val",
            "modes": ["e2e"],
            "seeds": [42, 137],
        }
        cmd = mod._build_eval_cmd(
            preset, suite, pathlib.Path("out.json"), device="cuda"
        )
        idx = cmd.index("--seeds")
        self.assertEqual(cmd[idx : idx + 3], ["--seeds", "42", "137"])

        suite_with_override = {**suite, "extra_args": ["--seeds", "7", "9"]}
        cmd_override = mod._build_eval_cmd(
            preset, suite_with_override, pathlib.Path("out.json"), device="cuda"
        )
        self.assertEqual(cmd_override.count("--seeds"), 1)
        idx2 = cmd_override.index("--seeds")
        self.assertEqual(cmd_override[idx2 : idx2 + 3], ["--seeds", "7", "9"])

        suite_eq_override = {**suite, "extra_args": ["--seeds=7"]}
        cmd_eq = mod._build_eval_cmd(
            preset, suite_eq_override, pathlib.Path("out.json"), device="cuda"
        )
        self.assertNotIn("--seeds", cmd_eq)
        self.assertIn("--seeds=7", cmd_eq)

        cmd_scalar = mod._build_eval_cmd(
            preset, {**suite, "seeds": 42}, pathlib.Path("out.json"), device="cuda"
        )
        idx3 = cmd_scalar.index("--seeds")
        self.assertEqual(cmd_scalar[idx3 : idx3 + 2], ["--seeds", "42"])

        for bad_seeds in ("42", True):
            with self.assertRaises(ValueError):
                mod._build_eval_cmd(
                    preset,
                    {**suite, "seeds": bad_seeds},
                    pathlib.Path("out.json"),
                    device="cuda",
                )


if __name__ == "__main__":
    unittest.main()
