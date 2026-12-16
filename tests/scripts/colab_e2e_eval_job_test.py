"""Regression tests for scripts/colab_e2e_eval_job.py preset override merging."""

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


if __name__ == "__main__":
    unittest.main()
