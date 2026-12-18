from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

from tools import compare_autoresearch_run


class CompareAutoresearchRunTest(unittest.TestCase):
    def test_render_markdown_handles_empty_burn_before(self) -> None:
        burn_after = {
            "eq_per_hr": 2_500_000.0,
            "calls_per_hr": 12.0,
            "fresh_in_per_hr": 1_000_000.0,
            "cache_read_per_hr": 4_000_000.0,
            "cache_hit_pct": 80.0,
            "output_per_hr": 50_000.0,
            "lane_avg_ctx_med": 40_000.0,
            "analyst_avg_ctx": 30_000.0,
            "watcher_share_pct": 10.0,
            "poll_calls": 2,
            "burn_warns": 0,
        }
        telemetry = {
            "exp_count": 1,
            "latest_exp": "EXP-1",
            "note_count": 0,
            "latest_note": "-",
            "stage1_train_logs": 0,
            "perf_audit_pass": 0,
            "zero_recompile_runs": 0,
            "median_epoch_gpu_s": None,
            "active_colab_vms": 0,
            "active_vm_files": [],
        }
        md = compare_autoresearch_run._render_markdown(
            baseline={"tag": "Arm 1"},
            stage1={},
            burn_before={},
            burn_after=burn_after,
            telemetry=telemetry,
        )
        self.assertIn("**Weighted Token Burn (`eq/hr`)** | `-` | **`2.50M/hr`**", md)
        self.assertIn(
            "**Watcher Share (`monitor`+`perf-watch`)** | `-` | **`10.0%`**", md
        )

    def test_ev20ms_prefers_none_micro_event_f1_over_drop_zeros(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            grounding_path = root / "grounding.json"
            grounding_payload = {
                "event_f1_drop_zeros": 0.65,
                "slot_f1_drop_shuffle": 0.40,
                "conditions": {
                    "none": {
                        "micro_event_f1": 0.85,
                        "slot_f1_at_05": 0.90,
                        "slot_f1_max": 0.91,
                        "slot_fp": 10,
                        "slot_fn": 12,
                    },
                    "zeros": {"micro_event_f1": 0.20, "n_pred": 5},
                },
            }
            grounding_path.write_text(json.dumps(grounding_payload), encoding="utf-8")
            soups_dir = root / "soups"
            soups_dir.mkdir()
            (soups_dir / "soup_best_blend_hmm.json").write_text(
                json.dumps(grounding_payload), encoding="utf-8"
            )

            baseline = compare_autoresearch_run._load_arm1_baseline(
                grounding_path,
                root / "missing_cal.json",
                root / "missing_lat.json",
                root / "missing_exp.md",
            )
            stage1 = compare_autoresearch_run._collect_stage1_best(root)

        self.assertAlmostEqual(float(baseline["ev20ms"]), 0.85)
        self.assertAlmostEqual(float(stage1["best_soup"]["ev20ms"]), 0.85)


if __name__ == "__main__":
    unittest.main()
