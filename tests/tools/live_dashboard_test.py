from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

from tools.live_dashboard_data import (
    build_state_payload,
    extract_run_record,
    human_lane_title,
    human_wave_title,
    parse_colab_probe,
)
from tools.live_dashboard_ui import render_dashboard_html


class LiveDashboardTest(unittest.TestCase):
    def test_render_html_defaults_to_honest_zero_based_scale(self) -> None:
        html = render_dashboard_html()
        self.assertIn("StepCOVNet Live Dashboard", html)
        self.assertIn('chartScaleMode = "honest"', html)
        self.assertIn("True Zero-Based Scale", html)
        self.assertIn("↑ Higher is better", html)
        self.assertIn("↓ Lower better", html)

    def test_parse_colab_probe_extracts_active_and_idle_lanes(self) -> None:
        sample = """=== l4 ===
LOG: /content/runs/k4_ddcl_mert_3072u_expbias_evalss_kdv12_s777_l4/train.log (age=12s, eps=52)
[ep 052/052] tr_ce=0.75 val_loss=0.8980 (57.2s gpu=57.2s)
[remote] Training exit code: 0
=== t4 ===
(t4 exec failed/timed out)
"""
        lanes = parse_colab_probe(sample)
        self.assertEqual(len(lanes), 2)
        self.assertEqual(lanes[0]["tier"], "L4")
        self.assertEqual(lanes[0]["status"], "done")
        self.assertEqual(lanes[0]["eps_done"], 52)
        self.assertEqual(lanes[0]["eps_total"], 52)
        self.assertEqual(lanes[1]["tier"], "T4")
        self.assertEqual(lanes[1]["status"], "idle")

    def test_build_state_payload_and_extract_run_record(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            e2e_dir = root / "experiments" / "e2e"
            id_dir = e2e_dir / "wave4_94v_plus2_post_cp0"
            ood_dir = e2e_dir / "ood_fraxtil_cute_v4_baseline"
            id_dir.mkdir(parents=True)
            ood_dir.mkdir(parents=True)

            id_payload = {
                "started_utc": "2026-12-07T00:00:00Z",
                "modes": {
                    "e2e": {
                        "n_songs": 40,
                        "n_charts": 104,
                        "e2e_score": 0.9022,
                        "ev_f1_20ms": 0.8500,
                        "matched_hold_f1": 0.2584,
                        "matched_note_kind_acc": 0.7400,
                        "guardrails_pass": True,
                    }
                },
            }
            ood_payload = {
                "started_utc": "2026-12-07T00:05:00Z",
                "modes": {
                    "e2e": {
                        "n_songs": 18,
                        "n_charts": 90,
                        "e2e_score": 0.8870,
                        "ev_f1_20ms": 0.7978,
                        "matched_hold_f1": 0.3062,
                        "matched_note_kind_acc": 0.7935,
                        "guardrails_pass": True,
                    }
                },
            }
            (id_dir / "eval_e2e.json").write_text(
                json.dumps(id_payload), encoding="utf-8"
            )
            (ood_dir / "eval_e2e.json").write_text(
                json.dumps(ood_payload), encoding="utf-8"
            )

            rec = extract_run_record(id_dir / "eval_e2e.json")
            self.assertIsNotNone(rec)
            assert rec is not None
            self.assertEqual(rec["title"], "W4 · Session Baseline")

            extra_ood_dir = e2e_dir / "ood_sweet_arrows_v3_wave24_closeout_champion"
            extra_ood_dir.mkdir(parents=True)
            (extra_ood_dir / "eval_e2e.json").write_text(
                json.dumps(ood_payload), encoding="utf-8"
            )

            state = build_state_payload(root, deadline_iso="2026-12-08T21:28:00-06:00")
            self.assertEqual(len(state["id_runs"]), 1)
            self.assertEqual(len(state["ood_runs"]), 1)
            self.assertEqual(len(state["extra_ood_runs"]), 1)
            self.assertEqual(
                state["ood_latest"]["name"], "ood_fraxtil_cute_v4_baseline"
            )
            self.assertEqual(len(state["milestones"]), 2)
            self.assertIn("Beat-HMM", human_wave_title("wave23b_pivot4b_beathmm_t050"))
            self.assertIn("DDCL 3072u", human_lane_title("k4_ddcl_mert_3072u_kdv12"))


if __name__ == "__main__":
    unittest.main()
