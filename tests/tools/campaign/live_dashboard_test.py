from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

from tools.campaign.live_dashboard_data import (
    build_state_payload,
    extract_run_record,
    human_lane_title,
    human_wave_title,
    parse_colab_probe,
)
from tools.campaign.live_dashboard_ui import render_dashboard_html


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

    def test_live_dashboard_data_helpers_branches(self) -> None:
        from tools.campaign import live_dashboard_data as ldd

        self.assertIn(
            "Subslot", human_wave_title("wave99_expbias_subslot_trissl_kdv11_beatv3")
        )
        self.assertIn("KDv10", human_wave_title("ood_wave10_kdv10_beatv2"))
        self.assertIn("Calibration", human_wave_title("wave11_cal"))
        self.assertEqual(human_wave_title("custom_wave"), "custom wave")
        self.assertEqual(human_lane_title("idle"), "Idle")
        self.assertIn(
            "ExpBias + HoldSpan",
            human_lane_title("s1_gla_expbias_subslot_tri_ssl_kdv11"),
        )
        self.assertIn("Dual-SSL", human_lane_title("k4_deltanet_dual_ssl_kdv9"))
        self.assertIn("OMAR+MuQ", human_lane_title("k4_itgpt_omar_muq"))
        self.assertEqual(ldd.short_wave_label("v4_baseline"), "W4 base")
        self.assertEqual(
            ldd.short_wave_label("custom_experiment_name"), "custom_experim"
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            e2e = root / "experiments" / "e2e"
            (e2e / "bad_json").mkdir(parents=True)
            (e2e / "bad_json" / "eval_e2e.json").write_text("{bad", encoding="utf-8")
            (e2e / "no_score").mkdir(parents=True)
            (e2e / "no_score" / "eval_e2e.json").write_text(
                '{"modes":{}}', encoding="utf-8"
            )
            (e2e / "small_id").mkdir(parents=True)
            (e2e / "small_id" / "eval_e2e.json").write_text(
                '{"modes":{"e2e":{"e2e_score":0.5,"n_songs":5}}}', encoding="utf-8"
            )
            (e2e / "ood_small").mkdir(parents=True)
            (e2e / "ood_small" / "eval_e2e.json").write_text(
                '{"modes":{"e2e":{"e2e_score":0.5,"n_songs":2}}}', encoding="utf-8"
            )
            (e2e / "speed2_run").mkdir(parents=True)
            (e2e / "speed2_run" / "eval_e2e.json").write_text(
                '{"modes":{"e2e":{"e2e_score":0.5,"n_songs":40}}}', encoding="utf-8"
            )
            self.assertEqual(ldd.load_e2e_runs(root), ([], [], []))

            burn_p = root / "_tmp" / "latest_burn.json"
            burn_p.parent.mkdir(parents=True)
            burn_p.write_text('{"totals":{"eq_per_hr":10}}', encoding="utf-8")
            self.assertEqual(ldd.load_burn(root)["eq_per_hr"], 10.0)
            burn_p.write_text("{bad", encoding="utf-8")
            self.assertEqual(ldd.load_burn(root), {})

            meta_p = root / "_tmp" / "meta_history.jsonl"
            meta_p.write_text("\n\n", encoding="utf-8")
            self.assertEqual(ldd.load_meta_latest(root), {})
            meta_p.write_text('{"x":1}\n', encoding="utf-8")
            self.assertEqual(ldd.load_meta_latest(root), {"x": 1})
            meta_p.write_text("{bad\n", encoding="utf-8")
            self.assertEqual(ldd.load_meta_latest(root), {})

            probe = (
                "header line before section\n"
                "=== l4 ===\n"
                "LOG: /c/r/run_x/train.log (age=5s, eps=2) [STALE-LOG-WARN]\n"
                "[ep 003/010] val_loss=0.8 val_slot_f1=0.9 gpu=12.0s\n"
            )
            lanes = parse_colab_probe(probe)
            self.assertEqual(lanes[0]["status"], "stale")
            self.assertIn("F1 0.9", lanes[0]["summary"])
            self.assertIn("12s/ep", lanes[0]["summary"])

            state = build_state_payload(root, deadline_iso="2026-12-08T21:28:00-06:00")
            self.assertEqual(state["id_runs"], [])
            # Trigger milestones with both E2E and Hold gains.
            ms = ldd._extract_milestones(
                [
                    {
                        "name": "w1",
                        "title": "W1",
                        "e2e_score": 0.5,
                        "matched_hold_f1": 0.2,
                        "label": "W1",
                        "started_utc": "",
                        "mtime": 0.0,
                        "ev_f1_20ms": 0.5,
                        "matched_note_kind_acc": 0.5,
                    },
                    {
                        "name": "w2",
                        "title": "W2",
                        "e2e_score": 0.55,
                        "matched_hold_f1": 0.25,
                        "label": "W2",
                        "started_utc": "",
                        "mtime": 1.0,
                        "ev_f1_20ms": 0.5,
                        "matched_note_kind_acc": 0.5,
                    },
                    {
                        "name": "w3",
                        "title": "W3",
                        "e2e_score": 0.55,
                        "matched_hold_f1": 0.25,
                        "label": "W3",
                        "started_utc": "",
                        "mtime": 2.0,
                        "ev_f1_20ms": 0.5,
                        "matched_note_kind_acc": 0.5,
                    },
                    {
                        "name": "w4",
                        "title": "W4",
                        "e2e_score": 0.55,
                        "matched_hold_f1": 0.28,
                        "label": "W4",
                        "started_utc": "",
                        "mtime": 3.0,
                        "ev_f1_20ms": 0.5,
                        "matched_note_kind_acc": 0.5,
                    },
                    {
                        "name": "w5",
                        "title": "W5",
                        "e2e_score": 0.56,
                        "matched_hold_f1": 0.28,
                        "label": "W5",
                        "started_utc": "",
                        "mtime": 4.0,
                        "ev_f1_20ms": 0.5,
                        "matched_note_kind_acc": 0.5,
                    },
                ],
                "id",
            )
            self.assertEqual(len(ms), 4)
            self.assertIn("Hold", ms[1]["reason"])
            self.assertIn("Hold", ms[2]["reason"])
            self.assertNotIn("Hold", ms[3]["reason"])

            # Cover remaining branch paths in human_wave_title, short_wave_label, parse_colab_probe.
            self.assertEqual(human_wave_title("wave5_plain"), "W5")
            self.assertIn("Beat-HMM", human_wave_title("wave5_beathmm_kdv12"))
            self.assertEqual(ldd.short_wave_label("wave24_foo"), "W24")
            self.assertEqual(
                parse_colab_probe("=== t4 ===\nLOG: x.log\n")[0]["status"],
                "idle",
            )

    def test_live_dashboard_http_handler_and_main(self) -> None:
        import threading
        from http.server import ThreadingHTTPServer
        from unittest import mock
        from urllib import error, request

        from tools.campaign import live_dashboard

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            script = root / "scripts" / "colab_probe.sh"
            script.parent.mkdir(parents=True)
            script.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")

            import subprocess

            with (
                mock.patch.object(
                    live_dashboard.time,
                    "sleep",
                    side_effect=KeyboardInterrupt,
                    autospec=True,
                ),
                mock.patch.object(
                    live_dashboard.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess(
                        [],
                        0,
                        "=== l4 ===\nLOG: /c/r/run_a/train.log (age=1s, eps=1)\n",
                        "",
                    ),
                    autospec=True,
                ),
            ):
                cache_ok = live_dashboard._ColabProbeCache(root, interval_sec=1.0)
                cache_ok._thread.join(timeout=2.0)
            lanes_ok, ts_ok = cache_ok.snapshot()
            self.assertEqual(len(lanes_ok), 1)
            self.assertTrue(ts_ok)

            with (
                mock.patch.object(
                    live_dashboard.time,
                    "sleep",
                    side_effect=KeyboardInterrupt,
                    autospec=True,
                ),
                mock.patch.object(
                    live_dashboard.subprocess,
                    "run",
                    side_effect=OSError("no bash"),
                    autospec=True,
                ),
            ):
                cache = live_dashboard._ColabProbeCache(root, interval_sec=1.0)
                cache._thread.join(timeout=2.0)
            script.unlink()
            with mock.patch.object(
                live_dashboard.time,
                "sleep",
                side_effect=KeyboardInterrupt,
                autospec=True,
            ):
                cache_missing = live_dashboard._ColabProbeCache(root, interval_sec=1.0)
                cache_missing._thread.join(timeout=2.0)

            handler_cls = live_dashboard.make_handler(
                root, "2026-12-08T21:28:00-06:00", cache
            )
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                with request.urlopen(f"http://127.0.0.1:{port}/") as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertIn(b"StepCOVNet Live Dashboard", resp.read())
                with request.urlopen(f"http://127.0.0.1:{port}/api/state") as resp:
                    self.assertEqual(resp.status, 200)
                    payload = json.loads(resp.read().decode("utf-8"))
                    self.assertIn("id_runs", payload)
                with self.assertRaises(error.HTTPError) as ctx:
                    request.urlopen(f"http://127.0.0.1:{port}/missing")
                self.assertEqual(ctx.exception.code, 404)
            finally:
                server.shutdown()
                server.server_close()
                t.join(timeout=2.0)

            fake_srv = mock.create_autospec(ThreadingHTTPServer, instance=True)
            fake_srv.serve_forever.side_effect = KeyboardInterrupt
            with (
                mock.patch.object(
                    live_dashboard,
                    "ThreadingHTTPServer",
                    return_value=fake_srv,
                    autospec=True,
                ),
                mock.patch.object(live_dashboard.threading, "Thread", autospec=True),
            ):
                self.assertEqual(live_dashboard.main(["--port", "0"]), 0)
            fake_srv.server_close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
