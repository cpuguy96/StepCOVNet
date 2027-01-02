from __future__ import annotations

import json
import os
import pathlib
import subprocess
import tempfile
import threading
import time
import unittest
from http import server as http_server
from unittest import mock
from urllib import error as urllib_error
from urllib import request as urllib_request

from tools.campaign import (
    live_dashboard,
    live_dashboard_data,
    live_dashboard_js,
    live_dashboard_ui,
)


def _write_fixture_workspace(root: pathlib.Path, swarm_dir: pathlib.Path) -> None:
    # Real E2E JSONs with per_song
    base_e2e = root / "experiments" / "e2e" / "baseline_head" / "e2e_id_mg.json"
    base_e2e.parent.mkdir(parents=True)
    base_e2e.write_text(
        json.dumps(
            {
                "run_name": "baseline_head",
                "started_utc": "2026-12-28T08:00:00Z",
                "modes": {
                    "e2e": {
                        "n_songs": 20,
                        "n_charts": 40,
                        "e2e_score": 0.9000,
                        "ev_f1_20ms": 0.8500,
                        "matched_note_kind_acc": 0.7700,
                        "guardrails_pass": True,
                        "per_song": {
                            "pack/s1": {"e2e_score": 0.88, "ev_f1_20ms": 0.84},
                            "pack/s2": {"e2e_score": 0.92, "ev_f1_20ms": 0.89},
                        },
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    cand_e2e = root / "_tmp" / "e2e_cand_id_mg.json"
    cand_e2e.parent.mkdir(parents=True)
    cand_e2e.write_text(
        json.dumps(
            {
                "run_name": "cand_id_mg",
                "started_utc": "2026-12-28T09:00:00Z",
                "modes": {
                    "e2e": {
                        "n_songs": 20,
                        "n_charts": 40,
                        "e2e_score": 0.9060,
                        "ev_f1_20ms": 0.8580,
                        "matched_note_kind_acc": 0.7800,
                        "guardrails_pass": True,
                        "per_song": {
                            "pack/s1": {"e2e_score": 0.90, "ev_f1_20ms": 0.86},
                            "pack/s2": {"e2e_score": 0.91, "ev_f1_20ms": 0.88},
                        },
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    # Local training log with overtraining tail
    s2a_lines = [
        f"[ep {i:03d}/010] tr_ce={0.5 - i * 0.03:.4f} val_nll={0.42 - i * 0.015 if i <= 3 else 0.375 + (i - 3) * 0.015:.4f} gpu=35.0s"
        for i in range(1, 11)
    ]
    (root / "_tmp" / "stage2a_test.log").write_text(
        "\n".join(s2a_lines) + "\n", encoding="utf-8"
    )
    (root / "_tmp" / "latest_burn.json").write_text(
        json.dumps(
            {
                "until_utc": "2026-12-28T10:00:00Z",
                "totals": {
                    "calls_per_hr": 50,
                    "eq_per_hr": 2_500_000,
                    "cache_hit_pct": 88.5,
                },
                "by_agent": {"coordinator": {"ctx_tokens": 40000}},
            }
        ),
        encoding="utf-8",
    )
    (root / "_tmp" / "meta_history.jsonl").write_text(
        '{"ts_utc":"2026-12-28T10:00:00Z"}\n{bad\n', encoding="utf-8"
    )
    (root / "_tmp" / "axis_owners.json").write_text(
        '{"stage1":"lane-gpu"}', encoding="utf-8"
    )

    # Swarm fixture
    swarm_dir.mkdir(parents=True)
    (swarm_dir / "plan.json").write_text(
        json.dumps({"goal": {"title": "Test Mission"}, "tasks": {"lane-gpu": "Train"}}),
        encoding="utf-8",
    )
    (swarm_dir / "members.json").write_text(
        json.dumps(
            {
                "title": "Test Swarm",
                "members": {
                    "coordinator": {"role": "coordinator", "wake_mode": "working"},
                    "lane-gpu": {"role": "worker", "wake_mode": "mentions"},
                },
            }
        ),
        encoding="utf-8",
    )
    (swarm_dir / "board.jsonl").write_text(
        json.dumps({"seq": 1, "agent": "lane-gpu", "text": "[done] Stage-1 +10b"})
        + "\n",
        encoding="utf-8",
    )


class LiveDashboardDataAndUiTest(unittest.TestCase):
    def test_ring_buffer_meminfo_and_loaders(self) -> None:
        ring = live_dashboard_data.HardwareRingBuffer(maxlen=10)
        sample = ring.push(
            system={
                "gpu": {"util_pct": 75.0, "vram_used_mb": 4096.0},
                "mem": {"avail_mb": 8192},
            },
            cu_balance=210.5,
            eq_per_hr=3_200_000.0,
            ts=100.0,
        )
        self.assertEqual(sample["vram_gib"], 4.0)
        self.assertEqual(sample["ram_free_gib"], 8.0)
        self.assertEqual(sample["cu_balance"], 210.5)
        self.assertEqual(sample["eq_m_per_hr"], 3.2)
        self.assertEqual(len(ring.snapshot()), 1)

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            self.assertIsNone(live_dashboard_data.read_proc_meminfo(root / "missing"))
            mem_f = root / "meminfo"
            mem_f.write_text(
                "MalformedLine\n"
                "MemTotal:       16384000 kB\nMemAvailable:    8192000 kB\n"
                "SwapTotal:       2048000 kB\nSwapFree:        1024000 kB\n",
                encoding="utf-8",
            )
            parsed = live_dashboard_data.read_proc_meminfo(mem_f)
            assert parsed is not None
            self.assertEqual(parsed["total_mb"], 16000)
            self.assertEqual(parsed["avail_mb"], 8000)
            self.assertEqual(parsed["swap_used_mb"], 1000)

            bad_mem = root / "bad_mem"
            bad_mem.write_text("Other: 123 kB\n", encoding="utf-8")
            self.assertIsNone(live_dashboard_data.read_proc_meminfo(bad_mem))
            with mock.patch.object(
                pathlib.Path, "read_text", side_effect=OSError("io"), autospec=True
            ):
                self.assertIsNone(live_dashboard_data.read_proc_meminfo(mem_f))

            # Empty/corrupt burn, meta_history, axis_owners (isolated from host state)
            no_legacy = root / "no_legacy"
            with mock.patch.dict(
                os.environ,
                {"STEPCOVNET_CAMPAIGN_STATE_DIR": str(root / "no_state")},
                clear=False,
            ):
                self.assertEqual(
                    live_dashboard_data.load_burn(root, legacy_dir=no_legacy), {}
                )
                self.assertEqual(
                    live_dashboard_data.load_meta_history(root, legacy_dir=no_legacy),
                    [],
                )
                self.assertEqual(
                    live_dashboard_data.load_meta_history(
                        root, limit=0, legacy_dir=no_legacy
                    ),
                    [],
                )
                self.assertEqual(
                    live_dashboard_data.load_axis_owners(root, legacy_dir=no_legacy), {}
                )
                # Legacy fallback works when repo-local and persistent files are absent.
                no_legacy.mkdir()
                (no_legacy / "swarm_burn_latest.json").write_text(
                    '{"totals": {"eq_per_hr": 50.0}}', encoding="utf-8"
                )
                (no_legacy / "swarm_axis_owners.json").write_text(
                    '{"axis_a": "coder-1"}', encoding="utf-8"
                )
                self.assertEqual(
                    live_dashboard_data.load_burn(root, legacy_dir=no_legacy)[
                        "eq_per_hr"
                    ],
                    50.0,
                )
                self.assertEqual(
                    live_dashboard_data.load_axis_owners(root, legacy_dir=no_legacy),
                    {"axis_a": "coder-1"},
                )
                # Persistent campaign dir overrides legacy fallback.
                pers = root / "no_state"
                pers.mkdir()
                (pers / "swarm_burn_latest.json").write_text(
                    '{"totals": {"eq_per_hr": 99.0}}', encoding="utf-8"
                )
                (pers / "swarm_axis_owners.json").write_text(
                    '{"axis_a": "coder-2"}', encoding="utf-8"
                )
                self.assertEqual(
                    live_dashboard_data.load_burn(root, legacy_dir=no_legacy)[
                        "eq_per_hr"
                    ],
                    99.0,
                )
                self.assertEqual(
                    live_dashboard_data.load_axis_owners(root, legacy_dir=no_legacy),
                    {"axis_a": "coder-2"},
                )
                # Newer persistent state overrides stale repo-local _tmp files,
                # and corrupt _tmp files fall back cleanly to valid persistent state.
                (root / "_tmp").mkdir()
                stale_burn = root / "_tmp" / "latest_burn.json"
                stale_burn.write_text(
                    '{"totals": {"eq_per_hr": 12.0}}', encoding="utf-8"
                )
                os.utime(stale_burn, (1_000_000_000, 1_000_000_000))
                self.assertEqual(
                    live_dashboard_data.load_burn(root, legacy_dir=no_legacy)[
                        "eq_per_hr"
                    ],
                    99.0,
                )
                # Persistent meta_history (multi-line JSONL!) overrides older 1-line legacy & _tmp.
                stale_hist = root / "_tmp" / "meta_history.jsonl"
                stale_hist.write_text('{"src":"stale"}\n', encoding="utf-8")
                os.utime(stale_hist, (1_000_000_000, 1_000_000_000))
                leg_hist = no_legacy / "meta_history.jsonl"
                leg_hist.write_text('{"src":"legacy_old"}\n', encoding="utf-8")
                os.utime(leg_hist, (1_500_000_000, 1_500_000_000))
                pers_hist = pers / "meta_history.jsonl"
                pers_hist.write_text(
                    '{"src":"pers1"}\n{"src":"pers2"}\n{bad\n', encoding="utf-8"
                )
                os.utime(pers_hist, (1_800_000_000, 1_800_000_000))
                self.assertEqual(
                    live_dashboard_data.load_meta_history(root, legacy_dir=no_legacy),
                    [{"src": "pers1"}, {"src": "pers2"}],
                )
                # Newer multi-line legacy overrides older persistent; corrupt newer file falls back!
                leg_hist.write_text(
                    '{"src":"leg1"}\n{"src":"leg2"}\n', encoding="utf-8"
                )
                os.utime(leg_hist, (1_900_000_000, 1_900_000_000))
                self.assertEqual(
                    live_dashboard_data.load_meta_history(root, legacy_dir=no_legacy),
                    [{"src": "leg1"}, {"src": "leg2"}],
                )
                stale_hist.write_text("{corrupt\n[]\n", encoding="utf-8")
                os.utime(stale_hist, (2_000_000_000, 2_000_000_000))
                self.assertEqual(
                    live_dashboard_data.load_meta_history(root, legacy_dir=no_legacy),
                    [{"src": "leg1"}, {"src": "leg2"}],
                )
                # Non-UTF-8 corrupt newer JSONL must not crash /api/state; falls back cleanly.
                stale_hist.write_bytes(b"\xff\xfe\xfd\n")
                os.utime(stale_hist, (2_050_000_000, 2_050_000_000))
                self.assertEqual(
                    live_dashboard_data.load_meta_history(root, legacy_dir=no_legacy),
                    [{"src": "leg1"}, {"src": "leg2"}],
                )
                # Newer corrupt/empty burn falls back to valid older burn; warnings: null normalizes cleanly.
                (pers / "swarm_burn_latest.json").write_text(
                    '{"totals": {"eq_per_hr": 77.0}, "warnings": null}',
                    encoding="utf-8",
                )
                os.utime(
                    pers / "swarm_burn_latest.json", (1_800_000_000, 1_800_000_000)
                )
                stale_burn.write_text("{}", encoding="utf-8")
                os.utime(stale_burn, (2_000_000_000, 2_000_000_000))
                fb_burn = live_dashboard_data.load_burn(root, legacy_dir=no_legacy)
                self.assertEqual(fb_burn["eq_per_hr"], 77.0)
                self.assertEqual(fb_burn["warnings"], [])
                # Empty/corrupt everywhere + directory masquerading as candidate file returns empty cleanly.
                (pers / "swarm_burn_latest.json").unlink()
                (pers / "swarm_axis_owners.json").unlink()
                pers_hist.unlink()
                leg_hist.unlink()
                (no_legacy / "swarm_burn_latest.json").unlink()
                (no_legacy / "swarm_axis_owners.json").unlink()
                (pers / "swarm_burn_latest.json").mkdir()
                stale_burn.write_text("[]", encoding="utf-8")
                self.assertEqual(
                    live_dashboard_data.load_burn(root, legacy_dir=no_legacy), {}
                )
                (pers / "swarm_burn_latest.json").rmdir()
                stale_burn.write_text("{bad", encoding="utf-8")
                self.assertEqual(
                    live_dashboard_data.load_burn(root, legacy_dir=no_legacy), {}
                )
                stale_burn.write_text(
                    '{"totals": {"eq_per_hr": "nan_bad"}}', encoding="utf-8"
                )
                self.assertEqual(
                    live_dashboard_data.load_burn(root, legacy_dir=no_legacy), {}
                )
                (root / "_tmp" / "axis_owners.json").write_text(
                    "{bad", encoding="utf-8"
                )
                self.assertEqual(
                    live_dashboard_data.load_axis_owners(root, legacy_dir=no_legacy), {}
                )
                stale_hist.write_text("[]\n", encoding="utf-8")
                self.assertEqual(
                    live_dashboard_data.load_meta_history(root, legacy_dir=no_legacy),
                    [],
                )
                with mock.patch.object(
                    pathlib.Path, "read_text", side_effect=OSError("io"), autospec=True
                ):
                    self.assertEqual(
                        live_dashboard_data.load_meta_history(
                            root, legacy_dir=no_legacy
                        ),
                        [],
                    )

            # collect_system_snapshot with mocked subprocess output
            def _fake_run(
                cmd: list[str], **_kwargs: object
            ) -> subprocess.CompletedProcess[str]:
                if cmd[0] == "nvidia-smi":
                    return subprocess.CompletedProcess(
                        cmd, 0, "RTX 2080, 42, 3000, 8192, 65, bad_w\n", ""
                    )
                if cmd[0] == "lslocks":
                    return subprocess.CompletedProcess(
                        cmd,
                        0,
                        "python 10 /tmp/stepcovnet_gpu.lock\nother 2 /tmp/x\n",
                        "",
                    )
                if cmd[0] == "ps":
                    rows = [
                        f"10{i} 10 2 01:00 python stepcovnet_job_{i}" for i in range(10)
                    ]
                    rows.append(
                        "999 40 5 00:10 python /home/cpuguy/StepCOVNet/scripts/eval_e2e_charts.py"
                    )
                    return subprocess.CompletedProcess(cmd, 0, "\n".join(rows), "")
                if cmd[0] == "git" and "status" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, " M foo.py\n", "")
                return subprocess.CompletedProcess(cmd, 0, "abc1234\n", "")

            with (
                mock.patch.object(
                    live_dashboard_data.subprocess,
                    "run",
                    side_effect=_fake_run,
                    autospec=True,
                ),
                mock.patch.object(
                    live_dashboard_data.campaign_git_state,
                    "probe_git_state",
                    return_value={
                        "upstream": "origin/master",
                        "commits_ahead": 3,
                        "hours_since_push": 0.2,
                        "raw_commits_ahead": 4,
                        "superseded_commits_ahead": 1,
                    },
                    autospec=True,
                ),
            ):
                sys_snap = live_dashboard_data.collect_system_snapshot(root)
            self.assertEqual(sys_snap["gpu"]["name"], "RTX 2080")
            self.assertNotIn("power_w", sys_snap["gpu"])
            self.assertEqual(len(sys_snap["locks"]), 1)
            self.assertEqual(len(sys_snap["active_procs"]), 8)
            self.assertIn("eval_e2e_charts.py", sys_snap["active_procs"][0])
            self.assertEqual(sys_snap["git"]["ahead_of_origin"], 3)
            self.assertEqual(sys_snap["git"]["raw_ahead_of_origin"], 4)
            self.assertEqual(sys_snap["git"]["superseded_ahead"], 1)
            self.assertEqual(sys_snap["git"]["dirty_count"], 1)

            # Cover failing/short nvidia-smi, 5-field nvidia-smi, failing lslocks/ps, and small ps output
            def _fake_run_min(
                cmd: list[str], **_kwargs: object
            ) -> subprocess.CompletedProcess[str]:
                if cmd[0] == "nvidia-smi":
                    return subprocess.CompletedProcess(
                        cmd, 0, "RTX 2080, 10, 1000, 8192, 50\n", ""
                    )
                if cmd[0] == "ps":
                    return subprocess.CompletedProcess(cmd, 0, "1 0 0 00:01 init\n", "")
                return subprocess.CompletedProcess(cmd, 1, "", "err")

            with (
                mock.patch.object(
                    live_dashboard_data.subprocess,
                    "run",
                    side_effect=_fake_run_min,
                    autospec=True,
                ),
                mock.patch.object(
                    live_dashboard_data.campaign_git_state,
                    "probe_git_state",
                    return_value=None,
                    autospec=True,
                ),
            ):
                sys_min = live_dashboard_data.collect_system_snapshot(root)
            self.assertEqual(sys_min["gpu"]["temp_c"], 50.0)
            self.assertEqual(sys_min["active_procs"], [])
            self.assertIsNone(sys_min["git"]["ahead_of_origin"])

            with (
                mock.patch.object(
                    live_dashboard_data.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess([], 0, "bad,cols\n", ""),
                    autospec=True,
                ),
                mock.patch.object(
                    live_dashboard_data.campaign_git_state,
                    "probe_git_state",
                    return_value=None,
                    autospec=True,
                ),
            ):
                sys_short = live_dashboard_data.collect_system_snapshot(root)
            self.assertIsNone(sys_short["gpu"])

            with (
                mock.patch.object(
                    live_dashboard_data.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess([], 1, "", ""),
                    autospec=True,
                ),
                mock.patch.object(
                    live_dashboard_data.campaign_git_state,
                    "probe_git_state",
                    return_value=None,
                    autospec=True,
                ),
            ):
                sys_fail = live_dashboard_data.collect_system_snapshot(root)
            self.assertIsNone(sys_fail["gpu"])

            rc, _ = live_dashboard_data._run_cmd(["/nonexistent/cmd"])
            self.assertEqual(rc, 1)

    def test_ui_and_js_loaders(self) -> None:
        html_ext = live_dashboard_ui.render_dashboard_html(inline=False)
        self.assertIn("StepCOVNet Mission Control", html_ext)
        self.assertIn("/assets/styles.css", html_ext)

        html_inline = live_dashboard_ui.render_dashboard_html(inline=True)
        self.assertIn("<style>", html_inline)
        self.assertIn("DashCharts", html_inline)
        self.assertIn("DashViews", html_inline)

        js_bundle = live_dashboard_js.load_dashboard_js()
        self.assertIn("drawTrajectoryCanvas", js_bundle)
        self.assertIn("drawTrainingCurvesCanvas", js_bundle)


class LiveDashboardServerTest(unittest.TestCase):
    def test_http_endpoints_end_to_end_and_cli_main(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "repo"
            swarm_dir = pathlib.Path(tmp) / "swarm"
            _write_fixture_workspace(root, swarm_dir)

            store = live_dashboard.TelemetryStore(
                root,
                swarm_dir_arg=str(swarm_dir),
                enable_colab_probe=False,
                start_threads=False,
            )
            # Attach one remote session run to test /api/log on remote: prefix
            store._colab["sessions"] = [
                {
                    "session": "gpu_t4",
                    "variant": "GPU",
                    "accelerator": "T4",
                    "ok": True,
                    "runs": [
                        {
                            "id": "remote:gpu_t4:s1_run",
                            "source": "Colab GPU (T4)",
                            "run_name": "s1_run",
                            "stage": "stage1",
                            "status": "RUNNING",
                            "epochs": [{"ep": 2, "total": 10}],
                            "raw_tail": ["remote line 1", "remote line 2"],
                        }
                    ],
                }
            ]
            store.refresh_local_once()

            handler_cls = live_dashboard.make_handler(store)
            server = http_server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
            port = server.server_address[1]
            t = threading.Thread(
                target=server.serve_forever,
                kwargs={"poll_interval": 0.01},
                daemon=True,
            )
            t.start()
            base_url = f"http://127.0.0.1:{port}"
            try:
                with urllib_request.urlopen(f"{base_url}/") as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertIn(b"StepCOVNet Mission Control", resp.read())

                with urllib_request.urlopen(f"{base_url}/assets/styles.css") as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertIn("text/css", resp.headers["Content-Type"])

                with urllib_request.urlopen(f"{base_url}/assets/app.js") as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertIn("javascript", resp.headers["Content-Type"])

                # Unknown asset extension & missing asset & traversal
                with self.assertRaises(urllib_error.HTTPError) as ctx_404:
                    urllib_request.urlopen(f"{base_url}/assets/nope.js")
                self.assertEqual(ctx_404.exception.code, 404)

                with self.assertRaises(urllib_error.HTTPError) as ctx_403:
                    urllib_request.urlopen(f"{base_url}/assets/..%5Csecret")
                self.assertEqual(ctx_403.exception.code, 403)

                with self.assertRaises(urllib_error.HTTPError) as ctx_enc:
                    urllib_request.urlopen(f"{base_url}/assets/%2e%2e%2fsecret")
                self.assertEqual(ctx_enc.exception.code, 403)

                # /api/state verifies overtrain detection + swarm + E2E
                with urllib_request.urlopen(f"{base_url}/api/state") as resp:
                    self.assertEqual(resp.status, 200)
                    st = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(st["schema_version"], 2)
                self.assertEqual(st["swarm"]["title"], "Test Swarm")
                s2a = next(
                    r for r in st["training_runs"] if r["id"] == "tmp:stage2a_test"
                )
                self.assertTrue(s2a["overtrain"]["flag"])

                # /api/log local, remote, and 404
                with urllib_request.urlopen(
                    f"{base_url}/api/log?id=tmp:stage2a_test&lines=5"
                ) as resp:
                    log_res = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(len(log_res["lines"]), 5)

                with urllib_request.urlopen(
                    f"{base_url}/api/log?id=remote:gpu_t4:s1_run&lines=5"
                ) as resp:
                    rem_res = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(rem_res["lines"], ["remote line 1", "remote line 2"])

                for bad_log_id in ("remote:missing", "tmp:missing"):
                    with self.assertRaises(urllib_error.HTTPError) as ctx_log:
                        urllib_request.urlopen(f"{base_url}/api/log?id={bad_log_id}")
                    self.assertEqual(ctx_log.exception.code, 404)

                # /api/diff valid + 404
                diff_url = (
                    f"{base_url}/api/diff?"
                    "base=experiments/e2e/baseline_head/e2e_id_mg.json"
                    "&cand=_tmp/e2e_cand_id_mg.json"
                )
                with urllib_request.urlopen(diff_url) as resp:
                    diff_res = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(diff_res["summary"]["matched_songs"], 2)
                self.assertAlmostEqual(diff_res["summary"]["e2e_delta_bps"], 60.0)

                with self.assertRaises(urllib_error.HTTPError) as ctx_diff:
                    urllib_request.urlopen(f"{base_url}/api/diff?base=x&cand=y")
                self.assertEqual(ctx_diff.exception.code, 404)

                # POST /api/probe (202) and POST /unknown (404) and GET /unknown (404)
                req = urllib_request.Request(f"{base_url}/api/probe", method="POST")
                with urllib_request.urlopen(req) as resp:
                    self.assertEqual(resp.status, 202)

                req_bad = urllib_request.Request(f"{base_url}/unknown", method="POST")
                with self.assertRaises(urllib_error.HTTPError) as ctx_p404:
                    urllib_request.urlopen(req_bad)
                self.assertEqual(ctx_p404.exception.code, 404)

                with self.assertRaises(urllib_error.HTTPError) as ctx_g404:
                    urllib_request.urlopen(f"{base_url}/unknown")
                self.assertEqual(ctx_g404.exception.code, 404)

                # Unknown binary asset + .html asset + subdir 404 + symlink escape + resolve OSError
                custom_asset = root / "custom.unknownext"
                custom_asset.write_bytes(b"abc")
                html_asset = root / "snippet.html"
                html_asset.write_text("<p>ok</p>", encoding="utf-8")
                (root / "subdir").mkdir(exist_ok=True)
                outside_asset = (
                    pathlib.Path(tempfile.gettempdir()) / "stepcovnet_asset_escape.txt"
                )
                outside_asset.write_text("nope", encoding="utf-8")
                escape_link = root / "escape.txt"
                escape_link.symlink_to(outside_asset)
                h_custom = live_dashboard.make_handler(store, assets_dir=root)
                s2 = http_server.ThreadingHTTPServer(("127.0.0.1", 0), h_custom)
                t2 = threading.Thread(
                    target=s2.serve_forever,
                    kwargs={"poll_interval": 0.01},
                    daemon=True,
                )
                t2.start()
                try:
                    with urllib_request.urlopen(
                        f"http://127.0.0.1:{s2.server_address[1]}/assets/custom.unknownext"
                    ) as resp:
                        self.assertEqual(resp.status, 200)
                        self.assertIn("octet-stream", resp.headers["Content-Type"])
                    with urllib_request.urlopen(
                        f"http://127.0.0.1:{s2.server_address[1]}/assets/snippet.html"
                    ) as resp:
                        self.assertEqual(resp.status, 200)
                        self.assertIn("text/html", resp.headers["Content-Type"])
                    with self.assertRaises(urllib_error.HTTPError) as ctx_dir:
                        urllib_request.urlopen(
                            f"http://127.0.0.1:{s2.server_address[1]}/assets/subdir"
                        )
                    self.assertEqual(ctx_dir.exception.code, 404)
                    with self.assertRaises(urllib_error.HTTPError) as ctx_esc:
                        urllib_request.urlopen(
                            f"http://127.0.0.1:{s2.server_address[1]}/assets/escape.txt"
                        )
                    self.assertEqual(ctx_esc.exception.code, 403)
                    with (
                        mock.patch.object(
                            pathlib.Path,
                            "resolve",
                            side_effect=OSError("bad path"),
                            autospec=True,
                        ),
                        self.assertRaises(urllib_error.HTTPError) as ctx_os,
                    ):
                        urllib_request.urlopen(
                            f"http://127.0.0.1:{s2.server_address[1]}/assets/snippet.html"
                        )
                    self.assertEqual(ctx_os.exception.code, 403)
                finally:
                    s2.shutdown()
                    s2.server_close()
                    t2.join(timeout=2.0)
                    outside_asset.unlink(missing_ok=True)
            finally:
                server.shutdown()
                server.server_close()
                t.join(timeout=2.0)
                store.stop()

            # Cover live background-thread lifecycle, trigger_probe wakeup, and stop.
            fake_sys: dict[str, object] = {"locks": [], "active_procs": [], "git": {}}
            probe_calls = 0
            first_probe, second_probe = threading.Event(), threading.Event()

            def _fake_probe(_repo: pathlib.Path) -> dict[str, object]:
                nonlocal probe_calls
                probe_calls += 1
                (first_probe if probe_calls == 1 else second_probe).set()
                return {"status": "ok", "sessions": [], "probe_lanes": []}

            with (
                mock.patch.object(
                    live_dashboard.live_dashboard_data,
                    "collect_system_snapshot",
                    return_value=fake_sys,
                    autospec=True,
                ),
                mock.patch.object(
                    live_dashboard.live_dashboard_colab,
                    "probe_colab_sessions",
                    side_effect=_fake_probe,
                    autospec=True,
                ),
            ):
                store2 = live_dashboard.TelemetryStore(
                    root,
                    swarm_dir_arg="none",
                    enable_colab_probe=True,
                    start_threads=True,
                )
                try:
                    self.assertEqual(len(store2._threads), 2)
                    self.assertTrue(first_probe.wait(timeout=10.0))
                    store2.trigger_probe()
                    self.assertTrue(second_probe.wait(timeout=10.0))
                finally:
                    store2.stop()
                    for th in store2._threads:
                        th.join(timeout=10.0)
                self.assertTrue(all(not th.is_alive() for th in store2._threads))

                # Deterministic loop body + exception-survival tests (no live threads).
                def _det_store(colab: bool) -> live_dashboard.TelemetryStore:
                    return live_dashboard.TelemetryStore(
                        root,
                        swarm_dir_arg="none",
                        enable_colab_probe=colab,
                        start_threads=False,
                    )

                store_local = _det_store(False)
                store_local._local_interval = 0.0
                local_calls = 0

                def _local_step() -> dict[str, object]:
                    nonlocal local_calls
                    local_calls += 1
                    if local_calls == 1:
                        return {}
                    store_local.stop()
                    raise RuntimeError("boom local")

                with mock.patch.object(
                    store_local,
                    "refresh_local_once",
                    side_effect=_local_step,
                    autospec=True,
                ):
                    store_local._local_loop()
                self.assertEqual(local_calls, 2)
                self.assertTrue(store_local._stop_event.is_set())

                store_colab = _det_store(True)
                store_colab._colab_interval = 30.0
                colab_calls = 0

                def _colab_step() -> dict[str, object]:
                    nonlocal colab_calls
                    colab_calls += 1
                    if colab_calls == 1:
                        store_colab.trigger_probe()
                        return {}
                    store_colab.stop()
                    store_colab._probe_event.clear()  # lost-wakeup regression guard
                    raise RuntimeError("boom colab")

                with mock.patch.object(
                    store_colab,
                    "refresh_colab_once",
                    side_effect=_colab_step,
                    autospec=True,
                ):
                    t0 = time.monotonic()
                    store_colab._colab_loop()
                    store_colab._colab_loop()  # pre-stopped immediate-exit branch
                self.assertLess(time.monotonic() - t0, 5.0)
                self.assertEqual(colab_calls, 2)
                self.assertTrue(store_colab._stop_event.is_set())

                fake_srv = mock.create_autospec(
                    http_server.ThreadingHTTPServer, instance=True
                )
                fake_srv.serve_forever.side_effect = KeyboardInterrupt
                with mock.patch.object(
                    live_dashboard.http_server,
                    "ThreadingHTTPServer",
                    return_value=fake_srv,
                    autospec=True,
                ):
                    rc = live_dashboard.main(
                        [
                            "--port=0",
                            f"--repo-root={root}",
                            "--swarm-dir=none",
                            "--no-colab-probe",
                        ]
                    )
                self.assertEqual(rc, 0)
                fake_srv.server_close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
