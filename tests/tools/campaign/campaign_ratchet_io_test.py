from __future__ import annotations

import datetime
import json
import os
import pathlib
import subprocess
import tempfile
import types
from unittest import mock

import pytest

from tools.campaign import campaign_ratchet_io as cio
from tools.campaign import campaign_ratchet_spec as cspec


def test_campaign_ratchet_io_edge_branches() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        assert cio._collect_numeric_metrics(None, {"b": True, "x": 1.5}) == {"x": 1.5}
        m_file = root / "m.json"
        m_file.write_text("{}", encoding="utf-8")
        assert cio._load_generic_metrics_record(m_file, {"metrics": {}}) is None
        rec = cio._load_generic_metrics_record(
            m_file, {"metrics": {"e2e_score": 0.9}, "cohort": "invalid"}
        )
        assert rec is not None and rec.cohort == "allpad"

        # Invalid/missing eval_e2e.json.
        assert cio.load_e2e_run_record(root / "missing.json") is None
        bad_schema = root / "bad.json"
        bad_schema.write_text(json.dumps({"schema_version": 999}), encoding="utf-8")
        assert cio.load_e2e_run_record(bad_schema) is None
        no_mode = root / "nomode.json"
        no_mode.write_text(
            json.dumps({"schema_version": "e2e_eval_v1", "modes": {}}), encoding="utf-8"
        )
        assert cio.load_e2e_run_record(no_mode) is None
        # Mode payload present but not dict on direct check via mock row.
        bad_mp = root / "badmp.json"
        bad_mp.write_text(
            json.dumps({"schema_version": "e2e_eval_v1", "modes": {"e2e": "bad"}}),
            encoding="utf-8",
        )
        assert cio.load_e2e_run_record(bad_mp) is None

        # _extract_decode_s_per_chart fallbacks.
        row = mock.create_autospec(cio.e2e_scoreboard.E2eScoreboardRow, instance=True)
        row.n_charts = 4
        row.n_songs = 2
        row.sec_per_song = 10.0
        assert cio._extract_decode_s_per_chart(row, {"sec_per_chart": 3.0}, None) == 3.0
        assert cio._extract_decode_s_per_chart(row, {}, None) == 5.0
        row.sec_per_song = 0.0
        assert cio._extract_decode_s_per_chart(row, {}, None) is None

        # scan_e2e_runs dedup, invalid record skip, and since_hours cutoff.
        e2e_ok = root / "run_old" / "eval_e2e.json"
        e2e_ok.parent.mkdir()
        e2e_ok.write_text(
            json.dumps(
                {
                    "schema_version": "rsi_metrics_v1",
                    "started_utc": "2020-01-01T00:00:00Z",
                    "metrics": {"e2e_score": 0.5},
                }
            ),
            encoding="utf-8",
        )
        e2e_bad = root / "run_bad" / "eval_e2e.json"
        e2e_bad.parent.mkdir()
        e2e_bad.write_text("{bad", encoding="utf-8")
        res_scan = cio.scan_e2e_runs(
            [e2e_ok, e2e_ok, e2e_bad],
            since_hours=1.0,
            now_utc=datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC),
        )
        assert res_scan == {"allpad": [], "ood": []}

        # scan_train_logs dedup, OSError skip, zero steady epochs skip.
        t_log = root / "tl" / "train.log"
        t_log.parent.mkdir()
        t_log.write_text("", encoding="utf-8")
        assert cio.scan_train_logs([t_log, t_log]) == []
        with mock.patch.object(
            cio.audit_train_log_perf,
            "audit_train_log_perf",
            side_effect=OSError("boom"),
            autospec=True,
        ):
            assert cio.scan_train_logs([t_log]) == []

        # extract_burn_summary edge branches.
        assert cio.extract_burn_summary("") is None
        assert cio.extract_burn_summary(root / "no_burn.json") is None
        b_p = root / "b.json"
        b_p.write_text(
            json.dumps(
                {
                    "totals": {"eq_per_hr": 100.0, "watcher_eq_per_hr": 20.0},
                    "by_agent": {
                        "bad": "not-dict",
                        "monitor-dead": {"killed": True, "eq_per_hr": 50.0},
                        "coder": {"eq_per_hr": 50.0},
                        "monitor-live": {"eq_per_hr": 10.0},
                    },
                }
            ),
            encoding="utf-8",
        )
        bs = cio.extract_burn_summary(b_p)
        assert bs is not None and bs["watcher_share_pct"] == 10.0
        b2 = root / "b2.json"
        b2.write_text(
            json.dumps({"totals": {"watcher_burn_share_pct": 5.5}}), encoding="utf-8"
        )
        bs2 = cio.extract_burn_summary(b2)
        assert bs2 is not None and bs2["watcher_share_pct"] == 5.5

        # load_ceilings_registry & load_owners_registry edge branches.
        assert cio.load_ceilings_registry("") == {}
        assert cio.load_ceilings_registry(root / "no.json") == {}
        c_p = root / "c.json"
        c_p.write_text(
            json.dumps({"bad": "x", "empty": {}, "ok": {"wall": "w"}}), encoding="utf-8"
        )
        assert "ok" in cio.load_ceilings_registry(c_p)
        assert cio.load_owners_registry("") == {}
        assert cio.load_owners_registry(root / "no.json") == {}

        # probe_git_state error & fallback paths.
        with mock.patch.object(
            cio.subprocess, "run", side_effect=OSError("no git"), autospec=True
        ):
            assert cio.probe_git_state(root) is None
        with mock.patch.object(
            cio.subprocess,
            "run",
            side_effect=[
                subprocess.CompletedProcess([], 1, "", ""),
                subprocess.CompletedProcess([], 0, "sha\n", ""),
                subprocess.CompletedProcess([], 0, "not-an-int\n", ""),
            ],
            autospec=True,
        ):
            assert cio.probe_git_state(root) is None
        with mock.patch.object(
            cio.subprocess,
            "run",
            side_effect=[
                subprocess.CompletedProcess([], 0, "origin/master\n", ""),
                subprocess.CompletedProcess([], 0, "2\n", ""),
                subprocess.CompletedProcess([], 0, "bad-ts\n", ""),
            ],
            autospec=True,
        ):
            pg = cio.probe_git_state(root)
            assert pg is not None and pg["hours_since_push"] is None
        with mock.patch.object(
            cio.subprocess,
            "run",
            side_effect=[
                subprocess.CompletedProcess([], 0, "origin/master\n", ""),
                subprocess.CompletedProcess([], 0, "2\n", ""),
                subprocess.CompletedProcess([], 0, "1700000000\n", ""),
            ],
            autospec=True,
        ):
            pg2 = cio.probe_git_state(
                root, now_utc=datetime.datetime(2023, 11, 15, tzinfo=datetime.UTC)
            )
            assert pg2 is not None and pg2["commits_ahead"] == 2
        with mock.patch.object(
            cio.subprocess,
            "run",
            side_effect=[
                subprocess.CompletedProcess([], 0, "origin/master\n", ""),
                subprocess.CompletedProcess([], 0, "0\n", ""),
            ],
            autospec=True,
        ):
            pg3 = cio.probe_git_state(root)
            assert pg3 == {
                "upstream": "origin/master",
                "commits_ahead": 0,
                "hours_since_push": 0.0,
            }
        with mock.patch.object(
            cio.subprocess,
            "run",
            side_effect=[
                subprocess.CompletedProcess([], 0, "origin/master\n", ""),
                subprocess.CompletedProcess([], 1, "", "err"),
            ],
            autospec=True,
        ):
            assert cio.probe_git_state(root) is None

        # load_meta_history edge branches.
        assert cio.load_meta_history("") == []
        assert cio.load_meta_history(root / "no.jsonl") == []
        h_p = root / "hist.jsonl"
        h_p.write_text('\n{bad\n[]\n{"ok":1}\n', encoding="utf-8")
        assert cio.load_meta_history(h_p) == [{"ok": 1}]
        with mock.patch.object(
            cio.pathlib.Path, "read_text", side_effect=OSError("err"), autospec=True
        ):
            assert cio.load_meta_history(h_p) == []

        # Extra io branch coverage: perf_profile without sec_per_chart_decode, explicit cohort,
        # non-dict mode payload, cutoff skipping old e2e, OSError on train.log, watcher eq_per_hr,
        # non-numeric git log timestamp.
        pp_rec = cio._load_generic_metrics_record(
            h_p,
            {
                "schema_version": cio.GENERIC_METRICS_SCHEMA,
                "cohort": "ood",
                "metrics": {"e2e_score": 0.5},
            },
        )
        assert pp_rec is not None and pp_rec.cohort == "ood"
        assert (
            cio._extract_decode_s_per_chart(
                types.SimpleNamespace(n_charts=0, n_songs=0, sec_per_song=0.0),
                {},
                {"sec_per_chart_decode": 0.0},
            )
            is None
        )
        bad_mode = root / "bad_mode.json"
        bad_mode.write_text(
            json.dumps(
                {"schema_version": cio.e2e_eval.SCHEMA_VERSION, "modes": {"e2e": "bad"}}
            ),
            encoding="utf-8",
        )
        with mock.patch.object(
            cio.e2e_scoreboard,
            "load_e2e_report_row",
            return_value=types.SimpleNamespace(n_charts=1, n_songs=1, sec_per_song=1.0),
            autospec=True,
        ):
            assert cio.load_e2e_run_record(bad_mode) is None
        old_e2e = root / "old_e2e" / "eval_e2e.json"
        old_e2e.parent.mkdir()
        old_e2e.write_text(
            json.dumps(
                {
                    "schema_version": cio.GENERIC_METRICS_SCHEMA,
                    "started_utc": "2020-01-01T00:00:00Z",
                    "metrics": {"e2e_score": 0.5},
                }
            ),
            encoding="utf-8",
        )
        assert cio.scan_e2e_runs([old_e2e], since_hours=1.0)["allpad"] == []
        fresh_e2e = root / "fresh_e2e" / "eval_e2e.json"
        fresh_e2e.parent.mkdir()
        fresh_e2e.write_text(
            json.dumps(
                {
                    "schema_version": cio.GENERIC_METRICS_SCHEMA,
                    "started_utc": "2099-01-01T00:00:00Z",
                    "metrics": {"e2e_score": 0.5},
                }
            ),
            encoding="utf-8",
        )
        assert len(cio.scan_e2e_runs([fresh_e2e], since_hours=1.0)["allpad"]) == 1
        tl1 = root / "r1" / "train.log"
        tl1.parent.mkdir()
        tl1.write_text("x", encoding="utf-8")
        tl2 = root / "r2" / "train.log"
        tl2.parent.mkdir()
        tl2.write_text("x", encoding="utf-8")
        with mock.patch.object(
            cio.audit_train_log_perf,
            "audit_train_log_perf",
            side_effect=[
                {
                    "steady_epochs": 2,
                    "median_steady_gpu_s": 10.0,
                    "device": "cuda",
                    "gpu_util_pct": 90.0,
                },
                {
                    "steady_epochs": 2,
                    "median_steady_gpu_s": 20.0,
                    "device": "cuda",
                    "gpu_util_pct": 90.0,
                },
            ],
            autospec=True,
        ):
            # Rename parent won't collide; test same run_name via two separate root subdirs.
            d1 = root / "a" / "same" / "train.log"
            d2 = root / "b" / "same" / "train.log"
            d1.parent.mkdir(parents=True)
            d2.parent.mkdir(parents=True)
            d1.write_text("x", encoding="utf-8")
            d2.write_text("x", encoding="utf-8")
            os.utime(d1, (2_000_000_000, 2_000_000_000))
            os.utime(d2, (1_000_000_000, 1_000_000_000))
        with mock.patch.object(
            cio.audit_train_log_perf,
            "audit_train_log_perf",
            side_effect=[
                {
                    "steady_epochs": 2,
                    "median_steady_gpu_s": 10.0,
                    "device": "cuda",
                    "gpu_util_pct": 90.0,
                },
                {
                    "steady_epochs": 2,
                    "median_steady_gpu_s": 20.0,
                    "device": "cuda",
                    "gpu_util_pct": 90.0,
                },
            ],
            autospec=True,
        ):
            dedup = cio.scan_train_logs([d1, d2])
            assert len(dedup) == 1 and dedup[0].steady_s_ep == 10.0
        # Watcher agent with eq_share_pct already set (no fallback calc) and watcher_eq_per_hr in totals.
        b_p = root / "burn_w.json"
        b_p.write_text(
            json.dumps(
                {
                    "totals": {"eq_per_hr": 100.0, "watcher_eq_per_hr": 12.5},
                    "by_agent": {"monitor-1": {"eq_share_pct": 12.5}, "monitor-2": {}},
                }
            ),
            encoding="utf-8",
        )
        bs = cio.extract_burn_summary(b_p)
        assert (
            bs is not None
            and bs["watcher_eq_per_hr"] == 12.5
            and bs["watcher_share_pct"] == 12.5
        )
        with mock.patch.object(
            cio.subprocess,
            "run",
            side_effect=[
                subprocess.CompletedProcess([], 0, "origin/master\n", ""),
                subprocess.CompletedProcess([], 0, "1\n", ""),
                subprocess.CompletedProcess([], 0, "", ""),
            ],
            autospec=True,
        ):
            pg4 = cio.probe_git_state(root)
            assert pg4 is not None and pg4["hours_since_push"] is None


def test_campaign_ratchet_spec_validation_errors() -> None:
    with pytest.raises(ValueError, match="missing non-empty 'id'"):
        cspec._parse_metric_spec({})
    with pytest.raises(ValueError, match="invalid direction"):
        cspec._parse_metric_spec({"id": "m", "direction": "sideways"})
    m_def = cspec._parse_metric_spec({"id": "m"})
    assert m_def.cohorts == ("allpad", "ood")
    m_single = cspec._parse_metric_spec({"id": "m", "cohort": "allpad"})
    assert m_single.cohorts == ("allpad",)
    with pytest.raises(ValueError, match="JSON object"):
        cspec._parse_immutable_anchors("bad", "stepcovnet")
    with pytest.raises(ValueError, match="bounds must be JSON objects"):
        cspec._parse_immutable_anchors({"min_roofline_floors": "bad"}, "stepcovnet")

    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        with pytest.raises(FileNotFoundError):
            cspec.load_harness_spec(root / "missing.json")
        bad_json = root / "bad.json"
        bad_json.write_text("{bad", encoding="utf-8")
        with pytest.raises(ValueError, match="Invalid JSON"):
            cspec.load_harness_spec(bad_json)
        list_json = root / "list.json"
        list_json.write_text("[]", encoding="utf-8")
        with pytest.raises(ValueError, match="JSON object"):
            cspec.load_harness_spec(list_json)
        bad_meta = root / "bad_meta.json"
        bad_meta.write_text(json.dumps({"meta_invariants": []}), encoding="utf-8")
        with pytest.raises(ValueError, match="meta_invariants"):
            cspec.load_harness_spec(bad_meta)
        bad_metrics = root / "bad_metrics.json"
        bad_metrics.write_text(json.dumps({"metrics": {}}), encoding="utf-8")
        with pytest.raises(ValueError, match="JSON list"):
            cspec.load_harness_spec(bad_metrics)
        bad_entry = root / "bad_entry.json"
        bad_entry.write_text(json.dumps({"metrics": ["bad"]}), encoding="utf-8")
        with pytest.raises(ValueError, match="Every entry"):
            cspec.load_harness_spec(bad_entry)
