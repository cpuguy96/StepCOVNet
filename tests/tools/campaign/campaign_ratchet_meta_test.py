from __future__ import annotations

import datetime
import json
import pathlib
import tempfile
import unittest
from typing import Any

from tests.tools.campaign import _campaign_ratchet_meta_helpers as helpers
from tools.campaign import (
    campaign_ratchet,
    campaign_ratchet_defaults,
    campaign_ratchet_meta_actions,
)


class CampaignRatchetMetaTest(unittest.TestCase):
    """Verify spec overrides, [META-WARN], Goedel anchors, and Level-2+ meta checks."""

    def _check(self, obj: dict[str, Any], **expected: Any) -> None:
        self.assertEqual({k: obj.get(k) for k in expected}, expected)

    def test_spec_schema_load_fallback_and_custom_domain_override(self) -> None:
        """Load configs/rsi_harness.json, fall back when missing, and override with custom domain spec."""
        spec = campaign_ratchet.load_harness_spec()
        mi = spec.meta_invariants
        self.assertEqual(
            (
                spec.schema_version,
                spec.stale_tier_bc,
                spec.stale_lit_ceiling,
                spec.pareto_noise_tol,
                spec.ratchet_speedup_factor,
                spec.campaign_window_hours,
            ),
            ("rsi_harness_v1", 2, 4, 0.001, 0.85, 48.0),
        )
        self.assertEqual(
            (
                mi.max_commits_ahead,
                mi.max_train_log_age_hours,
                mi.max_watcher_burn_share_pct,
            ),
            (4, 4.0, 3.5),
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            fb = campaign_ratchet.load_harness_spec(repo_root=root)
            self.assertEqual(
                (fb.spec_source, len(fb.pareto_metrics())), ("built-in", 7)
            )
            c_spec = helpers.jwrite(
                root / "custom.json",
                {
                    "schema_version": "custom_v2",
                    "domain": "custom_nlp",
                    "pareto_noise_tol": 0.02,
                    "stale_tier_bc": 1,
                    "stale_lit_ceiling": 3,
                    "ratchet_speedup_factor": 0.5,
                    "metrics": [
                        {
                            "id": "pass_at_1",
                            "label": "Pass@1",
                            "cohorts": ["allpad"],
                            "direction": "max",
                            "roofline_floor": 0.90,
                            "priority_weight": 3.0,
                        },
                        {
                            "id": "latency_ms",
                            "label": "Latency ms",
                            "cohorts": ["allpad"],
                            "direction": "min",
                            "unit": "ms",
                            "roofline_floor": 10.0,
                            "ratchet_kind": "latency",
                            "ratchet_factor": 0.5,
                        },
                    ],
                },
            )
            e2e_d = root / "e2e"
            for n, ts, acc, lat in (
                ("c1", "2026-12-08T01:00:00Z", 0.70, 40.0),
                ("c2", "2026-12-08T02:00:00Z", 0.71, 30.0),
            ):
                helpers.jwrite(
                    e2e_d / n / "eval_e2e.json",
                    {
                        "schema_version": "rsi_metrics_v1",
                        "run_name": n,
                        "started_utc": ts,
                        "metrics": {"pass_at_1": acc, "latency_ms": lat},
                    },
                )

            rc, out = helpers.cli(
                e2e_d,
                root / "empty",
                "--spec",
                str(c_spec),
                "--all-history",
                "--format",
                "json",
            )
            self.assertEqual(rc, 0)
            parsed = json.loads(out)
            axes = {a["axis"]: a for a in parsed["axes"]}
            self._check(parsed, spec_version="custom_v2", stale_window=1)
            self.assertEqual(
                (
                    axes["latency_ms"]["ratchet_target"],
                    parsed["pareto_diff"]["verdict"],
                    set(axes),
                    axes["pass_at_1"]["stale_alarm"],
                ),
                (15.0, "STRICT_KEEP", {"pass_at_1", "latency_ms"}, True),
            )

    def test_roi_next_actions_and_ceiling_broken(self) -> None:
        """Rank unowned high-weight OOD ahead of owned axes; detect [CEILING-BROKEN]."""
        self.assertIs(
            campaign_ratchet.campaign_ratchet_meta.compute_next_actions,
            campaign_ratchet_meta_actions.compute_next_actions,
        )
        self.assertIs(
            campaign_ratchet.campaign_ratchet_meta.detect_broken_ceilings,
            campaign_ratchet_meta_actions.detect_broken_ceilings,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            e2e_d, col_d = root / "e2e", root / "colab"
            now = datetime.datetime(2026, 12, 8, 8, 0, 0, tzinfo=datetime.UTC)
            for idx, (sc, f1) in enumerate(
                ((0.90, 0.855), (0.90, 0.855), (0.90, 0.880))
            ):
                ts = (now - datetime.timedelta(hours=3 - idx)).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                )
                helpers.e2e(e2e_d, f"id_{idx}", ts, sc, f1=f1, k4=0.25)
            helpers.e2e(e2e_d, "ood_r1", "2026-12-08T07:30:00Z", 0.80, f1=0.80, k4=0.20)

            own_p = helpers.jwrite(
                root / "owners.json",
                {"e2e_score": "lane-id", "matched_k4_arrow_acc": "lane-k4"},
            )
            ceil_p = helpers.jwrite(
                root / "ceilings.json",
                {
                    "ev_f1_20ms": {
                        "wall": "Beat-This ~0.855",
                        "wall_value": 0.855,
                        "break_lever": "LoRA",
                    }
                },
            )
            ledger = helpers.ledger(
                e2e_d,
                col_d,
                owners_json=own_p,
                ceilings_json=ceil_p,
                now_utc=now,
                git_state=helpers.git_state(),
            )
            ranked = [a["axis"] for a in ledger["next_actions"]]
            self.assertLess(ranked.index("ood_e2e_score"), ranked.index("e2e_score"))
            self.assertEqual(
                [c["axis"] for c in ledger["ceiling_broken"]], ["ev_f1_20ms"]
            )

            rc, md = helpers.cli(
                e2e_d,
                col_d,
                "--ceilings-json",
                str(ceil_p),
                "--all-history",
                "--strict-meta",
            )
            self.assertEqual(rc, 2)
            self.assertIn("[CEILING-BROKEN]", md)

    def test_all_meta_warn_invariants_and_suppression(self) -> None:
        """Trigger and cleanly suppress all 6 [META-WARN] process-drift invariants."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            e2e_d, col_d = root / "e2e", root / "colab"
            now = datetime.datetime(2026, 12, 8, 8, 0, 0, tzinfo=datetime.UTC)
            helpers.e2e(e2e_d, "id_1", "2026-12-08T06:00:00Z", 0.90)
            helpers.e2e(e2e_d, "id_2", "2026-12-08T07:00:00Z", 0.88, f1=0.82, dec=1.6)
            helpers.e2e(e2e_d, "id_3", "2026-12-08T07:30:00Z", 0.87, f1=0.81, dec=1.8)
            helpers.e2e(e2e_d, "ood_old", "2026-12-08T02:00:00Z", 0.85)
            burn_bad = helpers.burn(root / "burn_bad.json", 4.8)
            bad = helpers.ledger(
                e2e_d,
                col_d,
                burn_json=burn_bad,
                now_utc=now,
                git_state=helpers.git_state(11, 2.5),
            )
            self.assertEqual(
                {w["code"] for w in bad["meta_warnings"]},
                {
                    "git_push_overdue",
                    "ood_audit_stale",
                    "train_log_stale",
                    "unowned_stale_axis",
                    "watcher_burn_high",
                    "pareto_regression",
                },
            )

            helpers.e2e(e2e_d, "ood_fresh", "2026-12-08T07:45:00Z", 0.88)
            helpers.e2e(e2e_d, "id_4", "2026-12-08T07:40:00Z", 0.92, f1=0.88, dec=0.9)
            helpers.tlog(col_d, "g_fresh", mtime=now.timestamp())
            owners = helpers.jwrite(
                root / "owners.json",
                {ax["axis"]: "worker-1" for ax in bad["stale_axes"]},
            )
            clean = helpers.ledger(
                e2e_d,
                col_d,
                burn_json=helpers.burn(root / "burn_ok.json", 1.5),
                owners_json=owners,
                now_utc=now,
                git_state=helpers.git_state(),
            )
            self.assertEqual(clean["meta_warnings"], [])
            self.assertIsNone(
                campaign_ratchet.campaign_ratchet_io.probe_git_state(root)
            )

    def test_train_log_stale_fires_on_lagging_or_missing_logs_and_clears(self) -> None:
        """Fire [META-WARN: train_log_stale] when train.log is missing or >4h older than E2E."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            e2e_d, col_d = root / "e2e", root / "colab"
            now = datetime.datetime(2026, 12, 8, 12, 0, 0, tzinfo=datetime.UTC)
            helpers.e2e(e2e_d, "id_1", "2026-12-08T11:30:00Z", 0.90)
            helpers.e2e(e2e_d, "ood_1", "2026-12-08T11:30:00Z", 0.88)

            miss_w = [
                w
                for w in helpers.ledger(e2e_d, col_d, now_utc=now)["meta_warnings"]
                if w["code"] == "train_log_stale"
            ]
            self.assertEqual(len(miss_w), 1)
            self.assertIn(str(col_d), miss_w[0]["message"])

            helpers.tlog(
                col_d,
                "old_run",
                mtime=(now - datetime.timedelta(hours=10.5)).timestamp(),
            )
            lag_w = [
                w
                for w in helpers.ledger(e2e_d, col_d, now_utc=now)["meta_warnings"]
                if w["code"] == "train_log_stale"
            ]
            self.assertEqual(
                (len(lag_w), lag_w[0]["details"]["train_lag_hours"]), (1, 10.0)
            )
            self.assertIn(str(col_d), lag_w[0]["details"]["colab_roots"])

            spec_off = campaign_ratchet.HarnessSpec(
                meta_invariants=campaign_ratchet_defaults.MetaInvariantsSpec(
                    max_train_log_age_hours=0.0
                ),
                metrics=campaign_ratchet.load_harness_spec().metrics,
            )
            self.assertNotIn(
                "train_log_stale",
                [
                    w["code"]
                    for w in helpers.ledger(e2e_d, col_d, spec=spec_off, now_utc=now)[
                        "meta_warnings"
                    ]
                ],
            )

            helpers.tlog(
                col_d, "fresh", mtime=(now - datetime.timedelta(hours=1.0)).timestamp()
            )
            fresh = helpers.ledger(e2e_d, col_d, now_utc=now)
            self.assertNotIn(
                "train_log_stale", [w["code"] for w in fresh["meta_warnings"]]
            )
            self.assertAlmostEqual(
                fresh["meta_audit"]["train_log_age_hours"], 1.0, places=2
            )

    def test_goedel_immutable_anchors_and_level2_meta_self_improve(self) -> None:
        """Catch weakened/emptied anchors; verify edge-triggered blind spots & typed JSONL."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            for fname, anchors, floor in (
                ("weak.json", {}, 0.70),
                ("empty_a.json", {"required_axes": []}, 1.0),
            ):
                sp = helpers.jwrite(
                    root / fname,
                    {
                        "domain": "stepcovnet",
                        "immutable_anchors": anchors,
                        "meta_invariants": {"max_commits_ahead": 99},
                        "metrics": [
                            {
                                "id": "e2e_score",
                                "cohorts": ["allpad"],
                                "roofline_floor": floor,
                            }
                        ],
                    },
                )
                rc_s, out_s = helpers.cli(
                    root / "e2e", root / "colab", "--spec", str(sp), "--strict-meta"
                )
                self.assertEqual(rc_s, 2)
                self.assertIn("[META-WARN: immutable_anchor_violated]", out_s)

            ticks_persist = [
                helpers.tick(disk_counts={"allpad_e2e": 1}),
                helpers.tick(
                    verdict="REGRESSION", ood=0.84, disk_counts={"allpad_e2e": 2}
                ),
                helpers.tick(
                    verdict="REGRESSION", ood=0.84, disk_counts={"allpad_e2e": 3}
                ),
                {
                    **helpers.tick(ood=0.85, disk_counts={"allpad_e2e": 4}),
                    "ceiling_broken": ["ev_f1_20ms"],
                },
            ]
            res_p = campaign_ratchet.evaluate_meta_harness_health(ticks_persist)
            self.assertEqual(
                (res_p["blind_spot_count"], res_p["ceiling_break_count"]), (1, 1)
            )
            self.assertEqual(
                {t["code"] for t in res_p["triggers"]},
                {"roi_miscalibrated", "blind_spot_detected"},
            )

            ticks_noisy = [
                helpers.tick(stale=["gpu_s"], disk_counts={"allpad_e2e": i + 1})
                for i in range(4)
            ]
            self.assertEqual(
                {
                    t["code"]
                    for t in campaign_ratchet.evaluate_meta_harness_health(ticks_noisy)[
                        "triggers"
                    ]
                },
                {"noisy_alerts", "roi_miscalibrated"},
            )

            bad_jsonl = root / "bad_types.jsonl"
            bad_jsonl.write_text(
                '{"stale_axes": 5, "top3_roi_axes": "oops", "axis_latest": {"e2e_score": null, "b": "str", "flag": true}, "ood_e2e_score": "bad"}\n'
                '{"stale_axes": ["a"], "top3_roi_axes": ["e2e_score"], "axis_latest": {"e2e_score": 0.90}}\n',
                encoding="utf-8",
            )
            rc_b, _ = helpers.cli(
                root / "e2e",
                root / "colab",
                "--meta-history-jsonl",
                str(bad_jsonl),
                "--format",
                "json",
            )
            self.assertEqual(rc_b, 0)

            hist_p = root / "rsi_meta_history.jsonl"
            good = [
                helpers.tick(stale=["e2e_score"], score=0.88, ood=0.85),
                helpers.tick(score=0.90, ood=0.86),
                helpers.tick(score=0.91, ood=0.87),
                helpers.tick(score=0.92, ood=0.88),
            ]
            hist_p.write_text(
                "\n".join(json.dumps(t) for t in good) + "\n", encoding="utf-8"
            )
            rc_rec, rec_out = helpers.cli(
                root / "e2e",
                root / "colab",
                "--meta-history-jsonl",
                str(hist_p),
                "--record-meta-history",
                "--format",
                "json",
            )
            self.assertEqual(rc_rec, 0)
            msi = json.loads(rec_out)["meta_self_improve"]
            self.assertEqual(
                (msi["triggers"], msi["false_alarm_rate"], msi["roi_top3_hit_rate"]),
                ([], 0.0, 1.0),
            )
            lines = hist_p.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 5)
            self.assertEqual(
                json.loads(lines[-1])["disk_counts"],
                {"allpad_e2e": 0, "ood_e2e": 0, "train_gpu": 0, "train_tpu": 0},
            )


if __name__ == "__main__":
    unittest.main()
