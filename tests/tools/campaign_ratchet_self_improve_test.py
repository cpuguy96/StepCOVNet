from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
from typing import Any

from tools import campaign_ratchet, campaign_ratchet_self_improve


def _tick(
    *,
    stale: list[str] | None = None,
    meta: list[str] | None = None,
    top3: list[str] | None = None,
    latest: dict[str, float] | None = None,
    ood: float = 0.89,
    disk_counts: dict[str, int] | None = None,
    burn_eq: float | None = None,
) -> dict[str, Any]:
    axis_latest = dict(
        latest
        or {
            "e2e_score": 0.90,
            "ev_f1_20ms": 0.85,
            "ood_e2e_score": ood,
            "ood_ev_f1_20ms": 0.79,
            "train_gpu_stage1_steady_s_ep": 58.0,
            "train_tpu_stage2_steady_s_ep": 55.0,
            "gpu_util_pct": 97.0,
        }
    )
    if burn_eq is not None:
        axis_latest["burn_eq_per_hr"] = burn_eq
    entry: dict[str, Any] = {
        "stale_axes": stale or [],
        "meta_warnings": meta or [],
        "top3_roi_axes": top3 or ["ood_e2e_score", "ood_ev_f1_20ms", "e2e_score"],
        "axis_latest": axis_latest,
        "ood_e2e_score": ood,
        "pareto_verdict": "TRADEOFF",
    }
    if disk_counts is not None:
        entry["disk_counts"] = disk_counts
    return entry


class CampaignRatchetSelfImproveTest(unittest.TestCase):
    def test_legacy_ticks_without_disk_counts_collapse_and_skip_unmoved_roi(
        self,
    ) -> None:
        legacy_idle = [
            _tick(
                stale=["ood_ev_f1_20ms"],
                burn_eq=1e6 + i * 1e5,
                disk_counts=None,
            )
            for i in range(5)
        ]
        res_idle = campaign_ratchet_self_improve.evaluate_meta_harness_health(
            legacy_idle
        )
        self.assertEqual(res_idle["status"], "bootstrapping")
        self.assertEqual(res_idle["history_ticks"], 5)
        self.assertEqual(res_idle["event_ticks"], 1)
        self.assertEqual(res_idle["triggers"], [])

        legacy_with_warnings = [
            _tick(meta=["watcher_burn_high"], disk_counts=None),
            _tick(meta=[], disk_counts=None),
            _tick(meta=["watcher_burn_high"], disk_counts=None),
            _tick(meta=[], disk_counts=None),
        ]
        res_warn = campaign_ratchet.evaluate_meta_harness_health(legacy_with_warnings)
        self.assertEqual(res_warn["event_ticks"], 4)
        self.assertIsNone(res_warn["roi_top3_hit_rate"])
        self.assertEqual(res_warn["false_alarm_rate"], 0.0)
        self.assertEqual(res_warn["triggers"], [])

    def test_unrelated_train_gpu_and_tpu_runs_do_not_dilute_ood_alerts_or_roi(
        self,
    ) -> None:
        base_counts = {"allpad_e2e": 10, "ood_e2e": 6, "train_gpu": 30, "train_tpu": 10}
        ticks = [
            _tick(
                stale=["ood_ev_f1_20ms", "ood_e2e_score"],
                top3=[
                    "ood_e2e_score",
                    "ood_ev_f1_20ms",
                    "train_gpu_stage1_steady_s_ep",
                ],
                disk_counts=base_counts,
            )
        ]
        for idx in range(1, 6):
            ticks.append(
                _tick(
                    stale=["ood_ev_f1_20ms", "ood_e2e_score"],
                    top3=[
                        "ood_e2e_score",
                        "ood_ev_f1_20ms",
                        "train_gpu_stage1_steady_s_ep",
                    ],
                    latest={
                        "e2e_score": 0.90,
                        "ev_f1_20ms": 0.85,
                        "ood_e2e_score": 0.89,
                        "ood_ev_f1_20ms": 0.79,
                        "train_gpu_stage1_steady_s_ep": 58.0 - idx * 1.5,
                        "train_tpu_stage2_steady_s_ep": 55.0,
                        "gpu_util_pct": 97.0 + idx * 0.1,
                    },
                    disk_counts={
                        **base_counts,
                        "train_gpu": 30 + idx,
                        "train_tpu": 10 + (idx % 2),
                    },
                )
            )
        res = campaign_ratchet_self_improve.evaluate_meta_harness_health(ticks)
        self.assertEqual(res["event_ticks"], 6)
        self.assertEqual(res["false_alarm_rate"], 0.0)
        self.assertEqual(res["roi_top3_hit_rate"], 1.0)
        self.assertEqual(res["triggers"], [])

        # Also verify when top3 ONLY contains OOD axes during 5 train_gpu runs:
        # no false-positive noisy_alerts or roi_miscalibrated triggers.
        ood_only_top3 = [
            {**t, "top3_roi_axes": ["ood_e2e_score", "ood_ev_f1_20ms"]} for t in ticks
        ]
        res_ood_only = campaign_ratchet_self_improve.evaluate_meta_harness_health(
            ood_only_top3
        )
        self.assertEqual(res_ood_only["event_ticks"], 6)
        self.assertEqual(res_ood_only["false_alarm_rate"], 0.0)
        self.assertIsNone(res_ood_only["roi_top3_hit_rate"])
        self.assertEqual(res_ood_only["triggers"], [])

    def test_genuine_ood_flat_runs_still_fire_noisy_alerts(self) -> None:
        ticks = [
            _tick(
                stale=["ood_ev_f1_20ms"],
                top3=["ood_e2e_score", "ood_ev_f1_20ms"],
                disk_counts={
                    "allpad_e2e": 10,
                    "ood_e2e": 6 + idx,
                    "train_gpu": 30,
                    "train_tpu": 10,
                },
            )
            for idx in range(4)
        ]
        res = campaign_ratchet_self_improve.evaluate_meta_harness_health(ticks)
        self.assertEqual(res["false_alarm_rate"], 1.0)
        self.assertEqual(res["roi_top3_hit_rate"], 0.0)
        self.assertEqual(
            {t["code"] for t in res["triggers"]},
            {"noisy_alerts", "roi_miscalibrated"},
        )

    def test_genuine_allpad_runs_missing_top3_still_fire_roi_miscalibrated(
        self,
    ) -> None:
        ticks = [
            _tick(
                top3=["e2e_score", "ev_f1_20ms", "ood_e2e_score"],
                disk_counts={
                    "allpad_e2e": 10 + idx,
                    "ood_e2e": 6,
                    "train_gpu": 30,
                    "train_tpu": 10,
                },
            )
            for idx in range(4)
        ]
        res = campaign_ratchet_self_improve.evaluate_meta_harness_health(ticks)
        self.assertEqual(res["roi_top3_hit_rate"], 0.0)
        self.assertEqual([t["code"] for t in res["triggers"]], ["roi_miscalibrated"])

    def test_persistent_meta_warnings_still_fire_noisy_alerts(self) -> None:
        ticks = [
            _tick(
                meta=["watcher_burn_high"],
                latest={
                    "e2e_score": 0.90 + idx * 0.01,
                    "ev_f1_20ms": 0.85,
                    "ood_e2e_score": 0.89,
                },
                disk_counts={
                    "allpad_e2e": 10 + idx,
                    "ood_e2e": 6,
                    "train_gpu": 30,
                    "train_tpu": 10,
                },
            )
            for idx in range(4)
        ]
        res = campaign_ratchet_self_improve.evaluate_meta_harness_health(ticks)
        self.assertEqual(res["false_alarm_rate"], 1.0)
        self.assertEqual([t["code"] for t in res["triggers"]], ["noisy_alerts"])

    def test_train_tpu_and_gpu_util_cohorts_and_burn_top3_ignored(self) -> None:
        ticks = [
            _tick(
                stale=["train_tpu_stage2_steady_s_ep"],
                top3=["burn_eq_per_hr", "gpu_util_pct", "train_tpu_stage2_steady_s_ep"],
                latest={
                    "e2e_score": 0.90,
                    "gpu_util_pct": 95.0,
                    "train_tpu_stage2_steady_s_ep": 60.0 - idx * 5.0,
                },
                burn_eq=1e6 + idx * 1e5,
                disk_counts={
                    "allpad_e2e": 10,
                    "ood_e2e": 6,
                    "train_gpu": 30,
                    "train_tpu": 10 + idx,
                },
            )
            for idx in range(4)
        ]
        res = campaign_ratchet_self_improve.evaluate_meta_harness_health(ticks)
        self.assertEqual(res["false_alarm_rate"], 0.0)
        self.assertEqual(res["roi_top3_hit_rate"], 1.0)
        self.assertEqual(res["triggers"], [])

    def test_watcher_burn_high_cruise_mode_floor_and_goedel_anchor(self) -> None:
        """Suppress cruise-mode watcher share <0.5M eq/h; still alert >=0.5M & guard Goedel bound."""
        spec = campaign_ratchet.load_harness_spec()
        self.assertEqual(spec.meta_invariants.min_watcher_eq_per_hr, 500_000.0)

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            e2e_d, col_d = root / "e2e", root / "colab"

            # (a) Quiet cruise mode: total=3.0M, watcher=0.15M (5.0% > 3.5%, but < 0.5M floor).
            burn_cruise = root / "burn_cruise.json"
            burn_cruise.write_text(
                json.dumps(
                    {
                        "totals": {"eq_per_hr": 3_000_000},
                        "by_agent": {
                            "perf-watch-13": {
                                "killed": False,
                                "eq_per_hr": 150_000,
                                "eq_share_pct": 5.0,
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            cruise = campaign_ratchet.build_campaign_ledger(
                e2e_roots=[e2e_d],
                colab_roots=[col_d],
                burn_json=burn_cruise,
                git_state=None,
            )
            self.assertNotIn(
                "watcher_burn_high",
                [w["code"] for w in cruise["meta_warnings"]],
            )
            self.assertEqual(cruise["meta_audit"]["watcher_eq_per_hr"], 150_000.0)

            # (b) Heavy watcher: total=15M, watcher=0.9M (6.0% > 3.5% and >= 0.5M floor).
            burn_heavy = root / "burn_heavy.json"
            burn_heavy.write_text(
                json.dumps(
                    {
                        "totals": {"eq_per_hr": 15_000_000},
                        "by_agent": {
                            "perf-watch-13": {
                                "killed": False,
                                "eq_per_hr": 900_000,
                                "eq_share_pct": 6.0,
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            heavy = campaign_ratchet.build_campaign_ledger(
                e2e_roots=[e2e_d],
                colab_roots=[col_d],
                burn_json=burn_heavy,
                git_state=None,
            )
            heavy_warns = [
                w for w in heavy["meta_warnings"] if w["code"] == "watcher_burn_high"
            ]
            self.assertEqual(len(heavy_warns), 1)
            self.assertEqual(heavy_warns[0]["details"]["watcher_eq_per_hr"], 900_000.0)

            # (c) Goedel immutable anchor rejects min_watcher_eq_per_hr > 1_000_000.
            bad_spec_p = root / "bad_watcher_spec.json"
            bad_spec_p.write_text(
                json.dumps(
                    {
                        "domain": "stepcovnet",
                        "meta_invariants": {"min_watcher_eq_per_hr": 1_200_000.0},
                    }
                ),
                encoding="utf-8",
            )
            bad_spec = campaign_ratchet.load_harness_spec(bad_spec_p)
            anchor_warns = campaign_ratchet.verify_harness_integrity(bad_spec)
            self.assertEqual(
                [w.code for w in anchor_warns], ["immutable_anchor_violated"]
            )
            self.assertIn("min_watcher_eq_per_hr", anchor_warns[0].message)

            ok_bound_p = root / "ok_watcher_spec.json"
            ok_bound_p.write_text(
                json.dumps(
                    {
                        "domain": "stepcovnet",
                        "meta_invariants": {"min_watcher_eq_per_hr": 1_000_000.0},
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                campaign_ratchet.verify_harness_integrity(
                    campaign_ratchet.load_harness_spec(ok_bound_p)
                ),
                [],
            )
