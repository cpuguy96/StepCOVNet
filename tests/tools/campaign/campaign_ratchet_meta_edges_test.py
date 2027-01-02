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
    campaign_ratchet_self_improve,
)


class CampaignRatchetMetaEdgesTest(unittest.TestCase):
    """Verify event-clock transitions, actions/ceiling edges, and report/self-improve branches."""

    def _check(self, obj: dict[str, Any], **expected: Any) -> None:
        self.assertEqual({k: obj.get(k) for k in expected}, expected)

    def test_event_clock_collapses_idle_burn_jitter_and_preserves_alert_resolution(
        self,
    ) -> None:
        """Collapse idle 15m ticks with unchanged disk_counts/non-burn metrics; keep alert transitions."""
        idle_counts = {"allpad_e2e": 5, "ood_e2e": 2, "train_gpu": 3, "train_tpu": 1}
        idle_wait = [
            helpers.tick(
                stale=["e2e_score"],
                score=0.90,
                ood=0.85,
                disk_counts=idle_counts,
                burn_eq=1e6 + i * 1e5,
                ts_utc=f"2026-12-08T0{i}:15:00Z",
            )
            for i in range(4)
        ]
        self._check(
            campaign_ratchet.evaluate_meta_harness_health(idle_wait),
            status="bootstrapping",
            history_ticks=4,
            event_ticks=1,
            triggers=[],
        )

        after_run = [
            *idle_wait,
            helpers.tick(
                score=0.92,
                ood=0.86,
                disk_counts={**idle_counts, "allpad_e2e": 6},
                burn_eq=1.6e6,
                ts_utc="2026-12-08T05:00:00Z",
            ),
        ]
        self._check(
            campaign_ratchet.evaluate_meta_harness_health(after_run),
            status="active",
            history_ticks=5,
            event_ticks=2,
            false_alarm_rate=0.0,
            roi_top3_hit_rate=1.0,
            triggers=[],
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            for fname, rows, needle in (
                ("idle.jsonl", idle_wait, "`4` snapshot(s), `1` event_ticks"),
                ("hist.jsonl", after_run, "**Ticks:** `5` | **Event Ticks:** `2`"),
            ):
                p = root / fname
                p.write_text(
                    "\n".join(json.dumps(t) for t in rows) + "\n", encoding="utf-8"
                )
                _, md = helpers.cli(
                    root / "e2e", root / "colab", "--meta-history-jsonl", str(p)
                )
                self.assertIn(needle, md)

        alert_idle = [
            helpers.tick(disk_counts=idle_counts, burn_eq=1e6),
            helpers.tick(
                disk_counts=idle_counts, meta=["watcher_burn_high"], burn_eq=5e6
            ),
            helpers.tick(
                disk_counts=idle_counts, meta=["watcher_burn_high"], burn_eq=5.2e6
            ),
            helpers.tick(disk_counts=idle_counts, burn_eq=1.2e6),
            helpers.tick(disk_counts=idle_counts, burn_eq=1.1e6),
        ]
        self._check(
            campaign_ratchet.evaluate_meta_harness_health(alert_idle),
            history_ticks=5,
            event_ticks=3,
            alert_resolution_rate=1.0,
            false_alarm_rate=0.0,
            alert_mttr_ticks=1.0,
            roi_top3_hit_rate=None,
            triggers=[],
        )

    def test_event_clock_scores_real_flat_runs_when_disk_counts_increase(self) -> None:
        """When new runs land (disk_counts increases) with zero metric gain, fire noisy & roi triggers."""
        ticks_flat = [
            helpers.tick(
                stale=["e2e_score"],
                score=0.90,
                ood=0.85,
                disk_counts={"allpad_e2e": 5 + idx, "ood_e2e": 2, "train_gpu": 3},
            )
            for idx in range(4)
        ]
        res = campaign_ratchet.evaluate_meta_harness_health(ticks_flat)
        self._check(
            res,
            history_ticks=4,
            event_ticks=4,
            false_alarm_rate=1.0,
            roi_top3_hit_rate=0.0,
        )
        self.assertEqual(
            {t["code"] for t in res["triggers"]}, {"noisy_alerts", "roi_miscalibrated"}
        )

    def test_meta_report_and_self_improve_remaining_branches(self) -> None:
        si = campaign_ratchet_self_improve
        meta = campaign_ratchet.campaign_ratchet_meta
        rep_mod = campaign_ratchet.campaign_ratchet_report
        sp_mod = campaign_ratchet.campaign_ratchet_spec
        def_mod = campaign_ratchet_defaults
        # Disabled thresholds & missing roofline floor.
        bad_spec = sp_mod.HarnessSpec(
            domain="stepcovnet",
            meta_invariants=def_mod.MetaInvariantsSpec(
                max_commits_ahead=0,
                max_ood_audit_age_hours=0.0,
                max_watcher_burn_share_pct=0.0,
            ),
            metrics=(),
            immutable_anchors=def_mod.ImmutableAnchorsSpec(
                required_axes=(),
                required_meta_invariants=(
                    "git_push_overdue",
                    "ood_audit_stale",
                    "watcher_burn_high",
                    "pareto_regression",
                ),
                min_roofline_floors=(("missing_ax", 0.5),),
                max_invariants=(),
            ),
        )
        warns = meta.verify_harness_integrity(bad_spec)
        self.assertEqual(len(warns), 1)
        for tok in (
            "git_push_overdue",
            "ood_audit_stale",
            "watcher_burn_high",
            "pareto_regression",
            "missing roofline_floor",
        ):
            self.assertIn(tok, warns[0].message)
        # compute_next_actions skips axis with neither ratchet_target nor roofline_floor.
        ax_no_tgt = campaign_ratchet.RatchetAxisSummary(
            axis="x",
            cohort="allpad",
            label="X",
            direction="max",
            unit="",
            n_runs=1,
            baseline=0.1,
            best_ever=0.1,
            best_run="r",
            latest=0.1,
            latest_run="r",
            ratchet_target=None,
            roofline_floor=None,
            at_target=False,
            runs_since_improvement=0,
            stale_alarm=False,
        )
        self.assertEqual(
            campaign_ratchet_meta_actions.compute_next_actions(
                [ax_no_tgt], spec=bad_spec, owners={}, noise_tol=0.001
            ),
            [],
        )
        # detect_broken_ceilings via n_runs >= 3 & at_target without wall_value.
        ax_brk = campaign_ratchet.RatchetAxisSummary(
            axis="x",
            cohort="allpad",
            label="X",
            direction="max",
            unit="",
            n_runs=3,
            baseline=0.1,
            best_ever=0.5,
            best_run="r",
            latest=0.5,
            latest_run="r",
            ratchet_target=0.5,
            roofline_floor=0.5,
            at_target=True,
            runs_since_improvement=0,
            stale_alarm=False,
            ceiling_info={"wall": "w"},
        )
        self.assertEqual(
            len(
                campaign_ratchet_meta_actions.detect_broken_ceilings(
                    [ax_brk], spec=bad_spec, noise_tol=0.001
                )
            ),
            1,
        )
        now = datetime.datetime(2026, 12, 8, 12, 0, tzinfo=datetime.UTC)
        rec_nodate = campaign_ratchet.E2eRunRecord(
            run_name="r",
            cohort="ood",
            started_utc="bad",
            sort_key=("", 0.0, "r"),
            report_path="p",
            e2e_score=0.5,
            ev_f1_20ms=0.5,
            matched_note_kind_acc=0.5,
            matched_k4_arrow_acc=0.5,
            matched_hold_f1=0.5,
            density_cal=1.0,
            sec_per_chart_decode=1.0,
            guardrails_pass=True,
            eval_perf_status="PASS",
        )
        self.assertEqual(
            meta._check_ood_staleness(
                {"allpad": [rec_nodate], "ood": [rec_nodate]}, now, 24.0
            ),
            (None, None),
        )
        with tempfile.TemporaryDirectory() as tmp:
            t_missing = campaign_ratchet.TrainPerfRecord(
                run_name="r",
                log_path=str(pathlib.Path(tmp) / "no.log"),
                accelerator="gpu",
                stage="s",
                gpu_name="L4",
                steady_s_ep=10.0,
                gpu_util_pct=90.0,
                status="PASS",
                clean_compile=True,
                sort_key=(0, "r"),
                mtime_ns=0,
            )
            self.assertEqual(
                meta._check_train_log_staleness(
                    [t_missing], {"allpad": [rec_nodate]}, [], now, 24.0
                ),
                (None, None),
            )
            t_real = pathlib.Path(tmp) / "t.log"
            t_real.write_text("x", encoding="utf-8")
            t_ok = campaign_ratchet.TrainPerfRecord(
                run_name="r",
                log_path=str(t_real),
                accelerator="gpu",
                stage="s",
                gpu_name="L4",
                steady_s_ep=10.0,
                gpu_util_pct=90.0,
                status="PASS",
                clean_compile=True,
                sort_key=(0, "r"),
                mtime_ns=0,
            )
            w_tl, age_tl = meta._check_train_log_staleness(
                [t_ok], {"allpad": [rec_nodate]}, [], now, 24.0
            )
            self.assertIsNone(w_tl)
            self.assertIsNotNone(age_tl)
        # Report edge branches: _pick_train_axis prefix match, compute_loop_health missing metric,
        # _fmt_val units, format_markdown_report with AT-TARGET, TPU, triggers, no meta_self_improve.
        ax_pref = campaign_ratchet.RatchetAxisSummary(
            axis="train_gpu_custom_steady_s_ep",
            cohort="train_gpu",
            label="Custom",
            direction="min",
            unit="s",
            n_runs=1,
            baseline=10.0,
            best_ever=10.0,
            best_run="r",
            latest=10.0,
            latest_run="r",
            ratchet_target=8.0,
            roofline_floor=8.0,
            at_target=True,
            runs_since_improvement=0,
            stale_alarm=False,
        )
        self.assertIs(
            rep_mod._pick_train_axis([ax_pref], ("missing",), "train_gpu"), ax_pref
        )
        lh = rep_mod.compute_loop_health(
            e2e_grouped={"allpad": [rec_nodate, rec_nodate], "ood": []},
            train_runs=[],
            axes=[ax_pref],
            burn=None,
            pareto_diff=None,
            noise_tol=0.001,
            primary_e2e_metric="nonexistent_metric",
        )
        self.assertEqual(lh["hit_rate"]["e2e_transitions"], 0)
        self.assertEqual(rep_mod._fmt_val(12.3, "unknown_unit"), "12.3000")
        self.assertEqual(rep_mod._fmt_val(None, "s"), "-")
        # plateau_pivot_runs == 0 skips plateau_axes scan.
        no_plat_spec = sp_mod.HarnessSpec(
            domain="stepcovnet",
            meta_invariants=def_mod.MetaInvariantsSpec(plateau_pivot_runs=0),
            metrics=(),
        )
        self.assertEqual(
            meta.audit_meta_invariants(
                spec=no_plat_spec,
                axes=[],
                e2e_grouped={"allpad": [], "ood": []},
                burn=None,
                pareto_diff=None,
                owners={},
                git_state=None,
                now_utc=now,
                noise_tol=0.001,
            )["invariants"]["plateau_axes"],
            [],
        )
        md = rep_mod.format_markdown_report(
            {
                "axes": [ax_pref.as_dict()],
                "loop_health": {
                    **lh,
                    "hw_utilization": {
                        **lh["hw_utilization"],
                        "tpu_latest_s": 5.0,
                        "tpu_target_s": 4.0,
                    },
                },
                "meta_self_improve": {
                    "status": "ok",
                    "history_ticks": 3,
                    "event_ticks": 3,
                    "triggers": [{"tag": "[T]", "message": "m"}],
                },
            }
        )
        self.assertIn("AT-TARGET", md)
        self.assertIn("TPU=5.0s", md)
        self.assertIn("[T]", md)
        md_no_msi = rep_mod.format_markdown_report({"axes": [], "loop_health": lh})
        self.assertNotIn("Level-2+", md_no_msi)
        # self_improve helpers.
        self.assertEqual(si._as_num_map("not-dict"), {})
        self.assertEqual(
            si._infer_direction("a", [{"axis_directions": {"a": "min"}}]), "min"
        )
        self.assertEqual(si._extract_disk_counts({"disk_counts": {"ok": True}}), None)
        self.assertTrue(si._nums_close(None, None))
        self.assertFalse(si._nums_close(None, 1.0))
        entry = si.build_meta_history_entry(
            {"axes": [], "loop_health": {"velocity": {"e2e_runs": 1}}}
        )
        self.assertEqual(entry["ood_e2e_score"], None)


if __name__ == "__main__":
    unittest.main()
