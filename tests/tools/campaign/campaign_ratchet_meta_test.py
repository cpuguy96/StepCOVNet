from __future__ import annotations

import contextlib
import datetime
import io
import json
import os
import pathlib
import tempfile
import unittest
from typing import Any

from tools.campaign import campaign_ratchet, campaign_ratchet_defaults


def _jwrite(path: pathlib.Path, obj: Any) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")
    return path


def _e2e(
    base: pathlib.Path,
    name: str,
    ts: str,
    score: float,
    f1: float = 0.85,
    k4: float = 0.22,
    dec: float = 1.20,
) -> pathlib.Path:
    return _jwrite(
        base / name / "eval_e2e.json",
        {
            "schema_version": "rsi_metrics_v1",
            "run_name": name,
            "started_utc": ts,
            "metrics": {
                "e2e_score": score,
                "ev_f1_20ms": f1,
                "matched_note_kind_acc": 0.78,
                "matched_k4_arrow_acc": k4,
                "matched_hold_f1": 0.32,
                "density_cal": 0.98,
                "sec_per_chart_decode": dec,
            },
        },
    )


def _tlog(
    base: pathlib.Path, name: str, steady_s: float = 50.0, *, mtime: float | None = None
) -> pathlib.Path:
    p = base / name / "train.log"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        "[perf-meta] device=cuda gpu_name=NVIDIA_L4 amp=bf16 compile=true batch_size=16 steps_per_epoch=100 params=1000000\n"
        "[ep 001/002] loss=1.50 val_loss=1.30 (120.0s data=0.1s gpu=110.0s val=9.9s)\n"
        f"[ep 002/002] loss=1.10 val_loss=1.05 ({steady_s + 2.1:.1f}s data=0.1s gpu={steady_s:.1f}s val=2.0s)\n",
        encoding="utf-8",
    )
    if mtime is not None:
        os.utime(p, (mtime, mtime))
    return p


def _cli(e2e_d: pathlib.Path, col_d: pathlib.Path, *extra: str) -> tuple[int, str]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = campaign_ratchet.main(
            ["--e2e-roots", str(e2e_d), "--colab-roots", str(col_d), *extra]
        )
    return rc, buf.getvalue()


def _ledger(e2e_d: pathlib.Path, col_d: pathlib.Path, **kw: Any) -> dict[str, Any]:
    kw.setdefault("git_state", None)
    return campaign_ratchet.build_campaign_ledger(
        e2e_roots=[e2e_d], colab_roots=[col_d], **kw
    )


def _burn(path: pathlib.Path, share: float) -> pathlib.Path:
    return _jwrite(
        path,
        {
            "totals": {"eq_per_hr": 1_000_000},
            "by_agent": {"perf-watch-1": {"killed": False, "eq_share_pct": share}},
        },
    )


def _git(ahead: int = 0, hrs: float = 0.0) -> dict[str, Any]:
    return {
        "upstream": "origin/master",
        "commits_ahead": ahead,
        "hours_since_push": hrs,
    }


def _tick(
    *,
    stale: list[str] | None = None,
    meta: list[str] | None = None,
    score: float = 0.85,
    ood: float = 0.85,
    verdict: str = "STRICT_KEEP",
    gpu_s: float | None = 50.0,
    burn_eq: float | None = None,
    **extra: Any,
) -> dict[str, Any]:
    latest: dict[str, float] = {"e2e_score": score}
    if gpu_s is not None:
        latest["gpu_s"] = gpu_s
    if burn_eq is not None:
        latest["burn_eq_per_hr"] = burn_eq
    return {
        "stale_axes": stale or [],
        "meta_warnings": meta or [],
        "top3_roi_axes": ["e2e_score"],
        "axis_latest": latest,
        "ood_e2e_score": ood,
        "pareto_verdict": verdict,
        **extra,
    }


class CampaignRatchetMetaTest(unittest.TestCase):
    """Verify spec overrides, [META-WARN], Goedel anchors, and Level-2+ event clock."""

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
            (10, 4.0, 3.5),
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            fb = campaign_ratchet.load_harness_spec(repo_root=root)
            self.assertEqual(
                (fb.spec_source, len(fb.pareto_metrics())), ("built-in", 7)
            )
            c_spec = _jwrite(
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
                _jwrite(
                    e2e_d / n / "eval_e2e.json",
                    {
                        "schema_version": "rsi_metrics_v1",
                        "run_name": n,
                        "started_utc": ts,
                        "metrics": {"pass_at_1": acc, "latency_ms": lat},
                    },
                )

            rc, out = _cli(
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
                _e2e(e2e_d, f"id_{idx}", ts, sc, f1=f1, k4=0.25)
            _e2e(e2e_d, "ood_r1", "2026-12-08T07:30:00Z", 0.80, f1=0.80, k4=0.20)

            own_p = _jwrite(
                root / "owners.json",
                {"e2e_score": "lane-id", "matched_k4_arrow_acc": "lane-k4"},
            )
            ceil_p = _jwrite(
                root / "ceilings.json",
                {
                    "ev_f1_20ms": {
                        "wall": "Beat-This ~0.855",
                        "wall_value": 0.855,
                        "break_lever": "LoRA",
                    }
                },
            )
            ledger = _ledger(
                e2e_d,
                col_d,
                owners_json=own_p,
                ceilings_json=ceil_p,
                now_utc=now,
                git_state=_git(),
            )
            ranked = [a["axis"] for a in ledger["next_actions"]]
            self.assertLess(ranked.index("ood_e2e_score"), ranked.index("e2e_score"))
            self.assertEqual(
                [c["axis"] for c in ledger["ceiling_broken"]], ["ev_f1_20ms"]
            )

            rc, md = _cli(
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
            _e2e(e2e_d, "id_1", "2026-12-08T06:00:00Z", 0.90)
            _e2e(e2e_d, "id_2", "2026-12-08T07:00:00Z", 0.88, f1=0.82, dec=1.6)
            _e2e(e2e_d, "id_3", "2026-12-08T07:30:00Z", 0.87, f1=0.81, dec=1.8)
            _e2e(e2e_d, "ood_old", "2026-12-08T02:00:00Z", 0.85)
            burn_bad = _burn(root / "burn_bad.json", 4.8)
            bad = _ledger(
                e2e_d, col_d, burn_json=burn_bad, now_utc=now, git_state=_git(11, 2.5)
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

            _e2e(e2e_d, "ood_fresh", "2026-12-08T07:45:00Z", 0.88)
            _e2e(e2e_d, "id_4", "2026-12-08T07:40:00Z", 0.92, f1=0.88, dec=0.9)
            _tlog(col_d, "g_fresh", mtime=now.timestamp())
            owners = _jwrite(
                root / "owners.json",
                {ax["axis"]: "worker-1" for ax in bad["stale_axes"]},
            )
            clean = _ledger(
                e2e_d,
                col_d,
                burn_json=_burn(root / "burn_ok.json", 1.5),
                owners_json=owners,
                now_utc=now,
                git_state=_git(),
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
            _e2e(e2e_d, "id_1", "2026-12-08T11:30:00Z", 0.90)
            _e2e(e2e_d, "ood_1", "2026-12-08T11:30:00Z", 0.88)

            miss_w = [
                w
                for w in _ledger(e2e_d, col_d, now_utc=now)["meta_warnings"]
                if w["code"] == "train_log_stale"
            ]
            self.assertEqual(len(miss_w), 1)
            self.assertIn(str(col_d), miss_w[0]["message"])

            _tlog(
                col_d,
                "old_run",
                mtime=(now - datetime.timedelta(hours=10.5)).timestamp(),
            )
            lag_w = [
                w
                for w in _ledger(e2e_d, col_d, now_utc=now)["meta_warnings"]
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
                    for w in _ledger(e2e_d, col_d, spec=spec_off, now_utc=now)[
                        "meta_warnings"
                    ]
                ],
            )

            _tlog(
                col_d, "fresh", mtime=(now - datetime.timedelta(hours=1.0)).timestamp()
            )
            fresh = _ledger(e2e_d, col_d, now_utc=now)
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
                sp = _jwrite(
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
                rc_s, out_s = _cli(
                    root / "e2e", root / "colab", "--spec", str(sp), "--strict-meta"
                )
                self.assertEqual(rc_s, 2)
                self.assertIn("[META-WARN: immutable_anchor_violated]", out_s)

            ticks_persist = [
                _tick(disk_counts={"allpad_e2e": 1}),
                _tick(verdict="REGRESSION", ood=0.84, disk_counts={"allpad_e2e": 2}),
                _tick(verdict="REGRESSION", ood=0.84, disk_counts={"allpad_e2e": 3}),
                {
                    **_tick(ood=0.85, disk_counts={"allpad_e2e": 4}),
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
                _tick(stale=["gpu_s"], disk_counts={"allpad_e2e": i + 1})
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
            rc_b, _ = _cli(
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
                _tick(stale=["e2e_score"], score=0.88, ood=0.85),
                _tick(score=0.90, ood=0.86),
                _tick(score=0.91, ood=0.87),
                _tick(score=0.92, ood=0.88),
            ]
            hist_p.write_text(
                "\n".join(json.dumps(t) for t in good) + "\n", encoding="utf-8"
            )
            rc_rec, rec_out = _cli(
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

    def test_event_clock_collapses_idle_burn_jitter_and_preserves_alert_resolution(
        self,
    ) -> None:
        """Collapse idle 15m ticks with unchanged disk_counts/non-burn metrics; keep alert transitions."""
        idle_counts = {"allpad_e2e": 5, "ood_e2e": 2, "train_gpu": 3, "train_tpu": 1}
        idle_wait = [
            _tick(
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
            _tick(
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
                _, md = _cli(
                    root / "e2e", root / "colab", "--meta-history-jsonl", str(p)
                )
                self.assertIn(needle, md)

        alert_idle = [
            _tick(disk_counts=idle_counts, burn_eq=1e6),
            _tick(disk_counts=idle_counts, meta=["watcher_burn_high"], burn_eq=5e6),
            _tick(disk_counts=idle_counts, meta=["watcher_burn_high"], burn_eq=5.2e6),
            _tick(disk_counts=idle_counts, burn_eq=1.2e6),
            _tick(disk_counts=idle_counts, burn_eq=1.1e6),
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
            _tick(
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
        from tools.campaign import campaign_ratchet_self_improve as si  # noqa: PLC0415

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
            meta.compute_next_actions(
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
            len(meta.detect_broken_ceilings([ax_brk], spec=bad_spec, noise_tol=0.001)),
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
        # plateau_pivot_runs == 0 skips plateau_axes scan (572->589).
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
