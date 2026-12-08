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

from stepcovnet import e2e_eval
from tools import campaign_ratchet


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
    kind: float = 0.78,
    k4: float = 0.22,
    hold: float = 0.32,
    dcal: float = 0.98,
    dec: float = 1.20,
    ok: bool = True,
) -> pathlib.Path:
    mode_obj = {
        "n_songs": 10,
        "n_charts": 20,
        "e2e_score": score,
        "ev_f1_20ms": f1,
        "ev_f1_50ms": f1 + 0.01,
        "matched_note_kind_acc": kind,
        "matched_k4_arrow_acc": k4,
        "matched_hold_f1": hold,
        "density_ratio": 1.0 + (1.0 - dcal),
        "density_cal": dcal,
        "n_violations": 0 if ok else 2,
        "sec_per_song": dec * 2.0,
        "sec_per_chart": dec,
        "guardrails_pass": ok,
        "guardrail_failures": [] if ok else ["violations"],
        **dict.fromkeys(
            (
                "arrow_dist_match",
                "note_kind_dist_match",
                "style_match",
                "pack_monotonicity_rate",
            ),
            0.99,
        ),
    }
    return _jwrite(
        base / name / "eval_e2e.json",
        {
            "schema_version": e2e_eval.SCHEMA_VERSION,
            "run_name": name,
            "started_utc": ts,
            "n_songs": 10,
            "n_charts": 20,
            "modes": {"e2e": mode_obj},
            "perf_profile": {"status": "PASS", "sec_per_chart_decode": dec},
        },
    )


def _tlog(
    base: pathlib.Path,
    name: str,
    steady: tuple[float, ...],
    *,
    dev: str = "cuda",
    util: float | None = 86.0,
    mtime: float | None = None,
    stage: str | None = None,
) -> pathlib.Path:
    st = f"stage={stage} " if stage else ""
    gn = "tpu" if dev == "tpu" else "NVIDIA_L4"
    lines = [
        f"[perf-meta] {st}device={dev} gpu_name={gn} amp=bf16 compile=true batch_size=16 steps_per_epoch=100 params=1000000",
        "[ep 001/004] loss=1.50 val_loss=1.30 (120.0s data=0.1s gpu=110.0s val=9.9s)",
    ]
    for idx, gs in enumerate(steady, start=2):
        lines.append(
            f"[ep {idx:03d}/004] loss=1.10 val_loss=1.05 ({gs + 2.1:.1f}s data=0.1s gpu={gs:.1f}s val=2.0s)"
        )
    if util is not None and dev == "cuda":
        lines.append(
            f"[perf-steady] ep={len(steady) + 1} gpu_s={steady[-1]:.2f} steps=100 "
            f"ms_per_step={steady[-1] * 10.0:.1f} samples_per_s=50.0 gpu_util_pct={util:.0f} gpu_mem_pct=55"
        )
    p = base / name / "train.log"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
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
) -> dict[str, Any]:
    latest: dict[str, float] = {"e2e_score": score}
    if gpu_s is not None:
        latest["gpu_s"] = gpu_s
    return {
        "stale_axes": stale or [],
        "meta_warnings": meta or [],
        "top3_roi_axes": ["e2e_score"],
        "axis_latest": latest,
        "ood_e2e_score": ood,
        "pareto_verdict": verdict,
    }


class CampaignRatchetTest(unittest.TestCase):
    """Verify auto-ratchet tightening, stale-axis alarms, Pareto diffs, and Meta-Harness."""

    def test_auto_ratchet_tightening_and_roofline_floors(self) -> None:
        """GPU 96s -> 48s tightens target to 40.8s; floor clamps at 25s GPU / 45s TPU."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            e2e_d, col_d = root / "e2e", root / "colab"
            _tlog(col_d, "gpu_r1", (96.0, 96.0), util=86.0, mtime=1_700_000_100.0)
            _tlog(col_d, "gpu_r2", (48.0, 48.0), util=88.0, mtime=1_700_000_200.0)
            _tlog(
                col_d,
                "tpu_r1",
                (90.0, 90.0),
                dev="tpu",
                util=None,
                mtime=1_700_000_300.0,
            )
            _e2e(e2e_d, "id_r1", "2026-12-08T01:00:00Z", 0.900, dec=1.00)

            ledger = _ledger(e2e_d, col_d)
            axes = {a["axis"]: a for a in ledger["axes"]}
            g = axes["train_gpu_steady_s_ep"]
            self.assertEqual(
                (g["baseline"], g["best_ever"], g["stale_alarm"]), (96.0, 48.0, False)
            )
            self.assertAlmostEqual(g["ratchet_target"], 40.8, places=2)
            self.assertAlmostEqual(
                axes["gpu_util_pct"]["ratchet_target"], 91.0, places=1
            )
            self.assertAlmostEqual(
                axes["train_tpu_steady_s_ep"]["ratchet_target"], 76.5, places=2
            )
            self.assertAlmostEqual(
                axes["sec_per_chart_decode"]["ratchet_target"], 0.85, places=2
            )

            fast = campaign_ratchet.compute_axis_summary(
                [("r1", 30.0), ("r2", 20.0), ("r3", 20.0), ("r4", 20.0)],
                axis="train_gpu_steady_s_ep",
                cohort="train_gpu",
                label="Train GPU s/ep",
                direction="min",
                unit="s",
                roofline_floor=25.0,
                ratchet_kind="latency",
                stale_window=2,
            )
            assert fast is not None
            self.assertEqual(
                (fast.ratchet_target, fast.at_target, fast.stale_alarm),
                (25.0, True, False),
            )

            max_u = campaign_ratchet.compute_axis_summary(
                [("r1", 93.0), ("r2", 95.0), ("r3", 95.0), ("r4", 95.0)],
                axis="gpu_util_pct",
                cohort="train_gpu",
                label="GPU Util",
                direction="max",
                unit="%",
                roofline_floor=95.0,
                ratchet_kind="gpu_util",
                stale_window=2,
            )
            assert max_u is not None
            self.assertEqual((max_u.ratchet_target, max_u.at_target), (95.0, True))

    def test_stale_axis_alarm_and_allpad_ood_separation(self) -> None:
        """Flag [STALE-AXIS] when below target with >=2 flat runs; split AllPAD vs OOD."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            e2e_d, col_d = root / "e2e", root / "colab"
            _jwrite(e2e_d / "bad_wrap" / "eval_e2e.json", {"candidates": []})
            for n, ts, s, k4, dec in (
                ("wave1", "2026-12-08T01:00:00Z", 0.880, 0.200, 1.40),
                ("wave2", "2026-12-08T02:00:00Z", 0.900, 0.210, 1.10),
                ("wave3", "2026-12-08T03:00:00Z", 0.8995, 0.215, 1.12),
                ("wave4", "2026-12-08T04:00:00Z", 0.8990, 0.220, 1.11),
            ):
                _e2e(e2e_d, n, ts, s, k4=k4, dec=dec)
            _e2e(e2e_d, "ood_fraxtil_w1", "2026-12-08T04:30:00Z", 0.870, k4=0.235)
            for idx, st in enumerate((96.0, 48.0, 48.0, 49.0), start=1):
                _tlog(
                    col_d,
                    f"r{idx}",
                    (st, st),
                    util=86.0,
                    mtime=1_700_000_000.0 + idx * 100.0,
                )

            ledger = _ledger(e2e_d, col_d, stale_window=2)
            cnt = ledger["counts"]
            self.assertEqual(
                (cnt["allpad_e2e"], cnt["ood_e2e"], cnt["train_gpu"]), (4, 1, 4)
            )
            axes = {a["axis"]: a for a in ledger["axes"]}
            self.assertTrue(
                axes["e2e_score"]["stale_alarm"]
                and axes["train_gpu_steady_s_ep"]["stale_alarm"]
                and axes["gpu_util_pct"]["stale_alarm"]
            )
            self.assertFalse(axes["matched_k4_arrow_acc"]["stale_alarm"])
            self.assertEqual(
                (
                    axes["e2e_score"]["runs_since_improvement"],
                    axes["ood_e2e_score"]["latest"],
                ),
                (2, 0.870),
            )

            w3 = {a["axis"]: a for a in _ledger(e2e_d, col_d, stale_window=3)["axes"]}
            self.assertFalse(
                w3["e2e_score"]["stale_alarm"]
                or w3["train_gpu_steady_s_ep"]["stale_alarm"]
            )
            self.assertTrue(w3["gpu_util_pct"]["stale_alarm"])

    def test_pareto_diff_strict_keep_tradeoff_regression_and_guardrail_override(
        self,
    ) -> None:
        """Verify STRICT_KEEP, TRADEOFF, REGRESSION, 10bps tol, and guardrail override."""
        with tempfile.TemporaryDirectory() as tmp:
            r = pathlib.Path(tmp)
            b = _e2e(r, "b", "2026-12-08T01:00:00Z", 0.9000)
            s = _e2e(
                r,
                "s",
                "2026-12-08T02:00:00Z",
                0.9030,
                f1=0.8492,
                kind=0.7820,
                k4=0.2205,
                hold=0.3300,
                dcal=0.9850,
                dec=1.1000,
            )
            k = campaign_ratchet.compare_e2e_pareto(b, s)
            self.assertEqual((k["verdict"], k["regressed_axes"]), ("STRICT_KEEP", []))
            self.assertIn("ev_f1_20ms", k["tie_axes"])

            t = _e2e(
                r,
                "t",
                "2026-12-08T03:00:00Z",
                0.9000,
                kind=0.7750,
                hold=0.3400,
                dec=1.6000,
            )
            self.assertEqual(
                campaign_ratchet.compare_e2e_pareto(b, t)["verdict"], "TRADEOFF"
            )
            reg = _e2e(r, "r", "2026-12-08T04:00:00Z", 0.8950, f1=0.8480, dec=1.3500)
            self.assertEqual(
                campaign_ratchet.compare_e2e_pareto(b, reg)["verdict"], "REGRESSION"
            )
            g = _e2e(
                r, "g", "2026-12-08T05:00:00Z", 0.9300, f1=0.8800, dec=0.8000, ok=False
            )
            gr = campaign_ratchet.compare_e2e_pareto(b, g)
            self.assertEqual(
                (gr["verdict"], gr["guardrail_override"]), ("REGRESSION", True)
            )

    def test_cli_markdown_json_burn_and_output(self) -> None:
        """Render Markdown (ROI, meta-audit, 5-lever health), JSON, burn ingestion, and --output."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            e2e_d, col_d = root / "e2e", root / "colab"
            p1 = _e2e(e2e_d, "r1", "2026-12-08T01:00:00Z", 0.900)
            p2 = _e2e(e2e_d, "r2", "2026-12-08T02:00:00Z", 0.905, dec=1.05)
            _tlog(col_d, "g1", (50.0, 50.0))
            burn_p = _jwrite(
                root / "burn.json",
                {
                    "totals": {
                        "eq_per_hr": 1_500_000,
                        "calls_per_hr": 42.0,
                        "cache_hit_pct": 88.5,
                    },
                    "warnings": ["[BURN-WARN] demo"],
                },
            )
            out_md = root / "out" / "ledger.md"

            rc, md = _cli(
                e2e_d,
                col_d,
                "--burn-json",
                str(burn_p),
                "--compare-before",
                str(p1),
                "--compare-after",
                str(p2),
                "--all-history",
                "--output",
                str(out_md),
            )
            self.assertEqual(rc, 0)
            for tok in (
                "Top-3 Optimal Next Actions (ROI-Ranked)",
                "### Meta-Harness Self-Audit",
                "5-Lever Loop Health",
                "1.50M eq/h",
            ):
                self.assertIn(tok, md)
            self.assertTrue(out_md.is_file())

            rc_j, j_out = _cli(e2e_d, col_d, "--all-history", "--format", "json")
            self.assertEqual(rc_j, 0)
            parsed = json.loads(j_out)
            self.assertEqual(
                (parsed["counts"]["allpad_e2e"], parsed["pareto_diff"]["verdict"]),
                (2, "STRICT_KEEP"),
            )
            self.assertIn("meta_warnings", parsed)
            self.assertIn("next_actions", parsed)
            with self.assertRaises(ValueError):
                campaign_ratchet.main(["--compare-before", str(p1)])

    def test_stale_axis_tier_escalation_tags(self) -> None:
        """Emit [ESCALATE: TIER-B/C] at stale=2..3 and [ESCALATE: LITERATURE-OR-CEILING] at >=4."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            e2e_d, col_d = root / "e2e", root / "colab"
            for n, ts, s, f1, k4 in (
                ("w1", "2026-12-08T01:00:00Z", 0.880, 0.860, 0.200),
                ("w2", "2026-12-08T02:00:00Z", 0.890, 0.855, 0.205),
                ("w3", "2026-12-08T03:00:00Z", 0.905, 0.854, 0.210),
                ("w4", "2026-12-08T04:00:00Z", 0.904, 0.854, 0.215),
                ("w5", "2026-12-08T05:00:00Z", 0.903, 0.853, 0.220),
            ):
                _e2e(e2e_d, n, ts, s, f1=f1, k4=k4)

            axes = {a["axis"]: a for a in _ledger(e2e_d, col_d, stale_window=2)["axes"]}
            self.assertEqual(
                axes["e2e_score"]["escalation_tag"], "[ESCALATE: TIER-B/C]"
            )
            self.assertEqual(
                axes["ev_f1_20ms"]["escalation_tag"],
                "[ESCALATE: LITERATURE-OR-CEILING]",
            )
            self.assertIsNone(axes["matched_k4_arrow_acc"]["escalation_tag"])

    def test_ceilings_json_suppresses_stale_and_prints_wall_and_lever(self) -> None:
        """Registered --ceilings-json metrics emit [CEILING] with wall & lever and suppress stale."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            e2e_d, col_d = root / "e2e", root / "colab"
            for idx in range(5):
                _e2e(
                    e2e_d,
                    f"r{idx}",
                    f"2026-12-08T0{idx + 1}:00:00Z",
                    0.900,
                    f1=0.855,
                    k4=0.200 + 0.01 * idx,
                )
            ceil_p = _jwrite(
                root / "ceilings.json",
                {
                    "ev_f1_20ms": {
                        "wall": "Beat-This! onset ceiling ~0.855 on Fraxtil",
                        "break_lever": "Phase-2 Beat-This! LoRA",
                    }
                },
            )

            rc, md = _cli(e2e_d, col_d, "--ceilings-json", str(ceil_p), "--all-history")
            self.assertEqual(rc, 0)
            self.assertIn("`[CEILING]`", md)
            self.assertIn("Beat-This! onset ceiling ~0.855 on Fraxtil", md)
            self.assertNotIn(
                "`[STALE-AXIS]` `[ESCALATE: LITERATURE-OR-CEILING]` `ev_f1_20ms`", md
            )

            axes = {
                a["axis"]: a
                for a in _ledger(e2e_d, col_d, ceilings_json=ceil_p)["axes"]
            }
            self.assertEqual(
                (axes["ev_f1_20ms"]["stale_alarm"], axes["e2e_score"]["stale_alarm"]),
                (False, True),
            )

    def test_spec_schema_load_fallback_and_custom_domain_override(self) -> None:
        """Load configs/rsi_harness.json, fall back when missing, and override with custom domain spec."""
        spec = campaign_ratchet.load_harness_spec()
        self.assertEqual(
            (spec.schema_version, spec.stale_tier_bc, spec.stale_lit_ceiling),
            ("rsi_harness_v1", 2, 4),
        )
        self.assertEqual(
            (
                spec.pareto_noise_tol,
                spec.ratchet_speedup_factor,
                spec.campaign_window_hours,
            ),
            (0.001, 0.85, 48.0),
        )
        self.assertEqual(
            (
                spec.meta_invariants.max_commits_ahead,
                spec.meta_invariants.max_watcher_burn_share_pct,
            ),
            (10, 3.5),
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            fb = campaign_ratchet.load_harness_spec(repo_root=root)
            self.assertEqual(
                (fb.spec_source, len(fb.pareto_metrics())), ("built-in", 7)
            )

            m1 = {
                "id": "pass_at_1",
                "label": "Pass@1",
                "cohorts": ["allpad"],
                "direction": "max",
                "roofline_floor": 0.90,
                "priority_weight": 3.0,
            }
            m2 = {
                "id": "latency_ms",
                "label": "Latency ms",
                "cohorts": ["allpad"],
                "direction": "min",
                "unit": "ms",
                "roofline_floor": 10.0,
                "ratchet_kind": "latency",
                "ratchet_factor": 0.5,
            }
            c_spec = _jwrite(
                root / "custom.json",
                {
                    "schema_version": "custom_v2",
                    "domain": "custom_nlp",
                    "pareto_noise_tol": 0.02,
                    "stale_tier_bc": 1,
                    "stale_lit_ceiling": 3,
                    "ratchet_speedup_factor": 0.5,
                    "metrics": [m1, m2],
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
            self.assertEqual(
                (parsed["spec_version"], parsed["stale_window"]), ("custom_v2", 1)
            )
            self.assertEqual(
                (set(axes), axes["pass_at_1"]["stale_alarm"]),
                ({"pass_at_1", "latency_ms"}, True),
            )
            self.assertEqual(
                (
                    axes["latency_ms"]["ratchet_target"],
                    parsed["pareto_diff"]["verdict"],
                ),
                (15.0, "STRICT_KEEP"),
            )

    def test_scoped_train_buckets_and_campaign_window(self) -> None:
        """Bucket Stage-1 vs Stage-2 separately so fast old runs never trigger false stale alarms."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            e2e_d, col_d = root / "e2e", root / "colab"
            now = datetime.datetime(2026, 12, 8, 8, 0, 0, tzinfo=datetime.UTC)
            t_old = (now - datetime.timedelta(hours=72)).timestamp()
            t_new = (now - datetime.timedelta(hours=2)).timestamp()
            _tlog(col_d, "s1_old", (39.0, 39.0), stage="itgpt", mtime=t_new - 200)
            _tlog(col_d, "s2_r1", (52.0, 52.0), stage="selection", mtime=t_new - 100)
            _tlog(col_d, "ddcl_r2", (46.0, 46.0), mtime=t_new)
            _tlog(col_d, "s2_stale_old", (26.0, 26.0), stage="selection", mtime=t_old)
            _tlog(col_d, "k4_tpu", (70.0, 70.0), dev="tpu", util=None, mtime=t_new)

            ledger = _ledger(e2e_d, col_d, since_hours=48.0, now_utc=now)
            axes = {a["axis"]: a for a in ledger["axes"]}
            self.assertIn("train_gpu_stage1_steady_s_ep", axes)
            self.assertIn("train_gpu_stage2_steady_s_ep", axes)
            self.assertIn("train_tpu_stage2_steady_s_ep", axes)
            self.assertNotIn("train_gpu_steady_s_ep", axes)
            self.assertFalse(axes["train_gpu_stage2_steady_s_ep"]["stale_alarm"])
            self.assertEqual(
                (
                    axes["train_gpu_stage2_steady_s_ep"]["best_ever"],
                    ledger["loop_health"]["hw_utilization"]["gpu_latest_s"],
                ),
                (46.0, 46.0),
            )

            all_ax = {
                a["axis"]: a
                for a in _ledger(e2e_d, col_d, since_hours=0.0, now_utc=now)["axes"]
            }
            self.assertEqual(all_ax["train_gpu_stage2_steady_s_ep"]["n_runs"], 3)

            m_unscoped = campaign_ratchet.campaign_ratchet_spec.MetricSpec(
                "train_gpu_steady_s_ep",
                "GPU",
                ("train_gpu",),
                "min",
                source_field="steady_s_ep",
                pareto=False,
            )
            unscoped_spec = campaign_ratchet.HarnessSpec(
                domain="custom_train", metrics=(m_unscoped,)
            )
            u_axes = {
                a["axis"]: a
                for a in _ledger(e2e_d, col_d, spec=unscoped_spec, now_utc=now)["axes"]
            }
            self.assertEqual(u_axes["train_gpu_steady_s_ep"]["n_runs"], 4)

    def test_roi_next_actions_and_ceiling_broken(self) -> None:
        """Rank unowned high-weight OOD ahead of owned axes; detect [CEILING-BROKEN]."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            e2e_d, col_d = root / "e2e", root / "colab"
            now = datetime.datetime(2026, 12, 8, 8, 0, 0, tzinfo=datetime.UTC)
            for idx, (sc, f1) in enumerate(
                ((0.90, 0.855), (0.90, 0.855), (0.90, 0.880))
            ):
                _e2e(
                    e2e_d,
                    f"id_{idx}",
                    (now - datetime.timedelta(hours=3 - idx)).strftime(
                        "%Y-%m-%dT%H:%M:%SZ"
                    ),
                    sc,
                    f1=f1,
                    k4=0.25,
                )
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
        """Trigger and cleanly suppress all 5 [META-WARN] process-drift invariants."""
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
                    "unowned_stale_axis",
                    "watcher_burn_high",
                    "pareto_regression",
                },
            )

            _e2e(e2e_d, "ood_fresh", "2026-12-08T07:45:00Z", 0.88)
            _e2e(e2e_d, "id_4", "2026-12-08T07:40:00Z", 0.92, f1=0.88, dec=0.9)
            owners = _jwrite(
                root / "owners.json",
                {ax["axis"]: "worker-1" for ax in bad["stale_axes"]},
            )
            burn_ok = _burn(root / "burn_ok.json", 1.5)
            clean = _ledger(
                e2e_d,
                col_d,
                burn_json=burn_ok,
                owners_json=owners,
                now_utc=now,
                git_state=_git(),
            )
            self.assertEqual(clean["meta_warnings"], [])
            self.assertIsNone(
                campaign_ratchet.campaign_ratchet_io.probe_git_state(root)
            )

    def test_goedel_immutable_anchors_and_level2_meta_self_improve(self) -> None:
        """Catch weakened/emptied anchors; verify edge-triggered blind spots & typed JSONL."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            m_weak = [
                {"id": "e2e_score", "cohorts": ["allpad"], "roofline_floor": 0.70}
            ]
            weak_p = _jwrite(
                root / "weak.json",
                {
                    "domain": "stepcovnet",
                    "immutable_anchors": {},
                    "meta_invariants": {"max_commits_ahead": 99},
                    "metrics": m_weak,
                },
            )
            rc_strict, out = _cli(
                root / "e2e", root / "colab", "--spec", str(weak_p), "--strict-meta"
            )
            self.assertEqual(rc_strict, 2)
            self.assertIn("[META-WARN: immutable_anchor_violated]", out)

            empty_a = _jwrite(
                root / "empty_a.json",
                {
                    "domain": "stepcovnet",
                    "immutable_anchors": {"required_axes": []},
                    "metrics": [
                        {
                            "id": "e2e_score",
                            "cohorts": ["allpad"],
                            "roofline_floor": 1.0,
                        }
                    ],
                },
            )
            self.assertEqual(
                _cli(
                    root / "e2e",
                    root / "colab",
                    "--spec",
                    str(empty_a),
                    "--strict-meta",
                )[0],
                2,
            )

            ticks_persist = [
                _tick(),
                _tick(verdict="REGRESSION", ood=0.84),
                _tick(verdict="REGRESSION", ood=0.84),
                {**_tick(ood=0.85), "ceiling_broken": ["ev_f1_20ms"]},
            ]
            res_p = campaign_ratchet.evaluate_meta_harness_health(ticks_persist)
            self.assertEqual(
                (res_p["blind_spot_count"], res_p["ceiling_break_count"]), (1, 1)
            )
            self.assertEqual(
                {t["code"] for t in res_p["triggers"]},
                {"roi_miscalibrated", "blind_spot_detected"},
            )

            ticks_noisy = [_tick(stale=["gpu_s"]) for _ in range(4)]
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
                '{"stale_axes": 5, "top3_roi_axes": "oops", "axis_latest": {"e2e_score": null, "b": "str", "flag": true}, "ood_e2e_score": "bad"}\n{"stale_axes": ["a"], "top3_roi_axes": ["e2e_score"], "axis_latest": {"e2e_score": 0.90}}\n',
                encoding="utf-8",
            )
            self.assertEqual(
                _cli(
                    root / "e2e",
                    root / "colab",
                    "--meta-history-jsonl",
                    str(bad_jsonl),
                    "--format",
                    "json",
                )[0],
                0,
            )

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
            self.assertEqual(len(hist_p.read_text(encoding="utf-8").splitlines()), 5)

    def test_default_colab_roots_cover_model_dirs_and_dedupe_by_run_name(self) -> None:
        self.assertEqual(
            campaign_ratchet.DEFAULT_COLAB_ROOTS,
            (
                "experiments/colab",
                "models/onset",
                "models/selection",
                "models_wsl/ddc",
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            p_old = _tlog(
                root / "colab",
                "s1_bigla_run",
                (88.0, 90.0),
                stage="itgpt_placement",
                mtime=1_700_000_000,
            )
            p_new = _tlog(
                root / "onset",
                "s1_bigla_run",
                (34.0, 34.2),
                stage="itgpt_placement",
                mtime=1_700_000_900,
            )
            recs = campaign_ratchet.scan_train_logs([root / "colab", root / "onset"])
            self.assertEqual(len(recs), 1)
            self.assertEqual(recs[0].log_path, str(p_new))
            self.assertNotEqual(recs[0].log_path, str(p_old))
            self.assertAlmostEqual(recs[0].steady_s_ep, 34.1, places=1)


if __name__ == "__main__":
    unittest.main()
