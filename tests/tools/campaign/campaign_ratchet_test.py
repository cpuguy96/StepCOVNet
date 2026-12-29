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
from unittest import mock

from stepcovnet import e2e_eval
from tools.campaign import campaign_ratchet, campaign_ratchet_types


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


class CampaignRatchetTest(unittest.TestCase):
    """Verify auto-ratchet tightening, stale-axis alarms, Pareto diffs, and buckets."""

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

    def test_default_colab_roots_cover_model_dirs_and_dedupe_by_run_name(self) -> None:
        self.assertEqual(
            campaign_ratchet.DEFAULT_COLAB_ROOTS,
            (
                "experiments/colab",
                "runs",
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

    def test_infer_stage_bucket_distinguishes_ddc_and_ddcl_placement_from_selection(
        self,
    ) -> None:
        infer = campaign_ratchet_types.infer_stage_bucket
        self.assertEqual(infer(None, "ddcl_mert_placement_fraxtil"), "stage1")
        self.assertEqual(infer(None, "ddc_placement_fraxtil"), "stage1")
        self.assertEqual(infer("ddcl_placement", "custom_run"), "stage1")
        self.assertEqual(infer(None, "ddcl_selection_fraxtil_orig"), "stage2")
        self.assertEqual(infer(None, "ddc_selection_fraxtil_orig"), "stage2")
        self.assertEqual(infer(None, "ddcl_r2"), "stage2")

    def test_defaults_and_engine_remaining_branches(self) -> None:
        sp = campaign_ratchet.load_harness_spec()
        self.assertEqual(sp.find_metric("nonexistent_axis"), (None, ""))
        eng = campaign_ratchet.campaign_ratchet_engine
        # at_target=True when neither roofline_floor nor ratchet_kind sets target.
        ax = eng.compute_axis_summary(
            [("r1", 1.0)],
            axis="x",
            cohort="allpad",
            label="X",
            direction="max",
            unit="",
            roofline_floor=None,
            ratchet_kind="none",
            stale_window=1,
            improvement_tol=0.1,
        )
        self.assertIsNotNone(ax)
        assert ax is not None
        self.assertTrue(ax.at_target)
        # stale_window >= runs_since_improvement < stale_lit_ceiling hits TIER-B/C tag.
        ax_esc = eng.compute_axis_summary(
            [("r1", 0.5), ("r2", 0.5), ("r3", 0.5)],
            axis="x",
            cohort="allpad",
            label="X",
            direction="max",
            unit="",
            roofline_floor=0.9,
            ratchet_kind="none",
            stale_window=2,
            stale_lit_ceiling=5,
            improvement_tol=0.01,
        )
        self.assertIsNotNone(ax_esc)
        assert ax_esc is not None
        self.assertEqual(ax_esc.escalation_tag, "[ESCALATE: TIER-B/C]")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            b_p = root / "b.json"
            a_p = root / "a.json"
            b_p.write_text(
                json.dumps(
                    {
                        "schema_version": campaign_ratchet.campaign_ratchet_io.GENERIC_METRICS_SCHEMA,
                        "run_name": "before",
                        "guardrails_pass": False,
                        "metrics": {"e2e_score": 0.8},
                    }
                ),
                encoding="utf-8",
            )
            a_p.write_text(
                json.dumps(
                    {
                        "schema_version": campaign_ratchet.campaign_ratchet_io.GENERIC_METRICS_SCHEMA,
                        "run_name": "after",
                        "guardrails_pass": True,
                        "metrics": {"e2e_score": 0.85},
                    }
                ),
                encoding="utf-8",
            )
            diff = eng.compare_e2e_pareto(b_p, a_p)
            self.assertIn("guardrails_pass", diff["improved_axes"])
            with self.assertRaisesRegex(ValueError, "Failed to load"):
                eng.compare_e2e_pareto(root / "missing.json", a_p)
            # burn cohort with non-numeric value skipped in compute_all_axes.
            axes_b = eng.build_all_axes(
                e2e_grouped={"allpad": [], "ood": []},
                train_runs=[],
                burn={"eq_per_hr": "not-num"},
                stale_window=3,
                noise_tol=0.001,
                explicit_tol=False,
                ceilings={},
                spec=sp,
            )
            self.assertEqual(axes_b, [])

    def test_cli_uses_persistent_campaign_state_dir_and_atomic_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            e2e_d, col_d = root / "e2e", root / "colab"
            state_dir = root / "campaign_state"
            out_file = root / "out" / "ledger.json"
            _e2e(e2e_d, "r1", "2026-12-08T00:00:00Z", 0.80)
            _jwrite(
                state_dir / "swarm_burn_latest.json",
                {"totals": {"eq_per_hr": 200_000.0, "calls_per_hr": 10.0}},
            )
            _jwrite(
                state_dir / "swarm_axis_owners.json",
                {"e2e_score": "coder-test"},
            )
            with (
                mock.patch.dict(
                    os.environ,
                    {"STEPCOVNET_CAMPAIGN_STATE_DIR": str(state_dir)},
                    clear=False,
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc = campaign_ratchet.main(
                    [
                        "--e2e-roots",
                        str(e2e_d),
                        "--colab-roots",
                        str(col_d),
                        "--format",
                        "json",
                        "--output",
                        str(out_file),
                    ]
                )
            self.assertEqual(rc, 0)
            data = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(data["spec_version"], "rsi_harness_v1")
            self.assertEqual(list(out_file.parent.glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
