from __future__ import annotations

import contextlib
import io
import json
import os
import pathlib
import tempfile
import unittest

from stepcovnet import e2e_eval
from tools import campaign_ratchet


def _write_e2e_json(
    path: pathlib.Path,
    *,
    run_name: str,
    started_utc: str,
    e2e_score: float,
    ev_f1_20ms: float = 0.85,
    matched_note_kind_acc: float = 0.78,
    matched_k4_arrow_acc: float = 0.22,
    matched_hold_f1: float = 0.32,
    density_cal: float = 0.98,
    sec_per_chart_decode: float = 1.20,
    guardrails_pass: bool = True,
) -> pathlib.Path:
    payload = {
        "schema_version": e2e_eval.SCHEMA_VERSION,
        "run_name": run_name,
        "started_utc": started_utc,
        "n_songs": 10,
        "n_charts": 20,
        "modes": {
            "e2e": {
                "n_songs": 10,
                "n_charts": 20,
                "e2e_score": e2e_score,
                "ev_f1_20ms": ev_f1_20ms,
                "ev_f1_50ms": ev_f1_20ms + 0.01,
                "matched_note_kind_acc": matched_note_kind_acc,
                "matched_k4_arrow_acc": matched_k4_arrow_acc,
                "matched_hold_f1": matched_hold_f1,
                "arrow_dist_match": 0.99,
                "note_kind_dist_match": 0.99,
                "style_match": 0.98,
                "density_ratio": 1.0 + (1.0 - density_cal),
                "density_cal": density_cal,
                "n_violations": 0 if guardrails_pass else 2,
                "doublestep_rate": 0.0001,
                "crossover_rate": 0.18,
                "jack_rate": 0.002,
                "fast_jack_rate": 0.015,
                "panel_entropy": 0.995,
                "max_same_panel_streak": 4,
                "pack_monotonicity_rate": 1.0,
                "sec_per_song": sec_per_chart_decode * 2.0,
                "sec_per_chart": sec_per_chart_decode,
                "guardrails_pass": guardrails_pass,
                "guardrail_failures": [] if guardrails_pass else ["violations"],
            }
        },
        "perf_profile": {
            "status": "PASS",
            "sec_per_chart_decode": sec_per_chart_decode,
        },
        "attribution": {"primary_bottleneck": "stage2_arrow"},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _write_train_log(
    path: pathlib.Path,
    *,
    device: str = "cuda",
    gpu_name: str = "NVIDIA_L4",
    steady_s: tuple[float, ...] = (48.0, 48.0),
    gpu_util_pct: float | None = 86.0,
    mtime_s: float | None = None,
) -> pathlib.Path:
    lines = [
        (
            f"[perf-meta] stage=selection device={device} gpu_name={gpu_name} "
            "amp=bf16 compile=true batch_size=16 steps_per_epoch=100 params=1000000"
        ),
        "[ep 001/004] loss=1.50 val_loss=1.30 (120.0s data=0.1s gpu=110.0s val=9.9s)",
    ]
    for idx, gpu_s in enumerate(steady_s, start=2):
        total = gpu_s + 2.1
        lines.append(
            f"[ep {idx:03d}/004] loss=1.10 val_loss=1.05 ({total:.1f}s data=0.1s gpu={gpu_s:.1f}s val=2.0s)"
        )
    if gpu_util_pct is not None and device == "cuda":
        ms_step = steady_s[-1] * 1000.0 / 100.0
        lines.append(
            f"[perf-steady] ep={len(steady_s) + 1} gpu_s={steady_s[-1]:.2f} steps=100 "
            f"ms_per_step={ms_step:.1f} samples_per_s=50.0 gpu_util_pct={gpu_util_pct:.0f} gpu_mem_pct=55"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if mtime_s is not None:
        os.utime(path, (mtime_s, mtime_s))
    return path


class CampaignRatchetTest(unittest.TestCase):
    """Verify auto-ratchet tightening, stale-axis alarms, and Pareto diffs."""

    def test_auto_ratchet_tightening_and_roofline_floors(self) -> None:
        """GPU 96s -> 48s tightens target to 40.8s; floor clamps at 25s GPU / 45s TPU."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            e2e_dir = root / "e2e"
            colab_dir = root / "colab"

            _write_train_log(
                colab_dir / "gpu_r1" / "train.log",
                steady_s=(96.0, 96.0),
                gpu_util_pct=86.0,
                mtime_s=1_700_000_100.0,
            )
            _write_train_log(
                colab_dir / "gpu_r2" / "train.log",
                steady_s=(48.0, 48.0),
                gpu_util_pct=88.0,
                mtime_s=1_700_000_200.0,
            )
            _write_train_log(
                colab_dir / "tpu_r1" / "train.log",
                device="tpu",
                gpu_name="tpu",
                steady_s=(90.0, 90.0),
                gpu_util_pct=None,
                mtime_s=1_700_000_300.0,
            )
            _write_e2e_json(
                e2e_dir / "id_r1" / "eval_e2e.json",
                run_name="id_r1",
                started_utc="2026-12-08T01:00:00Z",
                e2e_score=0.900,
                sec_per_chart_decode=1.00,
            )

            ledger = campaign_ratchet.build_campaign_ledger(
                e2e_roots=[e2e_dir],
                colab_roots=[colab_dir],
            )
            axes = {a["axis"]: a for a in ledger["axes"]}

            gpu_ax = axes["train_gpu_steady_s_ep"]
            self.assertEqual(gpu_ax["baseline"], 96.0)
            self.assertEqual(gpu_ax["best_ever"], 48.0)
            self.assertEqual(gpu_ax["latest"], 48.0)
            self.assertAlmostEqual(gpu_ax["ratchet_target"], 40.8, places=2)
            self.assertFalse(gpu_ax["stale_alarm"])

            util_ax = axes["gpu_util_pct"]
            self.assertEqual(util_ax["baseline"], 86.0)
            self.assertEqual(util_ax["best_ever"], 88.0)
            self.assertAlmostEqual(util_ax["ratchet_target"], 91.0, places=1)

            tpu_ax = axes["train_tpu_steady_s_ep"]
            self.assertAlmostEqual(tpu_ax["ratchet_target"], 76.5, places=2)

            decode_ax = axes["sec_per_chart_decode"]
            self.assertAlmostEqual(decode_ax["ratchet_target"], 0.85, places=2)

            # Floor clamping below 25s GPU / 45s TPU / 0.5 s/ch and 95% util ceiling
            fast_gpu = campaign_ratchet.compute_axis_summary(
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
            assert fast_gpu is not None
            self.assertEqual(fast_gpu.ratchet_target, 25.0)
            self.assertTrue(fast_gpu.at_target)
            self.assertFalse(fast_gpu.stale_alarm)

            max_util = campaign_ratchet.compute_axis_summary(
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
            assert max_util is not None
            self.assertEqual(max_util.ratchet_target, 95.0)
            self.assertTrue(max_util.at_target)
            self.assertFalse(max_util.stale_alarm)

    def test_stale_axis_alarm_and_allpad_ood_separation(self) -> None:
        """Flag [STALE-AXIS] when below target with >=2 flat runs; split AllPAD vs OOD."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            e2e_dir = root / "e2e"
            colab_dir = root / "colab"

            # Malformed candidate-wrapper JSON should be ignored gracefully
            (e2e_dir / "bad_wrap").mkdir(parents=True, exist_ok=True)
            (e2e_dir / "bad_wrap" / "eval_e2e.json").write_text(
                json.dumps({"candidates": []}), encoding="utf-8"
            )

            # AllPAD: e2e_score peaks at wave2 (0.900) then stalls for wave3 & wave4 (2 flat runs)
            # matched_k4_arrow_acc keeps improving each run -> NOT stale
            _write_e2e_json(
                e2e_dir / "wave1" / "eval_e2e.json",
                run_name="wave1",
                started_utc="2026-12-08T01:00:00Z",
                e2e_score=0.880,
                matched_k4_arrow_acc=0.200,
                sec_per_chart_decode=1.40,
            )
            _write_e2e_json(
                e2e_dir / "wave2" / "eval_e2e.json",
                run_name="wave2",
                started_utc="2026-12-08T02:00:00Z",
                e2e_score=0.900,
                matched_k4_arrow_acc=0.210,
                sec_per_chart_decode=1.10,
            )
            _write_e2e_json(
                e2e_dir / "wave3" / "eval_e2e.json",
                run_name="wave3",
                started_utc="2026-12-08T03:00:00Z",
                e2e_score=0.8995,
                matched_k4_arrow_acc=0.215,
                sec_per_chart_decode=1.12,
            )
            _write_e2e_json(
                e2e_dir / "wave4" / "eval_e2e.json",
                run_name="wave4",
                started_utc="2026-12-08T04:00:00Z",
                e2e_score=0.8990,
                matched_k4_arrow_acc=0.220,
                sec_per_chart_decode=1.11,
            )

            # Blind OOD run must stay isolated in `ood` cohort
            _write_e2e_json(
                e2e_dir / "ood_fraxtil_w1" / "eval_e2e.json",
                run_name="ood_fraxtil_w1",
                started_utc="2026-12-08T04:30:00Z",
                e2e_score=0.870,
                matched_k4_arrow_acc=0.235,
            )

            # GPU training: 96 -> 48 -> 48 -> 49s (2 runs since improvement) + util flat at 86%
            _write_train_log(
                colab_dir / "r1" / "train.log",
                steady_s=(96.0, 96.0),
                gpu_util_pct=86.0,
                mtime_s=1_700_000_100.0,
            )
            _write_train_log(
                colab_dir / "r2" / "train.log",
                steady_s=(48.0, 48.0),
                gpu_util_pct=86.0,
                mtime_s=1_700_000_200.0,
            )
            _write_train_log(
                colab_dir / "r3" / "train.log",
                steady_s=(48.0, 48.0),
                gpu_util_pct=86.0,
                mtime_s=1_700_000_300.0,
            )
            _write_train_log(
                colab_dir / "r4" / "train.log",
                steady_s=(49.0, 49.0),
                gpu_util_pct=86.0,
                mtime_s=1_700_000_400.0,
            )

            ledger = campaign_ratchet.build_campaign_ledger(
                e2e_roots=[e2e_dir],
                colab_roots=[colab_dir],
                stale_window=2,
            )
            self.assertEqual(ledger["counts"]["allpad_e2e"], 4)
            self.assertEqual(ledger["counts"]["ood_e2e"], 1)
            self.assertEqual(ledger["counts"]["train_gpu"], 4)

            axes = {a["axis"]: a for a in ledger["axes"]}
            self.assertTrue(axes["e2e_score"]["stale_alarm"])
            self.assertEqual(axes["e2e_score"]["runs_since_improvement"], 2)
            self.assertFalse(axes["matched_k4_arrow_acc"]["stale_alarm"])
            self.assertEqual(axes["matched_k4_arrow_acc"]["runs_since_improvement"], 0)
            self.assertTrue(axes["train_gpu_steady_s_ep"]["stale_alarm"])
            self.assertEqual(axes["train_gpu_steady_s_ep"]["runs_since_improvement"], 2)
            self.assertTrue(axes["gpu_util_pct"]["stale_alarm"])
            self.assertEqual(axes["gpu_util_pct"]["runs_since_improvement"], 3)
            self.assertIn("ood_e2e_score", axes)
            self.assertEqual(axes["ood_e2e_score"]["latest"], 0.870)

            # Widening --stale-window to 3 suppresses 2-run flat alarms
            ledger_w3 = campaign_ratchet.build_campaign_ledger(
                e2e_roots=[e2e_dir],
                colab_roots=[colab_dir],
                stale_window=3,
            )
            axes_w3 = {a["axis"]: a for a in ledger_w3["axes"]}
            self.assertFalse(axes_w3["e2e_score"]["stale_alarm"])
            self.assertFalse(axes_w3["train_gpu_steady_s_ep"]["stale_alarm"])
            self.assertTrue(axes_w3["gpu_util_pct"]["stale_alarm"])

    def test_pareto_diff_strict_keep_tradeoff_regression_and_guardrail_override(
        self,
    ) -> None:
        """Verify STRICT_KEEP, TRADEOFF, REGRESSION, 10bps tol, and guardrail override."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            before = _write_e2e_json(
                root / "before" / "eval_e2e.json",
                run_name="before",
                started_utc="2026-12-08T01:00:00Z",
                e2e_score=0.9000,
                ev_f1_20ms=0.8500,
                matched_note_kind_acc=0.7800,
                matched_k4_arrow_acc=0.2200,
                matched_hold_f1=0.3200,
                density_cal=0.9800,
                sec_per_chart_decode=1.2000,
                guardrails_pass=True,
            )
            # STRICT_KEEP: e2e/hold/decode improve, ev_f1_20ms dips -8 bps (< 10 bps noise tol)
            strict_after = _write_e2e_json(
                root / "strict_after" / "eval_e2e.json",
                run_name="strict_after",
                started_utc="2026-12-08T02:00:00Z",
                e2e_score=0.9030,
                ev_f1_20ms=0.8492,
                matched_note_kind_acc=0.7820,
                matched_k4_arrow_acc=0.2205,
                matched_hold_f1=0.3300,
                density_cal=0.9850,
                sec_per_chart_decode=1.1000,
                guardrails_pass=True,
            )
            keep_res = campaign_ratchet.compare_e2e_pareto(before, strict_after)
            self.assertEqual(keep_res["verdict"], "STRICT_KEEP")
            self.assertEqual(keep_res["regressed_axes"], [])
            self.assertIn("e2e_score", keep_res["improved_axes"])
            self.assertIn("sec_per_chart_decode", keep_res["improved_axes"])
            self.assertIn("ev_f1_20ms", keep_res["tie_axes"])

            # TRADEOFF: hold_f1 improves +200 bps while decode slows +0.4s & kind drops -50 bps
            trade_after = _write_e2e_json(
                root / "trade_after" / "eval_e2e.json",
                run_name="trade_after",
                started_utc="2026-12-08T03:00:00Z",
                e2e_score=0.9000,
                ev_f1_20ms=0.8500,
                matched_note_kind_acc=0.7750,
                matched_k4_arrow_acc=0.2200,
                matched_hold_f1=0.3400,
                density_cal=0.9800,
                sec_per_chart_decode=1.6000,
                guardrails_pass=True,
            )
            trade_res = campaign_ratchet.compare_e2e_pareto(before, trade_after)
            self.assertEqual(trade_res["verdict"], "TRADEOFF")
            self.assertIn("matched_hold_f1", trade_res["improved_axes"])
            self.assertIn("sec_per_chart_decode", trade_res["regressed_axes"])

            # REGRESSION: latency and accuracy regress with zero improvements
            reg_after = _write_e2e_json(
                root / "reg_after" / "eval_e2e.json",
                run_name="reg_after",
                started_utc="2026-12-08T04:00:00Z",
                e2e_score=0.8950,
                ev_f1_20ms=0.8480,
                matched_note_kind_acc=0.7800,
                matched_k4_arrow_acc=0.2200,
                matched_hold_f1=0.3200,
                density_cal=0.9800,
                sec_per_chart_decode=1.3500,
                guardrails_pass=True,
            )
            reg_res = campaign_ratchet.compare_e2e_pareto(before, reg_after)
            self.assertEqual(reg_res["verdict"], "REGRESSION")
            self.assertEqual(reg_res["improved_axes"], [])
            self.assertFalse(reg_res["guardrail_override"])

            # Guardrail fail override: every numeric metric improves, yet guardrails_pass=False -> REGRESSION
            bad_guard_after = _write_e2e_json(
                root / "bad_guard" / "eval_e2e.json",
                run_name="bad_guard",
                started_utc="2026-12-08T05:00:00Z",
                e2e_score=0.9300,
                ev_f1_20ms=0.8800,
                matched_note_kind_acc=0.8200,
                matched_k4_arrow_acc=0.2600,
                matched_hold_f1=0.3800,
                density_cal=0.9950,
                sec_per_chart_decode=0.8000,
                guardrails_pass=False,
            )
            guard_res = campaign_ratchet.compare_e2e_pareto(before, bad_guard_after)
            self.assertEqual(guard_res["verdict"], "REGRESSION")
            self.assertTrue(guard_res["guardrail_override"])
            self.assertIn("guardrails_pass", guard_res["regressed_axes"])

    def test_cli_markdown_json_burn_and_output(self) -> None:
        """Render Markdown (scoreboard + 5-lever health), JSON, burn ingestion, and --output."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            e2e_dir = root / "e2e"
            colab_dir = root / "colab"
            p1 = _write_e2e_json(
                e2e_dir / "r1" / "eval_e2e.json",
                run_name="r1",
                started_utc="2026-12-08T01:00:00Z",
                e2e_score=0.900,
            )
            p2 = _write_e2e_json(
                e2e_dir / "r2" / "eval_e2e.json",
                run_name="r2",
                started_utc="2026-12-08T02:00:00Z",
                e2e_score=0.905,
                sec_per_chart_decode=1.05,
            )
            _write_train_log(colab_dir / "g1" / "train.log", steady_s=(50.0, 50.0))
            burn_path = root / "burn.json"
            burn_path.write_text(
                json.dumps(
                    {
                        "totals": {
                            "eq_per_hr": 1_500_000,
                            "calls_per_hr": 42.0,
                            "cache_hit_pct": 88.5,
                        },
                        "warnings": ["[BURN-WARN] demo"],
                    }
                ),
                encoding="utf-8",
            )
            out_md = root / "out" / "ledger.md"

            buf_md = io.StringIO()
            with contextlib.redirect_stdout(buf_md):
                rc = campaign_ratchet.main(
                    [
                        "--e2e-roots",
                        str(e2e_dir),
                        "--colab-roots",
                        str(colab_dir),
                        "--burn-json",
                        str(burn_path),
                        "--compare-before",
                        str(p1),
                        "--compare-after",
                        str(p2),
                        "--format",
                        "markdown",
                        "--output",
                        str(out_md),
                    ]
                )
            self.assertEqual(rc, 0)
            md_text = buf_md.getvalue()
            self.assertIn("Multi-Objective Ratchet & Stale-Axis Ledger", md_text)
            self.assertIn("5-Lever Loop Health", md_text)
            self.assertIn("STRICT_KEEP", md_text)
            self.assertIn("1.50M eq/h", md_text)
            self.assertTrue(out_md.is_file())

            buf_json = io.StringIO()
            with contextlib.redirect_stdout(buf_json):
                rc_json = campaign_ratchet.main(
                    [
                        "--e2e-roots",
                        str(e2e_dir),
                        "--colab-roots",
                        str(colab_dir),
                        "--format",
                        "json",
                    ]
                )
            self.assertEqual(rc_json, 0)
            parsed = json.loads(buf_json.getvalue())
            self.assertEqual(parsed["counts"]["allpad_e2e"], 2)
            self.assertEqual(parsed["pareto_diff"]["verdict"], "STRICT_KEEP")

            with self.assertRaises(ValueError):
                campaign_ratchet.main(["--compare-before", str(p1)])

    def test_stale_axis_tier_escalation_tags(self) -> None:
        """Emit [ESCALATE: TIER-B/C] at stale=2..3 and [ESCALATE: LITERATURE-OR-CEILING] at >=4."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            e2e_dir = root / "e2e"
            colab_dir = root / "colab"

            # ev_f1_20ms peaks at w1 (4 runs flat -> stale=4 -> LITERATURE-OR-CEILING)
            # e2e_score peaks at w3 (2 runs flat -> stale=2 -> TIER-B/C)
            # matched_k4_arrow_acc improves on w5 (stale=0 -> no escalation)
            specs = [
                ("w1", "2026-12-08T01:00:00Z", 0.880, 0.860, 0.200),
                ("w2", "2026-12-08T02:00:00Z", 0.890, 0.855, 0.205),
                ("w3", "2026-12-08T03:00:00Z", 0.905, 0.854, 0.210),
                ("w4", "2026-12-08T04:00:00Z", 0.904, 0.854, 0.215),
                ("w5", "2026-12-08T05:00:00Z", 0.903, 0.853, 0.220),
            ]
            for name, ts, e2e_s, ev_f1, k4 in specs:
                _write_e2e_json(
                    e2e_dir / name / "eval_e2e.json",
                    run_name=name,
                    started_utc=ts,
                    e2e_score=e2e_s,
                    ev_f1_20ms=ev_f1,
                    matched_k4_arrow_acc=k4,
                )

            ledger = campaign_ratchet.build_campaign_ledger(
                e2e_roots=[e2e_dir],
                colab_roots=[colab_dir],
                stale_window=2,
            )
            axes = {a["axis"]: a for a in ledger["axes"]}
            self.assertEqual(axes["e2e_score"]["runs_since_improvement"], 2)
            self.assertEqual(
                axes["e2e_score"]["escalation_tag"], "[ESCALATE: TIER-B/C]"
            )
            self.assertEqual(axes["ev_f1_20ms"]["runs_since_improvement"], 4)
            self.assertEqual(
                axes["ev_f1_20ms"]["escalation_tag"],
                "[ESCALATE: LITERATURE-OR-CEILING]",
            )
            self.assertIsNone(axes["matched_k4_arrow_acc"]["escalation_tag"])

            md = campaign_ratchet.format_markdown_report(ledger)
            self.assertIn("[STALE-AXIS] [ESCALATE: TIER-B/C]", md)
            self.assertIn("[STALE-AXIS] [ESCALATE: LITERATURE-OR-CEILING]", md)

    def test_ceilings_json_suppresses_stale_and_prints_wall_and_lever(self) -> None:
        """Registered --ceilings-json metrics emit [CEILING] with wall & lever and suppress stale."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            e2e_dir = root / "e2e"
            colab_dir = root / "colab"

            for idx in range(5):
                _write_e2e_json(
                    e2e_dir / f"r{idx}" / "eval_e2e.json",
                    run_name=f"r{idx}",
                    started_utc=f"2026-12-08T0{idx + 1}:00:00Z",
                    e2e_score=0.900,
                    ev_f1_20ms=0.855,
                    matched_k4_arrow_acc=0.200 + 0.01 * idx,
                )

            ceilings_path = root / "ceilings.json"
            ceilings_path.write_text(
                json.dumps(
                    {
                        "ev_f1_20ms": {
                            "wall": "Beat-This! onset ceiling ~0.855 on Fraxtil",
                            "break_lever": "Phase-2 Beat-This! LoRA joint fine-tune",
                        }
                    }
                ),
                encoding="utf-8",
            )

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = campaign_ratchet.main(
                    [
                        "--e2e-roots",
                        str(e2e_dir),
                        "--colab-roots",
                        str(colab_dir),
                        "--ceilings-json",
                        str(ceilings_path),
                        "--format",
                        "markdown",
                    ]
                )
            self.assertEqual(rc, 0)
            md = buf.getvalue()
            self.assertIn("`[CEILING]`", md)
            self.assertIn("Beat-This! onset ceiling ~0.855 on Fraxtil", md)
            self.assertIn("Phase-2 Beat-This! LoRA joint fine-tune", md)
            self.assertNotIn(
                "`[STALE-AXIS]` `[ESCALATE: LITERATURE-OR-CEILING]` `ev_f1_20ms`", md
            )
            # Unregistered flat metric e2e_score must still alarm
            self.assertIn("[STALE-AXIS]", md)

            ledger = campaign_ratchet.build_campaign_ledger(
                e2e_roots=[e2e_dir],
                colab_roots=[colab_dir],
                ceilings_json=ceilings_path,
            )
            axes = {a["axis"]: a for a in ledger["axes"]}
            self.assertFalse(axes["ev_f1_20ms"]["stale_alarm"])
            self.assertIsNotNone(axes["ev_f1_20ms"]["ceiling_info"])
            self.assertTrue(axes["e2e_score"]["stale_alarm"])
            self.assertEqual(len(ledger["ceiling_axes"]), 1)


if __name__ == "__main__":
    unittest.main()
