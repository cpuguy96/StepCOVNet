import json
import pathlib
import tempfile

import pytest

from stepcovnet import e2e_eval
from stepcovnet.e2e_eval import scoreboard as e2e_scoreboard
from tools.research import e2e_scoreboard as e2e_sb_script


def _write_e2e_report(
    path: pathlib.Path,
    *,
    run_name: str,
    e2e_score: float,
    ev_f1_20ms: float = 0.80,
    sec_per_song: float = 10.0,
    guardrails_pass: bool = True,
    failures: list[str] | None = None,
    started_utc: str = "2026-12-05T12:00:00Z",
    n_charts: int = 20,
    bottleneck: str = "stage1_placement",
) -> pathlib.Path:
    payload = {
        "schema_version": e2e_eval.SCHEMA_VERSION,
        "run_name": run_name,
        "started_utc": started_utc,
        "n_songs": 5,
        "n_charts": n_charts,
        "modes": {
            "e2e": {
                "n_songs": 5,
                "n_charts": n_charts,
                "e2e_score": e2e_score,
                "ev_f1_20ms": ev_f1_20ms,
                "ev_f1_50ms": ev_f1_20ms + 0.01,
                "matched_note_kind_acc": 0.85,
                "matched_k4_arrow_acc": 0.72,
                "arrow_dist_match": 0.96,
                "note_kind_dist_match": 0.98,
                "style_match": 0.97,
                "density_ratio": 1.01,
                "n_violations": 0 if guardrails_pass else 3,
                "doublestep_rate": 0.001,
                "crossover_rate": 0.06,
                "gt_crossover_rate": 0.06,
                "jack_rate": 0.005,
                "fast_jack_rate": 0.002,
                "candle_rate": 0.004,
                "gt_candle_rate": 0.004,
                "panel_entropy": 1.95,
                "max_same_panel_streak": 3,
                "pack_monotonicity_rate": 1.0,
                "sec_per_song": sec_per_song,
                "guardrails_pass": guardrails_pass,
                "guardrail_failures": failures
                or ([] if guardrails_pass else ["violations"]),
            }
        },
        "attribution": {"primary_bottleneck": bottleneck},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def test_load_scan_rank_pareto_and_plateau() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        p1 = _write_e2e_report(
            root / "r1" / "eval_e2e.json",
            run_name="r1_base",
            e2e_score=0.800,
            sec_per_song=20.0,
            started_utc="2026-12-05T10:00:00Z",
            n_charts=30,
        )
        _write_e2e_report(
            root / "r2" / "eval_e2e.json",
            run_name="r2_fast_pareto",
            e2e_score=0.820,
            sec_per_song=8.0,
            started_utc="2026-12-05T11:00:00Z",
            n_charts=30,
        )
        _write_e2e_report(
            root / "r3" / "eval_e2e.json",
            run_name="r3_heavy_best",
            e2e_score=0.850,
            sec_per_song=45.0,
            started_utc="2026-12-05T12:00:00Z",
            n_charts=30,
        )
        _write_e2e_report(
            root / "r4" / "eval_e2e.json",
            run_name="r4_fail",
            e2e_score=0.900,
            sec_per_song=5.0,
            guardrails_pass=False,
            started_utc="2026-12-05T13:00:00Z",
            n_charts=10,
        )
        bad_file = root / "bad" / "eval_e2e_bad.json"
        bad_file.parent.mkdir(parents=True, exist_ok=True)
        bad_file.write_text("{not json", encoding="utf-8")

        assert e2e_scoreboard.load_e2e_report_row(bad_file) is None
        rows = e2e_scoreboard.scan_e2e_runs([root, p1], min_charts=20)
        assert len(rows) == 3  # r4 filtered out by min_charts, p1 deduplicated

        ranked = e2e_scoreboard.rank_e2e_rows(rows, sort_by="e2e_score")
        assert [r.run_name for r in ranked] == [
            "r3_heavy_best",
            "r2_fast_pareto",
            "r1_base",
        ]
        by_lat = e2e_scoreboard.rank_e2e_rows(rows, sort_by="sec_per_song")
        assert [r.run_name for r in by_lat] == [
            "r2_fast_pareto",
            "r1_base",
            "r3_heavy_best",
        ]

        # r1_base is dominated by r2_fast_pareto (higher score & lower latency)
        pareto = e2e_scoreboard.compute_pareto_frontier(rows)
        assert pareto == {"r2_fast_pareto", "r3_heavy_best"}

        with pytest.raises(ValueError):
            e2e_scoreboard.rank_e2e_rows(rows, sort_by="invalid_key")


def test_detect_plateau_and_markdown_rendering() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        for i, score in enumerate([0.850, 0.840, 0.842, 0.845, 0.849, 0.850]):
            _write_e2e_report(
                root / f"run_{i}" / "eval_e2e.json",
                run_name=f"run_{i}",
                e2e_score=score,
                started_utc=f"2026-12-05T1{i}:00:00Z",
            )
        rows = e2e_scoreboard.scan_e2e_runs([root])
        plateau = e2e_scoreboard.detect_e2e_plateau(rows, window=5, min_gain=0.002)
        assert plateau["plateaued"] is True

        md = e2e_scoreboard.format_markdown_table(
            e2e_scoreboard.rank_e2e_rows(rows), baseline_name="run_0"
        )
        assert "PLATEAU WARNING" in md
        assert "`run_0*`" in md
        assert "| XO | Candle |" in md
        assert "`0.060` | `0.0040`" in md
        assert rows[0].gt_crossover_rate == pytest.approx(0.06)
        assert rows[0].candle_rate == pytest.approx(0.004)
        assert rows[0].gt_candle_rate == pytest.approx(0.004)


def test_e2e_scoreboard_cli_and_before_after(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        before_p = _write_e2e_report(
            root / "before" / "eval_e2e.json",
            run_name="arm1",
            e2e_score=0.8000,
            ev_f1_20ms=0.7200,
            sec_per_song=40.0,
        )
        after_p = _write_e2e_report(
            root / "after" / "eval_e2e.json",
            run_name="arm4v2",
            e2e_score=0.8450,
            ev_f1_20ms=0.7600,
            sec_per_song=25.0,
            bottleneck="stage1_to_stage2_handoff",
        )
        out_md = root / "scorecard.md"
        rc = e2e_sb_script.main(
            [
                "--compare-before",
                str(before_p),
                "--compare-after",
                str(after_p),
                "--output",
                str(out_md),
            ]
        )
        assert rc == 0
        captured = capsys.readouterr().out
        assert "+4.50 pp" in captured
        assert "arm4v2" in captured
        assert "Crossover Rate (GT 0.060)" in captured
        assert "Candle Rate (GT 0.0040)" in captured
        assert out_md.is_file()

        rc_json = e2e_sb_script.main(["--roots", str(root), "--format", "json"])
        assert rc_json == 0
        parsed = json.loads(capsys.readouterr().out)
        assert len(parsed["runs"]) == 2
        assert "pareto_frontier" in parsed

        with pytest.raises(ValueError):
            e2e_sb_script.main(["--compare-before", str(before_p)])


def test_paired_song_comparison_and_part2_telemetry(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        fake_repo = root / "repo"
        exp_dir = fake_repo / "docs" / "research" / "experiments"
        note_dir = fake_repo / "docs" / "research" / "notes"
        colab_run_dir = fake_repo / "experiments" / "colab" / "run_ok"
        state_dir = root / "colab_state"
        pers_state_dir = root / "pers_colab_state"
        for d in (exp_dir, note_dir, colab_run_dir, state_dir, pers_state_dir):
            d.mkdir(parents=True, exist_ok=True)
        (exp_dir / "EXP-20261207-01.md").write_text("# exp\n", encoding="utf-8")
        (note_dir / "NOTE-20261207-01.md").write_text("# note\n", encoding="utf-8")
        (colab_run_dir / "train.log").write_text(
            "[ep 1/2] loss=0.500 (10.0s data=0.5s gpu=7.0s val=2.5s)\n"
            "[ep 2/2] loss=0.400 (8.0s data=0.4s gpu=5.6s val=2.0s)\n",
            encoding="utf-8",
        )
        (state_dir / "colab_exp1.json").write_text(
            json.dumps({"status": "running"}), encoding="utf-8"
        )
        (pers_state_dir / "exp1.json").write_text(
            json.dumps({"status": "running"}), encoding="utf-8"
        )
        (state_dir / "colab_exp2.json").write_text(
            json.dumps({"status": "stopped"}), encoding="utf-8"
        )
        (state_dir / "colab_bad.json").write_text("{bad", encoding="utf-8")
        monkeypatch.setattr(e2e_sb_script, "REPO", fake_repo)
        monkeypatch.setattr(e2e_sb_script, "COLAB_STATE_DIR", state_dir)
        monkeypatch.setattr(e2e_sb_script, "PERSISTENT_COLAB_STATE_DIR", pers_state_dir)

        b_path = root / "before.json"
        a_path = root / "after.json"
        _write_e2e_report(b_path, run_name="base", e2e_score=0.80, ev_f1_20ms=0.72)
        _write_e2e_report(a_path, run_name="cand", e2e_score=0.84, ev_f1_20ms=0.76)

        for p, song_scores in (
            (b_path, {"p/s1": 0.70, "p/s2": 0.75, "p/s3": 0.80}),
            (a_path, {"p/s1": 0.82, "p/s2": 0.75, "p/s3": 0.78}),
        ):
            doc = json.loads(p.read_text(encoding="utf-8"))
            doc["modes"]["e2e"]["per_song"] = {
                k: {"ev_f1_20ms": v} for k, v in song_scores.items()
            }
            doc["perf_profile"] = {"status": "PASS"}
            p.write_text(json.dumps(doc), encoding="utf-8")

        paired = e2e_scoreboard.compute_paired_song_comparison(b_path, a_path)
        assert paired["n_common_songs"] == 3
        assert paired["ev_f1_wins"] == 1
        assert paired["ev_f1_losses"] == 1
        assert paired["ev_f1_ties"] == 1
        assert paired["best_improvement"]["song_key"] == "p/s1"
        assert paired["worst_regression"]["song_key"] == "p/s3"

        burn_after = root / "burn_after.json"
        burn_after.write_text(
            json.dumps(
                {
                    "totals": {
                        "eq_per_hr": 2_500_000,
                        "calls_per_hr": 40.0,
                    },
                    "by_agent": {
                        "lane-l4": {
                            "avg_ctx": 64000,
                            "eq_per_hr": 1_000_000,
                            "poll_calls": 0,
                        },
                        "monitor": {
                            "avg_ctx": 12000,
                            "eq_per_hr": 50_000,
                            "poll_calls": 0,
                        },
                    },
                    "warnings": [],
                }
            ),
            encoding="utf-8",
        )
        rc = e2e_sb_script.main(
            [
                "--compare-before",
                str(b_path),
                "--compare-after",
                str(a_path),
                "--include-swarm-telemetry",
                "--burn-after",
                str(burn_after),
                "--exp-prefix",
                "EXP-20261207",
            ]
        )
        assert rc == 0
        out = capsys.readouterr().out
        assert "Paired Per-Song Verification" in out
        assert "Autoresearch & Swarm Behavior" in out
        assert "2.50M/hr" in out
        assert "EXP-20261207-01" in out
        assert "NOTE-20261207-01" in out
        assert "`1/1` `PASS`" in out
        assert "Active Colab VM Lease Files:** `1`" in out

        # Also cover --format json/jsonl on compare, --format jsonl on scan, missing mode error,
        # bad train.log error path, and live audit_window FileNotFoundError fallback.
        assert (
            e2e_sb_script.main(
                [
                    "--compare-before",
                    str(b_path),
                    "--compare-after",
                    str(a_path),
                    "--format",
                    "json",
                    "--include-swarm-telemetry",
                    "--burn-after",
                    str(burn_after),
                    "--exp-prefix",
                    "EXP-20261207",
                ]
            )
            == 0
        )
        assert "swarm_telemetry" in json.loads(capsys.readouterr().out)

        assert (
            e2e_sb_script.main(
                [
                    "--compare-before",
                    str(b_path),
                    "--compare-after",
                    str(a_path),
                    "--format",
                    "jsonl",
                ]
            )
            == 0
        )
        assert len(capsys.readouterr().out.strip().splitlines()) == 2

        assert (
            e2e_sb_script.main(
                ["--roots", str(b_path), str(a_path), "--format", "jsonl"]
            )
            == 0
        )
        assert len(capsys.readouterr().out.strip().splitlines()) == 2

        with pytest.raises(ValueError, match="Failed to load mode"):
            e2e_sb_script.main(
                [
                    "--compare-before",
                    str(b_path),
                    "--compare-after",
                    str(root / "missing.json"),
                ]
            )

        from unittest import mock

        (colab_run_dir / "bad_run").mkdir()
        (colab_run_dir / "bad_run" / "train.log").write_text("", encoding="utf-8")
        monkeypatch.setattr(e2e_sb_script, "COLAB_STATE_DIR", root / "no_state")
        monkeypatch.setattr(
            e2e_sb_script, "PERSISTENT_COLAB_STATE_DIR", root / "no_pers_state"
        )
        with (
            mock.patch.object(
                e2e_sb_script.audit_train_log_perf,
                "audit_train_log_perf",
                side_effect=RuntimeError("bad log"),
                autospec=True,
            ),
            mock.patch.object(
                e2e_sb_script.audit_swarm_burn,
                "audit_window",
                side_effect=FileNotFoundError("no brain"),
                autospec=True,
            ),
        ):
            assert (
                e2e_sb_script.main(
                    [
                        "--compare-before",
                        str(b_path),
                        "--compare-after",
                        str(a_path),
                        "--include-swarm-telemetry",
                        "--coordinator-id",
                        "cid-1",
                    ]
                )
                == 0
            )
        capsys.readouterr()
        # Also cover: live audit_window succeeding, train.log with 0 steady epochs,
        # compare --format json without --include-swarm-telemetry, and scan markdown format.
        with (
            mock.patch.object(
                e2e_sb_script.audit_train_log_perf,
                "audit_train_log_perf",
                return_value={"steady_epochs": 0},
                autospec=True,
            ),
            mock.patch.object(
                e2e_sb_script.audit_swarm_burn,
                "audit_window",
                return_value={
                    "totals": {"eq_per_hr": 100.0},
                    "by_agent": {},
                    "warnings": [],
                },
                autospec=True,
            ),
        ):
            assert (
                e2e_sb_script.main(
                    [
                        "--compare-before",
                        str(b_path),
                        "--compare-after",
                        str(a_path),
                        "--format",
                        "json",
                        "--include-swarm-telemetry",
                        "--coordinator-id",
                        "cid-1",
                    ]
                )
                == 0
            )
        assert "swarm_telemetry" in json.loads(capsys.readouterr().out)
        assert (
            e2e_sb_script.main(
                [
                    "--compare-before",
                    str(b_path),
                    "--compare-after",
                    str(a_path),
                    "--format",
                    "json",
                ]
            )
            == 0
        )
        assert "swarm_telemetry" not in json.loads(capsys.readouterr().out)
        assert e2e_sb_script.main(["--roots", str(b_path), str(a_path)]) == 0
        assert "|" in capsys.readouterr().out
