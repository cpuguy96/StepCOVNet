from __future__ import annotations

import json
import pathlib

from stepcovnet import e2e_eval
from stepcovnet.e2e_eval import scoreboard


def _write_report(path: pathlib.Path, payload: dict[str, object]) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _row(
    run_name: str,
    *,
    e2e_score: float = 0.8,
    sec_per_song: float = 10.0,
    started_utc: str = "2026-12-05T10:00:00Z",
    guardrails_pass: bool = True,
    failures: tuple[str, ...] = (),
) -> scoreboard.E2eScoreboardRow:
    return scoreboard.E2eScoreboardRow(
        run_name=run_name,
        source="e2e",
        report_path=f"/tmp/{run_name}.json",
        mode="e2e",
        e2e_score=e2e_score,
        ev_f1_20ms=0.75,
        ev_f1_50ms=0.78,
        matched_note_kind_acc=0.85,
        matched_k4_arrow_acc=0.72,
        arrow_dist_match=0.95,
        note_kind_dist_match=0.97,
        style_match=0.96,
        density_ratio=1.0,
        n_violations=0 if guardrails_pass else 1,
        doublestep_rate=0.0,
        crossover_rate=0.05,
        jack_rate=0.0,
        fast_jack_rate=0.0,
        panel_entropy=1.9,
        max_same_panel_streak=2,
        pack_monotonicity_rate=1.0,
        sec_per_song=sec_per_song,
        primary_bottleneck="stage1_placement",
        guardrails_pass=guardrails_pass,
        guardrail_failures=failures,
        n_songs=2,
        n_charts=4,
        started_utc=started_utc,
    )


def test_scoreboard_edge_branches(tmp_path: pathlib.Path) -> None:
    missing = tmp_path / "missing.json"
    assert scoreboard.load_e2e_report_row(missing) is None

    # Valid schema but missing mode, non-dict mode entry, and empty run_name fallback.
    _write_report(
        tmp_path / "no_mode.json",
        {"schema_version": e2e_eval.SCHEMA_VERSION, "modes": {}},
    )
    assert scoreboard.load_e2e_report_row(tmp_path / "no_mode.json") is None
    _write_report(
        tmp_path / "bad_mode.json",
        {"schema_version": e2e_eval.SCHEMA_VERSION, "modes": {"e2e": "bad"}},
    )
    assert scoreboard.load_e2e_report_row(tmp_path / "bad_mode.json") is None

    blank_name = _write_report(
        tmp_path / "run_dir" / "eval_e2e.json",
        {
            "schema_version": e2e_eval.SCHEMA_VERSION,
            "run_name": "",
            "modes": {"e2e": {"e2e_score": 0.5, "guardrails_pass": True}},
        },
    )
    row_blank = scoreboard.load_e2e_report_row(blank_name)
    assert row_blank is not None and row_blank.run_name == "run_dir"

    # Directory source tags ("e2e" vs "logs" vs generic) + missing root + name_filter.
    e2e_dir = tmp_path / "e2e_runs"
    logs_dir = tmp_path / "logs_runs"
    _write_report(
        e2e_dir / "eval_e2e_a.json",
        {
            "schema_version": e2e_eval.SCHEMA_VERSION,
            "run_name": "alpha",
            "modes": {"e2e": {"e2e_score": 0.8, "n_charts": 5}},
        },
    )
    _write_report(
        logs_dir / "eval_e2e_b.json",
        {
            "schema_version": e2e_eval.SCHEMA_VERSION,
            "run_name": "beta",
            "modes": {"e2e": {"e2e_score": 0.7, "n_charts": 5}},
        },
    )
    scanned = scoreboard.scan_e2e_runs([tmp_path / "nope", e2e_dir, logs_dir])
    assert {r.source for r in scanned} == {"e2e", "logs"}
    filtered = scoreboard.scan_e2e_runs([e2e_dir, logs_dir], name_filter="alph")
    assert [r.run_name for r in filtered] == ["alpha"]

    # Sort keys: run_name and started_utc.
    r1 = _row("zeta", started_utc="2026-12-05T09:00:00Z", e2e_score=0.7)
    r2 = _row("alpha_best", started_utc="2026-12-05T11:00:00Z", e2e_score=0.9)
    assert [
        r.run_name for r in scoreboard.rank_e2e_rows([r1, r2], sort_by="run_name")
    ] == [
        "alpha_best",
        "zeta",
    ]
    assert [
        r.run_name for r in scoreboard.rank_e2e_rows([r1, r2], sort_by="started_utc")
    ] == ["alpha_best", "zeta"]

    # Format empty table, substring baseline match, and no-pareto (all fail guardrails).
    assert scoreboard.format_markdown_table([]) == "No E2E evaluation reports found."
    md_blank_base = scoreboard.format_markdown_table(
        [_row("only_fail", guardrails_pass=False, failures=("viol",))],
        baseline_name="   ",
    )
    assert "PLATEAU WARNING" not in md_blank_base
    assert "Pareto-optimal" not in md_blank_base
    md_sub_base = scoreboard.format_markdown_table([r1, r2], baseline_name="alpha_")
    assert "+0.00 pp" in md_sub_base
    md_miss_base = scoreboard.format_markdown_table([r1, r2], baseline_name="nope")
    assert "| `-` |" in md_miss_base

    # Paired song comparison when per_song is malformed.
    bad_ps = _write_report(
        tmp_path / "bad_ps.json",
        {"modes": {"e2e": {"per_song": []}}},
    )
    paired = scoreboard.compute_paired_song_comparison(bad_ps, bad_ps)
    assert paired["n_common_songs"] == 0

    # format_before_after_table with swarm_telemetry omitting burn_after / telemetry.
    out_no_burn = scoreboard.format_before_after_table(
        r1,
        r2,
        swarm_telemetry={"telemetry": {"exp_count": 2}},
    )
    assert "Logged Experiments" in out_no_burn
    assert "Weighted Token Burn" not in out_no_burn

    out_no_tel = scoreboard.format_before_after_table(
        r1,
        r2,
        swarm_telemetry={"burn_after": {"eq_per_hr": 1_000_000, "calls_per_hr": 5.0}},
    )
    assert "Weighted Token Burn" in out_no_tel
    assert "Logged Experiments" not in out_no_tel
