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


def test_scoreboard_before_after_stage2_latency_and_cache_asymmetry(
    tmp_path: pathlib.Path,
) -> None:
    """Surface paired stage2_s / cache_hit_pct and warn on Stage-1 cache asymmetry."""
    before_cold = _write_report(
        tmp_path / "before_cold.json",
        {
            "schema_version": e2e_eval.SCHEMA_VERSION,
            "run_name": "fast_head_cold",
            "perf_profile": {
                "status": "PASS",
                "stage1_s": 770.37,
                "stage2_s": 510.76,
                "cache_hit_pct": 0.0,
            },
            "modes": {
                "e2e": {
                    "e2e_score": 0.8983,
                    "sec_per_song": 8.51,
                    "guardrails_pass": True,
                }
            },
        },
    )
    after_warm = _write_report(
        tmp_path / "after_warm.json",
        {
            "schema_version": e2e_eval.SCHEMA_VERSION,
            "run_name": "fast_winner_warm",
            "perf_profile": {
                "status": "PASS",
                "stage1_s": 0.86,
                "stage2_s": 526.30,
                "cache_hit_pct": 100.0,
            },
            "modes": {
                "e2e": {
                    "e2e_score": 0.8980,
                    "sec_per_song": 2.80,
                    "guardrails_pass": True,
                }
            },
        },
    )
    before_warm = _write_report(
        tmp_path / "before_warm.json",
        {
            "schema_version": e2e_eval.SCHEMA_VERSION,
            "run_name": "fast_head_warm",
            "perf_profile": {
                "status": "PASS",
                "stage1_s": 0.19,
                "stage2_s": 39.03,
                "cache_hit_pct": 100.0,
            },
            "modes": {
                "e2e": {
                    "e2e_score": 0.9104,
                    "sec_per_song": 1.10,
                    "guardrails_pass": True,
                }
            },
        },
    )
    after_warm_2 = _write_report(
        tmp_path / "after_warm_2.json",
        {
            "schema_version": e2e_eval.SCHEMA_VERSION,
            "run_name": "fast_winner_warm_2",
            "perf_profile": {
                "status": "PASS",
                "stage1_s": 0.13,
                "stage2_s": 38.88,
                "cache_hit_pct": 100.0,
            },
            "modes": {
                "e2e": {
                    "e2e_score": 0.9105,
                    "sec_per_song": 1.10,
                    "guardrails_pass": True,
                }
            },
        },
    )
    zero_s2 = _write_report(
        tmp_path / "zero_s2.json",
        {
            "schema_version": e2e_eval.SCHEMA_VERSION,
            "run_name": "zero_s2",
            "perf_profile": {"status": "PASS", "stage2_s": 0.0, "cache_hit_pct": 100.0},
            "modes": {
                "e2e": {"e2e_score": 0.9, "sec_per_song": 1.0, "guardrails_pass": True}
            },
        },
    )

    row_bc = scoreboard.load_e2e_report_row(before_cold)
    row_aw = scoreboard.load_e2e_report_row(after_warm)
    row_bw = scoreboard.load_e2e_report_row(before_warm)
    row_aw2 = scoreboard.load_e2e_report_row(after_warm_2)
    row_zero = scoreboard.load_e2e_report_row(zero_s2)
    assert row_bc is not None and row_aw is not None
    assert row_bw is not None and row_aw2 is not None and row_zero is not None
    assert row_bc.stage1_s == 770.37
    assert row_bc.stage2_s == 510.76
    assert row_bc.cache_hit_pct == 0.0
    assert row_aw.cache_hit_pct == 100.0

    # Asymmetric cache hit rates emit explicit [CACHE-ASYMMETRY] warning + Stage-2 delta.
    md_asym = scoreboard.format_before_after_table(row_bc, row_aw)
    assert "Stage-2 Decode (`stage2_s`)" in md_asym
    assert "`510.76s`" in md_asym and "`526.30s`" in md_asym and "+3.0%" in md_asym
    assert "Stage-1 Cache Hit" in md_asym
    assert "[CACHE-ASYMMETRY]" in md_asym

    # Matched cache hit rates omit [CACHE-ASYMMETRY] and show accurate Stage-2 delta.
    md_matched = scoreboard.format_before_after_table(row_bw, row_aw2)
    assert "Stage-2 Decode (`stage2_s`)" in md_matched
    assert "-0.4%" in md_matched
    assert "Stage-1 Cache Hit" in md_matched
    assert "[CACHE-ASYMMETRY]" not in md_matched

    # Zero baseline stage2_s avoids ZeroDivisionError.
    md_zero = scoreboard.format_before_after_table(row_zero, row_aw2)
    assert "Stage-2 Decode (`stage2_s`)" in md_zero
    assert "`+38.88s`" in md_zero

    # Malformed, bool, negative, and non-finite perf_profile fields degrade cleanly to None.
    malformed = _write_report(
        tmp_path / "malformed_perf.json",
        {
            "schema_version": e2e_eval.SCHEMA_VERSION,
            "run_name": "malformed_perf",
            "perf_profile": {
                "status": "PASS",
                "stage1_s": "N/A",
                "stage2_s": True,
                "cache_hit_pct": "inf",
                "n_chart_decodes": "bad",
            },
            "modes": {
                "e2e": {"e2e_score": 0.9, "sec_per_song": 1.0, "guardrails_pass": True}
            },
        },
    )
    malformed_neg = _write_report(
        tmp_path / "malformed_neg.json",
        {
            "schema_version": e2e_eval.SCHEMA_VERSION,
            "run_name": "malformed_neg",
            "perf_profile": {
                "status": "PASS",
                "stage1_s": "nan",
                "stage2_s": 12.5,
                "n_chart_decodes": -5,
            },
            "modes": {
                "e2e": {"e2e_score": 0.9, "sec_per_song": 1.0, "guardrails_pass": True}
            },
        },
    )
    malformed_bool_dec = _write_report(
        tmp_path / "malformed_bool_dec.json",
        {
            "schema_version": e2e_eval.SCHEMA_VERSION,
            "run_name": "malformed_bool_dec",
            "perf_profile": {"status": "PASS", "n_chart_decodes": True},
            "modes": {
                "e2e": {"e2e_score": 0.9, "sec_per_song": 1.0, "guardrails_pass": True}
            },
        },
    )
    row_bad = scoreboard.load_e2e_report_row(malformed)
    row_neg = scoreboard.load_e2e_report_row(malformed_neg)
    row_bool_dec = scoreboard.load_e2e_report_row(malformed_bool_dec)
    assert row_bad is not None and row_neg is not None and row_bool_dec is not None
    assert row_bad.stage1_s is None
    assert row_bad.stage2_s is None
    assert row_bad.cache_hit_pct is None
    assert row_bad.n_chart_decodes is None
    assert row_neg.stage1_s is None
    assert row_neg.n_chart_decodes is None
    assert row_bool_dec.n_chart_decodes is None
    # One-sided None omits Stage-2 and Cache Hit rows cleanly without crashing.
    md_one_sided = scoreboard.format_before_after_table(row_bad, row_neg)
    assert "Stage-2 Decode (`stage2_s`)" not in md_one_sided
    assert "[DECODE-COUNT-MISMATCH]" not in md_one_sided

    # Mismatched n_chart_decodes (e.g. 1-mode vs 3-mode) emits [DECODE-COUNT-MISMATCH].
    one_mode = _write_report(
        tmp_path / "one_mode.json",
        {
            "schema_version": e2e_eval.SCHEMA_VERSION,
            "run_name": "one_mode",
            "perf_profile": {
                "status": "PASS",
                "stage2_s": 62.20,
                "cache_hit_pct": 100.0,
                "n_chart_decodes": 208,
            },
            "modes": {
                "e2e": {
                    "e2e_score": 0.91,
                    "sec_per_song": 1.79,
                    "guardrails_pass": True,
                }
            },
        },
    )
    three_mode = _write_report(
        tmp_path / "three_mode.json",
        {
            "schema_version": e2e_eval.SCHEMA_VERSION,
            "run_name": "three_mode",
            "perf_profile": {
                "status": "PASS",
                "stage2_s": 195.87,
                "cache_hit_pct": 100.0,
                "n_chart_decodes": 624,
            },
            "modes": {
                "e2e": {
                    "e2e_score": 0.91,
                    "sec_per_song": 1.85,
                    "guardrails_pass": True,
                }
            },
        },
    )
    row_1m = scoreboard.load_e2e_report_row(one_mode)
    row_3m = scoreboard.load_e2e_report_row(three_mode)
    assert row_1m is not None and row_3m is not None
    assert row_1m.n_chart_decodes == 208 and row_3m.n_chart_decodes == 624
    md_mismatch = scoreboard.format_before_after_table(row_1m, row_3m)
    assert "[DECODE-COUNT-MISMATCH]" in md_mismatch
    assert "`208` vs `624`" in md_mismatch
    md_same_dec = scoreboard.format_before_after_table(row_1m, row_1m)
    assert "[DECODE-COUNT-MISMATCH]" not in md_same_dec
