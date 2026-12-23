from __future__ import annotations

from typing import Any

import pytest

from stepcovnet.e2e_eval import multi_suite, multi_suite_summary, types


def _fake_report(
    run_name: str,
    *,
    e2e_score: float = 0.80,
    ev_f1_20ms: float = 0.78,
    guardrails_pass: bool = True,
    n_songs: int = 4,
    n_charts: int = 12,
    modes: tuple[str, ...] = ("e2e",),
) -> dict[str, Any]:
    return {
        "schema_version": types.SCHEMA_VERSION,
        "run_name": run_name,
        "n_songs": n_songs,
        "n_charts": n_charts,
        "modes": {
            mode: {
                "e2e_score": e2e_score,
                "ev_f1_20ms": ev_f1_20ms,
                "ev_f1_50ms": ev_f1_20ms + 0.05,
                "matched_note_kind_acc": 0.90,
                "matched_k4_arrow_acc": 0.75,
                "arrow_dist_match": 0.92,
                "style_match": 0.88,
                "density_ratio": 1.0,
                "n_violations": 0 if guardrails_pass else 2,
                "sm_tick_collisions": 0,
                "pack_monotonicity_rate": 1.0,
                "sec_per_song": 1.2,
                "guardrails_pass": guardrails_pass,
                "guardrail_failures": [] if guardrails_pass else ["violations"],
            }
            for mode in modes
        },
        "attribution": {
            "attribution_scope": "e2e_only",
            "primary_bottleneck": "none",
            "recommended_action": "keep",
        },
    }


def test_multi_suite_summary_tables_and_canonical_aggregates() -> None:
    with pytest.raises(ValueError, match="empty"):
        multi_suite_summary.build_multi_suite_summary({}, modes=("e2e",))

    reports = {
        "fraxtil": _fake_report("fraxtil", e2e_score=0.84, ev_f1_20ms=0.80),
        "f2": _fake_report("f2", e2e_score=0.82, ev_f1_20ms=0.79),
        "b1": _fake_report("b1", e2e_score=0.80, ev_f1_20ms=0.77),
        "b2": _fake_report("b2", e2e_score=0.78, ev_f1_20ms=0.76),
        "b3": _fake_report(
            "b3", e2e_score=0.76, ev_f1_20ms=0.74, guardrails_pass=False
        ),
    }
    summary = multi_suite.build_multi_suite_summary(
        reports,
        modes=("e2e",),
        reused_suites={"fraxtil"},
        output_paths={k: f"/tmp/{k}.json" for k in reports},
    )
    assert set(summary["aggregates"].keys()) == {"mean_all", "canon_4", "suite_5"}
    assert summary["aggregates"]["canon_4"]["e2e_score"] == pytest.approx(0.81)
    assert summary["aggregates"]["suite_5"]["e2e_score"] == pytest.approx(0.80)
    assert summary["aggregates"]["suite_5"]["guardrails_pass_count"] == 4
    table = multi_suite.format_multi_suite_table(summary)
    assert "fraxtil (cached)" in table
    assert "**4-Canon**" in table
    assert "**5-Suite**" in table

    small = multi_suite_summary.build_multi_suite_summary(
        {"allpad": reports["fraxtil"], "id_mg": reports["f2"]},
        modes=("e2e",),
    )
    assert set(small["aggregates"].keys()) == {"mean_all"}
    small_table = multi_suite_summary.format_multi_suite_table(small)
    assert "4-Canon" not in small_table
    assert "5-Suite" not in small_table

    sweep_summary = multi_suite.build_multi_suite_sweep_summary(
        {
            "s1": [
                _fake_report("s1_arm_a", e2e_score=0.70),
                _fake_report("s1_arm_b", e2e_score=0.85),
            ],
            "s2": [
                _fake_report("s2_arm_a", e2e_score=0.72),
                _fake_report("s2_arm_b", e2e_score=0.87),
            ],
        },
        modes=("e2e",),
    )
    assert [c["candidate"] for c in sweep_summary["candidates"]] == ["arm_b", "arm_a"]
    sw_table = multi_suite.format_multi_suite_sweep_table(sweep_summary)
    assert "| 1 | arm_b |" in sw_table
    assert "| 2 | arm_a |" in sw_table

    idx_summary = multi_suite_summary.build_multi_suite_sweep_summary(
        {
            "s1": [
                {**_fake_report("s1_ "), "metadata": {"sweep_index": 0}},
                {**_fake_report("other_lbl"), "metadata": {"sweep_index": True}},
            ],
            "s2": [
                {**_fake_report("other_b"), "metadata": {"sweep_index": 0}},
                {**_fake_report("other_lbl"), "metadata": {"sweep_index": False}},
            ],
        },
        modes=("e2e",),
    )
    assert {c["candidate"] for c in idx_summary["candidates"]} == {"idx_0", "other_lbl"}
    with pytest.raises(ValueError, match="Empty sweep candidate label"):
        multi_suite_summary.build_multi_suite_sweep_summary(
            {"s1": [_fake_report("")]}, modes=("e2e",)
        )
    with pytest.raises(ValueError, match="Duplicate sweep candidate label"):
        multi_suite_summary.build_multi_suite_sweep_summary(
            {"s1": [_fake_report("s1_dup"), _fake_report("s1_dup")]}, modes=("e2e",)
        )
    with pytest.raises(ValueError, match="missing suites"):
        multi_suite_summary.build_multi_suite_sweep_summary(
            {
                "s1": [_fake_report("s1_only_a")],
                "s2": [_fake_report("s2_only_b")],
            },
            modes=("e2e",),
        )
