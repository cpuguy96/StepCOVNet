from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import pytest

from tools.research import candidate_gate


def test_rejects_user_pack_winner_that_regresses_general_id() -> None:
    cand_a = candidate_gate.CandidateMetrics(
        name="8m_3mg",
        general_id_deltas_bps={"allpad": 13.0, "id_mg": -2.3},
        diagnostic_deltas_bps={"user_pack_ch50": 1.0, "track_x_bells": 56.0},
    )
    cand_b = candidate_gate.CandidateMetrics(
        name="8m_4twin",
        general_id_deltas_bps={"allpad": 13.6, "id_mg": -19.6},
        diagnostic_deltas_bps={"user_pack_ch50": 14.1, "track_x_bells": 224.0},
    )
    decision = candidate_gate.evaluate_generalization_first_gate([cand_b, cand_a])
    assert decision.selected == "8m_3mg"
    by_name = {ev.name: ev for ev in decision.evaluations}
    assert by_name["8m_3mg"].eligible is True
    assert by_name["8m_4twin"].eligible is False
    assert any("general_id_mean_below_floor" in r for r in by_name["8m_4twin"].reasons)
    assert any("general_slice_regression" in r for r in by_name["8m_4twin"].reasons)


def test_rejects_large_single_slice_drop_even_when_mean_is_positive() -> None:
    skewed = candidate_gate.CandidateMetrics(
        name="skewed_pad_only",
        general_id_deltas_bps={"allpad": 25.0, "id_mg": -12.0},
        diagnostic_deltas_bps={"track_x": 300.0},
    )
    decision = candidate_gate.evaluate_generalization_first_gate([skewed])
    assert decision.selected is None
    assert decision.evaluations[0].eligible is False
    assert any(
        "general_slice_regression(id_mg=-12.0bps<=-10.0bps)" in r
        for r in decision.evaluations[0].reasons
    )


def test_diagnostic_breaks_ties_only_within_band_and_when_all_measured() -> None:
    cand_top_gen = candidate_gate.CandidateMetrics(
        name="top_gen",
        general_id_deltas_bps={"allpad": 10.0, "id_mg": 4.0},
        diagnostic_deltas_bps={"track_x": 10.0},
    )
    cand_tie_better_diag = candidate_gate.CandidateMetrics(
        name="tie_better_diag",
        general_id_deltas_bps={"allpad": 9.5, "id_mg": 3.5},
        diagnostic_deltas_bps={"track_x": 90.0},
    )
    cand_below_band = candidate_gate.CandidateMetrics(
        name="below_band_huge_diag",
        general_id_deltas_bps={"allpad": 6.0, "id_mg": 2.0},
        diagnostic_deltas_bps={"track_x": 500.0},
    )
    decision = candidate_gate.evaluate_generalization_first_gate(
        [cand_top_gen, cand_tie_better_diag, cand_below_band],
        tie_tol_bps=1.0,
    )
    assert decision.selected == "tie_better_diag"

    # Outside tie_tol_bps, huge diagnostic gain cannot beat a stronger general-ID winner.
    decision_strict_band = candidate_gate.evaluate_generalization_first_gate(
        [cand_top_gen, cand_below_band],
        tie_tol_bps=1.0,
    )
    assert decision_strict_band.selected == "top_gen"

    # Unmeasured diagnostic (None) must NEVER lose to a weaker general candidate with negative diag.
    no_diag_better = candidate_gate.CandidateMetrics(
        name="better_gen_no_diag",
        general_id_deltas_bps={"allpad": 10.0, "id_mg": 10.0},
    )
    neg_diag_worse = candidate_gate.CandidateMetrics(
        name="worse_gen_neg_diag",
        general_id_deltas_bps={"allpad": 9.1, "id_mg": 9.1},
        diagnostic_deltas_bps={"user_pack": -50.0},
    )
    d_partial = candidate_gate.evaluate_generalization_first_gate(
        [no_diag_better, neg_diag_worse]
    )
    assert d_partial.selected == "better_gen_no_diag"


def test_float_precision_boundaries_and_zero_drop_parity() -> None:
    # Exact-zero float sum [-0.1, -0.2, 0.3] must pass min_general_mean_bps=0.0.
    zero_mean = candidate_gate.CandidateMetrics(
        name="zero_mean",
        general_id_deltas_bps={"s1": -0.1, "s2": -0.2, "s3": 0.3},
    )
    d_zero = candidate_gate.evaluate_generalization_first_gate([zero_mean])
    assert d_zero.selected == "zero_mean"

    # Exact tie_tol boundary (1.1 vs 0.1 with tie_tol=1.0) must include b in top tier.
    d_tie = candidate_gate.evaluate_generalization_first_gate(
        [
            candidate_gate.CandidateMetrics("a", {"s": 1.1}, {"d": 0.0}),
            candidate_gate.CandidateMetrics("b", {"s": 0.1}, {"d": 100.0}),
        ],
        tie_tol_bps=1.0,
    )
    assert d_tie.selected == "b"

    # max_general_slice_drop_bps=0.0 accepts delta=0.0 parity and rejects delta=-0.1.
    d_parity = candidate_gate.evaluate_generalization_first_gate(
        [
            candidate_gate.CandidateMetrics("parity", {"allpad": 5.0, "id_mg": 0.0}),
            candidate_gate.CandidateMetrics(
                "tiny_drop", {"allpad": 9.0, "id_mg": -0.1}
            ),
        ],
        max_general_slice_drop_bps=0.0,
    )
    assert d_parity.selected == "parity"
    assert "+0.0bps" in d_parity.evaluations[1].reasons[0]

    # Exact -10.0 bps drop fails default max_general_slice_drop_bps=10.0.
    d_exact_drop = candidate_gate.evaluate_generalization_first_gate(
        [candidate_gate.CandidateMetrics("exact_10", {"allpad": 25.0, "id_mg": -10.0})]
    )
    assert d_exact_drop.selected is None

    # Empty candidate list returns selected=None cleanly.
    d_empty = candidate_gate.evaluate_generalization_first_gate([])
    assert d_empty.selected is None
    assert d_empty.evaluations == ()

    # Secondary worst_general_slice_bps tie-breaker prefers balanced slice floor.
    d_worst = candidate_gate.evaluate_generalization_first_gate(
        [
            candidate_gate.CandidateMetrics("skewed", {"allpad": 12.0, "id_mg": -2.0}),
            candidate_gate.CandidateMetrics("balanced", {"allpad": 6.0, "id_mg": 4.0}),
        ],
        tie_tol_bps=0.0,
    )
    assert d_worst.selected == "balanced"


def test_validation_rejects_mismatched_suites_and_bad_inputs() -> None:
    with pytest.raises(ValueError, match="Mismatched general_id_deltas_bps"):
        candidate_gate.evaluate_generalization_first_gate(
            [
                candidate_gate.CandidateMetrics(
                    name="full", general_id_deltas_bps={"allpad": 13.0, "id_mg": -2.3}
                ),
                candidate_gate.CandidateMetrics(
                    name="missing_slice", general_id_deltas_bps={"allpad": 13.6}
                ),
            ]
        )
    with pytest.raises(ValueError, match="non-empty"):
        candidate_gate.evaluate_generalization_first_gate(
            [candidate_gate.CandidateMetrics(name="", general_id_deltas_bps={"a": 1.0})]
        )
    with pytest.raises(ValueError, match="Duplicate"):
        candidate_gate.evaluate_generalization_first_gate(
            [
                candidate_gate.CandidateMetrics(
                    name="dup", general_id_deltas_bps={"a": 1.0}
                ),
                candidate_gate.CandidateMetrics(
                    name="dup", general_id_deltas_bps={"a": 2.0}
                ),
            ]
        )
    with pytest.raises(ValueError, match="finite"):
        candidate_gate.evaluate_generalization_first_gate(
            [
                candidate_gate.CandidateMetrics(
                    name="nan_cand", general_id_deltas_bps={"a": float("nan")}
                )
            ]
        )
    with pytest.raises(ValueError, match="bool"):
        candidate_gate.evaluate_generalization_first_gate(
            [
                candidate_gate.CandidateMetrics(
                    name="ok", general_id_deltas_bps={"a": 1.0}
                )
            ],
            max_general_slice_drop_bps=True,
        )
    with pytest.raises(ValueError, match="numeric"):
        candidate_gate.evaluate_generalization_first_gate(
            [
                candidate_gate.CandidateMetrics(
                    name="bool_val", general_id_deltas_bps={"a": True}
                )
            ]
        )
    with pytest.raises(ValueError, match="non-empty"):
        candidate_gate.evaluate_generalization_first_gate(
            [
                candidate_gate.CandidateMetrics(
                    name="empty_gen", general_id_deltas_bps={}
                )
            ]
        )
    with pytest.raises(ValueError, match=">= 0"):
        candidate_gate.evaluate_generalization_first_gate(
            [
                candidate_gate.CandidateMetrics(
                    name="ok", general_id_deltas_bps={"a": 1.0}
                )
            ],
            tie_tol_bps=-0.5,
        )
    with pytest.raises(ValueError, match="finite"):
        candidate_gate.evaluate_generalization_first_gate(
            [
                candidate_gate.CandidateMetrics(
                    name="ok", general_id_deltas_bps={"a": 1.0}
                )
            ],
            min_general_mean_bps=float("inf"),
        )
    with pytest.raises(ValueError, match="mapping"):
        candidate_gate.evaluate_generalization_first_gate(
            [
                candidate_gate.CandidateMetrics(
                    name="bad_map",
                    general_id_deltas_bps=["not_a_mapping"],  # type: ignore[arg-type]
                )
            ]
        )


def test_cli_unmocked_real_temp_file_strict_assert_and_schema_errors(
    tmp_path: pathlib.Path,
) -> None:
    payload = {
        "candidates": [
            {
                "name": "cand_b_overfit",
                "general_id_deltas_bps": {"allpad": 13.6, "id_mg": -19.6},
                "diagnostic_deltas_bps": {"track_x": 224.0},
            },
            {
                "name": "cand_a_general",
                "general_id_deltas_bps": {"allpad": 13.0, "id_mg": -2.3},
                "diagnostic_deltas_bps": {"track_x": 56.0},
            },
        ]
    }
    inp = tmp_path / "candidates.json"
    inp.write_text(json.dumps(payload), encoding="utf-8")

    res_ok = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.research.candidate_gate",
            "--input",
            str(inp),
            "--json",
            "--strict",
            "--assert-selected",
            "cand_a_general",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_ok.returncode == 0, res_ok.stderr
    parsed = json.loads(res_ok.stdout)
    assert parsed["selected"] == "cand_a_general"

    res_mismatch = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.research.candidate_gate",
            "--input",
            str(inp),
            "--assert-selected",
            "cand_b_overfit",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_mismatch.returncode == 2
    assert "REJECT" in res_mismatch.stdout

    # When all candidates regress general ID, --strict exits 2.
    all_bad = tmp_path / "all_bad.json"
    all_bad.write_text(json.dumps([payload["candidates"][0]]), encoding="utf-8")
    res_none = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.research.candidate_gate",
            "--input",
            str(all_bad),
            "--strict",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_none.returncode == 2
    assert "selected=NONE" in res_none.stdout

    # Malformed JSON schema (null name / bool diagnostic) exits 1 cleanly with ERROR.
    bad_schema = tmp_path / "bad_schema.json"
    bad_schema.write_text(
        json.dumps(
            [
                {
                    "name": None,
                    "general_id_deltas_bps": {"a": 5.0},
                    "diagnostic_deltas_bps": False,
                }
            ]
        ),
        encoding="utf-8",
    )
    res_err = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.research.candidate_gate",
            "--input",
            str(bad_schema),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_err.returncode == 1
    assert "[candidate-gate] ERROR:" in res_err.stderr

    # Missing file and blank --assert-selected exit 1 cleanly.
    res_missing = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.research.candidate_gate",
            "--input",
            str(tmp_path / "does_not_exist.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_missing.returncode == 1
    assert "[candidate-gate] ERROR:" in res_missing.stderr

    # CLI threshold flags wire through to evaluation (tightening min mean rejects cand_a).
    res_tight = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.research.candidate_gate",
            "--input",
            str(inp),
            "--min-general-mean-bps",
            "10.0",
            "--max-general-slice-drop-bps",
            "5.0",
            "--tie-tol-bps",
            "0.5",
            "--strict",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_tight.returncode == 2
    assert "selected=NONE" in res_tight.stdout


def test_main_in_process_cli_branches_and_schema_errors(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    payload = {
        "candidates": [
            {
                "name": "cand_b",
                "general_id_deltas_bps": {"allpad": 13.6, "id_mg": -19.6},
                "diagnostic_deltas_bps": {"track_x": 224.0},
            },
            {
                "name": "cand_a",
                "general_id_deltas_bps": {"allpad": 13.0, "id_mg": -2.3},
            },
        ]
    }
    inp = tmp_path / "cands.json"
    inp.write_text(json.dumps(payload), encoding="utf-8")

    assert (
        candidate_gate.main(
            [
                "--input",
                str(inp),
                "--json",
                "--strict",
                "--assert-selected",
                "  cand_a  ",
            ]
        )
        == 0
    )
    out_json = json.loads(capsys.readouterr().out)
    assert out_json["selected"] == "cand_a"

    assert candidate_gate.main(["--input", str(inp)]) == 0
    out_text = capsys.readouterr().out
    assert "selected=cand_a" in out_text
    assert "REJECT" in out_text

    assert (
        candidate_gate.main(["--input", str(inp), "--assert-selected", "cand_b"]) == 2
    )
    capsys.readouterr()

    assert candidate_gate.main(["--input", str(inp), "--assert-selected", "   "]) == 1
    assert "ERROR:" in capsys.readouterr().err

    assert (
        candidate_gate.main(
            ["--input", str(inp), "--max-general-slice-drop-bps", "0.0", "--strict"]
        )
        == 2
    )
    assert "max_drop<=0.0bps" in capsys.readouterr().out

    for idx, bad_obj in enumerate(
        (
            {"not_list": 1},
            ["not_an_object"],
            [{"name": "missing_gen"}],
            [{"name": None, "general_id_deltas_bps": {"a": 1.0}}],
            [{"name": "bad_gen", "general_id_deltas_bps": [1, 2]}],
            [
                {
                    "name": "bad_diag",
                    "general_id_deltas_bps": {"a": 1.0},
                    "diagnostic_deltas_bps": False,
                }
            ],
            [{"name": "bad_key", "general_id_deltas_bps": {"": 1.0}}],
        )
    ):
        fp = tmp_path / f"bad_{idx}.json"
        fp.write_text(json.dumps(bad_obj), encoding="utf-8")
        assert candidate_gate.main(["--input", str(fp)]) == 1
        assert "[candidate-gate] ERROR:" in capsys.readouterr().err

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not valid json", encoding="utf-8")
    assert candidate_gate.main(["--input", str(corrupt)]) == 1
    assert "[candidate-gate] ERROR:" in capsys.readouterr().err

    assert candidate_gate.main(["--input", str(tmp_path / "nope.json")]) == 1
    assert "[candidate-gate] ERROR:" in capsys.readouterr().err
