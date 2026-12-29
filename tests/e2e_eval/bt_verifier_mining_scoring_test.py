from __future__ import annotations

import pathlib
import tempfile

import numpy as np
import pytest

from stepcovnet.core import ood_firewall
from stepcovnet.e2e_eval import bt_verifier_mining_scoring
from stepcovnet.musicality import (
    bt_verifier,
    bt_verifier_cli,
    metrics,
    s2a,
    verifier,
)
from stepcovnet.stage2 import constants as selection_constants


def _code(row: str) -> int:
    mapping = {"0": 0, "1": 1, "2": 2, "3": 3}
    return sum(mapping[ch] * (4 ** (3 - idx)) for idx, ch in enumerate(row))


def _make_score(
    *,
    score: float = 0.0,
    n_violations: int = 0,
    n_hands: int = 0,
    sm_tick_collisions: int = 0,
    wandering_tap_frac: float = 0.1,
    generic_staircase_rate: float = 0.05,
    viterbi_flow_cost: float = 0.2,
    hold_sustain_db: float | None = 0.5,
    pitch_repeat_jack_lift: float | None = 0.02,
    mean_step_logp: float | None = -0.3,
    soft_jump_f1: float | None = 0.7,
) -> verifier.CandidateMusicalityScore:
    return verifier.CandidateMusicalityScore(
        score=score,
        guardrails_pass=(
            n_violations == 0 and n_hands == 0 and sm_tick_collisions == 0
        ),
        n_guardrail_failures=int(n_violations > 0)
        + int(n_hands > 0)
        + int(sm_tick_collisions > 0),
        guardrail_failures=(),
        metrics=metrics.ChartMusicalityMetrics(
            wandering_tap_frac=wandering_tap_frac,
            generic_staircase_rate=generic_staircase_rate,
            viterbi_flow_cost=viterbi_flow_cost,
            hold_sustain_db=hold_sustain_db,
            pitch_repeat_jack_lift=pitch_repeat_jack_lift,
        ),
        n_violations=n_violations,
        fast_single_jack_pct=0.0,
        max_same_panel_streak=1,
        two_panel_trill_rate=0.0,
        mean_step_logp=mean_step_logp,
        s2a_stats=s2a.Stage2ACandidateStats(
            kind_logp=-0.2,
            kind_cal_l1=0.05,
            hold_active_logp=-0.1,
            soft_jump_f1=soft_jump_f1,
            soft_hold_f1=0.6,
        ),
        n_hands=n_hands,
        sm_tick_collisions=sm_tick_collisions,
    )


def test_pack_and_path_firewall_checks() -> None:
    assert (
        bt_verifier_mining_scoring.assert_pack_allowed("id_pack_0", context="test")
        == "id_pack_0"
    )
    with pytest.raises(ValueError, match="Empty pack name"):
        bt_verifier_mining_scoring.assert_pack_allowed("  ", context="test")
    with pytest.raises(ood_firewall.BlindOODFirewallError):
        bt_verifier_mining_scoring.assert_pack_allowed("SweetArrows", context="test")
    with pytest.raises(ValueError, match="Excluded pack"):
        bt_verifier_mining_scoring.assert_pack_allowed(
            "Mizuki_S_Simfiles", context="test"
        )
    with tempfile.TemporaryDirectory() as tmp:
        ood_dir = pathlib.Path(tmp) / "cute_suite"
        ood_dir.mkdir()
        target = ood_dir / "song.ogg"
        target.write_bytes(b"")
        alias = pathlib.Path(tmp) / "benign.ogg"
        alias.symlink_to(target)
        with pytest.raises(ood_firewall.BlindOODFirewallError):
            bt_verifier_mining_scoring.assert_path_allowed(alias, context="audio")


def test_hold_span_f1_and_k4_invariant_gt_alignment() -> None:
    t = np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64)
    gt_codes = np.array(
        [_code("2000"), _code("3000"), _code("0200"), _code("0300")], dtype=np.int64
    )
    # Klein-4 mirrored L<->R, D<->U achieves exact 1.0 hold-span F1 and arrow_dist_sim!
    mirrored_codes = np.array(
        [_code("0002"), _code("0003"), _code("0020"), _code("0030")], dtype=np.int64
    )
    assert bt_verifier_mining_scoring.compute_hold_span_f1(
        mirrored_codes, t, gt_codes, t
    ) == pytest.approx(1.0)
    taps = np.array([_code("1000"), _code("0100")], dtype=np.int64)
    assert (
        bt_verifier_mining_scoring.compute_hold_span_f1(taps, t[:2], taps, t[:2]) == 1.0
    )
    assert (
        bt_verifier_mining_scoring.compute_hold_span_f1(taps, t[:2], gt_codes, t) == 0.0
    )
    shifted_t = np.array([0.0, 0.5, 1.0, 1.8], dtype=np.float64)
    assert bt_verifier_mining_scoring.compute_hold_span_f1(
        mirrored_codes, shifted_t, gt_codes, t
    ) == pytest.approx(0.5)
    single_gt_t = np.array([0.0, 0.5], dtype=np.float64)
    single_gt_c = np.array([_code("2000"), _code("3000")], dtype=np.int64)
    dup_t = np.array([0.0, 0.5, 0.001, 0.501], dtype=np.float64)
    dup_c = np.array(
        [_code("2000"), _code("3000"), _code("0002"), _code("0003")], dtype=np.int64
    )
    assert bt_verifier_mining_scoring.compute_hold_span_f1(
        dup_c, dup_t, single_gt_c, single_gt_t
    ) == pytest.approx(2.0 / 3.0)
    assert bt_verifier_mining_scoring.compute_hold_span_f1(
        single_gt_c, single_gt_t, dup_c, dup_t
    ) == pytest.approx(2.0 / 3.0)

    gt_sc = _make_score(
        score=-100.0, hold_sustain_db=None, pitch_repeat_jack_lift=float("nan")
    )
    good_sc = _make_score(
        score=-50.0, hold_sustain_db=None, pitch_repeat_jack_lift=None
    )
    bad_sc = _make_score(
        score=+99.0,
        wandering_tap_frac=0.9,
        generic_staircase_rate=0.9,
        viterbi_flow_cost=1.5,
    )
    # Exact Klein-4 invariance across all 4 mirror symmetries.
    for mode in selection_constants.MIRROR_MODES:
        k4_codes = selection_constants.MIRROR_TABLES[mode, gt_codes]
        al_k4 = bt_verifier_mining_scoring.compute_gt_alignment_score(
            t, k4_codes, t, gt_codes, good_sc, gt_sc
        )
        assert al_k4.arrow_dist_sim == pytest.approx(1.0)
        assert al_k4.hold_span_f1 == pytest.approx(1.0)
        assert al_k4.quality == pytest.approx(1.0)

    al_bad = bt_verifier_mining_scoring.compute_gt_alignment_score(
        np.array([10.0, 11.0], dtype=np.float64),
        np.array([_code("1000"), _code("0100")], dtype=np.int64),
        t,
        gt_codes,
        bad_sc,
        gt_sc,
    )
    assert al_bad.kind_acc == 0.0
    assert al_bad.quality < 0.5

    empty_feel_sc = _make_score(
        wandering_tap_frac=float("nan"),
        generic_staircase_rate=float("nan"),
        viterbi_flow_cost=float("nan"),
        hold_sustain_db=None,
        pitch_repeat_jack_lift=None,
    )
    al_empty_feel = bt_verifier_mining_scoring.compute_gt_alignment_score(
        t, gt_codes, t, gt_codes, empty_feel_sc, empty_feel_sc
    )
    assert al_empty_feel.feel_proximity == pytest.approx(1.0)


def test_build_pairs_masks_gt_logp_and_enforces_rules() -> None:
    gt_sc = _make_score(mean_step_logp=None)
    assert bt_verifier_mining_scoring.build_chart_preference_pairs(
        pack="id_pack_0", gt_score=gt_sc, cand_scores=[], cand_alignments=[]
    ) == ([], 0, 0)
    with pytest.raises(ValueError, match="length mismatch"):
        bt_verifier_mining_scoring.build_chart_preference_pairs(
            pack="id_pack_0", gt_score=gt_sc, cand_scores=[gt_sc], cand_alignments=[]
        )
    with pytest.raises(ValueError, match="Excluded pack"):
        bt_verifier_mining_scoring.build_chart_preference_pairs(
            pack="mizuki_s_simfiles",
            gt_score=gt_sc,
            cand_scores=[gt_sc],
            cand_alignments=[
                bt_verifier_mining_scoring.GtAlignmentScore(
                    0, True, 1.0, 1.0, 1.0, 1.0, 1.0
                )
            ],
        )

    c0 = _make_score(score=-1.0, wandering_tap_frac=0.05, mean_step_logp=-0.2)
    c1 = _make_score(score=+5.0, wandering_tap_frac=0.06, mean_step_logp=-0.4)
    c2 = _make_score(score=+9.0, wandering_tap_frac=0.45, mean_step_logp=-0.8)
    c3 = _make_score(
        score=+10.0, n_violations=2, wandering_tap_frac=0.05, mean_step_logp=-1.2
    )
    a0 = bt_verifier_mining_scoring.GtAlignmentScore(
        0, True, 0.97, 0.97, 0.97, 0.97, 0.97
    )
    a1 = bt_verifier_mining_scoring.GtAlignmentScore(
        0, True, 0.94, 0.94, 0.94, 0.94, 0.94
    )
    a2 = bt_verifier_mining_scoring.GtAlignmentScore(
        0, True, 0.50, 0.50, 0.50, 0.50, 0.50
    )
    a3 = bt_verifier_mining_scoring.GtAlignmentScore(
        2, False, 0.99, 0.99, 0.99, 0.99, 0.99
    )

    pairs, n_cc, n_gn = bt_verifier_mining_scoring.build_chart_preference_pairs(
        pack="id_pack_0",
        gt_score=gt_sc,
        cand_scores=[c0, c1, c2, c3],
        cand_alignments=[a0, a1, a2, a3],
        min_margin=0.05,
        max_cand_pairs=3,
        max_gt_neg_pairs=2,
    )
    assert n_cc == 3 and n_gn == 2 and len(pairs) == 5
    # Candidate-vs-candidate pairs retain real mean_step_logp values.
    for cc_pair in pairs[:n_cc]:
        assert cc_pair["win"]["mean_step_logp"] is not None
        assert cc_pair["lose"]["mean_step_logp"] is not None
    # (human_GT, hard_neg) pairs mask mean_step_logp=None on BOTH sides (no shortcut!).
    for gt_pair in pairs[n_cc:]:
        assert gt_pair["win"]["mean_step_logp"] is None
        assert gt_pair["lose"]["mean_step_logp"] is None

    tie_pairs, tie_cc, tie_gn = bt_verifier_mining_scoring.build_chart_preference_pairs(
        pack="id_pack_0",
        gt_score=gt_sc,
        cand_scores=[c0, c1],
        cand_alignments=[a0, a1],
        min_margin=0.05,
        max_cand_pairs=4,
        max_gt_neg_pairs=2,
    )
    assert tie_cc == 0 and tie_gn == 1 and len(tie_pairs) == 1

    bad_gt = _make_score(n_hands=1)
    _, cc_only, gn_zero = bt_verifier_mining_scoring.build_chart_preference_pairs(
        pack="id_pack_0",
        gt_score=bad_gt,
        cand_scores=[c0, c2],
        cand_alignments=[a0, a2],
        max_cand_pairs=0,
        max_gt_neg_pairs=2,
    )
    assert cc_only == 0 and gn_zero == 0

    # max_gt_neg_pairs=0 cleanly emits candidate-only pairs (no gt_neg rows).
    from stepcovnet.e2e_eval import bt_verifier_mining

    cand_only_pairs, cc_n, gn_n = (
        bt_verifier_mining_scoring.build_chart_preference_pairs(
            pack="id_pack_0",
            gt_score=gt_sc,
            cand_scores=[c0, c1, c2, c3],
            cand_alignments=[a0, a1, a2, a3],
            min_margin=0.05,
            max_cand_pairs=4,
            max_gt_neg_pairs=0,
        )
    )
    assert cc_n == 4 and gn_n == 0 and len(cand_only_pairs) == 4
    assert all(p["win"]["mean_step_logp"] is not None for p in cand_only_pairs)
    parsed = bt_verifier_mining.build_parser().parse_args(
        ["--max-gt-neg-pairs-per-chart", "0"]
    )
    assert parsed.max_gt_neg_pairs_per_chart == 0
    assert (
        bt_verifier_mining.MiningConfig(max_gt_neg_pairs_per_chart=0)
        .validated()
        .max_gt_neg_pairs_per_chart
        == 0
    )


def test_validate_and_write_pairs_json_strict_finite_values() -> None:
    sc_win = bt_verifier.extract_candidate_feature_dict(
        _make_score(wandering_tap_frac=0.05)
    )
    sc_lose = bt_verifier.extract_candidate_feature_dict(
        _make_score(wandering_tap_frac=0.6)
    )
    pairs = [{"pack": f"id_pack_{i}", "win": sc_win, "lose": sc_lose} for i in range(5)]

    with tempfile.TemporaryDirectory() as tmp:
        out_path = pathlib.Path(tmp) / "bt_pairs.json"
        for bad_name in ("bt_pairs.jsonl", "bt_pairs.txt", "bt_pairs"):
            with pytest.raises(ValueError, match=r"expected '\.json'"):
                bt_verifier_mining_scoring.validate_and_write_pairs_json(
                    pairs, pathlib.Path(tmp) / bad_name
                )
        with pytest.raises(ood_firewall.BlindOODFirewallError):
            bt_verifier_mining_scoring.validate_pairs_out_path(
                pathlib.Path(tmp) / "blind_ood_pairs.jsonl"
            )
        with pytest.raises(ValueError, match="empty"):
            bt_verifier_mining_scoring.validate_and_write_pairs_json([], out_path)
        with pytest.raises(ValueError, match="Excluded pack"):
            bt_verifier_mining_scoring.validate_and_write_pairs_json(
                [{"pack": "mizuki_s_simfiles", "win": sc_win, "lose": sc_lose}],
                out_path,
            )
        with pytest.raises(ValueError, match="Feature key mismatch"):
            bt_verifier_mining_scoring.validate_and_write_pairs_json(
                [{"pack": "id_pack_0", "win": {"only": 1.0}, "lose": sc_lose}],
                out_path,
            )
        for bad_val in (True, "bad", float("nan"), float("inf")):
            bad_win = dict(sc_win)
            bad_win["hold_sustain_db"] = bad_val  # type: ignore[assignment]
            with pytest.raises(ValueError, match="Feature value"):
                bt_verifier_mining_scoring.validate_and_write_pairs_json(
                    [{"pack": "id_pack_0", "win": bad_win, "lose": sc_lose}],
                    out_path,
                    min_packs=1,
                )
        with pytest.raises(ValueError, match="at least 5 distinct"):
            bt_verifier_mining_scoring.validate_and_write_pairs_json(
                pairs[:4], out_path
            )

        with pytest.raises(ood_firewall.BlindOODFirewallError):
            bt_verifier_mining_scoring.validate_and_write_pairs_json(
                pairs,
                out_path,
                metadata={"preset": "safe", "notes": ["ok", "sweet_arrows"]},
                min_packs=5,
            )

        saved = bt_verifier_mining_scoring.validate_and_write_pairs_json(
            pairs,
            out_path,
            metadata={"suite": "general_id", "packs": ["id_pack_0"], "v": 1},
            min_packs=5,
        )
        xw, xl, pks, fnames, _, _ = bt_verifier_cli.load_paired_dataset(saved)
        assert xw.shape == xl.shape == (5, len(bt_verifier.DEFAULT_FEATURE_NAMES))
        assert fnames == bt_verifier.DEFAULT_FEATURE_NAMES
        assert set(pks) == {f"id_pack_{i}" for i in range(5)}
