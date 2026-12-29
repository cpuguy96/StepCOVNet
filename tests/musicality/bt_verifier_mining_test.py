from __future__ import annotations

import json
import pathlib
import tempfile
from unittest import mock

import numpy as np
import pytest
import torch

from stepcovnet import beat_tracking, runtime
from stepcovnet.core import ood_firewall
from stepcovnet.e2e_eval import dataset as e2e_dataset
from stepcovnet.e2e_eval import types as e2e_types
from stepcovnet.generator import (
    arrow_models,
    kind_planner_runtime,
    pack_decode,
    preset_loading,
    presets,
    selection_audio,
)
from stepcovnet.musicality import (
    bt_verifier,
    bt_verifier_cli,
    bt_verifier_mining,
    metrics,
    s2a,
    verifier,
)
from stepcovnet.stage2.evaluation import sampling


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


def _make_song(
    pack: str,
    song_name: str,
    *,
    n_charts: int = 1,
    beat_times: np.ndarray | None = None,
    audio_path: str | None = None,
) -> e2e_types.E2eSongGroup:
    times = np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64)
    codes = np.array(
        [_code("2000"), _code("3000"), _code("0100"), _code("0010")], dtype=np.int64
    )
    bt = (
        beat_times
        if beat_times is not None
        else np.array([0.0, 0.5, 1.0, 1.5, 2.0], dtype=np.float64)
    )
    grid = beat_tracking.BeatGrid(
        beat_times=bt,
        downbeat_times=bt[::4],
        bpm=120.0,
        tracker="oracle",
    )
    diffs = ("easy", "medium", "hard", "challenge")
    charts = tuple(
        e2e_types.E2eChartGroundTruth(
            song_key=f"{pack}/{song_name}",
            normalized_id=f"{pack}_{song_name}".lower(),
            difficulty=diffs[i % len(diffs)],
            meter=3 + i * 3,
            gt_times_sec=times,
            gt_arrow_codes=codes,
            n_gt_beats=4,
            target_density=1.0,
            gt_beats=np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64),
        )
        for i in range(n_charts)
    )
    return e2e_types.E2eSongGroup(
        song_key=f"{pack}/{song_name}",
        normalized_id=f"{pack}_{song_name}".lower(),
        audio_path=audio_path or f"/data/{pack}/{song_name}/song.ogg",
        oracle_grid=grid,
        gt_bpm=120.0,
        charts=charts,
    )


def _make_dummy_preset() -> presets.GenerationPreset:
    return presets.GenerationPreset(
        schema_version=1,
        name="dummy",
        version="2026.12.29",
        description="test preset",
        stage1=presets.Stage1Spec(models=(presets.ModelSpec(path="s1.pt"),)),
        stage2=presets.Stage2Spec(
            models=(presets.ModelSpec(path="s2.pt"),),
            decoding={"selection_temperature": 1.0},
        ),
    )


def test_mining_config_validation_and_ood_firewall() -> None:
    cfg = bt_verifier_mining.MiningConfig().validated()
    assert cfg.candidates_n == bt_verifier_mining.DEFAULT_CANDIDATES_N
    assert cfg.min_packs == 5

    with pytest.raises(ValueError, match="index_paths"):
        bt_verifier_mining.MiningConfig(index_paths=()).validated()
    with pytest.raises(ood_firewall.BlindOODFirewallError):
        bt_verifier_mining.MiningConfig(
            index_paths=("data/ood_multigenre/training_index_clean.json",)
        ).validated()
    with pytest.raises(ValueError, match="split"):
        bt_verifier_mining.MiningConfig(split="test").validated()
    with pytest.raises(ValueError, match="non-empty pack"):
        bt_verifier_mining.MiningConfig(packs=("  ",)).validated()
    with pytest.raises(ood_firewall.BlindOODFirewallError):
        bt_verifier_mining.MiningConfig(packs=("SweetArrows",)).validated()
    for bad_kw in (
        {"max_charts": -1},
        {"max_charts": True},
        {"candidates_n": 1},
        {"candidates_n": 2.5},
        {"max_cand_pairs_per_chart": -1},
        {"max_gt_neg_pairs_per_chart": -1},
        {"min_packs": 0},
        {"seed_stride": 0},
        {"min_margin": 0.0},
        {"min_margin": float("nan")},
        {"min_margin": True},
    ):
        with pytest.raises(ValueError):
            bt_verifier_mining.MiningConfig(**bad_kw).validated()  # type: ignore[arg-type]


def test_hold_span_f1_and_gt_alignment_non_circular() -> None:
    t = np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64)
    gt_codes = np.array(
        [_code("2000"), _code("3000"), _code("0200"), _code("0300")], dtype=np.int64
    )
    # Klein-4 mirrored L<->R, D<->U achieves exact 1.0 hold-span F1!
    mirrored_codes = np.array(
        [_code("0002"), _code("0003"), _code("0020"), _code("0030")], dtype=np.int64
    )
    assert bt_verifier_mining.compute_hold_span_f1(
        mirrored_codes, t, gt_codes, t
    ) == pytest.approx(1.0)
    # Two empty charts -> 1.0; one empty -> 0.0.
    taps = np.array([_code("1000"), _code("0100")], dtype=np.int64)
    assert bt_verifier_mining.compute_hold_span_f1(taps, t[:2], taps, t[:2]) == 1.0
    assert bt_verifier_mining.compute_hold_span_f1(taps, t[:2], gt_codes, t) == 0.0
    # Second span shifted past tolerance -> 1 TP, 1 FP, 1 FN -> F1 = 0.5.
    shifted_t = np.array([0.0, 0.5, 1.0, 1.8], dtype=np.float64)
    assert bt_verifier_mining.compute_hold_span_f1(
        mirrored_codes, shifted_t, gt_codes, t
    ) == pytest.approx(0.5)
    # Duplicate cand spans against single GT span exercises used_gt skip branch.
    single_gt_t = np.array([0.0, 0.5], dtype=np.float64)
    single_gt_c = np.array([_code("2000"), _code("3000")], dtype=np.int64)
    dup_cand_t = np.array([0.0, 0.5, 0.001, 0.501], dtype=np.float64)
    dup_cand_c = np.array(
        [_code("2000"), _code("3000"), _code("0002"), _code("0003")], dtype=np.int64
    )
    assert bt_verifier_mining.compute_hold_span_f1(
        dup_cand_c, dup_cand_t, single_gt_c, single_gt_t
    ) == pytest.approx(2.0 / 3.0)
    # Single cand span near two GT spans picks the closer one (err >= best_err branch).
    assert bt_verifier_mining.compute_hold_span_f1(
        single_gt_c, single_gt_t, dup_cand_c, dup_cand_t
    ) == pytest.approx(2.0 / 3.0)

    # Non-circularity check: linear verifier score is deliberately inverted,
    # yet GT alignment ranks the truly matching valid candidate strictly higher.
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
    al_good = bt_verifier_mining.compute_gt_alignment_score(
        t, mirrored_codes, t, gt_codes, good_sc, gt_sc
    )
    al_bad = bt_verifier_mining.compute_gt_alignment_score(
        np.array([10.0, 11.0], dtype=np.float64),
        np.array([_code("1000"), _code("0100")], dtype=np.int64),
        t,
        gt_codes,
        bad_sc,
        gt_sc,
    )
    assert al_good.hard_valid and al_bad.hard_valid
    assert al_good.quality > 0.85
    assert al_bad.quality < al_good.quality
    assert al_bad.kind_acc == 0.0

    # All-missing feel metrics fall back cleanly to 1.0 proximity.
    empty_feel_sc = _make_score(
        wandering_tap_frac=float("nan"),
        generic_staircase_rate=float("nan"),
        viterbi_flow_cost=float("nan"),
        hold_sustain_db=None,
        pitch_repeat_jack_lift=None,
    )
    al_empty_feel = bt_verifier_mining.compute_gt_alignment_score(
        t, gt_codes, t, gt_codes, empty_feel_sc, empty_feel_sc
    )
    assert al_empty_feel.feel_proximity == pytest.approx(1.0)


def test_build_chart_preference_pairs_edges_and_gt_hard_negatives() -> None:
    gt_sc = _make_score()
    assert bt_verifier_mining.build_chart_preference_pairs(
        pack="id_pack_0",
        gt_score=gt_sc,
        cand_scores=[],
        cand_alignments=[],
    ) == ([], 0, 0)
    with pytest.raises(ValueError, match="length mismatch"):
        bt_verifier_mining.build_chart_preference_pairs(
            pack="id_pack_0",
            gt_score=gt_sc,
            cand_scores=[gt_sc],
            cand_alignments=[],
        )
    with pytest.raises(ood_firewall.BlindOODFirewallError):
        bt_verifier_mining.build_chart_preference_pairs(
            pack="cute_pack",
            gt_score=gt_sc,
            cand_scores=[gt_sc],
            cand_alignments=[
                bt_verifier_mining.GtAlignmentScore(0, True, 1.0, 1.0, 1.0, 1.0, 1.0)
            ],
        )

    c0 = _make_score(score=-1.0, wandering_tap_frac=0.05)  # valid, best GT quality
    c1 = _make_score(score=+5.0, wandering_tap_frac=0.06)  # valid, within margin
    c2 = _make_score(score=+9.0, wandering_tap_frac=0.45)  # valid, clearly worse
    c3 = _make_score(score=+10.0, n_violations=2, wandering_tap_frac=0.05)  # invalid
    a0 = bt_verifier_mining.GtAlignmentScore(0, True, 0.97, 0.97, 0.97, 0.97, 0.97)
    a1 = bt_verifier_mining.GtAlignmentScore(0, True, 0.94, 0.94, 0.94, 0.94, 0.94)
    a2 = bt_verifier_mining.GtAlignmentScore(0, True, 0.50, 0.50, 0.50, 0.50, 0.50)
    a3 = bt_verifier_mining.GtAlignmentScore(2, False, 0.99, 0.99, 0.99, 0.99, 0.99)

    pairs, n_cc, n_gn = bt_verifier_mining.build_chart_preference_pairs(
        pack="id_pack_0",
        gt_score=gt_sc,
        cand_scores=[c0, c1, c2, c3],
        cand_alignments=[a0, a1, a2, a3],
        min_margin=0.05,
        max_cand_pairs=3,
        max_gt_neg_pairs=2,
    )
    assert n_cc == 3
    assert n_gn == 2
    assert len(pairs) == 5
    # Verify exact 20 Klein-4-invariant keys matching bt_verifier.DEFAULT_FEATURE_NAMES.
    expected = set(bt_verifier.DEFAULT_FEATURE_NAMES)
    for pair in pairs:
        assert pair["pack"] == "id_pack_0"
        assert set(pair["win"].keys()) == expected
        assert set(pair["lose"].keys()) == expected
    # Invalid c3 must never beat valid c0 even with higher linear score.
    assert any(
        p["win"]["wandering_tap_frac"] == pytest.approx(0.05)
        and p["lose"]["wandering_tap_frac"] == pytest.approx(0.05)
        for p in pairs[:3]
    )
    # Within-margin pair (c0, c1) is excluded when only c0/c1 are provided.
    tie_pairs, tie_cc, tie_gn = bt_verifier_mining.build_chart_preference_pairs(
        pack="id_pack_0",
        gt_score=gt_sc,
        cand_scores=[c0, c1],
        cand_alignments=[a0, a1],
        min_margin=0.05,
        max_cand_pairs=4,
        max_gt_neg_pairs=2,
    )
    assert tie_cc == 0
    assert tie_gn == 1  # c1 has 1.0 - 0.94 = 0.06 >= 0.05
    assert len(tie_pairs) == 1

    # Invalid GT chart emits zero (human_GT, neg) pairs so bad GT never wins.
    bad_gt = _make_score(n_hands=1)
    _, cc_only, gn_zero = bt_verifier_mining.build_chart_preference_pairs(
        pack="id_pack_0",
        gt_score=bad_gt,
        cand_scores=[c0, c2],
        cand_alignments=[a0, a2],
        max_cand_pairs=0,
        max_gt_neg_pairs=2,
    )
    assert cc_only == 0
    assert gn_zero == 0


def test_select_charts_round_robin_and_validate_write_json() -> None:
    songs = [
        _make_song("pack_a", "s1", n_charts=3),
        _make_song("pack_b", "s1", n_charts=1),
        _make_song("pack_c", "s1", n_charts=2),
    ]
    all_sel = bt_verifier_mining.select_charts_round_robin(songs, max_charts=0)
    assert all_sel == {"pack_a/s1": [0, 1, 2], "pack_b/s1": [0], "pack_c/s1": [0, 1]}
    rr_sel = bt_verifier_mining.select_charts_round_robin(songs, max_charts=4)
    assert sum(len(v) for v in rr_sel.values()) == 4
    assert set(rr_sel.keys()) == {"pack_a/s1", "pack_b/s1", "pack_c/s1"}
    over_sel = bt_verifier_mining.select_charts_round_robin(songs, max_charts=100)
    assert sum(len(v) for v in over_sel.values()) == 6

    with pytest.raises(ValueError, match="Cannot extract pack name"):
        bt_verifier_mining.select_charts_round_robin(
            [_make_song("", "s1")], max_charts=1
        )

    sc_win = bt_verifier.extract_candidate_feature_dict(
        _make_score(wandering_tap_frac=0.05)
    )
    sc_lose = bt_verifier.extract_candidate_feature_dict(
        _make_score(wandering_tap_frac=0.6)
    )
    pairs = [{"pack": f"id_pack_{i}", "win": sc_win, "lose": sc_lose} for i in range(5)]

    with tempfile.TemporaryDirectory() as tmp:
        out_path = pathlib.Path(tmp) / "bt_pairs.json"
        with pytest.raises(ValueError, match="empty"):
            bt_verifier_mining.validate_and_write_pairs_json([], out_path)
        with pytest.raises(ValueError, match="Empty pack name"):
            bt_verifier_mining.validate_and_write_pairs_json(
                [{"pack": " ", "win": sc_win, "lose": sc_lose}], out_path
            )
        with pytest.raises(ood_firewall.BlindOODFirewallError):
            bt_verifier_mining.validate_and_write_pairs_json(
                [{"pack": "sweet3", "win": sc_win, "lose": sc_lose}], out_path
            )
        with pytest.raises(ValueError, match="Feature key mismatch"):
            bt_verifier_mining.validate_and_write_pairs_json(
                [{"pack": "id_pack_0", "win": {"only": 1.0}, "lose": sc_lose}],
                out_path,
            )
        with pytest.raises(ValueError, match="at least 5 distinct"):
            bt_verifier_mining.validate_and_write_pairs_json(pairs[:4], out_path)

        saved = bt_verifier_mining.validate_and_write_pairs_json(
            pairs, out_path, metadata={"suite": "general_id"}, min_packs=5
        )
        assert saved == out_path.resolve()
        # Verify direct compatibility with bt_verifier_cli.load_paired_dataset!
        xw, xl, packs, fnames, _, _ = bt_verifier_cli.load_paired_dataset(saved)
        assert xw.shape == xl.shape == (5, len(bt_verifier.DEFAULT_FEATURE_NAMES))
        assert fnames == bt_verifier.DEFAULT_FEATURE_NAMES
        assert set(packs) == {f"id_pack_{i}" for i in range(5)}


def test_mine_song_group_pairs_and_end_to_end_cli() -> None:
    songs = [_make_song(f"id_pack_{i}", f"song_{i}", n_charts=1) for i in range(5)]
    songs.append(_make_song("mizuki_s_simfiles", "excluded_song", n_charts=1))
    songs.append(_make_song("other_pack", "filtered_song", n_charts=1))

    good_codes = np.array(
        [_code("2000"), _code("3000"), _code("0100"), _code("0010")], dtype=np.int64
    )
    bad_codes = np.array(
        [_code("1110"), _code("1110"), _code("1110"), _code("1110")], dtype=np.int64
    )
    times = np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64)

    def _fake_decode(
        specs: list[tuple[np.ndarray, str, int, float]], **kwargs: object
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        buf = sampling.get_active_pack_logp_collector()
        out: list[tuple[np.ndarray, np.ndarray]] = []
        if buf is not None:
            buf.clear()
        for idx, _ in enumerate(specs):
            if idx % 2 == 0:
                out.append((times, good_codes))
                lp = -0.2
            else:
                out.append((times, bad_codes))
                lp = -1.5
            if buf is not None:
                buf.append(
                    sampling.CandidateLogpStats(
                        mean_step_logp=lp,
                        mean_excess_logp=0.0,
                        mean_kind_logp=lp,
                        kind_cal_l1=0.05,
                    )
                )
        return out

    fake_s2a_out = kind_planner_runtime.Stage2APackOutputs(
        hold_start_probs_by_diff={"easy": np.full(4, 0.2, dtype=np.float32)},
        hold_end_probs_by_diff={"easy": np.full(4, 0.2, dtype=np.float32)},
        jump_probs_by_diff={"easy": np.full(4, 0.1, dtype=np.float32)},
        posteriors_by_diff={"easy": np.zeros((4, 5), dtype=np.float32)},
        kind_probs_by_diff={"easy": np.full((4, 4), 0.25, dtype=np.float32)},
    )
    fake_preloaded = selection_audio.PreloadedSelectionAudio(
        sel_pair=None,
        sel_ens=None,
        song_audio=None,
        song_audio_map=None,
    )

    with (
        mock.patch.object(
            selection_audio,
            "preload_selection_audio_for_song",
            autospec=True,
            return_value=fake_preloaded,
        ),
        mock.patch.object(
            verifier,
            "resolve_cached_musicality_audio",
            autospec=True,
            return_value=None,
        ),
        mock.patch.object(
            pack_decode,
            "decode_pack_arrows_for_onsets",
            autospec=True,
            side_effect=_fake_decode,
        ),
        mock.patch.object(
            kind_planner_runtime,
            "predict_pack_stage2a_priors_and_posteriors",
            autospec=True,
            return_value=fake_s2a_out,
        ),
        mock.patch.object(
            e2e_dataset,
            "load_e2e_song_groups",
            autospec=True,
            return_value=songs,
        ),
        mock.patch.object(
            presets,
            "load_preset",
            autospec=True,
            return_value=_make_dummy_preset(),
        ),
        mock.patch.object(
            preset_loading,
            "preset_cli_defaults",
            autospec=True,
            return_value={
                "arrow_model_path": "s2.pt",
                "selection_kind_planner_path": "kp.pt",
            },
        ),
        mock.patch.object(
            kind_planner_runtime,
            "resolve_kind_planner_path",
            autospec=True,
            return_value="kp.pt",
        ),
        mock.patch.object(
            runtime,
            "resolve_device",
            autospec=True,
            return_value=torch.device("cpu"),
        ),
        mock.patch.object(
            arrow_models,
            "load_arrow_models_auto",
            autospec=True,
            return_value=object(),
        ),
    ):
        empty_pairs, ecc, egn = bt_verifier_mining.mine_song_group_pairs(
            songs[0],
            [],
            arrow_model=object(),
            decode_kwargs={},
        )
        assert (empty_pairs, ecc, egn) == ([], 0, 0)

        with tempfile.TemporaryDirectory() as tmp:
            out_json = pathlib.Path(tmp) / "mined_id_pairs.json"
            rc = bt_verifier_mining.main(
                [
                    "--out",
                    str(out_json),
                    "--preset",
                    "dummy",
                    "--packs",
                    "id_pack_0",
                    "id_pack_1",
                    "id_pack_2",
                    "id_pack_3",
                    "id_pack_4",
                    "--candidates-n",
                    "4",
                    "--max-charts",
                    "10",
                    "--min-packs",
                    "5",
                    "--seed",
                    "7",
                ]
            )
            assert rc == 0
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            assert payload["feature_names"] == list(bt_verifier.DEFAULT_FEATURE_NAMES)
            assert payload["metadata"]["n_packs"] == 5
            assert "mizuki_s_simfiles" not in payload["metadata"]["packs"]
            assert "other_pack" not in payload["metadata"]["packs"]
            assert payload["metadata"]["n_gt_vs_neg_pairs"] >= 5

            # Directly feed mined JSON into train_bt_verifier's loader + CV trainer.
            xw, xl, pks, fn, wr, lr_rows = bt_verifier_cli.load_paired_dataset(out_json)
            assert xw.shape == xl.shape
            assert fn == bt_verifier.DEFAULT_FEATURE_NAMES
            ens, rep = bt_verifier_cli.train_pack_grouped_bt_cv(
                xw, xl, pks, fn, wr, lr_rows, n_folds=5, hidden_dim=8, epochs=5
            )
            assert ens.n_members == 5
            assert rep["n_packs"] == 5

            # Verify --dry-run exits cleanly without touching GPU or writing output.
            dry_out = pathlib.Path(tmp) / "dry.json"
            assert (
                bt_verifier_mining.main(
                    [
                        "--out",
                        str(dry_out),
                        "--candidates-n",
                        "8",
                        "--dry-run",
                    ]
                )
                == 0
            )
            assert not dry_out.exists()

            # Verify mizuki_s_simfiles returned from loader is still skipped when no pack filter.
            no_filter_out = pathlib.Path(tmp) / "nofilter.json"
            assert (
                bt_verifier_mining.main(
                    [
                        "--out",
                        str(no_filter_out),
                        "--preset",
                        "dummy",
                        "--candidates-n",
                        "2",
                    ]
                )
                == 0
            )
            nf_payload = json.loads(no_filter_out.read_text(encoding="utf-8"))
            assert "mizuki_s_simfiles" not in nf_payload["metadata"]["packs"]

            # Verify mine_bt_verifier_pairs skips songs with zero selected charts.
            one_chart_out = pathlib.Path(tmp) / "one_chart.json"
            with pytest.raises(ValueError, match="at least 5 distinct"):
                bt_verifier_mining.mine_bt_verifier_pairs(
                    bt_verifier_mining.MiningConfig(
                        preset="dummy", max_charts=1, candidates_n=2
                    ),
                    one_chart_out,
                )

    # Empty decoded candidate timestamps hit _beats_for_times empty path
    # and missing kind_planner_path skips Stage-2A inference.
    empty_cands_song = _make_song("id_pack_0", "empty_c")
    with (
        mock.patch.object(
            selection_audio,
            "preload_selection_audio_for_song",
            autospec=True,
            return_value=fake_preloaded,
        ),
        mock.patch.object(
            verifier,
            "resolve_cached_musicality_audio",
            autospec=True,
            return_value=None,
        ),
        mock.patch.object(
            pack_decode,
            "decode_pack_arrows_for_onsets",
            autospec=True,
            return_value=[
                (
                    np.zeros((0,), dtype=np.float64),
                    np.zeros((0,), dtype=np.int64),
                )
            ],
        ),
    ):
        ep_pairs, _, _ = bt_verifier_mining.mine_song_group_pairs(
            empty_cands_song,
            [0],
            arrow_model=object(),
            decode_kwargs={},
            kind_planner_path=None,
            candidates_n=1,
        )
        assert len(ep_pairs) == 1
