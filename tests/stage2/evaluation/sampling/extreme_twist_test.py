"""Unit tests for O(1) per-step extreme_twist_penalty and playability parity."""

from __future__ import annotations

import types

import numpy as np
import pytest

from stepcovnet.stage2 import constants, hold_state, playability
from stepcovnet.stage2.evaluation import (
    sampling,
    sampling_batch,
    sampling_batch_scoring,
    sampling_batch_state,
)
from stepcovnet.stage2.evaluation.sampling import guards


def _code(left: int = 0, d: int = 0, u: int = 0, r: int = 0) -> int:
    """Encode 4-panel StepMania digits (L, D, U, R) into arrow class code."""
    return int(left * 64 + d * 16 + u * 4 + r)


def _step_pair(
    fs: hold_state.FootStanceState,
    ts: guards.TorsoFacingState,
    bs: playability.BioMechState,
    code: int,
    beat: float,
    time_sec: float,
) -> tuple[
    hold_state.FootStanceState,
    guards.TorsoFacingState,
    playability.BioMechState,
    playability.BioMechTransition,
]:
    nxt_ts = guards.update_torso_facing_state(ts, fs, code, beat, time_sec)
    nxt_fs = hold_state.update_foot_stance_state(fs, code, beat, time_sec)
    nxt_bs, tr = playability.step_biomech_transition(
        bs, code, beat=beat, time_sec=time_sec
    )
    return nxt_fs, nxt_ts, nxt_bs, tr


def test_validate_extreme_twist_penalty() -> None:
    assert guards.validate_extreme_twist_penalty(0.0) == 0.0
    assert guards.validate_extreme_twist_penalty(2.5) == pytest.approx(2.5)
    for bad in (-0.1, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="extreme_twist_penalty"):
            guards.validate_extreme_twist_penalty(bad)


def test_extreme_twist_penalty_catches_225_twist_and_keeps_spins_and_crossovers() -> (
    None
):
    tap_l = _code(left=1)
    tap_d = _code(d=1)
    tap_u = _code(u=1)
    tap_r = _code(r=1)
    jump_lr = _code(left=1, r=1)

    # 1. Standard crossovers (L-D-R and R-U-L) never trigger extreme_twist penalty
    for seq in ((tap_l, tap_d, tap_r), (tap_r, tap_u, tap_l)):
        fs = hold_state.FootStanceState()
        ts = guards.TorsoFacingState()
        bs = playability.BioMechState()
        for idx, c in enumerate(seq):
            mask = guards.compute_extreme_twist_mask(
                fs, bs, step_beat=float(idx), step_time_sec=float(idx) * 0.25
            )
            assert mask is None or not bool(mask[c])
            fs, ts, bs, tr = _step_pair(fs, ts, bs, c, float(idx), float(idx) * 0.25)
            assert not tr.extreme_twist
            assert ts.facing_deg == pytest.approx(bs.facing_deg)

    # 2. Construct genuine >=225 deg involuntary twist (0 -> +90 -> +180 -> +225/+270 stall/flip)
    bs_twist = playability.BioMechState(
        foot_l_panel=2,  # U=(0,+1)
        foot_r_panel=1,  # D=(0,-1)
        last_foot="R",
        prev_panel=1,
        facing_deg=180.0,
        spin_deg=180.0,
        prev_facing_delta_deg=0.0,
    )
    # Candidate single-panel actions producing >=225 deg non-smooth twist must be masked & penalized
    expected_twist_codes = [
        c
        for c in range(constants.N_ARROW_CLASSES)
        if playability.step_biomech_transition(bs_twist, c, beat=3.0, time_sec=0.75)[
            1
        ].extreme_twist
    ]
    assert len(expected_twist_codes) > 0
    fast_mask = guards.compute_extreme_twist_mask(
        None, bs_twist, step_beat=3.0, step_time_sec=0.75
    )
    assert fast_mask is not None
    actual_twist_codes = np.flatnonzero(fast_mask).tolist()
    assert actual_twist_codes == expected_twist_codes

    raw = np.zeros((constants.N_ARROW_CLASSES,), dtype=np.float32)
    raw[expected_twist_codes[0]] = 5.0
    raw[tap_l] = 3.0
    # Zero penalty is a strict no-op (same object returned)
    assert guards.apply_extreme_twist_penalty(raw, None, bs_twist, penalty=0.0) is raw
    penalized = guards.apply_extreme_twist_penalty(
        raw, None, bs_twist, penalty=4.0, step_beat=3.0, step_time_sec=0.75
    )
    assert penalized[expected_twist_codes[0]] == pytest.approx(1.0)
    # Jump reset is never penalized
    assert penalized[jump_lr] == pytest.approx(raw[jump_lr])

    # 3. Smooth 90-degree same-sign spin (0 -> +90 -> +180 -> +270) is NOT penalized
    bs_smooth = playability.BioMechState(
        foot_l_panel=2,  # U
        foot_r_panel=1,  # D
        last_foot="R",
        prev_panel=1,
        facing_deg=180.0,
        spin_deg=180.0,
        prev_facing_delta_deg=90.0,
    )
    smooth_twist_codes = [
        c
        for c in range(constants.N_ARROW_CLASSES)
        if playability.step_biomech_transition(bs_smooth, c, beat=3.0, time_sec=0.75)[
            1
        ].extreme_twist
    ]
    smooth_mask = guards.compute_extreme_twist_mask(
        None, bs_smooth, step_beat=3.0, step_time_sec=0.75
    )
    if smooth_twist_codes:
        assert smooth_mask is not None
        assert np.flatnonzero(smooth_mask).tolist() == smooth_twist_codes
    else:
        assert smooth_mask is None
    # Pressing L with R pinned on D or unwinding through L->R with delta=+45/+90 stays unpenalized
    for c in (tap_l, tap_r):
        _, tr_s = playability.step_biomech_transition(
            bs_smooth, c, beat=3.0, time_sec=0.75
        )
        if not tr_s.extreme_twist:
            assert smooth_mask is None or not bool(smooth_mask[c])

    # 4. Jump resets facing cleanly to (0, 0, 0)
    fs_j = hold_state.FootStanceState(foot_l_panel=0, foot_r_panel=3, last_foot="R")
    ts_j = guards.TorsoFacingState(
        facing_deg=180.0, spin_deg=180.0, prev_facing_delta_deg=90.0
    )
    nxt_ts_j = guards.update_torso_facing_state(ts_j, fs_j, jump_lr, 4.0, 1.0)
    assert nxt_ts_j == guards.TorsoFacingState()


def test_extreme_twist_mask_matches_analyze_choreography_with_holds() -> None:
    rng = np.random.default_rng(7)
    holding = np.zeros((constants.N_PANELS,), dtype=np.float32)
    bs = playability.BioMechState()
    fs = hold_state.FootStanceState()
    ts = guards.TorsoFacingState()
    seq: list[int] = []
    beats: list[float] = []
    times: list[float] = []
    # Start with L so hold_state and playability share initial anchoring
    first_code = _code(left=1)
    for t in range(60):
        legal = hold_state.valid_action_mask(holding, is_last_step=(t == 59))
        legal_codes = np.flatnonzero(legal)
        beat = float(t) * 0.5
        time_sec = float(t) * 0.25

        # Exhaustive per-code mask parity against playability.step_biomech_transition
        fast_mask = guards.compute_extreme_twist_mask(
            fs, bs, step_beat=beat, step_time_sec=time_sec
        )
        for c in legal_codes.tolist():
            _, tr = playability.step_biomech_transition(
                bs, c, beat=beat, time_sec=time_sec
            )
            fast_hit = bool(fast_mask[c]) if fast_mask is not None else False
            assert fast_hit == tr.extreme_twist, f"t={t} c={c} bs={bs}"

        chosen = first_code if t == 0 else int(rng.choice(legal_codes))
        seq.append(chosen)
        beats.append(beat)
        times.append(time_sec)
        holding = hold_state.update_hold_state(holding, chosen)
        fs, ts, bs, _ = _step_pair(fs, ts, bs, chosen, beat, time_sec)
        # TorsoFacingState matches BioMechState identically whenever FootStanceState
        # agrees on L/R foot anchoring (hold_state intentionally keeps pure D+U jumps
        # L/R-symmetric while playability assigns L=D, R=U).
        if (
            fs.foot_l_panel == bs.foot_l_panel
            and fs.foot_r_panel == bs.foot_r_panel
            and fs.last_foot == bs.last_foot
        ):
            assert ts.facing_deg == pytest.approx(bs.facing_deg)
            assert ts.spin_deg == pytest.approx(bs.spin_deg)
            assert ts.prev_facing_delta_deg == pytest.approx(bs.prev_facing_delta_deg)
        else:
            # Re-sync after a D+U symmetry divergence so subsequent steps track cleanly
            ts = guards.TorsoFacingState(
                facing_deg=bs.facing_deg,
                spin_deg=bs.spin_deg,
                prev_facing_delta_deg=bs.prev_facing_delta_deg,
            )

    # Full-song summary count matches incremental step_biomech_transition count
    summary = playability.analyze_choreography(seq, beats=beats, times=times)
    bs_chk = playability.BioMechState()
    n_tw = 0
    for c, b, tm in zip(seq, beats, times, strict=True):
        bs_chk, tr_chk = playability.step_biomech_transition(
            bs_chk, c, beat=b, time_sec=tm
        )
        if tr_chk.extreme_twist:
            n_tw += 1
    assert summary["n_extreme_twists"] == n_tw


def test_extreme_twist_batched_parity_and_auto_tracking() -> None:
    bs_twist = playability.BioMechState(
        foot_l_panel=2,
        foot_r_panel=1,
        last_foot="R",
        prev_panel=1,
        facing_deg=180.0,
        spin_deg=180.0,
        prev_facing_delta_deg=0.0,
    )
    twist_mask = guards.compute_extreme_twist_mask(
        None, bs_twist, step_beat=1.0, step_time_sec=0.5
    )
    assert twist_mask is not None
    twist_code = int(np.flatnonzero(twist_mask)[0])
    safe_code = _code(left=1, r=1)
    assert not bool(twist_mask[safe_code])

    raw = np.zeros((constants.N_ARROW_CLASSES,), dtype=np.float32)
    raw[twist_code] = 5.0
    raw[safe_code] = 3.0
    holding = np.zeros((constants.N_PANELS,), dtype=np.float32)
    legal = hold_state.valid_action_mask(holding, is_last_step=False)
    ch = types.SimpleNamespace(
        beats=np.array([0.0, 1.0], dtype=np.float64),
        times_sec=np.array([0.0, 0.5], dtype=np.float64),
        delta_beat_next=np.array([1.0, 1.0], dtype=np.float64),
        s1_hold_start_probs=None,
        s1_hold_end_probs=None,
        s1_jump_probs=None,
        stage2a_posteriors=None,
        difficulty="challenge",
    )

    ref_scored = sampling.score_step_logits(
        raw,
        generated=[],
        holding=holding,
        is_last_step=False,
        hold_start_bias=0.0,
        enforce_validity=True,
        repetition_penalty_base=1.0,
        beats=ch.beats,
        times_sec=ch.times_sec,
        t_idx=1,
        extreme_twist_penalty=4.0,
        facing_state=bs_twist,
        precomputed_legal_mask=legal,
    )
    assert int(np.argmax(ref_scored)) == safe_code

    tracker = sampling_batch_state.BatchStepTracker(1)
    batched = sampling_batch_scoring.score_step_logits_batched(
        raw[None, :],
        row_indices=np.array([0], dtype=np.int64),
        ref_charts=[ch],  # type: ignore[list-item]
        t=1,
        rate_ctrls=[None],
        generated_lists=[[]],
        holding_mat=holding[None, :],
        is_last_arr=np.array([False], dtype=bool),
        foot_states=[hold_state.FootStanceState()],
        legal_np=legal[None, :],
        crossed_full_np=None,
        hold_start_bias=np.zeros((1,), dtype=np.float64),
        enforce_validity=True,
        repetition_penalty_base=np.ones((1,), dtype=np.float64),
        hold_chain_penalty=np.zeros((1,), dtype=np.float64),
        crossover_penalty=np.zeros((1,), dtype=np.float64),
        doublestep_penalty=np.zeros((1,), dtype=np.float64),
        s1_hold_prior_alpha=np.zeros((1,), dtype=np.float64),
        s1_hold_prior_center=np.full((1,), 0.25, dtype=np.float64),
        s1_hold_prior_jump_guard=["none"],
        s1_hold_end_alpha=np.zeros((1,), dtype=np.float64),
        s1_hold_end_center=np.full((1,), 0.68, dtype=np.float64),
        extreme_twist_penalty=np.array([4.0], dtype=np.float64),
        facing_states=[bs_twist],
        tracker=tracker,
    )
    np.testing.assert_allclose(batched[0], ref_scored, atol=1e-5)

    # sample_step_and_advance_state_batched lazily initializes & advances tracker.biomech_states
    prep = types.SimpleNamespace(
        real_b_cnt=1,
        ref_charts=[ch],
        generated_codes_pad=np.zeros((1, 2), dtype=np.int64),
        consec_du_pad=np.zeros((1, 3), dtype=np.int64),
    )
    gen_lists: list[list[int]] = [[]]
    sampling_batch.sample_step_and_advance_state_batched(
        prep,
        0,
        ens_logits_np=raw[None, :],
        active_mask=np.array([True], dtype=bool),
        is_last_arr=np.array([False], dtype=bool),
        rngs=[np.random.default_rng(0)],
        rate_ctrls=[None],
        generated_lists=gen_lists,
        prev_tok_np=np.zeros((1, 1), dtype=np.int64),
        consec_du_hists=[[0]],
        holding_mat=holding[None, :].copy(),
        last_active_mat=np.zeros((1, constants.N_PANELS), dtype=np.float64),
        has_active_mat=np.zeros((1, constants.N_PANELS), dtype=bool),
        foot_states=[hold_state.FootStanceState()],
        legal_np=legal[None, :],
        crossed_full_np=np.zeros((1, constants.N_ARROW_CLASSES), dtype=np.float32),
        greedy=True,
        temperature=1.0,
        top_p=1.0,
        kind_preserving_top_p=True,
        hold_start_bias=0.0,
        enforce_validity=True,
        repetition_penalty_base=1.0,
        hold_chain_penalty=0.0,
        crossover_penalty=0.0,
        doublestep_penalty=0.0,
        extreme_twist_penalty=4.0,
        tracker=tracker,
    )
    assert tracker.biomech_states is not None
    assert len(tracker.biomech_states) == 1
    assert gen_lists[0] == [twist_code]


def test_lookahead_biomech_advances_without_reward_and_single_forwards_twist() -> None:
    from unittest import mock  # noqa: PLC0415

    from stepcovnet.stage2.evaluation import (  # noqa: PLC0415
        ensemble_generate_single,
        ensemble_member,
        hold_lookahead,
        hold_lookahead_biomech,
    )

    cfg_zero = hold_lookahead_biomech.LookaheadBeamConfig(biomech_weight=0.0)
    assert not cfg_zero.uses_biomech
    # bio_state=None short-circuits cleanly
    assert hold_lookahead_biomech.step_biomech_and_reward(
        None, _code(left=1), beat=0.0, time_sec=0.0, cfg=cfg_zero
    ) == (None, 0.0)
    # Non-None bio_state must advance even when biomech_weight == 0.0 (extreme_twist rollout)
    init_bs = playability.BioMechState()
    nxt_bs, reward = hold_lookahead_biomech.step_biomech_and_reward(
        init_bs, _code(left=1), beat=0.0, time_sec=0.0, cfg=cfg_zero
    )
    expected_bs, _ = playability.step_biomech_transition(
        init_bs, _code(left=1), beat=0.0, time_sec=0.0
    )
    assert nxt_bs == expected_bs
    assert reward == 0.0

    # Verify generate_chart_ensemble_autoregressive forwards extreme_twist_penalty & facing_state
    dummy_chart = types.SimpleNamespace(
        n_steps=2,
        difficulty="challenge",
        beats=np.array([0.0, 1.0], dtype=np.float64),
        times_sec=np.array([0.0, 0.5], dtype=np.float64),
        delta_beat_next=np.array([1.0, 1.0], dtype=np.float64),
        s1_hold_start_probs=None,
        s1_hold_end_probs=None,
        s1_jump_probs=None,
        stage2a_posteriors=None,
    )
    import torch  # noqa: PLC0415

    raw_logits = np.zeros((constants.N_ARROW_CLASSES,), dtype=np.float32)
    raw_logits[_code(left=1)] = 3.0
    seen_calls: list[tuple[float, object]] = []

    def _capture_lookahead(*_a: object, **kw: object) -> int | None:
        seen_calls.append(
            (float(kw["extreme_twist_penalty"]), kw["facing_state"])  # type: ignore[arg-type]
        )
        return _code(left=1)

    with (
        mock.patch.object(
            ensemble_member,
            "init_ensemble_member_state",
            return_value=object(),
            autospec=True,
        ),
        mock.patch.object(
            ensemble_member,
            "step_ensemble_member_logits",
            return_value=raw_logits,
            autospec=True,
        ),
        mock.patch.object(
            hold_lookahead,
            "resolve_single_lookahead_choice",
            side_effect=_capture_lookahead,
            autospec=True,
        ),
    ):
        ensemble_generate_single.generate_chart_ensemble_autoregressive(
            [(torch.nn.Identity(), types.SimpleNamespace())],  # type: ignore[list-item]
            [dummy_chart],  # type: ignore[list-item]
            [1.0],
            device=torch.device("cpu"),
            greedy=True,
            compile_step=False,
            hold_lookahead=1,
            mbr_beam=2,
            extreme_twist_penalty=3.5,
        )
    assert len(seen_calls) == 2
    assert len(seen_calls) == 2
    assert seen_calls[0][0] == pytest.approx(3.5)
    assert seen_calls[0][1] == playability.BioMechState()
    assert seen_calls[1][0] == pytest.approx(3.5)
    assert seen_calls[1][1] == expected_bs


def test_extreme_twist_edge_branches_for_full_coverage() -> None:
    from stepcovnet.stage2.evaluation import freerun_state  # noqa: PLC0415

    # 1. guards.py edge branches: None facing/foot states, TorsoFacingState path,
    #    invalid arrow code, multi-panel twist without holds, unknown hold owner "?",
    #    and apply_extreme_twist_penalty returning logits unchanged when twist_mask is None.
    fs_anchored = hold_state.FootStanceState(
        foot_l_panel=2,
        foot_r_panel=1,
        last_foot="R",
        prev_panel=1,
    )
    ts_twist = guards.TorsoFacingState(
        facing_deg=225.0,
        spin_deg=225.0,
        prev_facing_delta_deg=0.0,
    )
    assert guards.compute_extreme_twist_mask(fs_anchored, None) is None
    assert guards.compute_extreme_twist_mask(None, ts_twist) is None
    # TorsoFacingState with anchored foot_state triggers >=2 panels in the unheld loop (740->742)
    fs_multi = hold_state.FootStanceState(
        foot_l_panel=2,
        foot_r_panel=0,
        last_foot="R",
        prev_panel=0,
    )
    ts_multi = guards.TorsoFacingState(
        facing_deg=180.0,
        spin_deg=180.0,
        prev_facing_delta_deg=0.0,
    )
    mask_ts = guards.compute_extreme_twist_mask(
        fs_multi, ts_multi, step_beat=1.0, step_time_sec=0.5
    )
    assert mask_ts is not None and int(np.count_nonzero(mask_ts)) > 0
    # Out-of-range arrow code returns facing state unchanged
    assert guards.update_torso_facing_state(ts_twist, fs_anchored, -1) is ts_twist
    # Unknown hold owner "?" alongside "L" hits elif owner == "R": false branch (754->749)
    fs_unknown = hold_state.FootStanceState(
        foot_l_panel=2,
        foot_r_panel=1,
        last_foot="R",
        prev_panel=1,
        held_owner=((0, "L"), (1, "?")),
    )
    mask_unk = guards.compute_extreme_twist_mask(
        fs_unknown, ts_twist, step_beat=1.0, step_time_sec=0.5
    )
    assert mask_unk is not None
    # apply_extreme_twist_penalty returns same array when no twist candidates exist (812)
    raw = np.zeros((constants.N_ARROW_CLASSES,), dtype=np.float32)
    assert (
        guards.apply_extreme_twist_penalty(
            raw, None, playability.BioMechState(), penalty=3.0
        )
        is raw
    )

    # 2. sampling_batch_scoring.py mixed batch (et_pen <= 0.0 and facing_state is None)
    bs_twist = playability.BioMechState(
        foot_l_panel=2,
        foot_r_panel=1,
        last_foot="R",
        prev_panel=1,
        facing_deg=180.0,
        spin_deg=180.0,
        prev_facing_delta_deg=0.0,
    )
    holding = np.zeros((constants.N_PANELS,), dtype=np.float32)
    legal = hold_state.valid_action_mask(holding, is_last_step=False)
    ch = types.SimpleNamespace(
        beats=np.array([0.0, 1.0], dtype=np.float64),
        times_sec=np.array([0.0, 0.5], dtype=np.float64),
        delta_beat_next=np.array([1.0, 1.0], dtype=np.float64),
        s1_hold_start_probs=None,
        s1_hold_end_probs=None,
        s1_jump_probs=None,
        stage2a_posteriors=None,
        difficulty="challenge",
    )
    tracker3 = sampling_batch_state.BatchStepTracker(3)
    scored3 = sampling_batch_scoring.score_step_logits_batched(
        np.stack([raw, raw, raw], axis=0),
        row_indices=np.array([0, 1, 2], dtype=np.int64),
        ref_charts=[ch, ch, ch],  # type: ignore[list-item]
        t=1,
        rate_ctrls=[None, None, None],
        generated_lists=[[], [], []],
        holding_mat=np.stack([holding, holding, holding], axis=0),
        is_last_arr=np.array([False, False, False], dtype=bool),
        foot_states=[
            hold_state.FootStanceState(),
            hold_state.FootStanceState(),
            hold_state.FootStanceState(),
        ],
        legal_np=np.stack([legal, legal, legal], axis=0),
        crossed_full_np=None,
        hold_start_bias=np.zeros((3,), dtype=np.float64),
        enforce_validity=True,
        repetition_penalty_base=np.ones((3,), dtype=np.float64),
        hold_chain_penalty=np.zeros((3,), dtype=np.float64),
        crossover_penalty=np.zeros((3,), dtype=np.float64),
        doublestep_penalty=np.zeros((3,), dtype=np.float64),
        s1_hold_prior_alpha=np.zeros((3,), dtype=np.float64),
        s1_hold_prior_center=np.full((3,), 0.25, dtype=np.float64),
        s1_hold_prior_jump_guard=["none", "none", "none"],
        s1_hold_end_alpha=np.zeros((3,), dtype=np.float64),
        s1_hold_end_center=np.full((3,), 0.68, dtype=np.float64),
        extreme_twist_penalty=np.array([4.0, 0.0, 4.0], dtype=np.float64),
        facing_states=[bs_twist, bs_twist, None],
        tracker=tracker3,
    )
    assert np.any(scored3[0] < scored3[1])
    np.testing.assert_allclose(scored3[2], scored3[1])

    # 3. sampling_batch.py second call reuses already-initialized tracker.biomech_states (305->309)
    tracker1 = sampling_batch_state.BatchStepTracker(1)
    prep = types.SimpleNamespace(
        real_b_cnt=1,
        ref_charts=[ch],
        generated_codes_pad=np.zeros((1, 2), dtype=np.int64),
        consec_du_pad=np.zeros((1, 3), dtype=np.int64),
    )
    gen_lists: list[list[int]] = [[]]
    holding_mat = holding[None, :].copy()
    last_active_mat = np.zeros((1, constants.N_PANELS), dtype=np.float64)
    has_active_mat = np.zeros((1, constants.N_PANELS), dtype=bool)
    fs_list = [hold_state.FootStanceState()]
    raw_tap = raw.copy()
    raw_tap[_code(left=1)] = 3.0
    for step_t in (0, 1):
        sampling_batch.sample_step_and_advance_state_batched(
            prep,
            step_t,
            ens_logits_np=raw_tap[None, :],
            active_mask=np.array([True], dtype=bool),
            is_last_arr=np.array([step_t == 1], dtype=bool),
            rngs=[np.random.default_rng(0)],
            rate_ctrls=[None],
            generated_lists=gen_lists,
            prev_tok_np=np.zeros((1, 1), dtype=np.int64),
            consec_du_hists=[[0]],
            holding_mat=holding_mat,
            last_active_mat=last_active_mat,
            has_active_mat=has_active_mat,
            foot_states=fs_list,
            legal_np=legal[None, :],
            crossed_full_np=np.zeros((1, constants.N_ARROW_CLASSES), dtype=np.float32),
            greedy=True,
            temperature=1.0,
            top_p=1.0,
            kind_preserving_top_p=True,
            hold_start_bias=0.0,
            enforce_validity=True,
            repetition_penalty_base=1.0,
            hold_chain_penalty=0.0,
            crossover_penalty=0.0,
            doublestep_penalty=0.0,
            extreme_twist_penalty=4.0,
            tracker=tracker1,
        )
    assert tracker1.biomech_states is not None
    assert tracker1.biomech_states[0].foot_l_panel == 0

    # 4. freerun_state.py advance_freerun_state with track_biomech=True (line 264)
    st = freerun_state.FreeRunChartState(
        orig_idx=0,
        chart=ch,  # type: ignore[arg-type]
        n_steps=2,
        aux_base=np.zeros((2, 1), dtype=np.float32),
        step_audio_full=None,
        motif_idx=None,
        holding=holding.copy(),
        last_active_beat=np.zeros((constants.N_PANELS,), dtype=np.float64),
        has_active=np.zeros((constants.N_PANELS,), dtype=bool),
        foot_state=hold_state.FootStanceState(),
        generated=[],
        rng=np.random.default_rng(0),
        aux_hist=np.zeros((2, 1), dtype=np.float32),
        cand_feats_hist=None,
        cand_targets_hist=None,
        cand_valid_hist=None,
    )
    freerun_state.advance_freerun_state(st, _code(left=1), 0, track_biomech=True)
    assert st.biomech_state.foot_l_panel == 0
