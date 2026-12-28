from __future__ import annotations

import types

import numpy as np
import pytest

from stepcovnet.e2e_eval import eval_cli, eval_cli_helpers
from stepcovnet.e2e_eval import types as e2e_types
from stepcovnet.generator import cli as generator_cli
from stepcovnet.stage2 import constants, hold_state
from stepcovnet.stage2.evaluation import sampling, sampling_batch_scoring
from stepcovnet.stage2.evaluation.sampling import guards, rate_control


def _build_k4_perm_tables() -> list[np.ndarray]:
    """Return 256-class index permutations for Klein-4 symmetries (id, LR, DU, rot180)."""
    digits = constants.ARROW_TO_DIGITS  # (256, 4) in [L, D, U, R]
    perms = ((0, 1, 2, 3), (3, 1, 2, 0), (0, 2, 1, 3), (3, 2, 1, 0))
    lookup = {tuple(int(v) for v in digits[c]): c for c in range(digits.shape[0])}
    tables: list[np.ndarray] = []
    for p in perms:
        idx = np.array(
            [
                lookup[
                    (
                        int(digits[c, p[0]]),
                        int(digits[c, p[1]]),
                        int(digits[c, p[2]]),
                        int(digits[c, p[3]]),
                    )
                ]
                for c in range(digits.shape[0])
            ],
            dtype=np.int64,
        )
        tables.append(idx)
    return tables


def test_rate_control_bands_scope_and_validation() -> None:
    assert rate_control.validate_rate_control_bands("v4") == "v4"
    with rate_control.rate_control_bands_scope("cp0"):
        spec = rate_control.resolve_pad_rate_control_spec("hard")
        assert isinstance(spec, tuple) and len(spec) == 3


def test_stream_jump_damping_validation_and_scope() -> None:
    assert rate_control.get_active_stream_jump_damping() == (
        0.0,
        rate_control.DEFAULT_STREAM_JUMP_DT_SEC,
    )
    assert rate_control.validate_stream_jump_damping(0.0) == 0.0
    assert rate_control.validate_stream_jump_damping(1.0) == 1.0
    for bad in (-0.1, 1.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="stream_jump_damping"):
            rate_control.validate_stream_jump_damping(bad)

    with (
        pytest.raises(ValueError, match="fast_dt_sec"),
        rate_control.stream_jump_damping_scope(0.5, fast_dt_sec=0.0),
    ):
        pass

    for bad_gap in (0.0, -0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="min_jump_gap_sec"):
            sampling.NoteKindRateController(
                hold_min=0.02,
                hold_max=0.10,
                jump_min=0.04,
                jump_max=0.08,
                min_jump_gap_sec=bad_gap,
            )

    with rate_control.stream_jump_damping_scope(0.75, fast_dt_sec=0.16):
        assert rate_control.get_active_stream_jump_damping() == (0.75, 0.16)
    assert rate_control.get_active_stream_jump_damping() == (
        0.0,
        rate_control.DEFAULT_STREAM_JUMP_DT_SEC,
    )


def test_resolve_stream_jump_min_targets_interior_stream_and_edge_cases() -> None:
    dts = [0.15, 0.15, 0.15, 0.30, 0.15, 0.15, 0.15, 0.15, 0.30]
    times = np.concatenate([[0.0], np.cumsum(dts)])

    assert rate_control.resolve_stream_jump_min(0.04, times, strength=0.0) == 0.04
    assert rate_control.resolve_stream_jump_min(
        0.04, times, fast_dt_sec=0.18, strength=1.0
    ) == pytest.approx(0.04 * 0.5)
    assert rate_control.resolve_stream_jump_min(
        0.04, times, fast_dt_sec=0.18, strength=0.5
    ) == pytest.approx(0.04 * (0.5 + 0.5 * 0.5))

    # Pure gallop chart (alternating 0.12s / 0.35s): 0 interior stream steps -> unchanged
    gallop_times = np.concatenate([[0.0], np.cumsum([0.12, 0.35] * 6)])
    assert rate_control.resolve_stream_jump_min(
        0.04, gallop_times, fast_dt_sec=0.18, strength=1.0
    ) == pytest.approx(0.04)

    # Edge cases: None, short (<3), NaN/inf, and duplicate/non-monotonic timestamps (dt <= 0)
    assert rate_control.resolve_stream_jump_min(0.04, None, strength=1.0) == 0.04
    assert rate_control.resolve_stream_jump_min(
        0.04, np.array([0.0, 0.10]), strength=1.0
    ) == pytest.approx(0.04)
    assert rate_control.resolve_stream_jump_min(
        0.04, np.array([0.0, float("nan"), 0.1, float("inf")]), strength=1.0
    ) == pytest.approx(0.04)
    # Duplicate (dt=0) and decreasing (dt<0) intervals must NOT count as interior stream
    assert rate_control.resolve_stream_jump_min(
        0.04, np.array([0.0, 0.1, 0.1, 0.2, 0.3]), fast_dt_sec=0.18, strength=1.0
    ) == pytest.approx(0.04 * (4.0 / 5.0))
    assert rate_control.resolve_stream_jump_min(
        0.04, np.array([0.5, 0.4, 0.3, 0.2, 0.1]), fast_dt_sec=0.18, strength=1.0
    ) == pytest.approx(0.04)


def test_stream_jump_damping_parity_boundaries_partial_strength_and_k4() -> None:
    dts = [0.15, 0.15, 0.15, 0.15, 0.40, 0.15, 0.15, 0.15, 0.15]
    times = np.concatenate([[0.0], np.cumsum(dts)])
    beats = np.arange(times.size, dtype=np.float64) * 0.5
    delta_beat_next = np.full(times.size, 0.5, dtype=np.float64)
    dummy_chart = types.SimpleNamespace(
        delta_beat_next=delta_beat_next,
        s1_hold_start_probs=None,
        beats=beats,
        times_sec=times,
    )

    rng = np.random.default_rng(7)
    base_logits = rng.normal(scale=0.5, size=(constants.N_ARROW_CLASSES,)).astype(
        np.float32
    )
    holding = np.zeros((constants.N_PANELS,), dtype=np.float32)

    def _run_pair(
        strength: float, n_jumps: int, t_step: int
    ) -> tuple[np.ndarray, np.ndarray]:
        with rate_control.stream_jump_damping_scope(strength, fast_dt_sec=0.18):
            rc_s = sampling.NoteKindRateController.for_difficulty(
                "challenge", times_sec=times
            )
            rc_b = sampling.NoteKindRateController.for_difficulty(
                "challenge", times_sec=times
            )
        for rc in (rc_s, rc_b):
            rc.steps = 100
            rc.n_jumps = n_jumps
            rc.n_holds = 10
        out_s = rc_s.apply(
            base_logits,
            holding=holding,
            delta_beat_next=0.5,
            step_beat=float(beats[t_step]),
            step_time_sec=float(times[t_step]),
            dt_prev_sec=(
                float(times[t_step] - times[t_step - 1]) if t_step > 0 else None
            ),
            dt_next_sec=(
                float(times[t_step + 1] - times[t_step])
                if t_step + 1 < times.size
                else None
            ),
        )
        logits_v = base_logits[None, :].copy()
        sampling_batch_scoring._apply_rate_controllers_batched(
            logits_v,
            row_indices=np.array([0], dtype=np.int64),
            ref_charts=[dummy_chart],  # type: ignore[list-item]
            t=t_step,
            rate_ctrls=[rc_b],
            holding_mat=holding[None, :],
            foot_states=[hold_state.FootStanceState()],
            legal_np=np.ones((1, constants.N_ARROW_CLASSES), dtype=bool),
            crossed_full_np=None,
            hold_bits=np.array([0], dtype=np.int64),
            enforce_validity=True,
        )
        return out_s, logits_v[0]

    # Single vs batched parity across strength in {0.0, 0.5, 1.0} and all regimes
    # (t=0 boundary, t=2 interior, t=4 gallop, t=5 entry, t=9 end boundary)
    for strength in (0.0, 0.5, 1.0):
        for t_step in (0, 2, 4, 5, times.size - 1):
            out_s, out_b = _run_pair(strength, n_jumps=0, t_step=t_step)
            np.testing.assert_allclose(out_b, out_s, rtol=0.0, atol=1e-6)

    # Interior step (t=2): strength=1.0 -> zero boost; strength=0.5 -> half of undamped boost.
    # Only 2-foot pure jumps are boosted; 3/4-panel hands (e.g. 1110=84, 1111=85) stay 0.
    two_foot_pure = hold_state.two_foot_pure_jump_mask(0)
    hand_pure = guards._PURE_JUMP_CLASS & (~two_foot_pure)
    out_d0, _ = _run_pair(0.0, n_jumps=0, t_step=2)
    out_d05, _ = _run_pair(0.5, n_jumps=0, t_step=2)
    out_d1, _ = _run_pair(1.0, n_jumps=0, t_step=2)
    jump_delta_d1 = out_d1[two_foot_pure] - base_logits[two_foot_pure]
    jump_delta_d05 = out_d05[two_foot_pure] - base_logits[two_foot_pure]
    jump_delta_d0 = out_d0[two_foot_pure] - base_logits[two_foot_pure]
    np.testing.assert_allclose(jump_delta_d1, 0.0, atol=1e-6)
    assert float(jump_delta_d05.min()) > 0.0
    assert float(jump_delta_d05.max()) < float(jump_delta_d0.min())
    np.testing.assert_allclose(
        out_d0[hand_pure] - base_logits[hand_pure], 0.0, atol=1e-6
    )
    np.testing.assert_allclose(
        out_d05[hand_pure] - base_logits[hand_pure], 0.0, atol=1e-6
    )

    # Gallop landing (t=4), stream entry (t=5), and boundaries (t=0, n-1) retain boost
    for t_edge in (0, 4, 5, times.size - 1):
        out_edge, _ = _run_pair(1.0, n_jumps=0, t_step=t_edge)
        edge_delta = out_edge[two_foot_pure] - base_logits[two_foot_pure]
        assert float(edge_delta.min()) > 0.0

    # Upper-bound suppression (negative j_delta) is exactly invariant across damping & batched
    cap_d0_s, cap_d0_b = _run_pair(0.0, n_jumps=50, t_step=2)
    cap_d1_s, cap_d1_b = _run_pair(1.0, n_jumps=50, t_step=2)
    np.testing.assert_allclose(cap_d1_s, cap_d0_s, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(cap_d1_b, cap_d0_b, rtol=0.0, atol=1e-6)
    assert float((cap_d1_s - base_logits)[two_foot_pure].max()) < 0.0
    np.testing.assert_allclose((cap_d1_s - base_logits)[hand_pure], 0.0, atol=1e-6)

    # Active hold on L (bits=1): jump-during-hold 0110 (code 20) gets 0 boost,
    # whereas releasing L + jumping DU (3110 = code 212) gets boost (scalar == batched).
    held_l = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    rc_hs = sampling.NoteKindRateController.for_difficulty("challenge", times_sec=times)
    rc_hb = sampling.NoteKindRateController.for_difficulty("challenge", times_sec=times)
    for rc_obj in (rc_hs, rc_hb):
        rc_obj.steps = 100
        rc_obj.n_jumps = 0
        rc_obj.n_holds = 10
    out_hs = rc_hs.apply(
        base_logits,
        holding=held_l,
        delta_beat_next=0.5,
        step_beat=0.0,
        step_time_sec=0.0,
    )
    lv_hb = base_logits[None, :].copy()
    sampling_batch_scoring._apply_rate_controllers_batched(
        lv_hb,
        row_indices=np.array([0], dtype=np.int64),
        ref_charts=[dummy_chart],  # type: ignore[list-item]
        t=0,
        rate_ctrls=[rc_hb],
        holding_mat=held_l[None, :],
        foot_states=[hold_state.FootStanceState()],
        legal_np=hold_state.valid_action_mask(held_l, is_last_step=False)[None, :],
        crossed_full_np=None,
        hold_bits=np.array([1], dtype=np.int64),
        enforce_validity=True,
    )
    np.testing.assert_allclose(lv_hb[0], out_hs, rtol=0.0, atol=1e-6)
    assert float(out_hs[20] - base_logits[20]) == pytest.approx(0.0, abs=1e-6)
    assert float(out_hs[212] - base_logits[212]) > 0.0

    # Illegal jump mass (e.g. orphan-3 jump 1103=83 with 0 holds, or tap-on-held-L
    # jump 1100=80 with L held) must NOT clear min_raw_jump_prob or receive j_delta!
    orphan_logits = np.full((256,), -20.0, dtype=np.float32)
    orphan_logits[64] = 5.0  # single tap L
    orphan_logits[83] = 5.0  # orphan-3 jump 1103 (illegal when hold_bits=0)
    rc_orph_s = sampling.NoteKindRateController.for_difficulty(
        "challenge", times_sec=times
    )
    rc_orph_b = sampling.NoteKindRateController.for_difficulty(
        "challenge", times_sec=times
    )
    for rc_obj in (rc_orph_s, rc_orph_b):
        rc_obj.steps = 100
        rc_obj.n_jumps = 0
        rc_obj.n_holds = 10
    out_orph_s = rc_orph_s.apply(orphan_logits, holding=holding, delta_beat_next=0.5)
    lv_orph_b = orphan_logits[None, :].copy()
    sampling_batch_scoring._apply_rate_controllers_batched(
        lv_orph_b,
        row_indices=np.array([0], dtype=np.int64),
        ref_charts=[dummy_chart],  # type: ignore[list-item]
        t=0,
        rate_ctrls=[rc_orph_b],
        holding_mat=holding[None, :],
        foot_states=[hold_state.FootStanceState()],
        legal_np=hold_state.valid_action_mask(holding, is_last_step=False)[None, :],
        crossed_full_np=None,
        hold_bits=np.array([0], dtype=np.int64),
        enforce_validity=True,
    )
    np.testing.assert_allclose(out_orph_s, orphan_logits, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(lv_orph_b[0], orphan_logits, rtol=0.0, atol=1e-6)

    # Negative j_delta (upper-bound suppression) parity when L is held (bits=1):
    # suppresses legal release+jump 3110 (212), leaves illegal 0110 (20) & 1100 (80) untouched.
    rc_neg_s = sampling.NoteKindRateController.for_difficulty(
        "challenge", times_sec=times
    )
    rc_neg_b = sampling.NoteKindRateController.for_difficulty(
        "challenge", times_sec=times
    )
    for rc_obj in (rc_neg_s, rc_neg_b):
        rc_obj.steps = 100
        rc_obj.n_jumps = 50
        rc_obj.n_holds = 10
    out_neg_s = rc_neg_s.apply(base_logits, holding=held_l, delta_beat_next=0.5)
    lv_neg_b = base_logits[None, :].copy()
    sampling_batch_scoring._apply_rate_controllers_batched(
        lv_neg_b,
        row_indices=np.array([0], dtype=np.int64),
        ref_charts=[dummy_chart],  # type: ignore[list-item]
        t=0,
        rate_ctrls=[rc_neg_b],
        holding_mat=held_l[None, :],
        foot_states=[hold_state.FootStanceState()],
        legal_np=hold_state.valid_action_mask(held_l, is_last_step=False)[None, :],
        crossed_full_np=None,
        hold_bits=np.array([1], dtype=np.int64),
        enforce_validity=True,
    )
    np.testing.assert_allclose(lv_neg_b[0], out_neg_s, rtol=0.0, atol=1e-6)
    assert float(out_neg_s[212] - base_logits[212]) < 0.0
    assert float(out_neg_s[20] - base_logits[20]) == pytest.approx(0.0, abs=1e-6)
    assert float(out_neg_s[80] - base_logits[80]) == pytest.approx(0.0, abs=1e-6)

    # Exact Klein-4 equivariance under stream_jump_damping=0.5
    with rate_control.stream_jump_damping_scope(0.5, fast_dt_sec=0.18):
        rc_k4 = sampling.NoteKindRateController.for_difficulty(
            "challenge", times_sec=times
        )
    rc_k4.steps = 100
    rc_k4.n_jumps = 0
    rc_k4.n_holds = 10
    ref_out = rc_k4.apply(
        base_logits,
        holding=holding,
        delta_beat_next=0.5,
        dt_prev_sec=0.15,
        dt_next_sec=0.15,
    )
    for perm in _build_k4_perm_tables():
        perm_out = rc_k4.apply(
            base_logits[perm],
            holding=holding,
            delta_beat_next=0.5,
            dt_prev_sec=0.15,
            dt_next_sec=0.15,
        )
        np.testing.assert_allclose(perm_out, ref_out[perm], rtol=0.0, atol=1e-6)


def test_cli_and_e2e_decoding_config_wire_stream_jump_damping() -> None:
    gen_args = generator_cli.PARSER.parse_args(
        ["--audio_path", "a.ogg", "--selection_stream_jump_damping", "0.5"]
    )
    assert gen_args.selection_stream_jump_damping == pytest.approx(0.5)

    e2e_parser = eval_cli.build_parser()
    e2e_args = e2e_parser.parse_args(
        [
            "--training_index_paths",
            "idx.json",
            "--selection_stream_jump_damping",
            "0.5",
        ]
    )
    assert e2e_args.selection_stream_jump_damping == pytest.approx(0.5)
    cfg = e2e_types.E2eDecodingConfig(selection_stream_jump_damping=0.5)
    assert cfg.selection_stream_jump_damping == pytest.approx(0.5)

    with pytest.raises(ValueError, match="stream_jump_damping"):
        eval_cli_helpers.validate_decoding_knobs(
            alpha=0.0,
            center=0.5,
            nk_temp=1.0,
            slot_gate=0.0,
            slot_gate_width=0.15,
            rate_control_bands="v4",
            stream_jump_damping=1.5,
        )


def test_rate_control_remaining_validation_and_edge_branches() -> None:
    with pytest.raises(ValueError, match="fast_dt_sec"):
        rate_control.resolve_stream_jump_min(
            0.04, np.array([0.0, 0.2, 0.4]), fast_dt_sec=0.0, strength=0.5
        )
    assert rate_control.get_s1_hold_prob_at_step(np.array([0.2, 0.4]), 5) is None
    with pytest.raises(ValueError, match="fast_stream_dt_sec"):
        rate_control.NoteKindRateController.for_difficulty(
            "hard", fast_stream_dt_sec=-1.0
        )
    rc = rate_control.NoteKindRateController(
        hold_min=0.05,
        hold_max=0.2,
        jump_min=0.05,
        jump_max=0.2,
        prior_steps=0.0,
        crossover_deadband=0.2,
    )
    assert rc._crossover_deadband_delta() == 0.0
    logits = np.zeros(256, dtype=np.float32)
    rc.steps = 100
    rc.n_holds = 0
    rc.n_jumps = 0
    # h_delta > 0 and j_delta > 0 with _compute_raw_probs returning None
    out_mask = rc.apply(
        np.full(256, -1e9, dtype=np.float32),
        holding=np.zeros(4, dtype=np.float32),
        delta_beat_next=1.0,
    )
    assert out_mask.shape == (256,)
    assert logits.shape == (256,)
    # h_delta > 0 and j_delta > 0 suppressed by min_raw_hold_prob / min_raw_jump_prob (lines 521, 527)
    rc_mr = rate_control.NoteKindRateController(
        hold_min=0.2,
        hold_max=0.3,
        jump_min=0.2,
        jump_max=0.3,
        prior_steps=0.0,
        min_raw_hold_prob=0.99,
        min_raw_jump_prob=0.99,
        crossover_deadband=0.2,
    )
    rc_mr.steps = 100
    rc_mr.n_holds = 0
    rc_mr.n_jumps = 0
    tap_only = np.full(256, -1e9, dtype=np.float32)
    tap_only[64] = 5.0
    assert (
        rc_mr.apply(
            tap_only,
            holding=np.zeros(4, dtype=np.float32),
            delta_beat_next=1.0,
        )
        is tap_only
    )
    # _crossover_deadband_delta with denom == 0 (line 441)
    rc_zero = rate_control.NoteKindRateController(
        hold_min=0.0,
        hold_max=1.0,
        jump_min=0.0,
        jump_max=1.0,
        prior_steps=0.0,
        crossover_min=0.1,
        crossover_deadband=0.2,
    )
    assert rc_zero._crossover_deadband_delta() == 0.0


def test_s2a_adaptive_bands_adapt_up_down_clamp_and_fallback() -> None:
    from stepcovnet.stage2.evaluation import ensemble_step  # noqa: PLC0415

    assert "s2a_adaptive" in rate_control.VALID_RATE_CONTROL_BANDS
    assert rate_control.validate_rate_control_bands("S2A_ADAPTIVE") == "s2a_adaptive"

    cp0_hi2_h, cp0_hi2_j = rate_control.CP0_HIHOLD2_PAD_NOTE_KIND_BANDS["challenge"]

    # Fallback cleanly to cp0_hihold2 when Stage-2A posteriors are missing or invalid
    for bad_post in (
        None,
        np.zeros((0, 4), dtype=np.float32),
        np.zeros((4, 2), dtype=np.float32),
        np.full((4, 5), np.nan, dtype=np.float32),
    ):
        h_fb, j_fb, _ = rate_control.resolve_pad_rate_control_spec(
            "challenge", bands="s2a_adaptive", stage2a_posteriors=bad_post
        )
        assert h_fb == cp0_hi2_h
        assert j_fb == cp0_hi2_j

    # Hold-heavy chart (p_hs=0.25, p_jump=0.10) adapts hold_min/max UP and jump UP
    p_hold_heavy = np.array([0.55, 0.10, 0.25, 0.10], dtype=np.float64)
    post_hold_heavy = np.tile(np.log(p_hold_heavy), (12, 1)).astype(np.float32)
    h_hh, j_hh, _ = rate_control.resolve_pad_rate_control_spec(
        "challenge", bands="s2a_adaptive", stage2a_posteriors=post_hold_heavy
    )
    assert h_hh[0] > cp0_hi2_h[0] + 0.15
    assert h_hh[0] == pytest.approx(0.25 - rate_control.S2A_ADAPTIVE_HOLD_MARGIN)
    assert h_hh[1] == pytest.approx(0.25 + rate_control.S2A_ADAPTIVE_HOLD_MARGIN)
    assert j_hh[0] == pytest.approx(0.10 - rate_control.S2A_ADAPTIVE_JUMP_MARGIN)
    assert j_hh[1] == pytest.approx(0.10 + rate_control.S2A_ADAPTIVE_JUMP_MARGIN)

    # Tap-heavy chart (p_hs=0.005, p_jump=0.005) adapts hold_max & jump_max DOWN
    p_tap_heavy = np.array([0.985, 0.005, 0.005, 0.005], dtype=np.float64)
    post_tap_heavy = np.concatenate(
        [np.tile(np.log(p_tap_heavy), (12, 1)), np.zeros((12, 1))], axis=1
    ).astype(np.float32)
    h_th, j_th, _ = rate_control.resolve_pad_rate_control_spec(
        "challenge", bands="s2a_adaptive", stage2a_posteriors=post_tap_heavy
    )
    assert h_th[1] < cp0_hi2_h[1]
    assert h_th[1] < h_hh[0]
    assert j_th[1] < j_hh[0]
    (h_floor, h_ceil), (j_floor, j_ceil) = rate_control.S2A_ADAPTIVE_HUMAN_BOUNDS[
        "challenge"
    ]
    assert h_floor <= h_th[0] < h_th[1] <= h_ceil
    assert j_floor <= j_th[0] < j_th[1] <= j_ceil

    # Extreme predictions clamp safely inside human bounds
    p_extreme = np.array([0.05, 0.45, 0.45, 0.05], dtype=np.float64)
    post_extreme = np.tile(np.log(p_extreme), (8, 1)).astype(np.float32)
    with rate_control.rate_control_bands_scope("s2a_adaptive"):
        rc_ext = sampling.NoteKindRateController.for_difficulty(
            "challenge", stage2a_posteriors=post_extreme
        )
    assert rc_ext.hold_max <= h_ceil
    assert rc_ext.jump_max <= j_ceil

    # ensemble_step.init_batched_rate_controllers honors per-row rate_control_bands
    ch_hh = types.SimpleNamespace(
        difficulty="challenge",
        s1_hold_start_probs=None,
        times_sec=np.linspace(0.0, 5.0, 12),
        stage2a_posteriors=post_hold_heavy,
    )
    ch_th = types.SimpleNamespace(
        difficulty="challenge",
        s1_hold_start_probs=None,
        times_sec=np.linspace(0.0, 5.0, 12),
        stage2a_posteriors=post_tap_heavy,
    )
    prep_stub = types.SimpleNamespace(ref_charts=[ch_hh, ch_th], real_b_cnt=2)
    ctrls = ensemble_step.init_batched_rate_controllers(
        prep_stub,  # type: ignore[arg-type]
        row_decoding=[
            {"rate_control_bands": "s2a_adaptive", "note_kind_rate_control": True},
            {"rate_control_bands": "s2a_adaptive", "note_kind_rate_control": True},
        ],
        note_kind_rate_control=True,
        greedy=False,
        cd_default=0.0,
        s1_rc_default=0.0,
        s1_rc_gate_default=0.0,
    )
    assert ctrls[0] is not None and ctrls[1] is not None
    assert ctrls[0].hold_min > ctrls[1].hold_max
