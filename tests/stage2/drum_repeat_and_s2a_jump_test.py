from __future__ import annotations

import json
import pathlib
import types

import numpy as np
import pytest

from stepcovnet import beat_tracking, e2e_eval
from stepcovnet.e2e_eval import eval_cli_helpers
from stepcovnet.generator import (
    kind_planner_runtime,
    pipeline,
    presets,
    selection_audio,
)
from stepcovnet.stage2 import config, constants, hold_state, kind_planner
from stepcovnet.stage2.datasets import chart as chart_mod
from stepcovnet.stage2.evaluation import sampling, sampling_batch, sampling_batch_state
from stepcovnet.stage2.evaluation.sampling import s1_priors


def _make_drum_chart(
    n_steps: int = 10,
    *,
    dt_sec: float = 0.25,
    identical_drums: bool = True,
    difficulty: str = "challenge",
    s2a_jump_prob: float | None = None,
) -> chart_mod.SelectionChart:
    times = np.arange(n_steps, dtype=np.float64) * dt_sec + 0.50
    beats = np.arange(n_steps, dtype=np.float64) * 0.5 + 1.0
    dprev = np.full(n_steps, 0.5, dtype=np.float32)
    dnext = np.full(n_steps, 0.5, dtype=np.float32)
    dprev[0] = 0.0
    dnext[-1] = 0.0
    n_beats = max(8, int(np.ceil(float(beats[-1]) + 2.0)))
    stems = np.zeros((n_beats, 48, 36), dtype=np.float32)
    for step_i, b_val in enumerate(beats):
        c_slot = int(round(b_val * 48.0))
        for off in range(-2, 4):
            s_idx = c_slot + off
            bi, si = divmod(s_idx, 48)
            if 0 <= bi < n_beats:
                if identical_drums or step_i % 2 == 0:
                    stems[bi, si, 24:30] = 1.0
                else:
                    stems[bi, si, 30:36] = 1.0
    ch = chart_mod.SelectionChart(
        song_key="drum_test",
        difficulty=difficulty,
        meter=10,
        bpm=120.0,
        density=2.0,
        times_sec=times,
        beats=beats,
        arrow_codes=np.full(n_steps, 64, dtype=np.int64),
        delta_beat_prev=dprev,
        delta_beat_next=dnext,
        beat_phase=np.mod(beats, 1.0).astype(np.float32),
        hold_states=np.zeros((n_steps, constants.N_PANELS), dtype=np.float32),
        audio_path="",
        stems48_44k=stems,
        disallow_sibling_stems48=True,
    )
    if s2a_jump_prob is not None:
        pj = float(s2a_jump_prob)
        p_rest = max(1e-5, (1.0 - pj) / 3.0)
        row = np.log(
            np.array([p_rest, max(1e-5, pj), p_rest, p_rest], dtype=np.float32)
        )
        post = np.tile(
            np.concatenate([row, np.array([0.0], dtype=np.float32)]), (n_steps, 1)
        )
        ch.stage2a_posteriors = post
    return ch


def test_drum_repeat_guard_validation_scope_and_mask() -> None:
    assert sampling.validate_drum_repeat_jack_bonus(0.0) == 0.0
    assert sampling.validate_drum_repeat_jack_bonus(1.25) == 1.25
    for bad in (True, False, -0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="drum_repeat_jack_bonus"):
            sampling.validate_drum_repeat_jack_bonus(bad)  # type: ignore[arg-type]

    assert sampling.get_active_drum_repeat_guard().is_active is False
    with sampling.drum_repeat_guard_scope(jack_bonus=0.75) as cfg:
        assert cfg.is_active is True
        assert cfg.jack_bonus == pytest.approx(0.75)
        assert sampling.get_active_drum_repeat_guard() == cfg
    assert sampling.get_active_drum_repeat_guard().is_active is False

    ch_id = _make_drum_chart(n_steps=8, dt_sec=0.25, identical_drums=True)
    ch_var = _make_drum_chart(n_steps=8, dt_sec=0.25, identical_drums=False)
    ch_fast = _make_drum_chart(n_steps=8, dt_sec=0.08, identical_drums=True)
    ch_slow = _make_drum_chart(n_steps=8, dt_sec=0.60, identical_drums=True)

    inactive = sampling.DrumRepeatGuardConfig(enabled=False)
    assert sampling.compute_drum_repeat_mask(ch_id, inactive) is None
    assert (
        sampling.compute_drum_repeat_mask(
            None, sampling.DrumRepeatGuardConfig(enabled=True)
        )
        is None
    )
    assert sampling.is_drum_repeat_step(ch_id, 3, inactive) is False

    active = sampling.DrumRepeatGuardConfig(enabled=True)
    m_id = sampling.compute_drum_repeat_mask(ch_id, active)
    assert m_id is not None
    assert m_id is sampling.compute_drum_repeat_mask(ch_id, active)
    assert bool(m_id[0]) is False
    assert bool(np.all(m_id[2:])) is True
    assert sampling.is_drum_repeat_step(ch_id, 0, active) is False
    assert sampling.is_drum_repeat_step(ch_id, 4, active) is True
    assert sampling.is_drum_repeat_step(ch_id, 99, active) is False

    # Contextvar lookup when cfg=None
    with sampling.drum_repeat_guard_scope(enabled=True):
        assert sampling.is_drum_repeat_step(ch_id, 4) is True

    m_var = sampling.compute_drum_repeat_mask(ch_var, active)
    assert m_var is not None and not bool(np.any(m_var))
    m_fast = sampling.compute_drum_repeat_mask(ch_fast, active)
    assert m_fast is not None and not bool(np.any(m_fast))
    m_slow = sampling.compute_drum_repeat_mask(ch_slow, active)
    assert m_slow is not None and not bool(np.any(m_slow))

    # Non-callable / bad-shape / frozen-object edge cases
    assert sampling.compute_drum_repeat_mask(object(), active) is None
    assert sampling.is_drum_repeat_step(object(), 2, active) is False

    class _SlottedChart:
        __slots__ = ("times_sec",)

        def __init__(self) -> None:
            self.times_sec = np.array([0.0, 0.25, 0.50], dtype=np.float64)

        def get_drum_local_sim_features(self) -> np.ndarray:
            arr = np.zeros((3, constants.DRUM_LOCAL_SIM_DIM), dtype=np.float32)
            arr[1:, 1] = 0.99
            arr[1:, 4] = 1.0
            arr[1:, 5] = 0.8
            return arr

    slotted = _SlottedChart()
    m_slot = sampling.compute_drum_repeat_mask(slotted, active)
    assert m_slot is not None and bool(m_slot[1]) is True

    bad_times_obj = types.SimpleNamespace(
        times_sec=np.array([0.0], dtype=np.float64),
        get_drum_local_sim_features=slotted.get_drum_local_sim_features,
    )
    m_bad_t = sampling.compute_drum_repeat_mask(bad_times_obj, active)
    assert m_bad_t is not None and not bool(np.any(m_bad_t))

    bad_shape_obj = types.SimpleNamespace(
        times_sec=np.array([0.0, 0.25], dtype=np.float64),
        get_drum_local_sim_features=lambda: np.zeros((2, 2), dtype=np.float32),
    )
    m_bad_s = sampling.compute_drum_repeat_mask(bad_shape_obj, active)
    assert m_bad_s is not None and not bool(np.any(m_bad_s))

    assert [sampling.single_tap_code_for_panel(p) for p in range(4)] == [64, 16, 4, 1]
    assert s1_priors.two_foot_jump_mask(0).shape == (256,)
    for bad_bits in (-1, 16):
        with pytest.raises(ValueError, match="hold_bits"):
            s1_priors.two_foot_jump_mask(bad_bits)


def test_repetition_penalty_exempt_code_single_and_batched() -> None:
    raw = np.zeros((256,), dtype=np.float32)
    raw[64] = 3.0
    raw[16] = 2.0
    hist = [64, 64, 64, 64, 64, 64]

    pen_normal = sampling.apply_itgpt_repetition_penalty(raw, hist, base=1.2)
    assert float(pen_normal[64]) < 3.0

    pen_exempt = sampling.apply_itgpt_repetition_penalty(
        raw, hist, base=1.2, exempt_code=64
    )
    assert float(pen_exempt[64]) == pytest.approx(3.0)

    row_norm = raw.copy()
    sampling_batch.apply_rep_penalty_row_inplace(row_norm, hist, base=1.2)
    np.testing.assert_allclose(row_norm, pen_normal, atol=1e-6)

    row_ex = raw.copy()
    sampling_batch.apply_rep_penalty_row_inplace(row_ex, hist, base=1.2, exempt_code=64)
    np.testing.assert_allclose(row_ex, pen_exempt, atol=1e-6)


def test_cp0_hihold2_s2ajmp_bands_and_s2a_jump_logodds() -> None:
    assert (
        sampling.validate_rate_control_bands("cp0_hihold2_s2ajmp")
        == "cp0_hihold2_s2ajmp"
    )
    base_h, base_j = sampling.CP0_HIHOLD2_PAD_NOTE_KIND_BANDS["challenge"]

    # Fallback on None, bad shape, all-NaN
    assert sampling.resolve_s2a_jump_adaptive_bands("challenge", None) == (
        base_h,
        base_j,
    )
    assert sampling.resolve_s2a_jump_adaptive_bands(
        "challenge", np.zeros((0, 5), dtype=np.float32)
    ) == (base_h, base_j)
    assert sampling.resolve_s2a_jump_adaptive_bands(
        "challenge", np.full((4, 5), np.nan, dtype=np.float32)
    ) == (base_h, base_j)

    # Low jump song keeps exact cp0_hihold2 bounds
    ch_low = _make_drum_chart(n_steps=10, s2a_jump_prob=0.02)
    assert sampling.resolve_s2a_jump_adaptive_bands(
        "challenge", ch_low.stage2a_posteriors
    ) == (base_h, base_j)

    # Jump-heavy song widens jump_max up to 0.22 ceiling, keeping hold_band & jump_min exact
    ch_hi = _make_drum_chart(n_steps=10, s2a_jump_prob=0.20)
    h_hi, j_hi = sampling.resolve_s2a_jump_adaptive_bands(
        "challenge", ch_hi.stage2a_posteriors
    )
    assert h_hi == base_h
    assert j_hi[0] == base_j[0]
    assert j_hi[1] == pytest.approx(0.22)

    with sampling.rate_control_bands_scope("cp0_hihold2_s2ajmp"):
        spec_h, spec_j, tap_cap = sampling.resolve_pad_rate_control_spec(
            "challenge", stage2a_posteriors=ch_hi.stage2a_posteriors
        )
        assert spec_h == base_h
        assert spec_j == (base_j[0], pytest.approx(0.22))
        assert tap_cap == 3

    # s2a_jump_logodds validation, scope, delta computation
    assert sampling.validate_s2a_jump_logodds_beta(0.0) == 0.0
    assert sampling.validate_s2a_jump_logodds_beta(0.8) == 0.8
    for bad in (True, False, -0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="s2a_jump_logodds_beta"):
            sampling.validate_s2a_jump_logodds_beta(bad)  # type: ignore[arg-type]

    assert sampling.get_active_s2a_jump_logodds_beta() == 0.0
    with sampling.s2a_jump_logodds_scope(1.0) as active_b:
        assert active_b == 1.0
        assert sampling.get_active_s2a_jump_logodds_beta() == 1.0
    assert sampling.get_active_s2a_jump_logodds_beta() == 0.0

    # Positive-only delta: 0 when prob <= prior, >0 when prob > prior, clamped
    assert sampling.compute_s2a_jump_logodds_delta(None, 0, beta=1.0) == 0.0
    assert (
        sampling.compute_s2a_jump_logodds_delta(ch_hi.stage2a_posteriors, 0, beta=0.0)
        == 0.0
    )
    assert (
        sampling.compute_s2a_jump_logodds_delta(ch_hi.stage2a_posteriors, 99, beta=1.0)
        == 0.0
    )
    assert (
        sampling.compute_s2a_jump_logodds_delta(
            np.zeros((4, 1), dtype=np.float32), 0, beta=1.0
        )
        == 0.0
    )
    assert (
        sampling.compute_s2a_jump_logodds_delta(
            np.full((4, 5), np.nan, dtype=np.float32), 0, beta=1.0
        )
        == 0.0
    )
    assert (
        sampling.compute_s2a_jump_logodds_delta(
            ch_low.stage2a_posteriors, 0, beta=1.0, difficulty="challenge"
        )
        == 0.0
    )
    d_pos = sampling.compute_s2a_jump_logodds_delta(
        ch_hi.stage2a_posteriors, 0, beta=1.0, difficulty="challenge"
    )
    expected_llr = float(
        np.log(0.20)
        - np.log(kind_planner.STAGE2A_TRAIN_KIND_PRIOR_BY_DIFF["challenge"][1])
    )
    assert d_pos == pytest.approx(expected_llr, abs=1e-4)
    # Clamp bound and default prior when difficulty=None
    d_clamped = sampling.compute_s2a_jump_logodds_delta(
        ch_hi.stage2a_posteriors, 0, beta=1.0, clamp=0.5
    )
    assert d_clamped == pytest.approx(0.5)
    d_unclamped = sampling.compute_s2a_jump_logodds_delta(
        ch_hi.stage2a_posteriors, 0, beta=1.0, clamp=0.0
    )
    assert d_unclamped > 0.5


def test_single_vs_batched_parity_for_drum_repeat_and_s2a_jump_logodds() -> None:
    ch0 = _make_drum_chart(
        n_steps=10, dt_sec=0.25, identical_drums=True, s2a_jump_prob=0.25
    )
    ch1 = _make_drum_chart(
        n_steps=10, dt_sec=0.25, identical_drums=False, s2a_jump_prob=0.02
    )
    rng = np.random.default_rng(123)
    raw = rng.normal(0.0, 1.0, size=(2, 256)).astype(np.float32)

    # 5 consecutive left taps (code 64): standard streak_guard soft-penalizes the
    # 6th hit (soft_start=5) and repetition penalty penalizes 64, whereas
    # drum_repeat_guard exempts 64, lifts soft_start to 6 (keeping hard_cap=6 so
    # 7th consecutive hits remain blocked for pad playability), and adds jack_bonus.
    gen0 = [64] * 5
    gen1 = [64] * 5
    t_step = 5
    holding = np.zeros((2, 4), dtype=np.float32)
    is_last = np.array([False, False], dtype=bool)
    legal_np = np.ones((2, 256), dtype=bool)
    sampling_batch_state.fill_valid_action_masks_batched(
        legal_np, holding, active_mask=np.array([True, True]), is_last_arr=is_last
    )
    foot_states = [hold_state.FootStanceState(), hold_state.FootStanceState()]
    tracker = sampling_batch_state.BatchStepTracker(2)

    with (
        sampling.s2a_jump_logodds_scope(0.8),
        sampling.drum_repeat_guard_scope(enabled=True, jack_bonus=1.2),
    ):
        s0 = sampling.score_step_logits(
            raw[0],
            generated=gen0,
            holding=holding[0],
            is_last_step=False,
            hold_start_bias=0.0,
            enforce_validity=True,
            repetition_penalty_base=1.15,
            beats=ch0.beats,
            t_idx=t_step,
            foot_state=foot_states[0],
            times_sec=ch0.times_sec,
            s2a_posteriors=ch0.stage2a_posteriors,
            motif_chart=ch0,
        )
        s1 = sampling.score_step_logits(
            raw[1],
            generated=gen1,
            holding=holding[1],
            is_last_step=False,
            hold_start_bias=0.0,
            enforce_validity=True,
            repetition_penalty_base=1.15,
            beats=ch1.beats,
            t_idx=t_step,
            foot_state=foot_states[1],
            times_sec=ch1.times_sec,
            s2a_posteriors=ch1.stage2a_posteriors,
            motif_chart=ch1,
        )
        batched = sampling_batch.score_step_logits_batched(
            raw,
            row_indices=np.array([0, 1], dtype=np.int64),
            ref_charts=[ch0, ch1],
            t=t_step,
            rate_ctrls=[None, None],
            generated_lists=[gen0, gen1],
            holding_mat=holding,
            is_last_arr=is_last,
            foot_states=foot_states,
            legal_np=legal_np,
            crossed_full_np=None,
            hold_start_bias=np.zeros(2, dtype=np.float64),
            enforce_validity=True,
            repetition_penalty_base=np.array([1.15, 1.15], dtype=np.float64),
            hold_chain_penalty=np.full(2, sampling.DEFAULT_HOLD_CHAIN_PENALTY),
            crossover_penalty=np.zeros(2, dtype=np.float64),
            doublestep_penalty=np.zeros(2, dtype=np.float64),
            s1_hold_prior_alpha=np.zeros(2, dtype=np.float64),
            s1_hold_prior_center=np.full(2, 0.25),
            s1_hold_prior_jump_guard=["none", "none"],
            s1_hold_end_alpha=np.zeros(2, dtype=np.float64),
            s1_hold_end_center=np.full(2, 0.68),
            tracker=tracker,
        )
    np.testing.assert_allclose(batched[0], s0, atol=1e-5)
    np.testing.assert_allclose(batched[1], s1, atol=1e-5)
    # Row 0 (repeated drums) got jack_bonus (+1.2) and NO streak soft penalty on the 6th hit,
    # whereas Row 1 (varied drums) hit both repetition penalty and soft streak penalty on code 64.
    assert float(s0[64]) == pytest.approx(float(raw[0, 64]) + 1.2, abs=1e-5)
    assert float(s1[64]) < float(raw[1, 64]) - 1.5
    # Verify a 7th consecutive hit (sl=6 >= hard_cap=6) stays hard-blocked under default scope.
    with sampling.drum_repeat_guard_scope(enabled=True, jack_bonus=1.2):
        s0_cap = sampling.score_step_logits(
            raw[0],
            generated=[64] * 6,
            holding=holding[0],
            is_last_step=False,
            hold_start_bias=0.0,
            enforce_validity=True,
            repetition_penalty_base=1.15,
            beats=ch0.beats,
            t_idx=6,
            foot_state=foot_states[0],
            times_sec=ch0.times_sec,
            s2a_posteriors=ch0.stage2a_posteriors,
            motif_chart=ch0,
        )
    assert float(s0_cap[64]) < float(raw[0, 64]) - 10.0
    # Row 0 (high s2a jump prob) got positive boost on jump class (65 = L+R) and 0 on holds (128 = 2000).
    assert float(s0[65] - raw[0, 65]) > 0.5
    assert float(s0[128] - raw[0, 128]) == pytest.approx(0.0, abs=1e-5)

    # Also verify explicit per-row overrides (outside any contextvar scope) match single-chart parity.
    tracker2 = sampling_batch_state.BatchStepTracker(2)
    batched_override = sampling_batch.score_step_logits_batched(
        raw,
        row_indices=np.array([0, 1], dtype=np.int64),
        ref_charts=[ch0, ch1],
        t=t_step,
        rate_ctrls=[None, None],
        generated_lists=[gen0, gen1],
        holding_mat=holding,
        is_last_arr=is_last,
        foot_states=foot_states,
        legal_np=legal_np,
        crossed_full_np=None,
        hold_start_bias=np.zeros(2, dtype=np.float64),
        enforce_validity=True,
        repetition_penalty_base=np.array([1.15, 1.15], dtype=np.float64),
        hold_chain_penalty=np.full(2, sampling.DEFAULT_HOLD_CHAIN_PENALTY),
        crossover_penalty=np.zeros(2, dtype=np.float64),
        doublestep_penalty=np.zeros(2, dtype=np.float64),
        s1_hold_prior_alpha=np.zeros(2, dtype=np.float64),
        s1_hold_prior_center=np.full(2, 0.25),
        s1_hold_prior_jump_guard=["none", "none"],
        s1_hold_end_alpha=np.zeros(2, dtype=np.float64),
        s1_hold_end_center=np.full(2, 0.68),
        s2a_jump_logodds_beta=np.array([0.8, 0.0], dtype=np.float64),
        drum_repeat_guard=np.array([True, False], dtype=bool),
        drum_repeat_jack_bonus=np.array([1.2, 0.0], dtype=np.float64),
        tracker=tracker2,
    )
    np.testing.assert_allclose(batched_override[0], s0, atol=1e-5)
    np.testing.assert_allclose(batched_override[1], s1, atol=1e-5)

    # Trailing held panel or non-single-step does NOT receive jack_bonus; raw_logits copy guard hit.
    with sampling.drum_repeat_guard_scope(enabled=True, jack_bonus=1.5):
        s_copy = sampling.score_step_logits(
            raw[0],
            generated=[64],
            holding=np.zeros(4, dtype=np.float32),
            is_last_step=False,
            hold_start_bias=0.0,
            enforce_validity=False,
            repetition_penalty_base=1.0,
            beats=ch0.beats,
            t_idx=2,
            motif_chart=ch0,
        )
        assert float(s_copy[64]) == pytest.approx(float(raw[0, 64]) + 1.5, abs=1e-5)
        s_held = sampling.score_step_logits(
            raw[0],
            generated=[64],
            holding=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            is_last_step=False,
            hold_start_bias=0.0,
            enforce_validity=False,
            repetition_penalty_base=1.0,
            beats=ch0.beats,
            t_idx=2,
            motif_chart=ch0,
        )
        assert float(s_held[64]) == pytest.approx(float(raw[0, 64]), abs=1e-5)
        for non_single_hist in ([65], [-1]):
            s_ns = sampling.score_step_logits(
                raw[0],
                generated=non_single_hist,
                holding=np.zeros(4, dtype=np.float32),
                is_last_step=False,
                hold_start_bias=0.0,
                enforce_validity=False,
                repetition_penalty_base=1.0,
                beats=ch0.beats,
                t_idx=2,
                motif_chart=ch0,
            )
            np.testing.assert_allclose(s_ns, raw[0], atol=1e-5)


def test_plumbing_presets_eval_helpers_and_stems48_handoff(
    tmp_path: pathlib.Path,
) -> None:
    exp_off = config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="dummy.json", use_drum_local_sim_input=False
        ),
        model=config.SelectionModelConfig(),
        run=config.SelectionRunConfig(),
    )
    exp_on = config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="dummy.json", use_drum_local_sim_input=True
        ),
        model=config.SelectionModelConfig(),
        run=config.SelectionRunConfig(),
    )
    assert selection_audio.arrow_model_requires_stems48(None) is False
    assert selection_audio.arrow_model_requires_stems48((object(), exp_off)) is False
    assert selection_audio.arrow_model_requires_stems48((object(), exp_on)) is True
    ens = types.SimpleNamespace(
        members=[
            types.SimpleNamespace(experiment=exp_off),
            types.SimpleNamespace(experiment=exp_on),
        ]
    )
    assert selection_audio.arrow_model_requires_stems48(ens) is True

    # Stage-2A jump_logodds_beta preserves Stage-1 hold priors in both e2e_eval and generator
    cfg_jmp = e2e_eval.E2eDecodingConfig(selection_kind_planner_jump_logodds_beta=0.7)
    assert cfg_jmp.keep_s1_priors_with_kind_planner() is True
    assert kind_planner_runtime.should_keep_s1_priors(jump_logodds_beta=0.7) is True
    s2a_dummy = kind_planner_runtime.Stage2APackOutputs(
        hold_start_probs_by_diff={"challenge": np.array([0.9], dtype=np.float32)},
        hold_end_probs_by_diff={"challenge": np.array([0.1], dtype=np.float32)},
        jump_probs_by_diff={"challenge": np.array([0.2], dtype=np.float32)},
        posteriors_by_diff={},
        kind_probs_by_diff={},
    )
    s1_hs = {"challenge": np.array([0.3], dtype=np.float32)}
    out_hs, _, _ = kind_planner_runtime.merge_stage2a_priors(
        s2a_dummy,
        hold_probs_by_diff=s1_hs,
        hold_end_probs_by_diff={},
        jump_probs_by_diff={},
        jump_logodds_beta=0.7,
    )
    assert out_hs is s1_hs

    # eval_cli_helpers validation + sweep loading
    sweep_file = tmp_path / "sweep.json"
    sweep_file.write_text(
        json.dumps(
            [
                {
                    "selection_rate_control_bands": "cp0_hihold2_s2ajmp",
                    "selection_kind_planner_jump_logodds_beta": 0.9,
                    "selection_drum_repeat_guard": True,
                    "selection_drum_repeat_jack_bonus": 0.5,
                }
            ]
        ),
        encoding="utf-8",
    )
    loaded_sweep = eval_cli_helpers.load_sweep_configs(
        str(sweep_file), e2e_eval.E2eDecodingConfig()
    )
    assert loaded_sweep[0].selection_kind_planner_jump_logodds_beta == pytest.approx(
        0.9
    )
    assert loaded_sweep[0].selection_drum_repeat_guard is True
    assert loaded_sweep[0].selection_drum_repeat_jack_bonus == pytest.approx(0.5)

    with pytest.raises(ValueError, match="s2a_jump_logodds_beta"):
        eval_cli_helpers.validate_decoding_knobs(
            alpha=1.0,
            center=0.25,
            nk_temp=1.0,
            slot_gate=0.0,
            slot_gate_width=0.15,
            rate_control_bands="v4",
            s2a_jump_logodds_beta=-0.2,
        )
    with pytest.raises(ValueError, match="drum_repeat_jack_bonus"):
        eval_cli_helpers.validate_decoding_knobs(
            alpha=1.0,
            center=0.25,
            nk_temp=1.0,
            slot_gate=0.0,
            slot_gate_width=0.15,
            rate_control_bands="v4",
            drum_repeat_jack_bonus=-0.1,
        )

    # presets.py accepts and validates the new decoding keys
    preset_path = tmp_path / "test_preset.json"
    preset_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "name": "test",
                "stage1": {"models": [{"path": "s1.pt"}]},
                "stage2": {
                    "models": [{"path": "s2.pt"}],
                    "decoding": {
                        "selection_rate_control_bands": "cp0_hihold2_s2ajmp",
                        "selection_kind_planner_jump_logodds_beta": 0.85,
                        "selection_drum_repeat_guard": True,
                        "selection_drum_repeat_jack_bonus": 0.6,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    loaded_p = presets.load_preset(preset_path)
    assert loaded_p.stage2.decoding[
        "selection_kind_planner_jump_logodds_beta"
    ] == pytest.approx(0.85)
    assert loaded_p.stage2.decoding["selection_drum_repeat_guard"] is True
    assert loaded_p.stage2.decoding[
        "selection_drum_repeat_jack_bonus"
    ] == pytest.approx(0.6)

    # BeatGrid build_selection_chart_for_onsets carries stems48_44k + disallow_sibling_stems48
    grid = beat_tracking.BeatGrid(
        beat_times=np.arange(9, dtype=np.float64) * 0.5,
        downbeat_times=np.array([0.0, 2.0, 4.0], dtype=np.float64),
        bpm=120.0,
        tracker="test",
    )
    st = np.zeros((8, 48, 36), dtype=np.float32)
    built = selection_audio.build_selection_chart_for_onsets(
        np.array([0.5, 1.0], dtype=np.float64),
        audio_path="dummy.wav",
        bpm=120,
        beat_grid=grid,
        difficulty="challenge",
        meter=10,
        target_density=2.0,
        song_audio=None,
        stems48_44k=st,
        disallow_sibling_stems48=True,
    )
    assert built.stems48_44k is st
    assert built.disallow_sibling_stems48 is True
    assert callable(pipeline.generate_output_data)


def test_batched_row_decoding_drum_repeat_disable_and_validation() -> None:
    ch = _make_drum_chart(n_steps=4, identical_drums=True)
    raw = np.zeros((2, 256), dtype=np.float32)
    raw[:, 64] = 0.0
    raw[:, 16] = 1.2  # beats 64 without bonus, loses to 64 with +2.0 jack_bonus

    prep = types.SimpleNamespace(
        real_b_cnt=2,
        ref_charts=[ch, ch],
        generated_codes_pad=np.zeros((2, 4), dtype=np.int64),
        consec_du_pad=np.zeros((2, 5), dtype=np.int64),
    )
    gen_lists: list[list[int]] = [[64], [64]]
    prev_tok = np.full((2, 1), 64, dtype=np.int64)
    holding = np.zeros((2, 4), dtype=np.float32)
    last_active = np.zeros((2, 4), dtype=np.float32)
    has_active = np.zeros((2, 4), dtype=bool)
    foot_states = [hold_state.FootStanceState(), hold_state.FootStanceState()]
    legal_np = np.ones((2, 256), dtype=bool)
    crossed_np = np.zeros((2, 256), dtype=bool)

    with sampling.drum_repeat_guard_scope(enabled=True, jack_bonus=2.0):
        sampling_batch.sample_step_and_advance_state_batched(
            prep,
            t=1,
            ens_logits_np=raw.copy(),
            active_mask=np.array([True, True], dtype=bool),
            is_last_arr=np.array([False, False], dtype=bool),
            rngs=[np.random.default_rng(0), np.random.default_rng(0)],
            rate_ctrls=[None, None],
            generated_lists=gen_lists,
            prev_tok_np=prev_tok,
            consec_du_hists=[[0], [0]],
            holding_mat=holding,
            last_active_mat=last_active,
            has_active_mat=has_active,
            foot_states=foot_states,
            legal_np=legal_np,
            crossed_full_np=crossed_np,
            greedy=True,
            temperature=1.0,
            top_p=1.0,
            kind_preserving_top_p=False,
            hold_start_bias=0.0,
            enforce_validity=False,
            repetition_penalty_base=1.0,
            hold_chain_penalty=0.0,
            crossover_penalty=0.0,
            doublestep_penalty=0.0,
            row_decoding=[{"drum_repeat_guard": False}, None],
        )
    # Row 0 explicitly disabled drum_repeat_guard -> must also zero ambient jack_bonus.
    # Row 1 inherited ambient jack_bonus=2.0 -> picks same-panel jack (64).
    assert gen_lists[0][-1] == 16
    assert gen_lists[1][-1] == 64

    # Invalid per-row s2a_jump_logodds_beta / drum_repeat_jack_bonus raise ValueError.
    for bad_rd, pattern in (
        ([{"s2a_jump_logodds_beta": -0.5}], "s2a_jump_logodds_beta"),
        ([{"drum_repeat_jack_bonus": -0.2}], "drum_repeat_jack_bonus"),
    ):
        prep1 = types.SimpleNamespace(
            real_b_cnt=1,
            ref_charts=[ch],
            generated_codes_pad=np.zeros((1, 4), dtype=np.int64),
            consec_du_pad=np.zeros((1, 5), dtype=np.int64),
        )
        with pytest.raises(ValueError, match=pattern):
            sampling_batch.sample_step_and_advance_state_batched(
                prep1,
                t=1,
                ens_logits_np=raw[:1].copy(),
                active_mask=np.array([True], dtype=bool),
                is_last_arr=np.array([False], dtype=bool),
                rngs=[np.random.default_rng(0)],
                rate_ctrls=[None],
                generated_lists=[[64]],
                prev_tok_np=np.full((1, 1), 64, dtype=np.int64),
                consec_du_hists=[[0]],
                holding_mat=np.zeros((1, 4), dtype=np.float32),
                last_active_mat=np.zeros((1, 4), dtype=np.float32),
                has_active_mat=np.zeros((1, 4), dtype=bool),
                foot_states=[hold_state.FootStanceState()],
                legal_np=np.ones((1, 256), dtype=bool),
                crossed_full_np=np.zeros((1, 256), dtype=bool),
                greedy=True,
                temperature=1.0,
                top_p=1.0,
                kind_preserving_top_p=False,
                hold_start_bias=0.0,
                enforce_validity=False,
                repetition_penalty_base=1.0,
                hold_chain_penalty=0.0,
                crossover_penalty=0.0,
                doublestep_penalty=0.0,
                row_decoding=bad_rd,
            )
    with pytest.raises(ValueError, match="drum_repeat_jack_bonus"):
        sampling.resolve_row_drum_repeat_override(
            {"drum_repeat_guard": False, "drum_repeat_jack_bonus": -0.2}
        )


def test_drum_repeat_min_dt_180ms_hold_suppression_and_two_foot_s2a_jump() -> None:
    """Verify 180ms drum-repeat floor, active-hold suppression, and 2-foot jump mask parity."""
    assert pytest.approx(0.18) == sampling.DEFAULT_DRUM_REPEAT_MIN_DT_SEC
    # 174 BPM 8th notes (dt=0.172s < 0.18s) must NOT trigger drum_repeat_guard.
    ch_174 = _make_drum_chart(n_steps=8, dt_sec=0.172, identical_drums=True)
    m_174 = sampling.compute_drum_repeat_mask(
        ch_174, sampling.DrumRepeatGuardConfig(enabled=True)
    )
    assert m_174 is not None and not bool(np.any(m_174))

    # Active hold on ANY panel (even different from trailing panel) suppresses drum_repeat_guard
    # AND restricts s2a_jump_logodds to 2-foot jumps releasing the hold (never 3-panel hands).
    ch_ok = _make_drum_chart(
        n_steps=10, dt_sec=0.25, identical_drums=True, s2a_jump_prob=0.30
    )
    raw = np.zeros((2, 256), dtype=np.float32)
    holding = np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    gen = [[64] * 5, [64] * 5]
    is_last = np.array([False, False], dtype=bool)
    legal_np = np.ones((2, 256), dtype=bool)
    sampling_batch_state.fill_valid_action_masks_batched(
        legal_np, holding, active_mask=np.array([True, True]), is_last_arr=is_last
    )
    foot_states = [hold_state.FootStanceState(), hold_state.FootStanceState()]
    tracker = sampling_batch_state.BatchStepTracker(2)
    with (
        sampling.s2a_jump_logodds_scope(0.8),
        sampling.drum_repeat_guard_scope(enabled=True, jack_bonus=1.2),
    ):
        s_held = sampling.score_step_logits(
            raw[0],
            generated=gen[0],
            holding=holding[0],
            is_last_step=False,
            hold_start_bias=0.0,
            enforce_validity=True,
            repetition_penalty_base=1.15,
            beats=ch_ok.beats,
            t_idx=5,
            foot_state=foot_states[0],
            times_sec=ch_ok.times_sec,
            s2a_posteriors=ch_ok.stage2a_posteriors,
            motif_chart=ch_ok,
        )
        s_free = sampling.score_step_logits(
            raw[1],
            generated=gen[1],
            holding=holding[1],
            is_last_step=False,
            hold_start_bias=0.0,
            enforce_validity=True,
            repetition_penalty_base=1.15,
            beats=ch_ok.beats,
            t_idx=5,
            foot_state=foot_states[1],
            times_sec=ch_ok.times_sec,
            s2a_posteriors=ch_ok.stage2a_posteriors,
            motif_chart=ch_ok,
        )
        batched = sampling_batch.score_step_logits_batched(
            raw,
            row_indices=np.array([0, 1], dtype=np.int64),
            ref_charts=[ch_ok, ch_ok],
            t=5,
            rate_ctrls=[None, None],
            generated_lists=gen,
            holding_mat=holding,
            is_last_arr=is_last,
            foot_states=foot_states,
            legal_np=legal_np,
            crossed_full_np=None,
            hold_start_bias=np.zeros(2, dtype=np.float64),
            enforce_validity=True,
            repetition_penalty_base=np.array([1.15, 1.15], dtype=np.float64),
            hold_chain_penalty=np.full(2, sampling.DEFAULT_HOLD_CHAIN_PENALTY),
            crossover_penalty=np.zeros(2, dtype=np.float64),
            doublestep_penalty=np.zeros(2, dtype=np.float64),
            s1_hold_prior_alpha=np.zeros(2, dtype=np.float64),
            s1_hold_prior_center=np.full(2, 0.25),
            s1_hold_prior_jump_guard=["none", "none"],
            s1_hold_end_alpha=np.zeros(2, dtype=np.float64),
            s1_hold_end_center=np.full(2, 0.68),
            tracker=tracker,
        )
    np.testing.assert_allclose(batched[0], s_held, atol=1e-5)
    np.testing.assert_allclose(batched[1], s_free, atol=1e-5)
    # Row 0 (D held): L (64) does NOT get drum-repeat bonus/exemption (soft streak penalty applies).
    assert float(s_held[64]) < -1.0
    assert float(s_free[64]) == pytest.approx(1.2, abs=1e-5)
    # Row 0 (D held): LU keeping D held (code 68 = 1010, 3-panel hand) is masked illegal,
    # whereas D]LU releasing D (code 116 = 1310, clean 2-foot jump) gets positive jump boost.
    assert float(s_held[68]) <= -1e8
    assert float(s_held[116]) > 0.5
    # Row 1 (no holds): 3-panel hand 1110 (code 84) is masked illegal; 2-panel jump 1001 (65) gets boost.
    assert float(s_free[84]) <= -1e8
    assert float(s_free[65]) > 0.5
    # Even with enforce_validity=False, jump priors never boost 3-panel hands (68/84)
    # or hold-violating jumps (code 80 = 1100 tapping held D).
    with sampling.s2a_jump_logodds_scope(0.5):
        s_held_unmasked = sampling.score_step_logits(
            raw[0],
            generated=gen[0],
            holding=holding[0],
            is_last_step=False,
            hold_start_bias=0.0,
            enforce_validity=False,
            repetition_penalty_base=1.0,
            beats=ch_ok.beats,
            t_idx=5,
            foot_state=foot_states[0],
            times_sec=ch_ok.times_sec,
            s1_jump_prior_bias=0.4,
            s2a_posteriors=ch_ok.stage2a_posteriors,
            motif_chart=ch_ok,
        )
    assert float(s_held_unmasked[68]) == pytest.approx(0.0, abs=1e-5)
    assert float(s_held_unmasked[80]) == pytest.approx(0.0, abs=1e-5)
    assert float(s_held_unmasked[116]) > 0.9

    # Batched vs scalar parity for s1_jump_prior_alpha > 0 with D held (bits=2).
    ch_ok.s1_jump_probs = np.ones((ch_ok.n_steps,), dtype=np.float32)
    b_s1j = sampling_batch.score_step_logits_batched(
        raw,
        row_indices=np.array([0], dtype=np.int64),
        ref_charts=[ch_ok, ch_ok],
        t=5,
        rate_ctrls=[None, None],
        generated_lists=gen,
        holding_mat=holding,
        is_last_arr=is_last,
        foot_states=foot_states,
        legal_np=legal_np,
        crossed_full_np=None,
        hold_start_bias=np.zeros(1, dtype=np.float64),
        enforce_validity=False,
        repetition_penalty_base=np.ones(1, dtype=np.float64),
        hold_chain_penalty=np.full(1, sampling.DEFAULT_HOLD_CHAIN_PENALTY),
        crossover_penalty=np.zeros(1, dtype=np.float64),
        doublestep_penalty=np.zeros(1, dtype=np.float64),
        s1_hold_prior_alpha=np.zeros(1, dtype=np.float64),
        s1_hold_prior_center=np.full(1, 0.25),
        s1_hold_prior_jump_guard=["none"],
        s1_hold_end_alpha=np.zeros(1, dtype=np.float64),
        s1_hold_end_center=np.full(1, 0.68),
        s1_jump_prior_alpha=np.array([0.8], dtype=np.float64),
        s1_jump_prior_center=np.array([0.5], dtype=np.float64),
        tracker=sampling_batch_state.BatchStepTracker(2),
    )
    s_s1j = sampling.score_step_logits(
        raw[0],
        generated=gen[0],
        holding=holding[0],
        is_last_step=False,
        hold_start_bias=0.0,
        enforce_validity=False,
        repetition_penalty_base=1.0,
        beats=ch_ok.beats,
        t_idx=5,
        foot_state=foot_states[0],
        times_sec=ch_ok.times_sec,
        s1_jump_prior_bias=0.4,
        motif_chart=ch_ok,
    )
    np.testing.assert_allclose(b_s1j[0], s_s1j, atol=1e-5)
    assert float(b_s1j[0, 116]) == pytest.approx(0.4, abs=1e-5)
    assert float(b_s1j[0, 68]) == pytest.approx(0.0, abs=1e-5)
    assert float(b_s1j[0, 80]) == pytest.approx(0.0, abs=1e-5)
    # Klein-4 equivariance of two_foot_jump_mask across all 4 mirror modes and all 16 hold_bits.
    for bits in range(16):
        base_m = sampling.two_foot_jump_mask(bits)
        for mode in constants.MIRROR_MODES:
            perm = constants.MIRROR_PANEL_PERMS[mode]
            mir_bits = sum(((bits >> perm[c]) & 1) << c for c in range(4))
            mir_m = sampling.two_foot_jump_mask(mir_bits)
            np.testing.assert_array_equal(mir_m, base_m[constants.MIRROR_TABLES[mode]])
    for bad_bits in (-1, 16):
        with pytest.raises(ValueError, match="hold_bits"):
            sampling.two_foot_jump_mask(bad_bits)

    # Exact 0.180s IEEE-754 boundary (1.18 - 1.00) passes drum_repeat_guard.
    ch_180 = _make_drum_chart(n_steps=4, dt_sec=0.18, identical_drums=True)
    ch_180.times_sec = np.array([1.00, 1.18, 1.36, 1.54], dtype=np.float64)
    m_180 = sampling.compute_drum_repeat_mask(
        ch_180, sampling.DrumRepeatGuardConfig(enabled=True)
    )
    assert m_180 is not None and bool(m_180[2]) is True

    # Single vs batched parity for fast hold-coincident jack doublestep_penalty > 0 & crossover_penalty < 0.
    ch_ds = _make_drum_chart(n_steps=6, dt_sec=0.172, identical_drums=False)
    ch_ds.times_sec = np.array([0.0, 0.5, 0.828, 1.000, 1.172, 1.422], dtype=np.float64)
    fs_fast = hold_state.FootStanceState(
        last_foot="R",
        foot_l_panel=1,
        foot_r_panel=0,
        held_owner=((1, "L"),),
        prev_panel=0,
        prev_single_time=1.000,
    )
    raw_ds = np.zeros((2, 256), dtype=np.float32)
    h_ds = np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
    leg_ds = np.ones((2, 256), dtype=bool)
    sampling_batch_state.fill_valid_action_masks_batched(
        leg_ds, h_ds, active_mask=np.array([True, True]), is_last_arr=is_last
    )
    s_ds_fast = sampling.score_step_logits(
        raw_ds[0],
        generated=[32, 64, 64, 64],
        holding=h_ds[0],
        is_last_step=False,
        hold_start_bias=0.0,
        enforce_validity=True,
        repetition_penalty_base=1.0,
        beats=ch_ds.beats,
        t_idx=4,
        foot_state=fs_fast,
        times_sec=ch_ds.times_sec,
        doublestep_penalty=3.0,
        crossover_penalty=-0.5,
    )
    s_ds_slow = sampling.score_step_logits(
        raw_ds[1],
        generated=[32, 64, 64, 64, 64],
        holding=h_ds[1],
        is_last_step=False,
        hold_start_bias=0.0,
        enforce_validity=True,
        repetition_penalty_base=1.0,
        beats=ch_ds.beats,
        t_idx=5,
        foot_state=fs_fast,
        times_sec=ch_ds.times_sec,
        doublestep_penalty=3.0,
        crossover_penalty=-0.5,
    )
    b_ds_fast = sampling_batch.score_step_logits_batched(
        raw_ds,
        row_indices=np.array([0], dtype=np.int64),
        ref_charts=[ch_ds, ch_ds],
        t=4,
        rate_ctrls=[None, None],
        generated_lists=[[32, 64, 64, 64], [32, 64, 64, 64]],
        holding_mat=h_ds,
        is_last_arr=is_last,
        foot_states=[fs_fast, fs_fast],
        legal_np=leg_ds,
        crossed_full_np=None,
        hold_start_bias=np.zeros(1, dtype=np.float64),
        enforce_validity=True,
        repetition_penalty_base=np.ones(1, dtype=np.float64),
        hold_chain_penalty=np.zeros(1, dtype=np.float64),
        crossover_penalty=np.array([-0.5], dtype=np.float64),
        doublestep_penalty=np.array([3.0], dtype=np.float64),
        s1_hold_prior_alpha=np.zeros(1, dtype=np.float64),
        s1_hold_prior_center=np.full(1, 0.25),
        s1_hold_prior_jump_guard=["none"],
        s1_hold_end_alpha=np.zeros(1, dtype=np.float64),
        s1_hold_end_center=np.full(1, 0.68),
        tracker=sampling_batch_state.BatchStepTracker(2),
    )
    np.testing.assert_allclose(b_ds_fast[0], s_ds_fast, atol=1e-5)
    assert float(s_ds_fast[64]) == pytest.approx(-3.0, abs=1e-5)
    assert float(s_ds_fast[112]) == pytest.approx(0.0, abs=1e-5)
    # Slow gap (>180ms) skips doublestep penalty and receives the -0.5 crossover boost (+0.5).
    assert float(s_ds_slow[64]) == pytest.approx(0.5, abs=1e-5)
