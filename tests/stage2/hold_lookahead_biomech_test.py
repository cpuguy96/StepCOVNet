from __future__ import annotations

import pathlib
from typing import Any
from unittest import mock

import numpy as np
import pytest
import torch

from stepcovnet.core import metrics
from stepcovnet.e2e_eval import types as e2e_types
from stepcovnet.generator import (
    presets,
    selection_audio,
    selection_decode,
    selection_decode_solo,
)
from stepcovnet.stage2 import (
    config,
    constants,
    datasets,
    hold_state,
    motif,
    playability,
)
from stepcovnet.stage2.evaluation import (
    ensemble_member,
    ensemble_prepare,
    hold_lookahead,
    hold_lookahead_biomech,
    hold_lookahead_core,
    sampling,
)


def _code(digits_str: str) -> int:
    for c in range(constants.N_ARROW_CLASSES):
        if "".join(str(int(d)) for d in constants.ARROW_TO_DIGITS[c]) == digits_str:
            return int(c)
    raise ValueError(f"Unknown digits string: {digits_str!r}")


def _tiny_exp(
    model_type: str = constants.MODEL_TYPE_ITGPT,
    context_len: int = 12,
) -> config.SelectionExperimentConfig:
    return config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            context_len=context_len,
        ),
        model=config.SelectionModelConfig(
            model_type=model_type,
            lstm_units=8,
            lstm_layers=1,
            d_model=16,
            n_heads=2,
            n_layers=1,
        ),
        run=config.SelectionRunConfig(),
    )


class _ToyMotifChart(datasets.SelectionChart):
    """Minimal SelectionChart subclass exposing a deterministic CausalMotifIndex."""

    def __init__(
        self,
        *args: Any,
        motif_index: motif.CausalMotifIndex | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._fixed_motif_index = motif_index

    def get_motif_index(
        self,
        *,
        min_lag_beats: float = 4.0,
        min_sim: float = 0.78,
        top_k: int = 4,
    ) -> motif.CausalMotifIndex:
        _ = (min_lag_beats, min_sim, top_k)
        if self._fixed_motif_index is None:
            raise ValueError("no motif index attached")
        return self._fixed_motif_index


def _make_chart(
    song_key: str,
    n_steps: int,
    *,
    dt_sec: float = 0.125,
    db: float = 0.25,
    motif_index: motif.CausalMotifIndex | None = None,
) -> datasets.SelectionChart:
    return _ToyMotifChart(
        song_key=song_key,
        difficulty="Challenge",
        meter=10,
        bpm=120.0,
        density=4.0,
        times_sec=np.arange(n_steps, dtype=np.float64) * dt_sec,
        beats=np.arange(n_steps, dtype=np.float64) * db,
        arrow_codes=np.full((n_steps,), _code("1000"), dtype=np.int64),
        delta_beat_prev=np.full((n_steps,), db, dtype=np.float32),
        delta_beat_next=np.full((n_steps,), db, dtype=np.float32),
        beat_phase=np.zeros((n_steps,), dtype=np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path="",
        motif_index=motif_index,
    )


class _DeterministicBiasModel(torch.nn.Module):
    """Tiny cache-supporting causal model with programmable step logits & ties."""

    supports_freerun_cache = True

    def __init__(self, step_logits: np.ndarray, *, jump_boost: float = 0.0) -> None:
        super().__init__()
        self._base = np.asarray(step_logits, dtype=np.float32)
        self._jump_boost = float(jump_boost)
        self._jump_codes = torch.tensor(
            np.flatnonzero(constants.IS_JUMP_CLASS), dtype=torch.long
        )
        self.register_buffer("_dummy", torch.zeros(1))
        self.step_calls: list[tuple[int, int]] = []

    def init_freerun_cache(
        self,
        aux: torch.Tensor,
        *,
        static_cache: bool = False,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        bs = int(aux.shape[0])
        return {
            "layer_states": [
                torch.zeros((bs, 1), device=aux.device, dtype=torch.float32)
            ],
            "static_cache": bool(static_cache),
        }

    def forward_step(
        self,
        prev_tok_t: torch.Tensor,
        aux_step_t: torch.Tensor,
        cache: dict[str, Any],
        *,
        step_idx: int = 0,
        **kwargs: Any,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        _ = (aux_step_t, kwargs)
        bs = int(prev_tok_t.shape[0])
        self.step_calls.append((int(step_idx), bs))
        row = torch.from_numpy(
            self._base[min(int(step_idx), self._base.shape[0] - 1)]
        ).to(prev_tok_t.device)
        out = row.view(1, 1, -1).expand(bs, 1, -1).clone()
        # Condition step output on whether previous action was a jump (burstiness).
        if self._jump_boost != 0.0:
            prev_is_jump = torch.isin(
                prev_tok_t.reshape(-1), self._jump_codes.to(prev_tok_t.device)
            )
            if bool(torch.any(prev_is_jump)):
                mask = prev_is_jump.view(bs, 1, 1)
                j_idx = self._jump_codes.to(prev_tok_t.device)
                out[:, :, j_idx] = out[:, :, j_idx] + mask.float() * self._jump_boost
        nxt_state = cache["layer_states"][0] + 1.0
        return {"logits": out}, {"layer_states": [nxt_state], "static_cache": False}


def test_step_biomech_transition_matches_analyze_choreography_exactly() -> None:
    codes = [
        _code("1000"),
        _code("0100"),
        _code("0001"),  # candle (L, D, R)
        _code("0001"),  # fast jack on R
        _code("0001"),  # slow repeat on R (beat gap 1.0)
        _code("1001"),  # jump L+R
        _code("2000"),  # hold start L
        _code("0001"),  # tap R while holding L
        _code("0100"),  # doublestep / pin on R
        _code("3000"),  # release L
        _code("0001"),  # single R
        _code("1000"),  # single L
        _code("0100"),  # single D
        _code("0010"),  # single U
        _code("1011"),  # hand (3 pressed)
    ]
    beats = np.array(
        [
            0.0,
            0.25,
            0.5,
            0.75,
            1.75,
            2.0,
            2.5,
            2.75,
            3.0,
            3.25,
            3.5,
            3.75,
            4.0,
            4.25,
            4.5,
        ]
    )
    times = beats * 0.4  # 0.25 beat = 0.10s (< 0.18s fast crossover window)

    full = playability.analyze_choreography(codes, beats=beats, times=times)
    st = playability.BioMechState()
    totals = {
        "doublesteps": 0,
        "fast_jacks": 0,
        "slow_repeats": 0,
        "footswitches": 0,
        "crossovers": 0,
        "candles": 0,
        "jumps": 0,
        "hands": 0,
        "fast_crossovers": 0,
    }
    for i, c in enumerate(codes):
        st, tr = playability.step_biomech_transition(
            st, c, beat=float(beats[i]), time_sec=float(times[i])
        )
        totals["doublesteps"] += int(tr.doublestep)
        totals["fast_jacks"] += int(tr.fast_jack)
        totals["slow_repeats"] += int(tr.slow_repeat)
        totals["footswitches"] += int(tr.footswitch)
        totals["crossovers"] += int(tr.crossover)
        totals["candles"] += int(tr.candle)
        totals["jumps"] += int(tr.is_jump)
        totals["hands"] += int(tr.is_hand)
        totals["fast_crossovers"] += int(tr.fast_crossover)

    assert totals["doublesteps"] == full["n_doublesteps"]
    assert totals["fast_jacks"] == full["n_jacks"]
    assert totals["slow_repeats"] == full["n_slow_repeats"]
    assert totals["footswitches"] == full["n_footswitches"]
    assert totals["crossovers"] == full["n_crossovers"]
    assert totals["candles"] == full["n_candles"]
    assert totals["jumps"] == full["n_jumps"]
    assert totals["hands"] == full["n_hands"]


def test_fast_crossover_respects_time_threshold() -> None:
    # Step 0 holds D(1) with L; step 1 hits L(0) with pinned R => x(L)=0 > x(R)=-1.
    for dt, expect_fast in ((0.10, True), (0.30, False)):
        st = playability.BioMechState()
        st, _ = playability.step_biomech_transition(
            st, _code("0200"), beat=0.0, time_sec=0.0
        )
        st, tr = playability.step_biomech_transition(
            st, _code("1000"), beat=0.25, time_sec=dt
        )
        assert tr.crossover is True
        assert tr.fast_crossover is expect_fast


def test_beam_config_validation_and_defaults() -> None:
    cfg = hold_lookahead_biomech.LookaheadBeamConfig()
    assert hold_lookahead_biomech.is_default_beam_config(cfg) is True
    assert cfg.uses_raw_log_probs is False
    assert cfg.uses_biomech is False
    assert cfg.uses_beam_motif is False
    assert cfg.resolve_beam_t_nk(0.30) == pytest.approx(0.30)

    enabled = hold_lookahead_biomech.LookaheadBeamConfig(
        beam_note_kind_temperature=1.0,
        trigger_kinds=True,
        diverse_kinds=True,
        biomech_weight=0.5,
        beam_motif_alpha=0.25,
    ).validated()
    assert hold_lookahead_biomech.is_default_beam_config(enabled) is False
    assert enabled.resolve_beam_t_nk(0.30) == pytest.approx(1.0)

    with pytest.raises(ValueError):
        hold_lookahead_biomech.LookaheadBeamConfig(
            jump_trigger_lo=0.8, jump_trigger_hi=0.2
        ).validated()
    with pytest.raises(ValueError):
        hold_lookahead_biomech.LookaheadBeamConfig(biomech_weight=-0.1).validated()
    with pytest.raises(ValueError):
        hold_lookahead_biomech.LookaheadBeamConfig(
            diverse_kind_min_prob=1.5
        ).validated()
    with pytest.raises(ValueError):
        hold_lookahead_biomech.LookaheadBeamConfig(beam_motif_min_sim=-0.1).validated()


def test_diverse_kinds_guarantees_cold_start_jump_survival_at_k4() -> None:
    taps = [_code("1000"), _code("0100"), _code("0010"), _code("0001")]
    jump = _code("1001")
    hold_s = _code("2000")
    legal = np.ones((constants.N_ARROW_CLASSES,), dtype=bool)

    raw_logits = np.full((constants.N_ARROW_CLASSES,), -12.0, dtype=np.float64)
    # 4 taps each at ~0.18 (total ~0.72), cold-start jump at ~0.28 -> T_nk=0.30 crushes jump!
    for tp in taps:
        raw_logits[tp] = 0.0
    raw_logits[jump] = float(np.log(0.28 / 0.18))
    # Give a slight hold-start mass below 0.12 so it does not consume a slot.
    raw_logits[hold_s] = -4.0

    lp_raw = hold_lookahead_core.log_softmax_legal(
        raw_logits, legal, note_kind_temperature=1.0
    )
    lp_crushed = hold_lookahead_core.log_softmax_legal(
        raw_logits, legal, note_kind_temperature=0.30
    )
    # Without diverse_kinds, T_nk=0.30 evicts the cold-start jump from top-4.
    cand_plain = hold_lookahead_core.select_lookahead_candidates(
        lp_crushed, legal, 0, beam_width=4, diverse_kinds=False
    )
    assert jump not in cand_plain.tolist()

    # With diverse_kinds=True + raw_log_probs, jump survives 100% at K=4!
    cand_div = hold_lookahead_core.select_lookahead_candidates(
        lp_crushed,
        legal,
        0,
        beam_width=4,
        diverse_kinds=True,
        raw_log_probs=lp_raw,
        diverse_kind_min_prob=0.12,
    )
    assert cand_div.size == 4
    assert jump in cand_div.tolist()
    assert int(cand_div[0]) in taps  # sorted descending by beam lp

    # Union trigger fires on cold-start jump even with ZERO hold-state divergence
    # and positive margin_gate, while legacy trigger_kinds=False stays silent.
    assert (
        hold_lookahead_core.should_trigger_lookahead(
            lp_crushed,
            cand_div,
            0,
            is_last_step=False,
            margin_gate=0.1,
            trigger_kinds=False,
            raw_log_probs=lp_raw,
        )
        is False
    )
    assert (
        hold_lookahead_core.should_trigger_lookahead(
            lp_crushed,
            cand_div,
            0,
            is_last_step=False,
            margin_gate=0.1,
            trigger_kinds=True,
            raw_log_probs=lp_raw,
            jump_trigger_range=(0.20, 0.80),
        )
        is True
    )

    # Also verify 100% survival when jump mass comes from a jump-hold (>=2 pressed w/ hold start).
    jh = _code("2001")
    jh_logits = np.full((constants.N_ARROW_CLASSES,), -12.0, dtype=np.float64)
    for tp in taps:
        jh_logits[tp] = 0.0
    jh_logits[jh] = float(np.log(0.25 / 0.18))
    lp_jh_raw = hold_lookahead_core.log_softmax_legal(
        jh_logits, legal, note_kind_temperature=1.0
    )
    lp_jh_crushed = hold_lookahead_core.log_softmax_legal(
        jh_logits, legal, note_kind_temperature=0.30
    )
    cand_jh = hold_lookahead_core.select_lookahead_candidates(
        lp_jh_crushed,
        legal,
        0,
        beam_width=4,
        diverse_kinds=True,
        raw_log_probs=lp_jh_raw,
        diverse_kind_min_prob=0.12,
    )
    assert jh in cand_jh.tolist()


def test_offline_mbr_beam_t_nk_biomech_and_motif_change_decisions() -> None:
    tap_l = _code("1000")
    tap_d = _code("0100")
    tap_r = _code("0001")
    jump_lr = _code("1001")

    # 1) Doublestep penalty inside beam switches away from a fast doublestep.
    n = 3
    logits = np.full((n, constants.N_ARROW_CLASSES), -10.0, dtype=np.float32)
    logits[0, tap_l] = 4.0
    # Step 1: hold_start vs tap? Make jump_lr trigger diverse_kinds so beam fires.
    logits[1, tap_d] = 3.0
    logits[1, tap_r] = 2.95
    logits[1, jump_lr] = 2.2
    logits[2, tap_r] = 3.0
    beats = np.array([0.0, 0.25, 0.5], dtype=np.float64)
    times = beats * 0.4
    out_off = hold_lookahead_core.decode_logits_constrained_hold_mbr(
        logits,
        horizon=2,
        beam_width=4,
        use_marginal=False,
        beats=beats,
        times_sec=times,
        streak_penalty=0.0,
        beam_config=None,
    )
    out_default = hold_lookahead_core.decode_logits_constrained_hold_mbr(
        logits,
        horizon=2,
        beam_width=4,
        use_marginal=False,
        beats=beats,
        times_sec=times,
        streak_penalty=0.0,
        beam_config=hold_lookahead_biomech.LookaheadBeamConfig(),
    )
    np.testing.assert_array_equal(out_off, out_default)

    # 2) In-beam Klein-4 motif bonus flips a close decision to match past riff.
    n_m = 6
    m_logits = np.full((n_m, constants.N_ARROW_CLASSES), -10.0, dtype=np.float32)
    m_logits[0, tap_l] = 5.0
    m_logits[1, tap_d] = 5.0
    m_logits[2, tap_r] = 5.0
    m_logits[3, tap_l] = 5.0
    m_logits[4, tap_d] = 3.0
    m_logits[4, tap_r] = 3.05
    m_logits[4, jump_lr] = 2.4
    m_logits[5, tap_r] = 3.0
    # Match step 4 to step 1 (tap_d) with high similarity and locked step 3==0.
    match_idx = np.full((n_m,), -1, dtype=np.int64)
    match_sim = np.zeros((n_m,), dtype=np.float32)
    match_idx[4] = 1
    match_sim[4] = 0.95
    m_idx = motif.CausalMotifIndex(
        match_idx=match_idx,
        match_sim=match_sim,
        match_beat_lag=np.zeros((n_m,), dtype=np.float32),
    )
    m_chart = _make_chart("motif_la", n_m, dt_sec=0.25, db=0.5, motif_index=m_idx)
    out_no_mot = hold_lookahead_core.decode_logits_constrained_hold_mbr(
        m_logits,
        horizon=1,
        beam_width=4,
        use_marginal=False,
        beats=m_chart.beats,
        times_sec=m_chart.times_sec,
        streak_penalty=0.0,
        beam_config=hold_lookahead_biomech.LookaheadBeamConfig(
            trigger_kinds=True, diverse_kinds=True, beam_motif_alpha=0.0
        ),
        motif_chart=m_chart,
    )
    out_mot = hold_lookahead_core.decode_logits_constrained_hold_mbr(
        m_logits,
        horizon=1,
        beam_width=4,
        use_marginal=False,
        beats=m_chart.beats,
        times_sec=m_chart.times_sec,
        streak_penalty=0.0,
        beam_config=hold_lookahead_biomech.LookaheadBeamConfig(
            trigger_kinds=True, diverse_kinds=True, beam_motif_alpha=1.5
        ),
        motif_chart=m_chart,
    )
    assert int(out_no_mot[4]) == tap_r
    assert int(out_mot[4]) == tap_d

    # 3) Doublestep penalty inside beam flips away from a fast doublestep.
    ds2 = np.full((4, constants.N_ARROW_CLASSES), -10.0, dtype=np.float32)
    ds2[0, _code("0200")] = 5.0
    ds2[1, tap_r] = 3.05  # R pinned -> tap R (0001)
    ds2[1, _code("0300")] = 2.85  # release D (clears pin!)
    ds2[2, tap_l] = (
        4.0  # after tap_r (D still held): doublestep R->L! after release: alternating!
    )
    ds2[3, _code("0300")] = 4.0
    ds2[3, _code("0000")] = 4.0
    ds2_b = np.array([0.0, 0.25, 0.5, 0.75], dtype=np.float64)
    ds2_t = ds2_b * 0.4
    o2_off = hold_lookahead_core.decode_logits_constrained_hold_mbr(
        ds2,
        horizon=1,
        beam_width=4,
        use_marginal=False,
        beats=ds2_b,
        times_sec=ds2_t,
        streak_penalty=0.0,
        beam_config=hold_lookahead_biomech.LookaheadBeamConfig(biomech_weight=0.0),
    )
    o2_on = hold_lookahead_core.decode_logits_constrained_hold_mbr(
        ds2,
        horizon=1,
        beam_width=4,
        use_marginal=False,
        beats=ds2_b,
        times_sec=ds2_t,
        streak_penalty=0.0,
        beam_config=hold_lookahead_biomech.LookaheadBeamConfig(biomech_weight=1.5),
    )
    assert int(o2_off[1]) == tap_r
    assert int(o2_on[1]) == _code("0300")


def test_beam_scorer_prefers_clean_crossover_exit_over_extreme_twist() -> None:
    tap_l = _code("1000")
    tap_d = _code("0100")
    tap_u = _code("0010")
    tap_r = _code("0001")

    # Normal crossover (not fast, not extreme twist) gets zero penalty.
    cfg_bio = hold_lookahead_biomech.LookaheadBeamConfig(biomech_weight=1.0)
    assert (
        hold_lookahead_biomech.compute_biomech_reward(
            playability.BioMechTransition(crossover=True, extreme_twist=False), cfg_bio
        )
        == 0.0
    )
    assert hold_lookahead_biomech.compute_biomech_reward(
        playability.BioMechTransition(extreme_twist=True), cfg_bio
    ) == pytest.approx(-hold_lookahead_biomech.DEFAULT_BIO_LAMBDA_EXTREME_TWIST)

    # Sequence L -> D -> R -> U puts player at -225 deg (L on R, R on U).
    # At step 4, stalling on R keeps the player twisted at -225 deg (extreme_twist=True),
    # while L cleanly completes the 360 deg spin to -315 deg (+45 deg from front).
    n = 6
    logits = np.full((n, constants.N_ARROW_CLASSES), -10.0, dtype=np.float32)
    logits[0, tap_l] = 5.0
    logits[1, tap_d] = 5.0
    logits[2, tap_r] = 5.0
    logits[3, tap_u] = 5.0
    logits[4, tap_r] = 3.10  # slight logit edge, but stalled at -225 deg!
    logits[4, tap_l] = 2.80  # clean exit unwinding to +45 deg
    logits[5, tap_r] = 4.0
    beats = np.arange(n, dtype=np.float64) * 0.5
    times = beats * 0.5  # 0.25s/step (> 0.18s fast_crossover window)

    out_off = hold_lookahead_core.decode_logits_constrained_hold_mbr(
        logits,
        horizon=2,
        beam_width=4,
        use_marginal=False,
        margin_gate=0.0,
        beats=beats,
        times_sec=times,
        streak_penalty=0.0,
        beam_config=hold_lookahead_biomech.LookaheadBeamConfig(biomech_weight=0.0),
    )
    out_on = hold_lookahead_core.decode_logits_constrained_hold_mbr(
        logits,
        horizon=2,
        beam_width=4,
        use_marginal=False,
        margin_gate=0.0,
        beats=beats,
        times_sec=times,
        streak_penalty=0.0,
        beam_config=cfg_bio,
    )
    assert int(out_off[4]) == tap_r
    assert int(out_on[4]) == tap_l
    assert (
        playability.analyze_choreography(out_off, beats=beats, times=times)[
            "n_extreme_twists"
        ]
        >= 1
    )
    assert (
        playability.analyze_choreography(out_on, beats=beats, times=times)[
            "n_extreme_twists"
        ]
        == 0
    )

    # Also verify 2-step lookahead prefers clean crossover exit (L-D-R-D-R) over
    # entering a stalled -225 deg back-turn (L-D-R-U-R).
    logits_co = np.full((5, constants.N_ARROW_CLASSES), -10.0, dtype=np.float32)
    logits_co[0, tap_l] = 5.0
    logits_co[1, tap_d] = 5.0
    logits_co[2, tap_r] = 5.0
    logits_co[3, tap_u] = 3.05  # leads to stalled -225 deg twist on step 4!
    logits_co[3, tap_d] = 2.85  # clean crossover exit!
    logits_co[4, tap_r] = 5.0  # after U: stalled -225 deg twist; after D: -135 deg
    beats_co = np.arange(5, dtype=np.float64) * 0.5
    times_co = beats_co * 0.5
    out_co_off = hold_lookahead_core.decode_logits_constrained_hold_mbr(
        logits_co,
        horizon=2,
        beam_width=4,
        use_marginal=False,
        margin_gate=0.0,
        beats=beats_co,
        times_sec=times_co,
        streak_penalty=0.0,
        beam_config=hold_lookahead_biomech.LookaheadBeamConfig(biomech_weight=0.0),
    )
    out_co_on = hold_lookahead_core.decode_logits_constrained_hold_mbr(
        logits_co,
        horizon=2,
        beam_width=4,
        use_marginal=False,
        margin_gate=0.0,
        beats=beats_co,
        times_sec=times_co,
        streak_penalty=0.0,
        beam_config=cfg_bio,
    )
    assert int(out_co_off[3]) == tap_u
    assert int(out_co_on[3]) == tap_d
    assert (
        playability.analyze_choreography(out_co_on, beats=beats_co, times=times_co)[
            "n_extreme_twists"
        ]
        == 0
    )


@pytest.mark.parametrize("horizon", [0, 4, 8])
@pytest.mark.parametrize("beam_width", [4, 8])
@pytest.mark.parametrize("diverse_kinds", [False, True])
@pytest.mark.parametrize("alpha_m", [0.0, 0.5])
def test_single_vs_batched_lookahead_bit_exact_parity(
    horizon: int,
    beam_width: int,
    diverse_kinds: bool,
    alpha_m: float,
) -> None:
    dev = torch.device("cpu")
    exp = _tiny_exp()
    n_steps = 10
    tap_l = _code("1000")
    tap_d = _code("0100")
    tap_r = _code("0001")
    jump_lr = _code("1001")
    hold_l = _code("2000")
    rel_l = _code("3000")

    base = np.full((n_steps, constants.N_ARROW_CLASSES), -6.0, dtype=np.float32)
    # Create intentional exact ties + cold-start jump + hold divergence.
    for t in range(n_steps):
        base[t, tap_l] = 2.0
        base[t, tap_d] = 2.0  # exact tie with tap_l to test mergesort parity
        base[t, tap_r] = 1.9
        base[t, jump_lr] = 1.65
        base[t, hold_l] = 1.8
        base[t, rel_l] = 1.5

    match_idx = np.full((n_steps,), -1, dtype=np.int64)
    match_sim = np.zeros((n_steps,), dtype=np.float32)
    if n_steps > 4:
        match_idx[2] = 0
        match_sim[2] = 0.90
        match_idx[4] = 1
        match_sim[4] = 0.92
    m_idx = motif.CausalMotifIndex(
        match_idx=match_idx,
        match_sim=match_sim,
        match_beat_lag=np.zeros((n_steps,), dtype=np.float32),
    )
    chart = _make_chart("parity", n_steps, dt_sec=0.10, db=0.25, motif_index=m_idx)

    m0 = _DeterministicBiasModel(base, jump_boost=0.4).eval()
    m1 = _DeterministicBiasModel(base + 0.05, jump_boost=1.4).eval()
    m2 = _DeterministicBiasModel(base - 0.05, jump_boost=0.1).eval()
    loaded = [(m0, exp), (m1, exp), (m2, exp)]
    weights = [0.20, 0.50, 0.30]

    beam_cfg = hold_lookahead_biomech.LookaheadBeamConfig(
        beam_note_kind_temperature=1.0,
        trigger_kinds=True,
        diverse_kinds=diverse_kinds,
        biomech_weight=0.5,
        beam_motif_alpha=alpha_m,
    ).validated()

    rc_s = sampling.NoteKindRateController(
        hold_min=0.05,
        hold_max=0.20,
        jump_min=0.04,
        jump_max=0.15,
        stream_jump_damping=0.5,
    )
    rc_b = sampling.NoteKindRateController(
        hold_min=0.05,
        hold_max=0.20,
        jump_min=0.04,
        jump_max=0.15,
        stream_jump_damping=0.5,
    )

    generated = [tap_l, tap_d]
    holding = np.zeros((4,), dtype=np.float32)
    last_active = np.array([0.0, 0.25, -1.0, -1.0], dtype=np.float32)
    has_active = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32)
    fs = hold_state.FootStanceState(
        last_foot="R",
        foot_l_panel=0,
        foot_r_panel=1,
        prev_panel=1,
        prev_single_beat=0.25,
        prev_single_time=0.10,
    )
    t_idx = 2
    ens_l = base[t_idx].copy()

    # Build fresh single states advanced to t_idx.
    s_states = [
        ensemble_member.init_ensemble_member_state(
            m, e, chart, device=dev, freerun_cache_mode="auto"
        )
        for m, e in loaded
    ]
    for prev_t in range(t_idx):
        for st in s_states:
            ensemble_member.step_ensemble_member_logits(
                st,
                prev_t,
                generated=generated[:prev_t],
                holding=holding,
                last_active_beat=last_active,
                has_active=has_active,
                device=dev,
                foot_state=fs,
            )

    single_choice = hold_lookahead.resolve_single_lookahead_choice(
        s_states,
        t_idx,
        ens_logits=ens_l,
        ref_chart=chart,
        generated=list(generated),
        holding=holding.copy(),
        last_active_beat=last_active.copy(),
        has_active=has_active.copy(),
        foot_state=fs,
        rate_ctrl=rc_s,
        meta_hidden_next=None,
        weights=weights,
        blend_mode="probs",
        meta_stacker=None,
        device=dev,
        hold_lookahead=horizon,
        mbr_beam=beam_width,
        mbr_use_marginal=True,
        hold_lookahead_margin=0.0,
        diverse_hold_states=False,
        hold_start_bias=0.0,
        enforce_validity=True,
        repetition_penalty_base=1.07,
        hold_chain_penalty=0.0,
        crossover_penalty=0.0,
        doublestep_penalty=3.0,
        s1_hold_prior_alpha=0.0,
        s1_hold_prior_center=0.5,
        note_kind_temperature=0.30,
        hold_lookahead_top_m=2,
        beam_config=beam_cfg,
    )

    prep = ensemble_prepare.prepare_ensemble_batch(
        loaded,
        [[chart, chart, chart]],
        weights,
        blend_mode="probs",
        device=dev,
        seeds=None,
        seed=42,
        precision=None,
        cache_mode="auto",
        meta_stacker=None,
        compile_step=False,
        compile_step_inductor=False,
    )
    assert prep is not None
    legal_row = hold_state.valid_action_mask(holding, is_last_step=False)
    crossed_row = np.zeros((constants.N_ARROW_CLASSES,), dtype=np.float32)
    batched_choices = hold_lookahead.resolve_batched_lookahead_choices(
        prep,
        t_idx,
        ens_logits_np=ens_l[None, :],
        active_mask=np.array([True]),
        is_last_arr=np.array([False]),
        rate_ctrls=[rc_b],
        generated_lists=[list(generated)],
        consec_du_hists=[[0, 0, 1]],
        holding_mat=holding[None, :].copy(),
        last_active_mat=last_active[None, :].copy(),
        has_active_mat=has_active[None, :].copy(),
        foot_states=[fs],
        legal_np=legal_row[None, :],
        crossed_full_np=crossed_row[None, :],
        meta_hidden_next=None,
        weights=weights,
        weights_t=torch.tensor(weights, dtype=torch.float32).view(1, len(weights), 1),
        blend_mode="probs",
        meta_stacker=None,
        device=dev,
        need_crossed_mask=False,
        hold_lookahead=horizon,
        mbr_beam=beam_width,
        mbr_use_marginal=True,
        hold_lookahead_margin=0.0,
        diverse_hold_states=False,
        hold_start_bias=0.0,
        enforce_validity=True,
        repetition_penalty_base=1.07,
        hold_chain_penalty=0.0,
        crossover_penalty=0.0,
        doublestep_penalty=3.0,
        s1_hold_prior_alpha=0.0,
        s1_hold_prior_center=0.5,
        note_kind_temperature=0.30,
        hold_lookahead_top_m=2,
        source_caches=[st.freerun_cache for st in s_states],
        beam_config=beam_cfg,
    )
    batched_choice = batched_choices.get(0)
    assert single_choice == batched_choice
    if horizon == 0:
        assert single_choice is None
    else:
        assert single_choice is not None
        assert bool(legal_row[int(single_choice)]) is True
        prefix = list(generated) + [int(single_choice)]
        open_h = hold_state.update_hold_state(holding, int(single_choice))
        if np.any(open_h > 0.5):
            rel_digits = tuple(3 if float(open_h[p]) > 0.5 else 0 for p in range(4))
            rel_code = next(
                c
                for c in range(constants.N_ARROW_CLASSES)
                if tuple(int(d) for d in constants.ARROW_TO_DIGITS[c]) == rel_digits
            )
            prefix.append(int(rel_code))
        viols, _, _ = metrics.compute_chart_validity_violations(
            np.array(prefix, dtype=np.int64)
        )
        assert viols == 0


def test_presets_types_and_selection_decode_backward_compat() -> None:
    expected_keys = {
        "selection_hold_lookahead_beam_t_nk",
        "selection_hold_lookahead_trigger_kinds",
        "selection_hold_lookahead_diverse_kinds",
        "selection_hold_lookahead_biomech_w",
        "selection_hold_lookahead_motif_alpha",
    }
    assert expected_keys <= presets.VALID_DECODING_KEYS

    cfg = e2e_types.E2eDecodingConfig()
    assert cfg.selection_hold_lookahead_beam_t_nk is None
    assert cfg.selection_hold_lookahead_trigger_kinds is False
    assert cfg.selection_hold_lookahead_diverse_kinds is False
    assert cfg.selection_hold_lookahead_biomech_w == 0.0
    assert cfg.selection_hold_lookahead_motif_alpha == 0.0

    # Existing shipped presets still load cleanly unchanged.
    for name in ("champion", "fast"):
        p_path = pathlib.Path("configs/generation") / f"{name}.json"
        if p_path.is_file():
            loaded = presets.load_preset(p_path)
            assert loaded.schema_version == presets.SCHEMA_VERSION

    # Non-default Phase 1F flags now forward end-to-end through selection_decode*.
    captured_ens: list[dict[str, Any]] = []
    captured_solo: list[dict[str, Any]] = []

    def _fake_ens(*_args: Any, **kwargs: Any) -> np.ndarray:
        captured_ens.append(kwargs)
        return np.array([1, 4], dtype=np.int64)

    class _DummyWrap:
        def __init__(self) -> None:
            self.model = torch.nn.Linear(2, 2)
            self.experiment = _tiny_exp()

    class _DummyEns:
        def __init__(self) -> None:
            self.members = (_DummyWrap(),)
            self.weights = (1.0,)
            self.blend_mode = "logits"
            self.meta_stacker = None

    with mock.patch.object(
        selection_decode.selection_eval,
        "generate_chart_ensemble_autoregressive",
        side_effect=_fake_ens,
        autospec=True,
    ):
        selection_decode.predict_selection_ensemble_arrow_codes_for_onsets(
            np.array([0.0, 0.5]),
            ensemble=_DummyEns(),  # type: ignore[arg-type]
            audio_path="",
            bpm=120,
            beat_grid=None,
            difficulty="Challenge",
            meter=10,
            target_density=4.0,
            song_audio_map={
                selection_audio.selection_audio_cache_key(_tiny_exp()): None
            },
            greedy=True,
            temperature=1.0,
            top_p=0.95,
            kind_preserving_top_p=True,
            hold_start_bias=0.0,
            repetition_penalty_base=1.07,
            note_kind_rate_control=False,
            hold_lookahead=2,
            mbr_beam=4,
            beam_note_kind_temperature=0.8,
            trigger_kinds=True,
            diverse_kinds=True,
            biomech_weight=0.5,
            beam_motif_alpha=0.25,
            seed=42,
        )
    assert len(captured_ens) == 1
    assert captured_ens[0]["beam_config"] == hold_lookahead_biomech.LookaheadBeamConfig(
        beam_note_kind_temperature=0.8,
        trigger_kinds=True,
        diverse_kinds=True,
        biomech_weight=0.5,
        beam_motif_alpha=0.25,
    )

    def _fake_solo(*_args: Any, **kwargs: Any) -> np.ndarray:
        captured_solo.append(kwargs)
        return np.array([1, 4], dtype=np.int64)

    with mock.patch.object(
        selection_decode_solo.selection_eval,
        "generate_chart_ensemble_autoregressive",
        side_effect=_fake_solo,
        autospec=True,
    ):
        selection_decode_solo.predict_selection_arrow_codes_for_onsets(
            np.array([0.0, 0.5]),
            selection_model=torch.nn.Linear(2, 2),
            selection_exp=_tiny_exp(),
            audio_path="",
            bpm=120,
            beat_grid=None,
            difficulty="Challenge",
            meter=10,
            target_density=4.0,
            song_audio=None,
            greedy=True,
            temperature=1.0,
            top_p=0.95,
            kind_preserving_top_p=True,
            hold_start_bias=0.0,
            repetition_penalty_base=1.07,
            note_kind_rate_control=False,
            hold_lookahead=2,
            mbr_beam=4,
            diverse_kinds=True,
            biomech_weight=0.75,
            seed=42,
        )
    assert len(captured_solo) == 1
    assert captured_solo[0][
        "beam_config"
    ] == hold_lookahead_biomech.LookaheadBeamConfig(
        diverse_kinds=True,
        biomech_weight=0.75,
    )
