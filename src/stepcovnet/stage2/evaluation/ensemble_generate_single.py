"""Single-chart ensemble autoregressive generation and rate-controller setup."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch
from torch import nn

from stepcovnet.stacking import meta_stacker as meta_stacker_mod
from stepcovnet.stage2 import config, constants, datasets, hold_state, playability
from stepcovnet.stage2 import weight_int8 as weight_int8_mod
from stepcovnet.stage2.evaluation import (
    ensemble_member,
    ensemble_prepare,
    hold_lookahead_biomech,
    sampling,
)
from stepcovnet.stage2.evaluation import hold_lookahead as hold_lookahead_mod

__all__ = [
    "generate_chart_ensemble_autoregressive",
    "run_serial_fallback",
]


@torch.inference_mode()
def generate_chart_ensemble_autoregressive(
    loaded_models: Sequence[tuple[nn.Module, config.SelectionExperimentConfig]],
    chart_variants: Sequence[datasets.SelectionChart],
    weights: Sequence[float],
    *,
    blend_mode: str = "probs",
    device: torch.device,
    greedy: bool = False,
    temperature: float = 1.0,
    top_p: float = 0.9,
    kind_preserving_top_p: bool = True,
    hold_start_bias: float = 0.0,
    enforce_validity: bool = True,
    repetition_penalty_base: float = 1.07,
    hold_chain_penalty: float = sampling.DEFAULT_HOLD_CHAIN_PENALTY,
    streak_penalty: float = sampling.DEFAULT_STREAK_PENALTY,
    crossover_penalty: float = 0.0,
    crossover_deadband: float = 0.0,
    doublestep_penalty: float = 0.0,
    extreme_twist_penalty: float = 0.0,
    s1_hold_prior_alpha: float = sampling.DEFAULT_S1_HOLD_PRIOR_ALPHA,
    s1_hold_prior_center: float = sampling.DEFAULT_S1_HOLD_PRIOR_CENTER,
    s1_hold_prior_jump_guard: str = sampling.DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD,
    s1_hold_end_alpha: float = sampling.DEFAULT_S1_HOLD_END_ALPHA,
    s1_hold_end_center: float = sampling.DEFAULT_S1_HOLD_END_CENTER,
    s1_jump_prior_alpha: float = sampling.DEFAULT_S1_JUMP_PRIOR_ALPHA,
    s1_jump_prior_center: float = sampling.DEFAULT_S1_JUMP_PRIOR_CENTER,
    s2a_logodds_beta: float = sampling.DEFAULT_S2A_LOGODDS_BETA,
    s2a_kind_pool_weight: float = sampling.DEFAULT_S2A_POOL_WEIGHT,
    s2a_kind_pool_mode: str = sampling.DEFAULT_S2A_POOL_MODE,
    s1_hold_rate_control: float = 0.0,
    s1_hold_rc_gate: float = 0.0,
    seed: int = 42,
    precision: str | None = None,
    freerun_cache_mode: str = "auto",
    note_kind_rate_control: bool = False,
    note_kind_temperature: float = 1.0,
    meta_stacker: meta_stacker_mod.CausalEnsembleMetaStacker | None = None,
    compile_step: bool = False,
    weight_int8: bool = False,
    hold_lookahead: int = 0,
    mbr_beam: int = 4,
    mbr_use_marginal: bool = True,
    hold_lookahead_margin: float = 0.0,
    diverse_hold_states: bool = False,
    hold_lookahead_top_m: int = 0,
    beam_config: hold_lookahead_biomech.LookaheadBeamConfig | None = None,
    _batched_fn: Callable[..., list[np.ndarray]] | None = None,
) -> np.ndarray:
    """Autoregressively decode one chart with a weighted multi-model ensemble.

    Args:
        loaded_models: Sequence of ``(model, experiment_config)`` pairs.
        chart_variants: Aligned :class:`SelectionChart` instances per model.
        weights: Normalized model weights summing to 1.0.
        blend_mode: ``"probs"`` or ``"logits"``.
        device: Compute device.
        greedy: Argmax when True; nucleus sampling otherwise.
        temperature: Sampling temperature when ``greedy=False``.
        top_p: Nucleus threshold when ``greedy=False``.
        kind_preserving_top_p: Preserve unclipped note-kind marginals before
            applying ``top_p`` within each kind during stochastic sampling.
        hold_start_bias: Additive logit bias applied to hold-start classes.
        enforce_validity: Enforce 4-panel StepMania hold-state validity mask.
        repetition_penalty_base: N-gram repetition penalty base.
        hold_chain_penalty: Logit penalty curbing ``<= 0.5``-beat alternating
            hold-chain loops (``<= 0`` disables).
        crossover_penalty: Signed additive logit penalty on
            crossover-completing single steps (``0.0`` disables; ``> 0``
            penalizes crossovers; ``< 0`` boosts eligible crossed taps).
        crossover_deadband: Optional max upward logit bonus applied when
            running crossover rate falls below per-difficulty GT floor
            (``0.0`` disables).
        doublestep_penalty: Optional additive logit penalty on
            hold-coincident doublestep single steps (``<= 0`` disables).
        s1_hold_prior_alpha: Additive prior scaling for Stage-1 hold-start probs.
        s1_hold_prior_center: Centering threshold for Stage-1 hold-start prior.
        s1_hold_prior_jump_guard: Jump-protection mode for positive Stage-1
            hold-start prior (``"none"``, ``"scale_non_jump"``, ``"gate_jump"``,
            or ``"preserve_jump_odds"``).
        s1_hold_rate_control: Blend weight in ``[0.0, 1.0]`` adapting
            ``NoteKindRateController`` hold bands to chart ``mean(s1_hold_probs)``.
        s1_hold_rc_gate: Minimum per-step Stage-1 hold probability required for
            positive rate-control hold boosts (``0.0`` disables gating).
        seed: Sampling RNG seed.
        precision: Optional inference precision (``"fp32"``, ``"bf16"``,
            ``"fp16"``, ``"auto"``).
        freerun_cache_mode: Incremental caching mode (``"auto"``, ``"exact"``,
            or ``"off"``).
        note_kind_rate_control: When True and ``greedy=False``, apply bounded
            difficulty-conditioned proportional control over hold-start and
            jump rates to avoid zero-hold/zero-jump lock-in.
        note_kind_temperature: Independent softmax temperature ``T_nk`` for
            note-kind marginals (``1.0`` preserves exact unsharpened marginals).
        meta_stacker: Optional trained :class:`CausalEnsembleMetaStacker` that
            replaces ``blend_selection_logits`` with causal Top-K residual
            refinement per step.
        hold_lookahead_top_m: Optional surrogate member cap ``M >= 0`` for
            lookahead rollouts (``0`` = all members).
        beam_config: Optional Phase 1F :class:`LookaheadBeamConfig` controlling
            in-beam ``T_nk``, kind-aware triggering/diversity, O(1) biomech
            penalty, and Klein-4 motif critic (``None`` disables all).

    Returns:
        Generated int64 arrow codes of shape ``(N,)``.

    Raises:
        ValueError: If ``meta_stacker`` expects a different number of models.
    """
    h_la, k_la, margin_la, _ = sampling.validate_hold_lookahead_options(
        hold_lookahead,
        mbr_beam,
        hold_lookahead_margin=hold_lookahead_margin,
        mbr_mode="mbr" if mbr_use_marginal else "map",
    )
    top_m_la = hold_lookahead_mod.validate_hold_lookahead_top_m(hold_lookahead_top_m)
    beam_cfg = None if beam_config is None else beam_config.validated()
    lookahead_active = h_la > 0 and k_la > 1
    cache_mode = sampling.validate_freerun_cache_mode(freerun_cache_mode)
    if meta_stacker is not None and meta_stacker.n_models != len(loaded_models):
        raise ValueError(
            f"meta_stacker expects {meta_stacker.n_models} models, "
            f"got {len(loaded_models)}"
        )
    cd_val = sampling.validate_crossover_deadband(crossover_deadband)
    jump_guard = sampling.validate_s1_hold_prior_jump_guard(s1_hold_prior_jump_guard)
    he_alpha_val, he_center_val = sampling.validate_s1_hold_end_params(
        s1_hold_end_alpha, s1_hold_end_center
    )
    jp_alpha_val, jp_center_val = sampling.validate_s1_jump_prior_params(
        s1_jump_prior_alpha, s1_jump_prior_center
    )
    s2a_beta_val = sampling.validate_s2a_logodds_beta(s2a_logodds_beta)
    s2a_pool_val = sampling.validate_s2a_pool_weight(s2a_kind_pool_weight)
    s2a_pool_mode_val = sampling.validate_s2a_pool_mode(s2a_kind_pool_mode)
    et_pen_val = sampling.validate_extreme_twist_penalty(extreme_twist_penalty)
    s1_rc_val = sampling.validate_s1_hold_rate_control(s1_hold_rate_control)
    s1_rc_gate_val = sampling.validate_s1_hold_rc_gate(s1_hold_rc_gate)
    if compile_step and cache_mode == "auto":
        if _batched_fn is None:
            from stepcovnet.stage2.evaluation import (  # noqa: PLC0415
                ensemble_generate as eg_mod,
            )

            _batched_fn = eg_mod.generate_charts_ensemble_autoregressive_batched
        return _batched_fn(
            loaded_models,
            [chart_variants],
            weights,
            blend_mode=blend_mode,
            device=device,
            greedy=greedy,
            temperature=temperature,
            top_p=top_p,
            kind_preserving_top_p=kind_preserving_top_p,
            hold_start_bias=hold_start_bias,
            enforce_validity=enforce_validity,
            repetition_penalty_base=repetition_penalty_base,
            hold_chain_penalty=hold_chain_penalty,
            streak_penalty=streak_penalty,
            crossover_penalty=crossover_penalty,
            crossover_deadband=cd_val,
            doublestep_penalty=doublestep_penalty,
            extreme_twist_penalty=et_pen_val,
            s1_hold_prior_alpha=s1_hold_prior_alpha,
            s1_hold_prior_center=s1_hold_prior_center,
            s1_hold_prior_jump_guard=jump_guard,
            s1_hold_end_alpha=he_alpha_val,
            s1_hold_end_center=he_center_val,
            s1_jump_prior_alpha=jp_alpha_val,
            s1_jump_prior_center=jp_center_val,
            s2a_logodds_beta=s2a_beta_val,
            s2a_kind_pool_weight=s2a_pool_val,
            s2a_kind_pool_mode=s2a_pool_mode_val,
            s1_hold_rate_control=s1_rc_val,
            s1_hold_rc_gate=s1_rc_gate_val,
            seeds=[seed],
            precision=precision,
            freerun_cache_mode=cache_mode,
            note_kind_rate_control=note_kind_rate_control,
            note_kind_temperature=note_kind_temperature,
            meta_stacker=meta_stacker,
            compile_step=True,
            weight_int8=weight_int8,
            hold_lookahead=h_la,
            mbr_beam=k_la,
            mbr_use_marginal=mbr_use_marginal,
            hold_lookahead_margin=margin_la,
            diverse_hold_states=diverse_hold_states,
            hold_lookahead_top_m=top_m_la,
            beam_config=beam_cfg,
        )[0]
    ref_chart = chart_variants[0]
    n = ref_chart.n_steps
    if n == 0:
        logp_col_empty = sampling.get_active_step_logp_collector()
        if logp_col_empty is not None:
            logp_col_empty.append(None)
        return np.zeros(0, dtype=np.int64)

    with weight_int8_mod.selection_weight_int8_scope(
        [m for m, _ in loaded_models], enabled=bool(weight_int8)
    ):
        states = [
            ensemble_member.init_ensemble_member_state(
                mdl,
                exp,
                ch,
                device=device,
                precision=precision,
                freerun_cache_mode=cache_mode,
            )
            for (mdl, exp), ch in zip(loaded_models, chart_variants, strict=True)
        ]
        rng = np.random.default_rng(int(seed))
        use_nk_rc = bool(note_kind_rate_control and not greedy)
        rate_ctrl = (
            sampling.NoteKindRateController.for_difficulty(
                ref_chart.difficulty,
                crossover_deadband=cd_val,
                apply_note_kind=use_nk_rc,
                s1_hold_start_probs=ref_chart.s1_hold_start_probs,
                s1_hold_rate_control=s1_rc_val,
                s1_hold_rc_gate=s1_rc_gate_val,
                times_sec=ref_chart.times_sec,
                stage2a_posteriors=getattr(ref_chart, "stage2a_posteriors", None),
            )
            if (use_nk_rc or cd_val > 0.0)
            else None
        )
        generated: list[int] = []
        logp_col = sampling.get_active_step_logp_collector()
        logp_acc = sampling.StepLogpAccumulator() if logp_col is not None else None
        holding = np.zeros((constants.N_PANELS,), dtype=np.float32)
        last_active_beat = np.zeros((constants.N_PANELS,), dtype=np.float64)
        has_active = np.zeros((constants.N_PANELS,), dtype=bool)
        foot_state = hold_state.FootStanceState()
        biomech_state: playability.BioMechState | None = (
            playability.BioMechState() if et_pen_val > 0.0 else None
        )
        meta_hidden: torch.Tensor | None = None

        for t in range(n):
            step_logits = [
                ensemble_member.step_ensemble_member_logits(
                    st,
                    t,
                    generated=generated,
                    holding=holding,
                    last_active_beat=last_active_beat,
                    has_active=has_active,
                    device=device,
                    foot_state=foot_state,
                )
                for st in states
            ]
            if meta_stacker is not None:
                progress = float(t) / float(max(1, n - 1)) if n > 1 else 0.0
                s1_aux_step: np.ndarray | None = None
                aux_mode = str(getattr(meta_stacker, "stage1_aux_mode", "none"))
                if aux_mode == "stage2a":
                    post = getattr(ref_chart, "stage2a_posteriors", None)
                    if post is None:
                        raise ValueError(
                            "MetaStacker with stage1_aux_mode='stage2a' requires "
                            "chart.stage2a_posteriors (pass selection_kind_planner_path)."
                        )
                    s1_aux_step = np.asarray(post[t], dtype=np.float32)
                elif aux_mode != "none":
                    s1_aux_step = np.array(
                        [
                            float(ref_chart.s1_jump_probs[t])
                            if ref_chart.s1_jump_probs is not None
                            else 0.0,
                            float(ref_chart.s1_hold_start_probs[t])
                            if ref_chart.s1_hold_start_probs is not None
                            else 0.0,
                            float(ref_chart.s1_hold_end_probs[t])
                            if ref_chart.s1_hold_end_probs is not None
                            else 0.0,
                        ],
                        dtype=np.float32,
                    )
                ens_logits, meta_hidden = meta_stacker.refine_step_logits(
                    step_logits,
                    weights=weights,
                    holding=holding,
                    is_last_step=(t == n - 1),
                    progress=progress,
                    delta_beat_prev=float(ref_chart.delta_beat_prev[t]),
                    delta_beat_next=float(ref_chart.delta_beat_next[t]),
                    difficulty=ref_chart.difficulty,
                    foot_state=foot_state,
                    step_beat=float(ref_chart.beats[t]),
                    step_time_sec=float(ref_chart.times_sec[t]),
                    stage1_aux_probs=s1_aux_step,
                    hidden=meta_hidden,
                    device=device,
                )
            else:
                ens_logits = sampling.blend_selection_logits(
                    step_logits, weights, mode=blend_mode
                )
            raw_ens_logits = ens_logits.copy() if logp_col is not None else ens_logits
            forced_code = (
                hold_lookahead_mod.resolve_single_lookahead_choice(
                    states,
                    t,
                    ens_logits=ens_logits,
                    ref_chart=ref_chart,
                    generated=generated,
                    holding=holding,
                    last_active_beat=last_active_beat,
                    has_active=has_active,
                    foot_state=foot_state,
                    rate_ctrl=rate_ctrl,
                    meta_hidden_next=meta_hidden,
                    weights=weights,
                    blend_mode=blend_mode,
                    meta_stacker=meta_stacker,
                    device=device,
                    hold_lookahead=h_la,
                    mbr_beam=k_la,
                    mbr_use_marginal=mbr_use_marginal,
                    hold_lookahead_margin=margin_la,
                    diverse_hold_states=diverse_hold_states,
                    hold_start_bias=hold_start_bias,
                    enforce_validity=enforce_validity,
                    repetition_penalty_base=repetition_penalty_base,
                    hold_chain_penalty=hold_chain_penalty,
                    crossover_penalty=crossover_penalty,
                    doublestep_penalty=doublestep_penalty,
                    extreme_twist_penalty=et_pen_val,
                    facing_state=biomech_state,
                    s1_hold_prior_alpha=s1_hold_prior_alpha,
                    s1_hold_prior_center=s1_hold_prior_center,
                    note_kind_temperature=note_kind_temperature,
                    s1_hold_prior_jump_guard=jump_guard,
                    s1_hold_end_alpha=he_alpha_val,
                    s1_hold_end_center=he_center_val,
                    s1_jump_prior_alpha=jp_alpha_val,
                    s1_jump_prior_center=jp_center_val,
                    s2a_kind_pool_weight=s2a_pool_val,
                    s2a_kind_pool_mode=s2a_pool_mode_val,
                    streak_penalty=streak_penalty,
                    hold_lookahead_top_m=top_m_la,
                    beam_config=beam_cfg,
                )
                if lookahead_active
                else None
            )
            if forced_code is not None:
                code = int(forced_code)
            else:
                if rate_ctrl is not None:
                    rc_legal = (
                        hold_state.valid_action_mask(holding, is_last_step=(t == n - 1))
                        if (enforce_validity and rate_ctrl.crossover_deadband > 0.0)
                        else None
                    )
                    ens_logits = rate_ctrl.apply(
                        ens_logits,
                        holding=holding,
                        delta_beat_next=float(ref_chart.delta_beat_next[t]),
                        foot_state=foot_state,
                        step_beat=float(ref_chart.beats[t]),
                        step_time_sec=float(ref_chart.times_sec[t]),
                        dt_prev_sec=(
                            float(ref_chart.times_sec[t] - ref_chart.times_sec[t - 1])
                            if t > 0
                            else None
                        ),
                        dt_next_sec=(
                            float(ref_chart.times_sec[t + 1] - ref_chart.times_sec[t])
                            if t + 1 < n
                            else None
                        ),
                        legal_mask=rc_legal,
                        s1_hold_prob=(
                            sampling.get_s1_hold_prob_at_step(
                                ref_chart.s1_hold_start_probs, t
                            )
                            if rate_ctrl.s1_hold_rc_gate > 0.0
                            else None
                        ),
                    )
                code = sampling.finalize_step_choice(
                    ens_logits,
                    generated=generated,
                    holding=holding,
                    is_last_step=(t == n - 1),
                    rng=rng,
                    greedy=greedy,
                    temperature=temperature,
                    top_p=top_p,
                    kind_preserving_top_p=kind_preserving_top_p,
                    hold_start_bias=hold_start_bias,
                    enforce_validity=enforce_validity,
                    repetition_penalty_base=repetition_penalty_base,
                    beats=ref_chart.beats,
                    t_idx=t,
                    hold_chain_penalty=hold_chain_penalty,
                    streak_penalty=streak_penalty,
                    foot_state=foot_state,
                    times_sec=ref_chart.times_sec,
                    crossover_penalty=crossover_penalty,
                    doublestep_penalty=doublestep_penalty,
                    extreme_twist_penalty=et_pen_val,
                    facing_state=biomech_state,
                    note_kind_temperature=note_kind_temperature,
                    s1_hold_prior_bias=sampling.compute_s1_hold_prior_bias(
                        ref_chart.s1_hold_start_probs,
                        t,
                        alpha=s1_hold_prior_alpha,
                        center=s1_hold_prior_center,
                    ),
                    s1_hold_prior_jump_guard=jump_guard,
                    s1_hold_end_bias=sampling.compute_s1_hold_end_bias(
                        getattr(ref_chart, "s1_hold_end_probs", None),
                        t,
                        holding=holding,
                        alpha=he_alpha_val,
                        center=he_center_val,
                    ),
                    s1_jump_prior_bias=sampling.compute_s1_jump_prior_delta(
                        getattr(ref_chart, "s1_jump_probs", None),
                        t,
                        alpha=jp_alpha_val,
                        center=jp_center_val,
                    ),
                    s2a_logodds_kind_deltas=sampling.compute_s2a_logodds_kind_deltas(
                        getattr(ref_chart, "stage2a_posteriors", None),
                        t,
                        beta=s2a_beta_val,
                        difficulty=ref_chart.difficulty,
                    ),
                    s2a_posteriors=getattr(ref_chart, "stage2a_posteriors", None),
                    s2a_kind_pool_weight=s2a_pool_val,
                    s2a_kind_pool_mode=s2a_pool_mode_val,
                    motif_chart=ref_chart,
                )
            if logp_acc is not None:
                logp_acc.update(raw_ens_logits, code)
            generated.append(code)
            holding = hold_state.update_hold_state(holding, code)
            last_active_beat, has_active = hold_state.update_panel_recency_state(
                last_active_beat, has_active, code, float(ref_chart.beats[t])
            )
            foot_state = hold_state.update_foot_stance_state(
                foot_state,
                code,
                float(ref_chart.beats[t]),
                float(ref_chart.times_sec[t]),
            )
            if biomech_state is not None:
                biomech_state, _ = playability.step_biomech_transition(
                    biomech_state,
                    code,
                    beat=float(ref_chart.beats[t]),
                    time_sec=float(ref_chart.times_sec[t]),
                )
            if rate_ctrl is not None:
                rate_ctrl.update(
                    code, is_crossover=hold_state.is_crossed_stance(foot_state)
                )
        if logp_col is not None and logp_acc is not None:
            logp_col.append(logp_acc.finalize())
        return np.asarray(generated, dtype=np.int64)


__all__ = [
    "generate_chart_ensemble_autoregressive",
    "run_serial_fallback",
]


def run_serial_fallback(
    prep: ensemble_prepare.EnsembleBatchPrep,
    *,
    loaded_models: Sequence[tuple[nn.Module, config.SelectionExperimentConfig]],
    weights: Sequence[float],
    blend_mode: str,
    device: torch.device,
    greedy: bool,
    temperature: float,
    top_p: float,
    kind_preserving_top_p: bool,
    hold_start_bias: float,
    enforce_validity: bool,
    repetition_penalty_base: float,
    hold_chain_penalty: float,
    streak_penalty: float,
    crossover_penalty: float,
    cd_default: float,
    doublestep_penalty: float,
    extreme_twist_penalty: float = 0.0,
    s1_hold_prior_alpha: float,
    s1_hold_prior_center: float,
    jump_guard_default: str,
    he_alpha_default: float,
    he_center_default: float,
    jp_alpha_default: float = sampling.DEFAULT_S1_JUMP_PRIOR_ALPHA,
    jp_center_default: float = sampling.DEFAULT_S1_JUMP_PRIOR_CENTER,
    s2a_beta_default: float = sampling.DEFAULT_S2A_LOGODDS_BETA,
    s2a_pool_default: float = sampling.DEFAULT_S2A_POOL_WEIGHT,
    s2a_pool_mode_default: str = sampling.DEFAULT_S2A_POOL_MODE,
    s1_rc_default: float,
    s1_rc_gate_default: float,
    precision: str | None,
    cache_mode: str,
    note_kind_rate_control: bool,
    note_kind_temperature: float,
    meta_stacker: meta_stacker_mod.CausalEnsembleMetaStacker | None,
    weight_int8: bool,
    h_la: int,
    k_la: int,
    mbr_use_marginal: bool,
    margin_la: float,
    diverse_hold_states: bool,
    top_m_la: int,
    per_chart_decoding: Sequence[dict[str, Any] | None] | None,
    beam_config: hold_lookahead_biomech.LookaheadBeamConfig | None = None,
) -> list[np.ndarray]:
    """Run serial single-chart fallback when ``not prep.all_use_fast_step``."""
    outer_logp = sampling.get_active_step_logp_collector()
    mean_logps: list[sampling.CandidateLogpStats | None] = (
        [None] * prep.real_n_total if outer_logp is not None else []
    )
    for orig_i in prep.real_nonempty:
        rd = per_chart_decoding[orig_i] if per_chart_decoding is not None else None
        row_beam_cfg = hold_lookahead_biomech.resolve_row_beam_config(rd, beam_config)
        eff_row_beam_cfg = (
            None
            if hold_lookahead_biomech.is_default_beam_config(row_beam_cfg)
            else row_beam_cfg
        )
        with contextlib.ExitStack() as row_stack:
            row_lp_buf: list[sampling.CandidateLogpStats | None] | None = (
                row_stack.enter_context(sampling.step_logp_collector_scope())
                if outer_logp is not None
                else None
            )
            if rd is not None and "rate_control_bands" in rd:
                row_stack.enter_context(
                    sampling.rate_control_bands_scope(str(rd["rate_control_bands"]))
                )
            if rd is not None and "fourgram_rep_penalty" in rd:
                row_stack.enter_context(
                    sampling.fourgram_rep_guard_scope(
                        penalty=float(rd["fourgram_rep_penalty"]),
                        window=sampling.get_active_fourgram_rep_guard().window,
                    )
                )
            if rd is not None and "trill_penalty" in rd:
                tg_cur = sampling.get_active_trill_guard()
                row_stack.enter_context(
                    sampling.trill_guard_scope(
                        penalty=float(rd["trill_penalty"]),
                        min_run=tg_cur.min_run,
                        max_penalty=tg_cur.max_penalty,
                    )
                )
            if rd is not None and "cycle_penalty" in rd:
                cg_cur = sampling.get_active_cycle_guard()
                row_stack.enter_context(
                    sampling.cycle_guard_scope(
                        penalty=float(rd["cycle_penalty"]),
                        min_period=cg_cur.min_period,
                        max_period=cg_cur.max_period,
                        min_run=cg_cur.min_run,
                        min_extra=cg_cur.min_extra,
                        max_penalty=cg_cur.max_penalty,
                    )
                )
            if rd is not None and "s2a_jump_logodds_beta" in rd:
                row_stack.enter_context(
                    sampling.s2a_jump_logodds_scope(float(rd["s2a_jump_logodds_beta"]))
                )
            dr_ovr = sampling.resolve_row_drum_repeat_override(rd)
            if dr_ovr is not None:
                dr_cur = sampling.get_active_drum_repeat_guard()
                row_stack.enter_context(
                    sampling.drum_repeat_guard_scope(
                        enabled=dr_ovr[0],
                        streak_soft_start=dr_cur.streak_soft_start,
                        streak_hard_cap=dr_cur.streak_hard_cap,
                        jack_bonus=dr_ovr[1],
                        min_cos_raw=dr_cur.min_cos_raw,
                        min_energy_z=dr_cur.min_energy_z,
                        min_sim_ema=dr_cur.min_sim_ema,
                        min_dt_sec=dr_cur.min_dt_sec,
                        max_dt_sec=dr_cur.max_dt_sec,
                    )
                )
            if rd is not None and (
                "fast_jack_penalty" in rd
                or "fast_jump_overlap_penalty" in rd
                or "fast_jack_max_ms" in rd
            ):
                ft_cur = sampling.get_active_fast_transition_guard()
                row_stack.enter_context(
                    sampling.fast_transition_guard_scope(
                        fast_jack_penalty=rd.get(
                            "fast_jack_penalty", ft_cur.fast_jack_penalty
                        ),
                        fast_jump_overlap_penalty=rd.get(
                            "fast_jump_overlap_penalty",
                            ft_cur.fast_jump_overlap_penalty,
                        ),
                        max_dt_sec=(
                            sampling.validate_fast_jack_max_ms(rd["fast_jack_max_ms"])
                            / sampling.fourgram_guard.MS_PER_SEC
                            if "fast_jack_max_ms" in rd
                            else ft_cur.max_dt_sec
                        ),
                    )
                )
            prep.results[orig_i] = generate_chart_ensemble_autoregressive(
                loaded_models,
                prep.chart_variants_per_chart[orig_i],
                weights,
                blend_mode=blend_mode,
                device=device,
                greedy=bool(rd.get("greedy", greedy)) if rd is not None else greedy,
                temperature=(
                    float(rd.get("temperature", temperature))
                    if rd is not None
                    else temperature
                ),
                top_p=float(rd.get("top_p", top_p)) if rd is not None else top_p,
                kind_preserving_top_p=(
                    bool(rd.get("kind_preserving_top_p", kind_preserving_top_p))
                    if rd is not None
                    else kind_preserving_top_p
                ),
                hold_start_bias=(
                    float(rd.get("hold_start_bias", hold_start_bias))
                    if rd is not None
                    else hold_start_bias
                ),
                enforce_validity=enforce_validity,
                repetition_penalty_base=(
                    float(rd.get("repetition_penalty_base", repetition_penalty_base))
                    if rd is not None
                    else repetition_penalty_base
                ),
                hold_chain_penalty=(
                    float(rd.get("hold_chain_penalty", hold_chain_penalty))
                    if rd is not None
                    else hold_chain_penalty
                ),
                streak_penalty=(
                    float(rd.get("streak_penalty", streak_penalty))
                    if rd is not None
                    else streak_penalty
                ),
                crossover_penalty=(
                    float(rd.get("crossover_penalty", crossover_penalty))
                    if rd is not None
                    else crossover_penalty
                ),
                crossover_deadband=(
                    float(rd.get("crossover_deadband", cd_default))
                    if rd is not None
                    else cd_default
                ),
                doublestep_penalty=(
                    float(rd.get("doublestep_penalty", doublestep_penalty))
                    if rd is not None
                    else doublestep_penalty
                ),
                extreme_twist_penalty=(
                    float(rd.get("extreme_twist_penalty", extreme_twist_penalty))
                    if rd is not None
                    else extreme_twist_penalty
                ),
                s1_hold_prior_alpha=(
                    float(rd.get("s1_hold_prior_alpha", s1_hold_prior_alpha))
                    if rd is not None
                    else s1_hold_prior_alpha
                ),
                s1_hold_prior_center=(
                    float(rd.get("s1_hold_prior_center", s1_hold_prior_center))
                    if rd is not None
                    else s1_hold_prior_center
                ),
                s1_hold_prior_jump_guard=(
                    str(rd.get("s1_hold_prior_jump_guard", jump_guard_default))
                    if rd is not None
                    else jump_guard_default
                ),
                s1_hold_end_alpha=(
                    float(rd.get("s1_hold_end_alpha", he_alpha_default))
                    if rd is not None
                    else he_alpha_default
                ),
                s1_hold_end_center=(
                    float(rd.get("s1_hold_end_center", he_center_default))
                    if rd is not None
                    else he_center_default
                ),
                s1_jump_prior_alpha=(
                    float(rd.get("s1_jump_prior_alpha", jp_alpha_default))
                    if rd is not None
                    else jp_alpha_default
                ),
                s1_jump_prior_center=(
                    float(rd.get("s1_jump_prior_center", jp_center_default))
                    if rd is not None
                    else jp_center_default
                ),
                s2a_logodds_beta=(
                    float(rd.get("s2a_logodds_beta", s2a_beta_default))
                    if rd is not None
                    else s2a_beta_default
                ),
                s2a_kind_pool_weight=(
                    float(rd.get("s2a_kind_pool_weight", s2a_pool_default))
                    if rd is not None
                    else s2a_pool_default
                ),
                s2a_kind_pool_mode=(
                    str(rd.get("s2a_kind_pool_mode", s2a_pool_mode_default))
                    if rd is not None
                    else s2a_pool_mode_default
                ),
                s1_hold_rate_control=(
                    float(rd.get("s1_hold_rate_control", s1_rc_default))
                    if rd is not None
                    else s1_rc_default
                ),
                s1_hold_rc_gate=(
                    float(rd.get("s1_hold_rc_gate", s1_rc_gate_default))
                    if rd is not None
                    else s1_rc_gate_default
                ),
                seed=prep.resolved_seeds[orig_i],
                precision=precision,
                freerun_cache_mode=cache_mode,
                note_kind_rate_control=(
                    bool(rd.get("note_kind_rate_control", note_kind_rate_control))
                    if rd is not None
                    else note_kind_rate_control
                ),
                note_kind_temperature=(
                    float(rd.get("note_kind_temperature", note_kind_temperature))
                    if rd is not None
                    else note_kind_temperature
                ),
                meta_stacker=meta_stacker,
                compile_step=False,
                weight_int8=weight_int8,
                hold_lookahead=(
                    int(rd.get("hold_lookahead", h_la)) if rd is not None else h_la
                ),
                mbr_beam=(int(rd.get("mbr_beam", k_la)) if rd is not None else k_la),
                mbr_use_marginal=(
                    bool(rd.get("mbr_use_marginal", mbr_use_marginal))
                    if rd is not None
                    else mbr_use_marginal
                ),
                hold_lookahead_margin=(
                    float(rd.get("hold_lookahead_margin", margin_la))
                    if rd is not None
                    else margin_la
                ),
                diverse_hold_states=(
                    bool(rd.get("diverse_hold_states", diverse_hold_states))
                    if rd is not None
                    else diverse_hold_states
                ),
                hold_lookahead_top_m=(
                    int(rd.get("hold_lookahead_top_m", top_m_la))
                    if rd is not None
                    else top_m_la
                ),
                beam_config=eff_row_beam_cfg,
            )
            if outer_logp is not None and row_lp_buf:
                mean_logps[orig_i] = row_lp_buf[-1]
    if outer_logp is not None:
        outer_logp.extend(mean_logps)
    return [
        r if r is not None else np.zeros(0, dtype=np.int64)
        for r in prep.results[: prep.real_n_total]
    ]
