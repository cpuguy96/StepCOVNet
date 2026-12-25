"""Batched and single-chart ensemble autoregressive generation."""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch import nn

from stepcovnet.stacking import meta_stacker as meta_stacker_mod
from stepcovnet.stage2 import config, constants, datasets, hold_state, playability
from stepcovnet.stage2 import weight_int8 as weight_int8_mod
from stepcovnet.stage2.evaluation import (
    ensemble_generate_single,
    ensemble_prepare,
    ensemble_runners,
    ensemble_step,
    hold_lookahead_biomech,
    sampling,
)
from stepcovnet.stage2.evaluation import hold_lookahead as hold_lookahead_mod

generate_chart_ensemble_autoregressive = (
    ensemble_generate_single.generate_chart_ensemble_autoregressive
)


@torch.inference_mode()
def generate_charts_ensemble_autoregressive_batched(
    loaded_models: Sequence[tuple[nn.Module, config.SelectionExperimentConfig]],
    chart_variants_per_chart: Sequence[Sequence[datasets.SelectionChart]],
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
    seeds: Sequence[int] | None = None,
    seed: int = 42,
    precision: str | None = None,
    freerun_cache_mode: str = "auto",
    note_kind_rate_control: bool = False,
    note_kind_temperature: float = 1.0,
    meta_stacker: meta_stacker_mod.CausalEnsembleMetaStacker | None = None,
    compile_step: bool = True,
    compile_step_inductor: bool = False,
    weight_int8: bool = False,
    per_chart_decoding: Sequence[dict[str, Any] | None] | None = None,
    hold_lookahead: int = 0,
    mbr_beam: int = 4,
    mbr_use_marginal: bool = True,
    hold_lookahead_margin: float = 0.0,
    diverse_hold_states: bool = False,
    hold_lookahead_top_m: int = 0,
    beam_config: hold_lookahead_biomech.LookaheadBeamConfig | None = None,
) -> list[np.ndarray]:
    """Autoregressively decode multiple charts simultaneously with a weighted ensemble.

    Reuses precomputed per-chart auxiliary features, motif indices, audio pooling,
    and GPU forward passes across ensemble members sharing configs, using static-
    bucketed CUDA Graph step runners on CUDA for minimal dispatch overhead while
    branching dynamically only on triggered lookahead steps.

    Args:
        loaded_models: Sequence of ``(model, experiment_config)`` pairs.
        chart_variants_per_chart: Outer sequence of length ``B`` (charts), inner
            sequence of length ``M`` (aligned variants matching ``loaded_models``).
        weights: Normalized positive model weights summing to 1.0.
        blend_mode: ``"probs"`` or ``"logits"`` (used when ``meta_stacker`` is None).
        device: Compute device.
        greedy: Argmax when True; nucleus sampling otherwise.
        temperature: Sampling temperature when ``greedy=False``.
        top_p: Nucleus threshold when ``greedy=False``.
        kind_preserving_top_p: Preserve unclipped note-kind marginals before
            within-kind ``top_p`` truncation during stochastic sampling.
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
        seeds: Optional per-chart sampling RNG seeds (defaults to ``seed + i``).
        seed: Base sampling RNG seed used when ``seeds`` is None.
        precision: Optional inference precision (``"fp32"``, ``"bf16"``,
            ``"fp16"``, ``"auto"``).
        freerun_cache_mode: Incremental caching mode (``"auto"``, ``"exact"``,
            or ``"off"``).
        note_kind_rate_control: When True and ``greedy=False``, apply bounded
            difficulty-conditioned proportional control over hold-start and
            jump rates.
        note_kind_temperature: Independent softmax temperature ``T_nk`` for
            note-kind marginals (``1.0`` preserves exact unsharpened marginals).
        meta_stacker: Optional trained :class:`CausalEnsembleMetaStacker`.
        compile_step: When True on CUDA, capture static-bucket CUDA Graphs
            (with ``torch.compile`` where beneficial) per member.
        compile_step_inductor: When True alongside ``compile_step=True``,
            Inductor-compile ensemble members and combiner inside the fused
            CUDAGraph (auto-enabled for repeated buckets or long-seq buckets).
        hold_lookahead: Constrained hold-state lookahead horizon ``H >= 0``
            (``0`` disables lookahead and keeps the exact baseline path).
        mbr_beam: Candidate beam width ``K >= 1`` used during lookahead.
        mbr_use_marginal: Aggregate horizon paths via MBR marginalization
            when True or MAP path max when False.
        hold_lookahead_margin: Log-probability gap gate above which lookahead
            is skipped (``0.0`` branches whenever hold states diverge).
        diverse_hold_states: Prefer one candidate per distinct next hold state.
        hold_lookahead_top_m: Optional surrogate member cap ``M >= 0`` for
            ``H``-step lookahead rollouts (``0`` = all members).
        beam_config: Optional Phase 1F :class:`LookaheadBeamConfig` controlling
            in-beam ``T_nk``, kind-aware triggering/diversity, O(1) biomech
            penalty, and Klein-4 motif critic (``None`` disables all).

    Returns:
        List of generated int64 arrow code arrays aligned with
        ``chart_variants_per_chart``.
    """
    if per_chart_decoding is not None and len(per_chart_decoding) != len(
        chart_variants_per_chart
    ):
        raise ValueError(
            f"per_chart_decoding length ({len(per_chart_decoding)}) must match "
            f"chart_variants_per_chart ({len(chart_variants_per_chart)})"
        )
    h_la, k_la, margin_la, _ = sampling.validate_hold_lookahead_options(
        hold_lookahead,
        mbr_beam,
        hold_lookahead_margin=hold_lookahead_margin,
        mbr_mode="mbr" if mbr_use_marginal else "map",
    )
    top_m_la = hold_lookahead_mod.validate_hold_lookahead_top_m(hold_lookahead_top_m)
    beam_cfg = None if beam_config is None else beam_config.validated()
    cd_default = sampling.validate_crossover_deadband(crossover_deadband)
    jump_guard_default = sampling.validate_s1_hold_prior_jump_guard(
        s1_hold_prior_jump_guard
    )
    he_alpha_default, he_center_default = sampling.validate_s1_hold_end_params(
        s1_hold_end_alpha, s1_hold_end_center
    )
    s2a_beta_default = sampling.validate_s2a_logodds_beta(s2a_logodds_beta)
    s2a_pool_default = sampling.validate_s2a_pool_weight(s2a_kind_pool_weight)
    s2a_pool_mode_default = sampling.validate_s2a_pool_mode(s2a_kind_pool_mode)
    et_pen_default = sampling.validate_extreme_twist_penalty(extreme_twist_penalty)
    s1_rc_default = sampling.validate_s1_hold_rate_control(s1_hold_rate_control)
    s1_rc_gate_default = sampling.validate_s1_hold_rc_gate(s1_hold_rc_gate)
    any_lookahead_active = (h_la > 0 and k_la > 1) or (
        per_chart_decoding is not None
        and any(
            int((rd or {}).get("hold_lookahead", h_la)) > 0
            and int((rd or {}).get("mbr_beam", k_la)) > 1
            for rd in per_chart_decoding
        )
    )
    eff_compile_step = compile_step
    eff_compile_inductor = compile_step_inductor
    cache_mode = sampling.validate_freerun_cache_mode(freerun_cache_mode)
    stack = contextlib.ExitStack()
    if weight_int8:
        stack.enter_context(
            weight_int8_mod.selection_weight_int8_scope(
                [m for m, _ in loaded_models], enabled=True
            )
        )
    try:
        prep = ensemble_prepare.prepare_ensemble_batch(
            loaded_models,
            chart_variants_per_chart,
            weights,
            blend_mode=blend_mode,
            device=device,
            seeds=seeds,
            seed=seed,
            precision=precision,
            cache_mode=cache_mode,
            meta_stacker=meta_stacker,
            compile_step=eff_compile_step,
            compile_step_inductor=eff_compile_inductor,
            weight_int8=weight_int8,
        )
        if prep is None:
            logp_col = sampling.get_active_step_logp_collector()
            if logp_col is not None:
                logp_col.extend([None] * len(chart_variants_per_chart))
            return [np.zeros(0, dtype=np.int64) for _ in chart_variants_per_chart]

        if not prep.all_use_fast_step:
            return ensemble_generate_single.run_serial_fallback(
                prep,
                loaded_models=loaded_models,
                weights=weights,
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
                cd_default=cd_default,
                doublestep_penalty=doublestep_penalty,
                extreme_twist_penalty=et_pen_default,
                s1_hold_prior_alpha=s1_hold_prior_alpha,
                s1_hold_prior_center=s1_hold_prior_center,
                jump_guard_default=jump_guard_default,
                he_alpha_default=he_alpha_default,
                he_center_default=he_center_default,
                jp_alpha_default=s1_jump_prior_alpha,
                jp_center_default=s1_jump_prior_center,
                s2a_beta_default=s2a_beta_default,
                s2a_pool_default=s2a_pool_default,
                s2a_pool_mode_default=s2a_pool_mode_default,
                s1_rc_default=s1_rc_default,
                s1_rc_gate_default=s1_rc_gate_default,
                precision=precision,
                cache_mode=cache_mode,
                note_kind_rate_control=note_kind_rate_control,
                note_kind_temperature=note_kind_temperature,
                meta_stacker=meta_stacker,
                weight_int8=weight_int8,
                h_la=h_la,
                k_la=k_la,
                mbr_use_marginal=mbr_use_marginal,
                margin_la=margin_la,
                diverse_hold_states=diverse_hold_states,
                top_m_la=top_m_la,
                per_chart_decoding=per_chart_decoding,
                beam_config=beam_cfg,
            )

        m_cnt = len(loaded_models)
        real_b_cnt = prep.real_b_cnt
        b_cnt = prep.b_cnt
        row_decoding = (
            [
                per_chart_decoding[orig_i] if orig_i < prep.real_n_total else None
                for orig_i in prep.nonempty_orig
            ]
            if per_chart_decoding is not None
            else None
        )
        reported_nonfinite_members: set[int] = set()
        reported_ens_nonfinite = False
        diag_b_idx = max(range(real_b_cnt), key=lambda bi: prep.ref_charts[bi].n_steps)
        diag_n_steps = int(prep.ref_charts[diag_b_idx].n_steps)
        diag_member_tops: list[list[int]] = [[] for _ in prep.member_prepared]
        diag_member_stds: list[list[float]] = [[] for _ in prep.member_prepared]
        generated_lists: list[list[int]] = [[] for _ in range(real_b_cnt)]
        logp_col = sampling.get_active_step_logp_collector()
        logp_accs: list[sampling.StepLogpAccumulator] | None = (
            [sampling.StepLogpAccumulator() for _ in range(real_b_cnt)]
            if logp_col is not None
            else None
        )
        consec_du_hists: list[list[int]] = [[0] for _ in range(real_b_cnt)]
        rngs = [
            np.random.default_rng(prep.resolved_seeds[prep.nonempty_orig[b]])
            for b in range(real_b_cnt)
        ]
        rate_ctrls = ensemble_step.init_batched_rate_controllers(
            prep,
            row_decoding=row_decoding,
            note_kind_rate_control=note_kind_rate_control,
            greedy=greedy,
            cd_default=cd_default,
            s1_rc_default=s1_rc_default,
            s1_rc_gate_default=s1_rc_gate_default,
        )
        holding_mat = np.zeros((b_cnt, constants.N_PANELS), dtype=np.float32)
        last_active_mat = np.zeros((real_b_cnt, constants.N_PANELS), dtype=np.float64)
        has_active_mat = np.zeros((real_b_cnt, constants.N_PANELS), dtype=bool)
        foot_states = [hold_state.FootStanceState() for _ in range(real_b_cnt)]
        need_facing_states = et_pen_default > 0.0 or (
            row_decoding is not None
            and any(
                float((rd or {}).get("extreme_twist_penalty", et_pen_default)) > 0.0
                for rd in row_decoding
            )
        )
        facing_states: list[playability.BioMechState] | None = (
            [playability.BioMechState() for _ in range(real_b_cnt)]
            if need_facing_states
            else None
        )
        prev_tok_np = np.full((b_cnt, 1), constants.START_TOKEN_ID, dtype=np.int64)
        prev_tok_np[real_b_cnt:, 0] = constants.BLANK_TOKEN_ID

        if meta_stacker is not None:
            meta_stacker = meta_stacker.ensure_eval_on_device(device)
        meta_hidden: torch.Tensor | None = None
        weights_t = torch.tensor(weights, device=device, dtype=torch.float32).view(
            1, m_cnt, 1
        )
        logits_stack = torch.empty(
            (b_cnt, m_cnt, constants.N_ARROW_CLASSES),
            device=device,
            dtype=torch.float32,
        )
        need_legal_mask = bool(meta_stacker is not None or enforce_validity)
        need_crossed_mask = bool(
            meta_stacker is not None
            or crossover_penalty != 0.0
            or cd_default > 0.0
            or (
                row_decoding is not None
                and any(
                    float((rd or {}).get("crossover_penalty", crossover_penalty)) != 0.0
                    or float((rd or {}).get("crossover_deadband", cd_default)) > 0.0
                    for rd in row_decoding
                )
            )
        )
        legal_np = np.ones((b_cnt, constants.N_ARROW_CLASSES), dtype=bool)
        crossed_full_np = np.zeros((b_cnt, constants.N_ARROW_CLASSES), dtype=np.float32)

        fused_runner, used_fused_hit = ensemble_runners.setup_ensemble_runners(
            prep,
            loaded_models=loaded_models,
            weights=weights,
            blend_mode=blend_mode,
            meta_stacker=meta_stacker,
            device=device,
            compile_step=eff_compile_step,
            compile_step_inductor=eff_compile_inductor,
        )

        for t in range(prep.max_n):
            active_mask = t < prep.n_steps_arr
            is_last_arr = np.asarray(prep.n_steps_arr - 1 == t, dtype=bool)
            prev_tok_step_np = np.where(
                active_mask[:, None], prev_tok_np, constants.BLANK_TOKEN_ID
            )
            aux_np_by_grp, v3_np_by_grp = ensemble_step.build_step_aux_and_v3_inputs(
                prep,
                t,
                active_mask=active_mask,
                is_last_arr=is_last_arr,
                generated_lists=generated_lists,
                consec_du_hists=consec_du_hists,
                holding_mat=holding_mat,
                last_active_mat=last_active_mat,
                has_active_mat=has_active_mat,
                foot_states=foot_states,
                legal_np=legal_np,
                crossed_full_np=crossed_full_np,
                need_legal_mask=need_legal_mask,
                need_crossed_mask=need_crossed_mask,
            )
            ens_logits_t, diag_logits_src, meta_hidden = (
                ensemble_step.run_ensemble_step_logits(
                    prep,
                    t,
                    fused_runner=fused_runner,
                    prev_tok_step_np=prev_tok_step_np,
                    aux_np_by_grp=aux_np_by_grp,
                    v3_np_by_grp=v3_np_by_grp,
                    legal_np=legal_np,
                    crossed_full_np=crossed_full_np,
                    holding_mat=holding_mat,
                    is_last_arr=is_last_arr,
                    foot_states=foot_states,
                    logits_stack=logits_stack,
                    weights=weights,
                    weights_t=weights_t,
                    blend_mode=blend_mode,
                    meta_stacker=meta_stacker,
                    meta_hidden=meta_hidden,
                    device=device,
                )
            )
            ens_logits_np = (
                fused_runner.read_ens_logits_numpy()
                if fused_runner is not None
                else ens_logits_t.float().detach().cpu().numpy()
            )
            if t % 64 == 0 and t < diag_n_steps:
                diag_row = diag_logits_src[diag_b_idx]
                diag_pair = (
                    torch.stack(
                        [
                            diag_row.argmax(dim=-1).to(torch.float32),
                            diag_row.std(dim=-1),
                        ],
                        dim=0,
                    )
                    .cpu()
                    .numpy()
                )
                for mi_d in range(int(diag_pair.shape[1])):
                    diag_member_tops[mi_d].append(int(diag_pair[0, mi_d]))
                    diag_member_stds[mi_d].append(float(diag_pair[1, mi_d]))
            reported_ens_nonfinite = ensemble_step.report_nonfinite_step_diagnostics(
                prep,
                t,
                ens_logits_np=ens_logits_np,
                diag_logits_src=diag_logits_src,
                crossed_full_np=crossed_full_np,
                fused_runner=fused_runner,
                meta_stacker=meta_stacker,
                used_fused_hit=used_fused_hit,
                compile_step_inductor=eff_compile_inductor,
                reported_ens_nonfinite=reported_ens_nonfinite,
                reported_nonfinite_members=reported_nonfinite_members,
            )
            raw_ens_for_logp = (
                ens_logits_np[:real_b_cnt].copy() if logp_accs is not None else None
            )
            forced_choices: dict[int, int] | None = None
            if any_lookahead_active:
                source_caches = (
                    fused_runner.member_caches
                    if fused_runner is not None
                    else [
                        mp["runner"].cache
                        if mp["runner"] is not None
                        else mp["dyn_cache"]
                        for mp in prep.member_prepared
                    ]
                )
                eff_meta_hidden = (
                    fused_runner.meta_hidden_buf
                    if (fused_runner is not None and meta_stacker is not None)
                    else meta_hidden
                )
                forced_choices = hold_lookahead_mod.resolve_batched_lookahead_choices(
                    prep,
                    t,
                    ens_logits_np=ens_logits_np,
                    active_mask=active_mask,
                    is_last_arr=is_last_arr,
                    rate_ctrls=rate_ctrls,
                    generated_lists=generated_lists,
                    consec_du_hists=consec_du_hists,
                    holding_mat=holding_mat,
                    last_active_mat=last_active_mat,
                    has_active_mat=has_active_mat,
                    foot_states=foot_states,
                    legal_np=legal_np,
                    crossed_full_np=crossed_full_np,
                    meta_hidden_next=eff_meta_hidden,
                    weights=weights,
                    weights_t=weights_t,
                    blend_mode=blend_mode,
                    meta_stacker=meta_stacker,
                    device=device,
                    need_crossed_mask=need_crossed_mask,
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
                    extreme_twist_penalty=et_pen_default,
                    facing_states=facing_states,
                    s1_hold_prior_alpha=s1_hold_prior_alpha,
                    s1_hold_prior_center=s1_hold_prior_center,
                    note_kind_temperature=note_kind_temperature,
                    s1_hold_prior_jump_guard=jump_guard_default,
                    s1_hold_end_alpha=he_alpha_default,
                    s1_hold_end_center=he_center_default,
                    s1_jump_prior_alpha=s1_jump_prior_alpha,
                    s1_jump_prior_center=s1_jump_prior_center,
                    s2a_kind_pool_weight=s2a_pool_default,
                    s2a_kind_pool_mode=s2a_pool_mode_default,
                    streak_penalty=streak_penalty,
                    hold_lookahead_top_m=top_m_la,
                    source_caches=source_caches,
                    row_decoding=row_decoding,
                    beam_config=beam_cfg,
                )
            ensemble_step.sample_step_and_advance_state(
                prep,
                t,
                ens_logits_np=ens_logits_np,
                active_mask=active_mask,
                is_last_arr=is_last_arr,
                rngs=rngs,
                rate_ctrls=rate_ctrls,
                generated_lists=generated_lists,
                prev_tok_np=prev_tok_np,
                consec_du_hists=consec_du_hists,
                holding_mat=holding_mat,
                last_active_mat=last_active_mat,
                has_active_mat=has_active_mat,
                foot_states=foot_states,
                legal_np=legal_np,
                crossed_full_np=crossed_full_np,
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
                doublestep_penalty=doublestep_penalty,
                s1_hold_prior_alpha=s1_hold_prior_alpha,
                s1_hold_prior_center=s1_hold_prior_center,
                s1_hold_prior_jump_guard=jump_guard_default,
                s1_hold_end_alpha=he_alpha_default,
                s1_hold_end_center=he_center_default,
                s1_jump_prior_alpha=s1_jump_prior_alpha,
                s1_jump_prior_center=s1_jump_prior_center,
                s2a_logodds_beta=s2a_beta_default,
                s2a_kind_pool_weight=s2a_pool_default,
                s2a_kind_pool_mode=s2a_pool_mode_default,
                extreme_twist_penalty=et_pen_default,
                facing_states=facing_states,
                note_kind_temperature=note_kind_temperature,
                row_decoding=row_decoding,
                forced_choices=forced_choices,
            )
            if logp_accs is not None and raw_ens_for_logp is not None:
                for b in range(real_b_cnt):
                    if bool(active_mask[b]) and generated_lists[b]:
                        logp_accs[b].update(raw_ens_for_logp[b], generated_lists[b][-1])

        for b, orig_i in enumerate(prep.real_nonempty):
            prep.results[orig_i] = np.asarray(generated_lists[b], dtype=np.int64)
        if logp_col is not None and logp_accs is not None:
            stats_out: list[sampling.CandidateLogpStats | None] = [
                None
            ] * prep.real_n_total
            for b, orig_i in enumerate(prep.real_nonempty):
                stats_out[orig_i] = logp_accs[b].finalize()
            logp_col.extend(stats_out)
        ensemble_step.log_collapse_diagnostics_if_needed(
            prep,
            reported_ens_nonfinite=reported_ens_nonfinite,
            diag_member_tops=diag_member_tops,
            diag_member_stds=diag_member_stds,
            fused=(fused_runner is not None),
        )
        return [
            r if r is not None else np.zeros(0, dtype=np.int64)
            for r in prep.results[: prep.real_n_total]
        ]
    finally:
        stack.close()


__all__ = [
    "generate_charts_ensemble_autoregressive_batched",
    "generate_chart_ensemble_autoregressive",
]
