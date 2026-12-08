"""Per-step feature packing, model stepping, diagnostics, and state advancement."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, cast

import numpy as np
import torch

from stepcovnet import runtime
from stepcovnet.selection import hold_state, motif
from stepcovnet.selection import meta_stacker as meta_stacker_mod
from stepcovnet.selection.evaluation import (
    ensemble_prepare,
    sampling,
    static_runners,
)
from stepcovnet.selection.evaluation import fused_runner as fused_runner_mod


def build_step_aux_and_v3_inputs(
    prep: ensemble_prepare.EnsembleBatchPrep,
    t: int,
    *,
    active_mask: np.ndarray,
    is_last_arr: np.ndarray,
    generated_lists: Sequence[list[int]],
    consec_du_hists: Sequence[list[int]],
    holding_mat: np.ndarray,
    last_active_mat: np.ndarray,
    has_active_mat: np.ndarray,
    foot_states: Sequence[hold_state.FootStanceState],
    legal_np: np.ndarray,
    crossed_full_np: np.ndarray,
    need_legal_mask: bool,
    need_crossed_mask: bool,
) -> tuple[list[np.ndarray], list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Assemble step-``t`` auxiliary feature arrays, motif-v3 candidates, and masks."""
    real_b_cnt = prep.real_b_cnt
    rec_feats_b = (
        [
            hold_state.panel_recency_features(
                last_active_mat[b], has_active_mat[b], float(prep.beats_pad[b, t])
            )
            if active_mask[b]
            else None
            for b in range(real_b_cnt)
        ]
        if prep.need_any_rec
        else None
    )
    foot_feats_b = (
        [
            hold_state.foot_stance_features(foot_states[b]) if active_mask[b] else None
            for b in range(real_b_cnt)
        ]
        if prep.need_any_foot
        else None
    )

    aux_np_by_grp: list[np.ndarray] = []
    for grp in prep.aux_groups:
        aux_step_np = grp["aux_step_np"]
        aux_bases_b = grp["aux_bases_b"]
        hold_sl = grp["hold_sl"]
        rec_sl = grp["rec_sl"]
        mot_sl = grp["mot_sl"]
        foot_sl = grp["foot_sl"]
        m_idxs = grp["motif_idxs"]
        mot_sim = grp["motif_min_sim"]
        mot_ver = grp["motif_version"]
        for b in range(real_b_cnt):
            if not active_mask[b]:
                aux_step_np[b, 0].fill(0.0)
                continue
            row = aux_step_np[b, 0]
            row[:] = aux_bases_b[b][t]
            if hold_sl is not None:
                row[hold_sl[0] : hold_sl[1]] = holding_mat[b]
            if rec_sl is not None and rec_feats_b is not None:
                rf = rec_feats_b[b]
                assert rf is not None
                row[rec_sl[0] : rec_sl[1]] = rf
            if mot_sl is not None:
                m_idx = m_idxs[b]
                if m_idx is not None:
                    row[mot_sl[0] : mot_sl[1]] = motif.motif_features_for_step(
                        t,
                        generated_lists[b],
                        m_idx,
                        min_sim=mot_sim,
                        version=mot_ver,
                    )
            if foot_sl is not None and foot_feats_b is not None:
                ff = foot_feats_b[b]
                assert ff is not None
                row[foot_sl[0] : foot_sl[1]] = ff
        aux_np_by_grp.append(aux_step_np)

    v3_np_by_grp: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for grp in prep.v3_groups:
        cf_np = grp["cf_np"]
        ct_np = grp["ct_np"]
        cv_np = grp["cv_np"]
        m_idxs = grp["motif_idxs"]
        mot_sim = grp["motif_min_sim"]
        use_pc = grp["use_prev_cont"]
        use_rc = grp["use_rhythm_context"]
        cv_np[:real_b_cnt].fill(False)
        for b in range(real_b_cnt):
            if not active_mask[b]:
                continue
            m_idx = m_idxs[b]
            if m_idx is not None:
                motif.motif_v3_candidates_for_step(
                    t,
                    generated_lists[b],
                    m_idx,
                    min_sim=mot_sim,
                    include_prev_cont=use_pc,
                    include_rhythm_context=use_rc,
                    beats=prep.ref_charts[b].beats,
                    consec_du=consec_du_hists[b],
                    out_feats=cf_np[b, 0],
                    out_targets=ct_np[b, 0],
                    out_valid=cv_np[b, 0],
                )
        v3_np_by_grp.append((cf_np, ct_np, cv_np))

    if need_legal_mask or need_crossed_mask:
        for b in range(real_b_cnt):
            if not active_mask[b]:
                if need_legal_mask:
                    legal_np[b].fill(True)
                if need_crossed_mask:
                    crossed_full_np[b].fill(0.0)
                continue
            if need_legal_mask:
                hold_state.fill_valid_action_mask(
                    legal_np[b],
                    holding_mat[b],
                    is_last_step=bool(is_last_arr[b]),
                )
            if need_crossed_mask:
                meta_stacker_mod.fill_step_crossed_row(
                    crossed_full_np[b],
                    foot_states[b],
                    float(prep.beats_pad[b, t]),
                    float(prep.times_pad[b, t]),
                )
    return aux_np_by_grp, v3_np_by_grp


def run_ensemble_step_logits(
    prep: ensemble_prepare.EnsembleBatchPrep,
    t: int,
    *,
    fused_runner: fused_runner_mod.FusedEnsembleStepRunner | None,
    prev_tok_step_np: np.ndarray,
    aux_np_by_grp: Sequence[np.ndarray],
    v3_np_by_grp: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    legal_np: np.ndarray,
    crossed_full_np: np.ndarray,
    holding_mat: np.ndarray,
    is_last_arr: np.ndarray,
    foot_states: Sequence[hold_state.FootStanceState],
    logits_stack: torch.Tensor,
    weights: Sequence[float],
    weights_t: torch.Tensor,
    blend_mode: str,
    meta_stacker: meta_stacker_mod.CausalEnsembleMetaStacker | None,
    meta_hidden: torch.Tensor | None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Execute one step across either ``fused_runner`` or individual runners."""
    real_b_cnt = prep.real_b_cnt
    n_panels = holding_mat.shape[1]
    if meta_stacker is not None:
        prep.cpu_tail_np[:real_b_cnt, 0] = np.where(
            prep.n_steps_gt1, float(t) / prep.n_steps_denom, 0.0
        )
        prep.cpu_tail_np[:, 1] = prep.db_prev_norm_pad[:, t]
        prep.cpu_tail_np[:, 2] = prep.db_next_norm_pad[:, t]
        prep.cpu_tail_np[:real_b_cnt, 3 : 3 + n_panels] = holding_mat[:real_b_cnt]

    if fused_runner is not None:
        ens_logits_t = fused_runner.run_step(
            t,
            prev_tok_step_np,
            aux_np_by_grp,
            v3_np_by_grp,
            legal_np=legal_np,
            crossed_np=crossed_full_np,
            tail_np=prep.cpu_tail_np,
        )
        return ens_logits_t, fused_runner.logits_stack, meta_hidden

    prev_tok_t = torch.from_numpy(prev_tok_step_np).to(device)
    aux_t_by_grp = [
        torch.from_numpy(arr).to(device=device, dtype=prep.act_dtype)
        for arr in aux_np_by_grp
    ]
    v3_t_by_grp = [
        (
            torch.from_numpy(cf_arr).to(device=device, dtype=prep.act_dtype),
            torch.from_numpy(ct_arr).to(device),
            torch.from_numpy(cv_arr).to(device),
        )
        for cf_arr, ct_arr, cv_arr in v3_np_by_grp
    ]

    for mi, mp in enumerate(prep.member_prepared):
        aux_t = aux_t_by_grp[prep.member_aux_gidx[mi]]
        vg_idx = prep.member_v3_gidx[mi]
        if vg_idx is not None:
            cf_t, ct_t, cv_t = v3_t_by_grp[vg_idx]
        else:
            cf_t = ct_t = cv_t = None

        runner = mp["runner"]
        if runner is not None:
            step_l = runner.run_step(
                t, prev_tok_t, aux_t, cf_t=cf_t, ct_t=ct_t, cv_t=cv_t
            )
        else:
            dyn_c = mp["dyn_cache"]
            assert dyn_c is not None
            skw: dict[str, Any] = {"step_idx": t}
            if cf_t is not None:
                skw["motif_cand_feats"] = cf_t
                skw["motif_cand_targets"] = ct_t
                skw["motif_cand_valid"] = cv_t
            with runtime.autocast_context(device, prep.amp_dtype):
                out, next_c = cast(Any, mp["model"]).forward_step(
                    prev_tok_t, aux_t, dyn_c, **skw
                )
            mp["dyn_cache"] = next_c
            out_l = out["logits"]
            step_l = out_l[:, -1] if out_l.ndim == 3 else out_l
        logits_stack[:, mi, :].copy_(
            step_l if step_l.dtype == torch.float32 else step_l.float()
        )

    if meta_stacker is not None:
        progress_arr = np.where(
            prep.n_steps_arr > 1,
            float(t) / np.maximum(1, prep.n_steps_arr - 1),
            0.0,
        ).astype(np.float32)
        ens_logits_t, meta_hidden = meta_stacker.refine_step_logits_batched(
            logits_stack,
            weights=weights,
            holding=holding_mat,
            is_last_step=is_last_arr,
            progress=progress_arr,
            delta_beat_prev=prep.db_prev_pad[:, t],
            delta_beat_next=prep.db_next_pad[:, t],
            diff_onehot=prep.diff_onehot,
            foot_states=foot_states,
            step_beats=prep.beats_pad[:, t],
            step_times_sec=prep.times_pad[:, t],
            hidden=meta_hidden,
            precomputed_legal_np=legal_np,
            precomputed_crossed_np=crossed_full_np,
            precomputed_tail_np=prep.cpu_tail_np,
        )
    elif blend_mode == "logits":
        ens_logits_t = torch.sum(logits_stack * weights_t, dim=1)
    else:
        probs_m = torch.softmax(logits_stack, dim=-1)
        blended_p = torch.sum(probs_m * weights_t, dim=1).clamp(min=1e-12)
        ens_logits_t = torch.log(blended_p)
    return ens_logits_t, logits_stack, meta_hidden


def report_nonfinite_step_diagnostics(
    prep: ensemble_prepare.EnsembleBatchPrep,
    t: int,
    *,
    ens_logits_np: np.ndarray,
    diag_logits_src: torch.Tensor,
    crossed_full_np: np.ndarray,
    fused_runner: fused_runner_mod.FusedEnsembleStepRunner | None,
    meta_stacker: meta_stacker_mod.CausalEnsembleMetaStacker | None,
    used_fused_hit: bool,
    compile_step_inductor: bool,
    reported_ens_nonfinite: bool,
    reported_nonfinite_members: set[int],
) -> bool:
    """Emit once-per-run diagnostics if combined or per-member logits go non-finite."""
    real_b_cnt = prep.real_b_cnt
    if not np.isfinite(ens_logits_np[:real_b_cnt]).all():
        if not reported_ens_nonfinite:
            reported_ens_nonfinite = True
            static_runners.STATIC_STEP_RUNNER_STATS["nonfinite_events"] += 1
            print(
                f"[NUMERICAL WARNING] non-finite ens_logits_t "
                f"(meta_stacker={meta_stacker is not None}) at t={t} "
                f"(B={prep.b_cnt}, L={prep.bucket_len})",
                flush=True,
            )
            bad_rows = [
                b for b in range(real_b_cnt) if not np.isfinite(ens_logits_np[b]).all()
            ]
            tail_ok = bool(np.isfinite(prep.cpu_tail_np[:real_b_cnt]).all())
            crossed_ok = bool(np.isfinite(crossed_full_np[:real_b_cnt]).all())
            logits_ok = bool(torch.isfinite(diag_logits_src[:real_b_cnt]).all().item())
            hid_ok = (
                bool(torch.isfinite(fused_runner.meta_hidden_buf).all().item())
                if (
                    fused_runner is not None
                    and fused_runner.meta_hidden_buf is not None
                )
                else True
            )
            eager_ok: bool | None = None
            if (
                meta_stacker is not None
                and fused_runner is not None
                and meta_stacker._gpu_weights_t is not None
                and meta_stacker._gpu_note_kind_onehot is not None
                and meta_stacker._gpu_active_panel_frac is not None
                and meta_stacker._gpu_rank_norm is not None
                and fused_runner.legal_buf is not None
                and fused_runner.crossed_buf is not None
                and fused_runner.tail_buf is not None
                and fused_runner.meta_hidden_buf is not None
            ):
                eager_out, _ = meta_stacker._refine_step_logits_from_gpu_inputs(
                    fused_runner.logits_stack,
                    w_t=meta_stacker._gpu_weights_t,
                    nk_onehot=meta_stacker._gpu_note_kind_onehot,
                    act_frac=meta_stacker._gpu_active_panel_frac,
                    rank_norm=meta_stacker._gpu_rank_norm,
                    legal_t=fused_runner.legal_buf,
                    crossed_full=fused_runner.crossed_buf,
                    cpu_tail_t=fused_runner.tail_buf,
                    hidden_t=torch.zeros_like(fused_runner.meta_hidden_buf),
                )
                eager_ok = bool(torch.isfinite(eager_out[:real_b_cnt]).all().item())
            print(
                f"[NUMERICAL DIAG] bad_rows={bad_rows} tail_ok={tail_ok} "
                f"crossed_ok={crossed_ok} logits_ok={logits_ok} hid_ok={hid_ok} "
                f"eager_ok={eager_ok} hit={used_fused_hit} "
                f"compile={bool(compile_step_inductor)}",
                flush=True,
            )
        for mi_chk, mp_chk in enumerate(prep.member_prepared):
            if mi_chk in reported_nonfinite_members:
                continue
            if not torch.isfinite(diag_logits_src[:, mi_chk, :]).all():
                reported_nonfinite_members.add(mi_chk)
                mode_tag = (
                    "fused"
                    if fused_runner is not None
                    else ("graph" if mp_chk["runner"] is not None else "dyn")
                )
                print(
                    f"[NUMERICAL WARNING] non-finite logits from member {mi_chk} "
                    f"({type(mp_chk['model']).__name__}) at t={t} "
                    f"(B={prep.b_cnt}, L={prep.bucket_len}, mode={mode_tag})",
                    flush=True,
                )
    return reported_ens_nonfinite


def sample_step_and_advance_state(
    prep: ensemble_prepare.EnsembleBatchPrep,
    t: int,
    *,
    ens_logits_np: np.ndarray,
    active_mask: np.ndarray,
    is_last_arr: np.ndarray,
    rngs: Sequence[np.random.Generator],
    rate_ctrls: Sequence[sampling.NoteKindRateController | None],
    generated_lists: Sequence[list[int]],
    prev_tok_np: np.ndarray,
    consec_du_hists: Sequence[list[int]],
    holding_mat: np.ndarray,
    last_active_mat: np.ndarray,
    has_active_mat: np.ndarray,
    foot_states: list[hold_state.FootStanceState],
    legal_np: np.ndarray,
    crossed_full_np: np.ndarray,
    greedy: bool,
    temperature: float,
    top_p: float,
    kind_preserving_top_p: bool,
    hold_start_bias: float,
    enforce_validity: bool,
    repetition_penalty_base: float,
    hold_chain_penalty: float,
    crossover_penalty: float,
    doublestep_penalty: float,
    s1_hold_prior_alpha: float = sampling.DEFAULT_S1_HOLD_PRIOR_ALPHA,
    s1_hold_prior_center: float = sampling.DEFAULT_S1_HOLD_PRIOR_CENTER,
    s1_hold_prior_jump_guard: str = sampling.DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD,
    s1_hold_end_alpha: float = sampling.DEFAULT_S1_HOLD_END_ALPHA,
    s1_hold_end_center: float = sampling.DEFAULT_S1_HOLD_END_CENTER,
    note_kind_temperature: float = 1.0,
    row_decoding: Sequence[dict[str, Any] | None] | None = None,
    forced_choices: Mapping[int, int] | None = None,
) -> None:
    """Finalize step-``t`` sampled arrow codes and advance per-chart stateful masks."""
    for b in range(prep.real_b_cnt):
        if not active_mask[b]:
            continue
        ch = prep.ref_charts[b]
        rc = rate_ctrls[b]
        if forced_choices is not None and b in forced_choices:
            code = int(forced_choices[b])
        else:
            row_logits = ens_logits_np[b]
            if rc is not None:
                row_logits = rc.apply(
                    row_logits,
                    holding=holding_mat[b],
                    delta_beat_next=float(ch.delta_beat_next[t]),
                    foot_state=foot_states[b],
                    step_beat=float(ch.beats[t]),
                    step_time_sec=float(ch.times_sec[t]),
                    legal_mask=legal_np[b] if enforce_validity else None,
                    precomputed_crossed_mask=crossed_full_np[b]
                    if rc.crossover_deadband > 0.0
                    else None,
                    s1_hold_prob=(
                        sampling.get_s1_hold_prob_at_step(ch.s1_hold_start_probs, t)
                        if rc.s1_hold_rc_gate > 0.0
                        else None
                    ),
                )
            rd = row_decoding[b] if row_decoding is not None else None
            row_greedy = bool(rd.get("greedy", greedy)) if rd is not None else greedy
            row_temperature = (
                float(rd.get("temperature", temperature))
                if rd is not None
                else temperature
            )
            row_top_p = float(rd.get("top_p", top_p)) if rd is not None else top_p
            row_kind_top_p = (
                bool(rd.get("kind_preserving_top_p", kind_preserving_top_p))
                if rd is not None
                else kind_preserving_top_p
            )
            row_s1_alpha = (
                float(rd.get("s1_hold_prior_alpha", s1_hold_prior_alpha))
                if rd is not None
                else s1_hold_prior_alpha
            )
            row_s1_center = (
                float(rd.get("s1_hold_prior_center", s1_hold_prior_center))
                if rd is not None
                else s1_hold_prior_center
            )
            row_s1_jump_guard = (
                str(rd.get("s1_hold_prior_jump_guard", s1_hold_prior_jump_guard))
                if rd is not None
                else s1_hold_prior_jump_guard
            )
            row_hold_bias = (
                float(rd.get("hold_start_bias", hold_start_bias))
                if rd is not None
                else hold_start_bias
            )
            row_s1_prior_bias = sampling.compute_s1_hold_prior_bias(
                ch.s1_hold_start_probs,
                t,
                alpha=row_s1_alpha,
                center=row_s1_center,
            )
            row_s1_he_alpha = (
                float(rd.get("s1_hold_end_alpha", s1_hold_end_alpha))
                if rd is not None
                else s1_hold_end_alpha
            )
            row_s1_he_center = (
                float(rd.get("s1_hold_end_center", s1_hold_end_center))
                if rd is not None
                else s1_hold_end_center
            )
            row_s1_he_bias = sampling.compute_s1_hold_end_bias(
                getattr(ch, "s1_hold_end_probs", None),
                t,
                holding=holding_mat[b],
                alpha=row_s1_he_alpha,
                center=row_s1_he_center,
            )
            row_rep_penalty = (
                float(rd.get("repetition_penalty_base", repetition_penalty_base))
                if rd is not None
                else repetition_penalty_base
            )
            row_hold_chain = (
                float(rd.get("hold_chain_penalty", hold_chain_penalty))
                if rd is not None
                else hold_chain_penalty
            )
            row_crossover = (
                float(rd.get("crossover_penalty", crossover_penalty))
                if rd is not None
                else crossover_penalty
            )
            row_doublestep = (
                float(rd.get("doublestep_penalty", doublestep_penalty))
                if rd is not None
                else doublestep_penalty
            )
            row_nk_temp = (
                float(rd.get("note_kind_temperature", note_kind_temperature))
                if rd is not None
                else note_kind_temperature
            )
            code = sampling.finalize_step_choice(
                row_logits,
                generated=generated_lists[b],
                holding=holding_mat[b],
                is_last_step=bool(is_last_arr[b]),
                rng=rngs[b],
                greedy=row_greedy,
                temperature=row_temperature,
                top_p=row_top_p,
                kind_preserving_top_p=row_kind_top_p,
                hold_start_bias=row_hold_bias,
                enforce_validity=enforce_validity,
                repetition_penalty_base=row_rep_penalty,
                beats=ch.beats,
                t_idx=t,
                hold_chain_penalty=row_hold_chain,
                foot_state=foot_states[b],
                times_sec=ch.times_sec,
                crossover_penalty=row_crossover,
                doublestep_penalty=row_doublestep,
                precomputed_legal_mask=legal_np[b] if enforce_validity else None,
                precomputed_crossed_mask=crossed_full_np[b]
                if row_crossover != 0.0
                else None,
                note_kind_temperature=row_nk_temp,
                s1_hold_prior_bias=row_s1_prior_bias,
                s1_hold_prior_jump_guard=row_s1_jump_guard,
                s1_hold_end_bias=row_s1_he_bias,
            )
        generated_lists[b].append(code)
        prev_tok_np[b, 0] = code
        consec_du_hists[b].append(motif.update_consec_du(consec_du_hists[b][-1], code))
        holding_mat[b] = hold_state.update_hold_state(holding_mat[b], code)
        last_active_mat[b], has_active_mat[b] = hold_state.update_panel_recency_state(
            last_active_mat[b],
            has_active_mat[b],
            code,
            float(ch.beats[t]),
        )
        foot_states[b] = hold_state.update_foot_stance_state(
            foot_states[b],
            code,
            float(ch.beats[t]),
            float(ch.times_sec[t]),
        )
        if rc is not None:
            rc.update(code, is_crossover=hold_state.is_crossed_stance(foot_states[b]))


def log_collapse_diagnostics_if_needed(
    prep: ensemble_prepare.EnsembleBatchPrep,
    *,
    reported_ens_nonfinite: bool,
    diag_member_tops: Sequence[Sequence[int]],
    diag_member_stds: Sequence[Sequence[float]],
    fused: bool,
) -> None:
    """Emit diagnostic logs if any generated non-trivial chart exhibits token collapse."""
    for orig_i in prep.real_nonempty:
        cand_codes = prep.results[orig_i]
        if cand_codes is None or cand_codes.size < 50:
            continue
        uniq_n = int(np.unique(cand_codes).size)
        run_n = fused_runner_mod.max_identical_run(cand_codes)
        if uniq_n <= 2 or run_n >= 40:
            fused_runner_mod.log_ensemble_collapse_diagnostic(
                codes=cand_codes,
                max_run=run_n,
                ens_nonfinite=reported_ens_nonfinite,
                member_prepared=prep.member_prepared,
                diag_member_tops=diag_member_tops,
                diag_member_stds=diag_member_stds,
                fused=fused,
            )
            break


__all__ = [
    "build_step_aux_and_v3_inputs",
    "log_collapse_diagnostics_if_needed",
    "report_nonfinite_step_diagnostics",
    "run_ensemble_step_logits",
    "sample_step_and_advance_state",
]
