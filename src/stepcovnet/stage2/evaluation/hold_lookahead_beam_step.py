"""Batched beam forward-step helper for hold-state lookahead rollouts."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import numpy as np
import torch

from stepcovnet import runtime
from stepcovnet.stacking import meta_stacker as meta_stacker_mod
from stepcovnet.stage2 import constants, hold_state, motif
from stepcovnet.stage2.evaluation import (
    ensemble_prepare,
    hold_lookahead_runner,
    hold_lookahead_runner_pool,
    hold_lookahead_state,
)


def step_batched_beam_ensemble_logits(
    prep: ensemble_prepare.EnsembleBatchPrep,
    tau: int,
    *,
    beam_orig_b: list[int],
    beam_prev_tok: list[int],
    beam_gen: list[list[int]],
    beam_consec_du: list[list[int]],
    beam_holding: list[np.ndarray],
    beam_last_active: list[np.ndarray],
    beam_has_active: list[np.ndarray],
    beam_foot: list[hold_state.FootStanceState],
    beam_caches: list[dict[str, Any]],
    beam_meta_hidden: torch.Tensor | None,
    weights: Sequence[float],
    weights_t: torch.Tensor,
    blend_mode: str,
    meta_stacker: meta_stacker_mod.CausalEnsembleMetaStacker | None,
    device: torch.device,
    need_crossed_mask: bool,
    member_indices: Sequence[int] | None = None,
    surrogate_weights_t: torch.Tensor | None = None,
    active_runners: list[hold_lookahead_runner.StaticLookaheadStepRunner | None]
    | None = None,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]], torch.Tensor | None
]:
    """Run one batched forward pass across ``len(beam_orig_b)`` lookahead beams.

    When ``member_indices`` restricts the rollout to a top-``M`` surrogate
    subset (``len(member_indices) < len(prep.member_prepared)``), only those
    members and their feature groups are evaluated and blended with
    ``surrogate_weights_t`` via ``blend_mode``.
    """
    n_beams = len(beam_orig_b)
    m_total = len(prep.member_prepared)
    eff_indices = (
        tuple(range(m_total)) if member_indices is None else tuple(member_indices)
    )
    is_surrogate = len(eff_indices) < m_total
    needed_aux_grps = {prep.member_aux_gidx[mi] for mi in eff_indices}
    needed_v3_grps = {
        prep.member_v3_gidx[mi]
        for mi in eff_indices
        if prep.member_v3_gidx[mi] is not None
    }

    prev_tok_np = np.asarray(beam_prev_tok, dtype=np.int64).reshape(n_beams, 1)
    prev_tok_t = torch.from_numpy(prev_tok_np).to(device)

    aux_t_by_grp: dict[int, torch.Tensor] = {}
    for g_idx, grp in enumerate(prep.aux_groups):
        if g_idx not in needed_aux_grps:
            continue
        adim = int(grp["aux_step_np"].shape[2])
        aux_np = np.zeros((n_beams, 1, adim), dtype=np.float32)
        aux_bases_b = grp["aux_bases_b"]
        hold_sl = grp["hold_sl"]
        rec_sl = grp["rec_sl"]
        mot_sl = grp["mot_sl"]
        foot_sl = grp["foot_sl"]
        m_idxs = grp["motif_idxs"]
        mot_sim = grp["motif_min_sim"]
        mot_ver = grp["motif_version"]
        for bi, orig_b in enumerate(beam_orig_b):
            row = aux_np[bi, 0]
            row[:] = aux_bases_b[orig_b][tau]
            if hold_sl is not None:
                row[hold_sl[0] : hold_sl[1]] = beam_holding[bi]
            if rec_sl is not None:
                row[rec_sl[0] : rec_sl[1]] = hold_state.panel_recency_features(
                    beam_last_active[bi],
                    beam_has_active[bi],
                    float(prep.beats_pad[orig_b, tau]),
                )
            if mot_sl is not None:
                m_idx = m_idxs[orig_b]
                if m_idx is not None:
                    row[mot_sl[0] : mot_sl[1]] = motif.motif_features_for_step(
                        tau,
                        beam_gen[bi],
                        m_idx,
                        min_sim=mot_sim,
                        version=mot_ver,
                    )
            if foot_sl is not None:
                row[foot_sl[0] : foot_sl[1]] = hold_state.foot_stance_features(
                    beam_foot[bi]
                )
        aux_t_by_grp[g_idx] = torch.from_numpy(aux_np).to(
            device=device, dtype=prep.act_dtype
        )

    v3_t_by_grp: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for g_idx, grp in enumerate(prep.v3_groups):
        if g_idx not in needed_v3_grps:
            continue
        slots = int(grp["cf_np"].shape[2])
        cdim = int(grp["cf_np"].shape[3])
        cf_np = np.zeros((n_beams, 1, slots, cdim), dtype=np.float32)
        ct_np = np.zeros((n_beams, 1, slots, 4), dtype=np.int64)
        cv_np = np.zeros((n_beams, 1, slots), dtype=bool)
        m_idxs = grp["motif_idxs"]
        mot_sim = grp["motif_min_sim"]
        use_pc = grp["use_prev_cont"]
        use_rc = grp["use_rhythm_context"]
        for bi, orig_b in enumerate(beam_orig_b):
            m_idx = m_idxs[orig_b]
            if m_idx is not None:
                motif.motif_v3_candidates_for_step(
                    tau,
                    beam_gen[bi],
                    m_idx,
                    min_sim=mot_sim,
                    include_prev_cont=use_pc,
                    include_rhythm_context=use_rc,
                    beats=prep.ref_charts[orig_b].beats,
                    consec_du=beam_consec_du[bi],
                    out_feats=cf_np[bi, 0],
                    out_targets=ct_np[bi, 0],
                    out_valid=cv_np[bi, 0],
                )
        v3_t_by_grp[g_idx] = (
            torch.from_numpy(cf_np).to(device=device, dtype=prep.act_dtype),
            torch.from_numpy(ct_np).to(device),
            torch.from_numpy(cv_np).to(device),
        )

    m_eff = len(eff_indices)
    logits_stack = torch.empty(
        (n_beams, m_eff, constants.N_ARROW_CLASSES), device=device, dtype=torch.float32
    )
    next_caches: list[dict[str, Any]] = []
    used_runner_ids: set[int] = {id(r) for r in (active_runners or ()) if r is not None}
    for pos_i, mi in enumerate(eff_indices):
        mp = prep.member_prepared[mi]
        aux_t = aux_t_by_grp[prep.member_aux_gidx[mi]]
        vg_idx = prep.member_v3_gidx[mi]
        cf_t: torch.Tensor | None = None
        ct_t: torch.Tensor | None = None
        cv_t: torch.Tensor | None = None
        if vg_idx is not None:
            cf_t, ct_t, cv_t = v3_t_by_grp[vg_idx]
        step_l: torch.Tensor | None = None
        nxt_c: dict[str, Any] | None = None
        src_c = beam_caches[pos_i]
        if prep.compile_step and device.type == "cuda" and torch.cuda.is_available():
            runner = (
                active_runners[pos_i]
                if active_runners is not None and pos_i < len(active_runners)
                else None
            )
            runner_owns_cache = runner is not None and src_c is runner.cache
            if runner is None:
                cand_r = hold_lookahead_runner_pool.get_or_create_lookahead_runner(
                    mp,
                    src_c,
                    n_beams=n_beams,
                    bucket_len=prep.bucket_len,
                    device=device,
                    amp_dtype=prep.amp_dtype,
                    act_dtype=prep.act_dtype,
                    use_compile=bool(prep.compile_step_inductor),
                )
                if cand_r is not None and id(cand_r) not in used_runner_ids:
                    runner = cand_r
                    used_runner_ids.add(id(runner))
            if runner is not None:
                loaded_ok = runner_owns_cache or runner.load_from_cache(
                    src_c, n_beams=n_beams, step_idx=tau
                )
                if loaded_ok:
                    try:
                        step_l = runner.run_step(
                            tau,
                            prev_tok_t,
                            aux_t,
                            n_beams=n_beams,
                            cf_t=cf_t,
                            ct_t=ct_t,
                            cv_t=cv_t,
                        )
                        if active_runners is not None and pos_i < len(active_runners):
                            active_runners[pos_i] = runner
                            nxt_c = runner.cache
                        else:
                            # Isolate dynamic cache for callers outside batched rollout.
                            nxt_c = hold_lookahead_state.gather_freerun_cache(
                                mp["model"],
                                mp["exp"],
                                runner.cache,
                                list(range(n_beams)),
                                device=device,
                                step_idx=tau,
                            )
                    except Exception:  # noqa: BLE001
                        hold_lookahead_runner.LOOKAHEAD_STEP_RUNNER_STATS[
                            "fallbacks"
                        ] += 1
                        hold_lookahead_runner_pool.evict_single_lookahead_runner(
                            runner, device=device
                        )
                        if active_runners is not None and pos_i < len(active_runners):
                            active_runners[pos_i] = None
                        if runner_owns_cache:
                            # Do not feed a half-mutated static buffer to eager fallback.
                            raise
                        step_l = None
                        nxt_c = None
                elif active_runners is not None and pos_i < len(active_runners):
                    active_runners[pos_i] = None
        if step_l is None or nxt_c is None:
            skw: dict[str, Any] = {"step_idx": tau}
            if vg_idx is not None:
                skw["motif_cand_feats"] = cf_t
                skw["motif_cand_targets"] = ct_t
                skw["motif_cand_valid"] = cv_t
            with runtime.autocast_context(device, prep.amp_dtype):
                out, nxt_c = cast(Any, mp["model"]).forward_step(
                    prev_tok_t, aux_t, src_c, **skw
                )
            out_l = out["logits"]
            step_l = out_l[:, -1] if out_l.ndim == 3 else out_l
        assert step_l is not None and nxt_c is not None
        next_caches.append(nxt_c)
        logits_stack[:, pos_i, :].copy_(
            step_l if step_l.dtype == torch.float32 else step_l.float()
        )

    use_meta = meta_stacker is not None and not is_surrogate
    legal_np = np.ones((n_beams, constants.N_ARROW_CLASSES), dtype=bool)
    crossed_np = np.zeros((n_beams, constants.N_ARROW_CLASSES), dtype=np.float32)
    is_last_tau = np.zeros((n_beams,), dtype=bool)
    holding_tau = np.stack(beam_holding, axis=0)
    for bi, orig_b in enumerate(beam_orig_b):
        is_last_b = tau == int(prep.n_steps_arr[orig_b]) - 1
        is_last_tau[bi] = is_last_b
        hold_state.fill_valid_action_mask(
            legal_np[bi], holding_tau[bi], is_last_step=is_last_b
        )
        if use_meta or need_crossed_mask:
            meta_stacker_mod.fill_step_crossed_row(
                crossed_np[bi],
                beam_foot[bi],
                float(prep.beats_pad[orig_b, tau]),
                float(prep.times_pad[orig_b, tau]),
            )

    next_meta_hidden = beam_meta_hidden
    if use_meta:
        assert meta_stacker is not None
        orig_arr = np.asarray(beam_orig_b, dtype=np.int64)
        n_steps_b = prep.n_steps_arr[orig_arr]
        denom_b = np.maximum(1, n_steps_b - 1).astype(np.float32)
        progress_arr = np.where(n_steps_b > 1, float(tau) / denom_b, 0.0).astype(
            np.float32
        )
        tail_np = np.zeros((n_beams, int(prep.cpu_tail_np.shape[1])), dtype=np.float32)
        tail_np[:, 0] = progress_arr
        tail_np[:, 1] = prep.db_prev_norm_pad[orig_arr, tau]
        tail_np[:, 2] = prep.db_next_norm_pad[orig_arr, tau]
        tail_np[:, 3 : 3 + constants.N_PANELS] = holding_tau
        base_tail_dim = 3 + constants.N_PANELS + int(prep.diff_onehot.shape[1])
        tail_np[:, 3 + constants.N_PANELS : base_tail_dim] = prep.diff_onehot[orig_arr]
        s1_aux_pad = getattr(prep, "s1_aux_pad", None)
        if s1_aux_pad is not None:
            tail_np[:, base_tail_dim:] = s1_aux_pad[orig_arr, tau]
        ens_logits_t, next_meta_hidden = meta_stacker.refine_step_logits_batched(
            logits_stack,
            weights=weights,
            holding=holding_tau,
            is_last_step=is_last_tau,
            progress=progress_arr,
            delta_beat_prev=prep.db_prev_pad[orig_arr, tau],
            delta_beat_next=prep.db_next_pad[orig_arr, tau],
            diff_onehot=prep.diff_onehot[orig_arr],
            foot_states=beam_foot,
            step_beats=prep.beats_pad[orig_arr, tau],
            step_times_sec=prep.times_pad[orig_arr, tau],
            hidden=beam_meta_hidden,
            precomputed_legal_np=legal_np,
            precomputed_crossed_np=crossed_np,
            precomputed_tail_np=tail_np,
        )
    else:
        eff_w_t = surrogate_weights_t if surrogate_weights_t is not None else weights_t
        if blend_mode == "logits":
            ens_logits_t = torch.sum(logits_stack * eff_w_t, dim=1)
        else:
            probs_m = torch.softmax(logits_stack, dim=-1)
            blended_p = torch.sum(probs_m * eff_w_t, dim=1).clamp(min=1e-12)
            ens_logits_t = torch.log(blended_p)

    return (
        ens_logits_t.float().detach().cpu().numpy(),
        legal_np,
        crossed_np,
        next_caches,
        next_meta_hidden,
    )


__all__ = ["step_batched_beam_ensemble_logits"]
