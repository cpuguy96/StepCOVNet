"""Single-model autoregressive generation and free-run chart evaluation."""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch import nn

from stepcovnet import runtime
from stepcovnet.core import metrics
from stepcovnet.stage2 import config, constants, datasets, hold_state
from stepcovnet.stage2 import weight_int8 as weight_int8_mod
from stepcovnet.stage2.evaluation import (
    eval_common,
    freerun_decoders,
    freerun_state,
    sampling,
)


@torch.inference_mode()
def generate_charts_autoregressive_batched(
    model: nn.Module,
    charts: Sequence[datasets.SelectionChart],
    experiment: config.SelectionExperimentConfig,
    *,
    device: torch.device,
    batch_size: int = 32,
    greedy: bool = True,
    temperature: float = 1.0,
    top_p: float = 0.9,
    kind_preserving_top_p: bool = True,
    hold_start_bias: float = 0.0,
    enforce_validity: bool = True,
    repetition_penalty_base: float = 1.0,
    hold_chain_penalty: float = sampling.DEFAULT_HOLD_CHAIN_PENALTY,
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
    streak_penalty: float = sampling.DEFAULT_STREAK_PENALTY,
    hold_dur_decode_weight: float = 0.0,
    weight_int8: bool = False,
) -> list[np.ndarray]:
    """Autoregressively decode a batch of charts in length-grouped mini-batches.

    Produces exact per-chart RNG semantics (``seed + chart_idx``) and causal
    decoding behavior identical to single-chart :func:`generate_chart_autoregressive`.

    Args:
        model: Trained selection model.
        charts: Sequence of charts to decode.
        experiment: Matching experiment config.
        device: Compute device.
        batch_size: Maximum charts decoded simultaneously per step loop.
        greedy: When True, choose argmax at each step; otherwise nucleus sample.
        temperature: Sampling temperature when ``greedy=False``.
        top_p: Nucleus probability threshold when ``greedy=False``.
        kind_preserving_top_p: Preserve note-kind marginals before within-kind
            ``top_p`` truncation during stochastic sampling.
        hold_start_bias: Additive logit bias applied to hold-start classes prior
            to validity masking.
        enforce_validity: Mask illegal actions using exact 4-panel hold state.
        repetition_penalty_base: ITGPT n-gram repetition penalty base.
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
        seeds: Optional per-chart sampling RNG seeds (defaults to ``seed + orig_idx``).
        precision: Optional inference precision (``"fp32"``, ``"bf16"``,
            ``"fp16"``, ``"auto"``).
        freerun_cache_mode: Incremental caching mode (``"auto"``, ``"exact"``,
            or ``"off"``).
        note_kind_rate_control: When True and ``greedy=False``, apply bounded
            difficulty-conditioned proportional control over hold-start and
            jump rates to avoid zero-hold/zero-jump lock-in.
        note_kind_temperature: Independent softmax temperature ``T_nk`` for
            note-kind marginals (``1.0`` preserves exact unsharpened marginals).

    Returns:
        List of generated int64 arrays aligned with ``charts``.
    """
    cache_mode = sampling.validate_freerun_cache_mode(freerun_cache_mode)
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
    cd_val = sampling.validate_crossover_deadband(crossover_deadband)
    s1_rc_strength = sampling.validate_s1_hold_rate_control(s1_hold_rate_control)
    s1_rc_gate = sampling.validate_s1_hold_rc_gate(s1_hold_rc_gate)
    apply_nk = bool(note_kind_rate_control and not greedy)
    model.eval()
    ds = experiment.dataset
    mc = experiment.model
    results: list[np.ndarray | None] = [None] * len(charts)
    if not charts:
        return []
    if seeds is not None and len(seeds) != len(charts):
        raise ValueError(
            f"seeds length ({len(seeds)}) must match charts ({len(charts)})"
        )
    stack = contextlib.ExitStack()
    if weight_int8:
        stack.enter_context(
            weight_int8_mod.selection_weight_int8_scope([model], enabled=True)
        )
    try:
        amp_dtype = eval_common.resolve_facade_hook(
            "_resolve_eval_amp_dtype", eval_common.resolve_eval_amp_dtype
        )(device, precision)
        use_ddc_step_mert = bool(
            mc.model_type == constants.MODEL_TYPE_DDC
            and mc.use_ddc_step_mert
            and ds.audio_feature_type == constants.AUDIO_TYPE_MERT
        )
        use_step_audio = ds.audio_feature_type != constants.AUDIO_TYPE_NONE and (
            mc.model_type != constants.MODEL_TYPE_DDC or use_ddc_step_mert
        )
        include_motif_v3 = config.uses_motif_v3(ds, mc)
        motif_v3_k = config.effective_motif_top_k(ds, mc)
        cand_slots = config.effective_motif_v3_num_candidates(ds, mc)
        cand_dim = config.effective_motif_v3_cand_dim(ds, mc)

        nonempty: list[freerun_state.FreeRunChartState] = []
        for orig_idx, chart in enumerate(charts):
            if chart.n_steps <= 0:
                results[orig_idx] = np.zeros(0, dtype=np.int64)
                continue
            nonempty.append(
                freerun_state.prepare_freerun_chart_state(
                    orig_idx,
                    chart,
                    ds,
                    mc,
                    use_step_audio=use_step_audio,
                    use_ddc_step_mert=use_ddc_step_mert,
                    include_motif_v3=include_motif_v3,
                    motif_v3_k=motif_v3_k,
                    cand_slots=cand_slots,
                    cand_dim=cand_dim,
                    seed=seed,
                    exact_seed=int(seeds[orig_idx]) if seeds is not None else None,
                    note_kind_rate_control=apply_nk,
                    crossover_deadband=cd_val,
                    apply_note_kind=apply_nk,
                    s1_hold_rate_control=s1_rc_strength,
                    s1_hold_rc_gate=s1_rc_gate,
                )
            )

        eff_bs = max(1, int(batch_size))
        decode_kw: dict[str, Any] = {
            "device": device,
            "amp_dtype": amp_dtype,
            "include_motif_v3": include_motif_v3,
            "greedy": greedy,
            "temperature": temperature,
            "top_p": top_p,
            "kind_preserving_top_p": kind_preserving_top_p,
            "hold_start_bias": hold_start_bias,
            "enforce_validity": enforce_validity,
            "repetition_penalty_base": repetition_penalty_base,
            "hold_chain_penalty": hold_chain_penalty,
            "crossover_penalty": crossover_penalty,
            "doublestep_penalty": doublestep_penalty,
            "extreme_twist_penalty": et_pen_val,
            "s1_hold_prior_alpha": s1_hold_prior_alpha,
            "s1_hold_prior_center": s1_hold_prior_center,
            "s1_hold_prior_jump_guard": jump_guard,
            "s1_hold_end_alpha": he_alpha_val,
            "s1_hold_end_center": he_center_val,
            "s1_jump_prior_alpha": jp_alpha_val,
            "s1_jump_prior_center": jp_center_val,
            "s2a_logodds_beta": s2a_beta_val,
            "s2a_kind_pool_weight": s2a_pool_val,
            "s2a_kind_pool_mode": s2a_pool_mode_val,
            "note_kind_temperature": note_kind_temperature,
            "streak_penalty": streak_penalty,
            "hold_dur_decode_weight": hold_dur_decode_weight,
            "freerun_cache_mode": cache_mode,
        }
        nonempty.sort(key=lambda s: s.n_steps, reverse=True)
        use_seq_step_cache = (
            cache_mode == "auto" and sampling.supports_incremental_freerun_cache(model)
        )
        if mc.model_type in sampling.SEQ_ATTN_MODEL_TYPES and not use_seq_step_cache:
            ctx = int(ds.context_len)
            groups = [
                [s for s in nonempty if s.n_steps <= ctx],
                [s for s in nonempty if s.n_steps > ctx],
            ]
        else:
            groups = [nonempty]

        for grp in groups:
            for start in range(0, len(grp), eff_bs):
                mb = grp[start : start + eff_bs]
                if mc.model_type == constants.MODEL_TYPE_DDC:
                    freerun_decoders.decode_freerun_ddc_batch(
                        model,
                        mb,
                        ds,
                        mc,
                        use_ddc_step_mert=use_ddc_step_mert,
                        **decode_kw,
                    )
                elif mc.model_type in constants.DDCL_MODEL_TYPES:
                    freerun_decoders.decode_freerun_ddcl_batch(
                        model, mb, ds, mc, **decode_kw
                    )
                else:
                    freerun_decoders.decode_freerun_itgpt_batch(
                        model,
                        mb,
                        ds,
                        mc,
                        use_step_audio=use_step_audio,
                        **decode_kw,
                    )
                for st in mb:
                    results[st.orig_idx] = np.asarray(st.generated, dtype=np.int64)

        logp_col = sampling.get_active_step_logp_collector()
        if logp_col is not None:
            stats_out: list[sampling.CandidateLogpStats | None] = [None] * len(charts)
            for st in nonempty:
                assert st.logp_acc is not None
                stats_out[st.orig_idx] = st.logp_acc.finalize()
            logp_col.extend(stats_out)
        return [r if r is not None else np.zeros(0, dtype=np.int64) for r in results]
    finally:
        stack.close()


@torch.inference_mode()
def generate_chart_autoregressive(
    model: nn.Module,
    chart: datasets.SelectionChart,
    experiment: config.SelectionExperimentConfig,
    *,
    device: torch.device,
    greedy: bool = True,
    temperature: float = 1.0,
    top_p: float = 0.9,
    kind_preserving_top_p: bool = True,
    hold_start_bias: float = 0.0,
    enforce_validity: bool = True,
    repetition_penalty_base: float = 1.0,
    hold_chain_penalty: float = sampling.DEFAULT_HOLD_CHAIN_PENALTY,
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
    streak_penalty: float = sampling.DEFAULT_STREAK_PENALTY,
    hold_dur_decode_weight: float = 0.0,
    weight_int8: bool = False,
) -> np.ndarray:
    """Autoregressively generate a full arrow sequence for ``chart`` timings.

    Args:
        model: Trained selection model.
        chart: Chart providing step timings, beat intervals, and optional audio.
        experiment: Matching experiment config.
        device: Compute device.
        greedy: When True, choose argmax at each step; otherwise nucleus sample.
        temperature: Sampling temperature when ``greedy=False``.
        top_p: Nucleus probability threshold when ``greedy=False``.
        kind_preserving_top_p: Preserve note-kind marginals before within-kind
            ``top_p`` truncation during stochastic sampling.
        hold_start_bias: Additive logit bias applied to hold-start classes prior
            to validity masking (e.g. ``0.5``–``1.0`` to counter hold under-prediction).
        enforce_validity: Mask illegal actions using exact 4-panel hold state so
            generated charts achieve 100% hard StepMania validity.
        repetition_penalty_base: ITGPT n-gram repetition penalty base
            (``1.07`` in ITGPT §5.1; ``1.0`` disables).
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

    Returns:
        Generated int64 arrow codes of shape ``(chart.n_steps,)``.
    """
    return eval_common.resolve_facade_hook(
        "generate_charts_autoregressive_batched",
        generate_charts_autoregressive_batched,
    )(
        model,
        [chart],
        experiment,
        device=device,
        batch_size=1,
        greedy=greedy,
        temperature=temperature,
        top_p=top_p,
        kind_preserving_top_p=kind_preserving_top_p,
        hold_start_bias=hold_start_bias,
        enforce_validity=enforce_validity,
        repetition_penalty_base=repetition_penalty_base,
        hold_chain_penalty=hold_chain_penalty,
        crossover_penalty=crossover_penalty,
        crossover_deadband=crossover_deadband,
        doublestep_penalty=doublestep_penalty,
        extreme_twist_penalty=extreme_twist_penalty,
        s1_hold_prior_alpha=s1_hold_prior_alpha,
        s1_hold_prior_center=s1_hold_prior_center,
        s1_hold_prior_jump_guard=s1_hold_prior_jump_guard,
        s1_hold_end_alpha=s1_hold_end_alpha,
        s1_hold_end_center=s1_hold_end_center,
        s1_jump_prior_alpha=s1_jump_prior_alpha,
        s1_jump_prior_center=s1_jump_prior_center,
        s2a_logodds_beta=s2a_logodds_beta,
        s2a_kind_pool_weight=s2a_kind_pool_weight,
        s2a_kind_pool_mode=s2a_kind_pool_mode,
        s1_hold_rate_control=s1_hold_rate_control,
        s1_hold_rc_gate=s1_hold_rc_gate,
        seed=seed,
        precision=precision,
        freerun_cache_mode=freerun_cache_mode,
        note_kind_rate_control=note_kind_rate_control,
        note_kind_temperature=note_kind_temperature,
        streak_penalty=streak_penalty,
        hold_dur_decode_weight=hold_dur_decode_weight,
        weight_int8=weight_int8,
    )[0]


@torch.inference_mode()
def evaluate_freerun_charts(
    model: nn.Module,
    charts: Sequence[datasets.SelectionChart],
    experiment: config.SelectionExperimentConfig,
    *,
    device: torch.device,
    batch_size: int = 32,
    greedy: bool = True,
    temperature: float = 1.0,
    top_p: float = 0.9,
    kind_preserving_top_p: bool = True,
    hold_start_bias: float = 0.0,
    enforce_validity: bool = False,
    repetition_penalty_base: float = 1.0,
    seed: int = 42,
    precision: str | None = None,
    freerun_cache_mode: str = "auto",
    note_kind_temperature: float = 1.0,
    hold_chain_penalty: float = sampling.DEFAULT_HOLD_CHAIN_PENALTY,
    streak_penalty: float = sampling.DEFAULT_STREAK_PENALTY,
    hold_dur_decode_weight: float = 0.0,
) -> dict[str, float]:
    """Evaluate free-running autoregressive generation validity and ergonomics.

    Args:
        model: Trained selection model.
        charts: Evaluation charts.
        experiment: Experiment config.
        device: Compute device.
        batch_size: Number of charts decoded concurrently per mini-batch.
        greedy: Argmax vs nucleus sampling.
        temperature: Sampling temperature.
        top_p: Nucleus threshold.
        kind_preserving_top_p: Preserve note-kind marginals before within-kind
            ``top_p`` truncation during stochastic sampling.
        hold_start_bias: Additive logit bias applied to legal hold-start classes.
        enforce_validity: Apply hard 4-panel hold-state mask during decoding.
        repetition_penalty_base: ITGPT n-gram repetition penalty base.
        seed: Sampling seed.
        precision: Optional inference precision (``"fp32"``, ``"bf16"``,
            ``"fp16"``, ``"auto"``).
        freerun_cache_mode: Incremental caching mode (``"auto"``, ``"exact"``,
            or ``"off"``).

    Returns:
        Pooled free-run validity, distribution JSD match, and ergonomics stats.
    """
    cache_mode = sampling.validate_freerun_cache_mode(freerun_cache_mode)
    dist_metric = metrics.ArrowDistributionMatchMetric(ignore_class=-1)
    kind_metric = metrics.ArrowNoteKindDistributionMetric(ignore_class=-1)
    total_steps = 0.0
    total_violations = 0.0
    pred_erg_list: list[dict[str, float]] = []
    gt_erg_list: list[dict[str, float]] = []

    eval_device = device
    moved_for_freerun = runtime.is_tpu_device(device)
    if moved_for_freerun:
        print(
            "[selection eval] Running autoregressive free-run decoding on CPU "
            f"(avoiding step-by-step overhead on {device}).",
            flush=True,
        )
        eval_device = torch.device("cpu")
        model.to(eval_device)

    try:
        all_pred_codes = eval_common.resolve_facade_hook(
            "generate_charts_autoregressive_batched",
            generate_charts_autoregressive_batched,
        )(
            model,
            charts,
            experiment,
            device=eval_device,
            batch_size=batch_size,
            greedy=greedy,
            temperature=temperature,
            top_p=top_p,
            kind_preserving_top_p=kind_preserving_top_p,
            hold_start_bias=hold_start_bias,
            enforce_validity=enforce_validity,
            repetition_penalty_base=repetition_penalty_base,
            seed=seed,
            precision=precision,
            freerun_cache_mode=cache_mode,
            note_kind_temperature=note_kind_temperature,
            hold_chain_penalty=hold_chain_penalty,
            streak_penalty=streak_penalty,
            hold_dur_decode_weight=hold_dur_decode_weight,
        )
        for chart, pred_codes in zip(charts, all_pred_codes, strict=True):
            if pred_codes.size == 0:
                continue
            one_hot = np.zeros(
                (1, pred_codes.size, constants.N_ARROW_CLASSES), dtype=np.float32
            )
            one_hot[0, np.arange(pred_codes.size), pred_codes] = 1.0
            dist_metric.update_state(chart.arrow_codes[np.newaxis, :], one_hot)
            kind_metric.update_state(chart.arrow_codes[np.newaxis, :], one_hot)

            pred_erg = hold_state.compute_sequence_ergonomics(
                pred_codes, chart.delta_beat_prev
            )
            gt_erg = hold_state.compute_sequence_ergonomics(
                chart.arrow_codes, chart.delta_beat_prev
            )
            total_steps += pred_erg["n_steps"]
            total_violations += pred_erg["n_violations"]
            pred_erg_list.append(pred_erg)
            gt_erg_list.append(gt_erg)
    finally:
        if moved_for_freerun:
            model.to(device)

    def _mean(items: list[dict[str, float]], key: str) -> float:
        return float(np.mean([d[key] for d in items])) if items else 0.0

    return {
        "n_charts": float(len(pred_erg_list)),
        "n_steps": total_steps,
        "enforce_validity": float(enforce_validity),
        "hard_validity": float(
            np.clip(1.0 - total_violations / max(1.0, 4.0 * total_steps), 0.0, 1.0)
        ),
        "n_violations": total_violations,
        "arrow_dist_match": dist_metric.result(),
        "note_kind_dist_match": kind_metric.result(),
        "pred_hold_start_rate": _mean(pred_erg_list, "hold_start_rate"),
        "gt_hold_start_rate": _mean(gt_erg_list, "hold_start_rate"),
        "pred_jump_rate": _mean(pred_erg_list, "jump_rate"),
        "gt_jump_rate": _mean(gt_erg_list, "jump_rate"),
        "pred_repeat_rate": _mean(pred_erg_list, "same_panel_repeat_rate"),
        "gt_repeat_rate": _mean(gt_erg_list, "same_panel_repeat_rate"),
        "pred_fast_jack_rate": _mean(pred_erg_list, "fast_jack_rate"),
        "gt_fast_jack_rate": _mean(gt_erg_list, "fast_jack_rate"),
        "pred_panel_entropy": _mean(pred_erg_list, "panel_entropy"),
        "gt_panel_entropy": _mean(gt_erg_list, "panel_entropy"),
    }


__all__ = [
    "generate_charts_autoregressive_batched",
    "generate_chart_autoregressive",
    "evaluate_freerun_charts",
]
