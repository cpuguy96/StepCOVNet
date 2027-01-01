"""Single-chart Stage-2 solo autoregressive decoding helpers."""

from __future__ import annotations

import numpy as np
import torch

from stepcovnet import beat_tracking
from stepcovnet.generator import arrow_models, kind_planner_runtime, selection_audio
from stepcovnet.stage2 import config as selection_config
from stepcovnet.stage2 import evaluation as selection_eval
from stepcovnet.stage2.evaluation import hold_lookahead_biomech, sampling


def align_and_calibrate_s1_handoff(
    onsets: np.ndarray,
    *,
    difficulty: str,
    s1_hold_start_probs: np.ndarray | None,
    s1_hold_end_probs: np.ndarray | None,
    s1_slot_probs: np.ndarray | None,
    s1_hold_prior_alpha: float,
    s1_hold_prior_center: float,
    s1_hold_prior_per_diff: bool,
    s1_hold_prior_jump_guard: str,
    s1_hold_end_alpha: float,
    s1_hold_end_center: float,
    s1_slot_prob_gate: float,
    s1_slot_prob_gate_width: float,
    note_kind_temperature: float,
    rate_control_bands: str,
    s1_hold_rate_control: float = 0.0,
    s1_hold_rc_gate: float = 0.0,
) -> tuple[
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    float,
    float,
    str,
    str,
]:
    """Validate decoding knobs and align Stage-1 hold/slot priors with sorted onsets."""
    sampling.validate_note_kind_temperature(note_kind_temperature)
    sampling.validate_s1_hold_rate_control(s1_hold_rate_control)
    sampling.validate_s1_hold_rc_gate(s1_hold_rc_gate)
    sampling.validate_s1_hold_end_params(s1_hold_end_alpha, s1_hold_end_center)
    band_mode = sampling.validate_rate_control_bands(rate_control_bands)
    jump_guard = sampling.validate_s1_hold_prior_jump_guard(s1_hold_prior_jump_guard)
    raw_onsets = np.asarray(onsets, dtype=np.float64).reshape(-1)
    order = np.argsort(raw_onsets, kind="mergesort")
    sorted_onsets = raw_onsets[order]
    n = int(sorted_onsets.shape[0])

    aligned_hp: np.ndarray | None = None
    if s1_hold_start_probs is not None:
        hp_arr = np.asarray(s1_hold_start_probs, dtype=np.float32).reshape(-1)
        if hp_arr.shape[0] != n:
            raise ValueError(
                f"s1_hold_start_probs length ({hp_arr.shape[0]}) must match onsets ({n})"
            )
        aligned_hp = hp_arr[order]

    aligned_he: np.ndarray | None = None
    if s1_hold_end_probs is not None:
        he_arr = np.asarray(s1_hold_end_probs, dtype=np.float32).reshape(-1)
        if he_arr.shape[0] != n:
            raise ValueError(
                f"s1_hold_end_probs length ({he_arr.shape[0]}) must match onsets ({n})"
            )
        aligned_he = he_arr[order]

    aligned_sp: np.ndarray | None = None
    if s1_slot_probs is not None:
        sp_arr = np.asarray(s1_slot_probs, dtype=np.float32).reshape(-1)
        if sp_arr.shape[0] != n:
            raise ValueError(
                f"s1_slot_probs length ({sp_arr.shape[0]}) must match onsets ({n})"
            )
        aligned_sp = sp_arr[order]

    eff_hp = sampling.calibrate_s1_hold_start_probs(
        aligned_hp,
        aligned_sp,
        slot_gate=s1_slot_prob_gate,
        slot_gate_width=s1_slot_prob_gate_width,
    )
    eff_alpha, eff_center = sampling.resolve_s1_hold_prior_params(
        difficulty,
        alpha=s1_hold_prior_alpha,
        center=s1_hold_prior_center,
        per_difficulty=s1_hold_prior_per_diff,
    )
    return (
        sorted_onsets,
        eff_hp,
        aligned_he,
        aligned_sp,
        eff_alpha,
        eff_center,
        band_mode,
        jump_guard,
    )


def resolve_selection_precision_and_compile(
    device: torch.device,
    selection_precision: str | None,
    compile_selection_step: bool | None,
) -> tuple[str | None, bool]:
    """Resolve Stage-2 AMP precision and step-compilation defaults for ``device``."""
    eff_precision = (
        ("auto" if device.type == "cuda" else None)
        if selection_precision == "auto"
        else selection_precision
    )
    eff_compile = (
        (device.type == "cuda")
        if compile_selection_step is None
        else bool(compile_selection_step)
    )
    return eff_precision, eff_compile


def predict_selection_arrow_codes_for_onsets(
    onsets: np.ndarray,
    *,
    selection_model: torch.nn.Module,
    selection_exp: selection_config.SelectionExperimentConfig,
    audio_path: str,
    bpm: int,
    beat_grid: beat_tracking.BeatGrid | None,
    difficulty: str,
    meter: int,
    target_density: float,
    song_audio: np.ndarray | None,
    greedy: bool,
    temperature: float,
    top_p: float,
    kind_preserving_top_p: bool,
    hold_start_bias: float,
    repetition_penalty_base: float,
    note_kind_rate_control: bool,
    crossover_penalty: float = 0.0,
    crossover_deadband: float = 0.0,
    doublestep_penalty: float = 0.0,
    s1_hold_start_probs: np.ndarray | None = None,
    s1_hold_end_probs: np.ndarray | None = None,
    s1_jump_probs: np.ndarray | None = None,
    s1_slot_probs: np.ndarray | None = None,
    stage2a_posteriors: np.ndarray | None = None,
    s2a_logodds_beta: float = sampling.DEFAULT_S2A_LOGODDS_BETA,
    s2a_kind_pool_weight: float = sampling.DEFAULT_S2A_POOL_WEIGHT,
    s2a_kind_pool_mode: str = kind_planner_runtime.DEFAULT_S2A_POOL_MODE,
    extreme_twist_penalty: float = kind_planner_runtime.DEFAULT_EXTREME_TWIST_PENALTY,
    s1_hold_prior_alpha: float = sampling.DEFAULT_S1_HOLD_PRIOR_ALPHA,
    s1_hold_prior_center: float = sampling.DEFAULT_S1_HOLD_PRIOR_CENTER,
    s1_hold_prior_per_diff: bool = False,
    s1_hold_prior_jump_guard: str = sampling.DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD,
    s1_hold_end_alpha: float = sampling.DEFAULT_S1_HOLD_END_ALPHA,
    s1_hold_end_center: float = sampling.DEFAULT_S1_HOLD_END_CENTER,
    s1_jump_prior_alpha: float = sampling.DEFAULT_S1_JUMP_PRIOR_ALPHA,
    s1_jump_prior_center: float = sampling.DEFAULT_S1_JUMP_PRIOR_CENTER,
    s1_slot_prob_gate: float = 0.0,
    s1_slot_prob_gate_width: float = sampling.DEFAULT_S1_SLOT_PROB_GATE_WIDTH,
    rate_control_bands: str = "v4",
    s1_hold_rate_control: float = 0.0,
    s1_hold_rc_gate: float = 0.0,
    note_kind_temperature: float = 1.0,
    hold_chain_penalty: float = sampling.DEFAULT_HOLD_CHAIN_PENALTY,
    streak_penalty: float = sampling.DEFAULT_STREAK_PENALTY,
    hold_dur_decode_weight: float = 0.0,
    selection_precision: str | None = "auto",
    compile_selection_step: bool | None = None,
    selection_weight_int8: bool = False,
    hold_lookahead: int = 0,
    mbr_beam: int = 4,
    mbr_mode: str = "mbr",
    hold_lookahead_margin: float = 0.0,
    diverse_hold_states: bool = False,
    beam_note_kind_temperature: float | None = None,
    trigger_kinds: bool = False,
    diverse_kinds: bool = False,
    biomech_weight: float = 0.0,
    beam_motif_alpha: float = 0.0,
    motif_prior_alpha: float = 0.0,
    stems48_44k: np.ndarray | None = None,
    disallow_sibling_stems48: bool = False,
    chroma: np.ndarray | None = None,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Run constrained Stage-2 decoding and return ``(times_sec, codes)``."""
    del compile_selection_step
    h_la, k_la, margin_la, mode_la = sampling.validate_hold_lookahead_options(
        hold_lookahead,
        mbr_beam,
        hold_lookahead_margin=hold_lookahead_margin,
        mbr_mode=mbr_mode,
    )
    beam_cfg = hold_lookahead_biomech.build_beam_config_from_kwargs(
        beam_note_kind_temperature=beam_note_kind_temperature,
        trigger_kinds=trigger_kinds,
        diverse_kinds=diverse_kinds,
        biomech_weight=biomech_weight,
        beam_motif_alpha=beam_motif_alpha,
    )
    eff_beam_cfg = (
        None if hold_lookahead_biomech.is_default_beam_config(beam_cfg) else beam_cfg
    )
    cd_val = sampling.validate_crossover_deadband(crossover_deadband)
    (
        sorted_onsets,
        eff_hp,
        aligned_he,
        aligned_sp,
        eff_alpha,
        eff_center,
        band_mode,
        jump_guard,
    ) = align_and_calibrate_s1_handoff(
        onsets,
        difficulty=difficulty,
        s1_hold_start_probs=s1_hold_start_probs,
        s1_hold_end_probs=s1_hold_end_probs,
        s1_slot_probs=s1_slot_probs,
        s1_hold_prior_alpha=s1_hold_prior_alpha,
        s1_hold_prior_center=s1_hold_prior_center,
        s1_hold_prior_per_diff=s1_hold_prior_per_diff,
        s1_hold_prior_jump_guard=s1_hold_prior_jump_guard,
        s1_hold_end_alpha=s1_hold_end_alpha,
        s1_hold_end_center=s1_hold_end_center,
        s1_slot_prob_gate=s1_slot_prob_gate,
        s1_slot_prob_gate_width=s1_slot_prob_gate_width,
        note_kind_temperature=note_kind_temperature,
        rate_control_bands=rate_control_bands,
        s1_hold_rate_control=s1_hold_rate_control,
        s1_hold_rc_gate=s1_hold_rc_gate,
    )
    aligned_jp: np.ndarray | None = None
    if s1_jump_probs is not None:
        raw_onsets = np.asarray(onsets, dtype=np.float64).reshape(-1)
        order = np.argsort(raw_onsets, kind="mergesort")
        jp_arr = np.asarray(s1_jump_probs, dtype=np.float32).reshape(-1)
        if jp_arr.shape[0] != sorted_onsets.shape[0]:
            raise ValueError(
                f"s1_jump_probs length ({jp_arr.shape[0]}) must match onsets "
                f"({sorted_onsets.shape[0]})"
            )
        aligned_jp = jp_arr[order]
    sampling.validate_s2a_logodds_beta(s2a_logodds_beta)
    sampling.validate_s2a_pool_weight(s2a_kind_pool_weight)
    eff_pool_mode = kind_planner_runtime.validate_s2a_pool_mode(s2a_kind_pool_mode)
    eff_twist_pen = kind_planner_runtime.validate_extreme_twist_penalty(
        extreme_twist_penalty
    )
    aligned_s2a: np.ndarray | None = None
    if stage2a_posteriors is not None:
        raw_onsets = np.asarray(onsets, dtype=np.float64).reshape(-1)
        order = np.argsort(raw_onsets, kind="mergesort")
        aligned_s2a = kind_planner_runtime.align_stage2a_posteriors(
            stage2a_posteriors, order
        )
    chart = selection_audio.build_selection_chart_for_onsets(
        sorted_onsets,
        audio_path=audio_path,
        bpm=bpm,
        beat_grid=beat_grid,
        difficulty=difficulty,
        meter=meter,
        target_density=target_density,
        song_audio=song_audio,
        s1_hold_start_probs=eff_hp,
        s1_hold_end_probs=aligned_he,
        s1_jump_probs=aligned_jp,
        motif_prior_alpha=float(motif_prior_alpha),
        stems48_44k=stems48_44k,
        disallow_sibling_stems48=bool(disallow_sibling_stems48),
        chroma=chroma,
    )
    chart.s1_slot_probs = aligned_sp
    chart.stage2a_posteriors = aligned_s2a
    sel_dev = arrow_models.model_device(selection_model)
    eff_precision, _ = resolve_selection_precision_and_compile(
        sel_dev, selection_precision, None
    )
    with sampling.rate_control_bands_scope(band_mode):
        if h_la > 0 and k_la > 1:
            opt_kw = kind_planner_runtime.optional_stage2_kwargs(
                selection_eval.generate_chart_ensemble_autoregressive,
                s2a_kind_pool_mode=eff_pool_mode,
                extreme_twist_penalty=eff_twist_pen,
            )
            codes = selection_eval.generate_chart_ensemble_autoregressive(
                [(selection_model, selection_exp)],
                [chart],
                [1.0],
                blend_mode="logits",
                device=sel_dev,
                greedy=greedy,
                temperature=temperature,
                top_p=top_p,
                kind_preserving_top_p=kind_preserving_top_p,
                hold_start_bias=hold_start_bias,
                enforce_validity=True,
                repetition_penalty_base=repetition_penalty_base,
                crossover_penalty=crossover_penalty,
                crossover_deadband=cd_val,
                doublestep_penalty=doublestep_penalty,
                hold_chain_penalty=hold_chain_penalty,
                streak_penalty=streak_penalty,
                s1_hold_prior_alpha=eff_alpha,
                s1_hold_prior_center=eff_center,
                s1_hold_prior_jump_guard=jump_guard,
                s1_hold_end_alpha=s1_hold_end_alpha,
                s1_hold_end_center=s1_hold_end_center,
                s1_jump_prior_alpha=s1_jump_prior_alpha,
                s1_jump_prior_center=s1_jump_prior_center,
                s2a_logodds_beta=s2a_logodds_beta,
                s2a_kind_pool_weight=s2a_kind_pool_weight,
                s1_hold_rate_control=s1_hold_rate_control,
                s1_hold_rc_gate=s1_hold_rc_gate,
                note_kind_rate_control=note_kind_rate_control,
                note_kind_temperature=note_kind_temperature,
                precision=eff_precision,
                weight_int8=selection_weight_int8,
                seed=seed,
                hold_lookahead=h_la,
                mbr_beam=k_la,
                mbr_use_marginal=(mode_la == "mbr"),
                hold_lookahead_margin=margin_la,
                diverse_hold_states=bool(diverse_hold_states),
                beam_config=eff_beam_cfg,
                **opt_kw,
            )
        else:
            opt_kw = kind_planner_runtime.optional_stage2_kwargs(
                selection_eval.generate_chart_autoregressive,
                s2a_kind_pool_mode=eff_pool_mode,
                extreme_twist_penalty=eff_twist_pen,
            )
            codes = selection_eval.generate_chart_autoregressive(
                selection_model,
                chart,
                selection_exp,
                device=sel_dev,
                greedy=greedy,
                temperature=temperature,
                top_p=top_p,
                kind_preserving_top_p=kind_preserving_top_p,
                hold_start_bias=hold_start_bias,
                enforce_validity=True,
                repetition_penalty_base=repetition_penalty_base,
                crossover_penalty=crossover_penalty,
                crossover_deadband=cd_val,
                doublestep_penalty=doublestep_penalty,
                hold_chain_penalty=hold_chain_penalty,
                streak_penalty=streak_penalty,
                hold_dur_decode_weight=hold_dur_decode_weight,
                s1_hold_prior_alpha=eff_alpha,
                s1_hold_prior_center=eff_center,
                s1_hold_prior_jump_guard=jump_guard,
                s1_hold_end_alpha=s1_hold_end_alpha,
                s1_hold_end_center=s1_hold_end_center,
                s1_jump_prior_alpha=s1_jump_prior_alpha,
                s1_jump_prior_center=s1_jump_prior_center,
                s2a_logodds_beta=s2a_logodds_beta,
                s2a_kind_pool_weight=s2a_kind_pool_weight,
                s1_hold_rate_control=s1_hold_rate_control,
                s1_hold_rc_gate=s1_hold_rc_gate,
                note_kind_rate_control=note_kind_rate_control,
                note_kind_temperature=note_kind_temperature,
                precision=eff_precision,
                weight_int8=selection_weight_int8,
                seed=seed,
                **opt_kw,
            )
    return selection_audio.filter_nonzero_arrow_codes(chart.times_sec, codes)


def predict_selection_arrows_for_onsets(
    onsets: np.ndarray,
    *,
    selection_model: torch.nn.Module,
    selection_exp: selection_config.SelectionExperimentConfig,
    audio_path: str,
    bpm: int,
    beat_grid: beat_tracking.BeatGrid | None,
    difficulty: str,
    meter: int,
    target_density: float,
    song_audio: np.ndarray | None,
    greedy: bool,
    temperature: float,
    top_p: float,
    kind_preserving_top_p: bool,
    hold_start_bias: float,
    repetition_penalty_base: float,
    note_kind_rate_control: bool,
    crossover_penalty: float = 0.0,
    crossover_deadband: float = 0.0,
    doublestep_penalty: float = 0.0,
    s1_hold_start_probs: np.ndarray | None = None,
    s1_hold_end_probs: np.ndarray | None = None,
    s1_jump_probs: np.ndarray | None = None,
    s1_slot_probs: np.ndarray | None = None,
    stage2a_posteriors: np.ndarray | None = None,
    s2a_logodds_beta: float = sampling.DEFAULT_S2A_LOGODDS_BETA,
    s2a_kind_pool_weight: float = sampling.DEFAULT_S2A_POOL_WEIGHT,
    s2a_kind_pool_mode: str = kind_planner_runtime.DEFAULT_S2A_POOL_MODE,
    extreme_twist_penalty: float = kind_planner_runtime.DEFAULT_EXTREME_TWIST_PENALTY,
    s1_hold_prior_alpha: float = sampling.DEFAULT_S1_HOLD_PRIOR_ALPHA,
    s1_hold_prior_center: float = sampling.DEFAULT_S1_HOLD_PRIOR_CENTER,
    s1_hold_prior_per_diff: bool = False,
    s1_hold_prior_jump_guard: str = sampling.DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD,
    s1_hold_end_alpha: float = sampling.DEFAULT_S1_HOLD_END_ALPHA,
    s1_hold_end_center: float = sampling.DEFAULT_S1_HOLD_END_CENTER,
    s1_jump_prior_alpha: float = sampling.DEFAULT_S1_JUMP_PRIOR_ALPHA,
    s1_jump_prior_center: float = sampling.DEFAULT_S1_JUMP_PRIOR_CENTER,
    s1_slot_prob_gate: float = 0.0,
    s1_slot_prob_gate_width: float = sampling.DEFAULT_S1_SLOT_PROB_GATE_WIDTH,
    rate_control_bands: str = "v4",
    s1_hold_rate_control: float = 0.0,
    s1_hold_rc_gate: float = 0.0,
    note_kind_temperature: float = 1.0,
    hold_chain_penalty: float = sampling.DEFAULT_HOLD_CHAIN_PENALTY,
    streak_penalty: float = sampling.DEFAULT_STREAK_PENALTY,
    hold_dur_decode_weight: float = 0.0,
    selection_precision: str | None = "auto",
    compile_selection_step: bool | None = None,
    hold_lookahead: int = 0,
    mbr_beam: int = 4,
    mbr_mode: str = "mbr",
    hold_lookahead_margin: float = 0.0,
    diverse_hold_states: bool = False,
    beam_note_kind_temperature: float | None = None,
    trigger_kinds: bool = False,
    diverse_kinds: bool = False,
    biomech_weight: float = 0.0,
    beam_motif_alpha: float = 0.0,
    motif_prior_alpha: float = 0.0,
    roll_threshold: float = selection_eval.DEFAULT_ROLL_THRESHOLD,
    stems48_44k: np.ndarray | None = None,
    disallow_sibling_stems48: bool = False,
    chroma: np.ndarray | None = None,
    seed: int,
) -> list[tuple[str, str]]:
    """Run constrained Stage-2 autoregressive decoding and format note rows."""
    times_sec, codes = predict_selection_arrow_codes_for_onsets(
        onsets,
        selection_model=selection_model,
        selection_exp=selection_exp,
        audio_path=audio_path,
        bpm=bpm,
        beat_grid=beat_grid,
        difficulty=difficulty,
        meter=meter,
        target_density=target_density,
        song_audio=song_audio,
        greedy=greedy,
        temperature=temperature,
        top_p=top_p,
        kind_preserving_top_p=kind_preserving_top_p,
        hold_start_bias=hold_start_bias,
        repetition_penalty_base=repetition_penalty_base,
        note_kind_rate_control=note_kind_rate_control,
        crossover_penalty=crossover_penalty,
        crossover_deadband=crossover_deadband,
        doublestep_penalty=doublestep_penalty,
        s1_hold_start_probs=s1_hold_start_probs,
        s1_hold_end_probs=s1_hold_end_probs,
        s1_jump_probs=s1_jump_probs,
        s1_slot_probs=s1_slot_probs,
        stage2a_posteriors=stage2a_posteriors,
        s2a_logodds_beta=s2a_logodds_beta,
        s2a_kind_pool_weight=s2a_kind_pool_weight,
        s2a_kind_pool_mode=s2a_kind_pool_mode,
        extreme_twist_penalty=extreme_twist_penalty,
        s1_hold_prior_alpha=s1_hold_prior_alpha,
        s1_hold_prior_center=s1_hold_prior_center,
        s1_hold_prior_per_diff=s1_hold_prior_per_diff,
        s1_hold_prior_jump_guard=s1_hold_prior_jump_guard,
        s1_hold_end_alpha=s1_hold_end_alpha,
        s1_hold_end_center=s1_hold_end_center,
        s1_jump_prior_alpha=s1_jump_prior_alpha,
        s1_jump_prior_center=s1_jump_prior_center,
        s1_slot_prob_gate=s1_slot_prob_gate,
        s1_slot_prob_gate_width=s1_slot_prob_gate_width,
        rate_control_bands=rate_control_bands,
        s1_hold_rate_control=s1_hold_rate_control,
        s1_hold_rc_gate=s1_hold_rc_gate,
        note_kind_temperature=note_kind_temperature,
        hold_chain_penalty=hold_chain_penalty,
        streak_penalty=streak_penalty,
        hold_dur_decode_weight=hold_dur_decode_weight,
        selection_precision=selection_precision,
        compile_selection_step=compile_selection_step,
        hold_lookahead=hold_lookahead,
        mbr_beam=mbr_beam,
        mbr_mode=mbr_mode,
        hold_lookahead_margin=hold_lookahead_margin,
        diverse_hold_states=diverse_hold_states,
        beam_note_kind_temperature=beam_note_kind_temperature,
        trigger_kinds=trigger_kinds,
        diverse_kinds=diverse_kinds,
        biomech_weight=biomech_weight,
        beam_motif_alpha=beam_motif_alpha,
        motif_prior_alpha=motif_prior_alpha,
        stems48_44k=stems48_44k,
        disallow_sibling_stems48=bool(disallow_sibling_stems48),
        chroma=chroma,
        seed=seed,
    )
    roll_probs = None
    if float(roll_threshold) <= 1.0 and selection_eval.model_has_roll_head(
        selection_model
    ):
        roll_chart = selection_audio.build_selection_chart_for_onsets(
            times_sec,
            audio_path=audio_path,
            bpm=bpm,
            beat_grid=beat_grid,
            difficulty=difficulty,
            meter=meter,
            target_density=target_density,
            song_audio=song_audio,
            motif_prior_alpha=float(motif_prior_alpha),
            stems48_44k=stems48_44k,
            disallow_sibling_stems48=bool(disallow_sibling_stems48),
            chroma=chroma,
        )
        sel_dev = arrow_models.model_device(selection_model)
        eff_precision, _ = resolve_selection_precision_and_compile(
            sel_dev, selection_precision, compile_selection_step
        )
        roll_probs = selection_eval.predict_chart_roll_probs(
            [(selection_model, selection_exp)],
            [roll_chart],
            [1.0],
            codes,
            device=sel_dev,
            precision=eff_precision,
        )
    return selection_audio.codes_to_note_rows(
        times_sec,
        codes,
        roll_probs=roll_probs,
        roll_threshold=float(roll_threshold),
    )


__all__ = [
    "align_and_calibrate_s1_handoff",
    "predict_selection_arrow_codes_for_onsets",
    "predict_selection_arrows_for_onsets",
    "resolve_selection_precision_and_compile",
]
