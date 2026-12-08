"""Single-chart Stage-2 solo and ensemble autoregressive decoding helpers."""

from __future__ import annotations

import numpy as np
import torch

from stepcovnet import beat_tracking
from stepcovnet.generator import arrow_models, selection_audio
from stepcovnet.selection import config as selection_config
from stepcovnet.selection import evaluation as selection_eval
from stepcovnet.selection.evaluation import sampling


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


def _align_and_calibrate_s1_handoff(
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
    s1_slot_probs: np.ndarray | None = None,
    s1_hold_prior_alpha: float = sampling.DEFAULT_S1_HOLD_PRIOR_ALPHA,
    s1_hold_prior_center: float = sampling.DEFAULT_S1_HOLD_PRIOR_CENTER,
    s1_hold_prior_per_diff: bool = False,
    s1_hold_prior_jump_guard: str = sampling.DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD,
    s1_hold_end_alpha: float = sampling.DEFAULT_S1_HOLD_END_ALPHA,
    s1_hold_end_center: float = sampling.DEFAULT_S1_HOLD_END_CENTER,
    s1_slot_prob_gate: float = 0.0,
    s1_slot_prob_gate_width: float = sampling.DEFAULT_S1_SLOT_PROB_GATE_WIDTH,
    rate_control_bands: str = "v4",
    s1_hold_rate_control: float = 0.0,
    s1_hold_rc_gate: float = 0.0,
    note_kind_temperature: float = 1.0,
    selection_precision: str | None = "auto",
    compile_selection_step: bool | None = None,
    selection_weight_int8: bool = False,
    hold_lookahead: int = 0,
    mbr_beam: int = 4,
    mbr_mode: str = "mbr",
    hold_lookahead_margin: float = 0.0,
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
    ) = _align_and_calibrate_s1_handoff(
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
    )
    chart.s1_slot_probs = aligned_sp
    sel_dev = arrow_models.model_device(selection_model)
    eff_precision, _ = resolve_selection_precision_and_compile(
        sel_dev, selection_precision, None
    )
    with sampling.rate_control_bands_scope(band_mode):
        if h_la > 0 and k_la > 1:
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
                s1_hold_prior_alpha=eff_alpha,
                s1_hold_prior_center=eff_center,
                s1_hold_prior_jump_guard=jump_guard,
                s1_hold_end_alpha=s1_hold_end_alpha,
                s1_hold_end_center=s1_hold_end_center,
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
            )
        else:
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
                s1_hold_prior_alpha=eff_alpha,
                s1_hold_prior_center=eff_center,
                s1_hold_prior_jump_guard=jump_guard,
                s1_hold_end_alpha=s1_hold_end_alpha,
                s1_hold_end_center=s1_hold_end_center,
                s1_hold_rate_control=s1_hold_rate_control,
                s1_hold_rc_gate=s1_hold_rc_gate,
                note_kind_rate_control=note_kind_rate_control,
                note_kind_temperature=note_kind_temperature,
                precision=eff_precision,
                weight_int8=selection_weight_int8,
                seed=seed,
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
    s1_slot_probs: np.ndarray | None = None,
    s1_hold_prior_alpha: float = sampling.DEFAULT_S1_HOLD_PRIOR_ALPHA,
    s1_hold_prior_center: float = sampling.DEFAULT_S1_HOLD_PRIOR_CENTER,
    s1_hold_prior_per_diff: bool = False,
    s1_hold_prior_jump_guard: str = sampling.DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD,
    s1_hold_end_alpha: float = sampling.DEFAULT_S1_HOLD_END_ALPHA,
    s1_hold_end_center: float = sampling.DEFAULT_S1_HOLD_END_CENTER,
    s1_slot_prob_gate: float = 0.0,
    s1_slot_prob_gate_width: float = sampling.DEFAULT_S1_SLOT_PROB_GATE_WIDTH,
    rate_control_bands: str = "v4",
    s1_hold_rate_control: float = 0.0,
    s1_hold_rc_gate: float = 0.0,
    note_kind_temperature: float = 1.0,
    selection_precision: str | None = "auto",
    compile_selection_step: bool | None = None,
    hold_lookahead: int = 0,
    mbr_beam: int = 4,
    mbr_mode: str = "mbr",
    hold_lookahead_margin: float = 0.0,
    seed: int,
) -> list[tuple[str, str]]:
    """Run constrained Stage-2 autoregressive decoding and format note rows.

    Args:
        onsets: 1D array of onset timestamps in seconds.
        selection_model: Loaded Stage-2 selection model.
        selection_exp: Matching :class:`SelectionExperimentConfig`.
        audio_path: Path to the source audio file.
        bpm: Fallback song BPM when ``beat_grid`` is ``None``.
        beat_grid: Optional tracked :class:`beat_tracking.BeatGrid`.
        difficulty: Difficulty label for chart conditioning.
        meter: Numeric StepMania chart meter.
        target_density: Target steps per beat.
        song_audio: Optional preloaded 100 Hz song audio feature array.
        greedy: Argmax when True; nucleus sampling otherwise.
        temperature: Sampling temperature when ``greedy=False``.
        top_p: Nucleus threshold when ``greedy=False``.
        kind_preserving_top_p: Preserve note-kind marginals before within-kind
            ``top_p`` truncation during stochastic sampling.
        hold_start_bias: Additive logit bias applied to legal hold-start classes.
        repetition_penalty_base: N-gram repetition penalty base.
        note_kind_rate_control: Apply bounded hold/jump rate control when True.
        crossover_penalty: Signed additive logit penalty on
            crossover-completing single steps (``0.0`` disables; ``> 0``
            penalizes crossovers; ``< 0`` boosts eligible crossed taps).
        crossover_deadband: Optional max upward logit bonus for crossover-rate
            deadband control (``0.0`` disables).
        doublestep_penalty: Optional additive logit penalty on
            hold-coincident doublestep single steps.
        selection_precision: Inference autocast precision (``"auto"``,
            ``"fp16"``, ``"bf16"``, or ``None``).
        compile_selection_step: Unused single-chart hook retained for parity.
        seed: Sampling RNG seed.

    Returns:
        List of ``(timestamp_str, base4_arrow_str)`` note tuples.
    """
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
        s1_slot_probs=s1_slot_probs,
        s1_hold_prior_alpha=s1_hold_prior_alpha,
        s1_hold_prior_center=s1_hold_prior_center,
        s1_hold_prior_per_diff=s1_hold_prior_per_diff,
        s1_hold_prior_jump_guard=s1_hold_prior_jump_guard,
        s1_hold_end_alpha=s1_hold_end_alpha,
        s1_hold_end_center=s1_hold_end_center,
        s1_slot_prob_gate=s1_slot_prob_gate,
        s1_slot_prob_gate_width=s1_slot_prob_gate_width,
        rate_control_bands=rate_control_bands,
        s1_hold_rate_control=s1_hold_rate_control,
        s1_hold_rc_gate=s1_hold_rc_gate,
        note_kind_temperature=note_kind_temperature,
        selection_precision=selection_precision,
        compile_selection_step=compile_selection_step,
        hold_lookahead=hold_lookahead,
        mbr_beam=mbr_beam,
        mbr_mode=mbr_mode,
        hold_lookahead_margin=hold_lookahead_margin,
        seed=seed,
    )
    return selection_audio.codes_to_note_rows(times_sec, codes)


def predict_selection_ensemble_arrow_codes_for_onsets(
    onsets: np.ndarray,
    *,
    ensemble: arrow_models.SelectionEnsembleArrowModelWrapper,
    audio_path: str,
    bpm: int,
    beat_grid: beat_tracking.BeatGrid | None,
    difficulty: str,
    meter: int,
    target_density: float,
    song_audio_map: dict[tuple[str, str], np.ndarray | None],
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
    s1_slot_probs: np.ndarray | None = None,
    s1_hold_prior_alpha: float = sampling.DEFAULT_S1_HOLD_PRIOR_ALPHA,
    s1_hold_prior_center: float = sampling.DEFAULT_S1_HOLD_PRIOR_CENTER,
    s1_hold_prior_per_diff: bool = False,
    s1_hold_prior_jump_guard: str = sampling.DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD,
    s1_hold_end_alpha: float = sampling.DEFAULT_S1_HOLD_END_ALPHA,
    s1_hold_end_center: float = sampling.DEFAULT_S1_HOLD_END_CENTER,
    s1_slot_prob_gate: float = 0.0,
    s1_slot_prob_gate_width: float = sampling.DEFAULT_S1_SLOT_PROB_GATE_WIDTH,
    rate_control_bands: str = "v4",
    s1_hold_rate_control: float = 0.0,
    s1_hold_rc_gate: float = 0.0,
    note_kind_temperature: float = 1.0,
    selection_precision: str | None = "auto",
    compile_selection_step: bool | None = None,
    selection_weight_int8: bool = False,
    hold_lookahead: int = 0,
    mbr_beam: int = 4,
    mbr_mode: str = "mbr",
    hold_lookahead_margin: float = 0.0,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Run constrained Stage-2 ensemble decoding and return ``(times_sec, codes)``."""
    h_la, k_la, margin_la, mode_la = sampling.validate_hold_lookahead_options(
        hold_lookahead,
        mbr_beam,
        hold_lookahead_margin=hold_lookahead_margin,
        mbr_mode=mbr_mode,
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
    ) = _align_and_calibrate_s1_handoff(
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
    charts = []
    for member in ensemble.members:
        ch = selection_audio.build_selection_chart_for_onsets(
            sorted_onsets,
            audio_path=audio_path,
            bpm=bpm,
            beat_grid=beat_grid,
            difficulty=difficulty,
            meter=meter,
            target_density=target_density,
            song_audio=song_audio_map[
                selection_audio.selection_audio_cache_key(member.experiment)
            ],
            s1_hold_start_probs=eff_hp,
            s1_hold_end_probs=aligned_he,
        )
        ch.s1_slot_probs = aligned_sp
        charts.append(ch)
    loaded_pairs = [(m.model, m.experiment) for m in ensemble.members]
    ens_dev = arrow_models.model_device(ensemble)
    eff_precision, eff_compile = resolve_selection_precision_and_compile(
        ens_dev, selection_precision, compile_selection_step
    )
    with sampling.rate_control_bands_scope(band_mode):
        codes = selection_eval.generate_chart_ensemble_autoregressive(
            loaded_pairs,
            charts,
            ensemble.weights,
            blend_mode=ensemble.blend_mode,
            device=ens_dev,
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
            s1_hold_prior_alpha=eff_alpha,
            s1_hold_prior_center=eff_center,
            s1_hold_prior_jump_guard=jump_guard,
            s1_hold_end_alpha=s1_hold_end_alpha,
            s1_hold_end_center=s1_hold_end_center,
            s1_hold_rate_control=s1_hold_rate_control,
            s1_hold_rc_gate=s1_hold_rc_gate,
            note_kind_rate_control=note_kind_rate_control,
            note_kind_temperature=note_kind_temperature,
            meta_stacker=ensemble.meta_stacker,
            precision=eff_precision,
            compile_step=eff_compile,
            weight_int8=selection_weight_int8,
            hold_lookahead=h_la,
            mbr_beam=k_la,
            mbr_use_marginal=(mode_la == "mbr"),
            hold_lookahead_margin=margin_la,
            seed=seed,
        )
    return selection_audio.filter_nonzero_arrow_codes(charts[0].times_sec, codes)


def predict_selection_ensemble_arrows_for_onsets(
    onsets: np.ndarray,
    *,
    ensemble: arrow_models.SelectionEnsembleArrowModelWrapper,
    audio_path: str,
    bpm: int,
    beat_grid: beat_tracking.BeatGrid | None,
    difficulty: str,
    meter: int,
    target_density: float,
    song_audio_map: dict[tuple[str, str], np.ndarray | None],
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
    s1_slot_probs: np.ndarray | None = None,
    s1_hold_prior_alpha: float = sampling.DEFAULT_S1_HOLD_PRIOR_ALPHA,
    s1_hold_prior_center: float = sampling.DEFAULT_S1_HOLD_PRIOR_CENTER,
    s1_hold_prior_per_diff: bool = False,
    s1_hold_prior_jump_guard: str = sampling.DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD,
    s1_hold_end_alpha: float = sampling.DEFAULT_S1_HOLD_END_ALPHA,
    s1_hold_end_center: float = sampling.DEFAULT_S1_HOLD_END_CENTER,
    s1_slot_prob_gate: float = 0.0,
    s1_slot_prob_gate_width: float = sampling.DEFAULT_S1_SLOT_PROB_GATE_WIDTH,
    rate_control_bands: str = "v4",
    s1_hold_rate_control: float = 0.0,
    s1_hold_rc_gate: float = 0.0,
    note_kind_temperature: float = 1.0,
    selection_precision: str | None = "auto",
    compile_selection_step: bool | None = None,
    hold_lookahead: int = 0,
    mbr_beam: int = 4,
    mbr_mode: str = "mbr",
    hold_lookahead_margin: float = 0.0,
    seed: int,
) -> list[tuple[str, str]]:
    """Run constrained Stage-2 ensemble autoregressive decoding and format note rows."""
    times_sec, codes = predict_selection_ensemble_arrow_codes_for_onsets(
        onsets,
        ensemble=ensemble,
        audio_path=audio_path,
        bpm=bpm,
        beat_grid=beat_grid,
        difficulty=difficulty,
        meter=meter,
        target_density=target_density,
        song_audio_map=song_audio_map,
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
        s1_slot_probs=s1_slot_probs,
        s1_hold_prior_alpha=s1_hold_prior_alpha,
        s1_hold_prior_center=s1_hold_prior_center,
        s1_hold_prior_per_diff=s1_hold_prior_per_diff,
        s1_hold_prior_jump_guard=s1_hold_prior_jump_guard,
        s1_hold_end_alpha=s1_hold_end_alpha,
        s1_hold_end_center=s1_hold_end_center,
        s1_slot_prob_gate=s1_slot_prob_gate,
        s1_slot_prob_gate_width=s1_slot_prob_gate_width,
        rate_control_bands=rate_control_bands,
        s1_hold_rate_control=s1_hold_rate_control,
        s1_hold_rc_gate=s1_hold_rc_gate,
        note_kind_temperature=note_kind_temperature,
        selection_precision=selection_precision,
        compile_selection_step=compile_selection_step,
        hold_lookahead=hold_lookahead,
        mbr_beam=mbr_beam,
        mbr_mode=mbr_mode,
        hold_lookahead_margin=hold_lookahead_margin,
        seed=seed,
    )
    return selection_audio.codes_to_note_rows(times_sec, codes)


__all__ = [
    "predict_selection_arrow_codes_for_onsets",
    "predict_selection_arrows_for_onsets",
    "predict_selection_ensemble_arrow_codes_for_onsets",
    "predict_selection_ensemble_arrows_for_onsets",
    "resolve_selection_precision_and_compile",
]
