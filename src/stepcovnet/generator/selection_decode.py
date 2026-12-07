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
    doublestep_penalty: float = 0.0,
    s1_hold_start_probs: np.ndarray | None = None,
    s1_hold_prior_alpha: float = sampling.DEFAULT_S1_HOLD_PRIOR_ALPHA,
    s1_hold_prior_center: float = sampling.DEFAULT_S1_HOLD_PRIOR_CENTER,
    note_kind_temperature: float = 1.0,
    selection_precision: str | None = "auto",
    compile_selection_step: bool | None = None,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Run constrained Stage-2 decoding and return ``(times_sec, codes)``."""
    del compile_selection_step
    chart = selection_audio.build_selection_chart_for_onsets(
        onsets,
        audio_path=audio_path,
        bpm=bpm,
        beat_grid=beat_grid,
        difficulty=difficulty,
        meter=meter,
        target_density=target_density,
        song_audio=song_audio,
        s1_hold_start_probs=s1_hold_start_probs,
    )
    sel_dev = arrow_models.model_device(selection_model)
    eff_precision, _ = resolve_selection_precision_and_compile(
        sel_dev, selection_precision, None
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
        doublestep_penalty=doublestep_penalty,
        s1_hold_prior_alpha=s1_hold_prior_alpha,
        s1_hold_prior_center=s1_hold_prior_center,
        note_kind_rate_control=note_kind_rate_control,
        note_kind_temperature=note_kind_temperature,
        precision=eff_precision,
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
    doublestep_penalty: float = 0.0,
    s1_hold_start_probs: np.ndarray | None = None,
    s1_hold_prior_alpha: float = sampling.DEFAULT_S1_HOLD_PRIOR_ALPHA,
    s1_hold_prior_center: float = sampling.DEFAULT_S1_HOLD_PRIOR_CENTER,
    note_kind_temperature: float = 1.0,
    selection_precision: str | None = "auto",
    compile_selection_step: bool | None = None,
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
        crossover_penalty: Optional additive logit penalty on
            crossover-completing single steps.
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
        doublestep_penalty=doublestep_penalty,
        s1_hold_start_probs=s1_hold_start_probs,
        s1_hold_prior_alpha=s1_hold_prior_alpha,
        s1_hold_prior_center=s1_hold_prior_center,
        note_kind_temperature=note_kind_temperature,
        selection_precision=selection_precision,
        compile_selection_step=compile_selection_step,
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
    doublestep_penalty: float = 0.0,
    s1_hold_start_probs: np.ndarray | None = None,
    s1_hold_prior_alpha: float = sampling.DEFAULT_S1_HOLD_PRIOR_ALPHA,
    s1_hold_prior_center: float = sampling.DEFAULT_S1_HOLD_PRIOR_CENTER,
    note_kind_temperature: float = 1.0,
    selection_precision: str | None = "auto",
    compile_selection_step: bool | None = None,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Run constrained Stage-2 ensemble decoding and return ``(times_sec, codes)``."""
    charts = [
        selection_audio.build_selection_chart_for_onsets(
            onsets,
            audio_path=audio_path,
            bpm=bpm,
            beat_grid=beat_grid,
            difficulty=difficulty,
            meter=meter,
            target_density=target_density,
            song_audio=song_audio_map[
                selection_audio.selection_audio_cache_key(member.experiment)
            ],
            s1_hold_start_probs=s1_hold_start_probs,
        )
        for member in ensemble.members
    ]
    loaded_pairs = [(m.model, m.experiment) for m in ensemble.members]
    ens_dev = arrow_models.model_device(ensemble)
    eff_precision, eff_compile = resolve_selection_precision_and_compile(
        ens_dev, selection_precision, compile_selection_step
    )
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
        doublestep_penalty=doublestep_penalty,
        s1_hold_prior_alpha=s1_hold_prior_alpha,
        s1_hold_prior_center=s1_hold_prior_center,
        note_kind_rate_control=note_kind_rate_control,
        note_kind_temperature=note_kind_temperature,
        meta_stacker=ensemble.meta_stacker,
        precision=eff_precision,
        compile_step=eff_compile,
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
    doublestep_penalty: float = 0.0,
    s1_hold_start_probs: np.ndarray | None = None,
    s1_hold_prior_alpha: float = sampling.DEFAULT_S1_HOLD_PRIOR_ALPHA,
    s1_hold_prior_center: float = sampling.DEFAULT_S1_HOLD_PRIOR_CENTER,
    note_kind_temperature: float = 1.0,
    selection_precision: str | None = "auto",
    compile_selection_step: bool | None = None,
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
        doublestep_penalty=doublestep_penalty,
        s1_hold_start_probs=s1_hold_start_probs,
        s1_hold_prior_alpha=s1_hold_prior_alpha,
        s1_hold_prior_center=s1_hold_prior_center,
        note_kind_temperature=note_kind_temperature,
        selection_precision=selection_precision,
        compile_selection_step=compile_selection_step,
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
