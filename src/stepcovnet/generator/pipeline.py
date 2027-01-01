"""End-to-end audio-to-OutputData chart generation pipeline."""

from __future__ import annotations

import collections.abc
import math
import pathlib
from typing import Any

import numpy as np
import torch

from stepcovnet import beat_tracking
from stepcovnet.beat_tracking import onset_envelope
from stepcovnet.core import audio_metadata, preset_validators
from stepcovnet.generator import (
    arrow_models,
    best_of_n_bridge,
    kind_planner_runtime,
    media,
    pipeline_pack,
    presets,
    selection_audio,
    selection_decode,
    sm_format,
)
from stepcovnet.generator import intro_holds as intro_holds_mod
from stepcovnet.generator import intro_notes as intro_notes_mod
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage2 import config as selection_config
from stepcovnet.stage2 import evaluation as selection_eval
from stepcovnet.stage2.evaluation import hold_lookahead_biomech, sampling


def safe_estimate_sample_preview(
    audio_path: str,
    beat_grid: beat_tracking.BeatGrid | None,
) -> tuple[float, float]:
    """Compute ``(sample_start, sample_length)`` when ``audio_path`` exists on disk."""
    if not audio_path or not pathlib.Path(audio_path).is_file():
        return 0.0, 15.0
    bt_mod = arrow_models.resolve_facade_attr("beat_tracking", beat_tracking)
    try:
        return bt_mod.estimate_sample_preview(audio_path, beat_grid=beat_grid)
    except Exception:  # noqa: BLE001
        return 0.0, 15.0


def predict_notes_for_onsets(
    onsets: np.ndarray,
    *,
    sel_pair: tuple[torch.nn.Module, selection_config.SelectionExperimentConfig] | None,
    sel_ens: arrow_models.SelectionEnsembleArrowModelWrapper | None,
    selection_song_audio: np.ndarray | None,
    selection_song_audio_map: dict[tuple[str, str], np.ndarray | None] | None,
    audio_path: str,
    bpm: int,
    beat_grid: beat_tracking.BeatGrid | None,
    difficulty: str,
    meter: int,
    target_density: float,
    selection_greedy: bool,
    selection_temperature: float,
    selection_top_p: float,
    selection_kind_preserving_top_p: bool,
    selection_hold_bias: float,
    selection_rep_penalty: float,
    selection_rate_control: bool,
    selection_crossover_penalty: float = 0.0,
    selection_crossover_deadband: float = 0.0,
    selection_doublestep_penalty: float = 0.0,
    s1_hold_start_probs: np.ndarray | None = None,
    s1_hold_end_probs: np.ndarray | None = None,
    s1_jump_probs: np.ndarray | None = None,
    s1_slot_probs: np.ndarray | None = None,
    stage2a_posteriors: np.ndarray | None = None,
    selection_kind_planner_logodds_beta: float = sampling.DEFAULT_S2A_LOGODDS_BETA,
    selection_kind_planner_pool_weight: float = sampling.DEFAULT_S2A_POOL_WEIGHT,
    selection_kind_planner_pool_mode: str = kind_planner_runtime.DEFAULT_S2A_POOL_MODE,
    selection_extreme_twist_penalty: float = kind_planner_runtime.DEFAULT_EXTREME_TWIST_PENALTY,
    selection_s1_hold_prior_alpha: float = sampling.DEFAULT_S1_HOLD_PRIOR_ALPHA,
    selection_s1_hold_prior_center: float = sampling.DEFAULT_S1_HOLD_PRIOR_CENTER,
    selection_s1_hold_prior_per_diff: bool = False,
    selection_s1_hold_prior_jump_guard: str = sampling.DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD,
    s1_hold_end_alpha: float = sampling.DEFAULT_S1_HOLD_END_ALPHA,
    s1_hold_end_center: float = sampling.DEFAULT_S1_HOLD_END_CENTER,
    selection_s1_jump_prior_alpha: float = sampling.DEFAULT_S1_JUMP_PRIOR_ALPHA,
    selection_s1_jump_prior_center: float = sampling.DEFAULT_S1_JUMP_PRIOR_CENTER,
    selection_s1_slot_prob_gate: float = 0.0,
    selection_s1_slot_prob_gate_width: float = sampling.DEFAULT_S1_SLOT_PROB_GATE_WIDTH,
    selection_rate_control_bands: str = "v4",
    selection_s1_hold_rate_control: float = 0.0,
    selection_s1_hold_rc_gate: float = 0.0,
    selection_note_kind_temperature: float = 1.0,
    selection_precision: str | None = "auto",
    compile_selection_step: bool | None = None,
    selection_hold_lookahead: int = 0,
    selection_mbr_beam: int = 4,
    selection_mbr_mode: str = "mbr",
    selection_hold_lookahead_margin: float = 0.0,
    selection_hold_lookahead_top_m: int = 0,
    selection_hold_lookahead_diverse_hold_states: bool = False,
    selection_hold_lookahead_beam_t_nk: float | None = None,
    selection_hold_lookahead_trigger_kinds: bool = False,
    selection_hold_lookahead_diverse_kinds: bool = False,
    selection_hold_lookahead_biomech_w: float = 0.0,
    selection_hold_lookahead_motif_alpha: float = 0.0,
    selection_motif_alpha: float = 0.0,
    selection_roll_threshold: float = selection_eval.DEFAULT_ROLL_THRESHOLD,
    stems48_44k: np.ndarray | None = None,
    disallow_sibling_stems48: bool = False,
    chroma: np.ndarray | None = None,
    seed: int,
) -> list[tuple[str, str]]:
    """Dispatch arrow decoding for one difficulty across Stage-2 ensemble or solo."""
    if sel_ens is not None:
        assert selection_song_audio_map is not None
        return selection_decode.predict_selection_ensemble_arrows_for_onsets(
            onsets,
            ensemble=sel_ens,
            audio_path=audio_path,
            bpm=bpm,
            beat_grid=beat_grid,
            difficulty=difficulty,
            meter=meter,
            target_density=target_density,
            song_audio_map=selection_song_audio_map,
            greedy=selection_greedy,
            temperature=selection_temperature,
            top_p=selection_top_p,
            kind_preserving_top_p=selection_kind_preserving_top_p,
            hold_start_bias=selection_hold_bias,
            repetition_penalty_base=selection_rep_penalty,
            note_kind_rate_control=selection_rate_control,
            crossover_penalty=selection_crossover_penalty,
            crossover_deadband=selection_crossover_deadband,
            doublestep_penalty=selection_doublestep_penalty,
            s1_hold_start_probs=s1_hold_start_probs,
            s1_hold_end_probs=s1_hold_end_probs,
            s1_jump_probs=s1_jump_probs,
            s1_slot_probs=s1_slot_probs,
            stage2a_posteriors=stage2a_posteriors,
            s2a_logodds_beta=selection_kind_planner_logodds_beta,
            s2a_kind_pool_weight=selection_kind_planner_pool_weight,
            s2a_kind_pool_mode=selection_kind_planner_pool_mode,
            extreme_twist_penalty=selection_extreme_twist_penalty,
            s1_hold_prior_alpha=selection_s1_hold_prior_alpha,
            s1_hold_prior_center=selection_s1_hold_prior_center,
            s1_hold_prior_per_diff=selection_s1_hold_prior_per_diff,
            s1_hold_prior_jump_guard=selection_s1_hold_prior_jump_guard,
            s1_hold_end_alpha=s1_hold_end_alpha,
            s1_hold_end_center=s1_hold_end_center,
            s1_jump_prior_alpha=selection_s1_jump_prior_alpha,
            s1_jump_prior_center=selection_s1_jump_prior_center,
            s1_slot_prob_gate=selection_s1_slot_prob_gate,
            s1_slot_prob_gate_width=selection_s1_slot_prob_gate_width,
            rate_control_bands=selection_rate_control_bands,
            s1_hold_rate_control=selection_s1_hold_rate_control,
            s1_hold_rc_gate=selection_s1_hold_rc_gate,
            note_kind_temperature=selection_note_kind_temperature,
            selection_precision=selection_precision,
            compile_selection_step=compile_selection_step,
            hold_lookahead=selection_hold_lookahead,
            mbr_beam=selection_mbr_beam,
            mbr_mode=selection_mbr_mode,
            hold_lookahead_margin=selection_hold_lookahead_margin,
            hold_lookahead_top_m=selection_hold_lookahead_top_m,
            diverse_hold_states=selection_hold_lookahead_diverse_hold_states,
            beam_note_kind_temperature=selection_hold_lookahead_beam_t_nk,
            trigger_kinds=selection_hold_lookahead_trigger_kinds,
            diverse_kinds=selection_hold_lookahead_diverse_kinds,
            biomech_weight=selection_hold_lookahead_biomech_w,
            beam_motif_alpha=selection_hold_lookahead_motif_alpha,
            motif_prior_alpha=selection_motif_alpha,
            roll_threshold=selection_roll_threshold,
            stems48_44k=stems48_44k,
            disallow_sibling_stems48=bool(disallow_sibling_stems48),
            chroma=chroma,
            seed=seed,
        )
    assert sel_pair is not None
    return selection_decode.predict_selection_arrows_for_onsets(
        onsets,
        selection_model=sel_pair[0],
        selection_exp=sel_pair[1],
        audio_path=audio_path,
        bpm=bpm,
        beat_grid=beat_grid,
        difficulty=difficulty,
        meter=meter,
        target_density=target_density,
        song_audio=selection_song_audio,
        greedy=selection_greedy,
        temperature=selection_temperature,
        top_p=selection_top_p,
        kind_preserving_top_p=selection_kind_preserving_top_p,
        hold_start_bias=selection_hold_bias,
        repetition_penalty_base=selection_rep_penalty,
        note_kind_rate_control=selection_rate_control,
        crossover_penalty=selection_crossover_penalty,
        crossover_deadband=selection_crossover_deadband,
        doublestep_penalty=selection_doublestep_penalty,
        s1_hold_start_probs=s1_hold_start_probs,
        s1_hold_end_probs=s1_hold_end_probs,
        s1_jump_probs=s1_jump_probs,
        s1_slot_probs=s1_slot_probs,
        stage2a_posteriors=stage2a_posteriors,
        s2a_logodds_beta=selection_kind_planner_logodds_beta,
        s2a_kind_pool_weight=selection_kind_planner_pool_weight,
        s2a_kind_pool_mode=selection_kind_planner_pool_mode,
        extreme_twist_penalty=selection_extreme_twist_penalty,
        s1_hold_prior_alpha=selection_s1_hold_prior_alpha,
        s1_hold_prior_center=selection_s1_hold_prior_center,
        s1_hold_prior_per_diff=selection_s1_hold_prior_per_diff,
        s1_hold_prior_jump_guard=selection_s1_hold_prior_jump_guard,
        s1_hold_end_alpha=s1_hold_end_alpha,
        s1_hold_end_center=s1_hold_end_center,
        s1_jump_prior_alpha=selection_s1_jump_prior_alpha,
        s1_jump_prior_center=selection_s1_jump_prior_center,
        s1_slot_prob_gate=selection_s1_slot_prob_gate,
        s1_slot_prob_gate_width=selection_s1_slot_prob_gate_width,
        rate_control_bands=selection_rate_control_bands,
        s1_hold_rate_control=selection_s1_hold_rate_control,
        s1_hold_rc_gate=selection_s1_hold_rc_gate,
        note_kind_temperature=selection_note_kind_temperature,
        selection_precision=selection_precision,
        compile_selection_step=compile_selection_step,
        hold_lookahead=selection_hold_lookahead,
        mbr_beam=selection_mbr_beam,
        mbr_mode=selection_mbr_mode,
        hold_lookahead_margin=selection_hold_lookahead_margin,
        diverse_hold_states=selection_hold_lookahead_diverse_hold_states,
        beam_note_kind_temperature=selection_hold_lookahead_beam_t_nk,
        trigger_kinds=selection_hold_lookahead_trigger_kinds,
        diverse_kinds=selection_hold_lookahead_diverse_kinds,
        biomech_weight=selection_hold_lookahead_biomech_w,
        beam_motif_alpha=selection_hold_lookahead_motif_alpha,
        motif_prior_alpha=selection_motif_alpha,
        roll_threshold=selection_roll_threshold,
        stems48_44k=stems48_44k,
        disallow_sibling_stems48=bool(disallow_sibling_stems48),
        chroma=chroma,
        seed=seed,
    )


def generate_output_data(
    *,
    audio_path: str,
    song_title: str = "",
    bpm: int | None = None,
    onset_model: Any,
    arrow_model: Any,
    use_post_processing: bool = False,
    beat_tracker: str = beat_tracking.TRACKER_AUTO,
    snap_beats: bool = False,
    target_density: float = 2.0,
    meter: int = 10,
    threshold: float = 0.5,
    s1_bar_phase_tta: bool = False,
    s1_intro_preroll_beats: int = stage1_inference.DEFAULT_S1_INTRO_PREROLL_BEATS,
    s1_intro_threshold: float | None = None,
    subslot_offset_scale: float = 0.0,
    s1_beat_vocab_blend_weight: float = 0.0,
    s1_beat_hmm_alpha: float = 0.0,
    s1_beat_card_weight: float = 0.0,
    s1_density_clamp_band: float = 0.0,
    s1_density_clamp_max_shift: float = 0.8,
    s1_gap4_nms_prob_cap: float = 0.0,
    s1_quiet_rel_db: float | None = None,
    s1_quiet_window_sec: float = 0.25,
    s1_riff_boost: float = 0.0,
    s1_vocal_boost: float = 0.0,
    all_difficulties: bool = False,
    difficulties: collections.abc.Sequence[stage1_inference.DifficultyPreset]
    | None = None,
    use_mert_cache: bool = True,
    selection_greedy: bool = False,
    selection_temperature: float = 1.0,
    selection_top_p: float = 0.95,
    selection_kind_preserving_top_p: bool = True,
    selection_hold_bias: float = 0.0,
    selection_rep_penalty: float = 1.07,
    selection_rate_control: bool = True,
    selection_crossover_penalty: float = 0.0,
    selection_crossover_deadband: float = 0.0,
    selection_doublestep_penalty: float = 3.0,
    selection_fast_jack_penalty: float = 0.0,
    selection_fast_jump_overlap_penalty: float = 0.0,
    selection_fast_jack_max_ms: float = sampling.DEFAULT_FAST_JACK_MAX_MS,
    selection_fourgram_rep_penalty: float = 0.0,
    selection_stream_jump_damping: float = 0.0,
    selection_trill_penalty: float = sampling.DEFAULT_TRILL_PENALTY,
    selection_cycle_penalty: float = sampling.DEFAULT_CYCLE_PENALTY,
    selection_s1_hold_prior_alpha: float = sampling.DEFAULT_S1_HOLD_PRIOR_ALPHA,
    selection_s1_hold_prior_center: float = sampling.DEFAULT_S1_HOLD_PRIOR_CENTER,
    selection_s1_hold_prior_per_diff: bool = False,
    selection_s1_hold_prior_jump_guard: str = sampling.DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD,
    s1_hold_end_alpha: float = sampling.DEFAULT_S1_HOLD_END_ALPHA,
    s1_hold_end_center: float = sampling.DEFAULT_S1_HOLD_END_CENTER,
    selection_s1_jump_prior_alpha: float = sampling.DEFAULT_S1_JUMP_PRIOR_ALPHA,
    selection_s1_jump_prior_center: float = sampling.DEFAULT_S1_JUMP_PRIOR_CENTER,
    selection_s1_slot_prob_gate: float = 0.0,
    selection_s1_slot_prob_gate_width: float = sampling.DEFAULT_S1_SLOT_PROB_GATE_WIDTH,
    selection_rate_control_bands: str = "v4",
    selection_kind_planner_path: str | None = None,
    selection_kind_planner_paths: collections.abc.Sequence[str] | None = None,
    selection_kind_planner_weights: collections.abc.Sequence[float] | None = None,
    selection_kind_planner_pool_weight: float = sampling.DEFAULT_S2A_POOL_WEIGHT,
    selection_kind_planner_pool_mode: str = kind_planner_runtime.DEFAULT_S2A_POOL_MODE,
    selection_kind_planner_logodds_beta: float = sampling.DEFAULT_S2A_LOGODDS_BETA,
    selection_kind_planner_jump_logodds_beta: float = (
        sampling.DEFAULT_S2A_JUMP_LOGODDS_BETA
    ),
    selection_kind_planner_keep_s1_priors: bool = False,
    selection_drum_repeat_guard: bool = False,
    selection_drum_repeat_jack_bonus: float = sampling.DEFAULT_DRUM_REPEAT_JACK_BONUS,
    selection_extreme_twist_penalty: float = kind_planner_runtime.DEFAULT_EXTREME_TWIST_PENALTY,
    selection_s1_hold_rate_control: float = 0.0,
    selection_s1_hold_rc_gate: float = 0.0,
    selection_note_kind_temperature: float = 1.0,
    selection_precision: str | None = "auto",
    compile_selection_step: bool | None = None,
    compile_step_inductor: bool = False,
    selection_hold_lookahead: int = 0,
    selection_mbr_beam: int = 4,
    selection_mbr_mode: str = "mbr",
    selection_hold_lookahead_margin: float = 0.0,
    selection_hold_lookahead_top_m: int = 0,
    selection_hold_lookahead_diverse_hold_states: bool = False,
    selection_hold_lookahead_beam_t_nk: float | None = None,
    selection_hold_lookahead_trigger_kinds: bool = False,
    selection_hold_lookahead_diverse_kinds: bool = False,
    selection_hold_lookahead_biomech_w: float = 0.0,
    selection_hold_lookahead_motif_alpha: float = 0.0,
    intro_holds: bool = False,
    intro_notes: bool = False,
    selection_motif_alpha: float = 0.0,
    selection_best_of_n: int = 1,
    selection_learned_verifier_path: str | None = None,
    selection_learned_verifier_mode: str = preset_validators.DEFAULT_LEARNED_VERIFIER_MODE,
    selection_learned_verifier_blend: float = preset_validators.DEFAULT_LEARNED_VERIFIER_BLEND,
    selection_roll_threshold: float = selection_eval.DEFAULT_ROLL_THRESHOLD,
    seed: int = 42,
) -> sm_format.OutputData:
    """Generate step chart data for an audio file using ITGPT placement + Stage-2 selection.

    Uses a beat-slot ITGPT-MERT placement model (with the built-in ``beat_this``
    tracker by default, or ``librosa`` fallback) to place step onsets, then
    decodes arrow patterns via a Stage-2 selection checkpoint or ensemble.

    Args:
        audio_path: Path to the input audio file.
        song_title: Song title written into the output header. Optional; when
            empty, uses the embedded audio title tag or audio filename stem.
        bpm: Optional song BPM; derived from the tracked beat grid when omitted.
        onset_model: Trained PyTorch ITGPT placement model or
            :class:`stepcovnet.stage1_inference.OnsetEnsembleModelWrapper`.
        arrow_model: Loaded Stage-2 selection wrapper, ``(model, config)``
            pair, or :class:`SelectionEnsembleArrowModelWrapper`.
        use_post_processing: Deprecated legacy parameter retained for CLI
            compatibility (unused by ITGPT placement models).
        beat_tracker: Beat tracker backend (``"auto"``, ``"beat_this"``, ``"librosa"``).
        snap_beats: Align estimated beats to audio onset-strength peaks via a
            constant song-level phase offset.
        target_density: Target steps per beat for density-conditioned ITGPT models.
        meter: Difficulty meter for meter-conditioned ITGPT models.
        threshold: Onset probability threshold.
        all_difficulties: When True, generate a full 5-difficulty pack
            (``Beginner`` through ``Challenge``) in a single beat-tracking and
            MERT pass.
        intro_holds: When True, synthesize opt-in soft acoustic holds strictly
            inside long empty audible intros (``>= 8`` leading beats) without
            altering body/outro rows.
        difficulties: Optional custom sequence of
            :class:`stepcovnet.stage1_inference.DifficultyPreset` overrides (implies
            multi-difficulty pack generation).
        use_mert_cache: Cache extracted MERT audio features by audio SHA-256 hash
            so subsequent runs on the same song skip MERT inference.
        selection_greedy: Use greedy argmax instead of nucleus sampling for
            Stage-2 selection models.
        selection_temperature: Softmax temperature for Stage-2 selection
            sampling when ``selection_greedy=False``.
        selection_note_kind_temperature: Independent softmax temperature
            ``T_nk`` for note-kind marginals (``1.0`` preserves unsharpened
            marginals; ``< 1.0`` sharpens note-kind choice independently of
            arrow directions).
        selection_top_p: Nucleus probability threshold for Stage-2 selection
            sampling when ``selection_greedy=False``.
        selection_kind_preserving_top_p: Preserve unclipped note-kind marginals
            before applying ``selection_top_p`` within each note kind.
        selection_hold_bias: Additive logit bias applied to legal hold-start
            classes during Stage-2 selection decoding.
        selection_rep_penalty: N-gram repetition penalty base for Stage-2
            selection decoding (``1.0`` disables).
        selection_rate_control: When True and ``selection_greedy=False``, apply
            bounded difficulty-conditioned proportional control over hold-start
            and jump rates to avoid zero-hold/zero-jump style lock-in.
        selection_crossover_penalty: Signed logit penalty on
            crossover-completing single steps during Stage-2 decoding
            (default ``0.0``; ``>0`` penalizes, ``<0`` boosts eligible crossed taps).
        selection_crossover_deadband: Optional max upward logit bonus for
            crossover-rate deadband control (default ``0.0`` disables).
        selection_doublestep_penalty: Additive logit penalty on
            hold-coincident doublestep single steps during Stage-2 decoding
            (default ``3.0``; ``0.0`` disables).
        selection_precision: Inference autocast precision for Stage-2 selection
            (``"auto"`` uses mixed precision on CUDA and fp32 on CPU).
        compile_selection_step: Enable static-bucket CUDA Graph / compiled
            stepping during Stage-2 decoding (defaults to True on CUDA).
        seed: Sampling seed for Stage-2 selection decoding.

    Returns:
        Populated :class:`OutputData`.

    Raises:
        ValueError: If ``onset_model`` or ``arrow_model`` is unsupported,
            ``difficulties`` is empty, or no onsets are predicted.
    """
    del use_post_processing
    s1_blend_w = float(s1_beat_vocab_blend_weight)
    if not math.isfinite(s1_blend_w) or s1_blend_w < 0.0:
        raise ValueError(
            "s1_beat_vocab_blend_weight must be finite and >= 0.0, "
            f"got {s1_beat_vocab_blend_weight!r}"
        )
    s1_hmm_a = float(s1_beat_hmm_alpha)
    if not math.isfinite(s1_hmm_a) or not (0.0 <= s1_hmm_a <= 1.0):
        raise ValueError(
            "s1_beat_hmm_alpha must be finite and in [0.0, 1.0], "
            f"got {s1_beat_hmm_alpha!r}"
        )
    s1_card_w = stage1_inference.validate_s1_beat_card_weight(s1_beat_card_weight)
    s1_clamp_band, s1_clamp_max_shift, s1_gap4_cap = (
        stage1_inference.validate_s1_density_clamp_and_nms(
            s1_density_clamp_band,
            s1_density_clamp_max_shift,
            s1_gap4_nms_prob_cap,
        )
    )
    s1_intro_preroll = stage1_inference.validate_s1_intro_preroll_beats(
        s1_intro_preroll_beats
    )
    s1_intro_thr = stage1_inference.validate_s1_intro_threshold(s1_intro_threshold)
    subslot_scale = stage1_inference.validate_subslot_offset_scale(subslot_offset_scale)
    quiet_rel_db, quiet_win = stage1_inference.validate_s1_quiet_gate(
        s1_quiet_rel_db, s1_quiet_window_sec
    )
    sampling.validate_note_kind_temperature(selection_note_kind_temperature)
    band_mode = sampling.validate_rate_control_bands(selection_rate_control_bands)
    sampling.validate_s2a_pool_weight(selection_kind_planner_pool_weight)
    sampling.validate_s2a_logodds_beta(selection_kind_planner_logodds_beta)
    s2a_jump_beta = sampling.validate_s2a_jump_logodds_beta(
        selection_kind_planner_jump_logodds_beta
    )
    drum_rep_bonus = sampling.validate_drum_repeat_jack_bonus(
        selection_drum_repeat_jack_bonus
    )
    s2a_pool_mode = kind_planner_runtime.validate_s2a_pool_mode(
        selection_kind_planner_pool_mode
    )
    kp_paths, kp_weights = preset_validators.resolve_kind_planner_spec(
        selection_kind_planner_path,
        selection_kind_planner_paths,
        selection_kind_planner_weights,
    )
    twist_penalty = kind_planner_runtime.validate_extreme_twist_penalty(
        selection_extreme_twist_penalty
    )
    best_of_n_val = presets.validate_selection_best_of_n(selection_best_of_n)
    lv_path = preset_validators.validate_learned_verifier_path(
        selection_learned_verifier_path
    )
    lv_mode = preset_validators.validate_learned_verifier_mode(
        selection_learned_verifier_mode
    )
    lv_blend = preset_validators.validate_learned_verifier_blend(
        selection_learned_verifier_blend
    )
    trill_penalty_val = sampling.validate_trill_penalty(selection_trill_penalty)
    cycle_penalty_val = sampling.validate_cycle_penalty(selection_cycle_penalty)
    s1_rc_strength = sampling.validate_s1_hold_rate_control(
        selection_s1_hold_rate_control
    )
    s1_rc_gate = sampling.validate_s1_hold_rc_gate(selection_s1_hold_rc_gate)
    sampling.validate_s1_hold_end_params(s1_hold_end_alpha, s1_hold_end_center)
    sampling.validate_s1_jump_prior_params(
        selection_s1_jump_prior_alpha, selection_s1_jump_prior_center
    )
    h_la, k_la, margin_la, mode_la = sampling.validate_hold_lookahead_options(
        selection_hold_lookahead,
        selection_mbr_beam,
        hold_lookahead_margin=selection_hold_lookahead_margin,
        mbr_mode=selection_mbr_mode,
    )
    top_m_la = selection_eval.validate_hold_lookahead_top_m(
        selection_hold_lookahead_top_m
    )
    beam_cfg = hold_lookahead_biomech.build_beam_config_from_kwargs(
        beam_note_kind_temperature=selection_hold_lookahead_beam_t_nk,
        trigger_kinds=selection_hold_lookahead_trigger_kinds,
        diverse_kinds=selection_hold_lookahead_diverse_kinds,
        biomech_weight=selection_hold_lookahead_biomech_w,
        beam_motif_alpha=selection_hold_lookahead_motif_alpha,
    )
    eff_beam_cfg = (
        None if hold_lookahead_biomech.is_default_beam_config(beam_cfg) else beam_cfg
    )
    if not arrow_models.is_itgpt_placement_model(onset_model):
        raise ValueError(
            "Expected a beat-slot ITGPT placement onset model, got "
            f"{type(onset_model).__name__}"
        )
    s1_mod = arrow_models.resolve_facade_attr("stage1_inference", stage1_inference)
    preload_fn = arrow_models.resolve_facade_hook(
        "preload_selection_audio_for_song",
        selection_audio.preload_selection_audio_for_song,
    )
    sample_preview_fn = arrow_models.resolve_facade_hook(
        "safe_estimate_sample_preview",
        safe_estimate_sample_preview,
        legacy_name="_safe_estimate_sample_preview",
    )

    sel_ens = arrow_models.unpack_selection_arrow_ensemble(arrow_model)
    sel_pair = (
        None
        if sel_ens is not None
        else arrow_models.unpack_selection_arrow_model(arrow_model)
    )
    if sel_ens is None and sel_pair is None:
        raise ValueError(
            "Expected a Stage-2 selection wrapper, (model, config) pair, or "
            f"ensemble, got {type(arrow_model).__name__}"
        )

    pack_mode = bool(all_difficulties or difficulties is not None)
    hmm_params = (
        getattr(
            s1_mod,
            "resolve_stage1_beat_hmm_params",
            stage1_inference.resolve_stage1_beat_hmm_params,
        )(onset_model, s1_beat_hmm_alpha=s1_hmm_a)
        if s1_hmm_a > 0.0
        else None
    )
    meta = audio_metadata.read_audio_metadata(audio_path)
    sib = media.discover_sibling_media(audio_path)
    effective_artist = meta.artist or sib.artist
    raw_title = (
        song_title.strip()
        or meta.title
        or sib.title
        or pathlib.Path(audio_path).stem
        or "Untitled"
    )
    resolved_title = media.strip_redundant_artist_prefix(raw_title, effective_artist)

    if pack_mode:
        tg_cur = sampling.get_active_trill_guard()
        cg_cur = sampling.get_active_cycle_guard()
        sampling.validate_fast_jack_max_ms(selection_fast_jack_max_ms)
        sampling.validate_fourgram_rep_penalty(selection_fourgram_rep_penalty)
        with (
            sampling.fast_transition_guard_scope(
                fast_jack_penalty=selection_fast_jack_penalty,
                fast_jump_overlap_penalty=selection_fast_jump_overlap_penalty,
                max_dt_sec=(
                    float(selection_fast_jack_max_ms)
                    / sampling.fourgram_guard.MS_PER_SEC
                ),
            ),
            sampling.fourgram_rep_guard_scope(penalty=selection_fourgram_rep_penalty),
            sampling.stream_jump_damping_scope(selection_stream_jump_damping),
            sampling.trill_guard_scope(
                penalty=trill_penalty_val,
                min_run=tg_cur.min_run,
                max_penalty=tg_cur.max_penalty,
            ),
            sampling.cycle_guard_scope(
                penalty=cycle_penalty_val,
                min_period=cg_cur.min_period,
                max_period=cg_cur.max_period,
                min_run=cg_cur.min_run,
                min_extra=cg_cur.min_extra,
                max_penalty=cg_cur.max_penalty,
            ),
            sampling.s2a_jump_logodds_scope(s2a_jump_beta),
            sampling.drum_repeat_guard_scope(
                enabled=bool(selection_drum_repeat_guard),
                jack_bonus=drum_rep_bonus,
            ),
        ):
            return pipeline_pack.generate_pack_output_data(
                audio_path=audio_path,
                resolved_title=resolved_title,
                meta=meta,
                bpm=bpm,
                onset_model=onset_model,
                arrow_model=arrow_model,
                s1_mod=s1_mod,
                preload_fn=preload_fn,
                sample_preview_fn=sample_preview_fn,
                difficulties=difficulties,
                beat_tracker=beat_tracker,
                snap_beats=snap_beats,
                threshold=threshold,
                use_mert_cache=use_mert_cache,
                s1_bar_phase_tta=s1_bar_phase_tta,
                s1_intro_preroll_beats=s1_intro_preroll,
                s1_intro_threshold=s1_intro_thr,
                subslot_offset_scale=subslot_scale,
                s1_blend_w=s1_blend_w,
                s1_hmm_a=s1_hmm_a,
                hmm_params=hmm_params,
                s1_card_w=s1_card_w,
                s1_clamp_band=s1_clamp_band,
                s1_clamp_max_shift=s1_clamp_max_shift,
                s1_gap4_cap=s1_gap4_cap,
                quiet_rel_db=quiet_rel_db,
                quiet_win=quiet_win,
                s1_riff_boost=s1_riff_boost,
                s1_vocal_boost=s1_vocal_boost,
                selection_greedy=selection_greedy,
                selection_temperature=selection_temperature,
                selection_top_p=selection_top_p,
                selection_kind_preserving_top_p=selection_kind_preserving_top_p,
                selection_hold_bias=selection_hold_bias,
                selection_rep_penalty=selection_rep_penalty,
                selection_rate_control=selection_rate_control,
                selection_crossover_penalty=selection_crossover_penalty,
                selection_crossover_deadband=selection_crossover_deadband,
                selection_doublestep_penalty=selection_doublestep_penalty,
                selection_s1_hold_prior_alpha=selection_s1_hold_prior_alpha,
                selection_s1_hold_prior_center=selection_s1_hold_prior_center,
                selection_s1_hold_prior_per_diff=selection_s1_hold_prior_per_diff,
                selection_s1_hold_prior_jump_guard=selection_s1_hold_prior_jump_guard,
                s1_hold_end_alpha=s1_hold_end_alpha,
                s1_hold_end_center=s1_hold_end_center,
                selection_s1_jump_prior_alpha=selection_s1_jump_prior_alpha,
                selection_s1_jump_prior_center=selection_s1_jump_prior_center,
                selection_s1_slot_prob_gate=selection_s1_slot_prob_gate,
                selection_s1_slot_prob_gate_width=selection_s1_slot_prob_gate_width,
                band_mode=band_mode,
                selection_kind_planner_path=selection_kind_planner_path,
                selection_kind_planner_paths=selection_kind_planner_paths,
                selection_kind_planner_weights=selection_kind_planner_weights,
                selection_kind_planner_pool_weight=selection_kind_planner_pool_weight,
                selection_kind_planner_pool_mode=s2a_pool_mode,
                selection_kind_planner_logodds_beta=selection_kind_planner_logodds_beta,
                selection_kind_planner_jump_logodds_beta=s2a_jump_beta,
                selection_kind_planner_keep_s1_priors=(
                    selection_kind_planner_keep_s1_priors
                ),
                selection_drum_repeat_guard=bool(selection_drum_repeat_guard),
                selection_drum_repeat_jack_bonus=drum_rep_bonus,
                selection_extreme_twist_penalty=twist_penalty,
                s1_rc_strength=s1_rc_strength,
                s1_rc_gate=s1_rc_gate,
                selection_note_kind_temperature=selection_note_kind_temperature,
                selection_precision=selection_precision,
                compile_selection_step=compile_selection_step,
                compile_step_inductor=bool(compile_step_inductor),
                h_la=h_la,
                k_la=k_la,
                mode_la=mode_la,
                margin_la=margin_la,
                selection_hold_lookahead_top_m=top_m_la,
                selection_hold_lookahead_diverse_hold_states=selection_hold_lookahead_diverse_hold_states,
                beam_config=eff_beam_cfg,
                intro_holds=intro_holds,
                intro_notes=intro_notes,
                selection_motif_alpha=selection_motif_alpha,
                selection_best_of_n=best_of_n_val,
                selection_learned_verifier_path=lv_path,
                selection_learned_verifier_mode=lv_mode,
                selection_learned_verifier_blend=lv_blend,
                selection_roll_threshold=selection_roll_threshold,
                seed=seed,
            )

    single_hold_probs: dict[str, np.ndarray] = {}
    single_jump_probs: dict[str, np.ndarray] = {}
    single_slot_probs: dict[str, np.ndarray] = {}
    single_kw: dict[str, Any] = {}
    want_s1_holds_single = (
        float(selection_s1_hold_prior_alpha) != 0.0
        or s1_rc_strength > 0.0
        or s1_rc_gate > 0.0
    ) and s1_mod.onset_model_supports_hold_probs(onset_model)
    want_s1_hold_ends_single = float(
        s1_hold_end_alpha
    ) != 0.0 and s1_mod.onset_model_supports_hold_end_probs(onset_model)
    want_s1_jumps_single = float(
        selection_s1_jump_prior_alpha
    ) != 0.0 and s1_mod.onset_model_supports_jump_probs(onset_model)
    if want_s1_holds_single or want_s1_hold_ends_single:
        single_kw["out_hold_probs"] = single_hold_probs
    if want_s1_jumps_single:
        single_kw["out_jump_probs"] = single_jump_probs
    if float(selection_s1_slot_prob_gate) > 0.0:
        single_kw["out_slot_probs"] = single_slot_probs
    if bool(s1_bar_phase_tta):
        single_kw["s1_bar_phase_tta"] = True
    if s1_intro_preroll > 0:
        single_kw["s1_intro_preroll_beats"] = s1_intro_preroll
    if s1_intro_thr is not None:
        single_kw["s1_intro_threshold"] = s1_intro_thr
    if subslot_scale > 0.0:
        single_kw["subslot_offset_scale"] = subslot_scale
    if s1_blend_w > 0.0:
        single_kw["s1_beat_vocab_blend_weight"] = s1_blend_w
    if s1_hmm_a > 0.0:
        single_kw["s1_beat_hmm_alpha"] = s1_hmm_a
        if hmm_params is not None:
            single_kw["beat_hmm_params"] = hmm_params
    if s1_card_w > 0.0:
        single_kw["s1_beat_card_weight"] = s1_card_w
    if s1_clamp_band > 0.0:
        single_kw["s1_density_clamp_band"] = s1_clamp_band
        single_kw["s1_density_clamp_max_shift"] = s1_clamp_max_shift
    if s1_gap4_cap > 0.0:
        single_kw["s1_gap4_nms_prob_cap"] = s1_gap4_cap
    if quiet_rel_db is not None:
        single_kw["s1_quiet_rel_db"] = quiet_rel_db
        single_kw["s1_quiet_window_sec"] = quiet_win
    riff_boost_strength = stage1_inference.validate_s1_riff_boost(s1_riff_boost)
    if riff_boost_strength > 0.0:
        single_kw["s1_riff_boost"] = riff_boost_strength
    vocal_boost_strength = stage1_inference.validate_s1_vocal_boost(s1_vocal_boost)
    if vocal_boost_strength > 0.0:
        single_kw["s1_vocal_boost"] = vocal_boost_strength
    motif_alpha = selection_eval.validate_motif_prior_alpha(selection_motif_alpha)
    onsets_fn = s1_mod.predict_itgpt_onsets_from_audio
    if bpm is not None and pipeline_pack.accepts_kwarg(onsets_fn, "fallback_bpm"):
        single_kw["fallback_bpm"] = float(bpm)
    onsets, beat_grid = onsets_fn(
        audio_path,
        onset_model,
        beat_tracker=beat_tracker,
        snap_beats=snap_beats,
        target_density=target_density,
        meter=meter,
        threshold=threshold,
        use_mert_cache=use_mert_cache,
        device=arrow_models.model_device(onset_model),
        **single_kw,
    )
    if bpm is None:
        bpm = max(1, min(9999, int(round(beat_grid.bpm))))

    if intro_notes and onsets.shape[0] > 0:
        s_onsets: dict[str, np.ndarray] = {"Challenge": onsets}
        s_hs: dict[str, np.ndarray] = (
            {"Challenge": single_hold_probs["hold_start_probs"]}
            if "hold_start_probs" in single_hold_probs
            else {}
        )
        s_he: dict[str, np.ndarray] = (
            {"Challenge": single_hold_probs["hold_end_probs"]}
            if "hold_end_probs" in single_hold_probs
            else {}
        )
        s_jp: dict[str, np.ndarray] = (
            {"Challenge": single_jump_probs["jump_probs"]}
            if "jump_probs" in single_jump_probs
            else {}
        )
        s_sp: dict[str, np.ndarray] = (
            {"Challenge": single_slot_probs["slot_probs"]}
            if "slot_probs" in single_slot_probs
            else {}
        )
        intro_notes_mod.prepend_intro_onsets_to_pack(
            audio_path,
            beat_grid=beat_grid,
            onsets_by_diff=s_onsets,
            hold_probs_by_diff=s_hs,
            hold_end_probs_by_diff=s_he,
            jump_probs_by_diff=s_jp,
            slot_probs_by_diff=s_sp,
        )
        onsets = s_onsets["Challenge"]
        if "Challenge" in s_hs:
            single_hold_probs["hold_start_probs"] = s_hs["Challenge"]
        if "Challenge" in s_he:
            single_hold_probs["hold_end_probs"] = s_he["Challenge"]
        if "Challenge" in s_jp:
            single_jump_probs["jump_probs"] = s_jp["Challenge"]
        if "Challenge" in s_sp:
            single_slot_probs["slot_probs"] = s_sp["Challenge"]

    if not onsets.shape[0]:
        raise ValueError("Failed to predict any onsets for the audio file.")

    preloaded = preload_fn(audio_path, arrow_model, use_mert_cache=use_mert_cache)
    single_s2a_post: np.ndarray | None = None
    eff_single_hs = single_hold_probs.get("hold_start_probs")
    eff_single_he = single_hold_probs.get("hold_end_probs")
    eff_single_jp = single_jump_probs.get("jump_probs")
    single_stems48: np.ndarray | None = None
    need_stems48_single = bool(
        selection_audio.arrow_model_requires_stems48(arrow_model)
        or selection_drum_repeat_guard
        or drum_rep_bonus > 0.0
    )
    if kp_paths or need_stems48_single:
        s2_dev = arrow_models.model_device(
            preloaded.sel_ens
            if preloaded.sel_ens is not None
            else preloaded.sel_pair[0]  # type: ignore[index]
        )
        if kp_paths:
            kp_target: str | tuple[str, ...] = (
                kp_paths[0] if len(kp_paths) == 1 else kp_paths
            )
            kp_w_kw: dict[str, Any] = (
                {"weights": kp_weights} if len(kp_paths) > 1 else {}
            )
            s2a_out = kind_planner_runtime.predict_pack_stage2a_priors_and_posteriors(
                kp_target,
                chart_specs=[("challenge", onsets, int(meter), float(target_density))],
                beat_grid=beat_grid,
                audio_path=audio_path,
                preloaded=preloaded,
                device=s2_dev,
                use_mert_cache=use_mert_cache,
                **kp_w_kw,
            )
            single_s2a_post = s2a_out.posteriors_by_diff.get("challenge")
            single_stems48 = s2a_out.stems48
            hs_d = {"challenge": eff_single_hs} if eff_single_hs is not None else {}
            he_d = {"challenge": eff_single_he} if eff_single_he is not None else {}
            jp_d = {"challenge": eff_single_jp} if eff_single_jp is not None else {}
            hs_d, he_d, jp_d = kind_planner_runtime.merge_stage2a_priors(
                s2a_out,
                hold_probs_by_diff=hs_d,
                hold_end_probs_by_diff=he_d,
                jump_probs_by_diff=jp_d,
                keep_s1_priors=selection_kind_planner_keep_s1_priors,
                pool_weight=selection_kind_planner_pool_weight,
                logodds_beta=selection_kind_planner_logodds_beta,
                jump_logodds_beta=s2a_jump_beta,
            )
            eff_single_hs = hs_d.get("challenge")
            eff_single_he = he_d.get("challenge")
            eff_single_jp = jp_d.get("challenge")
        if need_stems48_single and single_stems48 is None:
            single_stems48 = s1_mod.resolve_beat_synced_stems48_44k(
                audio_path,
                beat_grid,
                device=s2_dev,
                use_mert_cache=use_mert_cache,
                is_oracle_grid=False,
            )
    tg_cur = sampling.get_active_trill_guard()
    cg_cur = sampling.get_active_cycle_guard()
    sampling.validate_fast_jack_max_ms(selection_fast_jack_max_ms)
    sampling.validate_fourgram_rep_penalty(selection_fourgram_rep_penalty)
    with (
        sampling.fast_transition_guard_scope(
            fast_jack_penalty=selection_fast_jack_penalty,
            fast_jump_overlap_penalty=selection_fast_jump_overlap_penalty,
            max_dt_sec=(
                float(selection_fast_jack_max_ms) / sampling.fourgram_guard.MS_PER_SEC
            ),
        ),
        sampling.fourgram_rep_guard_scope(penalty=selection_fourgram_rep_penalty),
        sampling.stream_jump_damping_scope(selection_stream_jump_damping),
        sampling.trill_guard_scope(
            penalty=trill_penalty_val,
            min_run=tg_cur.min_run,
            max_penalty=tg_cur.max_penalty,
        ),
        sampling.cycle_guard_scope(
            penalty=cycle_penalty_val,
            min_period=cg_cur.min_period,
            max_period=cg_cur.max_period,
            min_run=cg_cur.min_run,
            min_extra=cg_cur.min_extra,
            max_penalty=cg_cur.max_penalty,
        ),
        sampling.s2a_jump_logodds_scope(s2a_jump_beta),
        sampling.drum_repeat_guard_scope(
            enabled=bool(selection_drum_repeat_guard),
            jack_bonus=drum_rep_bonus,
        ),
    ):
        if best_of_n_val > 1 and not selection_greedy:
            challenge_notes = best_of_n_bridge.decode_best_of_n_notes_for_charts(
                [(onsets, "challenge", int(meter), float(target_density))],
                best_of_n=best_of_n_val,
                arrow_model=arrow_model,
                preloaded=preloaded,
                audio_path=audio_path,
                bpm=int(bpm),
                beat_grid=beat_grid,
                s1_hold_start_probs=[eff_single_hs],
                s1_hold_end_probs=[eff_single_he],
                s1_jump_probs=[eff_single_jp],
                s1_slot_probs=[single_slot_probs.get("slot_probs")],
                stage2a_posteriors=(
                    [single_s2a_post] if single_s2a_post is not None else None
                ),
                selection_greedy=selection_greedy,
                selection_temperature=selection_temperature,
                selection_top_p=selection_top_p,
                selection_kind_preserving_top_p=selection_kind_preserving_top_p,
                selection_hold_bias=selection_hold_bias,
                selection_rep_penalty=selection_rep_penalty,
                selection_rate_control=selection_rate_control,
                selection_crossover_penalty=selection_crossover_penalty,
                selection_crossover_deadband=selection_crossover_deadband,
                selection_doublestep_penalty=selection_doublestep_penalty,
                selection_s1_hold_prior_alpha=selection_s1_hold_prior_alpha,
                selection_s1_hold_prior_center=selection_s1_hold_prior_center,
                selection_s1_hold_prior_per_diff=selection_s1_hold_prior_per_diff,
                selection_s1_hold_prior_jump_guard=selection_s1_hold_prior_jump_guard,
                s1_hold_end_alpha=s1_hold_end_alpha,
                s1_hold_end_center=s1_hold_end_center,
                selection_s1_jump_prior_alpha=selection_s1_jump_prior_alpha,
                selection_s1_jump_prior_center=selection_s1_jump_prior_center,
                selection_s1_slot_prob_gate=selection_s1_slot_prob_gate,
                selection_s1_slot_prob_gate_width=selection_s1_slot_prob_gate_width,
                selection_rate_control_bands=band_mode,
                selection_s1_hold_rate_control=s1_rc_strength,
                selection_s1_hold_rc_gate=s1_rc_gate,
                selection_note_kind_temperature=selection_note_kind_temperature,
                selection_precision=selection_precision,
                compile_selection_step=compile_selection_step,
                compile_step_inductor=bool(compile_step_inductor),
                use_mert_cache=bool(use_mert_cache),
                selection_hold_lookahead=h_la,
                selection_mbr_beam=k_la,
                selection_mbr_mode=mode_la,
                selection_hold_lookahead_margin=margin_la,
                selection_hold_lookahead_top_m=top_m_la,
                selection_hold_lookahead_diverse_hold_states=bool(
                    selection_hold_lookahead_diverse_hold_states
                ),
                beam_config=eff_beam_cfg,
                selection_motif_alpha=motif_alpha,
                selection_roll_threshold=selection_roll_threshold,
                selection_kind_planner_pool_weight=selection_kind_planner_pool_weight,
                selection_kind_planner_pool_mode=s2a_pool_mode,
                selection_kind_planner_logodds_beta=selection_kind_planner_logodds_beta,
                selection_extreme_twist_penalty=twist_penalty,
                selection_learned_verifier_path=lv_path,
                selection_learned_verifier_mode=lv_mode,
                selection_learned_verifier_blend=lv_blend,
                stems48_44k=single_stems48,
                disallow_sibling_stems48=True,
                seed=int(seed),
            )[0]
        else:
            challenge_notes = predict_notes_for_onsets(
                onsets,
                sel_pair=preloaded.sel_pair,
                sel_ens=preloaded.sel_ens,
                selection_song_audio=preloaded.song_audio,
                selection_song_audio_map=preloaded.song_audio_map,
                audio_path=audio_path,
                bpm=int(bpm),
                beat_grid=beat_grid,
                difficulty="challenge",
                meter=int(meter),
                target_density=float(target_density),
                selection_greedy=selection_greedy,
                selection_temperature=selection_temperature,
                selection_top_p=selection_top_p,
                selection_kind_preserving_top_p=selection_kind_preserving_top_p,
                selection_hold_bias=selection_hold_bias,
                selection_rep_penalty=selection_rep_penalty,
                selection_rate_control=selection_rate_control,
                selection_crossover_penalty=selection_crossover_penalty,
                selection_crossover_deadband=selection_crossover_deadband,
                selection_doublestep_penalty=selection_doublestep_penalty,
                s1_hold_start_probs=eff_single_hs,
                s1_hold_end_probs=eff_single_he,
                s1_jump_probs=eff_single_jp,
                s1_slot_probs=single_slot_probs.get("slot_probs"),
                stage2a_posteriors=single_s2a_post,
                selection_kind_planner_logodds_beta=selection_kind_planner_logodds_beta,
                selection_kind_planner_pool_weight=selection_kind_planner_pool_weight,
                selection_kind_planner_pool_mode=s2a_pool_mode,
                selection_extreme_twist_penalty=twist_penalty,
                selection_s1_hold_prior_alpha=selection_s1_hold_prior_alpha,
                selection_s1_hold_prior_center=selection_s1_hold_prior_center,
                selection_s1_hold_prior_per_diff=selection_s1_hold_prior_per_diff,
                selection_s1_hold_prior_jump_guard=selection_s1_hold_prior_jump_guard,
                s1_hold_end_alpha=s1_hold_end_alpha,
                s1_hold_end_center=s1_hold_end_center,
                selection_s1_jump_prior_alpha=selection_s1_jump_prior_alpha,
                selection_s1_jump_prior_center=selection_s1_jump_prior_center,
                selection_s1_slot_prob_gate=selection_s1_slot_prob_gate,
                selection_s1_slot_prob_gate_width=selection_s1_slot_prob_gate_width,
                selection_rate_control_bands=selection_rate_control_bands,
                selection_s1_hold_rate_control=s1_rc_strength,
                selection_s1_hold_rc_gate=s1_rc_gate,
                selection_note_kind_temperature=selection_note_kind_temperature,
                selection_precision=selection_precision,
                compile_selection_step=compile_selection_step,
                selection_hold_lookahead=h_la,
                selection_mbr_beam=k_la,
                selection_mbr_mode=mode_la,
                selection_hold_lookahead_margin=margin_la,
                selection_hold_lookahead_top_m=top_m_la,
                selection_hold_lookahead_diverse_hold_states=bool(
                    selection_hold_lookahead_diverse_hold_states
                ),
                selection_hold_lookahead_beam_t_nk=selection_hold_lookahead_beam_t_nk,
                selection_hold_lookahead_trigger_kinds=bool(
                    selection_hold_lookahead_trigger_kinds
                ),
                selection_hold_lookahead_diverse_kinds=bool(
                    selection_hold_lookahead_diverse_kinds
                ),
                selection_hold_lookahead_biomech_w=float(
                    selection_hold_lookahead_biomech_w
                ),
                selection_hold_lookahead_motif_alpha=float(
                    selection_hold_lookahead_motif_alpha
                ),
                selection_motif_alpha=motif_alpha,
                selection_roll_threshold=selection_roll_threshold,
                stems48_44k=single_stems48,
                disallow_sibling_stems48=True,
                chroma=getattr(preloaded, "chroma", None),
                seed=int(seed),
            )

    if intro_holds:
        rms_env = onset_envelope.load_audio_rms_envelope(audio_path)
        challenge_notes = intro_holds_mod.prepend_intro_holds_to_rows(
            challenge_notes,
            beat_grid=beat_grid,
            difficulty="Challenge",
            rms_env=rms_env,
        )

    sample_start, sample_length = sample_preview_fn(audio_path, beat_grid)
    return sm_format.OutputData(
        title=resolved_title,
        bpm=int(bpm),
        notes={"Challenge": challenge_notes},
        offset=beat_grid.sm_offset_sec,
        beat_grid=beat_grid,
        sample_start=sample_start,
        sample_length=sample_length,
        subtitle=meta.subtitle,
        artist=meta.artist,
        genre=meta.genre,
        cover_art_bytes=meta.cover_art_bytes,
        cover_art_ext=meta.cover_art_ext,
    )


__all__ = [
    "generate_output_data",
    "predict_notes_for_onsets",
    "safe_estimate_sample_preview",
]
