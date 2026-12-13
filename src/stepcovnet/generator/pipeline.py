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
from stepcovnet.core import audio_metadata
from stepcovnet.generator import (
    arrow_models,
    selection_audio,
    selection_decode,
    sm_format,
)
from stepcovnet.generator import intro_holds as intro_holds_mod
from stepcovnet.generator import intro_notes as intro_notes_mod
from stepcovnet.selection import config as selection_config
from stepcovnet.selection import evaluation as selection_eval
from stepcovnet.selection.evaluation import sampling
from stepcovnet.stage1 import inference as stage1_inference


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
    s1_slot_probs: np.ndarray | None = None,
    selection_s1_hold_prior_alpha: float = sampling.DEFAULT_S1_HOLD_PRIOR_ALPHA,
    selection_s1_hold_prior_center: float = sampling.DEFAULT_S1_HOLD_PRIOR_CENTER,
    selection_s1_hold_prior_per_diff: bool = False,
    selection_s1_hold_prior_jump_guard: str = sampling.DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD,
    s1_hold_end_alpha: float = sampling.DEFAULT_S1_HOLD_END_ALPHA,
    s1_hold_end_center: float = sampling.DEFAULT_S1_HOLD_END_CENTER,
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
    selection_hold_lookahead_diverse_hold_states: bool = False,
    selection_motif_alpha: float = 0.0,
    selection_roll_threshold: float = selection_eval.DEFAULT_ROLL_THRESHOLD,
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
            s1_slot_probs=s1_slot_probs,
            s1_hold_prior_alpha=selection_s1_hold_prior_alpha,
            s1_hold_prior_center=selection_s1_hold_prior_center,
            s1_hold_prior_per_diff=selection_s1_hold_prior_per_diff,
            s1_hold_prior_jump_guard=selection_s1_hold_prior_jump_guard,
            s1_hold_end_alpha=s1_hold_end_alpha,
            s1_hold_end_center=s1_hold_end_center,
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
            motif_prior_alpha=selection_motif_alpha,
            roll_threshold=selection_roll_threshold,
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
        s1_slot_probs=s1_slot_probs,
        s1_hold_prior_alpha=selection_s1_hold_prior_alpha,
        s1_hold_prior_center=selection_s1_hold_prior_center,
        s1_hold_prior_per_diff=selection_s1_hold_prior_per_diff,
        s1_hold_prior_jump_guard=selection_s1_hold_prior_jump_guard,
        s1_hold_end_alpha=s1_hold_end_alpha,
        s1_hold_end_center=s1_hold_end_center,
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
        motif_prior_alpha=selection_motif_alpha,
        roll_threshold=selection_roll_threshold,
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
    selection_s1_hold_prior_alpha: float = sampling.DEFAULT_S1_HOLD_PRIOR_ALPHA,
    selection_s1_hold_prior_center: float = sampling.DEFAULT_S1_HOLD_PRIOR_CENTER,
    selection_s1_hold_prior_per_diff: bool = False,
    selection_s1_hold_prior_jump_guard: str = sampling.DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD,
    s1_hold_end_alpha: float = sampling.DEFAULT_S1_HOLD_END_ALPHA,
    s1_hold_end_center: float = sampling.DEFAULT_S1_HOLD_END_CENTER,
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
    selection_hold_lookahead_diverse_hold_states: bool = False,
    intro_holds: bool = False,
    intro_notes: bool = False,
    selection_motif_alpha: float = 0.0,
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
    quiet_rel_db, quiet_win = stage1_inference.validate_s1_quiet_gate(
        s1_quiet_rel_db, s1_quiet_window_sec
    )
    sampling.validate_note_kind_temperature(selection_note_kind_temperature)
    band_mode = sampling.validate_rate_control_bands(selection_rate_control_bands)
    s1_rc_strength = sampling.validate_s1_hold_rate_control(
        selection_s1_hold_rate_control
    )
    s1_rc_gate = sampling.validate_s1_hold_rc_gate(selection_s1_hold_rc_gate)
    sampling.validate_s1_hold_end_params(s1_hold_end_alpha, s1_hold_end_center)
    h_la, k_la, margin_la, mode_la = sampling.validate_hold_lookahead_options(
        selection_hold_lookahead,
        selection_mbr_beam,
        hold_lookahead_margin=selection_hold_lookahead_margin,
        mbr_mode=selection_mbr_mode,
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
    resolved_title = (
        song_title.strip() or meta.title or pathlib.Path(audio_path).stem or "Untitled"
    )

    if pack_mode:
        presets = (
            tuple(difficulties)
            if difficulties is not None
            else stage1_inference.DEFAULT_DIFFICULTY_PACK
        )
        if not presets:
            raise ValueError("difficulties must contain at least one DifficultyPreset")

        hold_probs_by_diff: dict[str, np.ndarray] = {}
        hold_end_probs_by_diff: dict[str, np.ndarray] = {}
        slot_probs_by_diff: dict[str, np.ndarray] = {}
        pack_kw: dict[str, Any] = {}
        want_s1_holds = (
            float(selection_s1_hold_prior_alpha) != 0.0
            or s1_rc_strength > 0.0
            or s1_rc_gate > 0.0
        ) and s1_mod.onset_model_supports_hold_probs(onset_model)
        want_s1_hold_ends = float(
            s1_hold_end_alpha
        ) != 0.0 and s1_mod.onset_model_supports_hold_end_probs(onset_model)
        if want_s1_holds:
            pack_kw["out_hold_probs"] = hold_probs_by_diff
        if want_s1_hold_ends:
            pack_kw["out_hold_end_probs"] = hold_end_probs_by_diff
        if float(selection_s1_slot_prob_gate) > 0.0:
            pack_kw["out_slot_probs"] = slot_probs_by_diff
        if bool(s1_bar_phase_tta):
            pack_kw["s1_bar_phase_tta"] = True
        if s1_blend_w > 0.0:
            pack_kw["s1_beat_vocab_blend_weight"] = s1_blend_w
        if s1_hmm_a > 0.0:
            pack_kw["s1_beat_hmm_alpha"] = s1_hmm_a
            if hmm_params is not None:
                pack_kw["beat_hmm_params"] = hmm_params
        if s1_card_w > 0.0:
            pack_kw["s1_beat_card_weight"] = s1_card_w
        if s1_clamp_band > 0.0:
            pack_kw["s1_density_clamp_band"] = s1_clamp_band
            pack_kw["s1_density_clamp_max_shift"] = s1_clamp_max_shift
        if s1_gap4_cap > 0.0:
            pack_kw["s1_gap4_nms_prob_cap"] = s1_gap4_cap
        if quiet_rel_db is not None:
            pack_kw["s1_quiet_rel_db"] = quiet_rel_db
            pack_kw["s1_quiet_window_sec"] = quiet_win
        riff_boost_strength = stage1_inference.validate_s1_riff_boost(s1_riff_boost)
        if riff_boost_strength > 0.0:
            pack_kw["s1_riff_boost"] = riff_boost_strength
        vocal_boost_strength = stage1_inference.validate_s1_vocal_boost(s1_vocal_boost)
        if vocal_boost_strength > 0.0:
            pack_kw["s1_vocal_boost"] = vocal_boost_strength
        motif_alpha = selection_eval.validate_motif_prior_alpha(selection_motif_alpha)
        onsets_by_diff, beat_grid = s1_mod.predict_itgpt_pack_from_audio(
            audio_path,
            onset_model,
            difficulties=presets,
            beat_tracker=beat_tracker,
            snap_beats=snap_beats,
            threshold=threshold,
            use_mert_cache=use_mert_cache,
            device=arrow_models.model_device(onset_model),
            **pack_kw,
        )
        if bpm is None:
            bpm = max(1, min(9999, int(round(beat_grid.bpm))))

        if intro_notes:
            intro_notes_mod.prepend_intro_onsets_to_pack(
                audio_path,
                beat_grid=beat_grid,
                onsets_by_diff=onsets_by_diff,
                hold_probs_by_diff=hold_probs_by_diff,
                hold_end_probs_by_diff=hold_end_probs_by_diff,
                slot_probs_by_diff=slot_probs_by_diff,
            )

        preloaded = preload_fn(audio_path, arrow_model, use_mert_cache=use_mert_cache)
        notes_by_diff: dict[str, list[tuple[str, str]]] = {}
        for preset in presets:
            if not onsets_by_diff[preset.name].shape[0]:
                raise ValueError("Failed to predict any onsets for the audio file.")
        cal_holds_by_diff = {
            preset.name: sampling.calibrate_s1_hold_start_probs(
                hold_probs_by_diff.get(preset.name),
                slot_probs_by_diff.get(preset.name),
                slot_gate=selection_s1_slot_prob_gate,
                slot_gate_width=selection_s1_slot_prob_gate_width,
            )
            for preset in presets
        }
        prior_by_diff = [
            sampling.resolve_s1_hold_prior_params(
                preset.name,
                alpha=selection_s1_hold_prior_alpha,
                center=selection_s1_hold_prior_center,
                per_difficulty=selection_s1_hold_prior_per_diff,
            )
            for preset in presets
        ]
        if preloaded.sel_ens is not None:
            assert preloaded.song_audio_map is not None
            chart_variants_per_preset = []
            for preset in presets:
                variants = []
                for member in preloaded.sel_ens.members:
                    ch = selection_audio.build_selection_chart_for_onsets(
                        onsets_by_diff[preset.name],
                        audio_path=audio_path,
                        bpm=int(bpm),
                        beat_grid=beat_grid,
                        difficulty=preset.name,
                        meter=int(preset.meter),
                        target_density=preset.resolve_target_density(float(bpm)),
                        song_audio=preloaded.song_audio_map[
                            selection_audio.selection_audio_cache_key(member.experiment)
                        ],
                        s1_hold_start_probs=cal_holds_by_diff.get(preset.name),
                        s1_hold_end_probs=hold_end_probs_by_diff.get(preset.name),
                        motif_prior_alpha=motif_alpha,
                    )
                    ch.s1_slot_probs = slot_probs_by_diff.get(preset.name)
                    variants.append(ch)
                chart_variants_per_preset.append(variants)
            ens_dev = arrow_models.model_device(preloaded.sel_ens)
            eff_precision, eff_compile = (
                selection_decode.resolve_selection_precision_and_compile(
                    ens_dev, selection_precision, compile_selection_step
                )
            )
            loaded_pairs = [(m.model, m.experiment) for m in preloaded.sel_ens.members]
            ens_kw: dict[str, Any] = {}
            if selection_s1_hold_prior_per_diff:
                ens_kw["per_chart_decoding"] = [
                    {"s1_hold_prior_alpha": a_i, "s1_hold_prior_center": c_i}
                    for a_i, c_i in prior_by_diff
                ]
            with sampling.rate_control_bands_scope(band_mode):
                codes_list = (
                    selection_eval.generate_charts_ensemble_autoregressive_batched(
                        loaded_pairs,
                        chart_variants_per_preset,
                        preloaded.sel_ens.weights,
                        blend_mode=preloaded.sel_ens.blend_mode,
                        device=ens_dev,
                        greedy=selection_greedy,
                        temperature=selection_temperature,
                        top_p=selection_top_p,
                        kind_preserving_top_p=selection_kind_preserving_top_p,
                        hold_start_bias=selection_hold_bias,
                        enforce_validity=True,
                        repetition_penalty_base=selection_rep_penalty,
                        crossover_penalty=selection_crossover_penalty,
                        crossover_deadband=selection_crossover_deadband,
                        doublestep_penalty=selection_doublestep_penalty,
                        s1_hold_prior_alpha=selection_s1_hold_prior_alpha,
                        s1_hold_prior_center=selection_s1_hold_prior_center,
                        s1_hold_prior_jump_guard=selection_s1_hold_prior_jump_guard,
                        s1_hold_end_alpha=s1_hold_end_alpha,
                        s1_hold_end_center=s1_hold_end_center,
                        s1_hold_rate_control=s1_rc_strength,
                        s1_hold_rc_gate=s1_rc_gate,
                        note_kind_rate_control=selection_rate_control,
                        note_kind_temperature=selection_note_kind_temperature,
                        meta_stacker=preloaded.sel_ens.meta_stacker,
                        precision=eff_precision,
                        compile_step=eff_compile,
                        hold_lookahead=h_la,
                        mbr_beam=k_la,
                        mbr_use_marginal=(mode_la == "mbr"),
                        hold_lookahead_margin=margin_la,
                        diverse_hold_states=bool(
                            selection_hold_lookahead_diverse_hold_states
                        ),
                        seeds=[int(seed) + p_idx for p_idx in range(len(presets))],
                        **ens_kw,
                    )
                )
            for p_idx, preset in enumerate(presets):
                roll_probs_p = (
                    selection_eval.predict_chart_roll_probs(
                        loaded_pairs,
                        chart_variants_per_preset[p_idx],
                        preloaded.sel_ens.weights,
                        codes_list[p_idx],
                        device=ens_dev,
                        precision=eff_precision,
                    )
                    if float(selection_roll_threshold) <= 1.0
                    else None
                )
                notes_by_diff[preset.name] = selection_audio.codes_to_note_rows(
                    chart_variants_per_preset[p_idx][0].times_sec,
                    codes_list[p_idx],
                    roll_probs=roll_probs_p,
                    roll_threshold=float(selection_roll_threshold),
                )
        else:
            assert preloaded.sel_pair is not None
            charts = []
            for preset in presets:
                ch = selection_audio.build_selection_chart_for_onsets(
                    onsets_by_diff[preset.name],
                    audio_path=audio_path,
                    bpm=int(bpm),
                    beat_grid=beat_grid,
                    difficulty=preset.name,
                    meter=int(preset.meter),
                    target_density=preset.resolve_target_density(float(bpm)),
                    song_audio=preloaded.song_audio,
                    s1_hold_start_probs=cal_holds_by_diff.get(preset.name),
                    s1_hold_end_probs=hold_end_probs_by_diff.get(preset.name),
                    motif_prior_alpha=motif_alpha,
                )
                ch.s1_slot_probs = slot_probs_by_diff.get(preset.name)
                charts.append(ch)
            sel_dev = arrow_models.model_device(preloaded.sel_pair[0])
            eff_precision, _ = selection_decode.resolve_selection_precision_and_compile(
                sel_dev, selection_precision, compile_selection_step
            )
            with sampling.rate_control_bands_scope(band_mode):
                if h_la > 0 and k_la > 1:
                    solo_ens_kw: dict[str, Any] = {}
                    if selection_s1_hold_prior_per_diff:
                        solo_ens_kw["per_chart_decoding"] = [
                            {"s1_hold_prior_alpha": a_i, "s1_hold_prior_center": c_i}
                            for a_i, c_i in prior_by_diff
                        ]
                    codes_list = (
                        selection_eval.generate_charts_ensemble_autoregressive_batched(
                            [(preloaded.sel_pair[0], preloaded.sel_pair[1])],
                            [[ch] for ch in charts],
                            [1.0],
                            blend_mode="logits",
                            device=sel_dev,
                            greedy=selection_greedy,
                            temperature=selection_temperature,
                            top_p=selection_top_p,
                            kind_preserving_top_p=selection_kind_preserving_top_p,
                            hold_start_bias=selection_hold_bias,
                            enforce_validity=True,
                            repetition_penalty_base=selection_rep_penalty,
                            crossover_penalty=selection_crossover_penalty,
                            crossover_deadband=selection_crossover_deadband,
                            doublestep_penalty=selection_doublestep_penalty,
                            s1_hold_prior_alpha=selection_s1_hold_prior_alpha,
                            s1_hold_prior_center=selection_s1_hold_prior_center,
                            s1_hold_prior_jump_guard=selection_s1_hold_prior_jump_guard,
                            s1_hold_end_alpha=s1_hold_end_alpha,
                            s1_hold_end_center=s1_hold_end_center,
                            s1_hold_rate_control=s1_rc_strength,
                            s1_hold_rc_gate=s1_rc_gate,
                            note_kind_rate_control=selection_rate_control,
                            note_kind_temperature=selection_note_kind_temperature,
                            precision=eff_precision,
                            compile_step=False,
                            hold_lookahead=h_la,
                            mbr_beam=k_la,
                            mbr_use_marginal=(mode_la == "mbr"),
                            hold_lookahead_margin=margin_la,
                            diverse_hold_states=bool(
                                selection_hold_lookahead_diverse_hold_states
                            ),
                            seeds=[int(seed) + p_idx for p_idx in range(len(presets))],
                            **solo_ens_kw,
                        )
                    )
                elif selection_s1_hold_prior_per_diff:
                    codes_list = [np.zeros((0,), dtype=np.int64)] * len(presets)
                    prior_groups: dict[tuple[float, float], list[int]] = {}
                    for p_idx, prior_key in enumerate(prior_by_diff):
                        prior_groups.setdefault(prior_key, []).append(p_idx)
                    for (eff_a, eff_c), idxs in prior_groups.items():
                        sub_codes = selection_eval.generate_charts_autoregressive_batched(
                            preloaded.sel_pair[0],
                            [charts[i] for i in idxs],
                            preloaded.sel_pair[1],
                            device=sel_dev,
                            batch_size=len(idxs),
                            greedy=selection_greedy,
                            temperature=selection_temperature,
                            top_p=selection_top_p,
                            kind_preserving_top_p=selection_kind_preserving_top_p,
                            hold_start_bias=selection_hold_bias,
                            enforce_validity=True,
                            repetition_penalty_base=selection_rep_penalty,
                            crossover_penalty=selection_crossover_penalty,
                            crossover_deadband=selection_crossover_deadband,
                            doublestep_penalty=selection_doublestep_penalty,
                            s1_hold_prior_alpha=eff_a,
                            s1_hold_prior_center=eff_c,
                            s1_hold_prior_jump_guard=selection_s1_hold_prior_jump_guard,
                            s1_hold_end_alpha=s1_hold_end_alpha,
                            s1_hold_end_center=s1_hold_end_center,
                            s1_hold_rate_control=s1_rc_strength,
                            s1_hold_rc_gate=s1_rc_gate,
                            note_kind_rate_control=selection_rate_control,
                            note_kind_temperature=selection_note_kind_temperature,
                            precision=eff_precision,
                            seeds=[int(seed) + i for i in idxs],
                        )
                        for sub_i, orig_p in enumerate(idxs):
                            codes_list[orig_p] = sub_codes[sub_i]
                else:
                    codes_list = selection_eval.generate_charts_autoregressive_batched(
                        preloaded.sel_pair[0],
                        charts,
                        preloaded.sel_pair[1],
                        device=sel_dev,
                        batch_size=len(charts),
                        greedy=selection_greedy,
                        temperature=selection_temperature,
                        top_p=selection_top_p,
                        kind_preserving_top_p=selection_kind_preserving_top_p,
                        hold_start_bias=selection_hold_bias,
                        enforce_validity=True,
                        repetition_penalty_base=selection_rep_penalty,
                        crossover_penalty=selection_crossover_penalty,
                        crossover_deadband=selection_crossover_deadband,
                        doublestep_penalty=selection_doublestep_penalty,
                        s1_hold_prior_alpha=selection_s1_hold_prior_alpha,
                        s1_hold_prior_center=selection_s1_hold_prior_center,
                        s1_hold_prior_jump_guard=selection_s1_hold_prior_jump_guard,
                        s1_hold_end_alpha=s1_hold_end_alpha,
                        s1_hold_end_center=s1_hold_end_center,
                        s1_hold_rate_control=s1_rc_strength,
                        s1_hold_rc_gate=s1_rc_gate,
                        note_kind_rate_control=selection_rate_control,
                        note_kind_temperature=selection_note_kind_temperature,
                        precision=eff_precision,
                        seed=int(seed),
                    )
            for p_idx, preset in enumerate(presets):
                roll_probs_p = (
                    selection_eval.predict_chart_roll_probs(
                        [(preloaded.sel_pair[0], preloaded.sel_pair[1])],
                        [charts[p_idx]],
                        [1.0],
                        codes_list[p_idx],
                        device=sel_dev,
                        precision=eff_precision,
                    )
                    if float(selection_roll_threshold) <= 1.0
                    else None
                )
                notes_by_diff[preset.name] = selection_audio.codes_to_note_rows(
                    charts[p_idx].times_sec,
                    codes_list[p_idx],
                    roll_probs=roll_probs_p,
                    roll_threshold=float(selection_roll_threshold),
                )

        if intro_holds:
            rms_env = onset_envelope.load_audio_rms_envelope(audio_path)
            for diff_name in list(notes_by_diff.keys()):
                notes_by_diff[diff_name] = intro_holds_mod.prepend_intro_holds_to_rows(
                    notes_by_diff[diff_name],
                    beat_grid=beat_grid,
                    difficulty=diff_name,
                    rms_env=rms_env,
                )

        sample_start, sample_length = sample_preview_fn(audio_path, beat_grid)
        return sm_format.OutputData(
            title=resolved_title,
            bpm=int(bpm),
            notes=notes_by_diff,
            offset=beat_grid.sm_offset_sec,
            beat_grid=beat_grid,
            meters={preset.name: int(preset.meter) for preset in presets},
            sample_start=sample_start,
            sample_length=sample_length,
            subtitle=meta.subtitle,
            artist=meta.artist,
            genre=meta.genre,
            cover_art_bytes=meta.cover_art_bytes,
            cover_art_ext=meta.cover_art_ext,
        )

    single_hold_probs: dict[str, np.ndarray] = {}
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
    if want_s1_holds_single or want_s1_hold_ends_single:
        single_kw["out_hold_probs"] = single_hold_probs
    if float(selection_s1_slot_prob_gate) > 0.0:
        single_kw["out_slot_probs"] = single_slot_probs
    if bool(s1_bar_phase_tta):
        single_kw["s1_bar_phase_tta"] = True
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
    onsets, beat_grid = s1_mod.predict_itgpt_onsets_from_audio(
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
            slot_probs_by_diff=s_sp,
        )
        onsets = s_onsets["Challenge"]
        if "Challenge" in s_hs:
            single_hold_probs["hold_start_probs"] = s_hs["Challenge"]
        if "Challenge" in s_he:
            single_hold_probs["hold_end_probs"] = s_he["Challenge"]
        if "Challenge" in s_sp:
            single_slot_probs["slot_probs"] = s_sp["Challenge"]

    if not onsets.shape[0]:
        raise ValueError("Failed to predict any onsets for the audio file.")

    preloaded = preload_fn(audio_path, arrow_model, use_mert_cache=use_mert_cache)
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
        s1_hold_start_probs=single_hold_probs.get("hold_start_probs"),
        s1_hold_end_probs=single_hold_probs.get("hold_end_probs"),
        s1_slot_probs=single_slot_probs.get("slot_probs"),
        selection_s1_hold_prior_alpha=selection_s1_hold_prior_alpha,
        selection_s1_hold_prior_center=selection_s1_hold_prior_center,
        selection_s1_hold_prior_per_diff=selection_s1_hold_prior_per_diff,
        selection_s1_hold_prior_jump_guard=selection_s1_hold_prior_jump_guard,
        s1_hold_end_alpha=s1_hold_end_alpha,
        s1_hold_end_center=s1_hold_end_center,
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
        selection_hold_lookahead_diverse_hold_states=bool(
            selection_hold_lookahead_diverse_hold_states
        ),
        selection_motif_alpha=motif_alpha,
        selection_roll_threshold=selection_roll_threshold,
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
