"""Multi-difficulty pack generation helper for ``generator.pipeline``."""

from __future__ import annotations

import collections.abc
import inspect
from typing import Any

import numpy as np

from stepcovnet.beat_tracking import onset_envelope
from stepcovnet.core import audio_metadata, preset_validators
from stepcovnet.generator import (
    arrow_models,
    best_of_n_bridge,
    kind_planner_runtime,
    meter_estimator,
    selection_audio,
    selection_decode,
    sm_format,
)
from stepcovnet.generator import intro_holds as intro_holds_mod
from stepcovnet.generator import intro_notes as intro_notes_mod
from stepcovnet.generator import (
    presets as generator_presets,
)
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage2 import evaluation as selection_eval
from stepcovnet.stage2.evaluation import hold_lookahead_biomech, sampling


def accepts_kwarg(fn: Any, name: str) -> bool:
    """Return True if ``fn`` accepts keyword argument ``name`` or ``**kwargs``."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def generate_pack_output_data(
    *,
    audio_path: str,
    resolved_title: str,
    meta: audio_metadata.AudioMetadata,
    bpm: int | None,
    onset_model: Any,
    arrow_model: Any,
    s1_mod: Any,
    preload_fn: Any,
    sample_preview_fn: Any,
    difficulties: collections.abc.Sequence[stage1_inference.DifficultyPreset] | None,
    beat_tracker: str,
    snap_beats: bool,
    threshold: float,
    use_mert_cache: bool,
    s1_bar_phase_tta: bool,
    s1_intro_preroll_beats: int = stage1_inference.DEFAULT_S1_INTRO_PREROLL_BEATS,
    s1_intro_threshold: float | None = None,
    subslot_offset_scale: float = 0.0,
    s1_blend_w: float,
    s1_hmm_a: float,
    hmm_params: Any,
    s1_card_w: float,
    s1_clamp_band: float,
    s1_clamp_max_shift: float,
    s1_gap4_cap: float,
    quiet_rel_db: float | None,
    quiet_win: float,
    s1_riff_boost: float,
    s1_vocal_boost: float,
    selection_greedy: bool,
    selection_temperature: float,
    selection_top_p: float,
    selection_kind_preserving_top_p: bool,
    selection_hold_bias: float,
    selection_rep_penalty: float,
    selection_rate_control: bool,
    selection_crossover_penalty: float,
    selection_crossover_deadband: float,
    selection_doublestep_penalty: float,
    selection_s1_hold_prior_alpha: float,
    selection_s1_hold_prior_center: float,
    selection_s1_hold_prior_per_diff: bool,
    selection_s1_hold_prior_jump_guard: str,
    s1_hold_end_alpha: float,
    s1_hold_end_center: float,
    selection_s1_jump_prior_alpha: float,
    selection_s1_jump_prior_center: float,
    selection_s1_slot_prob_gate: float,
    selection_s1_slot_prob_gate_width: float,
    band_mode: str,
    s1_rc_strength: float,
    s1_rc_gate: float,
    selection_note_kind_temperature: float,
    selection_precision: str | None,
    compile_selection_step: bool | None,
    compile_step_inductor: bool = False,
    h_la: int,
    k_la: int,
    mode_la: str,
    margin_la: float,
    selection_hold_lookahead_diverse_hold_states: bool,
    selection_hold_lookahead_top_m: int = 0,
    beam_config: hold_lookahead_biomech.LookaheadBeamConfig | None = None,
    intro_holds: bool,
    intro_notes: bool,
    selection_motif_alpha: float,
    selection_roll_threshold: float,
    seed: int,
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
    selection_best_of_n: int = 1,
    selection_learned_verifier_path: str | None = None,
    selection_learned_verifier_mode: str = preset_validators.DEFAULT_LEARNED_VERIFIER_MODE,
    selection_learned_verifier_blend: float = preset_validators.DEFAULT_LEARNED_VERIFIER_BLEND,
) -> sm_format.OutputData:
    """Generate a multi-difficulty StepMania pack in a single Stage-1/Stage-2 pass."""
    best_of_n_val = generator_presets.validate_selection_best_of_n(selection_best_of_n)
    lv_path = preset_validators.validate_learned_verifier_path(
        selection_learned_verifier_path
    )
    lv_mode = preset_validators.validate_learned_verifier_mode(
        selection_learned_verifier_mode
    )
    lv_blend = preset_validators.validate_learned_verifier_blend(
        selection_learned_verifier_blend
    )
    presets = (
        tuple(difficulties)
        if difficulties is not None
        else stage1_inference.DEFAULT_DIFFICULTY_PACK
    )
    if not presets:
        raise ValueError("difficulties must contain at least one DifficultyPreset")

    hold_probs_by_diff: dict[str, np.ndarray] = {}
    hold_end_probs_by_diff: dict[str, np.ndarray] = {}
    jump_probs_by_diff: dict[str, np.ndarray] = {}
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
    want_s1_jumps = float(
        selection_s1_jump_prior_alpha
    ) != 0.0 and s1_mod.onset_model_supports_jump_probs(onset_model)
    if want_s1_holds:
        pack_kw["out_hold_probs"] = hold_probs_by_diff
    if want_s1_hold_ends:
        pack_kw["out_hold_end_probs"] = hold_end_probs_by_diff
    if want_s1_jumps:
        pack_kw["out_jump_probs"] = jump_probs_by_diff
    if float(selection_s1_slot_prob_gate) > 0.0:
        pack_kw["out_slot_probs"] = slot_probs_by_diff
    if bool(s1_bar_phase_tta):
        pack_kw["s1_bar_phase_tta"] = True
    intro_preroll = stage1_inference.validate_s1_intro_preroll_beats(
        s1_intro_preroll_beats
    )
    if intro_preroll > 0:
        pack_kw["s1_intro_preroll_beats"] = intro_preroll
    intro_thr = stage1_inference.validate_s1_intro_threshold(s1_intro_threshold)
    if intro_thr is not None:
        pack_kw["s1_intro_threshold"] = intro_thr
    subslot_scale = stage1_inference.validate_subslot_offset_scale(subslot_offset_scale)
    if subslot_scale > 0.0:
        pack_kw["subslot_offset_scale"] = subslot_scale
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
    target_densities_by_diff: dict[str, float] = {}
    pack_fn = s1_mod.predict_itgpt_pack_from_audio
    if accepts_kwarg(pack_fn, "out_target_densities"):
        pack_kw["out_target_densities"] = target_densities_by_diff
    if bpm is not None and accepts_kwarg(pack_fn, "fallback_bpm"):
        pack_kw["fallback_bpm"] = float(bpm)
    onsets_by_diff, beat_grid = pack_fn(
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
            jump_probs_by_diff=jump_probs_by_diff,
            slot_probs_by_diff=slot_probs_by_diff,
        )

    preloaded = preload_fn(audio_path, arrow_model, use_mert_cache=use_mert_cache)
    notes_by_diff: dict[str, list[tuple[str, str]]] = {}
    for preset in presets:
        if not onsets_by_diff[preset.name].shape[0]:
            raise ValueError("Failed to predict any onsets for the audio file.")
    s2a_posteriors_by_diff: dict[str, np.ndarray] = {}
    s2a_jump_beta = sampling.validate_s2a_jump_logodds_beta(
        selection_kind_planner_jump_logodds_beta
    )
    drum_rep_bonus = sampling.validate_drum_repeat_jack_bonus(
        selection_drum_repeat_jack_bonus
    )
    pack_stems48: np.ndarray | None = None
    need_stems48_pack = bool(
        selection_audio.arrow_model_requires_stems48(arrow_model)
        or selection_drum_repeat_guard
        or drum_rep_bonus > 0.0
    )
    kp_paths, kp_weights = preset_validators.resolve_kind_planner_spec(
        selection_kind_planner_path,
        selection_kind_planner_paths,
        selection_kind_planner_weights,
    )
    if kp_paths or need_stems48_pack:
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
            s2a_specs = [
                (
                    preset.name,
                    onsets_by_diff[preset.name],
                    int(preset.meter),
                    target_densities_by_diff.get(
                        preset.name, preset.resolve_target_density(float(bpm))
                    ),
                )
                for preset in presets
            ]
            s2a_out = kind_planner_runtime.predict_pack_stage2a_priors_and_posteriors(
                kp_target,
                chart_specs=s2a_specs,
                beat_grid=beat_grid,
                audio_path=audio_path,
                preloaded=preloaded,
                device=s2_dev,
                use_mert_cache=use_mert_cache,
                **kp_w_kw,
            )
            s2a_posteriors_by_diff = s2a_out.posteriors_by_diff
            pack_stems48 = s2a_out.stems48
            hold_probs_by_diff, hold_end_probs_by_diff, jump_probs_by_diff = (
                kind_planner_runtime.merge_stage2a_priors(
                    s2a_out,
                    hold_probs_by_diff=hold_probs_by_diff,
                    hold_end_probs_by_diff=hold_end_probs_by_diff,
                    jump_probs_by_diff=jump_probs_by_diff,
                    keep_s1_priors=selection_kind_planner_keep_s1_priors,
                    pool_weight=selection_kind_planner_pool_weight,
                    logodds_beta=selection_kind_planner_logodds_beta,
                    jump_logodds_beta=s2a_jump_beta,
                )
            )
        if need_stems48_pack and pack_stems48 is None:
            pack_stems48 = s1_mod.resolve_beat_synced_stems48_44k(
                audio_path,
                beat_grid,
                device=s2_dev,
                use_mert_cache=use_mert_cache,
                is_oracle_grid=False,
            )
    s2a_active = bool(
        s2a_posteriors_by_diff
        or float(selection_kind_planner_pool_weight) > 0.0
        or float(selection_kind_planner_logodds_beta) > 0.0
        or s2a_jump_beta > 0.0
    )
    need_opt_kw = bool(
        s2a_active
        or selection_kind_planner_pool_mode
        != kind_planner_runtime.DEFAULT_S2A_POOL_MODE
        or float(selection_extreme_twist_penalty) > 0.0
    )
    if best_of_n_val > 1 and not selection_greedy:
        bon_specs = [
            (
                onsets_by_diff[preset.name],
                preset.name,
                int(preset.meter),
                target_densities_by_diff.get(
                    preset.name, preset.resolve_target_density(float(bpm))
                ),
            )
            for preset in presets
        ]
        with (
            sampling.s2a_jump_logodds_scope(s2a_jump_beta),
            sampling.drum_repeat_guard_scope(
                enabled=bool(selection_drum_repeat_guard),
                jack_bonus=drum_rep_bonus,
            ),
        ):
            bon_rows = best_of_n_bridge.decode_best_of_n_notes_for_charts(
                bon_specs,
                best_of_n=best_of_n_val,
                arrow_model=arrow_model,
                preloaded=preloaded,
                audio_path=audio_path,
                bpm=int(bpm),
                beat_grid=beat_grid,
                s1_hold_start_probs=[
                    hold_probs_by_diff.get(preset.name) for preset in presets
                ],
                s1_hold_end_probs=[
                    hold_end_probs_by_diff.get(preset.name) for preset in presets
                ],
                s1_jump_probs=[
                    jump_probs_by_diff.get(preset.name) for preset in presets
                ],
                s1_slot_probs=[
                    slot_probs_by_diff.get(preset.name) for preset in presets
                ],
                stage2a_posteriors=(
                    [s2a_posteriors_by_diff.get(preset.name) for preset in presets]
                    if s2a_posteriors_by_diff
                    else None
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
                selection_hold_lookahead_top_m=selection_hold_lookahead_top_m,
                selection_hold_lookahead_diverse_hold_states=(
                    selection_hold_lookahead_diverse_hold_states
                ),
                beam_config=beam_config,
                selection_motif_alpha=motif_alpha,
                selection_roll_threshold=selection_roll_threshold,
                selection_kind_planner_pool_weight=selection_kind_planner_pool_weight,
                selection_kind_planner_pool_mode=selection_kind_planner_pool_mode,
                selection_kind_planner_logodds_beta=selection_kind_planner_logodds_beta,
                selection_extreme_twist_penalty=selection_extreme_twist_penalty,
                selection_learned_verifier_path=lv_path,
                selection_learned_verifier_mode=lv_mode,
                selection_learned_verifier_blend=lv_blend,
                stems48_44k=pack_stems48,
                disallow_sibling_stems48=True,
                seed=int(seed),
            )
        for preset, rows in zip(presets, bon_rows, strict=True):
            notes_by_diff[preset.name] = rows
    else:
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
        aligned_slot_probs_by_diff: dict[str, np.ndarray | None] = {}
        aligned_s2a_posteriors_by_diff: dict[str, np.ndarray | None] = {}
        for preset in presets:
            raw_onsets = np.asarray(
                onsets_by_diff[preset.name], dtype=np.float64
            ).reshape(-1)
            order = np.argsort(raw_onsets, kind="mergesort")
            sp_raw = slot_probs_by_diff.get(preset.name)
            if sp_raw is not None:
                sp_arr = np.asarray(sp_raw, dtype=np.float32).reshape(-1)
                if sp_arr.shape[0] != order.shape[0]:
                    raise ValueError(
                        f"s1_slot_probs[{preset.name}] length ({sp_arr.shape[0]}) "
                        f"must match onsets ({order.shape[0]})"
                    )
                aligned_slot_probs_by_diff[preset.name] = sp_arr[order]
            else:
                aligned_slot_probs_by_diff[preset.name] = None
            if s2a_posteriors_by_diff:
                aligned_s2a_posteriors_by_diff[preset.name] = (
                    kind_planner_runtime.align_stage2a_posteriors(
                        s2a_posteriors_by_diff.get(preset.name),
                        order,
                        name=f"stage2a_posteriors[{preset.name}]",
                    )
                )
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
                        target_density=target_densities_by_diff.get(
                            preset.name, preset.resolve_target_density(float(bpm))
                        ),
                        song_audio=preloaded.song_audio_map[
                            selection_audio.selection_audio_cache_key(member.experiment)
                        ],
                        s1_hold_start_probs=cal_holds_by_diff.get(preset.name),
                        s1_hold_end_probs=hold_end_probs_by_diff.get(preset.name),
                        s1_jump_probs=jump_probs_by_diff.get(preset.name),
                        motif_prior_alpha=motif_alpha,
                        stems48_44k=pack_stems48,
                        disallow_sibling_stems48=True,
                        chroma=getattr(preloaded, "chroma", None),
                    )
                    ch.s1_slot_probs = aligned_slot_probs_by_diff.get(preset.name)
                    if s2a_posteriors_by_diff:
                        ch.stage2a_posteriors = aligned_s2a_posteriors_by_diff.get(
                            preset.name
                        )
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
            if s2a_active:
                ens_kw["s2a_logodds_beta"] = selection_kind_planner_logodds_beta
                ens_kw["s2a_kind_pool_weight"] = selection_kind_planner_pool_weight
            if need_opt_kw:
                ens_kw.update(
                    kind_planner_runtime.optional_stage2_kwargs(
                        selection_eval.generate_charts_ensemble_autoregressive_batched,
                        s2a_kind_pool_mode=selection_kind_planner_pool_mode,
                        extreme_twist_penalty=selection_extreme_twist_penalty,
                    )
                )
            with (
                sampling.rate_control_bands_scope(band_mode),
                sampling.s2a_jump_logodds_scope(s2a_jump_beta),
                sampling.drum_repeat_guard_scope(
                    enabled=bool(selection_drum_repeat_guard),
                    jack_bonus=drum_rep_bonus,
                ),
            ):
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
                        s1_jump_prior_alpha=selection_s1_jump_prior_alpha,
                        s1_jump_prior_center=selection_s1_jump_prior_center,
                        s1_hold_rate_control=s1_rc_strength,
                        s1_hold_rc_gate=s1_rc_gate,
                        note_kind_rate_control=selection_rate_control,
                        note_kind_temperature=selection_note_kind_temperature,
                        meta_stacker=preloaded.sel_ens.meta_stacker,
                        precision=eff_precision,
                        compile_step=eff_compile,
                        compile_step_inductor=bool(compile_step_inductor),
                        hold_lookahead=h_la,
                        mbr_beam=k_la,
                        mbr_use_marginal=(mode_la == "mbr"),
                        hold_lookahead_margin=margin_la,
                        hold_lookahead_top_m=selection_hold_lookahead_top_m,
                        diverse_hold_states=bool(
                            selection_hold_lookahead_diverse_hold_states
                        ),
                        beam_config=beam_config,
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
                    target_density=target_densities_by_diff.get(
                        preset.name, preset.resolve_target_density(float(bpm))
                    ),
                    song_audio=preloaded.song_audio,
                    s1_hold_start_probs=cal_holds_by_diff.get(preset.name),
                    s1_hold_end_probs=hold_end_probs_by_diff.get(preset.name),
                    s1_jump_probs=jump_probs_by_diff.get(preset.name),
                    motif_prior_alpha=motif_alpha,
                    stems48_44k=pack_stems48,
                    disallow_sibling_stems48=True,
                    chroma=getattr(preloaded, "chroma", None),
                )
                ch.s1_slot_probs = aligned_slot_probs_by_diff.get(preset.name)
                if s2a_posteriors_by_diff:
                    ch.stage2a_posteriors = aligned_s2a_posteriors_by_diff.get(
                        preset.name
                    )
                charts.append(ch)
            sel_dev = arrow_models.model_device(preloaded.sel_pair[0])
            eff_precision, _ = selection_decode.resolve_selection_precision_and_compile(
                sel_dev, selection_precision, compile_selection_step
            )
            with (
                sampling.rate_control_bands_scope(band_mode),
                sampling.s2a_jump_logodds_scope(s2a_jump_beta),
                sampling.drum_repeat_guard_scope(
                    enabled=bool(selection_drum_repeat_guard),
                    jack_bonus=drum_rep_bonus,
                ),
            ):
                if h_la > 0 and k_la > 1:
                    solo_ens_kw: dict[str, Any] = {}
                    if selection_s1_hold_prior_per_diff:
                        solo_ens_kw["per_chart_decoding"] = [
                            {"s1_hold_prior_alpha": a_i, "s1_hold_prior_center": c_i}
                            for a_i, c_i in prior_by_diff
                        ]
                    if s2a_active:
                        solo_ens_kw["s2a_logodds_beta"] = (
                            selection_kind_planner_logodds_beta
                        )
                        solo_ens_kw["s2a_kind_pool_weight"] = (
                            selection_kind_planner_pool_weight
                        )
                    if need_opt_kw:
                        solo_ens_kw.update(
                            kind_planner_runtime.optional_stage2_kwargs(
                                selection_eval.generate_charts_ensemble_autoregressive_batched,
                                s2a_kind_pool_mode=selection_kind_planner_pool_mode,
                                extreme_twist_penalty=selection_extreme_twist_penalty,
                            )
                        )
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
                            s1_jump_prior_alpha=selection_s1_jump_prior_alpha,
                            s1_jump_prior_center=selection_s1_jump_prior_center,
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
                            hold_lookahead_top_m=selection_hold_lookahead_top_m,
                            diverse_hold_states=bool(
                                selection_hold_lookahead_diverse_hold_states
                            ),
                            beam_config=beam_config,
                            seeds=[int(seed) + p_idx for p_idx in range(len(presets))],
                            **solo_ens_kw,
                        )
                    )
                elif selection_s1_hold_prior_per_diff:
                    codes_list = [np.zeros((0,), dtype=np.int64)] * len(presets)
                    solo_s2a_kw: dict[str, Any] = {}
                    if s2a_active:
                        solo_s2a_kw["s2a_logodds_beta"] = (
                            selection_kind_planner_logodds_beta
                        )
                        solo_s2a_kw["s2a_kind_pool_weight"] = (
                            selection_kind_planner_pool_weight
                        )
                    if need_opt_kw:
                        solo_s2a_kw.update(
                            kind_planner_runtime.optional_stage2_kwargs(
                                selection_eval.generate_charts_autoregressive_batched,
                                s2a_kind_pool_mode=selection_kind_planner_pool_mode,
                                extreme_twist_penalty=selection_extreme_twist_penalty,
                            )
                        )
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
                            s1_jump_prior_alpha=selection_s1_jump_prior_alpha,
                            s1_jump_prior_center=selection_s1_jump_prior_center,
                            s1_hold_rate_control=s1_rc_strength,
                            s1_hold_rc_gate=s1_rc_gate,
                            note_kind_rate_control=selection_rate_control,
                            note_kind_temperature=selection_note_kind_temperature,
                            precision=eff_precision,
                            seeds=[int(seed) + i for i in idxs],
                            **solo_s2a_kw,
                        )
                        for sub_i, orig_p in enumerate(idxs):
                            codes_list[orig_p] = sub_codes[sub_i]
                else:
                    solo_s2a_kw = {}
                    if s2a_active:
                        solo_s2a_kw["s2a_logodds_beta"] = (
                            selection_kind_planner_logodds_beta
                        )
                        solo_s2a_kw["s2a_kind_pool_weight"] = (
                            selection_kind_planner_pool_weight
                        )
                    if need_opt_kw:
                        solo_s2a_kw.update(
                            kind_planner_runtime.optional_stage2_kwargs(
                                selection_eval.generate_charts_autoregressive_batched,
                                s2a_kind_pool_mode=selection_kind_planner_pool_mode,
                                extreme_twist_penalty=selection_extreme_twist_penalty,
                            )
                        )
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
                        s1_jump_prior_alpha=selection_s1_jump_prior_alpha,
                        s1_jump_prior_center=selection_s1_jump_prior_center,
                        s1_hold_rate_control=s1_rc_strength,
                        s1_hold_rc_gate=s1_rc_gate,
                        note_kind_rate_control=selection_rate_control,
                        note_kind_temperature=selection_note_kind_temperature,
                        precision=eff_precision,
                        seed=int(seed),
                        **solo_s2a_kw,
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
    fallback_meters = {preset.name: int(preset.meter) for preset in presets}
    resolved_meters = (
        meter_estimator.estimate_pack_meters(
            notes_by_diff,
            bpm=float(bpm),
            difficulty_order=[preset.name for preset in presets],
            fallback_meters=fallback_meters,
        )
        if difficulties is None
        else fallback_meters
    )
    return sm_format.OutputData(
        title=resolved_title,
        bpm=int(bpm),
        notes=notes_by_diff,
        offset=beat_grid.sm_offset_sec,
        beat_grid=beat_grid,
        meters=resolved_meters,
        sample_start=sample_start,
        sample_length=sample_length,
        subtitle=meta.subtitle,
        artist=meta.artist,
        genre=meta.genre,
        cover_art_bytes=meta.cover_art_bytes,
        cover_art_ext=meta.cover_art_ext,
    )


__all__ = ["generate_pack_output_data"]
