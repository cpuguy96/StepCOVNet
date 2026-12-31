"""Sweep super-batch Stage-2 decoding and scoring helpers."""

from __future__ import annotations

import collections.abc
import contextlib
import pathlib
import time
from typing import Any

import numpy as np

from stepcovnet import beat_tracking, generator
from stepcovnet.e2e_eval import scoring, types
from stepcovnet.e2e_eval.sweeps import superbatch_sweep_rerank
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage2 import kind_planner
from stepcovnet.stage2.evaluation import sampling
from stepcovnet.stage2.kind_planner import features as kp_feat


def resolve_song_muq_for_kind_planner(
    preloaded: generator.PreloadedSelectionAudio | None,
    audio_path: str,
    *,
    use_mert_cache: bool,
) -> np.ndarray | None:
    """Resolve 100 Hz song MuQ features from preloaded Stage-2 audio or SSL cache."""
    if preloaded is not None:
        audio_map = getattr(preloaded, "song_audio_map", None)
        if isinstance(audio_map, dict):
            mapped = audio_map.get(("mert", ".muq.npy"))
            if mapped is not None:
                return mapped
        sel_pair = getattr(preloaded, "sel_pair", None)
        song_audio = getattr(preloaded, "song_audio", None)
        if sel_pair is not None and song_audio is not None:
            ds = getattr(sel_pair[1], "dataset", None)
            if (
                ds is not None
                and getattr(ds, "audio_feature_type", None) == "mert"
                and str(getattr(ds, "mert_file_suffix", "") or "").strip() == ".muq.npy"
                and not str(getattr(ds, "secondary_mert_file_suffix", "") or "").strip()
            ):
                return song_audio
    muq_path = kp_feat.resolve_muq_path(audio_path)
    if muq_path is not None:
        # Read sequentially once per song (preserving native float16 to avoid 2x RAM copy)
        # instead of per-chart mmap_mode="r" random page-fault RPCs over WSL /mnt/*.
        return np.load(muq_path)
    return np.asarray(
        stage1_inference.load_or_extract_mert_for_audio(
            audio_path,
            mert_cache_suffix=".muq.npy",
            use_mert_cache=use_mert_cache,
        ),
        dtype=np.float32,
    )


def cand_decoding_overrides(cfg: types.E2eDecodingConfig) -> dict[str, Any]:
    """Extract per-row sampling overrides from an ``E2eDecodingConfig``."""
    ovr: dict[str, Any] = {
        "greedy": bool(cfg.selection_greedy),
        "temperature": float(cfg.selection_temperature),
        "note_kind_temperature": float(cfg.selection_note_kind_temperature),
        "top_p": float(cfg.selection_top_p),
        "kind_preserving_top_p": bool(cfg.selection_kind_preserving_top_p),
        "hold_start_bias": float(cfg.selection_hold_bias),
        "repetition_penalty_base": float(cfg.selection_rep_penalty),
        "crossover_penalty": float(cfg.selection_crossover_penalty),
        "crossover_deadband": float(cfg.selection_crossover_deadband),
        "doublestep_penalty": float(cfg.selection_doublestep_penalty),
        "extreme_twist_penalty": float(cfg.selection_extreme_twist_penalty),
        "fast_jack_max_ms": sampling.validate_fast_jack_max_ms(
            cfg.selection_fast_jack_max_ms
        ),
        "fourgram_rep_penalty": float(cfg.selection_fourgram_rep_penalty),
        "trill_penalty": float(cfg.selection_trill_penalty),
        "cycle_penalty": float(cfg.selection_cycle_penalty),
        "drum_repeat_guard": bool(cfg.selection_drum_repeat_guard),
        "drum_repeat_jack_bonus": float(cfg.selection_drum_repeat_jack_bonus),
        "hold_chain_penalty": float(cfg.selection_hold_chain_penalty),
        "streak_penalty": float(cfg.selection_streak_penalty),
        "hold_dur_decode_weight": float(cfg.selection_hold_dur_decode_weight),
        "s1_hold_prior_alpha": float(cfg.selection_s1_hold_prior_alpha),
        "s1_hold_prior_center": float(cfg.selection_s1_hold_prior_center),
        "s1_hold_prior_per_diff": bool(cfg.selection_s1_hold_prior_per_diff),
        "s1_hold_prior_jump_guard": str(cfg.selection_s1_hold_prior_jump_guard),
        "s1_hold_end_alpha": float(cfg.s1_hold_end_alpha),
        "s1_hold_end_center": float(cfg.s1_hold_end_center),
        "s1_jump_prior_alpha": float(cfg.selection_s1_jump_prior_alpha),
        "s1_jump_prior_center": float(cfg.selection_s1_jump_prior_center),
        "s2a_logodds_beta": float(cfg.selection_kind_planner_logodds_beta),
        "s2a_jump_logodds_beta": float(cfg.selection_kind_planner_jump_logodds_beta),
        "s2a_kind_pool_weight": float(cfg.selection_kind_planner_pool_weight),
        "s2a_kind_pool_mode": str(cfg.selection_kind_planner_pool_mode),
        "motif_prior_alpha": float(cfg.selection_motif_alpha),
        "s1_slot_prob_gate": float(cfg.selection_s1_slot_prob_gate),
        "s1_slot_prob_gate_width": float(cfg.selection_s1_slot_prob_gate_width),
        "rate_control_bands": str(cfg.selection_rate_control_bands),
        "stream_jump_damping": float(cfg.selection_stream_jump_damping),
        "s1_hold_rate_control": float(cfg.selection_s1_hold_rate_control),
        "s1_hold_rc_gate": float(cfg.selection_s1_hold_rc_gate),
        "note_kind_rate_control": bool(cfg.selection_rate_control),
        "hold_lookahead": int(cfg.selection_hold_lookahead),
        "mbr_beam": int(cfg.selection_mbr_beam),
        "mbr_use_marginal": str(cfg.selection_mbr_mode).strip().lower() == "mbr",
        "hold_lookahead_margin": float(cfg.selection_hold_lookahead_margin),
        "hold_lookahead_top_m": int(cfg.selection_hold_lookahead_top_m),
        "diverse_hold_states": bool(cfg.selection_hold_lookahead_diverse_hold_states),
        "beam_note_kind_temperature": cfg.selection_hold_lookahead_beam_t_nk,
        "trigger_kinds": bool(cfg.selection_hold_lookahead_trigger_kinds),
        "diverse_kinds": bool(cfg.selection_hold_lookahead_diverse_kinds),
        "biomech_weight": float(cfg.selection_hold_lookahead_biomech_w),
        "beam_motif_alpha": float(cfg.selection_hold_lookahead_motif_alpha),
    }
    if cfg.selection_fast_jack_penalty is not None:
        ovr["fast_jack_penalty"] = sampling.validate_fast_transition_penalty(
            cfg.selection_fast_jack_penalty, name="fast_jack_penalty"
        )
    if cfg.selection_fast_jump_overlap_penalty is not None:
        ovr["fast_jump_overlap_penalty"] = sampling.validate_fast_transition_penalty(
            cfg.selection_fast_jump_overlap_penalty, name="fast_jump_overlap_penalty"
        )
    return ovr


def evaluate_sweep_superbatch_impl(
    items: collections.abc.Sequence[types.Phase2Item],
    *,
    modes: collections.abc.Sequence[str],
    decoding_configs: collections.abc.Sequence[types.E2eDecodingConfig],
    seeds_per_cand: collections.abc.Sequence[tuple[int, ...]],
    preloaded_per_song: collections.abc.Sequence[generator.PreloadedSelectionAudio],
    arrow_model: Any,
    max_batch_size: int,
    timings_list: collections.abc.Sequence[dict[str, float]],
    records_list: collections.abc.Sequence[dict[str, list[dict[str, Any]]]],
    counts_list: collections.abc.Sequence[
        dict[str, dict[str, list[tuple[int, float, int]]]]
    ],
    compile_step_inductor: bool = False,
    hold_probs_by_song: collections.abc.Mapping[
        str, collections.abc.Mapping[str, list[np.ndarray | None]]
    ]
    | None = None,
    hold_end_probs_by_song: collections.abc.Mapping[
        str, collections.abc.Mapping[str, list[np.ndarray | None]]
    ]
    | None = None,
    jump_probs_by_song: collections.abc.Mapping[
        str, collections.abc.Mapping[str, list[np.ndarray | None]]
    ]
    | None = None,
    slot_probs_by_song: collections.abc.Mapping[
        str, collections.abc.Mapping[str, list[np.ndarray | None]]
    ]
    | None = None,
    stems48_44k_by_song: collections.abc.Mapping[
        str, collections.abc.Mapping[str, np.ndarray | None]
    ]
    | None = None,
    accomp_hpss48_by_song: collections.abc.Mapping[
        str, collections.abc.Mapping[str, np.ndarray | None]
    ]
    | None = None,
    spectral48_44k_by_song: collections.abc.Mapping[
        str, collections.abc.Mapping[str, np.ndarray | None]
    ]
    | None = None,
    score_fn: Any,
) -> tuple[float, int, int, int, float]:
    """Decode and score 1+ songs across all sweep candidates in packed super-batches."""
    base_cfg = decoding_configs[0]
    cand_ovrs = [cand_decoding_overrides(cand_cfg) for cand_cfg in decoding_configs]
    flat_specs: list[tuple[np.ndarray, str, int, float]] = []
    flat_grids: list[beat_tracking.BeatGrid | None] = []
    flat_seeds: list[int] = []
    flat_audio_paths: list[str] = []
    flat_preloaded: list[generator.PreloadedSelectionAudio] = []
    flat_holds: list[np.ndarray | None] = []
    flat_hold_ends: list[np.ndarray | None] = []
    flat_jumps: list[np.ndarray | None] = []
    flat_slots: list[np.ndarray | None] = []
    flat_stage2a_posteriors: list[np.ndarray | None] = []
    flat_stems48: list[np.ndarray | None] = []
    flat_disallow_sibling_stems48: list[bool] = []
    flat_decoding: list[dict[str, Any] | None] = []
    flat_cand_idx: list[int] = []
    flat_meta: list[
        tuple[
            types.E2eSongGroup,
            str,
            int,
            types.E2eChartGroundTruth,
            beat_tracking.BeatGrid,
        ]
    ] = []

    for (song, grids_by_mode, onsets_by_mode), preloaded in zip(
        items, preloaded_per_song, strict=True
    ):
        song_holds_by_mode = (
            hold_probs_by_song.get(song.song_key)
            if hold_probs_by_song is not None
            else None
        )
        song_hold_ends_by_mode = (
            hold_end_probs_by_song.get(song.song_key)
            if hold_end_probs_by_song is not None
            else None
        )
        song_jumps_by_mode = (
            jump_probs_by_song.get(song.song_key)
            if jump_probs_by_song is not None
            else None
        )
        song_slots_by_mode = (
            slot_probs_by_song.get(song.song_key)
            if slot_probs_by_song is not None
            else None
        )
        song_stems48_by_mode = (
            stems48_44k_by_song.get(song.song_key)
            if stems48_44k_by_song is not None
            else None
        )
        song_accomp_hpss48_by_mode = (
            accomp_hpss48_by_song.get(song.song_key)
            if accomp_hpss48_by_song is not None
            else None
        )
        song_spectral48_44k_by_mode = (
            spectral48_44k_by_song.get(song.song_key)
            if spectral48_44k_by_song is not None
            else None
        )
        any_planner = any(bool(c.kind_planner_spec()[0]) for c in decoding_configs)
        song_muq = (
            resolve_song_muq_for_kind_planner(
                preloaded, song.audio_path, use_mert_cache=base_cfg.use_mert_cache
            )
            if any_planner
            else None
        )
        for mode in modes:
            grid = grids_by_mode[mode]
            chart_onsets = onsets_by_mode[mode]
            mode_stems48 = (
                song_stems48_by_mode.get(mode)
                if song_stems48_by_mode is not None
                else None
            )
            mode_accomp_hpss48 = (
                song_accomp_hpss48_by_mode.get(mode)
                if song_accomp_hpss48_by_mode is not None
                else None
            )
            mode_spectral48_44k = (
                song_spectral48_44k_by_mode.get(mode)
                if song_spectral48_44k_by_mode is not None
                else None
            )
            mode_holds = (
                song_holds_by_mode.get(mode) if song_holds_by_mode is not None else None
            )
            mode_hold_ends = (
                song_hold_ends_by_mode.get(mode)
                if song_hold_ends_by_mode is not None
                else None
            )
            mode_jumps = (
                song_jumps_by_mode.get(mode) if song_jumps_by_mode is not None else None
            )
            mode_slots = (
                song_slots_by_mode.get(mode) if song_slots_by_mode is not None else None
            )
            for chart_idx, (chart, onsets) in enumerate(
                zip(song.charts, chart_onsets, strict=True)
            ):
                hp_i = (
                    mode_holds[chart_idx]
                    if mode_holds is not None and chart_idx < len(mode_holds)
                    else None
                )
                he_i = (
                    mode_hold_ends[chart_idx]
                    if mode_hold_ends is not None and chart_idx < len(mode_hold_ends)
                    else None
                )
                jp_i = (
                    mode_jumps[chart_idx]
                    if mode_jumps is not None and chart_idx < len(mode_jumps)
                    else None
                )
                sp_raw = (
                    mode_slots[chart_idx]
                    if mode_slots is not None and chart_idx < len(mode_slots)
                    else None
                )
                sp_i = (
                    sp_raw
                    if (sp_raw is not None and int(sp_raw.shape[0]) == int(onsets.size))
                    else None
                )
                planner_priors_cache: dict[
                    tuple[tuple[str, ...], tuple[float, ...] | None],
                    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
                ] = {}
                for c_idx, cand_seeds in enumerate(seeds_per_cand):
                    cand_ovr = cand_ovrs[c_idx]
                    cand_cfg = decoding_configs[c_idx]
                    cand_kp_paths, cand_kp_weights = cand_cfg.kind_planner_spec()
                    if cand_kp_paths:
                        resolved_kp = tuple(
                            str(pathlib.Path(p).resolve()) for p in cand_kp_paths
                        )
                        is_multi_kp = len(cand_kp_paths) > 1
                        planner_key = (
                            resolved_kp,
                            cand_kp_weights if is_multi_kp else None,
                        )
                        cached_priors = planner_priors_cache.get(planner_key)
                        if cached_priors is None:
                            cand_extra_kw: dict[str, Any] = {}
                            if is_multi_kp:
                                cand_extra_kw["weights"] = cand_kp_weights
                            if (
                                mode_accomp_hpss48 is not None
                                and kind_planner.kind_planner_requires_accomp_hpss48(
                                    cand_kp_paths
                                )
                            ):
                                cand_extra_kw["accomp_hpss48"] = mode_accomp_hpss48
                            if (
                                mode_spectral48_44k is not None
                                and kind_planner.kind_planner_requires_spectral48_44k(
                                    cand_kp_paths
                                )
                            ):
                                cand_extra_kw["spectral48_44k"] = mode_spectral48_44k
                            cand_target: str | tuple[str, ...] = (
                                cand_kp_paths[0]
                                if len(cand_kp_paths) == 1
                                else cand_kp_paths
                            )
                            cached_priors = (
                                kind_planner.predict_chart_kind_priors_and_posteriors(
                                    cand_target,
                                    times_sec=onsets,
                                    beat_grid=grid,
                                    audio_path=song.audio_path,
                                    difficulty=chart.difficulty,
                                    meter=chart.meter,
                                    target_density=chart.target_density,
                                    stems48=mode_stems48,
                                    song_muq=song_muq,
                                    **cand_extra_kw,
                                )
                            )
                            planner_priors_cache[planner_key] = cached_priors
                        s2a_hp, s2a_he, s2a_jp, cand_post = cached_priors
                        if cand_cfg.keep_s1_priors_with_kind_planner():
                            cand_hp, cand_he, cand_jp = hp_i, he_i, jp_i
                        else:
                            cand_hp, cand_he, cand_jp = s2a_hp, s2a_he, s2a_jp
                    else:
                        cand_hp, cand_he, cand_jp, cand_post = hp_i, he_i, jp_i, None
                    for seed_val in cand_seeds:
                        flat_specs.append(
                            (
                                onsets,
                                chart.difficulty,
                                chart.meter,
                                chart.target_density,
                            )
                        )
                        flat_grids.append(grid)
                        flat_seeds.append(int(seed_val) + chart_idx)
                        flat_audio_paths.append(song.audio_path)
                        flat_preloaded.append(preloaded)
                        flat_holds.append(cand_hp)
                        flat_hold_ends.append(cand_he)
                        flat_jumps.append(cand_jp)
                        flat_slots.append(sp_i)
                        flat_stage2a_posteriors.append(cand_post)
                        flat_stems48.append(mode_stems48)
                        flat_disallow_sibling_stems48.append(
                            mode
                            not in (types.MODE_ORACLE_GRID, types.MODE_ORACLE_ONSETS)
                        )
                        flat_decoding.append(cand_ovr)
                        flat_cand_idx.append(c_idx)
                        flat_meta.append((song, mode, int(seed_val), chart, grid))

    if not flat_specs:
        return (0.0, 0, 0, 0, 0.0)

    first_song = items[0][0]
    first_grid = items[0][1][modes[0]]
    first_bpm = max(1, min(9999, int(round(first_grid.bpm))))
    t_s2 = time.monotonic()
    hold_kw: dict[str, Any] = {}
    if any(h is not None for h in flat_holds):
        hold_kw["s1_hold_start_probs"] = flat_holds
        hold_kw["selection_s1_hold_prior_alpha"] = (
            base_cfg.selection_s1_hold_prior_alpha
        )
        hold_kw["selection_s1_hold_prior_center"] = (
            base_cfg.selection_s1_hold_prior_center
        )
    if any(he is not None for he in flat_hold_ends):
        hold_kw["s1_hold_end_probs"] = flat_hold_ends
        hold_kw["s1_hold_end_alpha"] = base_cfg.s1_hold_end_alpha
        hold_kw["s1_hold_end_center"] = base_cfg.s1_hold_end_center
    if any(jp is not None for jp in flat_jumps):
        hold_kw["s1_jump_probs"] = flat_jumps
        hold_kw["selection_s1_jump_prior_alpha"] = (
            base_cfg.selection_s1_jump_prior_alpha
        )
        hold_kw["selection_s1_jump_prior_center"] = (
            base_cfg.selection_s1_jump_prior_center
        )
    if any(sp is not None for sp in flat_slots):
        hold_kw["s1_slot_probs"] = flat_slots
    if any(p is not None for p in flat_stage2a_posteriors):
        hold_kw["stage2a_posteriors"] = flat_stage2a_posteriors
    if any(s is not None for s in flat_stems48):
        hold_kw["stems48_44k_list"] = flat_stems48
        hold_kw["disallow_sibling_stems48_list"] = flat_disallow_sibling_stems48
    elif any(flat_disallow_sibling_stems48):
        hold_kw["disallow_sibling_stems48_list"] = flat_disallow_sibling_stems48
    if float(base_cfg.selection_kind_planner_logodds_beta) > 0.0:
        hold_kw["selection_kind_planner_logodds_beta"] = (
            base_cfg.selection_kind_planner_logodds_beta
        )
    if float(base_cfg.selection_kind_planner_pool_weight) > 0.0:
        hold_kw["selection_kind_planner_pool_weight"] = (
            base_cfg.selection_kind_planner_pool_weight
        )
    if (
        str(base_cfg.selection_kind_planner_pool_mode).strip().lower()
        != sampling.DEFAULT_S2A_POOL_MODE
    ):
        hold_kw["selection_kind_planner_pool_mode"] = (
            base_cfg.selection_kind_planner_pool_mode
        )
    if float(base_cfg.selection_extreme_twist_penalty) != 0.0:
        hold_kw["selection_extreme_twist_penalty"] = (
            base_cfg.selection_extreme_twist_penalty
        )
    max_streak = 0
    max_fast_jack = 0.0
    grouped_indices: list[list[int]] = [[] for _ in decoding_configs]
    for flat_i, c_idx in enumerate(flat_cand_idx):
        grouped_indices[c_idx].append(flat_i)
    with contextlib.ExitStack() as cache_stack:
        if scoring.get_active_gt_stats_cache() is None:
            cache_stack.enter_context(scoring.gt_stats_cache_scope())
        if scoring.get_active_musicality_audio_cache() is None:
            cache_stack.enter_context(scoring.musicality_audio_cache_scope())
        decoded_pack = superbatch_sweep_rerank.decode_sweep_pack_with_best_of_n(
            flat_specs,
            flat_cand_idx=flat_cand_idx,
            decoding_configs=decoding_configs,
            arrow_model=arrow_model,
            audio_path=first_song.audio_path,
            bpm=first_bpm,
            beat_grid=first_grid,
            beat_grids=flat_grids,
            audio_paths=flat_audio_paths,
            preloaded_audios=flat_preloaded,
            use_mert_cache=base_cfg.use_mert_cache,
            selection_greedy=base_cfg.selection_greedy,
            selection_temperature=base_cfg.selection_temperature,
            selection_note_kind_temperature=base_cfg.selection_note_kind_temperature,
            selection_top_p=base_cfg.selection_top_p,
            selection_kind_preserving_top_p=base_cfg.selection_kind_preserving_top_p,
            selection_hold_bias=base_cfg.selection_hold_bias,
            selection_rep_penalty=base_cfg.selection_rep_penalty,
            selection_rate_control=base_cfg.selection_rate_control,
            selection_crossover_penalty=base_cfg.selection_crossover_penalty,
            selection_crossover_deadband=base_cfg.selection_crossover_deadband,
            selection_doublestep_penalty=base_cfg.selection_doublestep_penalty,
            selection_hold_chain_penalty=base_cfg.selection_hold_chain_penalty,
            selection_streak_penalty=base_cfg.selection_streak_penalty,
            selection_hold_dur_decode_weight=base_cfg.selection_hold_dur_decode_weight,
            selection_s1_hold_prior_per_diff=base_cfg.selection_s1_hold_prior_per_diff,
            selection_s1_hold_prior_jump_guard=base_cfg.selection_s1_hold_prior_jump_guard,
            selection_s1_slot_prob_gate=base_cfg.selection_s1_slot_prob_gate,
            selection_s1_slot_prob_gate_width=base_cfg.selection_s1_slot_prob_gate_width,
            selection_rate_control_bands=base_cfg.selection_rate_control_bands,
            selection_s1_hold_rate_control=base_cfg.selection_s1_hold_rate_control,
            selection_s1_hold_rc_gate=base_cfg.selection_s1_hold_rc_gate,
            selection_motif_alpha=base_cfg.selection_motif_alpha,
            selection_precision=base_cfg.selection_precision,
            compile_selection_step=base_cfg.compile_selection_step,
            compile_step_inductor=compile_step_inductor,
            selection_weight_int8=base_cfg.selection_weight_int8,
            selection_hold_lookahead=base_cfg.selection_hold_lookahead,
            selection_mbr_beam=base_cfg.selection_mbr_beam,
            selection_mbr_mode=base_cfg.selection_mbr_mode,
            selection_hold_lookahead_margin=base_cfg.selection_hold_lookahead_margin,
            selection_hold_lookahead_top_m=base_cfg.selection_hold_lookahead_top_m,
            selection_hold_lookahead_diverse_hold_states=(
                base_cfg.selection_hold_lookahead_diverse_hold_states
            ),
            selection_hold_lookahead_beam_t_nk=(
                base_cfg.selection_hold_lookahead_beam_t_nk
            ),
            selection_hold_lookahead_trigger_kinds=(
                base_cfg.selection_hold_lookahead_trigger_kinds
            ),
            selection_hold_lookahead_diverse_kinds=(
                base_cfg.selection_hold_lookahead_diverse_kinds
            ),
            selection_hold_lookahead_biomech_w=(
                base_cfg.selection_hold_lookahead_biomech_w
            ),
            selection_hold_lookahead_motif_alpha=(
                base_cfg.selection_hold_lookahead_motif_alpha
            ),
            seeds=flat_seeds,
            max_batch_size=max_batch_size,
            per_chart_decoding=flat_decoding,
            **hold_kw,
        )
        dt_s2 = time.monotonic() - t_s2
        cand_weights = [
            float(
                len(grouped_indices[c_idx])
                * superbatch_sweep_rerank.effective_best_of_n(decoding_configs[c_idx])
            )
            for c_idx in range(len(decoding_configs))
        ]
        total_weight = sum(cand_weights)
        for c_idx, tm in enumerate(timings_list):
            share_s2 = dt_s2 * (cand_weights[c_idx] / total_weight)
            tm["stage2_s"] += share_s2
            per_mode_s2 = share_s2 / float(len(modes))
            for mode in modes:
                tm[f"mode_elapsed:{mode}"] += per_mode_s2
        for c_idx, idxs in enumerate(grouped_indices):
            if not idxs:
                continue
            cand_meta = [flat_meta[i] for i in idxs]
            cand_decoded = [decoded_pack[i] for i in idxs]
            st, fj = score_fn(
                cand_meta,
                cand_decoded,
                first_seed=int(seeds_per_cand[c_idx][0]),
                timings=timings_list[c_idx],
                records_by_mode=records_list[c_idx],
                counts_by_mode=counts_list[c_idx],
            )
            max_streak = max(max_streak, st)
            max_fast_jack = max(max_fast_jack, fj)

    max_steps = max((int(spec[0].size) for spec in flat_specs), default=0)
    return (dt_s2, len(flat_specs), max_steps, max_streak, max_fast_jack)


resolve_best_of_n_verifier = superbatch_sweep_rerank.resolve_best_of_n_verifier

__all__ = [
    "cand_decoding_overrides",
    "evaluate_sweep_superbatch_impl",
    "resolve_best_of_n_verifier",
]
