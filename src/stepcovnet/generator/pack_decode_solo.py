"""Single-chart and solo-model pack Stage-2 arrow decoding helpers."""

from __future__ import annotations

import collections.abc
import contextlib
from typing import Any

import numpy as np

from stepcovnet import beat_tracking
from stepcovnet.generator import (
    arrow_models,
    kind_planner_runtime,
    selection_audio,
    selection_decode,
)
from stepcovnet.stage2 import evaluation as selection_eval
from stepcovnet.stage2.evaluation import (
    ensemble_prepare,
    hold_lookahead_biomech,
    sampling,
)


def order_chunks_for_warm_graph_reuse(
    chunk_ranges: collections.abc.Sequence[tuple[int, int]],
    lengths: collections.abc.Sequence[int],
    *,
    enabled: bool,
) -> list[tuple[int, int]]:
    """Order chunks by ``(bucket_len, -batch_bucket, start)`` on compiled CUDA.

    Prevents ascending length-sorted splits such as ``[B=16, B=32, B=32]`` from
    capturing and immediately evicting a smaller CUDA Graph before the larger
    chunk captures ``(B=32, L)``, allowing trailing smaller chunks to reuse the
    warm larger bucket instead.
    """
    if not enabled or len(chunk_ranges) <= 1:
        return list(chunk_ranges)

    def _key(rng: tuple[int, int]) -> tuple[int, int, int]:
        start, end = rng
        max_len = max((int(lengths[i]) for i in range(start, end)), default=0)
        bucket_len = 1024 if max_len <= 1024 else ((max_len + 511) // 512) * 512
        batch_bkt = ensemble_prepare.resolve_batch_bucket_size(end - start)
        return (bucket_len, -batch_bkt, start)

    return sorted(chunk_ranges, key=_key)


def align_optional_prob_sequence(
    probs_seq: collections.abc.Sequence[np.ndarray | None] | None,
    *,
    name: str,
    n_charts: int,
) -> None:
    """Validate optional per-chart probability sequence length."""
    if probs_seq is not None and len(probs_seq) != n_charts:
        raise ValueError(
            f"{name} length ({len(probs_seq)}) must match chart_specs ({n_charts})"
        )


def align_chart_prob_array(
    raw_arr: np.ndarray | None,
    order: np.ndarray,
    *,
    name: str,
) -> np.ndarray | None:
    """Validate and sort a per-onset probability vector by ``order``."""
    if raw_arr is None:
        return None
    arr = np.asarray(raw_arr, dtype=np.float32).reshape(-1)
    if arr.shape[0] != order.shape[0]:
        raise ValueError(
            f"{name} length ({arr.shape[0]}) must match onsets ({order.shape[0]})"
        )
    if order.shape[0] <= 1 or bool(np.array_equal(order, np.arange(order.shape[0]))):
        return arr
    return arr[order]


def decode_arrows_for_onsets(
    onsets: np.ndarray,
    *,
    arrow_model: Any,
    audio_path: str,
    bpm: int,
    beat_grid: beat_tracking.BeatGrid | None,
    difficulty: str,
    meter: int,
    target_density: float,
    preloaded_audio: selection_audio.PreloadedSelectionAudio | None = None,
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
    selection_hold_chain_penalty: float = sampling.DEFAULT_HOLD_CHAIN_PENALTY,
    selection_streak_penalty: float = sampling.DEFAULT_STREAK_PENALTY,
    selection_hold_dur_decode_weight: float = 0.0,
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
    selection_weight_int8: bool = False,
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
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode arrow codes for placed onset timestamps using Stage-2 selection."""
    sampling.validate_note_kind_temperature(selection_note_kind_temperature)
    sampling.validate_crossover_deadband(selection_crossover_deadband)
    sampling.validate_rate_control_bands(selection_rate_control_bands)
    sampling.validate_s1_hold_prior_jump_guard(selection_s1_hold_prior_jump_guard)
    sampling.validate_s1_hold_end_params(s1_hold_end_alpha, s1_hold_end_center)
    sampling.validate_s1_jump_prior_params(
        selection_s1_jump_prior_alpha, selection_s1_jump_prior_center
    )
    sampling.validate_s1_hold_rate_control(selection_s1_hold_rate_control)
    sampling.validate_s1_hold_rc_gate(selection_s1_hold_rc_gate)
    sampling.validate_s2a_logodds_beta(selection_kind_planner_logodds_beta)
    sampling.validate_s2a_pool_weight(selection_kind_planner_pool_weight)
    eff_pool_mode = kind_planner_runtime.validate_s2a_pool_mode(
        selection_kind_planner_pool_mode
    )
    eff_twist_pen = kind_planner_runtime.validate_extreme_twist_penalty(
        selection_extreme_twist_penalty
    )
    sampling.validate_hold_lookahead_options(
        selection_hold_lookahead,
        selection_mbr_beam,
        hold_lookahead_margin=selection_hold_lookahead_margin,
        mbr_mode=selection_mbr_mode,
    )
    selection_eval.validate_hold_lookahead_top_m(selection_hold_lookahead_top_m)
    hold_lookahead_biomech.build_beam_config_from_kwargs(
        beam_note_kind_temperature=selection_hold_lookahead_beam_t_nk,
        trigger_kinds=selection_hold_lookahead_trigger_kinds,
        diverse_kinds=selection_hold_lookahead_diverse_kinds,
        biomech_weight=selection_hold_lookahead_biomech_w,
        beam_motif_alpha=selection_hold_lookahead_motif_alpha,
    )
    raw_onsets = np.asarray(onsets, dtype=np.float64).reshape(-1)
    order = np.argsort(raw_onsets, kind="mergesort")
    onset_arr = raw_onsets[order]
    if onset_arr.size == 0:
        return np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=np.int64)
    aligned_hp = align_chart_prob_array(
        s1_hold_start_probs, order, name="s1_hold_start_probs"
    )
    aligned_he = align_chart_prob_array(
        s1_hold_end_probs, order, name="s1_hold_end_probs"
    )
    aligned_jp = align_chart_prob_array(s1_jump_probs, order, name="s1_jump_probs")
    aligned_sp = align_chart_prob_array(s1_slot_probs, order, name="s1_slot_probs")
    aligned_s2a = kind_planner_runtime.align_stage2a_posteriors(
        stage2a_posteriors, order
    )
    preload_fn = arrow_models.resolve_facade_hook(
        "preload_selection_audio_for_song",
        selection_audio.preload_selection_audio_for_song,
    )
    loaded = (
        preloaded_audio
        if preloaded_audio is not None
        else preload_fn(
            audio_path,
            arrow_model,
            use_mert_cache=use_mert_cache,
        )
    )
    if loaded.sel_ens is not None:
        assert loaded.song_audio_map is not None
        return selection_decode.predict_selection_ensemble_arrow_codes_for_onsets(
            onset_arr,
            ensemble=loaded.sel_ens,
            audio_path=audio_path,
            bpm=bpm,
            beat_grid=beat_grid,
            difficulty=difficulty,
            meter=meter,
            target_density=target_density,
            song_audio_map=loaded.song_audio_map,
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
            hold_chain_penalty=selection_hold_chain_penalty,
            streak_penalty=selection_streak_penalty,
            s1_hold_start_probs=aligned_hp,
            s1_hold_end_probs=aligned_he,
            s1_jump_probs=aligned_jp,
            s1_slot_probs=aligned_sp,
            stage2a_posteriors=aligned_s2a,
            s2a_logodds_beta=selection_kind_planner_logodds_beta,
            s2a_kind_pool_weight=selection_kind_planner_pool_weight,
            s2a_kind_pool_mode=eff_pool_mode,
            extreme_twist_penalty=eff_twist_pen,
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
            selection_weight_int8=selection_weight_int8,
            hold_lookahead=selection_hold_lookahead,
            mbr_beam=selection_mbr_beam,
            mbr_mode=selection_mbr_mode,
            hold_lookahead_margin=selection_hold_lookahead_margin,
            hold_lookahead_top_m=selection_hold_lookahead_top_m,
            diverse_hold_states=bool(selection_hold_lookahead_diverse_hold_states),
            beam_note_kind_temperature=selection_hold_lookahead_beam_t_nk,
            trigger_kinds=bool(selection_hold_lookahead_trigger_kinds),
            diverse_kinds=bool(selection_hold_lookahead_diverse_kinds),
            biomech_weight=float(selection_hold_lookahead_biomech_w),
            beam_motif_alpha=float(selection_hold_lookahead_motif_alpha),
            chroma=getattr(loaded, "chroma", None),
            seed=seed,
        )
    assert loaded.sel_pair is not None
    return selection_decode.predict_selection_arrow_codes_for_onsets(
        onset_arr,
        selection_model=loaded.sel_pair[0],
        selection_exp=loaded.sel_pair[1],
        audio_path=audio_path,
        bpm=bpm,
        beat_grid=beat_grid,
        difficulty=difficulty,
        meter=meter,
        target_density=target_density,
        song_audio=loaded.song_audio,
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
        hold_chain_penalty=selection_hold_chain_penalty,
        streak_penalty=selection_streak_penalty,
        hold_dur_decode_weight=selection_hold_dur_decode_weight,
        s1_hold_start_probs=aligned_hp,
        s1_hold_end_probs=aligned_he,
        s1_jump_probs=aligned_jp,
        s1_slot_probs=aligned_sp,
        stage2a_posteriors=aligned_s2a,
        s2a_logodds_beta=selection_kind_planner_logodds_beta,
        s2a_kind_pool_weight=selection_kind_planner_pool_weight,
        s2a_kind_pool_mode=eff_pool_mode,
        extreme_twist_penalty=eff_twist_pen,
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
        selection_weight_int8=selection_weight_int8,
        hold_lookahead=selection_hold_lookahead,
        mbr_beam=selection_mbr_beam,
        mbr_mode=selection_mbr_mode,
        hold_lookahead_margin=selection_hold_lookahead_margin,
        diverse_hold_states=bool(selection_hold_lookahead_diverse_hold_states),
        beam_note_kind_temperature=selection_hold_lookahead_beam_t_nk,
        trigger_kinds=bool(selection_hold_lookahead_trigger_kinds),
        diverse_kinds=bool(selection_hold_lookahead_diverse_kinds),
        biomech_weight=float(selection_hold_lookahead_biomech_w),
        beam_motif_alpha=float(selection_hold_lookahead_motif_alpha),
        chroma=getattr(loaded, "chroma", None),
        seed=seed,
    )


def decode_pack_solo_chunks(
    *,
    loaded: selection_audio.PreloadedSelectionAudio,
    norm_specs: list[tuple[np.ndarray, str, int, float]],
    non_empty_indices: list[int],
    resolved_bands: list[str],
    resolved_per_chart: list[dict[str, Any] | None] | None,
    cal_s1_holds: list[np.ndarray | None],
    norm_s1_hold_ends: list[np.ndarray | None],
    norm_s1_slots: list[np.ndarray | None],
    norm_s1_jumps: list[np.ndarray | None] | None = None,
    norm_s2a_posteriors: list[np.ndarray | None] | None = None,
    stems48_44k_list: collections.abc.Sequence[np.ndarray | None] | None = None,
    disallow_sibling_stems48_list: collections.abc.Sequence[bool] | None = None,
    audio_path: str,
    audio_paths: collections.abc.Sequence[str] | None,
    preloaded_audios: collections.abc.Sequence[selection_audio.PreloadedSelectionAudio]
    | None,
    bpm_per_idx: list[int],
    grid_per_idx: list[beat_tracking.BeatGrid | None],
    seed_per_idx: list[int],
    eff_chunk_size: int,
    results: list[tuple[np.ndarray, np.ndarray]],
    selection_precision: str | None,
    compile_selection_step: bool | None,
    compile_step_inductor: bool = False,
    selection_greedy: bool,
    selection_temperature: float,
    selection_top_p: float,
    selection_kind_preserving_top_p: bool,
    selection_hold_bias: float,
    selection_rep_penalty: float,
    selection_crossover_penalty: float,
    selection_crossover_deadband: float,
    selection_doublestep_penalty: float,
    selection_hold_chain_penalty: float,
    selection_streak_penalty: float,
    selection_hold_dur_decode_weight: float,
    selection_s1_hold_prior_alpha: float,
    selection_s1_hold_prior_center: float,
    default_jump_guard: str,
    s1_hold_end_alpha: float,
    s1_hold_end_center: float,
    selection_s1_jump_prior_alpha: float = sampling.DEFAULT_S1_JUMP_PRIOR_ALPHA,
    selection_s1_jump_prior_center: float = sampling.DEFAULT_S1_JUMP_PRIOR_CENTER,
    selection_kind_planner_logodds_beta: float = sampling.DEFAULT_S2A_LOGODDS_BETA,
    selection_kind_planner_pool_weight: float = sampling.DEFAULT_S2A_POOL_WEIGHT,
    selection_kind_planner_pool_mode: str = kind_planner_runtime.DEFAULT_S2A_POOL_MODE,
    selection_extreme_twist_penalty: float = kind_planner_runtime.DEFAULT_EXTREME_TWIST_PENALTY,
    selection_s1_hold_rate_control: float,
    selection_s1_hold_rc_gate: float,
    selection_rate_control: bool,
    selection_note_kind_temperature: float,
    selection_motif_alpha: float = 0.0,
    selection_weight_int8: bool,
    h_la: int,
    k_la: int,
    mode_la: str,
    margin_la: float,
    diverse_hold_states_la: bool = False,
    beam_config: hold_lookahead_biomech.LookaheadBeamConfig | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Decode solo Stage-2 model packs in length/override groups."""
    assert loaded.sel_pair is not None
    sel_model, sel_exp = loaded.sel_pair
    sel_dev = arrow_models.model_device(sel_model)
    eff_precision, eff_compile = (
        selection_decode.resolve_selection_precision_and_compile(
            sel_dev, selection_precision, compile_selection_step
        )
    )

    # Route multi-arm sweeps (distinct per-chart overrides) AND CUDA compiled
    # solo models (with forward_step) through
    # generate_charts_ensemble_autoregressive_batched so solo presets (e.g.
    # `fast`) get StaticMemberStepRunner CUDAGraph+Inductor acceleration
    # whenever hold_dur_decode_weight is disabled.
    has_distinct_ovrs = (
        resolved_per_chart is not None
        and len(
            {
                tuple(sorted((resolved_per_chart[i] or {}).items()))
                for i in non_empty_indices
            }
        )
        > 1
    )
    use_compiled_cuda_solo = (
        sel_dev.type == "cuda"
        and bool(eff_compile)
        and hasattr(sel_model, "forward_step")
    )
    any_hold_dur_w = float(selection_hold_dur_decode_weight) != 0.0 or (
        resolved_per_chart is not None
        and any(
            float((resolved_per_chart[i] or {}).get("hold_dur_decode_weight", 0.0))
            != 0.0
            for i in non_empty_indices
        )
    )
    outer_logp = sampling.get_active_pack_logp_collector()
    if outer_logp is not None:
        outer_logp.clear()
        outer_logp.extend([None] * len(norm_specs))
    chart_obj_cache: dict[tuple[Any, ...], Any] = {}

    def _build_cached_solo_chart(orig_idx: int, motif_alpha: float) -> Any:
        item_audio_path = (
            audio_paths[orig_idx] if audio_paths is not None else audio_path
        )
        item_loaded = (
            preloaded_audios[orig_idx] if preloaded_audios is not None else loaded
        )
        song_aud = item_loaded.song_audio
        chroma_arr = getattr(item_loaded, "chroma", None)
        hp_arr = cal_s1_holds[orig_idx]
        he_arr = norm_s1_hold_ends[orig_idx]
        jp_arr = norm_s1_jumps[orig_idx] if norm_s1_jumps is not None else None
        sp_arr = norm_s1_slots[orig_idx]
        post_arr = (
            norm_s2a_posteriors[orig_idx] if norm_s2a_posteriors is not None else None
        )
        stems_arr = stems48_44k_list[orig_idx] if stems48_44k_list is not None else None
        dis_sib = (
            bool(disallow_sibling_stems48_list[orig_idx])
            if disallow_sibling_stems48_list is not None
            else False
        )
        ckey = (
            norm_specs[orig_idx][0].tobytes(),
            item_audio_path,
            int(bpm_per_idx[orig_idx]),
            id(grid_per_idx[orig_idx]),
            str(norm_specs[orig_idx][1]),
            int(norm_specs[orig_idx][2]),
            round(float(norm_specs[orig_idx][3]), 6),
            id(song_aud) if song_aud is not None else 0,
            id(hp_arr) if hp_arr is not None else 0,
            id(he_arr) if he_arr is not None else 0,
            id(jp_arr) if jp_arr is not None else 0,
            id(sp_arr) if sp_arr is not None else 0,
            id(post_arr) if post_arr is not None else 0,
            id(stems_arr) if stems_arr is not None else 0,
            dis_sib,
            id(chroma_arr) if chroma_arr is not None else 0,
            round(float(motif_alpha), 6),
        )
        ch = chart_obj_cache.get(ckey)
        if ch is None:
            ch = selection_audio.build_selection_chart_for_onsets(
                norm_specs[orig_idx][0],
                audio_path=item_audio_path,
                bpm=bpm_per_idx[orig_idx],
                beat_grid=grid_per_idx[orig_idx],
                difficulty=norm_specs[orig_idx][1],
                meter=norm_specs[orig_idx][2],
                target_density=norm_specs[orig_idx][3],
                song_audio=song_aud,
                s1_hold_start_probs=hp_arr,
                s1_hold_end_probs=he_arr,
                s1_jump_probs=jp_arr,
                motif_prior_alpha=float(motif_alpha),
                stems48_44k=stems_arr,
                disallow_sibling_stems48=dis_sib,
                chroma=chroma_arr,
            )
            ch.s1_slot_probs = sp_arr
            if post_arr is not None:
                ch.stage2a_posteriors = post_arr
            chart_obj_cache[ckey] = ch
        return ch

    if (
        (has_distinct_ovrs and resolved_per_chart is not None) or use_compiled_cuda_solo
    ) and not any_hold_dur_w:
        band_groups: dict[str, list[int]] = {}
        for orig_idx in non_empty_indices:
            band_groups.setdefault(resolved_bands[orig_idx], []).append(orig_idx)
        for band_mode, group_indices in band_groups.items():
            with sampling.rate_control_bands_scope(band_mode):
                group_lengths = [int(norm_specs[i][0].size) for i in group_indices]
                chunk_ranges = order_chunks_for_warm_graph_reuse(
                    ensemble_prepare.plan_bucket_aligned_chunks(
                        group_lengths, eff_chunk_size
                    ),
                    group_lengths,
                    enabled=bool(use_compiled_cuda_solo),
                )
                for start, end in chunk_ranges:
                    chunk_indices = group_indices[start:end]
                    charts = [
                        _build_cached_solo_chart(
                            orig_idx,
                            float(
                                (
                                    (resolved_per_chart[orig_idx] or {})
                                    if resolved_per_chart is not None
                                    else {}
                                ).get("motif_prior_alpha", selection_motif_alpha)
                            ),
                        )
                        for orig_idx in chunk_indices
                    ]
                    opt_kw = kind_planner_runtime.optional_stage2_kwargs(
                        selection_eval.generate_charts_ensemble_autoregressive_batched,
                        s2a_kind_pool_mode=selection_kind_planner_pool_mode,
                        extreme_twist_penalty=selection_extreme_twist_penalty,
                    )
                    chunk_logps_c: list[sampling.CandidateLogpStats | None] | None = (
                        None
                    )
                    with (
                        sampling.step_logp_collector_scope()
                        if outer_logp is not None
                        else contextlib.nullcontext()
                    ) as _lp_buf_c:
                        codes_list = selection_eval.generate_charts_ensemble_autoregressive_batched(
                            [(sel_model, sel_exp)],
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
                            hold_chain_penalty=selection_hold_chain_penalty,
                            streak_penalty=selection_streak_penalty,
                            s1_hold_prior_alpha=selection_s1_hold_prior_alpha,
                            s1_hold_prior_center=selection_s1_hold_prior_center,
                            s1_hold_prior_jump_guard=default_jump_guard,
                            s1_hold_end_alpha=s1_hold_end_alpha,
                            s1_hold_end_center=s1_hold_end_center,
                            s1_jump_prior_alpha=selection_s1_jump_prior_alpha,
                            s1_jump_prior_center=selection_s1_jump_prior_center,
                            s2a_logodds_beta=selection_kind_planner_logodds_beta,
                            s2a_kind_pool_weight=selection_kind_planner_pool_weight,
                            s1_hold_rate_control=selection_s1_hold_rate_control,
                            s1_hold_rc_gate=selection_s1_hold_rc_gate,
                            note_kind_rate_control=selection_rate_control,
                            note_kind_temperature=selection_note_kind_temperature,
                            precision=eff_precision,
                            compile_step=eff_compile,
                            compile_step_inductor=compile_step_inductor,
                            weight_int8=selection_weight_int8,
                            hold_lookahead=h_la,
                            mbr_beam=k_la,
                            mbr_use_marginal=(mode_la == "mbr"),
                            hold_lookahead_margin=margin_la,
                            diverse_hold_states=diverse_hold_states_la,
                            beam_config=beam_config,
                            seeds=[
                                seed_per_idx[orig_idx] for orig_idx in chunk_indices
                            ],
                            per_chart_decoding=(
                                [
                                    resolved_per_chart[orig_idx]
                                    for orig_idx in chunk_indices
                                ]
                                if resolved_per_chart is not None
                                else None
                            ),
                            **opt_kw,
                        )
                        chunk_logps_c = _lp_buf_c
                    for k, orig_idx in enumerate(chunk_indices):
                        results[orig_idx] = selection_audio.filter_nonzero_arrow_codes(
                            charts[k].times_sec, codes_list[k]
                        )
                        if (
                            outer_logp is not None
                            and chunk_logps_c is not None
                            and k < len(chunk_logps_c)
                            and chunk_logps_c[k] is not None
                            and orig_idx < len(outer_logp)
                        ):
                            outer_logp[orig_idx] = chunk_logps_c[k]
        return results

    group_map: dict[tuple[str, tuple[tuple[str, Any], ...]], list[int]] = {}
    for orig_idx in non_empty_indices:
        rd = resolved_per_chart[orig_idx] if resolved_per_chart is not None else None
        gkey = (resolved_bands[orig_idx], tuple(sorted((rd or {}).items())))
        group_map.setdefault(gkey, []).append(orig_idx)
    for (band_mode, ovr_items), group_indices in group_map.items():
        ovr = dict(ovr_items)
        sjd_ctx = (
            sampling.stream_jump_damping_scope(float(ovr["stream_jump_damping"]))
            if "stream_jump_damping" in ovr
            else contextlib.nullcontext()
        )
        ft_cur = sampling.get_active_fast_transition_guard()
        has_ft_ovr = (
            "fast_jack_penalty" in ovr
            or "fast_jump_overlap_penalty" in ovr
            or "fast_jack_max_ms" in ovr
        )
        ft_ctx = (
            sampling.fast_transition_guard_scope(
                fast_jack_penalty=ovr.get(
                    "fast_jack_penalty", ft_cur.fast_jack_penalty
                ),
                fast_jump_overlap_penalty=ovr.get(
                    "fast_jump_overlap_penalty", ft_cur.fast_jump_overlap_penalty
                ),
                max_dt_sec=(
                    sampling.validate_fast_jack_max_ms(ovr["fast_jack_max_ms"])
                    / sampling.fourgram_guard.MS_PER_SEC
                    if "fast_jack_max_ms" in ovr
                    else ft_cur.max_dt_sec
                ),
            )
            if has_ft_ovr
            else contextlib.nullcontext()
        )
        fg_ctx = (
            sampling.fourgram_rep_guard_scope(
                penalty=float(ovr["fourgram_rep_penalty"])
            )
            if "fourgram_rep_penalty" in ovr
            else contextlib.nullcontext()
        )
        tg_cur = sampling.get_active_trill_guard()
        trill_ctx = (
            sampling.trill_guard_scope(
                penalty=float(ovr["trill_penalty"]),
                min_run=tg_cur.min_run,
                max_penalty=tg_cur.max_penalty,
            )
            if "trill_penalty" in ovr
            else contextlib.nullcontext()
        )
        cg_cur = sampling.get_active_cycle_guard()
        cycle_ctx = (
            sampling.cycle_guard_scope(
                penalty=float(ovr["cycle_penalty"]),
                min_period=cg_cur.min_period,
                max_period=cg_cur.max_period,
                min_run=cg_cur.min_run,
                min_extra=cg_cur.min_extra,
                max_penalty=cg_cur.max_penalty,
            )
            if "cycle_penalty" in ovr
            else contextlib.nullcontext()
        )
        s2a_jmp_ctx = (
            sampling.s2a_jump_logodds_scope(float(ovr["s2a_jump_logodds_beta"]))
            if "s2a_jump_logodds_beta" in ovr
            else contextlib.nullcontext()
        )
        dr_ovr = sampling.resolve_row_drum_repeat_override(ovr)
        dr_cur = sampling.get_active_drum_repeat_guard()
        drum_rep_ctx = (
            sampling.drum_repeat_guard_scope(
                enabled=dr_ovr[0],
                streak_soft_start=dr_cur.streak_soft_start,
                streak_hard_cap=dr_cur.streak_hard_cap,
                jack_bonus=dr_ovr[1],
                min_cos_raw=dr_cur.min_cos_raw,
                min_energy_z=dr_cur.min_energy_z,
                min_sim_ema=dr_cur.min_sim_ema,
                min_dt_sec=dr_cur.min_dt_sec,
                max_dt_sec=dr_cur.max_dt_sec,
            )
            if dr_ovr is not None
            else contextlib.nullcontext()
        )
        with (
            sampling.rate_control_bands_scope(band_mode),
            sjd_ctx,
            ft_ctx,
            fg_ctx,
            trill_ctx,
            cycle_ctx,
            s2a_jmp_ctx,
            drum_rep_ctx,
        ):
            for start in range(0, len(group_indices), eff_chunk_size):
                chunk_indices = group_indices[start : start + eff_chunk_size]
                charts = [
                    _build_cached_solo_chart(
                        orig_idx,
                        float(ovr.get("motif_prior_alpha", selection_motif_alpha)),
                    )
                    for orig_idx in chunk_indices
                ]
                ovr_h = int(ovr.get("hold_lookahead", h_la))
                ovr_k = int(ovr.get("mbr_beam", k_la))
                ovr_mbr = bool(ovr.get("mbr_use_marginal", mode_la == "mbr"))
                ovr_margin = float(ovr.get("hold_lookahead_margin", margin_la))
                ovr_diverse = bool(
                    ovr.get("diverse_hold_states", diverse_hold_states_la)
                )
                chunk_logps: list[sampling.CandidateLogpStats | None] | None = None
                with (
                    sampling.step_logp_collector_scope()
                    if outer_logp is not None
                    else contextlib.nullcontext()
                ) as _lp_buf:
                    if ovr_h > 0 and ovr_k > 1:
                        ovr_beam_cfg = hold_lookahead_biomech.resolve_row_beam_config(
                            ovr, beam_config
                        )
                        eff_ovr_beam_cfg = (
                            None
                            if hold_lookahead_biomech.is_default_beam_config(
                                ovr_beam_cfg
                            )
                            else ovr_beam_cfg
                        )
                        opt_kw = kind_planner_runtime.optional_stage2_kwargs(
                            selection_eval.generate_charts_ensemble_autoregressive_batched,
                            s2a_kind_pool_mode=str(
                                ovr.get(
                                    "s2a_kind_pool_mode",
                                    selection_kind_planner_pool_mode,
                                )
                            ),
                            extreme_twist_penalty=float(
                                ovr.get(
                                    "extreme_twist_penalty",
                                    selection_extreme_twist_penalty,
                                )
                            ),
                        )
                        codes_list = selection_eval.generate_charts_ensemble_autoregressive_batched(
                            [(sel_model, sel_exp)],
                            [[ch] for ch in charts],
                            [1.0],
                            blend_mode="logits",
                            device=sel_dev,
                            greedy=bool(ovr.get("greedy", selection_greedy)),
                            temperature=float(
                                ovr.get("temperature", selection_temperature)
                            ),
                            top_p=float(ovr.get("top_p", selection_top_p)),
                            kind_preserving_top_p=bool(
                                ovr.get(
                                    "kind_preserving_top_p",
                                    selection_kind_preserving_top_p,
                                )
                            ),
                            hold_start_bias=float(
                                ovr.get("hold_start_bias", selection_hold_bias)
                            ),
                            enforce_validity=True,
                            repetition_penalty_base=float(
                                ovr.get(
                                    "repetition_penalty_base", selection_rep_penalty
                                )
                            ),
                            crossover_penalty=float(
                                ovr.get(
                                    "crossover_penalty", selection_crossover_penalty
                                )
                            ),
                            crossover_deadband=float(
                                ovr.get(
                                    "crossover_deadband",
                                    selection_crossover_deadband,
                                )
                            ),
                            doublestep_penalty=float(
                                ovr.get(
                                    "doublestep_penalty",
                                    selection_doublestep_penalty,
                                )
                            ),
                            hold_chain_penalty=float(
                                ovr.get(
                                    "hold_chain_penalty",
                                    selection_hold_chain_penalty,
                                )
                            ),
                            streak_penalty=float(
                                ovr.get("streak_penalty", selection_streak_penalty)
                            ),
                            s1_hold_prior_alpha=float(
                                ovr.get(
                                    "s1_hold_prior_alpha",
                                    selection_s1_hold_prior_alpha,
                                )
                            ),
                            s1_hold_prior_center=float(
                                ovr.get(
                                    "s1_hold_prior_center",
                                    selection_s1_hold_prior_center,
                                )
                            ),
                            s1_hold_prior_jump_guard=str(
                                ovr.get(
                                    "s1_hold_prior_jump_guard",
                                    default_jump_guard,
                                )
                            ),
                            s1_hold_end_alpha=float(
                                ovr.get("s1_hold_end_alpha", s1_hold_end_alpha)
                            ),
                            s1_hold_end_center=float(
                                ovr.get("s1_hold_end_center", s1_hold_end_center)
                            ),
                            s1_jump_prior_alpha=float(
                                ovr.get(
                                    "s1_jump_prior_alpha",
                                    selection_s1_jump_prior_alpha,
                                )
                            ),
                            s1_jump_prior_center=float(
                                ovr.get(
                                    "s1_jump_prior_center",
                                    selection_s1_jump_prior_center,
                                )
                            ),
                            s2a_logodds_beta=float(
                                ovr.get(
                                    "s2a_logodds_beta",
                                    selection_kind_planner_logodds_beta,
                                )
                            ),
                            s2a_kind_pool_weight=float(
                                ovr.get(
                                    "s2a_kind_pool_weight",
                                    selection_kind_planner_pool_weight,
                                )
                            ),
                            s1_hold_rate_control=float(
                                ovr.get(
                                    "s1_hold_rate_control",
                                    selection_s1_hold_rate_control,
                                )
                            ),
                            s1_hold_rc_gate=float(
                                ovr.get(
                                    "s1_hold_rc_gate",
                                    selection_s1_hold_rc_gate,
                                )
                            ),
                            note_kind_rate_control=bool(
                                ovr.get(
                                    "note_kind_rate_control", selection_rate_control
                                )
                            ),
                            note_kind_temperature=float(
                                ovr.get(
                                    "note_kind_temperature",
                                    selection_note_kind_temperature,
                                )
                            ),
                            precision=eff_precision,
                            compile_step=False,
                            weight_int8=selection_weight_int8,
                            hold_lookahead=ovr_h,
                            mbr_beam=ovr_k,
                            mbr_use_marginal=ovr_mbr,
                            hold_lookahead_margin=ovr_margin,
                            diverse_hold_states=ovr_diverse,
                            beam_config=eff_ovr_beam_cfg,
                            seeds=[
                                seed_per_idx[orig_idx] for orig_idx in chunk_indices
                            ],
                            **opt_kw,
                        )
                    else:
                        opt_kw = kind_planner_runtime.optional_stage2_kwargs(
                            selection_eval.generate_charts_autoregressive_batched,
                            s2a_kind_pool_mode=str(
                                ovr.get(
                                    "s2a_kind_pool_mode",
                                    selection_kind_planner_pool_mode,
                                )
                            ),
                            extreme_twist_penalty=float(
                                ovr.get(
                                    "extreme_twist_penalty",
                                    selection_extreme_twist_penalty,
                                )
                            ),
                        )
                        codes_list = (
                            selection_eval.generate_charts_autoregressive_batched(
                                sel_model,
                                charts,
                                sel_exp,
                                device=sel_dev,
                                batch_size=len(charts),
                                greedy=bool(ovr.get("greedy", selection_greedy)),
                                temperature=float(
                                    ovr.get("temperature", selection_temperature)
                                ),
                                top_p=float(ovr.get("top_p", selection_top_p)),
                                kind_preserving_top_p=bool(
                                    ovr.get(
                                        "kind_preserving_top_p",
                                        selection_kind_preserving_top_p,
                                    )
                                ),
                                hold_start_bias=float(
                                    ovr.get("hold_start_bias", selection_hold_bias)
                                ),
                                enforce_validity=True,
                                repetition_penalty_base=float(
                                    ovr.get(
                                        "repetition_penalty_base", selection_rep_penalty
                                    )
                                ),
                                crossover_penalty=float(
                                    ovr.get(
                                        "crossover_penalty", selection_crossover_penalty
                                    )
                                ),
                                crossover_deadband=float(
                                    ovr.get(
                                        "crossover_deadband",
                                        selection_crossover_deadband,
                                    )
                                ),
                                doublestep_penalty=float(
                                    ovr.get(
                                        "doublestep_penalty",
                                        selection_doublestep_penalty,
                                    )
                                ),
                                hold_chain_penalty=float(
                                    ovr.get(
                                        "hold_chain_penalty",
                                        selection_hold_chain_penalty,
                                    )
                                ),
                                streak_penalty=float(
                                    ovr.get("streak_penalty", selection_streak_penalty)
                                ),
                                hold_dur_decode_weight=float(
                                    ovr.get(
                                        "hold_dur_decode_weight",
                                        selection_hold_dur_decode_weight,
                                    )
                                ),
                                s1_hold_prior_alpha=float(
                                    ovr.get(
                                        "s1_hold_prior_alpha",
                                        selection_s1_hold_prior_alpha,
                                    )
                                ),
                                s1_hold_prior_center=float(
                                    ovr.get(
                                        "s1_hold_prior_center",
                                        selection_s1_hold_prior_center,
                                    )
                                ),
                                s1_hold_prior_jump_guard=str(
                                    ovr.get(
                                        "s1_hold_prior_jump_guard",
                                        default_jump_guard,
                                    )
                                ),
                                s1_hold_end_alpha=float(
                                    ovr.get("s1_hold_end_alpha", s1_hold_end_alpha)
                                ),
                                s1_hold_end_center=float(
                                    ovr.get("s1_hold_end_center", s1_hold_end_center)
                                ),
                                s1_jump_prior_alpha=float(
                                    ovr.get(
                                        "s1_jump_prior_alpha",
                                        selection_s1_jump_prior_alpha,
                                    )
                                ),
                                s1_jump_prior_center=float(
                                    ovr.get(
                                        "s1_jump_prior_center",
                                        selection_s1_jump_prior_center,
                                    )
                                ),
                                s2a_logodds_beta=float(
                                    ovr.get(
                                        "s2a_logodds_beta",
                                        selection_kind_planner_logodds_beta,
                                    )
                                ),
                                s2a_kind_pool_weight=float(
                                    ovr.get(
                                        "s2a_kind_pool_weight",
                                        selection_kind_planner_pool_weight,
                                    )
                                ),
                                s1_hold_rate_control=float(
                                    ovr.get(
                                        "s1_hold_rate_control",
                                        selection_s1_hold_rate_control,
                                    )
                                ),
                                s1_hold_rc_gate=float(
                                    ovr.get(
                                        "s1_hold_rc_gate",
                                        selection_s1_hold_rc_gate,
                                    )
                                ),
                                note_kind_rate_control=bool(
                                    ovr.get(
                                        "note_kind_rate_control", selection_rate_control
                                    )
                                ),
                                note_kind_temperature=float(
                                    ovr.get(
                                        "note_kind_temperature",
                                        selection_note_kind_temperature,
                                    )
                                ),
                                precision=eff_precision,
                                weight_int8=selection_weight_int8,
                                seeds=[
                                    seed_per_idx[orig_idx] for orig_idx in chunk_indices
                                ],
                                **opt_kw,
                            )
                        )
                    chunk_logps = _lp_buf
                for k, orig_idx in enumerate(chunk_indices):
                    results[orig_idx] = selection_audio.filter_nonzero_arrow_codes(
                        charts[k].times_sec, codes_list[k]
                    )
                    if (
                        outer_logp is not None
                        and chunk_logps is not None
                        and k < len(chunk_logps)
                        and chunk_logps[k] is not None
                        and orig_idx < len(outer_logp)
                    ):
                        outer_logp[orig_idx] = chunk_logps[k]
    return results


__all__ = [
    "align_chart_prob_array",
    "align_optional_prob_sequence",
    "decode_arrows_for_onsets",
    "decode_pack_solo_chunks",
]
