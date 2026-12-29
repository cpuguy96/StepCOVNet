"""Phase-1 grid/onset resolution, device management, and Phase-2 batch packing helpers."""

from __future__ import annotations

import collections.abc
import concurrent.futures
import contextlib
import pathlib
import time
from typing import Any

import numpy as np
import torch

from stepcovnet import beat_tracking, runtime
from stepcovnet.beat_tracking import onset_envelope
from stepcovnet.e2e_eval import stage1_cache, stage2_packing, types
from stepcovnet.e2e_eval import watchdog as watchdog_mod
from stepcovnet.stage1 import inference as onset_models
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage1.inference import ensemble as stage1_ensemble
from stepcovnet.stage1.inference import member_cache as stage1_member_cache
from stepcovnet.stage2 import kind_planner
from stepcovnet.stage2.evaluation import static_runners


def resolve_grid_for_mode(
    song: types.E2eSongGroup,
    *,
    mode: str,
    decoding: types.E2eDecodingConfig,
    cache: stage1_cache.E2eStage1Cache,
    device: Any,
) -> beat_tracking.BeatGrid:
    """Return the BeatGrid for ``song`` in ``mode``, consulting ``cache`` for raw audio."""
    if mode in (types.MODE_ORACLE_GRID, types.MODE_ORACLE_ONSETS):
        return song.oracle_grid
    cached = cache.load_grid(
        song_key=song.song_key,
        beat_mode=mode,
        beat_tracker=decoding.beat_tracker,
        snap_beats=decoding.snap_beats,
    )
    if cached is not None:
        return cached
    grid = beat_tracking.estimate_beats(
        song.audio_path,
        tracker=decoding.beat_tracker,
        device=device,
        snap_to_onsets=decoding.snap_beats,
    )
    cache.save_grid(
        grid,
        song_key=song.song_key,
        beat_mode=mode,
        beat_tracker=decoding.beat_tracker,
        snap_beats=decoding.snap_beats,
    )
    return grid


def resolve_grid_target_density(
    chart_target_density: float,
    *,
    oracle_grid: beat_tracking.BeatGrid,
    active_grid: beat_tracking.BeatGrid,
) -> float:
    """Scale oracle steps-per-beat when ``active_grid`` sits in another tempo octave."""
    base_density = float(chart_target_density)
    ora_bt = np.asarray(oracle_grid.beat_times, dtype=np.float64).reshape(-1)
    act_bt = np.asarray(active_grid.beat_times, dtype=np.float64).reshape(-1)
    if ora_bt.size < 2 or act_bt.size < 2:
        return base_density
    ora_ibi = float(np.median(np.diff(ora_bt)))
    act_ibi = float(np.median(np.diff(act_bt)))
    if not (ora_ibi > 1e-4 and act_ibi > 1e-4):
        return base_density
    ratio = act_ibi / ora_ibi
    if abs(ratio - 1.0) <= 0.15:
        return base_density
    return float(np.clip(base_density * ratio, 0.05, 4.0))


def append_s1_pack_kwargs(
    pack_kw: dict[str, Any],
    decoding: types.E2eDecodingConfig,
    *,
    include_subslot_offset: bool = True,
    beat_hmm_params: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> None:
    """Populate non-default Stage-1 onset decoding kwargs for ``predict_itgpt_pack_from_audio``."""
    if include_subslot_offset and float(decoding.subslot_offset_scale) > 0.0:
        pack_kw["subslot_offset_scale"] = float(decoding.subslot_offset_scale)
    if bool(decoding.s1_bar_phase_tta):
        pack_kw["s1_bar_phase_tta"] = True
    if int(decoding.s1_intro_preroll_beats) > 0:
        pack_kw["s1_intro_preroll_beats"] = int(decoding.s1_intro_preroll_beats)
    if decoding.s1_intro_threshold is not None:
        pack_kw["s1_intro_threshold"] = float(decoding.s1_intro_threshold)
    if float(decoding.s1_beat_vocab_blend_weight) > 0.0:
        pack_kw["s1_beat_vocab_blend_weight"] = float(
            decoding.s1_beat_vocab_blend_weight
        )
    if float(decoding.s1_beat_hmm_alpha) > 0.0:
        pack_kw["s1_beat_hmm_alpha"] = float(decoding.s1_beat_hmm_alpha)
        if beat_hmm_params is not None:
            pack_kw["beat_hmm_params"] = beat_hmm_params
    if float(decoding.s1_beat_card_weight) > 0.0:
        pack_kw["s1_beat_card_weight"] = float(decoding.s1_beat_card_weight)
    if float(decoding.s1_density_clamp_band) > 0.0:
        pack_kw["s1_density_clamp_band"] = float(decoding.s1_density_clamp_band)
        pack_kw["s1_density_clamp_max_shift"] = float(
            decoding.s1_density_clamp_max_shift
        )
    if float(decoding.s1_gap4_nms_prob_cap) > 0.0:
        pack_kw["s1_gap4_nms_prob_cap"] = float(decoding.s1_gap4_nms_prob_cap)
    if float(decoding.s1_phrase_consistency_alpha) > 0.0:
        pack_kw["s1_phrase_consistency_alpha"] = float(
            decoding.s1_phrase_consistency_alpha
        )
        pack_kw["s1_phrase_consistency_sim_threshold"] = float(
            decoding.s1_phrase_consistency_sim_threshold
        )
    if decoding.s1_quiet_rel_db is not None:
        pack_kw["s1_quiet_rel_db"] = float(decoding.s1_quiet_rel_db)
        pack_kw["s1_quiet_window_sec"] = float(decoding.s1_quiet_window_sec)


def resolve_song_onsets_for_mode(
    song: types.E2eSongGroup,
    *,
    mode: str,
    grid: beat_tracking.BeatGrid,
    onset_model: Any,
    decoding: types.E2eDecodingConfig,
    cache: stage1_cache.E2eStage1Cache,
    device: Any,
    out_hold_probs: list[np.ndarray | None] | None = None,
    out_hold_end_probs: list[np.ndarray | None] | None = None,
    out_jump_probs: list[np.ndarray | None] | None = None,
    out_slot_prob_grids: list[np.ndarray | None] | None = None,
    beat_hmm_params: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> list[np.ndarray]:
    """Resolve Stage-1 onsets (and optional hold/jump/grid probs) for all charts of ``song``."""
    want_holds = (
        out_hold_probs is not None
        and (
            float(decoding.selection_s1_hold_prior_alpha) != 0.0
            or float(decoding.selection_s1_hold_rate_control) > 0.0
            or float(decoding.selection_s1_hold_rc_gate) > 0.0
        )
        and stage1_inference.onset_model_supports_hold_probs(onset_model)
    )
    want_hold_ends = (
        out_hold_end_probs is not None
        and float(decoding.s1_hold_end_alpha) != 0.0
        and stage1_inference.onset_model_supports_hold_end_probs(onset_model)
    )
    want_jumps = (
        out_jump_probs is not None
        and float(decoding.selection_s1_jump_prior_alpha) != 0.0
        and stage1_inference.onset_model_supports_jump_probs(onset_model)
    )
    want_slot_grids = (
        out_slot_prob_grids is not None
        and mode != types.MODE_ORACLE_ONSETS
        and float(decoding.joint_rerank_lambda) > 0.0
    )
    if mode == types.MODE_ORACLE_ONSETS:
        if out_slot_prob_grids is not None:
            out_slot_prob_grids.clear()
            out_slot_prob_grids.extend([None] * len(song.charts))
        gt_onsets = [chart.gt_times_sec for chart in song.charts]
        if not want_holds and not want_hold_ends and not want_jumps:
            if out_hold_probs is not None:
                out_hold_probs.clear()
                out_hold_probs.extend([None] * len(song.charts))
            if out_hold_end_probs is not None:
                out_hold_end_probs.clear()
                out_hold_end_probs.extend([None] * len(song.charts))
            if out_jump_probs is not None:
                out_jump_probs.clear()
                out_jump_probs.extend([None] * len(song.charts))
            return gt_onsets
        resolved_holds: list[np.ndarray | None] = []
        resolved_hold_ends: list[np.ndarray | None] = []
        resolved_jumps: list[np.ndarray | None] = []
        missed_indices: list[int] = []
        missed_presets: list[stage1_inference.DifficultyPreset] = []
        eff_densities: list[float] = []
        query_times_by_key: dict[str, np.ndarray] = {}
        for idx, chart in enumerate(song.charts):
            eff_td = resolve_grid_target_density(
                chart.target_density,
                oracle_grid=song.oracle_grid,
                active_grid=grid,
            )
            eff_densities.append(eff_td)
            cached_hp: np.ndarray | None = None
            hp_ok = not want_holds
            if want_holds:
                cached_hp = cache.load_hold_probs(
                    song_key=song.song_key,
                    difficulty=chart.difficulty,
                    meter=chart.meter,
                    target_density=eff_td,
                    beat_mode=mode,
                    beat_times=grid.beat_times,
                )
                hp_ok = cached_hp is not None and int(cached_hp.size) == int(
                    chart.gt_times_sec.size
                )
            cached_he: np.ndarray | None = None
            he_ok = not want_hold_ends
            if want_hold_ends:
                cached_he = cache.load_hold_end_probs(
                    song_key=song.song_key,
                    difficulty=chart.difficulty,
                    meter=chart.meter,
                    target_density=eff_td,
                    beat_mode=mode,
                    beat_times=grid.beat_times,
                )
                he_ok = cached_he is not None and int(cached_he.size) == int(
                    chart.gt_times_sec.size
                )
            cached_jp: np.ndarray | None = None
            jp_ok = not want_jumps
            if want_jumps:
                cached_jp = cache.load_jump_probs(
                    song_key=song.song_key,
                    difficulty=chart.difficulty,
                    meter=chart.meter,
                    target_density=eff_td,
                    beat_mode=mode,
                    beat_times=grid.beat_times,
                )
                jp_ok = cached_jp is not None and int(cached_jp.size) == int(
                    chart.gt_times_sec.size
                )
            resolved_holds.append(cached_hp if hp_ok and want_holds else None)
            resolved_hold_ends.append(cached_he if he_ok and want_hold_ends else None)
            resolved_jumps.append(cached_jp if jp_ok and want_jumps else None)
            if not hp_ok or not he_ok or not jp_ok:
                preset_key = f"{chart.difficulty}:{chart.meter}:{idx}"
                missed_indices.append(idx)
                missed_presets.append(
                    stage1_inference.DifficultyPreset(
                        name=preset_key,
                        meter=int(chart.meter),
                        target_density=eff_td,
                        allowed_slots=stage1_inference.SLOTS_16TH_24TH,
                    )
                )
                query_times_by_key[preset_key] = np.asarray(
                    chart.gt_times_sec, dtype=np.float64
                )
        if missed_presets:
            hp_by_key: dict[str, np.ndarray] = {}
            he_by_key: dict[str, np.ndarray] = {}
            jp_by_key: dict[str, np.ndarray] = {}
            oracle_pack_kw: dict[str, Any] = {
                "query_times_by_difficulty": query_times_by_key,
            }
            if want_holds:
                oracle_pack_kw["out_hold_probs"] = hp_by_key
            if want_hold_ends:
                oracle_pack_kw["out_hold_end_probs"] = he_by_key
            if want_jumps:
                oracle_pack_kw["out_jump_probs"] = jp_by_key
            append_s1_pack_kwargs(
                oracle_pack_kw,
                decoding,
                include_subslot_offset=False,
                beat_hmm_params=beat_hmm_params,
            )
            oracle_onset_model = stage1_ensemble.subset_onset_model_for_aux_only(
                onset_model,
                want_holds=want_holds,
                want_hold_ends=want_hold_ends,
                want_jumps=want_jumps,
            )
            member_cache_dir = (
                cache.cache_dir / "s1_members" if cache.cache_dir is not None else None
            )
            with stage1_member_cache.member_cache_scope(member_cache_dir):
                stage1_inference.predict_itgpt_pack_from_audio(
                    song.audio_path,
                    oracle_onset_model,
                    difficulties=missed_presets,
                    beat_grid=grid,
                    beat_tracker=decoding.beat_tracker,
                    snap_beats=decoding.snap_beats,
                    threshold=decoding.threshold,
                    use_mert_cache=decoding.use_mert_cache,
                    device=device,
                    **oracle_pack_kw,
                )
            for chart_idx, preset in zip(missed_indices, missed_presets, strict=True):
                chart = song.charts[chart_idx]
                if want_holds and resolved_holds[chart_idx] is None:
                    hp_arr = hp_by_key.get(preset.name)
                    if hp_arr is not None:
                        hp_arr = np.asarray(hp_arr, dtype=np.float32).reshape(-1)
                        cache.save_hold_probs(
                            hp_arr,
                            song_key=song.song_key,
                            difficulty=chart.difficulty,
                            meter=chart.meter,
                            target_density=eff_densities[chart_idx],
                            beat_mode=mode,
                            beat_times=grid.beat_times,
                        )
                    resolved_holds[chart_idx] = hp_arr
                if want_hold_ends and resolved_hold_ends[chart_idx] is None:
                    he_arr = he_by_key.get(preset.name)
                    if he_arr is not None:
                        he_arr = np.asarray(he_arr, dtype=np.float32).reshape(-1)
                        cache.save_hold_end_probs(
                            he_arr,
                            song_key=song.song_key,
                            difficulty=chart.difficulty,
                            meter=chart.meter,
                            target_density=eff_densities[chart_idx],
                            beat_mode=mode,
                            beat_times=grid.beat_times,
                        )
                    resolved_hold_ends[chart_idx] = he_arr
                if want_jumps and resolved_jumps[chart_idx] is None:
                    jp_arr = jp_by_key.get(preset.name)
                    if jp_arr is not None:
                        jp_arr = np.asarray(jp_arr, dtype=np.float32).reshape(-1)
                        cache.save_jump_probs(
                            jp_arr,
                            song_key=song.song_key,
                            difficulty=chart.difficulty,
                            meter=chart.meter,
                            target_density=eff_densities[chart_idx],
                            beat_mode=mode,
                            beat_times=grid.beat_times,
                        )
                    resolved_jumps[chart_idx] = jp_arr
        if out_hold_probs is not None:
            out_hold_probs.clear()
            out_hold_probs.extend(resolved_holds)
        if out_hold_end_probs is not None:
            out_hold_end_probs.clear()
            out_hold_end_probs.extend(resolved_hold_ends)
        if out_jump_probs is not None:
            out_jump_probs.clear()
            out_jump_probs.extend(resolved_jumps)
        return gt_onsets

    # Always persist ``hold_end_probs`` on an onset cache miss when the model has an
    # active hold_end head: the forward pass already ran, and a later run enabling
    # ``--s1_hold_end_alpha`` then gets a full Stage-1 cache HIT.
    opportunistic_he_cache = (
        not want_hold_ends
        and stage1_inference.onset_model_supports_hold_end_probs(onset_model)
    )
    opportunistic_jp_cache = (
        not want_jumps and stage1_inference.onset_model_supports_jump_probs(onset_model)
    )
    resolved: list[np.ndarray | None] = []
    resolved_holds = []
    resolved_hold_ends = []
    resolved_jumps = []
    resolved_slot_grids: list[np.ndarray | None] = []
    missed_indices = []
    missed_presets = []
    eff_densities = []
    query_times_by_key = {}
    for idx, chart in enumerate(song.charts):
        eff_td = resolve_grid_target_density(
            chart.target_density,
            oracle_grid=song.oracle_grid,
            active_grid=grid,
        )
        eff_densities.append(eff_td)
        cached = cache.load_onsets(
            song_key=song.song_key,
            difficulty=chart.difficulty,
            meter=chart.meter,
            target_density=eff_td,
            beat_mode=mode,
            beat_times=grid.beat_times,
        )
        cached_hp: np.ndarray | None = None
        hp_ok = not want_holds
        if cached is not None and want_holds:
            cached_hp = cache.load_hold_probs(
                song_key=song.song_key,
                difficulty=chart.difficulty,
                meter=chart.meter,
                target_density=eff_td,
                beat_mode=mode,
                beat_times=grid.beat_times,
            )
            hp_ok = cached_hp is not None and int(cached_hp.size) == int(cached.size)
        cached_he: np.ndarray | None = None
        he_ok = not want_hold_ends
        if cached is not None and want_hold_ends:
            cached_he = cache.load_hold_end_probs(
                song_key=song.song_key,
                difficulty=chart.difficulty,
                meter=chart.meter,
                target_density=eff_td,
                beat_mode=mode,
                beat_times=grid.beat_times,
            )
            he_ok = cached_he is not None and int(cached_he.size) == int(cached.size)
        cached_jp: np.ndarray | None = None
        jp_ok = not want_jumps
        if cached is not None and want_jumps:
            cached_jp = cache.load_jump_probs(
                song_key=song.song_key,
                difficulty=chart.difficulty,
                meter=chart.meter,
                target_density=eff_td,
                beat_mode=mode,
                beat_times=grid.beat_times,
            )
            jp_ok = cached_jp is not None and int(cached_jp.size) == int(cached.size)
        cached_sg: np.ndarray | None = None
        sg_ok = not want_slot_grids
        if cached is not None and want_slot_grids:
            cached_sg = cache.load_slot_prob_grid(
                song_key=song.song_key,
                difficulty=chart.difficulty,
                meter=chart.meter,
                target_density=eff_td,
                beat_mode=mode,
                beat_times=grid.beat_times,
            )
            sg_ok = cached_sg is not None
        if cached is not None and hp_ok and he_ok and jp_ok and sg_ok:
            resolved.append(cached)
            resolved_holds.append(cached_hp if want_holds else None)
            resolved_hold_ends.append(cached_he if want_hold_ends else None)
            resolved_jumps.append(cached_jp if want_jumps else None)
            resolved_slot_grids.append(cached_sg if want_slot_grids else None)
        else:
            preset_key = f"{chart.difficulty}:{chart.meter}:{idx}"
            resolved.append(cached)
            resolved_holds.append(
                cached_hp if (cached is not None and hp_ok and want_holds) else None
            )
            resolved_hold_ends.append(
                cached_he if (cached is not None and he_ok and want_hold_ends) else None
            )
            resolved_jumps.append(
                cached_jp if (cached is not None and jp_ok and want_jumps) else None
            )
            resolved_slot_grids.append(
                cached_sg
                if (cached is not None and sg_ok and want_slot_grids)
                else None
            )
            missed_indices.append(idx)
            missed_presets.append(
                stage1_inference.DifficultyPreset(
                    name=preset_key,
                    meter=int(chart.meter),
                    target_density=eff_td,
                    allowed_slots=stage1_inference.SLOTS_16TH_24TH,
                )
            )
            if cached is not None:
                query_times_by_key[preset_key] = cached

    if missed_presets:
        hp_by_key = {}
        he_by_key = {}
        jp_by_key = {}
        sg_by_key: dict[str, np.ndarray] = {}
        pack_kw: dict[str, Any] = {}
        if want_holds:
            pack_kw["out_hold_probs"] = hp_by_key
        if want_hold_ends or opportunistic_he_cache:
            pack_kw["out_hold_end_probs"] = he_by_key
        if want_jumps or opportunistic_jp_cache:
            pack_kw["out_jump_probs"] = jp_by_key
        if want_slot_grids:
            pack_kw["out_slot_prob_grids"] = sg_by_key
        if (
            want_holds or want_hold_ends or want_jumps or want_slot_grids
        ) and query_times_by_key:
            pack_kw["query_times_by_difficulty"] = query_times_by_key
        append_s1_pack_kwargs(pack_kw, decoding, beat_hmm_params=beat_hmm_params)
        all_onsets_known = all(
            resolved[chart_idx] is not None for chart_idx in missed_indices
        )
        effective_onset_model = (
            stage1_ensemble.subset_onset_model_for_aux_only(
                onset_model,
                want_holds=want_holds,
                want_hold_ends=want_hold_ends,
                want_jumps=want_jumps,
            )
            if (all_onsets_known and not want_slot_grids)
            else onset_model
        )
        member_cache_dir = (
            cache.cache_dir / "s1_members" if cache.cache_dir is not None else None
        )
        with stage1_member_cache.member_cache_scope(member_cache_dir):
            onsets_by_key, _used_grid = stage1_inference.predict_itgpt_pack_from_audio(
                song.audio_path,
                effective_onset_model,
                difficulties=missed_presets,
                beat_grid=grid,
                beat_tracker=decoding.beat_tracker,
                snap_beats=decoding.snap_beats,
                threshold=decoding.threshold,
                use_mert_cache=decoding.use_mert_cache,
                device=device,
                **pack_kw,
            )
        for chart_idx, preset in zip(missed_indices, missed_presets, strict=True):
            chart = song.charts[chart_idx]
            onset_was_missing = resolved[chart_idx] is None
            n_onsets = 0
            if onset_was_missing:
                onset_arr = np.sort(
                    np.asarray(onsets_by_key[preset.name], dtype=np.float64).reshape(-1)
                )
                cache.save_onsets(
                    onset_arr,
                    song_key=song.song_key,
                    difficulty=chart.difficulty,
                    meter=chart.meter,
                    target_density=eff_densities[chart_idx],
                    beat_mode=mode,
                    beat_times=grid.beat_times,
                )
                resolved[chart_idx] = onset_arr
                n_onsets = int(onset_arr.size)
            if opportunistic_he_cache and onset_was_missing:
                he_extra = he_by_key.get(preset.name)
                if he_extra is not None:
                    he_extra = np.asarray(he_extra, dtype=np.float32).reshape(-1)
                    if int(he_extra.size) == n_onsets:
                        cache.save_hold_end_probs(
                            he_extra,
                            song_key=song.song_key,
                            difficulty=chart.difficulty,
                            meter=chart.meter,
                            target_density=eff_densities[chart_idx],
                            beat_mode=mode,
                            beat_times=grid.beat_times,
                        )
            if opportunistic_jp_cache and onset_was_missing:
                jp_extra = jp_by_key.get(preset.name)
                if jp_extra is not None:
                    jp_extra = np.asarray(jp_extra, dtype=np.float32).reshape(-1)
                    if int(jp_extra.size) == n_onsets:
                        cache.save_jump_probs(
                            jp_extra,
                            song_key=song.song_key,
                            difficulty=chart.difficulty,
                            meter=chart.meter,
                            target_density=eff_densities[chart_idx],
                            beat_mode=mode,
                            beat_times=grid.beat_times,
                        )
            if want_holds and resolved_holds[chart_idx] is None:
                hp_arr = hp_by_key.get(preset.name)
                if hp_arr is not None:
                    hp_arr = np.asarray(hp_arr, dtype=np.float32).reshape(-1)
                    cache.save_hold_probs(
                        hp_arr,
                        song_key=song.song_key,
                        difficulty=chart.difficulty,
                        meter=chart.meter,
                        target_density=eff_densities[chart_idx],
                        beat_mode=mode,
                        beat_times=grid.beat_times,
                    )
                resolved_holds[chart_idx] = hp_arr
            if want_hold_ends and resolved_hold_ends[chart_idx] is None:
                he_arr = he_by_key.get(preset.name)
                if he_arr is not None:
                    he_arr = np.asarray(he_arr, dtype=np.float32).reshape(-1)
                    cache.save_hold_end_probs(
                        he_arr,
                        song_key=song.song_key,
                        difficulty=chart.difficulty,
                        meter=chart.meter,
                        target_density=eff_densities[chart_idx],
                        beat_mode=mode,
                        beat_times=grid.beat_times,
                    )
                resolved_hold_ends[chart_idx] = he_arr
            if want_jumps and resolved_jumps[chart_idx] is None:
                jp_arr = jp_by_key.get(preset.name)
                if jp_arr is not None:
                    jp_arr = np.asarray(jp_arr, dtype=np.float32).reshape(-1)
                    cache.save_jump_probs(
                        jp_arr,
                        song_key=song.song_key,
                        difficulty=chart.difficulty,
                        meter=chart.meter,
                        target_density=eff_densities[chart_idx],
                        beat_mode=mode,
                        beat_times=grid.beat_times,
                    )
                resolved_jumps[chart_idx] = jp_arr
            if want_slot_grids and resolved_slot_grids[chart_idx] is None:
                sg_arr = sg_by_key.get(preset.name)
                if sg_arr is not None:
                    sg_arr = np.asarray(sg_arr, dtype=np.float32)
                    if sg_arr.ndim == 2:
                        cache.save_slot_prob_grid(
                            sg_arr,
                            song_key=song.song_key,
                            difficulty=chart.difficulty,
                            meter=chart.meter,
                            target_density=eff_densities[chart_idx],
                            beat_mode=mode,
                            beat_times=grid.beat_times,
                        )
                    else:
                        sg_arr = None
                resolved_slot_grids[chart_idx] = sg_arr

    if out_hold_probs is not None:
        out_hold_probs.clear()
        out_hold_probs.extend(resolved_holds)
    if out_hold_end_probs is not None:
        out_hold_end_probs.clear()
        out_hold_end_probs.extend(resolved_hold_ends)
    if out_jump_probs is not None:
        out_jump_probs.clear()
        out_jump_probs.extend(resolved_jumps)
    if out_slot_prob_grids is not None:
        out_slot_prob_grids.clear()
        out_slot_prob_grids.extend(resolved_slot_grids)
    return [arr for arr in resolved if arr is not None]


song_stage2_sort_key = stage2_packing.song_stage2_sort_key
set_onset_model_device = stage2_packing.set_onset_model_device
set_arrow_model_device = stage2_packing.set_arrow_model_device
release_beat_this_cuda_cache = stage2_packing.release_beat_this_cuda_cache
release_hdemucs_cuda_cache = stage2_packing.release_hdemucs_cuda_cache
resolve_stage2_batch_size = stage2_packing.resolve_stage2_batch_size
group_phase2_superbatches = stage2_packing.group_phase2_superbatches
resolve_arrow_ensemble_size = stage2_packing.resolve_arrow_ensemble_size
compute_bucket_step_totals = stage2_packing.compute_bucket_step_totals
should_compile_step_inductor = stage2_packing.should_compile_step_inductor


def offload_stage2_for_phase1(arrow_model: Any, target_device: Any) -> bool:
    """Release kind planners, Stage-2 weights, and orphaned fused CUDA runners before Phase-1."""
    released_planners = kind_planner.release_cached_kind_planners()
    offloaded_stage2 = set_arrow_model_device(arrow_model, "cpu")
    evicted_fused = static_runners.evict_stale_fused_runners(
        None, (), device=target_device, evict_static=False
    )
    if released_planners > 0 or offloaded_stage2 or evicted_fused > 0:
        watchdog_mod.release_cuda_stage_cache(target_device)
    return offloaded_stage2


def phase1_is_fully_cached(
    song_groups: collections.abc.Sequence[types.E2eSongGroup],
    *,
    modes: collections.abc.Sequence[str],
    decoding: types.E2eDecodingConfig,
    onset_model: Any,
    cache: stage1_cache.E2eStage1Cache,
    check_silence_fp: bool = False,
    want_slot_grids: bool = False,
    want_stems48_44k: bool = False,
    want_accomp_hpss48: bool = False,
    want_spectral48_44k: bool = False,
) -> bool:
    """Return True iff every Phase-1 artifact for ``song_groups`` hits ``cache``.

    Restores ``cache.cache_hits`` and ``cache.cache_misses`` after probing so
    Stage-1 cache telemetry stays exact during the real Phase-1 pass.
    """
    if (
        cache.cache_dir is None
        or check_silence_fp
        or want_accomp_hpss48
        or want_spectral48_44k
    ):
        return False
    want_holds = (
        float(decoding.selection_s1_hold_prior_alpha) != 0.0
        or float(decoding.selection_s1_hold_rate_control) > 0.0
        or float(decoding.selection_s1_hold_rc_gate) > 0.0
    ) and stage1_inference.onset_model_supports_hold_probs(onset_model)
    want_hold_ends = float(
        decoding.s1_hold_end_alpha
    ) != 0.0 and stage1_inference.onset_model_supports_hold_end_probs(onset_model)
    want_jumps = float(
        decoding.selection_s1_jump_prior_alpha
    ) != 0.0 and stage1_inference.onset_model_supports_jump_probs(onset_model)
    saved_hits = int(cache.cache_hits)
    saved_misses = int(cache.cache_misses)
    try:
        for song in song_groups:
            for mode in modes:
                if mode in (types.MODE_ORACLE_GRID, types.MODE_ORACLE_ONSETS):
                    grid = song.oracle_grid
                else:
                    grid = cache.load_grid(
                        song_key=song.song_key,
                        beat_mode=mode,
                        beat_tracker=decoding.beat_tracker,
                        snap_beats=decoding.snap_beats,
                    )
                    if grid is None:
                        return False
                if (
                    want_stems48_44k
                    and cache.load_stems48_44k(
                        song_key=song.song_key,
                        beat_mode=mode,
                        beat_times=grid.beat_times,
                    )
                    is None
                ):
                    return False
                for chart in song.charts:
                    eff_td = resolve_grid_target_density(
                        chart.target_density,
                        oracle_grid=song.oracle_grid,
                        active_grid=grid,
                    )
                    if mode == types.MODE_ORACLE_ONSETS:
                        expected_n = int(chart.gt_times_sec.size)
                    else:
                        onsets = cache.load_onsets(
                            song_key=song.song_key,
                            difficulty=chart.difficulty,
                            meter=chart.meter,
                            target_density=eff_td,
                            beat_mode=mode,
                            beat_times=grid.beat_times,
                        )
                        if onsets is None:
                            return False
                        expected_n = int(onsets.size)
                    if want_holds:
                        hp = cache.load_hold_probs(
                            song_key=song.song_key,
                            difficulty=chart.difficulty,
                            meter=chart.meter,
                            target_density=eff_td,
                            beat_mode=mode,
                            beat_times=grid.beat_times,
                        )
                        if hp is None or int(hp.size) != expected_n:
                            return False
                    if want_hold_ends:
                        he = cache.load_hold_end_probs(
                            song_key=song.song_key,
                            difficulty=chart.difficulty,
                            meter=chart.meter,
                            target_density=eff_td,
                            beat_mode=mode,
                            beat_times=grid.beat_times,
                        )
                        if he is None or int(he.size) != expected_n:
                            return False
                    if want_jumps:
                        jp = cache.load_jump_probs(
                            song_key=song.song_key,
                            difficulty=chart.difficulty,
                            meter=chart.meter,
                            target_density=eff_td,
                            beat_mode=mode,
                            beat_times=grid.beat_times,
                        )
                        if jp is None or int(jp.size) != expected_n:
                            return False
                    if want_slot_grids and mode != types.MODE_ORACLE_ONSETS:
                        sg = cache.load_slot_prob_grid(
                            song_key=song.song_key,
                            difficulty=chart.difficulty,
                            meter=chart.meter,
                            target_density=eff_td,
                            beat_mode=mode,
                            beat_times=grid.beat_times,
                        )
                        if sg is None:
                            return False
        return True
    finally:
        cache.cache_hits = saved_hits
        cache.cache_misses = saved_misses


def resolve_phase1_for_songs(
    song_groups: collections.abc.Sequence[types.E2eSongGroup],
    *,
    modes: collections.abc.Sequence[str],
    decoding: types.E2eDecodingConfig,
    onset_model: Any,
    cache: stage1_cache.E2eStage1Cache,
    device: Any,
    timings_targets: collections.abc.Sequence[dict[str, float]],
    watchdog: watchdog_mod.LivePerfWatchdog | None = None,
    progress: bool = False,
    out_hold_probs_by_song: dict[str, dict[str, list[np.ndarray | None]]] | None = None,
    out_hold_end_probs_by_song: dict[str, dict[str, list[np.ndarray | None]]]
    | None = None,
    out_jump_probs_by_song: dict[str, dict[str, list[np.ndarray | None]]] | None = None,
    out_slot_prob_grids_by_song: dict[str, dict[str, list[np.ndarray | None]]]
    | None = None,
    out_stems48_44k_by_song: dict[str, dict[str, np.ndarray | None]] | None = None,
    out_accomp_hpss48_by_song: dict[str, dict[str, np.ndarray | None]] | None = None,
    out_spectral48_44k_by_song: dict[str, dict[str, np.ndarray | None]] | None = None,
    beat_hmm_params: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> list[types.Phase2Item]:
    """Resolve BeatGrid + Stage-1 onsets for all songs before entering Stage-2."""
    resolved_hmm_params = beat_hmm_params
    if resolved_hmm_params is None and float(decoding.s1_beat_hmm_alpha) > 0.0:
        resolved_hmm_params = stage1_inference.resolve_stage1_beat_hmm_params(
            onset_model,
            s1_beat_hmm_alpha=decoding.s1_beat_hmm_alpha,
        )
    phase1_items: list[types.Phase2Item] = []
    n_total = len(song_groups)
    use_prefetch = n_total > 1 and any(m != types.MODE_ORACLE_ONSETS for m in modes)
    prefetch_executor: concurrent.futures.ThreadPoolExecutor | None = (
        concurrent.futures.ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="phase1-audio-prefetch",
        )
        if use_prefetch
        else None
    )

    def _collect_ssl_suffixes(model_obj: Any) -> tuple[str, ...]:
        if model_obj is None:
            return ()
        members = (
            list(model_obj.models)
            if isinstance(model_obj, stage1_inference.OnsetEnsembleModelWrapper)
            and model_obj.models
            else [model_obj]
        )
        seen: list[str] = []
        default_sfx = beat_tracking.DEFAULT_MERT_CACHE_SUFFIX
        for member in members:
            for sfx in (
                onset_models.resolve_member_mert_suffix(member, default_sfx),
                onset_models.resolve_member_secondary_mert_suffix(member),
                onset_models.resolve_member_tertiary_mert_suffix(member),
            ):
                if sfx and sfx not in seen:
                    seen.append(sfx)
        return tuple(seen)

    prefetch_ssl_suffixes = _collect_ssl_suffixes(onset_model)
    prefetch_44k_audio = bool(
        onset_model is not None
        and onset_models.needs_spectral48_44k_transient(onset_model)
    )
    prefetch_22k_audio = bool(
        onset_model is not None and onset_models.needs_spectral48_transient(onset_model)
    )
    prefetch_preserve_fp16 = False
    if prefetch_executor is not None and prefetch_ssl_suffixes:
        with contextlib.suppress(Exception):
            target_dev_obj = runtime.resolve_device(device)
            prefetch_preserve_fp16 = bool(
                target_dev_obj.type == "cuda"
                and runtime.resolve_amp_dtype("auto", target_dev_obj) == torch.float16
            )

    def _prefetch_song_io(
        audio_path: str,
    ) -> tuple[tuple[np.ndarray, np.ndarray, float] | None, dict[str, np.ndarray]]:
        rms_res = onset_envelope.load_audio_rms_envelope(audio_path)
        ssl_res: dict[str, np.ndarray] = {}
        base = pathlib.Path(audio_path)
        for sfx in prefetch_ssl_suffixes:
            if base.with_suffix(sfx).is_file():
                with contextlib.suppress(Exception):
                    ssl_res[sfx] = onset_models.load_or_extract_mert_for_audio(
                        audio_path,
                        mert_cache_suffix=sfx,
                        device="cpu",
                        use_mert_cache=decoding.use_mert_cache,
                        preserve_fp16=prefetch_preserve_fp16,
                    )
        if prefetch_44k_audio:
            with contextlib.suppress(Exception):
                beat_tracking.load_mono_audio_cached(audio_path, sr=44100)
        if prefetch_22k_audio:
            with contextlib.suppress(Exception):
                beat_tracking.load_mono_audio_cached(audio_path, sr=22050)
        return rms_res, ssl_res

    pending_prefetch: (
        tuple[
            str,
            concurrent.futures.Future[
                tuple[
                    tuple[np.ndarray, np.ndarray, float] | None,
                    dict[str, np.ndarray],
                ]
            ],
        ]
        | None
    ) = None
    prev_had_miss = True
    try:
        for song_idx, song in enumerate(song_groups, start=1):
            prefetched_rms: tuple[np.ndarray, np.ndarray, float] | None = None
            prefetched_ssl: dict[str, np.ndarray] = {}
            if pending_prefetch is not None:
                _pf_path, pf_fut = pending_prefetch
                pending_prefetch = None
                with contextlib.suppress(Exception):
                    prefetched_rms, prefetched_ssl = pf_fut.result()
            if prefetch_executor is not None and prev_had_miss and song_idx < n_total:
                next_audio = song_groups[song_idx].audio_path
                if next_audio and pathlib.Path(next_audio).is_file():
                    pending_prefetch = (
                        str(next_audio),
                        prefetch_executor.submit(_prefetch_song_io, str(next_audio)),
                    )
            grids_by_mode: dict[str, beat_tracking.BeatGrid] = {}
            onsets_by_mode: dict[str, list[np.ndarray]] = {}
            holds_by_mode: dict[str, list[np.ndarray | None]] = {}
            hold_ends_by_mode: dict[str, list[np.ndarray | None]] = {}
            jumps_by_mode: dict[str, list[np.ndarray | None]] = {}
            slot_grids_by_mode: dict[str, list[np.ndarray | None]] = {}
            stems48_44k_by_mode: dict[str, np.ndarray | None] = {}
            accomp_hpss48_by_mode: dict[str, np.ndarray | None] = {}
            spectral48_44k_by_mode: dict[str, np.ndarray | None] = {}
            song_bt = 0.0
            song_s1 = 0.0
            misses_before = int(cache.cache_misses)
            with onset_models.song_phase1_cache_scope():
                phase1_cache = onset_models.get_active_phase1_audio_cache()
                if phase1_cache is not None:
                    if prefetched_rms is not None:
                        phase1_cache["rms_env"][str(song.audio_path)] = prefetched_rms
                    for sfx, arr in prefetched_ssl.items():
                        phase1_cache["raw_ssl"][(str(song.audio_path), sfx)] = arr
                prefetched_ssl.clear()
                for mode in modes:
                    t_bt = time.monotonic()
                    grid = resolve_grid_for_mode(
                        song,
                        mode=mode,
                        decoding=decoding,
                        cache=cache,
                        device=device,
                    )
                    dt_bt = time.monotonic() - t_bt
                    grids_by_mode[mode] = grid
                    song_bt += dt_bt

                    t_s1 = time.monotonic()
                    mode_holds: list[np.ndarray | None] | None = (
                        [] if out_hold_probs_by_song is not None else None
                    )
                    mode_hold_ends: list[np.ndarray | None] | None = (
                        [] if out_hold_end_probs_by_song is not None else None
                    )
                    mode_jumps: list[np.ndarray | None] | None = (
                        [] if out_jump_probs_by_song is not None else None
                    )
                    mode_slot_grids: list[np.ndarray | None] | None = (
                        [] if out_slot_prob_grids_by_song is not None else None
                    )
                    onset_kw: dict[str, Any] = {}
                    if mode_holds is not None:
                        onset_kw["out_hold_probs"] = mode_holds
                    if mode_hold_ends is not None:
                        onset_kw["out_hold_end_probs"] = mode_hold_ends
                    if mode_jumps is not None:
                        onset_kw["out_jump_probs"] = mode_jumps
                    if mode_slot_grids is not None:
                        onset_kw["out_slot_prob_grids"] = mode_slot_grids
                    if resolved_hmm_params is not None:
                        onset_kw["beat_hmm_params"] = resolved_hmm_params
                    onsets_by_mode[mode] = resolve_song_onsets_for_mode(
                        song,
                        mode=mode,
                        grid=grid,
                        onset_model=onset_model,
                        decoding=decoding,
                        cache=cache,
                        device=device,
                        **onset_kw,
                    )
                    if mode_holds is not None:
                        holds_by_mode[mode] = mode_holds
                    if mode_hold_ends is not None:
                        hold_ends_by_mode[mode] = mode_hold_ends
                    if mode_jumps is not None:
                        jumps_by_mode[mode] = mode_jumps
                    if mode_slot_grids is not None:
                        slot_grids_by_mode[mode] = mode_slot_grids
                    if out_stems48_44k_by_song is not None:
                        stems_arr = cache.load_stems48_44k(
                            song_key=song.song_key,
                            beat_mode=mode,
                            beat_times=grid.beat_times,
                        )
                        if stems_arr is None:
                            stems_arr = (
                                stage1_inference.resolve_beat_synced_stems48_44k(
                                    song.audio_path,
                                    grid,
                                    device=device,
                                    use_mert_cache=decoding.use_mert_cache,
                                    is_oracle_grid=(
                                        mode
                                        in (
                                            types.MODE_ORACLE_GRID,
                                            types.MODE_ORACLE_ONSETS,
                                        )
                                    ),
                                )
                            )
                            cache.save_stems48_44k(
                                stems_arr,
                                song_key=song.song_key,
                                beat_mode=mode,
                                beat_times=grid.beat_times,
                            )
                        stems48_44k_by_mode[mode] = stems_arr
                    is_oracle_mode = mode in (
                        types.MODE_ORACLE_GRID,
                        types.MODE_ORACLE_ONSETS,
                    )
                    if out_accomp_hpss48_by_song is not None:
                        accomp_hpss48_by_mode[mode] = (
                            stage1_inference.resolve_beat_synced_accomp_hpss48(
                                song.audio_path,
                                grid,
                                device=device,
                                use_mert_cache=decoding.use_mert_cache,
                                is_oracle_grid=is_oracle_mode,
                            )
                        )
                    if out_spectral48_44k_by_song is not None:
                        spectral48_44k_by_mode[mode] = (
                            stage1_inference.resolve_beat_synced_spectral48_44k(
                                song.audio_path,
                                grid,
                                device=device,
                                use_mert_cache=decoding.use_mert_cache,
                                is_oracle_grid=is_oracle_mode,
                            )
                        )
                    dt_s1 = time.monotonic() - t_s1
                    song_s1 += dt_s1
                    for target_timings in timings_targets:
                        target_timings["beat_track_s"] += dt_bt
                        target_timings["stage1_s"] += dt_s1
                        target_timings[f"mode_elapsed:{mode}"] += dt_bt + dt_s1
            prev_had_miss = int(cache.cache_misses) > misses_before
            if watchdog is not None:
                watchdog.record_phase1(
                    song_idx,
                    n_total,
                    song.song_key,
                    beat_s=song_bt,
                    s1_s=song_s1,
                    cache_hit=(not prev_had_miss),
                    device=device,
                    progress=progress,
                )
            if out_hold_probs_by_song is not None:
                out_hold_probs_by_song[song.song_key] = holds_by_mode
            if out_hold_end_probs_by_song is not None:
                out_hold_end_probs_by_song[song.song_key] = hold_ends_by_mode
            if out_jump_probs_by_song is not None:
                out_jump_probs_by_song[song.song_key] = jumps_by_mode
            if out_slot_prob_grids_by_song is not None:
                out_slot_prob_grids_by_song[song.song_key] = slot_grids_by_mode
            if out_stems48_44k_by_song is not None:
                out_stems48_44k_by_song[song.song_key] = stems48_44k_by_mode
            if out_accomp_hpss48_by_song is not None:
                out_accomp_hpss48_by_song[song.song_key] = accomp_hpss48_by_mode
            if out_spectral48_44k_by_song is not None:
                out_spectral48_44k_by_song[song.song_key] = spectral48_44k_by_mode
            phase1_items.append((song, grids_by_mode, onsets_by_mode))
    finally:
        if pending_prefetch is not None:
            pending_prefetch[1].cancel()
        if prefetch_executor is not None:
            prefetch_executor.shutdown(wait=True, cancel_futures=True)
    return phase1_items


__all__ = [
    "group_phase2_superbatches",
    "offload_stage2_for_phase1",
    "phase1_is_fully_cached",
    "release_beat_this_cuda_cache",
    "release_hdemucs_cuda_cache",
    "resolve_arrow_ensemble_size",
    "resolve_grid_for_mode",
    "resolve_grid_target_density",
    "resolve_phase1_for_songs",
    "resolve_song_onsets_for_mode",
    "resolve_stage2_batch_size",
    "set_arrow_model_device",
    "set_onset_model_device",
    "should_compile_step_inductor",
    "song_stage2_sort_key",
]
