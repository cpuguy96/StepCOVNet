"""Generator bridge for opt-in Stage-B Best-of-N musicality reranking."""

from __future__ import annotations

import collections.abc
import contextlib
import math
from typing import Any

import numpy as np

from stepcovnet import beat_tracking
from stepcovnet.core import disk_cache, preset_validators
from stepcovnet.generator import (
    arrow_models,
    kind_planner_runtime,
    presets,
    selection_audio,
    selection_decode,
)
from stepcovnet.generator import (
    best_of_n_rerank as musicality_rerank,
)
from stepcovnet.musicality import (
    audio as musicality_audio,
)
from stepcovnet.musicality import (
    bt_verifier,
)
from stepcovnet.musicality import (
    verifier as musicality_verifier,
)
from stepcovnet.stage2 import evaluation as selection_eval
from stepcovnet.stage2.evaluation import hold_lookahead_biomech, roll_predict, sampling


def _has_any_roll_head(preloaded: selection_audio.PreloadedSelectionAudio) -> bool:
    if preloaded.sel_ens is not None:
        return any(
            roll_predict.model_has_roll_head(m.model) for m in preloaded.sel_ens.members
        )
    return preloaded.sel_pair is not None and roll_predict.model_has_roll_head(
        preloaded.sel_pair[0]
    )


def _subset_aligned_prob(
    arr: np.ndarray | None,
    *,
    sorted_raw: np.ndarray,
    order: np.ndarray,
    target_times: np.ndarray,
) -> np.ndarray | None:
    """Align a per-onset auxiliary probability array to ``target_times``."""
    if arr is None:
        return None
    flat = np.asarray(arr, dtype=np.float32).reshape(-1)
    if flat.size != order.size:
        return None
    sorted_vals = flat[order]
    if target_times.size == sorted_raw.size:
        return sorted_vals
    pos = np.searchsorted(sorted_raw, target_times)
    if np.any(pos >= sorted_raw.size):
        return None
    if not np.allclose(sorted_raw[pos], target_times, atol=1e-6, rtol=0.0):
        return None
    return sorted_vals[pos]


def _predict_optional_roll_probs(
    *,
    raw_onsets: np.ndarray,
    times_sec: np.ndarray,
    codes: np.ndarray,
    difficulty: str,
    meter: int,
    target_density: float,
    audio_path: str,
    bpm: int,
    beat_grid: beat_tracking.BeatGrid | None,
    preloaded: selection_audio.PreloadedSelectionAudio,
    raw_hold_start_probs: np.ndarray | None,
    hold_end_probs: np.ndarray | None,
    jump_probs: np.ndarray | None,
    slot_probs: np.ndarray | None,
    selection_s1_slot_prob_gate: float,
    selection_s1_slot_prob_gate_width: float,
    motif_alpha: float,
    selection_precision: str | None,
    compile_selection_step: bool | None,
    selection_roll_threshold: float,
    stems48_44k: np.ndarray | None = None,
    disallow_sibling_stems48: bool = False,
) -> np.ndarray | None:
    """Compute post-decode roll probabilities only when enabled and supported."""
    thr = float(selection_roll_threshold)
    if not (math.isfinite(thr) and thr <= 1.0) or codes.size == 0:
        return None
    if not _has_any_roll_head(preloaded):
        return None

    order = np.argsort(raw_onsets, kind="mergesort")
    sorted_raw = raw_onsets[order]
    aligned_hs = _subset_aligned_prob(
        raw_hold_start_probs,
        sorted_raw=sorted_raw,
        order=order,
        target_times=times_sec,
    )
    aligned_he = _subset_aligned_prob(
        hold_end_probs, sorted_raw=sorted_raw, order=order, target_times=times_sec
    )
    aligned_jp = _subset_aligned_prob(
        jump_probs, sorted_raw=sorted_raw, order=order, target_times=times_sec
    )
    aligned_sp = _subset_aligned_prob(
        slot_probs, sorted_raw=sorted_raw, order=order, target_times=times_sec
    )
    cal_hs = sampling.calibrate_s1_hold_start_probs(
        aligned_hs,
        aligned_sp,
        slot_gate=selection_s1_slot_prob_gate,
        slot_gate_width=selection_s1_slot_prob_gate_width,
    )

    if preloaded.sel_ens is not None:
        assert preloaded.song_audio_map is not None
        ens_dev = arrow_models.model_device(preloaded.sel_ens)
        eff_precision, _ = selection_decode.resolve_selection_precision_and_compile(
            ens_dev, selection_precision, compile_selection_step
        )
        loaded_pairs = [(m.model, m.experiment) for m in preloaded.sel_ens.members]
        variants = []
        for member in preloaded.sel_ens.members:
            ch = selection_audio.build_selection_chart_for_onsets(
                times_sec,
                audio_path=audio_path,
                bpm=int(bpm),
                beat_grid=beat_grid,
                difficulty=difficulty,
                meter=int(meter),
                target_density=float(target_density),
                song_audio=preloaded.song_audio_map[
                    selection_audio.selection_audio_cache_key(member.experiment)
                ],
                s1_hold_start_probs=cal_hs,
                s1_hold_end_probs=aligned_he,
                s1_jump_probs=aligned_jp,
                motif_prior_alpha=motif_alpha,
                stems48_44k=stems48_44k,
                disallow_sibling_stems48=disallow_sibling_stems48,
                chroma=getattr(preloaded, "chroma", None),
            )
            ch.s1_slot_probs = aligned_sp
            variants.append(ch)
        if variants[0].times_sec.size != codes.size:
            return None
        return selection_eval.predict_chart_roll_probs(
            loaded_pairs,
            variants,
            preloaded.sel_ens.weights,
            codes,
            device=ens_dev,
            precision=eff_precision,
        )

    assert preloaded.sel_pair is not None
    sel_dev = arrow_models.model_device(preloaded.sel_pair[0])
    eff_precision, _ = selection_decode.resolve_selection_precision_and_compile(
        sel_dev, selection_precision, compile_selection_step
    )
    ch = selection_audio.build_selection_chart_for_onsets(
        times_sec,
        audio_path=audio_path,
        bpm=int(bpm),
        beat_grid=beat_grid,
        difficulty=difficulty,
        meter=int(meter),
        target_density=float(target_density),
        song_audio=preloaded.song_audio,
        s1_hold_start_probs=cal_hs,
        s1_hold_end_probs=aligned_he,
        s1_jump_probs=aligned_jp,
        motif_prior_alpha=motif_alpha,
        stems48_44k=stems48_44k,
        disallow_sibling_stems48=disallow_sibling_stems48,
        chroma=getattr(preloaded, "chroma", None),
    )
    ch.s1_slot_probs = aligned_sp
    if ch.times_sec.size != codes.size:
        return None
    return selection_eval.predict_chart_roll_probs(
        [(preloaded.sel_pair[0], preloaded.sel_pair[1])],
        [ch],
        [1.0],
        codes,
        device=sel_dev,
        precision=eff_precision,
    )


def decode_best_of_n_notes_for_charts(
    chart_specs: collections.abc.Sequence[tuple[np.ndarray, str, int, float]],
    *,
    best_of_n: int,
    arrow_model: Any,
    preloaded: selection_audio.PreloadedSelectionAudio,
    audio_path: str,
    bpm: int,
    beat_grid: beat_tracking.BeatGrid | None,
    s1_hold_start_probs: collections.abc.Sequence[np.ndarray | None] | None,
    s1_hold_end_probs: collections.abc.Sequence[np.ndarray | None] | None,
    s1_jump_probs: collections.abc.Sequence[np.ndarray | None] | None,
    s1_slot_probs: collections.abc.Sequence[np.ndarray | None] | None,
    stage2a_posteriors: collections.abc.Sequence[np.ndarray | None] | None,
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
    selection_rate_control_bands: str,
    selection_s1_hold_rate_control: float,
    selection_s1_hold_rc_gate: float,
    selection_note_kind_temperature: float,
    selection_precision: str | None,
    compile_selection_step: bool | None,
    selection_hold_lookahead: int,
    selection_mbr_beam: int,
    selection_mbr_mode: str,
    selection_hold_lookahead_margin: float,
    selection_hold_lookahead_diverse_hold_states: bool,
    beam_config: hold_lookahead_biomech.LookaheadBeamConfig | None,
    selection_motif_alpha: float,
    selection_roll_threshold: float,
    selection_hold_lookahead_top_m: int = 0,
    selection_kind_planner_pool_weight: float = sampling.DEFAULT_S2A_POOL_WEIGHT,
    selection_kind_planner_pool_mode: str = kind_planner_runtime.DEFAULT_S2A_POOL_MODE,
    selection_kind_planner_logodds_beta: float = sampling.DEFAULT_S2A_LOGODDS_BETA,
    selection_extreme_twist_penalty: float = kind_planner_runtime.DEFAULT_EXTREME_TWIST_PENALTY,
    selection_learned_verifier_path: str | None = None,
    selection_learned_verifier_mode: str = preset_validators.DEFAULT_LEARNED_VERIFIER_MODE,
    selection_learned_verifier_blend: float = preset_validators.DEFAULT_LEARNED_VERIFIER_BLEND,
    learned_verifier: bt_verifier.BTVerifierEnsemble | None = None,
    stems48_44k: np.ndarray | None = None,
    disallow_sibling_stems48: bool = False,
    use_mert_cache: bool = True,
    compile_step_inductor: bool = False,
    seed: int = 42,
) -> list[list[tuple[str, str]]]:
    """Decode one or more charts via Stage-B Best-of-N musicality reranking."""
    validated_n = presets.validate_selection_best_of_n(best_of_n)
    lv_path = preset_validators.validate_learned_verifier_path(
        selection_learned_verifier_path
    )
    lv_mode = preset_validators.validate_learned_verifier_mode(
        selection_learned_verifier_mode
    )
    lv_blend = preset_validators.validate_learned_verifier_blend(
        selection_learned_verifier_blend
    )

    n_charts = len(chart_specs)
    cfg = musicality_verifier.MusicalityVerifierConfig(
        best_of_n=validated_n,
        learned_verifier_path=lv_path,
        learned_verifier_mode=lv_mode,
        learned_verifier_blend=lv_blend,
    ).validated()
    bt_enabled = (
        validated_n > 1
        and not selection_greedy
        and float(cfg.learned_verifier_blend) > 0.0
    )
    active_bt = learned_verifier if bt_enabled else None
    if active_bt is None and bt_enabled and cfg.learned_verifier_path is not None:
        active_bt, _ = bt_verifier.load_bt_verifier_cached(cfg.learned_verifier_path)
    stems_kw: dict[str, Any] = {}
    if stems48_44k is not None:
        stems_kw["stems48_44k_list"] = [stems48_44k] * n_charts
    if disallow_sibling_stems48:
        stems_kw["disallow_sibling_stems48_list"] = [True] * n_charts
    has_outer_audio_cache = (
        musicality_audio.get_active_musicality_audio_cache() is not None
    )
    audio_cache_dir = (
        disk_cache.resolve_xdg_cache_dir("stepcovnet") if use_mert_cache else None
    )
    audio_cache_ctx = (
        contextlib.nullcontext()
        if has_outer_audio_cache
        else musicality_audio.musicality_audio_cache_scope(cache_dir=audio_cache_dir)
    )
    with audio_cache_ctx:
        decoded = musicality_rerank.decode_pack_with_best_of_n(
            chart_specs,
            verifier_config=cfg,
            learned_verifier=active_bt,
            arrow_model=arrow_model,
            audio_path=audio_path,
            bpm=int(bpm),
            beat_grid=beat_grid,
            preloaded_audio=preloaded,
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
            s1_hold_start_probs=s1_hold_start_probs,
            s1_hold_end_probs=s1_hold_end_probs,
            s1_jump_probs=s1_jump_probs,
            s1_slot_probs=s1_slot_probs,
            stage2a_posteriors=stage2a_posteriors,
            selection_s1_hold_prior_alpha=selection_s1_hold_prior_alpha,
            selection_s1_hold_prior_center=selection_s1_hold_prior_center,
            selection_s1_hold_prior_per_diff=selection_s1_hold_prior_per_diff,
            selection_s1_hold_prior_jump_guard=selection_s1_hold_prior_jump_guard,
            s1_hold_end_alpha=s1_hold_end_alpha,
            s1_hold_end_center=s1_hold_end_center,
            selection_s1_jump_prior_alpha=selection_s1_jump_prior_alpha,
            selection_s1_jump_prior_center=selection_s1_jump_prior_center,
            selection_kind_planner_logodds_beta=selection_kind_planner_logodds_beta,
            selection_kind_planner_pool_weight=selection_kind_planner_pool_weight,
            selection_kind_planner_pool_mode=selection_kind_planner_pool_mode,
            selection_extreme_twist_penalty=selection_extreme_twist_penalty,
            selection_s1_slot_prob_gate=selection_s1_slot_prob_gate,
            selection_s1_slot_prob_gate_width=selection_s1_slot_prob_gate_width,
            selection_rate_control_bands=selection_rate_control_bands,
            selection_s1_hold_rate_control=selection_s1_hold_rate_control,
            selection_s1_hold_rc_gate=selection_s1_hold_rc_gate,
            selection_note_kind_temperature=selection_note_kind_temperature,
            selection_motif_alpha=selection_motif_alpha,
            selection_precision=selection_precision,
            compile_selection_step=compile_selection_step,
            compile_step_inductor=bool(compile_step_inductor),
            selection_hold_lookahead=selection_hold_lookahead,
            selection_mbr_beam=selection_mbr_beam,
            selection_mbr_mode=selection_mbr_mode,
            selection_hold_lookahead_margin=selection_hold_lookahead_margin,
            selection_hold_lookahead_top_m=selection_hold_lookahead_top_m,
            selection_hold_lookahead_diverse_hold_states=(
                selection_hold_lookahead_diverse_hold_states
            ),
            selection_hold_lookahead_beam_config=beam_config,
            seeds=[int(seed) + i for i in range(n_charts)],
            max_batch_size=max(16, min(32, n_charts * validated_n)),
            **stems_kw,
        )

    out_rows: list[list[tuple[str, str]]] = []
    for idx, ((raw_onsets, diff_name, meter_i, td_i), (times_p, codes_p)) in enumerate(
        zip(chart_specs, decoded, strict=True)
    ):
        roll_probs_p = _predict_optional_roll_probs(
            raw_onsets=np.asarray(raw_onsets, dtype=np.float64).reshape(-1),
            times_sec=times_p,
            codes=codes_p,
            difficulty=diff_name,
            meter=int(meter_i),
            target_density=float(td_i),
            audio_path=audio_path,
            bpm=int(bpm),
            beat_grid=beat_grid,
            preloaded=preloaded,
            raw_hold_start_probs=(
                s1_hold_start_probs[idx] if s1_hold_start_probs is not None else None
            ),
            hold_end_probs=(
                s1_hold_end_probs[idx] if s1_hold_end_probs is not None else None
            ),
            jump_probs=s1_jump_probs[idx] if s1_jump_probs is not None else None,
            slot_probs=s1_slot_probs[idx] if s1_slot_probs is not None else None,
            selection_s1_slot_prob_gate=selection_s1_slot_prob_gate,
            selection_s1_slot_prob_gate_width=selection_s1_slot_prob_gate_width,
            motif_alpha=selection_motif_alpha,
            selection_precision=selection_precision,
            compile_selection_step=compile_selection_step,
            selection_roll_threshold=selection_roll_threshold,
            stems48_44k=stems48_44k,
            disallow_sibling_stems48=disallow_sibling_stems48,
        )
        out_rows.append(
            selection_audio.codes_to_note_rows(
                times_p,
                codes_p,
                roll_probs=roll_probs_p,
                roll_threshold=float(selection_roll_threshold),
            )
        )
    return out_rows


__all__ = ["decode_best_of_n_notes_for_charts"]
