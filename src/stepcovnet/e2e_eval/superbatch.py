"""Stage-2 decoding execution and chart-batch scoring for single songs and superbatches."""

from __future__ import annotations

import collections.abc
import concurrent.futures
import contextlib
import contextvars
import pathlib
import time
from typing import Any

import numpy as np

from stepcovnet import beat_tracking, generator
from stepcovnet.e2e_eval import joint_rerank_scorer, scoring, types
from stepcovnet.e2e_eval.sweeps import superbatch_sweep
from stepcovnet.generator import best_of_n_rerank as musicality_rerank
from stepcovnet.musicality import audio as musicality_audio
from stepcovnet.musicality import bt_verifier
from stepcovnet.musicality import verifier as musicality_verifier
from stepcovnet.stage2 import kind_planner
from stepcovnet.stage2.evaluation import sampling
from stepcovnet.stage2.kind_planner import batch as kind_planner_batch

_ACTIVE_SLOT_PROBS_BY_SONG: contextvars.ContextVar[
    collections.abc.Mapping[str, collections.abc.Mapping[str, list[np.ndarray | None]]]
    | None
] = contextvars.ContextVar("_ACTIVE_SLOT_PROBS_BY_SONG", default=None)


@contextlib.contextmanager
def slot_probs_scope(
    slot_probs_by_song: collections.abc.Mapping[
        str, collections.abc.Mapping[str, list[np.ndarray | None]]
    ]
    | None,
) -> collections.abc.Iterator[None]:
    """Temporarily bind precomputed Stage-1 ``slot_probs`` for E2E decoding."""
    token = _ACTIVE_SLOT_PROBS_BY_SONG.set(slot_probs_by_song)
    try:
        yield
    finally:
        _ACTIVE_SLOT_PROBS_BY_SONG.reset(token)


def _resolve_best_of_n_verifier(
    cfg: types.E2eDecodingConfig,
) -> tuple[
    musicality_verifier.MusicalityVerifierConfig,
    bt_verifier.BTVerifierEnsemble | None,
]:
    """Build ``MusicalityVerifierConfig`` and preload cached BT ensemble once."""
    verifier_kw: dict[str, Any] = {
        "best_of_n": int(cfg.selection_best_of_n),
        "learned_verifier_path": cfg.selection_learned_verifier_path,
        "learned_verifier_mode": cfg.selection_learned_verifier_mode,
        "learned_verifier_blend": float(cfg.selection_learned_verifier_blend),
    }
    if cfg.selection_best_of_n_logp_weight is not None:
        verifier_kw["w_logp"] = float(cfg.selection_best_of_n_logp_weight)
    verifier_cfg = musicality_verifier.MusicalityVerifierConfig(
        **verifier_kw
    ).validated()
    active_bt: bt_verifier.BTVerifierEnsemble | None = None
    if (
        verifier_cfg.best_of_n > 1
        and not cfg.selection_greedy
        and float(verifier_cfg.learned_verifier_blend) > 0.0
        and verifier_cfg.learned_verifier_path is not None
    ):
        active_bt, _ = bt_verifier.load_bt_verifier_cached(
            verifier_cfg.learned_verifier_path
        )
    return verifier_cfg, active_bt


def _sm_quantization_stats_from_beats(
    pred_beats: np.ndarray,
    bpm: float,
) -> dict[str, float | int]:
    """Compute StepMania 192-tick/measure stats from precomputed ``pred_beats``."""
    beats = np.asarray(pred_beats, dtype=np.float64).reshape(-1)
    if beats.size == 0:
        return {"sm_tick_collisions": 0, "sm_quant_mae_ms": 0.0}
    min_beat = float(np.min(beats))
    shift_measures = int(np.ceil(-min_beat / 4.0)) if min_beat < -1e-6 else 0
    shifted_beats = beats + 4.0 * float(shift_measures)
    ticks = np.maximum(0, np.rint(shifted_beats * 48.0).astype(int))
    collisions = int(ticks.size - np.unique(ticks).size)
    bpm_f = max(float(bpm), 1.0)
    mae_ms = float(np.mean(np.abs(shifted_beats - ticks / 48.0) * (60000.0 / bpm_f)))
    return {
        "sm_tick_collisions": collisions,
        "sm_quant_mae_ms": mae_ms,
    }


def score_decoded_chart_batch(
    flat_meta: collections.abc.Sequence[
        tuple[
            types.E2eSongGroup,
            str,
            int,
            types.E2eChartGroundTruth,
            beat_tracking.BeatGrid,
        ]
    ],
    decoded_pack: collections.abc.Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    first_seed: int,
    timings: dict[str, float],
    records_by_mode: dict[str, list[dict[str, Any]]],
    counts_by_mode: dict[str, dict[str, list[tuple[int, float, int]]]],
) -> tuple[int, float]:
    """Score decoded charts in a pack batch and accumulate mode records and counts."""
    max_streak = 0
    max_fast_jack = 0.0
    scoped_gt_cache = scoring.get_active_gt_stats_cache()
    gt_cache = scoped_gt_cache if scoped_gt_cache is not None else {}
    scoped_audio_cache = scoring.get_active_musicality_audio_cache()
    audio_cache = scoped_audio_cache if scoped_audio_cache is not None else {}
    disk_cache_dir = scoring.get_active_musicality_audio_cache_dir()

    def _extract_audio(
        path_str: str,
    ) -> musicality_audio.MusicalityAudioFeatures | None:
        if disk_cache_dir is not None:
            return musicality_audio.extract_audio_features_for_musicality(
                path_str, cache_dir=disk_cache_dir
            )
        return musicality_audio.extract_audio_features_for_musicality(path_str)

    # Pre-warm uncached song musicality audio features in parallel (numpy/soundfile/
    # librosa release the GIL; disk cache makes warm loads ~2ms/song).
    t_warm = time.monotonic()
    missing_audio: dict[str, str] = {}
    for song, _mode, _seed_val, _chart, _grid in flat_meta:
        audio_key = str(pathlib.Path(song.audio_path).resolve())
        if audio_key not in audio_cache and audio_key not in missing_audio:
            missing_audio[audio_key] = song.audio_path
    if len(missing_audio) > 1:
        items_missing = list(missing_audio.items())
        n_workers = min(4, len(items_missing))
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
            loaded_feats = list(
                pool.map(lambda item: _extract_audio(item[1]), items_missing)
            )
        for (audio_key, _ap), feats_val in zip(
            items_missing, loaded_feats, strict=True
        ):
            audio_cache[audio_key] = feats_val
        dt_warm = time.monotonic() - t_warm
        timings["scoring_s"] += dt_warm
        present_modes = list(dict.fromkeys(m for _s, m, _sv, _c, _g in flat_meta))
        per_mode_warm = dt_warm / float(len(present_modes))
        for mode in present_modes:
            timings[f"mode_elapsed:{mode}"] += per_mode_warm

    for (song, mode, seed_val, chart, grid), (pred_times, pred_codes) in zip(
        flat_meta, decoded_pack, strict=True
    ):
        t_sc = time.monotonic()
        audio_key = str(pathlib.Path(song.audio_path).resolve())
        if audio_key not in audio_cache:
            audio_cache[audio_key] = _extract_audio(song.audio_path)
        audio_feats = audio_cache[audio_key]
        pred_beats = (
            grid.times_to_beats(pred_times)
            if pred_times.size > 0
            else np.zeros((0,), dtype=np.float64)
        )
        gt_key = (song.song_key, chart.difficulty, chart.meter, id(chart))
        gt_stats = gt_cache.get(gt_key)
        if gt_stats is None:
            gt_stats = scoring.precompute_gt_chart_stats(
                chart.gt_times_sec,
                chart.gt_arrow_codes,
                gt_beats=chart.gt_beats,
                audio_features=audio_feats,
            )
            gt_cache[gt_key] = gt_stats
        rec = scoring.score_generated_chart(
            pred_times,
            pred_codes,
            chart.gt_times_sec,
            chart.gt_arrow_codes,
            pred_beats=pred_beats,
            gt_beats=chart.gt_beats,
            gt_stats=gt_stats,
            audio_features=audio_feats,
        )
        sm_stats = _sm_quantization_stats_from_beats(pred_beats, grid.bpm)
        rec.update(sm_stats)
        rec["song_key"] = song.song_key
        rec["difficulty"] = chart.difficulty
        rec["meter"] = chart.meter
        rec["seed_value"] = int(seed_val)
        records_by_mode[mode].append(rec)
        max_streak = max(max_streak, int(rec.get("max_same_panel_streak", 0)))
        n_fast_pred = (
            int(np.sum(np.diff(pred_beats) <= 0.5001)) if pred_beats.size > 1 else 0
        )
        pred_fj = float(rec.get("fast_jack_rate", 0.0))
        gt_fj = float(rec.get("gt_fast_jack_rate", 0.0))
        if n_fast_pred >= 10:
            eff_fj = (
                min(pred_fj, 0.60)
                if pred_fj > 0.60 and pred_fj <= gt_fj + 0.15
                else pred_fj
            )
            max_fast_jack = max(max_fast_jack, eff_fj)
        if int(seed_val) == first_seed:
            counts_by_mode[mode][song.song_key].append(
                (chart.meter, chart.target_density, int(rec["n_pred_steps"]))
            )
        dt_sc = time.monotonic() - t_sc
        timings["scoring_s"] += dt_sc
        timings[f"mode_elapsed:{mode}"] += dt_sc
    return max_streak, max_fast_jack


def evaluate_superbatch_with_decoding(
    items: collections.abc.Sequence[types.Phase2Item],
    *,
    modes: collections.abc.Sequence[str],
    cfg: types.E2eDecodingConfig,
    seed_list: tuple[int, ...],
    preloaded_per_song: collections.abc.Sequence[generator.PreloadedSelectionAudio],
    arrow_model: Any,
    max_batch_size: int,
    timings: dict[str, float],
    records_by_mode: dict[str, list[dict[str, Any]]],
    counts_by_mode: dict[str, dict[str, list[tuple[int, float, int]]]],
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
    slot_prob_grids_by_song: collections.abc.Mapping[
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
) -> tuple[float, int, int, int, float]:
    """Decode and score 1+ same-bucket songs in a single Stage-2 super-batch call."""
    eff_slot_by_song = (
        slot_probs_by_song
        if slot_probs_by_song is not None
        else _ACTIVE_SLOT_PROBS_BY_SONG.get()
    )
    if len(items) == 1:
        song, grids_by_mode, onsets_by_mode = items[0]
        return evaluate_song_with_decoding(
            song,
            modes=modes,
            cfg=cfg,
            seed_list=seed_list,
            grids_by_mode=grids_by_mode,
            onsets_by_mode=onsets_by_mode,
            preloaded=preloaded_per_song[0],
            arrow_model=arrow_model,
            max_batch_size=max_batch_size,
            timings=timings,
            records_by_mode=records_by_mode,
            counts_by_mode=counts_by_mode,
            compile_step_inductor=compile_step_inductor,
            hold_probs_by_mode=(
                hold_probs_by_song.get(song.song_key)
                if hold_probs_by_song is not None
                else None
            ),
            hold_end_probs_by_mode=(
                hold_end_probs_by_song.get(song.song_key)
                if hold_end_probs_by_song is not None
                else None
            ),
            jump_probs_by_mode=(
                jump_probs_by_song.get(song.song_key)
                if jump_probs_by_song is not None
                else None
            ),
            slot_probs_by_mode=(
                eff_slot_by_song.get(song.song_key)
                if eff_slot_by_song is not None
                else None
            ),
            slot_prob_grids_by_mode=(
                slot_prob_grids_by_song.get(song.song_key)
                if slot_prob_grids_by_song is not None
                else None
            ),
            stems48_44k_by_mode=(
                stems48_44k_by_song.get(song.song_key)
                if stems48_44k_by_song is not None
                else None
            ),
            accomp_hpss48_by_mode=(
                accomp_hpss48_by_song.get(song.song_key)
                if accomp_hpss48_by_song is not None
                else None
            ),
            spectral48_44k_by_mode=(
                spectral48_44k_by_song.get(song.song_key)
                if spectral48_44k_by_song is not None
                else None
            ),
        )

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
    flat_meta: list[
        tuple[
            types.E2eSongGroup,
            str,
            int,
            types.E2eChartGroundTruth,
            beat_tracking.BeatGrid,
        ]
    ] = []
    s2a_pending_inputs: list[kind_planner_batch.KindPlannerChartInput] = []
    s2a_pending_flat_ranges: list[tuple[int, int]] = []
    use_batched_s2a = bool(
        cfg.selection_kind_planner_path
        and kind_planner.predict_chart_kind_priors_and_posteriors
        is kind_planner._UNPATCHED_PREDICT_CHART_KIND
    )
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
            eff_slot_by_song.get(song.song_key)
            if eff_slot_by_song is not None
            else None
        )
        song_slot_grids_by_mode = (
            slot_prob_grids_by_song.get(song.song_key)
            if slot_prob_grids_by_song is not None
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
        song_muq = (
            superbatch_sweep.resolve_song_muq_for_kind_planner(
                preloaded, song.audio_path, use_mert_cache=cfg.use_mert_cache
            )
            if cfg.selection_kind_planner_path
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
            mode_slot_grids = (
                song_slot_grids_by_mode.get(mode)
                if song_slot_grids_by_mode is not None
                else None
            )
            for chart_idx, chart in enumerate(song.charts):
                orig_onsets = chart_onsets[chart_idx]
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
                    if (
                        sp_raw is not None
                        and int(sp_raw.shape[0]) == int(orig_onsets.size)
                    )
                    else None
                )
                onsets, hp_i, he_i, jp_i, sp_i = (
                    joint_rerank_scorer.maybe_rerank_and_align_chart(
                        mode=mode,
                        cfg=cfg,
                        chart_idx=chart_idx,
                        chart=chart,
                        song_audio_path=song.audio_path,
                        grid=grid,
                        arrow_model=arrow_model,
                        preloaded=preloaded,
                        mode_slot_grids=mode_slot_grids,
                        orig_onsets=orig_onsets,
                        hp_i=hp_i,
                        he_i=he_i,
                        jp_i=jp_i,
                        sp_i=sp_i,
                    )
                )
                post_i: np.ndarray | None = None
                if cfg.selection_kind_planner_path:
                    if use_batched_s2a:
                        s2a_pending_inputs.append(
                            kind_planner_batch.KindPlannerChartInput(
                                times_sec=onsets,
                                beat_grid=grid,
                                audio_path=song.audio_path,
                                difficulty=chart.difficulty,
                                meter=chart.meter,
                                target_density=chart.target_density,
                                stems48=mode_stems48,
                                accomp_hpss48=mode_accomp_hpss48,
                                spectral48_44k=mode_spectral48_44k,
                                song_muq=song_muq,
                            )
                        )
                        start_flat = len(flat_specs)
                        s2a_pending_flat_ranges.append(
                            (start_flat, start_flat + len(seed_list))
                        )
                    else:
                        extra_s2a_kw: dict[str, Any] = {}
                        if mode_accomp_hpss48 is not None:
                            extra_s2a_kw["accomp_hpss48"] = mode_accomp_hpss48
                        if mode_spectral48_44k is not None:
                            extra_s2a_kw["spectral48_44k"] = mode_spectral48_44k
                        s2a_hp, s2a_he, s2a_jp, post_i = (
                            kind_planner.predict_chart_kind_priors_and_posteriors(
                                cfg.selection_kind_planner_path,
                                times_sec=onsets,
                                beat_grid=grid,
                                audio_path=song.audio_path,
                                difficulty=chart.difficulty,
                                meter=chart.meter,
                                target_density=chart.target_density,
                                stems48=mode_stems48,
                                song_muq=song_muq,
                                **extra_s2a_kw,
                            )
                        )
                        if not cfg.keep_s1_priors_with_kind_planner():
                            hp_i, he_i, jp_i = s2a_hp, s2a_he, s2a_jp
                for seed_val in seed_list:
                    flat_specs.append(
                        (onsets, chart.difficulty, chart.meter, chart.target_density)
                    )
                    flat_grids.append(grid)
                    flat_seeds.append(int(seed_val) + chart_idx)
                    flat_audio_paths.append(song.audio_path)
                    flat_preloaded.append(preloaded)
                    flat_holds.append(hp_i)
                    flat_hold_ends.append(he_i)
                    flat_jumps.append(jp_i)
                    flat_slots.append(sp_i)
                    flat_stage2a_posteriors.append(post_i)
                    flat_stems48.append(mode_stems48)
                    flat_disallow_sibling_stems48.append(
                        mode not in (types.MODE_ORACLE_GRID, types.MODE_ORACLE_ONSETS)
                    )
                    flat_meta.append((song, mode, int(seed_val), chart, grid))

    if s2a_pending_inputs and cfg.selection_kind_planner_path:
        s2a_outputs = (
            kind_planner_batch.predict_charts_kind_priors_and_posteriors_batched(
                cfg.selection_kind_planner_path,
                s2a_pending_inputs,
            )
        )
        replace_priors = not cfg.keep_s1_priors_with_kind_planner()
        for (start_flat, end_flat), (s2a_hp, s2a_he, s2a_jp, post_i) in zip(
            s2a_pending_flat_ranges, s2a_outputs, strict=True
        ):
            for flat_i in range(start_flat, end_flat):
                flat_stage2a_posteriors[flat_i] = post_i
                if replace_priors:
                    flat_holds[flat_i] = s2a_hp
                    flat_hold_ends[flat_i] = s2a_he
                    flat_jumps[flat_i] = s2a_jp

    if not flat_specs:
        return (0.0, 0, 0, 0, 0.0)

    first_song = items[0][0]
    first_grid = items[0][1][modes[0]]
    first_bpm = max(1, min(9999, int(round(first_grid.bpm))))
    t_s2 = time.monotonic()
    hold_kw: dict[str, Any] = {}
    if any(h is not None for h in flat_holds):
        hold_kw["s1_hold_start_probs"] = flat_holds
        hold_kw["selection_s1_hold_prior_alpha"] = cfg.selection_s1_hold_prior_alpha
        hold_kw["selection_s1_hold_prior_center"] = cfg.selection_s1_hold_prior_center
    if any(he is not None for he in flat_hold_ends):
        hold_kw["s1_hold_end_probs"] = flat_hold_ends
        hold_kw["s1_hold_end_alpha"] = cfg.s1_hold_end_alpha
        hold_kw["s1_hold_end_center"] = cfg.s1_hold_end_center
    if any(jp is not None for jp in flat_jumps):
        hold_kw["s1_jump_probs"] = flat_jumps
        hold_kw["selection_s1_jump_prior_alpha"] = cfg.selection_s1_jump_prior_alpha
        hold_kw["selection_s1_jump_prior_center"] = cfg.selection_s1_jump_prior_center
    if any(sp is not None for sp in flat_slots):
        hold_kw["s1_slot_probs"] = flat_slots
    if any(p is not None for p in flat_stage2a_posteriors):
        hold_kw["stage2a_posteriors"] = flat_stage2a_posteriors
    if any(s is not None for s in flat_stems48):
        hold_kw["stems48_44k_list"] = flat_stems48
    if any(flat_disallow_sibling_stems48):
        hold_kw["disallow_sibling_stems48_list"] = flat_disallow_sibling_stems48
    if float(cfg.selection_kind_planner_logodds_beta) > 0.0:
        hold_kw["selection_kind_planner_logodds_beta"] = (
            cfg.selection_kind_planner_logodds_beta
        )
    if float(cfg.selection_kind_planner_pool_weight) > 0.0:
        hold_kw["selection_kind_planner_pool_weight"] = (
            cfg.selection_kind_planner_pool_weight
        )
    if (
        str(cfg.selection_kind_planner_pool_mode).strip().lower()
        != sampling.DEFAULT_S2A_POOL_MODE
    ):
        hold_kw["selection_kind_planner_pool_mode"] = (
            cfg.selection_kind_planner_pool_mode
        )
    if float(cfg.selection_extreme_twist_penalty) != 0.0:
        hold_kw["selection_extreme_twist_penalty"] = cfg.selection_extreme_twist_penalty
    with contextlib.ExitStack() as scope_stack:
        if float(cfg.selection_stream_jump_damping) > 0.0:
            scope_stack.enter_context(
                sampling.stream_jump_damping_scope(cfg.selection_stream_jump_damping)
            )
        ft_cur = sampling.get_active_fast_transition_guard()
        eff_fj = (
            cfg.selection_fast_jack_penalty
            if cfg.selection_fast_jack_penalty is not None
            else ft_cur.fast_jack_penalty
        )
        eff_fjo = (
            cfg.selection_fast_jump_overlap_penalty
            if cfg.selection_fast_jump_overlap_penalty is not None
            else ft_cur.fast_jump_overlap_penalty
        )
        scope_stack.enter_context(
            sampling.fast_transition_guard_scope(
                fast_jack_penalty=eff_fj,
                fast_jump_overlap_penalty=eff_fjo,
                max_dt_sec=(
                    sampling.validate_fast_jack_max_ms(cfg.selection_fast_jack_max_ms)
                    / sampling.fourgram_guard.MS_PER_SEC
                ),
            )
        )
        scope_stack.enter_context(
            sampling.fourgram_rep_guard_scope(
                penalty=cfg.selection_fourgram_rep_penalty
            )
        )
        tg_cur = sampling.get_active_trill_guard()
        scope_stack.enter_context(
            sampling.trill_guard_scope(
                penalty=cfg.selection_trill_penalty,
                min_run=tg_cur.min_run,
                max_penalty=tg_cur.max_penalty,
            )
        )
        cg_cur = sampling.get_active_cycle_guard()
        scope_stack.enter_context(
            sampling.cycle_guard_scope(
                penalty=cfg.selection_cycle_penalty,
                min_period=cg_cur.min_period,
                max_period=cg_cur.max_period,
                min_run=cg_cur.min_run,
                min_extra=cg_cur.min_extra,
                max_penalty=cg_cur.max_penalty,
            )
        )
        scope_stack.enter_context(
            sampling.s2a_jump_logodds_scope(
                cfg.selection_kind_planner_jump_logodds_beta
            )
        )
        scope_stack.enter_context(
            sampling.drum_repeat_guard_scope(
                enabled=bool(cfg.selection_drum_repeat_guard),
                jack_bonus=float(cfg.selection_drum_repeat_jack_bonus),
            )
        )
        verifier_cfg, active_bt = _resolve_best_of_n_verifier(cfg)
        if scoring.get_active_musicality_audio_cache() is None:
            scope_stack.enter_context(scoring.musicality_audio_cache_scope())
        decode_pack_fn = (
            (
                lambda specs, **kw: musicality_rerank.decode_pack_with_best_of_n(
                    specs,
                    verifier_config=verifier_cfg,
                    learned_verifier=active_bt,
                    **kw,
                )
            )
            if verifier_cfg.best_of_n > 1
            else generator.decode_pack_arrows_for_onsets
        )
        decoded_pack = decode_pack_fn(
            flat_specs,
            arrow_model=arrow_model,
            audio_path=first_song.audio_path,
            bpm=first_bpm,
            beat_grid=first_grid,
            beat_grids=flat_grids,
            audio_paths=flat_audio_paths,
            preloaded_audios=flat_preloaded,
            use_mert_cache=cfg.use_mert_cache,
            selection_greedy=cfg.selection_greedy,
            selection_temperature=cfg.selection_temperature,
            selection_note_kind_temperature=cfg.selection_note_kind_temperature,
            selection_top_p=cfg.selection_top_p,
            selection_kind_preserving_top_p=cfg.selection_kind_preserving_top_p,
            selection_hold_bias=cfg.selection_hold_bias,
            selection_rep_penalty=cfg.selection_rep_penalty,
            selection_rate_control=cfg.selection_rate_control,
            selection_crossover_penalty=cfg.selection_crossover_penalty,
            selection_crossover_deadband=cfg.selection_crossover_deadband,
            selection_doublestep_penalty=cfg.selection_doublestep_penalty,
            selection_hold_chain_penalty=cfg.selection_hold_chain_penalty,
            selection_streak_penalty=cfg.selection_streak_penalty,
            selection_hold_dur_decode_weight=cfg.selection_hold_dur_decode_weight,
            selection_s1_hold_prior_per_diff=cfg.selection_s1_hold_prior_per_diff,
            selection_s1_hold_prior_jump_guard=cfg.selection_s1_hold_prior_jump_guard,
            selection_s1_slot_prob_gate=cfg.selection_s1_slot_prob_gate,
            selection_s1_slot_prob_gate_width=cfg.selection_s1_slot_prob_gate_width,
            selection_rate_control_bands=cfg.selection_rate_control_bands,
            selection_s1_hold_rate_control=cfg.selection_s1_hold_rate_control,
            selection_s1_hold_rc_gate=cfg.selection_s1_hold_rc_gate,
            selection_motif_alpha=cfg.selection_motif_alpha,
            selection_precision=cfg.selection_precision,
            compile_selection_step=cfg.compile_selection_step,
            compile_step_inductor=compile_step_inductor,
            selection_weight_int8=cfg.selection_weight_int8,
            selection_hold_lookahead=cfg.selection_hold_lookahead,
            selection_mbr_beam=cfg.selection_mbr_beam,
            selection_mbr_mode=cfg.selection_mbr_mode,
            selection_hold_lookahead_margin=cfg.selection_hold_lookahead_margin,
            selection_hold_lookahead_top_m=cfg.selection_hold_lookahead_top_m,
            selection_hold_lookahead_diverse_hold_states=(
                cfg.selection_hold_lookahead_diverse_hold_states
            ),
            selection_hold_lookahead_beam_t_nk=cfg.selection_hold_lookahead_beam_t_nk,
            selection_hold_lookahead_trigger_kinds=(
                cfg.selection_hold_lookahead_trigger_kinds
            ),
            selection_hold_lookahead_diverse_kinds=(
                cfg.selection_hold_lookahead_diverse_kinds
            ),
            selection_hold_lookahead_biomech_w=cfg.selection_hold_lookahead_biomech_w,
            selection_hold_lookahead_motif_alpha=(
                cfg.selection_hold_lookahead_motif_alpha
            ),
            seeds=flat_seeds,
            max_batch_size=max_batch_size,
            **hold_kw,
        )
    dt_s2 = time.monotonic() - t_s2
    timings["stage2_s"] += dt_s2
    per_mode_s2 = dt_s2 / float(len(modes))
    for mode in modes:
        timings[f"mode_elapsed:{mode}"] += per_mode_s2

    max_steps = max((int(spec[0].size) for spec in flat_specs), default=0)
    batch_max_streak, batch_max_fast_jack = score_decoded_chart_batch(
        flat_meta,
        decoded_pack,
        first_seed=int(seed_list[0]),
        timings=timings,
        records_by_mode=records_by_mode,
        counts_by_mode=counts_by_mode,
    )
    return (
        dt_s2,
        len(flat_specs),
        max_steps,
        batch_max_streak,
        batch_max_fast_jack,
    )


def evaluate_song_with_decoding(
    song: types.E2eSongGroup,
    *,
    modes: collections.abc.Sequence[str],
    cfg: types.E2eDecodingConfig,
    seed_list: tuple[int, ...],
    grids_by_mode: dict[str, beat_tracking.BeatGrid],
    onsets_by_mode: dict[str, list[np.ndarray]],
    preloaded: generator.PreloadedSelectionAudio,
    arrow_model: Any,
    max_batch_size: int = 16,
    timings: dict[str, float],
    records_by_mode: dict[str, list[dict[str, Any]]],
    counts_by_mode: dict[str, dict[str, list[tuple[int, float, int]]]],
    compile_step_inductor: bool = False,
    hold_probs_by_mode: collections.abc.Mapping[str, list[np.ndarray | None]]
    | None = None,
    hold_end_probs_by_mode: collections.abc.Mapping[str, list[np.ndarray | None]]
    | None = None,
    jump_probs_by_mode: collections.abc.Mapping[str, list[np.ndarray | None]]
    | None = None,
    slot_probs_by_mode: collections.abc.Mapping[str, list[np.ndarray | None]]
    | None = None,
    slot_prob_grids_by_mode: collections.abc.Mapping[str, list[np.ndarray | None]]
    | None = None,
    stems48_44k_by_mode: collections.abc.Mapping[str, np.ndarray | None] | None = None,
    accomp_hpss48_by_mode: collections.abc.Mapping[str, np.ndarray | None]
    | None = None,
    spectral48_44k_by_mode: collections.abc.Mapping[str, np.ndarray | None]
    | None = None,
) -> tuple[float, int, int, int, float]:
    """Decode and score one song across ``modes`` and ``seed_list`` in one Stage-2 call."""
    if not modes or not seed_list or not song.charts:
        return (0.0, 0, 0, 0, 0.0)
    eff_slot_by_mode = slot_probs_by_mode
    if eff_slot_by_mode is None:
        scoped_slots = _ACTIVE_SLOT_PROBS_BY_SONG.get()
        if scoped_slots is not None:
            eff_slot_by_mode = scoped_slots.get(song.song_key)

    flat_specs: list[tuple[np.ndarray, str, int, float]] = []
    flat_grids: list[beat_tracking.BeatGrid | None] = []
    flat_seeds: list[int] = []
    flat_holds: list[np.ndarray | None] = []
    flat_hold_ends: list[np.ndarray | None] = []
    flat_jumps: list[np.ndarray | None] = []
    flat_slots: list[np.ndarray | None] = []
    flat_stage2a_posteriors: list[np.ndarray | None] = []
    flat_stems48: list[np.ndarray | None] = []
    flat_disallow_sibling_stems48: list[bool] = []
    flat_meta: list[
        tuple[
            types.E2eSongGroup,
            str,
            int,
            types.E2eChartGroundTruth,
            beat_tracking.BeatGrid,
        ]
    ] = []
    song_muq = (
        superbatch_sweep.resolve_song_muq_for_kind_planner(
            preloaded, song.audio_path, use_mert_cache=cfg.use_mert_cache
        )
        if cfg.selection_kind_planner_path
        else None
    )
    for mode in modes:
        grid = grids_by_mode[mode]
        chart_onsets = onsets_by_mode[mode]
        mode_holds = (
            hold_probs_by_mode.get(mode) if hold_probs_by_mode is not None else None
        )
        mode_hold_ends = (
            hold_end_probs_by_mode.get(mode)
            if hold_end_probs_by_mode is not None
            else None
        )
        mode_jumps = (
            jump_probs_by_mode.get(mode) if jump_probs_by_mode is not None else None
        )
        mode_slots = (
            eff_slot_by_mode.get(mode) if eff_slot_by_mode is not None else None
        )
        mode_slot_grids = (
            slot_prob_grids_by_mode.get(mode)
            if slot_prob_grids_by_mode is not None
            else None
        )
        mode_stems48 = (
            stems48_44k_by_mode.get(mode) if stems48_44k_by_mode is not None else None
        )
        mode_accomp_hpss48 = (
            accomp_hpss48_by_mode.get(mode)
            if accomp_hpss48_by_mode is not None
            else None
        )
        mode_spectral48_44k = (
            spectral48_44k_by_mode.get(mode)
            if spectral48_44k_by_mode is not None
            else None
        )
        for chart_idx, (chart, orig_onsets) in enumerate(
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
                if (
                    sp_raw is not None and int(sp_raw.shape[0]) == int(orig_onsets.size)
                )
                else None
            )
            onsets, hp_i, he_i, jp_i, sp_i = (
                joint_rerank_scorer.maybe_rerank_and_align_chart(
                    mode=mode,
                    cfg=cfg,
                    chart_idx=chart_idx,
                    chart=chart,
                    song_audio_path=song.audio_path,
                    grid=grid,
                    arrow_model=arrow_model,
                    preloaded=preloaded,
                    mode_slot_grids=mode_slot_grids,
                    orig_onsets=orig_onsets,
                    hp_i=hp_i,
                    he_i=he_i,
                    jp_i=jp_i,
                    sp_i=sp_i,
                )
            )
            post_i: np.ndarray | None = None
            if cfg.selection_kind_planner_path:
                extra_s2a_kw: dict[str, Any] = {}
                if mode_accomp_hpss48 is not None:
                    extra_s2a_kw["accomp_hpss48"] = mode_accomp_hpss48
                if mode_spectral48_44k is not None:
                    extra_s2a_kw["spectral48_44k"] = mode_spectral48_44k
                s2a_hp, s2a_he, s2a_jp, post_i = (
                    kind_planner.predict_chart_kind_priors_and_posteriors(
                        cfg.selection_kind_planner_path,
                        times_sec=onsets,
                        beat_grid=grid,
                        audio_path=song.audio_path,
                        difficulty=chart.difficulty,
                        meter=chart.meter,
                        target_density=chart.target_density,
                        stems48=mode_stems48,
                        song_muq=song_muq,
                        **extra_s2a_kw,
                    )
                )
                if not cfg.keep_s1_priors_with_kind_planner():
                    hp_i, he_i, jp_i = s2a_hp, s2a_he, s2a_jp
            for seed_val in seed_list:
                flat_specs.append(
                    (onsets, chart.difficulty, chart.meter, chart.target_density)
                )
                flat_grids.append(grid)
                flat_seeds.append(int(seed_val) + chart_idx)
                flat_holds.append(hp_i)
                flat_hold_ends.append(he_i)
                flat_jumps.append(jp_i)
                flat_slots.append(sp_i)
                flat_stage2a_posteriors.append(post_i)
                flat_stems48.append(mode_stems48)
                flat_disallow_sibling_stems48.append(
                    mode not in (types.MODE_ORACLE_GRID, types.MODE_ORACLE_ONSETS)
                )
                flat_meta.append((song, mode, int(seed_val), chart, grid))

    first_grid = grids_by_mode[modes[0]]
    first_bpm = max(1, min(9999, int(round(first_grid.bpm))))
    t_s2 = time.monotonic()
    hold_kw: dict[str, Any] = {}
    if any(h is not None for h in flat_holds):
        hold_kw["s1_hold_start_probs"] = flat_holds
        hold_kw["selection_s1_hold_prior_alpha"] = cfg.selection_s1_hold_prior_alpha
        hold_kw["selection_s1_hold_prior_center"] = cfg.selection_s1_hold_prior_center
    if any(he is not None for he in flat_hold_ends):
        hold_kw["s1_hold_end_probs"] = flat_hold_ends
        hold_kw["s1_hold_end_alpha"] = cfg.s1_hold_end_alpha
        hold_kw["s1_hold_end_center"] = cfg.s1_hold_end_center
    if any(jp is not None for jp in flat_jumps):
        hold_kw["s1_jump_probs"] = flat_jumps
        hold_kw["selection_s1_jump_prior_alpha"] = cfg.selection_s1_jump_prior_alpha
        hold_kw["selection_s1_jump_prior_center"] = cfg.selection_s1_jump_prior_center
    if any(sp is not None for sp in flat_slots):
        hold_kw["s1_slot_probs"] = flat_slots
    if any(p is not None for p in flat_stage2a_posteriors):
        hold_kw["stage2a_posteriors"] = flat_stage2a_posteriors
    if any(s is not None for s in flat_stems48):
        hold_kw["stems48_44k_list"] = flat_stems48
    if any(flat_disallow_sibling_stems48):
        hold_kw["disallow_sibling_stems48_list"] = flat_disallow_sibling_stems48
    if float(cfg.selection_kind_planner_logodds_beta) > 0.0:
        hold_kw["selection_kind_planner_logodds_beta"] = (
            cfg.selection_kind_planner_logodds_beta
        )
    if float(cfg.selection_kind_planner_pool_weight) > 0.0:
        hold_kw["selection_kind_planner_pool_weight"] = (
            cfg.selection_kind_planner_pool_weight
        )
    if (
        str(cfg.selection_kind_planner_pool_mode).strip().lower()
        != sampling.DEFAULT_S2A_POOL_MODE
    ):
        hold_kw["selection_kind_planner_pool_mode"] = (
            cfg.selection_kind_planner_pool_mode
        )
    if float(cfg.selection_extreme_twist_penalty) != 0.0:
        hold_kw["selection_extreme_twist_penalty"] = cfg.selection_extreme_twist_penalty
    with contextlib.ExitStack() as scope_stack:
        if float(cfg.selection_stream_jump_damping) > 0.0:
            scope_stack.enter_context(
                sampling.stream_jump_damping_scope(cfg.selection_stream_jump_damping)
            )
        ft_cur = sampling.get_active_fast_transition_guard()
        eff_fj = (
            cfg.selection_fast_jack_penalty
            if cfg.selection_fast_jack_penalty is not None
            else ft_cur.fast_jack_penalty
        )
        eff_fjo = (
            cfg.selection_fast_jump_overlap_penalty
            if cfg.selection_fast_jump_overlap_penalty is not None
            else ft_cur.fast_jump_overlap_penalty
        )
        scope_stack.enter_context(
            sampling.fast_transition_guard_scope(
                fast_jack_penalty=eff_fj,
                fast_jump_overlap_penalty=eff_fjo,
                max_dt_sec=(
                    sampling.validate_fast_jack_max_ms(cfg.selection_fast_jack_max_ms)
                    / sampling.fourgram_guard.MS_PER_SEC
                ),
            )
        )
        scope_stack.enter_context(
            sampling.fourgram_rep_guard_scope(
                penalty=cfg.selection_fourgram_rep_penalty
            )
        )
        tg_cur = sampling.get_active_trill_guard()
        scope_stack.enter_context(
            sampling.trill_guard_scope(
                penalty=cfg.selection_trill_penalty,
                min_run=tg_cur.min_run,
                max_penalty=tg_cur.max_penalty,
            )
        )
        cg_cur = sampling.get_active_cycle_guard()
        scope_stack.enter_context(
            sampling.cycle_guard_scope(
                penalty=cfg.selection_cycle_penalty,
                min_period=cg_cur.min_period,
                max_period=cg_cur.max_period,
                min_run=cg_cur.min_run,
                min_extra=cg_cur.min_extra,
                max_penalty=cg_cur.max_penalty,
            )
        )
        scope_stack.enter_context(
            sampling.s2a_jump_logodds_scope(
                cfg.selection_kind_planner_jump_logodds_beta
            )
        )
        scope_stack.enter_context(
            sampling.drum_repeat_guard_scope(
                enabled=bool(cfg.selection_drum_repeat_guard),
                jack_bonus=float(cfg.selection_drum_repeat_jack_bonus),
            )
        )
        verifier_cfg, active_bt = _resolve_best_of_n_verifier(cfg)
        if scoring.get_active_musicality_audio_cache() is None:
            scope_stack.enter_context(scoring.musicality_audio_cache_scope())
        decode_pack_fn = (
            (
                lambda specs, **kw: musicality_rerank.decode_pack_with_best_of_n(
                    specs,
                    verifier_config=verifier_cfg,
                    learned_verifier=active_bt,
                    **kw,
                )
            )
            if verifier_cfg.best_of_n > 1
            else generator.decode_pack_arrows_for_onsets
        )
        decoded_pack = decode_pack_fn(
            flat_specs,
            arrow_model=arrow_model,
            audio_path=song.audio_path,
            bpm=first_bpm,
            beat_grid=first_grid,
            beat_grids=flat_grids,
            preloaded_audio=preloaded,
            use_mert_cache=cfg.use_mert_cache,
            selection_greedy=cfg.selection_greedy,
            selection_temperature=cfg.selection_temperature,
            selection_note_kind_temperature=cfg.selection_note_kind_temperature,
            selection_top_p=cfg.selection_top_p,
            selection_kind_preserving_top_p=cfg.selection_kind_preserving_top_p,
            selection_hold_bias=cfg.selection_hold_bias,
            selection_rep_penalty=cfg.selection_rep_penalty,
            selection_rate_control=cfg.selection_rate_control,
            selection_crossover_penalty=cfg.selection_crossover_penalty,
            selection_crossover_deadband=cfg.selection_crossover_deadband,
            selection_doublestep_penalty=cfg.selection_doublestep_penalty,
            selection_hold_chain_penalty=cfg.selection_hold_chain_penalty,
            selection_streak_penalty=cfg.selection_streak_penalty,
            selection_hold_dur_decode_weight=cfg.selection_hold_dur_decode_weight,
            selection_s1_hold_prior_per_diff=cfg.selection_s1_hold_prior_per_diff,
            selection_s1_hold_prior_jump_guard=cfg.selection_s1_hold_prior_jump_guard,
            selection_s1_slot_prob_gate=cfg.selection_s1_slot_prob_gate,
            selection_s1_slot_prob_gate_width=cfg.selection_s1_slot_prob_gate_width,
            selection_rate_control_bands=cfg.selection_rate_control_bands,
            selection_s1_hold_rate_control=cfg.selection_s1_hold_rate_control,
            selection_s1_hold_rc_gate=cfg.selection_s1_hold_rc_gate,
            selection_motif_alpha=cfg.selection_motif_alpha,
            selection_precision=cfg.selection_precision,
            compile_selection_step=cfg.compile_selection_step,
            compile_step_inductor=compile_step_inductor,
            selection_weight_int8=cfg.selection_weight_int8,
            selection_hold_lookahead=cfg.selection_hold_lookahead,
            selection_mbr_beam=cfg.selection_mbr_beam,
            selection_mbr_mode=cfg.selection_mbr_mode,
            selection_hold_lookahead_margin=cfg.selection_hold_lookahead_margin,
            selection_hold_lookahead_top_m=cfg.selection_hold_lookahead_top_m,
            selection_hold_lookahead_diverse_hold_states=(
                cfg.selection_hold_lookahead_diverse_hold_states
            ),
            selection_hold_lookahead_beam_t_nk=cfg.selection_hold_lookahead_beam_t_nk,
            selection_hold_lookahead_trigger_kinds=(
                cfg.selection_hold_lookahead_trigger_kinds
            ),
            selection_hold_lookahead_diverse_kinds=(
                cfg.selection_hold_lookahead_diverse_kinds
            ),
            selection_hold_lookahead_biomech_w=cfg.selection_hold_lookahead_biomech_w,
            selection_hold_lookahead_motif_alpha=(
                cfg.selection_hold_lookahead_motif_alpha
            ),
            seeds=flat_seeds,
            max_batch_size=max_batch_size,
            **hold_kw,
        )
    dt_s2 = time.monotonic() - t_s2
    timings["stage2_s"] += dt_s2
    per_mode_s2 = dt_s2 / float(len(modes))
    for mode in modes:
        timings[f"mode_elapsed:{mode}"] += per_mode_s2

    max_steps = max((int(spec[0].size) for spec in flat_specs), default=0)
    song_max_streak, song_max_fast_jack = score_decoded_chart_batch(
        flat_meta,
        decoded_pack,
        first_seed=int(seed_list[0]),
        timings=timings,
        records_by_mode=records_by_mode,
        counts_by_mode=counts_by_mode,
    )
    return (dt_s2, len(flat_specs), max_steps, song_max_streak, song_max_fast_jack)


_cand_decoding_overrides = superbatch_sweep.cand_decoding_overrides


def evaluate_sweep_superbatch(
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
) -> tuple[float, int, int, int, float]:
    """Decode and score 1+ songs across all sweep candidates in packed super-batches."""
    eff_slot_by_song = (
        slot_probs_by_song
        if slot_probs_by_song is not None
        else _ACTIVE_SLOT_PROBS_BY_SONG.get()
    )
    return superbatch_sweep.evaluate_sweep_superbatch_impl(
        items,
        modes=modes,
        decoding_configs=decoding_configs,
        seeds_per_cand=seeds_per_cand,
        preloaded_per_song=preloaded_per_song,
        arrow_model=arrow_model,
        max_batch_size=max_batch_size,
        timings_list=timings_list,
        records_list=records_list,
        counts_list=counts_list,
        compile_step_inductor=compile_step_inductor,
        hold_probs_by_song=hold_probs_by_song,
        hold_end_probs_by_song=hold_end_probs_by_song,
        jump_probs_by_song=jump_probs_by_song,
        slot_probs_by_song=eff_slot_by_song,
        stems48_44k_by_song=stems48_44k_by_song,
        accomp_hpss48_by_song=accomp_hpss48_by_song,
        spectral48_44k_by_song=spectral48_44k_by_song,
        score_fn=score_decoded_chart_batch,
    )


__all__ = [
    "evaluate_song_with_decoding",
    "evaluate_superbatch_with_decoding",
    "evaluate_sweep_superbatch",
    "score_decoded_chart_batch",
    "slot_probs_scope",
]
