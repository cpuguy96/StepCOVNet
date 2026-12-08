"""Stage-2 decoding execution and chart-batch scoring for single songs and superbatches."""

from __future__ import annotations

import collections.abc
import contextlib
import contextvars
import time
from typing import Any

import numpy as np

from stepcovnet import beat_tracking, generator
from stepcovnet.e2e_eval import diagnostics, scoring, types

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
    for (song, mode, seed_val, chart, grid), (pred_times, pred_codes) in zip(
        flat_meta, decoded_pack, strict=True
    ):
        t_sc = time.monotonic()
        pred_beats = (
            grid.times_to_beats(pred_times)
            if pred_times.size > 0
            else np.zeros((0,), dtype=np.float64)
        )
        rec = scoring.score_generated_chart(
            pred_times,
            pred_codes,
            chart.gt_times_sec,
            chart.gt_arrow_codes,
            pred_beats=pred_beats,
            gt_beats=chart.gt_beats,
        )
        sm_stats = diagnostics.compute_sm_quantization_stats(pred_times, grid)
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
    slot_probs_by_song: collections.abc.Mapping[
        str, collections.abc.Mapping[str, list[np.ndarray | None]]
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
            slot_probs_by_mode=(
                eff_slot_by_song.get(song.song_key)
                if eff_slot_by_song is not None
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
    flat_slots: list[np.ndarray | None] = []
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
        song_slots_by_mode = (
            eff_slot_by_song.get(song.song_key)
            if eff_slot_by_song is not None
            else None
        )
        for mode in modes:
            grid = grids_by_mode[mode]
            chart_onsets = onsets_by_mode[mode]
            mode_holds = (
                song_holds_by_mode.get(mode) if song_holds_by_mode is not None else None
            )
            mode_hold_ends = (
                song_hold_ends_by_mode.get(mode)
                if song_hold_ends_by_mode is not None
                else None
            )
            mode_slots = (
                song_slots_by_mode.get(mode) if song_slots_by_mode is not None else None
            )
            for chart_idx, chart in enumerate(song.charts):
                onsets = chart_onsets[chart_idx]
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
                    flat_slots.append(sp_i)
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
        hold_kw["selection_s1_hold_prior_alpha"] = cfg.selection_s1_hold_prior_alpha
        hold_kw["selection_s1_hold_prior_center"] = cfg.selection_s1_hold_prior_center
    if any(he is not None for he in flat_hold_ends):
        hold_kw["s1_hold_end_probs"] = flat_hold_ends
        hold_kw["s1_hold_end_alpha"] = cfg.s1_hold_end_alpha
        hold_kw["s1_hold_end_center"] = cfg.s1_hold_end_center
    if any(sp is not None for sp in flat_slots):
        hold_kw["s1_slot_probs"] = flat_slots
    decoded_pack = generator.decode_pack_arrows_for_onsets(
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
        selection_s1_hold_prior_per_diff=cfg.selection_s1_hold_prior_per_diff,
        selection_s1_hold_prior_jump_guard=cfg.selection_s1_hold_prior_jump_guard,
        selection_s1_slot_prob_gate=cfg.selection_s1_slot_prob_gate,
        selection_s1_slot_prob_gate_width=cfg.selection_s1_slot_prob_gate_width,
        selection_rate_control_bands=cfg.selection_rate_control_bands,
        selection_s1_hold_rate_control=cfg.selection_s1_hold_rate_control,
        selection_s1_hold_rc_gate=cfg.selection_s1_hold_rc_gate,
        selection_precision=cfg.selection_precision,
        compile_selection_step=cfg.compile_selection_step,
        compile_step_inductor=compile_step_inductor,
        selection_weight_int8=cfg.selection_weight_int8,
        selection_hold_lookahead=cfg.selection_hold_lookahead,
        selection_mbr_beam=cfg.selection_mbr_beam,
        selection_mbr_mode=cfg.selection_mbr_mode,
        selection_hold_lookahead_margin=cfg.selection_hold_lookahead_margin,
        seeds=flat_seeds,
        max_batch_size=max_batch_size,
        **hold_kw,
    )
    dt_s2 = time.monotonic() - t_s2
    timings["stage2_s"] += dt_s2
    per_mode_s2 = dt_s2 / float(len(modes))
    for mode in modes:
        timings[f"mode_elapsed:{mode}"] += per_mode_s2

    batch_max_streak, batch_max_fast_jack = score_decoded_chart_batch(
        flat_meta,
        decoded_pack,
        first_seed=int(seed_list[0]),
        timings=timings,
        records_by_mode=records_by_mode,
        counts_by_mode=counts_by_mode,
    )
    max_steps = max((int(spec[0].size) for spec in flat_specs), default=0)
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
    slot_probs_by_mode: collections.abc.Mapping[str, list[np.ndarray | None]]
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
    flat_slots: list[np.ndarray | None] = []
    flat_meta: list[
        tuple[
            types.E2eSongGroup,
            str,
            int,
            types.E2eChartGroundTruth,
            beat_tracking.BeatGrid,
        ]
    ] = []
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
        mode_slots = (
            eff_slot_by_mode.get(mode) if eff_slot_by_mode is not None else None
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
            for seed_val in seed_list:
                flat_specs.append(
                    (onsets, chart.difficulty, chart.meter, chart.target_density)
                )
                flat_grids.append(grid)
                flat_seeds.append(int(seed_val) + chart_idx)
                flat_holds.append(hp_i)
                flat_hold_ends.append(he_i)
                flat_slots.append(sp_i)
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
    if any(sp is not None for sp in flat_slots):
        hold_kw["s1_slot_probs"] = flat_slots
    decoded_pack = generator.decode_pack_arrows_for_onsets(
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
        selection_s1_hold_prior_per_diff=cfg.selection_s1_hold_prior_per_diff,
        selection_s1_hold_prior_jump_guard=cfg.selection_s1_hold_prior_jump_guard,
        selection_s1_slot_prob_gate=cfg.selection_s1_slot_prob_gate,
        selection_s1_slot_prob_gate_width=cfg.selection_s1_slot_prob_gate_width,
        selection_rate_control_bands=cfg.selection_rate_control_bands,
        selection_s1_hold_rate_control=cfg.selection_s1_hold_rate_control,
        selection_s1_hold_rc_gate=cfg.selection_s1_hold_rc_gate,
        selection_precision=cfg.selection_precision,
        compile_selection_step=cfg.compile_selection_step,
        compile_step_inductor=compile_step_inductor,
        selection_weight_int8=cfg.selection_weight_int8,
        selection_hold_lookahead=cfg.selection_hold_lookahead,
        selection_mbr_beam=cfg.selection_mbr_beam,
        selection_mbr_mode=cfg.selection_mbr_mode,
        selection_hold_lookahead_margin=cfg.selection_hold_lookahead_margin,
        seeds=flat_seeds,
        max_batch_size=max_batch_size,
        **hold_kw,
    )
    dt_s2 = time.monotonic() - t_s2
    timings["stage2_s"] += dt_s2
    per_mode_s2 = dt_s2 / float(len(modes))
    for mode in modes:
        timings[f"mode_elapsed:{mode}"] += per_mode_s2

    song_max_streak, song_max_fast_jack = score_decoded_chart_batch(
        flat_meta,
        decoded_pack,
        first_seed=int(seed_list[0]),
        timings=timings,
        records_by_mode=records_by_mode,
        counts_by_mode=counts_by_mode,
    )
    max_steps = max((int(spec[0].size) for spec in flat_specs), default=0)
    return (dt_s2, len(flat_specs), max_steps, song_max_streak, song_max_fast_jack)


def _cand_decoding_overrides(cfg: types.E2eDecodingConfig) -> dict[str, Any]:
    """Extract per-row sampling overrides from an ``E2eDecodingConfig``."""
    return {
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
        "s1_hold_prior_alpha": float(cfg.selection_s1_hold_prior_alpha),
        "s1_hold_prior_center": float(cfg.selection_s1_hold_prior_center),
        "s1_hold_prior_per_diff": bool(cfg.selection_s1_hold_prior_per_diff),
        "s1_hold_prior_jump_guard": str(cfg.selection_s1_hold_prior_jump_guard),
        "s1_hold_end_alpha": float(cfg.s1_hold_end_alpha),
        "s1_hold_end_center": float(cfg.s1_hold_end_center),
        "s1_slot_prob_gate": float(cfg.selection_s1_slot_prob_gate),
        "s1_slot_prob_gate_width": float(cfg.selection_s1_slot_prob_gate_width),
        "rate_control_bands": str(cfg.selection_rate_control_bands),
        "s1_hold_rate_control": float(cfg.selection_s1_hold_rate_control),
        "s1_hold_rc_gate": float(cfg.selection_s1_hold_rc_gate),
        "note_kind_rate_control": bool(cfg.selection_rate_control),
        "hold_lookahead": int(cfg.selection_hold_lookahead),
        "mbr_beam": int(cfg.selection_mbr_beam),
        "mbr_use_marginal": str(cfg.selection_mbr_mode).strip().lower() == "mbr",
        "hold_lookahead_margin": float(cfg.selection_hold_lookahead_margin),
    }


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
    slot_probs_by_song: collections.abc.Mapping[
        str, collections.abc.Mapping[str, list[np.ndarray | None]]
    ]
    | None = None,
) -> tuple[float, int, int, int, float]:
    """Decode and score 1+ songs across all sweep candidates in packed super-batches."""
    eff_slot_by_song = (
        slot_probs_by_song
        if slot_probs_by_song is not None
        else _ACTIVE_SLOT_PROBS_BY_SONG.get()
    )
    base_cfg = decoding_configs[0]
    cand_ovrs = [_cand_decoding_overrides(cand_cfg) for cand_cfg in decoding_configs]
    flat_specs: list[tuple[np.ndarray, str, int, float]] = []
    flat_grids: list[beat_tracking.BeatGrid | None] = []
    flat_seeds: list[int] = []
    flat_audio_paths: list[str] = []
    flat_preloaded: list[generator.PreloadedSelectionAudio] = []
    flat_holds: list[np.ndarray | None] = []
    flat_hold_ends: list[np.ndarray | None] = []
    flat_slots: list[np.ndarray | None] = []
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
        song_slots_by_mode = (
            eff_slot_by_song.get(song.song_key)
            if eff_slot_by_song is not None
            else None
        )
        for mode in modes:
            grid = grids_by_mode[mode]
            chart_onsets = onsets_by_mode[mode]
            mode_holds = (
                song_holds_by_mode.get(mode) if song_holds_by_mode is not None else None
            )
            mode_hold_ends = (
                song_hold_ends_by_mode.get(mode)
                if song_hold_ends_by_mode is not None
                else None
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
                for c_idx, cand_seeds in enumerate(seeds_per_cand):
                    cand_ovr = cand_ovrs[c_idx]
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
                        flat_holds.append(hp_i)
                        flat_hold_ends.append(he_i)
                        flat_slots.append(sp_i)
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
    if any(he is not None for he in flat_hold_ends):
        hold_kw["s1_hold_end_probs"] = flat_hold_ends
    if any(sp is not None for sp in flat_slots):
        hold_kw["s1_slot_probs"] = flat_slots
    decoded_pack = generator.decode_pack_arrows_for_onsets(
        flat_specs,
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
        selection_s1_hold_prior_per_diff=base_cfg.selection_s1_hold_prior_per_diff,
        selection_s1_hold_prior_jump_guard=base_cfg.selection_s1_hold_prior_jump_guard,
        selection_s1_slot_prob_gate=base_cfg.selection_s1_slot_prob_gate,
        selection_s1_slot_prob_gate_width=base_cfg.selection_s1_slot_prob_gate_width,
        selection_rate_control_bands=base_cfg.selection_rate_control_bands,
        selection_s1_hold_rate_control=base_cfg.selection_s1_hold_rate_control,
        selection_s1_hold_rc_gate=base_cfg.selection_s1_hold_rc_gate,
        selection_precision=base_cfg.selection_precision,
        compile_selection_step=base_cfg.compile_selection_step,
        compile_step_inductor=compile_step_inductor,
        selection_weight_int8=base_cfg.selection_weight_int8,
        selection_hold_lookahead=base_cfg.selection_hold_lookahead,
        selection_mbr_beam=base_cfg.selection_mbr_beam,
        selection_mbr_mode=base_cfg.selection_mbr_mode,
        selection_hold_lookahead_margin=base_cfg.selection_hold_lookahead_margin,
        seeds=flat_seeds,
        max_batch_size=max_batch_size,
        per_chart_decoding=flat_decoding,
        **hold_kw,
    )
    dt_s2 = time.monotonic() - t_s2
    n_cand = float(len(decoding_configs))
    per_cand_s2 = dt_s2 / n_cand
    per_mode_s2 = per_cand_s2 / float(len(modes))
    for tm in timings_list:
        tm["stage2_s"] += per_cand_s2
        for mode in modes:
            tm[f"mode_elapsed:{mode}"] += per_mode_s2

    max_streak = 0
    max_fast_jack = 0.0
    grouped_indices: list[list[int]] = [[] for _ in decoding_configs]
    for flat_i, c_idx in enumerate(flat_cand_idx):
        grouped_indices[c_idx].append(flat_i)
    for c_idx, idxs in enumerate(grouped_indices):
        if not idxs:
            continue
        cand_meta = [flat_meta[i] for i in idxs]
        cand_decoded = [decoded_pack[i] for i in idxs]
        st, fj = score_decoded_chart_batch(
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


__all__ = [
    "evaluate_song_with_decoding",
    "evaluate_superbatch_with_decoding",
    "evaluate_sweep_superbatch",
    "score_decoded_chart_batch",
    "slot_probs_scope",
]
