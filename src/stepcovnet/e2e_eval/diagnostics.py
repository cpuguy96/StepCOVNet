"""Stage blame attribution, quantization stats, silence FP checks, and perf profiles."""

from __future__ import annotations

import collections.abc
import pathlib
from typing import Any

import numpy as np

from stepcovnet import beat_tracking, runtime
from stepcovnet.e2e_eval import types
from stepcovnet.stage1 import inference as _bt_inference
from stepcovnet.stage1 import inference as _bt_models
from stepcovnet.stage1 import inference as stage1_inference


def _resolve_bt_hook(public_name: str, legacy_name: str, impl: Any) -> Any:
    public_fn = getattr(beat_tracking, public_name, impl)
    if public_fn is not impl:
        return public_fn
    legacy_fn = getattr(beat_tracking, legacy_name, impl)
    if legacy_fn is not impl:
        return legacy_fn
    return impl


BOTTLENECK_ACTIONS: dict[str, str] = {
    "beat_tracking": "Fix beat grid drift/octave/phase in src/stepcovnet/beat_tracking/ (raw-audio-onset)",
    "stage1_placement": "Improve Stage-1 onset model or threshold calibration (onset-detection / MuQ+MERT)",
    "density_calibration": "Recalibrate Stage-1 threshold / target_density scaling / pack monotonicity",
    "stage1_to_stage2_handoff": "Train Stage-2 with Stage-1/jittered timestamps or pass Stage-1 hold/slot probs",
    "stage2_or_post_decoding": "Tune POST decoding params (temperature/top_p/rate_control/crossover_penalty) or improve Stage-2",
}


def compute_stage_attribution(
    mode_summaries: collections.abc.Mapping[str, collections.abc.Mapping[str, Any]],
) -> dict[str, Any]:
    """Decompose E2E score loss across pipeline stages and identify the top bottleneck.

    Args:
        mode_summaries: Mapping from evaluation mode (``"e2e"``, ``"oracle_grid"``,
            ``"oracle_onsets"``) to summary dicts produced by the evaluator.

    Returns:
        Dictionary with per-stage gap metrics, weighted ``score_loss`` attribution,
        ``primary_bottleneck``, ``recommended_action``, and ``ranked_bottlenecks``.
    """
    e2e = mode_summaries.get(types.MODE_E2E)
    og = mode_summaries.get(types.MODE_ORACLE_GRID)
    oo = mode_summaries.get(types.MODE_ORACLE_ONSETS)

    if e2e is None:
        return {
            "attribution_scope": "unavailable",
            "primary_bottleneck": "unknown",
            "recommended_action": "Run --modes e2e oracle_grid oracle_onsets",
            "ranked_bottlenecks": [],
        }

    density_abs_err = float(
        e2e.get("density_abs_err", abs(float(e2e.get("density_ratio", 1.0)) - 1.0))
    )
    density_loss = max(0.0, types.WEIGHT_DENSITY * min(1.0, density_abs_err))

    if og is not None and oo is not None:
        beat_gap = float(og.get("ev_f1_20ms", 0.0)) - float(e2e.get("ev_f1_20ms", 0.0))
        stage1_gap = 1.0 - float(og.get("ev_f1_20ms", 0.0))
        handoff_align_gap = float(oo.get("alignment_quality", 0.0)) - float(
            og.get("alignment_quality", 0.0)
        )
        handoff_play_gap = float(oo.get("playability_quality", 0.0)) - float(
            og.get("playability_quality", 0.0)
        )
        stage2_align_gap = 1.0 - float(oo.get("alignment_quality", 0.0))
        stage2_play_gap = 1.0 - float(oo.get("playability_quality", 0.0))

        losses = {
            "beat_tracking": max(0.0, types.WEIGHT_TIMING * beat_gap),
            "stage1_placement": max(0.0, types.WEIGHT_TIMING * stage1_gap),
            "density_calibration": density_loss,
            "stage1_to_stage2_handoff": max(
                0.0,
                types.WEIGHT_ALIGNMENT * max(0.0, handoff_align_gap)
                + types.WEIGHT_PLAYABILITY * max(0.0, handoff_play_gap),
            ),
            "stage2_or_post_decoding": max(
                0.0,
                types.WEIGHT_ALIGNMENT * max(0.0, stage2_align_gap)
                + types.WEIGHT_PLAYABILITY * max(0.0, stage2_play_gap),
            ),
        }
        scope = "full_3mode"
        gaps = {
            "beat_tracking_gap_f1_20ms": float(beat_gap),
            "stage1_placement_gap_f1_20ms": float(stage1_gap),
            "density_abs_err": float(density_abs_err),
            "handoff_alignment_gap": float(handoff_align_gap),
            "handoff_playability_gap": float(handoff_play_gap),
            "stage2_post_non_timing_gap": float(
                0.5 * max(0.0, stage2_align_gap) + 0.5 * max(0.0, stage2_play_gap)
            ),
        }
    else:
        timing_gap = 1.0 - float(e2e.get("ev_f1_20ms", 0.0))
        align_gap = 1.0 - float(e2e.get("alignment_quality", 0.0))
        play_gap = 1.0 - float(e2e.get("playability_quality", 0.0))
        losses = {
            "stage1_placement": max(0.0, types.WEIGHT_TIMING * timing_gap),
            "density_calibration": density_loss,
            "stage2_or_post_decoding": max(
                0.0,
                types.WEIGHT_ALIGNMENT * align_gap
                + types.WEIGHT_PLAYABILITY * play_gap,
            ),
        }
        scope = "e2e_only"
        gaps = {
            "timing_gap_f1_20ms": float(timing_gap),
            "density_abs_err": float(density_abs_err),
            "non_timing_gap": float(0.5 * align_gap + 0.5 * play_gap),
        }

    ranked = sorted(
        (
            {
                "stage": stage,
                "score_loss": float(loss),
                "action": BOTTLENECK_ACTIONS[stage],
            }
            for stage, loss in losses.items()
        ),
        key=lambda row: (-row["score_loss"], row["stage"]),
    )
    top = ranked[0]
    return {
        "attribution_scope": scope,
        "primary_bottleneck": top["stage"],
        "recommended_action": top["action"],
        "gaps": gaps,
        "ranked_bottlenecks": ranked,
    }


def compute_sm_quantization_stats(
    pred_times_sec: np.ndarray,
    beat_grid: beat_tracking.BeatGrid,
) -> dict[str, float | int]:
    """Measure StepMania 192-tick/measure quantization collisions and drift.

    Args:
        pred_times_sec: 1D predicted step timestamps in seconds.
        beat_grid: Tracked or oracle :class:`beat_tracking.BeatGrid`.

    Returns:
        Dictionary with ``sm_tick_collisions`` (int) and ``sm_quant_mae_ms`` (float).
    """
    times = np.asarray(pred_times_sec, dtype=np.float64).reshape(-1)
    if times.size == 0:
        return {"sm_tick_collisions": 0, "sm_quant_mae_ms": 0.0}
    beats = beat_grid.times_to_beats(times)
    min_beat = float(np.min(beats))
    shift_measures = int(np.ceil(-min_beat / 4.0)) if min_beat < -1e-6 else 0
    shifted_beats = beats + 4.0 * float(shift_measures)
    ticks = np.maximum(0, np.rint(shifted_beats * 48.0).astype(int))
    collisions = int(ticks.size - np.unique(ticks).size)
    bpm_f = max(float(beat_grid.bpm), 1.0)
    mae_ms = float(np.mean(np.abs(shifted_beats - ticks / 48.0) * (60000.0 / bpm_f)))
    return {
        "sm_tick_collisions": collisions,
        "sm_quant_mae_ms": mae_ms,
    }


def check_stage1_silence_fp(
    onset_model: Any,
    *,
    threshold: float = 0.5,
    device: Any = "cpu",
    n_beats: int = 16,
    s1_density_clamp_band: float = 0.0,
    s1_density_clamp_max_shift: float = 0.8,
    s1_gap4_nms_prob_cap: float = 0.0,
) -> dict[str, Any]:
    """Check whether Stage-1 placement emits false-positive onsets on zeroed audio.

    Args:
        onset_model: Loaded Stage-1 placement model or
            :class:`stage1_inference.OnsetEnsembleModelWrapper`.
        threshold: Slot probability cutoff.
        device: Target compute device.
        n_beats: Number of synthetic silent beats to evaluate.
        s1_density_clamp_band: Optional Stage-1 density-band clamp half-width.
        s1_density_clamp_max_shift: Max Stage-1 additive logit shift.
        s1_gap4_nms_prob_cap: Optional Stage-1 intra-beat ``gap=4`` NMS cap.

    Returns:
        Dictionary with ``checked``, ``silence_n_pred``, and ``passed`` flags.
    """
    members = (
        list(onset_model.models)
        if isinstance(onset_model, stage1_inference.OnsetEnsembleModelWrapper)
        and onset_model.models
        else [onset_model]
    )
    primary = members[0]
    primary_nf = int(getattr(primary, "n_frames_per_beat", 24))
    primary_dim = int(getattr(primary, "feature_dim", 1024))
    by_nf: dict[int, np.ndarray] = {}
    by_suffix_nf: dict[tuple[str, int], np.ndarray] = {}
    for m in members:
        nf = int(getattr(m, "n_frames_per_beat", 24))
        dim = int(getattr(m, "feature_dim", primary_dim))
        sec_dim = int(getattr(m, "secondary_feature_dim", 0))
        tert_dim = int(getattr(m, "tertiary_feature_dim", 0))
        n_layers = int(getattr(m, "n_mert_layers", 1))
        preserve = bool(getattr(m, "preserve_primary_layers", False))
        if n_layers > 1 and preserve:
            prim_dim = dim - sec_dim - tert_dim
            silent_shape: tuple[int, ...] = (
                n_beats,
                nf,
                n_layers * prim_dim + sec_dim + tert_dim,
            )
        elif n_layers > 1:
            silent_shape = (n_beats, nf, n_layers, dim)
        else:
            silent_shape = (n_beats, nf, dim)
        resolve_sfx = _resolve_bt_hook(
            "resolve_member_mert_suffix",
            "_resolve_member_mert_suffix",
            _bt_models.resolve_member_mert_suffix,
        )
        sfx = resolve_sfx(m, beat_tracking.DEFAULT_MERT_CACHE_SUFFIX)
        if nf not in by_nf:
            by_nf[nf] = np.zeros(silent_shape, dtype=np.float32)
        if (sfx, nf) not in by_suffix_nf:
            by_suffix_nf[(sfx, nf)] = np.zeros(silent_shape, dtype=np.float32)
        cache_key = _bt_models.resolve_member_ssl_cache_key(
            m, beat_tracking.DEFAULT_MERT_CACHE_SUFFIX
        )
        if (cache_key, nf) not in by_suffix_nf:
            by_suffix_nf[(cache_key, nf)] = np.zeros(silent_shape, dtype=np.float32)

    silent_grid = beat_tracking.BeatGrid(
        beat_times=np.arange(n_beats, dtype=np.float64) * 0.5,
        downbeat_times=np.arange(0, n_beats, 4, dtype=np.float64) * 0.5,
        bpm=120.0,
        tracker="silence_check",
    )
    needs_trans = _resolve_bt_hook(
        "needs_spectral48_transient",
        "_needs_spectral48_transient",
        _bt_models.needs_spectral48_transient,
    )
    silent_transient = (
        np.zeros((n_beats, 48, 32), dtype=np.float32)
        if needs_trans(onset_model)
        else None
    )
    silent_transient_56 = (
        np.zeros((n_beats, 48, 56), dtype=np.float32)
        if _bt_models.needs_stems48_transient(onset_model)
        else None
    )
    silent_transient_48 = (
        np.zeros((n_beats, 48, 48), dtype=np.float32)
        if _bt_models.needs_spectral48_44k_transient(onset_model)
        else None
    )
    silent_transient_84 = (
        np.zeros((n_beats, 48, 84), dtype=np.float32)
        if _bt_models.needs_stems48_44k_transient(onset_model)
        else None
    )
    needs_beat_act = _resolve_bt_hook(
        "needs_beat_this_activations",
        "_needs_beat_this_activations",
        _bt_models.needs_beat_this_activations,
    )
    single_needs_beat_act = _resolve_bt_hook(
        "single_needs_beat_this_activations",
        "_single_needs_beat_this_activations",
        _bt_models.single_needs_beat_this_activations,
    )
    silent_beat_act_by_nf: dict[int, np.ndarray] | None = None
    if needs_beat_act(onset_model):
        silent_beat_act_by_nf = {}
        for m in members:
            if single_needs_beat_act(m):
                nf = int(getattr(m, "n_frames_per_beat", 24))
                if nf not in silent_beat_act_by_nf:
                    silent_beat_act_by_nf[nf] = np.zeros(
                        (n_beats, nf, 2), dtype=np.float32
                    )
        if not silent_beat_act_by_nf:
            silent_beat_act_by_nf[primary_nf] = np.zeros(
                (n_beats, primary_nf, 2), dtype=np.float32
            )
    predict_onsets = _resolve_bt_hook(
        "predict_itgpt_onsets_for_mert",
        "_predict_itgpt_onsets_for_mert",
        _bt_inference.predict_itgpt_onsets_for_mert,
    )
    extra_kw: dict[str, Any] = {}
    if silent_transient_56 is not None:
        extra_kw["beat_transient_56"] = silent_transient_56
    if silent_transient_48 is not None:
        extra_kw["beat_transient_48"] = silent_transient_48
    if silent_transient_84 is not None:
        extra_kw["beat_transient_84"] = silent_transient_84
    if silent_beat_act_by_nf is not None:
        extra_kw["beat_act_by_n_frames"] = silent_beat_act_by_nf
    if float(s1_density_clamp_band) > 0.0:
        extra_kw["s1_density_clamp_band"] = float(s1_density_clamp_band)
        extra_kw["s1_density_clamp_max_shift"] = float(s1_density_clamp_max_shift)
    if float(s1_gap4_nms_prob_cap) > 0.0:
        extra_kw["s1_gap4_nms_prob_cap"] = float(s1_gap4_nms_prob_cap)
    onsets = predict_onsets(
        "silence_check",
        by_nf[primary_nf],
        silent_grid,
        onset_model,
        difficulty="challenge",
        target_density=2.0,
        meter=10,
        threshold=float(threshold),
        max_beats=None,
        device=runtime.resolve_device(device),
        fallback_top_k=False,
        beat_transient=silent_transient,
        beat_mert_by_n_frames=by_nf,
        beat_mert_by_suffix_n_frames=by_suffix_nf,
        **extra_kw,
    )
    n_pred = int(np.asarray(onsets).size)
    return {
        "checked": True,
        "silence_n_pred": n_pred,
        "passed": n_pred == 0,
    }


_DEFAULT_EVAL_TOTAL_BUDGET_S = 300.0
_EVAL_BUDGET_MIN_S = 60.0
_EVAL_BUDGET_BASE_S = 30.0
_EVAL_BUDGET_PER_CHART_DECODE_S = 1.5
_DEFAULT_SEC_PER_SONG_THRESHOLD_S = 15.0
_DEFAULT_SEC_PER_CHART_DECODE_THRESHOLD_S = 2.0
_CUDA_GRAPH_MIN_CAPTURES_FOR_THRASH = 5
_CUDA_GRAPH_MIN_HIT_RATE = 0.5
_WATCHDOG_PERF_WARNING_KEYS = (
    "slow_events",
    "vram_low_events",
    "vram_guard_flushes",
    "nonfinite_events",
)


def build_perf_profile(
    *,
    total_eval_s: float,
    audio_load_s: float,
    beat_track_s: float,
    stage1_s: float,
    stage2_s: float,
    scoring_s: float,
    cache_hits: int,
    cache_misses: int,
    n_songs: int = 0,
    n_charts: int = 0,
    n_stage1_passes: int = 1,
    n_stage2_passes: int = 1,
    sec_per_song_threshold_s: float = _DEFAULT_SEC_PER_SONG_THRESHOLD_S,
    sec_per_chart_decode_threshold_s: float = _DEFAULT_SEC_PER_CHART_DECODE_THRESHOLD_S,
    live_watchdog: collections.abc.Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize E2E evaluator wall-clock stage timings and ``[PERF WARNING]`` flags.

    Args:
        total_eval_s: Total wall-clock seconds for the evaluation run.
        audio_load_s: Seconds spent preloading per-song Stage-2 audio features.
        beat_track_s: Seconds spent running beat tracking.
        stage1_s: Seconds spent running Stage-1 onset placement.
        stage2_s: Seconds spent running Stage-2 arrow decoding.
        scoring_s: Seconds spent scoring charts and aggregating metrics.
        cache_hits: Total Stage-1 / beat-grid cache hits.
        cache_misses: Total Stage-1 / beat-grid cache misses.
        n_songs: Number of evaluated songs for per-song latency check.
        n_charts: Number of evaluated charts for per-chart-decode budget and
            latency checks.
        n_stage1_passes: Number of Stage-1 passes per song across active modes.
        n_stage2_passes: Number of Stage-2 passes per song across modes and seeds.
        sec_per_song_threshold_s: Per-song Stage-1+Stage-2 inference ceiling
            before emitting ``[PERF WARNING] gen_sec_per_song>...``.
        sec_per_chart_decode_threshold_s: Per-chart Stage-2 decode latency
            ceiling before emitting ``[PERF WARNING] sec_per_chart_decode>...``.
        live_watchdog: Optional watchdog telemetry summary dict inspected for
            runtime stalls, VRAM flushes, non-finite events, and CUDA Graph
            thrashing.

    Returns:
        Structured profiling dict with ``status`` (``"PASS"`` or ``"WARN"``),
        ``warnings``, and ``notes``.
    """
    denom = max(float(total_eval_s), 1e-6)
    overhead_pct = 100.0 * (float(audio_load_s) + float(scoring_s)) / denom
    total_lookups = int(cache_hits) + int(cache_misses)
    cache_hit_pct = 100.0 * float(cache_hits) / float(max(total_lookups, 1))
    s1_per_pass = float(stage1_s) / float(max(int(n_stage1_passes), 1))
    s2_per_pass = float(stage2_s) / float(max(int(n_stage2_passes), 1))
    gen_sec_per_song = (
        (s1_per_pass + s2_per_pass) / float(n_songs) if n_songs > 0 else 0.0
    )
    n_chart_decodes = (
        int(n_charts) * max(int(n_stage2_passes), 1) if int(n_charts) > 0 else 0
    )
    sec_per_chart_decode = (
        float(stage2_s) / float(n_chart_decodes) if n_chart_decodes > 0 else 0.0
    )
    eval_budget_s = (
        max(
            _EVAL_BUDGET_MIN_S,
            _EVAL_BUDGET_BASE_S
            + _EVAL_BUDGET_PER_CHART_DECODE_S * float(n_chart_decodes),
        )
        if n_chart_decodes > 0
        else _DEFAULT_EVAL_TOTAL_BUDGET_S
    )
    warnings: list[str] = []
    notes: list[str] = []
    if float(total_eval_s) > eval_budget_s:
        if n_chart_decodes > 0:
            warnings.append(
                f"[PERF WARNING] eval_total>{eval_budget_s:.0f}s "
                f"({total_eval_s:.1f}s for {n_chart_decodes} chart decodes)"
            )
        else:
            warnings.append(
                f"[PERF WARNING] eval_total>{int(round(eval_budget_s))}s "
                f"({total_eval_s:.1f}s)"
            )
    if float(total_eval_s) > 10.0 and overhead_pct > 30.0:
        warnings.append(f"[PERF WARNING] overhead>30pct ({overhead_pct:.1f}%)")
    if n_songs > 0 and gen_sec_per_song > float(sec_per_song_threshold_s):
        warnings.append(
            f"[PERF WARNING] gen_sec_per_song>"
            f"{int(round(float(sec_per_song_threshold_s)))}s "
            f"({gen_sec_per_song:.1f}s/song)"
        )
    if n_chart_decodes > 0 and sec_per_chart_decode > float(
        sec_per_chart_decode_threshold_s
    ):
        warnings.append(
            f"[PERF WARNING] sec_per_chart_decode>"
            f"{float(sec_per_chart_decode_threshold_s):.1f}s "
            f"({sec_per_chart_decode:.2f}s/chart across {n_chart_decodes} decodes)"
        )
    if live_watchdog is not None:
        for key in _WATCHDOG_PERF_WARNING_KEYS:
            val = int(live_watchdog.get(key, 0))
            if val > 0:
                warnings.append(f"[PERF WARNING] live_watchdog {key}={val}")
        captures = int(live_watchdog.get("graph_captures", 0))
        hits = int(live_watchdog.get("graph_hits", 0))
        total_ops = captures + hits
        if (
            captures >= _CUDA_GRAPH_MIN_CAPTURES_FOR_THRASH
            and total_ops > 0
            and (hits / total_ops) < _CUDA_GRAPH_MIN_HIT_RATE
        ):
            warnings.append(
                f"[PERF WARNING] cuda_graph_thrashing "
                f"(hits={hits}, captures={captures}, "
                f"hit_rate={100.0 * hits / total_ops:.1f}%)"
            )
    if (
        not warnings
        and float(total_eval_s) > _DEFAULT_EVAL_TOTAL_BUDGET_S
        and n_chart_decodes > 0
    ):
        notes.append(
            f"[PERF INFO] large eval run ({total_eval_s:.1f}s <= "
            f"{eval_budget_s:.0f}s budget for {n_chart_decodes} chart decodes; "
            f"{sec_per_chart_decode:.2f}s/chart)"
        )
    return {
        "total_eval_s": float(total_eval_s),
        "audio_load_s": float(audio_load_s),
        "beat_track_s": float(beat_track_s),
        "stage1_s": float(stage1_s),
        "stage2_s": float(stage2_s),
        "scoring_s": float(scoring_s),
        "gen_sec_per_song": float(gen_sec_per_song),
        "n_chart_decodes": int(n_chart_decodes),
        "sec_per_chart_decode": float(sec_per_chart_decode),
        "eval_budget_s": float(eval_budget_s),
        "overhead_pct": float(overhead_pct),
        "cache_hit_pct": float(cache_hit_pct),
        "warnings": warnings,
        "notes": notes,
        "status": "PASS" if not warnings else "WARN",
    }


def build_e2e_report(
    *,
    run_name: str,
    started_utc: str,
    song_groups: collections.abc.Sequence[types.E2eSongGroup],
    n_total_charts: int,
    modes: collections.abc.Sequence[str],
    seed_list: tuple[int, ...],
    mode_summaries: dict[str, dict[str, Any]],
    silence_grounding: dict[str, Any],
    total_eval_s: float,
    timings: dict[str, float],
    cache_hits: int,
    cache_misses: int,
    watchdog_summary: dict[str, Any],
    decoding_dict: dict[str, Any],
    cache_dir: str | pathlib.Path | None,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Assemble a schema-versioned ``e2e_eval_v1`` report dictionary."""
    perf_profile = build_perf_profile(
        total_eval_s=total_eval_s,
        audio_load_s=timings["audio_load_s"],
        beat_track_s=timings["beat_track_s"],
        stage1_s=timings["stage1_s"],
        stage2_s=timings["stage2_s"],
        scoring_s=timings["scoring_s"],
        cache_hits=cache_hits,
        cache_misses=cache_misses,
        n_songs=len(song_groups),
        n_charts=n_total_charts,
        n_stage1_passes=max(1, sum(1 for m in modes if m != types.MODE_ORACLE_ONSETS)),
        n_stage2_passes=max(1, len(modes) * len(seed_list)),
        live_watchdog=watchdog_summary,
    )
    perf_profile["live_watchdog"] = watchdog_summary
    return {
        "schema_version": types.SCHEMA_VERSION,
        "run_name": run_name,
        "started_utc": started_utc,
        "n_songs": len(song_groups),
        "n_charts": n_total_charts,
        "modes": mode_summaries,
        "attribution": compute_stage_attribution(mode_summaries),
        "silence_grounding": silence_grounding,
        "perf_profile": perf_profile,
        "decoding": decoding_dict,
        "cache_stats": {
            "enabled": cache_dir is not None,
            "cache_dir": str(cache_dir) if cache_dir is not None else "",
            "hits": int(cache_hits),
            "misses": int(cache_misses),
        },
        "metadata": metadata,
    }


__all__ = [
    "BOTTLENECK_ACTIONS",
    "build_e2e_report",
    "build_perf_profile",
    "check_stage1_silence_fp",
    "compute_sm_quantization_stats",
    "compute_stage_attribution",
]
