"""Top-level E2E evaluation pipeline and decoding parameter sweep runners."""

from __future__ import annotations

import collections
import collections.abc
import dataclasses
import datetime
import pathlib
import time
from typing import Any

import numpy as np

from stepcovnet import generator, runtime, ssl_features
from stepcovnet.e2e_eval import (
    aggregation,
    diagnostics,
    stage1_cache,
    stage_helpers,
    superbatch,
    types,
)
from stepcovnet.e2e_eval import watchdog as watchdog_mod
from stepcovnet.selection import evaluation as selection_eval


def evaluate_e2e_pipeline(
    song_groups: collections.abc.Sequence[types.E2eSongGroup],
    onset_model: Any,
    arrow_model: Any,
    *,
    modes: collections.abc.Sequence[str] = types.DEFAULT_E2E_MODES,
    decoding: types.E2eDecodingConfig | None = None,
    seeds: collections.abc.Sequence[int] | None = None,
    check_silence_fp: bool = False,
    device: Any = "cpu",
    cache_dir: str | pathlib.Path | None = None,
    onset_fingerprint: str = "",
    run_name: str = "",
    metadata: collections.abc.Mapping[str, Any] | None = None,
    progress: bool = False,
    max_sec_per_song: float = 0.0,
    stage2_batch_size: int = 0,
) -> dict[str, Any]:
    """Run end-to-end audio-to-chart evaluation in O(1)-song RAM with profiling & attribution.

    Args:
        song_groups: Sequence of :class:`E2eSongGroup` instances to evaluate.
        onset_model: Loaded Stage-1 placement model or ensemble wrapper.
        arrow_model: Loaded Stage-2 selection wrapper or ensemble wrapper.
        modes: Subset of :data:`VALID_E2E_MODES` to evaluate.
        decoding: Decoding settings (defaults to :class:`E2eDecodingConfig`).
        seeds: Optional sequence of random seeds averaged per chart.
        check_silence_fp: Run synthetic zero-audio Stage-1 silence-FP check when True.
        device: Target compute device (``"auto"``, ``"cuda"``, ``"cpu"``, etc.).
        cache_dir: Optional directory caching beat grids and Stage-1 onsets.
        onset_fingerprint: Fingerprint string invalidating Stage-1 cache on
            onset model or threshold changes.
        run_name: Optional identifier recorded in the report.
        metadata: Optional extra metadata dictionary recorded under ``"metadata"``.

    Returns:
        JSON-serializable evaluation report matching schema :data:`SCHEMA_VERSION`.

    Raises:
        ValueError: If ``modes`` is empty or contains an unknown mode.
    """
    if not modes:
        raise ValueError("modes must contain at least one mode")
    for mode in modes:
        if mode not in types.VALID_E2E_MODES:
            raise ValueError(
                f"Unsupported mode {mode!r}; expected {types.VALID_E2E_MODES}"
            )

    cfg = decoding if decoding is not None else types.E2eDecodingConfig()
    seed_list = tuple(int(s) for s in seeds) if seeds else (int(cfg.seed),)
    target_device = runtime.resolve_device(device)
    cache = stage1_cache.E2eStage1Cache(
        cache_dir,
        onset_fingerprint=onset_fingerprint,
        s1_bar_phase_tta=cfg.s1_bar_phase_tta,
        s1_beat_vocab_blend_weight=cfg.s1_beat_vocab_blend_weight,
        s1_beat_hmm_alpha=cfg.s1_beat_hmm_alpha,
        s1_density_clamp_band=cfg.s1_density_clamp_band,
        s1_density_clamp_max_shift=cfg.s1_density_clamp_max_shift,
        s1_gap4_nms_prob_cap=cfg.s1_gap4_nms_prob_cap,
        s1_quiet_rel_db=cfg.s1_quiet_rel_db,
        s1_quiet_window_sec=cfg.s1_quiet_window_sec,
    )

    t_total_start = time.monotonic()
    timings: dict[str, float] = {
        "audio_load_s": 0.0,
        "beat_track_s": 0.0,
        "stage1_s": 0.0,
        "stage2_s": 0.0,
        "scoring_s": 0.0,
        **{f"mode_elapsed:{m}": 0.0 for m in modes},
    }
    records_by_mode: dict[str, list[dict[str, Any]]] = {m: [] for m in modes}
    counts_by_mode: dict[str, dict[str, list[tuple[int, float, int]]]] = {
        m: collections.defaultdict(list) for m in modes
    }

    watchdog = watchdog_mod.LivePerfWatchdog()
    hold_probs_by_song: dict[str, dict[str, list[np.ndarray | None]]] = {}
    hold_end_probs_by_song: dict[str, dict[str, list[np.ndarray | None]]] = {}
    is_cuda = getattr(target_device, "type", None) == "cuda"
    needs_phase1_gpu = is_cuda and (
        any(m != types.MODE_ORACLE_ONSETS for m in modes)
        or float(cfg.selection_s1_hold_prior_alpha) != 0.0
        or float(cfg.s1_hold_end_alpha) != 0.0
        or float(cfg.selection_s1_hold_rate_control) > 0.0
        or float(cfg.selection_s1_hold_rc_gate) > 0.0
        or bool(check_silence_fp)
    )
    offloaded_stage2 = False
    offloaded_stage1 = False
    try:
        if needs_phase1_gpu:
            offloaded_stage2 = stage_helpers.set_arrow_model_device(arrow_model, "cpu")
            if offloaded_stage2:
                watchdog_mod.release_cuda_stage_cache(target_device)

        phase1_items = stage_helpers.resolve_phase1_for_songs(
            song_groups,
            modes=modes,
            decoding=cfg,
            onset_model=onset_model,
            cache=cache,
            device=target_device,
            timings_targets=(timings,),
            watchdog=watchdog,
            progress=progress,
            out_hold_probs_by_song=hold_probs_by_song,
            out_hold_end_probs_by_song=hold_end_probs_by_song,
        )

        silence_grounding: dict[str, Any] = {
            "checked": False,
            "silence_n_pred": 0,
            "passed": True,
        }
        if check_silence_fp:
            silence_grounding = diagnostics.check_stage1_silence_fp(
                onset_model,
                threshold=cfg.threshold,
                device=target_device,
                s1_density_clamp_band=cfg.s1_density_clamp_band,
                s1_density_clamp_max_shift=cfg.s1_density_clamp_max_shift,
                s1_gap4_nms_prob_cap=cfg.s1_gap4_nms_prob_cap,
            )

        if is_cuda:
            stage_helpers.set_onset_model_device(onset_model, "cpu")
            offloaded_stage1 = True
            stage_helpers.release_beat_this_cuda_cache()
        ssl_features.release_cached_ssl_models(intentional=True)
        watchdog_mod.release_cuda_stage_cache(target_device)
        if is_cuda:
            stage_helpers.set_arrow_model_device(arrow_model, target_device)
            offloaded_stage2 = False

        sorted_phase2 = sorted(
            phase1_items,
            key=lambda item: stage_helpers.song_stage2_sort_key(item[0], item[2]),
        )
        superbatches = stage_helpers.group_phase2_superbatches(
            sorted_phase2,
            modes=modes,
            n_seeds=len(seed_list),
            stage2_batch_size=stage2_batch_size,
            device=target_device,
        )
        n_batches = len(superbatches)
        bucket_counts = collections.Counter(
            b_len for b_len, _cap, _items in superbatches
        )
        for sb_idx, (bucket_len, batch_cap, sb_items) in enumerate(
            superbatches, start=1
        ):
            t_audio = time.monotonic()
            preloaded_sb = [
                generator.preload_selection_audio_for_song(
                    s.audio_path,
                    arrow_model,
                    use_mert_cache=cfg.use_mert_cache,
                )
                for s, _g, _o in sb_items
            ]
            dt_audio = time.monotonic() - t_audio
            timings["audio_load_s"] += dt_audio
            stats_before = selection_eval.get_static_step_runner_stats()
            dt_s2, n_flat, max_steps, max_streak, max_fast_jack = (
                superbatch.evaluate_superbatch_with_decoding(
                    sb_items,
                    modes=modes,
                    cfg=cfg,
                    seed_list=seed_list,
                    preloaded_per_song=preloaded_sb,
                    arrow_model=arrow_model,
                    max_batch_size=batch_cap,
                    timings=timings,
                    records_by_mode=records_by_mode,
                    counts_by_mode=counts_by_mode,
                    compile_step_inductor=stage_helpers.should_compile_step_inductor(
                        bucket_len,
                        bucket_counts[bucket_len],
                        override=cfg.compile_step_inductor,
                        min_bucket_count=cfg.inductor_min_bucket_count,
                        long_seq_bucket_len=cfg.inductor_long_seq_bucket_len,
                        ensemble_size=stage_helpers.resolve_arrow_ensemble_size(
                            arrow_model
                        ),
                    ),
                    hold_probs_by_song=hold_probs_by_song,
                    hold_end_probs_by_song=hold_end_probs_by_song,
                )
            )
            stats_after = selection_eval.get_static_step_runner_stats()
            sb_label = (
                sb_items[0][0].song_key
                if len(sb_items) == 1
                else f"{sb_items[0][0].song_key}+{len(sb_items) - 1}"
            )
            watchdog.record_phase2(
                sb_idx,
                n_batches,
                sb_label,
                s2_s=dt_s2,
                audio_s=dt_audio,
                max_steps=max_steps,
                n_charts_flat=n_flat,
                bucket_len=bucket_len,
                graph_captures_delta=stats_after["captures"] - stats_before["captures"],
                nonfinite_delta=stats_after["nonfinite_events"]
                - stats_before["nonfinite_events"],
                max_streak=max_streak,
                max_fast_jack=max_fast_jack,
                device=target_device,
                progress=progress,
                max_sec_per_song=float(max_sec_per_song),
            )
            del preloaded_sb
    finally:
        if offloaded_stage2:
            ssl_features.release_cached_ssl_models(intentional=True)
            stage_helpers.set_arrow_model_device(arrow_model, target_device)
        if offloaded_stage1:
            stage_helpers.set_onset_model_device(onset_model, target_device)

    t_agg = time.monotonic()
    mode_summaries: dict[str, dict[str, Any]] = {}
    for mode in modes:
        summary = aggregation.aggregate_mode_results(
            records_by_mode[mode],
            song_chart_counts=counts_by_mode[mode],
            elapsed_sec=timings[f"mode_elapsed:{mode}"],
            n_songs=len(song_groups),
            seeds=seed_list,
        )
        if (
            mode == types.MODE_E2E
            and silence_grounding["checked"]
            and not silence_grounding["passed"]
        ):
            failures = list(summary.get("guardrail_failures", []))
            if "silence_fp" not in failures:
                failures.append("silence_fp")
            summary["guardrail_failures"] = failures
            summary["guardrails_pass"] = False
        mode_summaries[mode] = summary

    attribution = diagnostics.compute_stage_attribution(mode_summaries)
    timings["scoring_s"] += time.monotonic() - t_agg
    total_eval_s = time.monotonic() - t_total_start

    n_total_charts = sum(len(s.charts) for s in song_groups)
    watchdog_summary = watchdog.summary()
    perf_profile = diagnostics.build_perf_profile(
        total_eval_s=total_eval_s,
        audio_load_s=timings["audio_load_s"],
        beat_track_s=timings["beat_track_s"],
        stage1_s=timings["stage1_s"],
        stage2_s=timings["stage2_s"],
        scoring_s=timings["scoring_s"],
        cache_hits=cache.cache_hits,
        cache_misses=cache.cache_misses,
        n_songs=len(song_groups),
        n_charts=n_total_charts,
        n_stage1_passes=max(1, sum(1 for m in modes if m != types.MODE_ORACLE_ONSETS)),
        n_stage2_passes=max(1, len(modes) * len(seed_list)),
        live_watchdog=watchdog_summary,
    )
    perf_profile["live_watchdog"] = watchdog_summary
    started_utc = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "schema_version": types.SCHEMA_VERSION,
        "run_name": run_name,
        "started_utc": started_utc,
        "n_songs": len(song_groups),
        "n_charts": n_total_charts,
        "modes": mode_summaries,
        "attribution": attribution,
        "silence_grounding": silence_grounding,
        "perf_profile": perf_profile,
        "decoding": dataclasses.asdict(cfg),
        "cache_stats": {
            "enabled": cache_dir is not None,
            "cache_dir": str(cache_dir) if cache_dir is not None else "",
            "hits": int(cache.cache_hits),
            "misses": int(cache.cache_misses),
        },
        "metadata": dict(metadata) if metadata is not None else {},
    }


def evaluate_e2e_decoding_sweep(
    song_groups: collections.abc.Sequence[types.E2eSongGroup],
    onset_model: Any,
    arrow_model: Any,
    decoding_configs: collections.abc.Sequence[types.E2eDecodingConfig],
    *,
    modes: collections.abc.Sequence[str] = (types.MODE_E2E,),
    seeds: collections.abc.Sequence[int] | None = None,
    device: Any = "cpu",
    cache_dir: str | pathlib.Path | None = None,
    onset_fingerprint: str = "",
    run_name_prefix: str = "sweep",
    progress: bool = False,
    max_sec_per_song: float = 0.0,
    stage2_batch_size: int = 0,
) -> list[dict[str, Any]]:
    """Sweep multiple POST decoding configs in memory, sharing Stage-1 and song audio.

    Args:
        song_groups: Sequence of :class:`E2eSongGroup` instances to evaluate.
        onset_model: Loaded Stage-1 placement model or ensemble wrapper.
        arrow_model: Loaded Stage-2 selection wrapper or ensemble wrapper.
        decoding_configs: Non-empty sequence of candidate :class:`E2eDecodingConfig`s.
        modes: Subset of :data:`VALID_E2E_MODES` to evaluate (defaults to ``("e2e",)``).
        seeds: Optional sequence of random seeds averaged per chart.
        device: Target compute device.
        cache_dir: Optional directory caching beat grids and Stage-1 onsets.
        onset_fingerprint: Stage-1 cache fingerprint string.
        run_name_prefix: Prefix for generated candidate ``run_name`` labels.

    Returns:
        List of ``e2e_eval_v1`` report dicts matching ``decoding_configs`` order.

    Raises:
        ValueError: If ``decoding_configs`` or ``modes`` is empty, or ``modes`` invalid.
    """
    if not decoding_configs:
        raise ValueError("decoding_configs must contain at least one config")
    if not modes:
        raise ValueError("modes must contain at least one mode")
    for mode in modes:
        if mode not in types.VALID_E2E_MODES:
            raise ValueError(
                f"Unsupported mode {mode!r}; expected {types.VALID_E2E_MODES}"
            )

    target_device = runtime.resolve_device(device)
    base_cfg = decoding_configs[0]
    cache = stage1_cache.E2eStage1Cache(
        cache_dir,
        onset_fingerprint=onset_fingerprint,
        s1_bar_phase_tta=base_cfg.s1_bar_phase_tta,
        s1_beat_vocab_blend_weight=base_cfg.s1_beat_vocab_blend_weight,
        s1_beat_hmm_alpha=base_cfg.s1_beat_hmm_alpha,
        s1_density_clamp_band=base_cfg.s1_density_clamp_band,
        s1_density_clamp_max_shift=base_cfg.s1_density_clamp_max_shift,
        s1_gap4_nms_prob_cap=base_cfg.s1_gap4_nms_prob_cap,
        s1_quiet_rel_db=base_cfg.s1_quiet_rel_db,
        s1_quiet_window_sec=base_cfg.s1_quiet_window_sec,
    )

    n_cand = len(decoding_configs)
    timings_list: list[dict[str, float]] = [
        {
            "audio_load_s": 0.0,
            "beat_track_s": 0.0,
            "stage1_s": 0.0,
            "stage2_s": 0.0,
            "scoring_s": 0.0,
            **{f"mode_elapsed:{m}": 0.0 for m in modes},
        }
        for _ in range(n_cand)
    ]
    records_list: list[dict[str, list[dict[str, Any]]]] = [
        {m: [] for m in modes} for _ in range(n_cand)
    ]
    counts_list: list[dict[str, dict[str, list[tuple[int, float, int]]]]] = [
        {m: collections.defaultdict(list) for m in modes} for _ in range(n_cand)
    ]

    t_start = time.monotonic()
    watchdog = watchdog_mod.LivePerfWatchdog()
    hold_probs_by_song: dict[str, dict[str, list[np.ndarray | None]]] = {}
    hold_end_probs_by_song: dict[str, dict[str, list[np.ndarray | None]]] = {}
    phase1_cfg = base_cfg
    if float(phase1_cfg.selection_s1_hold_prior_alpha) == 0.0:
        nonzero_alphas = [
            float(c.selection_s1_hold_prior_alpha)
            for c in decoding_configs
            if float(c.selection_s1_hold_prior_alpha) != 0.0
        ]
        if nonzero_alphas:
            phase1_cfg = dataclasses.replace(
                phase1_cfg, selection_s1_hold_prior_alpha=nonzero_alphas[0]
            )
    if float(phase1_cfg.s1_hold_end_alpha) == 0.0:
        nonzero_he_alphas = [
            float(c.s1_hold_end_alpha)
            for c in decoding_configs
            if float(c.s1_hold_end_alpha) != 0.0
        ]
        if nonzero_he_alphas:
            phase1_cfg = dataclasses.replace(
                phase1_cfg, s1_hold_end_alpha=nonzero_he_alphas[0]
            )
    if float(phase1_cfg.selection_s1_hold_rate_control) == 0.0:
        nonzero_rc = [
            float(c.selection_s1_hold_rate_control)
            for c in decoding_configs
            if float(c.selection_s1_hold_rate_control) > 0.0
        ]
        if nonzero_rc:
            phase1_cfg = dataclasses.replace(
                phase1_cfg, selection_s1_hold_rate_control=nonzero_rc[0]
            )
    if float(phase1_cfg.selection_s1_hold_rc_gate) == 0.0:
        nonzero_gates = [
            float(c.selection_s1_hold_rc_gate)
            for c in decoding_configs
            if float(c.selection_s1_hold_rc_gate) > 0.0
        ]
        if nonzero_gates:
            phase1_cfg = dataclasses.replace(
                phase1_cfg, selection_s1_hold_rc_gate=nonzero_gates[0]
            )
    is_cuda = getattr(target_device, "type", None) == "cuda"
    needs_phase1_gpu = is_cuda and (
        any(m != types.MODE_ORACLE_ONSETS for m in modes)
        or float(phase1_cfg.selection_s1_hold_prior_alpha) != 0.0
        or float(phase1_cfg.s1_hold_end_alpha) != 0.0
        or float(phase1_cfg.selection_s1_hold_rate_control) > 0.0
        or float(phase1_cfg.selection_s1_hold_rc_gate) > 0.0
    )
    offloaded_stage2 = False
    offloaded_stage1 = False
    try:
        if needs_phase1_gpu:
            offloaded_stage2 = stage_helpers.set_arrow_model_device(arrow_model, "cpu")
            if offloaded_stage2:
                watchdog_mod.release_cuda_stage_cache(target_device)
        phase1_items = stage_helpers.resolve_phase1_for_songs(
            song_groups,
            modes=modes,
            decoding=phase1_cfg,
            onset_model=onset_model,
            cache=cache,
            device=target_device,
            timings_targets=timings_list,
            watchdog=watchdog,
            progress=progress,
            out_hold_probs_by_song=hold_probs_by_song,
            out_hold_end_probs_by_song=hold_end_probs_by_song,
        )
        if is_cuda:
            stage_helpers.set_onset_model_device(onset_model, "cpu")
            offloaded_stage1 = True
            stage_helpers.release_beat_this_cuda_cache()
        ssl_features.release_cached_ssl_models(intentional=True)
        watchdog_mod.release_cuda_stage_cache(target_device)
        if is_cuda:
            stage_helpers.set_arrow_model_device(arrow_model, target_device)
            offloaded_stage2 = False

        sorted_phase2 = sorted(
            phase1_items,
            key=lambda item: stage_helpers.song_stage2_sort_key(item[0], item[2]),
        )
        seeds_per_cand = [
            tuple(int(s) for s in seeds) if seeds else (int(cand_cfg.seed),)
            for cand_cfg in decoding_configs
        ]
        max_n_seeds = max(len(s) for s in seeds_per_cand)
        superbatches = stage_helpers.group_phase2_superbatches(
            sorted_phase2,
            modes=modes,
            n_seeds=max_n_seeds,
            stage2_batch_size=stage2_batch_size,
            device=target_device,
            n_variants=n_cand,
        )
        n_batches = len(superbatches)
        bucket_counts = collections.Counter(
            b_len for b_len, _cap, _items in superbatches
        )
        for sb_idx, (bucket_len, batch_cap, sb_items) in enumerate(
            superbatches, start=1
        ):
            t_audio = time.monotonic()
            preloaded_sb = [
                generator.preload_selection_audio_for_song(
                    s.audio_path,
                    arrow_model,
                    use_mert_cache=base_cfg.use_mert_cache,
                )
                for s, _g, _o in sb_items
            ]
            dt_audio = time.monotonic() - t_audio
            for tm in timings_list:
                tm["audio_load_s"] += dt_audio

            stats_before = selection_eval.get_static_step_runner_stats()
            dt_s2, n_flat, max_steps, max_streak, max_jack = (
                superbatch.evaluate_sweep_superbatch(
                    sb_items,
                    modes=modes,
                    decoding_configs=decoding_configs,
                    seeds_per_cand=seeds_per_cand,
                    preloaded_per_song=preloaded_sb,
                    arrow_model=arrow_model,
                    max_batch_size=batch_cap,
                    timings_list=timings_list,
                    records_list=records_list,
                    counts_list=counts_list,
                    compile_step_inductor=stage_helpers.should_compile_step_inductor(
                        bucket_len,
                        bucket_counts[bucket_len],
                        override=base_cfg.compile_step_inductor,
                        min_bucket_count=base_cfg.inductor_min_bucket_count,
                        long_seq_bucket_len=base_cfg.inductor_long_seq_bucket_len,
                        ensemble_size=stage_helpers.resolve_arrow_ensemble_size(
                            arrow_model
                        ),
                    ),
                    hold_probs_by_song=hold_probs_by_song,
                    hold_end_probs_by_song=hold_end_probs_by_song,
                )
            )
            stats_after = selection_eval.get_static_step_runner_stats()
            sb_label = (
                sb_items[0][0].song_key
                if len(sb_items) == 1
                else f"{sb_items[0][0].song_key}+{len(sb_items) - 1}"
            )
            watchdog.record_phase2(
                sb_idx,
                n_batches,
                sb_label,
                s2_s=dt_s2,
                audio_s=dt_audio,
                max_steps=max_steps,
                n_charts_flat=n_flat,
                bucket_len=bucket_len,
                graph_captures_delta=stats_after["captures"] - stats_before["captures"],
                nonfinite_delta=stats_after["nonfinite_events"]
                - stats_before["nonfinite_events"],
                max_streak=max_streak,
                max_fast_jack=max_jack,
                device=target_device,
                progress=progress,
                max_sec_per_song=float(max_sec_per_song),
            )
            del preloaded_sb
    finally:
        if offloaded_stage2:
            ssl_features.release_cached_ssl_models(intentional=True)
            stage_helpers.set_arrow_model_device(arrow_model, target_device)
        if offloaded_stage1:
            stage_helpers.set_onset_model_device(onset_model, target_device)

    total_wall = time.monotonic() - t_start
    n_total_charts = sum(len(s.charts) for s in song_groups)
    watchdog_summary = watchdog.summary()
    started_utc = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    reports: list[dict[str, Any]] = []
    for c_idx, cand_cfg in enumerate(decoding_configs):
        cand_seeds = tuple(int(s) for s in seeds) if seeds else (int(cand_cfg.seed),)
        mode_summaries = {
            mode: aggregation.aggregate_mode_results(
                records_list[c_idx][mode],
                song_chart_counts=counts_list[c_idx][mode],
                elapsed_sec=timings_list[c_idx][f"mode_elapsed:{mode}"],
                n_songs=len(song_groups),
                seeds=cand_seeds,
            )
            for mode in modes
        }
        cand_total = (
            timings_list[c_idx]["audio_load_s"]
            + timings_list[c_idx]["beat_track_s"]
            + timings_list[c_idx]["stage1_s"]
            + timings_list[c_idx]["stage2_s"]
            + timings_list[c_idx]["scoring_s"]
        )
        reports.append(
            {
                "schema_version": types.SCHEMA_VERSION,
                "run_name": f"{run_name_prefix}_{c_idx}",
                "started_utc": started_utc,
                "n_songs": len(song_groups),
                "n_charts": n_total_charts,
                "modes": mode_summaries,
                "attribution": diagnostics.compute_stage_attribution(mode_summaries),
                "silence_grounding": {
                    "checked": False,
                    "silence_n_pred": 0,
                    "passed": True,
                },
                "perf_profile": {
                    **diagnostics.build_perf_profile(
                        total_eval_s=cand_total,
                        audio_load_s=timings_list[c_idx]["audio_load_s"],
                        beat_track_s=timings_list[c_idx]["beat_track_s"],
                        stage1_s=timings_list[c_idx]["stage1_s"],
                        stage2_s=timings_list[c_idx]["stage2_s"],
                        scoring_s=timings_list[c_idx]["scoring_s"],
                        cache_hits=cache.cache_hits,
                        cache_misses=cache.cache_misses,
                        n_songs=len(song_groups),
                        n_charts=n_total_charts,
                        n_stage1_passes=max(
                            1, sum(1 for m in modes if m != types.MODE_ORACLE_ONSETS)
                        ),
                        n_stage2_passes=max(1, len(modes) * len(cand_seeds)),
                        live_watchdog=watchdog_summary,
                    ),
                    "live_watchdog": watchdog_summary,
                },
                "decoding": dataclasses.asdict(cand_cfg),
                "cache_stats": {
                    "enabled": cache_dir is not None,
                    "cache_dir": str(cache_dir) if cache_dir is not None else "",
                    "hits": int(cache.cache_hits),
                    "misses": int(cache.cache_misses),
                },
                "metadata": {"sweep_index": c_idx, "sweep_wall_s": float(total_wall)},
            }
        )
    return reports


__all__ = [
    "evaluate_e2e_decoding_sweep",
    "evaluate_e2e_pipeline",
]
