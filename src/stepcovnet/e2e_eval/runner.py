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

from stepcovnet import generator, runtime
from stepcovnet.e2e_eval import (
    aggregation,
    diagnostics,
    stage1_cache,
    stage2_packing,
    stage_helpers,
    superbatch,
    types,
)
from stepcovnet.e2e_eval import watchdog as watchdog_mod
from stepcovnet.ssl import features as ssl_features
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage2 import evaluation as selection_eval
from stepcovnet.stage2 import kind_planner
from stepcovnet.stage2.evaluation import sampling


def _run_phase2_superbatches(
    superbatches: collections.abc.Sequence[tuple[int, int, list[types.Phase2Item]]],
    *,
    modes: collections.abc.Sequence[str],
    per_chart_repeats: int,
    arrow_model: Any,
    base_cfg: types.E2eDecodingConfig,
    timings_targets: collections.abc.Sequence[dict[str, float]],
    target_device: Any,
    watchdog: watchdog_mod.LivePerfWatchdog,
    progress: bool,
    max_sec_per_song: float,
    eval_fn: collections.abc.Callable[
        [list[types.Phase2Item], int, list[generator.PreloadedSelectionAudio], bool],
        tuple[float, int, int, int, float],
    ],
) -> None:
    """Execute Phase-2 super-batches with audio preloading and break-even Inductor gating."""
    n_batches = len(superbatches)
    bucket_counts, bucket_total_steps = stage2_packing.compute_bucket_step_totals(
        superbatches,
        modes=modes,
        per_chart_repeats=per_chart_repeats,
    )
    ens_size = stage_helpers.resolve_arrow_ensemble_size(arrow_model)
    for sb_idx, (bucket_len, batch_cap, sb_items) in enumerate(superbatches, start=1):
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
        for tm in timings_targets:
            tm["audio_load_s"] += dt_audio
        stats_before = selection_eval.get_static_step_runner_stats()
        use_inductor = stage_helpers.should_compile_step_inductor(
            bucket_len,
            bucket_counts[bucket_len],
            override=base_cfg.compile_step_inductor,
            min_bucket_count=base_cfg.inductor_min_bucket_count,
            long_seq_bucket_len=base_cfg.inductor_long_seq_bucket_len,
            ensemble_size=ens_size,
            total_steps=bucket_total_steps[bucket_len],
            min_total_steps=base_cfg.inductor_min_total_steps,
        )
        dt_s2, n_flat, max_steps, max_streak, max_fast_jack = eval_fn(
            sb_items, batch_cap, preloaded_sb, use_inductor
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
        s1_beat_card_weight=cfg.s1_beat_card_weight,
        s1_density_clamp_band=cfg.s1_density_clamp_band,
        s1_density_clamp_max_shift=cfg.s1_density_clamp_max_shift,
        s1_gap4_nms_prob_cap=cfg.s1_gap4_nms_prob_cap,
        s1_phrase_consistency_alpha=cfg.s1_phrase_consistency_alpha,
        s1_phrase_consistency_sim_threshold=cfg.s1_phrase_consistency_sim_threshold,
        s1_quiet_rel_db=cfg.s1_quiet_rel_db,
        s1_quiet_window_sec=cfg.s1_quiet_window_sec,
        threshold=cfg.threshold,
        subslot_offset_scale=cfg.subslot_offset_scale,
        use_struct_bar=stage1_inference.needs_struct_bar(onset_model),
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
    jump_probs_by_song: dict[str, dict[str, list[np.ndarray | None]]] = {}
    slot_prob_grids_by_song: dict[str, dict[str, list[np.ndarray | None]]] | None = (
        {} if float(cfg.joint_rerank_lambda) > 0.0 else None
    )
    want_kind_planner_stems48 = kind_planner.kind_planner_requires_stems48(
        cfg.selection_kind_planner_path
    )
    stems48_44k_by_song: dict[str, dict[str, np.ndarray | None]] | None = (
        {} if want_kind_planner_stems48 else None
    )
    is_cuda = getattr(target_device, "type", None) == "cuda"
    needs_phase1_gpu = is_cuda and (
        any(m != types.MODE_ORACLE_ONSETS for m in modes)
        or float(cfg.selection_s1_hold_prior_alpha) != 0.0
        or float(cfg.s1_hold_end_alpha) != 0.0
        or float(cfg.selection_s1_jump_prior_alpha) != 0.0
        or float(cfg.selection_s1_hold_rate_control) > 0.0
        or float(cfg.selection_s1_hold_rc_gate) > 0.0
        or want_kind_planner_stems48
        or bool(check_silence_fp)
    )
    offloaded_stage2 = False
    offloaded_stage1 = False
    hmm_params = (
        stage1_inference.resolve_stage1_beat_hmm_params(
            onset_model,
            s1_beat_hmm_alpha=cfg.s1_beat_hmm_alpha,
        )
        if float(cfg.s1_beat_hmm_alpha) > 0.0
        else None
    )
    try:
        if needs_phase1_gpu:
            offloaded_stage2 = stage_helpers.set_arrow_model_device(arrow_model, "cpu")
            if offloaded_stage2:
                watchdog_mod.release_cuda_stage_cache(target_device)

        phase1_kw: dict[str, Any] = {}
        if slot_prob_grids_by_song is not None:
            phase1_kw["out_slot_prob_grids_by_song"] = slot_prob_grids_by_song
        if stems48_44k_by_song is not None:
            phase1_kw["out_stems48_44k_by_song"] = stems48_44k_by_song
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
            out_jump_probs_by_song=jump_probs_by_song,
            beat_hmm_params=hmm_params,
            **phase1_kw,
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
            stage_helpers.release_hdemucs_cuda_cache()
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
        _run_phase2_superbatches(
            superbatches,
            modes=modes,
            per_chart_repeats=len(seed_list),
            arrow_model=arrow_model,
            base_cfg=cfg,
            timings_targets=(timings,),
            target_device=target_device,
            watchdog=watchdog,
            progress=progress,
            max_sec_per_song=max_sec_per_song,
            eval_fn=lambda sb_items, batch_cap, preloaded_sb, use_inductor: (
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
                    compile_step_inductor=use_inductor,
                    hold_probs_by_song=hold_probs_by_song,
                    hold_end_probs_by_song=hold_end_probs_by_song,
                    jump_probs_by_song=jump_probs_by_song,
                    **(
                        {"slot_prob_grids_by_song": slot_prob_grids_by_song}
                        if slot_prob_grids_by_song is not None
                        else {}
                    ),
                    stems48_44k_by_song=stems48_44k_by_song,
                )
            ),
        )
    finally:
        if offloaded_stage2:
            stage_helpers.release_hdemucs_cuda_cache()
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

    timings["scoring_s"] += time.monotonic() - t_agg
    total_eval_s = time.monotonic() - t_total_start
    n_total_charts = sum(len(s.charts) for s in song_groups)
    watchdog_summary = watchdog.summary()
    started_utc = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    return diagnostics.build_e2e_report(
        run_name=run_name,
        started_utc=started_utc,
        song_groups=song_groups,
        n_total_charts=n_total_charts,
        modes=modes,
        seed_list=seed_list,
        mode_summaries=mode_summaries,
        silence_grounding=silence_grounding,
        total_eval_s=total_eval_s,
        timings=timings,
        cache_hits=cache.cache_hits,
        cache_misses=cache.cache_misses,
        watchdog_summary=watchdog_summary,
        decoding_dict=dataclasses.asdict(cfg),
        cache_dir=cache_dir,
        metadata=dict(metadata) if metadata is not None else {},
    )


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
        s1_beat_card_weight=base_cfg.s1_beat_card_weight,
        s1_density_clamp_band=base_cfg.s1_density_clamp_band,
        s1_density_clamp_max_shift=base_cfg.s1_density_clamp_max_shift,
        s1_gap4_nms_prob_cap=base_cfg.s1_gap4_nms_prob_cap,
        s1_phrase_consistency_alpha=base_cfg.s1_phrase_consistency_alpha,
        s1_phrase_consistency_sim_threshold=base_cfg.s1_phrase_consistency_sim_threshold,
        s1_quiet_rel_db=base_cfg.s1_quiet_rel_db,
        s1_quiet_window_sec=base_cfg.s1_quiet_window_sec,
        threshold=base_cfg.threshold,
        subslot_offset_scale=base_cfg.subslot_offset_scale,
        use_struct_bar=stage1_inference.needs_struct_bar(onset_model),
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
    jump_probs_by_song: dict[str, dict[str, list[np.ndarray | None]]] = {}
    want_kind_planner_stems48 = any(
        kind_planner.kind_planner_requires_stems48(c.selection_kind_planner_path)
        for c in decoding_configs
    )
    stems48_44k_by_song: dict[str, dict[str, np.ndarray | None]] | None = (
        {} if want_kind_planner_stems48 else None
    )
    phase1_cfg = base_cfg
    for attr_name, positive_only in (
        ("selection_s1_hold_prior_alpha", False),
        ("s1_hold_end_alpha", False),
        ("selection_s1_jump_prior_alpha", False),
        ("selection_s1_hold_rate_control", True),
        ("selection_s1_hold_rc_gate", True),
    ):
        if float(getattr(phase1_cfg, attr_name)) == 0.0:
            vals = [
                float(getattr(c, attr_name))
                for c in decoding_configs
                if (
                    float(getattr(c, attr_name)) > 0.0
                    if positive_only
                    else float(getattr(c, attr_name)) != 0.0
                )
            ]
            if vals:
                phase1_cfg = dataclasses.replace(phase1_cfg, **{attr_name: vals[0]})
    is_cuda = getattr(target_device, "type", None) == "cuda"
    needs_phase1_gpu = is_cuda and (
        any(m != types.MODE_ORACLE_ONSETS for m in modes)
        or float(phase1_cfg.selection_s1_hold_prior_alpha) != 0.0
        or float(phase1_cfg.s1_hold_end_alpha) != 0.0
        or float(phase1_cfg.selection_s1_jump_prior_alpha) != 0.0
        or float(phase1_cfg.selection_s1_hold_rate_control) > 0.0
        or float(phase1_cfg.selection_s1_hold_rc_gate) > 0.0
        or want_kind_planner_stems48
    )
    offloaded_stage2 = False
    offloaded_stage1 = False
    hmm_params = (
        stage1_inference.resolve_stage1_beat_hmm_params(
            onset_model,
            s1_beat_hmm_alpha=phase1_cfg.s1_beat_hmm_alpha,
        )
        if float(phase1_cfg.s1_beat_hmm_alpha) > 0.0
        else None
    )
    try:
        if needs_phase1_gpu:
            offloaded_stage2 = stage_helpers.set_arrow_model_device(arrow_model, "cpu")
            if offloaded_stage2:
                watchdog_mod.release_cuda_stage_cache(target_device)
        sweep_phase1_kw: dict[str, Any] = {}
        if stems48_44k_by_song is not None:
            sweep_phase1_kw["out_stems48_44k_by_song"] = stems48_44k_by_song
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
            out_jump_probs_by_song=jump_probs_by_song,
            beat_hmm_params=hmm_params,
            **sweep_phase1_kw,
        )
        if is_cuda:
            stage_helpers.set_onset_model_device(onset_model, "cpu")
            offloaded_stage1 = True
            stage_helpers.release_beat_this_cuda_cache()
            stage_helpers.release_hdemucs_cuda_cache()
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
        # Partition heterogeneous (fast_jack_penalty, fast_jump_overlap_penalty)
        # candidates OUTSIDE the super-batch loop so every group keeps stable
        # (batch_size, bucket_len) CUDAGraph / Inductor cache hits across songs
        # and packs small groups across multiple songs per super-batch.
        ft_cur = sampling.get_active_fast_transition_guard()
        ft_cand_groups: dict[tuple[float, float], list[int]] = {}
        for c_idx, cand_cfg in enumerate(decoding_configs):
            ft_key = (
                float(cand_cfg.selection_fast_jack_penalty)
                if cand_cfg.selection_fast_jack_penalty is not None
                else ft_cur.fast_jack_penalty,
                float(cand_cfg.selection_fast_jump_overlap_penalty)
                if cand_cfg.selection_fast_jump_overlap_penalty is not None
                else ft_cur.fast_jump_overlap_penalty,
            )
            ft_cand_groups.setdefault(ft_key, []).append(c_idx)

        for grp_idxs in ft_cand_groups.values():
            grp_cfgs = [decoding_configs[i] for i in grp_idxs]
            grp_seeds = [seeds_per_cand[i] for i in grp_idxs]
            grp_timings = [timings_list[i] for i in grp_idxs]
            grp_records = [records_list[i] for i in grp_idxs]
            grp_counts = [counts_list[i] for i in grp_idxs]
            max_n_seeds = max(len(s) for s in grp_seeds)
            superbatches = stage_helpers.group_phase2_superbatches(
                sorted_phase2,
                modes=modes,
                n_seeds=max_n_seeds,
                stage2_batch_size=stage2_batch_size,
                device=target_device,
                n_variants=len(grp_idxs),
            )

            def _eval_grp(
                sb_items: list[types.Phase2Item],
                batch_cap: int,
                preloaded_sb: list[generator.PreloadedSelectionAudio],
                use_inductor: bool,
                *,
                _cfgs: list[types.E2eDecodingConfig] = grp_cfgs,
                _seeds: list[tuple[int, ...]] = grp_seeds,
                _timings: list[dict[str, float]] = grp_timings,
                _records: list[dict[str, list[dict[str, Any]]]] = grp_records,
                _counts: list[dict[str, dict[str, list[tuple[int, float, int]]]]] = (
                    grp_counts
                ),
            ) -> tuple[float, int, int, int, float]:
                return superbatch.evaluate_sweep_superbatch(
                    sb_items,
                    modes=modes,
                    decoding_configs=_cfgs,
                    seeds_per_cand=_seeds,
                    preloaded_per_song=preloaded_sb,
                    arrow_model=arrow_model,
                    max_batch_size=batch_cap,
                    timings_list=_timings,
                    records_list=_records,
                    counts_list=_counts,
                    compile_step_inductor=use_inductor,
                    hold_probs_by_song=hold_probs_by_song,
                    hold_end_probs_by_song=hold_end_probs_by_song,
                    jump_probs_by_song=jump_probs_by_song,
                    stems48_44k_by_song=stems48_44k_by_song,
                )

            _run_phase2_superbatches(
                superbatches,
                modes=modes,
                per_chart_repeats=sum(len(sc) for sc in grp_seeds),
                arrow_model=arrow_model,
                base_cfg=grp_cfgs[0],
                timings_targets=grp_timings,
                target_device=target_device,
                watchdog=watchdog,
                progress=progress,
                max_sec_per_song=max_sec_per_song,
                eval_fn=_eval_grp,
            )
    finally:
        if offloaded_stage2:
            stage_helpers.release_hdemucs_cuda_cache()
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
            diagnostics.build_e2e_report(
                run_name=f"{run_name_prefix}_{c_idx}",
                started_utc=started_utc,
                song_groups=song_groups,
                n_total_charts=n_total_charts,
                modes=modes,
                seed_list=cand_seeds,
                mode_summaries=mode_summaries,
                silence_grounding={
                    "checked": False,
                    "silence_n_pred": 0,
                    "passed": True,
                },
                total_eval_s=cand_total,
                timings=timings_list[c_idx],
                cache_hits=cache.cache_hits,
                cache_misses=cache.cache_misses,
                watchdog_summary=watchdog_summary,
                decoding_dict=dataclasses.asdict(cand_cfg),
                cache_dir=cache_dir,
                metadata={"sweep_index": c_idx, "sweep_wall_s": float(total_wall)},
            )
        )
    return reports


__all__ = [
    "evaluate_e2e_decoding_sweep",
    "evaluate_e2e_pipeline",
]
