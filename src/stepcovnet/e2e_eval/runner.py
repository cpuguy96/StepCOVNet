"""Top-level E2E evaluation pipeline and decoding parameter sweep runners."""

from __future__ import annotations

import collections
import collections.abc
import dataclasses
import datetime
import logging
import pathlib
import time
from typing import Any

import numpy as np

from stepcovnet import runtime
from stepcovnet.e2e_eval import (
    aggregation,
    diagnostics,
    partial_resume,
    stage1_cache,
    stage_helpers,
    superbatch,
    types,
)
from stepcovnet.e2e_eval import watchdog as watchdog_mod
from stepcovnet.e2e_eval.sweeps import phase2_loop, superbatch_sweep_rerank
from stepcovnet.generator import selection_audio
from stepcovnet.ssl import features as ssl_features
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage2 import kind_planner

_run_phase2_superbatches = phase2_loop.run_phase2_superbatches
_LOGGER = logging.getLogger(__name__)


def _best_effort_release_phase1_caches(target_device: Any) -> None:
    """Run every Phase-1 cache flush independently during error unwind."""
    steps: tuple[tuple[str, collections.abc.Callable[[], Any]], ...] = (
        ("beat_this", stage_helpers.release_beat_this_cuda_cache),
        ("hdemucs", stage_helpers.release_hdemucs_cuda_cache),
        (
            "ssl",
            lambda: ssl_features.release_cached_ssl_models(intentional=True),
        ),
        (
            "cuda_stage_cache",
            lambda: watchdog_mod.release_cuda_stage_cache(target_device),
        ),
    )
    for name, fn in steps:
        try:
            fn()
        except Exception as exc:
            _LOGGER.warning("Phase-1 CUDA cleanup step %s failed: %s", name, exc)


def _finalize_cuda_stage_devices(
    *,
    onset_model: Any,
    arrow_model: Any,
    target_device: Any,
    is_cuda: bool,
    moved_onset_to_cuda: bool,
    offloaded_stage1: bool,
    offloaded_stage2: bool,
    flushing_phase1_caches: bool,
    restoring_arrow: bool,
    restore_onset_device: bool,
) -> None:
    """Restore Stage-1/Stage-2 devices and flush CUDA caches on phase exit."""
    if moved_onset_to_cuda or offloaded_stage2 or flushing_phase1_caches:
        try:
            if is_cuda and not offloaded_stage1:
                stage_helpers.set_onset_model_device(onset_model, "cpu")
        finally:
            _best_effort_release_phase1_caches(target_device)
        if offloaded_stage2:
            stage_helpers.set_arrow_model_device(arrow_model, target_device)
    elif restoring_arrow:
        _best_effort_release_phase1_caches(target_device)
    elif offloaded_stage1 and restore_onset_device:
        stage_helpers.set_onset_model_device(onset_model, target_device)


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
    restore_onset_device: bool = True,
    partial_output_path: str | pathlib.Path | None = None,
    resume_partial: bool = True,
    config_fingerprint: str = "",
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
        s1_intro_preroll_beats=cfg.s1_intro_preroll_beats,
        s1_intro_threshold=cfg.s1_intro_threshold,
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

    partial_store: partial_resume.PartialEvalStore | None = None
    active_song_groups = list(song_groups)
    if partial_output_path is not None:
        eff_fp = config_fingerprint or partial_resume.compute_eval_config_fingerprint(
            training_index_paths=(),
            preset=None,
            split="",
            exclude_normalized_ids=(),
            exclude_bundles=(),
            exclude_difficulties=(),
            max_songs=0,
            difficulties=None,
            modes=modes,
            seeds=seed_list,
            check_silence_fp=bool(check_silence_fp),
            onset_paths=(),
            onset_weights=None,
            onset_hold_weights=None,
            onset_jump_weights=None,
            onset_intro_weights=None,
            onset_combiner_path=None,
            arrow_paths=(),
            arrow_weights=None,
            arrow_blend_mode="",
            arrow_meta_stacker_path=None,
            selection_weight_int8=bool(cfg.selection_weight_int8),
            decoding=cfg,
            onset_fingerprint=onset_fingerprint,
            song_manifest=[(s.song_key, len(s.charts)) for s in song_groups],
        )
        partial_store = partial_resume.PartialEvalStore(
            pathlib.Path(partial_output_path),
            config_fingerprint=eff_fp,
            modes=modes,
        )
        if resume_partial:
            n_restored = partial_store.load()
            if n_restored > 0:
                valid_song_keys = {s.song_key for s in song_groups}
                restored_keys: set[str] = set()
                for s_key, entry in partial_store.entries.items():
                    if s_key not in valid_song_keys:
                        continue
                    restored_keys.add(s_key)
                    for mode in modes:
                        records_by_mode[mode].extend(entry.records_by_mode[mode])
                        counts_by_mode[mode][s_key].extend(entry.counts_by_mode[mode])
                    for tk, tv in entry.timings.items():
                        if tk in timings:
                            timings[tk] += float(tv)
                if restored_keys:
                    active_song_groups = [
                        s for s in song_groups if s.song_key not in restored_keys
                    ]
                    if progress:
                        print(
                            f"[e2e-resume] Restored {len(restored_keys)}/{len(song_groups)} "
                            f"song(s) from {partial_store.path}",
                            flush=True,
                        )
        else:
            partial_store.clear()

    watchdog = watchdog_mod.LivePerfWatchdog()
    hold_probs_by_song: dict[str, dict[str, list[np.ndarray | None]]] = {}
    hold_end_probs_by_song: dict[str, dict[str, list[np.ndarray | None]]] = {}
    jump_probs_by_song: dict[str, dict[str, list[np.ndarray | None]]] = {}
    slot_prob_grids_by_song: dict[str, dict[str, list[np.ndarray | None]]] | None = (
        {} if float(cfg.joint_rerank_lambda) > 0.0 else None
    )
    want_kind_planner_stems48 = (
        kind_planner.kind_planner_requires_stems48(cfg.selection_kind_planner_path)
        or selection_audio.arrow_model_requires_stems48(arrow_model)
        or bool(cfg.selection_drum_repeat_guard)
        or float(cfg.selection_drum_repeat_jack_bonus) > 0.0
    )
    stems48_44k_by_song: dict[str, dict[str, np.ndarray | None]] | None = (
        {} if want_kind_planner_stems48 else None
    )
    want_kind_planner_accomp_hpss48 = kind_planner.kind_planner_requires_accomp_hpss48(
        cfg.selection_kind_planner_path
    )
    want_kind_planner_spectral48_44k = (
        kind_planner.kind_planner_requires_spectral48_44k(
            cfg.selection_kind_planner_path
        )
    )
    accomp_hpss48_by_song: dict[str, dict[str, np.ndarray | None]] | None = (
        {} if want_kind_planner_accomp_hpss48 else None
    )
    spectral48_44k_by_song: dict[str, dict[str, np.ndarray | None]] | None = (
        {} if want_kind_planner_spectral48_44k else None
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
        or want_kind_planner_accomp_hpss48
        or want_kind_planner_spectral48_44k
        or bool(check_silence_fp)
    )
    if (
        needs_phase1_gpu
        and active_song_groups
        and stage_helpers.phase1_is_fully_cached(
            active_song_groups,
            modes=modes,
            decoding=cfg,
            onset_model=onset_model,
            cache=cache,
            check_silence_fp=bool(check_silence_fp),
            want_slot_grids=(slot_prob_grids_by_song is not None),
            want_stems48_44k=want_kind_planner_stems48,
            want_accomp_hpss48=want_kind_planner_accomp_hpss48,
            want_spectral48_44k=want_kind_planner_spectral48_44k,
        )
    ):
        needs_phase1_gpu = False
    offloaded_stage2 = False
    offloaded_stage1 = False
    moved_onset_to_cuda = False
    flushing_phase1_caches = False
    restoring_arrow = False
    hmm_params = (
        stage1_inference.resolve_stage1_beat_hmm_params(
            onset_model,
            s1_beat_hmm_alpha=cfg.s1_beat_hmm_alpha,
        )
        if float(cfg.s1_beat_hmm_alpha) > 0.0
        else None
    )
    try:
        if not active_song_groups:
            silence_grounding = {
                "checked": False,
                "silence_n_pred": 0,
                "passed": True,
            }
            if check_silence_fp:
                if is_cuda:
                    offloaded_stage2 = stage_helpers.offload_stage2_for_phase1(
                        arrow_model, target_device
                    )
                    moved_onset_to_cuda = True
                    stage_helpers.set_onset_model_device(onset_model, target_device)
                silence_grounding = diagnostics.check_stage1_silence_fp(
                    onset_model,
                    threshold=cfg.threshold,
                    device=target_device,
                    s1_density_clamp_band=cfg.s1_density_clamp_band,
                    s1_density_clamp_max_shift=cfg.s1_density_clamp_max_shift,
                    s1_gap4_nms_prob_cap=cfg.s1_gap4_nms_prob_cap,
                )
        else:
            if needs_phase1_gpu:
                offloaded_stage2 = stage_helpers.offload_stage2_for_phase1(
                    arrow_model, target_device
                )
                moved_onset_to_cuda = True
                stage_helpers.set_onset_model_device(onset_model, target_device)

            phase1_kw: dict[str, Any] = {}
            if slot_prob_grids_by_song is not None:
                phase1_kw["out_slot_prob_grids_by_song"] = slot_prob_grids_by_song
            if stems48_44k_by_song is not None:
                phase1_kw["out_stems48_44k_by_song"] = stems48_44k_by_song
            if accomp_hpss48_by_song is not None:
                phase1_kw["out_accomp_hpss48_by_song"] = accomp_hpss48_by_song
            if spectral48_44k_by_song is not None:
                phase1_kw["out_spectral48_44k_by_song"] = spectral48_44k_by_song
            phase1_items = stage_helpers.resolve_phase1_for_songs(
                active_song_groups,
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

            silence_grounding = {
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
                flushing_phase1_caches = True
                stage_helpers.set_onset_model_device(onset_model, "cpu")
                moved_onset_to_cuda = False
                offloaded_stage1 = True
                stage_helpers.release_beat_this_cuda_cache()
                stage_helpers.release_hdemucs_cuda_cache()
            ssl_features.release_cached_ssl_models(intentional=True)
            watchdog_mod.release_cuda_stage_cache(target_device)
            flushing_phase1_caches = False
            if is_cuda:
                offloaded_stage2 = False
                restoring_arrow = True
                stage_helpers.set_arrow_model_device(arrow_model, target_device)
                restoring_arrow = False

            sorted_phase2 = sorted(
                phase1_items,
                key=lambda item: stage_helpers.song_stage2_sort_key(item[0], item[2]),
            )
            eff_best_of_n = superbatch_sweep_rerank.effective_best_of_n(cfg)
            eff_repeats = len(seed_list) * eff_best_of_n
            superbatches = stage_helpers.group_phase2_superbatches(
                sorted_phase2,
                modes=modes,
                n_seeds=eff_repeats,
                stage2_batch_size=stage2_batch_size,
                device=target_device,
            )

            def _eval_and_checkpoint(
                sb_items: list[types.Phase2Item],
                batch_cap: int,
                preloaded_sb: list[Any],
                use_inductor: bool,
            ) -> tuple[float, int, int, int, float]:
                prev_lens = {m: len(records_by_mode[m]) for m in modes}
                prev_timings = dict(timings)
                result = superbatch.evaluate_superbatch_with_decoding(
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
                    accomp_hpss48_by_song=accomp_hpss48_by_song,
                    spectral48_44k_by_song=spectral48_44k_by_song,
                )
                if partial_store is not None and sb_items:
                    n_sb = float(len(sb_items))
                    delta_timings = {
                        k: (timings[k] - prev_timings.get(k, 0.0)) / n_sb
                        for k in timings
                        if timings[k] != prev_timings.get(k, 0.0)
                    }
                    new_entries: list[partial_resume.PartialSongEntry] = []
                    for sb_song, _sb_grid, _sb_onsets in sb_items:
                        s_key = sb_song.song_key
                        s_recs = {
                            m: [
                                r
                                for r in records_by_mode[m][prev_lens[m] :]
                                if str(r.get("song_key", "")) == s_key
                            ]
                            for m in modes
                        }
                        if all(
                            len(s_recs[m]) == len(sb_song.charts) * len(seed_list)
                            for m in modes
                        ):
                            new_entries.append(
                                partial_resume.PartialSongEntry(
                                    song_key=s_key,
                                    config_fingerprint=partial_store.config_fingerprint,
                                    records_by_mode=s_recs,
                                    counts_by_mode={
                                        m: list(counts_by_mode[m].get(s_key, ()))
                                        for m in modes
                                    },
                                    timings=delta_timings,
                                )
                            )
                    partial_store.record_songs(new_entries)
                return result

            _run_phase2_superbatches(
                superbatches,
                modes=modes,
                per_chart_repeats=eff_repeats,
                arrow_model=arrow_model,
                base_cfg=cfg,
                timings_targets=(timings,),
                target_device=target_device,
                watchdog=watchdog,
                progress=progress,
                max_sec_per_song=max_sec_per_song,
                cache_dir=cache_dir,
                eval_fn=_eval_and_checkpoint,
            )
    finally:
        _finalize_cuda_stage_devices(
            onset_model=onset_model,
            arrow_model=arrow_model,
            target_device=target_device,
            is_cuda=is_cuda,
            moved_onset_to_cuda=moved_onset_to_cuda,
            offloaded_stage1=offloaded_stage1,
            offloaded_stage2=offloaded_stage2,
            flushing_phase1_caches=flushing_phase1_caches,
            restoring_arrow=restoring_arrow,
            restore_onset_device=restore_onset_device,
        )

    t_agg = time.monotonic()
    mode_summaries: dict[str, dict[str, Any]] = {}
    for mode in modes:
        if partial_store is not None:
            records_by_mode[mode].sort(
                key=lambda r: (
                    str(r.get("song_key", "")),
                    str(r.get("difficulty", "")),
                    int(r.get("meter", 0)),
                    int(r.get("seed_value", 0)),
                )
            )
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
    report = diagnostics.build_e2e_report(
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
    if progress:
        for warn_msg in report["perf_profile"].get("warnings", ()):
            print(warn_msg, flush=True)
    return report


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
    restore_onset_device: bool = True,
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
        s1_intro_preroll_beats=base_cfg.s1_intro_preroll_beats,
        s1_intro_threshold=base_cfg.s1_intro_threshold,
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
        or bool(c.selection_drum_repeat_guard)
        or float(c.selection_drum_repeat_jack_bonus) > 0.0
        for c in decoding_configs
    ) or selection_audio.arrow_model_requires_stems48(arrow_model)
    stems48_44k_by_song: dict[str, dict[str, np.ndarray | None]] | None = (
        {} if want_kind_planner_stems48 else None
    )
    want_kind_planner_accomp_hpss48 = any(
        kind_planner.kind_planner_requires_accomp_hpss48(c.selection_kind_planner_path)
        for c in decoding_configs
    )
    want_kind_planner_spectral48_44k = any(
        kind_planner.kind_planner_requires_spectral48_44k(c.selection_kind_planner_path)
        for c in decoding_configs
    )
    accomp_hpss48_by_song: dict[str, dict[str, np.ndarray | None]] | None = (
        {} if want_kind_planner_accomp_hpss48 else None
    )
    spectral48_44k_by_song: dict[str, dict[str, np.ndarray | None]] | None = (
        {} if want_kind_planner_spectral48_44k else None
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
        or want_kind_planner_accomp_hpss48
        or want_kind_planner_spectral48_44k
    )
    if needs_phase1_gpu and stage_helpers.phase1_is_fully_cached(
        song_groups,
        modes=modes,
        decoding=phase1_cfg,
        onset_model=onset_model,
        cache=cache,
        check_silence_fp=False,
        want_slot_grids=False,
        want_stems48_44k=want_kind_planner_stems48,
        want_accomp_hpss48=want_kind_planner_accomp_hpss48,
        want_spectral48_44k=want_kind_planner_spectral48_44k,
    ):
        needs_phase1_gpu = False
    offloaded_stage2 = False
    offloaded_stage1 = False
    moved_onset_to_cuda = False
    flushing_phase1_caches = False
    restoring_arrow = False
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
            offloaded_stage2 = stage_helpers.offload_stage2_for_phase1(
                arrow_model, target_device
            )
            moved_onset_to_cuda = True
            stage_helpers.set_onset_model_device(onset_model, target_device)
        sweep_phase1_kw: dict[str, Any] = {}
        if stems48_44k_by_song is not None:
            sweep_phase1_kw["out_stems48_44k_by_song"] = stems48_44k_by_song
        if accomp_hpss48_by_song is not None:
            sweep_phase1_kw["out_accomp_hpss48_by_song"] = accomp_hpss48_by_song
        if spectral48_44k_by_song is not None:
            sweep_phase1_kw["out_spectral48_44k_by_song"] = spectral48_44k_by_song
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
            flushing_phase1_caches = True
            stage_helpers.set_onset_model_device(onset_model, "cpu")
            moved_onset_to_cuda = False
            offloaded_stage1 = True
            stage_helpers.release_beat_this_cuda_cache()
            stage_helpers.release_hdemucs_cuda_cache()
        ssl_features.release_cached_ssl_models(intentional=True)
        watchdog_mod.release_cuda_stage_cache(target_device)
        flushing_phase1_caches = False
        if is_cuda:
            offloaded_stage2 = False
            restoring_arrow = True
            stage_helpers.set_arrow_model_device(arrow_model, target_device)
            restoring_arrow = False

        sorted_phase2 = sorted(
            phase1_items,
            key=lambda item: stage_helpers.song_stage2_sort_key(item[0], item[2]),
        )
        seeds_per_cand = [
            tuple(int(s) for s in seeds) if seeds else (int(cand_cfg.seed),)
            for cand_cfg in decoding_configs
        ]
        # Per-row decoding and Best-of-N overrides execute inside one fused
        # super-batch pass across all arms.
        eff_bon_per_cand = [
            superbatch_sweep_rerank.effective_best_of_n(cand_cfg)
            for cand_cfg in decoding_configs
        ]
        eff_repeats_per_cand = [
            len(cand_seeds) * eff_bon
            for cand_seeds, eff_bon in zip(
                seeds_per_cand, eff_bon_per_cand, strict=True
            )
        ]
        superbatches = stage_helpers.group_phase2_superbatches(
            sorted_phase2,
            modes=modes,
            n_seeds=len(seeds_per_cand[0]),
            stage2_batch_size=stage2_batch_size,
            device=target_device,
            n_variants=sum(eff_bon_per_cand),
        )
        _run_phase2_superbatches(
            superbatches,
            modes=modes,
            per_chart_repeats=sum(eff_repeats_per_cand),
            arrow_model=arrow_model,
            base_cfg=decoding_configs[0],
            timings_targets=timings_list,
            target_device=target_device,
            watchdog=watchdog,
            progress=progress,
            max_sec_per_song=max_sec_per_song,
            cache_dir=cache_dir,
            eval_fn=lambda sb_items, batch_cap, preloaded_sb, use_inductor: (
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
                    compile_step_inductor=use_inductor,
                    hold_probs_by_song=hold_probs_by_song,
                    hold_end_probs_by_song=hold_end_probs_by_song,
                    jump_probs_by_song=jump_probs_by_song,
                    stems48_44k_by_song=stems48_44k_by_song,
                    accomp_hpss48_by_song=accomp_hpss48_by_song,
                    spectral48_44k_by_song=spectral48_44k_by_song,
                )
            ),
        )
    finally:
        _finalize_cuda_stage_devices(
            onset_model=onset_model,
            arrow_model=arrow_model,
            target_device=target_device,
            is_cuda=is_cuda,
            moved_onset_to_cuda=moved_onset_to_cuda,
            offloaded_stage1=offloaded_stage1,
            offloaded_stage2=offloaded_stage2,
            flushing_phase1_caches=flushing_phase1_caches,
            restoring_arrow=restoring_arrow,
            restore_onset_device=restore_onset_device,
        )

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
        cand_report = diagnostics.build_e2e_report(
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
        if progress:
            for warn_msg in cand_report["perf_profile"].get("warnings", ()):
                print(warn_msg, flush=True)
        reports.append(cand_report)
    return reports


__all__ = [
    "evaluate_e2e_decoding_sweep",
    "evaluate_e2e_pipeline",
]
