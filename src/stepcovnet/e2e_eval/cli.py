"""CLI module for full end-to-end audio-to-StepMania chart evaluation."""

from __future__ import annotations

import contextlib
import os
import pathlib
import sys
from collections.abc import Sequence
from typing import Any

import numpy as np

from stepcovnet import beat_tracking, e2e_eval, generator, runtime
from stepcovnet.core import preset_validators, pretrained, wsl_gpu
from stepcovnet.dataset_prep import feature_extract
from stepcovnet.e2e_eval import eval_cli as e2e_eval_cli
from stepcovnet.e2e_eval import (
    multi_suite,
    partial_resume,
    stage1_cache,
    stage_helpers,
    superbatch,
    watchdog,
)
from stepcovnet.ssl import features as ssl_features
from stepcovnet.stage1 import inference as onset_models
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage1.inference import member_cache as stage1_member_cache
from stepcovnet.stage2 import weight_int8
from stepcovnet.stage2.evaluation import sampling

__all__ = [
    "SCRIPT_REL",
    "default_inductor_cache_dir",
    "default_stage1_cache_dir",
    "main",
    "resolve_cli_cache_dir",
]

SCRIPT_REL = "scripts/eval_e2e_charts.py"

_build_parser = e2e_eval_cli.build_parser
_compute_onset_fingerprint = e2e_eval_cli.compute_onset_fingerprint
_validate_cli_args = e2e_eval_cli.validate_cli_args
_print_summary = e2e_eval_cli.print_summary
_load_sweep_configs = e2e_eval_cli.load_sweep_configs


def default_inductor_cache_dir() -> str:
    """Return preferred native Linux ext4 TorchInductor cache directory."""
    if os.name == "posix":
        cache_home = pathlib.Path(
            os.environ.get("XDG_CACHE_HOME") or (pathlib.Path.home() / ".cache")
        )
        if not str(cache_home).startswith("/mnt/"):
            return str(cache_home / "stepcovnet" / "torchinductor_cache")
    return str(
        pathlib.Path(__file__).resolve().parents[3] / "_tmp" / "torchinductor_cache"
    )


def default_stage1_cache_dir(*, repo_root: pathlib.Path | None = None) -> str:
    """Return canonical Stage-1 beat/onset cache directory inside the repository."""
    root = (
        pathlib.Path(repo_root)
        if repo_root is not None
        else pathlib.Path(__file__).resolve().parents[3]
    )
    return str(root / "experiments" / "e2e" / "_s1_cache")


def resolve_cli_cache_dir(
    raw_cache_dir: str | None,
    training_index_paths: Sequence[str],
    *,
    repo_root: pathlib.Path | None = None,
    cwd: pathlib.Path | None = None,
) -> str | None:
    """Resolve CLI ``--cache_dir`` (handling ``'auto'`` and disable tokens).

    Args:
        raw_cache_dir: Raw ``--cache_dir`` argument (``'auto'``, disable token,
            or explicit directory path).
        training_index_paths: Manifest paths passed to ``--training_index_paths``.
        repo_root: Optional repository root override for testing.
        cwd: Optional working directory used to anchor relative manifest paths
            (defaults to ``Path.cwd()``).

    Returns:
        Resolved cache directory string, or ``None`` when caching is disabled.
    """
    text = (raw_cache_dir or "").strip()
    if text.lower() in ("", "none", "off", "false"):
        return None
    if text.lower() != "auto":
        return text
    if not training_index_paths:
        return None
    raw_root = (
        pathlib.Path(repo_root)
        if repo_root is not None
        else pathlib.Path(__file__).resolve().parents[3]
    )
    root = pathlib.Path(os.path.normpath(str(raw_root.absolute())))
    raw_cwd = pathlib.Path(cwd) if cwd is not None else pathlib.Path.cwd()
    base_cwd = pathlib.Path(os.path.normpath(str(raw_cwd.absolute())))
    logical_data_root = root / "data"
    resolved_data_root = logical_data_root.resolve()
    for raw_path in training_index_paths:
        p = pathlib.Path(raw_path)
        joined = p if p.is_absolute() else (base_cwd / p)
        logical_cand = pathlib.Path(os.path.normpath(str(joined)))
        if not logical_cand.is_file():
            return None
        resolved_cand = logical_cand.resolve()
        if not (
            logical_cand.is_relative_to(logical_data_root)
            or resolved_cand.is_relative_to(resolved_data_root)
        ):
            return None
    return default_stage1_cache_dir(repo_root=root)


def _resolve_and_log_cli_cache_dir(
    raw_cache_dir: str | None,
    training_index_paths: Sequence[str],
) -> str | None:
    """Resolve CLI ``--cache_dir`` and log once when ``'auto'`` activates."""
    resolved = resolve_cli_cache_dir(raw_cache_dir, training_index_paths)
    if resolved is not None and (raw_cache_dir or "").strip().lower() == "auto":
        print(f"[e2e-cache] Auto-using Stage-1 cache: {resolved}")
    return resolved


_default_inductor_cache_dir = default_inductor_cache_dir


def _configure_inductor_env() -> None:
    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
    os.environ.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "1")
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", default_inductor_cache_dir())


def _write_sweep_reports(
    out_path: pathlib.Path,
    ranked_reports: list[dict[str, Any]],
    *,
    run_signature: str = "",
) -> None:
    for rep in ranked_reports:
        cand_path = out_path.parent / f"eval_e2e_{rep['run_name']}.json"
        multi_suite.atomic_write_json(cand_path, rep)
    payload: dict[str, Any] = {"candidates": ranked_reports}
    if run_signature:
        payload["multi_suite_signature"] = run_signature
    multi_suite.atomic_write_json(out_path, payload)


def _build_slot_probs_cache(
    *,
    decoding: e2e_eval.E2eDecodingConfig,
    onset_model: Any,
    cache_dir: str | None,
    onset_fingerprint: str,
) -> stage1_cache.E2eStage1Cache:
    """Create the ``E2eStage1Cache`` configured for CLI ``slot_probs`` resolution."""
    return stage1_cache.E2eStage1Cache(
        cache_dir,
        onset_fingerprint=onset_fingerprint,
        s1_bar_phase_tta=decoding.s1_bar_phase_tta,
        s1_intro_preroll_beats=decoding.s1_intro_preroll_beats,
        s1_intro_threshold=decoding.s1_intro_threshold,
        s1_beat_vocab_blend_weight=decoding.s1_beat_vocab_blend_weight,
        s1_beat_hmm_alpha=decoding.s1_beat_hmm_alpha,
        s1_beat_card_weight=decoding.s1_beat_card_weight,
        s1_density_clamp_band=decoding.s1_density_clamp_band,
        s1_density_clamp_max_shift=decoding.s1_density_clamp_max_shift,
        s1_gap4_nms_prob_cap=decoding.s1_gap4_nms_prob_cap,
        s1_phrase_consistency_alpha=decoding.s1_phrase_consistency_alpha,
        s1_phrase_consistency_sim_threshold=decoding.s1_phrase_consistency_sim_threshold,
        s1_quiet_rel_db=decoding.s1_quiet_rel_db,
        s1_quiet_window_sec=decoding.s1_quiet_window_sec,
        threshold=decoding.threshold,
        subslot_offset_scale=decoding.subslot_offset_scale,
        use_struct_bar=stage1_inference.needs_struct_bar(onset_model),
    )


def _slot_probs_are_fully_cached(
    song_groups: Sequence[e2e_eval.E2eSongGroup],
    *,
    modes: Sequence[str],
    decoding: e2e_eval.E2eDecodingConfig,
    onset_model: Any,
    cache_dir: str | None,
    onset_fingerprint: str,
) -> bool:
    """Return True iff every required ``slot_probs`` entry is already cached on disk."""
    cache = _build_slot_probs_cache(
        decoding=decoding,
        onset_model=onset_model,
        cache_dir=cache_dir,
        onset_fingerprint=onset_fingerprint,
    )
    if cache.cache_dir is None:
        return False
    for song in song_groups:
        for mode in modes:
            grid = (
                song.oracle_grid
                if mode in (e2e_eval.MODE_ORACLE_GRID, e2e_eval.MODE_ORACLE_ONSETS)
                else cache.load_grid(
                    song_key=song.song_key,
                    beat_mode=mode,
                    beat_tracker=decoding.beat_tracker,
                    snap_beats=decoding.snap_beats,
                )
            )
            if grid is None:
                return False
            for chart in song.charts:
                eff_td = stage_helpers.resolve_grid_target_density(
                    chart.target_density,
                    oracle_grid=song.oracle_grid,
                    active_grid=grid,
                )
                expected_times = (
                    np.asarray(chart.gt_times_sec, dtype=np.float64)
                    if mode == e2e_eval.MODE_ORACLE_ONSETS
                    else cache.load_onsets(
                        song_key=song.song_key,
                        difficulty=chart.difficulty,
                        meter=chart.meter,
                        target_density=eff_td,
                        beat_mode=mode,
                        beat_times=grid.beat_times,
                    )
                )
                cached_sp = cache.load_slot_probs(
                    song_key=song.song_key,
                    difficulty=chart.difficulty,
                    meter=chart.meter,
                    target_density=eff_td,
                    beat_mode=mode,
                    beat_times=grid.beat_times,
                )
                if cached_sp is None or (
                    expected_times is not None
                    and int(cached_sp.size) != int(expected_times.size)
                ):
                    return False
    return True


def _resolve_slot_probs_for_cli(
    song_groups: Sequence[e2e_eval.E2eSongGroup],
    *,
    modes: Sequence[str],
    decoding: e2e_eval.E2eDecodingConfig,
    onset_model: Any,
    cache_dir: str | None,
    onset_fingerprint: str,
    device: Any,
    beat_hmm_params: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> dict[str, dict[str, list[np.ndarray | None]]]:
    """Resolve and cache Stage-1 ``slot_probs`` for CLI runs enabling slot gating."""
    cache = _build_slot_probs_cache(
        decoding=decoding,
        onset_model=onset_model,
        cache_dir=cache_dir,
        onset_fingerprint=onset_fingerprint,
    )
    out: dict[str, dict[str, list[np.ndarray | None]]] = {}
    for song in song_groups:
        song_slots: dict[str, list[np.ndarray | None]] = {}
        with onset_models.song_phase1_cache_scope():
            for mode in modes:
                grid = (
                    song.oracle_grid
                    if mode in (e2e_eval.MODE_ORACLE_GRID, e2e_eval.MODE_ORACLE_ONSETS)
                    else cache.load_grid(
                        song_key=song.song_key,
                        beat_mode=mode,
                        beat_tracker=decoding.beat_tracker,
                        snap_beats=decoding.snap_beats,
                    )
                )
                if grid is None:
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
                resolved: list[np.ndarray | None] = []
                missed_indices: list[int] = []
                missed_presets: list[stage1_inference.DifficultyPreset] = []
                eff_densities: list[float] = []
                query_times_by_key: dict[str, np.ndarray] = {}
                for idx, chart in enumerate(song.charts):
                    eff_td = stage_helpers.resolve_grid_target_density(
                        chart.target_density,
                        oracle_grid=song.oracle_grid,
                        active_grid=grid,
                    )
                    eff_densities.append(eff_td)
                    expected_times = (
                        np.asarray(chart.gt_times_sec, dtype=np.float64)
                        if mode == e2e_eval.MODE_ORACLE_ONSETS
                        else cache.load_onsets(
                            song_key=song.song_key,
                            difficulty=chart.difficulty,
                            meter=chart.meter,
                            target_density=eff_td,
                            beat_mode=mode,
                            beat_times=grid.beat_times,
                        )
                    )
                    cached_sp = cache.load_slot_probs(
                        song_key=song.song_key,
                        difficulty=chart.difficulty,
                        meter=chart.meter,
                        target_density=eff_td,
                        beat_mode=mode,
                        beat_times=grid.beat_times,
                    )
                    if cached_sp is not None and (
                        expected_times is None
                        or int(cached_sp.size) == int(expected_times.size)
                    ):
                        resolved.append(cached_sp)
                    else:
                        resolved.append(None)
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
                        if expected_times is not None:
                            query_times_by_key[preset_key] = expected_times
                if missed_presets:
                    sp_by_key: dict[str, np.ndarray] = {}
                    pack_kw: dict[str, Any] = {"out_slot_probs": sp_by_key}
                    if query_times_by_key:
                        pack_kw["query_times_by_difficulty"] = query_times_by_key
                    stage_helpers.append_s1_pack_kwargs(
                        pack_kw,
                        decoding,
                        include_subslot_offset=(mode != e2e_eval.MODE_ORACLE_ONSETS),
                        beat_hmm_params=beat_hmm_params,
                    )
                    member_cache_dir = (
                        cache.cache_dir / "s1_members"
                        if cache.cache_dir is not None
                        else None
                    )
                    with stage1_member_cache.member_cache_scope(member_cache_dir):
                        onsets_by_key, _used_grid = (
                            stage1_inference.predict_itgpt_pack_from_audio(
                                song.audio_path,
                                onset_model,
                                difficulties=missed_presets,
                                beat_grid=grid,
                                beat_tracker=decoding.beat_tracker,
                                snap_beats=decoding.snap_beats,
                                threshold=decoding.threshold,
                                use_mert_cache=decoding.use_mert_cache,
                                device=device,
                                **pack_kw,
                            )
                        )
                    for chart_idx, preset in zip(
                        missed_indices, missed_presets, strict=True
                    ):
                        chart = song.charts[chart_idx]
                        if (
                            mode != e2e_eval.MODE_ORACLE_ONSETS
                            and preset.name not in query_times_by_key
                            and preset.name in onsets_by_key
                        ):
                            onset_arr = np.sort(
                                np.asarray(
                                    onsets_by_key[preset.name], dtype=np.float64
                                ).reshape(-1)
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
                        sp_arr = sp_by_key.get(preset.name)
                        if sp_arr is not None:
                            sp_arr = np.asarray(sp_arr, dtype=np.float32).reshape(-1)
                            cache.save_slot_probs(
                                sp_arr,
                                song_key=song.song_key,
                                difficulty=chart.difficulty,
                                meter=chart.meter,
                                target_density=eff_densities[chart_idx],
                                beat_mode=mode,
                                beat_times=grid.beat_times,
                            )
                        resolved[chart_idx] = sp_arr
                song_slots[mode] = resolved
        out[song.song_key] = song_slots
    return out


def _resolve_cli_model_paths(args: Any) -> tuple[list[str], list[str]]:
    """Resolve Stage-1 and Stage-2 checkpoint path lists without loading weights."""
    onset_paths = (
        list(args.onset_model_paths)
        if args.onset_model_paths
        else [pretrained.resolve_onset_model_path(args.onset_model_path)]
    )
    arrow_paths = (
        list(args.arrow_model_paths)
        if args.arrow_model_paths
        else [pretrained.resolve_arrow_model_path(args.arrow_model_path)]
    )
    return onset_paths, arrow_paths


def _load_cli_models(
    args: Any,
    device: Any,
    *,
    hmm_alpha: float,
    onset_paths: list[str] | None = None,
    arrow_paths: list[str] | None = None,
) -> tuple[
    Any, list[str], Any, list[str], tuple[np.ndarray, np.ndarray, np.ndarray] | None
]:
    """Load Stage-1 onset model(s), Stage-2 arrow model(s), and optional HMM params once."""
    resolved_onset_paths, resolved_arrow_paths = (
        (list(onset_paths), list(arrow_paths))
        if (onset_paths is not None and arrow_paths is not None)
        else _resolve_cli_model_paths(args)
    )
    if args.onset_model_paths:
        s1_load_kw: dict[str, Any] = {
            "weights": args.onset_weights,
            "hold_weights": args.onset_hold_weights,
            "jump_weights": args.onset_jump_weights,
            "device": device,
        }
        if getattr(args, "onset_intro_weights", None) is not None:
            s1_load_kw["intro_weights"] = args.onset_intro_weights
        if getattr(args, "onset_combiner_path", None):
            s1_load_kw["combiner_path"] = args.onset_combiner_path
        onset_model = stage1_inference.load_onset_models_auto(
            resolved_onset_paths,
            **s1_load_kw,
        )
    else:
        onset_model = stage1_inference.load_onset_model_auto(
            resolved_onset_paths[0], device=device
        )

    if args.arrow_model_paths:
        arrow_model = generator.load_arrow_models_auto(
            resolved_arrow_paths,
            weights=args.arrow_weights,
            blend_mode=args.arrow_blend_mode,
            meta_stacker_path=args.arrow_meta_stacker_path,
            device=device,
        )
    else:
        arrow_model = generator.load_arrow_model_auto(
            resolved_arrow_paths[0], device=device
        )

    if bool(args.selection_weight_int8):
        members = getattr(arrow_model, "members", None)
        if members is not None:
            for member in members:
                weight_int8.pack_selection_weight_int8(
                    member.model, enabled=True, keep_fp_weight=False
                )
        elif hasattr(arrow_model, "model"):
            weight_int8.pack_selection_weight_int8(
                arrow_model.model, enabled=True, keep_fp_weight=False
            )

    hmm_params = (
        stage1_inference.resolve_stage1_beat_hmm_params(
            onset_model,
            s1_beat_hmm_alpha=hmm_alpha,
            checkpoint_paths=resolved_onset_paths,
        )
        if float(hmm_alpha) > 0.0
        else None
    )
    onset_model = stage1_inference.attach_stage1_beat_hmm_params(
        onset_model, hmm_params
    )
    return (
        onset_model,
        resolved_onset_paths,
        arrow_model,
        resolved_arrow_paths,
        hmm_params,
    )


def _build_decoding_from_args(args: Any) -> e2e_eval.E2eDecodingConfig:
    """Build :class:`e2e_eval.E2eDecodingConfig` from parsed CLI ``args``."""
    return e2e_eval.E2eDecodingConfig(
        beat_tracker=args.beat_tracker,
        snap_beats=bool(args.snap_beats),
        threshold=float(args.threshold),
        subslot_offset_scale=float(args.subslot_offset_scale),
        s1_bar_phase_tta=bool(args.s1_bar_phase_tta),
        s1_intro_preroll_beats=int(getattr(args, "s1_intro_preroll_beats", 0)),
        s1_intro_threshold=(
            None
            if getattr(args, "s1_intro_threshold", None) is None
            else float(args.s1_intro_threshold)
        ),
        s1_beat_vocab_blend_weight=float(args.s1_beat_vocab_blend_weight),
        s1_beat_hmm_alpha=float(args.s1_beat_hmm_alpha),
        s1_beat_card_weight=float(args.s1_beat_card_weight),
        s1_density_clamp_band=float(args.s1_density_clamp_band),
        s1_density_clamp_max_shift=float(args.s1_density_clamp_max_shift),
        s1_gap4_nms_prob_cap=float(args.s1_gap4_nms_prob_cap),
        s1_phrase_consistency_alpha=float(args.s1_phrase_consistency_alpha),
        s1_phrase_consistency_sim_threshold=float(
            args.s1_phrase_consistency_sim_threshold
        ),
        s1_quiet_rel_db=(
            None if args.s1_quiet_rel_db is None else float(args.s1_quiet_rel_db)
        ),
        s1_quiet_window_sec=float(args.s1_quiet_window_sec),
        use_mert_cache=bool(args.mert_cache),
        selection_greedy=bool(args.selection_greedy),
        selection_temperature=float(args.selection_temperature),
        selection_note_kind_temperature=float(args.selection_note_kind_temperature),
        selection_top_p=float(args.selection_top_p),
        selection_kind_preserving_top_p=bool(args.selection_kind_preserving_top_p),
        selection_hold_bias=float(args.selection_hold_bias),
        selection_rep_penalty=float(args.selection_rep_penalty),
        selection_rate_control=bool(args.selection_rate_control),
        selection_crossover_penalty=float(args.selection_crossover_penalty),
        selection_crossover_deadband=float(args.selection_crossover_deadband),
        selection_doublestep_penalty=float(args.selection_doublestep_penalty),
        selection_extreme_twist_penalty=float(
            getattr(args, "selection_extreme_twist_penalty", 0.0)
        ),
        selection_fast_jack_penalty=(
            None
            if getattr(args, "selection_fast_jack_penalty", None) is None
            else float(args.selection_fast_jack_penalty)
        ),
        selection_fast_jump_overlap_penalty=(
            None
            if getattr(args, "selection_fast_jump_overlap_penalty", None) is None
            else float(args.selection_fast_jump_overlap_penalty)
        ),
        selection_fast_jack_max_ms=float(
            getattr(
                args, "selection_fast_jack_max_ms", sampling.DEFAULT_FAST_JACK_MAX_MS
            )
        ),
        selection_fourgram_rep_penalty=float(
            getattr(
                args,
                "selection_fourgram_rep_penalty",
                sampling.DEFAULT_FOURGRAM_REP_PENALTY,
            )
        ),
        selection_trill_penalty=float(
            getattr(
                args,
                "selection_trill_penalty",
                sampling.DEFAULT_TRILL_PENALTY,
            )
        ),
        selection_cycle_penalty=float(
            getattr(
                args,
                "selection_cycle_penalty",
                sampling.DEFAULT_CYCLE_PENALTY,
            )
        ),
        selection_drum_repeat_guard=bool(
            getattr(args, "selection_drum_repeat_guard", False)
        ),
        selection_drum_repeat_jack_bonus=float(
            getattr(
                args,
                "selection_drum_repeat_jack_bonus",
                sampling.DEFAULT_DRUM_REPEAT_JACK_BONUS,
            )
        ),
        selection_hold_chain_penalty=float(args.selection_hold_chain_penalty),
        selection_streak_penalty=float(args.selection_streak_penalty),
        selection_hold_dur_decode_weight=float(args.selection_hold_dur_decode_weight),
        selection_s1_hold_prior_alpha=float(args.selection_s1_hold_prior_alpha),
        selection_s1_hold_prior_center=float(args.selection_s1_hold_prior_center),
        selection_s1_hold_prior_per_diff=bool(args.selection_s1_hold_prior_per_diff),
        selection_s1_hold_prior_jump_guard=str(args.selection_s1_hold_prior_jump_guard),
        s1_hold_end_alpha=float(args.s1_hold_end_alpha),
        s1_hold_end_center=float(args.s1_hold_end_center),
        selection_s1_jump_prior_alpha=float(args.selection_s1_jump_prior_alpha),
        selection_s1_jump_prior_center=float(args.selection_s1_jump_prior_center),
        selection_kind_planner_path=(
            str(args.selection_kind_planner_path).strip()
            if getattr(args, "selection_kind_planner_path", None)
            else None
        ),
        selection_kind_planner_paths=(
            tuple(str(p).strip() for p in args.selection_kind_planner_paths)
            if getattr(args, "selection_kind_planner_paths", None)
            else None
        ),
        selection_kind_planner_weights=(
            tuple(float(w) for w in args.selection_kind_planner_weights)
            if getattr(args, "selection_kind_planner_weights", None) is not None
            else None
        ),
        selection_kind_planner_logodds_beta=float(
            getattr(
                args,
                "selection_kind_planner_logodds_beta",
                sampling.DEFAULT_S2A_LOGODDS_BETA,
            )
        ),
        selection_kind_planner_jump_logodds_beta=float(
            getattr(
                args,
                "selection_kind_planner_jump_logodds_beta",
                sampling.DEFAULT_S2A_JUMP_LOGODDS_BETA,
            )
        ),
        selection_kind_planner_pool_weight=float(
            getattr(
                args,
                "selection_kind_planner_pool_weight",
                sampling.DEFAULT_S2A_POOL_WEIGHT,
            )
        ),
        selection_kind_planner_pool_mode=str(
            getattr(
                args,
                "selection_kind_planner_pool_mode",
                sampling.DEFAULT_S2A_POOL_MODE,
            )
        ),
        selection_kind_planner_keep_s1_priors=bool(
            getattr(args, "selection_kind_planner_keep_s1_priors", False)
        ),
        selection_motif_alpha=float(args.selection_motif_alpha),
        selection_s1_slot_prob_gate=float(args.selection_s1_slot_prob_gate),
        selection_s1_slot_prob_gate_width=float(args.selection_s1_slot_prob_gate_width),
        selection_rate_control_bands=str(args.selection_rate_control_bands),
        selection_stream_jump_damping=float(args.selection_stream_jump_damping),
        selection_s1_hold_rate_control=float(args.selection_s1_hold_rate_control),
        selection_s1_hold_rc_gate=float(args.selection_s1_hold_rc_gate),
        selection_precision=(
            None if args.selection_precision == "fp32" else args.selection_precision
        ),
        compile_selection_step=args.compile_selection_step,
        compile_step_inductor=args.compile_step_inductor,
        inductor_min_bucket_count=int(args.inductor_min_bucket_count),
        inductor_long_seq_bucket_len=int(args.inductor_long_seq_bucket_len),
        inductor_min_total_steps=int(args.inductor_min_total_steps),
        selection_weight_int8=bool(args.selection_weight_int8),
        selection_hold_lookahead=int(args.selection_hold_lookahead),
        selection_mbr_beam=int(args.selection_mbr_beam),
        selection_mbr_mode=str(args.selection_mbr_mode),
        selection_hold_lookahead_margin=float(args.selection_hold_lookahead_margin),
        selection_hold_lookahead_top_m=int(
            getattr(args, "selection_hold_lookahead_top_m", 0)
        ),
        selection_hold_lookahead_diverse_hold_states=bool(
            getattr(args, "selection_hold_lookahead_diverse_hold_states", False)
        ),
        selection_hold_lookahead_beam_t_nk=(
            None
            if getattr(args, "selection_hold_lookahead_beam_t_nk", None) is None
            else float(args.selection_hold_lookahead_beam_t_nk)
        ),
        selection_hold_lookahead_trigger_kinds=bool(
            getattr(args, "selection_hold_lookahead_trigger_kinds", False)
        ),
        selection_hold_lookahead_diverse_kinds=bool(
            getattr(args, "selection_hold_lookahead_diverse_kinds", False)
        ),
        selection_hold_lookahead_biomech_w=float(
            getattr(args, "selection_hold_lookahead_biomech_w", 0.0)
        ),
        selection_hold_lookahead_motif_alpha=float(
            getattr(args, "selection_hold_lookahead_motif_alpha", 0.0)
        ),
        joint_rerank_lambda=float(getattr(args, "joint_rerank_lambda", 0.0)),
        joint_rerank_top_m=int(getattr(args, "joint_rerank_top_m", 2)),
        joint_rerank_low=float(getattr(args, "joint_rerank_low", 0.35)),
        joint_rerank_high=float(getattr(args, "joint_rerank_high", 0.65)),
        joint_rerank_max_candidates=int(
            getattr(args, "joint_rerank_max_candidates", 8)
        ),
        selection_best_of_n=int(getattr(args, "selection_best_of_n", 1)),
        selection_best_of_n_logp_weight=(
            None
            if getattr(args, "selection_best_of_n_logp_weight", None) is None
            else float(args.selection_best_of_n_logp_weight)
        ),
        selection_learned_verifier_path=(
            preset_validators.validate_learned_verifier_path(
                getattr(args, "selection_learned_verifier_path", None)
            )
        ),
        selection_learned_verifier_mode=preset_validators.validate_learned_verifier_mode(
            getattr(
                args,
                "selection_learned_verifier_mode",
                preset_validators.DEFAULT_LEARNED_VERIFIER_MODE,
            )
        ),
        selection_learned_verifier_blend=preset_validators.validate_learned_verifier_blend(
            getattr(
                args,
                "selection_learned_verifier_blend",
                preset_validators.DEFAULT_LEARNED_VERIFIER_BLEND,
            )
        ),
        seed=int(args.seed),
    )


def _compute_cli_fingerprint(args: Any, onset_paths: list[str]) -> str:
    """Compute Stage-1 cache fingerprint from CLI args and resolved onset paths."""
    return _compute_onset_fingerprint(
        onset_paths=onset_paths,
        onset_weights=args.onset_weights,
        onset_hold_weights=args.onset_hold_weights,
        onset_jump_weights=args.onset_jump_weights,
        onset_intro_weights=getattr(args, "onset_intro_weights", None),
        onset_combiner_path=getattr(args, "onset_combiner_path", None),
        threshold=float(args.threshold),
        beat_tracker=args.beat_tracker,
        snap_beats=bool(args.snap_beats),
        subslot_offset_scale=float(args.subslot_offset_scale),
        s1_bar_phase_tta=bool(args.s1_bar_phase_tta),
        s1_intro_preroll_beats=int(getattr(args, "s1_intro_preroll_beats", 0)),
        s1_intro_threshold=(
            None
            if getattr(args, "s1_intro_threshold", None) is None
            else float(args.s1_intro_threshold)
        ),
        s1_beat_vocab_blend_weight=float(args.s1_beat_vocab_blend_weight),
        s1_beat_hmm_alpha=float(args.s1_beat_hmm_alpha),
        s1_beat_card_weight=float(args.s1_beat_card_weight),
        s1_density_clamp_band=float(args.s1_density_clamp_band),
        s1_density_clamp_max_shift=float(args.s1_density_clamp_max_shift),
        s1_gap4_nms_prob_cap=float(args.s1_gap4_nms_prob_cap),
        s1_phrase_consistency_alpha=float(args.s1_phrase_consistency_alpha),
        s1_phrase_consistency_sim_threshold=float(
            args.s1_phrase_consistency_sim_threshold
        ),
        s1_quiet_rel_db=(
            None if args.s1_quiet_rel_db is None else float(args.s1_quiet_rel_db)
        ),
        s1_quiet_window_sec=float(args.s1_quiet_window_sec),
    )


@contextlib.contextmanager
def _cli_slot_probs_scope(
    song_groups: Sequence[e2e_eval.E2eSongGroup],
    *,
    need_slot_probs: bool,
    modes: Sequence[str],
    decoding: e2e_eval.E2eDecodingConfig,
    onset_model: Any,
    arrow_model: Any,
    cache_dir: str | None,
    onset_fingerprint: str,
    device: Any,
    beat_hmm_params: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    restore_onset_device: bool,
) -> Any:
    """Resolve ``slot_probs`` while preserving warm Stage-2 CUDAGraphs when cached."""
    if not need_slot_probs:
        yield
        return
    needs_s1_gpu = device.type == "cuda" and not _slot_probs_are_fully_cached(
        song_groups,
        modes=modes,
        decoding=decoding,
        onset_model=onset_model,
        cache_dir=cache_dir,
        onset_fingerprint=onset_fingerprint,
    )
    offloaded_s2 = False
    moved_onset_to_cuda = False
    phase1_cleaned = False
    try:
        if needs_s1_gpu:
            offloaded_s2 = stage_helpers.offload_stage2_for_phase1(arrow_model, device)
            moved_onset_to_cuda = True
            stage_helpers.set_onset_model_device(onset_model, device)
        slot_probs = _resolve_slot_probs_for_cli(
            song_groups,
            modes=modes,
            decoding=decoding,
            onset_model=onset_model,
            cache_dir=cache_dir,
            onset_fingerprint=onset_fingerprint,
            device=device,
            beat_hmm_params=beat_hmm_params,
        )
        if needs_s1_gpu:
            # Always release Phase-1 auxiliary CUDA caches and avoid leaving
            # onset_model resident on CUDA while restoring arrow_model.
            if moved_onset_to_cuda and (not restore_onset_device or offloaded_s2):
                moved_onset_to_cuda = False
                stage_helpers.set_onset_model_device(onset_model, "cpu")
            stage_helpers.release_beat_this_cuda_cache()
            stage_helpers.release_hdemucs_cuda_cache()
            ssl_features.release_cached_ssl_models(intentional=True)
            watchdog.release_cuda_stage_cache(device)
            phase1_cleaned = True
        if offloaded_s2:
            offloaded_s2 = False
            stage_helpers.set_arrow_model_device(arrow_model, device)
        with superbatch.slot_probs_scope(slot_probs):
            yield
    finally:
        if moved_onset_to_cuda and (not restore_onset_device or offloaded_s2):
            moved_onset_to_cuda = False
            stage_helpers.set_onset_model_device(onset_model, "cpu")
        if needs_s1_gpu and not phase1_cleaned:
            stage_helpers.release_beat_this_cuda_cache()
            stage_helpers.release_hdemucs_cuda_cache()
            ssl_features.release_cached_ssl_models(intentional=True)
            watchdog.release_cuda_stage_cache(device)
        if offloaded_s2:
            offloaded_s2 = False
            stage_helpers.set_arrow_model_device(arrow_model, device)


def _evaluate_dataset_for_cli(
    *,
    training_index_paths: Sequence[str],
    args: Any,
    decoding: e2e_eval.E2eDecodingConfig,
    sweep_cfgs: list[e2e_eval.E2eDecodingConfig] | None,
    onset_model: Any,
    onset_paths: list[str],
    arrow_model: Any,
    arrow_paths: list[str],
    hmm_params: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    fingerprint: str,
    device: Any,
    excluded: set[str],
    excluded_bundles: set[str],
    excluded_difficulties: set[str],
    run_name: str,
    output_path: pathlib.Path | None,
    run_signature: str = "",
    restore_onset_device: bool = True,
) -> Any:
    """Evaluate one dataset (single or sweep) reusing loaded models and writing JSON."""
    song_groups = e2e_eval.load_e2e_song_groups(
        training_index_paths,
        split=args.split,
        exclude_normalized_ids=excluded,
        exclude_bundles=excluded_bundles,
        exclude_difficulties=excluded_difficulties,
        max_songs=int(args.max_songs),
        difficulties=args.difficulties,
    )
    if not song_groups:
        raise ValueError("No valid songs/charts found for evaluation.")

    resolved_cache_dir = _resolve_and_log_cli_cache_dir(
        args.cache_dir, training_index_paths
    )
    if sweep_cfgs is not None:
        need_slot_probs = any(
            float(c.selection_s1_slot_prob_gate) > 0.0 for c in sweep_cfgs
        )
        with _cli_slot_probs_scope(
            song_groups,
            need_slot_probs=need_slot_probs,
            modes=args.modes,
            decoding=sweep_cfgs[0],
            onset_model=onset_model,
            arrow_model=arrow_model,
            cache_dir=resolved_cache_dir,
            onset_fingerprint=fingerprint,
            device=device,
            beat_hmm_params=hmm_params,
            restore_onset_device=restore_onset_device,
        ):
            sweep_kw: dict[str, Any] = {
                "modes": args.modes,
                "seeds": args.seeds,
                "device": device,
                "cache_dir": resolved_cache_dir,
                "onset_fingerprint": fingerprint,
                "run_name_prefix": run_name or "sweep",
                "progress": bool(args.progress),
                "max_sec_per_song": float(args.max_sec_per_song),
                "stage2_batch_size": int(args.stage2_batch_size),
            }
            if not restore_onset_device:
                sweep_kw["restore_onset_device"] = False
            reports = e2e_eval.evaluate_e2e_decoding_sweep(
                song_groups,
                onset_model,
                arrow_model,
                sweep_cfgs,
                **sweep_kw,
            )
        ranked_reports = sorted(
            reports,
            key=lambda r: float(
                r["modes"].get(args.modes[0], {}).get("e2e_score", 0.0)
            ),
            reverse=True,
        )
        for rep in ranked_reports:
            _print_summary(rep)
        if output_path is not None:
            _write_sweep_reports(
                output_path, ranked_reports, run_signature=run_signature
            )
        return ranked_reports

    need_slot_probs = float(decoding.selection_s1_slot_prob_gate) > 0.0
    with _cli_slot_probs_scope(
        song_groups,
        need_slot_probs=need_slot_probs,
        modes=args.modes,
        decoding=decoding,
        onset_model=onset_model,
        arrow_model=arrow_model,
        cache_dir=resolved_cache_dir,
        onset_fingerprint=fingerprint,
        device=device,
        beat_hmm_params=hmm_params,
        restore_onset_device=restore_onset_device,
    ):
        meta: dict[str, Any] = {
            "training_index_paths": list(training_index_paths),
            "preset": args.preset,
            "split": args.split,
            "exclude_normalized_ids": sorted(excluded),
            "exclude_bundles": sorted(excluded_bundles),
            "exclude_difficulties": sorted(excluded_difficulties),
            "onset_model_paths": onset_paths,
            "onset_weights": list(args.onset_weights) if args.onset_weights else None,
            "onset_hold_weights": (
                list(args.onset_hold_weights) if args.onset_hold_weights else None
            ),
            "onset_jump_weights": (
                list(args.onset_jump_weights) if args.onset_jump_weights else None
            ),
            "onset_intro_weights": (
                list(args.onset_intro_weights)
                if getattr(args, "onset_intro_weights", None)
                else None
            ),
            "onset_combiner_path": getattr(args, "onset_combiner_path", None),
            "arrow_model_paths": arrow_paths,
            "arrow_weights": list(args.arrow_weights) if args.arrow_weights else None,
            "arrow_blend_mode": args.arrow_blend_mode,
            "arrow_meta_stacker_path": args.arrow_meta_stacker_path,
        }
        if run_signature:
            meta["multi_suite_signature"] = run_signature
        partial_path = (
            partial_resume.partial_jsonl_path(output_path)
            if output_path is not None
            else None
        )
        config_fp = (
            partial_resume.compute_eval_config_fingerprint(
                training_index_paths=training_index_paths,
                preset=args.preset,
                split=args.split,
                exclude_normalized_ids=excluded,
                exclude_bundles=excluded_bundles,
                exclude_difficulties=excluded_difficulties,
                max_songs=int(args.max_songs),
                difficulties=args.difficulties,
                modes=args.modes,
                seeds=args.seeds,
                check_silence_fp=bool(args.check_silence_fp),
                onset_paths=onset_paths,
                onset_weights=args.onset_weights,
                onset_hold_weights=args.onset_hold_weights,
                onset_jump_weights=args.onset_jump_weights,
                onset_intro_weights=getattr(args, "onset_intro_weights", None),
                onset_combiner_path=getattr(args, "onset_combiner_path", None),
                arrow_paths=arrow_paths,
                arrow_weights=args.arrow_weights,
                arrow_blend_mode=args.arrow_blend_mode,
                arrow_meta_stacker_path=args.arrow_meta_stacker_path,
                selection_weight_int8=bool(args.selection_weight_int8),
                decoding=decoding,
            )
            if partial_path is not None
            else ""
        )
        pipe_kw: dict[str, Any] = {
            "modes": args.modes,
            "decoding": decoding,
            "seeds": args.seeds,
            "check_silence_fp": bool(args.check_silence_fp),
            "device": device,
            "cache_dir": resolved_cache_dir,
            "onset_fingerprint": fingerprint,
            "run_name": run_name,
            "progress": bool(args.progress),
            "max_sec_per_song": float(args.max_sec_per_song),
            "stage2_batch_size": int(args.stage2_batch_size),
            "metadata": meta,
        }
        if partial_path is not None:
            pipe_kw["partial_output_path"] = partial_path
            pipe_kw["resume_partial"] = bool(getattr(args, "resume_partial", True))
            pipe_kw["config_fingerprint"] = config_fp
        if not restore_onset_device:
            pipe_kw["restore_onset_device"] = False
        report = e2e_eval.evaluate_e2e_pipeline(
            song_groups,
            onset_model,
            arrow_model,
            **pipe_kw,
        )

    _print_summary(report)
    if output_path is not None:
        multi_suite.atomic_write_json(output_path, report)
        partial_resume.partial_jsonl_path(output_path).unlink(missing_ok=True)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    """Run end-to-end chart evaluation CLI and optionally save JSON report.

    Args:
        argv: Optional CLI argument list.

    Returns:
        Process exit code.

    Raises:
        ValueError: If no valid songs or charts match the manifest filters.
    """
    _configure_inductor_env()
    wsl_gpu.bootstrap_gpu_script(SCRIPT_REL)

    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    parser = _build_parser()
    args = e2e_eval_cli.parse_args_with_preset(parser, raw_argv)
    _validate_cli_args(parser, args)

    wsl_gpu.guard_pytorch_gpu_job(str(pathlib.Path(SCRIPT_REL)))
    device = runtime.resolve_device(args.device)

    excluded = feature_extract.parse_excluded_ids(args.exclude_normalized_ids)
    excluded_bundles = feature_extract.parse_excluded_ids(args.exclude_bundles)
    excluded_difficulties = feature_extract.parse_excluded_ids(
        args.exclude_difficulties
    )
    decoding = _build_decoding_from_args(args)
    sweep_cfgs = (
        _load_sweep_configs(args.sweep_config, decoding) if args.sweep_config else None
    )
    eff_hmm_alpha = (
        float(sweep_cfgs[0].s1_beat_hmm_alpha)
        if sweep_cfgs is not None
        else float(decoding.s1_beat_hmm_alpha)
    )

    if getattr(args, "suite_specs", None):
        suite_specs = multi_suite.parse_suite_specs(args.suite_specs)
        suite_out_dir = pathlib.Path(str(args.suite_output_dir).strip())
        base_run_name = args.run_name.strip()
        resolved_onset_paths, resolved_arrow_paths = _resolve_cli_model_paths(args)
        loaded_state: dict[str, Any] = {}

        def _suite_run_name(suite: multi_suite.SuiteSpec) -> str:
            return f"{suite.name}_{base_run_name}" if base_run_name else suite.name

        def _suite_signature(suite: multi_suite.SuiteSpec) -> str:
            return multi_suite.compute_suite_run_signature(
                suite=suite,
                split=args.split,
                exclude_normalized_ids=excluded,
                exclude_bundles=excluded_bundles,
                exclude_difficulties=excluded_difficulties,
                max_songs=int(args.max_songs),
                difficulties=args.difficulties,
                modes=args.modes,
                seeds=args.seeds,
                check_silence_fp=bool(args.check_silence_fp),
                onset_paths=resolved_onset_paths,
                onset_weights=args.onset_weights,
                onset_hold_weights=args.onset_hold_weights,
                onset_jump_weights=args.onset_jump_weights,
                onset_intro_weights=getattr(args, "onset_intro_weights", None),
                onset_combiner_path=getattr(args, "onset_combiner_path", None),
                arrow_paths=resolved_arrow_paths,
                arrow_weights=args.arrow_weights,
                arrow_blend_mode=args.arrow_blend_mode,
                arrow_meta_stacker_path=args.arrow_meta_stacker_path,
                selection_weight_int8=bool(args.selection_weight_int8),
                decoding=decoding,
                sweep_cfgs=sweep_cfgs,
                run_name=_suite_run_name(suite),
            )

        def _eval_one_suite(
            suite: multi_suite.SuiteSpec,
            report_path: pathlib.Path,
            run_sig: str,
        ) -> Any:
            if not loaded_state:
                (
                    onset_model,
                    onset_paths,
                    arrow_model,
                    arrow_paths,
                    hmm_params,
                ) = _load_cli_models(
                    args,
                    device,
                    hmm_alpha=eff_hmm_alpha,
                    onset_paths=resolved_onset_paths,
                    arrow_paths=resolved_arrow_paths,
                )
                loaded_state.update(
                    {
                        "onset_model": onset_model,
                        "onset_paths": onset_paths,
                        "arrow_model": arrow_model,
                        "arrow_paths": arrow_paths,
                        "hmm_params": hmm_params,
                        "fingerprint": _compute_cli_fingerprint(args, onset_paths),
                    }
                )
            return _evaluate_dataset_for_cli(
                training_index_paths=suite.training_index_paths,
                args=args,
                decoding=decoding,
                sweep_cfgs=sweep_cfgs,
                onset_model=loaded_state["onset_model"],
                onset_paths=loaded_state["onset_paths"],
                arrow_model=loaded_state["arrow_model"],
                arrow_paths=loaded_state["arrow_paths"],
                hmm_params=loaded_state["hmm_params"],
                fingerprint=loaded_state["fingerprint"],
                device=device,
                excluded=excluded,
                excluded_bundles=excluded_bundles,
                excluded_difficulties=excluded_difficulties,
                run_name=_suite_run_name(suite),
                output_path=report_path,
                run_signature=run_sig,
                restore_onset_device=False,
            )

        multi_suite.run_multi_suite_eval(
            suite_specs,
            output_dir=suite_out_dir,
            modes=args.modes,
            skip_existing_outputs=bool(args.skip_existing_outputs),
            is_sweep=(sweep_cfgs is not None),
            expected_sweep_count=(len(sweep_cfgs) if sweep_cfgs is not None else 0),
            expected_signature_fn=_suite_signature,
            eval_suite_fn=_eval_one_suite,
        )
        return 0

    onset_model, onset_paths, arrow_model, arrow_paths, hmm_params = _load_cli_models(
        args, device, hmm_alpha=eff_hmm_alpha
    )
    fingerprint = _compute_cli_fingerprint(args, onset_paths)
    run_name = args.run_name.strip()
    if not run_name and args.output:
        out_p = pathlib.Path(args.output)
        run_name = out_p.parent.name if out_p.stem == "eval_e2e" else out_p.stem
    _evaluate_dataset_for_cli(
        training_index_paths=args.training_index_paths,
        args=args,
        decoding=decoding,
        sweep_cfgs=sweep_cfgs,
        onset_model=onset_model,
        onset_paths=onset_paths,
        arrow_model=arrow_model,
        arrow_paths=arrow_paths,
        hmm_params=hmm_params,
        fingerprint=fingerprint,
        device=device,
        excluded=excluded,
        excluded_bundles=excluded_bundles,
        excluded_difficulties=excluded_difficulties,
        run_name=run_name,
        output_path=(pathlib.Path(args.output) if args.output else None),
    )
    return 0
