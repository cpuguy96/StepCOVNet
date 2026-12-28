"""CLI and lazy GPU raw-prob extractor for fast CPU Stage-1 decode sweeps."""

from __future__ import annotations

import argparse
import collections.abc
import dataclasses
import json
import pathlib
import sys
import time
import zipfile
import zlib
from typing import Any

import numpy as np

from stepcovnet import beat_tracking, e2e_eval, runtime
from stepcovnet.core import pretrained, wsl_gpu
from stepcovnet.dataset_prep import feature_extract, training_index
from stepcovnet.e2e_eval import (
    cli as e2e_cli_mod,
)
from stepcovnet.e2e_eval import (
    eval_cli,
    eval_cli_helpers,
    stage1_cache,
    stage_helpers,
    types,
)
from stepcovnet.e2e_eval.sweeps import s1_cpu_sweep, s1_cpu_sweep_io
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage1.inference import decoding, phrase_consistency
from stepcovnet.stage1.inference import member_cache as stage1_member_cache

SCRIPT_REL = "scripts/sweep_s1_decode_cpu.py"

__all__ = [
    "SCRIPT_REL",
    "build_parser",
    "extract_or_load_raw_s1_songs",
    "main",
    "raw_song_cache_path",
    "validate_sweep_cli_args",
]


def _audio_stat_token(audio_path: str) -> str:
    """Return a fast mtime/size stat token for ``audio_path``."""
    p = pathlib.Path(audio_path)
    if p.is_file():
        st = p.stat()
        return f"{st.st_mtime_ns}:{st.st_size}"
    return "missing"


def _chart_meta_signature(
    charts: collections.abc.Sequence[Any],
) -> tuple[tuple[str, int], ...]:
    """Return canonical ``(difficulty, meter)`` tuples for chart subset validation."""
    return tuple((str(ch.difficulty), int(ch.meter)) for ch in charts)


def raw_song_cache_path(
    cache_dir: pathlib.Path,
    raw_fp: str,
    song: types.E2eSongGroup,
    *,
    mode: str,
    beat_grid_digest: str,
) -> pathlib.Path:
    """Return deterministic ``.npz`` cache path scoped by raw fp, grid, audio, and charts."""
    oracle_digest = s1_cpu_sweep_io.beat_grid_digest(song.oracle_grid.beat_times)
    chart_tokens = [
        f"{ch.difficulty}:{int(ch.meter)}:{float(ch.target_density):.6f}"
        for ch in song.charts
    ]
    digest = types.hash_cache_key(
        [
            raw_fp,
            song.song_key,
            str(mode),
            _audio_stat_token(song.audio_path),
            oracle_digest,
            str(beat_grid_digest),
            *chart_tokens,
        ]
    )
    return cache_dir / "raw_s1_sweep" / raw_fp / f"{digest}.npz"


def _refresh_live_gt(
    loaded: s1_cpu_sweep_io.CachedSongRawS1,
    song: types.E2eSongGroup,
) -> s1_cpu_sweep_io.CachedSongRawS1:
    """Refresh ``gt_times_sec`` on cached charts from live manifest ground truth."""
    refreshed = tuple(
        dataclasses.replace(
            ch_cached,
            gt_times_sec=np.asarray(ch_live.gt_times_sec, dtype=np.float64),
        )
        for ch_cached, ch_live in zip(loaded.charts, song.charts, strict=True)
    )
    return dataclasses.replace(loaded, charts=refreshed)


def extract_or_load_raw_s1_songs(
    song_groups: collections.abc.Sequence[types.E2eSongGroup],
    *,
    cache_dir: pathlib.Path,
    raw_fingerprint: str,
    mode: str,
    decoding_cfg: types.E2eDecodingConfig,
    load_onset_model_fn: collections.abc.Callable[[], Any],
    device: Any,
    onset_paths: collections.abc.Sequence[str] = (),
    max_lag: int = phrase_consistency.DEFAULT_MAX_PRECOMPUTED_LAG,
) -> tuple[list[s1_cpu_sweep_io.CachedSongRawS1], dict[str, int]]:
    """Load cached raw Stage-1 bundles, extracting only cache misses once on GPU."""
    grid_cache = stage1_cache.E2eStage1Cache(cache_dir)
    cached_by_idx: dict[int, s1_cpu_sweep_io.CachedSongRawS1] = {}
    missed_indices: list[int] = []
    for idx, song in enumerate(song_groups):
        if mode == types.MODE_ORACLE_GRID:
            pre_grid_digest = s1_cpu_sweep_io.beat_grid_digest(
                song.oracle_grid.beat_times
            )
        else:
            cached_grid = grid_cache.load_grid(
                song_key=song.song_key,
                beat_mode=mode,
                beat_tracker=decoding_cfg.beat_tracker,
                snap_beats=decoding_cfg.snap_beats,
            )
            pre_grid_digest = (
                s1_cpu_sweep_io.beat_grid_digest(cached_grid.beat_times)
                if cached_grid is not None
                else ""
            )
        if pre_grid_digest:
            p = raw_song_cache_path(
                cache_dir,
                raw_fingerprint,
                song,
                mode=mode,
                beat_grid_digest=pre_grid_digest,
            )
            if p.is_file():
                try:
                    loaded = s1_cpu_sweep_io.load_raw_s1_song_npz(p)
                    if loaded.song_key == song.song_key and _chart_meta_signature(
                        loaded.charts
                    ) == _chart_meta_signature(song.charts):
                        cached_by_idx[idx] = _refresh_live_gt(loaded, song)
                        continue
                except (
                    OSError,
                    ValueError,
                    KeyError,
                    json.JSONDecodeError,
                    zipfile.BadZipFile,
                    EOFError,
                    zlib.error,
                ):
                    pass
        missed_indices.append(idx)

    stats = {"cache_hits": len(cached_by_idx), "cache_misses": len(missed_indices)}
    if missed_indices:
        resolved_device: Any = device() if callable(device) else device
        onset_model = load_onset_model_fn()
        hmm_params = (
            stage1_inference.resolve_stage1_beat_hmm_params(
                onset_model,
                s1_beat_hmm_alpha=float(decoding_cfg.s1_beat_hmm_alpha),
                checkpoint_paths=list(onset_paths) if onset_paths else None,
            )
            if float(decoding_cfg.s1_beat_hmm_alpha) > 0.0
            else None
        )
        for idx in missed_indices:
            song = song_groups[idx]
            grid = stage_helpers.resolve_grid_for_mode(
                song,
                mode=mode,
                decoding=decoding_cfg,
                cache=grid_cache,
                device=resolved_device,
            )
            post_grid_digest = s1_cpu_sweep_io.beat_grid_digest(grid.beat_times)
            presets: list[stage1_inference.DifficultyPreset] = []
            eff_densities: list[float] = []
            for c_idx, ch in enumerate(song.charts):
                eff_td = stage_helpers.resolve_grid_target_density(
                    ch.target_density,
                    oracle_grid=song.oracle_grid,
                    active_grid=grid,
                )
                eff_densities.append(eff_td)
                presets.append(
                    stage1_inference.DifficultyPreset(
                        name=f"{ch.difficulty}:{ch.meter}:{c_idx}",
                        meter=int(ch.meter),
                        target_density=eff_td,
                        allowed_slots=stage1_inference.SLOTS_16TH_24TH,
                    )
                )
            raw_ctx: dict[str, Any] = {}
            pack_kw: dict[str, Any] = {"out_raw_decode_context": raw_ctx}
            if bool(decoding_cfg.s1_bar_phase_tta):
                pack_kw["s1_bar_phase_tta"] = True
            if int(decoding_cfg.s1_intro_preroll_beats) > 0:
                pack_kw["s1_intro_preroll_beats"] = int(
                    decoding_cfg.s1_intro_preroll_beats
                )
            if float(decoding_cfg.s1_beat_vocab_blend_weight) > 0.0:
                pack_kw["s1_beat_vocab_blend_weight"] = float(
                    decoding_cfg.s1_beat_vocab_blend_weight
                )
            if float(decoding_cfg.s1_beat_hmm_alpha) > 0.0:
                pack_kw["s1_beat_hmm_alpha"] = float(decoding_cfg.s1_beat_hmm_alpha)
                if hmm_params is not None:
                    pack_kw["beat_hmm_params"] = hmm_params
            if float(decoding_cfg.s1_beat_card_weight) > 0.0:
                pack_kw["s1_beat_card_weight"] = float(decoding_cfg.s1_beat_card_weight)
            member_cache_dir = (
                grid_cache.cache_dir / "s1_members"
                if grid_cache.cache_dir is not None
                else None
            )
            with stage1_member_cache.member_cache_scope(member_cache_dir):
                stage1_inference.predict_itgpt_pack_from_audio(
                    song.audio_path,
                    onset_model,
                    difficulties=presets,
                    beat_grid=grid,
                    beat_tracker=decoding_cfg.beat_tracker,
                    snap_beats=decoding_cfg.snap_beats,
                    threshold=0.5,
                    use_mert_cache=decoding_cfg.use_mert_cache,
                    device=resolved_device,
                    filter_silence=True,
                    **pack_kw,
                )
            lag_sims, valid_row = phrase_consistency.precompute_beat_lag_similarities(
                raw_ctx["adj_beat_mert"], max_lag=max_lag
            )
            charts_raw: list[s1_cpu_sweep_io.CachedChartRawS1] = []
            for c_idx, (ch, preset) in enumerate(
                zip(song.charts, presets, strict=True)
            ):
                charts_raw.append(
                    s1_cpu_sweep_io.CachedChartRawS1(
                        difficulty=ch.difficulty,
                        meter=int(ch.meter),
                        target_density=eff_densities[c_idx],
                        probs=np.asarray(
                            raw_ctx["raw_probs_by_key"][preset.name], dtype=np.float32
                        ),
                        offsets=raw_ctx["offsets_by_key"].get(preset.name),
                        eff_allowed_slots=raw_ctx["eff_allowed_slots_by_key"][
                            preset.name
                        ],
                        target_n_steps=int(
                            raw_ctx["target_n_steps_by_key"][preset.name]
                        ),
                        gt_times_sec=np.asarray(ch.gt_times_sec, dtype=np.float64),
                    )
                )
            bundle = s1_cpu_sweep_io.CachedSongRawS1(
                song_key=song.song_key,
                audio_path=str(song.audio_path),
                adj_grid=raw_ctx["adj_grid"],
                min_time_sec=raw_ctx["min_time_sec"],
                lag_sims=lag_sims,
                valid_row=valid_row,
                rms_env=raw_ctx["rms_env"],
                charts=tuple(charts_raw),
            )
            s1_cpu_sweep_io.save_raw_s1_song_npz(
                raw_song_cache_path(
                    cache_dir,
                    raw_fingerprint,
                    song,
                    mode=mode,
                    beat_grid_digest=post_grid_digest,
                ),
                bundle,
            )
            cached_by_idx[idx] = bundle

    return [cached_by_idx[i] for i in range(len(song_groups))], stats


def validate_sweep_cli_args(args: argparse.Namespace) -> None:
    """Validate CLI model-selection and Stage-1 extraction flags."""
    if args.onset_model_path and args.onset_model_paths:
        raise ValueError(
            "Pass either --onset_model_path or --onset_model_paths, not both."
        )
    if args.onset_weights and not args.onset_model_paths:
        raise ValueError("--onset_weights requires --onset_model_paths.")
    if args.onset_weights and len(args.onset_weights) != len(args.onset_model_paths):
        raise ValueError(
            "--onset_weights length must match --onset_model_paths length."
        )
    if getattr(args, "onset_combiner_path", None) and (
        not args.onset_model_paths or len(args.onset_model_paths) < 2
    ):
        raise ValueError(
            "--onset_combiner_path requires --onset_model_paths with >= 2 models."
        )
    decoding.validate_s1_blend_and_hmm(
        args.s1_beat_vocab_blend_weight,
        args.s1_beat_hmm_alpha,
    )
    decoding.validate_s1_intro_preroll_beats(
        int(getattr(args, "s1_intro_preroll_beats", 0))
    )
    decoding.validate_s1_beat_card_weight(args.s1_beat_card_weight)


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser for fast CPU Stage-1 post-processing decode sweeps."""
    parser = argparse.ArgumentParser(
        description=(
            "Extract raw Stage-1 (N_beats, 48) probs once on GPU and sweep "
            "post-processing decode knobs purely on CPU (~100x+ faster than E2E)."
        )
    )
    parser.add_argument("--training_index_paths", nargs="+", required=True)
    parser.add_argument(
        "--split",
        choices=(training_index.SPLIT_TRAIN, training_index.SPLIT_VAL),
        default=training_index.SPLIT_VAL,
    )
    parser.add_argument("--exclude_normalized_ids", nargs="*", default=[])
    parser.add_argument("--exclude_bundles", nargs="*", default=[])
    parser.add_argument("--exclude_difficulties", nargs="*", default=[])
    parser.add_argument("--max_songs", type=int, default=0)
    parser.add_argument("--difficulties", nargs="*", default=None)
    parser.add_argument(
        "--mode",
        choices=(types.MODE_E2E, types.MODE_ORACLE_GRID),
        default=types.MODE_E2E,
    )
    parser.add_argument("--preset", type=str, default=None)
    parser.add_argument("--onset_model_path", type=str, default=None)
    parser.add_argument("--onset_model_paths", nargs="+", default=None)
    parser.add_argument("--onset_weights", nargs="+", type=float, default=None)
    parser.add_argument("--onset_hold_weights", nargs="+", type=float, default=None)
    parser.add_argument("--onset_jump_weights", nargs="+", type=float, default=None)
    parser.add_argument("--onset_combiner_path", type=str, default=None)
    parser.add_argument(
        "--beat_tracker",
        choices=(
            beat_tracking.TRACKER_AUTO,
            beat_tracking.TRACKER_BEAT_THIS,
            beat_tracking.TRACKER_LIBROSA,
        ),
        default=beat_tracking.TRACKER_AUTO,
    )
    parser.add_argument(
        "--snap_beats", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--mert_cache", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--subslot_offset_scale", type=float, default=0.0)
    parser.add_argument(
        "--s1_bar_phase_tta", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument("--s1_intro_preroll_beats", type=int, default=0)
    parser.add_argument("--s1_beat_vocab_blend_weight", type=float, default=0.0)
    parser.add_argument("--s1_beat_hmm_alpha", type=float, default=0.0)
    parser.add_argument("--s1_beat_card_weight", type=float, default=0.0)
    parser.add_argument("--s1_density_clamp_band", type=float, default=0.0)
    parser.add_argument("--s1_density_clamp_max_shift", type=float, default=0.8)
    parser.add_argument("--s1_gap4_nms_prob_cap", type=float, default=0.0)
    parser.add_argument("--s1_quiet_rel_db", type=float, default=None)
    parser.add_argument("--s1_quiet_window_sec", type=float, default=0.25)
    parser.add_argument("--cache_dir", type=str, default="auto")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--max_lag", type=int, default=phrase_consistency.DEFAULT_MAX_PRECOMPUTED_LAG
    )
    parser.add_argument("--phrase_alphas", nargs="*", type=float, default=[])
    parser.add_argument(
        "--phrase_sim_thresholds",
        nargs="*",
        type=float,
        default=[phrase_consistency.DEFAULT_PHRASE_SIM_THRESHOLD],
    )
    parser.add_argument(
        "--phrase_lags",
        nargs="*",
        type=str,
        default=[",".join(str(x) for x in phrase_consistency.DEFAULT_PHRASE_LAGS)],
    )
    parser.add_argument("--thresholds", nargs="*", type=float, default=[])
    parser.add_argument("--gap4_nms_caps", nargs="*", type=float, default=[])
    parser.add_argument("--density_clamp_bands", nargs="*", type=float, default=[])
    parser.add_argument("--quiet_rel_dbs", nargs="*", type=float, default=[])
    parser.add_argument(
        "--allowed_slots_modes",
        nargs="*",
        choices=("default", "32nd", "all"),
        default=[],
    )
    parser.add_argument("--inspect_rare_quantiles", action="store_true")
    parser.add_argument("--output", type=str, default="")
    return parser


def main(argv: collections.abc.Sequence[str] | None = None) -> int:
    """Run raw Stage-1 extraction (once) and pure-CPU multi-arm decode sweep."""
    wsl_gpu.bootstrap_gpu_script(SCRIPT_REL)
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    parser = build_parser()
    args = eval_cli.parse_args_with_preset(
        parser, raw_argv, base_dir=pathlib.Path.cwd()
    )
    validate_sweep_cli_args(args)
    lags_list = [s1_cpu_sweep_io.parse_lags_spec(spec) for spec in args.phrase_lags]
    arms = s1_cpu_sweep.build_arms_from_grid(
        base_threshold=float(args.threshold),
        base_subslot_offset_scale=float(args.subslot_offset_scale),
        base_density_clamp_band=float(args.s1_density_clamp_band),
        base_density_clamp_max_shift=float(args.s1_density_clamp_max_shift),
        base_gap4_nms_prob_cap=float(args.s1_gap4_nms_prob_cap),
        base_quiet_rel_db=args.s1_quiet_rel_db,
        base_quiet_window_sec=float(args.s1_quiet_window_sec),
        phrase_alphas=args.phrase_alphas,
        phrase_sim_thresholds=args.phrase_sim_thresholds,
        phrase_lags_list=lags_list,
        thresholds=args.thresholds,
        gap4_nms_caps=args.gap4_nms_caps,
        density_clamp_bands=args.density_clamp_bands,
        quiet_rel_dbs=args.quiet_rel_dbs,
        allowed_slots_modes=args.allowed_slots_modes,
    )
    for arm in arms:
        s1_cpu_sweep.validate_decode_arm(arm)

    if args.onset_model_paths:
        onset_paths = list(args.onset_model_paths)
    else:
        onset_paths = [pretrained.resolve_onset_model_path(args.onset_model_path)]
    song_groups = e2e_eval.load_e2e_song_groups(
        args.training_index_paths,
        split=args.split,
        exclude_normalized_ids=feature_extract.parse_excluded_ids(
            args.exclude_normalized_ids
        ),
        exclude_bundles=feature_extract.parse_excluded_ids(args.exclude_bundles),
        exclude_difficulties=feature_extract.parse_excluded_ids(
            args.exclude_difficulties
        ),
        max_songs=int(args.max_songs),
        difficulties=args.difficulties,
    )
    if not song_groups:
        raise ValueError("No valid songs/charts found for CPU Stage-1 decode sweep.")

    cache_dir_str = e2e_cli_mod.resolve_cli_cache_dir(
        args.cache_dir, args.training_index_paths
    )
    if cache_dir_str is None and str(args.cache_dir).strip().lower() == "auto":
        cache_dir_str = e2e_cli_mod.resolve_cli_cache_dir(
            args.cache_dir, args.training_index_paths, repo_root=pathlib.Path.cwd()
        )
    if not cache_dir_str:
        raise ValueError("--cache_dir must resolve to a directory for raw S1 caching.")
    cache_dir = pathlib.Path(cache_dir_str)
    eff_max_lag = max(
        int(args.max_lag),
        max((lag for lags in lags_list for lag in lags), default=0),
    )
    struct_bar_flags = [
        eval_cli_helpers.checkpoint_uses_struct_bar(p) for p in onset_paths
    ]
    raw_fp = s1_cpu_sweep_io.compute_raw_s1_fingerprint(
        onset_paths=onset_paths,
        onset_weights=args.onset_weights,
        beat_tracker=args.beat_tracker,
        snap_beats=bool(args.snap_beats),
        mode=str(args.mode),
        s1_bar_phase_tta=bool(args.s1_bar_phase_tta),
        s1_intro_preroll_beats=int(getattr(args, "s1_intro_preroll_beats", 0)),
        s1_beat_vocab_blend_weight=float(args.s1_beat_vocab_blend_weight),
        s1_beat_hmm_alpha=float(args.s1_beat_hmm_alpha),
        s1_beat_card_weight=float(args.s1_beat_card_weight),
        onset_combiner_path=getattr(args, "onset_combiner_path", None),
        struct_bar_flags=struct_bar_flags,
        max_lag=eff_max_lag,
    )
    decoding_cfg = types.E2eDecodingConfig(
        beat_tracker=args.beat_tracker,
        snap_beats=bool(args.snap_beats),
        threshold=float(args.threshold),
        subslot_offset_scale=float(args.subslot_offset_scale),
        s1_bar_phase_tta=bool(args.s1_bar_phase_tta),
        s1_intro_preroll_beats=int(getattr(args, "s1_intro_preroll_beats", 0)),
        s1_beat_vocab_blend_weight=float(args.s1_beat_vocab_blend_weight),
        s1_beat_hmm_alpha=float(args.s1_beat_hmm_alpha),
        s1_beat_card_weight=float(args.s1_beat_card_weight),
        s1_density_clamp_band=float(args.s1_density_clamp_band),
        s1_density_clamp_max_shift=float(args.s1_density_clamp_max_shift),
        s1_gap4_nms_prob_cap=float(args.s1_gap4_nms_prob_cap),
        s1_quiet_rel_db=args.s1_quiet_rel_db,
        s1_quiet_window_sec=float(args.s1_quiet_window_sec),
        use_mert_cache=bool(args.mert_cache),
    )
    resolved_device_box: list[Any] = []

    def _get_device() -> Any:
        if not resolved_device_box:
            resolved_device_box.append(runtime.resolve_device(args.device))
        return resolved_device_box[0]

    def _load_model() -> Any:
        wsl_gpu.guard_pytorch_gpu_job(str(pathlib.Path(SCRIPT_REL)))
        dev = _get_device()
        if args.onset_model_paths:
            load_kw: dict[str, Any] = {
                "weights": args.onset_weights,
                "hold_weights": args.onset_hold_weights,
                "jump_weights": args.onset_jump_weights,
                "device": dev,
            }
            if getattr(args, "onset_combiner_path", None):
                load_kw["combiner_path"] = args.onset_combiner_path
            return stage1_inference.load_onset_models_auto(
                onset_paths,
                **load_kw,
            )
        return stage1_inference.load_onset_model_auto(onset_paths[0], device=dev)

    t_ext = time.perf_counter()
    cached_songs, cache_stats = extract_or_load_raw_s1_songs(
        song_groups,
        cache_dir=cache_dir,
        raw_fingerprint=raw_fp,
        mode=str(args.mode),
        decoding_cfg=decoding_cfg,
        load_onset_model_fn=_load_model,
        device=_get_device,
        onset_paths=onset_paths,
        max_lag=eff_max_lag,
    )
    extract_sec = time.perf_counter() - t_ext
    results, summary = s1_cpu_sweep.sweep_s1_decode_arms_cpu(cached_songs, arms)
    rare_quantiles = (
        s1_cpu_sweep.compute_rare_slot_quantiles(cached_songs)
        if bool(args.inspect_rare_quantiles)
        else {}
    )
    print(
        f"[s1-cpu-sweep] songs={len(cached_songs)} charts={results[0].n_charts} "
        f"raw_fp={raw_fp} hits={cache_stats['cache_hits']} "
        f"misses={cache_stats['cache_misses']} load_or_extract={extract_sec:.2f}s"
    )
    if rare_quantiles:
        print(f"[s1-cpu-sweep] rare_slot_quantiles={json.dumps(rare_quantiles)}")
    print(s1_cpu_sweep.format_sweep_table(results, summary))
    if args.output:
        out_path = pathlib.Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "raw_fingerprint": raw_fp,
            "mode": str(args.mode),
            "onset_combiner_path": getattr(args, "onset_combiner_path", None),
            "cache_stats": cache_stats,
            "load_or_extract_sec": extract_sec,
            "summary": summary,
            "rare_slot_quantiles": rare_quantiles,
            "arms": [
                {
                    **dataclasses.asdict(r),
                    "arm": dataclasses.asdict(r.arm),
                }
                for r in results
            ],
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0
