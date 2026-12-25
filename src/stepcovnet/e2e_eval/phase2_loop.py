"""Overlapped pure-I/O Phase-2 super-batch audio prefetching and execution loop."""

from __future__ import annotations

import collections.abc
import concurrent.futures
import contextlib
import pathlib
import time
from typing import Any

from stepcovnet import beat_tracking, generator
from stepcovnet.core import multiscale_logmel as ddc_features
from stepcovnet.e2e_eval import scoring, stage2_packing, stage_helpers, types
from stepcovnet.e2e_eval import watchdog as watchdog_mod
from stepcovnet.generator import arrow_models
from stepcovnet.stage2 import constants as selection_constants
from stepcovnet.stage2 import evaluation as selection_eval


def _audio_caches_ready_on_disk(
    sb_items: collections.abc.Sequence[types.Phase2Item],
    arrow_model: Any,
    *,
    use_mert_cache: bool,
    target_device: Any = None,
) -> bool:
    """Return True only when preloading ``sb_items`` is guaranteed pure disk I/O (no CUDA SSL)."""
    if not use_mert_cache:
        return False
    sel_ens = arrow_models.unpack_selection_arrow_ensemble(arrow_model)
    sel_pair = (
        None
        if sel_ens is not None
        else arrow_models.unpack_selection_arrow_model(arrow_model)
    )
    if sel_ens is None and sel_pair is None:
        return getattr(target_device, "type", None) != "cuda"

    if sel_ens is not None:
        exps = [m.experiment for m in sel_ens.members]
    else:
        assert sel_pair is not None
        exps = [sel_pair[1]]
    need_mel = False
    mert_suffixes: set[str] = set()
    for exp in exps:
        ds = exp.dataset
        atype = ds.audio_feature_type
        if atype == selection_constants.AUDIO_TYPE_MEL:
            need_mel = True
        elif atype == selection_constants.AUDIO_TYPE_MERT:
            suffix = ds.mert_file_suffix or beat_tracking.DEFAULT_MERT_CACHE_SUFFIX
            mert_suffixes.add(suffix)
            sec = str(getattr(ds, "secondary_mert_file_suffix", "") or "").strip()
            if sec:
                mert_suffixes.add(sec)

    for song, _g, _o in sb_items:
        ap = pathlib.Path(song.audio_path)
        if need_mel and not ddc_features.feature_cache_path(song.audio_path).is_file():
            return False
        for suf in mert_suffixes:
            if not ap.with_suffix(suf).is_file():
                return False
    return True


def preload_superbatch_audio(
    sb_items: collections.abc.Sequence[types.Phase2Item],
    arrow_model: Any,
    *,
    use_mert_cache: bool,
    allow_threaded: bool = True,
) -> list[generator.PreloadedSelectionAudio]:
    """Preload Stage-2 song audio features (threaded only when pure disk I/O)."""
    if not allow_threaded or len(sb_items) <= 1:
        return [
            generator.preload_selection_audio_for_song(
                s.audio_path,
                arrow_model,
                use_mert_cache=use_mert_cache,
            )
            for s, _g, _o in sb_items
        ]
    n_workers = min(4, len(sb_items))
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
        return list(
            pool.map(
                lambda item: generator.preload_selection_audio_for_song(
                    item[0].audio_path,
                    arrow_model,
                    use_mert_cache=use_mert_cache,
                ),
                sb_items,
            )
        )


def run_phase2_superbatches(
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
        [
            list[types.Phase2Item],
            int,
            list[generator.PreloadedSelectionAudio],
            bool,
        ],
        tuple[float, int, int, int, float],
    ],
    cache_dir: str | pathlib.Path | None = None,
) -> None:
    """Execute Phase-2 super-batches with hoisted caches and pure-I/O audio prefetching."""
    n_batches = len(superbatches)
    if n_batches == 0:
        return
    bucket_counts, bucket_total_steps = stage2_packing.compute_bucket_step_totals(
        superbatches,
        modes=modes,
        per_chart_repeats=per_chart_repeats,
    )
    ens_size = stage_helpers.resolve_arrow_ensemble_size(arrow_model)
    disk_ready = [
        _audio_caches_ready_on_disk(
            sb_items,
            arrow_model,
            use_mert_cache=base_cfg.use_mert_cache,
            target_device=target_device,
        )
        for _bl, _bc, sb_items in superbatches
    ]
    can_any_prefetch = n_batches > 1 and any(disk_ready[1:])

    with contextlib.ExitStack() as stack:
        stack.enter_context(scoring.gt_stats_cache_scope())
        stack.enter_context(scoring.musicality_audio_cache_scope(cache_dir=cache_dir))
        prefetch_pool = (
            stack.enter_context(concurrent.futures.ThreadPoolExecutor(max_workers=1))
            if can_any_prefetch
            else None
        )
        prefetch_fut: (
            concurrent.futures.Future[list[generator.PreloadedSelectionAudio]] | None
        ) = None
        try:
            for sb_idx, (bucket_len, batch_cap, sb_items) in enumerate(
                superbatches, start=1
            ):
                t_audio = time.monotonic()
                if prefetch_fut is not None:
                    preloaded_sb = prefetch_fut.result()
                    prefetch_fut = None
                else:
                    preloaded_sb = preload_superbatch_audio(
                        sb_items,
                        arrow_model,
                        use_mert_cache=base_cfg.use_mert_cache,
                        allow_threaded=disk_ready[sb_idx - 1],
                    )
                dt_audio = time.monotonic() - t_audio
                for tm in timings_targets:
                    tm["audio_load_s"] += dt_audio

                if (
                    prefetch_pool is not None
                    and sb_idx < n_batches
                    and disk_ready[sb_idx]
                ):
                    next_items = superbatches[sb_idx][2]
                    prefetch_fut = prefetch_pool.submit(
                        preload_superbatch_audio,
                        next_items,
                        arrow_model,
                        use_mert_cache=base_cfg.use_mert_cache,
                        allow_threaded=True,
                    )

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
                    graph_captures_delta=stats_after["captures"]
                    - stats_before["captures"],
                    nonfinite_delta=stats_after["nonfinite_events"]
                    - stats_before["nonfinite_events"],
                    max_streak=max_streak,
                    max_fast_jack=max_fast_jack,
                    device=target_device,
                    progress=progress,
                    max_sec_per_song=float(max_sec_per_song),
                )
                del preloaded_sb
        except BaseException:
            if prefetch_fut is not None:
                prefetch_fut.cancel()
            raise


__all__ = [
    "preload_superbatch_audio",
    "run_phase2_superbatches",
]
