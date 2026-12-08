"""Phase-1 grid/onset resolution, device management, and Phase-2 batch packing helpers."""

from __future__ import annotations

import collections
import collections.abc
import concurrent.futures
import contextlib
import pathlib
import time
from typing import Any

import numpy as np
import torch

from stepcovnet import beat_this_model, beat_tracking, runtime
from stepcovnet.beat_tracking import onset_envelope, onset_models
from stepcovnet.e2e_eval import stage1_cache, types
from stepcovnet.e2e_eval import watchdog as watchdog_mod


def resolve_grid_for_mode(
    song: types.E2eSongGroup,
    *,
    mode: str,
    decoding: types.E2eDecodingConfig,
    cache: stage1_cache.E2eStage1Cache,
    device: Any,
) -> beat_tracking.BeatGrid:
    """Return the BeatGrid for ``song`` in ``mode``, consulting ``cache`` for raw audio."""
    if mode in (types.MODE_ORACLE_GRID, types.MODE_ORACLE_ONSETS):
        return song.oracle_grid
    cached = cache.load_grid(
        song_key=song.song_key,
        beat_mode=mode,
        beat_tracker=decoding.beat_tracker,
        snap_beats=decoding.snap_beats,
    )
    if cached is not None:
        return cached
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
    return grid


def resolve_grid_target_density(
    chart_target_density: float,
    *,
    oracle_grid: beat_tracking.BeatGrid,
    active_grid: beat_tracking.BeatGrid,
) -> float:
    """Scale oracle steps-per-beat when ``active_grid`` sits in another tempo octave."""
    base_density = float(chart_target_density)
    ora_bt = np.asarray(oracle_grid.beat_times, dtype=np.float64).reshape(-1)
    act_bt = np.asarray(active_grid.beat_times, dtype=np.float64).reshape(-1)
    if ora_bt.size < 2 or act_bt.size < 2:
        return base_density
    ora_ibi = float(np.median(np.diff(ora_bt)))
    act_ibi = float(np.median(np.diff(act_bt)))
    if not (ora_ibi > 1e-4 and act_ibi > 1e-4):
        return base_density
    ratio = act_ibi / ora_ibi
    if abs(ratio - 1.0) <= 0.15:
        return base_density
    return float(np.clip(base_density * ratio, 0.05, 4.0))


def append_s1_pack_kwargs(
    pack_kw: dict[str, Any],
    decoding: types.E2eDecodingConfig,
    *,
    include_subslot_offset: bool = True,
) -> None:
    """Populate non-default Stage-1 onset decoding kwargs for ``predict_itgpt_pack_from_audio``."""
    if include_subslot_offset and float(decoding.subslot_offset_scale) > 0.0:
        pack_kw["subslot_offset_scale"] = float(decoding.subslot_offset_scale)
    if bool(decoding.s1_bar_phase_tta):
        pack_kw["s1_bar_phase_tta"] = True
    if float(decoding.s1_beat_vocab_blend_weight) > 0.0:
        pack_kw["s1_beat_vocab_blend_weight"] = float(
            decoding.s1_beat_vocab_blend_weight
        )
    if float(decoding.s1_beat_hmm_alpha) > 0.0:
        pack_kw["s1_beat_hmm_alpha"] = float(decoding.s1_beat_hmm_alpha)
    if float(decoding.s1_density_clamp_band) > 0.0:
        pack_kw["s1_density_clamp_band"] = float(decoding.s1_density_clamp_band)
        pack_kw["s1_density_clamp_max_shift"] = float(
            decoding.s1_density_clamp_max_shift
        )
    if float(decoding.s1_gap4_nms_prob_cap) > 0.0:
        pack_kw["s1_gap4_nms_prob_cap"] = float(decoding.s1_gap4_nms_prob_cap)
    if decoding.s1_quiet_rel_db is not None:
        pack_kw["s1_quiet_rel_db"] = float(decoding.s1_quiet_rel_db)
        pack_kw["s1_quiet_window_sec"] = float(decoding.s1_quiet_window_sec)


def resolve_song_onsets_for_mode(
    song: types.E2eSongGroup,
    *,
    mode: str,
    grid: beat_tracking.BeatGrid,
    onset_model: Any,
    decoding: types.E2eDecodingConfig,
    cache: stage1_cache.E2eStage1Cache,
    device: Any,
    out_hold_probs: list[np.ndarray | None] | None = None,
    out_hold_end_probs: list[np.ndarray | None] | None = None,
) -> list[np.ndarray]:
    """Resolve Stage-1 onsets (and optional hold probs) for all charts of ``song``."""
    want_holds = (
        out_hold_probs is not None
        and (
            float(decoding.selection_s1_hold_prior_alpha) != 0.0
            or float(decoding.selection_s1_hold_rate_control) > 0.0
            or float(decoding.selection_s1_hold_rc_gate) > 0.0
        )
        and beat_tracking.onset_model_supports_hold_probs(onset_model)
    )
    want_hold_ends = (
        out_hold_end_probs is not None
        and float(decoding.s1_hold_end_alpha) != 0.0
        and beat_tracking.onset_model_supports_hold_end_probs(onset_model)
    )
    if mode == types.MODE_ORACLE_ONSETS:
        gt_onsets = [chart.gt_times_sec for chart in song.charts]
        if not want_holds and not want_hold_ends:
            if out_hold_probs is not None:
                out_hold_probs.clear()
                out_hold_probs.extend([None] * len(song.charts))
            if out_hold_end_probs is not None:
                out_hold_end_probs.clear()
                out_hold_end_probs.extend([None] * len(song.charts))
            return gt_onsets
        resolved_holds: list[np.ndarray | None] = []
        resolved_hold_ends: list[np.ndarray | None] = []
        missed_indices: list[int] = []
        missed_presets: list[beat_tracking.DifficultyPreset] = []
        eff_densities: list[float] = []
        query_times_by_key: dict[str, np.ndarray] = {}
        for idx, chart in enumerate(song.charts):
            eff_td = resolve_grid_target_density(
                chart.target_density,
                oracle_grid=song.oracle_grid,
                active_grid=grid,
            )
            eff_densities.append(eff_td)
            cached_hp: np.ndarray | None = None
            hp_ok = not want_holds
            if want_holds:
                cached_hp = cache.load_hold_probs(
                    song_key=song.song_key,
                    difficulty=chart.difficulty,
                    meter=chart.meter,
                    target_density=eff_td,
                    beat_mode=mode,
                    beat_times=grid.beat_times,
                )
                hp_ok = cached_hp is not None and int(cached_hp.size) == int(
                    chart.gt_times_sec.size
                )
            cached_he: np.ndarray | None = None
            he_ok = not want_hold_ends
            if want_hold_ends:
                cached_he = cache.load_hold_end_probs(
                    song_key=song.song_key,
                    difficulty=chart.difficulty,
                    meter=chart.meter,
                    target_density=eff_td,
                    beat_mode=mode,
                    beat_times=grid.beat_times,
                )
                he_ok = cached_he is not None and int(cached_he.size) == int(
                    chart.gt_times_sec.size
                )
            resolved_holds.append(cached_hp if hp_ok and want_holds else None)
            resolved_hold_ends.append(cached_he if he_ok and want_hold_ends else None)
            if not hp_ok or not he_ok:
                preset_key = f"{chart.difficulty}:{chart.meter}:{idx}"
                missed_indices.append(idx)
                missed_presets.append(
                    beat_tracking.DifficultyPreset(
                        name=preset_key,
                        meter=int(chart.meter),
                        target_density=eff_td,
                        allowed_slots=beat_tracking.SLOTS_16TH_24TH,
                    )
                )
                query_times_by_key[preset_key] = np.asarray(
                    chart.gt_times_sec, dtype=np.float64
                )
        if missed_presets:
            hp_by_key: dict[str, np.ndarray] = {}
            he_by_key: dict[str, np.ndarray] = {}
            oracle_pack_kw: dict[str, Any] = {
                "query_times_by_difficulty": query_times_by_key,
            }
            if want_holds:
                oracle_pack_kw["out_hold_probs"] = hp_by_key
            if want_hold_ends:
                oracle_pack_kw["out_hold_end_probs"] = he_by_key
            append_s1_pack_kwargs(
                oracle_pack_kw, decoding, include_subslot_offset=False
            )
            beat_tracking.predict_itgpt_pack_from_audio(
                song.audio_path,
                onset_model,
                difficulties=missed_presets,
                beat_grid=grid,
                beat_tracker=decoding.beat_tracker,
                snap_beats=decoding.snap_beats,
                threshold=decoding.threshold,
                use_mert_cache=decoding.use_mert_cache,
                device=device,
                **oracle_pack_kw,
            )
            for chart_idx, preset in zip(missed_indices, missed_presets, strict=True):
                chart = song.charts[chart_idx]
                if want_holds and resolved_holds[chart_idx] is None:
                    hp_arr = hp_by_key.get(preset.name)
                    if hp_arr is not None:
                        hp_arr = np.asarray(hp_arr, dtype=np.float32).reshape(-1)
                        cache.save_hold_probs(
                            hp_arr,
                            song_key=song.song_key,
                            difficulty=chart.difficulty,
                            meter=chart.meter,
                            target_density=eff_densities[chart_idx],
                            beat_mode=mode,
                            beat_times=grid.beat_times,
                        )
                    resolved_holds[chart_idx] = hp_arr
                if want_hold_ends and resolved_hold_ends[chart_idx] is None:
                    he_arr = he_by_key.get(preset.name)
                    if he_arr is not None:
                        he_arr = np.asarray(he_arr, dtype=np.float32).reshape(-1)
                        cache.save_hold_end_probs(
                            he_arr,
                            song_key=song.song_key,
                            difficulty=chart.difficulty,
                            meter=chart.meter,
                            target_density=eff_densities[chart_idx],
                            beat_mode=mode,
                            beat_times=grid.beat_times,
                        )
                    resolved_hold_ends[chart_idx] = he_arr
        if out_hold_probs is not None:
            out_hold_probs.clear()
            out_hold_probs.extend(resolved_holds)
        if out_hold_end_probs is not None:
            out_hold_end_probs.clear()
            out_hold_end_probs.extend(resolved_hold_ends)
        return gt_onsets

    # Always persist ``hold_end_probs`` on an onset cache miss when the model has an
    # active hold_end head: the forward pass already ran, and a later run enabling
    # ``--s1_hold_end_alpha`` then gets a full Stage-1 cache HIT.
    opportunistic_he_cache = (
        not want_hold_ends
        and beat_tracking.onset_model_supports_hold_end_probs(onset_model)
    )
    resolved: list[np.ndarray | None] = []
    resolved_holds = []
    resolved_hold_ends = []
    missed_indices = []
    missed_presets = []
    eff_densities = []
    query_times_by_key = {}
    for idx, chart in enumerate(song.charts):
        eff_td = resolve_grid_target_density(
            chart.target_density,
            oracle_grid=song.oracle_grid,
            active_grid=grid,
        )
        eff_densities.append(eff_td)
        cached = cache.load_onsets(
            song_key=song.song_key,
            difficulty=chart.difficulty,
            meter=chart.meter,
            target_density=eff_td,
            beat_mode=mode,
            beat_times=grid.beat_times,
        )
        cached_hp: np.ndarray | None = None
        hp_ok = not want_holds
        if cached is not None and want_holds:
            cached_hp = cache.load_hold_probs(
                song_key=song.song_key,
                difficulty=chart.difficulty,
                meter=chart.meter,
                target_density=eff_td,
                beat_mode=mode,
                beat_times=grid.beat_times,
            )
            hp_ok = cached_hp is not None and int(cached_hp.size) == int(cached.size)
        cached_he: np.ndarray | None = None
        he_ok = not want_hold_ends
        if cached is not None and want_hold_ends:
            cached_he = cache.load_hold_end_probs(
                song_key=song.song_key,
                difficulty=chart.difficulty,
                meter=chart.meter,
                target_density=eff_td,
                beat_mode=mode,
                beat_times=grid.beat_times,
            )
            he_ok = cached_he is not None and int(cached_he.size) == int(cached.size)
        if cached is not None and hp_ok and he_ok:
            resolved.append(cached)
            resolved_holds.append(cached_hp if want_holds else None)
            resolved_hold_ends.append(cached_he if want_hold_ends else None)
        else:
            preset_key = f"{chart.difficulty}:{chart.meter}:{idx}"
            resolved.append(cached)
            resolved_holds.append(
                cached_hp if (cached is not None and hp_ok and want_holds) else None
            )
            resolved_hold_ends.append(
                cached_he if (cached is not None and he_ok and want_hold_ends) else None
            )
            missed_indices.append(idx)
            missed_presets.append(
                beat_tracking.DifficultyPreset(
                    name=preset_key,
                    meter=int(chart.meter),
                    target_density=eff_td,
                    allowed_slots=beat_tracking.SLOTS_16TH_24TH,
                )
            )
            if cached is not None:
                query_times_by_key[preset_key] = cached

    if missed_presets:
        hp_by_key = {}
        he_by_key = {}
        pack_kw: dict[str, Any] = {}
        if want_holds:
            pack_kw["out_hold_probs"] = hp_by_key
        if want_hold_ends or opportunistic_he_cache:
            pack_kw["out_hold_end_probs"] = he_by_key
        if (want_holds or want_hold_ends) and query_times_by_key:
            pack_kw["query_times_by_difficulty"] = query_times_by_key
        append_s1_pack_kwargs(pack_kw, decoding)
        onsets_by_key, _used_grid = beat_tracking.predict_itgpt_pack_from_audio(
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
        for chart_idx, preset in zip(missed_indices, missed_presets, strict=True):
            chart = song.charts[chart_idx]
            onset_was_missing = resolved[chart_idx] is None
            n_onsets = 0
            if onset_was_missing:
                onset_arr = np.sort(
                    np.asarray(onsets_by_key[preset.name], dtype=np.float64).reshape(-1)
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
                resolved[chart_idx] = onset_arr
                n_onsets = int(onset_arr.size)
            if opportunistic_he_cache and onset_was_missing:
                he_extra = he_by_key.get(preset.name)
                if he_extra is not None:
                    he_extra = np.asarray(he_extra, dtype=np.float32).reshape(-1)
                    if int(he_extra.size) == n_onsets:
                        cache.save_hold_end_probs(
                            he_extra,
                            song_key=song.song_key,
                            difficulty=chart.difficulty,
                            meter=chart.meter,
                            target_density=eff_densities[chart_idx],
                            beat_mode=mode,
                            beat_times=grid.beat_times,
                        )
            if want_holds and resolved_holds[chart_idx] is None:
                hp_arr = hp_by_key.get(preset.name)
                if hp_arr is not None:
                    hp_arr = np.asarray(hp_arr, dtype=np.float32).reshape(-1)
                    cache.save_hold_probs(
                        hp_arr,
                        song_key=song.song_key,
                        difficulty=chart.difficulty,
                        meter=chart.meter,
                        target_density=eff_densities[chart_idx],
                        beat_mode=mode,
                        beat_times=grid.beat_times,
                    )
                resolved_holds[chart_idx] = hp_arr
            if want_hold_ends and resolved_hold_ends[chart_idx] is None:
                he_arr = he_by_key.get(preset.name)
                if he_arr is not None:
                    he_arr = np.asarray(he_arr, dtype=np.float32).reshape(-1)
                    cache.save_hold_end_probs(
                        he_arr,
                        song_key=song.song_key,
                        difficulty=chart.difficulty,
                        meter=chart.meter,
                        target_density=eff_densities[chart_idx],
                        beat_mode=mode,
                        beat_times=grid.beat_times,
                    )
                resolved_hold_ends[chart_idx] = he_arr

    if out_hold_probs is not None:
        out_hold_probs.clear()
        out_hold_probs.extend(resolved_holds)
    if out_hold_end_probs is not None:
        out_hold_end_probs.clear()
        out_hold_end_probs.extend(resolved_hold_ends)
    return [arr for arr in resolved if arr is not None]


def song_stage2_sort_key(
    song: types.E2eSongGroup, onsets_by_mode: dict[str, list[np.ndarray]]
) -> tuple[int, int, str]:
    """Sort songs by Stage-2 ``(bucket_len, max_onsets, song_key)`` to avoid graph churn."""
    max_onsets = max(
        (int(arr.size) for arrs in onsets_by_mode.values() for arr in arrs),
        default=0,
    )
    bucket_len = (
        1024 if max_onsets <= 1024 else max(2048, ((max_onsets + 511) // 512) * 512)
    )
    return (bucket_len, max_onsets, song.song_key)


def set_onset_model_device(onset_model: Any, target: Any) -> None:
    """Move loaded Stage-1 onset modules between GPU and CPU cleanly."""
    if onset_model is None:
        return
    if isinstance(onset_model, torch.nn.Module):
        onset_model.to(target)
        return
    for attr in ("models", "members"):
        sub = getattr(onset_model, attr, None)
        if sub is not None:
            for item in sub:
                set_onset_model_device(item, target)
            return
    inner = getattr(onset_model, "model", None)
    if inner is not None:
        set_onset_model_device(inner, target)
        return
    to_fn = getattr(onset_model, "to", None)
    if callable(to_fn):
        to_fn(target)


def _move_module_if_needed(module: torch.nn.Module, target: torch.device) -> bool:
    """Move ``module`` to ``target`` only when any parameter/buffer sits elsewhere."""
    tensors = (*module.parameters(), *module.buffers())
    if not tensors or all(t.device == target for t in tensors):
        return False
    module.to(target)
    return True


def set_arrow_model_device(arrow_model: Any, target: Any) -> bool:
    """Move loaded Stage-2 selection modules between GPU and CPU cleanly."""
    if arrow_model is None:
        return False
    target_dev = runtime.resolve_device(target) if isinstance(target, str) else target
    if not isinstance(target_dev, torch.device):
        return False
    moved = False
    if isinstance(arrow_model, torch.nn.Module):
        return _move_module_if_needed(arrow_model, target_dev)
    members = getattr(arrow_model, "members", None)
    if members is not None:
        for member in members:
            if set_arrow_model_device(member, target_dev):
                moved = True
        meta_stacker = getattr(arrow_model, "meta_stacker", None)
        if isinstance(meta_stacker, torch.nn.Module):
            ensure_eval_fn = getattr(meta_stacker, "ensure_eval_on_device", None)
            if target_dev.type != "cpu" and callable(ensure_eval_fn):
                tensors = (*meta_stacker.parameters(), *meta_stacker.buffers())
                if tensors and not all(t.device == target_dev for t in tensors):
                    ensure_eval_fn(target_dev)
                    moved = True
            elif _move_module_if_needed(meta_stacker, target_dev):
                moved = True
        return moved
    inner = getattr(arrow_model, "model", None)
    if isinstance(inner, torch.nn.Module):
        return _move_module_if_needed(inner, target_dev)
    if (
        isinstance(arrow_model, tuple)
        and arrow_model
        and isinstance(arrow_model[0], torch.nn.Module)
    ):
        return _move_module_if_needed(arrow_model[0], target_dev)
    return False


def release_beat_this_cuda_cache() -> None:
    """Clear cached Beat This! bundles to free GPU VRAM after Phase-1."""
    for attr in ("load_cached_bundle", "_load_cached_bundle"):
        fn = getattr(beat_this_model, attr, None)
        if fn is not None and callable(getattr(fn, "cache_clear", None)):
            with contextlib.suppress(Exception):
                fn.cache_clear()


def resolve_stage2_batch_size(
    stage2_batch_size: int, device: Any, n_total_flat: int
) -> int:
    """Choose Stage-2 max batch size (``0`` = auto ``32`` on >=7.5 GiB CUDA when large)."""
    if int(stage2_batch_size) > 0:
        return max(1, int(stage2_batch_size))
    dev_obj = runtime.resolve_device(device) if isinstance(device, str) else device
    if (
        getattr(dev_obj, "type", None) == "cuda"
        and torch.cuda.is_available()
        and n_total_flat >= 24
    ):
        try:
            _free_b, total_bytes = torch.cuda.mem_get_info(dev_obj)
            if float(total_bytes) / float(1024**3) >= 7.5:
                return 32
        except RuntimeError:
            pass
    return 16


def group_phase2_superbatches(
    sorted_phase2: collections.abc.Sequence[types.Phase2Item],
    *,
    modes: collections.abc.Sequence[str],
    n_seeds: int,
    stage2_batch_size: int,
    device: Any,
    n_variants: int = 1,
) -> list[tuple[int, int, list[types.Phase2Item]]]:
    """Pack same-bucket songs into tight Stage-2 super-batches using Best-Fit Decreasing."""
    eff_variants = max(1, int(n_variants))
    n_total_flat = sum(
        len(s.charts) * len(modes) * n_seeds * eff_variants
        for s, _g, _o in sorted_phase2
    )
    base_bs = resolve_stage2_batch_size(stage2_batch_size, device, n_total_flat)

    by_bucket: dict[tuple[int, int], list[tuple[int, int, types.Phase2Item]]] = (
        collections.defaultdict(list)
    )
    for orig_idx, item in enumerate(sorted_phase2):
        song, _grids, onsets = item
        bucket_len, max_onsets, _sk = song_stage2_sort_key(song, onsets)
        bucket_cap = (
            min(base_bs, 32 if bucket_len <= 2048 else 16)
            if (int(stage2_batch_size) <= 0 and bucket_len >= 2048)
            else base_bs
        )
        by_bucket[(bucket_len, bucket_cap)].append((orig_idx, max_onsets, item))

    groups: list[tuple[int, int, list[types.Phase2Item]]] = []
    for bucket_len, bucket_cap in sorted(by_bucket.keys()):
        entries = by_bucket[(bucket_len, bucket_cap)]
        oversize: list[tuple[int, types.Phase2Item]] = []
        packable: list[tuple[int, int, int, types.Phase2Item]] = []
        for orig_idx, max_onsets, item in entries:
            song_flat = len(item[0].charts) * len(modes) * n_seeds * eff_variants
            if song_flat == 0 or song_flat > bucket_cap:
                oversize.append((orig_idx, item))
            else:
                packable.append((song_flat, orig_idx, max_onsets, item))

        packable.sort(key=lambda t: (-t[0], t[2], t[1]))
        bins: list[tuple[int, list[tuple[int, int, types.Phase2Item]]]] = []
        for song_flat, orig_idx, max_onsets, item in packable:
            best_bin_idx = -1
            best_slack = bucket_cap + 1
            for b_idx, (cur_flat, _items) in enumerate(bins):
                slack = bucket_cap - (cur_flat + song_flat)
                if 0 <= slack < best_slack:
                    best_slack = slack
                    best_bin_idx = b_idx
                    if slack == 0:
                        break
            if best_bin_idx >= 0:
                prev_flat, bin_items = bins[best_bin_idx]
                bin_items.append((max_onsets, orig_idx, item))
                bins[best_bin_idx] = (prev_flat + song_flat, bin_items)
            else:
                bins.append((song_flat, [(max_onsets, orig_idx, item)]))

        bins.sort(key=lambda b: (-b[0], min(t[0] for t in b[1])))
        for _cur_flat, bin_items in bins:
            bin_items.sort(key=lambda t: (t[0], t[1]))
            groups.append((bucket_len, bucket_cap, [t[2] for t in bin_items]))
        for _orig_idx, item in oversize:
            groups.append((bucket_len, bucket_cap, [item]))
    return groups


def resolve_arrow_ensemble_size(arrow_model: Any) -> int:
    """Return number of Stage-2 ensemble members wrapped by ``arrow_model``."""
    members = getattr(arrow_model, "members", None)
    if members is None:
        return 1
    try:
        return max(1, len(members))
    except TypeError:
        return 1


def should_compile_step_inductor(
    bucket_len: int,
    bucket_count: int,
    *,
    override: bool | None = None,
    min_bucket_count: int = 3,
    long_seq_bucket_len: int = 2048,
    ensemble_size: int = 1,
) -> bool:
    """Decide whether to TorchInductor-compile the fused CUDAGraph step runner.

    Long-sequence buckets (``bucket_len >= long_seq_bucket_len``, default 2048;
    or ``>= 1024`` when ``ensemble_size >= 6``) auto-enable compilation when
    amortized across ``>= 2`` super-batches (never a singleton ``bucket_count < 2``);
    shorter buckets require ``>= min_bucket_count``.
    """
    if override is not None:
        return bool(override)
    if int(bucket_count) >= max(1, int(min_bucket_count)):
        return True
    eff_long_seq = int(long_seq_bucket_len)
    if eff_long_seq > 1024 and int(ensemble_size) >= 6:
        eff_long_seq = 1024
    return (
        eff_long_seq > 0 and int(bucket_len) >= eff_long_seq and int(bucket_count) >= 2
    )


def resolve_phase1_for_songs(
    song_groups: collections.abc.Sequence[types.E2eSongGroup],
    *,
    modes: collections.abc.Sequence[str],
    decoding: types.E2eDecodingConfig,
    onset_model: Any,
    cache: stage1_cache.E2eStage1Cache,
    device: Any,
    timings_targets: collections.abc.Sequence[dict[str, float]],
    watchdog: watchdog_mod.LivePerfWatchdog | None = None,
    progress: bool = False,
    out_hold_probs_by_song: dict[str, dict[str, list[np.ndarray | None]]] | None = None,
    out_hold_end_probs_by_song: dict[str, dict[str, list[np.ndarray | None]]]
    | None = None,
) -> list[types.Phase2Item]:
    """Resolve BeatGrid + Stage-1 onsets for all songs before entering Stage-2."""
    phase1_items: list[types.Phase2Item] = []
    n_total = len(song_groups)
    use_prefetch = n_total > 1 and any(m != types.MODE_ORACLE_ONSETS for m in modes)
    prefetch_executor: concurrent.futures.ThreadPoolExecutor | None = (
        concurrent.futures.ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="phase1-audio-prefetch",
        )
        if use_prefetch
        else None
    )
    pending_prefetch: (
        tuple[
            str,
            concurrent.futures.Future[tuple[np.ndarray, np.ndarray, float] | None],
        ]
        | None
    ) = None
    prev_had_miss = True
    try:
        for song_idx, song in enumerate(song_groups, start=1):
            prefetched_rms: tuple[np.ndarray, np.ndarray, float] | None = None
            if pending_prefetch is not None:
                pf_path, pf_fut = pending_prefetch
                pending_prefetch = None
                if pf_path == str(song.audio_path):
                    with contextlib.suppress(Exception):
                        prefetched_rms = pf_fut.result()
            if prefetch_executor is not None and prev_had_miss and song_idx < n_total:
                next_audio = song_groups[song_idx].audio_path
                if next_audio and pathlib.Path(next_audio).is_file():
                    pending_prefetch = (
                        str(next_audio),
                        prefetch_executor.submit(
                            onset_envelope.load_audio_rms_envelope, next_audio
                        ),
                    )
            grids_by_mode: dict[str, beat_tracking.BeatGrid] = {}
            onsets_by_mode: dict[str, list[np.ndarray]] = {}
            holds_by_mode: dict[str, list[np.ndarray | None]] = {}
            hold_ends_by_mode: dict[str, list[np.ndarray | None]] = {}
            song_bt = 0.0
            song_s1 = 0.0
            misses_before = int(cache.cache_misses)
            with onset_models.song_phase1_cache_scope():
                if prefetched_rms is not None:
                    phase1_cache = onset_models.get_active_phase1_audio_cache()
                    if phase1_cache is not None:
                        phase1_cache["rms_env"][str(song.audio_path)] = prefetched_rms
                for mode in modes:
                    t_bt = time.monotonic()
                    grid = resolve_grid_for_mode(
                        song,
                        mode=mode,
                        decoding=decoding,
                        cache=cache,
                        device=device,
                    )
                    dt_bt = time.monotonic() - t_bt
                    grids_by_mode[mode] = grid
                    song_bt += dt_bt

                    t_s1 = time.monotonic()
                    mode_holds: list[np.ndarray | None] | None = (
                        [] if out_hold_probs_by_song is not None else None
                    )
                    mode_hold_ends: list[np.ndarray | None] | None = (
                        [] if out_hold_end_probs_by_song is not None else None
                    )
                    onset_kw: dict[str, Any] = {}
                    if mode_holds is not None:
                        onset_kw["out_hold_probs"] = mode_holds
                    if mode_hold_ends is not None:
                        onset_kw["out_hold_end_probs"] = mode_hold_ends
                    onsets_by_mode[mode] = resolve_song_onsets_for_mode(
                        song,
                        mode=mode,
                        grid=grid,
                        onset_model=onset_model,
                        decoding=decoding,
                        cache=cache,
                        device=device,
                        **onset_kw,
                    )
                    if mode_holds is not None:
                        holds_by_mode[mode] = mode_holds
                    if mode_hold_ends is not None:
                        hold_ends_by_mode[mode] = mode_hold_ends
                    dt_s1 = time.monotonic() - t_s1
                    song_s1 += dt_s1
                    for target_timings in timings_targets:
                        target_timings["beat_track_s"] += dt_bt
                        target_timings["stage1_s"] += dt_s1
                        target_timings[f"mode_elapsed:{mode}"] += dt_bt + dt_s1
            prev_had_miss = int(cache.cache_misses) > misses_before
            if watchdog is not None:
                watchdog.record_phase1(
                    song_idx,
                    n_total,
                    song.song_key,
                    beat_s=song_bt,
                    s1_s=song_s1,
                    cache_hit=(not prev_had_miss),
                    device=device,
                    progress=progress,
                )
            if out_hold_probs_by_song is not None:
                out_hold_probs_by_song[song.song_key] = holds_by_mode
            if out_hold_end_probs_by_song is not None:
                out_hold_end_probs_by_song[song.song_key] = hold_ends_by_mode
            phase1_items.append((song, grids_by_mode, onsets_by_mode))
    finally:
        if pending_prefetch is not None:
            pending_prefetch[1].cancel()
        if prefetch_executor is not None:
            prefetch_executor.shutdown(wait=True, cancel_futures=True)
    return phase1_items


__all__ = [
    "group_phase2_superbatches",
    "release_beat_this_cuda_cache",
    "resolve_arrow_ensemble_size",
    "resolve_grid_for_mode",
    "resolve_grid_target_density",
    "resolve_phase1_for_songs",
    "resolve_song_onsets_for_mode",
    "resolve_stage2_batch_size",
    "set_arrow_model_device",
    "set_onset_model_device",
    "should_compile_step_inductor",
    "song_stage2_sort_key",
]
