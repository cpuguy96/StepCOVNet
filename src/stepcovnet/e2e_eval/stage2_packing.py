"""Stage-2 superbatch packing, device offloading, and Inductor break-even gating."""

from __future__ import annotations

import collections
import collections.abc
import contextlib
import gc
from typing import Any

import numpy as np
import torch

from stepcovnet import runtime
from stepcovnet.beat_tracking.beat_this import model as beat_this_model
from stepcovnet.e2e_eval import types
from stepcovnet.slot48 import stems48 as stems48_mod
from stepcovnet.stage2.evaluation import static_runners

DEFAULT_INDUCTOR_MIN_TOTAL_STEPS = 4096
DEFAULT_INDUCTOR_LONG_SEQ_MIN_STEPS = 3072


def song_stage2_sort_key(
    song: types.E2eSongGroup, onsets_by_mode: dict[str, list[np.ndarray]]
) -> tuple[int, int, str]:
    """Sort songs by Stage-2 ``(bucket_len, max_onsets, song_key)`` to avoid graph churn."""
    max_onsets = max(
        (int(arr.size) for arrs in onsets_by_mode.values() for arr in arrs),
        default=0,
    )
    bucket_len = 1024 if max_onsets <= 1024 else ((max_onsets + 511) // 512) * 512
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
            comb = getattr(onset_model, "combiner", None)
            if comb is not None:
                comb.to(target)
            return
    inner = getattr(onset_model, "model", None)
    if inner is not None:
        set_onset_model_device(inner, target)
        return
    to_fn = getattr(onset_model, "to", None)
    if callable(to_fn):
        to_fn(target)


def _devices_match(actual: torch.device, target: torch.device) -> bool:
    """Return True when ``actual`` matches ``target`` (treating unindexed CUDA as wildcard)."""
    if actual.type != target.type:
        return False
    if target.index is None or actual.index is None:
        return True
    return actual.index == target.index


def _move_module_if_needed(module: torch.nn.Module, target: torch.device) -> bool:
    """Move ``module`` to ``target`` only when any parameter/buffer sits elsewhere."""
    tensors = (*module.parameters(), *module.buffers())
    if not tensors or all(_devices_match(t.device, target) for t in tensors):
        return False
    module.to(target)
    return True


def _collect_arrow_modules(arrow_model: Any) -> list[torch.nn.Module]:
    """Return all ``nn.Module`` instances owned by ``arrow_model``."""
    modules: list[torch.nn.Module] = []
    if arrow_model is None:
        return modules
    if isinstance(arrow_model, torch.nn.Module):
        modules.append(arrow_model)
        return modules
    members = getattr(arrow_model, "members", None)
    if members is not None:
        for member in members:
            modules.extend(_collect_arrow_modules(member))
        meta_stacker = getattr(arrow_model, "meta_stacker", None)
        if isinstance(meta_stacker, torch.nn.Module):
            modules.append(meta_stacker)
        return modules
    inner = getattr(arrow_model, "model", None)
    if isinstance(inner, torch.nn.Module):
        modules.append(inner)
        return modules
    if (
        isinstance(arrow_model, tuple)
        and arrow_model
        and isinstance(arrow_model[0], torch.nn.Module)
    ):
        modules.append(arrow_model[0])
    return modules


def _fused_entry_references_modules(
    key: Any, runner: Any, module_ids: set[int]
) -> bool:
    """Return True if a fused runner cache key or runner owns any module in ``module_ids``."""
    models_list = getattr(runner, "models_list", None)
    if models_list is not None:
        for item in models_list:
            mdl = item[0] if isinstance(item, tuple) and item else item
            if id(mdl) in module_ids:
                return True
    if isinstance(key, tuple):
        if (
            len(key) > 2
            and isinstance(key[2], tuple)
            and any(mid in module_ids for mid in key[2])
        ):
            return True
        if (
            len(key) > 3
            and isinstance(key[3], tuple)
            and key[3]
            and key[3][0] in module_ids
        ):
            return True
    return False


def _resolve_modules_cuda_device(modules: list[torch.nn.Module]) -> torch.device | None:
    """Return the first CUDA device holding any parameter/buffer in ``modules``."""
    for mod in modules:
        for tensor in (*mod.parameters(), *mod.buffers()):
            if tensor.device.type == "cuda":
                return tensor.device
    return None


def _evict_arrow_cuda_runners(arrow_model: Any) -> int:
    """Evict cached Stage-2 fused/static CUDA runners owned by ``arrow_model``."""
    modules = _collect_arrow_modules(arrow_model)
    if not modules:
        return 0
    module_ids = {id(m) for m in modules}
    matching_fused_keys = [
        k
        for k, runner in list(static_runners.FUSED_ENSEMBLE_RUNNER_CACHE.items())
        if _fused_entry_references_modules(k, runner, module_ids)
    ]
    evicted = 0
    evicted_compiled = False
    for key in matching_fused_keys:
        popped = static_runners.FUSED_ENSEMBLE_RUNNER_CACHE.pop(key, None)
        if popped is not None:
            if bool(getattr(popped, "use_compile", False)):
                evicted_compiled = True
            del popped
            evicted += 1
    for mod in modules:
        per_model_cache = static_runners.STATIC_STEP_RUNNER_CACHE.get(mod)
        if not per_model_cache:
            continue
        evicted += len(per_model_cache)
        per_model_cache.clear()
    if evicted > 0:
        static_runners.STATIC_STEP_RUNNER_STATS["evictions"] += evicted
        gc.collect()
        cuda_dev = _resolve_modules_cuda_device(modules)
        if cuda_dev is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
            critically_low = not static_runners._has_vram_headroom(
                cuda_dev, min_free_gb=1.0, max_reserved_frac=0.85
            )
            snap = static_runners.cuda_vram_snapshot(cuda_dev)
            constrained_compiled_leak = (
                snap is not None and snap[3] <= 10.5 and snap[0] >= 0.4
            )
            if evicted_compiled and (critically_low or constrained_compiled_leak):
                with contextlib.suppress(Exception):
                    torch.compiler.reset()
                gc.collect()
                torch.cuda.empty_cache()
    return evicted


def set_arrow_model_device(
    arrow_model: Any,
    target: Any,
    *,
    _evict_runners: bool = True,
) -> bool:
    """Move loaded Stage-2 selection modules between GPU and CPU cleanly."""
    if arrow_model is None:
        return False
    target_dev = runtime.resolve_device(target) if isinstance(target, str) else target
    if not isinstance(target_dev, torch.device):
        return False
    evicted = 0
    if _evict_runners and target_dev.type == "cpu":
        evicted = _evict_arrow_cuda_runners(arrow_model)
    moved = evicted > 0
    if isinstance(arrow_model, torch.nn.Module):
        return _move_module_if_needed(arrow_model, target_dev) or moved
    members = getattr(arrow_model, "members", None)
    if members is not None:
        for member in members:
            if set_arrow_model_device(member, target_dev, _evict_runners=False):
                moved = True
        meta_stacker = getattr(arrow_model, "meta_stacker", None)
        if isinstance(meta_stacker, torch.nn.Module):
            ensure_eval_fn = getattr(meta_stacker, "ensure_eval_on_device", None)
            if target_dev.type != "cpu" and callable(ensure_eval_fn):
                tensors = (*meta_stacker.parameters(), *meta_stacker.buffers())
                if tensors and not all(
                    _devices_match(t.device, target_dev) for t in tensors
                ):
                    ensure_eval_fn(target_dev)
                    moved = True
            elif _move_module_if_needed(meta_stacker, target_dev):
                moved = True
        return moved
    inner = getattr(arrow_model, "model", None)
    if isinstance(inner, torch.nn.Module):
        return _move_module_if_needed(inner, target_dev) or moved
    if (
        isinstance(arrow_model, tuple)
        and arrow_model
        and isinstance(arrow_model[0], torch.nn.Module)
    ):
        return _move_module_if_needed(arrow_model[0], target_dev) or moved
    return moved


def release_beat_this_cuda_cache() -> None:
    """Clear cached Beat This! bundles to free GPU VRAM after Phase-1."""
    for attr in ("load_cached_bundle", "_load_cached_bundle"):
        fn = getattr(beat_this_model, attr, None)
        if fn is not None and callable(getattr(fn, "cache_clear", None)):
            with contextlib.suppress(Exception):
                fn.cache_clear()


def release_hdemucs_cuda_cache() -> int:
    """Clear cached HDemucs stem-separation models to free GPU VRAM after Phase-1."""
    return int(stems48_mod.release_hdemucs_cache())


def resolve_stage2_batch_size(
    stage2_batch_size: int, device: Any, n_total_flat: int
) -> int:
    """Choose Stage-2 max batch size (``0`` = auto ``32``/``24``/``16`` on >=7.5 GiB CUDA)."""
    if int(stage2_batch_size) > 0:
        return max(1, int(stage2_batch_size))
    dev_obj = runtime.resolve_device(device) if isinstance(device, str) else device
    if (
        getattr(dev_obj, "type", None) == "cuda"
        and torch.cuda.is_available()
        and n_total_flat >= 17
    ):
        try:
            _free_b, total_bytes = torch.cuda.mem_get_info(dev_obj)
            if float(total_bytes) / float(1024**3) >= 7.5:
                return 32 if n_total_flat >= 25 else 24
        except RuntimeError:
            pass
    return 16


def _padded_batch_bucket(n_flat: int) -> int:
    """Mirror ``ensemble_prepare.resolve_warm_bucket_dims`` static batch padding."""
    if n_flat <= 16:
        return 16
    if n_flat <= 24:
        return 24
    if n_flat <= 32:
        return 32
    return ((n_flat + 15) // 16) * 16


def _estimate_bin_step_cost(cur_flat: int, max_onsets: int, bucket_len: int) -> float:
    """Estimate relative GPU decode step cost for one packed Stage-2 superbatch."""
    if cur_flat <= 0 or max_onsets <= 0:
        return 0.0
    bb = _padded_batch_bucket(cur_flat)
    b_factor = 1.0 + 0.45 * float(max(0, bb - 16)) / 16.0
    l_factor = 1.0 + 0.35 * float(max(0, int(bucket_len) - 1024)) / 1024.0
    return float(max_onsets) * b_factor * l_factor


def _coalesce_packable_bins(
    bins: list[list[Any]],
) -> list[list[Any]]:
    """Coalesce under-filled shorter bins into longer bins when serial step cost drops.

    Each entry is ``[bucket_len, bucket_cap, cur_flat, items]`` where each item is
    ``(song_flat, max_onsets, orig_idx, phase2_item)``.

    Pass 1 merges whole shorter bins into under-filled longer bins when total
    estimated step cost strictly drops. Pass 2 backfills remaining free slots
    within a longer bin's current padded ``batch_bucket`` using the longest items
    from shorter bins whenever removing them strictly lowers the shorter bin's
    estimated step cost (adding zero cost to the longer bin).
    """
    if len(bins) <= 1:
        return bins

    # Pass 1: whole-bin upward merge whenever total step cost strictly drops.
    changed = True
    while changed:
        changed = False
        best_gain = 0.0
        best_pair: tuple[int, int] | None = None
        for hi_i, hi in enumerate(bins):
            hi_len, hi_cap, hi_flat, hi_items = hi
            if hi_flat <= 0 or hi_flat >= hi_cap:
                continue
            hi_max = max(it[1] for it in hi_items)
            hi_cost = _estimate_bin_step_cost(hi_flat, hi_max, hi_len)
            for lo_i, lo in enumerate(bins):
                if lo_i == hi_i:
                    continue
                lo_len, _lo_cap, lo_flat, lo_items = lo
                if lo_flat <= 0 or lo_len >= hi_len:
                    continue
                merged_flat = hi_flat + lo_flat
                if merged_flat > hi_cap:
                    continue
                lo_max = max(it[1] for it in lo_items)
                cost_before = hi_cost + _estimate_bin_step_cost(lo_flat, lo_max, lo_len)
                cost_after = _estimate_bin_step_cost(
                    merged_flat, max(hi_max, lo_max), hi_len
                )
                gain = cost_before - cost_after
                if gain > best_gain:
                    best_gain = gain
                    best_pair = (hi_i, lo_i)
        if best_pair is not None:
            hi_i, lo_i = best_pair
            bins[hi_i][2] += bins[lo_i][2]
            bins[hi_i][3].extend(bins[lo_i][3])
            bins.pop(lo_i)
            changed = True

    # Pass 2: backfill free slots within a longer bin's current batch_bucket.
    by_len_desc = sorted(
        range(len(bins)), key=lambda i: (-int(bins[i][0]), -int(bins[i][2]))
    )
    for hi_i in by_len_desc:
        hi = bins[hi_i]
        hi_len, hi_cap, hi_flat, hi_items = hi
        if hi_flat <= 0:
            continue
        target_bb = min(hi_cap, _padded_batch_bucket(hi_flat))
        free_slots = target_bb - hi_flat
        if free_slots <= 0:
            continue
        hi_max = max(it[1] for it in hi_items)
        while free_slots > 0:
            best_move: tuple[float, int, int, int] | None = None
            for lo_i, lo in enumerate(bins):
                if lo_i == hi_i:
                    continue
                lo_len, _lo_cap, lo_flat, lo_items = lo
                if lo_flat <= 0 or lo_len >= hi_len:
                    continue
                lo_max = max(it[1] for it in lo_items)
                lo_cost_before = _estimate_bin_step_cost(lo_flat, lo_max, lo_len)
                for item_i, (s_flat, s_max, _orig_i, _p2) in enumerate(lo_items):
                    if s_flat > free_slots or s_max > hi_max:
                        continue
                    rem_flat = lo_flat - s_flat
                    if rem_flat == 0:
                        lo_cost_after = 0.0
                    else:
                        rem_max = max(
                            it[1] for j, it in enumerate(lo_items) if j != item_i
                        )
                        lo_cost_after = _estimate_bin_step_cost(
                            rem_flat, rem_max, lo_len
                        )
                    gain = lo_cost_before - lo_cost_after
                    if gain > 0.0 and (
                        best_move is None
                        or (gain, s_max) > (best_move[0], best_move[1])
                    ):
                        best_move = (gain, s_max, lo_i, item_i)
            if best_move is None:
                break
            _, _, lo_i, item_i = best_move
            moved = bins[lo_i][3].pop(item_i)
            bins[lo_i][2] -= moved[0]
            hi[2] += moved[0]
            hi[3].append(moved)
            free_slots -= moved[0]

    return [b for b in bins if b[2] > 0]


def _coalesce_oversize_groups(
    oversize_groups: list[tuple[int, int, int, int, list[types.Phase2Item]]],
) -> list[tuple[int, int, int, int, list[types.Phase2Item]]]:
    """Pair adjacent remainder-bearing oversize songs sharing ``(bucket_len, bucket_cap)``.

    Only merges two songs when both have ``song_flat % bucket_cap != 0`` and
    merging strictly reduces the total number of ``bucket_cap`` chunk passes
    (e.g. ``80 + 80 = 160 = 5 * 32`` instead of ``3 + 3 = 6`` passes with two
    half-empty ``B=16`` chunks). Keeps peak VRAM identical (``batch_cap``
    unchanged) and caps pairs at 2 songs so preloaded audio RAM stays bounded.
    """
    if len(oversize_groups) <= 1:
        return oversize_groups
    by_key: dict[
        tuple[int, int], list[tuple[int, int, int, int, list[types.Phase2Item]]]
    ] = collections.defaultdict(list)
    for entry in oversize_groups:
        by_key[(entry[0], entry[1])].append(entry)
    merged_all: list[tuple[int, int, int, int, list[types.Phase2Item]]] = []
    for (bl, cap), entries in by_key.items():
        if cap <= 0 or len(entries) <= 1:
            merged_all.extend(entries)
            continue
        exact_entries: list[tuple[int, int, int, int, list[types.Phase2Item]]] = []
        rem_entries: list[tuple[int, int, int, int, list[types.Phase2Item]]] = []
        for entry in entries:
            if entry[2] % cap == 0:
                exact_entries.append(entry)
            else:
                rem_entries.append(entry)
        rem_entries.sort(key=lambda e: (e[3], e[2]))
        paired: list[tuple[int, int, int, int, list[types.Phase2Item]]] = []
        idx = 0
        while idx < len(rem_entries):
            cur = rem_entries[idx]
            if idx + 1 < len(rem_entries):
                nxt = rem_entries[idx + 1]
                cur_chunks = (cur[2] + cap - 1) // cap
                nxt_chunks = (nxt[2] + cap - 1) // cap
                comb_flat = cur[2] + nxt[2]
                comb_chunks = (comb_flat + cap - 1) // cap
                if comb_chunks < cur_chunks + nxt_chunks:
                    paired.append(
                        (
                            bl,
                            cap,
                            comb_flat,
                            max(cur[3], nxt[3]),
                            [*cur[4], *nxt[4]],
                        )
                    )
                    idx += 2
                    continue
            paired.append(cur)
            idx += 1
        out_bucket = [*exact_entries, *paired]
        out_bucket.sort(key=lambda e: (e[3], -e[2]))
        merged_all.extend(out_bucket)
    return merged_all


def _maybe_order_for_warm_graph_reuse(
    groups: list[tuple[int, int, int, int, list[types.Phase2Item]]],
    *,
    has_oversize: bool,
) -> list[tuple[int, int, int, int, list[types.Phase2Item]]]:
    """Order small non-Inductor multi-bucket runs descending so shorter bins reuse one warm graph.

    Each entry is ``(bucket_len, bucket_cap, cur_flat, max_onsets, items)``.
    Large runs (``> 4`` superbatches) or runs with Inductor-scale buckets keep
    ascending order so dense ``L=1024`` batches stay compiled at minimal ``L``.
    """
    if has_oversize or not (2 <= len(groups) <= 4):
        return groups
    distinct_lens = {g[0] for g in groups}
    if len(distinct_lens) < 2:
        return groups
    max_len = max(distinct_lens)
    if max_len > 3072:
        return groups
    # Skip descending reuse if any bucket would trigger TorchInductor on its own.
    steps_by_len: collections.Counter[int] = collections.Counter()
    for bl, cap, flat, max_n, _items in groups:
        n_subbatches = max(1, (int(flat) + max(1, int(cap)) - 1) // max(1, int(cap)))
        steps_by_len[bl] += max_n * n_subbatches
    if any(st >= DEFAULT_INDUCTOR_MIN_TOTAL_STEPS for st in steps_by_len.values()):
        return groups
    max_len_bb = max(_padded_batch_bucket(g[2]) for g in groups if g[0] == max_len)
    if all(g[2] <= max_len_bb for g in groups):
        return sorted(groups, key=lambda g: (-g[0], -g[2], -g[3]))
    return groups


def _order_bucket_lens_with_oversize(
    all_lens: list[int],
    pack_groups: collections.abc.Sequence[
        tuple[int, int, int, int, list[types.Phase2Item]]
    ],
    ov_by_len: collections.abc.Mapping[
        int,
        collections.abc.Sequence[tuple[int, int, int, int, list[types.Phase2Item]]],
    ],
) -> list[int]:
    """Return bucket lengths ordered descending when a small non-Inductor run can reuse one graph."""
    n_total = len(pack_groups) + sum(len(v) for v in ov_by_len.values())
    if not (2 <= n_total <= 4) or len(all_lens) < 2:
        return all_lens
    max_len = max(all_lens)
    if max_len > 3072:
        return all_lens
    steps_by_len: collections.Counter[int] = collections.Counter()
    max_bb_by_len: dict[int, int] = {}
    max_chunk_b_other = 0
    for bl, cap, flat, max_n, _items in (
        *pack_groups,
        *(entry for entries in ov_by_len.values() for entry in entries),
    ):
        eff_cap = max(1, int(cap))
        n_subbatches = max(1, (int(flat) + eff_cap - 1) // eff_cap)
        steps_by_len[bl] += int(max_n) * n_subbatches
        chunk_b = min(eff_cap, int(flat))
        bb = _padded_batch_bucket(chunk_b)
        prev_bb = max_bb_by_len.get(bl, 0)
        if bb > prev_bb:
            max_bb_by_len[bl] = bb
        if bl != max_len and chunk_b > max_chunk_b_other:
            max_chunk_b_other = chunk_b
    if any(st >= DEFAULT_INDUCTOR_MIN_TOTAL_STEPS for st in steps_by_len.values()):
        return all_lens
    if max_chunk_b_other <= max_bb_by_len.get(max_len, 0):
        return sorted(all_lens, reverse=True)
    return all_lens


def group_phase2_superbatches(
    sorted_phase2: collections.abc.Sequence[types.Phase2Item],
    *,
    modes: collections.abc.Sequence[str],
    n_seeds: int,
    stage2_batch_size: int,
    device: Any,
    n_variants: int = 1,
) -> list[tuple[int, int, list[types.Phase2Item]]]:
    """Pack songs into tight Stage-2 super-batches with cross-bucket coalescing."""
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

    all_packable_bins: list[list[Any]] = []
    oversize_groups: list[tuple[int, int, int, int, list[types.Phase2Item]]] = []
    for bucket_len, bucket_cap in sorted(by_bucket.keys()):
        entries = by_bucket[(bucket_len, bucket_cap)]
        oversize: list[tuple[int, int, int, types.Phase2Item]] = []
        packable: list[tuple[int, int, int, types.Phase2Item]] = []
        for orig_idx, max_onsets, item in entries:
            song_flat = len(item[0].charts) * len(modes) * n_seeds * eff_variants
            if song_flat == 0 or song_flat > bucket_cap:
                oversize.append((song_flat, max_onsets, orig_idx, item))
            else:
                packable.append((song_flat, orig_idx, max_onsets, item))

        packable.sort(key=lambda t: (-t[0], t[2], t[1]))
        bins: list[tuple[int, list[tuple[int, int, int, types.Phase2Item]]]] = []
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
                bin_items.append((song_flat, max_onsets, orig_idx, item))
                bins[best_bin_idx] = (prev_flat + song_flat, bin_items)
            else:
                bins.append((song_flat, [(song_flat, max_onsets, orig_idx, item)]))

        for cur_flat, bin_items in bins:
            all_packable_bins.append([bucket_len, bucket_cap, cur_flat, bin_items])
        for song_flat, max_onsets, _orig_idx, item in oversize:
            oversize_groups.append(
                (bucket_len, bucket_cap, song_flat, max_onsets, [item])
            )

    dev_obj = runtime.resolve_device(device) if isinstance(device, str) else device
    is_cuda = getattr(dev_obj, "type", None) == "cuda"
    coalesced_bins = (
        _coalesce_packable_bins(all_packable_bins) if is_cuda else all_packable_bins
    )

    pack_groups: list[tuple[int, int, int, int, list[types.Phase2Item]]] = []
    pack_min_onsets: dict[int, int] = {}
    for bucket_len, bucket_cap, cur_flat, bin_items in coalesced_bins:
        bin_items.sort(key=lambda t: (t[1], t[2]))
        max_n = bin_items[-1][1]
        entry = (bucket_len, bucket_cap, cur_flat, max_n, [t[3] for t in bin_items])
        pack_groups.append(entry)
        pack_min_onsets[id(entry)] = bin_items[0][1]

    pack_groups.sort(
        key=lambda g: (
            g[0],
            -g[2],
            pack_min_onsets[id(g)],
        )
    )
    if is_cuda:
        oversize_groups = _coalesce_oversize_groups(oversize_groups)
        pack_groups = _maybe_order_for_warm_graph_reuse(
            pack_groups, has_oversize=bool(oversize_groups)
        )

    if not oversize_groups:
        return [(g[0], g[1], g[4]) for g in pack_groups]

    # On CUDA, emit oversize groups (chunked at bucket_cap) before smaller packed
    # groups within the same bucket_len so pack_groups reuse the warm (cap, L) graph
    # instead of capturing (24, L) -> evicting -> recompiling/capturing (32, L).
    combined: list[tuple[int, int, list[types.Phase2Item]]] = []
    ov_by_len: dict[int, list[tuple[int, int, int, int, list[types.Phase2Item]]]] = (
        collections.defaultdict(list)
    )
    for ov_entry in oversize_groups:
        ov_by_len[ov_entry[0]].append(ov_entry)
    all_lens = sorted({g[0] for g in pack_groups} | set(ov_by_len.keys()))
    if is_cuda:
        all_lens = _order_bucket_lens_with_oversize(all_lens, pack_groups, ov_by_len)
    emitted_ov: set[int] = set()
    for bl in all_lens:
        if is_cuda and bl in ov_by_len and bl not in emitted_ov:
            for ov_bl, ov_cap, _ov_flat, _ov_max, ov_items in ov_by_len[bl]:
                combined.append((ov_bl, ov_cap, ov_items))
            emitted_ov.add(bl)
        for g in pack_groups:
            if g[0] == bl:
                combined.append((g[0], g[1], g[4]))
        if (not is_cuda) and bl in ov_by_len and bl not in emitted_ov:
            for ov_bl, ov_cap, _ov_flat, _ov_max, ov_items in ov_by_len[bl]:
                combined.append((ov_bl, ov_cap, ov_items))
            emitted_ov.add(bl)
    return combined


def resolve_arrow_ensemble_size(arrow_model: Any) -> int:
    """Return number of Stage-2 ensemble members wrapped by ``arrow_model``."""
    members = getattr(arrow_model, "members", None)
    if members is None:
        return 1
    try:
        return max(1, len(members))
    except TypeError:
        return 1


def compute_bucket_step_totals(
    superbatches: collections.abc.Sequence[
        tuple[int, int, collections.abc.Sequence[types.Phase2Item]]
    ],
    *,
    modes: collections.abc.Sequence[str],
    per_chart_repeats: int,
) -> tuple[collections.Counter[int], collections.Counter[int]]:
    """Return ``(bucket_counts, bucket_total_steps)`` for packed super-batches."""
    bucket_counts: collections.Counter[int] = collections.Counter()
    bucket_total_steps: collections.Counter[int] = collections.Counter()
    repeats = max(1, int(per_chart_repeats))
    n_modes = max(1, len(modes))
    for bucket_len, batch_cap, sb_items in superbatches:
        bucket_counts[bucket_len] += 1
        n_flat = sum(len(s.charts) * n_modes * repeats for s, _g, _o in sb_items)
        max_steps = max(
            (
                int(arr.size)
                for _s, _g, onsets in sb_items
                for m in modes
                for arr in onsets[m]
            ),
            default=0,
        )
        n_subbatches = max(
            1, (n_flat + max(1, int(batch_cap)) - 1) // max(1, int(batch_cap))
        )
        bucket_total_steps[bucket_len] += max_steps * n_subbatches
    return bucket_counts, bucket_total_steps


def should_compile_step_inductor(
    bucket_len: int,
    bucket_count: int,
    *,
    override: bool | None = None,
    min_bucket_count: int = 4,
    long_seq_bucket_len: int = 2048,
    ensemble_size: int = 1,
    total_steps: int | None = None,
    min_total_steps: int = DEFAULT_INDUCTOR_MIN_TOTAL_STEPS,
) -> bool:
    """Decide whether to TorchInductor-compile the fused CUDAGraph step runner.

    Compilation pays a one-time overhead proportional to ``ensemble_size``
    (``~22-35s`` for a 10-model ensemble) and only breaks even when amortized
    across ``total_steps >= min_total_steps`` (default ``4096``), or ``>= 2``
    long-sequence buckets ``>= long_seq_bucket_len``. When ``total_steps`` is
    unknown, falls back to ``bucket_count >= min_bucket_count``.

    Args:
        bucket_len: Static padded sequence length of this bucket.
        bucket_count: Number of super-batches sharing ``bucket_len``.
        override: Explicit user override (``None`` uses break-even heuristics).
        min_bucket_count: Minimum super-batches to compile without step counts.
        long_seq_bucket_len: Long-sequence threshold for ``>= 2`` super-batches.
        ensemble_size: Reserved for future per-member compile heuristics.
        total_steps: Estimated total decode step iterations across ``bucket_len``.
        min_total_steps: Minimum total decode steps required for break-even.

    Returns:
        True when TorchInductor compilation is expected to break even.
    """
    _ = ensemble_size
    if override is not None:
        return bool(override)
    eff_min_buckets = max(1, int(min_bucket_count))
    eff_long_seq = int(long_seq_bucket_len)
    eff_min_steps = max(0, int(min_total_steps))

    if total_steps is not None:
        steps_i = int(total_steps)
        if (
            eff_long_seq > 0
            and int(bucket_len) >= eff_long_seq
            and int(bucket_count) >= 2
            and steps_i >= max(DEFAULT_INDUCTOR_LONG_SEQ_MIN_STEPS, eff_long_seq)
        ):
            return True
        if eff_min_steps > 0:
            return steps_i >= eff_min_steps
        return int(bucket_count) >= eff_min_buckets

    if int(bucket_count) >= eff_min_buckets:
        return True
    return (
        eff_long_seq > 0 and int(bucket_len) >= eff_long_seq and int(bucket_count) >= 2
    )


__all__ = [
    "DEFAULT_INDUCTOR_LONG_SEQ_MIN_STEPS",
    "DEFAULT_INDUCTOR_MIN_TOTAL_STEPS",
    "compute_bucket_step_totals",
    "group_phase2_superbatches",
    "release_beat_this_cuda_cache",
    "release_hdemucs_cuda_cache",
    "resolve_arrow_ensemble_size",
    "resolve_stage2_batch_size",
    "set_arrow_model_device",
    "set_onset_model_device",
    "should_compile_step_inductor",
    "song_stage2_sort_key",
]
