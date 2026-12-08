"""Stage-2 superbatch packing, device offloading, and Inductor break-even gating."""

from __future__ import annotations

import collections
import collections.abc
import contextlib
from typing import Any

import numpy as np
import torch

from stepcovnet import beat_this_model, runtime
from stepcovnet.e2e_eval import types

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

    Compilation pays a one-time ``~25-35s`` overhead per bucket and only breaks
    even when amortized across enough autoregressive member-steps. For
    single-model runs, break-even requires ``total_steps >= min_total_steps``
    (default ``4096``); for multi-model ensembles, ``effective_steps =
    total_steps * min(max(ensemble_size, 1), 4)`` is compared against
    ``2 * min_total_steps`` (default ``8192``) alongside ``bucket_count >= 2``
    (or ``total_steps >= min_total_steps``), or ``>= 2`` long-sequence buckets
    ``>= long_seq_bucket_len``. When ``total_steps`` is unknown, falls back to
    ``bucket_count >= min_bucket_count``.

    Args:
        bucket_len: Static padded sequence length of this bucket.
        bucket_count: Number of super-batches sharing ``bucket_len``.
        override: Explicit user override (``None`` uses break-even heuristics).
        min_bucket_count: Minimum super-batches to compile without step counts.
        long_seq_bucket_len: Long-sequence threshold for ``>= 2`` super-batches.
        ensemble_size: Number of ensemble members scaling step amortization.
        total_steps: Estimated total decode step iterations across ``bucket_len``.
        min_total_steps: Minimum total decode steps required for single-model break-even.

    Returns:
        True when TorchInductor compilation is expected to break even.
    """
    if override is not None:
        return bool(override)
    eff_min_buckets = max(1, int(min_bucket_count))
    eff_long_seq = int(long_seq_bucket_len)
    eff_min_steps = max(0, int(min_total_steps))
    eff_ens = max(1, int(ensemble_size))
    ens_scale = min(eff_ens, 4)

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
            if eff_ens > 1:
                return steps_i * ens_scale >= 2 * eff_min_steps and (
                    int(bucket_count) >= 2 or steps_i >= eff_min_steps
                )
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
    "resolve_arrow_ensemble_size",
    "resolve_stage2_batch_size",
    "set_arrow_model_device",
    "set_onset_model_device",
    "should_compile_step_inductor",
    "song_stage2_sort_key",
]
