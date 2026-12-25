"""Batch validation, bucket resolution, and state bundle for ensemble decoding."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch import nn

from stepcovnet.stacking import meta_stacker as meta_stacker_mod
from stepcovnet.stage2 import config, constants, datasets
from stepcovnet.stage2.evaluation import (
    ensemble_features,
    eval_common,
    sampling,
    static_runners,
)


@dataclasses.dataclass
class EnsembleBatchPrep:
    """Precomputed batch state and member preparation for autoregressive decoding."""

    chart_variants_per_chart: Sequence[Sequence[datasets.SelectionChart]]
    resolved_seeds: list[int]
    results: list[np.ndarray | None]
    real_n_total: int
    real_nonempty: list[int]
    nonempty_orig: list[int]
    shortest_orig: int
    amp_dtype: torch.dtype | None
    act_dtype: torch.dtype
    max_n: int
    b_raw: int
    batch_bucket: int
    bucket_len: int
    b_cnt: int
    real_b_cnt: int
    member_prepared: list[dict[str, Any]]
    all_use_fast_step: bool
    aux_groups: list[dict[str, Any]]
    v3_groups: list[dict[str, Any]]
    member_aux_gidx: list[int]
    member_v3_gidx: list[int | None]
    aux_dims_by_grp: tuple[int, ...]
    v3_specs_by_grp: tuple[tuple[int, int], ...]
    need_any_rec: bool
    need_any_foot: bool
    ref_charts: list[datasets.SelectionChart]
    n_steps_arr: np.ndarray
    db_prev_pad: np.ndarray
    db_next_pad: np.ndarray
    beats_pad: np.ndarray
    times_pad: np.ndarray
    diff_onehot: np.ndarray
    db_prev_norm_pad: np.ndarray
    db_next_norm_pad: np.ndarray
    n_steps_denom: np.ndarray
    n_steps_gt1: np.ndarray
    cpu_tail_np: np.ndarray
    bar_phase_pad: np.ndarray
    generated_codes_pad: np.ndarray
    consec_du_pad: np.ndarray
    s1_aux_pad: np.ndarray | None = None
    weight_int8: bool = False
    compile_step: bool = False
    compile_step_inductor: bool = False


def resolve_batch_bucket_size(batch_size: int) -> int:
    """Return the static CUDA Graph batch bucket size for ``batch_size``."""
    b = max(1, int(batch_size))
    if b <= 16:
        return 16
    if b <= 24:
        return 24
    if b <= 32:
        return 32
    return ((b + 15) // 16) * 16


def plan_bucket_aligned_chunks(
    lengths: Sequence[int],
    max_chunk_size: int,
    *,
    chunk_overhead: int = 32,
) -> list[tuple[int, int]]:
    """Partition contiguous chart lengths into bucket-aligned ``(start, end)`` chunks.

    Minimizes total padded step-rows ``sum((max_len + chunk_overhead) * bucket(size))``
    under :func:`resolve_batch_bucket_size` (with fewer chunks breaking ties),
    eliminating half-empty tail buckets such as ``32 + 8`` in favor of ``24 + 16``.

    Args:
        lengths: Step counts for each chart in chunking order.
        max_chunk_size: Maximum charts allowed in one chunk.
        chunk_overhead: Per-chunk fixed launch/sync overhead in step-row units.

    Returns:
        Contiguous half-open ``(start, end)`` index ranges covering ``lengths``.
    """
    n = len(lengths)
    if n == 0:
        return []
    eff_max = max(1, int(max_chunk_size))
    if n <= min(16, eff_max):
        return [(0, n)]
    overhead = max(0, int(chunk_overhead))
    lens = [max(0, int(v)) for v in lengths]

    # dp[i] = (min_cost, min_chunks, prev_start) for prefix lengths[:i].
    # Autoregressive GPU decoding is weight-bandwidth + launch-bound at B <= 32,
    # so per-step wall time scales roughly as (32 + batch_bucket) rather than
    # linearly in batch_bucket (preventing over-splitting into extra serial passes).
    inf_state = (10**18, n + 1, 0)
    dp: list[tuple[int, int, int]] = [inf_state] * (n + 1)
    dp[0] = (0, 0, 0)
    for end in range(1, n + 1):
        max_len = 0
        best = inf_state
        lo = max(0, end - eff_max)
        for start in range(end - 1, lo - 1, -1):
            cur_len = lens[start]
            if cur_len > max_len:
                max_len = cur_len
            prev_cost, prev_cnt, _ = dp[start]
            bucket = resolve_batch_bucket_size(end - start)
            cand_cost = prev_cost + (max_len + overhead) * (32 + bucket)
            cand_cnt = prev_cnt + 1
            if cand_cost < best[0] or (cand_cost == best[0] and cand_cnt < best[1]):
                best = (cand_cost, cand_cnt, start)
        dp[end] = best

    ranges: list[tuple[int, int]] = []
    pos = n
    while pos > 0:
        prev = dp[pos][2]
        ranges.append((prev, pos))
        pos = prev
    ranges.reverse()
    return ranges


def resolve_warm_bucket_dims(
    loaded_models: Sequence[tuple[nn.Module, config.SelectionExperimentConfig]],
    *,
    b_raw: int,
    max_n: int,
    compile_step: bool,
    compile_step_inductor: bool,
    device: torch.device,
    weight_int8: bool = False,
) -> tuple[int, int]:
    """Resolve static ``(batch_bucket, bucket_len)`` reusing warm CUDA Graph buckets."""
    batch_bucket = resolve_batch_bucket_size(b_raw)
    bucket_len = 1024 if max_n <= 1024 else ((max_n + 511) // 512) * 512
    if not (compile_step and device.type == "cuda"):
        return batch_bucket, bucket_len

    max_warm_len = max(3072, 2 * bucket_len)
    max_warm_b = max(32, 2 * batch_bucket)
    model_ids_t = tuple(id(m) for m, _ in loaded_models)
    fused_warm = [
        (int(k[1]), int(k[0]))
        for k in static_runners.FUSED_ENSEMBLE_RUNNER_CACHE
        if b_raw <= int(k[0]) <= max_warm_b
        and max_n <= int(k[1]) <= max_warm_len
        and k[2] == model_ids_t
        and len(k) >= 12
        and bool(k[11]) == bool(compile_step_inductor)
        and (len(k) < 13 or bool(k[12]) == bool(weight_int8))
    ]
    if fused_warm:
        w_len, w_b = min(fused_warm)
        return w_b, w_len

    first_cache = static_runners.STATIC_STEP_RUNNER_CACHE.get(loaded_models[0][0])
    if first_cache:
        warm_candidates = [
            (int(k[1]), int(k[0]))
            for k in first_cache
            if b_raw <= int(k[0]) <= max_warm_b and max_n <= int(k[1]) <= max_warm_len
        ]
        if warm_candidates:
            warm_len, warm_b = min(warm_candidates)
            if all(
                (not (m_cache := static_runners.STATIC_STEP_RUNNER_CACHE.get(mdl_chk)))
                or any(int(k[0]) == warm_b and int(k[1]) == warm_len for k in m_cache)
                for mdl_chk, _ in loaded_models
            ):
                return warm_b, warm_len
    return batch_bucket, bucket_len


def build_step_metadata_arrays(
    ref_charts: Sequence[datasets.SelectionChart],
    *,
    real_b_cnt: int,
    b_cnt: int,
    max_n: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Pre-extract padded timing, normalized delta-beats, and difficulty onehot arrays."""
    n_steps_arr = np.asarray(
        [ref_charts[b].n_steps if b < real_b_cnt else 0 for b in range(b_cnt)],
        dtype=np.int64,
    )
    db_prev_pad = np.zeros((b_cnt, max_n), dtype=np.float32)
    db_next_pad = np.zeros((b_cnt, max_n), dtype=np.float32)
    beats_pad = np.zeros((b_cnt, max_n), dtype=np.float64)
    times_pad = np.zeros((b_cnt, max_n), dtype=np.float64)
    diff_onehot = np.zeros((b_cnt, len(constants.DIFFICULTY_LABELS)), dtype=np.float32)
    for b in range(real_b_cnt):
        ch = ref_charts[b]
        ns = ch.n_steps
        db_prev_pad[b, :ns] = ch.delta_beat_prev
        db_next_pad[b, :ns] = ch.delta_beat_next
        beats_pad[b, :ns] = ch.beats
        times_pad[b, :ns] = ch.times_sec
        d_idx = meta_stacker_mod.difficulty_to_index(ch.difficulty)
        d_idx = min(max(d_idx, 0), len(constants.DIFFICULTY_LABELS) - 1)
        diff_onehot[b, d_idx] = 1.0
    inv_log1p_max_beats = 1.0 / float(meta_stacker_mod._LOG1P_MAX_BEATS)
    db_prev_norm_pad = (
        np.log1p(np.clip(db_prev_pad, 0.0, float(constants.MAX_DELTA_BEATS)))
        * inv_log1p_max_beats
    ).astype(np.float32)
    db_next_norm_pad = (
        np.log1p(np.clip(db_next_pad, 0.0, float(constants.MAX_DELTA_BEATS)))
        * inv_log1p_max_beats
    ).astype(np.float32)
    n_steps_real = n_steps_arr[:real_b_cnt]
    n_steps_denom = np.maximum(1, n_steps_real - 1).astype(np.float32)
    n_steps_gt1 = n_steps_real > 1
    cpu_tail_np = np.zeros(
        (b_cnt, 3 + constants.N_PANELS + len(constants.DIFFICULTY_LABELS)),
        dtype=np.float32,
    )
    cpu_tail_np[:, 3 + constants.N_PANELS :] = diff_onehot
    return (
        n_steps_arr,
        db_prev_pad,
        db_next_pad,
        beats_pad,
        times_pad,
        diff_onehot,
        db_prev_norm_pad,
        db_next_norm_pad,
        n_steps_denom,
        n_steps_gt1,
        cpu_tail_np,
    )


def prepare_ensemble_batch(
    loaded_models: Sequence[tuple[nn.Module, config.SelectionExperimentConfig]],
    chart_variants_per_chart: Sequence[Sequence[datasets.SelectionChart]],
    weights: Sequence[float],
    *,
    blend_mode: str,
    device: torch.device,
    seeds: Sequence[int] | None,
    seed: int,
    precision: str | None,
    cache_mode: str,
    meta_stacker: meta_stacker_mod.CausalEnsembleMetaStacker | None,
    compile_step: bool,
    compile_step_inductor: bool,
    weight_int8: bool = False,
) -> EnsembleBatchPrep | None:
    """Validate inputs, pad static CUDA buckets, and prepare features for decoding."""
    if blend_mode not in sampling.VALID_ENSEMBLE_BLEND_MODES:
        raise ValueError(
            f"blend_mode must be in {sampling.VALID_ENSEMBLE_BLEND_MODES}, got {blend_mode!r}"
        )
    m_cnt = len(loaded_models)
    if m_cnt == 0 or len(weights) != m_cnt:
        raise ValueError("loaded_models and weights must be non-empty of equal length")
    if meta_stacker is not None and meta_stacker.n_models != m_cnt:
        raise ValueError(
            f"meta_stacker expects {meta_stacker.n_models} models, got {m_cnt}"
        )
    n_total = len(chart_variants_per_chart)
    if n_total == 0:
        return None
    for cv in chart_variants_per_chart:
        if len(cv) != m_cnt:
            raise ValueError(
                f"Expected {m_cnt} chart variants per chart, got {len(cv)}"
            )
    resolved_seeds = (
        [int(s) for s in seeds]
        if seeds is not None
        else [int(seed) + i for i in range(n_total)]
    )
    if len(resolved_seeds) != n_total:
        raise ValueError(
            f"seeds length ({len(resolved_seeds)}) must match charts ({n_total})"
        )

    results: list[np.ndarray | None] = [None] * n_total
    nonempty_orig: list[int] = []
    for idx, variants in enumerate(chart_variants_per_chart):
        if variants[0].n_steps <= 0:
            results[idx] = np.zeros(0, dtype=np.int64)
        else:
            nonempty_orig.append(idx)
    if not nonempty_orig:
        return None

    real_n_total = n_total
    real_nonempty = list(nonempty_orig)
    shortest_orig = real_nonempty[0]
    amp_dtype = eval_common.resolve_facade_hook(
        "_resolve_eval_amp_dtype", eval_common.resolve_eval_amp_dtype
    )(device, precision)
    act_dtype = amp_dtype if amp_dtype is not None else torch.float32
    max_n = max(chart_variants_per_chart[i][0].n_steps for i in real_nonempty)
    b_raw = len(real_nonempty)
    batch_bucket, bucket_len = resolve_warm_bucket_dims(
        loaded_models,
        b_raw=b_raw,
        max_n=max_n,
        compile_step=compile_step,
        compile_step_inductor=compile_step_inductor,
        device=device,
        weight_int8=weight_int8,
    )
    if compile_step and device.type == "cuda" and b_raw < batch_bucket:
        shortest_orig = min(
            real_nonempty,
            key=lambda idx: chart_variants_per_chart[idx][0].n_steps,
        )
        pad_cnt = batch_bucket - b_raw
        chart_variants_per_chart = [
            *chart_variants_per_chart,
            *([chart_variants_per_chart[shortest_orig]] * pad_cnt),
        ]
        resolved_seeds = [*resolved_seeds, *([0] * pad_cnt)]
        nonempty_orig = [
            *nonempty_orig,
            *range(real_n_total, real_n_total + pad_cnt),
        ]
        results.extend([None] * pad_cnt)

    b_cnt = len(nonempty_orig)
    member_prepared, aux_base_cache, all_use_fast_step = (
        ensemble_features.build_member_prepared(
            loaded_models,
            chart_variants_per_chart,
            real_nonempty=real_nonempty,
            nonempty_orig=nonempty_orig,
            real_n_total=real_n_total,
            shortest_orig=shortest_orig,
            cache_mode=cache_mode,
        )
    )
    (
        aux_groups,
        v3_groups,
        member_aux_gidx,
        member_v3_gidx,
        need_any_rec,
        need_any_foot,
    ) = ensemble_features.build_member_feature_groups(member_prepared, aux_base_cache)
    aux_dims_by_grp = tuple(int(g["aux_step_np"].shape[-1]) for g in aux_groups)
    v3_specs_by_grp = tuple(
        (int(g["cf_np"].shape[2]), int(g["cf_np"].shape[3])) for g in v3_groups
    )

    ref_charts = [chart_variants_per_chart[i][0] for i in nonempty_orig]
    real_b_cnt = len(real_nonempty)
    (
        n_steps_arr,
        db_prev_pad,
        db_next_pad,
        beats_pad,
        times_pad,
        diff_onehot,
        db_prev_norm_pad,
        db_next_norm_pad,
        n_steps_denom,
        n_steps_gt1,
        cpu_tail_np,
    ) = build_step_metadata_arrays(
        ref_charts, real_b_cnt=real_b_cnt, b_cnt=b_cnt, max_n=max_n
    )
    s1_aux_pad: np.ndarray | None = None
    aux_mode = (
        str(getattr(meta_stacker, "stage1_aux_mode", "none"))
        if meta_stacker is not None
        else "none"
    )
    if aux_mode != "none":
        aux_in_dim = meta_stacker_mod.stage1_aux_input_dim(aux_mode)
        s1_aux_pad = np.zeros((b_cnt, max_n, aux_in_dim), dtype=np.float32)
        for b in range(real_b_cnt):
            ch = ref_charts[b]
            ns = int(ch.n_steps)
            if aux_mode == "stage2a":
                post = getattr(ch, "stage2a_posteriors", None)
                if post is None:
                    raise ValueError(
                        "MetaStacker with stage1_aux_mode='stage2a' requires "
                        "chart.stage2a_posteriors (pass selection_kind_planner_path)."
                    )
                s1_aux_pad[b, :ns] = meta_stacker_mod.sanitize_stage1_aux_array(
                    post, expected_leading=(ns,), mode="stage2a"
                )
            else:
                raw_aux = np.zeros((ns, aux_in_dim), dtype=np.float32)
                if ch.s1_jump_probs is not None:
                    raw_aux[:, 0] = np.asarray(ch.s1_jump_probs, dtype=np.float32)[:ns]
                if ch.s1_hold_start_probs is not None:
                    raw_aux[:, 1] = np.asarray(
                        ch.s1_hold_start_probs, dtype=np.float32
                    )[:ns]
                if ch.s1_hold_end_probs is not None:
                    raw_aux[:, 2] = np.asarray(ch.s1_hold_end_probs, dtype=np.float32)[
                        :ns
                    ]
                s1_aux_pad[b, :ns] = meta_stacker_mod.sanitize_stage1_aux_array(
                    raw_aux, expected_leading=(ns,), mode=aux_mode
                )
        base_tail_dim = int(cpu_tail_np.shape[1])
        wide_tail = np.zeros((b_cnt, base_tail_dim + aux_in_dim), dtype=np.float32)
        wide_tail[:, :base_tail_dim] = cpu_tail_np
        cpu_tail_np = wide_tail
    bar_phase_pad = np.mod(beats_pad[:real_b_cnt], 4.0)
    generated_codes_pad = np.full((real_b_cnt, max_n), -1, dtype=np.int64)
    consec_du_pad = np.zeros((real_b_cnt, max_n + 1), dtype=np.int64)
    return EnsembleBatchPrep(
        chart_variants_per_chart=chart_variants_per_chart,
        resolved_seeds=resolved_seeds,
        results=results,
        real_n_total=real_n_total,
        real_nonempty=real_nonempty,
        nonempty_orig=nonempty_orig,
        shortest_orig=shortest_orig,
        amp_dtype=amp_dtype,
        act_dtype=act_dtype,
        max_n=max_n,
        b_raw=b_raw,
        batch_bucket=batch_bucket,
        bucket_len=bucket_len,
        b_cnt=b_cnt,
        real_b_cnt=real_b_cnt,
        member_prepared=member_prepared,
        all_use_fast_step=all_use_fast_step,
        aux_groups=aux_groups,
        v3_groups=v3_groups,
        member_aux_gidx=member_aux_gidx,
        member_v3_gidx=member_v3_gidx,
        aux_dims_by_grp=aux_dims_by_grp,
        v3_specs_by_grp=v3_specs_by_grp,
        need_any_rec=need_any_rec,
        need_any_foot=need_any_foot,
        ref_charts=ref_charts,
        n_steps_arr=n_steps_arr,
        db_prev_pad=db_prev_pad,
        db_next_pad=db_next_pad,
        beats_pad=beats_pad,
        times_pad=times_pad,
        diff_onehot=diff_onehot,
        db_prev_norm_pad=db_prev_norm_pad,
        db_next_norm_pad=db_next_norm_pad,
        n_steps_denom=n_steps_denom,
        n_steps_gt1=n_steps_gt1,
        cpu_tail_np=cpu_tail_np,
        bar_phase_pad=bar_phase_pad,
        generated_codes_pad=generated_codes_pad,
        consec_du_pad=consec_du_pad,
        s1_aux_pad=s1_aux_pad,
        weight_int8=bool(weight_int8),
        compile_step=bool(compile_step),
        compile_step_inductor=bool(compile_step_inductor),
    )


__all__ = [
    "EnsembleBatchPrep",
    "build_step_metadata_arrays",
    "prepare_ensemble_batch",
    "resolve_warm_bucket_dims",
]
