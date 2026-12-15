"""Shared DDCL future-rhythm, history-context, and chart-audio preparation helpers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from stepcovnet.stage2 import config, constants
from stepcovnet.stage2.datasets import audio, aux_features
from stepcovnet.stage2.datasets import chart as chart_mod


def _fill_ddcl_future_rhythm(
    chart: chart_mod.SelectionChart,
    idx_arr: np.ndarray,
    k_steps: int,
    out: np.ndarray,
    *,
    tempo_octave_scale: float = 1.0,
) -> None:
    """Fill ``out`` ``(M, K, 3)`` with reversed future rhythm scalars for ``idx_arr``."""
    m = int(idx_arr.shape[0])
    if m == 0:
        return
    n = chart.n_steps
    sc = float(tempo_octave_scale)
    if sc != 1.0:
        dprev = np.clip(
            chart.delta_beat_prev.astype(np.float32, copy=False) * sc,
            0.0,
            constants.MAX_DELTA_BEATS,
        )
        dnext = np.clip(
            chart.delta_beat_next.astype(np.float32, copy=False) * sc,
            0.0,
            constants.MAX_DELTA_BEATS,
        )
        bphase = np.mod(chart.beats.astype(np.float64) * sc, 1.0).astype(np.float32)
    else:
        dprev = chart.delta_beat_prev
        dnext = chart.delta_beat_next
        bphase = chart.beat_phase
    if m == 1:
        t = int(idx_arr[0])
        f_end = min(n - 1, t + k_steps - 1)
        f_len = f_end - t + 1
        dst_start = k_steps - f_len
        if dst_start > 0:
            out[0, :dst_start] = 0.0
        if f_len > 0:
            sl = slice(t, f_end + 1)
            out[0, dst_start:, 0] = dprev[sl][::-1]
            out[0, dst_start:, 1] = dnext[sl][::-1]
            out[0, dst_start:, 2] = bphase[sl][::-1]
        return

    all_rhythm = np.stack(
        [dprev, dnext, bphase],
        axis=-1,
    ).astype(np.float32, copy=False)
    f_offsets = np.arange(k_steps - 1, -1, -1, dtype=np.int64)[np.newaxis, :]
    f_grid = idx_arr[:, np.newaxis] + f_offsets
    if int(idx_arr.min()) >= 0 and int(idx_arr.max()) + k_steps - 1 < n:
        np.take(all_rhythm, f_grid, axis=0, out=out)
    else:
        f_valid = (f_grid >= 0) & (f_grid < n)
        f_clipped = np.clip(f_grid, 0, max(0, n - 1))
        np.take(all_rhythm, f_clipped, axis=0, out=out)
        if not np.all(f_valid):
            out[~f_valid] = 0.0


def build_ddcl_future_rhythm(
    chart: chart_mod.SelectionChart,
    step_indices: np.ndarray,
    k_steps: int,
) -> np.ndarray:
    """Build ``(M, K, 3)`` future placement-known rhythm scalars for DDCL.

    For each target step ``t`` in ``step_indices``, populates ``K`` steps
    ``[t + K - 1 .. t]`` (reverse order so index ``-1`` aligns with step ``t``,
    matching ``future_audio``) with ``[delta_beat_prev, delta_beat_next,
    beat_phase]`` and zero-padding past the chart end.

    Args:
        chart: Source chart.
        step_indices: 1D array of target step positions ``t`` in ``[0, N)``.
        k_steps: Number of future lookahead steps ``K``.

    Returns:
        Float32 array of shape ``(len(step_indices), k_steps, 3)``.
    """
    idx_arr = np.asarray(step_indices, dtype=np.int64).reshape(-1)
    m = int(idx_arr.shape[0])
    k = int(k_steps)
    out = np.empty((m, k, constants.DDCL_FUTURE_RHYTHM_DIM), dtype=np.float32)
    _fill_ddcl_future_rhythm(chart, idx_arr, k, out)
    return out


def _resolve_ddcl_v3_meta(
    dataset_config: config.SelectionDatasetConfig,
    include_motif_v3: bool | None,
    motif_v3_top_k: int | None,
) -> tuple[bool, int, int, int]:
    """Return ``(use_v3, eff_v3_k, cand_slots, cand_dim)`` for DDCL batches."""
    use_v3 = (
        bool(dataset_config.use_motif_input and dataset_config.motif_version >= 3)
        if include_motif_v3 is None
        else bool(include_motif_v3 and dataset_config.use_motif_input)
    )
    eff_v3_k = (
        int(motif_v3_top_k)
        if motif_v3_top_k is not None
        else int(dataset_config.motif_top_k or constants.DEFAULT_MOTIF_V3_TOP_K)
    )
    cand_slots = (
        eff_v3_k
        + (
            constants.MOTIF_V3_PREV_CONT_SLOTS
            if dataset_config.use_motif_v3_prev_cont
            else 0
        )
        if use_v3
        else 0
    )
    cand_dim = (
        config.effective_motif_v3_cand_dim(dataset_config)
        if use_v3
        else constants.MOTIF_V3_CAND_DIM
    )
    return use_v3, eff_v3_k, cand_slots, cand_dim


def _sample_ddcl_grouped_indices(
    charts: Sequence[chart_mod.SelectionChart],
    batch_size: int,
    steps_per_chart: int,
    rng: np.random.Generator,
    chart_weights: np.ndarray | None,
) -> dict[int, list[int]]:
    """Sample target step anchors grouped by chart index."""
    bs = int(batch_size)
    k_per = max(1, int(steps_per_chart))
    grouped: dict[int, list[int]] = {}
    if k_per == 1:
        chart_ids = rng.choice(len(charts), size=bs, replace=True, p=chart_weights)
        for cid in chart_ids:
            cid_i = int(cid)
            t = int(rng.integers(0, charts[cid_i].n_steps))
            grouped.setdefault(cid_i, []).append(t)
        return grouped
    n_draws = (bs + k_per - 1) // k_per
    chart_ids = rng.choice(len(charts), size=n_draws, replace=True, p=chart_weights)
    rem = bs
    for cid in chart_ids:
        cid_i = int(cid)
        take = min(k_per, rem)
        steps_arr = rng.integers(0, charts[cid_i].n_steps, size=take)
        grouped.setdefault(cid_i, []).extend(int(s) for s in steps_arr)
        rem -= take
    return grouped


def _fill_ddcl_history_ctx(
    chart: chart_mod.SelectionChart,
    idx_arr: np.ndarray,
    dataset_config: config.SelectionDatasetConfig,
    prev_dst: np.ndarray,
    aux_dst: np.ndarray,
    *,
    mirror_mode: int,
    audio_corruption: str,
    corruption_seed: int,
    tempo_octave_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Populate ``(M, ctx)`` ``prev_dst`` and ``(M, ctx, aux_dim)`` ``aux_dst``."""
    m = int(idx_arr.shape[0])
    ctx = int(dataset_config.context_len)
    codes = chart.get_mirrored_arrow_codes(mirror_mode)
    chart_aux = aux_features.build_aux_features(
        chart,
        dataset_config,
        mirror_mode=mirror_mode,
        audio_corruption=audio_corruption,
        corruption_seed=corruption_seed,
    )
    if float(tempo_octave_scale) != 1.0:
        chart_aux = aux_features.apply_tempo_octave_to_aux(
            chart_aux, chart, dataset_config, scale=float(tempo_octave_scale)
        )
    if m == 0:
        return codes, chart_aux
    if m == 1:
        t = int(idx_arr[0])
        src_start = max(0, t - ctx + 1)
        length = t - src_start + 1
        dst_start = ctx - length
        if dst_start > 0:
            prev_dst[0, :dst_start] = constants.BLANK_TOKEN_ID
            aux_dst[0, :dst_start] = 0.0
        if src_start == 0:
            prev_dst[0, dst_start] = constants.START_TOKEN_ID
            if length > 1:
                prev_dst[0, dst_start + 1 :] = codes[0:t]
        else:
            prev_dst[0, dst_start:] = codes[src_start - 1 : t]
        aux_dst[0, dst_start:] = chart_aux[src_start : t + 1]
    else:
        prev_seq = chart.get_mirrored_prev_tokens(mirror_mode)
        h_offsets = np.arange(-ctx + 1, 1, dtype=np.int64)[np.newaxis, :]
        h_grid = idx_arr[:, np.newaxis] + h_offsets
        if int(idx_arr.min()) >= ctx - 1:
            np.take(prev_seq, h_grid, axis=0, out=prev_dst)
            np.take(chart_aux, h_grid, axis=0, out=aux_dst)
        else:
            h_valid = h_grid >= 0
            h_clipped = np.maximum(h_grid, 0)
            np.take(prev_seq, h_clipped, axis=0, out=prev_dst)
            np.take(chart_aux, h_clipped, axis=0, out=aux_dst)
            if not np.all(h_valid):
                prev_dst[~h_valid] = constants.BLANK_TOKEN_ID
                aux_dst[~h_valid] = 0.0
    return codes, chart_aux


def _prepare_ddcl_chart_audio(
    chart: chart_mod.SelectionChart,
    idx_arr: np.ndarray,
    dataset_config: config.SelectionDatasetConfig,
    k_steps: int,
    *,
    pool_ddcl_mert: bool,
    audio_corruption: str,
    corruption_seed: int,
    extra_past_steps: int = 0,
) -> tuple[
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    tuple[int, ...],
    np.dtype[Any],
]:
    """Load chart step audio (full array or sparse needed slice) for DDCL fill."""
    m = int(idx_arr.shape[0])
    n = chart.n_steps
    use_pooled_mert = bool(
        pool_ddcl_mert
        and dataset_config.audio_feature_type == constants.AUDIO_TYPE_MERT
    )
    if use_pooled_mert:
        all_step_audio = chart.get_ddcl_mert_pooled(
            radius=dataset_config.audio_radius,
            audio_corruption=audio_corruption,
            corruption_seed=corruption_seed,
        )
        return (
            all_step_audio,
            None,
            None,
            all_step_audio.shape[1:],
            all_step_audio.dtype,
        )
    song_audio = chart.load_song_audio()
    assert song_audio is not None
    if audio_corruption == constants.GROUNDING_NONE:
        if m == 0:
            needed_sorted = np.empty((0,), dtype=np.int64)
        elif m == 1:
            t = int(idx_arr[0])
            lo = max(0, t - k_steps + 1 - extra_past_steps)
            hi = min(n - 1, t + k_steps - 1)
            needed_sorted = np.arange(lo, hi + 1, dtype=np.int64)
        else:
            needed_set: set[int] = set()
            for t_pos in idx_arr:
                t = int(t_pos)
                lo = max(0, t - k_steps + 1 - extra_past_steps)
                hi = min(n - 1, t + k_steps - 1)
                needed_set.update(range(lo, hi + 1))
            needed_sorted = np.asarray(sorted(needed_set), dtype=np.int64)
        gathered = audio.gather_step_audio_windows(
            song_audio,
            chart.times_sec[needed_sorted],
            radius=dataset_config.audio_radius,
        )
        return None, needed_sorted, gathered, gathered.shape[1:], gathered.dtype
    all_step_audio = audio.gather_step_audio_windows(
        song_audio,
        chart.times_sec,
        radius=dataset_config.audio_radius,
    )
    all_step_audio = audio.corrupt_step_audio(
        all_step_audio, audio_corruption, seed=corruption_seed
    )
    return all_step_audio, None, None, all_step_audio.shape[1:], all_step_audio.dtype
