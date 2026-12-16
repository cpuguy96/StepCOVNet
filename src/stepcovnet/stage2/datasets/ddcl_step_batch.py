"""Single-target DDCL step-window dataset construction and batch sampling."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from stepcovnet.stage2 import config, constants
from stepcovnet.stage2.datasets import (
    aux_features,
    ddcl_context,
    ddcl_multi_target_batch,
    teacher_kd,
)
from stepcovnet.stage2.datasets import chart as chart_mod


def _fill_ddcl_step_examples(
    chart: chart_mod.SelectionChart,
    idx_arr: np.ndarray,
    dataset_config: config.SelectionDatasetConfig,
    *,
    out_bufs: dict[str, np.ndarray],
    offset: int,
    total_rows: int,
    mirror_mode: int = 0,
    audio_corruption: str = constants.GROUNDING_NONE,
    corruption_seed: int = 0,
    include_future_rhythm: bool = False,
    teacher_bundle: teacher_kd.TeacherKdBundle | None = None,
    use_v3: bool = False,
    eff_v3_k: int = constants.DEFAULT_MOTIF_V3_TOP_K,
    cand_slots: int = 0,
    cand_dim: int = constants.MOTIF_V3_CAND_DIM,
    pool_ddcl_mert: bool = True,
    mtp_horizons: int = 0,
    tempo_octave_scale: float = 1.0,
) -> None:
    """Populate DDCL step-selection tensors directly into ``out_bufs[offset:offset+M]``."""
    m = int(idx_arr.shape[0])
    ctx = int(dataset_config.context_len)
    k_steps = int(dataset_config.ddcl_audio_steps)
    n = chart.n_steps
    row_end = offset + m
    eff_mtp = max(0, int(mtp_horizons))

    if "prev_tokens" not in out_bufs:
        out_bufs["prev_tokens"] = np.empty((total_rows, ctx), dtype=np.int64)
        out_bufs["aux"] = np.empty(
            (total_rows, ctx, dataset_config.aux_dim), dtype=np.float32
        )
        out_bufs["targets"] = np.empty((total_rows,), dtype=np.int64)
    if eff_mtp > 0 and "future_targets" not in out_bufs:
        out_bufs["future_targets"] = np.full(
            (total_rows, eff_mtp), -100, dtype=np.int64
        )
    prev_dst = out_bufs["prev_tokens"][offset:row_end]
    aux_dst = out_bufs["aux"][offset:row_end]
    targets_dst = out_bufs["targets"][offset:row_end]

    codes, _ = ddcl_context._fill_ddcl_history_ctx(
        chart,
        idx_arr,
        dataset_config,
        prev_dst,
        aux_dst,
        mirror_mode=mirror_mode,
        audio_corruption=audio_corruption,
        corruption_seed=corruption_seed,
        tempo_octave_scale=tempo_octave_scale,
    )
    if m > 0:
        targets_dst[:] = codes[idx_arr]
        if eff_mtp > 0:
            ft_dst = out_bufs["future_targets"][offset:row_end]
            last_idx = max(0, n - 1)
            for k_off in range(1, eff_mtp + 1):
                pos = idx_arr + k_off
                ft_dst[:, k_off - 1] = np.where(
                    pos < n, codes[np.minimum(pos, last_idx)], -100
                )

    if dataset_config.audio_feature_type != constants.AUDIO_TYPE_NONE:
        all_step_audio, needed_sorted, gathered, tail_shape, aud_dtype = (
            ddcl_context._prepare_ddcl_chart_audio(
                chart,
                idx_arr,
                dataset_config,
                k_steps,
                pool_ddcl_mert=pool_ddcl_mert,
                audio_corruption=audio_corruption,
                corruption_seed=corruption_seed,
            )
        )

        if "past_audio" not in out_bufs:
            out_bufs["past_audio"] = np.empty(
                (total_rows, k_steps, *tail_shape), dtype=aud_dtype
            )
            out_bufs["future_audio"] = np.empty(
                (total_rows, k_steps, *tail_shape), dtype=aud_dtype
            )
        past_dst = out_bufs["past_audio"][offset:row_end]
        future_dst = out_bufs["future_audio"][offset:row_end]

        if m > 0:
            if all_step_audio is not None:
                if m == 1:
                    t = int(idx_arr[0])
                    p_start = max(0, t - k_steps + 1)
                    p_len = t - p_start + 1
                    p_dst = k_steps - p_len
                    if p_dst > 0:
                        past_dst[0, :p_dst] = 0
                    past_dst[0, p_dst:] = all_step_audio[p_start : t + 1]

                    f_end = min(n - 1, t + k_steps - 1)
                    f_len = f_end - t + 1
                    f_dst = k_steps - f_len
                    if f_dst > 0:
                        future_dst[0, :f_dst] = 0
                    future_dst[0, f_dst:] = all_step_audio[t : f_end + 1][::-1]
                else:
                    p_grid = (
                        idx_arr[:, np.newaxis]
                        + np.arange(-k_steps + 1, 1, dtype=np.int64)[np.newaxis, :]
                    )
                    if int(idx_arr.min()) >= k_steps - 1 and int(idx_arr.max()) < n:
                        np.take(all_step_audio, p_grid, axis=0, out=past_dst)
                    else:
                        p_valid = (p_grid >= 0) & (p_grid < n)
                        p_clipped = np.clip(p_grid, 0, max(0, n - 1))
                        np.take(all_step_audio, p_clipped, axis=0, out=past_dst)
                        if not np.all(p_valid):
                            past_dst[~p_valid] = 0

                    f_grid = (
                        idx_arr[:, np.newaxis]
                        + np.arange(k_steps - 1, -1, -1, dtype=np.int64)[np.newaxis, :]
                    )
                    if int(idx_arr.min()) >= 0 and int(idx_arr.max()) + k_steps - 1 < n:
                        np.take(all_step_audio, f_grid, axis=0, out=future_dst)
                    else:
                        f_valid = (f_grid >= 0) & (f_grid < n)
                        f_clipped = np.clip(f_grid, 0, max(0, n - 1))
                        np.take(all_step_audio, f_clipped, axis=0, out=future_dst)
                        if not np.all(f_valid):
                            future_dst[~f_valid] = 0
            elif m == 1:
                assert gathered is not None
                t = int(idx_arr[0])
                p_start = max(0, t - k_steps + 1)
                p_len = t - p_start + 1
                p_dst = k_steps - p_len
                if p_dst > 0:
                    past_dst[0, :p_dst] = 0
                past_dst[0, p_dst:] = gathered[:p_len]

                f_end = min(n - 1, t + k_steps - 1)
                f_len = f_end - t + 1
                f_dst = k_steps - f_len
                if f_dst > 0:
                    future_dst[0, :f_dst] = 0
                rel_t = t - p_start
                future_dst[0, f_dst:] = gathered[rel_t : rel_t + f_len][::-1]
            else:
                assert gathered is not None and needed_sorted is not None
                past_dst.fill(0)
                future_dst.fill(0)
                pos_map = {int(s): i for i, s in enumerate(needed_sorted)}
                for row_i, t_pos in enumerate(idx_arr):
                    t = int(t_pos)
                    p_start = max(0, t - k_steps + 1)
                    p_len = t - p_start + 1
                    p_idx = [pos_map[s] for s in range(p_start, t + 1)]
                    past_dst[row_i, k_steps - p_len :] = gathered[p_idx]

                    f_end = min(n - 1, t + k_steps - 1)
                    f_len = f_end - t + 1
                    f_idx = [pos_map[s] for s in range(f_end, t - 1, -1)]
                    future_dst[row_i, k_steps - f_len :] = gathered[f_idx]

    if include_future_rhythm:
        if "future_rhythm" not in out_bufs:
            out_bufs["future_rhythm"] = np.empty(
                (total_rows, k_steps, constants.DDCL_FUTURE_RHYTHM_DIM),
                dtype=np.float32,
            )
        ddcl_context._fill_ddcl_future_rhythm(
            chart,
            idx_arr,
            k_steps,
            out_bufs["future_rhythm"][offset:row_end],
            tempo_octave_scale=tempo_octave_scale,
        )

    if teacher_bundle is not None:
        if "teacher_probs" not in out_bufs:
            out_bufs["teacher_probs"] = np.empty(
                (total_rows, constants.N_ARROW_CLASSES), dtype=np.float32
            )
        tp_dst = out_bufs["teacher_probs"][offset:row_end]
        if m > 0:
            kd_entry = teacher_bundle.get(chart.song_key, chart.difficulty)
            if kd_entry is not None:
                tp_dst[:] = teacher_kd.gather_teacher_probs(
                    kd_entry, idx_arr, mirror_mode=mirror_mode
                )
            else:
                tp_dst.fill(0.0)

    if use_v3:
        if "motif_cand_feats" not in out_bufs:
            out_bufs["motif_cand_feats"] = np.empty(
                (total_rows, cand_slots, cand_dim), dtype=np.float32
            )
            out_bufs["motif_cand_targets"] = np.empty(
                (total_rows, cand_slots, 4), dtype=np.int64
            )
            out_bufs["motif_cand_valid"] = np.empty(
                (total_rows, cand_slots), dtype=np.bool_
            )
        if m > 0:
            cf, ct, cv = chart.get_motif_v3_candidates(
                dataset_config,
                mirror_mode=mirror_mode,
                top_k=eff_v3_k,
                audio_corruption=audio_corruption,
                corruption_seed=corruption_seed,
            )
            cf_dst = out_bufs["motif_cand_feats"][offset:row_end]
            ct_dst = out_bufs["motif_cand_targets"][offset:row_end]
            cv_dst = out_bufs["motif_cand_valid"][offset:row_end]
            if m == 1:
                t = int(idx_arr[0])
                cf_dst[0] = cf[t]
                ct_dst[0] = ct[t]
                cv_dst[0] = cv[t]
            else:
                np.take(cf, idx_arr, axis=0, out=cf_dst)
                np.take(ct, idx_arr, axis=0, out=ct_dst)
                np.take(cv, idx_arr, axis=0, out=cv_dst)
            if float(tempo_octave_scale) != 1.0:
                cf_dst[:] = aux_features.apply_tempo_octave_to_motif_v3(
                    cf_dst, scale=float(tempo_octave_scale)
                )


def build_ddcl_step_examples(
    chart: chart_mod.SelectionChart,
    step_indices: np.ndarray,
    dataset_config: config.SelectionDatasetConfig,
    *,
    mirror_mode: int = 0,
    audio_corruption: str = constants.GROUNDING_NONE,
    corruption_seed: int = 0,
    include_future_rhythm: bool = False,
    teacher_bundle: teacher_kd.TeacherKdBundle | None = None,
    include_motif_v3: bool | None = None,
    motif_v3_top_k: int | None = None,
    pool_ddcl_mert: bool = True,
    mtp_horizons: int = 0,
) -> dict[str, np.ndarray]:
    """Build DDCL single-step examples for specified ``step_indices`` in one chart.

    Each target step ``t`` receives:
      - ``prev_tokens`` ``(M, ctx)``: last ``ctx`` (64) placed steps ending at
        ``t - 1``, left-padded with ``BLANK_TOKEN_ID`` and ``START_TOKEN_ID``
        just before step 0.
      - ``aux`` ``(M, ctx, aux_dim)``: matching per-step aux aligned with each
        history position's predicted step ``t - ctx + 1 .. t``.
      - ``past_audio`` ``(M, K, win, ...)``: ``K`` (8) step audio windows ending
        at step ``t`` (``[t - K + 1 .. t]``), zero-padded before step 0 (when
        ``pool_ddcl_mert=True`` and ``audio_feature_type="mert"``, ``win=2``
        holds ``[pre_mean, post_mean]``).
      - ``future_audio`` ``(M, K, win, ...)``: ``K`` (8) step audio windows in
        reverse order ending at step ``t`` (``[t + K - 1 .. t]``), zero-padded
        past the end of the chart.
      - ``future_rhythm`` ``(M, K, 3)`` (when ``include_future_rhythm=True``):
        future placement-known rhythm scalars ``[delta_beat_prev,
        delta_beat_next, beat_phase]`` for ``[t + K - 1 .. t]``.
      - ``motif_cand_*`` (when Motif v3 is enabled): target-step candidate
        features ``(M, K_m, 55)``, K4 targets ``(M, K_m, 4)``, and mask
        ``(M, K_m)``.
      - ``targets`` ``(M,)``: target arrow classes at ``step_indices``.
      - ``teacher_probs`` ``(M, 256)`` (when ``teacher_bundle`` is provided):
        mirrored teacher probability distributions at ``step_indices``.

    Args:
        chart: Source chart.
        step_indices: 1D array of target step positions ``t`` in ``[0, N)``.
        dataset_config: Dataset config.
        mirror_mode: Optional mirror symmetry applied to arrows and hold states.
        audio_corruption: Grounding corruption mode for chart step audio.
        corruption_seed: Seed for ``"shuffle"`` corruption.
        include_future_rhythm: Include ``future_rhythm`` ``(M, K, 3)`` tensor.
        teacher_bundle: Optional offline teacher KD bundle for distillation.
        include_motif_v3: Include Motif v3 candidate tensors (defaults to
            ``use_motif_input and motif_version >= 3`` when ``None``).
        motif_v3_top_k: Optional override for Motif v3 candidate pool size ``K``.
        pool_ddcl_mert: Pre-pool MERT windows to ``(2, D)`` pre/post onset
            means when True (default) and ``audio_feature_type == "mert"``.

    Returns:
        Dictionary of NumPy arrays ready for :class:`DdclSelectionModel`.
    """
    idx_arr = np.asarray(step_indices, dtype=np.int64).reshape(-1)
    m = int(idx_arr.shape[0])
    use_v3, eff_v3_k, cand_slots, cand_dim = ddcl_context._resolve_ddcl_v3_meta(
        dataset_config, include_motif_v3, motif_v3_top_k
    )
    out: dict[str, np.ndarray] = {}
    _fill_ddcl_step_examples(
        chart,
        idx_arr,
        dataset_config,
        out_bufs=out,
        offset=0,
        total_rows=m,
        mirror_mode=mirror_mode,
        audio_corruption=audio_corruption,
        corruption_seed=corruption_seed,
        include_future_rhythm=include_future_rhythm,
        teacher_bundle=teacher_bundle,
        use_v3=use_v3,
        eff_v3_k=eff_v3_k,
        cand_slots=cand_slots,
        cand_dim=cand_dim,
        pool_ddcl_mert=pool_ddcl_mert,
        mtp_horizons=mtp_horizons,
    )
    return out


def sample_ddcl_batch(
    charts: Sequence[chart_mod.SelectionChart],
    dataset_config: config.SelectionDatasetConfig,
    rng: np.random.Generator,
    *,
    batch_size: int | None = None,
    chart_weights: np.ndarray | None = None,
    include_future_rhythm: bool = False,
    teacher_bundle: teacher_kd.TeacherKdBundle | None = None,
    include_motif_v3: bool | None = None,
    motif_v3_top_k: int | None = None,
    pool_ddcl_mert: bool = True,
    mtp_horizons: int = 0,
) -> dict[str, np.ndarray]:
    """Sample a mini-batch of DDCL step-selection training targets across charts.

    Dispatches to :func:`sample_ddcl_multi_target_batch` when
    ``dataset_config.ddcl_target_steps > 1`` and ``context_len > 1``.

    Args:
        charts: Training charts.
        dataset_config: Dataset config.
        rng: NumPy random generator.
        batch_size: Number of target steps per batch.
        chart_weights: Optional sampling probabilities over ``charts``.
        include_future_rhythm: Include ``future_rhythm`` ``(B, K, 3)`` tensor.
        teacher_bundle: Optional offline teacher KD bundle for distillation.
        include_motif_v3: Include Motif v3 candidate tensors.
        motif_v3_top_k: Optional override for Motif v3 candidate pool size ``K``.
        pool_ddcl_mert: Pre-pool MERT windows to ``(2, D)`` when True.
        mtp_horizons: Multi-token future target horizons per step.

    Returns:
        Batch dictionary for :class:`DdclSelectionModel`.
    """
    ctx = int(dataset_config.context_len)
    if min(ctx, int(dataset_config.ddcl_target_steps)) > 1:
        return ddcl_multi_target_batch.sample_ddcl_multi_target_batch(
            charts,
            dataset_config,
            rng,
            batch_size=batch_size,
            chart_weights=chart_weights,
            include_future_rhythm=include_future_rhythm,
            teacher_bundle=teacher_bundle,
            include_motif_v3=include_motif_v3,
            motif_v3_top_k=motif_v3_top_k,
            pool_ddcl_mert=pool_ddcl_mert,
            mtp_horizons=mtp_horizons,
        )

    bs = int(batch_size or dataset_config.batch_size)
    grouped = ddcl_context._sample_ddcl_grouped_indices(
        charts, bs, int(dataset_config.ddcl_steps_per_chart), rng, chart_weights
    )

    k_steps = int(dataset_config.ddcl_audio_steps)
    use_v3, eff_v3_k, cand_slots, cand_dim = ddcl_context._resolve_ddcl_v3_meta(
        dataset_config, include_motif_v3, motif_v3_top_k
    )

    merged: dict[str, np.ndarray] = {
        "prev_tokens": np.empty((bs, ctx), dtype=np.int64),
        "aux": np.empty((bs, ctx, dataset_config.aux_dim), dtype=np.float32),
        "targets": np.empty((bs,), dtype=np.int64),
    }
    eff_mtp = max(0, int(mtp_horizons))
    if eff_mtp > 0:
        merged["future_targets"] = np.empty((bs, eff_mtp), dtype=np.int64)
    if include_future_rhythm:
        merged["future_rhythm"] = np.empty(
            (bs, k_steps, constants.DDCL_FUTURE_RHYTHM_DIM), dtype=np.float32
        )
    if teacher_bundle is not None:
        merged["teacher_probs"] = np.empty(
            (bs, constants.N_ARROW_CLASSES), dtype=np.float32
        )
    if use_v3:
        merged["motif_cand_feats"] = np.empty(
            (bs, cand_slots, cand_dim), dtype=np.float32
        )
        merged["motif_cand_targets"] = np.empty((bs, cand_slots, 4), dtype=np.int64)
        merged["motif_cand_valid"] = np.empty((bs, cand_slots), dtype=np.bool_)

    offset = 0
    for cid_i, steps in grouped.items():
        mode = (
            int(rng.choice(dataset_config.mirror_modes))
            if dataset_config.mirror_augment
            else 0
        )
        octave_scale = (
            1.0
            if teacher_bundle is not None
            else aux_features.sample_tempo_octave_scale(
                charts[cid_i].bpm, dataset_config, rng
            )
        )
        idx_arr = np.asarray(steps, dtype=np.int64)
        _fill_ddcl_step_examples(
            charts[cid_i],
            idx_arr,
            dataset_config,
            out_bufs=merged,
            offset=offset,
            total_rows=bs,
            mirror_mode=mode,
            include_future_rhythm=include_future_rhythm,
            teacher_bundle=teacher_bundle,
            use_v3=use_v3,
            eff_v3_k=eff_v3_k,
            cand_slots=cand_slots,
            cand_dim=cand_dim,
            pool_ddcl_mert=pool_ddcl_mert,
            mtp_horizons=eff_mtp,
            tempo_octave_scale=octave_scale,
        )
        offset += int(idx_arr.shape[0])

    return merged
