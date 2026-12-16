"""DDCL multi-horizon grouped step-window batch construction."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from stepcovnet.stage2 import config, constants
from stepcovnet.stage2.datasets import aux_features, ddcl_context, teacher_kd
from stepcovnet.stage2.datasets import chart as chart_mod


def _fill_ddcl_multi_target_examples(
    chart: chart_mod.SelectionChart,
    idx_arr: np.ndarray,
    dataset_config: config.SelectionDatasetConfig,
    *,
    out_bufs: dict[str, np.ndarray],
    offset: int,
    total_rows: int,
    k_tgt: int,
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
    """Populate trailing-``K`` multi-target DDCL tensors into ``out_bufs[offset:offset+M]``."""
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
        out_bufs["targets"] = np.full((total_rows, k_tgt), -100, dtype=np.int64)
    if eff_mtp > 0 and "future_targets" not in out_bufs:
        out_bufs["future_targets"] = np.full(
            (total_rows, k_tgt, eff_mtp), -100, dtype=np.int64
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
    t_grid = (
        idx_arr[:, np.newaxis] + np.arange(-k_tgt + 1, 1, dtype=np.int64)[np.newaxis, :]
    )
    t_valid = t_grid >= 0
    t_clipped = np.clip(t_grid, 0, max(0, n - 1))
    all_t_valid = bool(m == 0 or np.all(t_valid))

    if m > 0:
        targets_dst[:] = np.where(t_valid, codes[t_clipped], -100)
        if eff_mtp > 0:
            ft_dst = out_bufs["future_targets"][offset:row_end]
            last_idx = max(0, n - 1)
            for k_off in range(1, eff_mtp + 1):
                pos = t_grid + k_off
                ft_dst[:, :, k_off - 1] = np.where(
                    t_valid & (pos < n),
                    codes[np.clip(pos, 0, last_idx)],
                    -100,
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
                extra_past_steps=max(0, k_tgt - 1),
            )
        )
        if "past_audio" not in out_bufs:
            out_bufs["past_audio"] = np.empty(
                (total_rows, k_tgt, k_steps, *tail_shape), dtype=aud_dtype
            )
            out_bufs["future_audio"] = np.empty(
                (total_rows, k_tgt, k_steps, *tail_shape), dtype=aud_dtype
            )
        past_dst = out_bufs["past_audio"][offset:row_end]
        future_dst = out_bufs["future_audio"][offset:row_end]

        if m > 0:
            p_grid = (
                t_grid[:, :, np.newaxis]
                + np.arange(-k_steps + 1, 1, dtype=np.int64)[np.newaxis, np.newaxis, :]
            )
            f_grid = (
                t_grid[:, :, np.newaxis]
                + np.arange(k_steps - 1, -1, -1, dtype=np.int64)[
                    np.newaxis, np.newaxis, :
                ]
            )
            p_valid = t_valid[:, :, np.newaxis] & (p_grid >= 0) & (p_grid < n)
            f_valid = t_valid[:, :, np.newaxis] & (f_grid >= 0) & (f_grid < n)
            if all_step_audio is not None:
                np.take(
                    all_step_audio,
                    np.clip(p_grid, 0, max(0, n - 1)),
                    axis=0,
                    out=past_dst,
                )
                np.take(
                    all_step_audio,
                    np.clip(f_grid, 0, max(0, n - 1)),
                    axis=0,
                    out=future_dst,
                )
            else:
                assert gathered is not None and needed_sorted is not None
                fallback_idx = int(needed_sorted[0])
                p_gidx = np.searchsorted(
                    needed_sorted, np.where(p_valid, p_grid, fallback_idx)
                )
                f_gidx = np.searchsorted(
                    needed_sorted, np.where(f_valid, f_grid, fallback_idx)
                )
                np.take(gathered, p_gidx, axis=0, out=past_dst)
                np.take(gathered, f_gidx, axis=0, out=future_dst)
            if not np.all(p_valid):
                past_dst[~p_valid] = 0
            if not np.all(f_valid):
                future_dst[~f_valid] = 0

    if include_future_rhythm:
        if "future_rhythm" not in out_bufs:
            out_bufs["future_rhythm"] = np.empty(
                (total_rows, k_tgt, k_steps, constants.DDCL_FUTURE_RHYTHM_DIM),
                dtype=np.float32,
            )
        fr_dst = out_bufs["future_rhythm"][offset:row_end]
        if m > 0:
            ddcl_context._fill_ddcl_future_rhythm(
                chart,
                t_clipped.reshape(-1),
                k_steps,
                fr_dst.reshape(m * k_tgt, k_steps, constants.DDCL_FUTURE_RHYTHM_DIM),
                tempo_octave_scale=tempo_octave_scale,
            )
            if not all_t_valid:
                fr_dst[~t_valid] = 0.0

    if teacher_bundle is not None:
        if "teacher_probs" not in out_bufs:
            out_bufs["teacher_probs"] = np.empty(
                (total_rows, k_tgt, constants.N_ARROW_CLASSES), dtype=np.float32
            )
        tp_dst = out_bufs["teacher_probs"][offset:row_end]
        if m > 0:
            kd_entry = teacher_bundle.get(chart.song_key, chart.difficulty)
            if kd_entry is not None:
                tp_dst[:] = teacher_kd.gather_teacher_probs(
                    kd_entry, t_clipped.reshape(-1), mirror_mode=mirror_mode
                ).reshape(m, k_tgt, constants.N_ARROW_CLASSES)
                if not all_t_valid:
                    tp_dst[~t_valid] = 0.0
            else:
                tp_dst.fill(0.0)

    if use_v3:
        if "motif_cand_feats" not in out_bufs:
            out_bufs["motif_cand_feats"] = np.empty(
                (total_rows, k_tgt, cand_slots, cand_dim), dtype=np.float32
            )
            out_bufs["motif_cand_targets"] = np.empty(
                (total_rows, k_tgt, cand_slots, 4), dtype=np.int64
            )
            out_bufs["motif_cand_valid"] = np.empty(
                (total_rows, k_tgt, cand_slots), dtype=np.bool_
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
            np.take(cf, t_clipped, axis=0, out=cf_dst)
            if float(tempo_octave_scale) != 1.0:
                cf_dst[:] = aux_features.apply_tempo_octave_to_motif_v3(
                    cf_dst, scale=float(tempo_octave_scale)
                )
            np.take(ct, t_clipped, axis=0, out=ct_dst)
            np.take(cv, t_clipped, axis=0, out=cv_dst)
            if not all_t_valid:
                cf_dst[~t_valid] = 0.0
                ct_dst[~t_valid] = 0
                cv_dst[~t_valid] = False


def sample_ddcl_multi_target_batch(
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
    target_steps: int | None = None,
) -> dict[str, np.ndarray]:
    """Sample a trailing-``K`` multi-target DDCL mini-batch across charts.

    Draws ``B`` anchor steps ``t_end`` (optionally grouped by chart via
    ``ddcl_steps_per_chart``) and emits trailing target slices
    ``[t_end - K + 1 .. t_end]`` alongside the shared ``(B, ctx)`` causal
    history ending at ``t_end``. Slots with ``t_j < 0`` are masked with
    ``targets == -100`` (and ``future_targets == -100``) plus zeroed audio/aux/
    teacher/candidate tensors.

    Args:
        charts: Training charts.
        dataset_config: Dataset config.
        rng: NumPy random generator.
        batch_size: Number of sequence rows ``B`` per batch.
        chart_weights: Optional sampling probabilities over ``charts``.
        include_future_rhythm: Include ``future_rhythm`` ``(B, K, s, 3)``.
        teacher_bundle: Optional offline teacher KD bundle for distillation.
        include_motif_v3: Include Motif v3 candidate tensors.
        motif_v3_top_k: Optional override for Motif v3 candidate pool size.
        pool_ddcl_mert: Pre-pool MERT windows to ``(2, D)`` when True.
        mtp_horizons: Multi-token future target horizons per step.
        target_steps: Trailing target count ``K`` (defaults to
            ``min(context_len, ddcl_target_steps)``).

    Returns:
        Batch dictionary with leading target axis ``(B, K, ...)`` for
        :class:`DdclSelectionModel`.
    """
    bs = int(batch_size or dataset_config.batch_size)
    ctx = int(dataset_config.context_len)
    k_tgt = max(
        1,
        min(
            ctx,
            int(
                target_steps
                if target_steps is not None
                else dataset_config.ddcl_target_steps
            ),
        ),
    )
    grouped = ddcl_context._sample_ddcl_grouped_indices(
        charts, bs, int(dataset_config.ddcl_steps_per_chart), rng, chart_weights
    )
    k_steps = int(dataset_config.ddcl_audio_steps)
    use_v3, eff_v3_k, cand_slots, cand_dim = ddcl_context._resolve_ddcl_v3_meta(
        dataset_config, include_motif_v3, motif_v3_top_k
    )
    eff_mtp = max(0, int(mtp_horizons))
    merged: dict[str, np.ndarray] = {
        "prev_tokens": np.empty((bs, ctx), dtype=np.int64),
        "aux": np.empty((bs, ctx, dataset_config.aux_dim), dtype=np.float32),
        "targets": np.full((bs, k_tgt), -100, dtype=np.int64),
    }
    if eff_mtp > 0:
        merged["future_targets"] = np.full((bs, k_tgt, eff_mtp), -100, dtype=np.int64)
    if include_future_rhythm:
        merged["future_rhythm"] = np.empty(
            (bs, k_tgt, k_steps, constants.DDCL_FUTURE_RHYTHM_DIM),
            dtype=np.float32,
        )
    if teacher_bundle is not None:
        merged["teacher_probs"] = np.empty(
            (bs, k_tgt, constants.N_ARROW_CLASSES), dtype=np.float32
        )
    if use_v3:
        merged["motif_cand_feats"] = np.empty(
            (bs, k_tgt, cand_slots, cand_dim), dtype=np.float32
        )
        merged["motif_cand_targets"] = np.empty(
            (bs, k_tgt, cand_slots, 4), dtype=np.int64
        )
        merged["motif_cand_valid"] = np.empty((bs, k_tgt, cand_slots), dtype=np.bool_)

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
        _fill_ddcl_multi_target_examples(
            charts[cid_i],
            idx_arr,
            dataset_config,
            out_bufs=merged,
            offset=offset,
            total_rows=bs,
            k_tgt=k_tgt,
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
