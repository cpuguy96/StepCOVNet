"""Sequence-level batch sampling for ITGPT and DDC-LSTM step selection."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from stepcovnet.stage2 import config, constants
from stepcovnet.stage2.datasets import audio, aux_features, teacher_kd
from stepcovnet.stage2.datasets import chart as chart_mod


def _jitter_sliced_times_and_rhythm(
    chart: chart_mod.SelectionChart,
    start: int,
    end: int,
    sigma: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Perturb sliced ``times_sec`` and recompute slice rhythm scalars on CPU.

    Args:
        chart: Source chart (left completely unmutated).
        start: Inclusive slice start step index.
        end: Exclusive slice end step index.
        sigma: Gaussian jitter standard deviation in seconds (``> 0``).
        rng: NumPy random generator.

    Returns:
        Tuple ``(jittered_times, delta_prev, delta_next, beat_phase)`` for
        ``[start:end]``.
    """
    length = end - start
    n_total = chart.n_steps
    dt_noise = np.clip(
        rng.normal(0.0, sigma, size=(length,)),
        -3.0 * sigma,
        3.0 * sigma,
    )
    jittered_times = chart.times_sec[start:end] + dt_noise
    d_beats = dt_noise * (max(1.0, float(chart.bpm)) / 60.0)
    jittered_beats = chart.beats[start:end] + d_beats
    delta_prev = np.zeros((length,), dtype=np.float32)
    delta_next = np.zeros((length,), dtype=np.float32)
    if length > 1:
        diffs = np.clip(np.diff(jittered_beats), 0.0, constants.MAX_DELTA_BEATS).astype(
            np.float32
        )
        delta_prev[1:] = diffs
        delta_next[:-1] = diffs
    if start > 0:
        delta_prev[0] = float(
            np.clip(
                float(chart.delta_beat_prev[start]) + float(d_beats[0]),
                0.0,
                constants.MAX_DELTA_BEATS,
            )
        )
    if end < n_total:
        delta_next[-1] = float(
            np.clip(
                float(chart.delta_beat_next[end - 1]) - float(d_beats[-1]),
                0.0,
                constants.MAX_DELTA_BEATS,
            )
        )
    beat_phase = np.mod(jittered_beats, 1.0).astype(np.float32)
    return jittered_times, delta_prev, delta_next, beat_phase


def _apply_stage1_grid_drop_aux(
    targets_row: np.ndarray,
    aux_row: np.ndarray,
    length: int,
    drop_prob: float,
    rng: np.random.Generator,
) -> None:
    """Simulate Stage-1 missed taps by masking loss and merging neighbor ``dt`` (#12).

    Preserves static ``(B, ctx)`` shapes for TPU/CUDA compatibility and leaves
    hold-starts, hold-ends, jumps, blanks, and sequence boundaries untouched.
    """
    if length < 3 or drop_prob <= 0.0:
        return
    inner = targets_row[1 : length - 1]
    eligible = (
        (inner > 0)
        & (inner < constants.N_ARROW_CLASSES)
        & (~constants.IS_HOLD_CLASS[inner])
        & (~constants.IS_JUMP_CLASS[inner])
    )
    if not bool(np.any(eligible)):
        return
    drop_inner = eligible & (rng.random(length - 2) < float(drop_prob))
    if not bool(np.any(drop_inner)):
        return
    drop_mask = np.zeros((length,), dtype=bool)
    drop_mask[1 : length - 1] = drop_inner
    keep_idx = np.flatnonzero(~drop_mask)
    dt_next = aux_row[:length, 1].astype(np.float64, copy=True)
    for k_i in range(int(keep_idx.shape[0]) - 1):
        a = int(keep_idx[k_i])
        b = int(keep_idx[k_i + 1])
        if b - a > 1:
            merged = float(
                np.clip(np.sum(dt_next[a:b]), 0.0, constants.MAX_DELTA_BEATS)
            )
            aux_row[a, 1] = merged
            aux_row[b, 0] = merged
    targets_row[np.flatnonzero(drop_mask)] = -100


def sample_sequence_batch(
    charts: Sequence[chart_mod.SelectionChart],
    dataset_config: config.SelectionDatasetConfig,
    rng: np.random.Generator,
    *,
    batch_size: int | None = None,
    chart_weights: np.ndarray | None = None,
    include_step_audio: bool = True,
    pool_step_mert: bool = False,
    teacher_bundle: teacher_kd.TeacherKdBundle | None = None,
    phase3_bundle: Any = None,
    include_motif_v3: bool | None = None,
    motif_v3_top_k: int | None = None,
    stage1_dt_jitter_sec: float = 0.0,
    stage1_grid_drop_prob: float = 0.0,
    include_hold_dur_targets: bool = False,
    include_roll_targets: bool = False,
) -> dict[str, np.ndarray]:
    """Sample a causal sequence mini-batch for DDC LSTM or ITGPT Transformer.

    Each sampled window covers up to ``context_len`` contiguous placed steps
    from a chart, with optional 4-way panel mirror augmentation applied
    consistently to previous tokens, targets, hold-state aux features, and
    optional offline teacher distributions.

    Args:
        charts: Training charts.
        dataset_config: Dataset config specifying ``context_len`` and audio.
        rng: NumPy random generator.
        batch_size: Optional override for ``dataset_config.batch_size``.
        chart_weights: Optional sampling probabilities over ``charts``.
        include_step_audio: When False, skip gathering raw per-step audio
            windows (used by ``ddc_lstm``, which only consumes ``aux`` even when
            MERT is loaded to compute motif/accent aux features).
        pool_step_mert: When True and ``audio_feature_type == "mert"``, gather
            pre-pooled ``(B, L, 2, D)`` pre/post onset MERT means instead of full
            ``(B, L, W, D)`` windows.
        teacher_bundle: Optional offline teacher KD bundle for distillation.
        phase3_bundle: Optional Phase 3 sparse top-K + JSD distill bundle.
        include_motif_v3: Include Motif v3 all-candidate tensors when True
            (defaults to ``use_motif_input and motif_version >= 3`` when ``None``).
        motif_v3_top_k: Optional override for Motif v3 candidate pool size ``K``.
        stage1_dt_jitter_sec: Optional Stage-1 onset timestamp jitter std in
            seconds (clipped to ``+-3*sigma`` on CPU; ``0.0`` disables).

    Returns:
        Dictionary with ``prev_tokens`` ``(B, L)``, ``aux`` ``(B, L, A)``,
        ``targets`` ``(B, L)``, ``valid_mask`` ``(B, L)``, optional
        ``step_audio`` ``(B, L, W, ...)``, optional ``teacher_probs``
        ``(B, L, 256)``, and optional ``motif_cand_*`` tensors.
    """
    bs = int(batch_size or dataset_config.batch_size)
    ctx = int(dataset_config.context_len)
    n_charts = len(charts)
    indices = rng.choice(n_charts, size=bs, replace=True, p=chart_weights)

    prev_tokens = np.empty((bs, ctx), dtype=np.int64)
    targets = np.empty((bs, ctx), dtype=np.int64)
    hold_dur_targets = (
        np.full((bs, ctx), -100, dtype=np.int64) if include_hold_dur_targets else None
    )
    roll_targets = (
        np.zeros((bs, ctx, constants.N_PANELS), dtype=np.float32)
        if include_roll_targets
        else None
    )
    aux = np.empty((bs, ctx, dataset_config.aux_dim), dtype=np.float32)
    valid_mask = np.empty((bs, ctx), dtype=np.bool_)
    teacher_probs = (
        np.empty((bs, ctx, constants.N_ARROW_CLASSES), dtype=np.float32)
        if teacher_bundle is not None
        else None
    )
    p3_top_k = int(phase3_bundle.top_k) if phase3_bundle is not None else 0
    p3_idx = (
        np.zeros((bs, ctx, p3_top_k), dtype=np.uint8)
        if phase3_bundle is not None
        else None
    )
    p3_prob = (
        np.zeros((bs, ctx, p3_top_k), dtype=np.float16)
        if phase3_bundle is not None
        else None
    )
    p3_jsd = (
        np.zeros((bs, ctx), dtype=np.float16) if phase3_bundle is not None else None
    )
    p3_ent = (
        np.zeros((bs, ctx), dtype=np.float16) if phase3_bundle is not None else None
    )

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
    cand_slots = eff_v3_k + (
        constants.MOTIF_V3_PREV_CONT_SLOTS
        if (use_v3 and dataset_config.use_motif_v3_prev_cont)
        else 0
    )
    cand_dim = config.effective_motif_v3_cand_dim(dataset_config)
    cand_feats_batch = (
        np.empty((bs, ctx, cand_slots, cand_dim), dtype=np.float32) if use_v3 else None
    )
    cand_targets_batch = (
        np.empty((bs, ctx, cand_slots, 4), dtype=np.int64) if use_v3 else None
    )
    cand_valid_batch = (
        np.empty((bs, ctx, cand_slots), dtype=np.bool_) if use_v3 else None
    )

    use_audio = bool(include_step_audio) and (
        dataset_config.audio_feature_type != constants.AUDIO_TYPE_NONE
    )
    jitter_sigma = max(0.0, float(stage1_dt_jitter_sec))
    grid_drop_p = max(0.0, float(stage1_grid_drop_prob))
    step_audio_buf: np.ndarray | None = None

    for b_idx, c_idx in enumerate(indices):
        chart = charts[int(c_idx)]
        n = chart.n_steps
        mode = (
            int(rng.choice(dataset_config.mirror_modes))
            if dataset_config.mirror_augment
            else 0
        )
        codes = chart.get_mirrored_arrow_codes(mode)
        chart_aux = aux_features.build_aux_features(
            chart, dataset_config, mirror_mode=mode
        )
        octave_scale = (
            1.0
            if (teacher_bundle is not None or phase3_bundle is not None)
            else aux_features.sample_tempo_octave_scale(chart.bpm, dataset_config, rng)
        )
        if octave_scale != 1.0:
            chart_aux = aux_features.apply_tempo_octave_to_aux(
                chart_aux,
                chart,
                dataset_config,
                scale=octave_scale,
                mirror_mode=mode,
            )

        if n <= ctx:
            start = 0
            length = n
        else:
            start = int(rng.integers(0, n - ctx + 1))
            length = ctx

        end = start + length
        targets[b_idx, :length] = codes[start:end]
        if hold_dur_targets is not None:
            if octave_scale != 1.0:
                hold_dur_targets[b_idx, :] = -100
            else:
                if chart.hold_dur_targets is not None:
                    hold_dur_targets[b_idx, :length] = chart.hold_dur_targets[start:end]
                if length < ctx:
                    hold_dur_targets[b_idx, length:] = -100
        if roll_targets is not None:
            chart_rolls = chart.get_mirrored_roll_targets(mode)
            if chart_rolls is not None:
                roll_targets[b_idx, :length] = chart_rolls[start:end]
            if length < ctx:
                roll_targets[b_idx, length:] = 0.0
        if start == 0:
            prev_tokens[b_idx, 0] = constants.START_TOKEN_ID
            if length > 1:
                prev_tokens[b_idx, 1:length] = codes[0 : length - 1]
        else:
            prev_tokens[b_idx, :length] = codes[start - 1 : end - 1]

        aux[b_idx, :length] = chart_aux[start:end]
        valid_mask[b_idx, :length] = True

        jittered_times: np.ndarray | None = None
        if jitter_sigma > 0.0:
            jittered_times, j_dprev, j_dnext, j_bphase = (
                _jitter_sliced_times_and_rhythm(chart, start, end, jitter_sigma, rng)
            )
            if octave_scale != 1.0:
                j_dprev = np.clip(
                    j_dprev * octave_scale, 0.0, constants.MAX_DELTA_BEATS
                ).astype(np.float32)
                j_dnext = np.clip(
                    j_dnext * octave_scale, 0.0, constants.MAX_DELTA_BEATS
                ).astype(np.float32)
                j_bphase = np.mod(
                    (
                        chart.beats[start:end]
                        + (jittered_times - chart.times_sec[start:end])
                        * (max(1.0, float(chart.bpm)) / 60.0)
                    )
                    * octave_scale,
                    1.0,
                ).astype(np.float32)
            aux[b_idx, :length, 0] = j_dprev
            aux[b_idx, :length, 1] = j_dnext
            if dataset_config.use_beat_phase:
                aux[b_idx, :length, 2] = j_bphase
        if grid_drop_p > 0.0:
            _apply_stage1_grid_drop_aux(
                targets[b_idx], aux[b_idx], length, grid_drop_p, rng
            )

        if length < ctx:
            prev_tokens[b_idx, length:] = constants.BLANK_TOKEN_ID
            targets[b_idx, length:] = -100
            aux[b_idx, length:] = 0.0
            valid_mask[b_idx, length:] = False

        if teacher_probs is not None and teacher_bundle is not None:
            kd_entry = teacher_bundle.get(chart.song_key, chart.difficulty)
            if kd_entry is not None:
                teacher_probs[b_idx, :length] = teacher_kd.slice_teacher_probs(
                    kd_entry, start, end, mirror_mode=mode
                )
                if length < ctx:
                    teacher_probs[b_idx, length:] = 0.0
            else:
                teacher_probs[b_idx] = 0.0
        if (
            phase3_bundle is not None
            and p3_idx is not None
            and p3_prob is not None
            and p3_jsd is not None
            and p3_ent is not None
        ):
            p3_entry = phase3_bundle.get(chart.song_key, chart.difficulty)
            if p3_entry is not None:
                idx_sub = np.asarray(p3_entry.top_k_indices[start:end], dtype=np.uint8)
                if mode != 0:
                    idx_sub = constants.MIRROR_TABLES[
                        mode, idx_sub.astype(np.int64)
                    ].astype(np.uint8)
                p3_idx[b_idx, :length] = idx_sub
                p3_prob[b_idx, :length] = p3_entry.top_k_probs[start:end]
                p3_jsd[b_idx, :length] = p3_entry.jsd[start:end]
                p3_ent[b_idx, :length] = p3_entry.entropy[start:end]
        if (
            use_v3
            and cand_feats_batch is not None
            and cand_targets_batch is not None
            and cand_valid_batch is not None
        ):
            cf, ct, cv = chart.get_motif_v3_candidates(
                dataset_config,
                mirror_mode=mode,
                top_k=eff_v3_k,
            )
            cf_slice = cf[start:end]
            if octave_scale != 1.0:
                cf_slice = aux_features.apply_tempo_octave_to_motif_v3(
                    cf_slice, scale=octave_scale
                )
            cand_feats_batch[b_idx, :length] = cf_slice
            cand_targets_batch[b_idx, :length] = ct[start:end]
            cand_valid_batch[b_idx, :length] = cv[start:end]
            if length < ctx:
                cand_feats_batch[b_idx, length:] = 0.0
                cand_targets_batch[b_idx, length:] = 0
                cand_valid_batch[b_idx, length:] = False

        if use_audio:
            if (
                pool_step_mert
                and dataset_config.audio_feature_type == constants.AUDIO_TYPE_MERT
            ):
                # Keep O(1) precomputed pooled MERT/MuQ cache hits when dt jitter
                # is enabled: +/-10ms is sub-frame on 50-75Hz SSL windows, while
                # bypassing the cache forces multi-GB raw .npy reloads per step
                # and thrashes lazy_audio_cache_size on Dual-SSL TPU/L4 runs.
                step_aud = chart.get_ddcl_mert_pooled(
                    radius=dataset_config.audio_radius
                )[start:end]
            elif jittered_times is not None:
                song_audio = chart.load_song_audio()
                assert song_audio is not None
                step_aud = audio.gather_step_audio_windows(
                    song_audio,
                    jittered_times,
                    radius=dataset_config.audio_radius,
                )
            else:
                song_audio = chart.load_song_audio()
                assert song_audio is not None
                step_aud = audio.gather_step_audio_windows(
                    song_audio,
                    chart.times_sec[start:end],
                    radius=dataset_config.audio_radius,
                )
            if step_audio_buf is None:
                step_audio_buf = np.empty(
                    (bs, ctx, *step_aud.shape[1:]), dtype=step_aud.dtype
                )
            assert step_audio_buf is not None
            step_audio_buf[b_idx, :length] = step_aud
            if length < ctx:
                step_audio_buf[b_idx, length:] = 0

    batch: dict[str, np.ndarray] = {
        "prev_tokens": prev_tokens,
        "aux": aux,
        "targets": targets,
        "valid_mask": valid_mask,
    }
    if step_audio_buf is not None:
        batch["step_audio"] = step_audio_buf
    if hold_dur_targets is not None:
        batch["hold_dur_targets"] = hold_dur_targets
    if roll_targets is not None:
        batch["roll_targets"] = roll_targets
    if teacher_probs is not None:
        batch["teacher_probs"] = teacher_probs
    if (
        p3_idx is not None
        and p3_prob is not None
        and p3_jsd is not None
        and p3_ent is not None
    ):
        batch["teacher_top_k_indices"] = p3_idx
        batch["teacher_top_k_probs"] = p3_prob
        batch["teacher_jsd"] = p3_jsd
        batch["teacher_entropy"] = p3_ent
    if (
        use_v3
        and cand_feats_batch is not None
        and cand_targets_batch is not None
        and cand_valid_batch is not None
    ):
        batch["motif_cand_feats"] = cand_feats_batch
        batch["motif_cand_targets"] = cand_targets_batch
        batch["motif_cand_valid"] = cand_valid_batch
    return batch
