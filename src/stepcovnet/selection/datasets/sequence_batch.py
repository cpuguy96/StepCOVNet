"""Sequence-level batch sampling for ITGPT and DDC-LSTM step selection."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from stepcovnet.selection import config, constants
from stepcovnet.selection.datasets.audio import gather_step_audio_windows
from stepcovnet.selection.datasets.aux_features import build_aux_features
from stepcovnet.selection.datasets.chart import SelectionChart
from stepcovnet.selection.datasets.teacher_kd import (
    TeacherKdBundle,
    slice_teacher_probs,
)


def sample_sequence_batch(
    charts: Sequence[SelectionChart],
    dataset_config: config.SelectionDatasetConfig,
    rng: np.random.Generator,
    *,
    batch_size: int | None = None,
    chart_weights: np.ndarray | None = None,
    include_step_audio: bool = True,
    pool_step_mert: bool = False,
    teacher_bundle: TeacherKdBundle | None = None,
    include_motif_v3: bool | None = None,
    motif_v3_top_k: int | None = None,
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
        include_motif_v3: Include Motif v3 all-candidate tensors when True
            (defaults to ``use_motif_input and motif_version >= 3`` when ``None``).
        motif_v3_top_k: Optional override for Motif v3 candidate pool size ``K``.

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
    aux = np.empty((bs, ctx, dataset_config.aux_dim), dtype=np.float32)
    valid_mask = np.empty((bs, ctx), dtype=np.bool_)
    teacher_probs = (
        np.empty((bs, ctx, constants.N_ARROW_CLASSES), dtype=np.float32)
        if teacher_bundle is not None
        else None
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
        chart_aux = build_aux_features(chart, dataset_config, mirror_mode=mode)

        if n <= ctx:
            start = 0
            length = n
        else:
            start = int(rng.integers(0, n - ctx + 1))
            length = ctx

        end = start + length
        targets[b_idx, :length] = codes[start:end]
        if start == 0:
            prev_tokens[b_idx, 0] = constants.START_TOKEN_ID
            if length > 1:
                prev_tokens[b_idx, 1:length] = codes[0 : length - 1]
        else:
            prev_tokens[b_idx, :length] = codes[start - 1 : end - 1]

        aux[b_idx, :length] = chart_aux[start:end]
        valid_mask[b_idx, :length] = True

        if length < ctx:
            prev_tokens[b_idx, length:] = constants.BLANK_TOKEN_ID
            targets[b_idx, length:] = -100
            aux[b_idx, length:] = 0.0
            valid_mask[b_idx, length:] = False

        if teacher_probs is not None and teacher_bundle is not None:
            kd_entry = teacher_bundle.get(chart.song_key, chart.difficulty)
            if kd_entry is not None:
                teacher_probs[b_idx, :length] = slice_teacher_probs(
                    kd_entry, start, end, mirror_mode=mode
                )
                if length < ctx:
                    teacher_probs[b_idx, length:] = 0.0
            else:
                teacher_probs[b_idx] = 0.0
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
            cand_feats_batch[b_idx, :length] = cf[start:end]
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
                step_aud = chart.get_ddcl_mert_pooled(
                    radius=dataset_config.audio_radius
                )[start:end]
            else:
                song_audio = chart.load_song_audio()
                assert song_audio is not None
                step_aud = gather_step_audio_windows(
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
    if teacher_probs is not None:
        batch["teacher_probs"] = teacher_probs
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
