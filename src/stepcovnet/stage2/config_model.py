"""Model architecture configuration and Motif v3 feature-size helpers."""

from __future__ import annotations

import dataclasses

from stepcovnet.core import serde as _serde
from stepcovnet.stage2 import config_dataset, constants

# Module-level references to dataset coercion helpers.
coerce_and_check_bounds = config_dataset.coerce_and_check_bounds
normalize_optional_choice = config_dataset.normalize_optional_choice


@dataclasses.dataclass
class SelectionModelConfig(_serde.DataclassConfigMixin):
    """Architecture hyperparameters for DDC, DDCL, and ITGPT step selection.

    Attributes:
        model_type: Backbone family (``ddc_lstm``, ``ddcl_convlstm``,
            ``itgpt_transformer``, ``gla_hybrid``, ``k4_gla``, ``k4_deltanet``,
            ``k4_itgpt``, ``k4_ddcl``).
        lstm_units: LSTM hidden size for DDC (``128``) and DDCL (``256``).
        lstm_layers: Number of stacked LSTM layers (paper: ``2``).
        dropout_rate: Primary dropout rate (DDC: ``0.5``, ITGPT: ``0.1``).
        use_bag_of_arrows: Use 17-dim DDC bag-of-arrows input instead of a
            learned token embedding for LSTM models.
        use_ddc_aux_head_skip: Project per-step causal ``aux`` through a direct
            residual MLP into DDC's LSTM output before the classification head
            so motif, accent, and hold-state cues bypass LSTM bottlenecking
            (default ``False``).
        ddc_aux_head_skip_dim: Hidden width of the DDC aux-head skip
            projection (default ``128``).
        convlstm_filters: Two-layer ConvLSTM filter counts for DDCL (``8, 16``).
        fc_dims: Post-concatenation MLP hidden dims for DDCL (``512, 256``).
        fc_dropout: Dropout after each DDCL FC layer (``0.5``).
        lstm_dropout: Dropout after DDCL LSTM layers (``0.2``).
        use_cnn_audio: Replace DDCL ConvLSTM branches with center-step CNN
            (recreates the ``DDC + CNN`` ablation from DDCL Table 2).
        use_ddcl_future_rhythm: Fuse future placement-known rhythm scalars
            (``delta_beat_prev``, ``delta_beat_next``, ``beat_phase``) over
            ``ddcl_audio_steps`` future steps in DDCL.
        use_ddcl_target_aux_skip: Project target-step ``aux[:, -1, :]`` through
            a direct residual linear branch into DDCL's fusion MLP so motif,
            accent, and hold-state cues bypass the LSTM bottleneck.
        ddcl_target_aux_skip_dim: Hidden width of the DDCL target-aux skip
            projection (default ``64``).
        d_model: Transformer width for ITGPT (``256``).
        n_heads: Attention head count for ITGPT (``8``).
        n_audio_layers: Self-attention layers over per-step encoded audio (``2``).
        n_pre_cross_layers: Causal self-attention layers before cross-attn (``6``).
        n_cross_layers: Step-to-audio cross-attention layers (``2``).
        n_post_cross_layers: Causal self-attention layers after cross-attn (``6``).
        cnn_hidden: Base CNN channels for ITGPT log-mel encoder (``32``; final
            conv produces ``4 * cnn_hidden = d_model // 2``).
        use_rvq: Enable 4-codebook SoundStream-style RVQ in ITGPT audio encoder.
        rvq_num_quantizers: Number of residual codebooks (ITGPT: ``4``).
        rvq_codebook_size: Entries per codebook (``256``).
        rvq_commitment_weight: Commitment loss weight (``0.25``).
        use_small_audio_encoder: Use ``ITGPTs`` convolutional downsampler
            instead of RVQ + local Transformer encoder.
        use_mert_attack_sustain: Use pre/post onset attack-sustain mean pool
            for ITGPT MERT audio inputs instead of conv + attention pooling.
        use_abs_pos: Add learned absolute ``step_pos`` / ``audio_pos``
            embeddings in ITGPT (set ``False`` for strict T5 relative-bias
            translation invariance).
        use_aligned_audio_fusion: Inject step-aligned ``audio_ctx[t]`` directly
            into decoder state ``h[t]`` and add T5 relative position bias to
            cross-attention blocks (StepCOVNet upgrade; default ``False`` for
            paper-faithful ITGPT).
        use_factored_step_input: Add 17-dim 4-panel bag-of-arrows projection
            onto ITGPT step token embeddings and carry ``step_aux`` FiLM into
            post-cross layers (StepCOVNet upgrade; default ``False``).
        use_itgpt_aux_head_skip: Project causal decoder ``step_aux`` through a
            direct residual MLP into ITGPT's final ``d_model`` representation
            before the classification heads so motif, accent, and hold-state
            cues bypass deep-layer attenuation (default ``False``).
        itgpt_aux_head_skip_dim: Hidden width of the ITGPT aux-head skip
            projection (default ``128``).
        audio_dropout: Extra dropout applied to audio encoder inputs and aligned
            audio fusion (``0.0`` falls back to ``dropout_rate``).
        prophetnet_horizons: Number of multi-step prediction heads during
            training (ITGPT: ``4``; ``1`` disables ProphetNet curriculum).
        history_dropout_max: Maximum fraction of step history blanked during
            training (ITGPT: ``0.2``).
        history_dropout_warmup_steps: Optimizer steps to linearly ramp step
            history dropout from ``0`` to ``history_dropout_max``.
        jump_history_dropout_prob: Independent dropout probability in ``[0, 1]``
            applied to jump tokens in decoder history during ITGPT training
            (50% constituent single-tap corruption, 50% ``START_TOKEN_ID`` mask;
            ``0.0`` disables).
        hold_history_dropout_prob: Independent sequence-level probability in
            ``[0, 1]`` to replace hold spans in decoder history with tap-only
            history (``2 -> 1``, ``3 -> 0`` / ``START_TOKEN_ID``), refreshing
            ``hold_state_slice`` and masking only steps whose active hold state
            changed so non-overlapped ``HoldStart`` targets remain legally
            supervised (``0.0`` disables bit-exact).
        mert_dim: Feature width for MERT audio embeddings (default
            ``constants.MERT_DIM`` = ``1024``).
        ddcl_mert_hidden_dim: Hidden width for each DDCL MERT bidirectional
            LSTM branch (default ``256``).
        use_motif_v3_attention: Enable learned multi-candidate cross-attention
            over all ``K`` causal Motif v3 candidates (default ``False``).
        use_motif_v3_pointer_copy: Enable causal Klein-4 pointer-generator copy
            logit gate from Motif v3 candidates directly into 256-class logits
            (default ``False``).
        motif_v3_dim: Hidden projection width inside the Motif v3 candidate
            cross-attention and pointer-copy head (default ``64``).
        use_biaudio_encoder: Enable 2-layer bidirectional Transformer encoder
            over non-autoregressive ``audio_aux_indices`` (strictly excluding
            arrow/hold/foot/motif labels) fused causally into decoder steps
            (default ``False``).
        biaudio_layers: Layer count for the optional bidirectional audio-rhythm
            step encoder (default ``2``).
        biaudio_dim: Optional hidden width for the DDC bidirectional
            audio-rhythm step encoder (``0`` preserves legacy ``lstm_units``,
            default ``0``).
        use_ddc_step_mert: Project pre-pooled ``(2, D)`` pre/post onset MERT
            step features into :class:`DdcSelectionModel` LSTM input and
            optional BiAudio context (default ``False``).
        ddc_step_mert_dim: Hidden projection width for ``use_ddc_step_mert``
            (default ``128``).
        ddc_step_mert_bottleneck_dim: Optional compact bottleneck width
            (``> 0``) for ``use_ddc_step_mert`` using ``Linear(2*D -> B) +
            LayerNorm(B) + GELU + Dropout`` directly into LSTM/BiAudio; ``0``
            preserves the legacy projection (default ``0``).
        ddc_step_mert_dropout: Dropout applied to projected step MERT features
            in :class:`DdcSelectionModel` (default ``0.3``).
        use_causal_song_memory: Enable end-to-end learned causal song
            memory attention + Klein-4 equivariant pointer-copy logit bias for
            ``ddc``, ``ddcl``, ``itgpt``, ``gla_hybrid``, ``k4_gla``,
            ``k4_deltanet``, and ``k4_itgpt`` models (default ``False``).
        causal_song_memory_dim: Hidden width inside
            :class:`FullSongCausalMemoryHead` (default ``64``).
        mtp_horizons: Number of auxiliary multi-token prediction heads
            (``t+1 .. t+K``) added to ``ddc`` and ``ddcl`` models during
            training (default ``0`` disables MTP heads).
        use_k4_equivariant_head: Replace dense ``Linear(d, 256)`` output heads
            with orbit-shared :class:`K4EquivariantHead` (default ``False``).
        n_layers: Number of causal decoder layers for ``gla_hybrid``,
            ``k4_gla``, and ``k4_deltanet`` (default ``9``).
        gla_chunk_size: Intra-chunk matmul size for ``gla_hybrid``,
            ``k4_gla`` ``ChunkedGatedLinearAttention``, and ``k4_deltanet``
            ``ChunkedGatedDeltaNet`` (default ``16``).
        gla_local_window: Sliding-window causal self-attention radius for
            ``gla_hybrid``, ``k4_gla``, and ``k4_deltanet`` local attention
            blocks (default ``32``).
        gla_local_every: Interval between local attention layers in the
            ``gla_hybrid``, ``k4_gla``, and ``k4_deltanet`` stack (default
            ``3`` -> 2:1 GLA/DeltaNet:LocalAttn).
        k4_gla_cross_every: Optional interval between shared-audio K4
            cross-attention sublayers interleaved into ``k4_gla`` and
            ``k4_deltanet`` (default ``0`` disables cross-attention for backward
            compatibility).
        ddcl_attn_layers: Number of causal RoPE self-attention + K4 cross-stream
            mixing blocks applied after ``step_lstm`` in ``k4_ddcl`` (default
            ``0`` disables for backward compatibility).
        ddcl_attn_heads: Attention head count per K4 stream inside
            ``ddcl_attn_layers`` blocks (default ``8``).
    """

    model_type: str = constants.MODEL_TYPE_DDC
    lstm_units: int = 128
    lstm_layers: int = 2
    dropout_rate: float = 0.5
    use_bag_of_arrows: bool = True
    use_ddc_aux_head_skip: bool = False
    ddc_aux_head_skip_dim: int = 128
    convlstm_filters: tuple[int, int] = (8, 16)
    fc_dims: tuple[int, int] = (512, 256)
    fc_dropout: float = 0.5
    lstm_dropout: float = 0.2
    use_cnn_audio: bool = False
    use_ddcl_future_rhythm: bool = False
    use_ddcl_target_aux_skip: bool = False
    ddcl_target_aux_skip_dim: int = 64
    d_model: int = 256
    n_heads: int = 8
    n_audio_layers: int = 2
    n_pre_cross_layers: int = 6
    n_cross_layers: int = 2
    n_post_cross_layers: int = 6
    cnn_hidden: int = 32
    use_rvq: bool = True
    rvq_num_quantizers: int = 4
    rvq_codebook_size: int = 256
    rvq_commitment_weight: float = 0.25
    use_small_audio_encoder: bool = False
    use_mert_attack_sustain: bool = False
    use_abs_pos: bool = True
    use_aligned_audio_fusion: bool = False
    use_factored_step_input: bool = False
    use_itgpt_aux_head_skip: bool = False
    itgpt_aux_head_skip_dim: int = 128
    audio_dropout: float = 0.0
    prophetnet_horizons: int = constants.ITGPT_PROPHETNET_HORIZONS
    history_dropout_max: float = 0.2
    history_dropout_warmup_steps: int = 2000
    jump_history_dropout_prob: float = 0.0
    hold_history_dropout_prob: float = 0.0
    mert_dim: int = constants.MERT_DIM
    ddcl_mert_hidden_dim: int = 256
    use_motif_v3_attention: bool = False
    use_motif_v3_pointer_copy: bool = False
    motif_v3_dim: int = 64
    use_biaudio_encoder: bool = False
    biaudio_layers: int = 2
    biaudio_dim: int = 0
    use_ddc_step_mert: bool = False
    ddc_step_mert_dim: int = 128
    ddc_step_mert_bottleneck_dim: int = 0
    ddc_step_mert_dropout: float = 0.3
    use_causal_song_memory: bool = False
    causal_song_memory_dim: int = 64
    mtp_horizons: int = 0
    use_k4_equivariant_head: bool = False
    n_layers: int = 9
    gla_chunk_size: int = 16
    gla_local_window: int = 32
    gla_local_every: int = 3
    k4_gla_cross_every: int = 0
    ddcl_attn_layers: int = 0
    ddcl_attn_heads: int = 8
    use_hold_duration_head: bool = False
    use_roll_head: bool = False

    def __post_init__(self) -> None:
        self.model_type = str(self.model_type).strip().lower()
        _serde.require_choice(
            "model_type", self.model_type, constants.VALID_MODEL_TYPES
        )
        self.convlstm_filters = (
            int(self.convlstm_filters[0]),
            int(self.convlstm_filters[1]),
        )
        self.fc_dims = (int(self.fc_dims[0]), int(self.fc_dims[1]))
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        self.use_ddc_step_mert = bool(self.use_ddc_step_mert)
        self.use_causal_song_memory = bool(self.use_causal_song_memory)
        self.use_k4_equivariant_head = bool(self.use_k4_equivariant_head)
        self.use_hold_duration_head = bool(self.use_hold_duration_head)
        self.use_roll_head = bool(self.use_roll_head)
        coerce_and_check_bounds(
            self,
            int,
            _serde.require_ge,
            (
                ("ddc_aux_head_skip_dim", 1),
                ("ddcl_target_aux_skip_dim", 1),
                ("itgpt_aux_head_skip_dim", 1),
                ("prophetnet_horizons", 1),
                ("mert_dim", 1),
                ("ddcl_mert_hidden_dim", 1),
                ("motif_v3_dim", 1),
                ("biaudio_layers", 1),
                ("biaudio_dim", 0),
                ("ddc_step_mert_dim", 1),
                ("ddc_step_mert_bottleneck_dim", 0),
                ("causal_song_memory_dim", 1),
                ("mtp_horizons", 0),
                ("n_layers", 1),
                ("gla_chunk_size", 1),
                ("gla_local_window", 1),
                ("gla_local_every", 1),
                ("k4_gla_cross_every", 0),
                ("ddcl_attn_layers", 0),
                ("ddcl_attn_heads", 1),
            ),
        )
        self.jump_history_dropout_prob = float(self.jump_history_dropout_prob)
        _serde.require_in_range(
            "jump_history_dropout_prob",
            self.jump_history_dropout_prob,
            0.0,
            1.0,
            inclusive_high=True,
        )
        self.hold_history_dropout_prob = float(self.hold_history_dropout_prob)
        _serde.require_in_range(
            "hold_history_dropout_prob",
            self.hold_history_dropout_prob,
            0.0,
            1.0,
            inclusive_high=True,
        )
        coerce_and_check_bounds(
            self,
            float,
            _serde.require_in_range,
            (
                ("history_dropout_max", 0.0, 1.0),
                ("ddc_step_mert_dropout", 0.0, 1.0),
            ),
        )
        if self.model_type in (
            constants.MODEL_TYPE_K4_GLA,
            constants.MODEL_TYPE_K4_DELTANET,
            constants.MODEL_TYPE_K4_ITGPT,
        ) and (int(self.d_model) < 16 or int(self.d_model) % 4 != 0):
            raise ValueError(
                f"d_model must be >= 16 and divisible by 4 for model_type={self.model_type!r}, "
                f"got {self.d_model}"
            )
        if self.model_type == constants.MODEL_TYPE_K4_DDCL:
            if int(self.lstm_units) < 16 or int(self.lstm_units) % 4 != 0:
                raise ValueError(
                    "lstm_units must be >= 16 and divisible by 4 for model_type='k4_ddcl', "
                    f"got {self.lstm_units}"
                )
            if (
                self.ddcl_attn_layers > 0
                and (int(self.lstm_units) // 4) % self.ddcl_attn_heads != 0
            ):
                raise ValueError(
                    "(lstm_units // 4) must be divisible by ddcl_attn_heads when "
                    f"ddcl_attn_layers > 0, got lstm_units={self.lstm_units} and "
                    f"ddcl_attn_heads={self.ddcl_attn_heads}"
                )
            if (
                int(self.fc_dims[0]) < 16
                or int(self.fc_dims[0]) % 4 != 0
                or int(self.fc_dims[1]) < 16
                or int(self.fc_dims[1]) % 4 != 0
            ):
                raise ValueError(
                    "fc_dims entries must be >= 16 and divisible by 4 for model_type='k4_ddcl', "
                    f"got {self.fc_dims}"
                )


def uses_motif_v3(
    dataset_config: config_dataset.SelectionDatasetConfig,
    model_config: SelectionModelConfig,
) -> bool:
    """Return True when Motif v3 candidate tensors and head are active.

    Args:
        dataset_config: Dataset feature configuration.
        model_config: Model architecture configuration.

    Returns:
        True when Motif v3 candidate attention or pointer-copy is active.
    """
    return bool(
        dataset_config.use_motif_input
        and (
            dataset_config.motif_version >= 3
            or model_config.use_motif_v3_attention
            or model_config.use_motif_v3_pointer_copy
        )
    )


def effective_motif_top_k(
    dataset_config: config_dataset.SelectionDatasetConfig,
    model_config: SelectionModelConfig,
) -> int:
    """Return candidate pool size ``K`` required by ``dataset_config`` and ``model_config``.

    Args:
        dataset_config: Dataset feature configuration.
        model_config: Model architecture configuration.

    Returns:
        Positive candidate pool size ``K``.
    """
    if uses_motif_v3(dataset_config, model_config):
        return int(dataset_config.motif_top_k or constants.DEFAULT_MOTIF_V3_TOP_K)
    return dataset_config.active_motif_top_k


def effective_motif_v3_num_candidates(
    dataset_config: config_dataset.SelectionDatasetConfig,
    model_config: SelectionModelConfig,
) -> int:
    """Return total Motif v3 candidate rows per step including ``prev_cont`` slots.

    Args:
        dataset_config: Dataset feature configuration.
        model_config: Model architecture configuration.

    Returns:
        Positive number of Motif v3 candidate rows per step.
    """
    base_k = effective_motif_top_k(dataset_config, model_config)
    if uses_motif_v3(dataset_config, model_config) and (
        dataset_config.use_motif_v3_prev_cont
    ):
        return base_k + constants.MOTIF_V3_PREV_CONT_SLOTS
    return base_k


def effective_motif_v3_cand_dim(
    dataset_config: config_dataset.SelectionDatasetConfig,
    model_config: SelectionModelConfig | None = None,
) -> int:
    """Return per-candidate Motif v3 feature width (``55`` or ``59``).

    Args:
        dataset_config: Dataset feature configuration.
        model_config: Optional model architecture configuration.

    Returns:
        Per-candidate feature dimension (``59`` when ``use_motif_v3_rhythm_context``
        is enabled alongside Motif v3, else ``55``).
    """
    v3_active = (
        uses_motif_v3(dataset_config, model_config)
        if model_config is not None
        else bool(dataset_config.use_motif_input)
    )
    if v3_active and dataset_config.use_motif_v3_rhythm_context:
        return constants.MOTIF_V3_CAND_PLUS_DIM
    return constants.MOTIF_V3_CAND_DIM


__all__ = [
    "SelectionModelConfig",
    "effective_motif_top_k",
    "effective_motif_v3_cand_dim",
    "effective_motif_v3_num_candidates",
    "uses_motif_v3",
]
