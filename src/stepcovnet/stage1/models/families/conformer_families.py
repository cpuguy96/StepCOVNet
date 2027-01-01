"""RoPE Macaron-Conformer, BiGLA-Conformer, and DeltaNet-Conformer placement models."""

from __future__ import annotations

import torch
from torch import nn

from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.stage1 import constants
from stepcovnet.stage1.models.baselines import transformer
from stepcovnet.stage1.models.families import (
    base_model,
    common,
    conformer_blocks,
    subbeat_encoder,
)


class BaseConformerFamily(base_model.BaseStage1PlacementModel):
    """Shared frontend, block backbone, and ``24 -> 48`` skip for Family C."""

    def _init_conformer_family(
        self,
        *,
        arch_name: str,
        d_model: int,
        n_heads: int,
        n_layers: int,
        cnn_hidden: int,
        dropout_rate: float,
        drop_path_rate: float,
        cond_dim: int,
        d_skip: int,
        conformer_interval: int,
        gla_chunk_size: int,
        audio_feature_type: str,
        n_frames_per_beat: int,
        feature_dim: int,
        n_mert_layers: int,
        mert_time_mask_max_frames: int,
        mert_channel_dropout: float,
        mert_time_mask_preserve_downbeat: bool,
        beat_aux_head: bool,
        difficulty_source: str,
        use_song_progress: bool,
        use_beat_this_activations: bool,
        beat_this_channels: str,
        hold_event_head: bool,
        hold_event_temporal_conv: bool,
        use_audio_context: bool,
        hold_active_head: bool = False,
        jump_event_head: bool = False,
        use_subbeat_skip: bool = True,
        subbeat_skip_multiscale: bool = False,
        subbeat_skip_film: bool = False,
        self_cond_prob: float = 0.0,
        self_cond_dropout: float = 0.40,
        self_cond_mask_top_ratio: float = 0.0,
        use_transient_stream: bool = False,
        transient_dim: int = ddcl_constants.TRANSIENT_FEATURE_DIM,
        use_acoustic_novelty: bool = False,
        beat_vocab_size: int = 0,
        beat_cardinality_head: bool = False,
        beat_transition_head: bool = False,
        use_global_song_style: bool = False,
        use_hierarchical_cascade: bool = False,
        secondary_feature_dim: int = 0,
        tertiary_feature_dim: int = 0,
        use_frame_ssl_attention: bool = False,
        subslot_offset_head: bool = False,
        use_hold_duration_head: bool = False,
        preserve_primary_layers: bool = False,
        fp32_autocast_heads: bool = False,
        use_struct_bar: bool = False,
    ) -> None:
        if d_model < 4 or n_heads < 1 or d_model % n_heads != 0:
            raise ValueError(f"n_heads must divide d_model, got {n_heads}, {d_model}")
        if (d_model // n_heads) % 2 != 0:
            raise ValueError(
                f"head_dim must be even for RoPE, got {d_model // n_heads}"
            )
        if n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {n_layers}")
        if not 0.0 <= float(drop_path_rate) < 1.0:
            raise ValueError(f"drop_path_rate must be in [0, 1), got {drop_path_rate}")
        if d_skip < 4:
            raise ValueError(f"d_skip must be >= 4, got {d_skip}")
        if conformer_interval < 0:
            raise ValueError(
                f"conformer_interval must be >= 0, got {conformer_interval}"
            )

        self._arch_name = arch_name
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.drop_path_rate = float(drop_path_rate)
        self.d_skip = int(d_skip)
        self.conformer_interval = int(conformer_interval)
        self.gla_chunk_size = int(gla_chunk_size)
        self.use_subbeat_skip = bool(use_subbeat_skip)
        self.subbeat_skip_multiscale = bool(subbeat_skip_multiscale)
        self.subbeat_skip_film = bool(subbeat_skip_film)

        self._validate_and_init_common(
            sub_width=self.d_model,
            beat_width=self.d_model,
            cnn_hidden=cnn_hidden,
            dropout_rate=dropout_rate,
            audio_feature_type=audio_feature_type,
            n_frames_per_beat=n_frames_per_beat,
            feature_dim=feature_dim,
            n_mert_layers=n_mert_layers,
            mert_time_mask_max_frames=mert_time_mask_max_frames,
            mert_channel_dropout=mert_channel_dropout,
            mert_time_mask_preserve_downbeat=mert_time_mask_preserve_downbeat,
            beat_aux_head=beat_aux_head,
            difficulty_source=difficulty_source,
            use_song_progress=use_song_progress,
            use_beat_this_activations=use_beat_this_activations,
            beat_this_channels=beat_this_channels,
            hold_event_head=hold_event_head,
            hold_event_temporal_conv=hold_event_temporal_conv,
            hold_active_head=hold_active_head,
            jump_event_head=jump_event_head,
            use_audio_context=use_audio_context,
            use_transient_stream=use_transient_stream,
            transient_dim=transient_dim,
            use_acoustic_novelty=use_acoustic_novelty,
            cond_dim=cond_dim,
            beat_vocab_size=beat_vocab_size,
            beat_cardinality_head=beat_cardinality_head,
            beat_transition_head=beat_transition_head,
            secondary_feature_dim=secondary_feature_dim,
            tertiary_feature_dim=tertiary_feature_dim,
            use_frame_ssl_attention=use_frame_ssl_attention,
            subslot_offset_head=subslot_offset_head,
            use_hold_duration_head=use_hold_duration_head,
            preserve_primary_layers=preserve_primary_layers,
            fp32_autocast_heads=fp32_autocast_heads,
            use_struct_bar=use_struct_bar,
        )

        self.sub_frontend = nn.ModuleList(
            [
                common.MaskedDilatedConvBlock(
                    self.d_model, kernel_size=5, dilation=1, dropout=self.dropout_rate
                ),
                common.MaskedDilatedConvBlock(
                    self.d_model, kernel_size=5, dilation=2, dropout=self.dropout_rate
                ),
            ]
        )
        self.pool24 = nn.Conv1d(
            self.d_model,
            self.d_model,
            kernel_size=self.subbeat_frames_out,
            stride=self.subbeat_frames_out,
            bias=False,
        )
        common.init_linear_or_conv(self.pool24)
        self.pool_norm = transformer.ItgptRmsNorm(self.d_model)

        self.blocks = conformer_blocks.build_bigla_conformer_blocks(
            self.d_model,
            self.n_heads,
            self.cond_dim,
            n_layers=self.n_layers,
            conformer_interval=self.conformer_interval,
            gla_chunk_size=self.gla_chunk_size,
            dropout_rate=self.dropout_rate,
            drop_path_rate=self.drop_path_rate,
            force_conformer=(self._arch_name == common.ARCH_CONFORMER),
            use_deltanet=(self._arch_name == common.ARCH_DELTANET_CONFORMER),
        )
        self.conv_head = common.MaskedConvHead(self.d_model, self.dropout_rate)
        self.onset_head = nn.Linear(self.d_model, constants.N_SLOTS)
        common.init_linear_or_conv(self.onset_head)
        self.subbeat_skip: subbeat_encoder.SubBeatSkipHead | None = (
            subbeat_encoder.SubBeatSkipHead(
                self.d_model,
                self.d_model,
                d_skip=self.d_skip,
                n_frames=self.subbeat_frames_out,
                multiscale=self.subbeat_skip_multiscale,
                use_film=self.subbeat_skip_film,
                cond_dim=self.cond_dim,
                transient_dim=(self.d_model if self.use_transient_stream else 0),
            )
            if self.use_subbeat_skip
            else None
        )
        self._init_self_conditioning(
            beat_width=self.d_model,
            self_cond_prob=self_cond_prob,
            self_cond_dropout=self_cond_dropout,
            self_cond_mask_top_ratio=self_cond_mask_top_ratio,
        )
        self._init_global_song_style(
            beat_width=self.d_model,
            use_global_song_style=use_global_song_style,
        )
        self._init_hierarchical_cascade(
            beat_width=self.d_model,
            use_hierarchical_cascade=use_hierarchical_cascade,
        )

    def encode_audio_prefix(
        self, inputs: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor | None]:
        """Encode chart-invariant sub-beat and beat-pooled audio representations."""
        (
            hidden,
            beat_ctx,
            beat_mask,
            _,
            transient_feat,
            transient_feat48,
        ) = self._encode_subbeat_inputs(inputs)
        batch_size, n_beats = beat_mask.shape
        n_f = self.subbeat_frames_out
        m_24 = common.expand_beat_mask(beat_mask, n_f).to(hidden.dtype)
        m_1 = beat_mask.to(dtype=hidden.dtype).unsqueeze(-1)
        h24 = hidden.reshape(batch_size, n_beats * n_f, self.d_model)
        common.mark_dynamic_dims(m_24, (0, 1))
        for blk in self.sub_frontend:
            common.mark_dynamic_dims(h24, (0, 1))
            h24 = blk(h24, m_24)
        h_sub24 = h24.reshape(batch_size, n_beats, n_f, self.d_model)

        global_h = (
            self.pool_norm(common.pool_subbeat_conv1d(h24, self.pool24, m_sub=m_24))
            * m_1
        )
        global_h = self._add_beat_audio_context(global_h, inputs, beat_ctx, beat_mask)
        global_h = self._add_song_progress(global_h, inputs, beat_mask)
        audio = inputs["audio"]
        audio_nonzero = common.any_nonzero(audio, start_dim=2)
        return {
            "global_h": global_h,
            "h_sub24": h_sub24,
            "beat_mask": beat_mask,
            "audio_nonzero": audio_nonzero,
            "transient_feat": transient_feat,
            "transient_feat48": transient_feat48,
        }

    def _forward_from_audio_prefix_with_draft(
        self,
        prefix: dict[str, torch.Tensor | None],
        bpm: torch.Tensor,
        difficulty: torch.Tensor,
        draft_probs: torch.Tensor | None = None,
        *,
        parent_probs: torch.Tensor | None = None,
        parent_density: torch.Tensor | None = None,
        has_parent: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        """Run difficulty/BPM-conditioned suffix from a cached audio prefix."""
        global_h = prefix["global_h"]
        h_sub24 = prefix["h_sub24"]
        beat_mask = prefix["beat_mask"]
        audio_nonzero = prefix["audio_nonzero"]
        assert (
            global_h is not None
            and h_sub24 is not None
            and beat_mask is not None
            and audio_nonzero is not None
        )
        transient_feat = prefix.get("transient_feat")
        transient_feat48 = prefix.get("transient_feat48")
        batch_size = int(bpm.shape[0])
        if int(global_h.shape[0]) != batch_size:
            n_beats = int(global_h.shape[1])
            global_h = global_h.expand(batch_size, n_beats, -1).contiguous()
            h_sub24 = h_sub24.expand(batch_size, n_beats, -1, -1).contiguous()
            beat_mask = beat_mask.expand(batch_size, n_beats).contiguous()
            audio_nonzero = audio_nonzero.expand(batch_size, n_beats).contiguous()
            if transient_feat is not None:
                transient_feat = transient_feat.expand(
                    batch_size, n_beats, -1, -1
                ).contiguous()
            if transient_feat48 is not None:
                transient_feat48 = transient_feat48.expand(
                    batch_size, n_beats, -1, -1
                ).contiguous()

        _, joint_cond = self.cond_encoder(bpm, difficulty)
        global_h = self._apply_draft_conditioning(
            global_h, draft_probs, beat_mask, None, audio_nonzero=audio_nonzero
        )
        global_h = self._apply_parent_beat_conditioning(
            global_h,
            parent_probs,
            child_density=difficulty,
            parent_density=parent_density,
            bpm=bpm,
            beat_mask=beat_mask,
            audio_nonzero=audio_nonzero,
            has_parent=has_parent,
        )

        attn_mask = common.build_sdpa_mask(beat_mask)
        common.mark_dynamic_dims(joint_cond, 0)
        common.mark_dynamic_dims(beat_mask, (0, 1))
        common.mark_dynamic_dims(attn_mask, (0, 2, 3))
        for blk in self.blocks:
            common.mark_dynamic_dims(global_h, (0, 1))
            global_h = blk(
                global_h,
                joint_cond,
                valid_mask=beat_mask,
                attn_mask=attn_mask,
            )
        common.mark_dynamic_dims(global_h, (0, 1))
        global_h = self.conv_head(global_h, beat_mask)

        logits = common.fp32_linear(global_h, self.onset_head)
        if self.subbeat_skip is not None:
            common.mark_dynamic_dims(h_sub24, (0, 1))
            common.mark_dynamic_dims(global_h, (0, 1))
            common.mark_dynamic_dims(beat_mask, (0, 1))
            common.mark_dynamic_dims(joint_cond, 0)
            common.mark_dynamic_dims(transient_feat, (0, 1))
            common.mark_dynamic_dims(transient_feat48, (0, 1))
            logits = logits + self.subbeat_skip(
                h_sub24,
                global_h,
                beat_mask,
                cond=joint_cond,
                transient_feat=transient_feat,
                transient_feat48=transient_feat48,
            )
        logits = self._add_slot48_transient_logits(
            logits, h_sub24, transient_feat48, beat_mask
        )
        return self._apply_aux_heads(
            logits,
            global_h,
            beat_mask=beat_mask,
            audio_nonzero=audio_nonzero,
            parent_probs=parent_probs,
            parent_density=parent_density,
            child_density=difficulty,
            bpm=bpm,
            has_parent=has_parent,
        )

    def forward_from_audio_prefix(
        self,
        prefix: dict[str, torch.Tensor | None],
        *,
        bpm: torch.Tensor,
        difficulty: torch.Tensor,
        draft_probs: torch.Tensor | None = None,
        parent_probs: torch.Tensor | None = None,
        parent_density: torch.Tensor | None = None,
        has_parent: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        """Run conditioned suffix (with self-conditioning) from ``encode_audio_prefix``."""
        beat_mask = prefix["beat_mask"]
        audio_nonzero = prefix["audio_nonzero"]
        assert beat_mask is not None and audio_nonzero is not None
        batch_size = int(bpm.shape[0])
        bm_b = (
            beat_mask.expand(batch_size, -1).contiguous()
            if int(beat_mask.shape[0]) != batch_size
            else beat_mask
        )
        anz_b = (
            audio_nonzero.expand(batch_size, -1).contiguous()
            if int(audio_nonzero.shape[0]) != batch_size
            else audio_nonzero
        )
        return self._run_with_self_conditioning(
            {"beat_mask": bm_b},
            lambda draft: self._forward_from_audio_prefix_with_draft(
                prefix,
                bpm,
                difficulty,
                draft,
                parent_probs=parent_probs,
                parent_density=parent_density,
                has_parent=has_parent,
            ),
            draft_probs=draft_probs,
            audio_nonzero=anz_b,
        )

    def _forward_with_draft(
        self,
        inputs: dict[str, torch.Tensor],
        draft_probs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        """Run one Conformer / BiGLA-Conformer pass with optional draft probs."""
        prefix = self.encode_audio_prefix(inputs)
        return self._forward_from_audio_prefix_with_draft(
            prefix,
            inputs["bpm"],
            inputs["difficulty"],
            draft_probs,
            parent_probs=inputs.get("parent_probs"),
            parent_density=inputs.get("parent_density"),
            has_parent=inputs.get("has_parent"),
        )


class Stage1Conformer(BaseConformerFamily):
    """Orthogonal Family C: RoPE Macaron-Conformer with AdaLN-Zero and 24->48 skip.

    Attributes:
        d_model: Model hidden width.
        n_heads: Attention heads.
        n_layers: Number of Macaron RoPE-Conformer blocks.
        drop_path_rate: Stochastic depth rate at final block.
        cond_dim: Bottleneck conditioning width.
    """

    def __init__(
        self,
        *,
        d_model: int = constants.D_MODEL,
        n_heads: int = constants.N_HEADS,
        n_layers: int = constants.N_ENC_LAYERS,
        cnn_hidden: int = constants.CNN_HIDDEN,
        dropout_rate: float = constants.DROPOUT_RATE,
        drop_path_rate: float = 0.10,
        cond_dim: int = 64,
        d_skip: int = 64,
        audio_feature_type: str = ddcl_constants.AUDIO_FEATURE_MERT,
        n_frames_per_beat: int = constants.CNN_FRAMES_OUT,
        feature_dim: int = ddcl_constants.MERT_FEATURE_DIM,
        n_mert_layers: int = 1,
        mert_time_mask_max_frames: int = 0,
        mert_channel_dropout: float = 0.0,
        mert_time_mask_preserve_downbeat: bool = False,
        beat_aux_head: bool = False,
        difficulty_source: str = constants.DIFFICULTY_SOURCE_METER,
        use_song_progress: bool = False,
        use_beat_this_activations: bool = False,
        beat_this_channels: str = constants.BEAT_THIS_CHANNELS_BOTH,
        hold_event_head: bool = False,
        hold_event_temporal_conv: bool = False,
        hold_active_head: bool = False,
        jump_event_head: bool = False,
        use_audio_context: bool = True,
        use_transient_stream: bool = False,
        transient_dim: int = ddcl_constants.TRANSIENT_FEATURE_DIM,
        use_acoustic_novelty: bool = False,
        beat_vocab_size: int = 0,
        beat_cardinality_head: bool = False,
        beat_transition_head: bool = False,
        use_subbeat_skip: bool = True,
        subbeat_skip_multiscale: bool = False,
        subbeat_skip_film: bool = False,
        use_global_song_style: bool = False,
        use_hierarchical_cascade: bool = False,
        secondary_feature_dim: int = 0,
        tertiary_feature_dim: int = 0,
        use_frame_ssl_attention: bool = False,
        subslot_offset_head: bool = False,
        use_hold_duration_head: bool = False,
        preserve_primary_layers: bool = False,
        fp32_autocast_heads: bool = False,
        use_struct_bar: bool = False,
    ) -> None:
        super().__init__()
        self._init_conformer_family(
            arch_name=common.ARCH_CONFORMER,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            cnn_hidden=cnn_hidden,
            dropout_rate=dropout_rate,
            drop_path_rate=drop_path_rate,
            cond_dim=cond_dim,
            d_skip=d_skip,
            conformer_interval=1,
            gla_chunk_size=16,
            audio_feature_type=audio_feature_type,
            n_frames_per_beat=n_frames_per_beat,
            feature_dim=feature_dim,
            n_mert_layers=n_mert_layers,
            mert_time_mask_max_frames=mert_time_mask_max_frames,
            mert_channel_dropout=mert_channel_dropout,
            mert_time_mask_preserve_downbeat=mert_time_mask_preserve_downbeat,
            beat_aux_head=beat_aux_head,
            difficulty_source=difficulty_source,
            use_song_progress=use_song_progress,
            use_beat_this_activations=use_beat_this_activations,
            beat_this_channels=beat_this_channels,
            hold_event_head=hold_event_head,
            hold_event_temporal_conv=hold_event_temporal_conv,
            hold_active_head=hold_active_head,
            jump_event_head=jump_event_head,
            use_audio_context=use_audio_context,
            use_transient_stream=use_transient_stream,
            transient_dim=transient_dim,
            use_acoustic_novelty=use_acoustic_novelty,
            use_subbeat_skip=use_subbeat_skip,
            subbeat_skip_multiscale=subbeat_skip_multiscale,
            subbeat_skip_film=subbeat_skip_film,
            beat_vocab_size=beat_vocab_size,
            beat_cardinality_head=beat_cardinality_head,
            beat_transition_head=beat_transition_head,
            use_global_song_style=use_global_song_style,
            use_hierarchical_cascade=use_hierarchical_cascade,
            secondary_feature_dim=secondary_feature_dim,
            tertiary_feature_dim=tertiary_feature_dim,
            use_frame_ssl_attention=use_frame_ssl_attention,
            subslot_offset_head=subslot_offset_head,
            use_hold_duration_head=use_hold_duration_head,
            preserve_primary_layers=preserve_primary_layers,
            fp32_autocast_heads=fp32_autocast_heads,
            use_struct_bar=use_struct_bar,
        )

    def model_config(self) -> dict[str, object]:
        """Return JSON-serializable constructor kwargs for checkpointing."""
        return {
            "arch": common.ARCH_CONFORMER,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "drop_path_rate": self.drop_path_rate,
            "d_skip": self.d_skip,
            "use_subbeat_skip": self.use_subbeat_skip,
            "subbeat_skip_multiscale": self.subbeat_skip_multiscale,
            "subbeat_skip_film": self.subbeat_skip_film,
            **self._common_model_config(),
        }


class Stage1BiGLAConformer(BaseConformerFamily):
    """Orthogonal Family C-Alt: 2:1 Bidirectional GLA + RoPE-Conformer hybrid.

    Alternates 2 Bidirectional :class:`ChunkedGatedLinearAttention` + Conv
    blocks (``O(L)`` linear recurrence) with 1 RoPE-Conformer block (when
    ``conformer_interval=3``), or pure Bidirectional GLA when
    ``conformer_interval=0``.

    Attributes:
        d_model: Model hidden width.
        n_heads: Attention heads.
        n_layers: Total block depth.
        conformer_interval: Insert RoPE-Conformer every ``k`` blocks (``0`` for pure BiGLA).
        gla_chunk_size: Chunk size for :class:`ChunkedGatedLinearAttention`.
    """

    def __init__(
        self,
        *,
        d_model: int = constants.D_MODEL,
        n_heads: int = constants.N_HEADS,
        n_layers: int = constants.N_ENC_LAYERS,
        cnn_hidden: int = constants.CNN_HIDDEN,
        dropout_rate: float = constants.DROPOUT_RATE,
        drop_path_rate: float = 0.10,
        cond_dim: int = 64,
        d_skip: int = 64,
        conformer_interval: int = 3,
        gla_chunk_size: int = 16,
        audio_feature_type: str = ddcl_constants.AUDIO_FEATURE_MERT,
        n_frames_per_beat: int = constants.CNN_FRAMES_OUT,
        feature_dim: int = ddcl_constants.MERT_FEATURE_DIM,
        n_mert_layers: int = 1,
        mert_time_mask_max_frames: int = 0,
        mert_channel_dropout: float = 0.0,
        mert_time_mask_preserve_downbeat: bool = False,
        beat_aux_head: bool = False,
        difficulty_source: str = constants.DIFFICULTY_SOURCE_METER,
        use_song_progress: bool = False,
        use_beat_this_activations: bool = False,
        beat_this_channels: str = constants.BEAT_THIS_CHANNELS_BOTH,
        hold_event_head: bool = False,
        hold_event_temporal_conv: bool = False,
        hold_active_head: bool = False,
        jump_event_head: bool = False,
        use_audio_context: bool = True,
        use_transient_stream: bool = False,
        transient_dim: int = ddcl_constants.TRANSIENT_FEATURE_DIM,
        use_acoustic_novelty: bool = False,
        beat_vocab_size: int = 0,
        beat_cardinality_head: bool = False,
        beat_transition_head: bool = False,
        use_subbeat_skip: bool = True,
        subbeat_skip_multiscale: bool = False,
        subbeat_skip_film: bool = False,
        self_cond_prob: float = 0.0,
        self_cond_dropout: float = 0.40,
        self_cond_mask_top_ratio: float = 0.0,
        use_global_song_style: bool = False,
        use_hierarchical_cascade: bool = False,
        secondary_feature_dim: int = 0,
        tertiary_feature_dim: int = 0,
        use_frame_ssl_attention: bool = False,
        subslot_offset_head: bool = False,
        preserve_primary_layers: bool = False,
        fp32_autocast_heads: bool = False,
        use_struct_bar: bool = False,
    ) -> None:
        super().__init__()
        self._init_conformer_family(
            arch_name=common.ARCH_BIGLA_CONFORMER,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            cnn_hidden=cnn_hidden,
            dropout_rate=dropout_rate,
            drop_path_rate=drop_path_rate,
            cond_dim=cond_dim,
            d_skip=d_skip,
            conformer_interval=conformer_interval,
            gla_chunk_size=gla_chunk_size,
            audio_feature_type=audio_feature_type,
            n_frames_per_beat=n_frames_per_beat,
            feature_dim=feature_dim,
            n_mert_layers=n_mert_layers,
            mert_time_mask_max_frames=mert_time_mask_max_frames,
            mert_channel_dropout=mert_channel_dropout,
            mert_time_mask_preserve_downbeat=mert_time_mask_preserve_downbeat,
            beat_aux_head=beat_aux_head,
            difficulty_source=difficulty_source,
            use_song_progress=use_song_progress,
            use_beat_this_activations=use_beat_this_activations,
            beat_this_channels=beat_this_channels,
            hold_event_head=hold_event_head,
            hold_event_temporal_conv=hold_event_temporal_conv,
            hold_active_head=hold_active_head,
            jump_event_head=jump_event_head,
            use_audio_context=use_audio_context,
            use_transient_stream=use_transient_stream,
            transient_dim=transient_dim,
            use_acoustic_novelty=use_acoustic_novelty,
            use_subbeat_skip=use_subbeat_skip,
            subbeat_skip_multiscale=subbeat_skip_multiscale,
            subbeat_skip_film=subbeat_skip_film,
            self_cond_prob=self_cond_prob,
            self_cond_dropout=self_cond_dropout,
            self_cond_mask_top_ratio=self_cond_mask_top_ratio,
            beat_vocab_size=beat_vocab_size,
            beat_cardinality_head=beat_cardinality_head,
            beat_transition_head=beat_transition_head,
            use_global_song_style=use_global_song_style,
            use_hierarchical_cascade=use_hierarchical_cascade,
            secondary_feature_dim=secondary_feature_dim,
            tertiary_feature_dim=tertiary_feature_dim,
            use_frame_ssl_attention=use_frame_ssl_attention,
            subslot_offset_head=subslot_offset_head,
            preserve_primary_layers=preserve_primary_layers,
            fp32_autocast_heads=fp32_autocast_heads,
            use_struct_bar=use_struct_bar,
        )

    def model_config(self) -> dict[str, object]:
        """Return JSON-serializable constructor kwargs for checkpointing."""
        cfg: dict[str, object] = {
            "arch": common.ARCH_BIGLA_CONFORMER,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "drop_path_rate": self.drop_path_rate,
            "d_skip": self.d_skip,
            "conformer_interval": self.conformer_interval,
            "use_subbeat_skip": self.use_subbeat_skip,
            "subbeat_skip_multiscale": self.subbeat_skip_multiscale,
            "subbeat_skip_film": self.subbeat_skip_film,
            **self._common_model_config(),
        }
        if self.gla_chunk_size != 16:
            cfg["gla_chunk_size"] = self.gla_chunk_size
        if self.self_cond_prob > 0.0:
            cfg["self_cond_prob"] = self.self_cond_prob
            cfg["self_cond_dropout"] = self.self_cond_dropout
            if self.self_cond_mask_top_ratio > 0.0:
                cfg["self_cond_mask_top_ratio"] = self.self_cond_mask_top_ratio
        return cfg


class Stage1DeltaConformer(BaseConformerFamily):
    """Orthogonal Family D: 2:1 Bidirectional WY Gated DeltaNet + Conformer.

    Alternates 2 Bidirectional :class:`ChunkedGatedDeltaNet` + Conv blocks
    (``O(L)`` Delta-rule state tracking) with 1 RoPE-Conformer block (when
    ``conformer_interval=3``), or pure Bidirectional DeltaNet when
    ``conformer_interval=0``.

    Attributes:
        d_model: Model hidden width.
        n_heads: Attention/DeltaNet heads.
        n_layers: Total block depth.
        conformer_interval: Insert RoPE-Conformer every ``k`` blocks
            (``0`` for pure Bi-DeltaNet).
        gla_chunk_size: WY chunk size for :class:`ChunkedGatedDeltaNet`
            (default ``32``).
    """

    def __init__(
        self,
        *,
        d_model: int = constants.D_MODEL,
        n_heads: int = constants.N_HEADS,
        n_layers: int = constants.N_ENC_LAYERS,
        cnn_hidden: int = constants.CNN_HIDDEN,
        dropout_rate: float = constants.DROPOUT_RATE,
        drop_path_rate: float = 0.10,
        cond_dim: int = 64,
        d_skip: int = 64,
        conformer_interval: int = 3,
        gla_chunk_size: int = 32,
        audio_feature_type: str = ddcl_constants.AUDIO_FEATURE_MERT,
        n_frames_per_beat: int = constants.CNN_FRAMES_OUT,
        feature_dim: int = ddcl_constants.MERT_FEATURE_DIM,
        n_mert_layers: int = 1,
        mert_time_mask_max_frames: int = 0,
        mert_channel_dropout: float = 0.0,
        mert_time_mask_preserve_downbeat: bool = False,
        beat_aux_head: bool = False,
        difficulty_source: str = constants.DIFFICULTY_SOURCE_METER,
        use_song_progress: bool = False,
        use_beat_this_activations: bool = False,
        beat_this_channels: str = constants.BEAT_THIS_CHANNELS_BOTH,
        hold_event_head: bool = False,
        hold_event_temporal_conv: bool = False,
        hold_active_head: bool = False,
        jump_event_head: bool = False,
        use_audio_context: bool = True,
        use_transient_stream: bool = False,
        transient_dim: int = ddcl_constants.TRANSIENT_FEATURE_DIM,
        use_acoustic_novelty: bool = False,
        beat_vocab_size: int = 0,
        beat_cardinality_head: bool = False,
        beat_transition_head: bool = False,
        use_subbeat_skip: bool = True,
        subbeat_skip_multiscale: bool = False,
        subbeat_skip_film: bool = False,
        self_cond_prob: float = 0.0,
        self_cond_dropout: float = 0.40,
        self_cond_mask_top_ratio: float = 0.0,
        use_global_song_style: bool = False,
        use_hierarchical_cascade: bool = False,
        secondary_feature_dim: int = 0,
        tertiary_feature_dim: int = 0,
        use_frame_ssl_attention: bool = False,
        subslot_offset_head: bool = False,
        preserve_primary_layers: bool = False,
        fp32_autocast_heads: bool = False,
        use_struct_bar: bool = False,
    ) -> None:
        super().__init__()
        self._init_conformer_family(
            arch_name=common.ARCH_DELTANET_CONFORMER,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            cnn_hidden=cnn_hidden,
            dropout_rate=dropout_rate,
            drop_path_rate=drop_path_rate,
            cond_dim=cond_dim,
            d_skip=d_skip,
            conformer_interval=conformer_interval,
            gla_chunk_size=gla_chunk_size,
            audio_feature_type=audio_feature_type,
            n_frames_per_beat=n_frames_per_beat,
            feature_dim=feature_dim,
            n_mert_layers=n_mert_layers,
            mert_time_mask_max_frames=mert_time_mask_max_frames,
            mert_channel_dropout=mert_channel_dropout,
            mert_time_mask_preserve_downbeat=mert_time_mask_preserve_downbeat,
            beat_aux_head=beat_aux_head,
            difficulty_source=difficulty_source,
            use_song_progress=use_song_progress,
            use_beat_this_activations=use_beat_this_activations,
            beat_this_channels=beat_this_channels,
            hold_event_head=hold_event_head,
            hold_event_temporal_conv=hold_event_temporal_conv,
            hold_active_head=hold_active_head,
            jump_event_head=jump_event_head,
            use_audio_context=use_audio_context,
            use_transient_stream=use_transient_stream,
            transient_dim=transient_dim,
            use_acoustic_novelty=use_acoustic_novelty,
            use_subbeat_skip=use_subbeat_skip,
            subbeat_skip_multiscale=subbeat_skip_multiscale,
            subbeat_skip_film=subbeat_skip_film,
            self_cond_prob=self_cond_prob,
            self_cond_dropout=self_cond_dropout,
            self_cond_mask_top_ratio=self_cond_mask_top_ratio,
            beat_vocab_size=beat_vocab_size,
            beat_cardinality_head=beat_cardinality_head,
            beat_transition_head=beat_transition_head,
            use_global_song_style=use_global_song_style,
            use_hierarchical_cascade=use_hierarchical_cascade,
            secondary_feature_dim=secondary_feature_dim,
            tertiary_feature_dim=tertiary_feature_dim,
            use_frame_ssl_attention=use_frame_ssl_attention,
            subslot_offset_head=subslot_offset_head,
            preserve_primary_layers=preserve_primary_layers,
            fp32_autocast_heads=fp32_autocast_heads,
            use_struct_bar=use_struct_bar,
        )

    def model_config(self) -> dict[str, object]:
        """Return JSON-serializable constructor kwargs for checkpointing."""
        cfg: dict[str, object] = {
            "arch": common.ARCH_DELTANET_CONFORMER,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "drop_path_rate": self.drop_path_rate,
            "d_skip": self.d_skip,
            "conformer_interval": self.conformer_interval,
            "use_subbeat_skip": self.use_subbeat_skip,
            "subbeat_skip_multiscale": self.subbeat_skip_multiscale,
            "subbeat_skip_film": self.subbeat_skip_film,
            **self._common_model_config(),
        }
        if self.gla_chunk_size != 32:
            cfg["gla_chunk_size"] = self.gla_chunk_size
        if self.self_cond_prob > 0.0:
            cfg["self_cond_prob"] = self.self_cond_prob
            cfg["self_cond_dropout"] = self.self_cond_dropout
            if self.self_cond_mask_top_ratio > 0.0:
                cfg["self_cond_mask_top_ratio"] = self.self_cond_mask_top_ratio
        return cfg


__all__ = [
    "BaseConformerFamily",
    "Stage1Conformer",
    "Stage1BiGLAConformer",
    "Stage1DeltaConformer",
]
