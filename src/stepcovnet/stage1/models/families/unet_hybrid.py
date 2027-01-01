"""Sub-beat U-Net hybrid BiGLA and DeltaNet placement families."""

from __future__ import annotations

import torch

from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.stage1 import constants
from stepcovnet.stage1.models.families import common, conformer_blocks, unet_bigru


class BaseHybridUNetMixer(unet_bigru.BaseSubBeatUNetFamily):
    """Shared Sub-Beat 1D U-Net + BiGLA/BiDeltaNet-Conformer bottleneck base."""

    def _init_hybrid_unet_mixer(
        self,
        *,
        arch_name: str,
        use_deltanet: bool,
        d_sub24: int,
        d_sub6: int,
        d_beat: int,
        n_heads: int,
        n_layers: int,
        cnn_hidden: int,
        dropout_rate: float,
        drop_path_rate: float,
        cond_dim: int,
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
        beat_vocab_size: int,
        beat_cardinality_head: bool,
        beat_transition_head: bool,
        self_cond_prob: float,
        self_cond_dropout: float,
        self_cond_mask_top_ratio: float,
        hold_active_head: bool = False,
        jump_event_head: bool = False,
        use_transient_stream: bool = False,
        transient_dim: int = ddcl_constants.TRANSIENT_FEATURE_DIM,
        use_acoustic_novelty: bool = False,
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
        if n_heads < 1 or d_beat % n_heads != 0:
            raise ValueError(f"n_heads must divide d_beat, got {n_heads}, {d_beat}")
        if (d_beat // n_heads) % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {d_beat // n_heads}")
        if n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {n_layers}")
        if not 0.0 <= float(drop_path_rate) < 1.0:
            raise ValueError(f"drop_path_rate must be in [0, 1), got {drop_path_rate}")
        if conformer_interval < 0:
            raise ValueError(
                f"conformer_interval must be >= 0, got {conformer_interval}"
            )
        if gla_chunk_size < 1:
            raise ValueError(f"gla_chunk_size must be >= 1, got {gla_chunk_size}")

        self._hybrid_arch_name = arch_name
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.drop_path_rate = float(drop_path_rate)
        self.conformer_interval = int(conformer_interval)
        self.gla_chunk_size = int(gla_chunk_size)

        self._init_subbeat_unet(
            d_sub24=d_sub24,
            d_sub6=d_sub6,
            d_beat=d_beat,
            cnn_hidden=cnn_hidden,
            dropout_rate=dropout_rate,
            cond_dim=cond_dim,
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
            beat_vocab_size=beat_vocab_size,
            beat_cardinality_head=beat_cardinality_head,
            beat_transition_head=beat_transition_head,
            use_hierarchical_cascade=use_hierarchical_cascade,
            secondary_feature_dim=secondary_feature_dim,
            tertiary_feature_dim=tertiary_feature_dim,
            use_frame_ssl_attention=use_frame_ssl_attention,
            subslot_offset_head=subslot_offset_head,
            preserve_primary_layers=preserve_primary_layers,
            fp32_autocast_heads=fp32_autocast_heads,
            use_struct_bar=use_struct_bar,
        )
        self._init_self_conditioning(
            beat_width=self.d_beat,
            self_cond_prob=self_cond_prob,
            self_cond_dropout=self_cond_dropout,
            self_cond_mask_top_ratio=self_cond_mask_top_ratio,
        )
        self._init_global_song_style(
            beat_width=self.d_beat,
            use_global_song_style=use_global_song_style,
        )
        self.blocks = conformer_blocks.build_bigla_conformer_blocks(
            self.d_beat,
            self.n_heads,
            self.cond_dim,
            n_layers=self.n_layers,
            conformer_interval=self.conformer_interval,
            gla_chunk_size=self.gla_chunk_size,
            dropout_rate=self.dropout_rate,
            drop_path_rate=self.drop_path_rate,
            use_deltanet=use_deltanet,
        )

    def encode_audio_prefix(
        self, inputs: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor | None]:
        """Encode chart-invariant U-Net encoder + beat bottleneck representations."""
        prefix, _ = self._encode_subbeat_unet_audio_prefix(inputs)
        return prefix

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
        _prepared: tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor,
        ]
        | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        """Run difficulty/BPM-conditioned suffix from a cached audio prefix."""
        if _prepared is not None:
            (
                hb,
                skip24,
                skip6,
                beat_mask,
                audio_nonzero,
                m_1,
                m_6,
                m_24,
                joint_cond,
                transient_feat,
                transient_feat48,
                attn_mask,
            ) = _prepared
        else:
            (
                hb,
                skip24,
                skip6,
                beat_mask,
                audio_nonzero,
                m_1,
                m_6,
                m_24,
                joint_cond,
                transient_feat,
                transient_feat48,
            ) = self._expand_unet_prefix_for_batch(prefix, bpm, difficulty)
            attn_mask = common.build_sdpa_mask(beat_mask)
        global_h = self._apply_draft_conditioning(
            hb, draft_probs, beat_mask, None, audio_nonzero=audio_nonzero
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
        return self._decode_subbeat_unet(
            global_h,
            skip24,
            skip6,
            beat_mask,
            m_1,
            m_6,
            m_24,
            joint_cond,
            audio_nonzero=audio_nonzero,
            transient_feat=transient_feat,
            transient_feat48=transient_feat48,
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
        expanded = self._expand_unet_prefix_for_batch(prefix, bpm, difficulty)
        bm_b = expanded[3]
        anz_b = expanded[4]
        prepared = (*expanded, common.build_sdpa_mask(bm_b))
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
                _prepared=prepared,
            ),
            draft_probs=draft_probs,
            audio_nonzero=anz_b,
        )

    def _forward_with_draft(
        self,
        inputs: dict[str, torch.Tensor],
        draft_probs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        """Run one Sub-Beat U-Net + BiGLA/BiDeltaNet pass with optional draft probs."""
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

    def model_config(self) -> dict[str, object]:
        """Return JSON-serializable constructor kwargs for checkpointing."""
        cfg: dict[str, object] = {
            "arch": self._hybrid_arch_name,
            "d_sub24": self.d_sub24,
            "d_sub6": self.d_sub6,
            "d_beat": self.d_beat,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "drop_path_rate": self.drop_path_rate,
            "conformer_interval": self.conformer_interval,
            "gla_chunk_size": self.gla_chunk_size,
            "self_cond_prob": self.self_cond_prob,
            "self_cond_dropout": self.self_cond_dropout,
            **self._common_model_config(),
        }
        if self.self_cond_prob > 0.0 and self.self_cond_mask_top_ratio > 0.0:
            cfg["self_cond_mask_top_ratio"] = self.self_cond_mask_top_ratio
        return cfg


class Stage1HybridUNetBiGLA(BaseHybridUNetMixer):
    """Hybrid Moonshot: Continuous Sub-Beat 1D U-Net + BiGLA-Conformer bottleneck.

    Fuses :class:`Stage1SubBeatUNetBiGRU`'s ``T * 24 -> T * 6 -> T -> T * 6 ->
    T * 24`` dilated depthwise-separable U-Net (exact translation equivariance
    and full 24-frame onset/hold decoder) with ``n_layers`` interleaved
    ``_AdaLNZeroBiGLABlock`` / ``_AdaLNZeroConformerBlock`` layers at beat
    resolution ``T``, plus optional 2-pass self-conditioned refinement.

    Attributes:
        d_sub24: Channel width at 24 frames/beat resolution.
        d_sub6: Channel width at 6 frames/beat resolution.
        d_beat: Beat-level bottleneck width.
        n_heads: Attention/GLA head count dividing ``d_beat``.
        n_layers: Number of BiGLA/Conformer bottleneck blocks.
        drop_path_rate: Stochastic depth rate at final bottleneck block.
        conformer_interval: Insert RoPE-Conformer every ``k`` blocks (``0`` for pure BiGLA).
        gla_chunk_size: Chunk size for :class:`ChunkedGatedLinearAttention`.
    """

    def __init__(
        self,
        *,
        d_sub24: int = 192,
        d_sub6: int = 256,
        d_beat: int = constants.D_MODEL,
        n_heads: int = constants.N_HEADS,
        n_layers: int = constants.N_ENC_LAYERS,
        cnn_hidden: int = constants.CNN_HIDDEN,
        dropout_rate: float = constants.DROPOUT_RATE,
        drop_path_rate: float = 0.10,
        cond_dim: int = 64,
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
        self_cond_prob: float = 0.0,
        self_cond_dropout: float = 0.40,
        self_cond_mask_top_ratio: float = 0.0,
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
        self._init_hybrid_unet_mixer(
            arch_name=common.ARCH_UNET_BIGLA,
            use_deltanet=False,
            d_sub24=d_sub24,
            d_sub6=d_sub6,
            d_beat=d_beat,
            n_heads=n_heads,
            n_layers=n_layers,
            cnn_hidden=cnn_hidden,
            dropout_rate=dropout_rate,
            drop_path_rate=drop_path_rate,
            cond_dim=cond_dim,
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
            beat_vocab_size=beat_vocab_size,
            beat_cardinality_head=beat_cardinality_head,
            beat_transition_head=beat_transition_head,
            self_cond_prob=self_cond_prob,
            self_cond_dropout=self_cond_dropout,
            self_cond_mask_top_ratio=self_cond_mask_top_ratio,
            use_hierarchical_cascade=use_hierarchical_cascade,
            secondary_feature_dim=secondary_feature_dim,
            tertiary_feature_dim=tertiary_feature_dim,
            use_frame_ssl_attention=use_frame_ssl_attention,
            subslot_offset_head=subslot_offset_head,
            preserve_primary_layers=preserve_primary_layers,
            fp32_autocast_heads=fp32_autocast_heads,
            use_struct_bar=use_struct_bar,
        )


class Stage1HybridUNetDeltaNet(BaseHybridUNetMixer):
    """Wave-6 Moonshot #6B: Sub-Beat 1D U-Net + WY Gated DeltaNet bottleneck.

    Combines :class:`Stage1SubBeatUNetBiGRU`'s continuous ``T*24 -> T*6 -> T``
    sub-beat U-Net with interleaved :class:`_AdaLNZeroBiDeltaBlock` (default
    ``gla_chunk_size=32``) and RoPE-Conformer (``conformer_interval=3``) layers.

    Attributes:
        d_sub24: Channel width at 24 frames/beat resolution.
        d_sub6: Channel width at 6 frames/beat resolution.
        d_beat: Beat-level bottleneck width.
        n_heads: Attention/DeltaNet head count dividing ``d_beat``.
        n_layers: Number of BiDeltaNet/Conformer bottleneck blocks.
        drop_path_rate: Stochastic depth rate at final bottleneck block.
        conformer_interval: Insert RoPE-Conformer every ``k`` blocks (``0`` for pure BiDeltaNet).
        gla_chunk_size: WY chunk size for :class:`ChunkedGatedDeltaNet` (default ``32``).
    """

    def __init__(
        self,
        *,
        d_sub24: int = 192,
        d_sub6: int = 256,
        d_beat: int = constants.D_MODEL,
        n_heads: int = constants.N_HEADS,
        n_layers: int = constants.N_ENC_LAYERS,
        cnn_hidden: int = constants.CNN_HIDDEN,
        dropout_rate: float = constants.DROPOUT_RATE,
        drop_path_rate: float = 0.10,
        cond_dim: int = 64,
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
        self._init_hybrid_unet_mixer(
            arch_name=common.ARCH_UNET_DELTANET,
            use_deltanet=True,
            d_sub24=d_sub24,
            d_sub6=d_sub6,
            d_beat=d_beat,
            n_heads=n_heads,
            n_layers=n_layers,
            cnn_hidden=cnn_hidden,
            dropout_rate=dropout_rate,
            drop_path_rate=drop_path_rate,
            cond_dim=cond_dim,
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
            beat_vocab_size=beat_vocab_size,
            beat_cardinality_head=beat_cardinality_head,
            beat_transition_head=beat_transition_head,
            self_cond_prob=self_cond_prob,
            self_cond_dropout=self_cond_dropout,
            self_cond_mask_top_ratio=self_cond_mask_top_ratio,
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


__all__ = [
    "BaseHybridUNetMixer",
    "Stage1HybridUNetBiGLA",
    "Stage1HybridUNetDeltaNet",
]
