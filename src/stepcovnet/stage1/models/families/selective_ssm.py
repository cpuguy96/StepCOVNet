"""AdaLN-Zero bidirectional Selective SSM placement architecture."""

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
    ssm_ops,
    subbeat_encoder,
)


class AdaLNZeroBiSSMBlock(conformer_blocks.BaseAdaLNZeroBiConformerBlock):
    """Bidirectional Selective SSM + Conformer Conv + FFN block with AdaLN-Zero."""

    def __init__(
        self,
        d_model: int,
        cond_dim: int,
        *,
        d_state: int = 16,
        expand: int = 2,
        d_conv: int = 4,
        chunk_size: int = 16,
        conv_kernel_size: int = 7,
        dropout: float = 0.1,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__(
            d_model,
            cond_dim,
            conv_kernel_size=conv_kernel_size,
            dropout=dropout,
            drop_path=drop_path,
        )
        self.norm_ssm = transformer.ItgptRmsNorm(self.d_model)
        self.ssm_fwd = ssm_ops.SelectiveSSM(
            self.d_model,
            d_state=d_state,
            expand=expand,
            d_conv=d_conv,
            chunk_size=chunk_size,
            dropout=dropout,
        )
        self.ssm_bwd = ssm_ops.SelectiveSSM(
            self.d_model,
            d_state=d_state,
            expand=expand,
            d_conv=d_conv,
            chunk_size=chunk_size,
            dropout=dropout,
        )

    def _apply_bi_mixer(
        self,
        h1: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run batch-packed forward and backward Selective SSM branches."""
        return ssm_ops.bidirectional_selective_ssm_forward(
            self.ssm_fwd,
            self.ssm_bwd,
            h1,
            valid_mask=valid_mask,
        )

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        *,
        valid_mask: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Apply Bidirectional Selective SSM -> Conformer Conv -> FFN.

        Args:
            x: Beat features ``(B, T, d_model)``.
            cond: Conditioning vector ``(B, cond_dim)``.
            valid_mask: Boolean valid-beat mask ``(B, T)``.
            attn_mask: Unused SDPA mask (kept for uniform block dispatch).

        Returns:
            Updated beat features ``(B, T, d_model)``.
        """
        del attn_mask
        return self._forward_with_norm(
            x,
            cond,
            valid_mask=valid_mask,
            norm_mixer=self.norm_ssm,
        )


class Stage1SelectiveSSM(base_model.BaseStage1PlacementModel):
    """Orthogonal Family #9: Pure-PyTorch Bidirectional Selective SSM.

    Pairs a multi-scale dilated sub-beat frontend with ``n_layers``
    :class:`_AdaLNZeroBiSSMBlock` layers executing input-dependent selective
    diagonal state-space scans (``Delta(x), B(x), C(x)``) via loop-free
    2-level Kogge-Stone associative scans, plus ``24 -> 48`` sub-beat skip.

    Attributes:
        d_model: Hidden width.
        n_heads: Kept for uniform constructor parity with Stage-1 families.
        n_layers: Number of Bidirectional Selective SSM blocks.
        drop_path_rate: Stochastic depth rate at final block.
        d_skip: Sub-beat ``24 -> 48`` skip bottleneck width.
        ssm_d_state: Diagonal state dimension per inner channel.
        ssm_expand: Inner channel expansion factor.
        ssm_chunk_size: Associative scan chunk size.
        ssm_d_conv: Causal depthwise conv kernel width inside each SSM.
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
        ssm_d_state: int = 16,
        ssm_expand: int = 2,
        ssm_chunk_size: int = 16,
        ssm_d_conv: int = 4,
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
        use_audio_context: bool = True,
        use_transient_stream: bool = False,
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
        secondary_feature_dim: int = 0,
        tertiary_feature_dim: int = 0,
        use_frame_ssl_attention: bool = False,
        subslot_offset_head: bool = False,
        preserve_primary_layers: bool = False,
        fp32_autocast_heads: bool = False,
        use_struct_bar: bool = False,
    ) -> None:
        super().__init__()
        if d_model < 4 or n_heads < 1:
            raise ValueError(
                f"d_model must be >= 4 and n_heads >= 1, got {d_model}, {n_heads}"
            )
        if n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {n_layers}")
        if not 0.0 <= float(drop_path_rate) < 1.0:
            raise ValueError(f"drop_path_rate must be in [0, 1), got {drop_path_rate}")
        if d_skip < 4:
            raise ValueError(f"d_skip must be >= 4, got {d_skip}")
        if ssm_d_state < 1 or ssm_expand < 1 or ssm_chunk_size < 1 or ssm_d_conv < 1:
            raise ValueError(
                "ssm_d_state, ssm_expand, ssm_chunk_size, and ssm_d_conv must be >= 1"
            )

        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.drop_path_rate = float(drop_path_rate)
        self.d_skip = int(d_skip)
        self.ssm_d_state = int(ssm_d_state)
        self.ssm_expand = int(ssm_expand)
        self.ssm_chunk_size = int(ssm_chunk_size)
        self.ssm_d_conv = int(ssm_d_conv)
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
            use_audio_context=use_audio_context,
            use_transient_stream=use_transient_stream,
            use_acoustic_novelty=use_acoustic_novelty,
            cond_dim=cond_dim,
            beat_vocab_size=beat_vocab_size,
            beat_cardinality_head=beat_cardinality_head,
            beat_transition_head=beat_transition_head,
            secondary_feature_dim=secondary_feature_dim,
            tertiary_feature_dim=tertiary_feature_dim,
            use_frame_ssl_attention=use_frame_ssl_attention,
            subslot_offset_head=subslot_offset_head,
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
                common.MaskedDilatedConvBlock(
                    self.d_model, kernel_size=5, dilation=4, dropout=self.dropout_rate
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

        dp_rates = [
            self.drop_path_rate * float(idx) / float(max(1, self.n_layers - 1))
            if self.n_layers > 1
            else self.drop_path_rate
            for idx in range(self.n_layers)
        ]
        self.blocks = nn.ModuleList(
            [
                AdaLNZeroBiSSMBlock(
                    self.d_model,
                    self.cond_dim,
                    d_state=self.ssm_d_state,
                    expand=self.ssm_expand,
                    d_conv=self.ssm_d_conv,
                    chunk_size=self.ssm_chunk_size,
                    conv_kernel_size=7,
                    dropout=self.dropout_rate,
                    drop_path=dp_rates[idx],
                )
                for idx in range(self.n_layers)
            ]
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

        dummy_attn_mask = beat_mask[:, :1]
        common.mark_dynamic_dims(joint_cond, 0)
        common.mark_dynamic_dims(beat_mask, (0, 1))
        common.mark_dynamic_dims(dummy_attn_mask, 0)
        for blk in self.blocks:
            common.mark_dynamic_dims(global_h, (0, 1))
            global_h = blk(
                global_h,
                joint_cond,
                valid_mask=beat_mask,
                attn_mask=dummy_attn_mask,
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
            logits, global_h, beat_mask=beat_mask, audio_nonzero=audio_nonzero
        )

    def forward_from_audio_prefix(
        self,
        prefix: dict[str, torch.Tensor | None],
        *,
        bpm: torch.Tensor,
        difficulty: torch.Tensor,
        draft_probs: torch.Tensor | None = None,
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
                prefix, bpm, difficulty, draft
            ),
            draft_probs=draft_probs,
            audio_nonzero=anz_b,
        )

    def _forward_with_draft(
        self,
        inputs: dict[str, torch.Tensor],
        draft_probs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        """Run one Selective SSM pass conditioned on optional Pass-1 draft probs."""
        prefix = self.encode_audio_prefix(inputs)
        return self._forward_from_audio_prefix_with_draft(
            prefix, inputs["bpm"], inputs["difficulty"], draft_probs
        )

    def model_config(self) -> dict[str, object]:
        """Return JSON-serializable constructor kwargs for checkpointing."""
        cfg: dict[str, object] = {
            "arch": common.ARCH_STAGE1_SELECTIVE_SSM,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "drop_path_rate": self.drop_path_rate,
            "d_skip": self.d_skip,
            "ssm_d_state": self.ssm_d_state,
            "ssm_expand": self.ssm_expand,
            "ssm_chunk_size": self.ssm_chunk_size,
            "ssm_d_conv": self.ssm_d_conv,
            "use_subbeat_skip": self.use_subbeat_skip,
            "subbeat_skip_multiscale": self.subbeat_skip_multiscale,
            "subbeat_skip_film": self.subbeat_skip_film,
            **self._common_model_config(),
        }
        if self.self_cond_prob > 0.0:
            cfg["self_cond_prob"] = self.self_cond_prob
            cfg["self_cond_dropout"] = self.self_cond_dropout
            if self.self_cond_mask_top_ratio > 0.0:
                cfg["self_cond_mask_top_ratio"] = self.self_cond_mask_top_ratio
        return cfg


__all__ = [
    "AdaLNZeroBiSSMBlock",
    "Stage1SelectiveSSM",
]
