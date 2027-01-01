"""Sub-beat dilated 1D U-Net + BiGRU placement family."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.stage1 import constants
from stepcovnet.stage1.models.baselines import transformer
from stepcovnet.stage1.models.families import base_model, common


class BaseSubBeatUNetFamily(base_model.BaseStage1PlacementModel):
    """Shared continuous ``T*24 -> T*6 -> T -> T*6 -> T*24`` Sub-Beat U-Net base."""

    d_sub24: int
    d_sub6: int
    d_beat: int

    def _init_subbeat_unet(
        self,
        *,
        d_sub24: int,
        d_sub6: int,
        d_beat: int,
        cnn_hidden: int,
        dropout_rate: float,
        cond_dim: int,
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
        preserve_primary_layers: bool = False,
        fp32_autocast_heads: bool = False,
        use_struct_bar: bool = False,
    ) -> None:
        """Validate U-Net dimensions and construct encoder/decoder layers."""
        if d_sub24 < 4 or d_sub6 < 4 or d_beat < 4 or d_beat % 2 != 0:
            raise ValueError(
                f"d_sub24/d_sub6/d_beat must be >= 4 and d_beat even, got "
                f"{d_sub24}, {d_sub6}, {d_beat}"
            )
        self.d_sub24 = int(d_sub24)
        self.d_sub6 = int(d_sub6)
        self.d_beat = int(d_beat)

        self._validate_and_init_common(
            sub_width=self.d_sub24,
            beat_width=self.d_beat,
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
            preserve_primary_layers=preserve_primary_layers,
            fp32_autocast_heads=fp32_autocast_heads,
            use_struct_bar=use_struct_bar,
        )

        sub_stride = self.subbeat_frames_out // 6
        slots_per_frame = constants.N_SLOTS // self.subbeat_frames_out
        # Encoder: T*(24|48) -> T*6 -> T
        self.enc24_blocks = nn.ModuleList(
            [
                common.MaskedDilatedConvBlock(
                    self.d_sub24, kernel_size=5, dilation=1, dropout=self.dropout_rate
                ),
                common.MaskedDilatedConvBlock(
                    self.d_sub24, kernel_size=5, dilation=2, dropout=self.dropout_rate
                ),
            ]
        )
        self.down24_to_6 = nn.Conv1d(
            self.d_sub24,
            self.d_sub6,
            kernel_size=sub_stride,
            stride=sub_stride,
            bias=False,
        )
        self.enc6_blocks = nn.ModuleList(
            [
                common.MaskedDilatedConvBlock(
                    self.d_sub6, kernel_size=5, dilation=1, dropout=self.dropout_rate
                ),
                common.MaskedDilatedConvBlock(
                    self.d_sub6, kernel_size=5, dilation=2, dropout=self.dropout_rate
                ),
            ]
        )
        self.down6_to_1 = nn.Conv1d(
            self.d_sub6, self.d_beat, kernel_size=6, stride=6, bias=False
        )
        self.bottleneck_film = common.ZeroInitFiLM(self.cond_dim, self.d_beat)

        # Decoder: T -> T*6 -> T*(24|48)
        self.up1_to_6 = nn.ConvTranspose1d(
            self.d_beat, self.d_sub6, kernel_size=6, stride=6, bias=False
        )
        self.fuse6 = nn.Linear(2 * self.d_sub6, self.d_sub6)
        self.dec6_block = common.MaskedDilatedConvBlock(
            self.d_sub6, kernel_size=5, dilation=1, dropout=self.dropout_rate
        )
        self.up6_to_24 = nn.ConvTranspose1d(
            self.d_sub6,
            self.d_sub24,
            kernel_size=sub_stride,
            stride=sub_stride,
            bias=False,
        )
        self.fuse24 = nn.Linear(2 * self.d_sub24, self.d_sub24)
        self.transient_skip_proj: nn.Linear | None = None
        self.transient_skip_film: nn.Linear | None = None
        if self.use_transient_stream:
            self.transient_skip_proj = nn.Linear(self.d_sub24, self.d_sub24, bias=False)
            self.transient_skip_film = nn.Linear(self.d_sub24, self.d_sub24, bias=False)
            nn.init.zeros_(self.transient_skip_proj.weight)
            nn.init.zeros_(self.transient_skip_film.weight)
        self.dec24_film = common.ZeroInitFiLM(self.cond_dim, self.d_sub24)
        self.dec24_block = common.MaskedDilatedConvBlock(
            self.d_sub24, kernel_size=5, dilation=1, dropout=self.dropout_rate
        )
        self.dec24_norm = transformer.ItgptRmsNorm(self.d_sub24)
        self.subbeat_head = nn.Linear(self.d_sub24, slots_per_frame)
        self.beat_resid_head = nn.Linear(self.d_beat, constants.N_SLOTS)
        for layer in (
            self.down24_to_6,
            self.down6_to_1,
            self.up1_to_6,
            self.fuse6,
            self.up6_to_24,
            self.fuse24,
            self.subbeat_head,
        ):
            common.init_linear_or_conv(layer)
        nn.init.zeros_(self.beat_resid_head.weight)
        nn.init.zeros_(self.beat_resid_head.bias)
        self._init_hierarchical_cascade(
            beat_width=self.d_beat,
            use_hierarchical_cascade=use_hierarchical_cascade,
        )

    def _encode_subbeat_unet_audio_prefix(
        self, inputs: dict[str, torch.Tensor]
    ) -> tuple[dict[str, torch.Tensor | None], bool]:
        """Run chart-invariant U-Net encoder up to the pre-FiLM beat bottleneck."""
        (
            hidden,
            beat_ctx,
            beat_mask,
            all_valid_hint,
            transient_feat,
            transient_feat48,
        ) = self._encode_subbeat_inputs(inputs)
        batch_size, n_beats = beat_mask.shape

        n_f = self.subbeat_frames_out
        m_24 = common.expand_beat_mask(beat_mask, n_f).to(hidden.dtype)
        m_6 = common.expand_beat_mask(beat_mask, 6).to(hidden.dtype)
        m_1 = beat_mask.to(dtype=hidden.dtype).unsqueeze(-1)

        h24 = hidden.reshape(batch_size, n_beats * n_f, self.d_sub24)
        common.mark_dynamic_dims(m_24, (0, 1))
        for blk in self.enc24_blocks:
            common.mark_dynamic_dims(h24, (0, 1))
            h24 = blk(h24, m_24)
        skip24 = h24

        h6 = common.pool_subbeat_conv1d(h24, self.down24_to_6, m_sub=m_24) * m_6
        common.mark_dynamic_dims(m_6, (0, 1))
        for blk in self.enc6_blocks:
            common.mark_dynamic_dims(h6, (0, 1))
            h6 = blk(h6, m_6)
        skip6 = h6

        hb = common.pool_subbeat_conv1d(h6, self.down6_to_1, m_sub=m_6) * m_1
        hb = self._add_beat_audio_context(hb, inputs, beat_ctx, beat_mask)
        hb = self._add_song_progress(hb, inputs, beat_mask)
        audio = inputs["audio"]
        audio_nonzero = common.any_nonzero(audio, start_dim=2)
        prefix: dict[str, torch.Tensor | None] = {
            "hb": hb,
            "skip24": skip24,
            "skip6": skip6,
            "beat_mask": beat_mask,
            "audio_nonzero": audio_nonzero,
            "transient_feat": transient_feat,
            "transient_feat48": transient_feat48,
        }
        return prefix, all_valid_hint

    def _expand_unet_prefix_for_batch(
        self,
        prefix: dict[str, torch.Tensor | None],
        bpm: torch.Tensor,
        difficulty: torch.Tensor,
    ) -> tuple[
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
    ]:
        """Expand a cached U-Net audio prefix to match ``bpm`` and apply bottleneck FiLM."""
        hb = prefix["hb"]
        skip24 = prefix["skip24"]
        skip6 = prefix["skip6"]
        beat_mask = prefix["beat_mask"]
        audio_nonzero = prefix["audio_nonzero"]
        assert (
            hb is not None
            and skip24 is not None
            and skip6 is not None
            and beat_mask is not None
            and audio_nonzero is not None
        )
        transient_feat = prefix.get("transient_feat")
        transient_feat48 = prefix.get("transient_feat48")
        batch_size = int(bpm.shape[0])
        if int(hb.shape[0]) != batch_size:
            hb = hb.expand(batch_size, -1, -1).contiguous()
            skip24 = skip24.expand(batch_size, -1, -1).contiguous()
            skip6 = skip6.expand(batch_size, -1, -1).contiguous()
            beat_mask = beat_mask.expand(batch_size, -1).contiguous()
            audio_nonzero = audio_nonzero.expand(batch_size, -1).contiguous()
            if transient_feat is not None:
                transient_feat = transient_feat.expand(
                    batch_size, -1, -1, -1
                ).contiguous()
            if transient_feat48 is not None:
                transient_feat48 = transient_feat48.expand(
                    batch_size, -1, -1, -1
                ).contiguous()
        m_24 = common.expand_beat_mask(beat_mask, self.subbeat_frames_out).to(hb.dtype)
        m_6 = common.expand_beat_mask(beat_mask, 6).to(hb.dtype)
        m_1 = beat_mask.to(dtype=hb.dtype).unsqueeze(-1)
        _, joint_cond = self.cond_encoder(bpm, difficulty)
        hb = self.bottleneck_film(hb, joint_cond, mask=m_1)
        return (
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
        )

    def _encode_subbeat_unet(
        self, inputs: dict[str, torch.Tensor]
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        bool,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Run U-Net encoder down to beat resolution and return skip tensors."""
        prefix, all_valid_hint = self._encode_subbeat_unet_audio_prefix(inputs)
        (
            hb,
            skip24,
            skip6,
            beat_mask,
            _,
            m_1,
            m_6,
            m_24,
            joint_cond,
            transient_feat,
            transient_feat48,
        ) = self._expand_unet_prefix_for_batch(
            prefix, inputs["bpm"], inputs["difficulty"]
        )
        return (
            hb,
            skip24,
            skip6,
            beat_mask,
            m_1,
            m_6,
            m_24,
            joint_cond,
            all_valid_hint,
            transient_feat,
            transient_feat48,
        )

    def _decode_subbeat_unet(
        self,
        global_h: torch.Tensor,
        skip24: torch.Tensor,
        skip6: torch.Tensor,
        beat_mask: torch.Tensor,
        m_1: torch.Tensor,
        m_6: torch.Tensor,
        m_24: torch.Tensor,
        joint_cond: torch.Tensor,
        *,
        audio: torch.Tensor | None = None,
        audio_nonzero: torch.Tensor | None = None,
        transient_feat: torch.Tensor | None = None,
        transient_feat48: torch.Tensor | None = None,
        parent_probs: torch.Tensor | None = None,
        parent_density: torch.Tensor | None = None,
        child_density: torch.Tensor | None = None,
        bpm: torch.Tensor | None = None,
        has_parent: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        """Run U-Net decoder from beat bottleneck back to 48-slot logits + aux."""
        batch_size, n_beats = beat_mask.shape
        d6 = common.unpool_subbeat_conv_transpose1d(
            global_h * m_1, self.up1_to_6, m_sub=m_6
        )
        d6 = common.fused_cat_linear(d6, skip6, self.fuse6, mask=m_6)
        common.mark_dynamic_dims(d6, (0, 1))
        common.mark_dynamic_dims(m_6, (0, 1))
        d6 = self.dec6_block(d6, m_6)

        d24 = common.unpool_subbeat_conv_transpose1d(
            d6 * m_6, self.up6_to_24, m_sub=m_24
        )
        d24 = common.fused_cat_linear(d24, skip24, self.fuse24, mask=m_24)
        if (
            self.transient_skip_proj is not None
            and self.transient_skip_film is not None
            and transient_feat is not None
        ):
            t_flat = (
                transient_feat.to(dtype=d24.dtype).reshape(
                    batch_size, n_beats * self.subbeat_frames_out, self.d_sub24
                )
                * m_24
            )
            film_proj_w = torch.cat(
                (self.transient_skip_film.weight, self.transient_skip_proj.weight),
                dim=0,
            ).to(dtype=d24.dtype)
            t_film, t_proj = nn_func.linear(t_flat, film_proj_w).chunk(2, dim=-1)
            d24 = (d24 * (1.0 + torch.tanh(t_film)) + t_proj) * m_24
        d24 = self.dec24_film(d24, joint_cond, mask=m_24)
        common.mark_dynamic_dims(d24, (0, 1))
        common.mark_dynamic_dims(m_24, (0, 1))
        d24 = self.dec24_block(d24, m_24)
        d24 = self.dec24_norm(d24) * m_24

        sub_logits = common.fp32_linear(d24, self.subbeat_head).reshape(
            batch_size, n_beats, constants.N_SLOTS
        )
        beat_resid = common.fp32_linear(global_h, self.beat_resid_head)
        logits = sub_logits + beat_resid
        logits = self._add_slot48_transient_logits(
            logits,
            d24.reshape(batch_size, n_beats, self.subbeat_frames_out, self.d_sub24),
            transient_feat48,
            beat_mask,
        )
        return self._apply_aux_heads(
            logits,
            global_h,
            audio=audio,
            beat_mask=beat_mask,
            audio_nonzero=audio_nonzero,
            parent_probs=parent_probs,
            parent_density=parent_density,
            child_density=child_density,
            bpm=bpm,
            has_parent=has_parent,
        )


class Stage1SubBeatUNetBiGRU(BaseSubBeatUNetFamily):
    """Orthogonal Family B: Continuous sub-beat 1D U-Net + 3-layer BiGRU.

    Operates continuously across ``T * 24 -> T * 6 -> T -> T * 6 -> T * 24``
    without chunk boundaries, pairing dilated sub-beat convs with a packed
    3-layer bidirectional GRU bottleneck and ``[diff, bpm]`` FiLM conditioning.

    Attributes:
        d_sub24: Channel width at 24 frames/beat resolution.
        d_sub6: Channel width at 6 frames/beat resolution.
        d_beat: Bottleneck beat width (``2 * gru_hidden``).
        gru_layers: Number of stacked bidirectional GRU layers.
        cond_dim: Conditioning bottleneck width.
    """

    def __init__(
        self,
        *,
        d_sub24: int = 192,
        d_sub6: int = 256,
        d_beat: int = 320,
        gru_layers: int = 3,
        cnn_hidden: int = constants.CNN_HIDDEN,
        dropout_rate: float = constants.DROPOUT_RATE,
        cond_dim: int = 64,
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
        if gru_layers < 1:
            raise ValueError(f"gru_layers must be >= 1, got {gru_layers}")
        if use_global_song_style:
            raise ValueError(
                "use_global_song_style=True is not supported for Stage1SubBeatUNetBiGRU"
            )
        self.gru_layers = int(gru_layers)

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

        # Bottleneck: 3-layer BiGRU
        self.gru = nn.GRU(
            self.d_beat,
            self.d_beat // 2,
            num_layers=self.gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=self.dropout_rate if self.gru_layers > 1 else 0.0,
        )
        self.bottleneck_norm = transformer.ItgptRmsNorm(self.d_beat)
        self.bottleneck_proj = nn.Linear(self.d_beat, self.d_beat)
        common.init_linear_or_conv(self.bottleneck_proj)

    def _run_masked_bigru(
        self,
        x: torch.Tensor,
        beat_mask: torch.Tensor,
        *,
        all_valid_hint: bool = False,
    ) -> torch.Tensor:
        """Run BiGRU cleanly without padded-beat backward leakage."""
        batch_size, n_beats, _ = x.shape
        m_beat = beat_mask.to(dtype=x.dtype).unsqueeze(-1)
        x_masked = x * m_beat
        if (
            all_valid_hint
            or n_beats == 0
            or x.device.type in ("xla", "tpu")
            or torch.compiler.is_compiling()
        ):
            out, _ = self.gru(x_masked)
            return out * m_beat

        if batch_size == 1:
            n_real = int(beat_mask[0].long().sum().item())
            if n_real == 0:
                return torch.zeros_like(x_masked)
            if n_real == n_beats:
                out, _ = self.gru(x_masked)
                return out * m_beat
            if bool(beat_mask[0, :n_real].all().item()):
                out_real, _ = self.gru(x_masked[:, :n_real, :])
                return nn_func.pad(out_real, (0, 0, 0, n_beats - n_real))

        lengths = beat_mask.long().sum(dim=1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            x_masked, lengths, batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=n_beats
        )
        return out * m_beat

    def encode_audio_prefix(
        self, inputs: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor | None]:
        """Encode chart-invariant U-Net encoder + beat bottleneck representations."""
        prefix, _ = self._encode_subbeat_unet_audio_prefix(inputs)
        return prefix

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
        """Run conditioned BiGRU bottleneck + U-Net decoder from cached audio prefix."""
        del draft_probs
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
        hb = self._apply_parent_beat_conditioning(
            hb,
            parent_probs,
            child_density=difficulty,
            parent_density=parent_density,
            bpm=bpm,
            beat_mask=beat_mask,
            audio_nonzero=audio_nonzero,
            has_parent=has_parent,
        )
        gru_out = self._run_masked_bigru(hb, beat_mask, all_valid_hint=False)
        global_h = (
            hb + nn_func.gelu(self.bottleneck_proj(self.bottleneck_norm(gru_out)))
        ) * m_1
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

    def forward_with_aux(
        self,
        inputs: dict[str, torch.Tensor],
        *,
        draft_probs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        """Run Sub-Beat U-Net + BiGRU and return float32 logits plus aux.

        Args:
            inputs: Dict with ``audio``, ``bpm``, and ``difficulty`` tensors.
            draft_probs: Unused optional draft probabilities (for API parity).

        Returns:
            Tuple ``(logits, aux)`` with ``logits`` of shape ``(B, T, 48)``.
        """
        del draft_probs
        (
            hb,
            skip24,
            skip6,
            beat_mask,
            m_1,
            m_6,
            m_24,
            joint_cond,
            all_valid_hint,
            transient_feat,
            transient_feat48,
        ) = self._encode_subbeat_unet(inputs)
        audio = inputs["audio"]
        parent_probs = inputs.get("parent_probs")
        parent_density = inputs.get("parent_density")
        has_parent = inputs.get("has_parent")
        audio_nonzero: torch.Tensor | None = None
        if parent_probs is not None:
            audio_nonzero = common.any_nonzero(audio, start_dim=2)
            hb = self._apply_parent_beat_conditioning(
                hb,
                parent_probs,
                child_density=inputs["difficulty"],
                parent_density=parent_density,
                bpm=inputs["bpm"],
                beat_mask=beat_mask,
                audio_nonzero=audio_nonzero,
                has_parent=has_parent,
            )

        gru_out = self._run_masked_bigru(hb, beat_mask, all_valid_hint=all_valid_hint)
        global_h = (
            hb + nn_func.gelu(self.bottleneck_proj(self.bottleneck_norm(gru_out)))
        ) * m_1

        return self._decode_subbeat_unet(
            global_h,
            skip24,
            skip6,
            beat_mask,
            m_1,
            m_6,
            m_24,
            joint_cond,
            audio=audio,
            audio_nonzero=audio_nonzero,
            transient_feat=transient_feat,
            transient_feat48=transient_feat48,
            parent_probs=parent_probs,
            parent_density=parent_density,
            child_density=inputs["difficulty"],
            bpm=inputs["bpm"],
            has_parent=has_parent,
        )

    def model_config(self) -> dict[str, object]:
        """Return JSON-serializable constructor kwargs for checkpointing."""
        return {
            "arch": common.ARCH_SUBBEAT_UNET_BIGRU,
            "d_sub24": self.d_sub24,
            "d_sub6": self.d_sub6,
            "d_beat": self.d_beat,
            "gru_layers": self.gru_layers,
            **self._common_model_config(),
        }


__all__ = [
    "BaseSubBeatUNetFamily",
    "Stage1SubBeatUNetBiGRU",
]
