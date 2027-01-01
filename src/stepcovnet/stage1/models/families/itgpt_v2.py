"""Enhanced ITGPT v2 beat-slot placement architecture."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet import runtime
from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.stage1 import constants
from stepcovnet.stage1.models.baselines import encoders, transformer
from stepcovnet.stage1.models.families import (
    attention_blocks,
    base_model,
    common,
    subbeat_encoder,
)


class ItgptPlacementV2(base_model.BaseStage1PlacementModel):
    """Enhanced ITGPT-v2 hierarchical transformer placement network.

    Improvements over :class:`stepcovnet.stage1.models.baselines.itgpt.ItgptPlacementModel`:
    - On-the-fly mask-safe :mod:`stepcovnet.stage1.audio_context` features
      (sub-beat cosine/L2 flux + beat-level song-centered SSM/motif/Foote).
    - BPM-only zero-init early FiLM before ``level1`` (keeping ``difficulty``
      out of ``level1-4``, honoring ``EXP-20261125-01``).
    - Bottlenecked ``[diff, bpm]`` AdaLN-Zero conditioning in ``level5`` and
      ``level6`` plus linearly increasing stochastic depth (``drop_path_rate``).
    - Mask-safe chunked attention across ``level2-5`` and ``level6`` (zero
      padding leakage).
    - Cross-conditioned ``24 -> 48`` sub-beat residual skip head.

    Attributes:
        d_model: Transformer width.
        n_heads: Attention head count.
        n_enc_layers: Global ``level6`` encoder depth.
        drop_path_rate: Maximum stochastic depth rate at final ``level6`` block.
        cond_dim: Bottleneck conditioning dimension.
    """

    def __init__(
        self,
        *,
        d_model: int = constants.D_MODEL,
        n_heads: int = constants.N_HEADS,
        n_enc_layers: int = constants.N_ENC_LAYERS,
        cnn_hidden: int = constants.CNN_HIDDEN,
        dropout_rate: float = constants.DROPOUT_RATE,
        drop_path_rate: float = 0.10,
        cond_dim: int = 64,
        d_skip: int = 64,
        max_beats: int = constants.MAX_BEATS,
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
        chunk_phase_aug_max_shift: int = 0,
        use_rope: bool = True,
        use_abs_pos: bool = False,
        self_cond_prob: float = 0.0,
        self_cond_dropout: float = 0.40,
        self_cond_mask_top_ratio: float = 0.0,
        secondary_feature_dim: int = 0,
        tertiary_feature_dim: int = 0,
        use_frame_ssl_attention: bool = False,
        subslot_offset_head: bool = False,
        preserve_primary_layers: bool = False,
        fp32_autocast_heads: bool = False,
        use_struct_bar: bool = False,
    ) -> None:
        super().__init__()
        if d_model < 1 or n_heads < 1 or d_model % n_heads != 0:
            raise ValueError(f"n_heads must divide d_model, got {n_heads}, {d_model}")
        if use_rope and (d_model // n_heads) % 2 != 0:
            raise ValueError(
                f"head_dim must be even for RoPE, got {d_model // n_heads}"
            )
        if n_enc_layers < 1:
            raise ValueError(f"n_enc_layers must be at least 1, got {n_enc_layers}")
        if not 0.0 <= float(drop_path_rate) < 1.0:
            raise ValueError(f"drop_path_rate must be in [0, 1), got {drop_path_rate}")
        if d_skip < 4:
            raise ValueError(f"d_skip must be >= 4, got {d_skip}")
        if int(chunk_phase_aug_max_shift) < 0:
            raise ValueError(
                "chunk_phase_aug_max_shift must be >= 0, "
                f"got {chunk_phase_aug_max_shift}"
            )

        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_enc_layers = int(n_enc_layers)
        self.drop_path_rate = float(drop_path_rate)
        self.d_skip = int(d_skip)
        self.max_beats = int(max_beats)
        self.use_subbeat_skip = bool(use_subbeat_skip)
        self.subbeat_skip_multiscale = bool(subbeat_skip_multiscale)
        self.subbeat_skip_film = bool(subbeat_skip_film)
        self.chunk_phase_aug_max_shift = int(chunk_phase_aug_max_shift)
        self.use_rope = bool(use_rope)
        self.use_abs_pos = bool(use_abs_pos)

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

        self.early_bpm_film = common.ZeroInitFiLM(self.cond_dim, self.d_model)
        diff_min, diff_max = (
            (constants.MIN_DENSITY, constants.MAX_DENSITY)
            if self.difficulty_source == constants.DIFFICULTY_SOURCE_DENSITY
            else (constants.MIN_DIFFICULTY, constants.MAX_DIFFICULTY)
        )
        self.diff_proj = encoders.ItgptConditionProj(self.d_model, diff_min, diff_max)
        self.bpm_proj = encoders.ItgptConditionProj(
            self.d_model, constants.MIN_BPM, constants.MAX_BPM
        )

        self.level1 = attention_blocks.MaskedHierarchicalAttnBlock(
            self.d_model,
            self.n_heads,
            self.dropout_rate,
            frames_per_beat=self.subbeat_frames_out,
            beats_per_chunk=1,
            use_chunk_pos_emb=self.use_abs_pos,
        )
        self.level2 = attention_blocks.MaskedHierarchicalAttnBlock(
            self.d_model,
            self.n_heads,
            self.dropout_rate,
            frames_per_beat=self.subbeat_frames_out,
            beats_per_chunk=4,
            use_chunk_pos_emb=self.use_abs_pos,
        )
        self.level3 = attention_blocks.MaskedHierarchicalAttnBlock(
            self.d_model,
            self.n_heads,
            self.dropout_rate,
            frames_per_beat=self.subbeat_frames_out,
            beats_per_chunk=16,
            use_chunk_pos_emb=self.use_abs_pos,
        )
        self.level4 = attention_blocks.MaskedHierarchicalAttnBlock(
            self.d_model,
            self.n_heads,
            self.dropout_rate,
            frames_per_beat=self.subbeat_frames_out,
            beats_per_chunk=32,
            use_chunk_pos_emb=self.use_abs_pos,
        )
        compress_factor = self.subbeat_frames_out // 6
        self.frame_compress = transformer.ItgptGatedCompression(
            compress_factor * self.d_model, self.d_model
        )
        self.level5 = attention_blocks.MaskedHierarchicalAttnBlock(
            self.d_model,
            self.n_heads,
            self.dropout_rate,
            frames_per_beat=6,
            beats_per_chunk=64,
            cond_dim=self.cond_dim,
            use_chunk_pos_emb=self.use_abs_pos,
        )
        self.beat_compress = transformer.ItgptGatedCompression(
            6 * self.d_model, self.d_model
        )
        self.level6_pos: nn.Embedding | None = None
        if self.use_abs_pos:
            self.level6_pos = nn.Embedding(self.max_beats + 200, self.d_model)
            nn.init.normal_(self.level6_pos.weight, mean=0.0, std=0.02)

        dp_rates = [
            self.drop_path_rate * float(idx) / float(max(1, self.n_enc_layers - 1))
            if self.n_enc_layers > 1
            else self.drop_path_rate
            for idx in range(self.n_enc_layers)
        ]
        self.level6 = nn.ModuleList(
            [
                attention_blocks.AdaLNZeroTransformerBlock(
                    self.d_model,
                    self.n_heads,
                    self.cond_dim,
                    self.dropout_rate,
                    drop_path=dp_rates[idx],
                    use_rope=self.use_rope,
                )
                for idx in range(self.n_enc_layers)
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

    def encode_audio_prefix(
        self, inputs: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor | None]:
        """Encode chart-invariant sub-beat frontend + beat context/novelty."""
        (
            hidden,
            beat_ctx,
            beat_mask,
            _,
            transient_feat,
            transient_feat48,
        ) = self._encode_subbeat_inputs(inputs)
        batch_size, n_beats = beat_mask.shape
        beat_audio_delta = torch.zeros(
            (batch_size, n_beats, self.d_model),
            dtype=hidden.dtype,
            device=hidden.device,
        )
        beat_audio_delta = self._add_beat_audio_context(
            beat_audio_delta, inputs, beat_ctx, beat_mask
        )
        audio = inputs["audio"]
        audio_nonzero = common.any_nonzero(audio, start_dim=2)
        h_sub24 = hidden.reshape(
            batch_size, n_beats, self.subbeat_frames_out, self.d_model
        )
        return {
            "h_sub24": h_sub24,
            "beat_audio_delta": beat_audio_delta,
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
        """Run conditioned ITGPT-v2 suffix from a cached audio prefix."""
        h_sub24 = prefix["h_sub24"]
        beat_audio_delta = prefix["beat_audio_delta"]
        beat_mask = prefix["beat_mask"]
        audio_nonzero = prefix["audio_nonzero"]
        assert (
            h_sub24 is not None
            and beat_audio_delta is not None
            and beat_mask is not None
            and audio_nonzero is not None
        )
        transient_feat = prefix.get("transient_feat")
        transient_feat48 = prefix.get("transient_feat48")
        batch_size = int(bpm.shape[0])
        n_beats = int(beat_mask.shape[1])
        n_f = self.subbeat_frames_out
        if int(h_sub24.shape[0]) != batch_size:
            h_sub24 = h_sub24.expand(
                batch_size, n_beats, n_f, self.d_model
            ).contiguous()
            beat_audio_delta = beat_audio_delta.expand(
                batch_size, n_beats, self.d_model
            ).contiguous()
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

        bpm_cond, joint_cond = self.cond_encoder(bpm, difficulty)
        compress_factor = n_f // 6
        # BPM-only early FiLM before hierarchical frame processing.
        hidden_bt = h_sub24.reshape(batch_size, n_beats * n_f, self.d_model)
        valid_sub = common.expand_beat_mask(beat_mask, n_f)
        common.mark_dynamic_dims(hidden_bt, (0, 1))
        common.mark_dynamic_dims(bpm_cond, 0)
        common.mark_dynamic_dims(valid_sub, (0, 1))
        hidden_bt = self.early_bpm_film(hidden_bt, bpm_cond, mask=valid_sub)
        hidden = hidden_bt.reshape(batch_size * n_beats, n_f, self.d_model)

        # Optional train-time chunk-phase randomization + internal 64-beat alignment.
        # Guard against TPU compilation where torch.randint(...).item() forces a
        # CPU scalar graph break.
        left_shift = (
            int(torch.randint(0, self.chunk_phase_aug_max_shift + 1, ()).item())
            if (
                self.training
                and self.chunk_phase_aug_max_shift > 0
                and not runtime.is_tpu_device(hidden.device)
            )
            else 0
        )
        total_len = left_shift + n_beats
        rem = total_len % constants.CHUNK_ALIGN
        right_pad = (constants.CHUNK_ALIGN - rem) if rem != 0 else 0
        if left_shift > 0 or right_pad > 0:
            hidden_4d = hidden.reshape(batch_size, n_beats, n_f, self.d_model)
            hidden_4d = nn_func.pad(hidden_4d, (0, 0, 0, 0, left_shift, right_pad))
            hidden = hidden_4d.reshape(
                batch_size * (total_len + right_pad),
                n_f,
                self.d_model,
            )
            hier_mask = nn_func.pad(beat_mask, (left_shift, right_pad), value=False)
            n_hier = total_len + right_pad
        else:
            hier_mask = beat_mask
            n_hier = n_beats

        runtime.mark_dynamic_dims(hidden, 0)
        runtime.mark_dynamic_dims(hier_mask, (0, 1))
        hidden = self.level1(
            hidden, batch_size=batch_size, n_beats=n_hier, beat_mask=hier_mask
        )
        hidden = self.level2(
            hidden, batch_size=batch_size, n_beats=n_hier, beat_mask=hier_mask
        )
        hidden = self.level3(
            hidden, batch_size=batch_size, n_beats=n_hier, beat_mask=hier_mask
        )
        hidden = self.level4(
            hidden, batch_size=batch_size, n_beats=n_hier, beat_mask=hier_mask
        )
        h_out24 = hidden.reshape(batch_size, n_hier, n_f, self.d_model)[
            :, left_shift : left_shift + n_beats
        ]

        hidden = hidden.reshape(batch_size * n_hier, 6, compress_factor * self.d_model)
        hidden = self.frame_compress(hidden)
        hidden = self.level5(
            hidden,
            batch_size=batch_size,
            n_beats=n_hier,
            beat_mask=hier_mask,
            cond=joint_cond,
        )
        global_h = self.beat_compress(
            hidden.reshape(batch_size * n_hier, 6 * self.d_model)
        ).reshape(batch_size, n_hier, self.d_model)[
            :, left_shift : left_shift + n_beats
        ]

        m_beat = beat_mask.to(dtype=global_h.dtype).unsqueeze(-1)
        global_h = (global_h + beat_audio_delta) * m_beat

        if self.level6_pos is not None:
            beat_idx = torch.arange(n_beats, dtype=torch.long, device=global_h.device)
            global_h = (
                global_h + self.level6_pos(beat_idx).to(global_h.dtype).unsqueeze(0)
            ) * m_beat
        global_h = self._add_song_progress(global_h, {}, beat_mask)
        global_h = self._apply_draft_conditioning(
            global_h, draft_probs, beat_mask, None, audio_nonzero=audio_nonzero
        )

        diff_tok = self.diff_proj(difficulty).to(global_h.dtype)
        bpm_tok = self.bpm_proj(bpm).to(global_h.dtype)
        seq_h = torch.cat([diff_tok, bpm_tok, global_h], dim=1)
        cond_valid = torch.ones(
            (batch_size, 2), dtype=torch.bool, device=global_h.device
        )
        seq_mask = torch.cat([cond_valid, beat_mask], dim=1)
        seq_attn_mask = common.build_sdpa_mask(seq_mask)
        runtime.mark_dynamic_dims(joint_cond, 0)
        runtime.mark_dynamic_dims(seq_mask, (0, 1))
        runtime.mark_dynamic_dims(seq_attn_mask, (0, 2, 3))
        for block in self.level6:
            runtime.mark_dynamic_dims(seq_h, (0, 1))
            seq_h = block(
                seq_h,
                joint_cond,
                valid_mask=seq_mask,
                attn_mask=seq_attn_mask,
            )
        global_h = seq_h[:, 2:, :] * m_beat
        runtime.mark_dynamic_dims(global_h, (0, 1))
        runtime.mark_dynamic_dims(beat_mask, (0, 1))
        global_h = self.conv_head(global_h, beat_mask)

        logits = common.fp32_linear(global_h, self.onset_head)
        if self.subbeat_skip is not None:
            common.mark_dynamic_dims(h_out24, (0, 1))
            common.mark_dynamic_dims(global_h, (0, 1))
            common.mark_dynamic_dims(beat_mask, (0, 1))
            common.mark_dynamic_dims(joint_cond, 0)
            common.mark_dynamic_dims(transient_feat, (0, 1))
            common.mark_dynamic_dims(transient_feat48, (0, 1))
            logits = logits + self.subbeat_skip(
                h_out24,
                global_h,
                beat_mask,
                cond=joint_cond,
                transient_feat=transient_feat,
                transient_feat48=transient_feat48,
            )
        logits = self._add_slot48_transient_logits(
            logits, h_out24, transient_feat48, beat_mask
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
        """Run one ITGPT-v2 pass conditioned on optional Pass-1 draft probs."""
        prefix = self.encode_audio_prefix(inputs)
        return self._forward_from_audio_prefix_with_draft(
            prefix, inputs["bpm"], inputs["difficulty"], draft_probs
        )

    def model_config(self) -> dict[str, object]:
        """Return JSON-serializable constructor kwargs for checkpointing."""
        cfg: dict[str, object] = {
            "arch": common.ARCH_ITGPT_V2,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_enc_layers": self.n_enc_layers,
            "d_skip": self.d_skip,
            "drop_path_rate": self.drop_path_rate,
            "max_beats": self.max_beats,
            "use_subbeat_skip": self.use_subbeat_skip,
            "subbeat_skip_multiscale": self.subbeat_skip_multiscale,
            "subbeat_skip_film": self.subbeat_skip_film,
            "chunk_phase_aug_max_shift": self.chunk_phase_aug_max_shift,
            "use_rope": self.use_rope,
            "use_abs_pos": self.use_abs_pos,
            **self._common_model_config(),
        }
        if self.self_cond_prob > 0.0:
            cfg["self_cond_prob"] = self.self_cond_prob
            cfg["self_cond_dropout"] = self.self_cond_dropout
            if self.self_cond_mask_top_ratio > 0.0:
                cfg["self_cond_mask_top_ratio"] = self.self_cond_mask_top_ratio
        return cfg


__all__ = [
    "ItgptPlacementV2",
]
