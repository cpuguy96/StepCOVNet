"""Shared Stage-1 beat-slot placement base model contract."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet.core import hold_duration
from stepcovnet.itgpt import (
    audio_context,
    constants,
    encoders,
    global_style,
)
from stepcovnet.itgpt.arch_families import common, subbeat_encoder
from stepcovnet.slot48 import constants as ddcl_constants


class BaseStage1PlacementModel(nn.Module):
    """Shared frontend, AudioContext, conditioning, and aux heads for Stage-1 models."""

    beat_mert: encoders.ItgptBeatMertEncoder | None
    beat_cnn: encoders.ItgptBeatCNNEncoder | None
    beat_act_proj: nn.Linear | None
    sub_ctx_proj: nn.Linear | None
    beat_ctx_proj: nn.Linear | None
    song_progress_proj: nn.Linear | None
    beat_aux: encoders.ItgptBeatAuxHead | None
    hold_event: encoders.ItgptHoldEventHead | None
    hold_dur_head: nn.Linear | None
    vocab_head: nn.Linear | None
    card_head: nn.Linear | None
    trans_head: nn.Linear | None
    beat_vocab_patterns: torch.Tensor | None
    beat_vocab_size: int
    beat_cardinality_head: bool
    beat_transition_head: bool
    draft_proj: nn.Linear | None
    self_cond_prob: float
    self_cond_dropout: float
    self_cond_mask_top_ratio: float
    use_global_song_style: bool
    global_style_refiner: global_style.GlobalSongStyleRefiner | None
    use_frame_ssl_attention: bool
    subslot_offset_head: bool
    preserve_primary_layers: bool
    offset_head: nn.Linear | None
    _compiled_extract_audio_context: (
        Callable[[torch.Tensor, torch.Tensor | None], tuple[torch.Tensor, torch.Tensor]]
        | None
    )
    _compiled_extract_acoustic_novelty: (
        Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None
    )
    _compiled_extract_audio_context_and_novelty: (
        Callable[
            [torch.Tensor, torch.Tensor | None],
            tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        ]
        | None
    )

    @staticmethod
    def build_self_cond_draft_probs(
        logits: torch.Tensor,
        inputs: dict[str, torch.Tensor],
        *,
        dropout_p: float = 0.0,
        mask_top_ratio: float = 0.0,
        audio_nonzero: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute audio-gated Pass-1 draft probabilities and MaskGIT mask.

        When ``mask_top_ratio > 0.0``, ranks active (``beat_mask & audio_nonzero``)
        beats by summed 48-slot Bernoulli entropy without ``.item()`` calls and
        zeros the top ``ceil(mask_top_ratio * n_active)`` uncertain beats,
        leaving only confident anchor beats unmasked.

        Args:
            logits: Pass-1 48-slot logits ``(B, T, 48)``.
            inputs: Model input dict containing ``audio`` and optional ``beat_mask``.
            dropout_p: Optional dropout probability applied during Pass-2 train.
            mask_top_ratio: Fraction in ``[0, 1)`` of highest-entropy valid
                beats to mask out (``0.0`` disables MaskGIT anchor masking).

        Returns:
            Tuple ``(draft_probs, remasked_uncertain_mask)`` where
            ``draft_probs`` is ``(B, T, 48)`` zeroed on padded/zero-audio/masked
            beats and ``remasked_uncertain_mask`` is boolean ``(B, T)`` when
            ``mask_top_ratio > 0.0`` else ``None``.

        Raises:
            ValueError: If ``mask_top_ratio`` is outside ``[0, 1)``.
        """
        ratio = float(mask_top_ratio)
        if not 0.0 <= ratio < 1.0:
            raise ValueError(
                f"self_cond_mask_top_ratio must be in [0, 1), got {mask_top_ratio}"
            )
        if audio_nonzero is None:
            audio = inputs["audio"]
            beat_mask, _ = audio_context.resolve_beat_mask_with_hint(inputs, audio)
            audio_nonzero = audio.abs().amax(dim=tuple(range(2, audio.ndim))) > 0
        else:
            raw_bm = inputs.get("beat_mask")
            beat_mask = (
                raw_bm.to(dtype=torch.bool)
                if raw_bm is not None
                else torch.ones_like(audio_nonzero, dtype=torch.bool)
            )
        active_bool = beat_mask.to(dtype=torch.bool) & audio_nonzero
        p_raw = torch.sigmoid(logits.float()).detach()
        remasked_uncertain: torch.Tensor | None = None
        if ratio > 0.0:
            p_clip = p_raw.clamp(1e-6, 1.0 - 1e-6)
            beat_entropy = -(
                p_clip * torch.log(p_clip) + (1.0 - p_clip) * torch.log(1.0 - p_clip)
            ).sum(dim=-1)
            score = torch.where(
                active_bool,
                beat_entropy + 1.0,
                torch.zeros_like(beat_entropy),
            )
            order = torch.argsort(score, dim=-1, descending=True, stable=True)
            rank = torch.argsort(order, dim=-1)
            n_active = active_bool.sum(dim=-1, keepdim=True).to(dtype=torch.float32)
            k_mask = torch.ceil(ratio * n_active).to(dtype=rank.dtype)
            remasked_uncertain = active_bool & (rank < k_mask)
            keep_mask = active_bool & ~remasked_uncertain
        else:
            keep_mask = active_bool
        p_draft = (p_raw * keep_mask.to(dtype=torch.float32).unsqueeze(-1)).to(
            dtype=logits.dtype
        )
        if dropout_p > 0.0:
            p_draft = nn_func.dropout(p_draft, p=dropout_p, training=True)
        return p_draft, remasked_uncertain

    def _init_self_conditioning(
        self,
        *,
        beat_width: int,
        self_cond_prob: float = 0.0,
        self_cond_dropout: float = 0.40,
        self_cond_mask_top_ratio: float = 0.0,
    ) -> None:
        """Initialize zero-init 2-pass draft projection only when enabled.

        Args:
            beat_width: Beat-resolution hidden width injected before the
                beat backbone.
            self_cond_prob: Probability of 2-pass refinement during training.
                When ``0.0``, no extra parameters are registered.
            self_cond_dropout: Dropout rate on Pass-1 probabilities during
                training.
            self_cond_mask_top_ratio: Fraction in ``[0, 1)`` of highest-entropy
                valid beats zeroed out in Pass-2 ``draft_probs`` (MaskGIT).

        Raises:
            ValueError: If ``self_cond_prob`` is outside ``[0, 1]`` or
                ``self_cond_dropout`` / ``self_cond_mask_top_ratio`` is outside
                ``[0, 1)``.
        """
        prob = float(self_cond_prob)
        drop = float(self_cond_dropout)
        ratio = float(self_cond_mask_top_ratio)
        if not 0.0 <= prob <= 1.0:
            raise ValueError(f"self_cond_prob must be in [0, 1], got {self_cond_prob}")
        if not 0.0 <= drop < 1.0:
            raise ValueError(
                f"self_cond_dropout must be in [0, 1), got {self_cond_dropout}"
            )
        if not 0.0 <= ratio < 1.0:
            raise ValueError(
                f"self_cond_mask_top_ratio must be in [0, 1), got {self_cond_mask_top_ratio}"
            )
        self.self_cond_prob = prob
        self.self_cond_dropout = drop
        self.self_cond_mask_top_ratio = ratio
        if prob > 0.0:
            # 48 slot probs + [sum(p_draft), max(p_draft)] beat summary = 50 dims.
            self.draft_proj = nn.Linear(constants.N_SLOTS + 2, beat_width, bias=False)
            nn.init.zeros_(self.draft_proj.weight)
        else:
            self.draft_proj = None

    def _apply_draft_conditioning(
        self,
        global_h: torch.Tensor,
        draft_probs: torch.Tensor | None,
        beat_mask: torch.Tensor,
        audio: torch.Tensor | None,
        *,
        audio_nonzero: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Add audio-gated projected draft slot probabilities + beat summary.

        Args:
            global_h: Beat hidden states ``(B, T, beat_width)``.
            draft_probs: Optional Pass-1 slot probabilities ``(B, T, 48)``.
            beat_mask: Boolean valid-beat mask ``(B, T)``.
            audio: Input audio tensor ``(B, T, ...)`` used to zero-gate
                ``draft_probs`` on exact-zero beats so post-training ``zeros``
                grounding remains exact.
            audio_nonzero: Optional precomputed boolean ``(B, T)`` non-zero audio mask.

        Returns:
            Conditioned hidden states masked on padded beats.
        """
        if self.draft_proj is None or draft_probs is None:
            return global_h
        if audio_nonzero is None:
            assert audio is not None
            audio_nonzero = audio.abs().amax(dim=tuple(range(2, audio.ndim))) > 0
        m_beat = beat_mask.to(dtype=global_h.dtype).unsqueeze(-1)
        active_mask = (
            (beat_mask.to(dtype=torch.bool) & audio_nonzero)
            .to(dtype=global_h.dtype)
            .unsqueeze(-1)
        )
        p_masked = draft_probs.to(dtype=global_h.dtype) * active_mask
        p_sum = p_masked.sum(dim=-1, keepdim=True)
        p_max = p_masked.amax(dim=-1, keepdim=True)
        draft_feat = torch.cat([p_masked, p_sum, p_max], dim=-1)
        return (global_h + self.draft_proj(draft_feat)) * m_beat

    def _run_with_self_conditioning(
        self,
        inputs: dict[str, torch.Tensor],
        forward_once: Callable[
            [torch.Tensor | None], tuple[torch.Tensor, dict[str, torch.Tensor] | None]
        ],
        *,
        draft_probs: torch.Tensor | None = None,
        audio_nonzero: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        """Run 1-pass or deterministic eval 2-pass self-conditioned forward.

        During training, callers (such as ``trainers.train_placement``) pass
        ``draft_probs`` explicitly on Pass 2 outside ``torch.compile`` so
        Dynamo compiles single static graphs with zero RNG graph breaks. During
        eval (``not self.training``), ``draft_probs=None`` automatically executes
        deterministic Pass 1 -> Pass 2.

        Args:
            inputs: Model input dictionary containing ``audio`` and optional mask.
            forward_once: Single-pass callable taking optional ``draft_probs``.
            draft_probs: Optional explicit Pass-1 probability tensor ``(B, T, 48)``.
            audio_nonzero: Optional precomputed boolean ``(B, T)`` non-zero audio mask.

        Returns:
            Final ``(logits, aux)`` tuple from Pass 1 or Pass 2.
        """
        if self.self_cond_prob <= 0.0 or self.draft_proj is None:
            return forward_once(None)
        if draft_probs is not None:
            return forward_once(draft_probs)
        if self.training:
            return forward_once(None)
        with torch.no_grad():
            logits_1, _ = forward_once(None)
        p_draft, _ = self.build_self_cond_draft_probs(
            logits_1,
            inputs,
            dropout_p=0.0,
            mask_top_ratio=self.self_cond_mask_top_ratio,
            audio_nonzero=audio_nonzero,
        )
        return forward_once(p_draft)

    def _validate_and_init_common(
        self,
        *,
        sub_width: int,
        beat_width: int,
        cnn_hidden: int,
        dropout_rate: float,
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
        cond_dim: int,
        hold_active_head: bool = False,
        use_transient_stream: bool = False,
        transient_dim: int = ddcl_constants.TRANSIENT_FEATURE_DIM,
        use_acoustic_novelty: bool = False,
        beat_vocab_size: int = 0,
        beat_cardinality_head: bool = False,
        beat_transition_head: bool = False,
        secondary_feature_dim: int = 0,
        tertiary_feature_dim: int = 0,
        use_frame_ssl_attention: bool = False,
        subslot_offset_head: bool = False,
        use_hold_duration_head: bool = False,
        preserve_primary_layers: bool = False,
    ) -> None:
        """Validate common placement arguments and build shared submodules.

        Raises:
            ValueError: If any audio, conditioning, or dropout parameter is invalid.
        """
        if audio_feature_type not in ddcl_constants.AUDIO_FEATURE_TYPES:
            raise ValueError(
                "audio_feature_type must be one of "
                f"{ddcl_constants.AUDIO_FEATURE_TYPES}, got {audio_feature_type!r}"
            )
        if (
            audio_feature_type == ddcl_constants.AUDIO_FEATURE_MERT
            and n_frames_per_beat not in (constants.CNN_FRAMES_OUT, constants.N_SLOTS)
        ):
            raise ValueError(
                "MERT placement requires n_frames_per_beat in "
                f"{(constants.CNN_FRAMES_OUT, constants.N_SLOTS)}, got {n_frames_per_beat}"
            )
        if feature_dim < 1:
            raise ValueError(f"feature_dim must be positive, got {feature_dim}")
        if int(secondary_feature_dim) < 0:
            raise ValueError(
                f"secondary_feature_dim must be >= 0, got {secondary_feature_dim}"
            )
        if int(tertiary_feature_dim) < 0:
            raise ValueError(
                f"tertiary_feature_dim must be >= 0, got {tertiary_feature_dim}"
            )
        if int(tertiary_feature_dim) > 0 and int(secondary_feature_dim) <= 0:
            raise ValueError(
                "tertiary_feature_dim > 0 requires secondary_feature_dim > 0"
            )
        if int(secondary_feature_dim) + int(tertiary_feature_dim) > 0 and (
            audio_feature_type != ddcl_constants.AUDIO_FEATURE_MERT
            or int(secondary_feature_dim) + int(tertiary_feature_dim)
            >= int(feature_dim)
        ):
            raise ValueError(
                "secondary_feature_dim / tertiary_feature_dim > 0 requires "
                "audio_feature_type == 'mert' and sum < feature_dim, got "
                f"{secondary_feature_dim}, {tertiary_feature_dim}, {feature_dim}"
            )
        if n_mert_layers < 1:
            raise ValueError(f"n_mert_layers must be positive, got {n_mert_layers}")
        if mert_time_mask_max_frames < 0:
            raise ValueError(
                "mert_time_mask_max_frames must be >= 0, "
                f"got {mert_time_mask_max_frames}"
            )
        if not 0.0 <= mert_channel_dropout < 1.0:
            raise ValueError(
                f"mert_channel_dropout must be in [0, 1), got {mert_channel_dropout}"
            )
        if difficulty_source not in constants.DIFFICULTY_SOURCES:
            raise ValueError(
                "difficulty_source must be one of "
                f"{constants.DIFFICULTY_SOURCES}, got {difficulty_source!r}"
            )
        if beat_this_channels not in constants.BEAT_THIS_CHANNEL_MODES:
            raise ValueError(
                "beat_this_channels must be one of "
                f"{constants.BEAT_THIS_CHANNEL_MODES}, got {beat_this_channels!r}"
            )
        if cond_dim < 4:
            raise ValueError(f"cond_dim must be >= 4, got {cond_dim}")

        self.cnn_hidden = int(cnn_hidden)
        self.dropout_rate = float(dropout_rate)
        self.audio_feature_type = str(audio_feature_type)
        self.n_frames_per_beat = int(n_frames_per_beat)
        self.feature_dim = int(feature_dim)
        self.n_mert_layers = int(n_mert_layers)
        self.mert_time_mask_max_frames = int(mert_time_mask_max_frames)
        self.mert_channel_dropout = float(mert_channel_dropout)
        self.mert_time_mask_preserve_downbeat = bool(mert_time_mask_preserve_downbeat)
        self.beat_aux_head = bool(beat_aux_head)
        self.difficulty_source = str(difficulty_source)
        self.use_song_progress = bool(use_song_progress)
        self.use_beat_this_activations = bool(use_beat_this_activations)
        self.beat_this_channels = str(beat_this_channels)
        self.hold_event_head = bool(hold_event_head)
        self.hold_event_temporal_conv = bool(hold_event_temporal_conv)
        self.hold_active_head = bool(hold_active_head)
        if self.hold_active_head and not self.hold_event_head:
            raise ValueError("hold_active_head=True requires hold_event_head=True")
        self.use_audio_context = bool(use_audio_context)
        self.use_transient_stream = bool(use_transient_stream)
        self.transient_dim = int(transient_dim)
        self.use_acoustic_novelty = bool(use_acoustic_novelty)
        self.cond_dim = int(cond_dim)
        self.secondary_feature_dim = int(secondary_feature_dim)
        self.tertiary_feature_dim = int(tertiary_feature_dim)
        self.use_frame_ssl_attention = bool(use_frame_ssl_attention)
        self.subslot_offset_head = bool(subslot_offset_head)
        self.use_hold_duration_head = bool(use_hold_duration_head)
        self.preserve_primary_layers = bool(preserve_primary_layers)
        self.subbeat_frames_out = (
            self.n_frames_per_beat
            if self.audio_feature_type == ddcl_constants.AUDIO_FEATURE_MERT
            else constants.CNN_FRAMES_OUT
        )

        self.beat_cnn = None
        self.beat_mert = None
        if self.audio_feature_type == ddcl_constants.AUDIO_FEATURE_MERT:
            self.beat_mert = encoders.ItgptBeatMertEncoder(
                self.feature_dim,
                sub_width,
                dropout_rate=self.dropout_rate,
                n_mert_layers=self.n_mert_layers,
                mert_time_mask_max_frames=self.mert_time_mask_max_frames,
                mert_channel_dropout=self.mert_channel_dropout,
                mert_time_mask_preserve_downbeat=self.mert_time_mask_preserve_downbeat,
                secondary_feature_dim=self.secondary_feature_dim,
                tertiary_feature_dim=self.tertiary_feature_dim,
                use_frame_ssl_attention=self.use_frame_ssl_attention,
            )
        else:
            self.beat_cnn = encoders.ItgptBeatCNNEncoder(sub_width, self.cnn_hidden)

        self.beat_act_proj = None
        if self.use_beat_this_activations:
            act_in_dim = (
                ddcl_constants.BEAT_THIS_ACT_DIM
                if self.beat_this_channels == constants.BEAT_THIS_CHANNELS_BOTH
                else 1
            )
            self.beat_act_proj = nn.Linear(act_in_dim, sub_width)
            nn.init.zeros_(self.beat_act_proj.weight)
            nn.init.zeros_(self.beat_act_proj.bias)

        self.sub_ctx_proj = None
        self.beat_ctx_proj = None
        if self.use_audio_context:
            self.sub_ctx_proj = nn.Linear(audio_context.SUBBEAT_CONTEXT_DIM, sub_width)
            nn.init.zeros_(self.sub_ctx_proj.weight)
            nn.init.zeros_(self.sub_ctx_proj.bias)
            self.beat_ctx_proj = nn.Linear(audio_context.BEAT_CONTEXT_DIM, beat_width)
            nn.init.zeros_(self.beat_ctx_proj.weight)
            nn.init.zeros_(self.beat_ctx_proj.bias)

        self.transient_stem: subbeat_encoder.TransientSubBeatEncoder | None = (
            subbeat_encoder.TransientSubBeatEncoder(
                sub_width, transient_dim=self.transient_dim
            )
            if self.use_transient_stream
            else None
        )
        self.novelty_proj: nn.Linear | None = None
        if self.use_acoustic_novelty:
            self.novelty_proj = nn.Linear(
                audio_context.NOVELTY_CONTEXT_DIM, beat_width, bias=False
            )
            nn.init.zeros_(self.novelty_proj.weight)
        self._compiled_extract_audio_context = None
        self._compiled_extract_acoustic_novelty = None
        self._compiled_extract_audio_context_and_novelty = None

        self.song_progress_proj = None
        if self.use_song_progress:
            self.song_progress_proj = nn.Linear(2, beat_width)
            nn.init.zeros_(self.song_progress_proj.weight)
            nn.init.zeros_(self.song_progress_proj.bias)

        diff_min, diff_max = (
            (constants.MIN_DENSITY, constants.MAX_DENSITY)
            if self.difficulty_source == constants.DIFFICULTY_SOURCE_DENSITY
            else (constants.MIN_DIFFICULTY, constants.MAX_DIFFICULTY)
        )
        self.cond_encoder = common.ScalarCondEncoder(
            self.cond_dim,
            diff_min=diff_min,
            diff_max=diff_max,
        )
        self.beat_aux = (
            encoders.ItgptBeatAuxHead(beat_width, constants.N_SLOTS)
            if self.beat_aux_head
            else None
        )
        self.hold_event = (
            encoders.ItgptHoldEventHead(
                beat_width,
                constants.N_SLOTS,
                temporal_conv=self.hold_event_temporal_conv,
                active_hold_head=self.hold_active_head,
            )
            if self.hold_event_head
            else None
        )
        vocab_k = int(beat_vocab_size)
        if vocab_k < 0:
            raise ValueError(f"beat_vocab_size must be >= 0, got {beat_vocab_size}")
        self.beat_vocab_size = vocab_k
        self.beat_cardinality_head = bool(beat_cardinality_head or vocab_k > 0)
        self.vocab_head = None
        self.card_head = None
        if self.beat_vocab_size > 0:
            self.vocab_head = nn.Linear(
                beat_width, self.beat_vocab_size + 2, bias=False
            )
            common.init_linear_or_conv(self.vocab_head)
            self.register_buffer(
                "beat_vocab_patterns",
                torch.zeros(
                    self.beat_vocab_size + 1, constants.N_SLOTS, dtype=torch.float32
                ),
            )
        else:
            self.beat_vocab_patterns = None
        if self.beat_cardinality_head:
            self.card_head = nn.Linear(beat_width, 6, bias=False)
            common.init_linear_or_conv(self.card_head)
        self.beat_transition_head = bool(beat_transition_head)
        self.trans_head = None
        if self.beat_transition_head:
            self.trans_head = nn.Linear(3 * beat_width, 1, bias=False)
            common.init_linear_or_conv(self.trans_head)
        self.offset_head = None
        if self.subslot_offset_head:
            self.offset_head = nn.Linear(beat_width, constants.N_SLOTS)
            nn.init.zeros_(self.offset_head.weight)
            if self.offset_head.bias is not None:
                nn.init.zeros_(self.offset_head.bias)
        self.hold_dur_head = None
        if self.use_hold_duration_head:
            self.hold_dur_head = nn.Linear(
                beat_width,
                constants.N_SLOTS * hold_duration.HOLD_DUR_NUM_BUCKETS,
            )
            nn.init.zeros_(self.hold_dur_head.weight)
            if self.hold_dur_head.bias is not None:
                nn.init.zeros_(self.hold_dur_head.bias)
        self.draft_proj = None
        self.self_cond_prob = 0.0
        self.self_cond_dropout = 0.40
        self.self_cond_mask_top_ratio = 0.0
        self.use_global_song_style = False
        self.global_style_refiner = None

    def _init_global_song_style(
        self,
        *,
        beat_width: int,
        use_global_song_style: bool = False,
    ) -> None:
        """Initialize optional Moonshot #14C whole-song style refiner.

        Args:
            beat_width: Beat-resolution hidden width ``d_model`` or ``d_beat``.
            use_global_song_style: Enable :class:`GlobalSongStyleRefiner` when
                True (``False`` registers zero extra parameters).
        """
        self.use_global_song_style = bool(use_global_song_style)
        if self.use_global_song_style:
            self.global_style_refiner = global_style.GlobalSongStyleRefiner(
                beat_width,
                n_slots=constants.N_SLOTS,
            )
        else:
            self.global_style_refiner = None

    def set_beat_vocab_patterns(self, patterns: torch.Tensor) -> None:
        """Populate the registered ``beat_vocab_patterns`` buffer in place.

        Args:
            patterns: Binary tensor of shape ``(beat_vocab_size + 1, 48)``.

        Raises:
            RuntimeError: If ``beat_vocab_size == 0`` (buffer not registered).
            ValueError: If ``patterns`` shape does not match ``(K + 1, 48)``.
        """
        if self.beat_vocab_patterns is None:
            raise RuntimeError(
                "Cannot set beat_vocab_patterns when beat_vocab_size == 0"
            )
        expected = tuple(self.beat_vocab_patterns.shape)
        if tuple(patterns.shape) != expected:
            raise ValueError(
                f"Expected beat_vocab_patterns shape {expected}, "
                f"got {tuple(patterns.shape)}"
            )
        self.beat_vocab_patterns.copy_(
            patterns.to(
                device=self.beat_vocab_patterns.device,
                dtype=self.beat_vocab_patterns.dtype,
            )
        )

    def _encode_subbeat_inputs(
        self, inputs: dict[str, torch.Tensor]
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None,
        torch.Tensor,
        bool,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Encode sub-beat audio frames, optional audio context, and transient stream.

        Args:
            inputs: Model input dictionary containing ``audio``, ``bpm``,
                and ``difficulty`` (and optional ``transient``).

        Returns:
            Tuple ``(h_sub, beat_ctx, beat_mask, all_valid_hint, transient_feat,
            transient_feat48)`` where ``h_sub`` has shape ``(B * T, 24, sub_width)``
            (masked to 0 on padded beats), ``beat_ctx`` is ``(B, T, 16)`` or
            ``None``, ``beat_mask`` is boolean ``(B, T)``, ``all_valid_hint``
            indicates whether all beats are guaranteed valid without syncing,
            ``transient_feat`` is ``(B, T, 24, sub_width)`` or ``None``, and
            ``transient_feat48`` is ``(B, T, 48, sub_width)`` or ``None``.

        Raises:
            RuntimeError: If the configured audio encoder is missing.
        """
        audio = inputs["audio"]
        batch_size = int(audio.shape[0])
        n_beats = int(audio.shape[1])
        n_beat_rows = batch_size * n_beats
        beat_mask, all_valid_hint = audio_context.resolve_beat_mask_with_hint(
            inputs, audio
        )
        m_sub = beat_mask.to(dtype=torch.bool).view(n_beat_rows, 1, 1)

        if self.audio_feature_type == ddcl_constants.AUDIO_FEATURE_MERT:
            if self.beat_mert is None:
                raise RuntimeError("beat_mert encoder is not initialized")
            if (
                self.n_mert_layers > 1
                and self.secondary_feature_dim > 0
                and audio.ndim == 4
                and int(audio.shape[-1])
                == self.n_mert_layers * self.beat_mert.primary_feature_dim
                + self.secondary_feature_dim
                + self.tertiary_feature_dim
            ):
                mert_in = audio.reshape(n_beat_rows, self.n_frames_per_beat, -1)
            else:
                tail = (
                    (self.n_mert_layers, self.feature_dim)
                    if self.n_mert_layers > 1
                    else (self.feature_dim,)
                )
                mert_in = audio.reshape(n_beat_rows, self.n_frames_per_beat, *tail)
            hidden = self.beat_mert(mert_in)
        else:
            if self.beat_cnn is None:
                raise RuntimeError("beat_cnn encoder is not initialized")
            conv_in = audio.reshape(
                n_beat_rows,
                constants.N_FRAMES_PER_BEAT,
                constants.N_MELS,
                constants.N_CHANNELS,
            )
            hidden = self.beat_cnn(conv_in)

        sub_frames = int(hidden.shape[1])
        if self.beat_act_proj is not None and "beat_act" in inputs:
            raw_act = inputs["beat_act"]
            if raw_act.shape[-1] == ddcl_constants.BEAT_THIS_ACT_DIM:
                if self.beat_this_channels == constants.BEAT_THIS_CHANNELS_BEAT:
                    raw_act = raw_act[..., 0:1]
                elif self.beat_this_channels == constants.BEAT_THIS_CHANNELS_DOWNBEAT:
                    raw_act = raw_act[..., 1:2]
            beat_act = raw_act.reshape(
                n_beat_rows,
                sub_frames,
                self.beat_act_proj.in_features,
            )
            hidden = hidden + self.beat_act_proj(beat_act.to(hidden.dtype))

        beat_ctx: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None = None
        if self.use_audio_context and self.sub_ctx_proj is not None:
            if self.use_acoustic_novelty and self.novelty_proj is not None:
                if self._compiled_extract_audio_context_and_novelty is not None:
                    common.mark_dynamic_dims(audio, (0, 1))
                    common.mark_dynamic_dims(beat_mask, (0, 1))
                    b_ctx, subbeat_ctx, novelty = (
                        self._compiled_extract_audio_context_and_novelty(
                            audio, beat_mask
                        )
                    )
                else:
                    b_ctx, subbeat_ctx, novelty = (
                        audio_context.extract_audio_context_and_novelty(
                            audio, beat_mask
                        )
                    )
                beat_ctx = (b_ctx, novelty)
            elif self._compiled_extract_audio_context is not None:
                common.mark_dynamic_dims(audio, (0, 1))
                common.mark_dynamic_dims(beat_mask, (0, 1))
                beat_ctx, subbeat_ctx = self._compiled_extract_audio_context(
                    audio, beat_mask
                )
            else:
                beat_ctx, subbeat_ctx = audio_context.extract_audio_context(
                    audio, beat_mask
                )
            sub_flat = subbeat_ctx.reshape(
                n_beat_rows,
                sub_frames,
                audio_context.SUBBEAT_CONTEXT_DIM,
            )
            hidden = hidden + self.sub_ctx_proj(sub_flat.to(hidden.dtype))

        transient_feat: torch.Tensor | None = None
        transient_feat48: torch.Tensor | None = None
        if self.transient_stem is not None and "transient" in inputs:
            hidden, transient_feat, transient_feat48 = (
                self.transient_stem.encode_with_slot48(
                    hidden, inputs["transient"], beat_mask
                )
            )

        hidden = hidden * m_sub.to(hidden.dtype)
        return (
            hidden,
            beat_ctx,
            beat_mask,
            all_valid_hint,
            transient_feat,
            transient_feat48,
        )

    def _add_slot48_transient_logits(
        self,
        logits: torch.Tensor,
        h_sub24: torch.Tensor,
        transient_feat48: torch.Tensor | None,
        beat_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Inject native 48-slot transient FiLM/residual delta into final slot logits."""
        if self.transient_stem is not None:
            if transient_feat48 is not None:
                logits = logits + self.transient_stem.slot48_logit_delta(
                    h_sub24, transient_feat48, beat_mask
                )
            else:
                logits = logits + self.transient_stem.slot48_zero_grad_tie()
        return logits

    def _add_beat_audio_context(
        self,
        global_h: torch.Tensor,
        inputs: dict[str, torch.Tensor],
        beat_ctx: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None,
        beat_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Fuse beat-level audio context and optional multi-lag novelty."""
        m_beat = beat_mask.to(dtype=global_h.dtype).unsqueeze(-1)
        precomputed_novelty: torch.Tensor | None = None
        beat_ctx_t: torch.Tensor | None
        if isinstance(beat_ctx, tuple):
            beat_ctx_t, precomputed_novelty = beat_ctx
        else:
            beat_ctx_t = beat_ctx
        if self.beat_ctx_proj is not None and beat_ctx_t is not None:
            global_h = (
                global_h + self.beat_ctx_proj(beat_ctx_t.to(global_h.dtype))
            ) * m_beat
        if self.use_acoustic_novelty and self.novelty_proj is not None:
            if precomputed_novelty is not None:
                novelty = precomputed_novelty
            elif self._compiled_extract_acoustic_novelty is not None:
                common.mark_dynamic_dims(inputs["audio"], (0, 1))
                common.mark_dynamic_dims(beat_mask, (0, 1))
                novelty = self._compiled_extract_acoustic_novelty(
                    inputs["audio"], beat_mask
                )
            else:
                novelty = audio_context.extract_acoustic_novelty(
                    inputs["audio"], beat_mask
                )
            global_h = (
                global_h + self.novelty_proj(novelty.to(global_h.dtype))
            ) * m_beat
        return global_h

    def _common_model_config(self) -> dict[str, object]:
        """Return common placement constructor kwargs shared by all families."""
        cfg: dict[str, object] = {
            "cnn_hidden": self.cnn_hidden,
            "dropout_rate": self.dropout_rate,
            "cond_dim": self.cond_dim,
            "audio_feature_type": self.audio_feature_type,
            "n_frames_per_beat": self.n_frames_per_beat,
            "feature_dim": self.feature_dim,
            "n_mert_layers": self.n_mert_layers,
            "mert_time_mask_max_frames": self.mert_time_mask_max_frames,
            "mert_channel_dropout": self.mert_channel_dropout,
            "mert_time_mask_preserve_downbeat": self.mert_time_mask_preserve_downbeat,
            "beat_aux_head": self.beat_aux_head,
            "difficulty_source": self.difficulty_source,
            "use_song_progress": self.use_song_progress,
            "use_beat_this_activations": self.use_beat_this_activations,
            "beat_this_channels": self.beat_this_channels,
            "hold_event_head": self.hold_event_head,
            "hold_event_temporal_conv": self.hold_event_temporal_conv,
            "use_audio_context": self.use_audio_context,
        }
        if self.use_transient_stream:
            cfg["use_transient_stream"] = self.use_transient_stream
        if self.use_acoustic_novelty:
            cfg["use_acoustic_novelty"] = self.use_acoustic_novelty
        if self.beat_vocab_size > 0:
            cfg["beat_vocab_size"] = self.beat_vocab_size
        if self.beat_cardinality_head:
            cfg["beat_cardinality_head"] = self.beat_cardinality_head
        if self.beat_transition_head:
            cfg["beat_transition_head"] = self.beat_transition_head
        if self.use_global_song_style:
            cfg["use_global_song_style"] = self.use_global_song_style
        if self.secondary_feature_dim > 0:
            cfg["secondary_feature_dim"] = self.secondary_feature_dim
        if self.tertiary_feature_dim > 0:
            cfg["tertiary_feature_dim"] = self.tertiary_feature_dim
        if self.use_frame_ssl_attention:
            cfg["use_frame_ssl_attention"] = self.use_frame_ssl_attention
        if self.subslot_offset_head:
            cfg["subslot_offset_head"] = self.subslot_offset_head
        if self.transient_dim != ddcl_constants.TRANSIENT_FEATURE_DIM:
            cfg["transient_dim"] = self.transient_dim
        if self.use_hold_duration_head:
            cfg["use_hold_duration_head"] = self.use_hold_duration_head
        if self.hold_active_head:
            cfg["hold_active_head"] = self.hold_active_head
        if self.preserve_primary_layers:
            cfg["preserve_primary_layers"] = self.preserve_primary_layers
        return cfg

    def _add_song_progress(
        self,
        global_h: torch.Tensor,
        inputs: dict[str, torch.Tensor],
        beat_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Add mask-safe song progress projection when enabled."""
        if self.song_progress_proj is None:
            return global_h
        del inputs
        # Always compute mask-safe progress from beat_mask so padded beats never shift real progress.
        progress = audio_context.masked_song_progress(beat_mask)
        m = beat_mask.to(dtype=global_h.dtype).unsqueeze(-1)
        return (global_h + self.song_progress_proj(progress.to(global_h.dtype))) * m

    def _apply_aux_heads(
        self,
        logits: torch.Tensor,
        global_h: torch.Tensor,
        *,
        audio: torch.Tensor | None = None,
        beat_mask: torch.Tensor | None = None,
        audio_nonzero: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        """Apply optional aux heads and whole-song style refinement."""
        aux: dict[str, torch.Tensor] | None = None
        dev_type = (
            global_h.device.type
            if global_h.device.type in ("cuda", "cpu", "tpu", "xla")
            else "cpu"
        )
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            logits_fp32 = logits.float()
            h_fp32 = global_h.float()
            if self.beat_aux is not None:
                beat_active_logit, beat_count_pred, slot_delta = self.beat_aux(h_fp32)
                logits_fp32 = logits_fp32 + slot_delta
                aux = {
                    "beat_active_logit": beat_active_logit,
                    "beat_count_pred": beat_count_pred,
                }
            if self.hold_event is not None:
                hs_logits, he_logits, active_logits, hold_slot_delta = (
                    self.hold_event.forward_full(h_fp32)
                )
                logits_fp32 = logits_fp32 + hold_slot_delta
                if aux is None:
                    aux = {}
                aux["hold_start_logits"] = hs_logits
                aux["hold_end_logits"] = he_logits
                if active_logits is not None:
                    aux["active_hold_logits"] = active_logits
            if self.vocab_head is not None:
                if aux is None:
                    aux = {}
                aux["beat_vocab_logits"] = self.vocab_head(h_fp32)
            if self.card_head is not None:
                if aux is None:
                    aux = {}
                aux["beat_card_logits"] = self.card_head(h_fp32)
            if self.trans_head is not None:
                if aux is None:
                    aux = {}
                batch_size = int(h_fp32.shape[0])
                n_beats = int(h_fp32.shape[1])
                if n_beats <= 1:
                    trans_logits = torch.zeros(
                        (batch_size, n_beats),
                        dtype=torch.float32,
                        device=h_fp32.device,
                    )
                else:
                    h_curr = h_fp32[:, 1:, :]
                    h_prev = h_fp32[:, :-1, :]
                    pair_feat = torch.cat([h_curr, h_prev, h_curr * h_prev], dim=-1)
                    pair_logits = self.trans_head(pair_feat).squeeze(-1)
                    zero_t0 = torch.zeros(
                        (batch_size, 1), dtype=torch.float32, device=h_fp32.device
                    )
                    trans_logits = torch.cat([zero_t0, pair_logits], dim=1)
                if audio_nonzero is not None:
                    trans_logits = trans_logits * audio_nonzero.to(dtype=torch.float32)
                elif audio is not None:
                    audio_nz = (
                        audio.abs().amax(dim=tuple(range(2, audio.ndim))) > 0
                    ).to(dtype=torch.float32)
                    trans_logits = trans_logits * audio_nz
                aux["beat_transition_logits"] = trans_logits
            if self.global_style_refiner is not None:
                beat_mask_eff = (
                    beat_mask.to(dtype=torch.bool)
                    if beat_mask is not None
                    else torch.ones(
                        logits_fp32.shape[:2],
                        dtype=torch.bool,
                        device=logits_fp32.device,
                    )
                )
                audio_nz = (
                    audio_nonzero.to(dtype=torch.bool)
                    if audio_nonzero is not None
                    else (
                        audio.abs().amax(dim=tuple(range(2, audio.ndim))) > 0
                        if audio is not None
                        else beat_mask_eff
                    )
                )
                logits_fp32, draft_slot_logits = self.global_style_refiner(
                    h_fp32,
                    logits_fp32,
                    beat_mask_eff,
                    audio_nz,
                )
                if aux is None:
                    aux = {}
                aux["draft_slot_logits"] = draft_slot_logits
            if self.offset_head is not None:
                if aux is None:
                    aux = {}
                aux["subslot_offset"] = 0.5 * torch.tanh(self.offset_head(h_fp32))
            if self.hold_dur_head is not None:
                if aux is None:
                    aux = {}
                bsz, n_beats, _ = h_fp32.shape
                aux["hold_dur_logits"] = self.hold_dur_head(h_fp32).view(
                    bsz,
                    n_beats,
                    constants.N_SLOTS,
                    hold_duration.HOLD_DUR_NUM_BUCKETS,
                )
        return logits_fp32, aux

    def model_config(self) -> dict[str, object]:
        """Return JSON-serializable constructor kwargs for checkpointing."""
        raise NotImplementedError

    def _forward_with_draft(
        self,
        inputs: dict[str, torch.Tensor],
        draft_probs: torch.Tensor | None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        """Run one forward pass conditioned on optional ``draft_probs``."""
        del inputs, draft_probs
        raise NotImplementedError

    def forward_with_aux(
        self,
        inputs: dict[str, torch.Tensor],
        *,
        draft_probs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        """Run model and return float32 logits plus optional aux dictionary."""
        return self._run_with_self_conditioning(
            inputs,
            lambda draft: self._forward_with_draft(inputs, draft),
            draft_probs=draft_probs,
        )

    def forward_with_hold_probs(
        self, inputs: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Run encoder and return ``(any_probs, hold_start_probs, hold_end_probs)``.

        Args:
            inputs: Dict with ``audio``, ``bpm``, and ``difficulty`` tensors.

        Returns:
            Tuple ``(probs, hold_start_probs, hold_end_probs)`` in float32,
            where hold probability tensors are ``None`` when
            ``hold_event_head=False``.
        """
        return encoders.forward_with_hold_probs(self, inputs)

    def forward_logits(
        self,
        inputs: dict[str, torch.Tensor],
        *,
        draft_probs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run encoder and return float32 48-slot logits.

        Args:
            inputs: Dict with ``audio``, ``bpm``, and ``difficulty`` tensors.
            draft_probs: Optional Pass-1 draft probabilities ``(B, T, 48)``.

        Returns:
            Float32 logits tensor of shape ``(batch, beats, 48)``.
        """
        logits, _ = (
            self.forward_with_aux(inputs, draft_probs=draft_probs)
            if draft_probs is not None
            else self.forward_with_aux(inputs)
        )
        return logits

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        """Run encoder and return float32 48-slot probabilities.

        Args:
            inputs: Dict with ``audio``, ``bpm``, and ``difficulty`` tensors.

        Returns:
            Float32 probabilities tensor of shape ``(batch, beats, 48)``.
        """
        return torch.sigmoid(self.forward_logits(inputs))


__all__ = [
    "BaseStage1PlacementModel",
]
