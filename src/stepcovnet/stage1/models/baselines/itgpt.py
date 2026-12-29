"""PyTorch hierarchical transformer placement from ITGPT (`omalley2026itgpt`).

Re-exports hierarchical transformer blocks (:mod:`stepcovnet.stage1.models.baselines.transformer`),
beat encoders/heads (:mod:`stepcovnet.stage1.models.baselines.encoders`), and placement losses
(:mod:`stepcovnet.stage1.losses`) alongside :class:`ItgptPlacementModel` and
:func:`build_itgpt_placement_model`.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet import runtime
from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.stage1 import constants
from stepcovnet.stage1.losses import (
    ItgptPlacementLoss,
    compute_beat_aux_loss,
    compute_bernoulli_rdrop_kl,
    compute_hold_end_active_loss,
    compute_hold_event_loss,
    grid_importance_weights,
)
from stepcovnet.stage1.models.baselines.encoders import (
    ItgptBeatAuxHead,
    ItgptBeatCNNEncoder,
    ItgptBeatMertEncoder,
    ItgptConditionProj,
    ItgptConvHead,
    ItgptHoldEventHead,
    _fp32_linear,
    forward_with_hold_probs,
)
from stepcovnet.stage1.models.baselines.transformer import (
    ItgptEncoderBlock,
    ItgptFFN,
    ItgptGatedCompression,
    ItgptHierarchicalAttnBlock,
    ItgptMultiHeadSelfAttention,
    ItgptNormlessEncoderBlock,
    ItgptRmsNorm,
    _init_linear_or_conv,
)
from stepcovnet.stage1.models.families import common

__all__ = [
    "ItgptBeatAuxHead",
    "ItgptBeatCNNEncoder",
    "ItgptBeatMertEncoder",
    "ItgptConditionProj",
    "ItgptConvHead",
    "ItgptEncoderBlock",
    "ItgptFFN",
    "ItgptGatedCompression",
    "ItgptHierarchicalAttnBlock",
    "ItgptHoldEventHead",
    "ItgptMultiHeadSelfAttention",
    "ItgptNormlessEncoderBlock",
    "ItgptPlacementLoss",
    "ItgptPlacementModel",
    "ItgptRmsNorm",
    "build_itgpt_placement_model",
    "compute_beat_aux_loss",
    "compute_bernoulli_rdrop_kl",
    "compute_hold_end_active_loss",
    "compute_hold_event_loss",
    "grid_importance_weights",
]


class ItgptPlacementModel(nn.Module):
    """PyTorch ITGPT hierarchical placement network (dynamic beat length).

    Args:
        d_model: Transformer width.
        n_heads: Attention heads.
        n_enc_layers: Global encoder depth.
        cnn_hidden: Beat CNN base channels.
        dropout_rate: Dropout.
        max_beats: Positional table length.
        audio_feature_type: Beat audio frontend (``"logmel"`` or ``"mert"``).
        n_frames_per_beat: Input frames per beat (``32`` for log-mel, ``24``
            for MERT).
        feature_dim: Per-frame feature width when ``audio_feature_type == "mert"``.
        n_mert_layers: Stacked MERT layer count (``1`` disables layer mixing).
        mert_time_mask_max_frames: SpecAugment maximum contiguous MERT frames
            zeroed per beat during training (``0`` disables).
        mert_channel_dropout: Channel-wise dropout probability across the MERT
            feature axis per beat during training (``0.0`` disables).
        mert_time_mask_preserve_downbeat: If True, keep beat frame ``0``
            unmasked when sampling MERT SpecAugment time masks.
        beat_aux_head: If True, add an auxiliary per-beat activity/density head
            on post-``conv_head`` features with a zero-initialized residual slot
            modulation.
        difficulty_source: Scalar conditioning signal passed as ``difficulty``
            (``"meter"`` uses ``[1, 50]`` bounds; ``"density"`` uses ``[0, 6]``
            mean steps per beat bounds).
        use_song_progress: If True, add a zero-initialized projection of
            normalized per-beat song progress ``[t/(T-1), 1-t/(T-1)]`` into
            ``level6``.
        use_beat_this_activations: If True, add a zero-initialized projection of
            per-frame Beat This! activations ``(2,)`` or selected single channel
            into the encoded beat frame representation.
        beat_this_channels: Which Beat This! activation channels to project
            when ``use_beat_this_activations`` is True (``"both"``, ``"beat"``,
            or ``"downbeat"``).
        hold_event_head: If True, add an auxiliary 48-slot head predicting
            ``hold_start`` and ``hold_end`` logits with a zero-initialized
            residual slot modulation into main ``onset_head`` logits.
        hold_event_temporal_conv: If True (and ``hold_event_head=True``), add
            a cross-beat depthwise temporal conv inside ``ItgptHoldEventHead``.
        secondary_feature_dim: Optional trailing slice width within
            ``feature_dim`` belonging to a second SSL backbone (``0`` disables).
        tertiary_feature_dim: Optional trailing slice width within
            ``feature_dim`` belonging to a third SSL backbone (``0`` disables).
        use_frame_ssl_attention: If True, compute per-frame softmax layer
            attention over 4D primary SSL features via zero-init ``layer_gate``.
        subslot_offset_head: If True, add a zero-initialized ``offset_head``
            predicting sub-slot micro-offsets in ``[-0.5, +0.5]`` slots.
        preserve_primary_layers: When True, record that Dual-SSL inputs pack
            4D primary layers ``(L * D1 + D2)`` into 3D frames.

    Raises:
        ValueError: If frontend or width arguments are invalid.
    """

    def __init__(
        self,
        *,
        d_model: int = constants.D_MODEL,
        n_heads: int = constants.N_HEADS,
        n_enc_layers: int = constants.N_ENC_LAYERS,
        cnn_hidden: int = constants.CNN_HIDDEN,
        dropout_rate: float = constants.DROPOUT_RATE,
        max_beats: int = constants.MAX_BEATS,
        audio_feature_type: str = ddcl_constants.AUDIO_FEATURE_LOGMEL,
        n_frames_per_beat: int = constants.N_FRAMES_PER_BEAT,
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
        secondary_feature_dim: int = 0,
        tertiary_feature_dim: int = 0,
        use_frame_ssl_attention: bool = False,
        subslot_offset_head: bool = False,
        preserve_primary_layers: bool = False,
        fp32_autocast_heads: bool = False,
    ) -> None:
        super().__init__()
        if d_model < 1 or n_heads < 1 or d_model % n_heads != 0:
            raise ValueError(f"n_heads must divide d_model, got {n_heads}, {d_model}")
        if n_enc_layers < 1:
            raise ValueError(f"n_enc_layers must be at least 1, got {n_enc_layers}")
        if audio_feature_type not in ddcl_constants.AUDIO_FEATURE_TYPES:
            raise ValueError(
                "audio_feature_type must be one of "
                f"{ddcl_constants.AUDIO_FEATURE_TYPES}, got {audio_feature_type!r}"
            )
        if (
            audio_feature_type == ddcl_constants.AUDIO_FEATURE_MERT
            and n_frames_per_beat != constants.CNN_FRAMES_OUT
        ):
            raise ValueError(
                "MERT ITGPT requires n_frames_per_beat == "
                f"{constants.CNN_FRAMES_OUT}, got {n_frames_per_beat}"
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

        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_enc_layers = int(n_enc_layers)
        self.cnn_hidden = int(cnn_hidden)
        self.dropout_rate = float(dropout_rate)
        self.max_beats = int(max_beats)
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
        self.secondary_feature_dim = int(secondary_feature_dim)
        self.tertiary_feature_dim = int(tertiary_feature_dim)
        self.use_frame_ssl_attention = bool(use_frame_ssl_attention)
        self.subslot_offset_head = bool(subslot_offset_head)
        self.preserve_primary_layers = bool(preserve_primary_layers)
        self.fp32_autocast_heads = bool(fp32_autocast_heads)

        self.beat_cnn: ItgptBeatCNNEncoder | None = None
        self.beat_mert: ItgptBeatMertEncoder | None = None
        if self.audio_feature_type == ddcl_constants.AUDIO_FEATURE_MERT:
            self.beat_mert = ItgptBeatMertEncoder(
                self.feature_dim,
                self.d_model,
                dropout_rate=self.dropout_rate,
                n_mert_layers=self.n_mert_layers,
                mert_time_mask_max_frames=self.mert_time_mask_max_frames,
                mert_channel_dropout=self.mert_channel_dropout,
                mert_time_mask_preserve_downbeat=self.mert_time_mask_preserve_downbeat,
                secondary_feature_dim=self.secondary_feature_dim,
                tertiary_feature_dim=self.tertiary_feature_dim,
                use_frame_ssl_attention=self.use_frame_ssl_attention,
                fp32_autocast_heads=self.fp32_autocast_heads,
            )
        else:
            self.beat_cnn = ItgptBeatCNNEncoder(self.d_model, self.cnn_hidden)

        self.beat_act_proj: nn.Linear | None = None
        if self.use_beat_this_activations:
            act_in_dim = (
                ddcl_constants.BEAT_THIS_ACT_DIM
                if self.beat_this_channels == constants.BEAT_THIS_CHANNELS_BOTH
                else 1
            )
            self.beat_act_proj = nn.Linear(act_in_dim, self.d_model)
            nn.init.zeros_(self.beat_act_proj.weight)
            nn.init.zeros_(self.beat_act_proj.bias)

        diff_min, diff_max = (
            (constants.MIN_DENSITY, constants.MAX_DENSITY)
            if self.difficulty_source == constants.DIFFICULTY_SOURCE_DENSITY
            else (constants.MIN_DIFFICULTY, constants.MAX_DIFFICULTY)
        )
        self.diff_proj = ItgptConditionProj(
            self.d_model,
            diff_min,
            diff_max,
        )
        self.bpm_proj = ItgptConditionProj(
            self.d_model,
            constants.MIN_BPM,
            constants.MAX_BPM,
        )

        self.level1 = ItgptHierarchicalAttnBlock(
            self.d_model,
            self.n_heads,
            self.dropout_rate,
            frames_per_beat=constants.CNN_FRAMES_OUT,
            beats_per_chunk=1,
        )
        self.level2 = ItgptHierarchicalAttnBlock(
            self.d_model,
            self.n_heads,
            self.dropout_rate,
            frames_per_beat=constants.CNN_FRAMES_OUT,
            beats_per_chunk=4,
        )
        self.level3 = ItgptHierarchicalAttnBlock(
            self.d_model,
            self.n_heads,
            self.dropout_rate,
            frames_per_beat=constants.CNN_FRAMES_OUT,
            beats_per_chunk=16,
        )
        self.level4 = ItgptHierarchicalAttnBlock(
            self.d_model,
            self.n_heads,
            self.dropout_rate,
            frames_per_beat=constants.CNN_FRAMES_OUT,
            beats_per_chunk=32,
        )
        self.frame_compress = ItgptGatedCompression(4 * self.d_model, self.d_model)
        self.level5 = ItgptHierarchicalAttnBlock(
            self.d_model,
            self.n_heads,
            self.dropout_rate,
            frames_per_beat=6,
            beats_per_chunk=64,
        )
        self.beat_compress = ItgptGatedCompression(6 * self.d_model, self.d_model)
        self.level6_pos = nn.Embedding(self.max_beats + 200, self.d_model)
        nn.init.normal_(self.level6_pos.weight, mean=0.0, std=0.02)
        self.song_progress_proj: nn.Linear | None = None
        if self.use_song_progress:
            self.song_progress_proj = nn.Linear(2, self.d_model)
            nn.init.zeros_(self.song_progress_proj.weight)
            nn.init.zeros_(self.song_progress_proj.bias)

        self.level6 = nn.ModuleList(
            [
                ItgptEncoderBlock(self.d_model, self.n_heads, self.dropout_rate)
                for _ in range(self.n_enc_layers)
            ]
        )
        self.conv_head = ItgptConvHead(self.d_model, self.dropout_rate)
        self.onset_head = nn.Linear(self.d_model, constants.N_SLOTS)
        _init_linear_or_conv(self.onset_head)
        self.beat_aux: ItgptBeatAuxHead | None = (
            ItgptBeatAuxHead(self.d_model, constants.N_SLOTS)
            if self.beat_aux_head
            else None
        )
        self.hold_event: ItgptHoldEventHead | None = (
            ItgptHoldEventHead(
                self.d_model,
                constants.N_SLOTS,
                temporal_conv=self.hold_event_temporal_conv,
            )
            if self.hold_event_head
            else None
        )
        self.offset_head: nn.Linear | None = None
        if self.subslot_offset_head:
            self.offset_head = nn.Linear(self.d_model, constants.N_SLOTS)
            nn.init.zeros_(self.offset_head.weight)
            assert self.offset_head.bias is not None
            nn.init.zeros_(self.offset_head.bias)

    def encode_audio_prefix(
        self, inputs: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor | None]:
        """Encode chart-invariant sub-beat and beat-level representations."""
        audio = inputs["audio"]
        batch_size = audio.shape[0]
        n_beats = audio.shape[1]
        n_beat_rows = batch_size * n_beats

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

        if self.beat_act_proj is not None and "beat_act" in inputs:
            raw_act = inputs["beat_act"]
            if raw_act.shape[-1] == ddcl_constants.BEAT_THIS_ACT_DIM:
                if self.beat_this_channels == constants.BEAT_THIS_CHANNELS_BEAT:
                    raw_act = raw_act[..., 0:1]
                elif self.beat_this_channels == constants.BEAT_THIS_CHANNELS_DOWNBEAT:
                    raw_act = raw_act[..., 1:2]
            beat_act = raw_act.reshape(
                n_beat_rows,
                constants.CNN_FRAMES_OUT,
                self.beat_act_proj.in_features,
            )
            hidden = hidden + self.beat_act_proj(beat_act.to(hidden.dtype))

        runtime.mark_dynamic_dims(hidden, 0)
        hidden = self.level1(hidden, batch_size=batch_size, n_beats=n_beats)
        hidden = self.level2(hidden, batch_size=batch_size, n_beats=n_beats)
        hidden = self.level3(hidden, batch_size=batch_size, n_beats=n_beats)
        hidden = self.level4(hidden, batch_size=batch_size, n_beats=n_beats)
        hidden = hidden.reshape(n_beat_rows, 6, 4 * self.d_model)
        hidden = self.frame_compress(hidden)
        hidden = self.level5(hidden, batch_size=batch_size, n_beats=n_beats)
        global_h = self.beat_compress(hidden.reshape(n_beat_rows, 6 * self.d_model))
        global_h = global_h.reshape(batch_size, n_beats, self.d_model)

        beat_idx = torch.arange(n_beats, dtype=torch.long, device=global_h.device)
        pos = self.level6_pos(beat_idx)
        global_h = global_h + pos.to(global_h.dtype).unsqueeze(0)
        if self.song_progress_proj is not None:
            song_progress = inputs.get("song_progress")
            if song_progress is None:
                frac = torch.arange(
                    n_beats, dtype=torch.float32, device=global_h.device
                ) / float(max(n_beats - 1, 1))
                song_progress = (
                    torch.stack([frac, 1.0 - frac], dim=-1)
                    .unsqueeze(0)
                    .expand(batch_size, -1, -1)
                )
            global_h = global_h + self.song_progress_proj(
                song_progress[:, :n_beats].to(global_h.dtype)
            )
        audio_nonzero = common.any_nonzero(audio, start_dim=2)
        return {
            "global_h": global_h,
            "audio_nonzero": audio_nonzero,
        }

    def forward_from_audio_prefix(
        self,
        prefix: dict[str, torch.Tensor | None],
        *,
        bpm: torch.Tensor,
        difficulty: torch.Tensor,
        draft_probs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        """Run difficulty/BPM-conditioned transformer suffix from cached prefix."""
        del draft_probs
        global_h = prefix["global_h"]
        assert global_h is not None
        batch_size = int(bpm.shape[0])
        if int(global_h.shape[0]) != batch_size:
            global_h = global_h.expand(batch_size, int(global_h.shape[1]), -1)
        diff_tok = self.diff_proj(difficulty).to(global_h.dtype)
        bpm_tok = self.bpm_proj(bpm).to(global_h.dtype)
        global_h = torch.cat([diff_tok, bpm_tok, global_h], dim=1)
        runtime.mark_dynamic_dims(global_h, (0, 1))
        for block in self.level6:
            global_h = block(global_h)
        global_h = global_h[:, 2:, :]
        global_h = self.conv_head(global_h)
        # Keep onset head in fp32 for numerical stability under autocast when opted in.
        if self.fp32_autocast_heads:
            logits = _fp32_linear(global_h, self.onset_head)
        else:
            logits = nn_func.linear(
                global_h.float(),
                self.onset_head.weight.float(),
                self.onset_head.bias.float()
                if self.onset_head.bias is not None
                else None,
            )
        aux: dict[str, torch.Tensor] | None = None
        if self.beat_aux is not None:
            beat_active_logit, beat_count_pred, slot_delta = self.beat_aux(global_h)
            logits = logits + slot_delta
            aux = {
                "beat_active_logit": beat_active_logit,
                "beat_count_pred": beat_count_pred,
            }
        if self.hold_event is not None:
            hs_logits, he_logits, hold_slot_delta = self.hold_event(global_h)
            logits = logits + hold_slot_delta
            if aux is None:
                aux = {}
            aux["hold_start_logits"] = hs_logits
            aux["hold_end_logits"] = he_logits
        if self.offset_head is not None:
            if aux is None:
                aux = {}
            offset_raw = (
                _fp32_linear(global_h, self.offset_head)
                if self.fp32_autocast_heads
                else nn_func.linear(
                    global_h.float(),
                    self.offset_head.weight.float(),
                    self.offset_head.bias.float()
                    if self.offset_head.bias is not None
                    else None,
                )
            )
            aux["subslot_offset"] = 0.5 * torch.tanh(offset_raw)
        return logits, aux

    def forward_with_aux(
        self, inputs: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        """Run the hierarchical encoder and return float32 logits plus optional aux.

        Args:
            inputs: Dict with ``audio``, ``bpm``, and ``difficulty`` tensors.

        Returns:
            Tuple ``(logits, aux)`` where ``logits`` has shape
            ``(batch, beats, 48)`` in float32 and ``aux`` is a dict with
            ``beat_active_logit`` and ``beat_count_pred`` when
            ``beat_aux_head`` is True, else None.

        Raises:
            RuntimeError: If the active beat encoder was not initialized.
        """
        prefix = self.encode_audio_prefix(inputs)
        return self.forward_from_audio_prefix(
            prefix, bpm=inputs["bpm"], difficulty=inputs["difficulty"]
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
        return forward_with_hold_probs(self, inputs)

    def forward_logits(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        """Run the hierarchical encoder and return float32 slot logits.

        Args:
            inputs: Dict with ``audio``, ``bpm``, and ``difficulty`` tensors.

        Returns:
            Float32 logits tensor of shape ``(batch, beats, 48)``.
        """
        logits, _ = self.forward_with_aux(inputs)
        return logits

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        """Run the hierarchical encoder and return float32 slot probabilities.

        Args:
            inputs: Dict with ``audio``, ``bpm``, and ``difficulty`` tensors.

        Returns:
            Float32 probabilities tensor of shape ``(batch, beats, 48)``.
        """
        return torch.sigmoid(self.forward_logits(inputs))

    def model_config(self) -> dict[str, object]:
        """Return constructor kwargs for checkpoint serialization.

        Returns:
            JSON-serializable constructor kwargs mapping.
        """
        cfg: dict[str, object] = {
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_enc_layers": self.n_enc_layers,
            "cnn_hidden": self.cnn_hidden,
            "dropout_rate": self.dropout_rate,
            "max_beats": self.max_beats,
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
        }
        if self.secondary_feature_dim > 0:
            cfg["secondary_feature_dim"] = self.secondary_feature_dim
        if self.tertiary_feature_dim > 0:
            cfg["tertiary_feature_dim"] = self.tertiary_feature_dim
        if self.use_frame_ssl_attention:
            cfg["use_frame_ssl_attention"] = self.use_frame_ssl_attention
        if self.subslot_offset_head:
            cfg["subslot_offset_head"] = self.subslot_offset_head
        if self.preserve_primary_layers:
            cfg["preserve_primary_layers"] = self.preserve_primary_layers
        if self.fp32_autocast_heads:
            cfg["fp32_autocast_heads"] = self.fp32_autocast_heads
        return cfg


def build_itgpt_placement_model(
    *,
    d_model: int = constants.D_MODEL,
    n_heads: int = constants.N_HEADS,
    n_enc_layers: int = constants.N_ENC_LAYERS,
    cnn_hidden: int = constants.CNN_HIDDEN,
    dropout_rate: float = constants.DROPOUT_RATE,
    max_beats: int = constants.MAX_BEATS,
    audio_feature_type: str = ddcl_constants.AUDIO_FEATURE_LOGMEL,
    n_frames_per_beat: int = constants.N_FRAMES_PER_BEAT,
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
    secondary_feature_dim: int = 0,
    tertiary_feature_dim: int = 0,
    use_frame_ssl_attention: bool = False,
    subslot_offset_head: bool = False,
    preserve_primary_layers: bool = False,
    fp32_autocast_heads: bool = False,
) -> ItgptPlacementModel:
    """Build the PyTorch ITGPT placement network.

    Args:
        d_model: Transformer width.
        n_heads: Attention heads.
        n_enc_layers: Global encoder depth.
        cnn_hidden: Beat CNN base channels.
        dropout_rate: Dropout.
        max_beats: Maximum padded beat length.
        audio_feature_type: Beat audio frontend (``"logmel"`` or ``"mert"``).
        n_frames_per_beat: Input frames per beat.
        feature_dim: Per-frame width when ``audio_feature_type == "mert"``.
        n_mert_layers: Stacked MERT layer count (``1`` disables layer mixing).
        mert_time_mask_max_frames: SpecAugment maximum contiguous MERT frames
            zeroed per beat during training (``0`` disables).
        mert_channel_dropout: Channel-wise dropout probability across the MERT
            feature axis per beat during training (``0.0`` disables).
        mert_time_mask_preserve_downbeat: If True, keep beat frame ``0``
            unmasked when sampling MERT SpecAugment time masks.
        beat_aux_head: If True, add an auxiliary per-beat activity/density head
            on post-``conv_head`` features with a zero-initialized residual slot
            modulation.
        difficulty_source: Scalar conditioning signal (``"meter"`` or
            ``"density"``).
        use_song_progress: If True, add a zero-initialized projection of
            normalized per-beat song progress ``[t/(T-1), 1-t/(T-1)]`` into
            ``level6``.
        use_beat_this_activations: If True, add a zero-initialized projection of
            per-frame Beat This! activations ``(2,)`` or selected single channel
            into the encoded beat frame representation.
        beat_this_channels: Which Beat This! activation channels to project
            when ``use_beat_this_activations`` is True (``"both"``, ``"beat"``,
            or ``"downbeat"``).
        hold_event_head: If True, add an auxiliary 48-slot head predicting
            ``hold_start`` and ``hold_end`` logits with a zero-initialized
            residual slot modulation into main ``onset_head`` logits.
        hold_event_temporal_conv: If True (and ``hold_event_head=True``), add
            a cross-beat depthwise temporal conv inside ``ItgptHoldEventHead``.
        secondary_feature_dim: Optional trailing slice width within
            ``feature_dim`` belonging to a second SSL backbone (``0`` disables).
        tertiary_feature_dim: Optional trailing slice width within
            ``feature_dim`` belonging to a third SSL backbone (``0`` disables).
        use_frame_ssl_attention: If True, compute per-frame softmax layer
            attention over 4D primary SSL features via zero-init ``layer_gate``.
        subslot_offset_head: If True, add a zero-initialized ``offset_head``
            predicting sub-slot micro-offsets in ``[-0.5, +0.5]`` slots.
        preserve_primary_layers: When True, record that Dual-SSL inputs pack
            4D primary layers ``(L * D1 + D2)`` into 3D frames.

    Returns:
        Instantiated :class:`ItgptPlacementModel`.
    """
    return ItgptPlacementModel(
        d_model=d_model,
        n_heads=n_heads,
        n_enc_layers=n_enc_layers,
        cnn_hidden=cnn_hidden,
        dropout_rate=dropout_rate,
        max_beats=max_beats,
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
        secondary_feature_dim=secondary_feature_dim,
        tertiary_feature_dim=tertiary_feature_dim,
        use_frame_ssl_attention=use_frame_ssl_attention,
        subslot_offset_head=subslot_offset_head,
        preserve_primary_layers=preserve_primary_layers,
        fp32_autocast_heads=fp32_autocast_heads,
    )
