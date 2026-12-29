"""Transient sub-beat CNN encoder and hierarchical skip prediction heads."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.stage1 import constants
from stepcovnet.stage1.models.baselines import transformer
from stepcovnet.stage1.models.families import common


class TransientSubBeatEncoder(nn.Module):
    """Depthwise-separable Sub-Beat Conv1D + FiLM encoder for ``inputs["transient"]``.

    Supports both 24-frame (``(B, T, 24, 32)``) and beat-phase-synced 48-slot
    (``(B, T, 48, 32)``) sidecars. For 48-slot inputs, downsamples ``48 -> 24``
    via an avg/max stride-2 blend into the 24-frame stem AND encodes native
    48-slot features via a dedicated Depthwise-Separable Conv1D + zero-biased
    FiLM/residual logit head. Zero-bias projections and ``transient_nz`` masking
    guarantee exact ``0.0`` output modulation whenever ``transient == 0`` or
    ``~beat_mask``.

    Attributes:
        sub_width: Output channel width matching the 24-frame sub-beat stem.
        transient_dim: Input channel width of precomputed transient sidecars.
    """

    _SLOT48_PARAM_KEYS: tuple[str, ...] = (
        "slot48_in_proj.weight",
        "slot48_dw_conv.weight",
        "slot48_pw_proj.weight",
        "slot48_norm.scale",
        "slot48_film_proj.weight",
        "slot48_res_proj.weight",
        "slot48_logit_head.weight",
    )

    def __init__(
        self,
        sub_width: int,
        *,
        transient_dim: int = ddcl_constants.TRANSIENT_FEATURE_DIM,
        kernel_size: int = 5,
    ) -> None:
        super().__init__()
        self.sub_width = int(sub_width)
        self.transient_dim = int(transient_dim)
        self.in_proj = nn.Linear(self.transient_dim, self.sub_width, bias=False)
        self.dw_conv = nn.Conv1d(
            self.sub_width,
            self.sub_width,
            kernel_size=int(kernel_size),
            padding=int(kernel_size) // 2,
            groups=self.sub_width,
            bias=False,
        )
        self.pw_proj = nn.Linear(self.sub_width, self.sub_width, bias=False)
        self.norm = transformer.ItgptRmsNorm(self.sub_width)
        self.film_proj = nn.Linear(self.sub_width, 2 * self.sub_width, bias=False)
        self.res_proj = nn.Linear(self.sub_width, self.sub_width, bias=False)
        self.res_scale = nn.Parameter(torch.zeros(()))
        common.init_linear_or_conv(self.in_proj)
        common.init_linear_or_conv(self.dw_conv)
        common.init_linear_or_conv(self.pw_proj)
        common.init_linear_or_conv(self.res_proj)
        nn.init.zeros_(self.film_proj.weight)

        # Native 48-slot Depthwise-Separable Conv1D + zero-biased FiLM/residual head.
        self.slot48_in_proj = nn.Linear(self.transient_dim, self.sub_width, bias=False)
        self.slot48_dw_conv = nn.Conv1d(
            self.sub_width,
            self.sub_width,
            kernel_size=int(kernel_size),
            padding=int(kernel_size) // 2,
            groups=self.sub_width,
            bias=False,
        )
        self.slot48_pw_proj = nn.Linear(self.sub_width, self.sub_width, bias=False)
        self.slot48_norm = transformer.ItgptRmsNorm(self.sub_width)
        self.slot48_film_proj = nn.Linear(self.sub_width, self.sub_width, bias=False)
        self.slot48_res_proj = nn.Linear(self.sub_width, self.sub_width, bias=False)
        self.slot48_logit_head = nn.Linear(self.sub_width, 1, bias=False)
        common.init_linear_or_conv(self.slot48_in_proj)
        common.init_linear_or_conv(self.slot48_dw_conv)
        common.init_linear_or_conv(self.slot48_pw_proj)
        common.init_linear_or_conv(self.slot48_res_proj)
        nn.init.zeros_(self.slot48_film_proj.weight)
        nn.init.zeros_(self.slot48_logit_head.weight)
        self._compiled_encode_slot48: Any = None
        self._compiled_slot48_logit_delta: Any = None
        self.register_load_state_dict_pre_hook(self._backfill_legacy_slot48_state_dict)

    @staticmethod
    def _backfill_legacy_slot48_state_dict(
        module: nn.Module,
        state_dict: dict[str, torch.Tensor],
        prefix: str,
        local_metadata: dict[str, object],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        """Backfill ``slot48_*`` keys when loading legacy 24-frame checkpoints."""
        del local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        if f"{prefix}in_proj.weight" not in state_dict:
            return
        if any(
            f"{prefix}{key}" in state_dict
            for key in TransientSubBeatEncoder._SLOT48_PARAM_KEYS
        ):
            return
        own_state = module.state_dict()
        for key in TransientSubBeatEncoder._SLOT48_PARAM_KEYS:
            state_dict[f"{prefix}{key}"] = own_state[key].detach().clone()

    @staticmethod
    def _downsample_48_to_24(transient: torch.Tensor) -> torch.Tensor:
        """Downsample ``(B, T, 48, C)`` to ``(B, T, 24, C)`` via avg/max stride-2."""
        batch_size, n_beats, _, feat_dim = transient.shape
        pairs = transient.reshape(
            batch_size, n_beats, constants.CNN_FRAMES_OUT, 2, feat_dim
        )
        return 0.5 * (pairs.mean(dim=3) + pairs.amax(dim=3))

    def _encode_dws_conv(
        self,
        transient: torch.Tensor,
        *,
        in_proj: nn.Linear,
        dw_conv: nn.Conv1d,
        pw_proj: nn.Linear,
        norm: transformer.ItgptRmsNorm,
        active_b: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Run masked zero-bias depthwise-separable Conv1D on ``(B, T, F, C)``."""
        batch_size, n_beats, n_frames, _ = transient.shape
        active_f = common.expand_beat_mask(active_b, n_frames).to(dtype=out_dtype)
        t_in = in_proj(transient.to(dtype=out_dtype)).reshape(
            batch_size, n_beats * n_frames, self.sub_width
        )
        t_in = t_in * active_f
        t_conv = common.depthwise_conv_last_channel(dw_conv, t_in) * active_f
        t_flat = norm(t_in + nn_func.gelu(pw_proj(t_conv))) * active_f
        return t_flat.reshape(batch_size, n_beats, n_frames, self.sub_width)

    def forward(
        self,
        h_sub: torch.Tensor,
        transient: torch.Tensor,
        beat_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fuse ``(B, T, 24|48, 32)`` transients into ``(B*T, 24, sub_width)``.

        Args:
            h_sub: Sub-beat stem hidden features ``(B * T, 24, sub_width)``.
            transient: Beat-aligned transient features ``(B, T, 24|48, 32)``.
            beat_mask: Boolean valid-beat mask ``(B, T)``.

        Returns:
            Tuple ``(h_fused, t_feat)`` where ``h_fused`` has shape
            ``(B * T, 24, sub_width)`` and ``t_feat`` has shape
            ``(B, T, 24, sub_width)`` (exact ``0.0`` where ``transient == 0``).

        Raises:
            ValueError: If ``transient.shape[2]`` is neither 24 nor 48.
        """
        n_frames_in = int(transient.shape[2])
        target_frames = int(h_sub.shape[1])
        if target_frames == constants.CNN_FRAMES_OUT:
            if n_frames_in == constants.N_SLOTS:
                t_sub = self._downsample_48_to_24(transient)
            elif n_frames_in == constants.CNN_FRAMES_OUT:
                t_sub = transient
            else:
                raise ValueError(
                    f"Expected transient frames 24 or 48, got {n_frames_in}"
                )
        elif target_frames == constants.N_SLOTS:
            if n_frames_in == constants.N_SLOTS:
                t_sub = transient
            elif n_frames_in == constants.CNN_FRAMES_OUT:
                t_sub = transient.repeat_interleave(2, dim=2)
            else:
                raise ValueError(
                    f"Expected transient frames 24 or 48, got {n_frames_in}"
                )
        else:
            raise ValueError(f"Expected h_sub frames 24 or 48, got {target_frames}")
        batch_size, n_beats, n_frames, _ = t_sub.shape
        n_rows = batch_size * n_beats
        m_b = beat_mask.to(dtype=torch.bool)
        t_nz = common.any_nonzero(t_sub, start_dim=2)
        active_b = m_b & t_nz
        m_sub = (
            common.expand_beat_mask(m_b, 1).reshape(n_rows, 1, 1).to(dtype=h_sub.dtype)
        )
        active_row = active_b.reshape(n_rows, 1, 1).to(dtype=h_sub.dtype)

        t_feat = self._encode_dws_conv(
            t_sub,
            in_proj=self.in_proj,
            dw_conv=self.dw_conv,
            pw_proj=self.pw_proj,
            norm=self.norm,
            active_b=active_b,
            out_dtype=h_sub.dtype,
        )
        t_rows = t_feat.reshape(n_rows, n_frames, self.sub_width) * active_row

        gamma, beta = self.film_proj(t_rows).chunk(2, dim=-1)
        res = self.res_scale.to(dtype=h_sub.dtype) * self.res_proj(t_rows)
        fused = (h_sub * (1.0 + torch.tanh(gamma)) + beta + res) * m_sub
        return fused, t_feat

    def _encode_with_slot48_impl(
        self,
        h_sub: torch.Tensor,
        transient: torch.Tensor,
        beat_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        fused, t_feat24 = self.forward(h_sub, transient, beat_mask)
        if int(transient.shape[2]) != constants.N_SLOTS:
            return fused, t_feat24, None
        m_b = beat_mask.to(dtype=torch.bool)
        t_nz = common.any_nonzero(transient, start_dim=2)
        active_b = m_b & t_nz
        t_feat48 = self._encode_dws_conv(
            transient,
            in_proj=self.slot48_in_proj,
            dw_conv=self.slot48_dw_conv,
            pw_proj=self.slot48_pw_proj,
            norm=self.slot48_norm,
            active_b=active_b,
            out_dtype=h_sub.dtype,
        )
        return fused, t_feat24, t_feat48

    def encode_with_slot48(
        self,
        h_sub: torch.Tensor,
        transient: torch.Tensor,
        beat_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Encode 24-frame stem fusion and optional native 48-slot features.

        Args:
            h_sub: Sub-beat stem hidden features ``(B * T, 24, sub_width)``.
            transient: Beat-aligned features ``(B, T, 24|48, 32)``.
            beat_mask: Boolean valid-beat mask ``(B, T)``.

        Returns:
            Tuple ``(h_fused, t_feat24, t_feat48)`` where ``t_feat48`` has shape
            ``(B, T, 48, sub_width)`` when ``transient.shape[2] == 48`` and
            ``None`` otherwise.
        """
        if (
            self._compiled_encode_slot48 is not None
            and not torch.compiler.is_compiling()
        ):
            common.mark_dynamic_dims(h_sub, 0)
            common.mark_dynamic_dims(transient, (0, 1))
            common.mark_dynamic_dims(beat_mask, (0, 1))
            return self._compiled_encode_slot48(h_sub, transient, beat_mask)
        return self._encode_with_slot48_impl(h_sub, transient, beat_mask)

    def slot48_zero_grad_tie(self) -> torch.Tensor:
        """Return a scalar ``0.0`` tensor tying all native 48-slot parameters.

        Ensures DDP / gradient-completeness checks see finite gradients on
        ``slot48_*`` weights during 24-frame runs without altering logits.
        """
        acc = (
            self.slot48_in_proj.weight.float().sum()
            + self.slot48_dw_conv.weight.float().sum()
            + self.slot48_pw_proj.weight.float().sum()
            + self.slot48_norm.scale.float().sum()
            + self.slot48_film_proj.weight.float().sum()
            + self.slot48_res_proj.weight.float().sum()
            + self.slot48_logit_head.weight.float().sum()
        )
        return acc * 0.0

    def _slot48_logit_delta_impl(
        self,
        h_sub24: torch.Tensor,
        transient_feat48: torch.Tensor,
        beat_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, n_beats, _, _ = transient_feat48.shape
        m_b = beat_mask.to(dtype=torch.bool)
        t_nz = common.any_nonzero(transient_feat48, start_dim=2)
        active_b = m_b & t_nz
        active_48 = common.expand_beat_mask(active_b, constants.N_SLOTS).reshape(
            batch_size, n_beats, constants.N_SLOTS, 1
        )
        active_48_dtype = active_48.to(dtype=h_sub24.dtype)
        in_frames = int(h_sub24.shape[2])
        if in_frames == constants.N_SLOTS:
            h_up48 = h_sub24
        elif in_frames == constants.CNN_FRAMES_OUT:
            h_up48 = (
                h_sub24.unsqueeze(3)
                .expand(
                    batch_size,
                    n_beats,
                    constants.CNN_FRAMES_OUT,
                    2,
                    self.sub_width,
                )
                .reshape(batch_size, n_beats, constants.N_SLOTS, self.sub_width)
            )
        else:
            raise ValueError(f"Expected h_sub frames 24 or 48, got {in_frames}")
        t48 = transient_feat48.to(dtype=h_sub24.dtype) * active_48_dtype
        s48_w = torch.cat(
            (self.slot48_film_proj.weight, self.slot48_res_proj.weight), dim=0
        ).to(dtype=h_sub24.dtype)
        gamma48_raw, res48 = nn_func.linear(t48, s48_w).chunk(2, dim=-1)
        gamma48 = torch.tanh(gamma48_raw)
        mod48 = nn_func.gelu((h_up48 * gamma48 + res48) * active_48_dtype)
        mod48 = mod48 * active_48_dtype
        delta = common.fp32_linear(mod48, self.slot48_logit_head).squeeze(-1)
        return delta * active_48.squeeze(-1).float()

    def slot48_logit_delta(
        self,
        h_sub24: torch.Tensor,
        transient_feat48: torch.Tensor,
        beat_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute native 48-slot zero-biased FiLM + residual logit delta.

        Args:
            h_sub24: Sub-beat hidden features ``(B, T, 24, sub_width)``.
            transient_feat48: Encoded 48-slot features ``(B, T, 48, sub_width)``.
            beat_mask: Boolean valid-beat mask ``(B, T)``.

        Returns:
            Float32 logit delta ``(B, T, 48)``, exact ``0.0`` when
            ``transient_feat48 == 0`` or ``~beat_mask``.
        """
        if (
            self._compiled_slot48_logit_delta is not None
            and not torch.compiler.is_compiling()
        ):
            common.mark_dynamic_dims(h_sub24, (0, 1))
            common.mark_dynamic_dims(transient_feat48, (0, 1))
            common.mark_dynamic_dims(beat_mask, (0, 1))
            return self._compiled_slot48_logit_delta(
                h_sub24, transient_feat48, beat_mask
            )
        return self._slot48_logit_delta_impl(h_sub24, transient_feat48, beat_mask)


class SubBeatSkipHead(nn.Module):
    """Cross-conditioned ``24 -> 48`` sub-beat residual slot refinement head.

    Combines 24-frame intra-beat features with global beat context and masked
    temporal depthwise conv(s) across ``T * 24`` frames (optionally multi-scale
    ``d=1`` + ``d=2`` and ``[diff, bpm]`` FiLM-conditioned), ending in a
    zero-init ``d_skip -> 2`` projection reshaped to 48 slots per beat.

    Attributes:
        d_sub: Input sub-beat feature width.
        d_global: Input global beat feature width.
        d_skip: Internal skip bottleneck width.
        multiscale: Whether to combine ``dilation=1`` and ``dilation=2`` convs.
        use_film: Whether to apply zero-init ``[diff, bpm]`` FiLM gating.
        transient_dim: Optional transient feature width fused before skip head.
    """

    def __init__(
        self,
        d_sub: int,
        d_global: int,
        *,
        d_skip: int = 64,
        n_frames: int = constants.CNN_FRAMES_OUT,
        multiscale: bool = False,
        use_film: bool = False,
        cond_dim: int = 64,
        transient_dim: int = 0,
    ) -> None:
        super().__init__()
        self.d_sub = int(d_sub)
        self.d_global = int(d_global)
        self.d_skip = int(d_skip)
        self.n_frames = int(n_frames)
        if self.n_frames < 1 or constants.N_SLOTS % self.n_frames != 0:
            raise ValueError(
                f"n_frames must divide {constants.N_SLOTS}, got {self.n_frames}"
            )
        self.slots_per_frame = constants.N_SLOTS // self.n_frames
        self.multiscale = bool(multiscale)
        self.use_film = bool(use_film)
        self.transient_dim = int(transient_dim)
        self.sub_proj = nn.Linear(self.d_sub, self.d_skip)
        self.global_proj = nn.Linear(self.d_global, self.d_skip)
        self.phase_emb = nn.Embedding(self.n_frames, self.d_skip)
        self.dw_conv = nn.Conv1d(
            self.d_skip,
            self.d_skip,
            kernel_size=5,
            padding=2,
            groups=self.d_skip,
            bias=False,
        )
        self.dw_conv_d2: nn.Conv1d | None = (
            nn.Conv1d(
                self.d_skip,
                self.d_skip,
                kernel_size=5,
                padding=4,
                dilation=2,
                groups=self.d_skip,
                bias=False,
            )
            if self.multiscale
            else None
        )
        self.skip_film: common.ZeroInitFiLM | None = (
            common.ZeroInitFiLM(int(cond_dim), self.d_skip) if self.use_film else None
        )
        self.transient_proj: nn.Linear | None = None
        self.transient_film: nn.Linear | None = None
        if self.transient_dim > 0:
            self.transient_proj = nn.Linear(self.transient_dim, self.d_skip, bias=False)
            self.transient_film = nn.Linear(self.transient_dim, self.d_skip, bias=False)
            nn.init.zeros_(self.transient_proj.weight)
            nn.init.zeros_(self.transient_film.weight)
        self.norm = transformer.ItgptRmsNorm(self.d_skip)
        self.mlp = nn.Linear(self.d_skip, self.d_skip)
        self.skip_head = nn.Linear(self.d_skip, self.slots_per_frame)
        common.init_linear_or_conv(self.sub_proj)
        common.init_linear_or_conv(self.global_proj)
        nn.init.normal_(self.phase_emb.weight, mean=0.0, std=0.02)
        common.init_linear_or_conv(self.dw_conv)
        if self.dw_conv_d2 is not None:
            common.init_linear_or_conv(self.dw_conv_d2)
        common.init_linear_or_conv(self.mlp)
        nn.init.zeros_(self.skip_head.weight)
        nn.init.zeros_(self.skip_head.bias)

    def forward(
        self,
        h_sub24: torch.Tensor,
        global_h: torch.Tensor,
        beat_mask: torch.Tensor,
        cond: torch.Tensor | None = None,
        transient_feat: torch.Tensor | None = None,
        transient_feat48: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute float32 ``(B, T, 48)`` sub-beat residual logits.

        Args:
            h_sub24: Sub-beat features ``(B, T, 24, d_sub)``.
            global_h: Global beat features ``(B, T, d_global)``.
            beat_mask: Boolean valid-beat mask ``(B, T)``.
            cond: Optional conditioning vector ``(B, cond_dim)`` for FiLM.
            transient_feat: Optional encoded 24-frame transient features
                ``(B, T, 24, transient_dim)``.
            transient_feat48: Optional encoded 48-slot transient features
                ``(B, T, 48, transient_dim)``.

        Returns:
            Float32 residual slot logits of shape ``(B, T, 48)``.
        """
        batch_size, n_beats, n_frames, _ = h_sub24.shape
        if n_frames != self.n_frames:
            raise ValueError(
                f"Expected sub-beat input with {self.n_frames} frames, got {n_frames}"
            )
        valid_f = common.expand_beat_mask(beat_mask, n_frames)
        vf_dtype = valid_f.to(h_sub24.dtype)
        m_sub = beat_mask.to(dtype=h_sub24.dtype).view(batch_size, n_beats, 1, 1)
        phase_idx = torch.arange(n_frames, dtype=torch.long, device=h_sub24.device)
        phase = self.phase_emb(phase_idx).to(h_sub24.dtype).view(1, 1, n_frames, -1)
        sub_feat = self.sub_proj(h_sub24)
        glob_feat = self.global_proj(global_h.to(h_sub24.dtype)).unsqueeze(2)
        fused = sub_feat + glob_feat + phase
        if self.transient_proj is not None and transient_feat is not None:
            fused = fused + self.transient_proj(transient_feat.to(h_sub24.dtype))
        fused = fused * m_sub
        fused_flat = fused.reshape(batch_size, n_beats * n_frames, self.d_skip)
        conv_in = fused_flat * vf_dtype
        conv_sum = common.depthwise_conv_last_channel(self.dw_conv, conv_in)
        if self.dw_conv_d2 is not None:
            conv_sum = conv_sum + common.depthwise_conv_last_channel(
                self.dw_conv_d2, conv_in
            )
        conv_out = conv_sum * vf_dtype
        skip_feat = (fused_flat + conv_out) * vf_dtype
        if self.transient_film is not None and transient_feat is not None:
            t_flat = (
                transient_feat.to(skip_feat.dtype).reshape(
                    batch_size, n_beats * n_frames, self.transient_dim
                )
                * vf_dtype
            )
            skip_feat = (
                skip_feat * (1.0 + torch.tanh(self.transient_film(t_flat))) * vf_dtype
            )
        if self.skip_film is not None and cond is not None:
            skip_feat = self.skip_film(skip_feat, cond, mask=vf_dtype)
        hidden = nn_func.gelu(self.mlp(self.norm(skip_feat)))
        hidden = hidden * vf_dtype.to(hidden.dtype)
        slot_logits = common.fp32_linear(hidden, self.skip_head).reshape(
            batch_size, n_beats, n_frames * self.slots_per_frame
        )
        if (
            self.transient_proj is not None
            and self.transient_film is not None
            and transient_feat48 is not None
        ):
            t48 = transient_feat48.to(dtype=hidden.dtype)
            active_48_b = common.any_nonzero(t48, start_dim=2) & beat_mask.to(
                dtype=torch.bool
            )
            active_48 = common.expand_beat_mask(active_48_b, constants.N_SLOTS).reshape(
                batch_size, n_beats, constants.N_SLOTS, 1
            )
            active_48_dtype = active_48.to(dtype=hidden.dtype)
            t48_masked = t48 * active_48_dtype
            hidden_48 = (
                hidden.reshape(batch_size, n_beats, n_frames, 1, self.d_skip)
                .expand(
                    batch_size, n_beats, n_frames, self.slots_per_frame, self.d_skip
                )
                .reshape(batch_size, n_beats, constants.N_SLOTS, self.d_skip)
            )
            t48_w = torch.cat(
                (self.transient_film.weight, self.transient_proj.weight), dim=0
            ).to(dtype=hidden.dtype)
            t48_film, t48_proj = nn_func.linear(t48_masked, t48_w).chunk(2, dim=-1)
            delta_h48 = (hidden_48 * torch.tanh(t48_film) + t48_proj) * active_48_dtype
            delta_pair = delta_h48.reshape(
                batch_size, n_beats, n_frames, self.slots_per_frame, self.d_skip
            )
            dev_type = (
                hidden.device.type
                if hidden.device.type in ("cuda", "cpu", "tpu", "xla")
                else "cpu"
            )
            with torch.amp.autocast(device_type=dev_type, enabled=False):
                skip_w = self.skip_head.weight.float().view(
                    1, 1, 1, self.slots_per_frame, self.d_skip
                )
                delta_logits48 = (delta_pair.float() * skip_w).sum(dim=-1).reshape(
                    batch_size, n_beats, constants.N_SLOTS
                ) * active_48.squeeze(-1).float()
            slot_logits = slot_logits + delta_logits48
        return slot_logits


__all__ = [
    "TransientSubBeatEncoder",
    "SubBeatSkipHead",
]
