"""Local grid window attention, phase-aligned bar convs, and Axial 2D placement network."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn
from torch.nn import functional as nn_func
from torch.utils import checkpoint as torch_ckpt

from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.stage1 import constants
from stepcovnet.stage1.models.baselines import transformer
from stepcovnet.stage1.models.families import (
    base_model,
    common,
    conformer_blocks,
    subbeat_encoder,
)

_LOW_VRAM_CKPT_THRESHOLD_GIB = 16.5
_LOW_VRAM_CKPT_MIN_BEATS = 384


def _should_checkpoint_subbeat_axial(h_2d: torch.Tensor, n_beats: int) -> bool:
    """Return True to checkpoint Axial2D sub-beat compute on <=16.5 GiB CUDA long seqs."""
    if not (h_2d.is_cuda and n_beats > _LOW_VRAM_CKPT_MIN_BEATS):
        return False
    vram_gib = float(
        torch.cuda.get_device_properties(h_2d.device).total_memory
    ) / float(1024**3)
    return vram_gib <= _LOW_VRAM_CKPT_THRESHOLD_GIB


class LocalGridWindowAttention(nn.Module):
    """Cross-window SDPA from beat ``t`` (24 slots) to ``[t-1, t, t+1]`` (72 slots).

    Zero-bias Q/K/V/O projections and Q/K-only relative phase embeddings
    preserve exact intra-beat temporal asymmetry across the 72-frame window
    while guaranteeing ``output == 0`` whenever ``kv_in == 0``.

    Attributes:
        d_model: Feature channel width.
        n_heads: Attention head count dividing ``d_model``.
        head_dim: Per-head channel width.
        n_frames: Sub-beat frames per beat (default ``24``).
        dropout: Attention weight dropout probability.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float,
        *,
        n_frames: int = constants.CNN_FRAMES_OUT,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.n_frames = int(n_frames)
        self.dropout = float(dropout)
        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        for proj in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
            common.init_linear_or_conv(proj)
        self.q_pos_emb = nn.Parameter(
            torch.empty(1, self.n_frames, self.d_model, dtype=torch.float32)
        )
        self.k_pos_emb = nn.Parameter(
            torch.empty(1, 3 * self.n_frames, self.d_model, dtype=torch.float32)
        )
        nn.init.normal_(self.q_pos_emb, mean=0.0, std=0.02)
        nn.init.normal_(self.k_pos_emb, mean=0.0, std=0.02)

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: torch.Tensor,
        *,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Attend from 24 query slots to 72 local ``±1`` beat window slots.

        Args:
            q_in: Query beat frames ``(B * T, 24, d_model)``.
            kv_in: Windowed ``[t-1, t, t+1]`` frames ``(B * T, 72, d_model)``.
            attn_mask: Boolean SDPA mask ``(B * T, 1, 24, 72)``.

        Returns:
            Attended sub-beat features ``(B * T, 24, d_model)``.
        """
        n_rows, q_len, _ = q_in.shape
        kv_len = int(kv_in.shape[1])
        q_lin = self.q_proj(q_in)
        k_lin = self.k_proj(kv_in)
        q = (
            (q_lin + self.q_pos_emb.to(dtype=q_lin.dtype))
            .view(n_rows, q_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            (k_lin + self.k_pos_emb.to(dtype=k_lin.dtype))
            .view(n_rows, kv_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(kv_in)
            .view(n_rows, kv_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        if attn_mask.is_floating_point() and attn_mask.dtype != q.dtype:
            attn_mask = attn_mask.to(dtype=q.dtype)
        dropout_p = self.dropout if self.training else 0.0
        attn_out = nn_func.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=False,
        )
        merged = attn_out.transpose(1, 2).contiguous().view(n_rows, q_len, self.d_model)
        return self.out_proj(merged)

    def forward_beat_grid(
        self,
        h_norm: torch.Tensor,
        *,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Project Q/K/V in one fused GEMM on ``(B, T, F, D)`` before forming ``±1`` beat K/V windows."""
        batch_size, n_beats, n_frames, _ = h_norm.shape
        n_rows = batch_size * n_beats
        qkv_w = torch.cat(
            (self.q_proj.weight, self.k_proj.weight, self.v_proj.weight), dim=0
        ).to(h_norm.dtype)
        q_beat, k_beat, v_beat = (
            nn_func.linear(h_norm, qkv_w)
            .view(batch_size, n_beats, n_frames, 3, self.d_model)
            .unbind(dim=3)
        )
        q = (
            (
                q_beat.reshape(n_rows, n_frames, self.d_model)
                + self.q_pos_emb.to(dtype=q_beat.dtype)
            )
            .view(n_rows, n_frames, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        k_pad = nn_func.pad(k_beat, (0, 0, 0, 0, 1, 1))
        k_win = torch.cat([k_pad[:, :-2], k_pad[:, 1:-1], k_pad[:, 2:]], dim=2).reshape(
            n_rows, 3 * n_frames, self.d_model
        )
        k = (
            (k_win + self.k_pos_emb.to(dtype=k_win.dtype))
            .view(n_rows, 3 * n_frames, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        v_pad = nn_func.pad(v_beat, (0, 0, 0, 0, 1, 1))
        v = (
            torch.cat([v_pad[:, :-2], v_pad[:, 1:-1], v_pad[:, 2:]], dim=2)
            .reshape(n_rows, 3 * n_frames, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        if attn_mask.is_floating_point() and attn_mask.dtype != q.dtype:
            attn_mask = attn_mask.to(dtype=q.dtype)
        dropout_p = self.dropout if self.training else 0.0
        attn_out = nn_func.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=False,
        )
        merged = (
            attn_out.transpose(1, 2).contiguous().view(n_rows, n_frames, self.d_model)
        )
        return self.out_proj(merged)


class PhaseAlignedBarConv(nn.Module):
    """Mask-safe phase-aligned dilated conv along ``T_beats`` per sub-beat slot.

    Operates on ``(B * 24, d_model, T)`` with ``dilation=4`` so each sub-beat
    slot ``f in 0..23`` compares directly with the exact same phase ``±4``
    beats away (1-bar groove recurrence) at full 24-frame resolution.

    Attributes:
        d_model: Channel width.
        dilation: Beat-axis dilation factor (default ``4``).
    """

    def __init__(
        self,
        d_model: int,
        *,
        dilation: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.dilation = int(dilation)
        self.norm = transformer.ItgptRmsNorm(self.d_model)
        self.dw = nn.Conv1d(
            self.d_model,
            self.d_model,
            kernel_size=3,
            padding=self.dilation,
            dilation=self.dilation,
            groups=self.d_model,
            bias=False,
        )
        self.pw = nn.Conv1d(self.d_model, self.d_model, kernel_size=1, bias=False)
        self.drop = nn.Dropout(float(dropout))
        common.init_linear_or_conv(self.dw)
        common.init_linear_or_conv(self.pw)

    def forward(
        self,
        h_2d: torch.Tensor,
        beat_mask: torch.Tensor,
        *,
        m_2d: torch.Tensor | None = None,
        m_bt: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply phase-aligned bar convolution to ``(B, T, 24, d_model)``.

        Args:
            h_2d: 2D grid tensor ``(B, T, 24, d_model)``.
            beat_mask: Boolean valid-beat mask ``(B, T)``.
            m_2d: Optional precomputed float mask ``(B, T, 1, 1)``.
            m_bt: Optional precomputed float mask ``(B * 24, 1, T)``.

        Returns:
            Updated 2D tensor ``(B, T, 24, d_model)`` zeroed on padded beats.
        """
        batch_size, n_beats, _, _ = h_2d.shape
        if m_2d is None:
            m_2d = beat_mask.to(dtype=h_2d.dtype).view(batch_size, n_beats, 1, 1)
        del m_bt
        x = self.norm(h_2d) * m_2d
        conv = common.depthwise_conv_last_channel(self.dw, x) * m_2d
        pw_w = self.pw.weight.squeeze(-1).to(dtype=h_2d.dtype)
        delta = nn_func.linear(nn_func.gelu(conv), pw_w) * m_2d
        return (h_2d + self.drop(delta)) * m_2d


class Axial2DBlock(nn.Module):
    """True 2D Beat x Sub-beat Axial Factored block.

    Alternates:
    1. Continuous ``T * 24`` masked depthwise-separable sub-beat conv.
    2. Local-Grid ``±1`` beat window attention (24 query slots -> 72 window
       slots) + FFN with ``[diff, bpm]`` AdaLN-Zero and DropPath.
    3. Phase-aligned 2D bar conv across ``T_beats`` per sub-beat slot.
    4. Phase-preserving ``24 -> 1`` pool -> Inter-beat DeltaNet / RoPE-Conformer
       across ``T_beats`` -> phase-gated ``1 -> 24`` cross-modulation.

    Attributes:
        d_model: Feature channel width.
        n_heads: Attention/DeltaNet head count dividing ``d_model``.
        cond_dim: Conditioning bottleneck width.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        cond_dim: int,
        *,
        use_conformer: bool = False,
        gla_chunk_size: int = 32,
        dropout: float = 0.1,
        drop_path: float = 0.0,
        n_frames: int = constants.CNN_FRAMES_OUT,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.cond_dim = int(cond_dim)
        self.n_frames = int(n_frames)
        self.sub_conv = common.MaskedDilatedConvBlock(
            self.d_model, kernel_size=5, dilation=1, dropout=dropout
        )
        self.norm_sub_attn = transformer.ItgptRmsNorm(self.d_model)
        self.local_grid_attn = LocalGridWindowAttention(
            self.d_model, self.n_heads, dropout, n_frames=self.n_frames
        )
        self.norm_sub_ffn = transformer.ItgptRmsNorm(self.d_model)
        self.sub_ffn = transformer.ItgptFFN(self.d_model, dropout)
        self.ada_sub = nn.Linear(self.cond_dim, 6 * self.d_model)
        nn.init.zeros_(self.ada_sub.weight)
        nn.init.zeros_(self.ada_sub.bias)
        with torch.no_grad():
            self.ada_sub.bias[2 * self.d_model : 3 * self.d_model].fill_(1.0)
            self.ada_sub.bias[5 * self.d_model : 6 * self.d_model].fill_(1.0)

        self.bar_conv = PhaseAlignedBarConv(self.d_model, dilation=4, dropout=dropout)
        self.phase_pool_dw = nn.Conv1d(
            self.d_model,
            self.d_model,
            kernel_size=self.n_frames,
            groups=self.d_model,
            bias=False,
        )
        self.phase_pool_norm = transformer.ItgptRmsNorm(self.d_model)
        self.phase_pool_pw = nn.Linear(self.d_model, self.d_model, bias=False)
        common.init_linear_or_conv(self.phase_pool_dw)
        common.init_linear_or_conv(self.phase_pool_pw)

        self.inter_beat_block: nn.Module = (
            conformer_blocks.AdaLNZeroConformerBlock(
                self.d_model,
                self.n_heads,
                self.cond_dim,
                conv_kernel_size=9,
                dropout=dropout,
                drop_path=drop_path,
            )
            if use_conformer
            else conformer_blocks.AdaLNZeroBiDeltaBlock(
                self.d_model,
                self.n_heads,
                self.cond_dim,
                conv_kernel_size=7,
                chunk_size=gla_chunk_size,
                dropout=dropout,
                drop_path=drop_path,
            )
        )
        self.beat_to_sub = nn.Linear(self.d_model, self.d_model, bias=False)
        self.sub_bcast_gate = nn.Linear(self.d_model, self.d_model, bias=False)
        self.phase_bcast_emb = nn.Parameter(
            torch.empty(1, 1, self.n_frames, self.d_model)
        )
        common.init_linear_or_conv(self.beat_to_sub)
        common.init_linear_or_conv(self.sub_bcast_gate)
        nn.init.normal_(self.phase_bcast_emb, mean=0.0, std=0.02)
        self.drop_path = common.DropPath(drop_path)
        self._compiled_subbeat_axial_and_pool: (
            Callable[..., tuple[torch.Tensor, torch.Tensor]] | None
        ) = None
        self._compiled_subbeat_bcast: Callable[..., torch.Tensor] | None = None

    def _pool_subbeat_to_beat(
        self,
        h_2d: torch.Tensor,
        m_2d: torch.Tensor,
        m_1: torch.Tensor,
    ) -> torch.Tensor:
        """Apply phase-preserving ``24 -> 1`` depthwise pool via exact weighted sum."""
        h_pool = common.pool_subbeat_conv1d(h_2d, self.phase_pool_dw, m_sub=m_2d)
        return self.phase_pool_pw(self.phase_pool_norm(h_pool)) * m_1

    def _forward_subbeat_axial_and_pool(
        self,
        h_2d: torch.Tensor,
        joint_cond: torch.Tensor,
        *,
        beat_mask: torch.Tensor,
        win_attn_mask: torch.Tensor,
        m_2d: torch.Tensor,
        m_24: torch.Tensor,
        m_bt: torch.Tensor | None,
        m_1: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run sub-beat axial stages fused with ``24 -> 1`` phase pooling."""
        h_2d = self._forward_subbeat_axial(
            h_2d,
            joint_cond,
            beat_mask=beat_mask,
            win_attn_mask=win_attn_mask,
            m_2d=m_2d,
            m_24=m_24,
            m_bt=m_bt,
        )
        return h_2d, self._pool_subbeat_to_beat(h_2d, m_2d, m_1)

    def _forward_subbeat_bcast(
        self,
        h_2d: torch.Tensor,
        h_beat_out: torch.Tensor,
        m_2d: torch.Tensor,
    ) -> torch.Tensor:
        """Broadcast inter-beat outputs back to ``(B, T, n_frames, d_model)``."""
        bcast_gate = torch.sigmoid(
            self.sub_bcast_gate(h_2d) + self.phase_bcast_emb.to(dtype=h_2d.dtype)
        )
        bcast = self.beat_to_sub(h_beat_out).unsqueeze(2) * bcast_gate
        return (h_2d + self.drop_path(bcast)) * m_2d

    def _forward_subbeat_axial(
        self,
        h_2d: torch.Tensor,
        joint_cond: torch.Tensor,
        *,
        beat_mask: torch.Tensor,
        win_attn_mask: torch.Tensor,
        m_2d: torch.Tensor,
        m_24: torch.Tensor,
        m_bt: torch.Tensor | None,
    ) -> torch.Tensor:
        """Apply continuous sub-beat conv, local-grid ±1 beat attention, FFN, and bar conv."""
        batch_size, n_beats, n_frames, _ = h_2d.shape
        # 1. Continuous T*24 sub-beat conv across beat boundaries.
        h_2d = self.sub_conv(
            h_2d.reshape(batch_size, n_beats * n_frames, self.d_model), m_24
        ).reshape(batch_size, n_beats, n_frames, self.d_model)

        # 2. Local-Grid ±1 beat window attention (24 -> 72) + FFN with AdaLN-Zero.
        s1, b1, g1, s2, b2, g2 = (
            self.ada_sub(joint_cond.to(h_2d.dtype))
            .view(batch_size, 1, 1, 6 * self.d_model)
            .chunk(6, dim=-1)
        )
        h_norm = (self.norm_sub_attn(h_2d) * (1.0 + s1) + b1) * m_2d
        attn_out = (
            self.local_grid_attn.forward_beat_grid(
                h_norm,
                attn_mask=win_attn_mask,
            ).reshape(batch_size, n_beats, n_frames, self.d_model)
            * m_2d
        )
        h_2d = (h_2d + self.drop_path(g1 * attn_out)) * m_2d
        h_ffn_in = (self.norm_sub_ffn(h_2d) * (1.0 + s2) + b2) * m_2d
        h_2d = (h_2d + self.drop_path(g2 * (self.sub_ffn(h_ffn_in) * m_2d))) * m_2d

        # 3. Phase-aligned 2D bar conv (slot f at beat t <-> t ± 4).
        return self.bar_conv(h_2d, beat_mask, m_2d=m_2d, m_bt=m_bt)

    def forward(
        self,
        h_2d: torch.Tensor,
        joint_cond: torch.Tensor,
        *,
        beat_mask: torch.Tensor,
        beat_attn_mask: torch.Tensor,
        win_attn_mask: torch.Tensor,
        m_2d: torch.Tensor | None = None,
        m_1: torch.Tensor | None = None,
        m_24: torch.Tensor | None = None,
        m_bt: torch.Tensor | None = None,
        mark_dynamic: bool = True,
    ) -> torch.Tensor:
        """Apply one 2D Sub-beat Local-Grid + Inter-Beat Axial block.

        Args:
            h_2d: 2D grid activations ``(B, T, 24, d_model)``.
            joint_cond: Conditioning bottleneck ``(B, cond_dim)``.
            beat_mask: Boolean valid-beat mask ``(B, T)``.
            beat_attn_mask: Boolean SDPA mask ``(B, 1, T, T)``.
            win_attn_mask: Boolean window SDPA mask ``(B * T, 1, 24, 72)``.
            m_2d: Optional precomputed float mask ``(B, T, 1, 1)``.
            m_1: Optional precomputed float mask ``(B, T, 1)``.
            m_24: Optional precomputed float mask ``(B, T * 24, 1)``.
            m_bt: Optional precomputed float mask ``(B * 24, 1, T)``.
            mark_dynamic: Mark loop-invariant mask/conditioning tensors dynamic
                before entering compiled sub-beat frames (set ``False`` when
                the caller already marked them outside the block loop).

        Returns:
            Updated 2D grid activations ``(B, T, 24, d_model)``.
        """
        batch_size, n_beats, n_frames, _ = h_2d.shape
        if m_2d is None:
            m_2d = beat_mask.to(dtype=h_2d.dtype).view(batch_size, n_beats, 1, 1)
        if m_1 is None:
            m_1 = beat_mask.to(dtype=h_2d.dtype).unsqueeze(-1)
        if m_24 is None:
            m_24 = common.expand_beat_mask(beat_mask, n_frames).to(h_2d.dtype)

        # 1-4a. Sub-beat axial stages fused with 24->1 phase pool (compile target).
        if self._compiled_subbeat_axial_and_pool is not None:
            common.mark_dynamic_dims(h_2d, (0, 1))
            if mark_dynamic:
                common.mark_dynamic_dims(joint_cond, 0)
                common.mark_dynamic_dims(beat_mask, (0, 1))
                common.mark_dynamic_dims(win_attn_mask, 0)
                common.mark_dynamic_dims(m_2d, (0, 1))
                common.mark_dynamic_dims(m_24, (0, 1))
                common.mark_dynamic_dims(m_1, (0, 1))
            subbeat_fn = self._compiled_subbeat_axial_and_pool
        else:
            subbeat_fn = self._forward_subbeat_axial_and_pool
        if (
            self.training
            and torch.is_grad_enabled()
            and _should_checkpoint_subbeat_axial(h_2d, n_beats)
        ):

            def _ckpt_fn(
                h_in: torch.Tensor,
                cond_in: torch.Tensor,
                bm_in: torch.Tensor,
                wm_in: torch.Tensor,
                m2d_in: torch.Tensor,
                m24_in: torch.Tensor,
                m1_in: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                return subbeat_fn(
                    h_in,
                    cond_in,
                    beat_mask=bm_in,
                    win_attn_mask=wm_in,
                    m_2d=m2d_in,
                    m_24=m24_in,
                    m_bt=None,
                    m_1=m1_in,
                )

            h_2d, h_beat = torch_ckpt.checkpoint(  # type: ignore[misc]
                _ckpt_fn,
                h_2d,
                joint_cond,
                beat_mask,
                win_attn_mask,
                m_2d,
                m_24,
                m_1,
                use_reentrant=False,
            )
        else:
            h_2d, h_beat = subbeat_fn(
                h_2d,
                joint_cond,
                beat_mask=beat_mask,
                win_attn_mask=win_attn_mask,
                m_2d=m_2d,
                m_24=m_24,
                m_bt=None,
                m_1=m_1,
            )

        # 4b. Inter-beat DeltaNet / Conformer across T_beats + phase-gated broadcast.
        common.mark_dynamic_dims(h_beat, (0, 1))
        if mark_dynamic:
            common.mark_dynamic_dims(beat_attn_mask, (0, 2, 3))
            if self._compiled_subbeat_axial_and_pool is None:
                common.mark_dynamic_dims(joint_cond, 0)
                common.mark_dynamic_dims(beat_mask, (0, 1))
        h_beat_out = self.inter_beat_block(
            h_beat,
            joint_cond,
            valid_mask=beat_mask,
            attn_mask=beat_attn_mask,
        )
        if self._compiled_subbeat_bcast is not None:
            common.mark_dynamic_dims(h_2d, (0, 1))
            common.mark_dynamic_dims(h_beat_out, (0, 1))
            if mark_dynamic:
                common.mark_dynamic_dims(m_2d, (0, 1))
            return self._compiled_subbeat_bcast(h_2d, h_beat_out, m_2d)
        return self._forward_subbeat_bcast(h_2d, h_beat_out, m_2d)


class Stage1Axial2DNet(base_model.BaseStage1PlacementModel):
    """Orthogonal Family #8: True 2D Beat x Sub-beat Axial Factored Network.

    Alternates Sub-beat / Local-Grid ``±1`` beat window attention + continuous
    conv with phase-aligned bar conv and Inter-Beat DeltaNet / RoPE-Conformer
    blocks across ``T_beats``, fusing the 24-frame transient stream at full
    ``T_beats x 24`` resolution before any pooling.

    Attributes:
        d_model: Hidden channel width.
        n_heads: Attention/DeltaNet head count dividing ``d_model``.
        n_layers: Number of 2D Axial blocks.
        drop_path_rate: Maximum stochastic depth rate at final block.
        cond_dim: Conditioning bottleneck width.
        d_skip: Sub-beat ``24 -> 48`` skip bottleneck width.
        conformer_interval: Insert RoPE-Conformer on inter-beat axis every ``k``
            blocks (``0`` uses BiDeltaNet on every block).
        gla_chunk_size: WY chunk size for inter-beat :class:`ChunkedGatedDeltaNet`.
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
        if gla_chunk_size < 1:
            raise ValueError(f"gla_chunk_size must be >= 1, got {gla_chunk_size}")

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
            preserve_primary_layers=preserve_primary_layers,
            fp32_autocast_heads=fp32_autocast_heads,
            use_struct_bar=use_struct_bar,
        )

        self.early_bpm_film = common.ZeroInitFiLM(self.cond_dim, self.d_model)
        self.sub_frontend = nn.ModuleList(
            [
                common.MaskedDilatedConvBlock(
                    self.d_model, kernel_size=5, dilation=1, dropout=self.dropout_rate
                ),
            ]
        )
        dp_rates = [
            self.drop_path_rate * float(idx) / float(max(1, self.n_layers - 1))
            if self.n_layers > 1
            else self.drop_path_rate
            for idx in range(self.n_layers)
        ]
        self.blocks = nn.ModuleList(
            [
                Axial2DBlock(
                    self.d_model,
                    self.n_heads,
                    self.cond_dim,
                    use_conformer=(
                        self.conformer_interval > 0
                        and (idx + 1) % self.conformer_interval == 0
                    ),
                    gla_chunk_size=self.gla_chunk_size,
                    dropout=self.dropout_rate,
                    drop_path=dp_rates[idx],
                    n_frames=self.subbeat_frames_out,
                )
                for idx in range(self.n_layers)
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
        self._compiled_pool_and_onset: (
            Callable[..., tuple[torch.Tensor, torch.Tensor]] | None
        ) = None

    def _forward_pool_and_onset_impl(
        self,
        h_2d: torch.Tensor,
        beat_mask: torch.Tensor,
        m_2d: torch.Tensor,
        m_1: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fuse ``24 -> 1`` phase pooling, beat conv head, and fp32 onset projection.

        Args:
            h_2d: 2D grid activations ``(B, T, n_frames, d_model)``.
            beat_mask: Boolean valid-beat mask ``(B, T)``.
            m_2d: Float beat mask ``(B, T, 1, 1)``.
            m_1: Float beat mask ``(B, T, 1)``.

        Returns:
            Tuple ``(global_h, logits)`` with beat features ``(B, T, d_model)``
            and float32 onset logits ``(B, T, 48)``.
        """
        global_h = (
            self.pool_norm(common.pool_subbeat_conv1d(h_2d, self.pool24, m_sub=m_2d))
            * m_1
        )
        global_h = self.conv_head(global_h, beat_mask)
        logits = common.fp32_linear(global_h, self.onset_head)
        return global_h, logits

    def _build_window_attn_mask(
        self,
        beat_mask: torch.Tensor,
        *,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Build ``(B * T, 1, 1, 3*F)`` mask for ``±1`` beat windows.

        Unmasks the center beat for padded query beats so softmax stays finite
        (their inputs and outputs are zeroed by ``m_2d``), shrinking the mask
        by ``F``x (e.g. ``48``x) versus ``(B * T, 1, F, 3*F)``. When a floating
        ``dtype`` is given, returns an aligned additive bias (``0`` / ``-inf``)
        eligible for CUTLASS ``mem_efficient_sdp`` on Turing SM 7.5.

        Args:
            beat_mask: Boolean valid-beat mask ``(B, T)``.
            dtype: Optional query floating dtype for additive SDPA bias.

        Returns:
            Boolean or additive floating attention mask preventing leakage and NaNs.
        """
        batch_size, n_beats = beat_mask.shape
        n_f = self.subbeat_frames_out
        m_b = beat_mask.to(dtype=torch.bool)
        m_pad = nn_func.pad(m_b, (1, 1), value=False)
        win_valid = torch.stack(
            [m_pad[:, :-2], m_pad[:, 1:-1] | (~m_b), m_pad[:, 2:]], dim=2
        )
        mask_bool = (
            win_valid.unsqueeze(-1)
            .expand(batch_size, n_beats, 3, n_f)
            .reshape(batch_size * n_beats, 1, 1, 3 * n_f)
        )
        if dtype is not None and dtype.is_floating_point:
            zeros = torch.zeros((), dtype=dtype, device=m_b.device)
            neg_inf = torch.full((), float("-inf"), dtype=dtype, device=m_b.device)
            return torch.where(mask_bool, zeros, neg_inf)
        return mask_bool

    def encode_audio_prefix(
        self, inputs: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor | None]:
        """Encode chart-invariant sub-beat frontend + beat-level audio context."""
        (
            hidden,
            beat_ctx,
            beat_mask,
            _,
            transient_feat,
            transient_feat48,
        ) = self._encode_subbeat_inputs(inputs)
        batch_size, n_beats = beat_mask.shape
        beat_inject = torch.zeros(
            (batch_size, n_beats, self.d_model),
            dtype=hidden.dtype,
            device=hidden.device,
        )
        beat_inject = self._add_beat_audio_context(
            beat_inject, inputs, beat_ctx, beat_mask
        )
        beat_inject = self._add_song_progress(beat_inject, inputs, beat_mask)
        audio = inputs["audio"]
        audio_nonzero = common.any_nonzero(audio, start_dim=2)
        h_sub24 = hidden.reshape(
            batch_size, n_beats, self.subbeat_frames_out, self.d_model
        )
        return {
            "h_sub24": h_sub24,
            "beat_inject": beat_inject,
            "beat_mask": beat_mask,
            "audio_nonzero": audio_nonzero,
            "transient_feat": transient_feat,
            "transient_feat48": transient_feat48,
        }

    def _prepare_axial_suffix_state(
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
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Compute draft-invariant suffix tensors once (reused across Pass 1 & Pass 2)."""
        h_sub24 = prefix["h_sub24"]
        beat_inject = prefix["beat_inject"]
        beat_mask = prefix["beat_mask"]
        audio_nonzero = prefix["audio_nonzero"]
        assert (
            h_sub24 is not None
            and beat_inject is not None
            and beat_mask is not None
            and audio_nonzero is not None
        )
        transient_feat = prefix.get("transient_feat")
        transient_feat48 = prefix.get("transient_feat48")
        batch_size = int(bpm.shape[0])
        n_beats = int(beat_mask.shape[1])
        n_f = self.subbeat_frames_out
        h_sub24_1 = h_sub24
        beat_mask_1 = beat_mask
        shared_bpm = (
            not self.training
            and batch_size > 1
            and bool(prefix.get("_shared_bpm", False))
            and int(h_sub24.shape[0]) == 1
        )
        if int(h_sub24.shape[0]) != batch_size:
            if not shared_bpm:
                h_sub24 = h_sub24.expand(
                    batch_size, n_beats, n_f, self.d_model
                ).contiguous()
            beat_inject = beat_inject.expand(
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
        m_24 = common.expand_beat_mask(beat_mask, n_f).to(h_sub24.dtype)
        m_1 = beat_mask.to(dtype=h_sub24.dtype).unsqueeze(-1)
        m_2d = beat_mask.to(dtype=h_sub24.dtype).view(batch_size, n_beats, 1, 1)

        if shared_bpm:
            m_24_1 = common.expand_beat_mask(beat_mask_1, n_f).to(h_sub24_1.dtype)
            h24_1 = h_sub24_1.reshape(1, n_beats * n_f, self.d_model)
            bpm_cond_1 = bpm_cond[:1]
            common.mark_dynamic_dims(h24_1, (0, 1))
            common.mark_dynamic_dims(bpm_cond_1, 0)
            common.mark_dynamic_dims(m_24_1, (0, 1))
            h24_1 = self.early_bpm_film(h24_1, bpm_cond_1, mask=m_24_1)
            for blk in self.sub_frontend:
                common.mark_dynamic_dims(h24_1, (0, 1))
                h24_1 = blk(h24_1, m_24_1)
            h24_4d = (
                h24_1.reshape(1, n_beats, n_f, self.d_model)
                .expand(batch_size, n_beats, n_f, self.d_model)
                .contiguous()
            )
        else:
            h24 = h_sub24.reshape(batch_size, n_beats * n_f, self.d_model)
            common.mark_dynamic_dims(h24, (0, 1))
            common.mark_dynamic_dims(bpm_cond, 0)
            common.mark_dynamic_dims(m_24, (0, 1))
            h24 = self.early_bpm_film(h24, bpm_cond, mask=m_24)
            for blk in self.sub_frontend:
                common.mark_dynamic_dims(h24, (0, 1))
                h24 = blk(h24, m_24)
            h24_4d = h24.reshape(batch_size, n_beats, n_f, self.d_model)

        beat_attn_mask = common.build_sdpa_mask(beat_mask)
        win_attn_mask = self._build_window_attn_mask(beat_mask, dtype=h24_4d.dtype)
        return (
            h24_4d,
            beat_inject,
            beat_mask,
            audio_nonzero,
            joint_cond,
            m_24,
            m_1,
            m_2d,
            beat_attn_mask,
            win_attn_mask,
            transient_feat,
            transient_feat48,
        )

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
            torch.Tensor,
            torch.Tensor | None,
            torch.Tensor | None,
        ]
        | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        """Run conditioned 2D Axial suffix from a cached audio prefix."""
        (
            h24_4d,
            beat_inject,
            beat_mask,
            audio_nonzero,
            joint_cond,
            m_24,
            m_1,
            m_2d,
            beat_attn_mask,
            win_attn_mask,
            transient_feat,
            transient_feat48,
        ) = (
            _prepared
            if _prepared is not None
            else self._prepare_axial_suffix_state(prefix, bpm, difficulty)
        )

        beat_inject_cond = self._apply_draft_conditioning(
            beat_inject, draft_probs, beat_mask, None, audio_nonzero=audio_nonzero
        )
        beat_inject_cond = self._apply_parent_beat_conditioning(
            beat_inject_cond,
            parent_probs,
            child_density=difficulty,
            parent_density=parent_density,
            bpm=bpm,
            beat_mask=beat_mask,
            audio_nonzero=audio_nonzero,
            has_parent=has_parent,
        )
        h_2d = (h24_4d + beat_inject_cond.unsqueeze(2)) * m_2d

        common.mark_dynamic_dims(joint_cond, 0)
        common.mark_dynamic_dims(beat_mask, (0, 1))
        common.mark_dynamic_dims(beat_attn_mask, (0, 2, 3))
        common.mark_dynamic_dims(win_attn_mask, 0)
        common.mark_dynamic_dims(m_2d, (0, 1))
        common.mark_dynamic_dims(m_1, (0, 1))
        common.mark_dynamic_dims(m_24, (0, 1))
        for blk in self.blocks:
            common.mark_dynamic_dims(h_2d, (0, 1))
            h_2d = blk(
                h_2d,
                joint_cond,
                beat_mask=beat_mask,
                beat_attn_mask=beat_attn_mask,
                win_attn_mask=win_attn_mask,
                m_2d=m_2d,
                m_1=m_1,
                m_24=m_24,
                m_bt=None,
                mark_dynamic=False,
            )

        if self._compiled_pool_and_onset is not None:
            common.mark_dynamic_dims(h_2d, (0, 1))
            global_h, logits = self._compiled_pool_and_onset(h_2d, beat_mask, m_2d, m_1)
        else:
            global_h, logits = self._forward_pool_and_onset_impl(
                h_2d, beat_mask, m_2d, m_1
            )
        if self.subbeat_skip is not None:
            common.mark_dynamic_dims(h_2d, (0, 1))
            common.mark_dynamic_dims(global_h, (0, 1))
            common.mark_dynamic_dims(transient_feat, (0, 1))
            common.mark_dynamic_dims(transient_feat48, (0, 1))
            logits = logits + self.subbeat_skip(
                h_2d,
                global_h,
                beat_mask,
                cond=joint_cond,
                transient_feat=transient_feat,
                transient_feat48=transient_feat48,
            )
        logits = self._add_slot48_transient_logits(
            logits, h_2d, transient_feat48, beat_mask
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
        prepared = self._prepare_axial_suffix_state(prefix, bpm, difficulty)
        bm_b = prepared[2]
        anz_b = prepared[3]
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
        """Run one 2D Axial pass conditioned on optional Pass-1 draft probs."""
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
            "arch": common.ARCH_STAGE1_AXIAL_2D,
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
    "LocalGridWindowAttention",
    "PhaseAlignedBarConv",
    "Axial2DBlock",
    "Stage1Axial2DNet",
]
