"""Klein-4 causal attention, invariant branch, and Motif v3 blocks for ``k4_ddcl``."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet.selection import constants, k4_itgpt_model, models


def apply_rope_at_pos(
    x: torch.Tensor, inv_freq: torch.Tensor, pos_idx: int | torch.Tensor
) -> torch.Tensor:
    """Apply rotary position embeddings for scalar ``pos_idx`` in float32."""
    rot_pairs = int(inv_freq.numel())
    if rot_pairs == 0:
        return x
    rot_dim = rot_pairs * 2
    angles = (
        pos_idx.to(device=inv_freq.device, dtype=inv_freq.dtype) * inv_freq
        if isinstance(pos_idx, torch.Tensor)
        else float(pos_idx) * inv_freq
    )
    cos = angles.cos().view(1, 1, 1, rot_pairs)
    sin = angles.sin().view(1, 1, 1, rot_pairs)
    x_rot = x[..., :rot_dim].float().unflatten(-1, (rot_pairs, 2))
    x1, x2 = x_rot.unbind(dim=-1)
    out_rot = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(
        -2
    )
    out_rot = out_rot.to(x.dtype)
    if rot_dim < int(x.shape[-1]):
        return torch.cat((out_rot, x[..., rot_dim:]), dim=-1)
    return out_rot


class K4DdclCausalAttnBlock(nn.Module):
    """Pre-norm causal RoPE MHA + zero-gated K4 cross-stream mix + GELU FFN."""

    inv_freq: torch.Tensor

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        dropout: float = 0.0,
        rope_theta: float = 10000.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model={self.d_model} must be divisible by n_heads={self.n_heads}"
            )
        self.head_dim = self.d_model // self.n_heads
        self.dropout = float(dropout)
        rot_pairs = self.head_dim // 2
        if rot_pairs > 0:
            inv_freq = 1.0 / (
                float(rope_theta)
                ** (torch.arange(0, rot_pairs, dtype=torch.float32) / float(rot_pairs))
            )
        else:
            inv_freq = torch.empty((0,), dtype=torch.float32)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        self.norm1 = k4_itgpt_model.Bf16SafeLayerNorm(self.d_model)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.attn_drop = nn.Dropout(self.dropout)
        models._init_module(self.qkv)
        models._init_module(self.out_proj)

        self.norm_cross = k4_itgpt_model.Bf16SafeLayerNorm(self.d_model)
        self.cross_proj = nn.Linear(self.d_model, self.d_model)
        self.cross_drop = nn.Dropout(self.dropout)
        models._init_module(self.cross_proj)
        self.cross_gate = nn.Parameter(
            torch.zeros((self.d_model,), dtype=torch.float32)
        )

        self.norm2 = k4_itgpt_model.Bf16SafeLayerNorm(self.d_model)
        self.ffn_in = nn.Linear(self.d_model, 4 * self.d_model)
        self.ffn_drop1 = nn.Dropout(self.dropout)
        self.ffn_out = nn.Linear(4 * self.d_model, self.d_model)
        self.ffn_drop2 = nn.Dropout(self.dropout)
        models._init_module(self.ffn_in)
        models._init_module(self.ffn_out)

    def _attend_and_mix(
        self,
        x: torch.Tensor,
        *,
        batch_size: int,
        return_kv: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        b_flat, seq_len, _ = x.shape
        if seq_len == 0:
            return x, None
        h = self.norm1(x)
        q, k, v = (
            self.qkv(h)
            .view(b_flat, seq_len, 3, self.n_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q = k4_itgpt_model.apply_rope(q, self.inv_freq)
        k = k4_itgpt_model.apply_rope(k, self.inv_freq)
        attn_out = nn_func.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        merged = (
            attn_out.transpose(1, 2).contiguous().view(b_flat, seq_len, self.d_model)
        )
        x = x + self.attn_drop(self.out_proj(merged))

        s = x.view(batch_size, 4, seq_len, self.d_model)
        mean_other = (s.sum(dim=1, keepdim=True) - s) / 3.0
        cross_in = self.norm_cross(mean_other.reshape(b_flat, seq_len, self.d_model))
        x = x + self.cross_drop(self.cross_gate.to(x.dtype) * self.cross_proj(cross_in))

        h_ff = self.norm2(x)
        ff = self.ffn_drop2(
            self.ffn_out(self.ffn_drop1(nn_func.gelu(self.ffn_in(h_ff))))
        )
        out_x = x + ff
        return (out_x, (k, v)) if return_kv else (out_x, None)

    def forward(self, x: torch.Tensor, *, batch_size: int) -> torch.Tensor:
        """Transform ``(B*4, L, D_g)`` causally and Klein-4 equivariantly."""
        out_x, _ = self._attend_and_mix(x, batch_size=batch_size, return_kv=False)
        return out_x

    def prefill_kv(
        self, x: torch.Tensor, *, batch_size: int
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """Run parallel prefix transform returning ``(out_x, (k, v))`` for KV cache."""
        return self._attend_and_mix(x, batch_size=batch_size, return_kv=True)

    def init_static_kv(
        self,
        batch_size_flat: int,
        max_cache_len: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> dict[str, torch.Tensor]:
        """Allocate fixed-size circular KV buffers for static/CUDAGraph decoding."""
        cap = max(1, int(max_cache_len))
        return {
            "k": torch.zeros(
                (batch_size_flat, self.n_heads, cap, self.head_dim),
                device=device,
                dtype=dtype,
            ),
            "v": torch.zeros(
                (batch_size_flat, self.n_heads, cap, self.head_dim),
                device=device,
                dtype=dtype,
            ),
            "step_of_slot": torch.full(
                (cap,),
                -1,
                device=device,
                dtype=torch.long,
            ),
        }

    def forward_step(
        self,
        x_step: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor]
        | dict[str, torch.Tensor]
        | None = None,
        *,
        batch_size: int,
        pos_idx: int | torch.Tensor,
        max_cache_len: int | None = None,
    ) -> tuple[
        torch.Tensor, tuple[torch.Tensor, torch.Tensor] | dict[str, torch.Tensor]
    ]:
        """Run single incremental step over ``(B*4, 1, D_g)`` with KV-cache."""
        b_flat = int(x_step.shape[0])
        h = self.norm1(x_step)
        q, k_new, v_new = (
            self.qkv(h)
            .view(b_flat, 1, 3, self.n_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q = apply_rope_at_pos(q, self.inv_freq, pos_idx)
        k_new = apply_rope_at_pos(k_new, self.inv_freq, pos_idx)
        if isinstance(kv_cache, dict):
            k_buf = kv_cache["k"]
            v_buf = kv_cache["v"]
            step_of_slot = kv_cache["step_of_slot"]
            cap = int(k_buf.shape[-2])
            pos_t = (
                pos_idx.to(device=k_buf.device, dtype=torch.long)
                if isinstance(pos_idx, torch.Tensor)
                else torch.tensor(int(pos_idx), device=k_buf.device, dtype=torch.long)
            )
            slot = (pos_t % cap).view(1)
            k_buf.index_copy_(2, slot, k_new.to(k_buf.dtype))
            v_buf.index_copy_(2, slot, v_new.to(v_buf.dtype))
            step_of_slot.index_copy_(0, slot, pos_t.view(1))
            valid = (
                (step_of_slot >= 0)
                & (step_of_slot <= pos_t)
                & (step_of_slot > (pos_t - cap))
            )
            attn_out = models._tpu_or_sdpa_attention(
                q,
                k_buf.to(q.dtype),
                v_buf.to(q.dtype),
                attn_mask=valid.view(1, 1, 1, cap),
                dropout_p=0.0,
                training=False,
            )
            next_kv: tuple[torch.Tensor, torch.Tensor] | dict[str, torch.Tensor] = (
                kv_cache
            )
        else:
            if kv_cache is not None:
                k = torch.cat([kv_cache[0], k_new], dim=2)
                v = torch.cat([kv_cache[1], v_new], dim=2)
            else:
                k, v = k_new, v_new
            if max_cache_len is not None and int(k.shape[2]) > int(max_cache_len):
                keep_n = int(max_cache_len)
                k = k[:, :, -keep_n:, :]
                v = v[:, :, -keep_n:, :]
            attn_out = models._tpu_or_sdpa_attention(
                q, k, v, attn_mask=None, dropout_p=0.0, training=False
            )
            next_kv = (k, v)
        merged = attn_out.transpose(1, 2).contiguous().view(b_flat, 1, self.d_model)
        x = x_step + self.attn_drop(self.out_proj(merged))

        s = x.view(batch_size, 4, 1, self.d_model)
        mean_other = (s.sum(dim=1, keepdim=True) - s) / 3.0
        cross_in = self.norm_cross(mean_other.reshape(b_flat, 1, self.d_model))
        x = x + self.cross_drop(self.cross_gate.to(x.dtype) * self.cross_proj(cross_in))

        h_ff = self.norm2(x)
        ff = self.ffn_drop2(
            self.ffn_out(self.ffn_drop1(nn_func.gelu(self.ffn_in(h_ff))))
        )
        return x + ff, next_kv


def compute_k4_ddcl_invariant_features(
    model: Any,
    *,
    aux: torch.Tensor,
    bi_ctx: torch.Tensor | None,
    step_dtype: torch.dtype,
    k_tgt: int,
    past_audio: torch.Tensor | None,
    future_audio: torch.Tensor | None,
    future_rhythm: torch.Tensor | None,
    precomputed_audio_feats: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor | None:
    """Compute K4-invariant audio/rhythm branch projection matching ``fc0``."""
    if model.inv_fc0_proj is None:
        return None
    cnn_feat: torch.Tensor | None = None
    past_feat: torch.Tensor | None = None
    future_feat: torch.Tensor | None = None
    if model.cnn_encoder is not None:
        if (
            precomputed_audio_feats is not None
            and "cnn_feat" in precomputed_audio_feats
        ):
            cf = precomputed_audio_feats["cnn_feat"]
            cnn_feat = (cf.flatten(0, 1) if k_tgt > 1 else cf).to(step_dtype)
        else:
            assert past_audio is not None
            center = (
                past_audio[:, :, -1].flatten(0, 1) if k_tgt > 1 else past_audio[:, -1]
            )
            cnn_feat = model.cnn_encoder(models._match_audio_dtype(center, aux.dtype))
    elif model.past_branch is not None and model.future_branch is not None:
        if (
            precomputed_audio_feats is not None
            and "past_feat" in precomputed_audio_feats
            and "future_feat" in precomputed_audio_feats
        ):
            pf = precomputed_audio_feats["past_feat"]
            ff = precomputed_audio_feats["future_feat"]
            past_feat = (pf.flatten(0, 1) if k_tgt > 1 else pf).to(step_dtype)
            future_feat = (ff.flatten(0, 1) if k_tgt > 1 else ff).to(step_dtype)
        else:
            assert past_audio is not None and future_audio is not None
            pa_in = past_audio.flatten(0, 1) if k_tgt > 1 else past_audio
            fa_in = future_audio.flatten(0, 1) if k_tgt > 1 else future_audio
            past_feat = model.past_branch(models._match_audio_dtype(pa_in, aux.dtype))
            future_feat = model.future_branch(
                models._match_audio_dtype(fa_in, aux.dtype)
            )

    rhythm_feat: torch.Tensor | None = None
    if model.future_rhythm_branch is not None:
        if (
            precomputed_audio_feats is not None
            and "rhythm_feat" in precomputed_audio_feats
        ):
            rf = precomputed_audio_feats["rhythm_feat"]
            rhythm_feat = (rf.flatten(0, 1) if k_tgt > 1 else rf).to(step_dtype)
        else:
            assert future_rhythm is not None
            fr_in = future_rhythm.flatten(0, 1) if k_tgt > 1 else future_rhythm
            rhythm_feat = model.future_rhythm_branch(fr_in)

    bi_feat: torch.Tensor | None = None
    if bi_ctx is not None and model.biaudio_drop is not None:
        bi_slice = bi_ctx[:, -k_tgt:, :]
        bi_flat = (
            bi_slice.reshape(-1, bi_slice.shape[-1]) if k_tgt > 1 else bi_slice[:, 0, :]
        )
        bi_feat = model.biaudio_drop(bi_flat.to(step_dtype))

    inv_fused = torch.cat(
        [
            feat
            for feat in (
                cnn_feat,
                past_feat,
                future_feat,
                rhythm_feat,
                bi_feat,
            )
            if feat is not None
        ],
        dim=-1,
    )
    return model.inv_fc0_proj(inv_fused.to(step_dtype)).unsqueeze(1)


def apply_k4_ddcl_motif_v3(
    model: Any,
    h_k: torch.Tensor,
    *,
    b: int,
    k_tgt: int,
    motif_cand_feats: torch.Tensor | None,
    motif_cand_targets: torch.Tensor | None,
    motif_cand_valid: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run K4-equivariant Motif v3 candidate attention and pointer-copy delta."""
    if model.motif_v3_head is None or motif_cand_feats is None:
        return h_k, None
    cf_k = (
        motif_cand_feats.unsqueeze(1)
        if motif_cand_feats.ndim == 3
        else motif_cand_feats
    )
    ct_k = (
        (
            motif_cand_targets.unsqueeze(1)
            if motif_cand_targets.ndim == 3
            else motif_cand_targets
        )
        if motif_cand_targets is not None
        else None
    )
    cv_k = (
        (
            motif_cand_valid.unsqueeze(1)
            if motif_cand_valid.ndim == 2
            else motif_cand_valid
        )
        if motif_cand_valid is not None
        else None
    )
    k_cap = int(cf_k.shape[2])
    cand_dim = int(cf_k.shape[-1])
    cand_perm = model.cand_k4_perm[:, :cand_dim]
    cf_streams = (
        cf_k[..., cand_perm]
        .permute(0, 3, 1, 2, 4)
        .reshape(b * 4, k_tgt, k_cap, cand_dim)
    )
    ct_streams = (
        ct_k[..., model.cand_target_k4_perm]
        .permute(0, 3, 1, 2, 4)
        .reshape(b * 4, k_tgt, k_cap, 4)
        if ct_k is not None
        else None
    )
    cv_streams = (
        cv_k.unsqueeze(1).expand(b, 4, k_tgt, k_cap).reshape(b * 4, k_tgt, k_cap)
        if cv_k is not None
        else None
    )
    h_mv3_in = h_k.permute(0, 2, 1, 3).reshape(b * 4, k_tgt, model.fc1_stream_dim)
    h_v3, raw_cd = model.motif_v3_head(h_mv3_in, cf_streams, ct_streams, cv_streams)
    h_out = h_v3.view(b, 4, k_tgt, model.fc1_stream_dim).permute(0, 2, 1, 3)
    copy_delta: torch.Tensor | None = None
    if model.use_motif_v3_pointer_copy and ct_k is not None and k_cap > 0:
        cd_4 = raw_cd.view(b, 4, k_tgt, constants.N_ARROW_CLASSES)
        gather_idx = model.k4_cls_table.view(1, 4, 1, constants.N_ARROW_CLASSES).expand(
            b, 4, k_tgt, constants.N_ARROW_CLASSES
        )
        copy_delta = torch.gather(cd_4, dim=-1, index=gather_idx).mean(dim=1)
    return h_out, copy_delta


def build_k4_ddcl_audio_branches(
    audio_feature_type: str,
    *,
    audio_radius: int,
    use_cnn_audio: bool,
    convlstm_filters: tuple[int, int],
    mert_dim: int,
    mert_hidden_dim: int,
    lstm_dropout: float,
    use_future_rhythm: bool,
) -> tuple[
    nn.Module | None,
    nn.Module | None,
    nn.Module | None,
    models._DdclFutureRhythmBranch | None,
    int,
    int,
]:
    """Build K4-DDCL mel/MERT audio branches and future-rhythm branch."""
    win_len = 2 * int(audio_radius) + 1
    past_branch: nn.Module | None = None
    future_branch: nn.Module | None = None
    cnn_encoder: nn.Module | None = None
    if audio_feature_type == constants.AUDIO_TYPE_MEL:
        h_after = win_len - 4
        w_after = ((constants.MEL_N_MELS - 2) // 3 - 2) // 3
        if use_cnn_audio:
            cnn_encoder = models._DdclStepCnnEncoder((16, 32))
            audio_flat_dim = 32 * h_after * w_after
        else:
            past_branch = models._DdclStepMelBranch(convlstm_filters)
            future_branch = models._DdclStepMelBranch(convlstm_filters)
            audio_flat_dim = 2 * int(convlstm_filters[1]) * h_after * w_after
    elif audio_feature_type == constants.AUDIO_TYPE_MERT:
        eff_mert_dim = int(mert_dim)
        eff_mert_hidden = int(mert_hidden_dim)
        past_branch = models._DdclStepMertBranch(
            eff_mert_dim, hidden_dim=eff_mert_hidden, dropout=float(lstm_dropout)
        )
        future_branch = models._DdclStepMertBranch(
            eff_mert_dim, hidden_dim=eff_mert_hidden, dropout=float(lstm_dropout)
        )
        audio_flat_dim = 2 * eff_mert_hidden
    else:
        audio_flat_dim = 0

    future_rhythm_branch: models._DdclFutureRhythmBranch | None = None
    future_rhythm_dim = 0
    if use_future_rhythm:
        future_rhythm_branch = models._DdclFutureRhythmBranch(
            constants.DDCL_FUTURE_RHYTHM_DIM,
            hidden_dim=64,
            dropout=float(lstm_dropout),
        )
        future_rhythm_dim = 64

    return (
        past_branch,
        future_branch,
        cnn_encoder,
        future_rhythm_branch,
        audio_flat_dim,
        future_rhythm_dim,
    )


def causal_memory_audio_rhythm(
    model: Any, aux: torch.Tensor, bi_ctx: torch.Tensor | None
) -> torch.Tensor:
    """Assemble 1x audio-rhythm context tensor for causal full-song memory."""
    aux_for_mem = (
        aux.index_select(-1, model.audio_aux_idx) if model._slice_audio_aux else aux
    )
    return (
        torch.cat([aux_for_mem, bi_ctx.to(aux_for_mem.dtype)], dim=-1)
        if bi_ctx is not None
        else aux_for_mem
    )


def apply_k4_ddcl_causal_song_memory(
    model: Any,
    h_k: torch.Tensor,
    copy_delta: torch.Tensor | None,
    *,
    step_out: torch.Tensor,
    aux: torch.Tensor,
    bi_ctx: torch.Tensor | None,
    prev_tokens: torch.Tensor,
    valid_m: torch.Tensor | None,
    k_tgt: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Apply K4-invariant causal full-song memory residual + pointer copy delta."""
    if model.causal_song_memory_head is None or model.causal_song_memory_proj is None:
        return h_k, copy_delta
    if valid_m is None:
        valid_m = prev_tokens != constants.BLANK_TOKEN_ID
    past_mem_h = model.drop1(
        nn_func.leaky_relu(
            model.causal_song_memory_proj(model.step_drop(step_out[:, :-1, :, :])),
            negative_slope=0.3,
        )
    )
    h_seq_inv = torch.cat([past_mem_h, h_k[:, -1:, :, :]], dim=1).mean(dim=-2)
    query_h_inv = h_k.mean(dim=-2)
    aud_for_mem = causal_memory_audio_rhythm(model, aux, bi_ctx)
    h_mem, mem_copy_delta, _ = model.causal_song_memory_head(
        h_seq_inv,
        aud_for_mem,
        prev_tokens,
        valid_mask=valid_m,
        query_last_n=k_tgt,
        query_h=query_h_inv,
    )
    h_k = h_k + (h_mem - query_h_inv).unsqueeze(-2)
    out_delta = mem_copy_delta if copy_delta is None else (copy_delta + mem_copy_delta)
    return h_k, out_delta


__all__ = [
    "K4DdclCausalAttnBlock",
    "apply_k4_ddcl_causal_song_memory",
    "apply_k4_ddcl_motif_v3",
    "apply_rope_at_pos",
    "build_k4_ddcl_audio_branches",
    "causal_memory_audio_rhythm",
    "compute_k4_ddcl_invariant_features",
]
