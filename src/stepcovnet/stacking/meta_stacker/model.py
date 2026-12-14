"""Standalone causal GRU meta-stacker for Stage-2 multi-model ensembling."""

from __future__ import annotations

import collections.abc
from typing import Self

import numpy as np
import torch
from torch import nn

from stepcovnet.stacking.meta_stacker import gpu_refine
from stepcovnet.stacking.meta_stacker_cudagraph import (
    clear_meta_cg_cache,
)
from stepcovnet.stacking.meta_stacker_features import (
    DEFAULT_META_SEQ_DIM,
    DEFAULT_META_TOP_K,
    build_step_cand_features,
    cand_feature_dim,
    normalize_stage1_aux_mode,
    resolve_backbone_groups,
    resolve_family_groups,
    step_feature_dim,
)
from stepcovnet.stage2 import hold_state

META_STACKER_FORMAT = "stepcovnet_selection_meta_stacker_v1"


def _resolve_concrete_device(device: torch.device) -> torch.device:
    """Resolve an unindexed ``cuda`` device to its active ``cuda:<idx>``.

    Args:
        device: Target compute device.

    Returns:
        Concrete :class:`torch.device` with explicit index on CUDA.
    """
    if device.type == "cuda" and device.index is None and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return device


class CausalEnsembleMetaStacker(nn.Module):
    """Strictly causal chart-sequence Top-K residual neural meta-stacker."""

    def __init__(
        self,
        *,
        n_models: int,
        top_k: int = DEFAULT_META_TOP_K,
        seq_dim: int = DEFAULT_META_SEQ_DIM,
        model_families: collections.abc.Sequence[str] = (),
        model_backbones: collections.abc.Sequence[str] = (),
        use_kind_calibration_features: bool = False,
        stage1_aux_mode: str = "none",
        weights: collections.abc.Sequence[float] = (),
        dropout: float = 0.3,
    ) -> None:
        """Initialize the causal GRU Top-K residual meta-stacker.

        Args:
            n_models: Number of Stage-2 ensemble members expected at inference.
            top_k: Number of Top-K candidates per step scored by the residual net.
            seq_dim: Hidden dimension of the 2-layer causal GRU backbone.
            model_families: Canonical family tags aligned with ensemble members.
            model_backbones: Optional audio backbone tags (e.g. ``"mert"``,
                ``"muq"``) aligned with ensemble members.
            use_kind_calibration_features: Enable cross-backbone and 5-way
                note-kind calibration features (default False for backward compat).
            weights: Normalized Stage-0 ensemble weights matching members.
            dropout: Dropout probability across MLP and GRU layers.
        """
        super().__init__()
        self.n_models = int(n_models)
        self.top_k = int(top_k)
        self.seq_dim = max(8, int(seq_dim))
        self.dropout = float(dropout)
        self.use_kind_calibration_features = bool(use_kind_calibration_features)
        self.stage1_aux_mode = normalize_stage1_aux_mode(stage1_aux_mode)
        self.n_cand_feats = cand_feature_dim(
            self.n_models,
            use_kind_calibration_features=self.use_kind_calibration_features,
            stage1_aux_mode=self.stage1_aux_mode,
        )
        self.n_step_feats = step_feature_dim(
            self.n_models,
            use_kind_calibration_features=self.use_kind_calibration_features,
            stage1_aux_mode=self.stage1_aux_mode,
        )
        self.model_families = tuple(str(f) for f in model_families) or tuple(
            f"model_{i}" for i in range(self.n_models)
        )
        self.model_backbones = tuple(str(b) for b in model_backbones)
        self.weights = (
            tuple(float(w) for w in weights)
            if weights
            else tuple(1.0 / float(max(1, self.n_models)) for _ in range(self.n_models))
        )

        self.register_buffer(
            "mu_xf", torch.zeros(1, 1, self.n_cand_feats, dtype=torch.float32)
        )
        self.register_buffer(
            "sd_xf", torch.ones(1, 1, self.n_cand_feats, dtype=torch.float32)
        )
        self.register_buffer(
            "mu_sc", torch.zeros(1, 1, self.n_step_feats, dtype=torch.float32)
        )
        self.register_buffer(
            "sd_sc", torch.ones(1, 1, self.n_step_feats, dtype=torch.float32)
        )
        self._gpu_cache_dev: torch.device | None = None
        self._gpu_note_kind_onehot: torch.Tensor | None = None
        self._gpu_active_panel_frac: torch.Tensor | None = None
        self._gpu_rank_norm: torch.Tensor | None = None
        self._gpu_fam_groups = resolve_family_groups(self.n_models, self.model_families)
        self._gpu_fam_weights: torch.Tensor | None = None
        self._gpu_bb_groups = (
            resolve_backbone_groups(self.n_models, self.model_backbones)
            if self.use_kind_calibration_features
            else []
        )
        self._gpu_bb_weights: torch.Tensor | None = None
        self._gpu_weights_key: tuple[float, ...] | None = None
        self._gpu_weights_t: torch.Tensor | None = None
        self._apply_version = 0

        d = self.seq_dim
        cand_hid = max(16, d // 2)
        self.cand_in = nn.Sequential(
            nn.Linear(self.n_cand_feats, cand_hid),
            nn.GELU(),
            nn.Dropout(self.dropout),
        )
        self.step_proj = nn.Sequential(
            nn.Linear(self.n_step_feats + cand_hid, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(self.dropout),
        )
        self.seq_gru = nn.GRU(
            d,
            d,
            num_layers=2,
            batch_first=True,
            dropout=self.dropout,
            bidirectional=False,
        )
        self.seq_norm = nn.LayerNorm(d)
        self.head = nn.Sequential(
            nn.Linear(cand_hid + d, d),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(d, 1),
        )
        last_linear = self.head[-1]
        assert isinstance(last_linear, nn.Linear)
        nn.init.zeros_(last_linear.weight)
        nn.init.zeros_(last_linear.bias)
        self.alpha = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

    def _apply(
        self,
        fn: collections.abc.Callable[[torch.Tensor], torch.Tensor],
        recurse: bool = True,
    ) -> Self:
        """Apply a transform across parameters/buffers and invalidate cached graphs.

        Args:
            fn: Tensor transformation callable passed to :meth:`nn.Module._apply`.
            recurse: Whether to apply recursively to child modules.

        Returns:
            ``self`` after applying ``fn``.
        """
        super()._apply(fn, recurse=recurse)
        self._apply_version = int(getattr(self, "_apply_version", 0)) + 1
        clear_meta_cg_cache(self)
        return self

    def ensure_eval_on_device(self, device: torch.device) -> CausalEnsembleMetaStacker:
        """Move to ``device`` and enter ``eval()`` only when needed.

        Avoids calling :meth:`torch.nn.Module.to` when all parameters and buffers
        already reside on ``device``, because ``RNNBase._apply`` unconditionally
        reallocates ``seq_gru`` flat weight buffers and leaves captured CUDA Graphs
        reading freed parameter pointers.

        Args:
            device: Target compute device.

        Returns:
            ``self`` in ``eval()`` mode on ``device``.
        """
        target_dev = _resolve_concrete_device(device)
        tensors = (*self.parameters(), *self.buffers())
        if tensors and not all(t.device == target_dev for t in tensors):
            self.to(target_dev)
        if self.training:
            self.eval()
        return self

    def set_normalization(
        self,
        mu_xf: np.ndarray,
        sd_xf: np.ndarray,
        mu_sc: np.ndarray,
        sd_sc: np.ndarray,
    ) -> None:
        """Populate z-score normalization buffers from training statistics.

        Args:
            mu_xf: Candidate feature means matching ``n_cand_feats``.
            sd_xf: Candidate feature standard deviations matching ``n_cand_feats``.
            mu_sc: Step feature means matching ``n_step_feats``.
            sd_sc: Step feature standard deviations matching ``n_step_feats``.
        """
        device = self.alpha.device
        self.get_buffer("mu_xf").copy_(
            torch.as_tensor(mu_xf, dtype=torch.float32, device=device).reshape(
                1, 1, self.n_cand_feats
            )
        )
        self.get_buffer("sd_xf").copy_(
            torch.as_tensor(sd_xf, dtype=torch.float32, device=device)
            .clamp(min=1e-5)
            .reshape(1, 1, self.n_cand_feats)
        )
        self.get_buffer("mu_sc").copy_(
            torch.as_tensor(mu_sc, dtype=torch.float32, device=device).reshape(
                1, 1, self.n_step_feats
            )
        )
        self.get_buffer("sd_sc").copy_(
            torch.as_tensor(sd_sc, dtype=torch.float32, device=device)
            .clamp(min=1e-5)
            .reshape(1, 1, self.n_step_feats)
        )

    def _gru_single_step_eval(
        self,
        step_in: torch.Tensor,
        hidden: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return single-step GRU output and next hidden state using pure-GEMM ops.

        Args:
            step_in: Single-step projected input ``(B, 1, D)``.
            hidden: Optional previous GRU hidden state ``(L, B, D)``.
        """
        x = step_in[:, 0, :]
        b = int(x.shape[0])
        h_dim = int(self.seq_gru.hidden_size)
        next_hs: list[torch.Tensor] = []
        for layer_i in range(int(self.seq_gru.num_layers)):
            h_prev = hidden[layer_i] if hidden is not None else x.new_zeros((b, h_dim))
            w_ih = getattr(self.seq_gru, f"weight_ih_l{layer_i}")
            w_hh = getattr(self.seq_gru, f"weight_hh_l{layer_i}")
            b_ih = getattr(self.seq_gru, f"bias_ih_l{layer_i}", None)
            b_hh = getattr(self.seq_gru, f"bias_hh_l{layer_i}", None)
            gi = nn.functional.linear(x, w_ih, b_ih)
            gh = nn.functional.linear(h_prev, w_hh, b_hh)
            i_r, i_z, i_n = gi.chunk(3, dim=-1)
            h_r, h_z, h_n = gh.chunk(3, dim=-1)
            r_gate = torch.sigmoid(i_r + h_r)
            z_gate = torch.sigmoid(i_z + h_z)
            n_gate = torch.tanh(i_n + r_gate * h_n)
            h_new = n_gate + z_gate * (h_prev - n_gate)
            next_hs.append(h_new)
            x = h_new
        return x.unsqueeze(1), torch.stack(next_hs, dim=0)

    def _forward_seq(
        self,
        base_lp: torch.Tensor,
        cand_xf: torch.Tensor,
        step_xf: torch.Tensor,
        *,
        hidden: torch.Tensor | None = None,
        cand_valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute Top-K residual deltas ``(B, T, K)`` and updated GRU hidden state."""
        mu_xf = torch.as_tensor(self.mu_xf)
        sd_xf = torch.as_tensor(self.sd_xf)
        mu_sc = torch.as_tensor(self.mu_sc)
        sd_sc = torch.as_tensor(self.sd_sc)
        c_norm = (cand_xf - mu_xf.unsqueeze(1)) / sd_xf.unsqueeze(1)
        s_norm = (step_xf - mu_sc) / sd_sc
        cand_emb = self.cand_in(c_norm)
        if cand_valid_mask is not None:
            row_has_valid = cand_valid_mask.any(dim=-1, keepdim=True)
            eff_mask: torch.Tensor | None = torch.where(
                row_has_valid, cand_valid_mask, True
            )
            masked_base = base_lp.masked_fill(~eff_mask, -1e9)
        else:
            eff_mask = None
            masked_base = base_lp
        p_k = torch.softmax(masked_base, dim=-1)
        cand_pool = torch.sum(p_k.unsqueeze(-1) * cand_emb, dim=-2)
        step_in = self.step_proj(torch.cat([s_norm, cand_pool], dim=-1))
        if (
            not self.training
            and int(step_in.shape[1]) == 1
            and not bool(self.seq_gru.bidirectional)
        ):
            seq_out, next_hidden = self._gru_single_step_eval(step_in, hidden)
        else:
            seq_out, next_hidden = self.seq_gru(step_in, hidden)
        h = self.seq_norm(step_in + seq_out)
        h_exp = h.unsqueeze(-2).expand(-1, -1, cand_emb.shape[-2], -1)
        delta_z = self.head(torch.cat([cand_emb, h_exp], dim=-1)).squeeze(-1)
        if eff_mask is not None:
            delta_z = delta_z.masked_fill(~eff_mask, 0.0)
        return delta_z, next_hidden

    def forward(
        self,
        base_lp: torch.Tensor,
        cand_xf: torch.Tensor,
        step_xf: torch.Tensor,
        cand_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return Top-K residual deltas ``(B, T, K)`` across a sequence.

        Args:
            base_lp: Weighted base Top-K log-probs ``(B, T, K)``.
            cand_xf: Candidate features ``(B, T, K, n_cand_feats)``.
            step_xf: Step context features ``(B, T, n_step_feats)``.
            cand_valid_mask: Optional boolean legal action mask ``(B, T, K)``.

        Returns:
            Additive residual logits ``delta_z`` of shape ``(B, T, K)``.
        """
        delta_z, _ = self._forward_seq(
            base_lp, cand_xf, step_xf, cand_valid_mask=cand_valid_mask
        )
        return delta_z

    def forward_step(
        self,
        base_lp: torch.Tensor,
        cand_xf: torch.Tensor,
        step_xf: torch.Tensor,
        *,
        hidden: torch.Tensor | None = None,
        cand_valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run a single causal decoding step and return ``(delta_z, next_hidden)``.

        Args:
            base_lp: Weighted base Top-K log-probs ``(B, K)``.
            cand_xf: Candidate features ``(B, K, n_cand_feats)``.
            step_xf: Step context features ``(B, n_step_feats)``.
            hidden: Optional GRU hidden state ``(2, B, seq_dim)``.
            cand_valid_mask: Optional boolean legal action mask ``(B, K)``.

        Returns:
            Tuple ``(delta_z, next_hidden)`` with shapes ``(B, K)`` and
            ``(2, B, seq_dim)``.
        """
        delta_seq, next_hidden = self._forward_seq(
            base_lp.unsqueeze(1),
            cand_xf.unsqueeze(1),
            step_xf.unsqueeze(1),
            hidden=hidden,
            cand_valid_mask=(
                cand_valid_mask.unsqueeze(1) if cand_valid_mask is not None else None
            ),
        )
        return delta_seq[:, 0, :], next_hidden

    def apply_full_logits(
        self,
        base_lp_full: torch.Tensor,
        top_idx: torch.Tensor,
        delta_z: torch.Tensor,
    ) -> torch.Tensor:
        """Apply ``alpha * base_lp_full + scatter_add(top_idx, delta_z)``.

        Args:
            base_lp_full: Full 256-class log-probs ``(..., 256)``.
            top_idx: Candidate class indices ``(..., K)``.
            delta_z: Residual logits ``(..., K)``.

        Returns:
            Updated 256-class logits matching ``base_lp_full.shape``.
        """
        out = self.alpha * base_lp_full
        return out.scatter_add(-1, top_idx, delta_z)

    @torch.inference_mode()
    def refine_step_logits(
        self,
        step_logits: collections.abc.Sequence[np.ndarray] | np.ndarray,
        *,
        weights: collections.abc.Sequence[float] | None = None,
        holding: np.ndarray,
        is_last_step: bool,
        progress: float,
        delta_beat_prev: float,
        delta_beat_next: float,
        difficulty: str | int,
        foot_state: hold_state.FootStanceState | None = None,
        step_beat: float | None = None,
        step_time_sec: float | None = None,
        stage1_aux_probs: np.ndarray | None = None,
        hidden: torch.Tensor | None = None,
        device: torch.device | None = None,
    ) -> tuple[np.ndarray, torch.Tensor]:
        """Score one free-run step and return updated 256-class logits + GRU hidden.

        Args:
            step_logits: Per-model ``(256,)`` logit vectors at step ``t``.
            weights: Optional ensemble weight override (defaults to stored weights).
            holding: Active 4-panel hold vector prior to step ``t``.
            is_last_step: Whether step ``t`` is the final step.
            progress: Normalized chart position in ``[0.0, 1.0]``.
            delta_beat_prev: Beat gap since preceding step.
            delta_beat_next: Beat gap until next step.
            difficulty: Difficulty label or index.
            foot_state: Causal 2-foot stance prior to step ``t``.
            step_beat: Optional current beat timestamp.
            step_time_sec: Optional current timestamp in seconds.
            hidden: Optional GRU hidden state ``(2, 1, seq_dim)``.
            device: Optional target device override.

        Returns:
            Tuple ``(refined_logits_256, next_hidden)``.

        Raises:
            ValueError: If ``len(step_logits) != self.n_models``.
        """
        if len(step_logits) != self.n_models:
            raise ValueError(
                f"CausalEnsembleMetaStacker expects {self.n_models} models, "
                f"got {len(step_logits)}"
            )
        target_dev = device if device is not None else self.alpha.device
        eff_weights = weights if weights is not None else self.weights
        feats = build_step_cand_features(
            step_logits,
            weights=eff_weights,
            model_families=self.model_families,
            model_backbones=self.model_backbones,
            use_kind_calibration_features=self.use_kind_calibration_features,
            stage1_aux_mode=self.stage1_aux_mode,
            stage1_aux_probs=stage1_aux_probs,
            holding=holding,
            is_last_step=is_last_step,
            progress=progress,
            delta_beat_prev=delta_beat_prev,
            delta_beat_next=delta_beat_next,
            difficulty=difficulty,
            foot_state=foot_state,
            step_beat=step_beat,
            step_time_sec=step_time_sec,
            top_k=self.top_k,
            scores_are_logits=True,
        )
        t_base = torch.from_numpy(feats.base_lp_topk[None, :]).to(target_dev)
        t_cand = torch.from_numpy(feats.cand_xf[None, :, :]).to(target_dev)
        t_step = torch.from_numpy(feats.step_xf[None, :]).to(target_dev)
        t_valid = torch.from_numpy(feats.cand_valid[None, :]).to(target_dev)
        delta_z, next_hidden = self.forward_step(
            t_base,
            t_cand,
            t_step,
            hidden=hidden,
            cand_valid_mask=t_valid,
        )
        delta_np = delta_z[0].float().detach().cpu().numpy()
        alpha_f = float(self.alpha.item())
        out_logits = (feats.base_lp_full * alpha_f).astype(np.float32, copy=True)
        np.add.at(out_logits, feats.top_idx, delta_np.astype(np.float32))
        return out_logits, next_hidden

    def _ensure_gpu_meta_buffers(
        self, device: torch.device, weights: collections.abc.Sequence[float]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return gpu_refine.ensure_gpu_meta_buffers(self, device, weights)

    def _compute_kind_cal_gpu_extras(
        self,
        *,
        probs: torch.Tensor,
        base_p: torch.Tensor,
        base_lp_k: torch.Tensor,
        p_mk: torch.Tensor,
        top_idx: torch.Tensor,
        nk_onehot: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return gpu_refine.compute_kind_cal_gpu_extras(
            self,
            probs=probs,
            base_p=base_p,
            base_lp_k=base_lp_k,
            p_mk=p_mk,
            top_idx=top_idx,
            nk_onehot=nk_onehot,
        )

    def _refine_step_logits_from_gpu_inputs(
        self,
        step_logits_gpu: torch.Tensor,
        *,
        w_t: torch.Tensor,
        nk_onehot: torch.Tensor,
        act_frac: torch.Tensor,
        rank_norm: torch.Tensor,
        legal_t: torch.Tensor,
        crossed_full: torch.Tensor,
        cpu_tail_t: torch.Tensor,
        hidden_t: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return gpu_refine.refine_step_logits_from_gpu_inputs(
            self,
            step_logits_gpu,
            w_t=w_t,
            nk_onehot=nk_onehot,
            act_frac=act_frac,
            rank_norm=rank_norm,
            legal_t=legal_t,
            crossed_full=crossed_full,
            cpu_tail_t=cpu_tail_t,
            hidden_t=hidden_t,
        )

    @torch.inference_mode()
    def refine_step_logits_batched(
        self,
        step_logits_gpu: torch.Tensor,
        *,
        weights: collections.abc.Sequence[float] | None = None,
        holding: np.ndarray,
        is_last_step: np.ndarray,
        progress: np.ndarray,
        delta_beat_prev: np.ndarray,
        delta_beat_next: np.ndarray,
        diff_onehot: np.ndarray,
        foot_states: collections.abc.Sequence[hold_state.FootStanceState | None]
        | None = None,
        step_beats: np.ndarray | None = None,
        step_times_sec: np.ndarray | None = None,
        stage1_aux_probs: np.ndarray | None = None,
        hidden: torch.Tensor | None = None,
        use_cudagraph: bool = True,
        precomputed_legal_np: np.ndarray | None = None,
        precomputed_crossed_np: np.ndarray | None = None,
        precomputed_tail_np: np.ndarray | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return gpu_refine.refine_step_logits_batched(
            self,
            step_logits_gpu,
            weights=weights,
            holding=holding,
            is_last_step=is_last_step,
            progress=progress,
            delta_beat_prev=delta_beat_prev,
            delta_beat_next=delta_beat_next,
            diff_onehot=diff_onehot,
            foot_states=foot_states,
            step_beats=step_beats,
            step_times_sec=step_times_sec,
            stage1_aux_probs=stage1_aux_probs,
            hidden=hidden,
            use_cudagraph=use_cudagraph,
            precomputed_legal_np=precomputed_legal_np,
            precomputed_crossed_np=precomputed_crossed_np,
            precomputed_tail_np=precomputed_tail_np,
        )
