"""Standalone causal GRU meta-stacker for Stage-2 multi-model ensembling."""

from __future__ import annotations

import collections.abc
import pathlib
from typing import Any, Self

import numpy as np
import torch
from torch import nn

from stepcovnet import runtime
from stepcovnet.selection import constants, hold_state
from stepcovnet.selection.meta_stacker_cudagraph import (
    MetaStackerCudaGraphRunner,
    clear_meta_cg_cache,
    get_or_create_meta_cg_runner,
)
from stepcovnet.selection.meta_stacker_features import (
    _ACTIVE_PANEL_FRAC,
    _LOG1P_MAX_BEATS,
    _LOG_N_ARROW_CLASSES,
    _LOG_N_NOTE_KINDS,
    _NOTE_KIND_ONEHOT,
    DEFAULT_META_SEQ_DIM,
    DEFAULT_META_TOP_K,
    ChartStaticMetaFeatures,
    StepMetaFeatures,
    build_chart_cand_features,
    build_chart_static_features,
    build_step_cand_features,
    cand_feature_dim,
    compute_backbone_weights,
    difficulty_to_index,
    fill_step_crossed_row,
    infer_model_backbone,
    normalize_weights,
    resolve_backbone_groups,
    resolve_family_groups,
    step_crossed_row,
    step_feature_dim,
)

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
        self.n_cand_feats = cand_feature_dim(
            self.n_models,
            use_kind_calibration_features=self.use_kind_calibration_features,
        )
        self.n_step_feats = step_feature_dim(
            self.n_models,
            use_kind_calibration_features=self.use_kind_calibration_features,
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
        self,
        device: torch.device,
        weights: collections.abc.Sequence[float],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        target_dev = _resolve_concrete_device(device)
        k_val = max(1, min(int(self.top_k), constants.N_ARROW_CLASSES))
        if (
            self._gpu_cache_dev != target_dev
            or self._gpu_note_kind_onehot is None
            or self._gpu_active_panel_frac is None
            or self._gpu_rank_norm is None
        ):
            self._gpu_cache_dev = target_dev
            self._gpu_note_kind_onehot = torch.from_numpy(_NOTE_KIND_ONEHOT).to(
                device=target_dev, dtype=torch.float32
            )
            self._gpu_active_panel_frac = torch.from_numpy(_ACTIVE_PANEL_FRAC).to(
                device=target_dev, dtype=torch.float32
            )
            self._gpu_rank_norm = torch.arange(
                k_val, device=target_dev, dtype=torch.float32
            ) / max(1.0, float(k_val - 1))
            if self._gpu_fam_groups:
                fw_np = np.zeros(
                    (len(self._gpu_fam_groups), self.n_models), dtype=np.float32
                )
                for fi, grp in enumerate(self._gpu_fam_groups):
                    if grp:
                        fw_np[fi, grp] = 1.0 / float(len(grp))
                self._gpu_fam_weights = torch.from_numpy(fw_np).to(device=target_dev)
            else:
                self._gpu_fam_weights = None
        w_key = tuple(float(w) for w in weights)
        if (
            self._gpu_weights_t is None
            or self._gpu_weights_key != w_key
            or self._gpu_weights_t.device != target_dev
        ):
            if self._gpu_weights_t is not None and self.use_kind_calibration_features:
                clear_meta_cg_cache(self)
            w_np = normalize_weights(self.n_models, w_key).astype(np.float32)
            self._gpu_weights_key = w_key
            self._gpu_weights_t = torch.from_numpy(w_np).to(device=target_dev)
            bb_w_np = (
                compute_backbone_weights(self.n_models, w_np, self._gpu_bb_groups)
                if self._gpu_bb_groups
                else None
            )
            self._gpu_bb_weights = (
                torch.from_numpy(bb_w_np).to(device=target_dev)
                if bb_w_np is not None
                else None
            )
        assert (
            self._gpu_weights_t is not None
            and self._gpu_note_kind_onehot is not None
            and self._gpu_active_panel_frac is not None
            and self._gpu_rank_norm is not None
        )
        return (
            self._gpu_weights_t,
            self._gpu_note_kind_onehot,
            self._gpu_active_panel_frac,
            self._gpu_rank_norm,
        )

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
        """Compute cross-backbone and 5-way note-kind calibration features on GPU."""
        b = int(probs.shape[0])
        k_val = int(top_idx.shape[1])
        target_dev = probs.device

        nk_m = torch.matmul(probs, nk_onehot)
        nk_base = torch.matmul(base_p, nk_onehot).clamp(1e-9, 1.0)
        nk_base_lp = torch.log(nk_base)
        cand_nk_oh = nk_onehot[top_idx]

        cand_nk_base = torch.einsum("bkf,bf->bk", cand_nk_oh, nk_base)
        cand_share_of_nk = torch.exp(base_lp_k) / cand_nk_base.clamp(min=1e-6)
        nk_m_std_cand = torch.einsum(
            "bkf,bf->bk", cand_nk_oh, nk_m.std(dim=1, unbiased=False)
        )

        bb_w = self._gpu_bb_weights
        if bb_w is not None:
            p_bb_k = torch.einsum("gm,bmk->bgk", bb_w, p_mk)
            nk_bb = torch.einsum("gm,bmk->bgk", bb_w, nk_m)
            bb_cand_p_diff = p_bb_k[:, 0, :] - p_bb_k[:, 1, :]
            bb_cand_lp_diff = torch.log(p_bb_k[:, 0, :].clamp(min=1e-9)) - torch.log(
                p_bb_k[:, 1, :].clamp(min=1e-9)
            )
            bb_nk_diff = nk_bb[:, 0, :] - nk_bb[:, 1, :]
            cand_bb_nk_diff = torch.einsum("bkf,bf->bk", cand_nk_oh, bb_nk_diff)
            bb_nk_l1 = 0.5 * bb_nk_diff.abs().sum(dim=-1)
        else:
            bb_cand_p_diff = torch.zeros(
                (b, k_val), device=target_dev, dtype=torch.float32
            )
            bb_cand_lp_diff = torch.zeros(
                (b, k_val), device=target_dev, dtype=torch.float32
            )
            bb_nk_diff = torch.zeros(
                (b, constants.N_NOTE_KINDS), device=target_dev, dtype=torch.float32
            )
            cand_bb_nk_diff = torch.zeros(
                (b, k_val), device=target_dev, dtype=torch.float32
            )
            bb_nk_l1 = torch.zeros((b,), device=target_dev, dtype=torch.float32)

        cand_extra = torch.stack(
            [
                cand_nk_base,
                cand_share_of_nk,
                nk_m_std_cand,
                bb_cand_p_diff,
                bb_cand_lp_diff,
                cand_bb_nk_diff,
            ],
            dim=-1,
        )

        nk_ent = -(nk_base * nk_base_lp).sum(dim=-1) / _LOG_N_NOTE_KINDS
        nk_top2 = torch.topk(nk_base, k=2, dim=-1, sorted=True).values
        nk_top1_top2_margin = torch.log(nk_top2[:, 0]) - torch.log(nk_top2[:, 1])
        nk_hs_minus_tap_lp = nk_base_lp[:, 2] - nk_base_lp[:, 0]
        nk_jmp_minus_tap_lp = nk_base_lp[:, 1] - nk_base_lp[:, 0]
        step_extra = torch.cat(
            [
                nk_base,
                nk_ent.unsqueeze(-1),
                nk_top1_top2_margin.unsqueeze(-1),
                nk_hs_minus_tap_lp.unsqueeze(-1),
                nk_jmp_minus_tap_lp.unsqueeze(-1),
                bb_nk_diff,
                bb_nk_l1.unsqueeze(-1),
            ],
            dim=-1,
        )
        return cand_extra, step_extra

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
        """Pure-GPU step feature extraction and residual refinement."""
        b = int(step_logits_gpu.shape[0])
        k_val = int(rank_norm.shape[0])
        target_dev = step_logits_gpu.device

        logits_f = step_logits_gpu.float()
        probs = torch.softmax(logits_f, dim=-1).clamp(min=1e-9)
        log_probs = torch.log(probs)
        base_p = torch.einsum("m,bmc->bc", w_t, probs)
        base_p = base_p / base_p.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        base_lp_full = torch.log(base_p.clamp(min=1e-12))

        base_lp_k, top_idx = torch.topk(base_lp_full, k=k_val, dim=-1, sorted=True)
        idx_exp = top_idx.unsqueeze(1).expand(b, self.n_models, k_val)
        p_mk = torch.gather(probs, -1, idx_exp)
        lp_mk = torch.gather(log_probs, -1, idx_exp)
        lp_rel = lp_mk - base_lp_k.unsqueeze(1)

        top1_cls = probs.argmax(dim=-1, keepdim=True)
        top1_vote = (top1_cls == top_idx.unsqueeze(1)).float().mean(dim=1)
        top3_k = min(3, constants.N_ARROW_CLASSES)
        top3_cls = torch.topk(probs, k=top3_k, dim=-1, sorted=False).indices
        top3_vote = (
            (top3_cls.unsqueeze(-1) == top_idx.unsqueeze(1).unsqueeze(2))
            .any(dim=2)
            .float()
            .mean(dim=1)
        )

        fam_w = self._gpu_fam_weights
        if fam_w is not None:
            fam_lp = torch.einsum("fm,bmk->bfk", fam_w, lp_mk)
            fam_range = fam_lp.max(dim=1).values - fam_lp.min(dim=1).values
            fam_std = fam_lp.std(dim=1, unbiased=False)
            top1_p_all = torch.gather(
                probs, -1, top_idx[:, :1].unsqueeze(1).expand(b, self.n_models, 1)
            ).squeeze(-1)
            fam_top1_p = torch.einsum("fm,bm->bf", fam_w, top1_p_all)
            fam_top1_spread = fam_top1_p.std(dim=1, unbiased=False)
        else:
            fam_range = torch.zeros((b, k_val), device=target_dev, dtype=torch.float32)
            fam_std = torch.zeros((b, k_val), device=target_dev, dtype=torch.float32)
            fam_top1_spread = torch.zeros((b,), device=target_dev, dtype=torch.float32)

        cand_valid = torch.gather(legal_t, -1, top_idx)
        crossed_k = torch.gather(crossed_full, -1, top_idx)

        gap_top1 = base_lp_k - base_lp_k[:, :1]
        cand_stats = torch.stack(
            [
                lp_mk.mean(dim=1),
                lp_mk.std(dim=1, unbiased=False),
                lp_mk.min(dim=1).values,
                lp_mk.max(dim=1).values,
                p_mk.mean(dim=1),
                p_mk.std(dim=1, unbiased=False),
                p_mk.max(dim=1).values,
                top1_vote,
                top3_vote,
                fam_range,
                fam_std,
                rank_norm.unsqueeze(0).expand(b, k_val),
                gap_top1,
            ],
            dim=-1,
        )
        cand_xf_parts = [
            lp_mk.transpose(1, 2),
            lp_rel.transpose(1, 2),
            p_mk.transpose(1, 2),
            cand_stats,
            nk_onehot[top_idx],
            act_frac[top_idx].unsqueeze(-1),
            cand_valid.float().unsqueeze(-1),
            crossed_k.unsqueeze(-1),
        ]
        step_extra_scalars: torch.Tensor | None = None
        if self.use_kind_calibration_features:
            cand_extra, step_extra_scalars = self._compute_kind_cal_gpu_extras(
                probs=probs,
                base_p=base_p,
                base_lp_k=base_lp_k,
                p_mk=p_mk,
                top_idx=top_idx,
                nk_onehot=nk_onehot,
            )
            cand_xf_parts.append(cand_extra)
        cand_xf = torch.cat(cand_xf_parts, dim=-1)

        mix_ent = (
            -(base_p.clamp(min=1e-9) * torch.log(base_p.clamp(min=1e-9))).sum(dim=-1)
            / _LOG_N_ARROW_CLASSES
        )
        m_ent = -(probs * log_probs).sum(dim=-1) / _LOG_N_ARROW_CLASSES
        ent_mean = m_ent.mean(dim=1)
        ent_std = m_ent.std(dim=1, unbiased=False)
        js_div = torch.clamp(mix_ent - ent_mean, min=0.0)
        top1_agree = (top1_cls.squeeze(-1) == top_idx[:, :1]).float().mean(dim=1)
        top1_top2_margin = base_lp_k[:, 0] - base_lp_k[:, min(1, k_val - 1)]
        top1_top5_margin = base_lp_k[:, 0] - base_lp_k[:, min(4, k_val - 1)]
        topk_mass = torch.gather(base_p, -1, top_idx).sum(dim=-1).clamp(0.0, 1.0)

        top_w = torch.softmax(base_lp_k, dim=-1)
        pool_mean = (top_w.unsqueeze(-1) * cand_xf).sum(dim=1)
        pool_var = (top_w.unsqueeze(-1) * (cand_xf - pool_mean.unsqueeze(1)) ** 2).sum(
            dim=1
        )
        pool_std = torch.sqrt(torch.clamp(pool_var, min=0.0) + 1e-6)

        scalars = torch.stack(
            [
                cpu_tail_t[:, 0],
                mix_ent,
                ent_mean,
                ent_std,
                js_div,
                top1_agree,
                fam_top1_spread,
                top1_top2_margin,
                top1_top5_margin,
                topk_mass,
                cpu_tail_t[:, 1],
                cpu_tail_t[:, 2],
            ],
            dim=-1,
        )
        step_parts = [scalars, cpu_tail_t[:, 3:]]
        if step_extra_scalars is not None:
            step_parts.append(step_extra_scalars)
        step_parts.extend([pool_mean, pool_std])
        step_xf = torch.cat(step_parts, dim=-1)
        delta_z, next_hidden = self.forward_step(
            base_lp_k,
            cand_xf,
            step_xf,
            hidden=hidden_t,
            cand_valid_mask=cand_valid,
        )
        out_logits = self.apply_full_logits(base_lp_full, top_idx, delta_z)
        return out_logits, next_hidden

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
        hidden: torch.Tensor | None = None,
        use_cudagraph: bool = True,
        precomputed_legal_np: np.ndarray | None = None,
        precomputed_crossed_np: np.ndarray | None = None,
        precomputed_tail_np: np.ndarray | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Batched GPU meta-stacker refinement over stacked logits ``(B, M, 256)``."""
        if step_logits_gpu.ndim != 3 or int(step_logits_gpu.shape[1]) != self.n_models:
            raise ValueError(
                f"Expected step_logits_gpu shape (B, {self.n_models}, 256), "
                f"got {tuple(step_logits_gpu.shape)}"
            )
        b = int(step_logits_gpu.shape[0])
        target_dev = step_logits_gpu.device
        eff_weights = weights if weights is not None else self.weights
        w_t, nk_onehot, act_frac, rank_norm = self._ensure_gpu_meta_buffers(
            target_dev, eff_weights
        )

        # Build tiny per-chart legality and crossed single-tap panel masks on CPU (< 2 KB).
        if precomputed_legal_np is not None:
            legal_np = precomputed_legal_np
        else:
            legal_np = np.empty((b, constants.N_ARROW_CLASSES), dtype=bool)
            for bi in range(b):
                legal_np[bi] = hold_state.valid_action_mask(
                    holding[bi], is_last_step=bool(is_last_step[bi])
                )

        if precomputed_crossed_np is not None:
            crossed_full_np = precomputed_crossed_np
        else:
            crossed_full_np = np.empty((b, constants.N_ARROW_CLASSES), dtype=np.float32)
            for bi in range(b):
                fs = foot_states[bi] if foot_states is not None else None
                sb = float(step_beats[bi]) if step_beats is not None else None
                st = float(step_times_sec[bi]) if step_times_sec is not None else None
                fill_step_crossed_row(crossed_full_np[bi], fs, sb, st)

        if precomputed_tail_np is not None:
            cpu_tail_np = precomputed_tail_np
        else:
            db_prev_np = (
                np.log1p(
                    np.clip(
                        np.asarray(delta_beat_prev, dtype=np.float32),
                        0.0,
                        float(constants.MAX_DELTA_BEATS),
                    )
                )
                / _LOG1P_MAX_BEATS
            ).astype(np.float32)
            db_next_np = (
                np.log1p(
                    np.clip(
                        np.asarray(delta_beat_next, dtype=np.float32),
                        0.0,
                        float(constants.MAX_DELTA_BEATS),
                    )
                )
                / _LOG1P_MAX_BEATS
            ).astype(np.float32)
            cpu_tail_np = np.concatenate(
                [
                    np.asarray(progress, dtype=np.float32).reshape(b, 1),
                    db_prev_np.reshape(b, 1),
                    db_next_np.reshape(b, 1),
                    np.asarray(holding, dtype=np.float32).reshape(
                        b, constants.N_PANELS
                    ),
                    np.asarray(diff_onehot, dtype=np.float32).reshape(
                        b, len(constants.DIFFICULTY_LABELS)
                    ),
                ],
                axis=-1,
            )

        if use_cudagraph and target_dev.type == "cuda":
            runner = get_or_create_meta_cg_runner(
                self,
                batch_size=b,
                device=target_dev,
                weights_key=tuple(float(x) for x in eff_weights),
                w_t=w_t,
                nk_onehot=nk_onehot,
                act_frac=act_frac,
                rank_norm=rank_norm,
                tail_dim=int(cpu_tail_np.shape[1]),
            )
            if runner is not None:
                return runner.run_step(
                    step_logits_gpu,
                    legal_np=legal_np,
                    crossed_full_np=crossed_full_np,
                    cpu_tail_np=cpu_tail_np,
                    hidden=hidden,
                )

        legal_t = torch.from_numpy(legal_np).to(device=target_dev)
        crossed_full = torch.from_numpy(crossed_full_np).to(device=target_dev)
        cpu_tail_t = torch.from_numpy(cpu_tail_np).to(device=target_dev)
        return self._refine_step_logits_from_gpu_inputs(
            step_logits_gpu,
            w_t=w_t,
            nk_onehot=nk_onehot,
            act_frac=act_frac,
            rank_norm=rank_norm,
            legal_t=legal_t,
            crossed_full=crossed_full,
            cpu_tail_t=cpu_tail_t,
            hidden_t=hidden,
        )


def is_meta_stacker_checkpoint(checkpoint_path: str | pathlib.Path) -> bool:
    """Return True if ``checkpoint_path`` holds a saved Stage-2 meta-stacker.

    Args:
        checkpoint_path: Path to a candidate ``.pt`` file.

    Returns:
        True iff the file exists and carries :data:`META_STACKER_FORMAT`.
    """
    path = pathlib.Path(checkpoint_path)
    if not path.is_file():
        return False
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:  # noqa: BLE001
        return False
    return isinstance(payload, dict) and payload.get("format") == META_STACKER_FORMAT


def save_meta_stacker_checkpoint(
    path: str | pathlib.Path,
    model: CausalEnsembleMetaStacker,
    *,
    extra: dict[str, Any] | None = None,
) -> pathlib.Path:
    """Save a trained :class:`CausalEnsembleMetaStacker` checkpoint to ``path``.

    Args:
        path: Output ``.pt`` file path.
        model: Trained meta-stacker module.
        extra: Optional metadata dictionary persisted alongside weights.

    Returns:
        Resolved :class:`pathlib.Path` written to disk.
    """
    out_path = pathlib.Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_out: dict[str, Any] = {
        "n_models": int(model.n_models),
        "top_k": int(model.top_k),
        "seq_dim": int(model.seq_dim),
        "model_families": list(model.model_families),
        "weights": list(model.weights),
        "dropout": float(model.dropout),
    }
    if model.model_backbones:
        cfg_out["model_backbones"] = list(model.model_backbones)
    if model.use_kind_calibration_features:
        cfg_out["use_kind_calibration_features"] = True
    payload: dict[str, Any] = {
        "format": META_STACKER_FORMAT,
        "config": cfg_out,
        "state_dict": model.state_dict(),
    }
    if extra is not None:
        payload["extra"] = extra
    torch.save(payload, out_path)
    return out_path


def load_meta_stacker_checkpoint(
    checkpoint_path: str | pathlib.Path,
    *,
    device: str | torch.device = "cpu",
) -> tuple[CausalEnsembleMetaStacker, dict[str, Any]]:
    """Load a :class:`CausalEnsembleMetaStacker` checkpoint from ``checkpoint_path``.

    Args:
        checkpoint_path: Path to a saved ``stepcovnet_selection_meta_stacker_v1`` ``.pt``.
        device: Target compute device (defaults to ``"cpu"``).

    Returns:
        Tuple ``(model, extra)`` with ``model`` set to ``eval()`` on ``device``.

    Raises:
        ValueError: If ``checkpoint_path`` is missing or has an invalid format.
    """
    target_device = (
        runtime.resolve_device(device) if isinstance(device, str) else device
    )
    payload = torch.load(
        pathlib.Path(checkpoint_path), map_location="cpu", weights_only=False
    )
    if (
        not isinstance(payload, dict)
        or payload.get("format") != META_STACKER_FORMAT
        or not isinstance(payload.get("config"), dict)
        or not isinstance(payload.get("state_dict"), dict)
    ):
        raise ValueError(
            f"Unsupported Stage-2 meta-stacker checkpoint: {checkpoint_path}"
        )
    cfg = payload["config"]
    model = CausalEnsembleMetaStacker(
        n_models=int(cfg["n_models"]),
        top_k=int(cfg.get("top_k", DEFAULT_META_TOP_K)),
        seq_dim=int(cfg.get("seq_dim", DEFAULT_META_SEQ_DIM)),
        model_families=cfg.get("model_families", ()),
        model_backbones=cfg.get("model_backbones", ()),
        use_kind_calibration_features=bool(
            cfg.get("use_kind_calibration_features", False)
        ),
        weights=cfg.get("weights", ()),
        dropout=float(cfg.get("dropout", 0.3)),
    )
    model.load_state_dict(payload["state_dict"])
    model.to(target_device)
    model.eval()
    extra = payload.get("extra", {})
    return model, extra if isinstance(extra, dict) else {}


__all__ = [
    "CausalEnsembleMetaStacker",
    "ChartStaticMetaFeatures",
    "DEFAULT_META_SEQ_DIM",
    "DEFAULT_META_TOP_K",
    "META_STACKER_FORMAT",
    "MetaStackerCudaGraphRunner",
    "StepMetaFeatures",
    "build_chart_cand_features",
    "build_chart_static_features",
    "build_step_cand_features",
    "cand_feature_dim",
    "clear_meta_cg_cache",
    "compute_backbone_weights",
    "difficulty_to_index",
    "fill_step_crossed_row",
    "get_or_create_meta_cg_runner",
    "infer_model_backbone",
    "is_meta_stacker_checkpoint",
    "load_meta_stacker_checkpoint",
    "normalize_weights",
    "resolve_backbone_groups",
    "resolve_family_groups",
    "save_meta_stacker_checkpoint",
    "step_crossed_row",
    "step_feature_dim",
]
