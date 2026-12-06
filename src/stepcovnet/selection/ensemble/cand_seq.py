"""Causal GRU/MLP sequence candidate residual network and SLSQP head blending."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import torch
from torch import nn

try:
    from scipy import optimize as scipy_optimize
except ImportError:  # pragma: no cover - optional dependency guard
    scipy_optimize = None  # type: ignore[assignment]
try:
    from sklearn.ensemble import HistGradientBoostingRegressor
except ImportError:  # pragma: no cover - optional dependency guard
    HistGradientBoostingRegressor = None  # type: ignore[assignment,misc]
try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover - optional dependency guard
    threadpool_limits = None  # type: ignore[assignment]

from stepcovnet import runtime
from stepcovnet.selection import (
    constants,
    datasets,
)
from stepcovnet.selection.ensemble import common, router_features


class SeqCandResidualNet(nn.Module):
    """Strictly causal chart-sequence Top-K residual meta-stacker."""

    def __init__(
        self,
        n_cand_feats: int,
        n_step_feats: int,
        *,
        seq_dim: int = 64,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        d = max(8, int(seq_dim))
        cand_hid = max(16, d // 2)
        self.cand_in = nn.Sequential(
            nn.Linear(int(n_cand_feats), cand_hid),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )
        self.step_proj = nn.Sequential(
            nn.Linear(int(n_step_feats) + cand_hid, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )
        self.seq_gru = nn.GRU(
            d,
            d,
            num_layers=2,
            batch_first=True,
            dropout=float(dropout),
            bidirectional=False,
        )
        self.seq_norm = nn.LayerNorm(d)
        self.head = nn.Sequential(
            nn.Linear(cand_hid + d, d),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(d, 1),
        )
        last_linear = self.head[-1]
        assert isinstance(last_linear, nn.Linear)
        nn.init.zeros_(last_linear.weight)
        nn.init.zeros_(last_linear.bias)
        self.alpha = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

    def residual_delta(
        self,
        base_lp: torch.Tensor,
        cand_xf: torch.Tensor,
        step_xf: torch.Tensor,
        cand_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute strictly causal Top-K logit residual deltas ``(B, T, K)``."""
        cand_emb = self.cand_in(cand_xf)
        if cand_valid_mask is not None:
            row_has_valid = cand_valid_mask.any(dim=-1, keepdim=True)
            eff_mask = torch.where(row_has_valid, cand_valid_mask, True)
            masked_base = base_lp.masked_fill(~eff_mask, -1e9)
        else:
            eff_mask = None
            masked_base = base_lp
        p_k = torch.softmax(masked_base, dim=-1)
        cand_pool = torch.sum(p_k.unsqueeze(-1) * cand_emb, dim=-2)
        step_in = self.step_proj(torch.cat([step_xf, cand_pool], dim=-1))
        seq_out, _ = self.seq_gru(step_in)
        h = self.seq_norm(step_in + seq_out)
        h_exp = h.unsqueeze(-2).expand(-1, -1, cand_emb.shape[-2], -1)
        delta_z = self.head(torch.cat([cand_emb, h_exp], dim=-1)).squeeze(-1)
        if eff_mask is not None:
            delta_z = delta_z.masked_fill(~eff_mask, 0.0)
        return delta_z

    def forward(
        self,
        base_lp: torch.Tensor,
        cand_xf: torch.Tensor,
        step_xf: torch.Tensor,
        cand_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return calibrated Top-K logits ``(B, T, K)`` respecting causal history."""
        delta_z = self.residual_delta(
            base_lp, cand_xf, step_xf, cand_valid_mask=cand_valid_mask
        )
        logits = self.alpha * base_lp + delta_z
        if cand_valid_mask is not None:
            row_has_valid = cand_valid_mask.any(dim=-1, keepdim=True)
            eff_mask = torch.where(row_has_valid, cand_valid_mask, True)
            logits = logits.masked_fill(~eff_mask, -1e9)
        return logits


def score_cand_seq_neural_oof(
    ref_charts: Sequence[datasets.SelectionChart],
    x_cand: np.ndarray,
    step_ctx: np.ndarray,
    top_idx: np.ndarray,
    base_lp_all: np.ndarray,
    gt_k: np.ndarray,
    has_gt: np.ndarray,
    fold_of_step: np.ndarray,
    eff_folds: int,
    *,
    cand_valid_all: np.ndarray | None = None,
    seed: int = 42,
    epochs: int = 30,
    seq_dim: int = 64,
    seq_device: str | torch.device = "auto",
    fold_x_fn: Callable[[int, np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Train strictly causal chart-sequence Top-K residual net inside song folds."""
    n_tot, k_val, f_dim = x_cand.shape
    n_cand_feats = f_dim - 1
    n_step_feats = int(step_ctx.shape[1])
    eff_epochs = max(1, int(epochs))
    target_device = (
        runtime.resolve_device(seq_device)
        if isinstance(seq_device, str)
        else seq_device
    )

    chart_slices: list[tuple[int, int, int]] = []
    off = 0
    for ch in ref_charts:
        n = ch.n_steps
        if n == 0:
            continue
        chart_slices.append((off, off + n, int(fold_of_step[off])))
        off += n
    assert off == n_tot

    out_lp_all = base_lp_all.copy()
    batch_charts = 8

    for fold_idx in range(eff_folds):
        tr_charts = [
            (c_i, s0, s1)
            for c_i, (s0, s1, c_fold) in enumerate(chart_slices)
            if c_fold != fold_idx
        ]
        va_charts = [
            (c_i, s0, s1)
            for c_i, (s0, s1, c_fold) in enumerate(chart_slices)
            if c_fold == fold_idx
        ]
        tr_step_idx = np.flatnonzero((fold_of_step != fold_idx) & has_gt)
        tr_all_idx = np.flatnonzero(fold_of_step != fold_idx)
        if not tr_charts or not va_charts or len(tr_step_idx) == 0:
            continue

        if fold_x_fn is not None:
            x_tr_cand_all = fold_x_fn(fold_idx, tr_all_idx)
            cand_tr_feats = x_tr_cand_all[has_gt[tr_all_idx], :, 1:]
            va_all_idx = np.flatnonzero(fold_of_step == fold_idx)
            x_va_cand_all = fold_x_fn(fold_idx, va_all_idx)
            cand_all_fold = np.empty_like(x_cand)
            cand_all_fold[tr_all_idx] = x_tr_cand_all
            cand_all_fold[va_all_idx] = x_va_cand_all
        else:
            cand_all_fold = x_cand
            cand_tr_feats = x_cand[tr_step_idx, :, 1:]

        mu_xf = cand_tr_feats.mean(axis=(0, 1), keepdims=True).astype(np.float32)
        sd_xf = np.maximum(cand_tr_feats.std(axis=(0, 1), keepdims=True), 1e-5).astype(
            np.float32
        )
        step_tr_vals = step_ctx[tr_all_idx]
        mu_sc = step_tr_vals.mean(axis=0, keepdims=True).astype(np.float32)
        sd_sc = np.maximum(step_tr_vals.std(axis=0, keepdims=True), 1e-5).astype(
            np.float32
        )

        # Sort train charts once by length so mini-batches have minimal right padding.
        tr_sorted = sorted(tr_charts, key=lambda item: item[2] - item[1])
        eff_batch = max(1, min(batch_charts, len(tr_sorted) // 4))
        chart_batches = [
            tr_sorted[pos : pos + eff_batch]
            for pos in range(0, len(tr_sorted), eff_batch)
        ]

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed) + fold_idx * 50)
            mdl = SeqCandResidualNet(
                n_cand_feats,
                n_step_feats,
                seq_dim=int(seq_dim),
                dropout=0.3,
            ).to(target_device)
            opt = torch.optim.AdamW(mdl.parameters(), lr=3e-3, weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=eff_epochs, eta_min=3e-4
            )
            mdl.train()
            prebuilt_batches: list[
                tuple[
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor | None,
                ]
                | None
            ] = []
            for b_list in chart_batches:
                bsz = len(b_list)
                t_max = max(s1 - s0 for _, s0, s1 in b_list)
                b_base = np.zeros((bsz, t_max, k_val), dtype=np.float32)
                b_cand = np.zeros((bsz, t_max, k_val, n_cand_feats), dtype=np.float32)
                b_step = np.zeros((bsz, t_max, n_step_feats), dtype=np.float32)
                b_tgt = np.full((bsz, t_max), -100, dtype=np.int64)
                b_valid = (
                    np.ones((bsz, t_max, k_val), dtype=bool)
                    if cand_valid_all is not None
                    else None
                )
                for r_i, (_, s0, s1) in enumerate(b_list):
                    ln = s1 - s0
                    b_base[r_i, :ln] = cand_all_fold[s0:s1, :, 0]
                    b_cand[r_i, :ln] = (cand_all_fold[s0:s1, :, 1:] - mu_xf) / sd_xf
                    b_step[r_i, :ln] = (step_ctx[s0:s1] - mu_sc) / sd_sc
                    row_tgt = np.where(has_gt[s0:s1], gt_k[s0:s1], -100)
                    b_tgt[r_i, :ln] = row_tgt
                    if b_valid is not None and cand_valid_all is not None:
                        b_valid[r_i, :ln] = cand_valid_all[s0:s1]
                b_tgt_t = torch.from_numpy(b_tgt)
                if not torch.any(b_tgt_t != -100):
                    prebuilt_batches.append(None)
                    continue
                prebuilt_batches.append(
                    (
                        torch.from_numpy(b_base),
                        torch.from_numpy(b_cand),
                        torch.from_numpy(b_step),
                        b_tgt_t,
                        torch.from_numpy(b_valid) if b_valid is not None else None,
                    )
                )

            for ep in range(eff_epochs):
                rng_ep = np.random.default_rng(int(seed) + fold_idx * 50 + ep)
                b_order = rng_ep.permutation(len(prebuilt_batches))
                for b_idx in b_order:
                    batch_t = prebuilt_batches[int(b_idx)]
                    if batch_t is None:
                        continue
                    b_base_t, b_cand_t, b_step_t, b_tgt_t, b_valid_t = batch_t
                    t_base = b_base_t.to(target_device)
                    t_cand = b_cand_t.to(target_device)
                    t_step = b_step_t.to(target_device)
                    t_tgt = b_tgt_t.to(target_device)
                    t_valid = (
                        b_valid_t.to(target_device) if b_valid_t is not None else None
                    )
                    opt.zero_grad()
                    logits = mdl(t_base, t_cand, t_step, cand_valid_mask=t_valid)
                    loss = torch.nn.functional.cross_entropy(
                        logits.reshape(-1, k_val),
                        t_tgt.reshape(-1),
                        ignore_index=-100,
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                    opt.step()
                sched.step()
            del prebuilt_batches

            mdl.eval()
            alpha_f = float(mdl.alpha.item())
            with torch.no_grad():
                for _, s0, s1 in va_charts:
                    t_base_c = torch.from_numpy(
                        cand_all_fold[s0:s1, :, 0][None, :, :]
                    ).to(target_device)
                    t_cand_c = torch.from_numpy(
                        ((cand_all_fold[s0:s1, :, 1:] - mu_xf) / sd_xf)[None, :, :, :]
                    ).to(target_device)
                    t_step_c = torch.from_numpy(
                        ((step_ctx[s0:s1] - mu_sc) / sd_sc)[None, :, :]
                    ).to(target_device)
                    t_valid_c = (
                        torch.from_numpy(cand_valid_all[s0:s1][None, :, :]).to(
                            target_device
                        )
                        if cand_valid_all is not None
                        else None
                    )
                    delta_va = (
                        mdl.residual_delta(
                            t_base_c,
                            t_cand_c,
                            t_step_c,
                            cand_valid_mask=t_valid_c,
                        )[0]
                        .cpu()
                        .numpy()
                        .astype(np.float32)
                    )
                    lp_t = torch.from_numpy((base_lp_all[s0:s1] * alpha_f).copy())
                    lp_t.scatter_add_(
                        1, torch.from_numpy(top_idx[s0:s1]), torch.from_numpy(delta_va)
                    )
                    out_lp_all[s0:s1] = lp_t.numpy()

    assert out_lp_all.shape[0] == n_tot
    return out_lp_all


def blend_oof_cand_heads_slsqp(
    head_logits_list: Sequence[np.ndarray],
    gt_arrows: np.ndarray,
    fold_of_step: np.ndarray,
    eff_folds: int,
) -> np.ndarray:
    """Blend multiple OOF candidate head logit arrays via strictly fold-local SLSQP."""
    if len(head_logits_list) == 1:
        return head_logits_list[0]
    n_tot = int(gt_arrows.shape[0])
    n_heads = len(head_logits_list)
    row_idx = np.arange(n_tot)
    gt_probs_mat = np.empty((n_tot, n_heads), dtype=np.float32)
    for h_i, lp in enumerate(head_logits_list):
        lp_max = lp.max(axis=-1, keepdims=True)
        lse = lp_max[:, 0] + np.log(np.maximum(np.exp(lp - lp_max).sum(axis=-1), 1e-12))
        gt_probs_mat[:, h_i] = np.exp(lp[row_idx, gt_arrows] - lse)

    out_lp_all = np.empty_like(head_logits_list[0])
    for fold_idx in range(eff_folds):
        tr_m = fold_of_step != fold_idx
        va_m = fold_of_step == fold_idx
        if not np.any(va_m):
            continue
        if np.any(tr_m):
            w_fold = router_features.fit_fold_slsqp_weights(gt_probs_mat[tr_m])
        else:
            w_fold = np.full((n_heads,), 1.0 / float(n_heads), dtype=np.float32)
        p_mix = np.zeros(
            (int(np.count_nonzero(va_m)), constants.N_ARROW_CLASSES), dtype=np.float32
        )
        for h_i, lp in enumerate(head_logits_list):
            w_h = float(w_fold[h_i])
            if w_h > 0.0:
                p_mix += w_h * common.logits_to_probs(lp[va_m])
        out_lp_all[va_m] = np.log(np.clip(p_mix, 1e-12, 1.0)).astype(np.float32)
    return out_lp_all


__all__ = [
    "SeqCandResidualNet",
    "score_cand_seq_neural_oof",
    "blend_oof_cand_heads_slsqp",
]
