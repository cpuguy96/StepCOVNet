"""Meta-router tabular features, SLSQP/linear/MLP gates, and per-chart gate blending."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence

import numpy as np
import torch
from torch import nn

try:
    from scipy import optimize as scipy_optimize
except ImportError:  # pragma: no cover - optional dependency guard
    scipy_optimize = None  # type: ignore[assignment]
from stepcovnet.stacking.ensemble import common
from stepcovnet.stage2 import config, constants, datasets, hold_state


def build_rich_meta_router_cols(
    chart: datasets.SelectionChart,
    per_model_probs: Sequence[np.ndarray],
    dataset_config: config.SelectionDatasetConfig | None = None,
    *,
    rich_router_feature_version: int = 1,
) -> list[np.ndarray]:
    """Build causal Klein-4 invariant rich step features for the OOF meta-router."""
    ver = int(rich_router_feature_version)
    if ver not in (1, 2):
        raise ValueError(
            f"rich_router_feature_version must be 1 or 2, got {rich_router_feature_version}"
        )
    n = chart.n_steps
    n_models = max(1, len(per_model_probs))
    cols: list[np.ndarray] = []
    inv_log_c = 1.0 / math.log(float(constants.N_ARROW_CLASSES))
    argmaxes: list[np.ndarray] = []

    for probs in per_model_probs:
        p = np.clip(probs, 1e-9, 1.0)
        ent = (-np.sum(p * np.log(p), axis=-1) * inv_log_c).astype(np.float32)
        part2 = np.partition(probs, -2, axis=-1)[:, -2:]
        top1_p = part2[:, 1].astype(np.float32)
        top2_p = part2[:, 0].astype(np.float32)
        margin = (top1_p - top2_p).astype(np.float32)
        cols.extend([top1_p, top2_p, margin, ent])
        for kind_i in range(constants.N_NOTE_KINDS):
            cols.append(
                probs[:, constants.NOTE_KIND_CLASS_INDICES[kind_i]]
                .sum(axis=-1)
                .astype(np.float32)
            )
        argmaxes.append(probs.argmax(axis=-1))

    am_stack = np.stack(argmaxes, axis=-1)
    am_sorted = np.sort(am_stack, axis=-1)
    n_unique = (1 + np.sum(am_sorted[:, 1:] != am_sorted[:, :-1], axis=-1)).astype(
        np.float32
    ) / float(n_models)
    cols.append(n_unique)
    for k in range(len(per_model_probs)):
        agree = (am_stack == am_stack[:, k : k + 1]).sum(axis=-1).astype(
            np.float32
        ) / float(n_models)
        cols.append(agree)
    for i in range(len(per_model_probs)):
        pi = np.clip(per_model_probs[i], 1e-7, 1.0)
        ni = np.linalg.norm(pi, axis=-1) + 1e-9
        for j in range(i + 1, len(per_model_probs)):
            pj = np.clip(per_model_probs[j], 1e-7, 1.0)
            nj = np.linalg.norm(pj, axis=-1) + 1e-9
            cos_ij = (np.sum(pi * pj, axis=-1) / (ni * nj)).astype(np.float32)
            kl_ij = 0.5 * (
                np.sum(pi * (np.log(pi) - np.log(pj)), axis=-1)
                + np.sum(pj * (np.log(pj) - np.log(pi)), axis=-1)
            )
            cols.extend([cos_ij, np.clip(kl_ij, 0.0, 10.0).astype(np.float32)])

    hs = chart.hold_states.astype(np.float32)
    n_held = (hs > 0).sum(axis=-1).astype(np.float32) / 4.0
    any_held = (n_held > 0).astype(np.float32)
    pr = (
        chart.panel_recency
        if chart.panel_recency is not None
        else hold_state.compute_causal_panel_recency(chart.arrow_codes, chart.beats)
    ).astype(np.float32)
    cols.extend(
        [
            chart.delta_beat_prev.astype(np.float32),
            chart.delta_beat_next.astype(np.float32),
            chart.beat_phase.astype(np.float32),
            np.full((n,), min(float(chart.meter), 30.0) / 30.0, dtype=np.float32),
            np.full((n,), min(float(chart.bpm), 400.0) / 400.0, dtype=np.float32),
            np.full((n,), min(float(chart.density), 8.0) / 8.0, dtype=np.float32),
            n_held,
            any_held,
            pr.min(axis=-1),
            pr.max(axis=-1),
            pr.mean(axis=-1),
            pr.std(axis=-1),
        ]
    )

    eff_ds = (
        dataset_config
        if dataset_config is not None
        else config.SelectionDatasetConfig(training_index_path="")
    )
    eff_radius = int(eff_ds.audio_radius)
    accent = chart.get_mert_accent_features(radius=eff_radius)
    for col_i in range(accent.shape[1]):
        cols.append(accent[:, col_i].astype(np.float32))

    v2_ds = dataclasses.replace(
        eff_ds, use_motif_input=True, motif_version=max(2, int(eff_ds.motif_version))
    )
    aux_m0 = datasets.build_aux_features(chart, v2_ds, mirror_mode=0)
    msl = v2_ds.motif_slice
    assert msl is not None
    mf = aux_m0[:, msl[0] : msl[1]]
    cols.extend(
        [
            mf[:, 0],
            mf[:, 1],
            mf[:, 2],
            mf[:, 35:39].max(axis=-1),
            mf[:, 39],
            mf[:, 42],
            mf[:, 43],
            mf[:, 45],
            mf[:, 46],
            mf[:, 47],
            mf[:, 80:84].sum(axis=-1),
        ]
    )

    susnext = chart.get_sustain_to_next_features(radius=eff_radius)
    for col_i in range(susnext.shape[1]):
        cols.append(susnext[:, col_i].astype(np.float32))

    v3_ds = dataclasses.replace(
        eff_ds, use_motif_input=True, motif_version=max(3, int(eff_ds.motif_version))
    )
    cand_feats, _, cand_valid = chart.get_motif_v3_candidates(v3_ds, mirror_mode=0)
    k_tot = max(1, int(cand_valid.shape[1]))
    valid_cnt = cand_valid.sum(axis=1).astype(np.float32)
    sims = np.where(cand_valid, cand_feats[:, :, 1], 0.0)
    cols.extend(
        [
            (valid_cnt / float(k_tot)).astype(np.float32),
            sims.max(axis=1).astype(np.float32),
            (sims.sum(axis=1) / np.maximum(1.0, valid_cnt)).astype(np.float32),
        ]
    )

    step_pos = np.arange(n, dtype=np.float32)
    if ver >= 2:
        fs = (
            chart.foot_stance
            if chart.foot_stance is not None
            else hold_state.compute_causal_foot_stance(
                chart.arrow_codes, chart.beats, chart.times_sec
            )
        ).astype(np.float32)
        fs_has_last = (fs[:, 0] + fs[:, 1]).astype(np.float32)
        fs_k4_stats = (fs[:, 11:15].sum(axis=-1) / 2.0).astype(np.float32)
    else:
        fs = hold_state.compute_causal_foot_stance(
            chart.arrow_codes, chart.beats
        ).astype(np.float32)
        fs_has_last = (fs[:, 8] + fs[:, 9]).astype(np.float32)
        fs_k4_stats = (fs[:, 10:14].sum(axis=-1) / 2.0).astype(np.float32)
    cols.extend(
        [
            fs_has_last,
            fs_k4_stats,
            (step_pos / max(1.0, float(n - 1))).astype(np.float32),
            (step_pos == 0.0).astype(np.float32),
        ]
    )
    return cols


def build_meta_router_features(
    chart: datasets.SelectionChart,
    per_model_probs: Sequence[np.ndarray],
    *,
    rich_features: bool = False,
    dataset_config: config.SelectionDatasetConfig | None = None,
    rich_router_feature_version: int = 1,
) -> np.ndarray:
    """Build label-free per-step rhythm and per-model uncertainty features."""
    if rich_features:
        cols = build_rich_meta_router_cols(
            chart,
            per_model_probs,
            dataset_config=dataset_config,
            rich_router_feature_version=rich_router_feature_version,
        )
        return np.stack(cols, axis=-1).astype(np.float32, copy=False)

    n = chart.n_steps
    phase_rad = 2.0 * math.pi * chart.beat_phase.astype(np.float32)
    cols = [
        np.log1p(np.maximum(0.0, chart.delta_beat_prev)).astype(np.float32),
        np.log1p(np.maximum(0.0, chart.delta_beat_next)).astype(np.float32),
        np.sin(phase_rad),
        np.cos(phase_rad),
        np.full((n,), min(float(chart.meter), 30.0) / 30.0, dtype=np.float32),
        np.full((n,), min(float(chart.bpm), 400.0) / 400.0, dtype=np.float32),
        np.full((n,), min(float(chart.density), 8.0) / 8.0, dtype=np.float32),
    ]
    inv_log_c = 1.0 / math.log(float(constants.N_ARROW_CLASSES))
    for probs in per_model_probs:
        p = np.clip(probs, 1e-12, 1.0)
        cols.append(np.max(p, axis=-1).astype(np.float32))
        ent = (-np.sum(p * np.log(p), axis=-1) * inv_log_c).astype(np.float32)
        cols.append(ent)
    return np.stack(cols, axis=-1).astype(np.float32, copy=False)


def fit_fold_slsqp_weights(y_prob_tr: np.ndarray) -> np.ndarray:
    """Fit non-negative simplex weights minimizing target NLL on ``y_prob_tr``."""
    m_cnt = int(y_prob_tr.shape[1])
    if m_cnt <= 1:
        return np.ones((max(1, m_cnt),), dtype=np.float32)
    yp = np.asarray(y_prob_tr, dtype=np.float64)
    x0 = np.full(m_cnt, 1.0 / float(m_cnt), dtype=np.float64)
    if scipy_optimize is not None:

        def _obj(w_vec: np.ndarray) -> tuple[float, np.ndarray]:
            mix = np.clip(yp @ w_vec, 1e-12, None)
            loss = float(-np.log(mix).mean())
            grad = -(yp / mix[:, None]).mean(axis=0)
            return loss, grad

        res = scipy_optimize.minimize(
            _obj,
            x0,
            jac=True,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * m_cnt,
            constraints=[{"type": "eq", "fun": lambda w: float(w.sum() - 1.0)}],
            options={"maxiter": 200, "ftol": 1e-9},
        )
        w_out = np.maximum(np.asarray(res.x, dtype=np.float64), 0.0)
        tot = float(w_out.sum())
        if tot > 1e-12 and np.all(np.isfinite(w_out)):
            return (w_out / tot).astype(np.float32)

    yp_t = torch.from_numpy(np.clip(yp, 1e-12, 1.0).astype(np.float32))
    z = torch.zeros((m_cnt,), dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([z], lr=1.0, max_iter=60, line_search_fn="strong_wolfe")

    def _clos() -> torch.Tensor:
        opt.zero_grad()
        w_s = torch.softmax(z, dim=-1)
        mix = torch.matmul(yp_t, w_s).clamp(min=1e-12)
        loss = -torch.log(mix).mean()
        loss.backward()
        return loss

    opt.step(_clos)
    with torch.no_grad():
        return torch.softmax(z, dim=-1).numpy().astype(np.float32)


def fit_fold_linear_meta_router(
    x_tr_np: np.ndarray,
    y_tr_np: np.ndarray,
    prior_bias: torch.Tensor,
    l2_reg: float,
    *,
    use_sum_l2: bool = False,
    bias_l2_reg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit one fold's L-BFGS softmax linear meta-router on standardized features."""
    x_tr = torch.from_numpy(x_tr_np)
    y_tr = torch.from_numpy(y_tr_np).clamp(min=1e-12)
    n_models = int(y_tr.shape[1])
    w = torch.zeros((x_tr.shape[1], n_models), dtype=torch.float32, requires_grad=True)
    prior_anchor = prior_bias.detach()
    b = prior_anchor.clone().requires_grad_(True)
    opt = torch.optim.LBFGS(
        [w, b], lr=1.0, max_iter=80 if use_sum_l2 else 40, line_search_fn="strong_wolfe"
    )
    l2_val = float(l2_reg)

    def _closure() -> torch.Tensor:
        opt.zero_grad()
        gate = torch.softmax(x_tr @ w + b, dim=-1)
        mix = torch.sum(gate * y_tr, dim=-1).clamp(min=1e-12)
        nll = -torch.log(mix).mean()
        reg_term = torch.sum(w * w) if use_sum_l2 else torch.mean(w * w)
        loss = (
            nll
            + l2_val * reg_term
            + common.bias_anchor_penalty(b, prior_anchor, bias_l2_reg)
        )
        loss.backward()
        return loss

    opt.step(_closure)
    return w.detach().numpy(), b.detach().numpy()


def fit_fold_logp_linear_meta_router(
    x_tr_np: np.ndarray,
    logp_tr_np: np.ndarray,
    targets_np: np.ndarray,
    prior_bias: torch.Tensor,
    l2_reg: float,
    *,
    bias_l2_reg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit one fold's L-BFGS softmax linear gate blending per-model log-probs."""
    x_tr = torch.from_numpy(x_tr_np)
    lt = torch.from_numpy(logp_tr_np)
    yt = torch.from_numpy(targets_np).to(torch.long)
    n_models = int(lt.shape[1])
    w = torch.zeros((x_tr.shape[1], n_models), dtype=torch.float32, requires_grad=True)
    prior_anchor = prior_bias.detach()
    b = prior_anchor.clone().requires_grad_(True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=80, line_search_fn="strong_wolfe")
    l2_val = float(l2_reg)

    def _closure() -> torch.Tensor:
        opt.zero_grad()
        gate = torch.softmax(x_tr @ w + b, dim=-1)
        mixed_logits = torch.einsum("nk,nkc->nc", gate, lt)
        nll = torch.nn.functional.cross_entropy(mixed_logits, yt)
        loss = (
            nll
            + l2_val * torch.sum(w * w)
            + common.bias_anchor_penalty(b, prior_anchor, bias_l2_reg)
        )
        loss.backward()
        return loss

    opt.step(_closure)
    return w.detach().numpy(), b.detach().numpy()


class ResidualMlpMetaRouter(nn.Module):
    """Zero-init 2-layer residual MLP added onto a linear meta-router head."""

    def __init__(
        self,
        w_lin: np.ndarray,
        b_lin: np.ndarray,
        hidden_dim: int = 32,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        in_dim, n_models = int(w_lin.shape[0]), int(w_lin.shape[1])
        h_dim = max(4, int(hidden_dim))
        self.register_buffer("w_lin", torch.from_numpy(w_lin.astype(np.float32)))
        self.register_buffer("b_lin", torch.from_numpy(b_lin.astype(np.float32)))
        self.fc1 = nn.Linear(in_dim, h_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(float(max(0.0, min(0.9, dropout))))
        self.fc2 = nn.Linear(h_dim, n_models)
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def linear_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Compute convex linear gate logits ``x @ W + b``."""
        w_buf = self.w_lin
        b_buf = self.b_lin
        assert isinstance(w_buf, torch.Tensor) and isinstance(b_buf, torch.Tensor)
        return x @ w_buf + b_buf

    def residual_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Compute residual MLP logits ``W2(Dropout(GELU(W1 * x + b1)))``."""
        return self.fc2(self.drop(self.act(self.fc1(x))))

    def forward(self, x: torch.Tensor, residual_scale: float = 1.0) -> torch.Tensor:
        """Compute gate logits ``W * x + b + residual_scale * MLP(x)``."""
        lin = self.linear_logits(x)
        if residual_scale == 0.0:
            return lin
        return lin + float(residual_scale) * self.residual_logits(x)


@dataclasses.dataclass
class FoldGateModel:
    """Linear + optional residual MLP (+ note-kind) meta-router for one fold."""

    w: np.ndarray
    b: np.ndarray
    mlp: ResidualMlpMetaRouter | None = None
    residual_scale: float = 0.0
    theta_nk: np.ndarray | None = None
    nk_bias: np.ndarray | None = None


def predict_gate_weights(
    x_mat: np.ndarray, w_np: np.ndarray, b_np: np.ndarray
) -> np.ndarray:
    """Evaluate per-step softmax gate weights ``softmax(x @ W + b)``."""
    return common.softmax_np(x_mat @ w_np + b_np)


def predict_fold_gate_logits(
    x_mat: np.ndarray, gate_model: FoldGateModel
) -> np.ndarray:
    """Evaluate raw per-step gate logits ``W * x + b (+ s * MLP(x))``."""
    if gate_model.mlp is None or gate_model.residual_scale == 0.0:
        return (x_mat @ gate_model.w + gate_model.b).astype(np.float32)
    gate_model.mlp.eval()
    with torch.no_grad():
        x_t = torch.from_numpy(np.asarray(x_mat, dtype=np.float32))
        return (
            gate_model.mlp(x_t, residual_scale=gate_model.residual_scale)
            .numpy()
            .astype(np.float32)
        )


def predict_fold_gate_weights(
    x_mat: np.ndarray, gate_model: FoldGateModel
) -> np.ndarray:
    """Evaluate per-step softmax gate weights for linear or residual-MLP gate."""
    return common.softmax_np(predict_fold_gate_logits(x_mat, gate_model))


def collect_fold_note_kind_prob_stats(
    ref_charts: Sequence[datasets.SelectionChart],
    per_chart_model_logits: Sequence[Sequence[np.ndarray]],
    chart_uncal_probs: Sequence[Sequence[np.ndarray]],
    tr_idx: Sequence[int],
    temps: Sequence[float] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gather ``(y_prob[N,M], y_kind[N], kind_mass[N,M,5])`` across training charts."""
    y_prob_parts: list[np.ndarray] = []
    y_kind_parts: list[np.ndarray] = []
    kind_mass_parts: list[np.ndarray] = []
    for ci in tr_idx:
        ch = ref_charts[ci]
        n = ch.n_steps
        probs_list = (
            [
                common.logits_to_probs(logits / t_val)
                for logits, t_val in zip(per_chart_model_logits[ci], temps, strict=True)
            ]
            if temps is not None
            else chart_uncal_probs[ci]
        )
        m_cnt = len(probs_list)
        y_cls = ch.arrow_codes
        y_kind = constants.ARROW_TO_NOTE_KIND[y_cls]
        y_prob_c = np.empty((n, m_cnt), dtype=np.float32)
        kind_mass_c = np.empty((n, m_cnt, constants.N_NOTE_KINDS), dtype=np.float32)
        step_idx = np.arange(n)
        for m_i, p_m in enumerate(probs_list):
            y_prob_c[:, m_i] = p_m[step_idx, y_cls]
            for k_i, cls_tup in enumerate(constants.NOTE_KIND_CLASS_INDICES):
                kind_mass_c[:, m_i, k_i] = p_m[:, cls_tup].sum(axis=-1)
        y_prob_parts.append(y_prob_c)
        y_kind_parts.append(y_kind.astype(np.int64))
        kind_mass_parts.append(kind_mass_c)
    return (
        np.concatenate(y_prob_parts, axis=0),
        np.concatenate(y_kind_parts, axis=0),
        np.concatenate(kind_mass_parts, axis=0),
    )


def fit_fold_prob_note_kind_meta_router(
    x_tr_np: np.ndarray,
    y_tr_np: np.ndarray,
    y_kind_np: np.ndarray,
    kind_mass_np: np.ndarray,
    prior_bias: torch.Tensor,
    l2_reg: float,
    *,
    use_sum_l2: bool = False,
    bias_l2_reg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit 5-way soft Note-Kind-Factored prob-mixture softmax gate via L-BFGS."""
    _ = y_kind_np
    x_tr = torch.from_numpy(x_tr_np)
    y_tr = torch.from_numpy(y_tr_np).clamp(min=1e-12)
    q_nk = torch.from_numpy(kind_mass_np.mean(axis=1)).clamp(min=0.0)
    q_nk = q_nk / q_nk.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    n_models = int(y_tr.shape[1])
    w = torch.zeros((x_tr.shape[1], n_models), dtype=torch.float32, requires_grad=True)
    prior_anchor = prior_bias.detach()
    b = prior_anchor.clone().requires_grad_(True)
    theta_nk = torch.zeros(
        (constants.N_NOTE_KINDS, n_models), dtype=torch.float32, requires_grad=True
    )
    opt = torch.optim.LBFGS(
        [w, b, theta_nk], lr=1.0, max_iter=80, line_search_fn="strong_wolfe"
    )
    l2_val = float(l2_reg)

    def _closure() -> torch.Tensor:
        opt.zero_grad()
        gate_km = torch.softmax(
            (x_tr @ w + b).unsqueeze(1) + theta_nk.unsqueeze(0), dim=-1
        )
        gate_t = torch.sum(q_nk.unsqueeze(-1) * gate_km, dim=1)
        mix = torch.sum(gate_t * y_tr, dim=-1).clamp(min=1e-12)
        nll = -torch.log(mix).mean()
        reg_w = torch.sum(w * w) if use_sum_l2 else torch.mean(w * w)
        reg_nk = 0.05 * torch.mean(theta_nk * theta_nk)
        loss = (
            nll
            + l2_val * (reg_w + reg_nk)
            + common.bias_anchor_penalty(b, prior_anchor, bias_l2_reg)
        )
        loss.backward()
        return loss

    opt.step(_closure)
    return w.detach().numpy(), b.detach().numpy(), theta_nk.detach().numpy()


def fit_fold_logp_note_kind_meta_router(
    x_tr_np: np.ndarray,
    logp_tr_np: np.ndarray,
    targets_np: np.ndarray,
    prior_bias: torch.Tensor,
    l2_reg: float,
    *,
    bias_l2_reg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit 5-way Note-Kind-Factored log-prob softmax gate + kind bias via L-BFGS."""
    x_tr = torch.from_numpy(x_tr_np)
    lt = torch.from_numpy(logp_tr_np)
    yt = torch.from_numpy(targets_np).to(torch.long)
    n_rows, n_models = int(lt.shape[0]), int(lt.shape[1])
    w = torch.zeros((x_tr.shape[1], n_models), dtype=torch.float32, requires_grad=True)
    prior_anchor = prior_bias.detach()
    b = prior_anchor.clone().requires_grad_(True)
    theta_nk = torch.zeros(
        (constants.N_NOTE_KINDS, n_models), dtype=torch.float32, requires_grad=True
    )
    nk_bias = torch.zeros(
        (constants.N_NOTE_KINDS,), dtype=torch.float32, requires_grad=True
    )
    kind_cols = [
        torch.tensor(cls_tup, dtype=torch.long)
        for cls_tup in constants.NOTE_KIND_CLASS_INDICES
    ]
    opt = torch.optim.LBFGS(
        [w, b, theta_nk, nk_bias], lr=1.0, max_iter=80, line_search_fn="strong_wolfe"
    )
    l2_val = float(l2_reg)

    def _closure() -> torch.Tensor:
        opt.zero_grad()
        gate_km = torch.softmax(
            (x_tr @ w + b).unsqueeze(1) + theta_nk.unsqueeze(0), dim=-1
        )
        parts: list[tuple[torch.Tensor, torch.Tensor]] = []
        for k_i, cls_idx in enumerate(kind_cols):
            part = torch.bmm(
                gate_km[:, k_i, :].unsqueeze(1), lt[:, :, cls_idx]
            ).squeeze(1)
            parts.append((cls_idx, part + nk_bias[k_i]))
        mixed_logits = lt.new_empty((n_rows, constants.N_ARROW_CLASSES))
        for cls_idx, part in parts:
            mixed_logits[:, cls_idx] = part
        nll = torch.nn.functional.cross_entropy(mixed_logits, yt)
        reg = (
            torch.sum(w * w)
            + 0.1 * torch.mean(theta_nk * theta_nk)
            + 0.05 * torch.mean(nk_bias * nk_bias)
        )
        loss = (
            nll
            + l2_val * reg
            + common.bias_anchor_penalty(b, prior_anchor, bias_l2_reg)
        )
        loss.backward()
        return loss

    opt.step(_closure)
    return (
        w.detach().numpy(),
        b.detach().numpy(),
        theta_nk.detach().numpy(),
        nk_bias.detach().numpy(),
    )


def apply_fold_gate_to_chart(
    x_va: np.ndarray,
    gate_model: FoldGateModel,
    model_logits: Sequence[np.ndarray],
    uncal_probs: Sequence[np.ndarray],
    *,
    blend_mode: str,
    temps: Sequence[float] | None,
) -> np.ndarray:
    """Evaluate ``_FoldGateModel`` (scalar or 5-way note-kind) on one chart."""
    n_models = len(model_logits)
    eff_temps = temps if temps is not None else [1.0] * n_models
    if gate_model.theta_nk is None:
        gate_va = common.resolve_facade_hook(
            "_predict_fold_gate_weights", predict_fold_gate_weights
        )(x_va, gate_model)
        if blend_mode == "logits":
            stacked_l = np.stack(
                [
                    common.logits_to_log_probs(model_logits[m_i] / eff_temps[m_i])
                    for m_i in range(n_models)
                ],
                axis=1,
            )
            return np.sum(gate_va[:, :, np.newaxis] * stacked_l, axis=1).astype(
                np.float32
            )
        va_probs = (
            [
                common.logits_to_probs(model_logits[m_i] / eff_temps[m_i])
                for m_i in range(n_models)
            ]
            if temps is not None
            else uncal_probs
        )
        stacked_p = np.stack(va_probs, axis=1)
        blended_p = np.sum(gate_va[:, :, np.newaxis] * stacked_p, axis=1)
        return np.log(np.clip(blended_p, 1e-12, None)).astype(np.float32)

    base_logits = predict_fold_gate_logits(x_va, gate_model)
    gate_km = common.softmax_np(
        base_logits[:, np.newaxis, :] + gate_model.theta_nk[np.newaxis, :, :]
    )
    if blend_mode == "logits":
        stacked_l = np.stack(
            [
                common.logits_to_log_probs(model_logits[m_i] / eff_temps[m_i])
                for m_i in range(n_models)
            ],
            axis=1,
        )
        out = np.empty((x_va.shape[0], constants.N_ARROW_CLASSES), dtype=np.float32)
        for k_i, cls_tup in enumerate(constants.NOTE_KIND_CLASS_INDICES):
            cls_idx = np.asarray(cls_tup, dtype=np.int64)
            mix_k = np.sum(
                gate_km[:, k_i, :, np.newaxis] * stacked_l[:, :, cls_idx], axis=1
            )
            if gate_model.nk_bias is not None:
                mix_k = mix_k + float(gate_model.nk_bias[k_i])
            out[:, cls_idx] = mix_k
        return out

    va_probs = (
        [
            common.logits_to_probs(model_logits[m_i] / eff_temps[m_i])
            for m_i in range(n_models)
        ]
        if temps is not None
        else uncal_probs
    )
    stacked_p = np.stack(va_probs, axis=1)
    mean_p = np.mean(stacked_p, axis=1)
    q_nk = np.empty((x_va.shape[0], constants.N_NOTE_KINDS), dtype=np.float32)
    for k_i, cls_tup in enumerate(constants.NOTE_KIND_CLASS_INDICES):
        q_nk[:, k_i] = mean_p[:, cls_tup].sum(axis=-1)
    q_nk /= np.maximum(q_nk.sum(axis=-1, keepdims=True), 1e-12)
    gate_va = np.sum(q_nk[:, :, np.newaxis] * gate_km, axis=1)
    blended_p = np.sum(gate_va[:, :, np.newaxis] * stacked_p, axis=1)
    return np.log(np.clip(blended_p, 1e-12, None)).astype(np.float32)


__all__ = [
    "build_rich_meta_router_cols",
    "build_meta_router_features",
    "fit_fold_slsqp_weights",
    "fit_fold_linear_meta_router",
    "fit_fold_logp_linear_meta_router",
    "ResidualMlpMetaRouter",
    "FoldGateModel",
    "predict_gate_weights",
    "predict_fold_gate_logits",
    "predict_fold_gate_weights",
    "collect_fold_note_kind_prob_stats",
    "fit_fold_prob_note_kind_meta_router",
    "fit_fold_logp_note_kind_meta_router",
    "apply_fold_gate_to_chart",
]
