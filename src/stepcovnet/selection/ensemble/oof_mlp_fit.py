"""Residual MLP fitting, inner CV scale selection, and hybrid gate fitting."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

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

from stepcovnet.selection import (
    datasets,
)
from stepcovnet.selection.ensemble import common, router_features


def fit_residual_mlp_module(
    x_tr_np: np.ndarray,
    w_lin: np.ndarray,
    b_lin: np.ndarray,
    *,
    y_tr_np: np.ndarray | None = None,
    logp_tr_np: np.ndarray | None = None,
    targets_np: np.ndarray | None = None,
    hidden_dim: int = 32,
    dropout: float = 0.25,
    l2_reg: float = 0.01,
    epochs: int = 60,
    seed: int = 42,
) -> router_features.ResidualMlpMetaRouter:
    """Fit regularized zero-init residual 2-layer MLP on top of ``(w_lin, b_lin)``."""
    x_tr = torch.from_numpy(np.asarray(x_tr_np, dtype=np.float32))
    is_logp = logp_tr_np is not None
    y_t = (
        torch.from_numpy(np.asarray(y_tr_np, dtype=np.float32)).clamp(min=1e-12)
        if y_tr_np is not None
        else None
    )
    lt = (
        torch.from_numpy(np.asarray(logp_tr_np, dtype=np.float32))
        if logp_tr_np is not None
        else None
    )
    yt = (
        torch.from_numpy(np.asarray(targets_np, dtype=np.int64))
        if targets_np is not None
        else None
    )

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        mlp = router_features.ResidualMlpMetaRouter(
            w_lin, b_lin, hidden_dim=hidden_dim, dropout=dropout
        )
        with torch.no_grad():
            lin_logits = mlp.linear_logits(x_tr)
        mlp.train()
        opt = torch.optim.AdamW(mlp.parameters(), lr=0.02, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, int(epochs)), eta_min=1e-3
        )
        eff_l2 = max(1e-4, float(l2_reg))
        for _ in range(max(1, int(epochs))):
            opt.zero_grad()
            gate = torch.softmax(lin_logits + mlp.residual_logits(x_tr), dim=-1)
            if is_logp:
                assert lt is not None and yt is not None
                mixed_logits = torch.einsum("nk,nkc->nc", gate, lt)
                nll = torch.nn.functional.cross_entropy(mixed_logits, yt)
            else:
                assert y_t is not None
                mix = torch.sum(gate * y_t, dim=-1).clamp(min=1e-12)
                nll = -torch.log(mix).mean()
            reg = eff_l2 * (mlp.fc1.weight.pow(2).mean() + mlp.fc2.weight.pow(2).mean())
            loss = nll + reg
            loss.backward()
            opt.step()
            sched.step()
    mlp.eval()
    return mlp


def select_mlp_residual_scale_inner_cv(
    *,
    ref_charts: Sequence[datasets.SelectionChart],
    per_chart_model_logits: Sequence[Sequence[np.ndarray]],
    chart_uncal_probs: Sequence[Sequence[np.ndarray]],
    chart_feats: Sequence[np.ndarray],
    tr_idx: Sequence[int],
    prior_bias: torch.Tensor,
    l2_reg: float,
    use_sum_l2: bool,
    blend_mode: str,
    temp_scale: bool,
    mlp_hidden_dim: int,
    mlp_dropout: float,
    seed: int = 42,
    bias_l2_reg: float = 0.0,
) -> float:
    """Select residual MLP scale in ``(0.0, 0.25, 0.5, 1.0)`` by inner song CV."""
    tr_songs = sorted({ref_charts[i].song_key for i in tr_idx})
    if len(tr_songs) < 2:
        return 1.0

    in_folds = min(3, len(tr_songs))
    song_to_fold = {sk: idx % in_folds for idx, sk in enumerate(tr_songs)}
    n_models = int(prior_bias.shape[0])
    oof_lin: list[torch.Tensor] = []
    oof_res: list[torch.Tensor] = []
    oof_y_prob: list[np.ndarray] = []
    oof_logp: list[np.ndarray] = []
    oof_targets: list[np.ndarray] = []

    for in_f in range(in_folds):
        in_tr = [i for i in tr_idx if song_to_fold[ref_charts[i].song_key] != in_f]
        in_va = [i for i in tr_idx if song_to_fold[ref_charts[i].song_key] == in_f]
        if not in_tr or not in_va:
            continue
        in_temps = (
            fit_fold_temperatures(ref_charts, per_chart_model_logits, in_tr, n_models)
            if (blend_mode == "logits" or temp_scale)
            else [1.0] * n_models
        )
        x_in = np.concatenate([chart_feats[i] for i in in_tr], axis=0)
        mean_in = x_in.mean(axis=0, keepdims=True)
        std_in = np.maximum(x_in.std(axis=0, keepdims=True), 1e-6)
        x_in_s = (x_in - mean_in) / std_in

        if blend_mode == "logits":
            in_logp = collect_fold_logp_inputs(per_chart_model_logits, in_tr, in_temps)
            in_tgt = np.concatenate([ref_charts[i].arrow_codes for i in in_tr], axis=0)
            w_in, b_in = router_features.fit_fold_logp_linear_meta_router(
                x_in_s, in_logp, in_tgt, prior_bias, l2_reg, bias_l2_reg=bias_l2_reg
            )
            mlp_in = fit_residual_mlp_module(
                x_in_s,
                w_in,
                b_in,
                logp_tr_np=in_logp,
                targets_np=in_tgt,
                hidden_dim=mlp_hidden_dim,
                dropout=mlp_dropout,
                l2_reg=l2_reg,
                epochs=45,
                seed=seed + in_f,
            )
            oof_logp.append(
                collect_fold_logp_inputs(per_chart_model_logits, in_va, in_temps)
            )
            oof_targets.append(
                np.concatenate([ref_charts[i].arrow_codes for i in in_va], axis=0)
            )
        else:
            in_yp = collect_fold_prob_targets(
                ref_charts,
                per_chart_model_logits,
                chart_uncal_probs,
                in_tr,
                in_temps if temp_scale else None,
            )
            w_in, b_in = router_features.fit_fold_linear_meta_router(
                x_in_s,
                in_yp,
                prior_bias,
                l2_reg,
                use_sum_l2=use_sum_l2,
                bias_l2_reg=bias_l2_reg,
            )
            mlp_in = fit_residual_mlp_module(
                x_in_s,
                w_in,
                b_in,
                y_tr_np=in_yp,
                hidden_dim=mlp_hidden_dim,
                dropout=mlp_dropout,
                l2_reg=l2_reg,
                epochs=45,
                seed=seed + in_f,
            )
            oof_y_prob.append(
                collect_fold_prob_targets(
                    ref_charts,
                    per_chart_model_logits,
                    chart_uncal_probs,
                    in_va,
                    in_temps if temp_scale else None,
                )
            )

        x_va_s = np.concatenate(
            [(chart_feats[i] - mean_in) / std_in for i in in_va], axis=0
        )
        with torch.no_grad():
            xt_va = torch.from_numpy(x_va_s.astype(np.float32))
            oof_lin.append(mlp_in.linear_logits(xt_va))
            oof_res.append(mlp_in.residual_logits(xt_va))

    if not oof_lin:
        return 1.0
    lin_all = torch.cat(oof_lin, dim=0)
    res_all = torch.cat(oof_res, dim=0)
    best_scale = 0.0
    best_nll = float("inf")
    with torch.no_grad():
        if blend_mode == "logits":
            lt_all = torch.from_numpy(np.concatenate(oof_logp, axis=0))
            yt_all = torch.from_numpy(np.concatenate(oof_targets, axis=0)).to(
                torch.long
            )
            for s in common.MLP_RESIDUAL_SCALES:
                gate = torch.softmax(lin_all + float(s) * res_all, dim=-1)
                mixed = torch.einsum("nk,nkc->nc", gate, lt_all)
                nll = float(torch.nn.functional.cross_entropy(mixed, yt_all).item())
                if nll < best_nll - 1e-9:
                    best_nll = nll
                    best_scale = float(s)
        else:
            yp_all = torch.from_numpy(np.concatenate(oof_y_prob, axis=0)).clamp(
                min=1e-12
            )
            for s in common.MLP_RESIDUAL_SCALES:
                gate = torch.softmax(lin_all + float(s) * res_all, dim=-1)
                mix = torch.sum(gate * yp_all, dim=-1).clamp(min=1e-12)
                nll = float((-torch.log(mix).mean()).item())
                if nll < best_nll - 1e-9:
                    best_nll = nll
                    best_scale = float(s)
    return best_scale


def fit_fold_temperatures(
    ref_charts: Sequence[datasets.SelectionChart],
    per_chart_model_logits: Sequence[Sequence[np.ndarray]],
    tr_idx: Sequence[int],
    n_models: int,
) -> list[float]:
    """Fit per-model scalar temperatures strictly on ``tr_idx`` steps."""
    tr_targets = np.concatenate([ref_charts[i].arrow_codes for i in tr_idx], axis=0)
    return [
        common.fit_temperature_scalar(
            np.concatenate([per_chart_model_logits[i][m_i] for i in tr_idx], axis=0),
            tr_targets,
        )
        for m_i in range(n_models)
    ]


def collect_fold_prob_targets(
    ref_charts: Sequence[datasets.SelectionChart],
    per_chart_model_logits: Sequence[Sequence[np.ndarray]],
    chart_uncal_probs: Sequence[Sequence[np.ndarray]],
    tr_idx: Sequence[int],
    temps: Sequence[float] | None,
) -> np.ndarray:
    """Collect target-class model probabilities ``(N_tr, M)`` across ``tr_idx``."""
    rows: list[np.ndarray] = []
    for i in tr_idx:
        step_idx = np.arange(ref_charts[i].n_steps, dtype=np.int64)
        codes = ref_charts[i].arrow_codes
        p_chart = (
            [
                common.logits_to_probs(per_chart_model_logits[i][m_i] / temps[m_i])
                for m_i in range(len(temps))
            ]
            if temps is not None
            else chart_uncal_probs[i]
        )
        rows.append(
            np.stack([p[step_idx, codes] for p in p_chart], axis=-1).astype(np.float32)
        )
    return np.concatenate(rows, axis=0)


def collect_fold_logp_inputs(
    per_chart_model_logits: Sequence[Sequence[np.ndarray]],
    tr_idx: Sequence[int],
    temps: Sequence[float],
) -> np.ndarray:
    """Collect temperature-scaled log-probs ``(N_tr, M, 256)`` across ``tr_idx``."""
    return np.concatenate(
        [
            np.stack(
                [
                    common.logits_to_log_probs(
                        per_chart_model_logits[i][m_i] / temps[m_i]
                    )
                    for m_i in range(len(temps))
                ],
                axis=1,
            )
            for i in tr_idx
        ],
        axis=0,
    )


def fit_hybrid_alpha_t(
    p_prob_tr: np.ndarray,
    p_logp_tr: np.ndarray,
    y_tr: np.ndarray,
) -> tuple[float, float]:
    """Grid-search ``(alpha_logp in [0, 1], T_ens in [0.85, 1.15])`` on NLL."""
    lp1 = torch.from_numpy(np.log(np.clip(p_prob_tr, 1e-12, 1.0)).astype(np.float32))
    lp2 = torch.from_numpy(np.log(np.clip(p_logp_tr, 1e-12, 1.0)).astype(np.float32))
    yt = torch.from_numpy(y_tr.astype(np.int64))
    best_nll = float("inf")
    best_a, best_t = 0.0, 1.0
    with torch.no_grad():
        for a in np.linspace(0.0, 1.0, 11):
            a_f = float(a)
            mix_lp = lp1 if a_f == 0.0 else (1.0 - a_f) * lp1 + a_f * lp2
            for t in np.linspace(0.86, 1.14, 15):
                t_f = float(t)
                nll = float(torch.nn.functional.cross_entropy(mix_lp / t_f, yt).item())
                if nll < best_nll:
                    best_nll = nll
                    best_a, best_t = a_f, t_f
        fine_a = np.clip(np.linspace(best_a - 0.1, best_a + 0.1, 9), 0.0, 1.0)
        fine_t = np.clip(np.linspace(best_t - 0.02, best_t + 0.02, 9), 0.85, 1.15)
        for a in fine_a:
            a_f = float(a)
            mix_lp = lp1 if a_f == 0.0 else (1.0 - a_f) * lp1 + a_f * lp2
            for t in fine_t:
                t_f = float(t)
                nll = float(torch.nn.functional.cross_entropy(mix_lp / t_f, yt).item())
                if nll < best_nll:
                    best_nll = nll
                    best_a, best_t = a_f, t_f
    return best_a, best_t


def fit_fold_gate_model(
    *,
    ref_charts: Sequence[datasets.SelectionChart],
    per_chart_model_logits: Sequence[Sequence[np.ndarray]],
    chart_uncal_probs: Sequence[Sequence[np.ndarray]],
    chart_feats: Sequence[np.ndarray],
    tr_idx: Sequence[int],
    x_tr_scaled: np.ndarray,
    prior_bias: torch.Tensor,
    l2_reg: float,
    use_sum_l2: bool,
    blend_mode: str,
    temp_scale: bool,
    temps: Sequence[float],
    use_mlp: bool = False,
    mlp_hidden_dim: int = 32,
    mlp_dropout: float = 0.25,
    mlp_residual_scale: float | None = None,
    seed: int = 42,
    note_kind: bool = False,
    tr_targets: np.ndarray | None = None,
    y_tr_prob: np.ndarray | None = None,
    tr_logp: np.ndarray | None = None,
    bias_l2_reg: float = 0.0,
) -> router_features.FoldGateModel:
    """Fit one fold's linear or zero-init residual-MLP meta-router gate."""
    theta_nk: np.ndarray | None = None
    nk_bias: np.ndarray | None = None
    if blend_mode == "logits":
        logp_arr = (
            collect_fold_logp_inputs(per_chart_model_logits, tr_idx, temps)
            if tr_logp is None
            else tr_logp
        )
        tgt_arr = (
            np.concatenate([ref_charts[i].arrow_codes for i in tr_idx], axis=0)
            if tr_targets is None
            else tr_targets
        )
        if note_kind:
            w_np, b_np, theta_nk, nk_bias = (
                router_features.fit_fold_logp_note_kind_meta_router(
                    x_tr_scaled,
                    logp_arr,
                    tgt_arr,
                    prior_bias,
                    l2_reg,
                    bias_l2_reg=bias_l2_reg,
                )
            )
        else:
            w_np, b_np = router_features.fit_fold_logp_linear_meta_router(
                x_tr_scaled,
                logp_arr,
                tgt_arr,
                prior_bias,
                l2_reg,
                bias_l2_reg=bias_l2_reg,
            )
        y_arr: np.ndarray | None = None
    else:
        y_arr = (
            collect_fold_prob_targets(
                ref_charts,
                per_chart_model_logits,
                chart_uncal_probs,
                tr_idx,
                temps if temp_scale else None,
            )
            if y_tr_prob is None
            else y_tr_prob
        )
        if note_kind:
            _, y_kind_arr, kind_mass_arr = (
                router_features.collect_fold_note_kind_prob_stats(
                    ref_charts,
                    per_chart_model_logits,
                    chart_uncal_probs,
                    tr_idx,
                    temps if temp_scale else None,
                )
            )
            w_np, b_np, theta_nk = router_features.fit_fold_prob_note_kind_meta_router(
                x_tr_scaled,
                y_arr,
                y_kind_arr,
                kind_mass_arr,
                prior_bias,
                l2_reg,
                use_sum_l2=use_sum_l2,
                bias_l2_reg=bias_l2_reg,
            )
        else:
            w_np, b_np = router_features.fit_fold_linear_meta_router(
                x_tr_scaled,
                y_arr,
                prior_bias,
                l2_reg,
                use_sum_l2=use_sum_l2,
                bias_l2_reg=bias_l2_reg,
            )
        logp_arr = None
        tgt_arr = None

    if not use_mlp:
        return router_features.FoldGateModel(
            w=w_np,
            b=b_np,
            mlp=None,
            residual_scale=0.0,
            theta_nk=theta_nk,
            nk_bias=nk_bias,
        )

    res_scale = (
        float(mlp_residual_scale)
        if mlp_residual_scale is not None
        else select_mlp_residual_scale_inner_cv(
            ref_charts=ref_charts,
            per_chart_model_logits=per_chart_model_logits,
            chart_uncal_probs=chart_uncal_probs,
            chart_feats=chart_feats,
            tr_idx=tr_idx,
            prior_bias=prior_bias,
            l2_reg=l2_reg,
            use_sum_l2=use_sum_l2,
            blend_mode=blend_mode,
            temp_scale=temp_scale,
            mlp_hidden_dim=mlp_hidden_dim,
            mlp_dropout=mlp_dropout,
            seed=seed,
            bias_l2_reg=bias_l2_reg,
        )
    )
    if res_scale == 0.0:
        return router_features.FoldGateModel(
            w=w_np,
            b=b_np,
            mlp=None,
            residual_scale=0.0,
            theta_nk=theta_nk,
            nk_bias=nk_bias,
        )

    mlp = fit_residual_mlp_module(
        x_tr_scaled,
        w_np,
        b_np,
        y_tr_np=y_arr,
        logp_tr_np=logp_arr,
        targets_np=tgt_arr,
        hidden_dim=mlp_hidden_dim,
        dropout=mlp_dropout,
        l2_reg=l2_reg,
        epochs=60,
        seed=seed,
    )
    return router_features.FoldGateModel(
        w=w_np,
        b=b_np,
        mlp=mlp,
        residual_scale=res_scale,
        theta_nk=theta_nk,
        nk_bias=nk_bias,
    )


__all__ = [
    "fit_residual_mlp_module",
    "select_mlp_residual_scale_inner_cv",
    "fit_fold_temperatures",
    "collect_fold_prob_targets",
    "collect_fold_logp_inputs",
    "fit_hybrid_alpha_t",
    "fit_fold_gate_model",
]
