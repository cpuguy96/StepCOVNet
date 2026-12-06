"""HistGradientBoosting candidate stacker OOF fitting and Platt/calibrated head scoring."""

from __future__ import annotations

import contextlib
import gc
import os
from collections.abc import Callable, Sequence
from typing import Any, cast

import numpy as np
import torch

try:
    from scipy import optimize as scipy_optimize
except ImportError:  # pragma: no cover - optional dependency guard
    scipy_optimize = None  # type: ignore[assignment]
try:
    from sklearn import ensemble as _sklearn_ensemble

    HistGradientBoostingRegressor = _sklearn_ensemble.HistGradientBoostingRegressor
except ImportError:  # pragma: no cover - optional dependency guard
    HistGradientBoostingRegressor = None  # type: ignore[assignment,misc]
try:
    import threadpoolctl
except ImportError:  # pragma: no cover - optional dependency guard
    threadpoolctl = None  # type: ignore[assignment]


from stepcovnet.selection.ensemble import cand_features, common


def score_cand_stacker_variant_oof(
    x_cand: np.ndarray,
    top_idx: np.ndarray,
    base_lp_all: np.ndarray,
    gt_k: np.ndarray,
    has_gt: np.ndarray,
    fold_of_step: np.ndarray,
    eff_folds: int,
    *,
    use_mlp: bool,
    seeds: Sequence[int],
    mlp_hidden: int = 32,
    epochs: int = 12,
    use_cosine: bool = False,
    weight_decay: float | None = None,
    fold_x_fn: Callable[[int, np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Train song-grouped OOF Top-K candidate stacker (optionally multi-seed)."""
    n_tot, k_val, f_dim = x_cand.shape
    out_lp_all = base_lp_all.copy()
    eff_epochs = max(1, int(epochs))
    eff_wd = (
        (0.02 if use_cosine else 1e-2) if weight_decay is None else float(weight_decay)
    )

    for fold_idx in range(eff_folds):
        tr_idx = np.flatnonzero((fold_of_step != fold_idx) & has_gt)
        va_idx = np.flatnonzero(fold_of_step == fold_idx)
        if len(tr_idx) == 0 or len(va_idx) == 0:
            continue
        x_tr_fold = fold_x_fn(fold_idx, tr_idx) if fold_x_fn is not None else None
        x_va_fold = fold_x_fn(fold_idx, va_idx) if fold_x_fn is not None else None
        x_tr_feats = (
            x_tr_fold[:, :, 1:] if x_tr_fold is not None else x_cand[tr_idx, :, 1:]
        )
        x_va_feats = (
            x_va_fold[:, :, 1:] if x_va_fold is not None else x_cand[va_idx, :, 1:]
        )
        mu = x_tr_feats.mean(axis=(0, 1), keepdims=True)
        sd = np.maximum(x_tr_feats.std(axis=(0, 1), keepdims=True), 1e-5)

        delta_sum = np.zeros((len(va_idx), k_val), dtype=np.float32)
        alpha_sum = 0.0
        xf_va = torch.from_numpy(((x_va_feats - mu) / sd).astype(np.float32))
        gt_tr_fold = gt_k[tr_idx] if x_tr_fold is not None else None

        for sd_i in seeds:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(sd_i) + fold_idx * 50)
                mdl = cand_features.CandTopKStacker(
                    f_dim - 1, use_mlp=use_mlp, mlp_hidden=int(mlp_hidden)
                )
                opt = torch.optim.AdamW(mdl.parameters(), lr=3e-3, weight_decay=eff_wd)
                sched = (
                    torch.optim.lr_scheduler.CosineAnnealingLR(
                        opt, T_max=eff_epochs, eta_min=3e-4
                    )
                    if use_cosine
                    else None
                )
                mdl.train()
                for ep in range(eff_epochs):
                    rng_ep = np.random.default_rng(int(sd_i) + fold_idx * 50 + ep)
                    if x_tr_fold is not None and gt_tr_fold is not None:
                        perm_loc = rng_ep.permutation(len(tr_idx))
                        for s in range(0, len(perm_loc), 2048):
                            bi_loc = perm_loc[s : s + 2048]
                            b_lp = torch.from_numpy(x_tr_fold[bi_loc, :, 0])
                            xf = torch.from_numpy(
                                ((x_tr_fold[bi_loc, :, 1:] - mu) / sd).astype(
                                    np.float32
                                )
                            )
                            yb = torch.from_numpy(gt_tr_fold[bi_loc])
                            opt.zero_grad()
                            loss = torch.nn.functional.cross_entropy(mdl(b_lp, xf), yb)
                            loss.backward()
                            opt.step()
                    else:
                        perm = rng_ep.permutation(tr_idx)
                        for s in range(0, len(perm), 2048):
                            bi = perm[s : s + 2048]
                            b_lp = torch.from_numpy(x_cand[bi, :, 0])
                            xf = torch.from_numpy(
                                ((x_cand[bi, :, 1:] - mu) / sd).astype(np.float32)
                            )
                            yb = torch.from_numpy(gt_k[bi])
                            opt.zero_grad()
                            loss = torch.nn.functional.cross_entropy(mdl(b_lp, xf), yb)
                            loss.backward()
                            opt.step()
                    if sched is not None:
                        sched.step()

                mdl.eval()
                with torch.no_grad():
                    delta_sum += mdl.residual_delta(xf_va).numpy()
                    alpha_sum += float(mdl.alpha.item())

        delta_va = delta_sum / float(len(seeds))
        alpha_f = alpha_sum / float(len(seeds))
        lp_t = torch.from_numpy((base_lp_all[va_idx] * alpha_f).copy())
        lp_t.scatter_add_(
            1, torch.from_numpy(top_idx[va_idx]), torch.from_numpy(delta_va)
        )
        out_lp_all[va_idx] = lp_t.numpy()

    assert out_lp_all.shape[0] == n_tot
    return out_lp_all


def score_cand_stacker_hgb_oof(
    x_cand: np.ndarray,
    top_idx: np.ndarray,
    base_lp_all: np.ndarray,
    gt_k: np.ndarray,
    has_gt: np.ndarray,
    fold_of_step: np.ndarray,
    eff_folds: int,
    *,
    seed: int = 42,
    n_rounds: int = 4,
    step_lr: float = 0.25,
    max_iter: int = 45,
    fold_x_fn: Callable[[int, np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Train 2nd-order Softmax Newton HGBR Top-K residual stacker inside folds."""
    if (
        common.resolve_facade_hook(
            "HistGradientBoostingRegressor", HistGradientBoostingRegressor
        )
        is None
    ):
        raise ImportError(
            "top16_cand_stacker='hgb'/'blend_hgb' requires optional scikit-learn "
            "(HistGradientBoostingRegressor), which is not installed."
        )
    n_tot, k_val, f_dim = x_cand.shape
    out_lp_all = base_lp_all.copy()

    for fold_idx in range(eff_folds):
        tr_idx = np.flatnonzero((fold_of_step != fold_idx) & has_gt)
        va_idx = np.flatnonzero(fold_of_step == fold_idx)
        if len(tr_idx) == 0 or len(va_idx) == 0:
            continue

        x_tr_src = (
            fold_x_fn(fold_idx, tr_idx) if fold_x_fn is not None else x_cand[tr_idx]
        )
        x_va_src = (
            fold_x_fn(fold_idx, va_idx) if fold_x_fn is not None else x_cand[va_idx]
        )
        y_oh = np.zeros((len(tr_idx), k_val), dtype=np.float32)
        y_oh[np.arange(len(tr_idx)), gt_k[tr_idx]] = 1.0
        f_tr = np.array(x_tr_src[:, :, 0], dtype=np.float32, copy=True)
        f_va_delta = np.zeros((len(va_idx), k_val), dtype=np.float32)

        x_tr_flat = np.ascontiguousarray(x_tr_src, dtype=np.float32).reshape(-1, f_dim)
        x_va_flat = np.ascontiguousarray(x_va_src, dtype=np.float32).reshape(-1, f_dim)
        eff_min_leaf = max(8, min(250, int(x_tr_flat.shape[0]) // 32))

        tp_ctx = (
            threadpoolctl.threadpool_limits(limits=1)
            if threadpoolctl is not None
            else contextlib.nullcontext()
        )
        with tp_ctx:
            for round_idx in range(max(1, int(n_rounds))):
                m_tr = f_tr.max(axis=1, keepdims=True)
                e_tr = np.exp(f_tr - m_tr)
                p_tr = e_tr / np.maximum(e_tr.sum(axis=1, keepdims=True), 1e-12)
                grad = (y_oh - p_tr).reshape(-1)
                hess = np.clip((p_tr * (1.0 - p_tr)).reshape(-1), 1e-3, 0.25)
                z_target = np.clip(grad / hess, -8.0, 8.0)

                reg = common.resolve_facade_hook(
                    "HistGradientBoostingRegressor", HistGradientBoostingRegressor
                )(
                    loss="squared_error",
                    max_iter=int(max_iter),
                    learning_rate=0.08,
                    max_leaf_nodes=31,
                    min_samples_leaf=eff_min_leaf,
                    l2_regularization=25.0,
                    early_stopping=cast(Any, False),
                    random_state=int(seed) + fold_idx * 50 + round_idx,
                )
                reg.fit(x_tr_flat, z_target, sample_weight=hess)
                upd_tr = (
                    (float(step_lr) * reg.predict(x_tr_flat))
                    .reshape(len(tr_idx), k_val)
                    .astype(np.float32)
                )
                upd_va = (
                    (float(step_lr) * reg.predict(x_va_flat))
                    .reshape(len(va_idx), k_val)
                    .astype(np.float32)
                )
                upd_tr -= upd_tr.mean(axis=1, keepdims=True)
                upd_va -= upd_va.mean(axis=1, keepdims=True)
                f_tr += upd_tr
                f_va_delta += upd_va
                del reg, upd_tr, upd_va

        lp_t = torch.from_numpy(base_lp_all[va_idx].copy())
        lp_t.scatter_add_(
            1, torch.from_numpy(top_idx[va_idx]), torch.from_numpy(f_va_delta)
        )
        out_lp_all[va_idx] = lp_t.numpy()
        del x_tr_flat, x_va_flat, y_oh, f_tr, f_va_delta, lp_t
        if n_tot >= 4096:
            gc.collect()

    assert out_lp_all.shape[0] == n_tot
    return out_lp_all


def fit_cand_hgb_fast_delta(
    x_tr: np.ndarray,
    base_tr: np.ndarray,
    gt_tr: np.ndarray,
    x_va: np.ndarray,
    *,
    target_mode: str,
    n_rounds: int,
    step_lr: float,
    max_iter: int,
    learning_rate: float,
    max_leaf_nodes: int,
    min_samples_leaf: int,
    l2_regularization: float,
    max_features: float,
    seed: int,
) -> np.ndarray:
    """Fit unweighted HGBR residual rounds (avoids slow weighted binning)."""
    assert (
        common.resolve_facade_hook(
            "HistGradientBoostingRegressor", HistGradientBoostingRegressor
        )
        is not None
    )
    n_tr, k_val, f_sub = x_tr.shape
    n_va = int(x_va.shape[0])
    x_tr_flat = np.ascontiguousarray(x_tr.reshape(-1, f_sub), dtype=np.float32)
    x_va_flat = np.ascontiguousarray(x_va.reshape(-1, f_sub), dtype=np.float32)

    f_tr = base_tr.astype(np.float64, copy=True)
    f_va_delta = np.zeros((n_va, k_val), dtype=np.float64)
    row_tr = np.arange(n_tr)
    eff_min_leaf = max(8, min(int(min_samples_leaf), max(8, x_tr_flat.shape[0] // 32)))

    _omp_env = os.environ.get("OMP_NUM_THREADS", "").strip()
    _omp_cap = int(_omp_env) if _omp_env.isdigit() and int(_omp_env) > 0 else 4
    _hgb_threads = 1 if x_tr_flat.shape[0] < 4096 else min(4, _omp_cap)
    tp_ctx = (
        threadpoolctl.threadpool_limits(limits=_hgb_threads)
        if threadpoolctl is not None
        else contextlib.nullcontext()
    )
    with tp_ctx:
        for r in range(max(1, int(n_rounds))):
            m_tr = f_tr.max(axis=1, keepdims=True)
            e_tr = np.exp(f_tr - m_tr)
            p_tr = e_tr / np.maximum(e_tr.sum(axis=1, keepdims=True), 1e-12)
            grad = p_tr.copy()
            grad[row_tr, gt_tr] -= 1.0
            if target_mode == "sqrth_012":
                denom = np.maximum(np.sqrt(p_tr * (1.0 - p_tr)), 0.12)
                target = np.clip(-grad / denom, -6.0, 6.0).reshape(-1)
            elif target_mode == "grad":
                target = (-grad).reshape(-1)
            else:
                raise ValueError(f"Unknown fast HGB target_mode: {target_mode!r}")

            reg = common.resolve_facade_hook(
                "HistGradientBoostingRegressor", HistGradientBoostingRegressor
            )(
                loss="squared_error",
                max_iter=int(max_iter),
                learning_rate=float(learning_rate),
                max_leaf_nodes=int(max_leaf_nodes),
                min_samples_leaf=eff_min_leaf,
                l2_regularization=float(l2_regularization),
                max_features=float(max_features),
                early_stopping=cast(Any, False),
                random_state=int(seed) + r * 31,
            )
            reg.fit(x_tr_flat, target)
            d_tr = reg.predict(x_tr_flat).reshape(n_tr, k_val)
            d_tr -= d_tr.mean(axis=-1, keepdims=True)
            f_tr += float(step_lr) * d_tr

            d_va = reg.predict(x_va_flat).reshape(n_va, k_val)
            d_va -= d_va.mean(axis=-1, keepdims=True)
            f_va_delta += float(step_lr) * d_va
            del reg, d_tr, d_va
    return f_va_delta.astype(np.float32)


def fit_cand_ab_lbfgs(
    base_cal: np.ndarray,
    delta_cal: np.ndarray,
    y_cal: np.ndarray,
) -> tuple[float, float]:
    """Fit ``(alpha, beta)`` shrinkage scalars minimizing Top-K cross-entropy."""
    b_t = torch.from_numpy(base_cal)
    d_t = torch.from_numpy(delta_cal)
    y_t = torch.from_numpy(y_cal)
    ab = torch.tensor([1.0, 0.8], dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([ab], lr=0.5, max_iter=30)

    def _clos() -> torch.Tensor:
        opt.zero_grad()
        logits = ab[0].clamp(0.5, 2.0) * b_t + ab[1].clamp(0.0, 3.0) * d_t
        loss = torch.nn.functional.cross_entropy(logits, y_t)
        loss.backward()
        return loss

    opt.step(_clos)
    return float(ab[0].clamp(0.5, 2.0).item()), float(ab[1].clamp(0.0, 3.0).item())


def fit_single_cal_hgb_oof(
    x_cand: np.ndarray,
    top_idx: np.ndarray,
    base_lp_all: np.ndarray,
    gt_k: np.ndarray,
    has_gt: np.ndarray,
    fold_of_step: np.ndarray,
    song_of_step: np.ndarray,
    eff_folds: int,
    *,
    target_mode: str,
    n_rounds: int,
    step_lr: float,
    l2_regularization: float,
    max_features: float,
    seed: int,
    max_iter: int = 45,
    fold_x_fn: Callable[[int, np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Fit one fast unweighted HGB variant with 2-fold inner (alpha, beta) cal."""
    n_tot = int(x_cand.shape[0])
    base_top_lp = x_cand[:, :, 0].astype(np.float32)
    xf_raw = (
        np.ascontiguousarray(x_cand, dtype=np.float32) if fold_x_fn is None else None
    )
    out_lp_all = base_lp_all.copy()

    for fold_idx in range(eff_folds):
        tr_m = (fold_of_step != fold_idx) & has_gt
        va_m = fold_of_step == fold_idx
        if not np.any(tr_m) or not np.any(va_m):
            continue

        tr_pos = np.flatnonzero(tr_m)
        va_pos = np.flatnonzero(va_m)
        x_tr_fold = (
            np.ascontiguousarray(fold_x_fn(fold_idx, tr_pos), dtype=np.float32)
            if fold_x_fn is not None
            else (xf_raw[tr_pos] if xf_raw is not None else x_cand[tr_pos])
        )
        x_va_fold = (
            np.ascontiguousarray(fold_x_fn(fold_idx, va_pos), dtype=np.float32)
            if fold_x_fn is not None
            else (xf_raw[va_pos] if xf_raw is not None else x_cand[va_pos])
        )

        tr_songs = np.unique(song_of_step[tr_pos])
        alpha_best = 1.0
        beta_best = 1.0
        if len(tr_songs) >= 2:
            even_songs = tr_songs[::2]
            is_even_tr = np.isin(song_of_step[tr_pos], even_songs)
            in_a = np.flatnonzero(is_even_tr)
            in_b = np.flatnonzero(~is_even_tr)
            if len(in_a) > 0 and len(in_b) > 0:
                hgb_kw = {
                    "target_mode": target_mode,
                    "n_rounds": n_rounds,
                    "step_lr": step_lr,
                    "max_iter": int(max_iter),
                    "learning_rate": 0.08,
                    "max_leaf_nodes": 31,
                    "min_samples_leaf": 200,
                    "l2_regularization": l2_regularization,
                    "max_features": max_features,
                }
                base_tr = base_top_lp[tr_pos]
                gt_tr = gt_k[tr_pos]
                d_b = fit_cand_hgb_fast_delta(
                    x_tr_fold[in_a],
                    base_tr[in_a],
                    gt_tr[in_a],
                    x_tr_fold[in_b],
                    seed=int(seed) + fold_idx * 1009,
                    **hgb_kw,
                )
                d_a = fit_cand_hgb_fast_delta(
                    x_tr_fold[in_b],
                    base_tr[in_b],
                    gt_tr[in_b],
                    x_tr_fold[in_a],
                    seed=int(seed) + fold_idx * 1009 + 500,
                    **hgb_kw,
                )
                alpha_best, beta_best = fit_cand_ab_lbfgs(
                    np.concatenate([base_tr[in_b], base_tr[in_a]], axis=0),
                    np.concatenate([d_b, d_a], axis=0),
                    np.concatenate([gt_tr[in_b], gt_tr[in_a]], axis=0),
                )

        d_va = fit_cand_hgb_fast_delta(
            x_tr_fold,
            base_top_lp[tr_pos],
            gt_k[tr_pos],
            x_va_fold,
            target_mode=target_mode,
            n_rounds=n_rounds,
            step_lr=step_lr,
            max_iter=int(max_iter),
            learning_rate=0.08,
            max_leaf_nodes=31,
            min_samples_leaf=200,
            l2_regularization=l2_regularization,
            max_features=max_features,
            seed=int(seed) + fold_idx * 1009,
        )
        lp_t = torch.from_numpy((base_lp_all[va_pos] * alpha_best).copy())
        lp_t.scatter_add_(
            1,
            torch.from_numpy(top_idx[va_pos]),
            torch.from_numpy((beta_best * d_va).astype(np.float32)),
        )
        out_lp_all[va_pos] = lp_t.numpy()
        del d_va, lp_t, x_tr_fold, x_va_fold
        if n_tot >= 4096:
            gc.collect()

    assert out_lp_all.shape[0] == n_tot
    return out_lp_all


def score_cand_stacker_hgb_cal_heads_oof(
    x_cand: np.ndarray,
    top_idx: np.ndarray,
    base_lp_all: np.ndarray,
    gt_k: np.ndarray,
    has_gt: np.ndarray,
    fold_of_step: np.ndarray,
    song_of_step: np.ndarray,
    eff_folds: int,
    *,
    hgb_mode: str = "sqrth_cal",
    seed: int = 42,
    n_rounds: int = 5,
    max_iter: int = 45,
    fold_x_fn: Callable[[int, np.ndarray], np.ndarray] | None = None,
) -> list[np.ndarray]:
    """Return calibrated HGB component logit arrays inside folds."""
    if (
        common.resolve_facade_hook(
            "HistGradientBoostingRegressor", HistGradientBoostingRegressor
        )
        is None
    ):
        raise ImportError(
            "top16_cand_stacker='hgb'/'blend_hgb' requires optional scikit-learn "
            "(HistGradientBoostingRegressor), which is not installed."
        )
    eff_mode = str(hgb_mode).strip().lower()
    if eff_mode not in common.VALID_CAND_HGB_MODES or eff_mode == "newton_raw":
        raise ValueError(
            f"hgb_mode must be one of ('sqrth_cal', 'grad_cal', 'dual_cal'), "
            f"got {hgb_mode!r}"
        )

    def _run_sq() -> np.ndarray:
        return common.resolve_facade_hook(
            "_fit_single_cal_hgb_oof", fit_single_cal_hgb_oof
        )(
            x_cand,
            top_idx,
            base_lp_all,
            gt_k,
            has_gt,
            fold_of_step,
            song_of_step,
            eff_folds,
            target_mode="sqrth_012",
            n_rounds=int(n_rounds),
            step_lr=0.45,
            l2_regularization=40.0,
            max_features=0.65,
            seed=seed,
            max_iter=int(max_iter),
            fold_x_fn=fold_x_fn,
        )

    def _run_gr() -> np.ndarray:
        return common.resolve_facade_hook(
            "_fit_single_cal_hgb_oof", fit_single_cal_hgb_oof
        )(
            x_cand,
            top_idx,
            base_lp_all,
            gt_k,
            has_gt,
            fold_of_step,
            song_of_step,
            eff_folds,
            target_mode="grad",
            n_rounds=int(n_rounds),
            step_lr=0.80,
            l2_regularization=25.0,
            max_features=1.0,
            seed=seed,
            max_iter=int(max_iter),
            fold_x_fn=fold_x_fn,
        )

    if eff_mode == "sqrth_cal":
        return [_run_sq()]
    if eff_mode == "grad_cal":
        return [_run_gr()]
    return [_run_sq(), _run_gr()]


def score_cand_stacker_hgb_cal_oof(
    x_cand: np.ndarray,
    top_idx: np.ndarray,
    base_lp_all: np.ndarray,
    gt_k: np.ndarray,
    has_gt: np.ndarray,
    fold_of_step: np.ndarray,
    song_of_step: np.ndarray,
    eff_folds: int,
    *,
    hgb_mode: str = "sqrth_cal",
    seed: int = 42,
    n_rounds: int = 5,
    max_iter: int = 45,
    fold_x_fn: Callable[[int, np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Train fast unweighted calibrated HGB Top-K residual stacker inside folds."""
    heads = score_cand_stacker_hgb_cal_heads_oof(
        x_cand,
        top_idx,
        base_lp_all,
        gt_k,
        has_gt,
        fold_of_step,
        song_of_step,
        eff_folds,
        hgb_mode=hgb_mode,
        seed=seed,
        n_rounds=n_rounds,
        max_iter=max_iter,
        fold_x_fn=fold_x_fn,
    )
    if len(heads) == 1:
        return heads[0]
    lp_sq = common.logits_to_log_probs(heads[0])
    lp_gr = common.logits_to_log_probs(heads[1])
    return (0.43 * lp_sq + 0.57 * lp_gr).astype(np.float32)


__all__ = [
    "score_cand_stacker_variant_oof",
    "score_cand_stacker_hgb_oof",
    "fit_cand_hgb_fast_delta",
    "fit_cand_ab_lbfgs",
    "fit_single_cal_hgb_oof",
    "score_cand_stacker_hgb_cal_heads_oof",
    "score_cand_stacker_hgb_cal_oof",
]
