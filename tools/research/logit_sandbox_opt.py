"""Song-CV simplex blending, pruning Pareto, and calibration optimizers."""

from __future__ import annotations

import collections.abc
from typing import Any

import numpy as np
from scipy import optimize, special

from stepcovnet.stage2 import constants
from tools.research import logit_sandbox_io


def make_song_cv_folds(
    song_ids: np.ndarray, *, n_folds: int = 5
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create leak-free Song-CV train/val splits balanced by step count.

    Args:
        song_ids: Song identifier string per sample.
        n_folds: Requested number of folds (clamped to unique song count).

    Returns:
        List of ``(train_indices, val_indices)`` pairs with zero song overlap.

    Raises:
        ValueError: If fewer than 2 unique songs are present.
    """
    sids = np.asarray(song_ids, dtype=str)
    unique, inv, counts = np.unique(sids, return_inverse=True, return_counts=True)
    if unique.size < 2:
        raise ValueError(f"Need at least 2 unique songs for Song-CV, got {unique.size}")
    k = max(2, min(int(n_folds), int(unique.size)))
    order = sorted(
        range(int(unique.size)), key=lambda i: (-int(counts[i]), str(unique[i]))
    )
    loads = [0] * k
    song_fold = np.empty(unique.size, dtype=np.int64)
    for si in order:
        fi = min(range(k), key=lambda f: (loads[f], f))
        song_fold[si] = fi
        loads[fi] += int(counts[si])
    sample_fold = song_fold[inv]
    return [
        (np.flatnonzero(sample_fold != f), np.flatnonzero(sample_fold == f))
        for f in range(k)
    ]


def normalize_simplex(w: np.ndarray) -> np.ndarray:
    """Clip negative weights to 0 and normalize onto the probability simplex.

    Args:
        w: Raw non-normalized weight vector.

    Returns:
        Non-negative weight vector summing to 1.
    """
    x = np.clip(np.asarray(w, dtype=np.float64), 0.0, None)
    s = float(x.sum())
    return x / s if s > 0.0 else np.full(x.shape, 1.0 / max(1, x.size))


def fit_simplex_weights_nll(
    p_true: np.ndarray,
    *,
    method: str = "slsqp",
    l2_reg: float = 0.0,
    seed: int = 42,
    n_dirichlet: int = 256,
) -> np.ndarray:
    """Fit probability-simplex weights minimizing mixture NLL on ``p_true``.

    Args:
        p_true: True-class probability matrix of shape ``(M, N)``.
        method: Optimizer name (``"slsqp"``, ``"dirichlet"``, ``"nelder_mead"``).
        l2_reg: L2 shrinkage strength toward uniform weights.
        seed: Random seed for Dirichlet sampling.
        n_dirichlet: Number of random simplex draws for ``"dirichlet"``.

    Returns:
        Normalized weight vector of shape ``(M,)``.

    Raises:
        ValueError: If ``method`` is not supported.
    """
    m = p_true.shape[0]
    if m == 1:
        return np.ones(1, dtype=np.float64)
    mat = np.asarray(p_true, dtype=np.float64).T
    unif = np.full(m, 1.0 / float(m), dtype=np.float64)

    def obj_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        pm = np.clip(mat @ w, logit_sandbox_io.PROB_CLIP, 1.0)
        loss = float(-np.mean(np.log(pm)))
        grad = -(mat / pm[:, None]).mean(axis=0)
        if l2_reg > 0.0:
            diff = w - unif
            loss += float(l2_reg * np.dot(diff, diff))
            grad = grad + 2.0 * l2_reg * diff
        return loss, grad

    if method == "slsqp":
        res = optimize.minimize(
            obj_grad,
            unif.copy(),
            jac=True,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * m,
            constraints=[{"type": "eq", "fun": lambda w: float(w.sum() - 1.0)}],
            options={"ftol": 1e-10, "maxiter": 300},
        )
        return normalize_simplex(res.x)
    if method == "dirichlet":
        rng = np.random.default_rng(seed)
        cands = np.vstack([np.eye(m), rng.dirichlet(np.ones(m), size=n_dirichlet)])
        best = min(cands, key=lambda c: obj_grad(c)[0])
        return normalize_simplex(best)
    if method == "nelder_mead":
        res = optimize.minimize(
            lambda z: obj_grad(special.softmax(z))[0],
            np.zeros(m),
            method="Nelder-Mead",
            options={"maxiter": 400, "xatol": 1e-4, "fatol": 1e-7},
        )
        return normalize_simplex(special.softmax(res.x))
    raise ValueError(f"Unsupported optimizer method: {method!r}")


def fit_simplex_weights_bce(
    probs: np.ndarray,
    targets: np.ndarray,
    *,
    method: str = "slsqp",
    l2_reg: float = 0.0,
) -> np.ndarray:
    """Fit simplex weights minimizing binary cross-entropy for Stage-1 heads.

    Args:
        probs: Per-model probabilities of shape ``(M, N)``.
        targets: Binary targets of shape ``(N,)``.
        method: Optimizer name forwarded to ``fit_simplex_weights_nll``.
        l2_reg: L2 shrinkage strength toward uniform weights.

    Returns:
        Normalized weight vector of shape ``(M,)``.
    """
    p_true = np.where(np.asarray(targets)[None, :] >= 0.5, probs, 1.0 - probs)
    return fit_simplex_weights_nll(p_true, method=method, l2_reg=l2_reg)


def _ece(conf: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error over ``n_bins`` uniform bins.

    Args:
        conf: Top-1 predicted probabilities.
        correct: Binary correctness indicators.
        n_bins: Number of calibration bins.

    Returns:
        Scalar ECE value.
    """
    if conf.size == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece, n = 0.0, float(conf.size)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        m = (conf >= lo) & (conf <= hi if b == n_bins - 1 else conf < hi)
        if np.any(m):
            ece += (float(m.sum()) / n) * abs(float(correct[m].mean() - conf[m].mean()))
    return float(ece)


def evaluate_stage2_predictions(
    cache: logit_sandbox_io.Stage2Cache,
    weights: np.ndarray,
    *,
    indices: np.ndarray | None = None,
    subset: collections.abc.Sequence[int] | None = None,
    temperature: float = 1.0,
    chunk_size: int = 8192,
) -> dict[str, float]:
    """Evaluate exact mixture NLL, Top-1, Jump/Hold, and ECE metrics in chunks.

    Args:
        cache: Stage-2 cache instance.
        weights: Weight vector aligned with ``subset`` (or all models).
        indices: Optional step indices subset to score.
        subset: Optional model indices subset.
        temperature: Softmax temperature applied after probability blending.
        chunk_size: Row chunk size keeping temporary memory bounded.

    Returns:
        Dictionary of overall and note-kind NLL, Top-1, and ECE metrics.
    """
    sub = list(range(cache.n_models)) if subset is None else list(subset)
    w = normalize_simplex(weights)
    idx = np.arange(cache.n_steps) if indices is None else np.asarray(indices)
    if idx.size == 0:
        return {"nll": 0.0, "top1": 0.0, "ece": 0.0, "n_steps": 0.0}
    y_all = cache.targets[idx]
    nlls = np.empty(idx.size, dtype=np.float64)
    preds = np.empty(idx.size, dtype=np.int64)
    confs = np.empty(idx.size, dtype=np.float64)
    inv_t = 1.0 / max(float(temperature), 1e-3)
    use_t = abs(float(temperature) - 1.0) > 1e-9
    for start in range(0, idx.size, chunk_size):
        end = min(start + chunk_size, idx.size)
        sl = idx[start:end]
        pm = np.zeros((end - start, cache.n_classes), dtype=np.float32)
        for li, mi in enumerate(sub):
            if w[li] > 0.0:
                pm += np.float32(w[li]) * np.exp(cache.log_probs[mi][sl])
        if use_t:
            pm = np.exp(
                special.log_softmax(
                    np.log(np.clip(pm, logit_sandbox_io.PROB_CLIP, 1.0)) * inv_t,
                    axis=-1,
                )
            )
        rows, y_sl = np.arange(end - start), y_all[start:end]
        nlls[start:end] = -np.log(
            np.clip(pm[rows, y_sl], logit_sandbox_io.PROB_CLIP, 1.0)
        )
        preds[start:end] = np.argmax(pm, axis=-1)
        confs[start:end] = pm[rows, preds[start:end]]
    corr = (preds == y_all).astype(np.float64)
    out = {
        "nll": float(nlls.mean()),
        "top1": float(corr.mean()),
        "ece": _ece(confs, corr),
        "n_steps": float(idx.size),
    }
    for prefix, cls_mask in (
        ("jump", constants.IS_JUMP_CLASS),
        ("hold_start", constants.IS_HOLD_START_CLASS),
        ("hold_end", constants.IS_HOLD_END_CLASS),
    ):
        m = np.asarray(cls_mask, dtype=bool)[y_all]
        out[f"{prefix}_nll"] = float(nlls[m].mean()) if np.any(m) else 0.0
        out[f"{prefix}_top1"] = float(corr[m].mean()) if np.any(m) else 0.0
        out[f"{prefix}_ece"] = _ece(confs[m], corr[m]) if np.any(m) else 0.0
    return out


def optimize_stage2_blend_cv(
    cache: logit_sandbox_io.Stage2Cache,
    *,
    n_folds: int = 5,
    method: str = "slsqp",
    l2_reg: float = 0.0,
    subset: collections.abc.Sequence[int] | None = None,
    compute_full_metrics: bool = True,
) -> dict[str, Any]:
    """Run leak-free Song-CV simplex optimization for Stage-2 cached models.

    Args:
        cache: Stage-2 cache instance.
        n_folds: Number of Song-CV folds.
        method: Simplex optimizer name.
        l2_reg: L2 shrinkage strength toward uniform weights.
        subset: Optional model indices subset.
        compute_full_metrics: Evaluate chunked Top-1/Jump/Hold/ECE when true.

    Returns:
        Song-CV optimization summary dictionary.
    """
    sub = list(range(cache.n_models)) if subset is None else list(subset)
    folds = make_song_cv_folds(cache.song_ids, n_folds=n_folds)
    p_sub = cache.p_true[sub]
    oof_p = np.zeros(cache.n_steps, dtype=np.float64)
    fold_ws, fold_nlls = [], []
    for tr, va in folds:
        wf = fit_simplex_weights_nll(p_sub[:, tr], method=method, l2_reg=l2_reg)
        fold_ws.append(wf)
        pm = np.clip(wf @ p_sub[:, va], logit_sandbox_io.PROB_CLIP, 1.0)
        oof_p[va] = pm
        fold_nlls.append(float(-np.mean(np.log(pm))))
    mean_w = normalize_simplex(np.mean(np.stack(fold_ws), axis=0))
    full_w = fit_simplex_weights_nll(p_sub, method=method, l2_reg=l2_reg)
    names = [cache.model_names[i] for i in sub]
    out: dict[str, Any] = {
        "model_names": names,
        "subset_indices": sub,
        "n_models": len(sub),
        "n_folds": len(folds),
        "method": method,
        "oof_nll": float(
            -np.mean(np.log(np.clip(oof_p, logit_sandbox_io.PROB_CLIP, 1.0)))
        ),
        "fold_nlls": fold_nlls,
        "mean_oof_weights": {n: float(w) for n, w in zip(names, mean_w, strict=True)},
        "full_weights": {n: float(w) for n, w in zip(names, full_w, strict=True)},
    }
    if compute_full_metrics:
        out["metrics_at_mean_weights"] = evaluate_stage2_predictions(
            cache, mean_w, subset=sub
        )
    return out


def optimize_stage1_blend_cv(
    cache: logit_sandbox_io.Stage1Cache,
    *,
    n_folds: int = 5,
    method: str = "slsqp",
    l2_reg: float = 0.0,
) -> dict[str, Any]:
    """Optimize separate Stage-1 onset and hold simplex weights under Song-CV.

    Args:
        cache: Stage-1 member cache instance.
        n_folds: Number of Song-CV folds.
        method: Simplex optimizer name.
        l2_reg: L2 shrinkage strength toward uniform weights.

    Returns:
        Dictionary containing ``onset`` (and optional ``hold``) CV results.
    """

    def _fit(probs: np.ndarray, y: np.ndarray, sids: np.ndarray) -> dict[str, Any]:
        oof = np.zeros(y.shape[0], dtype=np.float64)
        ws = []
        for tr, va in make_song_cv_folds(sids, n_folds=n_folds):
            wf = fit_simplex_weights_bce(
                probs[:, tr], y[tr], method=method, l2_reg=l2_reg
            )
            ws.append(wf)
            oof[va] = np.clip(
                wf @ probs[:, va],
                logit_sandbox_io.PROB_CLIP,
                1.0 - logit_sandbox_io.PROB_CLIP,
            )
        mean_w = normalize_simplex(np.mean(np.stack(ws), axis=0))
        bce = float(-np.mean(y * np.log(oof) + (1.0 - y) * np.log(1.0 - oof)))
        return {
            "oof_bce": bce,
            "mean_oof_weights": {
                n: float(w) for n, w in zip(cache.model_names, mean_w, strict=True)
            },
        }

    out: dict[str, Any] = {
        "onset": _fit(cache.onset_probs, cache.onset_targets, cache.song_ids)
    }
    if (
        cache.hold_probs is not None
        and cache.hold_targets is not None
        and cache.hold_song_ids is not None
    ):
        out["hold"] = _fit(cache.hold_probs, cache.hold_targets, cache.hold_song_ids)
    return out


def prune_ensemble_pareto(
    cache: logit_sandbox_io.Stage2Cache,
    *,
    n_folds: int = 5,
    method: str = "slsqp",
    strategy: str = "both",
    tolerance_nll: float = 0.002,
) -> dict[str, Any]:
    """Compute Accuracy-vs-Model-Count Pareto front via Song-CV slot pruning.

    Args:
        cache: Stage-2 cache instance.
        n_folds: Number of Song-CV folds.
        method: Simplex optimizer name.
        strategy: Pruning search (``"forward"``, ``"backward"``, or ``"both"``).
        tolerance_nll: Max NLL gap vs best used to pick ``recommended_k``.

    Returns:
        Pareto summary including per-``k`` frontier rows and ``recommended_k``.

    Raises:
        ValueError: If ``cache`` has zero models.
    """
    m = cache.n_models
    if m == 0:
        raise ValueError("Cannot prune an empty Stage2Cache (0 models)")
    best_by_k: dict[int, dict[str, Any]] = {}

    def _fit_sub(sub: list[int], tag: str) -> dict[str, Any]:
        c = optimize_stage2_blend_cv(
            cache,
            n_folds=n_folds,
            method=method,
            subset=sub,
            compute_full_metrics=False,
        )
        prev = best_by_k.get(len(sub))
        if prev is None or c["oof_nll"] < prev["oof_nll"]:
            c["selected_by"] = tag
            best_by_k[len(sub)] = c
        return c

    if strategy in ("forward", "both"):
        chosen: list[int] = []
        rem = list(range(m))
        while rem:
            cands = [_fit_sub(chosen + [r], "forward") for r in rem]
            best_i = min(range(len(rem)), key=lambda i: cands[i]["oof_nll"])
            chosen.append(rem.pop(best_i))
    if strategy in ("backward", "both"):
        active = list(range(m))
        _fit_sub(active, "backward")
        while len(active) > 1:
            cands = [
                _fit_sub([x for x in active if x != a], "backward") for a in active
            ]
            drop_i = min(range(len(active)), key=lambda i: cands[i]["oof_nll"])
            active.pop(drop_i)

    best_nll = min(v["oof_nll"] for v in best_by_k.values())
    frontier, run_best, rec_k = [], float("inf"), None
    for k in sorted(best_by_k):
        e = best_by_k[k]
        w_vec = np.array([e["mean_oof_weights"][n] for n in e["model_names"]])
        met = evaluate_stage2_predictions(cache, w_vec, subset=e["subset_indices"])
        is_p = e["oof_nll"] < run_best - 1e-12
        run_best = min(run_best, e["oof_nll"]) if is_p else run_best
        if rec_k is None and e["oof_nll"] <= best_nll + tolerance_nll:
            rec_k = k
        frontier.append(
            {
                "k": k,
                "speedup_vs_full": float(m) / float(k),
                "oof_nll": float(e["oof_nll"]),
                "delta_vs_best_nll": float(e["oof_nll"] - best_nll),
                "top1_at_mean_weights": float(met["top1"]),
                "jump_nll": float(met["jump_nll"]),
                "hold_start_nll": float(met["hold_start_nll"]),
                "is_pareto_optimal": bool(is_p),
                "selected_by": str(e["selected_by"]),
                "model_names": list(e["model_names"]),
                "mean_oof_weights": dict(e["mean_oof_weights"]),
            }
        )
    return {
        "full_model_count": m,
        "best_oof_nll": float(best_nll),
        "tolerance_nll": float(tolerance_nll),
        "recommended_k": int(rec_k or m),
        "frontier": frontier,
    }


def sweep_low_density_calibration_cv(
    cache: logit_sandbox_io.Stage2Cache,
    weights: np.ndarray,
    *,
    max_eff_td: float = 0.40,
    temperatures: collections.abc.Sequence[float] = (0.7, 0.85, 1.0, 1.15, 1.3),
    thresholds: collections.abc.Sequence[float] = (0.2, 0.3, 0.4, 0.5, 0.6),
    n_folds: int = 5,
) -> dict[str, Any]:
    """Run Song-CV continuous temperature and threshold sweep on low-``eff_td`` steps.

    Args:
        cache: Stage-2 cache instance.
        weights: Ensemble weight vector over ``cache`` models.
        max_eff_td: Upper density bound selecting low-density charts.
        temperatures: Candidate temperature values to sweep.
        thresholds: Candidate hold-start probability thresholds to evaluate.
        n_folds: Number of Song-CV folds.

    Returns:
        Calibration sweep summary dictionary.
    """
    low = np.flatnonzero(cache.step_densities < float(max_eff_td))
    if low.size == 0:
        return {
            "max_eff_td": float(max_eff_td),
            "n_steps": 0,
            "n_songs": 0,
            "status": "no_low_density_steps",
        }
    w = normalize_simplex(weights)
    low_y, low_s = cache.targets[low], cache.song_ids[low]
    pmix = np.zeros((low.size, cache.n_classes), dtype=np.float32)
    for i in range(cache.n_models):
        if w[i] > 0.0:
            pmix += np.float32(w[i]) * np.exp(cache.log_probs[i][low])
    log_pm = np.log(np.clip(pmix, logit_sandbox_io.PROB_CLIP, 1.0))
    rows = np.arange(low.size)

    def _eval_t(t: float, sub: np.ndarray) -> tuple[float, float]:
        lp = special.log_softmax(log_pm[sub] / max(t, 1e-3), axis=-1)
        pr, sy, sr = np.exp(lp), low_y[sub], np.arange(sub.size)
        preds = np.argmax(pr, axis=-1)
        return float(-np.mean(lp[sr, sy])), _ece(
            pr[sr, preds], (preds == sy).astype(float)
        )

    t_grid = [
        {"temperature": float(t), "nll": n, "ece": e}
        for t in temperatures
        for n, e in [_eval_t(float(t), rows)]
    ]
    n_songs = int(np.unique(low_s).size)
    if n_songs >= 2:
        ts, nlls = [], []
        for tr, va in make_song_cv_folds(low_s, n_folds=n_folds):
            bt = float(min(temperatures, key=lambda t: _eval_t(float(t), tr)[0]))
            ts.append(bt)
            nlls.append(_eval_t(bt, va)[0])
        sel_t, cv_nll = float(np.median(ts)), float(np.mean(nlls))
    else:
        best_r = min(t_grid, key=lambda r: r["nll"])
        sel_t, cv_nll = best_r["temperature"], best_r["nll"]
    base_nll, base_ece = _eval_t(1.0, rows)
    sel_nll, sel_ece = _eval_t(sel_t, rows)
    hs_mask = np.asarray(constants.IS_HOLD_START_CLASS, dtype=bool)
    p_hs, y_hs = np.sum(pmix[:, hs_mask], axis=-1), hs_mask[low_y]

    def _thr_f1(thr: float, sub: np.ndarray) -> float:
        ph = p_hs[sub] >= thr
        ys = y_hs[sub]
        return (2.0 * float(np.sum(ph & ys))) / max(float(np.sum(ph) + np.sum(ys)), 1.0)

    thr_grid = [
        {"hold_threshold": float(t), "hold_start_f1": _thr_f1(float(t), rows)}
        for t in thresholds
    ]
    if n_songs >= 2:
        thrs, f1s = [], []
        for tr, va in make_song_cv_folds(low_s, n_folds=n_folds):
            bthr = float(max(thresholds, key=lambda t: _thr_f1(float(t), tr)))
            thrs.append(bthr)
            f1s.append(_thr_f1(bthr, va))
        sel_thr, cv_f1 = float(np.median(thrs)), float(np.mean(f1s))
    else:
        best_thr = max(thr_grid, key=lambda r: r["hold_start_f1"])
        sel_thr, cv_f1 = best_thr["hold_threshold"], best_thr["hold_start_f1"]
    return {
        "max_eff_td": float(max_eff_td),
        "n_steps": int(low.size),
        "n_songs": n_songs,
        "status": "ok",
        "baseline_temp1_nll": base_nll,
        "baseline_temp1_ece": base_ece,
        "selected_temperature": sel_t,
        "selected_temp_nll": sel_nll,
        "selected_temp_ece": sel_ece,
        "cv_oof_nll": cv_nll,
        "delta_nll_vs_temp1": sel_nll - base_nll,
        "best_hold_start_threshold": sel_thr,
        "best_hold_start_f1": cv_f1,
        "temperature_grid": t_grid,
        "threshold_grid": thr_grid,
    }


__all__ = [
    "evaluate_stage2_predictions",
    "fit_simplex_weights_bce",
    "fit_simplex_weights_nll",
    "make_song_cv_folds",
    "normalize_simplex",
    "optimize_stage1_blend_cv",
    "optimize_stage2_blend_cv",
    "prune_ensemble_pareto",
    "sweep_low_density_calibration_cv",
]
