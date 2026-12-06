"""Top-16 candidate stacker OOF orchestrator."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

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
    config,
    constants,
    datasets,
    hold_state,
)
from stepcovnet.selection.ensemble import (
    cand_features,
    cand_hgb,
    cand_seq,
    common,
    postproc,
    router_features,
)


def apply_oof_top16_cand_stacker(
    ref_charts: Sequence[datasets.SelectionChart],
    base_logits_list: Sequence[np.ndarray],
    per_chart_model_logits: Sequence[Sequence[np.ndarray]],
    *,
    mode: str = "lin",
    n_folds: int = 5,
    top_k: int = 16,
    apply_valid_action_mask: bool = False,
    seed: int = 42,
    feature_charts: Sequence[datasets.SelectionChart] | None = None,
    dataset_config: config.SelectionDatasetConfig | None = None,
    cand_v3: bool = False,
    cand_weighted_family_feats: bool = False,
    cand_regime_feats: bool = False,
    cand_slsqp_heads: bool = False,
    model_families: Sequence[str] | None = None,
    cand_mlp_hidden: int = 32,
    cand_mlp_epochs: int = 12,
    cand_mlp_cosine: bool = False,
    cand_mlp_weight_decay: float | None = None,
    cand_hgb_mode: str = "newton_raw",
    cand_hgb_weight: float = 0.20,
    cand_hgb_geo: bool = False,
    cand_hgb_n_rounds: int | None = None,
    cand_hgb_max_iter: int | None = None,
    cand_seq_neural: bool = False,
    cand_seq_epochs: int = 30,
    cand_seq_dim: int = 64,
    cand_seq_device: str | torch.device = "auto",
) -> list[np.ndarray]:
    """Fit and apply song-grouped OOF Top-16 candidate-space residual stacker."""
    eff_mode = str(mode).strip().lower()
    if eff_mode == "none" and not cand_seq_neural:
        return list(base_logits_list)
    if eff_mode not in common.VALID_CAND_STACKER_MODES:
        raise ValueError(
            f"top16_cand_stacker must be in {common.VALID_CAND_STACKER_MODES}, got {mode!r}"
        )
    if cand_seq_neural and (int(cand_seq_epochs) < 1 or int(cand_seq_dim) < 1):
        raise ValueError("cand_seq_epochs and cand_seq_dim must be >= 1")
    eff_hgb_mode = str(cand_hgb_mode).strip().lower()
    if eff_hgb_mode not in common.VALID_CAND_HGB_MODES:
        raise ValueError(
            f"top16_cand_hgb_mode must be in {common.VALID_CAND_HGB_MODES}, "
            f"got {cand_hgb_mode!r}"
        )
    if not 0.0 <= float(cand_hgb_weight) <= 1.0:
        raise ValueError(
            f"top16_cand_hgb_weight must be in [0, 1], got {cand_hgb_weight}"
        )
    unique_songs = sorted({c.song_key for c in ref_charts if c.n_steps > 0})
    if len(unique_songs) < 2:
        raise ValueError(
            f"top16_cand_stacker requires >= 2 unique songs, got {len(unique_songs)}"
        )

    eff_folds = max(2, min(int(n_folds), len(unique_songs)))
    song_to_fold = {sk: idx % eff_folds for idx, sk in enumerate(unique_songs)}
    song_to_int = {sk: idx for idx, sk in enumerate(unique_songs)}
    chart_steps = [c.n_steps for c in ref_charts]
    if sum(chart_steps) == 0:
        return list(base_logits_list)

    fold_of_step = np.concatenate(
        [
            np.full(c.n_steps, song_to_fold[c.song_key], dtype=np.int64)
            for c in ref_charts
            if c.n_steps > 0
        ]
    )
    song_of_step = np.concatenate(
        [
            np.full(c.n_steps, song_to_int[c.song_key], dtype=np.int64)
            for c in ref_charts
            if c.n_steps > 0
        ]
    )
    use_w_fam = bool(cand_weighted_family_feats and cand_v3)
    fam_ctx: dict[str, Any] = {}
    x_cand, top_idx, base_lp_all, gt_k, has_gt = (
        cand_features.build_top16_cand_features(
            ref_charts,
            base_logits_list,
            per_chart_model_logits,
            feature_charts=feature_charts,
            dataset_config=dataset_config,
            top_k=top_k,
            cand_v3=cand_v3,
            cand_regime_feats=cand_regime_feats,
            model_families=model_families,
            collect_family_ctx_out=fam_ctx if use_w_fam else None,
        )
    )
    fold_x_fn: Callable[[int, np.ndarray], np.ndarray] | None = None
    if use_w_fam and fam_ctx:
        gt_probs_all: np.ndarray = fam_ctx["gt_probs"]
        ctx_logp: np.ndarray = fam_ctx["top_m_logp"]
        ctx_kind_lp: np.ndarray = fam_ctx["top_m_kind_lp"]
        ctx_base_lp: np.ndarray = fam_ctx["top_lp_base"]
        ctx_nk: np.ndarray = fam_ctx["cand_nk"]
        ctx_fam_groups: list[list[int]] = fam_ctx["fam_groups"]
        f_col0 = int(fam_ctx["fam_col_start"])
        f_col1 = int(fam_ctx["fam_col_end"])
        fold_w_list = [
            (
                router_features.fit_fold_slsqp_weights(
                    gt_probs_all[fold_of_step != f_idx]
                )
                if np.any(fold_of_step != f_idx)
                else np.ones((gt_probs_all.shape[1],), dtype=np.float32)
                / max(1, gt_probs_all.shape[1])
            )
            for f_idx in range(eff_folds)
        ]

        def _fold_x_weighted(fold_idx: int, step_indices: np.ndarray) -> np.ndarray:
            x_sub = np.array(x_cand[step_indices], dtype=np.float32, copy=True)
            x_sub[:, :, f_col0:f_col1] = cand_features.compute_cand_v3_family_slice(
                ctx_logp[step_indices],
                ctx_kind_lp[step_indices],
                ctx_base_lp[step_indices],
                ctx_nk[step_indices],
                ctx_fam_groups,
                model_weights=fold_w_list[fold_idx],
            )
            return x_sub

        fold_x_fn = _fold_x_weighted

    n_tot = int(x_cand.shape[0])
    base_seed = int(seed)
    mlp_seeds = (base_seed, base_seed + 24, base_seed + 125)

    def _run_neural_variant(use_mlp: bool, seeds: Sequence[int]) -> np.ndarray:
        return cand_hgb.score_cand_stacker_variant_oof(
            x_cand,
            top_idx,
            base_lp_all,
            gt_k,
            has_gt,
            fold_of_step,
            eff_folds,
            use_mlp=use_mlp,
            seeds=seeds,
            mlp_hidden=cand_mlp_hidden,
            epochs=cand_mlp_epochs,
            use_cosine=cand_mlp_cosine,
            weight_decay=cand_mlp_weight_decay,
            fold_x_fn=fold_x_fn,
        )

    def _run_hgb_variant() -> np.ndarray:
        if eff_hgb_mode == "newton_raw":
            return common.resolve_facade_hook(
                "_score_cand_stacker_hgb_oof", cand_hgb.score_cand_stacker_hgb_oof
            )(
                x_cand,
                top_idx,
                base_lp_all,
                gt_k,
                has_gt,
                fold_of_step,
                eff_folds,
                seed=base_seed,
                n_rounds=4 if cand_hgb_n_rounds is None else int(cand_hgb_n_rounds),
                max_iter=45 if cand_hgb_max_iter is None else int(cand_hgb_max_iter),
                fold_x_fn=fold_x_fn,
            )
        return cand_hgb.score_cand_stacker_hgb_cal_oof(
            x_cand,
            top_idx,
            base_lp_all,
            gt_k,
            has_gt,
            fold_of_step,
            song_of_step,
            eff_folds,
            hgb_mode=eff_hgb_mode,
            seed=base_seed,
            n_rounds=5 if cand_hgb_n_rounds is None else int(cand_hgb_n_rounds),
            max_iter=45 if cand_hgb_max_iter is None else int(cand_hgb_max_iter),
            fold_x_fn=fold_x_fn,
        )

    def _run_hgb_heads() -> list[np.ndarray]:
        if eff_hgb_mode == "newton_raw":
            return [
                common.resolve_facade_hook(
                    "_score_cand_stacker_hgb_oof", cand_hgb.score_cand_stacker_hgb_oof
                )(
                    x_cand,
                    top_idx,
                    base_lp_all,
                    gt_k,
                    has_gt,
                    fold_of_step,
                    eff_folds,
                    seed=base_seed,
                    n_rounds=4 if cand_hgb_n_rounds is None else int(cand_hgb_n_rounds),
                    max_iter=45
                    if cand_hgb_max_iter is None
                    else int(cand_hgb_max_iter),
                    fold_x_fn=fold_x_fn,
                )
            ]
        return cand_hgb.score_cand_stacker_hgb_cal_heads_oof(
            x_cand,
            top_idx,
            base_lp_all,
            gt_k,
            has_gt,
            fold_of_step,
            song_of_step,
            eff_folds,
            hgb_mode=eff_hgb_mode,
            seed=base_seed,
            n_rounds=5 if cand_hgb_n_rounds is None else int(cand_hgb_n_rounds),
            max_iter=45 if cand_hgb_max_iter is None else int(cand_hgb_max_iter),
            fold_x_fn=fold_x_fn,
        )

    if eff_mode == "none":
        out_lp_all = base_lp_all.copy()
    elif eff_mode == "lin":
        out_lp_all = _run_neural_variant(False, (base_seed,))
    elif eff_mode == "mlp":
        out_lp_all = _run_neural_variant(True, mlp_seeds)
    elif eff_mode == "hgb":
        if cand_slsqp_heads and eff_hgb_mode == "dual_cal":
            gt_arrows_all = np.concatenate(
                [ch.arrow_codes for ch in ref_charts if ch.n_steps > 0]
            )
            out_lp_all = cand_seq.blend_oof_cand_heads_slsqp(
                _run_hgb_heads(), gt_arrows_all, fold_of_step, eff_folds
            )
        else:
            out_lp_all = _run_hgb_variant()
    elif eff_mode == "blend":
        lp_lin = _run_neural_variant(False, (base_seed,))
        lp_mlp = _run_neural_variant(True, mlp_seeds)
        if cand_slsqp_heads:
            gt_arrows_all = np.concatenate(
                [ch.arrow_codes for ch in ref_charts if ch.n_steps > 0]
            )
            out_lp_all = cand_seq.blend_oof_cand_heads_slsqp(
                [lp_lin, lp_mlp], gt_arrows_all, fold_of_step, eff_folds
            )
        else:
            p_blend = 0.35 * common.logits_to_probs(
                lp_lin
            ) + 0.65 * common.logits_to_probs(lp_mlp)
            out_lp_all = np.log(np.clip(p_blend, 1e-12, 1.0)).astype(np.float32)
    else:
        lp_lin = _run_neural_variant(False, (base_seed,))
        lp_mlp = _run_neural_variant(True, mlp_seeds)
        if cand_slsqp_heads:
            gt_arrows_all = np.concatenate(
                [ch.arrow_codes for ch in ref_charts if ch.n_steps > 0]
            )
            hgb_heads = _run_hgb_heads()
            out_lp_all = cand_seq.blend_oof_cand_heads_slsqp(
                [lp_lin, lp_mlp, *hgb_heads], gt_arrows_all, fold_of_step, eff_folds
            )
            del lp_lin, lp_mlp, hgb_heads
        else:
            lp_hgb = _run_hgb_variant()
            p_blend = 0.35 * common.logits_to_probs(
                lp_lin
            ) + 0.65 * common.logits_to_probs(lp_mlp)
            w_h = float(cand_hgb_weight)
            if cand_hgb_geo:
                lp_blend_norm = np.log(np.clip(p_blend, 1e-12, 1.0)).astype(np.float32)
                out_lp_all = (
                    (1.0 - w_h) * lp_blend_norm
                    + w_h * common.logits_to_log_probs(lp_hgb)
                ).astype(np.float32)
                del lp_blend_norm
            else:
                p_mix = (1.0 - w_h) * p_blend + w_h * common.logits_to_probs(lp_hgb)
                out_lp_all = np.log(np.clip(p_mix, 1e-12, 1.0)).astype(np.float32)
                del p_mix
            del lp_lin, lp_mlp, lp_hgb, p_blend

    if cand_seq_neural:
        cand_valid_all: np.ndarray | None = None
        if apply_valid_action_mask:
            valid_parts: list[np.ndarray] = []
            v_off = 0
            k_top = int(top_idx.shape[1])
            for ch in ref_charts:
                n = ch.n_steps
                if n == 0:
                    continue
                legal_k = np.empty((n, k_top), dtype=bool)
                for t_i in range(n):
                    legal_t = hold_state.valid_action_mask(
                        ch.hold_states[t_i], is_last_step=(t_i == n - 1)
                    )
                    legal_k[t_i] = legal_t[top_idx[v_off + t_i]]
                valid_parts.append(legal_k)
                v_off += n
            assert v_off == n_tot
            cand_valid_all = np.concatenate(valid_parts, axis=0)
        step_ctx = cand_features.build_cand_seq_step_context(
            ref_charts,
            x_cand,
            per_chart_model_logits,
            model_families=model_families,
        )
        lp_seq_neural = cand_seq.score_cand_seq_neural_oof(
            ref_charts,
            x_cand,
            step_ctx,
            top_idx,
            base_lp_all,
            gt_k,
            has_gt,
            fold_of_step,
            eff_folds,
            cand_valid_all=cand_valid_all,
            seed=base_seed + 131,
            epochs=int(cand_seq_epochs),
            seq_dim=int(cand_seq_dim),
            seq_device=cand_seq_device,
            fold_x_fn=fold_x_fn,
        )
        gt_arrows_all = np.concatenate(
            [ch.arrow_codes for ch in ref_charts if ch.n_steps > 0]
        )
        head_lps = (
            [base_lp_all, lp_seq_neural]
            if eff_mode == "none"
            else [base_lp_all, out_lp_all, lp_seq_neural]
        )
        out_lp_all = cand_seq.blend_oof_cand_heads_slsqp(
            head_lps, gt_arrows_all, fold_of_step, eff_folds
        )
        del lp_seq_neural, step_ctx

    out_charts: list[np.ndarray] = []
    off = 0
    for ch in ref_charts:
        n = ch.n_steps
        if n == 0:
            out_charts.append(
                np.zeros((0, constants.N_ARROW_CLASSES), dtype=np.float32)
            )
            continue
        logits_c = out_lp_all[off : off + n]
        if apply_valid_action_mask:
            p_c = postproc.apply_chart_valid_action_mask(
                ch, common.logits_to_probs(logits_c)
            )
            logits_c = np.log(np.clip(p_c, 1e-12, 1.0)).astype(np.float32)
        out_charts.append(logits_c)
        off += n
    assert off == n_tot
    return out_charts


__all__ = [
    "apply_oof_top16_cand_stacker",
]
