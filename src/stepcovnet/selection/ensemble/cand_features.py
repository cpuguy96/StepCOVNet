"""Top-K candidate feature engineering and Motif v3 family context builders."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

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

from stepcovnet.selection import (
    config,
    constants,
    datasets,
    hold_state,
)
from stepcovnet.selection.ensemble import common, postproc


class CandTopKStacker(nn.Module):
    """Zero-init candidate-space residual scorer ``alpha * base_lp + delta(xf)``."""

    def __init__(
        self, feat_dim: int, *, use_mlp: bool = False, mlp_hidden: int = 32
    ) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, dtype=torch.float32))
        self.lin = nn.Linear(int(feat_dim), 1, bias=False)
        nn.init.zeros_(self.lin.weight)
        self.mlp: nn.Sequential | None = None
        if use_mlp:
            eff_hidden = max(1, int(mlp_hidden))
            out_lin = nn.Linear(eff_hidden, 1)
            mlp = nn.Sequential(
                nn.Linear(int(feat_dim), eff_hidden),
                nn.GELU(),
                nn.Dropout(0.25),
                out_lin,
            )
            nn.init.zeros_(out_lin.weight)
            nn.init.zeros_(out_lin.bias)
            self.mlp = mlp

    def residual_delta(self, xf: torch.Tensor) -> torch.Tensor:
        """Compute residual score delta ``(B, K)`` excluding ``alpha * base_lp``."""
        delta = self.lin(xf).squeeze(-1)
        if self.mlp is not None:
            delta = delta + 0.5 * self.mlp(xf).squeeze(-1)
        return delta

    def forward(self, base_lp: torch.Tensor, xf: torch.Tensor) -> torch.Tensor:
        """Score Top-K candidates ``alpha * base_lp + residual_delta(xf)``."""
        return self.alpha * base_lp + self.residual_delta(xf)


def compute_cand_v3_family_slice(
    top_m_logp: np.ndarray,
    top_m_kind_lp: np.ndarray,
    top_lp_base: np.ndarray,
    cand_nk: np.ndarray,
    fam_groups: Sequence[Sequence[int]],
    model_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Compute the 18-column CandV3 per-family log-probability feature slice."""
    if model_weights is None:
        fam_lp = np.stack(
            [top_m_logp[:, :, idxs].mean(axis=-1) for idxs in fam_groups], axis=-1
        )
        fam_kind_lp = np.stack(
            [top_m_kind_lp[:, :, idxs].mean(axis=-1) for idxs in fam_groups],
            axis=-1,
        )
    else:
        fam_lp_parts: list[np.ndarray] = []
        fam_kind_parts: list[np.ndarray] = []
        for idxs in fam_groups:
            w_g = np.asarray(model_weights[idxs], dtype=np.float64)
            s_g = float(w_g.sum())
            u_g = (
                (w_g / s_g).astype(np.float32)
                if s_g > 1e-9
                else np.full((len(idxs),), 1.0 / float(len(idxs)), dtype=np.float32)
            )
            fam_lp_parts.append(top_m_logp[:, :, idxs] @ u_g)
            fam_kind_parts.append(top_m_kind_lp[:, :, idxs] @ u_g)
        fam_lp = np.stack(fam_lp_parts, axis=-1)
        fam_kind_lp = np.stack(fam_kind_parts, axis=-1)

    fam_mean_diff = fam_lp.mean(axis=-1) - top_lp_base
    fam_max_diff = fam_lp.max(axis=-1) - top_lp_base
    fam_std_lp = fam_lp.std(axis=-1)
    cols: list[np.ndarray] = []
    for ki in range(4):
        nk_mask = (cand_nk == ki).astype(np.float32)
        cols.append((nk_mask * fam_mean_diff)[:, :, None])
        cols.append((nk_mask * fam_max_diff)[:, :, None])
        cols.append((nk_mask * fam_std_lp)[:, :, None])
    cols.extend(
        [
            fam_mean_diff[:, :, None],
            fam_max_diff[:, :, None],
            fam_std_lp[:, :, None],
            fam_kind_lp.mean(axis=-1)[:, :, None],
            fam_kind_lp.max(axis=-1)[:, :, None],
            fam_kind_lp.std(axis=-1)[:, :, None],
        ]
    )
    return np.concatenate(cols, axis=-1).astype(np.float32)


def build_top16_cand_features(
    ref_charts: Sequence[datasets.SelectionChart],
    base_logits_list: Sequence[np.ndarray],
    per_chart_model_logits: Sequence[Sequence[np.ndarray]],
    *,
    feature_charts: Sequence[datasets.SelectionChart] | None = None,
    dataset_config: config.SelectionDatasetConfig | None = None,
    top_k: int = 16,
    knn_k: int = 16,
    knn_temp: float = 0.05,
    cand_v3: bool = False,
    cand_regime_feats: bool = False,
    model_families: Sequence[str] | None = None,
    collect_family_ctx_out: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly causal ``(N_total, K, F)`` Top-K v2/v3 candidate features."""
    k_val = max(2, min(int(top_k), constants.N_ARROW_CLASSES))
    kind_of_cls = np.asarray(constants.ARROW_TO_NOTE_KIND, dtype=np.int64)
    k4_tbl = constants.MIRROR_TABLES
    k4_orbit_id = np.min(k4_tbl, axis=0)
    f_charts = ref_charts if feature_charts is None else feature_charts
    eff_ds = (
        dataset_config
        if dataset_config is not None
        else config.SelectionDatasetConfig(
            training_index_path="",
            use_motif_v3_prev_cont=True,
        )
    )
    eff_radius = int(eff_ds.audio_radius)
    eff_fb_lag = (
        float(eff_ds.motif_fallback_min_lag_beats)
        if eff_ds.motif_fallback_min_lag_beats > 0.0
        else None
    )

    feat_parts: list[np.ndarray] = []
    idx_parts: list[np.ndarray] = []
    base_lp_parts: list[np.ndarray] = []
    gt_k_parts: list[np.ndarray] = []
    has_gt_parts: list[np.ndarray] = []
    want_fam_ctx = collect_family_ctx_out is not None and cand_v3
    ctx_logp_parts: list[np.ndarray] = []
    ctx_kind_lp_parts: list[np.ndarray] = []
    ctx_base_lp_parts: list[np.ndarray] = []
    ctx_nk_parts: list[np.ndarray] = []
    ctx_gt_prob_parts: list[np.ndarray] = []
    ctx_fam_groups: list[list[int]] | None = None
    fam_col_start = -1
    fam_col_end = -1

    for ch, f_ch, base_l, m_logits in zip(
        ref_charts, f_charts, base_logits_list, per_chart_model_logits, strict=True
    ):
        n = ch.n_steps
        if n == 0:
            continue
        base_probs_all = common.logits_to_probs(base_l)
        base_lp_all = np.log(np.clip(base_probs_all, 1e-9, 1.0)).astype(np.float32)
        top_idx = np.argpartition(-base_lp_all, k_val, axis=-1)[:, :k_val]
        row_idx = np.arange(n)[:, None]
        top_lp_raw = base_lp_all[row_idx, top_idx]
        ord_k = np.argsort(-top_lp_raw, axis=-1)
        top_idx = top_idx[row_idx, ord_k].astype(np.int64)
        top_lp_base = top_lp_raw[row_idx, ord_k].astype(np.float32)

        in_topk = top_idx == ch.arrow_codes[:, None]
        has_gt = in_topk.any(axis=-1)
        gt_k = np.argmax(in_topk, axis=-1).astype(np.int64)

        cand_nk = kind_of_cls[top_idx]
        m_cnt = len(m_logits)
        top_m_logp = np.empty((n, k_val, m_cnt), dtype=np.float32)
        top_m_prob = np.empty((n, k_val, m_cnt), dtype=np.float32)
        top_m_kind_lp = (
            np.empty((n, k_val, m_cnt), dtype=np.float32) if cand_v3 else None
        )
        m_argmax_cls = np.empty((n, m_cnt), dtype=np.int64) if cand_v3 else None
        gt_probs_c = np.empty((n, m_cnt), dtype=np.float32) if want_fam_ctx else None
        step_arange = np.arange(n) if want_fam_ctx else None
        for m_i, arr_m in enumerate(m_logits):
            pm = common.logits_to_probs(arr_m)
            lpm = np.log(np.clip(pm, 1e-9, 1.0))
            top_m_prob[:, :, m_i] = pm[row_idx, top_idx]
            top_m_logp[:, :, m_i] = lpm[row_idx, top_idx]
            if gt_probs_c is not None and step_arange is not None:
                gt_probs_c[:, m_i] = pm[step_arange, ch.arrow_codes]
            if top_m_kind_lp is not None and m_argmax_cls is not None:
                m_argmax_cls[:, m_i] = np.argmax(pm, axis=-1)
                kind_mass_m = np.empty((n, constants.N_NOTE_KINDS), dtype=np.float32)
                for k_i, cls_tup in enumerate(constants.NOTE_KIND_CLASS_INDICES):
                    kind_mass_m[:, k_i] = pm[:, cls_tup].sum(axis=-1)
                kind_lp_m = np.log(np.clip(kind_mass_m, 1e-9, 1.0))
                top_m_kind_lp[:, :, m_i] = kind_lp_m[row_idx, cand_nk]

        m_argmax_k = np.argmax(top_m_logp, axis=1)  # (N, M)
        frac_top1 = np.mean(
            m_argmax_k[:, None, :] == np.arange(k_val)[None, :, None],
            axis=-1,
            keepdims=True,
        ).astype(np.float32)
        t1_cls = top_idx[:, 0:1]
        prev_tok = np.zeros((n,), dtype=np.int64)
        is_first = np.zeros((n,), dtype=np.float32)
        is_first[0] = 1.0
        if n > 1:
            prev_tok[1:] = ch.arrow_codes[:-1]
        not_first = is_first[:, None] < 0.5
        prev_lr = ((prev_tok == 64) | (prev_tok == 1))[:, None] & not_first
        prev_du = ((prev_tok == 16) | (prev_tok == 4))[:, None] & not_first
        cand_l = top_idx == 64
        cand_d = top_idx == 16
        cand_u = top_idx == 4
        cand_r = top_idx == 1
        cand_lr = cand_l | cand_r
        cand_du = cand_d | cand_u
        dt_prev = np.log1p(np.maximum(0.0, ch.delta_beat_prev)).astype(np.float32)
        dt_next = np.log1p(np.maximum(0.0, ch.delta_beat_next)).astype(np.float32)

        fs = (
            ch.foot_stance
            if ch.foot_stance is not None
            else hold_state.compute_causal_foot_stance(
                ch.arrow_codes, ch.beats, ch.times_sec
            )
        ).astype(np.float32)
        acc = f_ch.get_mert_accent_features(radius=eff_radius).astype(np.float32)
        s2n = f_ch.get_sustain_to_next_features(radius=eff_radius).astype(np.float32)

        m_idx = f_ch.get_motif_index(
            min_lag_beats=eff_ds.motif_min_lag_beats,
            min_sim=eff_ds.motif_min_sim,
            top_k=eff_ds.active_motif_top_k,
            fallback_min_lag_beats=eff_fb_lag,
        )
        no_motif_match = (m_idx.match_idx < 0) | (
            m_idx.match_sim < float(eff_ds.motif_min_sim)
        )

        cf, ct, cv = f_ch.get_motif_v3_candidates(eff_ds, mirror_mode=0)
        cand_in_mv3 = np.zeros((n, k_val), dtype=np.float32)
        cand_mv3_sim = np.zeros((n, k_val), dtype=np.float32)
        cand_in_mv3_k0 = np.zeros((n, k_val), dtype=np.float32)
        cand_in_mv3_cont = np.zeros((n, k_val), dtype=np.float32)
        if ct.shape[1] > 0:
            match_4d = (top_idx[:, :, None, None] == ct[:, None, :, :]) & cv[
                :, None, :, None
            ]
            cand_in_mv3 = match_4d.any(axis=(2, 3)).astype(np.float32)
            sims_km = np.where(cv, cf[:, :, 1], 0.0)
            cand_mv3_sim = (
                np.where(match_4d.any(axis=3), sims_km[:, None, :], 0.0)
                .max(axis=2)
                .astype(np.float32)
            )
            cand_in_mv3_k0 = match_4d[:, :, 0, :].any(axis=-1).astype(np.float32)
            if ct.shape[1] > 2:
                cand_in_mv3_cont = (
                    match_4d[:, :, -2:, :].any(axis=(2, 3)).astype(np.float32)
                )

        p_knn_c = postproc.compute_chart_causal_knn_probs(
            ch,
            f_ch,
            base_probs_all,
            dataset_config=eff_ds,
            knn_k=knn_k,
            knn_temp=knn_temp,
        )
        p_knn_c = postproc.apply_chart_valid_action_mask(ch, p_knn_c)
        knn_cand_p = p_knn_c[row_idx, top_idx]

        digits_cand = constants.ARROW_TO_DIGITS[top_idx]  # (N, K, 4)
        cand_active = (digits_cand == 1) | (digits_cand == 2)  # (N, K, 4)
        same_l_panel = (
            (cand_active & (fs[:, None, 3:7] > 0.5)).any(axis=-1).astype(np.float32)
        )
        same_r_panel = (
            (cand_active & (fs[:, None, 7:11] > 0.5)).any(axis=-1).astype(np.float32)
        )
        last_l = fs[:, 0:1]
        last_r = fs[:, 1:2]

        cols = [
            top_lp_base[:, :, None],
            top_m_logp - top_lp_base[:, :, None],
            top_m_prob,
            top_m_logp.std(axis=-1, keepdims=True),
            top_m_logp.max(axis=-1, keepdims=True) - top_lp_base[:, :, None],
            frac_top1,
            *[(cand_nk == ki).astype(np.float32)[:, :, None] for ki in range(4)],
            *[
                (k4_tbl[m, t1_cls] == top_idx).astype(np.float32)[:, :, None]
                for m in (1, 2, 3)
            ],
            (prev_lr & cand_du).astype(np.float32)[:, :, None],
            (prev_du & cand_lr).astype(np.float32)[:, :, None],
            ((top_idx == prev_tok[:, None]) & not_first).astype(np.float32)[:, :, None],
            ((cand_nk == 1) * dt_prev[:, None]).astype(np.float32)[:, :, None],
            ((cand_nk == 2) * dt_next[:, None]).astype(np.float32)[:, :, None],
            # v2 candidate features (+22 columns): MotifV3+, foot_stance, s2n/accent, kNN.
            cand_in_mv3[:, :, None],
            cand_mv3_sim[:, :, None],
            cand_in_mv3_k0[:, :, None],
            cand_in_mv3_cont[:, :, None],
            (last_l * cand_l.astype(np.float32))[:, :, None],
            (last_r * cand_r.astype(np.float32))[:, :, None],
            (last_l * cand_r.astype(np.float32))[:, :, None],
            (last_r * cand_l.astype(np.float32))[:, :, None],
            same_l_panel[:, :, None],
            same_r_panel[:, :, None],
            (last_l * same_l_panel)[:, :, None],
            (last_r * same_r_panel)[:, :, None],
            (cand_du.astype(np.float32) * fs[:, 12:13])[:, :, None],
            ((cand_nk == 1).astype(np.float32) * fs[:, 13:14])[:, :, None],
            ((cand_nk == 2).astype(np.float32) * fs[:, 14:15])[:, :, None],
            ((cand_nk == 2).astype(np.float32) * s2n[:, 0:1])[:, :, None],
            ((cand_nk == 2).astype(np.float32) * s2n[:, 1:2])[:, :, None],
            ((cand_nk == 2).astype(np.float32) * s2n[:, 5:6])[:, :, None],
            ((cand_nk == 2).astype(np.float32) * acc[:, 2:3])[:, :, None],
            ((cand_nk == 1).astype(np.float32) * s2n[:, 0:1])[:, :, None],
            np.log1p(knn_cand_p * 10.0)[:, :, None],
            (no_motif_match[:, None] * knn_cand_p)[:, :, None],
        ]
        if cand_v3:
            assert top_m_kind_lp is not None
            if model_families is not None and len(model_families) == m_cnt:
                fam_map: dict[str, list[int]] = {}
                for m_i, fam_name in enumerate(model_families):
                    fam_key = str(fam_name).strip().lower()
                    fam_map.setdefault(fam_key, []).append(m_i)
                fam_groups = list(fam_map.values())
            else:
                fam_groups = [[m_i] for m_i in range(m_cnt)]

            fam_slice = compute_cand_v3_family_slice(
                top_m_logp,
                top_m_kind_lp,
                top_lp_base,
                cand_nk,
                fam_groups,
                model_weights=None,
            )
            if fam_col_start < 0:
                fam_col_start = int(sum(c.shape[-1] for c in cols))
                fam_col_end = fam_col_start + int(fam_slice.shape[-1])
            if want_fam_ctx and gt_probs_c is not None:
                ctx_fam_groups = fam_groups
                ctx_logp_parts.append(top_m_logp)
                ctx_kind_lp_parts.append(top_m_kind_lp)
                ctx_base_lp_parts.append(top_lp_base)
                ctx_nk_parts.append(cand_nk)
                ctx_gt_prob_parts.append(gt_probs_c)

            gt_nk = kind_of_cls[ch.arrow_codes]
            step_denom = np.maximum(np.arange(n, dtype=np.float32), 1.0)
            hist_hs_rate = np.zeros((n,), dtype=np.float32)
            hist_jmp_rate = np.zeros((n,), dtype=np.float32)
            if n > 1:
                hist_hs_rate[1:] = (
                    np.cumsum(gt_nk[:-1] == 2, dtype=np.float32) / step_denom[1:]
                )
                hist_jmp_rate[1:] = (
                    np.cumsum(gt_nk[:-1] == 1, dtype=np.float32) / step_denom[1:]
                )

            sib_idx = np.stack([k4_tbl[m, top_idx] for m in (1, 2, 3)], axis=-1)
            step_bc = np.arange(n, dtype=np.int64)[:, None, None]
            sib_lps = base_lp_all[step_bc, sib_idx]
            distinct_sib = sib_idx != top_idx[:, :, None]
            has_sib = distinct_sib.any(axis=-1)
            best_sib_lp = np.where(
                has_sib,
                np.where(distinct_sib, sib_lps, -30.0).max(axis=-1),
                top_lp_base,
            )
            k4_sib_margin = np.where(has_sib, top_lp_base - best_sib_lp, 0.0).astype(
                np.float32
            )
            k4_is_leader = ((top_lp_base >= best_sib_lp) & has_sib).astype(np.float32)

            all_orbit_idx = np.concatenate([top_idx[:, :, None], sib_idx], axis=-1)
            uniq_mask = np.ones_like(all_orbit_idx, dtype=bool)
            for j_col in range(1, 4):
                uniq_mask[:, :, j_col] = np.all(
                    all_orbit_idx[:, :, :j_col]
                    != all_orbit_idx[:, :, j_col : j_col + 1],
                    axis=-1,
                )
            orbit_lps = base_lp_all[step_bc, all_orbit_idx]
            orbit_lps_masked = np.where(uniq_mask, orbit_lps, -1e9)
            m_orb = orbit_lps_masked.max(axis=-1, keepdims=True)
            orbit_lse = (
                m_orb[:, :, 0]
                + np.log(np.sum(np.exp(orbit_lps_masked - m_orb), axis=-1))
            ).astype(np.float32)
            k4_orbit_excess = (orbit_lse - top_lp_base).astype(np.float32)
            gap_from_top1 = (top_lp_base - top_lp_base[:, 0:1]).astype(np.float32)
            assert m_argmax_cls is not None
            cand_orbit = k4_orbit_id[top_idx]
            m_orbit = k4_orbit_id[m_argmax_cls]
            k4_model_orbit_agree = np.mean(
                cand_orbit[:, :, None] == m_orbit[:, None, :], axis=-1
            ).astype(np.float32)
            k4_orbit_vs_top1_gap = (k4_model_orbit_agree - frac_top1[:, :, 0]).astype(
                np.float32
            )

            v3_cols: list[np.ndarray] = [fam_slice]
            for ki in range(4):
                nk_mask = (cand_nk == ki).astype(np.float32)
                v3_cols.append((hist_hs_rate[:, None] * nk_mask)[:, :, None])
                v3_cols.append((hist_jmp_rate[:, None] * nk_mask)[:, :, None])
            v3_cols.extend(
                [
                    k4_sib_margin[:, :, None],
                    k4_orbit_excess[:, :, None],
                    k4_is_leader[:, :, None],
                    gap_from_top1[:, :, None],
                    k4_model_orbit_agree[:, :, None],
                    k4_orbit_vs_top1_gap[:, :, None],
                ]
            )
            cols.extend(v3_cols)

        if cand_regime_feats:
            chart_progress = (
                np.linspace(0.0, 1.0, n, dtype=np.float32)
                if n > 1
                else np.zeros((1,), dtype=np.float32)
            )
            base_entropy = (
                -np.sum(
                    base_probs_all * np.log(np.clip(base_probs_all, 1e-12, 1.0)),
                    axis=-1,
                )
                / math.log(constants.N_ARROW_CLASSES)
            ).astype(np.float32)
            top1_top2_margin = (top_lp_base[:, 0] - top_lp_base[:, 1]).astype(
                np.float32
            )
            cols.extend(
                [
                    np.broadcast_to(chart_progress[:, None, None], (n, k_val, 1)),
                    np.broadcast_to(base_entropy[:, None, None], (n, k_val, 1)),
                    np.broadcast_to(top1_top2_margin[:, None, None], (n, k_val, 1)),
                ]
            )

        feat_parts.append(np.concatenate(cols, axis=-1).astype(np.float32))
        idx_parts.append(top_idx)
        base_lp_parts.append(base_lp_all)
        gt_k_parts.append(gt_k)
        has_gt_parts.append(has_gt)

    if want_fam_ctx and collect_family_ctx_out is not None and ctx_logp_parts:
        collect_family_ctx_out["top_m_logp"] = np.concatenate(ctx_logp_parts, axis=0)
        collect_family_ctx_out["top_m_kind_lp"] = np.concatenate(
            ctx_kind_lp_parts, axis=0
        )
        collect_family_ctx_out["top_lp_base"] = np.concatenate(
            ctx_base_lp_parts, axis=0
        )
        collect_family_ctx_out["cand_nk"] = np.concatenate(ctx_nk_parts, axis=0)
        collect_family_ctx_out["gt_probs"] = np.concatenate(ctx_gt_prob_parts, axis=0)
        collect_family_ctx_out["fam_groups"] = ctx_fam_groups
        collect_family_ctx_out["fam_col_start"] = fam_col_start
        collect_family_ctx_out["fam_col_end"] = fam_col_end

    return (
        np.concatenate(feat_parts, axis=0),
        np.concatenate(idx_parts, axis=0),
        np.concatenate(base_lp_parts, axis=0),
        np.concatenate(gt_k_parts, axis=0),
        np.concatenate(has_gt_parts, axis=0),
    )


def build_cand_seq_step_context(
    ref_charts: Sequence[datasets.SelectionChart],
    x_cand: np.ndarray,
    per_chart_model_logits: Sequence[Sequence[np.ndarray]],
    *,
    model_families: Sequence[str] | None = None,
) -> np.ndarray:
    """Build strictly causal step-level context features for sequence stacking.

    Each step row ``t`` depends solely on step ``t`` ensemble predictions and
    candidate statistics (never inspecting steps ``> t``).
    """
    n_tot, k_val, _ = x_cand.shape
    top_lp = x_cand[:, :, 0]
    top_lp_shift = top_lp - np.max(top_lp, axis=-1, keepdims=True)
    top_w = np.exp(top_lp_shift)
    top_w /= np.maximum(top_w.sum(axis=-1, keepdims=True), 1e-12)

    cand_xf = x_cand[:, :, 1:]
    pool_mean = np.sum(top_w[:, :, None] * cand_xf, axis=1)
    pool_var = np.sum(
        top_w[:, :, None] * (cand_xf - pool_mean[:, None, :]) ** 2, axis=1
    )
    pool_std = np.sqrt(np.maximum(pool_var, 0.0) + 1e-6)

    top1_top2_margin = (top_lp[:, 0] - top_lp[:, 1]).astype(np.float32)
    top5_idx = min(4, k_val - 1)
    top1_top5_margin = (top_lp[:, 0] - top_lp[:, top5_idx]).astype(np.float32)
    topk_mass = np.clip(np.exp(top_lp).sum(axis=-1), 0.0, 1.0).astype(np.float32)

    inv_log_c = 1.0 / math.log(float(constants.N_ARROW_CLASSES))
    fam_groups: list[list[int]] = []
    if model_families:
        by_fam: dict[str, list[int]] = {}
        for m_i, fam in enumerate(model_families):
            by_fam.setdefault(str(fam).strip().lower() or "model", []).append(m_i)
        if len(by_fam) >= 2:
            fam_groups = [idxs for idxs in by_fam.values() if idxs]

    chart_scalars: list[np.ndarray] = []
    for ch, m_logits in zip(ref_charts, per_chart_model_logits, strict=True):
        n = ch.n_steps
        if n == 0:
            continue
        progress = (
            np.linspace(0.0, 1.0, n, dtype=np.float32)
            if n > 1
            else np.zeros((1,), dtype=np.float32)
        )
        m_probs = np.stack(
            [common.logits_to_probs(arr_m) for arr_m in m_logits], axis=1
        )
        m_probs_clip = np.clip(m_probs, 1e-9, 1.0)
        m_ent = -np.sum(m_probs_clip * np.log(m_probs_clip), axis=-1) * inv_log_c
        ent_mean = m_ent.mean(axis=1).astype(np.float32)
        ent_std = m_ent.std(axis=1).astype(np.float32)
        mean_p = np.clip(m_probs.mean(axis=1), 1e-9, 1.0)
        mix_ent = (-np.sum(mean_p * np.log(mean_p), axis=-1) * inv_log_c).astype(
            np.float32
        )
        js_div = np.maximum(mix_ent - ent_mean, 0.0).astype(np.float32)
        argmax_m = np.argmax(m_probs, axis=-1)
        ens_top1 = np.argmax(mean_p, axis=-1)[:, None]
        top1_agree = np.mean(argmax_m == ens_top1, axis=1).astype(np.float32)
        if fam_groups:
            fam_p_list = [m_probs[:, grp, :].mean(axis=1) for grp in fam_groups]
            fam_stack = np.stack(fam_p_list, axis=1)
            row_idx = np.arange(n)
            fam_top1_p = fam_stack[row_idx, :, ens_top1[:, 0]]
            fam_spread = fam_top1_p.std(axis=1).astype(np.float32)
        else:
            fam_spread = np.zeros((n,), dtype=np.float32)
        chart_scalars.append(
            np.stack(
                [
                    progress,
                    mix_ent,
                    ent_mean,
                    ent_std,
                    js_div,
                    top1_agree,
                    fam_spread,
                ],
                axis=-1,
            ).astype(np.float32)
        )

    scalar_arr = (
        np.concatenate(chart_scalars, axis=0)
        if chart_scalars
        else np.zeros((0, 7), dtype=np.float32)
    )
    assert scalar_arr.shape[0] == n_tot
    return np.concatenate(
        [
            scalar_arr,
            top1_top2_margin[:, None],
            top1_top5_margin[:, None],
            topk_mass[:, None],
            pool_mean.astype(np.float32),
            pool_std.astype(np.float32),
        ],
        axis=-1,
    ).astype(np.float32)


__all__ = [
    "CandTopKStacker",
    "compute_cand_v3_family_slice",
    "build_top16_cand_features",
    "build_cand_seq_step_context",
]
