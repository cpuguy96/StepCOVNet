"""Stage-1 auxiliary probability features and NPZ alignment for the meta-stacker."""

from __future__ import annotations

import collections.abc
import pathlib

import numpy as np

from stepcovnet.stacking.meta_stacker_features import constants as feat_const
from stepcovnet.stage2 import datasets

__all__ = [
    "align_stage1_npz_aux_probs",
    "compute_stage1_aux_extras_seq",
    "compute_stage1_aux_extras_step",
    "sanitize_stage1_aux_array",
]

_PROB_EPS = 1e-5
_LOGIT_SCALE = 6.0


def _scaled_logit(probs: np.ndarray) -> np.ndarray:
    """Map probabilities in ``[0, 1]`` to bounded log-odds divided by 6."""
    p = np.clip(probs, _PROB_EPS, 1.0 - _PROB_EPS)
    return np.log(p / (1.0 - p)) / _LOGIT_SCALE


def sanitize_stage1_aux_array(
    stage1_aux_probs: np.ndarray | None,
    *,
    expected_leading: tuple[int, ...],
) -> np.ndarray:
    """Normalize optional Stage-1 ``(..., 3)`` ``[p_jump, p_hs, p_he]`` array."""
    shape = (*expected_leading, feat_const.STAGE1_AUX_INPUT_DIM)
    if stage1_aux_probs is None:
        return np.zeros(shape, dtype=np.float32)
    arr = np.asarray(stage1_aux_probs, dtype=np.float32)
    if arr.shape != shape:
        raise ValueError(f"Expected stage1_aux_probs shape {shape}, got {arr.shape}")
    return np.clip(np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)


def compute_stage1_aux_extras_step(
    base_p: np.ndarray,
    top_idx: np.ndarray,
    stage1_aux_probs: np.ndarray | None,
    *,
    mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute single-step Stage-1 aux candidate and step scalar features."""
    eff_mode = feat_const.normalize_stage1_aux_mode(mode)
    if eff_mode == "none":
        k_val = int(top_idx.shape[0])
        return (
            np.zeros((k_val, 0), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )
    aux = sanitize_stage1_aux_array(stage1_aux_probs, expected_leading=()).astype(
        np.float64
    )
    nk_oh = feat_const._NOTE_KIND_ONEHOT.astype(np.float64)
    nk_base = np.clip(base_p @ nk_oh, 1e-9, 1.0)
    cand_nk_oh = nk_oh[top_idx]  # (K, 5)

    p_jump, p_hs, p_he = float(aux[0]), float(aux[1]), float(aux[2])
    lj = float(_scaled_logit(np.asarray(p_jump, dtype=np.float64)))
    if eff_mode == "jump":
        is_jmp = cand_nk_oh[:, 1]
        gap_j = p_jump - float(nk_base[1])
        cand_extra = np.stack(
            [is_jmp * p_jump, is_jmp * lj, is_jmp * gap_j], axis=-1
        ).astype(np.float32)
        step_extra = np.array([p_jump, lj, gap_j], dtype=np.float32)
        return cand_extra, step_extra

    lhs = float(_scaled_logit(np.asarray(p_hs, dtype=np.float64)))
    lhe = float(_scaled_logit(np.asarray(p_he, dtype=np.float64)))
    p_tap = float(np.clip(1.0 - p_jump - p_hs - p_he, _PROB_EPS, 1.0 - _PROB_EPS))
    ltap = float(_scaled_logit(np.asarray(p_tap, dtype=np.float64)))
    s1_nk = np.array([p_tap, p_jump, p_hs, p_he, 0.0], dtype=np.float64)
    s1_nk_logit = np.array([ltap, lj, lhs, lhe, 0.0], dtype=np.float64)

    cand_s1_p = cand_nk_oh @ s1_nk
    cand_s1_l = cand_nk_oh @ s1_nk_logit
    cand_s2_p = cand_nk_oh @ nk_base
    cand_extra = np.stack(
        [cand_s1_p, cand_s1_l, cand_s1_p - cand_s2_p], axis=-1
    ).astype(np.float32)
    step_extra = np.array(
        [
            p_jump,
            lj,
            p_jump - float(nk_base[1]),
            p_hs,
            lhs,
            p_hs - float(nk_base[2]),
            p_he,
            lhe,
            p_he - float(nk_base[3]),
        ],
        dtype=np.float32,
    )
    return cand_extra, step_extra


def compute_stage1_aux_extras_seq(
    base_p: np.ndarray,
    top_idx: np.ndarray,
    stage1_aux_probs: np.ndarray | None,
    *,
    mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute vectorized ``(T, K, C_s1)`` and ``(T, S_s1)`` Stage-1 aux features."""
    eff_mode = feat_const.normalize_stage1_aux_mode(mode)
    n_steps = int(top_idx.shape[0])
    k_val = int(top_idx.shape[1])
    if eff_mode == "none":
        return (
            np.zeros((n_steps, k_val, 0), dtype=np.float32),
            np.zeros((n_steps, 0), dtype=np.float32),
        )
    aux = sanitize_stage1_aux_array(
        stage1_aux_probs, expected_leading=(n_steps,)
    ).astype(np.float64)
    nk_oh = feat_const._NOTE_KIND_ONEHOT.astype(np.float64)
    nk_base = np.clip(base_p @ nk_oh, 1e-9, 1.0)  # (T, 5)
    cand_nk_oh = nk_oh[top_idx]  # (T, K, 5)

    p_jump = aux[:, 0]
    p_hs = aux[:, 1]
    p_he = aux[:, 2]
    lj = _scaled_logit(p_jump)

    if eff_mode == "jump":
        is_jmp = cand_nk_oh[:, :, 1]  # (T, K)
        gap_j = p_jump - nk_base[:, 1]
        cand_extra = np.stack(
            [
                is_jmp * p_jump[:, None],
                is_jmp * lj[:, None],
                is_jmp * gap_j[:, None],
            ],
            axis=-1,
        ).astype(np.float32)
        step_extra = np.stack([p_jump, lj, gap_j], axis=-1).astype(np.float32)
        return cand_extra, step_extra

    lhs = _scaled_logit(p_hs)
    lhe = _scaled_logit(p_he)
    p_tap = np.clip(1.0 - p_jump - p_hs - p_he, _PROB_EPS, 1.0 - _PROB_EPS)
    ltap = _scaled_logit(p_tap)
    zeros_t = np.zeros((n_steps,), dtype=np.float64)
    s1_nk = np.stack([p_tap, p_jump, p_hs, p_he, zeros_t], axis=-1)  # (T, 5)
    s1_nk_logit = np.stack([ltap, lj, lhs, lhe, zeros_t], axis=-1)  # (T, 5)

    cand_s1_p = np.einsum("tkf,tf->tk", cand_nk_oh, s1_nk)
    cand_s1_l = np.einsum("tkf,tf->tk", cand_nk_oh, s1_nk_logit)
    cand_s2_p = np.einsum("tkf,tf->tk", cand_nk_oh, nk_base)
    cand_extra = np.stack(
        [cand_s1_p, cand_s1_l, cand_s1_p - cand_s2_p], axis=-1
    ).astype(np.float32)
    step_extra = np.stack(
        [
            p_jump,
            lj,
            p_jump - nk_base[:, 1],
            p_hs,
            lhs,
            p_hs - nk_base[:, 2],
            p_he,
            lhe,
            p_he - nk_base[:, 3],
        ],
        axis=-1,
    ).astype(np.float32)
    return cand_extra, step_extra


def _load_weighted_npz_group(
    npz_paths: collections.abc.Sequence[str | pathlib.Path],
    weights: collections.abc.Sequence[float] | None,
) -> tuple[
    list[dict[str, np.ndarray]],
    list[dict[tuple[str, str, int], tuple[int, int, int]]],
    np.ndarray,
]:
    """Load Stage-1 ``val_probs*.npz`` files with normalized blend weights."""
    paths = [pathlib.Path(p) for p in npz_paths]
    if not paths:
        return [], [], np.zeros((0,), dtype=np.float64)
    if weights is None:
        w = np.full((len(paths),), 1.0 / float(len(paths)), dtype=np.float64)
    else:
        w = np.asarray([float(x) for x in weights], dtype=np.float64)
        if w.shape != (len(paths),) or float(w.sum()) <= 0.0:
            raise ValueError("Stage-1 aux weights must match npz count and sum > 0")
        w = w / float(w.sum())
    loaded: list[dict[str, np.ndarray]] = []
    maps: list[dict[tuple[str, str, int], tuple[int, int, int]]] = []
    for p in paths:
        with np.load(p) as data:
            arrays = {k: data[k] for k in data.files}
        offs = arrays["chart_offsets"]
        chart_map: dict[tuple[str, str, int], tuple[int, int, int]] = {}
        for i, (sk, diff, meter, nb) in enumerate(
            zip(
                arrays["song_keys"],
                arrays["difficulties"],
                arrays["meters"],
                arrays["n_beats"],
                strict=True,
            )
        ):
            chart_map[(str(sk), str(diff).lower(), int(meter))] = (
                int(offs[i]),
                int(offs[i + 1]),
                int(nb),
            )
        loaded.append(arrays)
        maps.append(chart_map)
    return loaded, maps, w


def align_stage1_npz_aux_probs(
    charts: collections.abc.Sequence[datasets.SelectionChart],
    *,
    jump_npz_paths: collections.abc.Sequence[str | pathlib.Path] = (),
    hold_npz_paths: collections.abc.Sequence[str | pathlib.Path] = (),
    jump_weights: collections.abc.Sequence[float] | None = None,
    hold_weights: collections.abc.Sequence[float] | None = None,
) -> list[np.ndarray]:
    """Align Stage-1 ``val_probs*.npz`` ``(n_beats, 48)`` heads onto Stage-2 steps.

    Returns one ``(T, 3)`` float32 array ``[p_jump, p_hold_start, p_hold_end]``
    per chart in ``charts``.
    """
    j_arrs, j_maps, j_w = _load_weighted_npz_group(jump_npz_paths, jump_weights)
    h_arrs, h_maps, h_w = _load_weighted_npz_group(hold_npz_paths, hold_weights)

    out: list[np.ndarray] = []
    for ch in charts:
        n_steps = int(ch.n_steps)
        aux = np.zeros((n_steps, feat_const.STAGE1_AUX_INPUT_DIM), dtype=np.float32)
        if n_steps == 0:
            out.append(aux)
            continue
        key = (str(ch.song_key), str(ch.difficulty).lower(), int(ch.meter))
        raw_slots = np.rint(np.asarray(ch.beats, dtype=np.float64) * 48.0).astype(
            np.int64
        )
        s_idx = raw_slots % 48

        if j_arrs:
            pj = np.zeros((n_steps,), dtype=np.float64)
            for arrs, cmap, w_i in zip(j_arrs, j_maps, j_w, strict=True):
                if key not in cmap:
                    raise KeyError(f"Chart {key} missing from Stage-1 jump_probs NPZ")
                s0, s1, nb = cmap[key]
                b_idx = np.clip(raw_slots // 48, 0, max(0, nb - 1))
                pj += float(w_i) * arrs["jump_probs"][s0:s1][b_idx, s_idx].astype(
                    np.float64
                )
            aux[:, 0] = np.clip(pj, 0.0, 1.0).astype(np.float32)

        if h_arrs:
            phs = np.zeros((n_steps,), dtype=np.float64)
            phe = np.zeros((n_steps,), dtype=np.float64)
            for arrs, cmap, w_i in zip(h_arrs, h_maps, h_w, strict=True):
                if key not in cmap:
                    raise KeyError(f"Chart {key} missing from Stage-1 hold_probs NPZ")
                s0, s1, nb = cmap[key]
                b_idx = np.clip(raw_slots // 48, 0, max(0, nb - 1))
                phs += float(w_i) * arrs["hold_start_probs"][s0:s1][
                    b_idx, s_idx
                ].astype(np.float64)
                phe += float(w_i) * arrs["hold_end_probs"][s0:s1][b_idx, s_idx].astype(
                    np.float64
                )
            aux[:, 1] = np.clip(phs, 0.0, 1.0).astype(np.float32)
            aux[:, 2] = np.clip(phe, 0.0, 1.0).astype(np.float32)
        out.append(aux)
    return out
