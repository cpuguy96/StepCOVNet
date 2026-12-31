"""Batched full-song Stage-2A inference over multi-chart superbatches."""

from __future__ import annotations

import collections.abc
import dataclasses
import pathlib
from typing import Any

import numpy as np
import torch
from torch.nn import functional as fn

from stepcovnet.stage2 import constants as s2_const
from stepcovnet.stage2 import kind_planner
from stepcovnet.stage2.kind_planner import features as feat


@dataclasses.dataclass(frozen=True)
class KindPlannerChartInput:
    """Inputs for one chart in :func:`predict_charts_kind_priors_and_posteriors_batched`."""

    times_sec: np.ndarray
    beat_grid: Any
    audio_path: str | pathlib.Path
    difficulty: str
    meter: float
    target_density: float
    stems48: np.ndarray | None = None
    accomp_hpss48: np.ndarray | None = None
    spectral48_44k: np.ndarray | None = None
    song_muq: np.ndarray | None = None


@dataclasses.dataclass(frozen=True)
class KindPlannerPrediction:
    """Full batched prediction for one chart including optional chart-level rates."""

    p_hs: np.ndarray
    p_he: np.ndarray
    p_jump: np.ndarray
    posteriors: np.ndarray
    predicted_chart_rates: tuple[float, float] | None = None


def _resolve_slot48_beats(
    beat_grid: Any,
    times_sec: np.ndarray,
    default_beats: np.ndarray,
) -> np.ndarray:
    bt = getattr(beat_grid, "beat_times", None)
    if bt is not None and len(bt) > 0:
        return np.asarray(
            beat_grid.times_to_beats(times_sec, anchor_time_sec=float(bt[0])),
            dtype=np.float64,
        )
    return default_beats


def _prepare_chart_features(
    item: KindPlannerChartInput,
    *,
    use_stems48: bool,
    use_accomp_hpss48: bool,
    use_spectral48_44k: bool,
    drop_raw_meter: bool,
    use_pack_invariant_rhythm: bool,
    muq_disk_cache: dict[str, np.ndarray],
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
]:
    t = np.asarray(item.times_sec, dtype=np.float64).reshape(-1)
    beats = np.asarray(item.beat_grid.times_to_beats(t), dtype=np.float64)
    bpm = float(item.beat_grid.bpm)
    if item.song_muq is None:
        ap_key = str(pathlib.Path(item.audio_path).resolve())
        muq_arr = muq_disk_cache.get(ap_key)
        if muq_arr is None:
            muq_path = feat.resolve_muq_path(item.audio_path)
            if muq_path is None:
                raise FileNotFoundError(f"Missing .muq.npy for {item.audio_path}")
            muq_arr = np.load(muq_path)
            muq_disk_cache[ap_key] = muq_arr
    else:
        muq_arr = (
            np.asarray(item.song_muq, dtype=np.float32).mean(axis=1)
            if item.song_muq.ndim == 3
            else item.song_muq
        )

    slot_beats = (
        _resolve_slot48_beats(item.beat_grid, t, beats)
        if (use_stems48 or use_accomp_hpss48 or use_spectral48_44k)
        else beats
    )
    st_feats: np.ndarray | None = None
    if use_stems48:
        if item.stems48 is None:
            raise ValueError(
                "KindPlanner checkpoint requires stems48; pass beat_grid-aligned stems48 explicitly "
                "(never load GT-grid .stems48_44k.npy during live E2E)."
            )
        st_arr = kind_planner.model._validate_slot48_array(
            item.stems48,
            name="stems48",
            expected_channels=feat.STEMS48_44K_DIM,
            beat_grid=item.beat_grid,
        )
        st_feats = feat.extract_stems48_step_features(st_arr, slot_beats)

    hp_feats: np.ndarray | None = None
    if use_accomp_hpss48:
        if item.accomp_hpss48 is None:
            raise ValueError(
                "KindPlanner checkpoint requires accomp_hpss48; pass beat_grid-aligned "
                "accomp_hpss48 explicitly (never load GT-grid .accomp_hpss48.npy during live E2E)."
            )
        hp_arr = kind_planner.model._validate_slot48_array(
            item.accomp_hpss48,
            name="accomp_hpss48",
            expected_channels=feat.ACCOMP_HPSS48_DIM,
            beat_grid=item.beat_grid,
        )
        hp_feats = feat.extract_accomp_hpss48_step_features(hp_arr, slot_beats)

    sp_feats: np.ndarray | None = None
    if use_spectral48_44k:
        if item.spectral48_44k is None:
            raise ValueError(
                "KindPlanner checkpoint requires spectral48_44k; pass beat_grid-aligned "
                "spectral48_44k explicitly (never load GT-grid .spectral48_44k.npy during live E2E)."
            )
        sp_arr = kind_planner.model._validate_slot48_array(
            item.spectral48_44k,
            name="spectral48_44k",
            expected_channels=feat.SPECTRAL48_44K_DIM,
            beat_grid=item.beat_grid,
        )
        sp_feats = feat.extract_spectral48_44k_step_features(sp_arr, slot_beats)

    rhythm = feat.build_step_rhythm_matrix(
        beats,
        t,
        muq_arr,
        difficulty=item.difficulty,
        meter=float(item.meter),
        bpm=bpm,
        density=float(item.target_density),
        drop_raw_meter=drop_raw_meter,
        use_pack_invariant_rhythm=use_pack_invariant_rhythm,
    )
    n_frames = int(muq_arr.shape[0])
    f_idx = np.clip(
        np.rint(t / float(s2_const.MEL_HOP_SEC)).astype(np.int64),
        0,
        max(0, n_frames - 1),
    )
    muq_feats = feat.extract_muq_unique_frames(muq_arr, f_idx)
    return rhythm, muq_feats, st_feats, hp_feats, sp_feats


def _run_single_model_raw_batched(
    ckpt_path: str | pathlib.Path,
    items: collections.abc.Sequence[KindPlannerChartInput],
    non_empty_indices: list[tuple[int, int]],
    *,
    dev: torch.device,
    batch_size: int,
    muq_disk_cache: dict[str, np.ndarray],
) -> dict[
    int,
    tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float] | None],
]:
    """Run one Stage-2A checkpoint over non-empty items returning raw logits/rates."""
    model = kind_planner.load_kind_planner(ckpt_path, dev)
    use_stems48 = bool(model.cfg.use_stems48)
    use_accomp_hpss48 = bool(model.cfg.use_accomp_hpss48)
    use_spectral48_44k = bool(model.cfg.use_spectral48_44k)
    drop_raw_meter = bool(model.cfg.drop_raw_meter)
    use_pack_invariant_rhythm = bool(model.cfg.use_pack_invariant_rhythm)

    non_empty: list[
        tuple[
            int,
            int,
            np.ndarray,
            np.ndarray,
            np.ndarray | None,
            np.ndarray | None,
            np.ndarray | None,
        ]
    ] = []
    for idx, n_steps in non_empty_indices:
        rhythm, muq_feats, st_feats, hp_feats, sp_feats = _prepare_chart_features(
            items[idx],
            use_stems48=use_stems48,
            use_accomp_hpss48=use_accomp_hpss48,
            use_spectral48_44k=use_spectral48_44k,
            drop_raw_meter=drop_raw_meter,
            use_pack_invariant_rhythm=use_pack_invariant_rhythm,
            muq_disk_cache=muq_disk_cache,
        )
        non_empty.append(
            (idx, n_steps, rhythm, muq_feats, st_feats, hp_feats, sp_feats)
        )

    non_empty.sort(key=lambda tup: tup[1])
    bs_cap = max(1, int(batch_size))
    raw_by_idx: dict[
        int,
        tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float] | None],
    ] = {}
    for start in range(0, len(non_empty), bs_cap):
        chunk = non_empty[start : start + bs_cap]
        bsz = len(chunk)
        max_len = max(c[1] for c in chunk)
        r_dim = int(chunk[0][2].shape[1])
        m_dim = int(chunk[0][3].shape[1])

        r_pad = np.zeros((bsz, max_len, r_dim), dtype=np.float32)
        m_pad = np.zeros((bsz, max_len, m_dim), dtype=np.float32)
        valid_pad = np.zeros((bsz, max_len), dtype=np.bool_)
        s_pad: np.ndarray | None = None
        if use_stems48:
            first_st = chunk[0][4]
            assert first_st is not None
            s_pad = np.zeros((bsz, max_len, int(first_st.shape[1])), dtype=np.float32)
        h_pad: np.ndarray | None = None
        if use_accomp_hpss48:
            first_hp = chunk[0][5]
            assert first_hp is not None
            h_pad = np.zeros((bsz, max_len, int(first_hp.shape[1])), dtype=np.float32)
        sp_pad: np.ndarray | None = None
        if use_spectral48_44k:
            first_sp = chunk[0][6]
            assert first_sp is not None
            sp_pad = np.zeros((bsz, max_len, int(first_sp.shape[1])), dtype=np.float32)

        for b_i, (_orig_i, n_steps, r_arr, m_arr, st_arr, hp_arr, sp_arr) in enumerate(
            chunk
        ):
            r_pad[b_i, :n_steps] = r_arr
            m_pad[b_i, :n_steps] = m_arr
            valid_pad[b_i, :n_steps] = True
            if s_pad is not None and st_arr is not None:
                s_pad[b_i, :n_steps] = st_arr
            if h_pad is not None and hp_arr is not None:
                h_pad[b_i, :n_steps] = hp_arr
            if sp_pad is not None and sp_arr is not None:
                sp_pad[b_i, :n_steps] = sp_arr

        r_t = torch.from_numpy(r_pad).to(dev)
        m_t = torch.from_numpy(m_pad).to(dev)
        v_t = torch.from_numpy(valid_pad).to(dev)
        s_t = torch.from_numpy(s_pad).to(dev) if s_pad is not None else None
        h_t = torch.from_numpy(h_pad).to(dev) if h_pad is not None else None
        sp_t = torch.from_numpy(sp_pad).to(dev) if sp_pad is not None else None
        out = model(r_t, m_t, valid_mask=v_t, stems=s_t, accomp_hpss=h_t, spectral=sp_t)

        log_p4_b = (
            fn.log_softmax(out["kind_logits"].float(), dim=-1)
            .cpu()
            .numpy()
            .astype(np.float32, copy=False)
        )
        logit_ha_b = (
            out["hold_active_logits"]
            .float()
            .cpu()
            .numpy()
            .astype(np.float32, copy=False)
        )
        logit_jmp_b = (
            out["is_jump_logits"].float().cpu().numpy().astype(np.float32, copy=False)
        )
        chart_rates_b: np.ndarray | None = None
        if "chart_rate_logits" in out:
            chart_rates_b = (
                torch.sigmoid(out["chart_rate_logits"].float()).cpu().numpy()
            )
        for b_i, (orig_i, n_steps, _r, _m, _s, _h, _sp) in enumerate(chunk):
            cr = (
                (float(chart_rates_b[b_i, 0]), float(chart_rates_b[b_i, 1]))
                if chart_rates_b is not None
                else None
            )
            raw_by_idx[orig_i] = (
                log_p4_b[b_i, :n_steps],
                logit_ha_b[b_i, :n_steps],
                logit_jmp_b[b_i, :n_steps],
                cr,
            )
    return raw_by_idx


@torch.no_grad()
def predict_charts_kind_outputs_batched(
    ckpt_path: str | pathlib.Path | collections.abc.Sequence[str | pathlib.Path],
    items: collections.abc.Sequence[KindPlannerChartInput],
    *,
    device: str | torch.device | None = None,
    batch_size: int = 32,
    weights: collections.abc.Sequence[float] | None = None,
) -> list[KindPlannerPrediction]:
    """Run length-sorted batched Stage-2A inference (single model or ensemble).

    When multiple checkpoints are provided, runs each member sequentially while
    sharing ``muq_disk_cache`` across members and blends outputs in probability
    space with normalized ``weights``. Single-model calls keep the bit-exact
    unblended fast path.
    """
    paths, norm_weights = kind_planner.model._resolve_ckpt_paths_arg(ckpt_path, weights)
    if not paths:
        raise ValueError("ckpt_path must specify at least one Stage-2A checkpoint")
    n_items = len(items)
    if n_items == 0:
        return []
    results: list[KindPlannerPrediction | None] = [None] * n_items
    non_empty_indices: list[tuple[int, int]] = []
    for idx, item in enumerate(items):
        n_steps = int(np.asarray(item.times_sec).size)
        if n_steps == 0:
            empty = np.zeros((0,), dtype=np.float32)
            results[idx] = KindPlannerPrediction(
                p_hs=empty,
                p_he=empty,
                p_jump=empty,
                posteriors=np.zeros(
                    (0, kind_planner.STAGE2A_POSTERIOR_DIM), dtype=np.float32
                ),
                predicted_chart_rates=None,
            )
        else:
            non_empty_indices.append((idx, n_steps))
    if not non_empty_indices:
        return [r for r in results if r is not None]

    dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    muq_disk_cache: dict[str, np.ndarray] = {}
    if len(paths) == 1:
        raw_single = _run_single_model_raw_batched(
            paths[0],
            items,
            non_empty_indices,
            dev=dev,
            batch_size=batch_size,
            muq_disk_cache=muq_disk_cache,
        )
        for orig_i, (lp, ha, lj, cr) in raw_single.items():
            p4 = np.exp(lp).astype(np.float32, copy=False)
            p_jmp = kind_planner.model._sigmoid_f64(lj).astype(np.float32)
            posteriors = kind_planner.pack_stage2a_posteriors(lp, ha)
            results[orig_i] = KindPlannerPrediction(
                p_hs=p4[:, 2],
                p_he=p4[:, 3],
                p_jump=p_jmp,
                posteriors=posteriors,
                predicted_chart_rates=cr,
            )
        return [r for r in results if r is not None]

    member_raw_dicts = [
        _run_single_model_raw_batched(
            member_path,
            items,
            non_empty_indices,
            dev=dev,
            batch_size=batch_size,
            muq_disk_cache=muq_disk_cache,
        )
        for member_path in paths
    ]
    for orig_i, _n_steps in non_empty_indices:
        p_hs, p_he, p_jmp, posteriors, cr = (
            kind_planner.model._blend_kind_planner_outputs(
                [md[orig_i] for md in member_raw_dicts],
                norm_weights,
            )
        )
        results[orig_i] = KindPlannerPrediction(
            p_hs=p_hs,
            p_he=p_he,
            p_jump=p_jmp,
            posteriors=posteriors,
            predicted_chart_rates=cr,
        )
    return [r for r in results if r is not None]


@torch.no_grad()
def predict_charts_kind_priors_and_posteriors_batched(
    ckpt_path: str | pathlib.Path | collections.abc.Sequence[str | pathlib.Path],
    items: collections.abc.Sequence[KindPlannerChartInput],
    *,
    device: str | torch.device | None = None,
    batch_size: int = 32,
    weights: collections.abc.Sequence[float] | None = None,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Run length-sorted batched Stage-2A inference matching per-chart outputs."""
    preds = predict_charts_kind_outputs_batched(
        ckpt_path, items, device=device, batch_size=batch_size, weights=weights
    )
    return [(p.p_hs, p.p_he, p.p_jump, p.posteriors) for p in preds]


__all__ = [
    "KindPlannerChartInput",
    "KindPlannerPrediction",
    "predict_charts_kind_outputs_batched",
    "predict_charts_kind_priors_and_posteriors_batched",
]
