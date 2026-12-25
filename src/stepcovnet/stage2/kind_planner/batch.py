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
    song_muq: np.ndarray | None = None


def _prepare_chart_features(
    item: KindPlannerChartInput,
    *,
    use_stems48: bool,
    muq_disk_cache: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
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

    stems_beats = beats
    st_feats: np.ndarray | None = None
    if use_stems48:
        if item.stems48 is None:
            raise ValueError(
                "KindPlanner checkpoint requires stems48; pass beat_grid-aligned stems48 explicitly "
                "(never load GT-grid .stems48_44k.npy during live E2E)."
            )
        st_arr = np.asarray(item.stems48)
        if (
            st_arr.ndim != 3
            or int(st_arr.shape[1]) != 48
            or int(st_arr.shape[2]) != feat.STEMS48_44K_DIM
        ):
            raise ValueError(
                f"Expected beat_grid-aligned stems48 shape (n_beats, 48, "
                f"{feat.STEMS48_44K_DIM}), got {st_arr.shape!r}"
            )
        bt = getattr(item.beat_grid, "beat_times", None)
        if bt is not None and len(bt) > 0:
            if int(st_arr.shape[0]) != int(len(bt)):
                raise ValueError(
                    f"stems48 n_beats ({int(st_arr.shape[0])}) does not match "
                    f"beat_grid.n_beats ({int(len(bt))}); pass beat_grid-aligned stems48."
                )
            stems_beats = np.asarray(
                item.beat_grid.times_to_beats(t, anchor_time_sec=float(bt[0])),
                dtype=np.float64,
            )
        st_feats = feat.extract_stems48_step_features(st_arr, stems_beats)

    base_r = feat.extract_rhythm_features(
        beats,
        t,
        difficulty=item.difficulty,
        meter=float(item.meter),
        bpm=bpm,
        density=float(item.target_density),
    )
    sus_r = feat.extract_muq_sustain_scalars(muq_arr, t)
    rhythm = np.concatenate([base_r, sus_r], axis=1)
    n_frames = int(muq_arr.shape[0])
    f_idx = np.clip(
        np.rint(t / float(s2_const.MEL_HOP_SEC)).astype(np.int64),
        0,
        max(0, n_frames - 1),
    )
    muq_feats = feat.extract_muq_unique_frames(muq_arr, f_idx)
    return rhythm, muq_feats, st_feats


@torch.no_grad()
def predict_charts_kind_priors_and_posteriors_batched(
    ckpt_path: str | pathlib.Path,
    items: collections.abc.Sequence[KindPlannerChartInput],
    *,
    device: str | torch.device | None = None,
    batch_size: int = 32,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Run length-sorted batched Stage-2A inference matching per-chart outputs exactly."""
    n_items = len(items)
    if n_items == 0:
        return []
    results: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None] = [
        None
    ] * n_items
    non_empty_indices: list[tuple[int, int]] = []
    for idx, item in enumerate(items):
        n_steps = int(np.asarray(item.times_sec).size)
        if n_steps == 0:
            empty = np.zeros((0,), dtype=np.float32)
            results[idx] = (
                empty,
                empty,
                empty,
                np.zeros((0, kind_planner.STAGE2A_POSTERIOR_DIM), dtype=np.float32),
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
    model = kind_planner.load_kind_planner(ckpt_path, dev)
    use_stems48 = bool(model.cfg.use_stems48)
    muq_disk_cache: dict[str, np.ndarray] = {}

    non_empty: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray | None]] = []
    for idx, n_steps in non_empty_indices:
        rhythm, muq_feats, st_feats = _prepare_chart_features(
            items[idx],
            use_stems48=use_stems48,
            muq_disk_cache=muq_disk_cache,
        )
        non_empty.append((idx, n_steps, rhythm, muq_feats, st_feats))

    non_empty.sort(key=lambda tup: tup[1])
    bs_cap = max(1, int(batch_size))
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

        for b_i, (_orig_i, n_steps, r_arr, m_arr, st_arr) in enumerate(chunk):
            r_pad[b_i, :n_steps] = r_arr
            m_pad[b_i, :n_steps] = m_arr
            valid_pad[b_i, :n_steps] = True
            if s_pad is not None and st_arr is not None:
                s_pad[b_i, :n_steps] = st_arr

        r_t = torch.from_numpy(r_pad).to(dev)
        m_t = torch.from_numpy(m_pad).to(dev)
        v_t = torch.from_numpy(valid_pad).to(dev)
        s_t = torch.from_numpy(s_pad).to(dev) if s_pad is not None else None
        out = model(r_t, m_t, valid_mask=v_t, stems=s_t)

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
        for b_i, (orig_i, n_steps, _r, _m, _s) in enumerate(chunk):
            lp = log_p4_b[b_i, :n_steps]
            ha = logit_ha_b[b_i, :n_steps]
            lj = logit_jmp_b[b_i, :n_steps]
            p4 = np.exp(lp).astype(np.float32, copy=False)
            p_jmp = (
                1.0 / (1.0 + np.exp(-np.clip(lj.astype(np.float64), -40.0, 40.0)))
            ).astype(np.float32)
            posteriors = kind_planner.pack_stage2a_posteriors(lp, ha)
            results[orig_i] = (p4[:, 2], p4[:, 3], p_jmp, posteriors)

    return [r for r in results if r is not None]


__all__ = [
    "KindPlannerChartInput",
    "predict_charts_kind_priors_and_posteriors_batched",
]
