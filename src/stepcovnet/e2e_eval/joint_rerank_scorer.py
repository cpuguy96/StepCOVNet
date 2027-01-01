"""Real Stage-2 GPU WindowBatchScorer and onset reranking hook for E2E eval."""

from __future__ import annotations

import logging
import pathlib
from typing import Any

import numpy as np
import torch

from stepcovnet import beat_tracking, runtime
from stepcovnet.e2e_eval import joint_rerank_align, types
from stepcovnet.generator import (
    arrow_models,
    joint_rerank,
    joint_rerank_types,
    selection_audio,
)
from stepcovnet.stage1 import constants as stage1_constants
from stepcovnet.stage2 import config as selection_config
from stepcovnet.stage2 import constants as stage2_constants
from stepcovnet.stage2 import datasets as selection_datasets
from stepcovnet.stage2 import hold_state
from stepcovnet.stage2.evaluation import batch_dispatch

logger = logging.getLogger(__name__)
_SLOTS_PER_BEAT = int(stage1_constants.N_SLOTS)
_DEFAULT_MAX_HISTORY_STEPS = 64
_apply_window_deltas_to_onsets = joint_rerank_align.apply_window_deltas_to_onsets
align_reranked_aux_probs = joint_rerank_align.align_reranked_aux_probs


def _resolve_surrogate_members(
    arrow_model: Any, top_m: int
) -> (
    tuple[
        list[tuple[torch.nn.Module, selection_config.SelectionExperimentConfig]],
        np.ndarray,
    ]
    | None
):
    """Select top-M highest-weight Stage-2 members (or single model) for reranking."""
    if arrow_model is None:
        return None
    ens = arrow_models.unpack_selection_arrow_ensemble(arrow_model)
    if ens is not None:
        if not ens.members:
            return None
        keep_idx, norm_w = joint_rerank.select_top_m_surrogate_members(
            ens.weights, top_m=top_m
        )
        pairs = [
            (ens.members[int(i)].model, ens.members[int(i)].experiment)
            for i in keep_idx
        ]
        return pairs, norm_w
    single = arrow_models.unpack_selection_arrow_model(arrow_model)
    return ([single], np.array([1.0], dtype=np.float64)) if single is not None else None


def _beats_to_times(
    beat_grid: beat_tracking.BeatGrid | None, beats: np.ndarray, fallback_bpm: float
) -> np.ndarray:
    """Convert beat coordinates aligned with ``beat_times`` to seconds."""
    b_arr = np.asarray(beats, dtype=np.float64)
    if b_arr.size == 0:
        return np.zeros_like(b_arr, dtype=np.float64)
    if beat_grid is None:
        return b_arr * (60.0 / max(float(fallback_bpm), 1.0))
    bt_end = np.asarray(beat_grid.beat_times_with_end, dtype=np.float64).reshape(-1)
    idx_grid = np.arange(bt_end.size, dtype=np.float64)
    out = np.interp(b_arr, idx_grid, bt_end)
    if np.any(b_arr > float(bt_end.size - 1)):
        last_ibi = max(float(bt_end[-1] - bt_end[-2]), 1e-6)
        out = np.where(
            b_arr > float(bt_end.size - 1),
            bt_end[-1] + (b_arr - float(bt_end.size - 1)) * last_ibi,
            out,
        )
    if np.any(b_arr < 0.0):
        first_ibi = max(float(bt_end[1] - bt_end[0]), 1e-6)
        out = np.where(b_arr < 0.0, bt_end[0] + b_arr * first_ibi, out)
    return out


def _resolve_member_song_audio(
    exp: selection_config.SelectionExperimentConfig,
    preloaded_audio: selection_audio.PreloadedSelectionAudio | None,
) -> np.ndarray | None:
    """Look up preloaded 100 Hz audio array for ``exp`` without disk I/O."""
    if preloaded_audio is None:
        return None
    key = selection_audio.selection_audio_cache_key(exp)
    if isinstance(preloaded_audio, dict):
        if key in preloaded_audio:
            return preloaded_audio[key]
        logger.warning("Joint rerank missing preloaded_audio key %r.", key)
        return None
    audio_map = getattr(preloaded_audio, "song_audio_map", None)
    if isinstance(audio_map, dict):
        if key in audio_map:
            return audio_map[key]
        logger.warning("Joint rerank missing song_audio_map key %r.", key)
        return None
    return getattr(preloaded_audio, "song_audio", None)


def _advance_hold_bits(codes: np.ndarray, init_hold_bits: int = 0) -> int:
    """Advance a 4-panel hold bitmask across ``codes`` via the transition LUT."""
    lut, bits = hold_state.hold_bits_next_table(), int(init_hold_bits) & 0xF
    for ci in np.asarray(codes, dtype=np.int64).reshape(-1):
        if 0 <= int(ci) < stage2_constants.N_ARROW_CLASSES:
            bits = int(lut[bits, int(ci)])
    return bits


def _resolve_pre_trunc_hold_bits(
    raw_hc: np.ndarray, keep: int, init_hold_bits: int
) -> int:
    """Recover the exact active 4-panel hold bitmask entering ``raw_hc[-keep:]``."""
    target_hb = int(init_hold_bits) & 0xF
    if keep <= 0:
        return target_hb
    bits = _advance_hold_bits(raw_hc[:-keep], 0) if keep < int(raw_hc.size) else 0
    hc = raw_hc[-keep:]
    valid = (hc >= 0) & (hc < stage2_constants.N_ARROW_CLASSES)
    if not np.any(valid):
        return target_hb
    digits = stage2_constants.ARROW_TO_DIGITS[hc[valid]]
    touched = np.any((digits == 2) | (digits == 3), axis=0)
    for p in range(stage2_constants.N_PANELS):
        if not bool(touched[p]):
            bits = (bits & ~(1 << p)) | (target_hb & (1 << p))
        else:
            # If the first hold event in a tail-only history is a hold_end (3),
            # that panel must have been actively held entering raw_hc[-keep:].
            ev_idx = np.flatnonzero((digits[:, p] == 2) | (digits[:, p] == 3))
            if int(digits[int(ev_idx[0]), p]) == 3:
                bits |= 1 << p
    return bits


def _causal_hold_states_with_init(codes: np.ndarray, init_hold_bits: int) -> np.ndarray:
    """Compute causal 4-panel hold states seeded with ``init_hold_bits``."""
    bits = int(init_hold_bits) & 0xF
    if bits == 0:
        return hold_state.compute_causal_hold_states(codes)
    arr = np.asarray(codes, dtype=np.int64).reshape(-1)
    out = np.zeros((int(arr.shape[0]), stage2_constants.N_PANELS), dtype=np.float32)
    lut, vec, cur = (
        hold_state.hold_bits_next_table(),
        hold_state.hold_bits_vec_table(),
        bits,
    )
    for t, ci in enumerate(arr):
        out[t] = vec[cur]
        if 0 <= int(ci) < stage2_constants.N_ARROW_CLASSES:
            cur = int(lut[cur, int(ci)])
    return out


def _log_softmax_2d(logits: np.ndarray) -> np.ndarray:
    """Compute numerically stable float64 ``log_softmax`` over the last axis."""
    arr = np.asarray(logits, dtype=np.float64)
    if arr.size == 0:
        return np.zeros_like(arr, dtype=np.float64)
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def _build_candidate_chart(
    *,
    song_key: str,
    audio_path: str,
    difficulty: str,
    meter: int,
    bpm_f: float,
    target_density: float,
    hist_times: np.ndarray,
    hist_beats: np.ndarray,
    hist_codes: np.ndarray,
    win_times: np.ndarray,
    win_beats: np.ndarray,
    song_audio: np.ndarray | None,
    use_foot_stance: bool,
    use_panel_recency: bool,
    init_hold_bits: int = 0,
    stems48_44k: np.ndarray | None = None,
    disallow_sibling_stems48: bool = False,
    chroma: np.ndarray | None = None,
    disallow_sibling_chroma: bool = False,
) -> selection_datasets.SelectionChart:
    """Build a causal ``SelectionChart`` joining history tail and candidate window."""
    times_sec = np.concatenate([hist_times, win_times]).astype(np.float64, copy=False)
    beats = np.concatenate([hist_beats, win_beats]).astype(np.float64, copy=False)
    codes = np.concatenate(
        [hist_codes, np.zeros((int(win_times.shape[0]),), dtype=np.int64)]
    )
    n = int(times_sec.shape[0])
    dp = np.zeros((n,), dtype=np.float32)
    dn = np.zeros((n,), dtype=np.float32)
    if n > 1:
        diffs = np.clip(np.diff(beats), 0.0, stage2_constants.MAX_DELTA_BEATS).astype(
            np.float32
        )
        dp[1:], dn[:-1] = diffs, diffs
    return selection_datasets.SelectionChart(
        song_key=song_key,
        difficulty=difficulty,
        meter=meter,
        bpm=bpm_f,
        density=float(target_density),
        times_sec=times_sec,
        beats=beats,
        arrow_codes=codes,
        delta_beat_prev=dp,
        delta_beat_next=dn,
        beat_phase=np.mod(beats, 1.0).astype(np.float32),
        hold_states=_causal_hold_states_with_init(codes, init_hold_bits),
        audio_path=audio_path,
        panel_recency=(
            hold_state.compute_causal_panel_recency(codes, beats)
            if use_panel_recency
            else None
        ),
        foot_stance=(
            hold_state.compute_causal_foot_stance(codes, beats, times_sec)
            if use_foot_stance
            else None
        ),
        stems48_44k=stems48_44k,
        disallow_sibling_stems48=bool(disallow_sibling_stems48),
        chroma=chroma,
        disallow_sibling_chroma=bool(disallow_sibling_chroma),
        _song_audio_loader=(lambda arr=song_audio: arr)
        if song_audio is not None
        else None,
    )


def build_stage2_window_scorer(
    arrow_model: Any,
    *,
    audio_path: str,
    bpm: float,
    beat_grid: beat_tracking.BeatGrid | None,
    difficulty: str,
    meter: int,
    target_density: float,
    preloaded_audio: selection_audio.PreloadedSelectionAudio | None = None,
    top_m: int = joint_rerank_types.DEFAULT_TOP_M_SURROGATE,
    max_history_steps: int = _DEFAULT_MAX_HISTORY_STEPS,
    precision: str | None = "auto",
    device: str | torch.device | None = None,
    stems48_44k: np.ndarray | None = None,
    disallow_sibling_stems48: bool = False,
    chroma: np.ndarray | None = None,
    disallow_sibling_chroma: bool = False,
) -> joint_rerank_types.WindowBatchScorer | None:
    """Build a batched GPU/CPU ``WindowBatchScorer`` using the top-M Stage-2 models."""
    resolved = _resolve_surrogate_members(arrow_model, int(top_m))
    if resolved is None:
        return None
    member_pairs, norm_weights = resolved
    target_dev = (
        runtime.resolve_device(device)
        if device is not None
        else arrow_models.model_device(arrow_model)
    )
    if isinstance(target_dev, str):
        target_dev = runtime.resolve_device(target_dev)
    member_audios = [
        _resolve_member_song_audio(exp, preloaded_audio) for _mdl, exp in member_pairs
    ]
    for (mdl, exp), aud in zip(member_pairs, member_audios, strict=True):
        mdl.eval()
        if (
            aud is None
            and exp.dataset.audio_feature_type != stage2_constants.AUDIO_TYPE_NONE
        ):
            return None
    song_key = pathlib.Path(audio_path).stem or "generated"
    diff_norm = str(difficulty).strip().lower()
    bpm_f = max(float(beat_grid.bpm) if beat_grid is not None else float(bpm), 1.0)
    meter_i, td_f, max_hist_cap = (
        int(meter),
        float(target_density),
        max(0, int(max_history_steps)),
    )
    eff_chroma = (
        chroma if chroma is not None else getattr(preloaded_audio, "chroma", None)
    )

    def _score_window(
        window_step_slots: list[np.ndarray],
        window_beats: list[np.ndarray],
        window_times: list[np.ndarray] | None,
        history_codes: np.ndarray,
        history_beats: np.ndarray,
        history_times: np.ndarray | None,
        init_hold_bits: int,
    ) -> list[joint_rerank_types.CandidateStage2Output]:
        del window_step_slots
        n_cands = len(window_beats)
        if n_cands == 0:
            return []
        nonempty = [i for i, wb in enumerate(window_beats) if int(wb.size) > 0]
        outs: list[joint_rerank_types.CandidateStage2Output | None] = [
            None
            if int(wb.size) > 0
            else joint_rerank.decode_legal_window_logprobs(
                np.zeros((0, stage2_constants.N_ARROW_CLASSES), dtype=np.float64),
                init_hold_bits=init_hold_bits,
            )
            for wb in window_beats
        ]
        if not nonempty:
            return [o for o in outs if o is not None]
        raw_hc = np.asarray(history_codes, dtype=np.int64).reshape(-1)
        raw_hb = np.asarray(history_beats, dtype=np.float64).reshape(-1)
        raw_ht = (
            np.asarray(history_times, dtype=np.float64).reshape(-1)
            if history_times is not None
            else _beats_to_times(beat_grid, raw_hb, bpm_f)
        )
        win_beats_list = [
            np.asarray(window_beats[i], dtype=np.float64).reshape(-1) for i in nonempty
        ]
        win_times_list = [
            np.asarray(window_times[i], dtype=np.float64).reshape(-1)
            if window_times is not None
            else _beats_to_times(beat_grid, wb, bpm_f)
            for i, wb in zip(nonempty, win_beats_list, strict=True)
        ]
        max_win_len = max(int(wb.size) for wb in win_beats_list)
        member_lps: list[list[np.ndarray]] = [[] for _ in nonempty]
        with torch.inference_mode():
            for (mdl, exp), aud in zip(member_pairs, member_audios, strict=True):
                ctx_cap = max(max_win_len, int(exp.dataset.context_len))
                keep = min(
                    int(raw_hc.size), max_hist_cap, max(0, ctx_cap - max_win_len)
                )
                hc, hb, ht = (
                    raw_hc[-keep:] if keep else raw_hc[:0],
                    raw_hb[-keep:] if keep else raw_hb[:0],
                    raw_ht[-keep:] if keep else raw_ht[:0],
                )
                pre_trunc_hb = _resolve_pre_trunc_hold_bits(
                    raw_hc, keep, init_hold_bits
                )
                charts = [
                    _build_candidate_chart(
                        song_key=song_key,
                        audio_path=audio_path,
                        difficulty=diff_norm,
                        meter=meter_i,
                        bpm_f=bpm_f,
                        target_density=td_f,
                        hist_times=ht,
                        hist_beats=hb,
                        hist_codes=hc,
                        win_times=wt,
                        win_beats=wb,
                        song_audio=aud,
                        use_foot_stance=bool(exp.dataset.use_foot_stance_input),
                        use_panel_recency=bool(exp.dataset.use_panel_recency_input),
                        init_hold_bits=pre_trunc_hb,
                        stems48_44k=stems48_44k,
                        disallow_sibling_stems48=bool(disallow_sibling_stems48),
                        chroma=eff_chroma,
                        disallow_sibling_chroma=bool(disallow_sibling_chroma),
                    )
                    for wt, wb in zip(win_times_list, win_beats_list, strict=True)
                ]
                logits_list = batch_dispatch.predict_charts_logits_batched(
                    mdl,
                    charts,
                    exp,
                    device=target_dev,
                    k4_tta=False,
                    eval_chart_batch_size=max(8, len(charts)),
                    precision=precision,
                )
                for j, lg in enumerate(logits_list):
                    wl = int(win_beats_list[j].size)
                    member_lps[j].append(_log_softmax_2d(lg[keep : keep + wl]))
        for j, orig_idx in enumerate(nonempty):
            blended = joint_rerank.blend_surrogate_logprobs(member_lps[j], norm_weights)
            outs[orig_idx] = joint_rerank.decode_legal_window_logprobs(
                blended, init_hold_bits=init_hold_bits
            )
        return [o for o in outs if o is not None]

    return _score_window


def rerank_chart_onsets(
    slot_prob_grid: np.ndarray | None,
    base_onsets: np.ndarray,
    *,
    beat_grid: beat_tracking.BeatGrid,
    arrow_model: Any,
    audio_path: str,
    difficulty: str,
    meter: int,
    target_density: float,
    preloaded_audio: selection_audio.PreloadedSelectionAudio | None = None,
    threshold: float = 0.5,
    lambda_s2: float = 0.0,
    top_m: int = 2,
    p_low: float = 0.35,
    p_high: float = 0.65,
    max_candidates: int = 8,
    precision: str | None = "auto",
    device: str | torch.device | None = None,
    stems48_44k: np.ndarray | None = None,
    disallow_sibling_stems48: bool = False,
    chroma: np.ndarray | None = None,
    disallow_sibling_chroma: bool = False,
) -> tuple[np.ndarray, joint_rerank_types.RerankResult | None]:
    """Rerank ambiguous Stage-1 onset slots with top-M Stage-2 models before generation."""
    base_arr = np.asarray(base_onsets, dtype=np.float64).reshape(-1)
    if float(lambda_s2) <= 0.0 or arrow_model is None or slot_prob_grid is None:
        return base_arr, None
    grid_arr = np.asarray(slot_prob_grid, dtype=np.float64)
    if grid_arr.ndim != 2 or grid_arr.shape[1] != _SLOTS_PER_BEAT or grid_arr.size == 0:
        return base_arr, None
    cfg = joint_rerank_types.RerankConfig(
        max_candidates=int(max_candidates),
        threshold=float(threshold),
        p_low=float(p_low),
        p_high=float(p_high),
        lambda_s2=float(lambda_s2),
        top_m=int(top_m),
    )
    active, _total = joint_rerank.build_active_windows(grid_arr, config=cfg)
    if not active:
        return base_arr, None
    scorer = build_stage2_window_scorer(
        arrow_model,
        audio_path=audio_path,
        bpm=float(beat_grid.bpm),
        beat_grid=beat_grid,
        difficulty=difficulty,
        meter=meter,
        target_density=target_density,
        preloaded_audio=preloaded_audio,
        top_m=int(top_m),
        precision=precision,
        device=device,
        stems48_44k=stems48_44k,
        disallow_sibling_stems48=bool(disallow_sibling_stems48),
        chroma=chroma,
        disallow_sibling_chroma=bool(disallow_sibling_chroma),
    )
    if scorer is None:
        return base_arr, None
    slot_times = _beats_to_times(
        beat_grid,
        np.arange(int(grid_arr.size), dtype=np.float64) / float(_SLOTS_PER_BEAT),
        float(beat_grid.bpm),
    )
    res = joint_rerank.rerank_stage1_onsets(
        grid_arr, scorer, config=cfg, times=slot_times, enforce_legal=True
    )
    return _apply_window_deltas_to_onsets(base_arr, res, slot_times), res


def maybe_rerank_and_align_chart(
    *,
    mode: str,
    cfg: types.E2eDecodingConfig,
    chart_idx: int,
    chart: types.E2eChartGroundTruth,
    song_audio_path: str,
    grid: beat_tracking.BeatGrid,
    arrow_model: Any,
    preloaded: selection_audio.PreloadedSelectionAudio | None,
    mode_slot_grids: list[np.ndarray | None] | None,
    orig_onsets: np.ndarray,
    hp_i: np.ndarray | None,
    he_i: np.ndarray | None,
    jp_i: np.ndarray | None,
    sp_i: np.ndarray | None,
    device: str | torch.device | None = None,
    stems48_44k: np.ndarray | None = None,
    disallow_sibling_stems48: bool = False,
    chroma: np.ndarray | None = None,
    disallow_sibling_chroma: bool = False,
) -> tuple[
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
]:
    """Rerank one chart and re-align aux arrays; exact passthrough when disabled."""
    if (
        float(cfg.joint_rerank_lambda) <= 0.0
        or mode == types.MODE_ORACLE_ONSETS
        or mode_slot_grids is None
        or chart_idx >= len(mode_slot_grids)
        or mode_slot_grids[chart_idx] is None
    ):
        return orig_onsets, hp_i, he_i, jp_i, sp_i
    sg_i = mode_slot_grids[chart_idx]
    new_onsets, rr_res = rerank_chart_onsets(
        sg_i,
        orig_onsets,
        beat_grid=grid,
        arrow_model=arrow_model,
        audio_path=song_audio_path,
        difficulty=chart.difficulty,
        meter=chart.meter,
        target_density=chart.target_density,
        preloaded_audio=preloaded,
        threshold=cfg.threshold,
        lambda_s2=cfg.joint_rerank_lambda,
        top_m=cfg.joint_rerank_top_m,
        p_low=cfg.joint_rerank_low,
        p_high=cfg.joint_rerank_high,
        max_candidates=cfg.joint_rerank_max_candidates,
        precision=cfg.selection_precision,
        device=device,
        stems48_44k=stems48_44k,
        disallow_sibling_stems48=bool(disallow_sibling_stems48),
        chroma=chroma,
        disallow_sibling_chroma=bool(disallow_sibling_chroma),
    )
    if rr_res is not None and (rr_res.n_added > 0 or rr_res.n_dropped > 0):
        return (
            new_onsets,
            align_reranked_aux_probs(orig_onsets, new_onsets, hp_i),
            align_reranked_aux_probs(orig_onsets, new_onsets, he_i),
            align_reranked_aux_probs(orig_onsets, new_onsets, jp_i),
            align_reranked_aux_probs(
                orig_onsets, new_onsets, sp_i, slot_prob_grid=sg_i, beat_grid=grid
            ),
        )
    return new_onsets, hp_i, he_i, jp_i, sp_i


__all__ = [
    "align_reranked_aux_probs",
    "build_stage2_window_scorer",
    "maybe_rerank_and_align_chart",
    "rerank_chart_onsets",
]
