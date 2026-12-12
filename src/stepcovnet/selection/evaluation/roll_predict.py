"""Parallel post-decode roll (``4``) probability scoring and row conversion."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch import nn

from stepcovnet import runtime
from stepcovnet.selection import config, constants, datasets, hold_state
from stepcovnet.selection.evaluation import eval_common, itgpt_eval

DEFAULT_ROLL_THRESHOLD = 0.5


def model_has_roll_head(model: nn.Module) -> bool:
    """Return True when ``model`` (or its wrapped ``_orig_mod``) has a ``roll_head``."""
    raw = getattr(model, "_orig_mod", model)
    return getattr(raw, "roll_head", None) is not None


def _rebuild_decoded_chart(
    chart: datasets.SelectionChart,
    codes: np.ndarray,
    ds: config.SelectionDatasetConfig,
) -> datasets.SelectionChart:
    """Construct a lightweight SelectionChart copy reflecting decoded ``codes``."""
    codes_arr = np.asarray(codes, dtype=np.int64).reshape(-1)
    h_states = hold_state.compute_causal_hold_states(codes_arr)
    recency = hold_state.compute_causal_panel_recency(codes_arr, chart.beats)
    f_stance = (
        hold_state.compute_causal_foot_stance(codes_arr, chart.beats, chart.times_sec)
        if ds.use_foot_stance_input
        else None
    )
    return datasets.SelectionChart(
        song_key=chart.song_key,
        difficulty=chart.difficulty,
        meter=chart.meter,
        bpm=chart.bpm,
        density=chart.density,
        times_sec=chart.times_sec,
        beats=chart.beats,
        arrow_codes=codes_arr,
        delta_beat_prev=chart.delta_beat_prev,
        delta_beat_next=chart.delta_beat_next,
        beat_phase=chart.beat_phase,
        hold_states=h_states,
        audio_path=chart.audio_path,
        panel_recency=recency,
        foot_stance=f_stance,
        s1_hold_start_probs=chart.s1_hold_start_probs,
        s1_hold_end_probs=chart.s1_hold_end_probs,
        s1_slot_probs=chart.s1_slot_probs,
        motif_prior_alpha=chart.motif_prior_alpha,
        motif_prior_min_sim=chart.motif_prior_min_sim,
        _song_audio_loader=chart._song_audio_loader,
    )


def _predict_single_model_roll_probs(
    model: nn.Module,
    chart: datasets.SelectionChart,
    experiment: config.SelectionExperimentConfig,
    codes: np.ndarray,
    *,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> np.ndarray | None:
    """Run one parallel sliding-window pass and return ``(N, 4)`` sigmoid roll probs."""
    n = int(codes.shape[0])
    if n == 0 or not model_has_roll_head(model):
        return None
    ds = experiment.dataset
    mc = experiment.model
    dec_chart = _rebuild_decoded_chart(chart, codes, ds)
    prev_seq = dec_chart.get_mirrored_prev_tokens(0)
    aux_seq = datasets.build_aux_features(dec_chart, ds, mirror_mode=0)

    aud_seq: np.ndarray | None = None
    if ds.audio_feature_type != constants.AUDIO_TYPE_NONE:
        aud_seq = eval_common.gather_itgpt_step_audio(
            dec_chart,
            ds,
            mc=mc,
            audio_corruption=constants.GROUNDING_NONE,
            corruption_seed=0,
        )

    use_v3 = bool(ds.use_motif_input and ds.motif_version >= 3)
    cf_seq: np.ndarray | None = None
    ct_seq: np.ndarray | None = None
    cv_seq: np.ndarray | None = None
    if use_v3:
        cf_seq, ct_seq, cv_seq = dec_chart.get_motif_v3_candidates(ds, mirror_mode=0)

    ctx = max(1, int(ds.context_len))
    windows = itgpt_eval.compute_itgpt_sliding_windows(n, ctx)
    out_probs = np.zeros((n, constants.N_PANELS), dtype=np.float32)

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for w_start, w_end, keep_from in windows:
                prev_t = torch.from_numpy(prev_seq[w_start:w_end][None, :]).to(device)
                aux_t = torch.from_numpy(aux_seq[w_start:w_end][None, :, :]).to(device)
                call_kw: dict[str, Any] = {
                    "step_aux": aux_t,
                    "return_future": False,
                }
                if aud_seq is not None:
                    call_kw["step_audio"] = eval_common.to_audio_tensor(
                        aud_seq[w_start:w_end][None, ...], device, amp_dtype
                    )
                if cf_seq is not None and ct_seq is not None and cv_seq is not None:
                    call_kw["motif_cand_feats"] = torch.from_numpy(
                        cf_seq[w_start:w_end][None, ...]
                    ).to(device)
                    call_kw["motif_cand_targets"] = torch.from_numpy(
                        ct_seq[w_start:w_end][None, ...]
                    ).to(device)
                    call_kw["motif_cand_valid"] = torch.from_numpy(
                        cv_seq[w_start:w_end][None, ...]
                    ).to(device)
                with runtime.autocast_context(device, amp_dtype):
                    out = model(prev_t, aux_t, **call_kw)
                roll_logits = out.get("roll_logits")
                if roll_logits is None:
                    return None
                probs_w = torch.sigmoid(roll_logits[0].float()).detach().cpu().numpy()
                rel_start = keep_from - w_start
                out_probs[keep_from:w_end] = probs_w[rel_start:]
    finally:
        if was_training:
            model.train()
    return out_probs


def predict_chart_roll_probs(
    loaded_models: Sequence[tuple[nn.Module, config.SelectionExperimentConfig]],
    charts: Sequence[datasets.SelectionChart],
    weights: Sequence[float],
    codes: np.ndarray,
    *,
    device: torch.device,
    precision: str | None = "auto",
) -> np.ndarray | None:
    """Compute weighted ``(N, 4)`` roll probabilities across roll-capable members.

    Fast-returns ``None`` when no member has ``roll_head`` or when ``codes``
    contains zero sustain starts (digit ``2``).
    """
    codes_arr = np.asarray(codes, dtype=np.int64).reshape(-1)
    if codes_arr.size == 0:
        return None
    if not np.any(constants.ARROW_TO_DIGITS[np.clip(codes_arr, 0, 255)] == 2):
        return None
    roll_indices = [
        idx for idx, (mdl, _exp) in enumerate(loaded_models) if model_has_roll_head(mdl)
    ]
    if not roll_indices:
        return None

    amp_dtype = eval_common.resolve_eval_amp_dtype(device, precision)
    acc = np.zeros((codes_arr.size, constants.N_PANELS), dtype=np.float32)
    w_sum = 0.0
    for idx in roll_indices:
        mdl, exp = loaded_models[idx]
        w = max(0.0, float(weights[idx]))
        probs_m = _predict_single_model_roll_probs(
            mdl,
            charts[idx],
            exp,
            codes_arr,
            device=device,
            amp_dtype=amp_dtype,
        )
        if probs_m is None:
            continue
        eff_w = w if w > 0.0 else 1.0
        acc += eff_w * probs_m
        w_sum += eff_w
    if w_sum <= 0.0:
        return None
    return acc / w_sum


def apply_rolls_to_arrow_rows(
    arrow_rows: Sequence[str],
    roll_probs: np.ndarray | None,
    *,
    threshold: float = DEFAULT_ROLL_THRESHOLD,
) -> list[str]:
    """Promote sustain-head ``'2'`` characters to roll-head ``'4'`` using ``roll_probs``.

    Only panels that already hold ``'2'`` are eligible; taps (``'1'``),
    tails (``'3'``), and blanks (``'0'``) are never modified. Passing
    ``roll_probs=None`` or ``threshold > 1.0`` returns ``list(arrow_rows)``.
    """
    rows = [str(r) for r in arrow_rows]
    thr = float(threshold)
    if roll_probs is None or thr > 1.0 or not rows:
        return rows
    probs = np.asarray(roll_probs, dtype=np.float32)
    if probs.shape != (len(rows), constants.N_PANELS):
        raise ValueError(
            f"roll_probs shape {probs.shape} does not match ({len(rows)}, {constants.N_PANELS})"
        )
    out: list[str] = []
    for t_idx, row in enumerate(rows):
        if "2" not in row:
            out.append(row)
            continue
        chars = list(row)
        for p_idx in range(constants.N_PANELS):
            if chars[p_idx] == "2" and float(probs[t_idx, p_idx]) >= thr:
                chars[p_idx] = "4"
        out.append("".join(chars))
    return out


__all__ = [
    "DEFAULT_ROLL_THRESHOLD",
    "apply_rolls_to_arrow_rows",
    "model_has_roll_head",
    "predict_chart_roll_probs",
]
