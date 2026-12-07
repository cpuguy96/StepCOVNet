"""Loss, trajectory weighting, Stage-1 jittered rollout, and training for meta-stacker."""

from __future__ import annotations

import collections.abc
import dataclasses
import math
from typing import Any

import numpy as np
import torch
from torch.nn import functional as nn_func

from stepcovnet.selection import constants, datasets, hold_state, meta_stacker


@dataclasses.dataclass(frozen=True)
class Stage1JitterConfig:
    """Configuration for opt-in Stage-1 timing and onset perturbation during training.

    Attributes:
        dt_jitter_sec: Gaussian onset timestamp perturbation std in seconds
            (clipped to ``+/- 3 * dt_jitter_sec``; ``0.0`` disables).
        onset_drop_prob: Probability in ``[0.0, 1.0]`` of dropping an existing
            ground-truth onset to simulate a Stage-1 false negative.
        onset_insert_prob: Probability in ``[0.0, 1.0]`` per inter-step interval
            of inserting a spurious onset (target ``-100``) to simulate a Stage-1
            false positive.
        insert_logit_noise_std: Gaussian noise std added to neighbor-copied
            per-model logits at inserted spurious onsets.
    """

    dt_jitter_sec: float = 0.0
    onset_drop_prob: float = 0.0
    onset_insert_prob: float = 0.0
    insert_logit_noise_std: float = 0.15

    def __post_init__(self) -> None:
        if float(self.dt_jitter_sec) < 0.0:
            raise ValueError(
                f"dt_jitter_sec must be non-negative, got {self.dt_jitter_sec}"
            )
        if not (0.0 <= float(self.onset_drop_prob) <= 1.0):
            raise ValueError(
                f"onset_drop_prob must be in [0.0, 1.0], got {self.onset_drop_prob}"
            )
        if not (0.0 <= float(self.onset_insert_prob) <= 1.0):
            raise ValueError(
                f"onset_insert_prob must be in [0.0, 1.0], got {self.onset_insert_prob}"
            )
        if float(self.insert_logit_noise_std) < 0.0:
            raise ValueError(
                "insert_logit_noise_std must be non-negative, got "
                f"{self.insert_logit_noise_std}"
            )

    @property
    def is_active(self) -> bool:
        """Return True when any Stage-1 perturbation parameter is positive."""
        return (
            float(self.dt_jitter_sec) > 0.0
            or float(self.onset_drop_prob) > 0.0
            or float(self.onset_insert_prob) > 0.0
        )


@dataclasses.dataclass(frozen=True)
class MetaStackerLossConfig:
    """Configuration for cost-weighted, note-kind, and trajectory-DPO loss terms.

    Attributes:
        hs_target_weight: Relative CE weight when ground truth is ``hold_start``.
        jmp_target_weight: Relative CE weight when ground truth is ``jump_or_hand``.
        hold_span_bonus: Additional weight scaled by normalized GT hold duration on
            ``hold_start`` steps.
        kind_ce_weight: Weight of 5-way marginal note-kind cross-entropy loss.
        dpo_weight: Weight of pairwise hard-negative DPO loss anchored to ``base_lp_full``.
        dpo_beta: Inverse temperature scaling the DPO log-ratio margin.
        hs_dpo_weight: Per-step DPO weight on ``hold_start`` targets.
        jmp_dpo_weight: Per-step DPO weight on ``jump_or_hand`` targets.
        other_dpo_weight: Per-step DPO weight on non-hold-start/non-jump targets.
        dpo_tap_neg_only: Prefer ``single_tap`` hard negatives for ``hs``/``jmp``
            targets when available in Top-K/valid classes.
        tap_confusion_penalty: Direct penalty on predicted ``single_tap`` mass
            when ground truth is ``hold_start`` or ``jump_or_hand``.
    """

    hs_target_weight: float = 1.0
    jmp_target_weight: float = 1.0
    hold_span_bonus: float = 0.0
    kind_ce_weight: float = 0.0
    dpo_weight: float = 0.0
    dpo_beta: float = 1.0
    hs_dpo_weight: float = 1.5
    jmp_dpo_weight: float = 1.2
    other_dpo_weight: float = 0.0
    dpo_tap_neg_only: bool = True
    tap_confusion_penalty: float = 0.0


_ARROW_KIND_NP = np.asarray(constants.ARROW_TO_NOTE_KIND, dtype=np.int64)
_NK_ONEHOT_NP = np.eye(constants.N_NOTE_KINDS, dtype=np.float32)[_ARROW_KIND_NP]
_IS_TAP_NP = (_ARROW_KIND_NP == 0).astype(bool)

_DEV_TABLE_CACHE: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_device_tables(
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = str(device)
    cached = _DEV_TABLE_CACHE.get(key)
    if cached is not None:
        return cached
    arrow_kind_t = torch.from_numpy(_ARROW_KIND_NP).to(device=device, dtype=torch.long)
    nk_onehot_t = torch.from_numpy(_NK_ONEHOT_NP).to(device=device, dtype=torch.float32)
    is_tap_t = torch.from_numpy(_IS_TAP_NP).to(device=device, dtype=torch.bool)
    _DEV_TABLE_CACHE[key] = (arrow_kind_t, nk_onehot_t, is_tap_t)
    return arrow_kind_t, nk_onehot_t, is_tap_t


def compute_trajectory_step_weights(
    arrow_codes: np.ndarray,
    *,
    hold_span_bonus: float = 0.0,
) -> np.ndarray:
    """Compute per-step sequence trajectory weights from ground-truth arrow codes.

    Args:
        arrow_codes: Ground-truth arrow codes of shape ``(T,)``.
        hold_span_bonus: Extra weight added to ``hold_start`` steps proportional to
            their hold duration in ``[0, 8]`` steps.

    Returns:
        Float32 array of per-step weights of shape ``(T,)``.
    """
    codes = np.asarray(arrow_codes, dtype=np.int64)
    n_steps = int(codes.shape[0])
    weights = np.ones((n_steps,), dtype=np.float32)
    bonus = float(hold_span_bonus)
    if bonus <= 0.0 or n_steps == 0:
        return weights

    valid = (codes >= 0) & (codes < constants.N_ARROW_CLASSES)
    safe_codes = np.where(valid, codes, 0)
    digits = constants.ARROW_TO_DIGITS[safe_codes]
    for t in range(n_steps):
        if not bool(valid[t]):
            continue
        started_panels = np.flatnonzero(digits[t] == 2)
        if started_panels.size == 0:
            continue
        max_span = 1
        for panel in started_panels.tolist():
            span = 1
            for t2 in range(t + 1, n_steps):
                span += 1
                if (bool(valid[t2]) and int(digits[t2, panel]) == 3) or span >= 8:
                    break
            if span > max_span:
                max_span = span
        weights[t] += bonus * (float(min(max_span, 8)) / 8.0)
    return weights


def compute_logits_metrics(
    logits_all: np.ndarray,
    targets_all: np.ndarray,
) -> dict[str, float]:
    """Compute 256-way and note-kind calibration metrics over flattened logits.

    Args:
        logits_all: Predicted logits of shape ``(N, 256)``.
        targets_all: Ground-truth arrow codes of shape ``(N,)``.

    Returns:
        Dictionary with NLL, PPL, Top-1, Macro, Hold, Jump, ECE, KindAcc,
        HoldStart/HoldEnd accuracies, and ``hs->tap`` / ``jmp->tap`` error counts.
    """
    t_logits = torch.from_numpy(logits_all.astype(np.float32))
    t_tgt = torch.from_numpy(targets_all.astype(np.int64))
    log_p = torch.log_softmax(t_logits, dim=-1)
    nll = float(nn_func.nll_loss(log_p, t_tgt).item())
    probs = torch.exp(log_p).numpy()
    preds = np.argmax(probs, axis=-1)
    top1 = float(np.mean(preds == targets_all))

    macro_vals = []
    for cls in range(constants.N_ARROW_CLASSES):
        mask = targets_all == cls
        if np.any(mask):
            macro_vals.append(float(np.mean(preds[mask] == targets_all[mask])))
    macro_acc = float(np.mean(macro_vals)) if macro_vals else 0.0

    hold_m = constants.IS_HOLD_CLASS[targets_all]
    jump_m = constants.IS_JUMP_CLASS[targets_all]
    hold_acc = (
        float(np.mean(preds[hold_m] == targets_all[hold_m])) if np.any(hold_m) else 0.0
    )
    jump_acc = (
        float(np.mean(preds[jump_m] == targets_all[jump_m])) if np.any(jump_m) else 0.0
    )

    pred_kind = _ARROW_KIND_NP[preds]
    tgt_kind = _ARROW_KIND_NP[targets_all]
    kind_acc = float(np.mean(pred_kind == tgt_kind))
    hs_mask = tgt_kind == 2
    he_mask = tgt_kind == 3
    hold_start_acc = (
        float(np.mean(preds[hs_mask] == targets_all[hs_mask]))
        if np.any(hs_mask)
        else 0.0
    )
    hold_end_acc = (
        float(np.mean(preds[he_mask] == targets_all[he_mask]))
        if np.any(he_mask)
        else 0.0
    )
    hs_to_tap = int(np.sum((tgt_kind == 2) & (pred_kind == 0)))
    jmp_to_tap = int(np.sum((tgt_kind == 1) & (pred_kind == 0)))
    tap_to_hs = int(np.sum((tgt_kind == 0) & (pred_kind == 2)))
    tap_to_jmp = int(np.sum((tgt_kind == 0) & (pred_kind == 1)))

    max_conf = probs.max(axis=-1)
    correct = (preds == targets_all).astype(np.float64)
    bins = np.linspace(0.0, 1.0, 16)
    ece_sum = 0.0
    n_tot = float(max(1, len(targets_all)))
    for b0, b1 in zip(bins[:-1], bins[1:], strict=True):
        bm = (
            (max_conf > b0) & (max_conf <= b1)
            if b0 > 0
            else (max_conf >= 0.0) & (max_conf <= b1)
        )
        if np.any(bm):
            ece_sum += (float(np.sum(bm)) / n_tot) * abs(
                float(np.mean(correct[bm])) - float(np.mean(max_conf[bm]))
            )

    return {
        "nll": nll,
        "ppl": float(math.exp(nll)),
        "top1_acc": top1,
        "macro_acc": macro_acc,
        "hold_acc": hold_acc,
        "jump_acc": jump_acc,
        "ece": float(ece_sum),
        "kind_acc": kind_acc,
        "hold_start_acc": hold_start_acc,
        "hold_end_acc": hold_end_acc,
        "hs_to_tap": hs_to_tap,
        "jmp_to_tap": jmp_to_tap,
        "tap_to_hs": tap_to_hs,
        "tap_to_jmp": tap_to_jmp,
    }


def compute_meta_stacker_loss(
    full_logits: torch.Tensor,
    base_lp_full: torch.Tensor,
    targets: torch.Tensor,
    *,
    loss_cfg: MetaStackerLossConfig | None = None,
    traj_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute cost-weighted CE, note-kind CE, tap confusion, and trajectory-DPO loss.

    Args:
        full_logits: Meta-stacker output logits ``(B, T, 256)``.
        base_lp_full: Reference base ensemble log-probs ``(B, T, 256)``.
        targets: Target class indices ``(B, T)`` with ``-100`` ignore padding.
        loss_cfg: Optional :class:`MetaStackerLossConfig`; defaults to unweighted CE.
        traj_weights: Optional per-step weights ``(B, T)``.

    Returns:
        Scalar loss tensor with finite gradients.
    """
    cfg = loss_cfg if loss_cfg is not None else MetaStackerLossConfig()
    is_plain_ce = (
        traj_weights is None
        and float(cfg.hs_target_weight) == 1.0
        and float(cfg.jmp_target_weight) == 1.0
        and float(cfg.kind_ce_weight) == 0.0
        and float(cfg.dpo_weight) == 0.0
        and float(cfg.tap_confusion_penalty) == 0.0
    )
    flat_logits = full_logits.reshape(-1, constants.N_ARROW_CLASSES)
    flat_tgt = targets.reshape(-1)
    if is_plain_ce:
        return nn_func.cross_entropy(flat_logits, flat_tgt, ignore_index=-100)

    valid = flat_tgt != -100
    if not bool(valid.any().item()):
        return flat_logits.sum() * 0.0

    arrow_kind_t, nk_onehot_t, is_tap_t = _get_device_tables(flat_logits.device)
    safe_tgt = torch.where(valid, flat_tgt, 0)
    gt_kind = arrow_kind_t[safe_tgt]

    step_w = torch.ones_like(flat_tgt, dtype=torch.float32)
    if float(cfg.hs_target_weight) != 1.0:
        step_w = torch.where(gt_kind == 2, float(cfg.hs_target_weight), step_w)
    if float(cfg.jmp_target_weight) != 1.0:
        step_w = torch.where(gt_kind == 1, float(cfg.jmp_target_weight), step_w)
    if traj_weights is not None:
        step_w = step_w * traj_weights.reshape(-1).float().clamp(min=0.0)
    step_w = torch.where(valid, step_w, 0.0)
    w_denom = step_w.sum().clamp(min=1e-6)

    ce_tok = nn_func.cross_entropy(
        flat_logits, flat_tgt, ignore_index=-100, reduction="none"
    )
    total_loss = (ce_tok * step_w).sum() / w_denom

    need_probs = (
        float(cfg.kind_ce_weight) > 0.0 or float(cfg.tap_confusion_penalty) > 0.0
    )
    probs_flat = torch.softmax(flat_logits, dim=-1) if need_probs else None

    if float(cfg.kind_ce_weight) > 0.0:
        assert probs_flat is not None
        kind_probs = torch.matmul(probs_flat, nk_onehot_t)
        gt_kind_p = (
            kind_probs.gather(-1, gt_kind.unsqueeze(-1)).squeeze(-1).clamp(min=1e-9)
        )
        kind_ce = (-torch.log(gt_kind_p) * step_w).sum() / w_denom
        total_loss = total_loss + float(cfg.kind_ce_weight) * kind_ce

    if float(cfg.tap_confusion_penalty) > 0.0:
        assert probs_flat is not None
        tap_prob = probs_flat[:, is_tap_t].sum(dim=-1)
        hs_or_jmp = ((gt_kind == 2) | (gt_kind == 1)) & valid
        if bool(hs_or_jmp.any().item()):
            conf_w = torch.where(hs_or_jmp, step_w, 0.0)
            tap_pen = (tap_prob * conf_w).sum() / conf_w.sum().clamp(min=1e-6)
            total_loss = total_loss + float(cfg.tap_confusion_penalty) * tap_pen

    if float(cfg.dpo_weight) > 0.0:
        flat_base = base_lp_full.reshape(-1, constants.N_ARROW_CLASSES)
        log_pi_theta = nn_func.log_softmax(flat_logits, dim=-1)
        log_pi_ref = nn_func.log_softmax(flat_base, dim=-1)
        log_ratio = log_pi_theta - log_pi_ref
        r_win = log_ratio.gather(-1, safe_tgt.unsqueeze(-1)).squeeze(-1)

        wrong_kind_mask = arrow_kind_t.unsqueeze(0) != gt_kind.unsqueeze(1)
        if cfg.dpo_tap_neg_only:
            hs_or_jmp_m = (gt_kind == 2) | (gt_kind == 1)
            tap_mask = is_tap_t.unsqueeze(0) & wrong_kind_mask
            neg_mask = torch.where(hs_or_jmp_m.unsqueeze(1), tap_mask, wrong_kind_mask)
        else:
            neg_mask = wrong_kind_mask
        neg_scores = flat_logits.detach().masked_fill(~neg_mask, -1e9)
        neg_idx = neg_scores.argmax(dim=-1)
        r_lose = log_ratio.gather(-1, neg_idx.unsqueeze(-1)).squeeze(-1)

        dpo_tok = -nn_func.logsigmoid(float(cfg.dpo_beta) * (r_win - r_lose))
        dpo_w = torch.full_like(step_w, float(cfg.other_dpo_weight))
        dpo_w = torch.where(gt_kind == 2, float(cfg.hs_dpo_weight), dpo_w)
        dpo_w = torch.where(gt_kind == 1, float(cfg.jmp_dpo_weight), dpo_w)
        if traj_weights is not None:
            dpo_w = dpo_w * traj_weights.reshape(-1).float().clamp(min=0.0)
        dpo_w = torch.where(valid, dpo_w, 0.0)
        dpo_denom = dpo_w.sum()
        if float(dpo_denom.item()) > 0.0:
            dpo_loss = (dpo_tok * dpo_w).sum() / dpo_denom.clamp(min=1e-6)
            total_loss = total_loss + float(cfg.dpo_weight) * dpo_loss

    return total_loss


def _estimate_local_beats_per_sec(
    times_sec: np.ndarray,
    beats: np.ndarray,
    bpm: float,
) -> np.ndarray:
    """Estimate local beats-per-second tempo at each chart step."""
    n_steps = int(times_sec.shape[0])
    bps_fallback = max(float(bpm), 1.0) / 60.0
    local_bps = np.full((n_steps,), bps_fallback, dtype=np.float64)
    if n_steps >= 2:
        dt_fwd = float(times_sec[1] - times_sec[0])
        db_fwd = float(beats[1] - beats[0])
        if dt_fwd > 1e-6 and db_fwd > 0.0:
            local_bps[0] = db_fwd / dt_fwd
        dt_bwd = float(times_sec[-1] - times_sec[-2])
        db_bwd = float(beats[-1] - beats[-2])
        if dt_bwd > 1e-6 and db_bwd > 0.0:
            local_bps[-1] = db_bwd / dt_bwd
    if n_steps >= 3:
        dt_mid = times_sec[2:] - times_sec[:-2]
        db_mid = beats[2:] - beats[:-2]
        valid_mid = (dt_mid > 1e-6) & (db_mid > 0.0)
        local_bps[1:-1] = np.where(
            valid_mid, db_mid / np.maximum(dt_mid, 1e-6), bps_fallback
        )
    return local_bps


def apply_stage1_chart_jitter(
    per_model_logits: collections.abc.Sequence[np.ndarray],
    chart: datasets.SelectionChart,
    *,
    jitter_cfg: Stage1JitterConfig | None,
    rng: np.random.Generator,
) -> tuple[list[np.ndarray], datasets.SelectionChart, bool]:
    """Perturb chart timings and simulate Stage-1 onset drops/insertions.

    When ``jitter_cfg`` is ``None`` or inactive, returns the inputs unchanged
    without drawing from ``rng``. Inserted spurious onsets receive target
    ``-100`` and neighbor-copied logits with optional Gaussian noise; all
    ``delta_beat_prev``, ``delta_beat_next``, and ``beat_phase`` fields are
    recomputed from the perturbed beat sequence.

    Args:
        per_model_logits: Sequence of ``M`` per-chart ``(T, 256)`` logit arrays.
        chart: Ground-truth :class:`SelectionChart`.
        jitter_cfg: Optional :class:`Stage1JitterConfig` controlling perturbations.
        rng: NumPy random generator for deterministic sampling.

    Returns:
        Tuple ``(jittered_logits, jittered_chart, has_structural_changes)``
        where ``has_structural_changes`` is True when onsets were dropped or
        inserted.
    """
    n_steps = int(chart.n_steps)
    if jitter_cfg is None or not jitter_cfg.is_active or n_steps == 0:
        return [np.asarray(m) for m in per_model_logits], chart, False

    logits_list = [np.asarray(m, dtype=np.float32) for m in per_model_logits]
    times_sec = np.asarray(chart.times_sec, dtype=np.float64).copy()
    beats = np.asarray(chart.beats, dtype=np.float64).copy()
    codes = np.asarray(chart.arrow_codes, dtype=np.int64).copy()

    dropped_any = False
    drop_p = float(jitter_cfg.onset_drop_prob)
    if drop_p > 0.0 and n_steps > 1:
        keep_mask = rng.random(n_steps) >= drop_p
        if not bool(np.any(keep_mask)):
            keep_mask[int(rng.integers(n_steps))] = True
        if not bool(np.all(keep_mask)):
            dropped_any = True
            times_sec = times_sec[keep_mask]
            beats = beats[keep_mask]
            codes = codes[keep_mask]
            logits_list = [m[keep_mask] for m in logits_list]

    inserted_any = False
    insert_p = float(jitter_cfg.onset_insert_prob)
    n_cur = int(codes.shape[0])
    if insert_p > 0.0 and n_cur >= 2:
        dt_gaps = np.diff(times_sec)
        db_gaps = np.diff(beats)
        ins_mask = (
            (rng.random(n_cur - 1) < insert_p) & (dt_gaps > 1e-4) & (db_gaps > 1e-4)
        )
        if bool(np.any(ins_mask)):
            inserted_any = True
            n_models = len(logits_list)
            noise_std = float(jitter_cfg.insert_logit_noise_std)
            new_times: list[float] = []
            new_beats: list[float] = []
            new_codes: list[int] = []
            new_logits: list[list[np.ndarray]] = [[] for _ in range(n_models)]
            for idx in range(n_cur):
                new_times.append(float(times_sec[idx]))
                new_beats.append(float(beats[idx]))
                new_codes.append(int(codes[idx]))
                for m_i in range(n_models):
                    new_logits[m_i].append(logits_list[m_i][idx])
                if idx < n_cur - 1 and bool(ins_mask[idx]):
                    u = float(rng.uniform(0.25, 0.75))
                    new_times.append(float(times_sec[idx] + u * dt_gaps[idx]))
                    new_beats.append(float(beats[idx] + u * db_gaps[idx]))
                    new_codes.append(-100)
                    src_idx = idx if u < 0.5 else idx + 1
                    noise = (
                        rng.normal(
                            0.0,
                            noise_std,
                            size=(n_models, constants.N_ARROW_CLASSES),
                        ).astype(np.float32)
                        if noise_std > 0.0
                        else None
                    )
                    for m_i in range(n_models):
                        vec = logits_list[m_i][src_idx].copy()
                        if noise is not None:
                            vec = vec + noise[m_i]
                        new_logits[m_i].append(vec)
            times_sec = np.asarray(new_times, dtype=np.float64)
            beats = np.asarray(new_beats, dtype=np.float64)
            codes = np.asarray(new_codes, dtype=np.int64)
            logits_list = [np.stack(seq, axis=0) for seq in new_logits]

    n_eff = int(codes.shape[0])
    dt_jitter = float(jitter_cfg.dt_jitter_sec)
    jittered_dt = False
    if dt_jitter > 0.0 and n_eff >= 1:
        jittered_dt = True
        local_bps = _estimate_local_beats_per_sec(times_sec, beats, chart.bpm)
        eps_sec = np.clip(
            rng.normal(0.0, dt_jitter, size=(n_eff,)),
            -3.0 * dt_jitter,
            3.0 * dt_jitter,
        )
        times_sec = np.maximum.accumulate(np.maximum(0.0, times_sec + eps_sec))
        beats = np.maximum.accumulate(beats + eps_sec * local_bps)

    if not (dropped_any or inserted_any or jittered_dt):
        return logits_list, chart, False

    delta_prev = np.zeros((n_eff,), dtype=np.float32)
    delta_next = np.zeros((n_eff,), dtype=np.float32)
    if n_eff > 1:
        diffs = np.clip(np.diff(beats), 0.0, float(constants.MAX_DELTA_BEATS)).astype(
            np.float32
        )
        delta_prev[1:] = diffs
        delta_next[:-1] = diffs
    beat_phase = np.mod(beats, 1.0).astype(np.float32)
    eff_chart = dataclasses.replace(
        chart,
        times_sec=times_sec,
        beats=beats,
        arrow_codes=codes,
        delta_beat_prev=delta_prev,
        delta_beat_next=delta_next,
        beat_phase=beat_phase,
        hold_states=np.zeros((n_eff, constants.N_PANELS), dtype=np.float32),
        panel_recency=None,
        foot_stance=None,
    )
    return logits_list, eff_chart, (dropped_any or inserted_any)


@torch.no_grad()
def build_rollout_chart_item(
    model: meta_stacker.CausalEnsembleMetaStacker,
    per_model_logits: list[np.ndarray],
    chart: datasets.SelectionChart,
    *,
    scheduled_sampling_prob: float,
    rng: np.random.Generator,
    sample_stochastic: bool = False,
    hold_span_bonus: float = 0.0,
    stage1_jitter_cfg: Stage1JitterConfig | None = None,
) -> dict[str, np.ndarray]:
    """Generate a causal rollout-mixed training item using ``model`` predictions.

    Optionally perturbs onset timings and drops/inserts onsets via
    ``stage1_jitter_cfg``, then steps causally, advancing ``holding`` and
    ``foot_state`` from ``model``'s own legal predictions with probability
    ``scheduled_sampling_prob`` and from ground truth otherwise. Any step where
    the ground-truth arrow code is missing (``-100``) or illegal under the
    rollout hold state is masked with ``-100``.

    Args:
        model: Current :class:`CausalEnsembleMetaStacker` in eval mode.
        per_model_logits: List of ``M`` per-chart ``(T, 256)`` logit arrays.
        chart: Ground-truth :class:`SelectionChart`.
        scheduled_sampling_prob: Probability in ``[0.0, 1.0]`` of advancing state
            with the model's predicted action at each step.
        rng: NumPy random generator for jitter and scheduled-sampling draws.
        sample_stochastic: If True, sample from masked softmax probabilities;
            otherwise take masked argmax.
        hold_span_bonus: Optional hold-span trajectory bonus for target weights.
        stage1_jitter_cfg: Optional Stage-1 timing/onset perturbation config.

    Returns:
        Dictionary matching ``train_selection_meta_stacker.py`` item schema with
        rollout-perturbed ``cand_xf``, ``step_xf``, ``cand_valid``, ``targets``,
        and ``traj_weights``.
    """
    eff_logits, eff_chart, has_structural_changes = apply_stage1_chart_jitter(
        per_model_logits,
        chart,
        jitter_cfg=stage1_jitter_cfg,
        rng=rng,
    )
    n_steps = int(eff_chart.n_steps)
    gt_codes = np.asarray(eff_chart.arrow_codes, dtype=np.int64)
    traj_w = compute_trajectory_step_weights(gt_codes, hold_span_bonus=hold_span_bonus)
    ss_prob = min(max(float(scheduled_sampling_prob), 0.0), 1.0)
    has_invalid_gt = bool(
        np.any((gt_codes < 0) | (gt_codes >= constants.N_ARROW_CLASSES))
    )

    if n_steps == 0 or (
        ss_prob <= 0.0 and not has_structural_changes and not has_invalid_gt
    ):
        top_idx, base_lp_k, cand_xf, step_xf, cand_valid, base_lp_full = (
            meta_stacker.build_chart_cand_features(
                eff_logits,
                eff_chart,
                weights=model.weights,
                model_families=model.model_families,
                model_backbones=model.model_backbones,
                use_kind_calibration_features=model.use_kind_calibration_features,
                top_k=model.top_k,
                scores_are_logits=True,
            )
        )
        return {
            "top_idx": top_idx,
            "base_lp_topk": base_lp_k,
            "cand_xf": cand_xf,
            "step_xf": step_xf,
            "cand_valid": cand_valid,
            "base_lp_full": base_lp_full,
            "targets": gt_codes,
            "traj_weights": traj_w,
        }

    was_training = model.training
    model.eval()
    try:
        k_val = max(1, min(int(model.top_k), constants.N_ARROW_CLASSES))
        f_cand = meta_stacker.cand_feature_dim(
            model.n_models,
            use_kind_calibration_features=model.use_kind_calibration_features,
        )
        f_step = meta_stacker.step_feature_dim(
            model.n_models,
            use_kind_calibration_features=model.use_kind_calibration_features,
        )
        top_idx_seq = np.empty((n_steps, k_val), dtype=np.int64)
        base_lp_topk_seq = np.empty((n_steps, k_val), dtype=np.float32)
        cand_xf_seq = np.empty((n_steps, k_val, f_cand), dtype=np.float32)
        step_xf_seq = np.empty((n_steps, f_step), dtype=np.float32)
        cand_valid_seq = np.empty((n_steps, k_val), dtype=bool)
        base_lp_full_seq = np.empty(
            (n_steps, constants.N_ARROW_CLASSES), dtype=np.float32
        )

        holding = np.zeros((constants.N_PANELS,), dtype=np.float32)
        foot_state = hold_state.FootStanceState()
        hidden: torch.Tensor | None = None
        masked_targets = gt_codes.copy()
        device = model.alpha.device
        alpha_f = float(model.alpha.item())

        for t in range(n_steps):
            progress = float(t) / float(max(1, n_steps - 1)) if n_steps > 1 else 0.0
            is_last = t == n_steps - 1
            feats = meta_stacker.build_step_cand_features(
                [m[t] for m in eff_logits],
                weights=model.weights,
                model_families=model.model_families,
                model_backbones=model.model_backbones,
                use_kind_calibration_features=model.use_kind_calibration_features,
                holding=holding,
                is_last_step=is_last,
                progress=progress,
                delta_beat_prev=float(eff_chart.delta_beat_prev[t]),
                delta_beat_next=float(eff_chart.delta_beat_next[t]),
                difficulty=eff_chart.difficulty,
                foot_state=foot_state,
                step_beat=float(eff_chart.beats[t]),
                step_time_sec=float(eff_chart.times_sec[t]),
                top_k=model.top_k,
                scores_are_logits=True,
            )
            top_idx_seq[t] = feats.top_idx
            base_lp_topk_seq[t] = feats.base_lp_topk
            cand_xf_seq[t] = feats.cand_xf
            step_xf_seq[t] = feats.step_xf
            cand_valid_seq[t] = feats.cand_valid
            base_lp_full_seq[t] = feats.base_lp_full

            legal = hold_state.valid_action_mask(holding, is_last_step=is_last)
            gt_code = int(gt_codes[t])
            gt_is_legal = 0 <= gt_code < constants.N_ARROW_CLASSES and bool(
                legal[gt_code]
            )
            if not gt_is_legal:
                masked_targets[t] = -100

            delta_z, hidden = model.forward_step(
                torch.from_numpy(feats.base_lp_topk[None, :]).to(device),
                torch.from_numpy(feats.cand_xf[None, :, :]).to(device),
                torch.from_numpy(feats.step_xf[None, :]).to(device),
                hidden=hidden,
                cand_valid_mask=torch.from_numpy(feats.cand_valid[None, :]).to(device),
            )
            delta_np = delta_z[0].float().detach().cpu().numpy()
            step_l = (feats.base_lp_full * alpha_f).astype(np.float32, copy=True)
            np.add.at(step_l, feats.top_idx, delta_np.astype(np.float32))

            masked_l = np.where(legal, step_l, -1e9)
            if sample_stochastic:
                shifted = masked_l - float(np.max(masked_l))
                probs = np.exp(shifted)
                p_sum = float(probs.sum())
                if p_sum > 0.0 and np.isfinite(p_sum):
                    pred_code = int(
                        rng.choice(constants.N_ARROW_CLASSES, p=probs / p_sum)
                    )
                else:
                    pred_code = int(np.argmax(masked_l))
            else:
                pred_code = int(np.argmax(masked_l))

            use_pred = (float(rng.random()) < ss_prob) if ss_prob > 0.0 else False
            chosen = pred_code if (use_pred or not gt_is_legal) else gt_code
            holding = hold_state.update_hold_state(holding, chosen)
            foot_state = hold_state.update_foot_stance_state(
                foot_state,
                chosen,
                float(eff_chart.beats[t]),
                float(eff_chart.times_sec[t]),
            )
    finally:
        if was_training:
            model.train()

    return {
        "top_idx": top_idx_seq,
        "base_lp_topk": base_lp_topk_seq,
        "cand_xf": cand_xf_seq,
        "step_xf": step_xf_seq,
        "cand_valid": cand_valid_seq,
        "base_lp_full": base_lp_full_seq,
        "targets": masked_targets,
        "traj_weights": traj_w,
    }


def pack_meta_stacker_batches(
    items: collections.abc.Sequence[dict[str, Any]],
    *,
    top_k: int,
    f_cand: int,
    f_step: int,
    eff_bs: int,
    device: torch.device,
) -> list[tuple[torch.Tensor, ...]]:
    """Pack length-sorted chart items into padded mini-batch tensor tuples.

    Args:
        items: Sequence of per-chart feature/target dictionaries.
        top_k: Candidate slate size ``K``.
        f_cand: Candidate feature dimension.
        f_step: Step feature dimension.
        eff_bs: Mini-batch size in charts.
        device: Target PyTorch device.

    Returns:
        List of 8-tuples ``(base_k, cand, step, valid, base_full, top_idx, tgt, tw)``.
    """
    tr_sorted = sorted(items, key=lambda it: int(it["targets"].shape[0]))
    batches = [tr_sorted[i : i + eff_bs] for i in range(0, len(tr_sorted), eff_bs)]
    prebuilt: list[tuple[torch.Tensor, ...]] = []
    for grp in batches:
        bsz = len(grp)
        t_max = max(int(it["targets"].shape[0]) for it in grp)
        b_base_k = np.zeros((bsz, t_max, top_k), dtype=np.float32)
        b_cand = np.zeros((bsz, t_max, top_k, f_cand), dtype=np.float32)
        b_step = np.zeros((bsz, t_max, f_step), dtype=np.float32)
        b_valid = np.ones((bsz, t_max, top_k), dtype=bool)
        b_base_full = np.zeros(
            (bsz, t_max, constants.N_ARROW_CLASSES), dtype=np.float32
        )
        b_top_idx = np.zeros((bsz, t_max, top_k), dtype=np.int64)
        b_tgt = np.full((bsz, t_max), -100, dtype=np.int64)
        b_tw = np.ones((bsz, t_max), dtype=np.float32)
        for r_i, it in enumerate(grp):
            ln = int(it["targets"].shape[0])
            b_base_k[r_i, :ln] = it["base_lp_topk"]
            b_cand[r_i, :ln] = it["cand_xf"]
            b_step[r_i, :ln] = it["step_xf"]
            b_valid[r_i, :ln] = it["cand_valid"]
            b_base_full[r_i, :ln] = it["base_lp_full"]
            b_top_idx[r_i, :ln] = it["top_idx"]
            b_tgt[r_i, :ln] = it["targets"]
            if "traj_weights" in it:
                b_tw[r_i, :ln] = it["traj_weights"]
        prebuilt.append(
            (
                torch.from_numpy(b_base_k).to(device),
                torch.from_numpy(b_cand).to(device),
                torch.from_numpy(b_step).to(device),
                torch.from_numpy(b_valid).to(device),
                torch.from_numpy(b_base_full).to(device),
                torch.from_numpy(b_top_idx).to(device),
                torch.from_numpy(b_tgt).to(device),
                torch.from_numpy(b_tw).to(device),
            )
        )
    return prebuilt


def train_meta_stacker_fold(
    train_items: collections.abc.Sequence[dict[str, Any]],
    val_items: collections.abc.Sequence[dict[str, Any]],
    *,
    n_models: int,
    top_k: int,
    seq_dim: int,
    model_families: collections.abc.Sequence[str],
    model_backbones: collections.abc.Sequence[str],
    use_kind_calibration_features: bool,
    weights: collections.abc.Sequence[float],
    epochs: int,
    lr: float,
    weight_decay: float,
    dropout: float,
    batch_charts: int,
    seed: int,
    device: torch.device,
    loss_cfg: MetaStackerLossConfig | None = None,
    rollout_ss_prob: float = 0.0,
    rollout_chart_frac: float = 0.25,
    rollout_stochastic: bool = False,
    stage1_jitter_cfg: Stage1JitterConfig | None = None,
) -> tuple[
    list[np.ndarray], list[list[np.ndarray]], meta_stacker.CausalEnsembleMetaStacker
]:
    """Train one meta-stacker fold with optional Stage-1 jittered rollout and DPO.

    Args:
        train_items: Pre-extracted training chart dictionaries.
        val_items: Pre-extracted validation chart dictionaries.
        n_models: Number of Stage-2 ensemble members.
        top_k: Candidate slate size ``K``.
        seq_dim: Hidden dimension of the causal GRU.
        model_families: Ensemble model family names.
        model_backbones: Ensemble audio backbone tags.
        use_kind_calibration_features: Whether note-kind calibration features
            are active.
        weights: Normalized base ensemble weights.
        epochs: Number of training epochs.
        lr: AdamW learning rate.
        weight_decay: AdamW weight decay.
        dropout: Dropout rate.
        batch_charts: Target mini-batch size in charts.
        seed: Deterministic random seed for model init, jitter, and rollout.
        device: PyTorch compute device.
        loss_cfg: Optional :class:`MetaStackerLossConfig`.
        rollout_ss_prob: Target scheduled-sampling probability at final epoch.
        rollout_chart_frac: Fraction of training charts augmented per epoch when
            rollout or Stage-1 jitter is active.
        rollout_stochastic: Sample rollout actions stochastically vs argmax.
        stage1_jitter_cfg: Optional :class:`Stage1JitterConfig` for opt-in
            Stage-1 timing jitter and onset drop/insertion augmentation.

    Returns:
        Tuple ``(final_val_logits, val_logits_by_epoch, trained_model)``.
    """
    eff_loss_cfg = loss_cfg if loss_cfg is not None else MetaStackerLossConfig()
    jitter_active = stage1_jitter_cfg is not None and stage1_jitter_cfg.is_active
    cand_tr = np.concatenate([it["cand_xf"] for it in train_items], axis=0)
    step_tr = np.concatenate([it["step_xf"] for it in train_items], axis=0)
    mu_xf = cand_tr.mean(axis=(0, 1)).astype(np.float32)
    sd_xf = np.maximum(cand_tr.std(axis=(0, 1)), 1e-5).astype(np.float32)
    mu_sc = step_tr.mean(axis=0).astype(np.float32)
    sd_sc = np.maximum(step_tr.std(axis=0), 1e-5).astype(np.float32)
    f_cand = int(cand_tr.shape[-1])
    f_step = int(step_tr.shape[-1])
    eff_bs = max(1, min(int(batch_charts), max(1, len(train_items) // 4)))

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        mdl = meta_stacker.CausalEnsembleMetaStacker(
            n_models=n_models,
            top_k=top_k,
            seq_dim=seq_dim,
            model_families=model_families,
            model_backbones=model_backbones,
            use_kind_calibration_features=use_kind_calibration_features,
            weights=weights,
            dropout=dropout,
        ).to(device)
        mdl.set_normalization(mu_xf, sd_xf, mu_sc, sd_sc)

        opt = torch.optim.AdamW(
            mdl.parameters(), lr=float(lr), weight_decay=float(weight_decay)
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, int(epochs)), eta_min=float(lr) * 0.1
        )

        tf_prebuilt = pack_meta_stacker_batches(
            train_items,
            top_k=top_k,
            f_cand=f_cand,
            f_step=f_step,
            eff_bs=eff_bs,
            device=device,
        )

        val_logits_by_epoch: list[list[np.ndarray]] = []
        rng = np.random.default_rng(int(seed))
        for ep_i in range(int(epochs)):
            use_rollout_ss = float(rollout_ss_prob) > 0.0 and ep_i >= 1
            if jitter_active or use_rollout_ss:
                cur_ss = (
                    float(rollout_ss_prob) * (float(ep_i) / float(max(1, epochs - 1)))
                    if use_rollout_ss
                    else 0.0
                )
                n_roll = max(
                    1, int(round(len(train_items) * float(rollout_chart_frac)))
                )
                roll_indices = {
                    int(idx)
                    for idx in rng.choice(
                        len(train_items),
                        size=min(n_roll, len(train_items)),
                        replace=False,
                    )
                }
                ep_items: list[dict[str, Any]] = []
                for idx_it, it in enumerate(train_items):
                    if idx_it in roll_indices:
                        ep_items.append(
                            build_rollout_chart_item(
                                mdl,
                                it["per_model_logits"],
                                it["chart"],
                                scheduled_sampling_prob=cur_ss,
                                rng=rng,
                                sample_stochastic=bool(rollout_stochastic),
                                hold_span_bonus=float(eff_loss_cfg.hold_span_bonus),
                                stage1_jitter_cfg=stage1_jitter_cfg,
                            )
                        )
                    else:
                        ep_items.append(it)
                prebuilt = pack_meta_stacker_batches(
                    ep_items,
                    top_k=top_k,
                    f_cand=f_cand,
                    f_step=f_step,
                    eff_bs=eff_bs,
                    device=device,
                )
            else:
                prebuilt = tf_prebuilt

            mdl.train()
            for b_idx in rng.permutation(len(prebuilt)):
                t_bk, t_c, t_s, t_v, t_bf, t_ti, t_y, t_tw = prebuilt[int(b_idx)]
                opt.zero_grad()
                delta_z = mdl(t_bk, t_c, t_s, cand_valid_mask=t_v)
                full_logits = mdl.apply_full_logits(t_bf, t_ti, delta_z)
                loss = compute_meta_stacker_loss(
                    full_logits,
                    t_bf,
                    t_y,
                    loss_cfg=eff_loss_cfg,
                    traj_weights=t_tw,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step()
            sched.step()

            if val_items:
                mdl.eval()
                ep_val: list[np.ndarray] = []
                with torch.no_grad():
                    for it in val_items:
                        t_bk = torch.from_numpy(it["base_lp_topk"][None]).to(device)
                        t_c = torch.from_numpy(it["cand_xf"][None]).to(device)
                        t_s = torch.from_numpy(it["step_xf"][None]).to(device)
                        t_v = torch.from_numpy(it["cand_valid"][None]).to(device)
                        t_bf = torch.from_numpy(it["base_lp_full"][None]).to(device)
                        t_ti = torch.from_numpy(it["top_idx"][None]).to(device)
                        delta_z = mdl(t_bk, t_c, t_s, cand_valid_mask=t_v)
                        full_l = mdl.apply_full_logits(t_bf, t_ti, delta_z)[0]
                        ep_val.append(full_l.detach().cpu().numpy().astype(np.float32))
                val_logits_by_epoch.append(ep_val)

    final_val = val_logits_by_epoch[-1] if val_logits_by_epoch else []
    mdl.eval()
    return final_val, val_logits_by_epoch, mdl


__all__ = [
    "MetaStackerLossConfig",
    "Stage1JitterConfig",
    "apply_stage1_chart_jitter",
    "build_rollout_chart_item",
    "compute_logits_metrics",
    "compute_meta_stacker_loss",
    "compute_trajectory_step_weights",
    "pack_meta_stacker_batches",
    "train_meta_stacker_fold",
]
