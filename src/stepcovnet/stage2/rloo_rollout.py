"""Legal autoregressive rollouts, RLOO-KL loss, ECE, and rollback guards."""

from __future__ import annotations

import collections.abc
from typing import Any

import numpy as np
import torch
from torch.nn import functional as nn_func

from stepcovnet.core import metrics as core_metrics
from stepcovnet.stage2 import config, constants, datasets, hold_state, playability
from stepcovnet.stage2.datasets import audio as ds_audio
from stepcovnet.stage2.datasets import aux_features as ds_aux


def _tile_optional(t: torch.Tensor | None, group_size: int) -> torch.Tensor | None:
    """Repeat a batch-leading tensor ``group_size`` times along dim 0."""
    return None if t is None else t.repeat_interleave(group_size, dim=0)


@torch.no_grad()
def sample_legal_rollouts(
    model: Any,
    aux: torch.Tensor,
    *,
    step_aux: torch.Tensor | None = None,
    step_audio: torch.Tensor | None = None,
    audio_ctx: torch.Tensor | None = None,
    biaudio_ctx: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
    audio_valid_mask: torch.Tensor | None = None,
    start_tokens: torch.Tensor | None = None,
    group_size: int = 4,
    seq_len: int | None = None,
    temp: float = 1.0,
    allow_empty: bool = True,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample ``G`` hold-legal autoregressive rollouts per sequence (``Viol=0``).

    Args:
        model: Selection model exposing ``init_freerun_cache`` and ``forward_step``.
        aux: Auxiliary features ``(B, L, aux_dim)``.
        step_aux: Optional step-level aux features ``(B, L, aux_dim)``.
        step_audio: Optional per-step audio tensor ``(B, L, ...)``.
        audio_ctx: Optional pre-encoded audio context ``(B, L, ...)``.
        biaudio_ctx: Optional bidirectional audio context ``(B, L, ...)``.
        valid_mask: Optional boolean mask ``(B, L)``.
        audio_valid_mask: Optional audio boolean mask ``(B, L_a)``.
        start_tokens: Optional ``(B,)`` initial previous tokens.
        group_size: Rollouts per prompt ``G`` (must be ``>= 1``).
        seq_len: Rollout horizon ``L`` (defaults to ``aux.shape[1]``).
        temp: Sampling temperature (``<= 0`` selects greedy argmax).
        allow_empty: Whether class ``0`` is permitted when non-empty legal classes exist.
        generator: Optional PyTorch random generator.

    Returns:
        Tuple ``(actions, logp_sample, valid)`` shaped ``(B, G, L)``.

    Raises:
        ValueError: If ``group_size < 1``.
    """
    if group_size < 1:
        raise ValueError(f"group_size must be >= 1, got {group_size}")
    b = int(aux.shape[0])
    horizon = int(aux.shape[1] if seq_len is None else min(seq_len, int(aux.shape[1])))
    device = aux.device
    bg = b * group_size

    aux_g = aux[:, :horizon].repeat_interleave(group_size, dim=0)
    step_aux_g = _tile_optional(
        step_aux[:, :horizon] if step_aux is not None else None, group_size
    )
    step_audio_g = _tile_optional(
        step_audio[:, :horizon] if step_audio is not None else None, group_size
    )
    valid_g = (
        torch.ones((bg, horizon), dtype=torch.bool, device=device)
        if valid_mask is None
        else valid_mask[:, :horizon].to(torch.bool).repeat_interleave(group_size, dim=0)
    )
    cache = model.init_freerun_cache(
        aux_g,
        step_audio=step_audio_g,
        audio_ctx=_tile_optional(audio_ctx, group_size),
        biaudio_ctx=_tile_optional(biaudio_ctx, group_size),
        valid_mask=valid_g,
        audio_valid_mask=_tile_optional(audio_valid_mask, group_size),
        max_steps=horizon,
    )
    mask_lut = torch.from_numpy(hold_state.valid_action_mask_table().copy()).to(
        device=device, dtype=torch.bool
    )
    next_lut = torch.from_numpy(hold_state.hold_bits_next_table().copy()).to(
        device=device, dtype=torch.long
    )
    hold_bits = torch.zeros((bg,), dtype=torch.long, device=device)
    allow_idx = 1 if allow_empty else 0
    last_valid = (valid_g.long().sum(dim=1) - 1).clamp_min(0)
    prev_tok = (
        torch.full((bg,), constants.START_TOKEN_ID, dtype=torch.long, device=device)
        if start_tokens is None
        else start_tokens.to(device=device, dtype=torch.long).repeat_interleave(
            group_size, dim=0
        )
    )

    actions = torch.zeros((bg, horizon), dtype=torch.long, device=device)
    logp_out = torch.zeros((bg, horizon), dtype=torch.float32, device=device)
    for t in range(horizon):
        step_out, cache = model.forward_step(
            prev_tok,
            aux_g[:, t],
            cache,
            step_idx=t,
            step_aux=step_aux_g[:, t] if step_aux_g is not None else None,
        )
        logits = step_out["logits"]
        logits_f = (logits[:, -1, :] if logits.ndim == 3 else logits).float()
        legal = mask_lut[hold_bits, (t >= last_valid).long(), allow_idx]
        scaled = logits_f if temp <= 0.0 else (logits_f / float(temp))
        masked = torch.where(legal, scaled, torch.full_like(scaled, -1e9))
        log_probs = nn_func.log_softmax(masked, dim=-1)
        act = (
            log_probs.argmax(dim=-1)
            if temp <= 0.0
            else torch.multinomial(log_probs.exp(), 1, generator=generator).squeeze(-1)
        )
        logp_t = log_probs.gather(-1, act.unsqueeze(-1)).squeeze(-1)
        sv = valid_g[:, t]
        actions[:, t] = torch.where(sv, act, torch.zeros_like(act))
        logp_out[:, t] = torch.where(sv, logp_t, torch.zeros_like(logp_t))
        hold_bits = torch.where(sv, next_lut[hold_bits, act], hold_bits)
        prev_tok = torch.where(sv, act, prev_tok)

    return (
        actions.view(b, group_size, horizon),
        logp_out.view(b, group_size, horizon),
        valid_g.view(b, group_size, horizon),
    )


def _binary_f1(pred: np.ndarray, tgt: np.ndarray) -> float:
    """Compute binary F1 score with zero-denominator safety."""
    tp = float(np.sum(pred & tgt))
    denom = float(np.sum(pred) + np.sum(tgt))
    return (2.0 * tp / denom) if denom > 0.0 else 1.0


def score_rollout_rewards(
    actions: torch.Tensor,
    targets: torch.Tensor,
    beats: torch.Tensor | np.ndarray | None,
    times: torch.Tensor | np.ndarray | None,
    valid: torch.Tensor,
) -> torch.Tensor:
    """Compute scalar composite rewards ``(B, G)`` for sampled rollouts.

    Computes ``0.45 * F1_jump + 0.30 * KindAcc + 0.15 * F1_hold_start - 0.10 * play_pen``
    where ``play_pen = doublestep_rate + fast_jack_rate`` via
    :func:`playability.step_biomech_transition`.

    Args:
        actions: Sampled arrow codes ``(B, G, L)``.
        targets: Human GT arrow codes ``(B, L)``.
        beats: Optional beat timestamps ``(B, L)``.
        times: Optional second timestamps ``(B, L)``.
        valid: Boolean validity mask ``(B, G, L)`` or ``(B, L)``.

    Returns:
        Float32 reward tensor of shape ``(B, G)`` on ``actions.device``.
    """
    b, g, _ = actions.shape
    acts_np = actions.detach().cpu().numpy().astype(np.int64)
    tgts_np = targets.detach().cpu().numpy().astype(np.int64)
    vm = valid.detach().cpu().numpy().astype(bool)
    if vm.ndim == 2:
        vm = np.broadcast_to(vm[:, None, :], acts_np.shape)
    beats_np: np.ndarray | None = None
    if isinstance(beats, torch.Tensor):
        beats_np = beats.detach().cpu().numpy()
    elif beats is not None:
        beats_np = np.asarray(beats)
    times_np: np.ndarray | None = None
    if isinstance(times, torch.Tensor):
        times_np = times.detach().cpu().numpy()
    elif times is not None:
        times_np = np.asarray(times)
    digits = constants.ARROW_TO_DIGITS
    is_hs = constants.IS_HOLD_START_CLASS
    is_jump = (np.sum((digits == 1) | (digits == 2), axis=-1) >= 2) & (~is_hs)
    kind_lut = constants.ARROW_TO_NOTE_KIND

    rewards = np.zeros((b, g), dtype=np.float32)
    for bi in range(b):
        for gi in range(g):
            mask = vm[bi, gi] & (tgts_np[bi] >= 0) & (tgts_np[bi] < 256)
            if not np.any(mask):
                continue
            a_seq = np.clip(acts_np[bi, gi, mask], 0, constants.N_ARROW_CLASSES - 1)
            t_seq = tgts_np[bi, mask]
            f1_jump = _binary_f1(is_jump[a_seq], is_jump[t_seq])
            f1_hs = _binary_f1(is_hs[a_seq], is_hs[t_seq])
            kind_acc = float(np.mean(kind_lut[a_seq] == kind_lut[t_seq]))
            state = playability.BioMechState()
            n_ds = n_jack = 0
            b_seq = beats_np[bi, mask] if beats_np is not None else None
            tm_seq = times_np[bi, mask] if times_np is not None else None
            for idx, code in enumerate(a_seq):
                state, tr = playability.step_biomech_transition(
                    state,
                    int(code),
                    beat=float(b_seq[idx]) if b_seq is not None else None,
                    time_sec=float(tm_seq[idx]) if tm_seq is not None else None,
                )
                n_ds += int(tr.doublestep)
                n_jack += int(tr.fast_jack)
            play_pen = float(n_ds + n_jack) / float(max(1, len(a_seq)))
            rewards[bi, gi] = (
                0.45 * f1_jump + 0.30 * kind_acc + 0.15 * f1_hs - 0.10 * play_pen
            )
    return torch.from_numpy(rewards).to(device=actions.device, dtype=torch.float32)


def count_hold_violations(actions: torch.Tensor, valid: torch.Tensor) -> int:
    """Count total StepMania hold legality violations across ``(B, G, L)`` rollouts."""
    acts_np = actions.detach().cpu().numpy().astype(np.int64)
    vm_np = valid.detach().cpu().numpy().astype(bool)
    total = 0
    for bi in range(acts_np.shape[0]):
        for gi in range(acts_np.shape[1]):
            seq = acts_np[bi, gi, vm_np[bi, gi]]
            if seq.size > 0:
                viol, _he, _ex = core_metrics.compute_chart_validity_violations(seq)
                total += int(viol)
    return total


def rloo_kl_loss(
    logp_pi: torch.Tensor,
    logp_ref: torch.Tensor,
    rewards: torch.Tensor,
    valid_mask: torch.Tensor,
    ce_loss: torch.Tensor,
    *,
    beta_kl: float = 0.05,
    lambda_ce: float = 0.10,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute XLA-safe RLOO policy-gradient loss with Schulman ``k3`` KL penalty.

    Zero ``.item()``, zero ``einsum``, zero rank-5 tensors, and static tensor
    masking ``g_mask = (std > 1e-4)`` for zero-variance groups.

    Args:
        logp_pi: Current policy token log-probabilities ``(B, G, L)``.
        logp_ref: Frozen reference token log-probabilities ``(B, G, L)``.
        rewards: Scalar sequence rewards ``(B, G)``.
        valid_mask: Boolean or float token validity mask ``(B, G, L)``.
        ce_loss: Scalar supervised anchor loss (e.g. PolyLoss-1 CE on human GT).
        beta_kl: Weight on exact ``k3`` reverse KL penalty.
        lambda_ce: Weight on supervised CE anchor term.

    Returns:
        Tuple ``(total_loss, stats)`` with detached scalar telemetry tensors.

    Raises:
        ValueError: If group size ``G < 2``.
    """
    group_size = int(logp_pi.shape[1])
    if group_size < 2:
        raise ValueError(f"RLOO requires group_size >= 2, got {group_size}")
    r = rewards.float()
    baseline = (r.sum(dim=1, keepdim=True) - r) / float(group_size - 1)
    adv = (r - baseline).clamp(-2.0, 2.0)
    g_mask = (r.std(dim=1, keepdim=True, unbiased=False) > 1e-4).float()
    vm = valid_mask.float()
    seq_logp = (logp_pi.float() * vm).sum(dim=-1) / vm.sum(dim=-1).clamp_min(1.0)
    pg = -(g_mask * adv.detach() * seq_logp).mean()
    log_ratio = (logp_ref.float() - logp_pi.float()).clamp(-10.0, 10.0)
    kl_mean = ((log_ratio.exp() - log_ratio - 1.0) * vm).sum() / vm.sum().clamp_min(1.0)
    ce_f = ce_loss.float()
    total = pg + float(beta_kl) * kl_mean + float(lambda_ce) * ce_f
    return total, {
        "pg": pg.detach(),
        "kl": kl_mean.detach(),
        "ce": ce_f.detach(),
        "reward_mean": r.mean().detach(),
        "reward_std": r.std(unbiased=False).detach(),
        "active_groups": g_mask.mean().detach(),
    }


def compute_ece_15bin(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    n_bins: int = 15,
) -> float:
    """Compute equal-width top-1 Expected Calibration Error (ECE).

    Args:
        logits: Unnormalized class logits ``(..., C)``.
        targets: Integer target class indices ``(...,)``.
        valid_mask: Optional boolean mask matching ``targets.shape``.
        n_bins: Number of equal-width confidence bins (default ``15``).

    Returns:
        Scalar ECE in ``[0.0, 1.0]`` (``0.0`` when zero valid tokens exist).
    """
    flat_logits = logits.detach().float().reshape(-1, int(logits.shape[-1]))
    flat_targets = targets.detach().to(torch.long).reshape(-1)
    mask = flat_targets != -100
    if valid_mask is not None:
        mask = mask & valid_mask.detach().to(torch.bool).reshape(-1)
    if not bool(mask.any()):
        return 0.0
    probs = nn_func.softmax(flat_logits[mask], dim=-1)
    confs, preds = probs.max(dim=-1)
    correct = (preds == flat_targets[mask]).float()
    edges = torch.linspace(0.0, 1.0, int(n_bins) + 1, device=confs.device)
    ece = torch.zeros((), dtype=torch.float32, device=confs.device)
    n_total = float(confs.numel())
    for i in range(int(n_bins)):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (
            (confs >= lo) & (confs <= hi) if i == 0 else (confs > lo) & (confs <= hi)
        )
        count = int(in_bin.sum().item())
        if count > 0:
            ece = ece + (correct[in_bin].mean() - confs[in_bin].mean()).abs() * (
                float(count) / n_total
            )
    return float(ece.item())


def check_rollback_guard(
    metrics: collections.abc.Mapping[str, float],
    base_metrics: collections.abc.Mapping[str, float],
    *,
    max_delta_ece: float = 0.0005,
    max_delta_nll: float = 0.0003,
) -> tuple[bool, list[str]]:
    """Verify calibration, NLL, and hold-legality rollback gates against baseline.

    Args:
        metrics: Candidate metrics with ``ece``, ``nll``, and ``viol``.
        base_metrics: Step-0 frozen baseline metrics with ``ece`` and ``nll``.
        max_delta_ece: Maximum permitted ECE regression (default ``+5 bps``).
        max_delta_nll: Maximum permitted NLL regression (default ``+3 bps``).

    Returns:
        Tuple ``(passed, reasons)``.
    """
    reasons: list[str] = []
    if float(metrics["ece"]) - float(base_metrics["ece"]) > float(max_delta_ece):
        reasons.append("delta_ece")
    if float(metrics["nll"]) - float(base_metrics["nll"]) > float(max_delta_nll):
        reasons.append("delta_nll")
    if float(metrics.get("viol", 0.0)) > 0.0:
        reasons.append("hold_viol")
    return (len(reasons) == 0), reasons


def load_step_audio(
    chart: datasets.SelectionChart,
    ds_cfg: config.SelectionDatasetConfig,
    start: int,
    end: int,
    *,
    pool_step_mert: bool,
) -> np.ndarray | None:
    """Load per-step audio windows for ``chart[start:end]`` when enabled."""
    if ds_cfg.audio_feature_type == constants.AUDIO_TYPE_NONE:
        return None
    if pool_step_mert and ds_cfg.audio_feature_type == constants.AUDIO_TYPE_MERT:
        return np.asarray(
            chart.get_ddcl_mert_pooled(radius=ds_cfg.audio_radius)[start:end],
            dtype=np.float32,
        )
    song_audio = chart.load_song_audio()
    if song_audio is None:
        return None
    return np.asarray(
        ds_audio.gather_step_audio_windows(
            song_audio, chart.times_sec[start:end], radius=ds_cfg.audio_radius
        ),
        dtype=np.float32,
    )


def sample_rloo_chunk_batch(
    charts: collections.abc.Sequence[datasets.SelectionChart],
    ds_cfg: config.SelectionDatasetConfig,
    rng: np.random.Generator,
    *,
    chart_weights: np.ndarray,
    pool_step_mert: bool,
) -> dict[str, np.ndarray]:
    """Sample a chunk batch with exact ``beats``, ``times``, and ``step_aux``."""
    bs, ctx = int(ds_cfg.batch_size), int(ds_cfg.context_len)
    indices = rng.choice(len(charts), size=bs, replace=True, p=chart_weights)
    prev_tokens = np.full((bs, ctx), constants.BLANK_TOKEN_ID, dtype=np.int64)
    targets = np.full((bs, ctx), -100, dtype=np.int64)
    valid_mask = np.zeros((bs, ctx), dtype=bool)
    beats = np.zeros((bs, ctx), dtype=np.float64)
    times = np.zeros((bs, ctx), dtype=np.float64)
    aux_buf: np.ndarray | None = None
    aud_buf: np.ndarray | None = None
    for b_idx, c_idx in enumerate(indices):
        chart = charts[int(c_idx)]
        mode = (
            int(rng.choice(ds_cfg.mirror_modes or constants.MIRROR_MODES))
            if ds_cfg.mirror_augment
            else 0
        )
        codes = chart.get_mirrored_arrow_codes(mode)
        c_aux = np.asarray(
            ds_aux.build_aux_features(chart, ds_cfg, mirror_mode=mode), dtype=np.float32
        )
        n = int(chart.n_steps)
        start = 0 if n <= ctx else int(rng.integers(0, n - ctx + 1))
        length = min(n, ctx)
        end = start + length
        if aux_buf is None:
            aux_buf = np.zeros((bs, ctx, c_aux.shape[-1]), dtype=np.float32)
        aux_buf[b_idx, :length] = c_aux[start:end]
        targets[b_idx, :length] = codes[start:end]
        valid_mask[b_idx, :length] = True
        beats[b_idx, :length] = chart.beats[start:end]
        times[b_idx, :length] = chart.times_sec[start:end]
        if start == 0:
            prev_tokens[b_idx, 0] = constants.START_TOKEN_ID
            prev_tokens[b_idx, 1:length] = codes[: max(0, length - 1)]
        else:
            prev_tokens[b_idx, :length] = codes[start - 1 : end - 1]
        aud = load_step_audio(chart, ds_cfg, start, end, pool_step_mert=pool_step_mert)
        if aud is not None:
            if aud_buf is None:
                aud_buf = np.zeros((bs, ctx, *aud.shape[1:]), dtype=aud.dtype)
            aud_buf[b_idx, :length] = aud
    assert aux_buf is not None
    batch: dict[str, np.ndarray] = {
        "prev_tokens": prev_tokens,
        "targets": targets,
        "aux": aux_buf,
        "step_aux": aux_buf,
        "valid_mask": valid_mask,
        "beats": beats,
        "times": times,
    }
    if aud_buf is not None:
        batch["step_audio"] = aud_buf
    return batch


__all__ = [
    "check_rollback_guard",
    "compute_ece_15bin",
    "count_hold_violations",
    "load_step_audio",
    "rloo_kl_loss",
    "sample_legal_rollouts",
    "sample_rloo_chunk_batch",
    "score_rollout_rewards",
]
