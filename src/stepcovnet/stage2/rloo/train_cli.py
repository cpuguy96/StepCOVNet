"""Phase 2C-B Online RLOO LoRA fine-tuning CLI for Stage-2 selection models.

Uses ``rloo_lora.disable_lora`` for zero extra ``pi_ref`` VRAM, Schulman ``k3``
reverse KL + PolyLoss-1 CE anchoring, strict Blind OOD firewall checks, and hard
``Delta ECE`` / ``Delta NLL`` / hold-violation rollback guards on ID val splits.
"""

from __future__ import annotations

import argparse
import collections.abc as cabc
import copy
import json
import math
import os
import pathlib
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet import runtime
from stepcovnet.core import ood_firewall
from stepcovnet.stage2 import (
    config,
    constants,
    datasets,
    losses,
    models,
    trainers_setup,
)
from stepcovnet.stage2.datasets import aux_features as ds_aux
from stepcovnet.stage2.rloo import lora as rloo_lora
from stepcovnet.stage2.rloo import rollout as rloo_rollout


def validate_inner_paths(
    *,
    config_path: str | pathlib.Path,
    init_weights: str | pathlib.Path,
    out_dir: str | pathlib.Path,
    ds_cfg: config.SelectionDatasetConfig | None = None,
    teacher_logits_dir: str | pathlib.Path | None = None,
) -> None:
    """Block any Blind OOD path from entering inner RLOO LoRA search."""
    ood_firewall.assert_inner_search_allowed(config_path, context="config")
    ood_firewall.assert_inner_search_allowed(init_weights, context="init_weights")
    ood_firewall.assert_inner_search_allowed(out_dir, context="out_dir")
    if teacher_logits_dir:
        ood_firewall.assert_inner_search_allowed(
            teacher_logits_dir, context="teacher_logits_dir"
        )
    if ds_cfg is None:
        return
    ood_firewall.assert_inner_search_allowed(
        ds_cfg.training_index_path, context="dataset.training_index_path"
    )
    if ds_cfg.data_root:
        ood_firewall.assert_inner_search_allowed(
            ds_cfg.data_root, context="dataset.data_root"
        )
    for idx, src in enumerate(ds_cfg.extra_sources or ()):
        for sub_idx, item in enumerate(src):
            if item:
                ood_firewall.assert_inner_search_allowed(
                    item, context=f"dataset.extra_sources[{idx}][{sub_idx}]"
                )


def _tile(t: torch.Tensor | None, group_size: int) -> torch.Tensor | None:
    return None if t is None else t.repeat_interleave(group_size, dim=0)


def _build_prev_actions(
    actions: torch.Tensor, start_tokens: torch.Tensor
) -> torch.Tensor:
    b, g, seq_len = actions.shape
    prev = torch.empty_like(actions)
    prev[:, :, 0] = start_tokens.view(b, 1).expand(b, g)
    if seq_len > 1:
        prev[:, :, 1:] = actions[:, :, :-1]
    return prev


def _gather_rollout_logp(
    model: nn.Module,
    prev_actions: torch.Tensor,
    actions: torch.Tensor,
    aux: torch.Tensor,
    *,
    step_aux: torch.Tensor | None,
    step_audio: torch.Tensor | None,
    valid_mask: torch.Tensor,
    group_size: int,
    return_kind_lp: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    b, g, seq_len = actions.shape
    bg = b * g
    out = model(
        prev_actions.reshape(bg, seq_len),
        aux.repeat_interleave(group_size, dim=0),
        step_aux=_tile(step_aux, group_size),
        step_audio=_tile(step_audio, group_size),
        valid_mask=valid_mask.reshape(bg, seq_len),
        return_future=False,
    )
    log_probs = nn_func.log_softmax(out["logits"].float(), dim=-1)
    safe = actions.reshape(bg, seq_len).clamp(0, constants.N_ARROW_CLASSES - 1)
    tok_lp = log_probs.gather(-1, safe.unsqueeze(-1)).squeeze(-1).view(b, g, seq_len)
    kind_lp = (
        rloo_rollout.aggregate_note_kind_log_probs(log_probs).view(b, g, seq_len, -1)
        if return_kind_lp
        else None
    )
    return tok_lp, kind_lp


def rloo_train_step(
    model: nn.Module,
    adapters: cabc.Sequence[rloo_lora.LoRALinear],
    *,
    prev_tokens: torch.Tensor,
    targets: torch.Tensor,
    aux: torch.Tensor,
    valid_mask: torch.Tensor,
    step_aux: torch.Tensor | None = None,
    step_audio: torch.Tensor | None = None,
    beats: torch.Tensor | np.ndarray | None = None,
    times: torch.Tensor | np.ndarray | None = None,
    optimizer: torch.optim.Optimizer,
    group_size: int = 4,
    chunk_len: int = 128,
    temp: float = 1.0,
    beta_kl: float = 0.05,
    lambda_ce: float = 0.10,
    polyloss_eps: float = 0.5,
    clip_norm: float = 1.0,
    allow_empty: bool = True,
    teacher_probs: torch.Tensor | None = None,
    lambda_kd: float = 0.0,
    kd_temperature: float = 1.0,
    trrd_mix_alpha: float = 0.5,
    kind_kl_weight: float = 0.0,
) -> dict[str, float]:
    """Execute one Phase 2C-B online RLOO + ``k3`` KL + TRRD/CE step."""
    seq_len = min(int(chunk_len), int(aux.shape[1]))
    prev_tok, tgt = prev_tokens[:, :seq_len], targets[:, :seq_len]
    aux_c, vm = aux[:, :seq_len], valid_mask[:, :seq_len].to(torch.bool)
    s_aux = step_aux[:, :seq_len] if step_aux is not None else None
    s_aud = step_audio[:, :seq_len] if step_audio is not None else None
    b_sl = beats[:, :seq_len] if beats is not None else None
    t_sl = times[:, :seq_len] if times is not None else None
    use_kd = teacher_probs is not None and float(lambda_kd) > 0.0
    use_kind_kl = float(kind_kl_weight) > 0.0
    tp_c = teacher_probs[:, :seq_len] if use_kd and teacher_probs is not None else None

    start_tokens = prev_tok[:, 0]
    was_training = model.training
    model.eval()
    actions, _lp_s, roll_vm = rloo_lora.sample_legal_rollouts(
        model,
        aux_c,
        step_aux=s_aux,
        step_audio=s_aud,
        valid_mask=vm,
        start_tokens=start_tokens,
        group_size=group_size,
        seq_len=seq_len,
        temp=temp,
        allow_empty=allow_empty,
    )
    viol = rloo_lora.count_hold_violations(actions, roll_vm)
    rewards = rloo_lora.score_rollout_rewards(actions, tgt, b_sl, t_sl, roll_vm)
    prev_actions = _build_prev_actions(actions, start_tokens)
    ref_gt_logits: torch.Tensor | None = None
    with torch.no_grad(), rloo_lora.disable_lora(model, adapters):
        logp_ref, ref_kind_lp = _gather_rollout_logp(
            model,
            prev_actions,
            actions,
            aux_c,
            step_aux=s_aux,
            step_audio=s_aud,
            valid_mask=roll_vm,
            group_size=group_size,
            return_kind_lp=use_kind_kl,
        )
        if use_kd:
            ref_gt_logits = model(
                prev_tok,
                aux_c,
                step_aux=s_aux,
                step_audio=s_aud,
                valid_mask=vm,
                return_future=False,
            )["logits"].detach()

    optimizer.zero_grad(set_to_none=True)
    # Keep eval() for logp_pi so base dropout matches logp_ref (exact kl=0 at init).
    logp_pi, pi_kind_lp = _gather_rollout_logp(
        model,
        prev_actions,
        actions,
        aux_c,
        step_aux=s_aux,
        step_audio=s_aud,
        valid_mask=roll_vm,
        group_size=group_size,
        return_kind_lp=use_kind_kl,
    )
    kind_kl = (
        rloo_rollout.note_kind_marginal_kl_from_log_probs(
            pi_kind_lp, ref_kind_lp, valid_mask=roll_vm
        )
        if use_kind_kl and pi_kind_lp is not None and ref_kind_lp is not None
        else None
    )
    kd_loss: torch.Tensor | None = None
    kd_stats: dict[str, torch.Tensor] = {}
    if use_kd and tp_c is not None:
        # Keep eval() for GT anchor so TRRD delta KL matches ref_gt_logits exactly.
        gt_out = model(
            prev_tok,
            aux_c,
            step_aux=s_aux,
            step_audio=s_aud,
            valid_mask=vm,
            return_future=False,
        )
        tgt_valid = vm & (tgt != -100)
        kd_loss, kd_stats = rloo_rollout.trrd_soft_kd_loss(
            gt_out["logits"],
            tp_c,
            ref_logits=ref_gt_logits,
            valid_mask=tgt_valid,
            temperature=kd_temperature,
            mix_alpha=trrd_mix_alpha,
        )
        if was_training:
            model.train()
        if float(lambda_ce) > 0.0:
            ce_loss, _ = losses.compute_selection_loss(
                gt_out["logits"], tgt, polyloss_eps=polyloss_eps
            )
        else:
            ce_loss = torch.zeros(
                (), device=gt_out["logits"].device, dtype=torch.float32
            )
    else:
        if was_training:
            model.train()
        gt_out = model(
            prev_tok,
            aux_c,
            step_aux=s_aux,
            step_audio=s_aud,
            valid_mask=vm,
            return_future=False,
        )
        ce_loss, _ = losses.compute_selection_loss(
            gt_out["logits"], tgt, polyloss_eps=polyloss_eps
        )
    total_loss, stats = rloo_lora.rloo_kl_loss(
        logp_pi,
        logp_ref,
        rewards,
        roll_vm,
        ce_loss,
        beta_kl=beta_kl,
        lambda_ce=lambda_ce,
        kind_kl=kind_kl,
        kind_kl_weight=kind_kl_weight,
        kd_loss=kd_loss,
        lambda_kd=lambda_kd,
    )
    total_loss.backward()
    trainable = [p for p in model.parameters() if p.requires_grad]
    grad_norm = float(nn.utils.clip_grad_norm_(trainable, max_norm=clip_norm).item())
    optimizer.step()
    out_stats = {
        "loss": float(total_loss.detach().item()),
        **{k: float(v.item()) for k, v in stats.items()},
        **{k: float(v.item()) for k, v in kd_stats.items()},
        "grad_norm": grad_norm,
        "viol": float(viol),
    }
    return out_stats


def _extract_id_windows(
    charts: cabc.Sequence[datasets.SelectionChart],
    ds_cfg: config.SelectionDatasetConfig,
    chunk_len: int,
    *,
    pool_step_mert: bool,
) -> list[dict[str, Any]]:
    windows: list[dict[str, Any]] = []
    for chart in charts:
        if chart.n_steps == 0:
            continue
        length = min(int(chunk_len), int(chart.n_steps))
        codes = np.asarray(chart.get_mirrored_arrow_codes(0), dtype=np.int64)[:length]
        aux_arr = np.asarray(
            ds_aux.build_aux_features(chart, ds_cfg, mirror_mode=0), dtype=np.float32
        )[:length]
        prev = np.empty((length,), dtype=np.int64)
        prev[0] = constants.START_TOKEN_ID
        prev[1:] = codes[: max(0, length - 1)]
        step_audio = rloo_rollout.load_step_audio(
            chart, ds_cfg, 0, length, pool_step_mert=pool_step_mert
        )
        windows.append(
            {
                "prev": prev,
                "tgt": codes,
                "aux": aux_arr,
                "step_aux": aux_arr,
                "step_audio": step_audio,
            }
        )
    return windows


@torch.no_grad()
def evaluate_id_windows(
    model: nn.Module,
    windows: cabc.Sequence[dict[str, Any]],
    *,
    device: torch.device,
    allow_empty: bool = True,
) -> dict[str, float]:
    """Compute ID teacher-forced NLL/ECE and greedy free-run metrics."""
    was_training = model.training
    model.eval()
    all_logits: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []
    nll_sum = 0.0
    tok_count = viol_total = 0
    j_tp = j_p = j_t = h_tp = h_p = h_t = k_ok = k_tot = 0
    is_hs = constants.IS_HOLD_START_CLASS
    is_jump = (
        np.sum(
            (constants.ARROW_TO_DIGITS == 1) | (constants.ARROW_TO_DIGITS == 2), axis=-1
        )
        >= 2
    ) & (~is_hs)
    kind_lut = constants.ARROW_TO_NOTE_KIND

    for win in windows:
        prev = torch.from_numpy(win["prev"]).unsqueeze(0).to(device)
        tgt = torch.from_numpy(win["tgt"]).unsqueeze(0).to(device)
        aux = torch.from_numpy(win["aux"]).unsqueeze(0).to(device)
        vm = torch.ones_like(tgt, dtype=torch.bool)
        s_aux = (
            torch.from_numpy(win["step_aux"]).unsqueeze(0).to(device)
            if win.get("step_aux") is not None
            else aux
        )
        s_aud = (
            torch.from_numpy(win["step_audio"]).unsqueeze(0).to(device)
            if win["step_audio"] is not None
            else None
        )
        logits = model(
            prev,
            aux,
            step_aux=s_aux,
            step_audio=s_aud,
            valid_mask=vm,
            return_future=False,
        )["logits"].float()
        nll_sum += float(
            nn_func.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="sum"
            ).item()
        )
        tok_count += int(tgt.numel())
        all_logits.append(logits.cpu().reshape(-1, logits.shape[-1]))
        all_targets.append(tgt.cpu().reshape(-1))
        acts, _, roll_vm = rloo_lora.sample_legal_rollouts(
            model,
            aux,
            step_aux=s_aux,
            step_audio=s_aud,
            valid_mask=vm,
            group_size=1,
            seq_len=int(aux.shape[1]),
            temp=0.0,
            allow_empty=allow_empty,
        )
        viol_total += rloo_lora.count_hold_violations(acts, roll_vm)
        a_np, t_np = acts[0, 0].cpu().numpy().astype(np.int64), win["tgt"]
        j_tp += int(np.sum(is_jump[a_np] & is_jump[t_np]))
        j_p += int(np.sum(is_jump[a_np]))
        j_t += int(np.sum(is_jump[t_np]))
        h_tp += int(np.sum(is_hs[a_np] & is_hs[t_np]))
        h_p += int(np.sum(is_hs[a_np]))
        h_t += int(np.sum(is_hs[t_np]))
        k_ok += int(np.sum(kind_lut[a_np] == kind_lut[t_np]))
        k_tot += int(t_np.size)

    if was_training:
        model.train()
    if tok_count == 0:
        return {
            "nll": 0.0,
            "ece": 0.0,
            "jump_f1": 0.0,
            "hold_f1": 0.0,
            "kind_acc": 0.0,
            "viol": 0.0,
        }
    return {
        "nll": nll_sum / float(tok_count),
        "ece": rloo_lora.compute_ece_15bin(
            torch.cat(all_logits), torch.cat(all_targets)
        ),
        "jump_f1": (2.0 * j_tp / (j_p + j_t)) if (j_p + j_t) else 1.0,
        "hold_f1": (2.0 * h_tp / (h_p + h_t)) if (h_p + h_t) else 1.0,
        "kind_acc": float(k_ok) / float(max(1, k_tot)),
        "viol": float(viol_total),
    }


def _cosine_step_lr(step: int, total_steps: int, base_lr: float, warmup: int) -> float:
    if warmup > 0 and step < warmup:
        return base_lr * float(step + 1) / float(warmup)
    prog = min(
        1.0, max(0.0, float(step - warmup) / float(max(1, total_steps - warmup)))
    )
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * prog))


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for ``train_selection_rloo``."""
    p = argparse.ArgumentParser(description="Phase 2C-B Online RLOO LoRA trainer.")
    p.add_argument("--config", required=True)
    p.add_argument("--init_weights", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--steps_per_epoch", type=int, default=300)
    p.add_argument("--batch_chunks", type=int, default=8)
    p.add_argument("--chunk_len", type=int, default=128)
    p.add_argument("--group_size", type=int, default=4)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=float, default=32.0)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--lora_head", action="store_true", default=False)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--temp", type=float, default=1.0)
    p.add_argument("--beta_kl", type=float, default=0.05)
    p.add_argument("--kind_kl_weight", type=float, default=0.0)
    p.add_argument(
        "--lambda_ce",
        type=float,
        default=None,
        help="Hard-GT PolyLoss CE weight (defaults to 0.0 w/ active KD, else 0.10).",
    )
    p.add_argument(
        "--teacher_logits_dir",
        default="",
        help="Path to frozen teacher KD .npz/.pt bundle or single-bundle directory.",
    )
    p.add_argument("--lambda_kd", type=float, default=0.10)
    p.add_argument("--kd_temperature", type=float, default=1.0)
    p.add_argument("--trrd_mix_alpha", type=float, default=0.5)
    p.add_argument("--polyloss_eps", type=float, default=0.5)
    p.add_argument("--eval_every", type=int, default=100)
    p.add_argument("--max_delta_ece", type=float, default=0.0005)
    p.add_argument("--max_delta_nll", type=float, default=0.0003)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv: cabc.Sequence[str] | None = None) -> int:
    """Run Phase 2C-B online RLOO LoRA fine-tuning with hard rollback guards."""
    args = build_parser().parse_args(argv)
    out_dir = pathlib.Path(args.out_dir)
    validate_inner_paths(
        config_path=args.config,
        init_weights=args.init_weights,
        out_dir=out_dir,
        teacher_logits_dir=args.teacher_logits_dir or None,
    )
    experiment = config.SelectionExperimentConfig.from_dict(
        json.loads(pathlib.Path(args.config).read_text(encoding="utf-8"))
    )
    validate_inner_paths(
        config_path=args.config,
        init_weights=args.init_weights,
        out_dir=out_dir,
        ds_cfg=experiment.dataset,
        teacher_logits_dir=args.teacher_logits_dir or None,
    )
    runtime.set_seed(int(args.seed))
    target_device = runtime.resolve_device(args.device)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_charts = datasets.load_selection_split(experiment.dataset, split="train")
    val_charts = datasets.load_selection_split(experiment.dataset, split="val")
    teacher_bundle = None
    _min_kd_coverage = 0.95
    _allow_partial_kd_env = "STEPCOVNET_ALLOW_PARTIAL_TEACHER_KD"
    if str(args.teacher_logits_dir).strip():
        bundle_path = rloo_rollout.resolve_teacher_bundle_path(args.teacher_logits_dir)
        teacher_bundle = datasets.load_teacher_kd_bundle(bundle_path)
        matched = 0
        for chart in train_charts:
            entry = teacher_bundle.get(chart.song_key, chart.difficulty)
            if entry is not None:
                if entry.n_steps != chart.n_steps:
                    raise ValueError(
                        f"KD step count mismatch for ({chart.song_key}, "
                        f"{chart.difficulty}): chart={chart.n_steps}, "
                        f"bundle={entry.n_steps}"
                    )
                matched += 1
        if matched == 0:
            raise ValueError(
                f"No training charts matched teacher KD bundle: {bundle_path}"
            )
        effective_lambda_kd = float(args.lambda_kd)
        kd_coverage = matched / max(1, len(train_charts))
        if effective_lambda_kd > 0.0 and kd_coverage < _min_kd_coverage:
            cov_msg = (
                f"Teacher KD bundle covers only {matched}/{len(train_charts)} "
                f"({kd_coverage:.1%}) training charts (< {_min_kd_coverage:.0%}): "
                f"{bundle_path}"
            )
            allow_partial = os.environ.get(_allow_partial_kd_env, "").strip() == "1"
            if not allow_partial:
                raise ValueError(
                    f"{cov_msg} (set {_allow_partial_kd_env}=1 only to "
                    "explicitly override)."
                )
            print(f"[rloo] WARNING: {cov_msg}", flush=True)
    else:
        effective_lambda_kd = 0.0
    kd_active = teacher_bundle is not None and effective_lambda_kd > 0.0
    effective_lambda_ce = (
        (0.0 if kd_active else 0.10)
        if args.lambda_ce is None
        else float(args.lambda_ce)
    )
    if teacher_bundle is not None:
        print(
            f"[rloo] teacher_kd={bundle_path} matched={matched}/{len(train_charts)} "
            f"top_k={teacher_bundle.top_k} alpha={args.trrd_mix_alpha} "
            f"T={args.kd_temperature} lambda_kd={effective_lambda_kd} "
            f"lambda_ce={effective_lambda_ce}",
            flush=True,
        )
    train_weights = datasets.chart_sampling_weights(train_charts)
    sample_ds_cfg = copy.deepcopy(experiment.dataset)
    sample_ds_cfg.batch_size, sample_ds_cfg.context_len = (
        int(args.batch_chunks),
        int(args.chunk_len),
    )
    pool_mert = bool(
        experiment.model.use_mert_attack_sustain
        and experiment.dataset.audio_feature_type == constants.AUDIO_TYPE_MERT
    )

    model = models.build_selection_model(experiment)
    trainers_setup.load_init_weights(model, args.init_weights)
    model = model.to(target_device)

    val_windows = _extract_id_windows(
        val_charts, experiment.dataset, int(args.chunk_len), pool_step_mert=pool_mert
    )
    base_metrics = evaluate_id_windows(model, val_windows, device=target_device)
    print(f"[rloo] base_id_metrics={json.dumps(base_metrics)}", flush=True)

    adapters = rloo_lora.inject_lora(
        model,
        r=int(args.lora_r),
        alpha=float(args.lora_alpha),
        dropout=float(args.lora_dropout),
        lora_head=bool(args.lora_head),
    )
    pstats = rloo_lora.lora_param_stats(model)
    print(f"[rloo] lora_params={json.dumps(pstats)}", flush=True)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(args.lr),
        weight_decay=0.0,
    )
    total_steps = max(1, int(args.epochs) * int(args.steps_per_epoch))
    warmup_steps = max(1, int(0.10 * total_steps))
    rng = np.random.default_rng(int(args.seed))
    best_score: tuple[float, float] | None = None
    best_metrics: dict[str, float] | None = None
    best_step, step, t0 = -1, 0, time.perf_counter()
    history: list[dict[str, Any]] = []

    for _ in range(int(args.epochs)):
        for _ in range(int(args.steps_per_epoch)):
            step += 1
            lr = _cosine_step_lr(step - 1, total_steps, float(args.lr), warmup_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = lr
            raw = rloo_rollout.sample_rloo_chunk_batch(
                train_charts,
                sample_ds_cfg,
                rng,
                chart_weights=train_weights,
                pool_step_mert=pool_mert,
                teacher_bundle=teacher_bundle,
            )
            stats = rloo_train_step(
                model,
                adapters,
                prev_tokens=torch.from_numpy(raw["prev_tokens"]).to(target_device),
                targets=torch.from_numpy(raw["targets"]).to(target_device),
                aux=torch.from_numpy(raw["aux"]).to(target_device),
                step_aux=torch.from_numpy(raw["step_aux"]).to(target_device)
                if "step_aux" in raw
                else None,
                valid_mask=torch.from_numpy(raw["valid_mask"]).to(target_device),
                step_audio=torch.from_numpy(raw["step_audio"]).to(target_device)
                if "step_audio" in raw
                else None,
                beats=raw.get("beats"),
                times=raw.get("times"),
                optimizer=optimizer,
                group_size=int(args.group_size),
                chunk_len=int(args.chunk_len),
                temp=float(args.temp),
                beta_kl=float(args.beta_kl),
                lambda_ce=effective_lambda_ce,
                polyloss_eps=float(args.polyloss_eps),
                teacher_probs=torch.from_numpy(raw["teacher_probs"]).to(target_device)
                if "teacher_probs" in raw
                else None,
                lambda_kd=effective_lambda_kd,
                kd_temperature=float(args.kd_temperature),
                trrd_mix_alpha=float(args.trrd_mix_alpha),
                kind_kl_weight=float(args.kind_kl_weight),
            )
            if step % max(1, int(args.eval_every)) == 0 or step == total_steps:
                ev = evaluate_id_windows(model, val_windows, device=target_device)
                passed, reasons = rloo_lora.check_rollback_guard(
                    ev,
                    base_metrics,
                    max_delta_ece=float(args.max_delta_ece),
                    max_delta_nll=float(args.max_delta_nll),
                )
                rec = {
                    "step": step,
                    "lr": lr,
                    "elapsed_s": time.perf_counter() - t0,
                    "train": stats,
                    "val": ev,
                    "guard_passed": passed,
                    "guard_reasons": reasons,
                }
                history.append(rec)
                print(f"[rloo] step={step} {json.dumps(rec)}", flush=True)
                if passed:
                    score = (ev["jump_f1"], ev["kind_acc"])
                    if best_score is None or score > best_score:
                        best_score, best_metrics, best_step = score, ev, step
                        torch.save(
                            rloo_lora.lora_state_dict(model, adapters),
                            out_dir / "lora_state.pt",
                        )
                        torch.save(
                            {
                                "format": "stepcovnet_selection_v1",
                                "experiment": experiment.as_dict(),
                                "state_dict": rloo_lora.merge_and_state_dict(
                                    model, adapters
                                ),
                                "extra": {"rloo_step": step, "val_metrics": ev},
                            },
                            out_dir / "best_rloo.pt",
                        )

    receipt = {
        "schema_version": 1,
        "promoted": best_step >= 0,
        "best_step": best_step,
        "base_metrics": base_metrics,
        "best_metrics": best_metrics,
        "lora_params": pstats,
        "history": history,
    }
    name = "rloo_summary.json" if best_step >= 0 else "rloo_rollback_receipt.json"
    (out_dir / name).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return 0


__all__ = [
    "build_parser",
    "evaluate_id_windows",
    "main",
    "rloo_train_step",
    "validate_inner_paths",
]
