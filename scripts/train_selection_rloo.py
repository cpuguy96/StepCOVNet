#!/usr/bin/env python3
"""Phase 2C-B Online RLOO LoRA fine-tuning CLI for Stage-2 selection models.

Uses ``rloo_lora.disable_lora`` for zero extra ``pi_ref`` VRAM, Schulman ``k3``
reverse KL + PolyLoss-1 CE anchoring, strict Blind OOD firewall checks, and hard
``Delta ECE`` / ``Delta NLL`` / hold-violation rollback guards on ID val splits.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import pathlib
import sys
import time
from collections.abc import Sequence
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as nn_func  # noqa: E402

from stepcovnet import runtime  # noqa: E402
from stepcovnet.e2e_eval import ood_firewall  # noqa: E402
from stepcovnet.stage2 import (  # noqa: E402
    config,
    constants,
    datasets,
    losses,
    models,
    rloo_lora,
    trainers_setup,
)
from stepcovnet.stage2.datasets import audio as ds_audio  # noqa: E402
from stepcovnet.stage2.datasets import aux_features as ds_aux  # noqa: E402


def validate_inner_paths(
    *,
    config_path: str | pathlib.Path,
    init_weights: str | pathlib.Path,
    out_dir: str | pathlib.Path,
    ds_cfg: config.SelectionDatasetConfig | None = None,
) -> None:
    """Block any Blind OOD path from entering inner RLOO LoRA search."""
    ood_firewall.assert_inner_search_allowed(config_path, context="config")
    ood_firewall.assert_inner_search_allowed(init_weights, context="init_weights")
    ood_firewall.assert_inner_search_allowed(out_dir, context="out_dir")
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
    """Repeat a batch-leading tensor ``group_size`` times along dim 0."""
    return None if t is None else t.repeat_interleave(group_size, dim=0)


def _build_prev_actions(
    actions: torch.Tensor, start_tokens: torch.Tensor
) -> torch.Tensor:
    """Shift sampled ``(B, G, L)`` actions right by 1, prepending ``start_tokens``."""
    b, g, seq_len = actions.shape
    prev = torch.empty_like(actions)
    prev[:, :, 0] = start_tokens.view(b, 1).expand(b, g)
    if seq_len > 1:
        prev[:, :, 1:] = actions[:, :, :-1]
    return prev


def _gather_token_logp(
    model: nn.Module,
    prev_actions: torch.Tensor,
    actions: torch.Tensor,
    aux: torch.Tensor,
    *,
    step_aux: torch.Tensor | None,
    step_audio: torch.Tensor | None,
    valid_mask: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Run teacher-forced forward on ``(B*G, L)`` rolled-out sequences."""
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
    return log_probs.gather(-1, safe.unsqueeze(-1)).squeeze(-1).view(b, g, seq_len)


def rloo_train_step(
    model: nn.Module,
    adapters: Sequence[rloo_lora.LoRALinear],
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
) -> dict[str, float]:
    """Execute one Phase 2C-B online RLOO + ``k3`` KL + PolyLoss-1 CE step."""
    seq_len = min(int(chunk_len), int(aux.shape[1]))
    prev_tok, tgt = prev_tokens[:, :seq_len], targets[:, :seq_len]
    aux_c, vm = aux[:, :seq_len], valid_mask[:, :seq_len].to(torch.bool)
    s_aux = step_aux[:, :seq_len] if step_aux is not None else None
    s_aud = step_audio[:, :seq_len] if step_audio is not None else None
    b_sl = beats[:, :seq_len] if beats is not None else None
    t_sl = times[:, :seq_len] if times is not None else None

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
    with torch.no_grad(), rloo_lora.disable_lora(model, adapters):
        logp_ref = _gather_token_logp(
            model,
            prev_actions,
            actions,
            aux_c,
            step_aux=s_aux,
            step_audio=s_aud,
            valid_mask=roll_vm,
            group_size=group_size,
        )

    if was_training:
        model.train()
    optimizer.zero_grad(set_to_none=True)
    logp_pi = _gather_token_logp(
        model,
        prev_actions,
        actions,
        aux_c,
        step_aux=s_aux,
        step_audio=s_aud,
        valid_mask=roll_vm,
        group_size=group_size,
    )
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
    )
    total_loss.backward()
    trainable = [p for p in model.parameters() if p.requires_grad]
    grad_norm = float(nn.utils.clip_grad_norm_(trainable, max_norm=clip_norm).item())
    optimizer.step()
    return {
        "loss": float(total_loss.detach().item()),
        **{k: float(v.item()) for k, v in stats.items()},
        "grad_norm": grad_norm,
        "viol": float(viol),
    }


def _extract_id_windows(
    charts: Sequence[datasets.SelectionChart],
    ds_cfg: config.SelectionDatasetConfig,
    chunk_len: int,
    *,
    pool_step_mert: bool,
) -> list[dict[str, Any]]:
    """Build deterministic ID validation windows for NLL, ECE, and free-run checks."""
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
        if length > 1:
            prev[1:] = codes[:-1]
        step_audio = None
        if ds_cfg.audio_feature_type != constants.AUDIO_TYPE_NONE:
            if (
                pool_step_mert
                and ds_cfg.audio_feature_type == constants.AUDIO_TYPE_MERT
            ):
                step_audio = np.asarray(
                    chart.get_ddcl_mert_pooled(radius=ds_cfg.audio_radius),
                    dtype=np.float32,
                )[:length]
            else:
                song_audio = chart.load_song_audio()
                if song_audio is not None:
                    step_audio = np.asarray(
                        ds_audio.gather_step_audio_windows(
                            song_audio,
                            chart.times_sec[:length],
                            radius=ds_cfg.audio_radius,
                        ),
                        dtype=np.float32,
                    )[:length]
        windows.append(
            {"prev": prev, "tgt": codes, "aux": aux_arr, "step_audio": step_audio}
        )
    return windows


@torch.no_grad()
def evaluate_id_windows(
    model: nn.Module,
    windows: Sequence[dict[str, Any]],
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
        s_aud = (
            torch.from_numpy(win["step_audio"]).unsqueeze(0).to(device)
            if win["step_audio"] is not None
            else None
        )
        logits = model(prev, aux, step_audio=s_aud, valid_mask=vm, return_future=False)[
            "logits"
        ].float()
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
    """Linear warmup + cosine decay learning rate."""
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
    p.add_argument("--lambda_ce", type=float, default=0.10)
    p.add_argument("--polyloss_eps", type=float, default=0.5)
    p.add_argument("--eval_every", type=int, default=100)
    p.add_argument("--max_delta_ece", type=float, default=0.0005)
    p.add_argument("--max_delta_nll", type=float, default=0.0003)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """Run Phase 2C-B online RLOO LoRA fine-tuning with hard rollback guards."""
    args = build_parser().parse_args(argv)
    out_dir = pathlib.Path(args.out_dir)
    validate_inner_paths(
        config_path=args.config, init_weights=args.init_weights, out_dir=out_dir
    )
    experiment = config.SelectionExperimentConfig.from_dict(
        json.loads(pathlib.Path(args.config).read_text(encoding="utf-8"))
    )
    validate_inner_paths(
        config_path=args.config,
        init_weights=args.init_weights,
        out_dir=out_dir,
        ds_cfg=experiment.dataset,
    )
    runtime.set_seed(int(args.seed))
    target_device = runtime.resolve_device(args.device)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_charts = datasets.load_selection_split(experiment.dataset, split="train")
    val_charts = datasets.load_selection_split(experiment.dataset, split="val")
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
            raw = datasets.sample_sequence_batch(
                train_charts,
                sample_ds_cfg,
                rng,
                chart_weights=train_weights,
                include_step_audio=True,
                pool_step_mert=pool_mert,
            )
            stats = rloo_train_step(
                model,
                adapters,
                prev_tokens=torch.from_numpy(raw["prev_tokens"]).to(target_device),
                targets=torch.from_numpy(raw["targets"]).to(target_device),
                aux=torch.from_numpy(raw["aux"]).to(target_device),
                valid_mask=torch.from_numpy(raw["valid_mask"]).to(target_device),
                step_audio=torch.from_numpy(raw["step_audio"]).to(target_device)
                if "step_audio" in raw
                else None,
                optimizer=optimizer,
                group_size=int(args.group_size),
                chunk_len=int(args.chunk_len),
                temp=float(args.temp),
                beta_kl=float(args.beta_kl),
                lambda_ce=float(args.lambda_ce),
                polyloss_eps=float(args.polyloss_eps),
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


if __name__ == "__main__":
    raise SystemExit(main())
