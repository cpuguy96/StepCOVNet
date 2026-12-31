"""Epoch-end validation, EMA/best checkpoint saving, LR plateau, and early stopping."""

from __future__ import annotations

import dataclasses
import math
import pathlib
import time
from typing import Any

import torch
from torch import nn

from stepcovnet import runtime
from stepcovnet.stage2 import config, constants, datasets, evaluation, models


@dataclasses.dataclass
class EpochEvalState:
    """Mutable cross-epoch validation tracking and early-stopping state.

    Attributes:
        best_val_loss: Best raw or overall validation loss observed so far.
        best_val_acc: Best validation top-1 accuracy observed so far.
        best_ema_val_loss: Best dual-EMA shadow validation loss observed so far.
        best_ema_val_acc: Best dual-EMA shadow validation top-1 accuracy observed.
        best_report: Evaluation report dictionary corresponding to ``best_val_acc``.
        plateau_bad_evals: Consecutive validation checks without loss improvement.
        es_bad_evals: Consecutive validation checks without loss/acc improvement.
        stopped_early: True once early-stopping patience is exhausted.
    """

    best_val_loss: float = float("inf")
    best_val_acc: float = -1.0
    best_ema_val_loss: float = float("inf")
    best_ema_val_acc: float = -1.0
    best_report: dict[str, Any] = dataclasses.field(default_factory=dict)
    plateau_bad_evals: int = 0
    es_bad_evals: int = 0
    stopped_early: bool = False


def run_epoch_validation_and_checkpoints(
    eval_model: nn.Module,
    model: nn.Module,
    val_charts: list[datasets.SelectionChart],
    experiment: config.SelectionExperimentConfig,
    *,
    epoch: int,
    epoch_t0: float,
    data_s: float,
    gpu_s: float,
    tr_total: float,
    tr_ce: float,
    cur_lr: float,
    target_device: torch.device,
    is_tpu: bool,
    out_dir: pathlib.Path,
    optimizer: torch.optim.Optimizer,
    writer: Any,
    ema: Any | None,
    use_dual_ema: bool,
    state: EpochEvalState,
) -> tuple[bool, float]:
    """Run epoch-end validation when scheduled, update checkpoints/state, and log."""
    run_cfg = experiment.run
    should_eval = (
        ((epoch + 1) % max(1, int(run_cfg.eval_every_epochs)) == 0)
        or (epoch + 1 == int(run_cfg.epoch))
        or (epoch == 0)
    )
    if not should_eval:
        elapsed = time.perf_counter() - epoch_t0
        print(
            f"[ep {epoch + 1:03d}/{run_cfg.epoch:03d}] "
            f"tr_loss={tr_total:.4f} tr_ce={tr_ce:.4f} lr={cur_lr:.2e} "
            f"({elapsed:.1f}s data={data_s:.1f}s gpu={gpu_s:.1f}s val=0.0s)",
            flush=True,
        )
        return False, 0.0

    t_val0 = time.perf_counter()
    should_eval_ema = bool(
        ema is not None
        and use_dual_ema
        and (
            (epoch + 1) >= int(run_cfg.eval_ema_from_epoch)
            or (epoch + 1 == int(run_cfg.epoch))
        )
    )
    if is_tpu:
        runtime.synchronize(target_device)
    ema_report: dict[str, Any] | None = None
    val_ddcl_target_steps = evaluation.resolve_effective_ddcl_target_steps(
        0, experiment, target_device
    )
    if ema is not None and should_eval_ema:
        val_report, ema_report = evaluation.evaluate_selection_charts_with_ema(
            eval_model,
            val_charts,
            experiment,
            ema=ema,
            ema_target_model=model,
            device=target_device,
            audio_corruption=constants.GROUNDING_NONE,
            seed=run_cfg.seed,
            precision=run_cfg.eval_precision,
            ddcl_target_steps=val_ddcl_target_steps,
        )
    else:
        if ema is not None and not use_dual_ema:
            ema.apply_shadow(model)
        try:
            val_report = evaluation.evaluate_selection_charts(
                eval_model,
                val_charts,
                experiment,
                device=target_device,
                audio_corruption=constants.GROUNDING_NONE,
                seed=run_cfg.seed,
                precision=run_cfg.eval_precision,
                ddcl_target_steps=val_ddcl_target_steps,
            )
        except BaseException:
            if ema is not None and not use_dual_ema:
                ema.restore(model)
            raise

    micro = val_report["micro"]
    macro = val_report["macro"]
    v_loss = float(micro["loss"])
    v_ppl = float(micro["ppl"])
    v_acc = float(micro["top1_acc"])
    v_hold = float(micro["hold_acc"])
    ema_v_loss: float | None = (
        float(ema_report["micro"]["loss"])
        if (ema is not None and ema_report is not None)
        else None
    )
    ema_v_ppl: float | None = (
        float(ema_report["micro"]["ppl"])
        if (ema is not None and ema_report is not None)
        else None
    )
    if (
        not math.isfinite(v_loss)
        or not math.isfinite(v_ppl)
        or (ema_v_loss is not None and not math.isfinite(ema_v_loss))
        or (ema_v_ppl is not None and not math.isfinite(ema_v_ppl))
    ):
        if ema is not None and not use_dual_ema:
            ema.restore(model)
        val_s = time.perf_counter() - t_val0
        elapsed = time.perf_counter() - epoch_t0
        ema_bad_str = f" ema_val_loss={ema_v_loss}" if ema_v_loss is not None else ""
        print(
            f"[ep {epoch + 1:03d}/{run_cfg.epoch:03d}] "
            f"tr_ce={tr_ce:.4f} val_loss={v_loss} ppl={micro['ppl']:.3f} "
            f"acc={v_acc:.4f}{ema_bad_str} lr={cur_lr:.2e} "
            f"({elapsed:.1f}s data={data_s:.1f}s gpu={gpu_s:.1f}s val={val_s:.1f}s)",
            flush=True,
        )
        raise RuntimeError(
            f"Non-finite Stage-2 validation loss at epoch {epoch + 1}/"
            f"{run_cfg.epoch}: val_loss={v_loss}{ema_bad_str} "
            f"(eval_precision={run_cfg.eval_precision}, "
            f"model={experiment.model.model_type}; "
            "aborting early — prefer bf16/L4/TPU or fp32)."
        )

    writer.add_scalar("val/loss", v_loss, epoch + 1)
    writer.add_scalar("val/ppl", float(micro["ppl"]), epoch + 1)
    writer.add_scalar("val/top1_acc", v_acc, epoch + 1)
    writer.add_scalar("val/top2_acc", float(micro["top2_acc"]), epoch + 1)
    writer.add_scalar("val/hold_acc", v_hold, epoch + 1)
    writer.add_scalar("val/step_acc", float(micro["step_acc"]), epoch + 1)
    writer.add_scalar("val/macro_top1_acc", float(macro["top1_acc"]), epoch + 1)

    improved_loss = v_loss < state.best_val_loss - 1e-6
    if improved_loss:
        state.best_val_loss = v_loss
        models.save_selection_checkpoint(
            model,
            experiment,
            out_dir / "best.pt",
            extra={"epoch": epoch + 1, "val_micro": micro, "val_macro": macro},
        )
    improved_acc = v_acc > state.best_val_acc
    if improved_acc:
        state.best_val_acc = v_acc
        state.best_report = val_report
        models.save_selection_checkpoint(
            model,
            experiment,
            out_dir / "best_acc.pt",
            extra={"epoch": epoch + 1, "val_micro": micro, "val_macro": macro},
        )
    if ema is not None and not use_dual_ema:
        ema.restore(model)

    ema_log_str = ""
    if ema is not None and ema_report is not None:
        ema_micro = ema_report["micro"]
        ema_macro = ema_report["macro"]
        assert ema_v_loss is not None
        ema_v_acc = float(ema_micro["top1_acc"])
        writer.add_scalar("val/ema_loss", ema_v_loss, epoch + 1)
        writer.add_scalar("val/ema_top1_acc", ema_v_acc, epoch + 1)
        ema_extra = {
            "epoch": epoch + 1,
            "ema": True,
            "val_micro": ema_micro,
            "val_macro": ema_macro,
        }
        save_best_ema_loss = ema_v_loss < state.best_ema_val_loss - 1e-6
        save_best_ema_acc = ema_v_acc > state.best_ema_val_acc
        save_best_overall_loss = ema_v_loss < state.best_val_loss - 1e-6
        save_best_overall_acc = ema_v_acc > state.best_val_acc
        if save_best_ema_loss:
            state.best_ema_val_loss = ema_v_loss
        if save_best_ema_acc:
            state.best_ema_val_acc = ema_v_acc
        if save_best_overall_loss:
            state.best_val_loss = ema_v_loss
            improved_loss = True
        if save_best_overall_acc:
            state.best_val_acc = ema_v_acc
            improved_acc = True
            state.best_report = ema_report
        if save_best_ema_loss or save_best_overall_loss or save_best_overall_acc:
            with ema.average_parameters(model):
                if save_best_ema_loss:
                    models.save_selection_checkpoint(
                        model,
                        experiment,
                        out_dir / "best_ema.pt",
                        extra=ema_extra,
                    )
                if save_best_overall_loss:
                    models.save_selection_checkpoint(
                        model,
                        experiment,
                        out_dir / "best.pt",
                        extra=ema_extra,
                    )
                if save_best_overall_acc:
                    models.save_selection_checkpoint(
                        model,
                        experiment,
                        out_dir / "best_acc.pt",
                        extra=ema_extra,
                    )
        ema_log_str = f" ema_val_loss={ema_v_loss:.4f} ema_acc={ema_v_acc:.4f}"

    if improved_loss:
        state.plateau_bad_evals = 0
    else:
        state.plateau_bad_evals += 1
        if (
            run_cfg.lr_schedule == constants.LR_SCHEDULE_PLATEAU
            and state.plateau_bad_evals >= int(run_cfg.plateau_patience)
        ):
            state.plateau_bad_evals = 0
            for pg in optimizer.param_groups:
                pg["lr"] = max(
                    float(run_cfg.min_lr),
                    float(pg["lr"]) * float(run_cfg.plateau_factor),
                )

    es_patience = int(run_cfg.early_stopping_patience)
    es_min_ep = int(run_cfg.early_stopping_min_epochs)
    if es_patience > 0 and (epoch + 1) >= es_min_ep:
        if improved_loss or improved_acc:
            state.es_bad_evals = 0
        else:
            state.es_bad_evals += 1
            if state.es_bad_evals >= es_patience:
                state.stopped_early = True

    val_s = time.perf_counter() - t_val0
    elapsed = time.perf_counter() - epoch_t0
    print(
        f"[ep {epoch + 1:03d}/{run_cfg.epoch:03d}] "
        f"tr_ce={tr_ce:.4f} val_loss={v_loss:.4f} ppl={micro['ppl']:.3f} "
        f"acc={v_acc:.4f} top2={micro['top2_acc']:.4f} "
        f"hold={v_hold:.4f} step={micro['step_acc']:.4f} "
        f"macro_acc={macro['top1_acc']:.4f}{ema_log_str} lr={cur_lr:.2e} "
        f"({elapsed:.1f}s data={data_s:.1f}s gpu={gpu_s:.1f}s val={val_s:.1f}s)",
        flush=True,
    )
    return True, val_s


__all__ = [
    "EpochEvalState",
    "run_epoch_validation_and_checkpoints",
]
