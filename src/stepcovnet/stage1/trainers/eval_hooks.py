"""Validation loss pass, periodic slot-F1 evaluation, backup state, and final eval."""

from __future__ import annotations

import itertools
import pathlib
from typing import Any

import torch
from torch import nn

from stepcovnet import runtime
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.slot48 import placement_common as pc
from stepcovnet.stage1 import config, constants, evaluation
from stepcovnet.stage1.trainers import checkpoints, common, cuda_prefetch, loss_step

_EAGER_EVAL_ARCHS: frozenset[str] = frozenset(
    {
        constants.MODEL_ARCH_BIGLA_CONFORMER,
        constants.MODEL_ARCH_UNET_BIGLA,
    }
)


def should_use_eager_eval_on_compiled(
    model_arch: str,
    *,
    is_compiled: bool,
    is_tpu: bool,
) -> bool:
    """Return True when compiled CUDA eval must stay eager to avoid recompile storms.

    BiGLA families execute a dynamic-length Kogge-Stone chunk loop
    (``while offset < n_prev:`` in ``gla.py``) that recompiles across variable
    validation song lengths. All other compiled Stage-1 families execute
    compiled eval under ``torch.no_grad()`` with zero late recompiles and
    ~2-3x faster full-split validation. (Invariant: ``Stage1SelectiveSSM`` is
    safe only while ``AdaLNZeroBiSSMBlock`` in ``ssm_ops.py`` remains
    uncompiled in ``model_builder.compile_placement_blocks``.)
    """
    if not is_compiled or is_tpu:
        return False
    return str(model_arch) in _EAGER_EVAL_ARCHS


def run_val_loss_pass(
    *,
    raw_model: nn.Module,
    val_loader: Any,
    prepacked_val_batches: list[tuple[Any, ...]] | None,
    validation_steps: int,
    target_device: torch.device,
    is_tpu: bool,
    amp_dtype: torch.dtype | None,
    audio_dtype: torch.dtype | None,
    callables: loss_step.CompiledStepCallables,
    buffers: dict[str, Any],
) -> float:
    """Evaluate validation cross-entropy loss across ``validation_steps`` batches."""
    move_fn = common.resolve_facade_hook(
        "move_batch", common.move_batch, legacy_name="_move_batch"
    )
    raw_model.eval()
    val_loss_accum = torch.zeros((), device=target_device, dtype=torch.float32)
    val_source: Any = (
        iter(prepacked_val_batches)
        if prepacked_val_batches is not None
        else iter(val_loader)
    )
    val_prefetcher: cuda_prefetch.CudaAsyncBatchPrefetcher | None = None
    use_async_val = (
        validation_steps > 1
        and move_fn is common.move_batch
        and cuda_prefetch.should_use_cuda_async_prefetch(target_device, is_tpu=is_tpu)
    )
    if use_async_val:
        # Use direct copy-stream H2D (max_slab_bytes=0) for short per-epoch val passes
        # to avoid repeated cudaHostAlloc overhead while overlapping H2D with compute.
        val_prefetcher = cuda_prefetch.CudaAsyncBatchPrefetcher(
            itertools.islice(val_source, validation_steps),
            target_device,
            audio_dtype=audio_dtype,
            max_slab_bytes=0,
        )
        val_iter: Any = val_prefetcher
    else:
        val_iter = val_source
    try:
        with torch.no_grad():
            for _ in range(validation_steps):
                raw_val_batch = next(val_iter)
                if val_prefetcher is not None:
                    val_inputs = dict(raw_val_batch[0])
                    val_inputs.pop("_real_beat_counts", None)
                    val_slots = raw_val_batch[1]
                    val_mask = raw_val_batch[2]
                else:
                    val_inputs, val_slots, val_mask, _ = move_fn(
                        raw_val_batch, target_device, audio_dtype=audio_dtype
                    )
                with runtime.autocast_context(target_device, amp_dtype):
                    val_logits = callables.forward_logits_fn(val_inputs)
                    val_loss = (
                        callables.val_criterion_fn(
                            val_logits,
                            val_slots,
                            val_mask,
                            grid_weights_3d=buffers["grid_w_3d_buf"],
                            slot_pos_weights_3d=buffers["pos_w_3d_buf"],
                            dice_slot_mask_3d=buffers["dice_mask_3d_buf"],
                            soft_ece_centers_2d=buffers["ece_centers_2d_buf"],
                        )
                        if target_device.type == "tpu"
                        else callables.val_criterion_fn(val_logits, val_slots, val_mask)
                    )
                val_loss_accum = val_loss_accum + val_loss.detach().float()
    finally:
        if val_prefetcher is not None:
            val_prefetcher.close()
    if is_tpu:
        runtime.synchronize(target_device)
    return float(val_loss_accum.detach().cpu().item()) / float(validation_steps)


def evaluate_and_save_slot_f1(
    *,
    epoch_num: int,
    total_epochs: int,
    raw_model: nn.Module,
    eval_model: nn.Module,
    forward_hold_fn: Any,
    val_charts: list[ddcl_datasets.DdclChart],
    experiment: config.ItgptExperimentConfig,
    target_device: torch.device,
    is_tpu: bool,
    amp_dtype: torch.dtype | None,
    val_eval_batch_size: int,
    tpu_pad_buckets: tuple[int, ...] | None,
    writer: Any,
    best_slot_f1: float | None,
    best_slot_f1_epoch: int | None,
    es_bad_evals: int,
    es_patience: int,
    best_slot_f1_path: pathlib.Path,
) -> tuple[str, float | None, int | None, int, bool]:
    """Run ``M-slot48`` validation, update best slot-F1 checkpoint, and check early stop."""
    eval_mod = common.resolve_facade_attr("evaluation", evaluation)
    save_ckpt_fn = common.resolve_facade_hook(
        "save_checkpoint", checkpoints.save_checkpoint
    )
    if experiment.model.hold_event_head:
        eval_holds_fn = getattr(
            eval_mod, "evaluate_slot48_and_holds", evaluation.evaluate_slot48_and_holds
        )
        slot_report, hold_metrics = eval_holds_fn(
            raw_model,
            val_charts,
            seed=experiment.run.seed,
            max_beats=experiment.dataset.max_beats,
            difficulty_source=experiment.dataset.difficulty_source,
            device=target_device,
            amp_dtype=amp_dtype,
            batch_size=val_eval_batch_size,
            pad_buckets=tpu_pad_buckets,
            hold_forward_fn=forward_hold_fn,
        )
    else:
        eval_slot48_fn = getattr(
            eval_mod, "evaluate_slot48", evaluation.evaluate_slot48
        )
        slot_report = eval_slot48_fn(
            eval_model if is_tpu else raw_model,
            val_charts,
            seed=experiment.run.seed,
            max_beats=experiment.dataset.max_beats,
            device=target_device,
            amp_dtype=amp_dtype,
            batch_size=val_eval_batch_size,
            pad_buckets=tpu_pad_buckets,
        )
        hold_metrics = {}

    slot_f1_log_str = (
        f" val_slot_f1={slot_report.f1_at_05:.4f}({slot_report.f1_max:.4f})"
    )
    hold_msg = (
        f" hs_f1={hold_metrics['hold_start_f1']:.4f}"
        f"({hold_metrics['hold_start_f1_max']:.4f})"
        f" he_f1={hold_metrics['hold_end_f1']:.4f}"
        f"({hold_metrics['hold_end_f1_max']:.4f})"
        if hold_metrics
        else ""
    )
    tb_metrics: dict[str, float] = {
        "val_slot_f1_at_05": float(slot_report.f1_at_05),
        "val_slot_f1_max": float(slot_report.f1_max),
    }
    if hold_metrics:
        tb_metrics.update(
            {
                "val_hold_start_f1": float(hold_metrics["hold_start_f1"]),
                "val_hold_start_f1_max": float(hold_metrics["hold_start_f1_max"]),
                "val_hold_end_f1": float(hold_metrics["hold_end_f1"]),
                "val_hold_end_f1_max": float(hold_metrics["hold_end_f1_max"]),
            }
        )
    pc.log_tb_scalars(writer, epoch_num, tb_metrics)

    stopped_early = False
    if best_slot_f1 is None or slot_report.f1_at_05 > best_slot_f1:
        prev_f1 = "None" if best_slot_f1 is None else f"{best_slot_f1:.5f}"
        best_slot_f1 = float(slot_report.f1_at_05)
        best_slot_f1_epoch = epoch_num
        es_bad_evals = 0
        f1_extra: dict[str, Any] = {
            "epoch": epoch_num,
            "val_slot_f1_at_05": best_slot_f1,
            "val_slot_f1_max": float(slot_report.f1_max),
            "mert_cache_suffix": str(experiment.dataset.mert_cache_suffix),
        }
        if experiment.dataset.secondary_mert_cache_suffix:
            f1_extra["secondary_mert_cache_suffix"] = str(
                experiment.dataset.secondary_mert_cache_suffix
            )
        if experiment.dataset.tertiary_mert_cache_suffix:
            f1_extra["tertiary_mert_cache_suffix"] = str(
                experiment.dataset.tertiary_mert_cache_suffix
            )
        if experiment.dataset.preserve_primary_layers:
            f1_extra["preserve_primary_layers"] = True
        if hold_metrics:
            f1_extra["hold_event_metrics"] = hold_metrics
        save_ckpt_fn(raw_model, best_slot_f1_path, extra=f1_extra)
        print(
            f"Epoch {epoch_num}: val_slot_f1_at_05 improved from "
            f"{prev_f1} to {slot_report.f1_at_05:.5f} "
            f"(f1_max={slot_report.f1_max:.5f} @ "
            f"{slot_report.best_threshold:.2f}{hold_msg}), saving model to "
            f"{best_slot_f1_path}",
            flush=True,
        )
    else:
        es_bad_evals += 1
        print(
            f"Epoch {epoch_num}: "
            f"val_slot_f1_at_05={slot_report.f1_at_05:.5f} "
            f"(f1_max={slot_report.f1_max:.5f}{hold_msg}; "
            f"best={best_slot_f1:.5f} @ ep {best_slot_f1_epoch})",
            flush=True,
        )
        if es_patience > 0 and es_bad_evals >= es_patience:
            stopped_early = True
            print(
                f"[early stop] epoch={epoch_num}/{total_epochs} "
                f"es_bad_evals={es_bad_evals}/{es_patience} "
                f"best_slot_f1={best_slot_f1:.5f} @ ep {best_slot_f1_epoch}",
                flush=True,
            )

    return (
        slot_f1_log_str,
        best_slot_f1,
        best_slot_f1_epoch,
        es_bad_evals,
        stopped_early,
    )


def build_backup_extra(
    *,
    epoch_num: int,
    global_step: int,
    optimizer: torch.optim.Optimizer,
    ema: Any,
    is_tpu: bool,
    best_val_loss: float | None,
    best_slot_f1: float | None,
    best_slot_f1_epoch: int | None,
    es_bad_evals: int,
) -> dict[str, Any]:
    """Assemble resumable backup checkpoint metadata dictionary."""
    backup_extra: dict[str, Any] = {
        "completed_epoch": epoch_num,
        "global_step": global_step,
        "optimizer_state_dict": (
            runtime.to_cpu_state(optimizer.state_dict())
            if is_tpu
            else optimizer.state_dict()
        ),
        "best_val_loss": best_val_loss,
        "best_slot_f1": best_slot_f1,
        "best_slot_f1_epoch": best_slot_f1_epoch,
        "es_bad_evals": es_bad_evals,
    }
    if ema is not None:
        backup_extra["ema_state_dict"] = ema.state_dict()
    return backup_extra


def evaluate_final_checkpoints(
    *,
    raw_model: nn.Module,
    eval_model: nn.Module,
    val_charts: list[ddcl_datasets.DdclChart],
    experiment: config.ItgptExperimentConfig,
    output_dir: pathlib.Path,
    best_path: pathlib.Path,
    best_slot_f1_path: pathlib.Path,
    target_device: torch.device,
    is_tpu: bool,
    amp_dtype: torch.dtype | None,
    val_eval_batch_size: int,
    tpu_pad_buckets: tuple[int, ...] | None,
) -> None:
    """Evaluate and write final ``M-slot48`` JSON reports for last/best checkpoints."""
    eval_mod = common.resolve_facade_attr("evaluation", evaluation)
    eval_slot48_fn = getattr(eval_mod, "evaluate_slot48", evaluation.evaluate_slot48)
    load_model_fn = common.resolve_facade_hook(
        "load_placement_model", checkpoints.load_placement_model
    )
    write_report_fn = common.resolve_facade_hook(
        "write_eval_report",
        common.write_eval_report,
        legacy_name="_write_eval_report",
    )

    last_report = eval_slot48_fn(
        eval_model if is_tpu else raw_model,
        val_charts,
        seed=experiment.run.seed,
        max_beats=experiment.dataset.max_beats,
        device=target_device,
        amp_dtype=amp_dtype,
        batch_size=val_eval_batch_size,
        pad_buckets=tpu_pad_buckets,
    )
    write_report_fn(last_report, output_dir / common.LAST_EVAL_FILENAME, weights="last")

    for ckpt_path, eval_name, tag in (
        (best_path, common.BEST_EVAL_FILENAME, "best"),
        (best_slot_f1_path, common.BEST_SLOT_F1_EVAL_FILENAME, "best_slot_f1"),
    ):
        if ckpt_path.is_file():
            loaded_model = load_model_fn(ckpt_path, device=target_device)
            runtime.prepare_model_for_tpu(loaded_model, target_device)
            ckpt_report = eval_slot48_fn(
                loaded_model,
                val_charts,
                seed=experiment.run.seed,
                max_beats=experiment.dataset.max_beats,
                device=target_device,
                amp_dtype=amp_dtype,
                batch_size=val_eval_batch_size,
                pad_buckets=tpu_pad_buckets,
            )
            write_report_fn(ckpt_report, output_dir / eval_name, weights=tag)
            print(f"saved {ckpt_path}", flush=True)


def save_epoch_loss_checkpoints(
    *,
    epoch_num: int,
    raw_model: nn.Module,
    last_path: pathlib.Path,
    best_path: pathlib.Path,
    mean_val_loss: float,
    best_val_loss: float | None,
    mert_cache_suffix: str,
    secondary_mert_cache_suffix: str = "",
    tertiary_mert_cache_suffix: str = "",
    preserve_primary_layers: bool = False,
) -> float:
    """Save last and improved best-val-loss checkpoints, returning updated best."""
    save_ckpt_fn = common.resolve_facade_hook(
        "save_checkpoint", checkpoints.save_checkpoint
    )
    extra: dict[str, Any] = {
        "epoch": epoch_num,
        "val_loss": mean_val_loss,
        "mert_cache_suffix": str(mert_cache_suffix),
    }
    if secondary_mert_cache_suffix:
        extra["secondary_mert_cache_suffix"] = str(secondary_mert_cache_suffix)
    if tertiary_mert_cache_suffix:
        extra["tertiary_mert_cache_suffix"] = str(tertiary_mert_cache_suffix)
    if preserve_primary_layers:
        extra["preserve_primary_layers"] = True
    save_ckpt_fn(raw_model, last_path, extra=extra)
    if best_val_loss is None or mean_val_loss < best_val_loss:
        prev_str = "inf" if best_val_loss is None else f"{best_val_loss:.5f}"
        best_val_loss = mean_val_loss
        save_ckpt_fn(raw_model, best_path, extra=extra)
        print(
            f"Epoch {epoch_num}: val_loss improved from {prev_str} "
            f"to {mean_val_loss:.5f}, saving model to {best_path}",
            flush=True,
        )
    return best_val_loss


def log_epoch_diagnostics(
    *,
    epoch_num: int,
    total_epochs: int,
    mean_train_loss: float,
    mean_val_loss: float,
    slot_f1_log_str: str,
    current_lr: float,
    elapsed: float,
    data_s: float,
    gpu_s: float,
    val_s: float,
    steps_per_epoch: int,
    batch_size: int,
    target_device: torch.device,
    amp_dtype: torch.dtype | None,
    is_compiled: bool,
    peak_gpu_util_pct: float | None,
    peak_mem_util_pct: float | None,
    warned_flags: set[str],
    steady_epoch: int | None = None,
    prior_min_steady_gpu_s: float | None = None,
) -> None:
    """Print per-epoch loss/timing line, steady GPU line, and any perf warnings."""
    resolved_steady_ep = (
        int(steady_epoch)
        if steady_epoch is not None
        else (
            3
            if (is_compiled and target_device.type == "cuda" and total_epochs >= 3)
            else 2
        )
    )
    print(
        f"[ep {epoch_num:03d}/{total_epochs:03d}] "
        f"loss={mean_train_loss:.5f} val_loss={mean_val_loss:.5f}"
        f"{slot_f1_log_str} lr={current_lr:.2e} "
        f"({elapsed:.2f}s data={data_s:.2f}s gpu={gpu_s:.2f}s val={val_s:.2f}s)",
        flush=True,
    )
    vram_pressure = (
        runtime.perf.query_cuda_vram_pressure(target_device)
        if target_device.type == "cuda"
        else None
    )
    peak_vram_gib = vram_pressure[0] if vram_pressure is not None else None
    total_vram_gib = vram_pressure[1] if vram_pressure is not None else None
    if epoch_num in (2, resolved_steady_ep):
        print(
            runtime.format_steady_perf_line(
                epoch_num=epoch_num,
                gpu_s=gpu_s,
                steps_per_epoch=steps_per_epoch,
                batch_size=int(batch_size),
                gpu_util_pct=peak_gpu_util_pct,
                gpu_mem_pct=peak_mem_util_pct,
                peak_vram_gib=peak_vram_gib,
                total_vram_gib=total_vram_gib,
            ),
            flush=True,
        )
    for perf_msg in runtime.collect_epoch_perf_warnings(
        epoch_num=epoch_num,
        device=target_device,
        data_s=data_s,
        gpu_s=gpu_s,
        val_s=val_s,
        steps_per_epoch=steps_per_epoch,
        amp_dtype=amp_dtype,
        compiled=is_compiled,
        should_eval=True,
        gpu_util_pct=peak_gpu_util_pct if epoch_num == resolved_steady_ep else None,
        warned_flags=warned_flags,
        steady_epoch=resolved_steady_ep,
        peak_vram_gib=peak_vram_gib,
        total_vram_gib=total_vram_gib,
        prior_min_steady_gpu_s=prior_min_steady_gpu_s,
    ):
        print(perf_msg, flush=True)


__all__ = [
    "build_backup_extra",
    "evaluate_and_save_slot_f1",
    "evaluate_final_checkpoints",
    "log_epoch_diagnostics",
    "run_val_loss_pass",
    "save_epoch_loss_checkpoints",
    "should_use_eager_eval_on_compiled",
]
