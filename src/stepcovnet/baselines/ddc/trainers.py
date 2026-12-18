"""Train a PyTorch DDC C-LSTM placement model (`donahue2017ddc`)."""

from __future__ import annotations

import pathlib
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet import runtime
from stepcovnet.baselines.ddc import config, datasets, evaluation, models
from stepcovnet.dataset_prep import training_index
from stepcovnet.slot48 import placement_common as pc

BEST_CHECKPOINT_FILENAME = pc.BEST_CHECKPOINT_FILENAME
LAST_EVAL_FILENAME = "eval_val_ddc.json"
BEST_EVAL_FILENAME = "eval_val_ddc_best.json"


def save_checkpoint(
    model: models.DdcClstmPlacementModel,
    path: str | pathlib.Path,
    *,
    extra: dict[str, Any] | None = None,
) -> pathlib.Path:
    """Save a PyTorch DDC checkpoint with config and weights.

    Args:
        model: Trained DDC model.
        path: Destination ``.pt`` path.
        extra: Optional metadata dictionary.

    Returns:
        Saved :class:`pathlib.Path`.
    """
    return pc.save_checkpoint(model, path, extra=extra)


def load_placement_model(
    path: str | pathlib.Path,
    *,
    device: str | torch.device | None = None,
) -> models.DdcClstmPlacementModel:
    """Load a saved PyTorch DDC placement checkpoint.

    Args:
        path: Path to a ``.pt`` checkpoint.
        device: Optional target compute device.

    Returns:
        Loaded :class:`DdcClstmPlacementModel` in eval mode.
    """
    target_device = runtime.resolve_device(device)
    ckpt = pc.load_state_payload(path)
    cfg = dict(ckpt["model_config"])
    cfg["dnn_sizes"] = tuple(cfg["dnn_sizes"])
    model = models.build_clstm_placement_model(**cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.to(target_device)
    model.eval()
    return model


def tensorboard_run_log_dir(callback_root_dir: str, model_name: str) -> pathlib.Path:
    """Return a per-run TensorBoard directory under the stage ``logs/`` tree.

    Args:
        callback_root_dir: Stage root shared by DDC placement runs.
        model_name: Run label.

    Returns:
        ``{callback_root_dir}/logs/{YYYYMMDD-HHMMSS}-{model_name}``.
    """
    return pc.tensorboard_run_log_dir(
        callback_root_dir, model_name, default_name="ddc_placement"
    )


def _write_eval_report(
    report: evaluation.PlacementEvalReport,
    path: pathlib.Path,
    *,
    weights: str,
) -> None:
    """Write a DDC placement eval JSON tagged with which weights were scored.

    Args:
        report: Val F-score report.
        path: Output JSON path.
        weights: ``last`` or ``best``.
    """
    payload = report.as_dict()
    payload["weights"] = weights
    pc.write_eval_report(path, payload, echo=True)


def _resolve_epoch_steps(
    configured: int,
    charts: list[datasets.PlacementChart],
    *,
    batch_size: int,
    nunroll: int,
) -> int:
    """Resolve explicit or ``-1`` (cover-generator) step count."""
    if int(configured) == -1:
        total_windows = sum(
            max(0, c.last_onset - nunroll + 2 - c.first_onset) for c in charts
        )
        return max(1, (total_windows + batch_size - 1) // batch_size)
    return max(1, int(configured))


def train_placement(
    experiment: config.PlacementExperimentConfig,
    *,
    device: str | torch.device | None = None,
    precision: str = "fp32",
) -> models.DdcClstmPlacementModel:
    """Load Dataset A charts, train the PyTorch C-LSTM, and save weights.

    Args:
        experiment: Placement experiment config.
        device: Optional target device override.
        precision: Precision mode (``"fp32"``, ``"bf16"``, ``"fp16"``, ``"auto"``).

    Returns:
        Trained :class:`DdcClstmPlacementModel`.

    Raises:
        ValueError: If train or val split is empty.
    """
    target_device, amp_dtype, scaler, output_dir = pc.setup_train_env(
        experiment.run, device, precision
    )
    train_charts, val_charts = pc.load_train_val_splits(
        datasets, experiment.dataset, training_index
    )

    model = models.build_clstm_placement_model(
        lstm_units=experiment.model.lstm_units,
        lstm_layers=experiment.model.lstm_layers,
        dropout_rate=experiment.model.dropout_rate,
        dnn_sizes=tuple(experiment.model.dnn_sizes),
        use_rnn_proj=(experiment.model.use_rnn_proj and not experiment.paper_faithful),
    ).to(target_device)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=float(experiment.run.learning_rate),
    )

    best_path = output_dir / BEST_CHECKPOINT_FILENAME
    writer = pc.open_summary_writer(experiment.run, tensorboard_run_log_dir)

    train_rng = np.random.default_rng(experiment.run.seed)
    steps_per_epoch = _resolve_epoch_steps(
        experiment.run.steps_per_epoch,
        train_charts,
        batch_size=experiment.dataset.batch_size,
        nunroll=experiment.dataset.nunroll,
    )
    val_steps = _resolve_epoch_steps(
        experiment.run.validation_steps,
        val_charts,
        batch_size=experiment.dataset.batch_size,
        nunroll=experiment.dataset.nunroll,
    )
    clipnorm = float(experiment.run.clipnorm)
    best_val_loss: float | None = None

    def _sample_batch(
        charts: list[datasets.PlacementChart], *, rng: np.random.Generator
    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
        return datasets.sample_train_batch(
            charts,
            batch_size=experiment.dataset.batch_size,
            nunroll=experiment.dataset.nunroll,
            rng=rng,
        )

    def _bce_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return nn_func.binary_cross_entropy_with_logits(logits.float(), targets.float())

    try:
        for epoch_idx in range(int(experiment.run.epoch)):
            epoch_num = epoch_idx + 1
            t0 = time.perf_counter()
            model.train()
            train_loss_accum = torch.zeros(
                (), device=target_device, dtype=torch.float32
            )
            for _ in range(steps_per_epoch):
                inputs_np, target_np = _sample_batch(train_charts, rng=train_rng)
                inputs, targets = pc.to_device_batch(
                    inputs_np, target_np, target_device
                )
                optimizer.zero_grad(set_to_none=True)
                with runtime.autocast_context(target_device, amp_dtype):
                    logits = model.forward_logits(inputs)
                    loss = _bce_loss(logits, targets)
                scaler.scale(loss).backward()
                if clipnorm > 0.0:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), clipnorm)
                scaler.step(optimizer)
                scaler.update()
                train_loss_accum += loss.detach().float()

            mean_train = float(train_loss_accum.item()) / float(steps_per_epoch)
            mean_val = pc.eval_batch_loss(
                model,
                val_charts,
                val_steps,
                experiment.run.seed + 1,
                _sample_batch,
                _bce_loss,
                target_device,
                amp_dtype,
            )
            elapsed = time.perf_counter() - t0
            print(
                f"Epoch {epoch_num}/{experiment.run.epoch} - {elapsed:.1f}s "
                f"- loss: {mean_train:.5f} - val_loss: {mean_val:.5f}",
                flush=True,
            )
            pc.log_tb_scalars(
                writer, epoch_num, {"loss/train": mean_train, "loss/val": mean_val}
            )
            if best_val_loss is None or mean_val < best_val_loss:
                best_val_loss = mean_val
                save_checkpoint(
                    model,
                    best_path,
                    extra={"epoch": epoch_num, "val_loss": mean_val},
                )
    finally:
        if writer is not None:
            writer.flush()
            writer.close()

    save_path = output_dir / f"{experiment.run.model_name}.pt"
    save_checkpoint(model, save_path, extra={"epoch": int(experiment.run.epoch)})
    print(f"saved {save_path}")

    last_report = evaluation.evaluate_placement(
        model, val_charts, seed=experiment.run.seed, device=target_device
    )
    _write_eval_report(last_report, output_dir / LAST_EVAL_FILENAME, weights="last")

    if best_path.is_file():
        best_model = load_placement_model(best_path, device=target_device)
        best_report = evaluation.evaluate_placement(
            best_model, val_charts, seed=experiment.run.seed, device=target_device
        )
        _write_eval_report(best_report, output_dir / BEST_EVAL_FILENAME, weights="best")
        print(f"saved {best_path}")
    return model
