"""Shared training step helper for ITGPT model tests."""

from __future__ import annotations

import torch

from stepcovnet.stage1 import config, trainers
from stepcovnet.stage1.models.baselines import itgpt as models


def _one_train_step(
    model: models.ItgptPlacementModel,
    run_cfg: config.ItgptRunConfig,
    inputs: dict[str, torch.Tensor],
    labels: torch.Tensor,
    mask: torch.Tensor,
) -> float:
    """Run a single PyTorch forward/backward/step and return scalar loss."""
    optimizer = trainers.build_optimizer(model, run_cfg)
    criterion = models.ItgptPlacementLoss()
    model.train()
    optimizer.zero_grad()
    logits = model.forward_logits(inputs)
    loss = criterion(logits, labels, mask)
    loss.backward()
    optimizer.step()
    model.eval()
    return float(loss.detach().item())
