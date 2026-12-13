"""Loss, trajectory weighting, Stage-1 jittered rollout, and training for meta-stacker."""

from __future__ import annotations

from stepcovnet.stacking.meta_stacker_training import (
    batches,
    jitter,
    loop,
    losses,
    rollout,
)
from stepcovnet.stacking.meta_stacker_training.batches import (
    item_to_device_tensors,
    pack_gpu_batches,
    pack_meta_stacker_batches,
    pack_val_batches,
)
from stepcovnet.stacking.meta_stacker_training.jitter import (
    apply_stage1_chart_jitter,
    apply_stage1_chart_jitter_with_map,
)
from stepcovnet.stacking.meta_stacker_training.loop import train_meta_stacker_fold
from stepcovnet.stacking.meta_stacker_training.losses import (
    MetaStackerLossConfig,
    Stage1JitterConfig,
    compute_logits_metrics,
    compute_meta_stacker_loss,
    compute_trajectory_step_weights,
    get_device_tables,
    get_rollout_device_luts,
)
from stepcovnet.stacking.meta_stacker_training.rollout import (
    build_rollout_chart_item,
    run_batched_rollout,
)

__all__ = [
    "MetaStackerLossConfig",
    "Stage1JitterConfig",
    "apply_stage1_chart_jitter",
    "apply_stage1_chart_jitter_with_map",
    "batches",
    "build_rollout_chart_item",
    "compute_logits_metrics",
    "compute_meta_stacker_loss",
    "compute_trajectory_step_weights",
    "get_device_tables",
    "get_rollout_device_luts",
    "item_to_device_tensors",
    "jitter",
    "loop",
    "losses",
    "pack_gpu_batches",
    "pack_meta_stacker_batches",
    "pack_val_batches",
    "rollout",
    "run_batched_rollout",
    "train_meta_stacker_fold",
]
