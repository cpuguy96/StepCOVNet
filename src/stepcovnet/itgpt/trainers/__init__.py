"""Train a PyTorch ITGPT hierarchical placement model (`omalley2026itgpt`)."""

from __future__ import annotations

import random as random  # noqa: PLC0414
import time as time  # noqa: PLC0414

from stepcovnet import _placement_common as pc  # noqa: F401
from stepcovnet import runtime as runtime  # noqa: PLC0414
from stepcovnet.itgpt import arch_families as arch_families  # noqa: PLC0414
from stepcovnet.itgpt import config as config  # noqa: PLC0414
from stepcovnet.itgpt import constants as constants  # noqa: PLC0414
from stepcovnet.itgpt import datasets as datasets  # noqa: PLC0414
from stepcovnet.itgpt import evaluation as evaluation  # noqa: PLC0414
from stepcovnet.itgpt import losses as losses  # noqa: PLC0414
from stepcovnet.itgpt import models as models  # noqa: PLC0414
from stepcovnet.itgpt.trainers.augmentation import (
    apply_silence_negative_aug,
    apply_silence_negative_aug_impl,
    apply_silence_negative_aug_with_holds,
    build_self_cond_draft_probs,
)
from stepcovnet.itgpt.trainers.checkpoints import (
    OPTIONAL_WARMSTART_PREFIXES,
    RETIRED_MODEL_CONFIG_KEYS,
    load_init_weights,
    load_placement_model,
    save_checkpoint,
    tensorboard_run_log_dir,
)
from stepcovnet.itgpt.trainers.common import (
    BACKUP_DIRNAME,
    BACKUP_FILENAME,
    BEST_CHECKPOINT_FILENAME,
    BEST_EVAL_FILENAME,
    BEST_SLOT_F1_CHECKPOINT_FILENAME,
    BEST_SLOT_F1_EVAL_FILENAME,
    LAST_CHECKPOINT_FILENAME,
    LAST_EVAL_FILENAME,
    ItgptPlacementLoss,
    compile_tpu_callable,
    move_batch,
    should_tpu_sync_step,
    unwrap_model,
    write_eval_report,
)
from stepcovnet.itgpt.trainers.eval_hooks import (
    build_backup_extra,
    evaluate_and_save_slot_f1,
    evaluate_final_checkpoints,
    run_val_loss_pass,
)
from stepcovnet.itgpt.trainers.loop import train_placement
from stepcovnet.itgpt.trainers.loss_step import (
    CompiledStepCallables,
    LossFlags,
    build_criterion_buffers,
    build_step_callables,
    compute_loss_flags,
    tpu_loss_kwargs,
)
from stepcovnet.itgpt.trainers.model_builder import (
    build_model,
    build_optimizer,
    compile_placement_blocks,
    learning_rate_for_step,
    resolve_train_num_workers,
    set_optimizer_lr,
)
from stepcovnet.itgpt.trainers.prefetch import ThreadedPrefetchIter
from stepcovnet.itgpt.trainers.step_exec import (
    TrainEpochCounters,
    compute_batch_loss,
    run_train_epoch,
)
from stepcovnet.itgpt.trainers.teacher import (
    align_teacher_probs_to_charts,
    load_teacher_probs_bundle,
)

# Non-__all__ compatibility aliases for legacy private callers and tests.
_OPTIONAL_WARMSTART_PREFIXES = OPTIONAL_WARMSTART_PREFIXES
_RETIRED_MODEL_CONFIG_KEYS = RETIRED_MODEL_CONFIG_KEYS
_ThreadedPrefetchIter = ThreadedPrefetchIter
_apply_silence_negative_aug = apply_silence_negative_aug
_apply_silence_negative_aug_impl = apply_silence_negative_aug_impl
_apply_silence_negative_aug_with_holds = apply_silence_negative_aug_with_holds
_build_self_cond_draft_probs = build_self_cond_draft_probs
_compile_tpu_callable = compile_tpu_callable
_load_init_weights = load_init_weights
_move_batch = move_batch
_set_optimizer_lr = set_optimizer_lr
_should_tpu_sync_step = should_tpu_sync_step
_unwrap_model = unwrap_model
_write_eval_report = write_eval_report

__all__ = [
    "BACKUP_DIRNAME",
    "BACKUP_FILENAME",
    "BEST_CHECKPOINT_FILENAME",
    "BEST_EVAL_FILENAME",
    "BEST_SLOT_F1_CHECKPOINT_FILENAME",
    "BEST_SLOT_F1_EVAL_FILENAME",
    "CompiledStepCallables",
    "ItgptPlacementLoss",
    "LAST_CHECKPOINT_FILENAME",
    "LAST_EVAL_FILENAME",
    "LossFlags",
    "OPTIONAL_WARMSTART_PREFIXES",
    "RETIRED_MODEL_CONFIG_KEYS",
    "ThreadedPrefetchIter",
    "TrainEpochCounters",
    "align_teacher_probs_to_charts",
    "apply_silence_negative_aug",
    "apply_silence_negative_aug_impl",
    "apply_silence_negative_aug_with_holds",
    "build_backup_extra",
    "build_criterion_buffers",
    "build_model",
    "build_optimizer",
    "build_self_cond_draft_probs",
    "build_step_callables",
    "compile_placement_blocks",
    "compile_tpu_callable",
    "compute_batch_loss",
    "compute_loss_flags",
    "evaluate_and_save_slot_f1",
    "evaluate_final_checkpoints",
    "learning_rate_for_step",
    "load_init_weights",
    "load_placement_model",
    "load_teacher_probs_bundle",
    "move_batch",
    "resolve_train_num_workers",
    "run_train_epoch",
    "run_val_loss_pass",
    "save_checkpoint",
    "set_optimizer_lr",
    "should_tpu_sync_step",
    "tensorboard_run_log_dir",
    "tpu_loss_kwargs",
    "train_placement",
    "unwrap_model",
    "write_eval_report",
]
