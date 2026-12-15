"""Train a PyTorch ITGPT hierarchical placement model (`omalley2026itgpt`)."""

from __future__ import annotations

from stepcovnet import runtime  # noqa: F401
from stepcovnet.slot48 import placement_common as pc  # noqa: F401
from stepcovnet.stage1 import (  # noqa: F401
    config,
    constants,
    datasets,
    evaluation,
    losses,
)
from stepcovnet.stage1.models import families as arch_families  # noqa: F401
from stepcovnet.stage1.models.baselines import itgpt as models  # noqa: F401
from stepcovnet.stage1.trainers.augmentation import (
    apply_beat_grid_jitter_aug,
    apply_silence_negative_aug,
    apply_silence_negative_aug_impl,
    apply_silence_negative_aug_with_holds,
    build_self_cond_draft_probs,
)
from stepcovnet.stage1.trainers.checkpoints import (
    OPTIONAL_WARMSTART_PREFIXES,
    RETIRED_MODEL_CONFIG_KEYS,
    deserialize_beat_hmm_params,
    load_init_weights,
    load_placement_model,
    save_checkpoint,
    serialize_beat_hmm_params,
    tensorboard_run_log_dir,
)
from stepcovnet.stage1.trainers.common import (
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
from stepcovnet.stage1.trainers.eval_hooks import (
    build_backup_extra,
    evaluate_and_save_slot_f1,
    evaluate_final_checkpoints,
    run_val_loss_pass,
)
from stepcovnet.stage1.trainers.loop import train_placement
from stepcovnet.stage1.trainers.loss_step import (
    CompiledStepCallables,
    LossFlags,
    build_criterion_buffers,
    build_step_callables,
    compute_loss_flags,
    tpu_loss_kwargs,
)
from stepcovnet.stage1.trainers.model_builder import (
    build_model,
    build_optimizer,
    compile_placement_blocks,
    learning_rate_for_step,
    resolve_song_locality_repeats,
    resolve_song_locality_window,
    resolve_train_num_workers,
    resolve_train_pin_memory,
    set_optimizer_lr,
)
from stepcovnet.stage1.trainers.prefetch import ThreadedPrefetchIter
from stepcovnet.stage1.trainers.step_exec import (
    TrainEpochCounters,
    compute_batch_loss,
    run_train_epoch,
)
from stepcovnet.stage1.trainers.teacher import (
    align_teacher_probs_to_charts,
    load_teacher_probs_bundle,
)
from stepcovnet.stage1.trainers.tempo_octave_aug import apply_tempo_octave_aug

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
    "apply_beat_grid_jitter_aug",
    "apply_silence_negative_aug",
    "apply_silence_negative_aug_impl",
    "apply_silence_negative_aug_with_holds",
    "apply_tempo_octave_aug",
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
    "deserialize_beat_hmm_params",
    "evaluate_and_save_slot_f1",
    "evaluate_final_checkpoints",
    "learning_rate_for_step",
    "load_init_weights",
    "load_placement_model",
    "load_teacher_probs_bundle",
    "move_batch",
    "resolve_song_locality_repeats",
    "resolve_song_locality_window",
    "resolve_train_num_workers",
    "resolve_train_pin_memory",
    "run_train_epoch",
    "run_val_loss_pass",
    "save_checkpoint",
    "serialize_beat_hmm_params",
    "set_optimizer_lr",
    "should_tpu_sync_step",
    "tensorboard_run_log_dir",
    "tpu_loss_kwargs",
    "train_placement",
    "unwrap_model",
    "write_eval_report",
]
