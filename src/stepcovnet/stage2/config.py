"""JSON-serializable experiment configuration for Stage-2 step selection."""

from __future__ import annotations

import dataclasses
import math
from typing import Any

from stepcovnet.core import serde as _serde
from stepcovnet.stage2 import config_dataset, config_model, constants

# Public re-exports from cohesive config siblings.
SelectionDatasetConfig = config_dataset.SelectionDatasetConfig
coerce_and_check_bounds = config_dataset.coerce_and_check_bounds
normalize_optional_choice = config_dataset.normalize_optional_choice

SelectionModelConfig = config_model.SelectionModelConfig
effective_motif_top_k = config_model.effective_motif_top_k
effective_motif_v3_cand_dim = config_model.effective_motif_v3_cand_dim
effective_motif_v3_num_candidates = config_model.effective_motif_v3_num_candidates
uses_motif_v3 = config_model.uses_motif_v3

# Non-__all__ compatibility aliases for pre-split private names.
_coerce_and_check_bounds = coerce_and_check_bounds
_normalize_optional_choice = normalize_optional_choice


@dataclasses.dataclass
class SelectionRunConfig(_serde.DataclassConfigMixin):
    """Training loop, optimizer, scheduling, and checkpoint settings.

    Attributes:
        epoch: Total training epochs.
        steps_per_epoch: Optimizer steps per epoch (``0`` = one full pass over
            chart windows; DDCL uses ``400``).
        learning_rate: Initial learning rate.
        weight_decay: AdamW decoupled weight decay.
        lr_schedule: LR scheduler (``plateau``, ``cosine``, ``constant``).
        plateau_factor: Multiplicative decay factor for ``plateau`` schedule.
        plateau_patience: Validation eval patience for ``plateau`` schedule.
        min_lr: Lower bound on learning rate.
        warmup_epochs: Linear LR warmup epochs for ``cosine`` schedule.
        clipnorm: Gradient L2 norm clip (``<= 0`` disables).
        label_smoothing: Optional cross-entropy label smoothing in ``[0, 1)``.
        rdrop_kl_weight: Non-negative weight on R-Drop symmetric KL divergence
            between two stochastic forward passes during training.
        k4_rdrop: When ``rdrop_kl_weight > 0`` and True, construct the second
            R-Drop forward pass under a random non-identity Klein-4 mirror
            ``m in {1, 2, 3}`` and compute symmetric KL against un-mirrored
            canonical logits (masking ``t == 0`` / ``START_TOKEN_ID`` steps).
        fuse_rdrop_batch: When ``rdrop_kl_weight > 0`` and True, concatenate
            both R-Drop views along batch dimension ``0`` into one ``2 * B``
            forward pass before splitting logits (improves TPU/GPU MXU utilization).
        panel_aux_loss_weight: Non-negative weight on auxiliary marginal 4-panel
            quaternary cross-entropy derived from step-0 ``log_softmax(logits)``.
        note_kind_aux_loss_weight: Non-negative weight on auxiliary marginal
            5-way note-kind cross-entropy derived from step-0 ``log_softmax(logits)``.
        note_kind_class_weights: Optional positive per-kind weights of length
            ``N_NOTE_KINDS`` (``single_tap, jump_or_hand, hold_start, hold_end, empty``)
            applied to the marginal note-kind auxiliary loss.
        kd_teacher_logits_path: Optional path to a cached offline teacher
            logits/probs bundle (``.npz`` or ``.pt``) for knowledge distillation.
        kd_kl_weight: Non-negative weight on ``KL(p_teacher_T || p_student_T) * T^2``
            knowledge distillation loss (``0.0`` disables KD).
        kd_temperature: Softmax temperature ``T > 0`` used for KD KL divergence.
        mtp_loss_weight: Non-negative total weight applied to the mean of
            auxiliary Multi-Token Prediction (``t+1 .. t+K``) losses on ``ddc``
            and ``ddcl`` models when ``model.mtp_horizons > 0`` (default ``0.2``).
        polyloss_eps: Non-negative PolyLoss-1 perturbation weight ``eps``
            adding ``eps * (1 - p_target)`` to cross-entropy on valid steps
            during training (``0.0`` = standard CE).
        logit_adjust_tau: Non-negative Logit Adjustment prior temperature
            ``tau`` adding ``tau * log_prior`` to training logits only
            (``0.0`` disables; val/eval CE stays unadjusted).
        use_ema: Maintain EMA weights during training.
        ema_momentum: EMA decay momentum when ``use_ema=True``.
        ema_decay: Optional dual-eval EMA decay factor in ``[0, 1)``. When
            ``> 0.0``, maintains shadow EMA weights updated every optimizer
            step, evaluates EMA weights alongside raw weights on eval epochs,
            logs ``ema_val_loss``/``ema_acc``, saves ``best_ema.pt``, and
            updates ``best.pt``/``best_acc.pt`` whenever raw or EMA sets a
            new best.
        eval_ema_from_epoch: First 1-based epoch at which dual EMA validation
            runs when ``ema_decay > 0.0`` (final epoch always evaluates EMA).
        save_resume_every_epochs: Interval in epochs for writing
            ``resume_state.pt`` (final epoch always saves resume state).
        early_stopping_patience: Stop training early after this many
            consecutive non-improving evaluations (neither ``best_val_loss`` nor
            ``best_val_acc`` improved across raw or EMA) once
            ``early_stopping_min_epochs`` is reached (``0`` disables).
        early_stopping_min_epochs: Minimum 1-based epoch before counting
            non-improving evaluations toward ``early_stopping_patience`` (``0``
            starts counting from epoch 1).
        mixed_precision: Use CUDA autocast (``bf16`` on Ampere+, ``fp16`` on T4).
        eval_precision: Optional inference precision passed to validation
            ``evaluate_selection_charts`` calls (``"fp32"``, ``"bf16"``,
            ``"fp16"``, ``"auto"``; ``None`` preserves legacy default).
        seed: Reproducibility seed.
        eval_every_epochs: Run full validation evaluation every N epochs.
        model_output_dir: Directory for saved checkpoints and metrics JSON.
        log_dir: Optional TensorBoard log directory.
        resume: Resume from ``resume_state.pt`` when present.
        init_weights_path: Optional pretrained checkpoint path for transfer.
        tpu_sync_every_steps: Synchronize TPU host barriers every ``N`` steps
            (and on the final epoch step); ``1`` preserves per-step sync.
        tpu_compile_step_tail: Optionally ``torch.compile`` the pure-tensor
            loss and K4-RDrop tail on native TPU with eager fallback.
        compile_model: Enable ``torch.compile`` on the training model when
            supported (with safe fallback to eager on runtime failure).
        compile_mode: Optional ``torch.compile`` mode (``"default"``,
            ``"reduce-overhead"``, ``"max-autotune"``,
            ``"max-autotune-no-cudagraphs"``, or ``None``) forwarded to
            ``runtime.compile_for_device`` on non-TPU backends.
        train_ss_prob: Maximum scheduled-sampling replacement probability in
            ``[0, 1]`` for Pass-1 predicted history tokens (``0.0`` disables).
        train_ss_warmup_epochs: Linear warmup epochs over which scheduled
            sampling ramps from ``0`` to ``train_ss_prob``.
        jump_phrase_ss_boost: Additive scheduled-sampling probability boost in
            ``[0, 1]`` on jump-burst steps where ``targets_t[t-1]`` is a jump
            or Pass-1 ``P(jump) >= 0.15`` (ramped with ``train_ss_warmup_epochs``;
            ``0.0`` disables).
        stage1_dt_jitter_sec: Optional Gaussian Stage-1 onset timestamp jitter
            std in seconds (clipped to ``+-3*sigma``, ``0.0`` disables).
        hold_legal_loss_weight: Non-negative weight on 4-panel hold-state
            legality loss against causal hold prior (``0.0`` disables).
        hold_end_active_loss_weight: Non-negative weight on active-hold release
            binary CE between ``release`` (3) and ``continue`` (0) masked to
            active holds (``0.0`` disables).
        hold_end_pos_weight: Positive class multiplier ``> 0`` applied to
            hold-release targets in the active-hold release CE loss.
        use_aleatoric_kd: Enable Phase 3 pure-GT sparse top-K + JSD aleatoric
            uncertainty KD using ``kd_teacher_logits_path`` (mutually exclusive
            with ``kd_kl_weight > 0``).
        aleatoric_kd_w_min: Minimum raw KD weight floor (default ``0.35``).
        aleatoric_kd_w_base: Baseline raw KD weight for crisp consensus (``0.65``).
        aleatoric_kd_w_max: Maximum raw KD weight for aleatoric consensus (``0.80``).
        aleatoric_kd_w_tot_drop: Total-weight attenuation under peak JSD (``0.35``).
        aleatoric_kd_t_min: Minimum KL softmax temperature (``1.5``).
        aleatoric_kd_t_max: Maximum KL softmax temperature (``2.0``).
        aleatoric_kd_gt_anchor_min: Minimum convex GT share (``0.50``).
    """

    epoch: int = 64
    steps_per_epoch: int = 0
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    lr_schedule: str = constants.LR_SCHEDULE_PLATEAU
    plateau_factor: float = 0.5
    plateau_patience: int = 5
    min_lr: float = 1e-6
    warmup_epochs: int = 2
    clipnorm: float = 5.0
    label_smoothing: float = 0.0
    rdrop_kl_weight: float = 0.0
    k4_rdrop: bool = False
    fuse_rdrop_batch: bool = False
    panel_aux_loss_weight: float = 0.0
    note_kind_aux_loss_weight: float = 0.0
    note_kind_class_weights: tuple[float, ...] = ()
    kd_teacher_logits_path: str = ""
    kd_kl_weight: float = 0.0
    kd_temperature: float = 1.5
    mtp_loss_weight: float = 0.2
    polyloss_eps: float = 0.0
    logit_adjust_tau: float = 0.0
    use_ema: bool = False
    ema_momentum: float = 0.995
    ema_decay: float = 0.0
    eval_ema_from_epoch: int = 1
    save_resume_every_epochs: int = 1
    early_stopping_patience: int = 0
    early_stopping_min_epochs: int = 0
    mixed_precision: bool = True
    eval_precision: str | None = None
    seed: int = 42
    eval_every_epochs: int = 2
    model_output_dir: str = ""
    log_dir: str = ""
    resume: bool = True
    init_weights_path: str = ""
    tpu_sync_every_steps: int = 1
    tpu_compile_step_tail: bool = False
    compile_model: bool = False
    compile_mode: str | None = None
    train_ss_prob: float = 0.0
    train_ss_warmup_epochs: int = 4
    jump_phrase_ss_boost: float = 0.0
    stage1_dt_jitter_sec: float = 0.0
    stage1_grid_drop_prob: float = 0.0
    stream_entry_jump_weight: float = 0.0
    downbeat_jump_weight: float = 0.0
    hold_legal_loss_weight: float = 0.0
    hold_end_active_loss_weight: float = 0.0
    hold_end_pos_weight: float = 1.0
    hold_dur_loss_weight: float = 0.0
    roll_loss_weight: float = 0.0
    roll_pos_weight: float = 4.0
    use_aleatoric_kd: bool = False
    aleatoric_kd_w_min: float = 0.35
    aleatoric_kd_w_base: float = 0.65
    aleatoric_kd_w_max: float = 0.80
    aleatoric_kd_w_tot_drop: float = 0.35
    aleatoric_kd_t_min: float = 1.5
    aleatoric_kd_t_max: float = 2.0
    aleatoric_kd_gt_anchor_min: float = 0.50

    def __post_init__(self) -> None:
        self.lr_schedule = str(self.lr_schedule).strip().lower()
        _serde.require_choice(
            "lr_schedule", self.lr_schedule, constants.VALID_LR_SCHEDULES
        )
        coerce_and_check_bounds(
            self,
            int,
            _serde.require_ge,
            (
                ("epoch", 1),
                ("steps_per_epoch", 0),
                ("eval_ema_from_epoch", 1),
                ("save_resume_every_epochs", 1),
                ("early_stopping_patience", 0),
                ("early_stopping_min_epochs", 0),
                ("tpu_sync_every_steps", 1),
                ("train_ss_warmup_epochs", 0),
            ),
        )
        coerce_and_check_bounds(
            self,
            float,
            _serde.require_ge,
            (
                ("rdrop_kl_weight", 0.0),
                ("panel_aux_loss_weight", 0.0),
                ("note_kind_aux_loss_weight", 0.0),
                ("kd_kl_weight", 0.0),
                ("mtp_loss_weight", 0.0),
                ("polyloss_eps", 0.0),
                ("logit_adjust_tau", 0.0),
                ("stage1_dt_jitter_sec", 0.0),
                ("stream_entry_jump_weight", 0.0),
                ("downbeat_jump_weight", 0.0),
                ("hold_legal_loss_weight", 0.0),
                ("hold_end_active_loss_weight", 0.0),
                ("hold_dur_loss_weight", 0.0),
                ("roll_loss_weight", 0.0),
            ),
        )
        coerce_and_check_bounds(
            self,
            float,
            _serde.require_gt,
            (
                ("kd_temperature", 0.0),
                ("hold_end_pos_weight", 0.0),
                ("roll_pos_weight", 0.0),
            ),
        )
        coerce_and_check_bounds(
            self,
            float,
            _serde.require_in_range,
            (
                ("label_smoothing", 0.0, 1.0),
                ("ema_decay", 0.0, 1.0),
            ),
        )
        self.train_ss_prob = float(self.train_ss_prob)
        _serde.require_in_range(
            "train_ss_prob",
            self.train_ss_prob,
            0.0,
            1.0,
            inclusive_high=True,
        )
        self.jump_phrase_ss_boost = float(self.jump_phrase_ss_boost)
        _serde.require_in_range(
            "jump_phrase_ss_boost",
            self.jump_phrase_ss_boost,
            0.0,
            1.0,
            inclusive_high=True,
        )
        for _w_name in ("stream_entry_jump_weight", "downbeat_jump_weight"):
            _w_val = float(getattr(self, _w_name))
            if not math.isfinite(_w_val) or _w_val < 0.0:
                raise ValueError(f"{_w_name} must be finite and >= 0.0, got {_w_val!r}")
        self.stage1_grid_drop_prob = float(self.stage1_grid_drop_prob)
        if not math.isfinite(self.stage1_grid_drop_prob):
            raise ValueError(
                "stage1_grid_drop_prob must be finite and in [0.0, 1.0), "
                f"got {self.stage1_grid_drop_prob!r}"
            )
        _serde.require_in_range(
            "stage1_grid_drop_prob",
            self.stage1_grid_drop_prob,
            0.0,
            1.0,
            inclusive_high=False,
        )
        self.note_kind_class_weights = tuple(
            float(weight) for weight in self.note_kind_class_weights
        )
        if self.note_kind_class_weights:
            if len(self.note_kind_class_weights) != constants.N_NOTE_KINDS:
                raise ValueError(
                    "note_kind_class_weights must have length "
                    f"{constants.N_NOTE_KINDS}, got "
                    f"{len(self.note_kind_class_weights)}"
                )
            if any(weight <= 0.0 for weight in self.note_kind_class_weights):
                raise ValueError(
                    "note_kind_class_weights entries must be > 0, got "
                    f"{self.note_kind_class_weights!r}"
                )
        self.kd_teacher_logits_path = str(self.kd_teacher_logits_path).strip()
        self.use_aleatoric_kd = bool(self.use_aleatoric_kd)
        coerce_and_check_bounds(
            self,
            float,
            _serde.require_in_range,
            (
                ("aleatoric_kd_w_tot_drop", 0.0, 1.0),
                ("aleatoric_kd_gt_anchor_min", 0.0, 1.0),
            ),
        )
        self.aleatoric_kd_w_min = float(self.aleatoric_kd_w_min)
        self.aleatoric_kd_w_base = float(self.aleatoric_kd_w_base)
        self.aleatoric_kd_w_max = float(self.aleatoric_kd_w_max)
        self.aleatoric_kd_t_min = float(self.aleatoric_kd_t_min)
        self.aleatoric_kd_t_max = float(self.aleatoric_kd_t_max)
        if not (
            0.0
            <= self.aleatoric_kd_w_min
            <= self.aleatoric_kd_w_base
            <= self.aleatoric_kd_w_max
            <= 1.0
        ):
            raise ValueError(
                "Expected 0 <= aleatoric_kd_w_min <= aleatoric_kd_w_base <= "
                "aleatoric_kd_w_max <= 1"
            )
        if not (0.0 < self.aleatoric_kd_t_min <= self.aleatoric_kd_t_max):
            raise ValueError("Expected 0 < aleatoric_kd_t_min <= aleatoric_kd_t_max")
        if self.use_aleatoric_kd and self.kd_kl_weight > 0.0:
            raise ValueError(
                "use_aleatoric_kd=True is mutually exclusive with kd_kl_weight > 0"
            )
        self.k4_rdrop = bool(self.k4_rdrop)
        self.fuse_rdrop_batch = bool(self.fuse_rdrop_batch)
        self.tpu_compile_step_tail = bool(self.tpu_compile_step_tail)
        self.compile_model = bool(self.compile_model)
        self.eval_precision = normalize_optional_choice(
            self.eval_precision,
            field_name="eval_precision",
            choices=("fp32", "bf16", "fp16", "auto"),
        )
        self.compile_mode = normalize_optional_choice(
            self.compile_mode,
            field_name="compile_mode",
            choices=(
                "default",
                "reduce-overhead",
                "max-autotune",
                "max-autotune-no-cudagraphs",
            ),
        )


@dataclasses.dataclass
class SelectionExperimentConfig(_serde.DataclassConfigMixin):
    """Top-level configuration bundle for a Stage-2 step selection run.

    Attributes:
        dataset: Dataset and audio feature configuration.
        model: Model family and architecture hyperparameters.
        run: Optimizer, schedule, and output directory settings.
    """

    dataset: SelectionDatasetConfig
    model: SelectionModelConfig
    run: SelectionRunConfig

    def __post_init__(self) -> None:
        if (
            self.model.use_ddc_step_mert
            and self.dataset.audio_feature_type != constants.AUDIO_TYPE_MERT
        ):
            raise ValueError(
                "use_ddc_step_mert=True requires dataset.audio_feature_type == 'mert'"
            )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SelectionExperimentConfig:
        """Deserialize an experiment config from a nested dictionary.

        Args:
            data: Mapping containing ``dataset``, ``model``, and ``run`` dicts.

        Returns:
            Validated :class:`SelectionExperimentConfig`.
        """
        return cls(
            dataset=SelectionDatasetConfig.from_dict(data["dataset"]),
            model=SelectionModelConfig.from_dict(data.get("model", {})),
            run=SelectionRunConfig.from_dict(data.get("run", {})),
        )


__all__ = [
    "SelectionDatasetConfig",
    "SelectionExperimentConfig",
    "SelectionModelConfig",
    "SelectionRunConfig",
    "coerce_and_check_bounds",
    "effective_motif_top_k",
    "effective_motif_v3_cand_dim",
    "effective_motif_v3_num_candidates",
    "normalize_optional_choice",
    "uses_motif_v3",
]
