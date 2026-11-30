"""JSON config for ITGPT hierarchical placement (`omalley2026itgpt`)."""

from __future__ import annotations

import dataclasses
import json
import pathlib

from stepcovnet.ddcl import constants as ddcl_constants
from stepcovnet.itgpt import constants


def _coerce_json_values(value: object) -> object:
    """Recursively convert values for JSON serialization.

    Args:
        value: Nested JSON-compatible object.

    Returns:
        JSON-serializable structure.
    """
    if isinstance(value, dict):
        return {key: _coerce_json_values(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_coerce_json_values(item) for item in value]
    return value


class _DictSerializableMixin:
    """Mixin providing default as_dict and from_dict for dataclass configs."""

    def as_dict(self) -> dict:
        """Convert config to dictionary for JSON serialization.

        Returns:
            JSON-serializable mapping of dataclass fields.
        """
        return _coerce_json_values(dataclasses.asdict(self))  # type: ignore[arg-type]

    @classmethod
    def from_dict(cls, data: dict):
        """Create config from dictionary.

        Args:
            data: Mapping of field names to values.

        Returns:
            Instance of the config class.
        """
        return cls(**data)


@dataclasses.dataclass
class ItgptDatasetConfig(_DictSerializableMixin):
    """Dataset settings for ITGPT placement.

    Attributes:
        training_index_path: Manifest of standard-difficulty charts.
        data_root: Prepared output root; inferred from the manifest when empty.
        extra_sources: Optional list of ``[training_index_path, data_root]``
            additional manifest sources merged into the split (for joint
            All-PAD training).
        include_bundles: Optional list of bundle slugs to keep.
        exclude_bundles: Optional list of bundle slugs to drop (e.g.
            ``["mizuki_s_simfiles"]``).
        exclude_difficulties: Optional list of lowercase difficulty labels to
            drop (e.g. ``["edit"]``).
        batch_size: Charts per step (upstream generator is 1).
        max_train_songs: Cap unique train songs (-1 for all).
        max_val_songs: Cap unique val songs (-1 for all).
        cache_features: Write ``*.ddc_mel.npy`` beside audio.
        max_beats: Pad/truncate integer beats to a multiple of 64, capped here.
        exclude_normalized_ids: Song slugs dropped before load.
        audio_feature_type: Beat audio frontend (``logmel`` or ``mert``).
        n_frames_per_beat: Sub-beat frames per beat (32 for logmel, 24 for MERT).
        mert_cache_suffix: Sibling filename suffix for cached MERT arrays
            (default ``.mert.npy``).
        difficulty_source: Scalar conditioning signal passed as ``difficulty``
            (``"meter"`` uses chart ``#METER``; ``"density"`` uses scale-invariant
            chart mean steps per beat in ``[0, 6]``).
        lazy_mert_cache_size: Optional bounded per-split LRU song cache size for
            on-demand MERT loading (0 = eager preload in RAM; >0 loads per-song
            MERT tensors lazily from disk on first access).
        mert_cache_dtype: Host-RAM dtype for beat-aligned MERT arrays
            (``"float32"`` or ``"float16"`` to halve host memory footprint).
        use_beat_this_activations: If True, load companion Beat This! 50 Hz
            frame activations and add them into the beat representation.
        beat_this_cache_suffix: Sibling filename suffix for cached Beat This!
            activation arrays (default ``.beat_this_act.npy``).
        beat_this_channels: Which Beat This! activation channels to project into
            the beat encoder when ``use_beat_this_activations`` is True
            (``"both"``, ``"beat"``, or ``"downbeat"``).
    """

    training_index_path: str
    data_root: str = ""
    extra_sources: list[list[str]] = dataclasses.field(default_factory=list)
    include_bundles: list[str] = dataclasses.field(default_factory=list)
    exclude_bundles: list[str] = dataclasses.field(default_factory=list)
    exclude_difficulties: list[str] = dataclasses.field(default_factory=list)
    batch_size: int = 1
    max_train_songs: int = -1
    max_val_songs: int = -1
    cache_features: bool = True
    max_beats: int = constants.MAX_BEATS
    exclude_normalized_ids: list[str] = dataclasses.field(default_factory=list)
    audio_feature_type: str = ddcl_constants.AUDIO_FEATURE_LOGMEL
    n_frames_per_beat: int = constants.N_FRAMES_PER_BEAT
    mert_cache_suffix: str = ddcl_constants.MERT_CACHE_SUFFIX
    difficulty_source: str = constants.DIFFICULTY_SOURCE_METER
    lazy_mert_cache_size: int = 0
    mert_cache_dtype: str = ddcl_constants.MERT_CACHE_DTYPE_FLOAT32
    use_beat_this_activations: bool = False
    beat_this_cache_suffix: str = ddcl_constants.BEAT_THIS_ACT_CACHE_SUFFIX
    beat_this_channels: str = constants.BEAT_THIS_CHANNELS_BOTH

    def __post_init__(self) -> None:
        """Validate dataset hyperparameters.

        Raises:
            ValueError: If sizes, ``audio_feature_type``, ``mert_cache_suffix``,
                ``mert_cache_dtype``, ``beat_this_cache_suffix``,
                ``beat_this_channels``, ``difficulty_source``, or
                ``lazy_mert_cache_size`` are invalid.
        """
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {self.batch_size}")
        if self.max_beats < constants.CHUNK_ALIGN:
            raise ValueError(
                f"max_beats must be >= {constants.CHUNK_ALIGN}, got {self.max_beats}"
            )
        if self.audio_feature_type not in ddcl_constants.AUDIO_FEATURE_TYPES:
            raise ValueError(
                "audio_feature_type must be one of "
                f"{ddcl_constants.AUDIO_FEATURE_TYPES}, got {self.audio_feature_type!r}"
            )
        if self.n_frames_per_beat < 1:
            raise ValueError(
                f"n_frames_per_beat must be at least 1, got {self.n_frames_per_beat}"
            )
        if (
            self.audio_feature_type == ddcl_constants.AUDIO_FEATURE_MERT
            and self.n_frames_per_beat != constants.CNN_FRAMES_OUT
        ):
            raise ValueError(
                "MERT ITGPT requires n_frames_per_beat == "
                f"{constants.CNN_FRAMES_OUT}, got {self.n_frames_per_beat}"
            )
        if not self.mert_cache_suffix.startswith(
            "."
        ) or not self.mert_cache_suffix.endswith(".npy"):
            raise ValueError(
                "mert_cache_suffix must start with '.' and end with '.npy', "
                f"got {self.mert_cache_suffix!r}"
            )
        if self.mert_cache_dtype not in ddcl_constants.MERT_CACHE_DTYPES:
            raise ValueError(
                f"mert_cache_dtype must be one of {ddcl_constants.MERT_CACHE_DTYPES}, "
                f"got {self.mert_cache_dtype!r}"
            )
        if not self.beat_this_cache_suffix.startswith(
            "."
        ) or not self.beat_this_cache_suffix.endswith(".npy"):
            raise ValueError(
                "beat_this_cache_suffix must start with '.' and end with '.npy', "
                f"got {self.beat_this_cache_suffix!r}"
            )
        if self.beat_this_channels not in constants.BEAT_THIS_CHANNEL_MODES:
            raise ValueError(
                "beat_this_channels must be one of "
                f"{constants.BEAT_THIS_CHANNEL_MODES}, got {self.beat_this_channels!r}"
            )
        if self.difficulty_source not in constants.DIFFICULTY_SOURCES:
            raise ValueError(
                "difficulty_source must be one of "
                f"{constants.DIFFICULTY_SOURCES}, got {self.difficulty_source!r}"
            )
        if self.lazy_mert_cache_size < 0:
            raise ValueError(
                f"lazy_mert_cache_size must be >= 0, got {self.lazy_mert_cache_size}"
            )
        normalized_sources: list[list[str]] = []
        for item in self.extra_sources:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError(
                    "each extra_sources item must be [training_index_path, data_root], "
                    f"got {item!r}"
                )
            idx_path = str(item[0]).strip()
            root_path = str(item[1]).strip()
            if not idx_path:
                raise ValueError(
                    f"extra_sources index path must be non-empty, got {item!r}"
                )
            normalized_sources.append([idx_path, root_path])
        self.extra_sources = normalized_sources
        self.include_bundles = [
            str(b).strip() for b in self.include_bundles if str(b).strip()
        ]
        self.exclude_bundles = [
            str(b).strip() for b in self.exclude_bundles if str(b).strip()
        ]
        self.exclude_difficulties = [
            str(d).strip().lower() for d in self.exclude_difficulties if str(d).strip()
        ]


@dataclasses.dataclass
class ItgptModelConfig(_DictSerializableMixin):
    """Hierarchical transformer widths from ITGPT ``OnsetConfig``.

    Attributes:
        d_model: Transformer width (paper: 256).
        n_heads: Attention heads (paper: 8).
        n_enc_layers: Global encoder blocks (paper default CLI: 4; config: 8).
        cnn_hidden: Beat CNN base channels (paper: 32).
        dropout_rate: Attention / FFN dropout (paper: 0.1).
        mert_time_mask_max_frames: SpecAugment maximum contiguous MERT frames
            zeroed per beat during training (``0`` disables time masking).
        mert_channel_dropout: Channel-wise dropout probability across the MERT
            feature axis per beat during training (``0.0`` disables).
        mert_time_mask_preserve_downbeat: If True, keep beat frame ``0``
            unmasked when sampling MERT SpecAugment time masks (sampling starts
            in ``[1, n_frames)`` so quarter-note downbeat transients remain
            intact).
        beat_aux_head: If True, add an auxiliary per-beat head on post-
            ``conv_head`` features predicting beat activity and log-count plus
            a zero-initialized residual slot modulation.
        use_song_progress: If True, add a zero-initialized projection of
            normalized per-beat song progress ``[t/(T-1), 1-t/(T-1)]``
            (zeroed on padded beats) into ``level6``.
        hold_event_head: If True, add auxiliary 48-slot heads predicting
            ``hold_start`` (``2``) and ``hold_end`` (``3``) alongside a
            zero-initialized residual slot modulation into ``any_event`` logits.
        hold_event_temporal_conv: If True (and ``hold_event_head=True``), add
            a cross-beat depthwise temporal conv inside ``ItgptHoldEventHead``
            so ``hold_end`` can condition on neighboring beats.
    """

    d_model: int = constants.D_MODEL
    n_heads: int = constants.N_HEADS
    n_enc_layers: int = constants.N_ENC_LAYERS
    cnn_hidden: int = constants.CNN_HIDDEN
    dropout_rate: float = constants.DROPOUT_RATE
    mert_time_mask_max_frames: int = 0
    mert_channel_dropout: float = 0.0
    mert_time_mask_preserve_downbeat: bool = False
    beat_aux_head: bool = False
    use_song_progress: bool = False
    hold_event_head: bool = False
    hold_event_temporal_conv: bool = False

    def __post_init__(self) -> None:
        """Validate model hyperparameters.

        Raises:
            ValueError: If widths or MERT SpecAugment rates are invalid.
        """
        if self.d_model < 1:
            raise ValueError(f"d_model must be at least 1, got {self.d_model}")
        if self.n_heads < 1 or self.d_model % self.n_heads != 0:
            raise ValueError(
                f"n_heads must divide d_model, got {self.n_heads} and {self.d_model}"
            )
        if self.n_enc_layers < 1:
            raise ValueError(
                f"n_enc_layers must be at least 1, got {self.n_enc_layers}"
            )
        if self.cnn_hidden < 1:
            raise ValueError(f"cnn_hidden must be at least 1, got {self.cnn_hidden}")
        if not 0.0 <= self.dropout_rate < 1.0:
            raise ValueError(f"dropout_rate must be in [0, 1), got {self.dropout_rate}")
        if self.mert_time_mask_max_frames < 0:
            raise ValueError(
                "mert_time_mask_max_frames must be >= 0, "
                f"got {self.mert_time_mask_max_frames}"
            )
        if not 0.0 <= self.mert_channel_dropout < 1.0:
            raise ValueError(
                "mert_channel_dropout must be in [0, 1), "
                f"got {self.mert_channel_dropout}"
            )


@dataclasses.dataclass
class ItgptRunConfig(_DictSerializableMixin):
    """Optimization and artifact settings.

    Attributes:
        epoch: Number of training epochs (ITGPT default 200).
        steps_per_epoch: Train charts per epoch.
        validation_steps: Val charts per epoch.
        learning_rate: AdamW learning rate (ITGPT: 1e-4).
        weight_decay: AdamW weight decay (ITGPT: 1e-2).
        clipnorm: Global gradient clip (ITGPT: 1.0).
        seed: Reproducibility seed.
        model_output_dir: Directory for the saved ``.pt`` checkpoint.
        callback_root_dir: TensorBoard / checkpoint root.
        model_name: Artifact name suffix.
        resume: If True, resume from saved backup checkpoints.
        mixed_precision: If True, enable AMP mixed precision on CUDA.
        jit_compile: If True, compile the training model with ``torch.compile``.
        eval_slot_f1_every: Evaluate full-val ``M-slot48`` every N epochs to log
            ``val_slot_f1_at_05`` and save ``best_slot_f1.pt`` (0 disables).
        lr_schedule: Optimizer schedule (``constant`` or ``cosine``).
        warmup_epochs: Linear warmup epochs before cosine decay (0 disables warmup).
        min_learning_rate: Floor LR at warmup start and cosine end.
        label_smoothing: Binary label smoothing factor in ``[0, 1)`` mapping
            targets ``y -> y * (1 - eps) + 0.5 * eps`` (``0.0`` disables).
        dice_loss_weight: Non-negative weight for an additive masked soft-Dice
            term over real-beat slot probabilities and raw binary targets
            (``0.0`` disables).
        dice_slot_scope: Slot subset over which soft-Dice is computed
            (``"all"`` uses all 48 slots; ``"fine_subdiv"`` restricts Dice to
            16th off-beats ``(12, 36)`` and 24th triplets ``(8, 16, 32, 40)``
            so sparse low-meter charts stay calibrated).
        bce_pos_weight: Positive class weight passed to
            ``binary_cross_entropy_with_logits`` (``1.0`` disables).
        gradient_accumulation_steps: Number of micro-batches to accumulate
            before applying an optimizer update (``1`` disables accumulation).
        use_ema: If True, enable optimizer exponential moving average (EMA)
            weight tracking and evaluate/checkpoint with EMA weights.
        ema_momentum: EMA decay factor in ``(0, 1)`` when ``use_ema`` is True
            (default ``0.99``).
        beat_aux_loss_weight: Weight on the masked per-beat activity BCE +
            log-count SmoothL1 auxiliary loss when ``model.beat_aux_head`` is
            True (``0.0`` disables).
        hold_event_loss_weight: Weight on the auxiliary 48-slot
            ``hold_start`` + ``hold_end`` BCE loss when
            ``model.hold_event_head`` is True (``0.0`` disables).
        hold_event_pos_weight: Positive class weight applied to
            ``hold_start`` / ``hold_end`` slot BCE (``> 0.0``; default ``3.0``).
        hold_event_dice_weight: Non-negative weight on a soft-Dice term
            inside ``compute_hold_event_loss`` (``0.0`` disables).
        hold_event_lr_mult: Positive learning-rate multiplier applied to
            ``hold_event.`` parameters relative to the base LR (default
            ``1.0``).
        rdrop_kl_weight: Non-negative weight on the bidirectional Bernoulli
            R-Drop KL consistency loss between two stochastic forward passes
            during training (``0.0`` disables).
        silence_negative_prob: Probability in ``[0, 1)`` of applying
            silence-negative augmentation on a training step — zeroing audio
            features and slot targets either across the full chart or a
            contiguous 4–32 beat span while preserving ``difficulty`` and
            ``bpm`` conditioning so silence implies zero steps (``0.0``
            disables).
        init_weights_path: Optional path to a saved ``.pt`` checkpoint used to
            initialize model weights before fine-tuning (optimizer, schedule,
            and EMA start fresh from the loaded weights; ignored when resuming
            from an existing backup checkpoint).
    """

    epoch: int = 8
    steps_per_epoch: int = 32
    validation_steps: int = 8
    learning_rate: float = constants.ADAM_LR
    weight_decay: float = constants.ADAM_WEIGHT_DECAY
    clipnorm: float = constants.ADAM_CLIPNORM
    seed: int = 42
    model_output_dir: str = "models_wsl/ddc/itgpt_placement_fraxtil_exp"
    callback_root_dir: str = "callbacks/ddc/itgpt_placement"
    model_name: str = "itgpt_placement_fraxtil_exp"
    resume: bool = True
    mixed_precision: bool = False
    jit_compile: bool = False
    eval_slot_f1_every: int = 0
    lr_schedule: str = constants.LR_SCHEDULE_CONSTANT
    warmup_epochs: int = 0
    min_learning_rate: float = 0.0
    label_smoothing: float = 0.0
    dice_loss_weight: float = 0.0
    dice_slot_scope: str = constants.DICE_SLOT_SCOPE_ALL
    bce_pos_weight: float = 1.0
    gradient_accumulation_steps: int = 1
    use_ema: bool = False
    ema_momentum: float = 0.99
    beat_aux_loss_weight: float = 0.0
    hold_event_loss_weight: float = 0.0
    hold_event_pos_weight: float = 3.0
    hold_event_dice_weight: float = 0.0
    hold_event_lr_mult: float = 1.0
    rdrop_kl_weight: float = 0.0
    silence_negative_prob: float = 0.0
    init_weights_path: str = ""

    def __post_init__(self) -> None:
        """Validate run hyperparameters.

        Raises:
            ValueError: If ``epoch``, ``learning_rate``, ``weight_decay``,
                ``eval_slot_f1_every``, LR schedule, ``label_smoothing``,
                ``dice_loss_weight``, ``dice_slot_scope``, ``bce_pos_weight``,
                ``gradient_accumulation_steps``, ``ema_momentum``,
                ``beat_aux_loss_weight``, ``rdrop_kl_weight``, or
                ``silence_negative_prob`` fields are invalid.
        """
        if self.epoch < 1:
            raise ValueError(f"epoch must be at least 1, got {self.epoch}")
        if self.learning_rate <= 0.0:
            raise ValueError(
                f"learning_rate must be positive, got {self.learning_rate}"
            )
        if self.weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0, got {self.weight_decay}")
        if self.eval_slot_f1_every < 0:
            raise ValueError(
                f"eval_slot_f1_every must be >= 0, got {self.eval_slot_f1_every}"
            )
        if self.lr_schedule not in constants.LR_SCHEDULES:
            raise ValueError(
                f"lr_schedule must be one of {constants.LR_SCHEDULES}, "
                f"got {self.lr_schedule!r}"
            )
        if self.warmup_epochs < 0:
            raise ValueError(f"warmup_epochs must be >= 0, got {self.warmup_epochs}")
        if (
            self.lr_schedule == constants.LR_SCHEDULE_COSINE
            and self.warmup_epochs >= self.epoch
        ):
            raise ValueError(
                f"warmup_epochs ({self.warmup_epochs}) must be < epoch ({self.epoch})"
            )
        if not 0.0 <= self.min_learning_rate <= self.learning_rate:
            raise ValueError(
                "min_learning_rate must be in [0, learning_rate], "
                f"got {self.min_learning_rate} vs {self.learning_rate}"
            )
        if not 0.0 <= self.label_smoothing < 1.0:
            raise ValueError(
                f"label_smoothing must be in [0, 1), got {self.label_smoothing}"
            )
        if self.dice_loss_weight < 0.0:
            raise ValueError(
                f"dice_loss_weight must be >= 0, got {self.dice_loss_weight}"
            )
        if self.dice_slot_scope not in constants.DICE_SLOT_SCOPES:
            raise ValueError(
                f"dice_slot_scope must be one of {constants.DICE_SLOT_SCOPES}, "
                f"got {self.dice_slot_scope!r}"
            )
        if self.bce_pos_weight <= 0.0:
            raise ValueError(
                f"bce_pos_weight must be positive, got {self.bce_pos_weight}"
            )
        if self.gradient_accumulation_steps < 1:
            raise ValueError(
                "gradient_accumulation_steps must be at least 1, "
                f"got {self.gradient_accumulation_steps}"
            )
        if not 0.0 < self.ema_momentum < 1.0:
            raise ValueError(f"ema_momentum must be in (0, 1), got {self.ema_momentum}")
        if self.beat_aux_loss_weight < 0.0:
            raise ValueError(
                f"beat_aux_loss_weight must be >= 0, got {self.beat_aux_loss_weight}"
            )
        if self.hold_event_loss_weight < 0.0:
            raise ValueError(
                "hold_event_loss_weight must be >= 0, "
                f"got {self.hold_event_loss_weight}"
            )
        if self.hold_event_pos_weight <= 0.0:
            raise ValueError(
                "hold_event_pos_weight must be positive, "
                f"got {self.hold_event_pos_weight}"
            )
        if self.hold_event_dice_weight < 0.0:
            raise ValueError(
                "hold_event_dice_weight must be >= 0, "
                f"got {self.hold_event_dice_weight}"
            )
        if self.hold_event_lr_mult <= 0.0:
            raise ValueError(
                f"hold_event_lr_mult must be positive, got {self.hold_event_lr_mult}"
            )
        if self.rdrop_kl_weight < 0.0:
            raise ValueError(
                f"rdrop_kl_weight must be >= 0, got {self.rdrop_kl_weight}"
            )
        if not 0.0 <= self.silence_negative_prob < 1.0:
            raise ValueError(
                "silence_negative_prob must be in [0, 1), "
                f"got {self.silence_negative_prob}"
            )


@dataclasses.dataclass
class ItgptExperimentConfig(_DictSerializableMixin):
    """Top-level ITGPT placement experiment config.

    Attributes:
        dataset: Data loading and batching.
        model: Transformer widths.
        run: Optimizer and artifact paths.
    """

    dataset: ItgptDatasetConfig
    model: ItgptModelConfig = dataclasses.field(default_factory=ItgptModelConfig)
    run: ItgptRunConfig = dataclasses.field(default_factory=ItgptRunConfig)

    def as_dict(self) -> dict:
        """Serialize nested configs.

        Returns:
            JSON-serializable mapping.
        """
        return {
            "dataset": self.dataset.as_dict(),
            "model": self.model.as_dict(),
            "run": self.run.as_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> ItgptExperimentConfig:
        """Load nested configs from a mapping.

        Args:
            data: JSON object with ``dataset`` / ``model`` / ``run`` keys.

        Returns:
            Experiment config.
        """
        return cls(
            dataset=ItgptDatasetConfig.from_dict(data["dataset"]),
            model=ItgptModelConfig.from_dict(data.get("model") or {}),
            run=ItgptRunConfig.from_dict(data.get("run") or {}),
        )

    @classmethod
    def from_json(cls, path: str | pathlib.Path) -> ItgptExperimentConfig:
        """Load an experiment config from a JSON file.

        Args:
            path: Path to an ITGPT placement JSON config.

        Returns:
            Experiment config.
        """
        with pathlib.Path(path).open(encoding="utf-8") as handle:
            payload = json.load(handle)
        return cls.from_dict(payload)
