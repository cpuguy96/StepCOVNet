"""JSON config for DDCL ConvLSTM placement experiments (`omalley2025ddcl`)."""

from __future__ import annotations

import dataclasses

from stepcovnet import _serde
from stepcovnet.ddcl import constants

_DataclassConfigMixin = _serde.DataclassConfigMixin


@dataclasses.dataclass
class DdclDatasetConfig(_DataclassConfigMixin):
    """Dataset settings for DDCL placement.

    Attributes:
        training_index_path: Manifest of standard-difficulty charts.
        data_root: Prepared output root; inferred from the manifest when empty.
        batch_size: Beats per training batch (DDCL default: 32).
        memlen: Past/future beats besides the current one (paper: 15).
        extra_sources: Optional list of ``[training_index_path, data_root]``
            additional manifest sources merged into the split (for joint
            All-PAD training).
        include_bundles: Optional list of bundle slugs to keep.
        exclude_bundles: Optional list of bundle slugs to drop (e.g.
            ``["mizuki_s_simfiles"]``).
        exclude_difficulties: Optional list of lowercase difficulty labels to
            drop (e.g. ``["edit"]``).
        max_train_songs: Cap unique train songs (-1 for all).
        max_val_songs: Cap unique val songs (-1 for all).
        cache_features: Write ``*.ddc_mel.npy`` beside audio.
        exclude_normalized_ids: Song slugs dropped before load (for example
            charts whose BPM ladder the slot converter rejects).
        audio_feature_type: Beat audio frontend (``logmel`` or ``mert``).
        n_frames_per_beat: Sub-beat frames resampled per beat (32 for logmel,
            16 recommended for MERT).
        mert_cache_suffix: Sibling filename suffix for cached MERT arrays
            (default ``.mert.npy``).
        lazy_mert_cache_size: Optional bounded per-split LRU song cache size for
            on-demand MERT loading (0 = eager preload in RAM; >0 loads per-song
            MERT tensors lazily from disk on first access).
        mert_cache_dtype: Host-RAM dtype for beat-aligned MERT arrays
            (``"float32"`` or ``"float16"`` to halve host memory footprint).
        use_beat_this_activations: If True, load companion Beat This! 50 Hz
            frame activations and resample per beat.
        beat_this_cache_suffix: Sibling filename suffix for cached Beat This!
            activation arrays (default ``.beat_this_act.npy``).
        transient_cache_suffix: Optional sibling filename suffix for cached
            beat-aligned ``(n_beats, 24, 32)`` transient sidecar arrays
            (empty string disables).
    """

    training_index_path: str
    data_root: str = ""
    extra_sources: list[list[str]] = dataclasses.field(default_factory=list)
    include_bundles: list[str] = dataclasses.field(default_factory=list)
    exclude_bundles: list[str] = dataclasses.field(default_factory=list)
    exclude_difficulties: list[str] = dataclasses.field(default_factory=list)
    batch_size: int = 32
    memlen: int = constants.MEMLEN
    max_train_songs: int = -1
    max_val_songs: int = -1
    cache_features: bool = True
    exclude_normalized_ids: list[str] = dataclasses.field(default_factory=list)
    audio_feature_type: str = constants.AUDIO_FEATURE_LOGMEL
    n_frames_per_beat: int = constants.N_FRAMES_PER_BEAT
    mert_cache_suffix: str = constants.MERT_CACHE_SUFFIX
    lazy_mert_cache_size: int = 0
    mert_cache_dtype: str = constants.MERT_CACHE_DTYPE_FLOAT32
    use_beat_this_activations: bool = False
    beat_this_cache_suffix: str = constants.BEAT_THIS_ACT_CACHE_SUFFIX
    transient_cache_suffix: str = ""

    def __post_init__(self) -> None:
        """Validate dataset hyperparameters.

        Raises:
            ValueError: If ``batch_size``, ``memlen``, ``n_frames_per_beat``,
                ``audio_feature_type``, ``mert_cache_suffix``,
                ``mert_cache_dtype``, ``beat_this_cache_suffix``,
                ``transient_cache_suffix``, or ``lazy_mert_cache_size`` is
                invalid.
        """
        _serde.require_ge("batch_size", self.batch_size, 1)
        _serde.require_ge("memlen", self.memlen, 0)
        _serde.require_choice(
            "audio_feature_type", self.audio_feature_type, constants.AUDIO_FEATURE_TYPES
        )
        _serde.require_ge("n_frames_per_beat", self.n_frames_per_beat, 1)
        _serde.require_npy_suffix("mert_cache_suffix", self.mert_cache_suffix)
        _serde.require_npy_suffix("beat_this_cache_suffix", self.beat_this_cache_suffix)
        if self.transient_cache_suffix:
            _serde.require_npy_suffix(
                "transient_cache_suffix", self.transient_cache_suffix
            )
        _serde.require_ge("lazy_mert_cache_size", self.lazy_mert_cache_size, 0)
        _serde.require_choice(
            "mert_cache_dtype", self.mert_cache_dtype, constants.MERT_CACHE_DTYPES
        )
        self.extra_sources = _serde.normalize_extra_sources(self.extra_sources)
        self.include_bundles = _serde.strip_strs(self.include_bundles)
        self.exclude_bundles = _serde.strip_strs(self.exclude_bundles)
        self.exclude_difficulties = _serde.strip_strs(
            self.exclude_difficulties, lower=True
        )


@dataclasses.dataclass
class DdclModelConfig(_DataclassConfigMixin):
    """Placement model hyperparameters for log-mel ConvLSTM or MERT LSTM.

    Attributes:
        lstm_units: Hidden size per LSTM layer.
        dropout_rate: Dropout on LSTM and dense layers.
        dense_sizes: Fully-connected hidden widths.
        mert_proj_dim: Per-frame projection width for MERT beat encoder.
        mert_conv_filters: Sub-beat 1D conv width for MERT beat encoder.
        mert_noise_std: Optional Gaussian noise stddev after MERT LayerNorm
            during training (0.0 disables).
    """

    lstm_units: int = constants.LSTM_UNITS
    dropout_rate: float = constants.DROPOUT_RATE
    dense_sizes: list[int] = dataclasses.field(
        default_factory=lambda: list(constants.DENSE_SIZES)
    )
    mert_proj_dim: int = constants.MERT_PROJ_DIM
    mert_conv_filters: int = constants.MERT_CONV_FILTERS
    mert_noise_std: float = 0.0

    def __post_init__(self) -> None:
        """Validate model hyperparameters.

        Raises:
            ValueError: If widths, dropout, or noise stddev are out of range.
        """
        _serde.require_ge("lstm_units", self.lstm_units, 1)
        _serde.require_in_range("dropout_rate", self.dropout_rate, 0.0, 1.0)
        if not self.dense_sizes or any(width < 1 for width in self.dense_sizes):
            raise ValueError("dense_sizes must be a non-empty list of positive ints")
        _serde.require_ge("mert_proj_dim", self.mert_proj_dim, 1)
        _serde.require_ge("mert_conv_filters", self.mert_conv_filters, 1)
        _serde.require_ge("mert_noise_std", self.mert_noise_std, 0.0)


@dataclasses.dataclass
class DdclRunConfig(_DataclassConfigMixin):
    """Optimization and artifact settings.

    Attributes:
        epoch: Number of training epochs (DDCL default 100–300).
        steps_per_epoch: Train batches per epoch.
        validation_steps: Val batches per epoch.
        learning_rate: Adam / AdamW learning rate (DDCL: 1e-4).
        clipnorm: Global gradient clip (DDCL: 1.0).
        weight_decay: Decoupled AdamW weight decay (0.0 keeps plain Adam).
        eval_slot_f1_every: Evaluate full-val ``M-slot48`` every N epochs to log
            ``val_slot_f1_at_05`` and save ``best_slot_f1.pt`` (0 disables).
        seed: Reproducibility seed.
        model_output_dir: Directory for the saved ``.pt`` checkpoint.
        callback_root_dir: TensorBoard / checkpoint root.
        model_name: Artifact name suffix.
        resume: If True, resume from saved backup checkpoints in ``model_output_dir``.
        lr_schedule: Optimizer schedule (``constant`` or ``cosine``).
        warmup_epochs: Linear warmup epochs before cosine decay (0 disables).
        min_learning_rate: Floor LR at warmup start and cosine end.
        use_ema: If True, enable EMA weight tracking and evaluate/checkpoint
            with EMA weights.
        ema_momentum: EMA decay factor in ``(0, 1)`` when ``use_ema`` is True.
    """

    epoch: int = 8
    steps_per_epoch: int = 100
    validation_steps: int = 20
    learning_rate: float = constants.ADAM_LR
    clipnorm: float = constants.ADAM_CLIPNORM
    weight_decay: float = 0.0
    eval_slot_f1_every: int = 0
    seed: int = 42
    model_output_dir: str = "models_wsl/ddc/ddcl_placement_fraxtil"
    callback_root_dir: str = "callbacks/ddc/ddcl_placement"
    model_name: str = "ddcl_placement_fraxtil"
    resume: bool = True
    lr_schedule: str = constants.LR_SCHEDULE_CONSTANT
    warmup_epochs: int = 0
    min_learning_rate: float = 0.0
    use_ema: bool = False
    ema_momentum: float = 0.99

    def __post_init__(self) -> None:
        """Validate run hyperparameters.

        Raises:
            ValueError: If ``epoch``, ``learning_rate``, ``weight_decay``,
                ``eval_slot_f1_every``, LR schedule, or EMA fields are invalid.
        """
        _serde.require_ge("epoch", self.epoch, 1)
        _serde.require_gt("learning_rate", self.learning_rate, 0.0)
        _serde.require_ge("weight_decay", self.weight_decay, 0.0)
        _serde.require_ge("eval_slot_f1_every", self.eval_slot_f1_every, 0)
        _serde.require_choice("lr_schedule", self.lr_schedule, constants.LR_SCHEDULES)
        _serde.require_ge("warmup_epochs", self.warmup_epochs, 0)
        if (
            self.lr_schedule == constants.LR_SCHEDULE_COSINE
            and self.warmup_epochs >= self.epoch
        ):
            raise ValueError(
                f"warmup_epochs ({self.warmup_epochs}) must be < epoch ({self.epoch})"
            )
        _serde.require_in_range(
            "min_learning_rate",
            self.min_learning_rate,
            0.0,
            self.learning_rate,
            inclusive_high=True,
        )
        if not 0.0 < self.ema_momentum < 1.0:
            raise ValueError(f"ema_momentum must be in (0, 1), got {self.ema_momentum}")


@dataclasses.dataclass
class DdclExperimentConfig(_DataclassConfigMixin):
    """Top-level DDCL placement experiment config.

    Attributes:
        dataset: Data loading and batching.
        model: ConvLSTM widths.
        run: Optimizer and artifact paths.
    """

    dataset: DdclDatasetConfig
    model: DdclModelConfig = dataclasses.field(default_factory=DdclModelConfig)
    run: DdclRunConfig = dataclasses.field(default_factory=DdclRunConfig)

    @classmethod
    def from_dict(cls, data: dict) -> DdclExperimentConfig:
        """Load nested configs from a mapping.

        Args:
            data: JSON object with ``dataset`` / ``model`` / ``run`` keys.

        Returns:
            Experiment config.
        """
        return cls(
            dataset=DdclDatasetConfig.from_dict(data["dataset"]),
            model=DdclModelConfig.from_dict(data.get("model") or {}),
            run=DdclRunConfig.from_dict(data.get("run") or {}),
        )
