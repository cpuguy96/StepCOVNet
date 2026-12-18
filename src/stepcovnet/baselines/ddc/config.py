"""JSON config for DDC C-LSTM placement experiments."""

from __future__ import annotations

import dataclasses

from stepcovnet.baselines.ddc import constants
from stepcovnet.core import serde as _serde

_DataclassConfigMixin = _serde.DataclassConfigMixin


@dataclasses.dataclass
class PlacementDatasetConfig(_DataclassConfigMixin):
    """Dataset settings for DDC placement.

    Attributes:
        training_index_path: Manifest of standard-difficulty charts.
        data_root: Prepared output root; inferred from the manifest when empty.
        batch_size: Sequences per training batch (paper: 256; GPU may use less).
        nunroll: Truncated BPTT length in frames (paper: 100 = 1 s).
        max_train_songs: Cap unique train songs (-1 for all).
        max_val_songs: Cap unique val songs (-1 for all).
        cache_features: Write ``*.ddc_mel.npy`` beside audio.
    """

    training_index_path: str
    data_root: str = ""
    batch_size: int = 32
    nunroll: int = constants.NUNROLL
    max_train_songs: int = -1
    max_val_songs: int = -1
    cache_features: bool = True

    def __post_init__(self) -> None:
        """Validate dataset hyperparameters.

        Raises:
            ValueError: If ``batch_size`` or ``nunroll`` is not positive.
        """
        _serde.require_ge("batch_size", self.batch_size, 1)
        _serde.require_ge("nunroll", self.nunroll, 1)


@dataclasses.dataclass
class PlacementModelConfig(_DataclassConfigMixin):
    """C-LSTM hyperparameters.

    Attributes:
        lstm_units: Hidden size per LSTM layer.
        lstm_layers: Number of stacked LSTM layers.
        dropout_rate: Dropout after LSTM and dense layers.
        dnn_sizes: Fully-connected hidden widths.
        use_rnn_proj: Linear projection before LSTM (``False`` matches paper).
    """

    lstm_units: int = constants.LSTM_UNITS
    lstm_layers: int = constants.LSTM_LAYERS
    dropout_rate: float = constants.DROPOUT_RATE
    dnn_sizes: list[int] = dataclasses.field(
        default_factory=lambda: list(constants.DNN_SIZES)
    )
    use_rnn_proj: bool = True

    def __post_init__(self) -> None:
        """Validate model hyperparameters.

        Raises:
            ValueError: If layer counts or dropout are out of range.
        """
        _serde.require_ge("lstm_units", self.lstm_units, 1)
        _serde.require_ge("lstm_layers", self.lstm_layers, 1)
        _serde.require_in_range("dropout_rate", self.dropout_rate, 0.0, 1.0)
        if not self.dnn_sizes or any(width < 1 for width in self.dnn_sizes):
            raise ValueError("dnn_sizes must be a non-empty list of positive ints")


@dataclasses.dataclass
class PlacementRunConfig(_DataclassConfigMixin):
    """Optimization and artifact settings.

    Attributes:
        epoch: Number of training epochs.
        steps_per_epoch: Train batches per epoch (-1 to cover the generator).
        validation_steps: Val batches per epoch (-1 to cover the generator).
        learning_rate: SGD learning rate (paper: 0.1).
        clipnorm: Global gradient clip (paper: 5.0).
        seed: Reproducibility seed.
        model_output_dir: Directory for the saved ``.pt`` checkpoint.
        callback_root_dir: TensorBoard / checkpoint root.
        model_name: Artifact name suffix.
    """

    epoch: int = 8
    steps_per_epoch: int = 100
    validation_steps: int = 20
    learning_rate: float = constants.PAPER_SGD_LR
    clipnorm: float = constants.PAPER_CLIPNORM
    seed: int = 42
    model_output_dir: str = "models_wsl/ddc/placement_fraxtil"
    callback_root_dir: str = "callbacks/ddc/placement"
    model_name: str = "ddc_placement_fraxtil"

    def __post_init__(self) -> None:
        """Validate run hyperparameters.

        Raises:
            ValueError: If ``epoch`` is not positive.
        """
        _serde.require_ge("epoch", self.epoch, 1)
        _serde.require_gt("learning_rate", self.learning_rate, 0.0)


@dataclasses.dataclass
class PlacementExperimentConfig(_DataclassConfigMixin):
    """Top-level DDC placement experiment config.

    Attributes:
        dataset: Data loading and batching.
        model: C-LSTM widths.
        run: Optimizer and artifact paths.
        paper_faithful: Opt-in flag to use ``batch_size=256`` and ``use_rnn_proj=False``.
    """

    dataset: PlacementDatasetConfig
    model: PlacementModelConfig = dataclasses.field(
        default_factory=PlacementModelConfig
    )
    run: PlacementRunConfig = dataclasses.field(default_factory=PlacementRunConfig)
    paper_faithful: bool = False

    def __post_init__(self) -> None:
        if self.paper_faithful:
            self.apply_paper_faithful()

    def apply_paper_faithful(self) -> None:
        """Enable paper-faithful settings (no ``rnn_proj``, ``batch_size=256``)."""
        self.paper_faithful = True
        self.dataset.batch_size = constants.PAPER_BATCH_SIZE
        self.model.use_rnn_proj = False

    @classmethod
    def from_dict(cls, data: dict) -> PlacementExperimentConfig:
        """Load nested configs from a mapping.

        Args:
            data: JSON object with ``dataset`` / ``model`` / ``run`` keys.

        Returns:
            Experiment config.
        """
        return cls(
            dataset=PlacementDatasetConfig.from_dict(data["dataset"]),
            model=PlacementModelConfig.from_dict(data.get("model") or {}),
            run=PlacementRunConfig.from_dict(data.get("run") or {}),
            paper_faithful=bool(data.get("paper_faithful", False)),
        )
