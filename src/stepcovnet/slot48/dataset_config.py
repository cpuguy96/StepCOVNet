"""Shared 48-slot beat-grid dataset configuration."""

from __future__ import annotations

import dataclasses

from stepcovnet.core import serde as _serde
from stepcovnet.slot48 import constants

_DataclassConfigMixin = _serde.DataclassConfigMixin

__all__ = ["DdclDatasetConfig"]


@dataclasses.dataclass
class DdclDatasetConfig(_DataclassConfigMixin):
    """Dataset settings for 48-slot beat-grid placement (DDCL and Stage-1).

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
        use_struct_bar: If True, load precomputed ``(n_beats, 14)``
            whole-song structural conditioning sidecar arrays.
        struct_bar_cache_suffix: Sibling filename suffix for cached structural
            conditioning arrays (default ``.struct_bar.npy``).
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
    use_struct_bar: bool = False
    struct_bar_cache_suffix: str = constants.STRUCT_BAR_CACHE_SUFFIX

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
        if self.struct_bar_cache_suffix:
            _serde.require_npy_suffix(
                "struct_bar_cache_suffix", self.struct_bar_cache_suffix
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
