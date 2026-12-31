"""JSON config for ITGPT hierarchical placement (`omalley2026itgpt`)."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from typing import Any

from stepcovnet.core import serde as _serde
from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.stage1 import constants

_DataclassConfigMixin = _serde.DataclassConfigMixin


@dataclasses.dataclass
class ItgptDatasetConfig(_DataclassConfigMixin):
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
        n_frames_per_beat: Sub-beat frames per beat (32 for logmel, 24 or 48
            for MERT/SSL).
        mert_cache_suffix: Sibling filename suffix for cached MERT arrays
            (default ``.mert.npy``).
        secondary_mert_cache_suffix: Optional sibling filename suffix for a
            second SSL backbone (e.g. ``.muq.npy``) fused early with
            ``mert_cache_suffix`` (empty string disables).
        tertiary_mert_cache_suffix: Optional sibling filename suffix for a
            third SSL backbone (e.g. ``.omar_rq.npy``) fused early with
            ``mert_cache_suffix`` and ``secondary_mert_cache_suffix`` (empty
            string disables).
        preserve_primary_layers: When True and ``primary`` is 4D stacked-layer
            SSL while ``secondary`` is 3D, pack primary layers into
            ``L * D1 + D2`` channels instead of mean-pooling them during Dual-SSL
            fusion.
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
        transient_cache_suffix: Optional sibling filename suffix for cached
            beat-aligned ``(n_beats, 24, 32)`` transient sidecar arrays
            (empty string disables).
        stems_cache_suffix: Optional sibling filename suffix for cached
            beat-aligned 4-stem sidecar arrays (empty string disables).
        accomp_hpss_cache_suffix: Optional sibling filename suffix for cached
            beat-aligned 4-channel vocal-free accompaniment HPSS percussive
            sidecar arrays (e.g. ``.accomp_hpss48.npy``; empty string disables).
        superflux_cache_suffix: Optional sibling filename suffix for cached
            beat-aligned 4-channel vibrato-immune SuperFlux onset sidecar
            arrays (e.g. ``.superflux48.npy``; empty string disables).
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
    batch_size: int = 1
    max_train_songs: int = -1
    max_val_songs: int = -1
    cache_features: bool = True
    max_beats: int = constants.MAX_BEATS
    exclude_normalized_ids: list[str] = dataclasses.field(default_factory=list)
    audio_feature_type: str = ddcl_constants.AUDIO_FEATURE_LOGMEL
    n_frames_per_beat: int = constants.N_FRAMES_PER_BEAT
    mert_cache_suffix: str = ddcl_constants.MERT_CACHE_SUFFIX
    secondary_mert_cache_suffix: str = ""
    tertiary_mert_cache_suffix: str = ""
    preserve_primary_layers: bool = False
    difficulty_source: str = constants.DIFFICULTY_SOURCE_METER
    lazy_mert_cache_size: int = 0
    mert_cache_dtype: str = ddcl_constants.MERT_CACHE_DTYPE_FLOAT32
    use_beat_this_activations: bool = False
    beat_this_cache_suffix: str = ddcl_constants.BEAT_THIS_ACT_CACHE_SUFFIX
    beat_this_channels: str = constants.BEAT_THIS_CHANNELS_BOTH
    transient_cache_suffix: str = ""
    stems_cache_suffix: str = ""
    accomp_hpss_cache_suffix: str = ""
    superflux_cache_suffix: str = ""
    use_struct_bar: bool = False
    struct_bar_cache_suffix: str = ddcl_constants.STRUCT_BAR_CACHE_SUFFIX
    source_max_weight_frac: dict[str, float] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate dataset hyperparameters.

        Raises:
            ValueError: If sizes, ``audio_feature_type``, ``mert_cache_suffix``,
                ``mert_cache_dtype``, ``beat_this_cache_suffix``,
                ``beat_this_channels``, ``transient_cache_suffix``,
                ``difficulty_source``, or ``lazy_mert_cache_size`` are invalid.
        """
        _serde.require_ge("batch_size", self.batch_size, 1)
        _serde.require_ge("max_beats", self.max_beats, constants.CHUNK_ALIGN)
        _serde.require_choice(
            "audio_feature_type",
            self.audio_feature_type,
            ddcl_constants.AUDIO_FEATURE_TYPES,
        )
        _serde.require_ge("n_frames_per_beat", self.n_frames_per_beat, 1)
        if (
            self.audio_feature_type == ddcl_constants.AUDIO_FEATURE_MERT
            and self.n_frames_per_beat
            not in (constants.CNN_FRAMES_OUT, constants.N_SLOTS)
        ):
            raise ValueError(
                "MERT ITGPT requires n_frames_per_beat in "
                f"{(constants.CNN_FRAMES_OUT, constants.N_SLOTS)}, "
                f"got {self.n_frames_per_beat}"
            )
        _serde.require_npy_suffix("mert_cache_suffix", self.mert_cache_suffix)
        if self.secondary_mert_cache_suffix:
            _serde.require_npy_suffix(
                "secondary_mert_cache_suffix", self.secondary_mert_cache_suffix
            )
            if self.audio_feature_type != ddcl_constants.AUDIO_FEATURE_MERT:
                raise ValueError(
                    "secondary_mert_cache_suffix requires audio_feature_type == 'mert'"
                )
        if self.tertiary_mert_cache_suffix:
            _serde.require_npy_suffix(
                "tertiary_mert_cache_suffix", self.tertiary_mert_cache_suffix
            )
            if self.audio_feature_type != ddcl_constants.AUDIO_FEATURE_MERT:
                raise ValueError(
                    "tertiary_mert_cache_suffix requires audio_feature_type == 'mert'"
                )
            if not self.secondary_mert_cache_suffix:
                raise ValueError(
                    "tertiary_mert_cache_suffix requires secondary_mert_cache_suffix"
                )
        _serde.require_choice(
            "mert_cache_dtype", self.mert_cache_dtype, ddcl_constants.MERT_CACHE_DTYPES
        )
        _serde.require_npy_suffix("beat_this_cache_suffix", self.beat_this_cache_suffix)
        if self.transient_cache_suffix:
            _serde.require_npy_suffix(
                "transient_cache_suffix", self.transient_cache_suffix
            )
        if self.stems_cache_suffix:
            _serde.require_npy_suffix("stems_cache_suffix", self.stems_cache_suffix)
        if self.accomp_hpss_cache_suffix:
            _serde.require_npy_suffix(
                "accomp_hpss_cache_suffix", self.accomp_hpss_cache_suffix
            )
        if self.superflux_cache_suffix:
            _serde.require_npy_suffix(
                "superflux_cache_suffix", self.superflux_cache_suffix
            )
        if self.struct_bar_cache_suffix:
            _serde.require_npy_suffix(
                "struct_bar_cache_suffix", self.struct_bar_cache_suffix
            )
        _serde.require_choice(
            "beat_this_channels",
            self.beat_this_channels,
            constants.BEAT_THIS_CHANNEL_MODES,
        )
        _serde.require_choice(
            "difficulty_source", self.difficulty_source, constants.DIFFICULTY_SOURCES
        )
        _serde.require_ge("lazy_mert_cache_size", self.lazy_mert_cache_size, 0)
        self.preserve_primary_layers = bool(self.preserve_primary_layers)
        self.extra_sources = _serde.normalize_extra_sources(self.extra_sources)
        self.include_bundles = _serde.strip_strs(self.include_bundles)
        self.exclude_bundles = _serde.strip_strs(self.exclude_bundles)
        self.exclude_difficulties = _serde.strip_strs(
            self.exclude_difficulties, lower=True
        )
        raw_caps = self.source_max_weight_frac
        if not isinstance(raw_caps, Mapping):
            raise ValueError(
                "source_max_weight_frac must be a mapping of source name to "
                f"fraction in (0.0, 1.0], got {type(raw_caps).__name__}"
            )
        norm_caps: dict[str, float] = {}
        for raw_key, raw_val in raw_caps.items():
            cap_key = str(raw_key).strip()
            if not cap_key:
                raise ValueError(
                    "source_max_weight_frac keys must be non-empty strings"
                )
            if isinstance(raw_val, bool) or not isinstance(raw_val, int | float):
                raise ValueError(
                    f"source_max_weight_frac[{cap_key!r}] must be a float in "
                    f"(0.0, 1.0], got {raw_val!r}"
                )
            cap_val = float(raw_val)
            if not math.isfinite(cap_val) or not (0.0 < cap_val <= 1.0):
                raise ValueError(
                    f"source_max_weight_frac[{cap_key!r}] must be finite and in "
                    f"(0.0, 1.0], got {raw_val!r}"
                )
            norm_caps[cap_key] = cap_val
        self.source_max_weight_frac = norm_caps


@dataclasses.dataclass
class ItgptModelConfig(_DataclassConfigMixin):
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
        model_arch: Stage-1 model family (``"itgpt"``, ``"itgpt_v2"``,
            ``"subbeat_unet_bigru"``, ``"conformer"``, ``"bigla_conformer"``,
            ``"deltanet_conformer"``, ``"unet_bigla"``, ``"unet_deltanet"``,
            ``"stage1_axial_2d"``, ``"stage1_selective_ssm"``).
        use_audio_context: If True, fuse on-the-fly song-level self-similarity,
            motif, and flux context (supported for all non-legacy
            ``arch_families`` models).
        use_transient_stream: If True, enable the lightweight depthwise-
            separable Sub-Beat Conv1D + FiLM gate fusing ``inputs["transient"]``
            into the 24-frame stem and sub-beat skip across non-legacy
            ``arch_families`` models (``False`` disables with zero extra params).
        use_acoustic_novelty: If True, fuse bidirectional multi-lag
            (``±1, ±2, ±4, ±8, ±16`` beats) acoustic self-similarity and energy
            delta/ratio novelty features at beat resolution across non-legacy
            ``arch_families`` models (``False`` disables with zero extra params).
        use_subbeat_skip: If True (default), enable the ``24 -> 48``
            cross-conditioned sub-beat skip head on ``itgpt_v2``,
            ``conformer``, ``bigla_conformer``, ``deltanet_conformer``,
            ``stage1_axial_2d``, and ``stage1_selective_ssm``.
        drop_path_rate: Stochastic depth maximum drop rate in ``[0, 1)`` for
            ``itgpt_v2``, ``conformer``, ``bigla_conformer``,
            ``deltanet_conformer``, ``unet_bigla``, ``unet_deltanet``,
            ``stage1_axial_2d``, and ``stage1_selective_ssm``.
        use_rope: If True (default), enable rotary positional embeddings in
            ``itgpt_v2`` ``level6`` blocks.
        use_abs_pos: If True, retain learnable absolute positional embeddings in
            ``itgpt_v2``.
        conformer_interval: Insert a RoPE-Conformer block every ``k`` layers in
            ``bigla_conformer``, ``deltanet_conformer``, ``unet_bigla``,
            ``unet_deltanet``, and ``stage1_axial_2d`` (``0`` for pure
            bidirectional recurrence).
        gla_chunk_size: Intra-chunk block size for
            :class:`ChunkedGatedLinearAttention` / :class:`ChunkedGatedDeltaNet`
            (default ``16`` for BiGLA, ``32`` for ``deltanet_conformer``,
            ``unet_deltanet``, and ``stage1_axial_2d``).
        ssm_d_state: Diagonal state dimension per channel for
            ``stage1_selective_ssm``.
        ssm_expand: Inner channel expansion factor for ``stage1_selective_ssm``.
        ssm_chunk_size: Associative scan chunk size for
            ``stage1_selective_ssm``.
        n_bigru_layers: Stacked bidirectional GRU layers for
            ``subbeat_unet_bigru``.
        gru_hidden: Per-direction BiGRU hidden size for ``subbeat_unet_bigru``
            (``d_beat = 2 * gru_hidden``).
        chunk_phase_aug_max_shift: Max left-shift in beats applied randomly to
            hier-encoder inputs during training on ``itgpt_v2`` (0 disables).
        beat_grid_jitter_max_frames: Max sub-beat frame shift ``df`` sampled
            per batch item during training (``0`` disables).
        tempo_octave_aug_prob: Per-sample probability of applying ``0.5x`` or
            ``2x`` beat-grid tempo-octave augmentation during training (``0.0``
            disables).
        tempo_octave_half_min_bpm: Minimum original BPM eligible for ``0.5x``
            half-time beat-grid augmentation (default ``120.0``).
        tempo_octave_double_max_bpm: Maximum original BPM eligible for ``2x``
            double-time beat-grid augmentation (default ``125.0``).
            uniformly from ``[-max_frames, +max_frames]`` per sample during
            training along the flattened ``(B, T * F, ...)`` time axis of
            ``audio``, ``transient``, and ``beat_act`` while shifting
            ``subslot_offsets`` by ``+df * (48 / F)`` clamped to ``[-0.5, +0.5]``
            and keeping canonical ``slots`` anchored (``0`` disables; max ``4``).
        subbeat_skip_dim: Channel width ``d_skip`` of ``_SubBeatSkipHead`` on
            ``itgpt_v2``, ``conformer``, ``bigla_conformer``,
            ``deltanet_conformer``, ``stage1_axial_2d``, and
            ``stage1_selective_ssm``.
        subbeat_skip_multiscale: Whether ``_SubBeatSkipHead`` combines dilated
            and standard depthwise convolutions.
        subbeat_skip_film: Whether ``_SubBeatSkipHead`` modulates skip features
            with difficulty/BPM FiLM conditioning.
        self_cond_prob: Probability of running 2-pass self-conditioned
            refinement during training (``0.0`` disables without extra params).
        self_cond_dropout: Dropout probability applied to Pass-1 draft slot
            probabilities before Pass-2 conditioning.
        self_cond_mask_top_ratio: Fraction in ``[0.0, 1.0)`` of valid beats with
            highest Pass-1 Bernoulli entropy whose Pass-2 draft probabilities
            are masked to zero (MaskGIT anchor refinement; ``0.0`` disables).
        beat_vocab_size: Number ``K`` of canonical non-empty beat-level 48-slot
            patterns to model alongside ``empty`` and ``other`` (``K + 2``
            classes, e.g. ``126 -> 128`` MXU-aligned classes; ``0`` disables).
        beat_cardinality_head: Whether to enable the 6-class beat cardinality
            (``0..5+`` steps/beat) auxiliary head independently of
            ``beat_vocab_size``.
        beat_transition_head: Whether to enable the 1-logit ``same_pattern``
            boundary head predicting ``P(v_t == v_{t-1})`` from adjacent beat
            states (``False`` disables without extra params).
        use_global_song_style: Whether to enable the 2-pass
            :class:`stepcovnet.stage1.global_style.GlobalSongStyleRefiner`
            residual head conditioning on whole-song subdivision/density
            statistics (``False`` disables without extra params).
        use_frame_ssl_attention: If True, compute per-frame softmax layer
            attention over 4D ``(B*T, F, L, D)`` primary SSL features via a
            zero-initialized linear gate added to ``layer_logits`` (``False``
            uses static scalar ``layer_logits`` with zero extra params).
        subslot_offset_head: If True, add a zero-initialized ``offset_head``
            predicting continuous sub-slot micro-offsets in ``[-0.5, +0.5]``
            slots via ``0.5 * tanh(...)`` (``False`` disables without extra
            params).
        fp32_autocast_heads: If True, execute ``_reduce_ssl_layers`` frame
            attention ``layer_gate`` and ``ItgptPlacementModel`` ``onset_head`` /
            ``offset_head`` linear projections strictly in float32 under
            ``torch.amp.autocast`` (``False`` preserves legacy AMP casting).
        use_struct_bar: If True, add a zero-initialized projection of
            ``inputs["struct_bar"]`` ``[B, T_beats, 14]`` ->
            ``[B, T_beats, 1, d_model]`` into sub-beat representations
            (``False`` disables without extra parameters).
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
    hold_active_head: bool = False
    jump_event_head: bool = False
    model_arch: str = constants.MODEL_ARCH_ITGPT
    use_audio_context: bool = False
    use_transient_stream: bool = False
    transient_dim: int = 32
    use_acoustic_novelty: bool = False
    use_subbeat_skip: bool = True
    drop_path_rate: float = 0.0
    use_rope: bool = True
    use_abs_pos: bool = False
    conformer_interval: int = 3
    gla_chunk_size: int = 16
    ssm_d_state: int = 16
    ssm_expand: int = 2
    ssm_chunk_size: int = 16
    n_bigru_layers: int = 3
    gru_hidden: int = 160
    chunk_phase_aug_max_shift: int = 0
    beat_grid_jitter_max_frames: int = 0
    tempo_octave_aug_prob: float = 0.0
    tempo_octave_half_min_bpm: float = 120.0
    tempo_octave_double_max_bpm: float = 125.0
    subbeat_skip_dim: int = 64
    subbeat_skip_multiscale: bool = False
    subbeat_skip_film: bool = False
    self_cond_prob: float = 0.0
    self_cond_dropout: float = 0.40
    self_cond_mask_top_ratio: float = 0.0
    beat_vocab_size: int = 0
    beat_cardinality_head: bool = False
    beat_transition_head: bool = False
    use_global_song_style: bool = False
    use_hierarchical_cascade: bool = False
    use_hold_duration_head: bool = False
    use_frame_ssl_attention: bool = False
    subslot_offset_head: bool = False
    fp32_autocast_heads: bool = False
    use_struct_bar: bool = False

    def __post_init__(self) -> None:
        """Validate model hyperparameters.

        Raises:
            ValueError: If widths, architecture options, or MERT SpecAugment
                rates are invalid.
        """
        _serde.require_choice("model_arch", self.model_arch, constants.MODEL_ARCHES)
        _serde.require_ge("d_model", self.d_model, 1)
        _serde.require_ge("transient_dim", self.transient_dim, 1)
        if self.hold_active_head and not self.hold_event_head:
            raise ValueError("hold_active_head=True requires hold_event_head=True")
        if self.jump_event_head and not self.hold_event_head:
            raise ValueError("jump_event_head=True requires hold_event_head=True")
        if self.n_heads < 1 or self.d_model % self.n_heads != 0:
            raise ValueError(
                f"n_heads must divide d_model, got {self.n_heads} and {self.d_model}"
            )
        _serde.require_ge("n_enc_layers", self.n_enc_layers, 1)
        _serde.require_ge("cnn_hidden", self.cnn_hidden, 1)
        _serde.require_in_range("dropout_rate", self.dropout_rate, 0.0, 1.0)
        _serde.require_in_range("drop_path_rate", self.drop_path_rate, 0.0, 1.0)
        _serde.require_ge("conformer_interval", self.conformer_interval, 0)
        _serde.require_ge("gla_chunk_size", self.gla_chunk_size, 1)
        _serde.require_ge("ssm_d_state", self.ssm_d_state, 1)
        _serde.require_ge("ssm_expand", self.ssm_expand, 1)
        _serde.require_ge("ssm_chunk_size", self.ssm_chunk_size, 1)
        _serde.require_ge("n_bigru_layers", self.n_bigru_layers, 1)
        _serde.require_ge("gru_hidden", self.gru_hidden, 2)
        _serde.require_ge(
            "chunk_phase_aug_max_shift", self.chunk_phase_aug_max_shift, 0
        )
        if isinstance(self.beat_grid_jitter_max_frames, bool) or not isinstance(
            self.beat_grid_jitter_max_frames, int
        ):
            raise ValueError(
                "beat_grid_jitter_max_frames must be an int in [0, 4], "
                f"got {self.beat_grid_jitter_max_frames!r}"
            )
        _serde.require_in_range(
            "beat_grid_jitter_max_frames",
            self.beat_grid_jitter_max_frames,
            0,
            4,
            inclusive_high=True,
        )
        _serde.require_in_range(
            "tempo_octave_aug_prob",
            self.tempo_octave_aug_prob,
            0.0,
            1.0,
            inclusive_high=True,
        )
        _serde.require_gt(
            "tempo_octave_half_min_bpm", self.tempo_octave_half_min_bpm, 0.0
        )
        _serde.require_gt(
            "tempo_octave_double_max_bpm", self.tempo_octave_double_max_bpm, 0.0
        )
        _serde.require_ge("subbeat_skip_dim", self.subbeat_skip_dim, 4)
        _serde.require_in_range(
            "self_cond_prob",
            self.self_cond_prob,
            0.0,
            1.0,
            inclusive_high=True,
        )
        _serde.require_in_range("self_cond_dropout", self.self_cond_dropout, 0.0, 1.0)
        _serde.require_in_range(
            "self_cond_mask_top_ratio",
            self.self_cond_mask_top_ratio,
            0.0,
            1.0,
            inclusive_high=False,
        )
        _serde.require_ge(
            "mert_time_mask_max_frames", self.mert_time_mask_max_frames, 0
        )
        _serde.require_in_range(
            "mert_channel_dropout", self.mert_channel_dropout, 0.0, 1.0
        )
        _serde.require_ge("beat_vocab_size", self.beat_vocab_size, 0)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ItgptModelConfig:
        """Deserialize model config, defaulting DeltaNet chunk size to 32."""
        raw = dict(data)
        if (
            raw.get("model_arch")
            in (
                constants.MODEL_ARCH_DELTANET_CONFORMER,
                constants.MODEL_ARCH_UNET_DELTANET,
                constants.MODEL_ARCH_STAGE1_AXIAL_2D,
            )
            and "gla_chunk_size" not in raw
        ):
            raw["gla_chunk_size"] = 32
        return super().from_dict(raw)


@dataclasses.dataclass
class ItgptRunConfig(_DataclassConfigMixin):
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
            so sparse low-meter charts stay calibrated; ``"subdiv_grouped"``
            evaluates 3 independent zero-target-gated Soft-Dice terms for
            ``16th_off``, ``24th``, and ``swung16`` averaged over active
            groups).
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
        early_stopping_patience: Number of ``eval_slot_f1_every`` evaluations
            without improvement in ``val_slot_f1_at_05`` before stopping early
            (``0`` disables early stopping).
        backup_every_epochs: Save ``backup/resume.pt`` every N epochs (``0``
            disables periodic per-epoch backup writes).
        chart_density_loss_weight: Weight on masked chart expected-density
            ``SmoothL1(beta=0.05)`` calibration loss (``0.0`` disables).
        beat_count_loss_weight: Weight on masked per-beat expected step-count
            ``SmoothL1(beta=0.25)`` calibration loss (``0.0`` disables).
        soft_ece_loss_weight: Weight on differentiable Gaussian-kernel Soft-ECE
            calibration loss over active slots (``0.0`` disables).
        soft_ece_min_prob: Minimum predicted probability included in Soft-ECE
            bins and samples (default ``0.0`` preserves legacy behavior).
        soft_ece_max_prob: Maximum predicted probability included in Soft-ECE
            bins and samples (default ``1.0`` preserves legacy behavior).
        positive_only_smoothing: When True and ``label_smoothing > 0``, smooth
            only positive targets (``1 -> 1 - eps``) while keeping negative
            targets at ``0.0``.
        subdiv_quarter_pos_weight: Multiplicative ``pos_weight`` override for
            quarter-note slots ``[0]`` (``1.0`` disables).
        subdiv_16th_off_pos_weight: Multiplicative ``pos_weight`` override for
            16th off-beat slots ``[12, 36]`` (``1.0`` disables).
        subdiv_24th_pos_weight: Multiplicative ``pos_weight`` override for
            24th triplet slots ``[8, 16, 32, 40]`` (``1.0`` disables).
        subdiv_32nd_pos_weight: Multiplicative ``pos_weight`` override for
            32nd-note slots ``[6, 18, 30, 42]`` (``1.0`` disables).
        subdiv_swung16_pos_weight: Multiplicative ``pos_weight`` override for
            swung-16th slots ``[15, 39]`` (``1.0`` disables).
        grid_weight_24th: Optional grid importance weight override for 24th
            triplet slots ``[8, 16, 32, 40]`` (``None`` preserves
            ``GRID_WEIGHT_24TH``).
        grid_weight_swung16: Optional grid importance weight override for
            swung-16th slots ``[15, 39]`` (``None`` preserves
            ``GRID_WEIGHT_MICRO``).
        subdiv_confusion_neg_weight: Negative-class BCE multiplier ``>= 1.0``
            on half-beat confusable-neighbor slots (``1.0`` disables).
        kd_teacher_probs_path: Optional ``.npz`` path containing cached teacher
            slot probabilities keyed by ``(song_key, difficulty, meter)`` for
            Stage-1 knowledge distillation.
        kd_loss_weight: Weight on masked temperature-scaled Bernoulli KD KL
            loss against ``kd_teacher_probs_path`` (``0.0`` disables).
        kd_temperature: Distillation temperature ``T > 0`` applied to both
            student logits and clamped teacher logits (default ``1.5``).
        kd_mask_rare_fn_slots: When True, zero KD KL on rare subdivision
            slots ``(8, 15, 16, 32, 39, 40)`` where ``(targets > 0.5)`` and
            ``teacher_probs < kd_mask_rare_fn_threshold``.
        kd_mask_rare_fn_threshold: Teacher probability threshold in ``[0, 1]``
            for ``kd_mask_rare_fn_slots`` (default ``0.35``).
        kd_density_gate_low: Lower chart density (notes/beat) below which
            per-chart KD loss scales to ``kd_density_gate_min_scale``
            (``0.0`` with ``kd_density_gate_high == 0.0`` disables).
        kd_density_gate_high: Upper chart density (notes/beat) above which
            per-chart KD loss uses full ``1.0`` scale, ramping linearly from
            ``kd_density_gate_low`` to ``kd_density_gate_high`` (``0.0``
            disables).
        kd_density_gate_min_scale: Minimum KD loss multiplier in ``[0, 1]``
            at or below ``kd_density_gate_low`` (default ``0.0``).
        tpu_sync_every_steps: Number of training steps between TPU/XLA barrier
            syncs (default ``1``; setting ``4`` or ``8`` batches XLA graphs to
            eliminate per-step host sync stalls on V5E1).
        beat_vocab_loss_weight: Weight on masked ``(K+2)``-way beat-pattern
            vocabulary cross-entropy loss when ``model.beat_vocab_size > 0``
            (``0.0`` disables).
        beat_vocab_consistency_weight: Weight on bidirectional slot-to-vocab
            marginal consistency loss over canonical covered beats (``0.0``
            disables).
        beat_cardinality_loss_weight: Weight on masked 6-class beat cardinality
            (``0..5+``) cross-entropy loss (``0.0`` disables).
        self_cond_masked_loss_weight: Multiplicative weight ``>= 1.0`` applied
            to Pass-2 per-beat primary loss on MaskGIT-masked uncertain beats
            when ``model.self_cond_mask_top_ratio > 0.0`` (``1.0`` disables).
        beat_transition_loss_weight: Weight on masked ``same_pattern`` binary
            cross-entropy loss for ``beat_transition_logits[:, 1:]``
            (``0.0`` disables).
        beat_vocab_focal_gamma: Focal modulating exponent ``gamma >= 0.0``
            applied as ``(1 - p_target)^gamma`` to beat-vocab CE
            (``0.0`` disables).
        beat_transition_upweight: Additive weight ``w >= 0.0`` scaling both
            beat-vocab CE and primary slot BCE by ``1.0 + w * (1 - y_same)`` on
            valid transition beats ``t >= 1`` (``0.0`` disables).
        beat_repeat_kl_weight: Weight on symmetric KL consistency between
            adjacent ``vocab_probs`` gated by ``beat_transition_logits`` (or
            ground-truth ``y_same``; ``0.0`` disables).
        draft_slot_loss_weight: Weight on the masked Pass-1
            ``draft_slot_logits`` BCE auxiliary loss when
            ``model.use_global_song_style`` is True (``0.0`` disables).
        timing_kernel_dice_weight: Weight on multi-scale Gaussian-blurred
            Soft-Dice timing loss over flattened 48-slot streams (``0.0``
            disables).
        timing_emd_loss_weight: Weight on quarter-beat 12-slot 1D Earth Mover's
            Distance timing loss (``0.0`` disables).
        timing_peak_sharpness_weight: Weight on isolated-peak sharpness margin
            loss over flattened 48-slot streams (``0.0`` disables).
        asl_gamma_pos: Positive focusing exponent for Asymmetric Focal Loss on
            slot BCE (``0.0`` disables).
        asl_gamma_neg: Negative focusing exponent for Asymmetric Focal Loss on
            slot BCE (``0.0`` disables).
        asl_clip: Asymmetric probability margin shift in ``[0.0, 1.0)`` subtracted
            from negative slot probabilities before ``asl_gamma_neg`` focusing
            (``0.0`` disables).
        subslot_offset_loss_weight: Weight on masked Smooth-L1 loss for
            ``model.subslot_offset_head`` micro-offsets (``0.0`` disables).
        hold_end_slot_pos_weight: Multiplicative ``pos_weight`` applied to
            ground-truth ``hold_end`` slots in :class:`ItgptPlacementLoss`
            (``1.0`` disables).
        inside_hold_fp_neg_weight: Negative-class BCE multiplier on negative
            slots strictly inside active holds in :class:`ItgptPlacementLoss`
            (``1.0`` disables).
        hold_event_jump_neg_weight: Negative-class BCE multiplier on pure-jump
            slots inside :func:`compute_hold_event_loss` ``hold_start`` BCE
            (``1.0`` disables).
        hold_event_end_loss_mult: Relative multiplier weighting the
            ``hold_end`` loss term inside :func:`compute_hold_event_loss`
            (``1.0`` preserves exact ``0.5 * (hs + he)``).
        hold_event_end_active_loss_weight: Weight on conditional ``hold_end``
            BCE strictly masked to occupied active-hold steps
            (``((active_hold | hold_end) & slot_targets)``) inside
            :func:`compute_hold_event_loss` (``0.0`` disables).
        hold_event_end_active_neg_weight: Negative-class BCE multiplier
            ``>= 1.0`` applied to ``cont_hold`` negatives (``hold_end == 0``)
            inside :func:`compute_hold_end_active_loss` (``1.0`` preserves
            unweighted active-hold BCE).
        timing_local_ce_weight: Weight on masked local ``±4``-slot neighborhood
            9-way contrastive cross-entropy loss over isolated positives
            (``0.0`` disables).
        micro_neighbor_neg_weight: Negative-class BCE multiplier ``>= 1.0``
            applied to ``±1, ±2`` micro-neighbor slots around positives
            (``1.0`` disables).
        include_32nd_in_subdiv_dice: When True, include ``INDICES_32ND`` as a
            4th zero-target-gated group inside
            :func:`compute_subdiv_grouped_dice_loss` (``False`` keeps 3 groups).
        relative_density_loss_weight: Weight on masked chart-level relative
            expected-density ``SmoothL1(beta=0.05)`` loss (``0.0`` disables).
        low_density_pos_boost: Multiplicative positive-class BCE boost factor
            ``>= 0.0`` scaling ``pos_weight`` by
            ``1 + boost * clamp(2.0 - dens, 0.0, 1.5)`` for sparse/mid-density
            charts (``0.0`` disables).
        density_subdiv_chart_sampling: When True, pass opt-in ``chart_weights``
            upweighting ``0.4 <= dens <= 2.2`` and 24th-rich training charts
            to :class:`ItgptRandomChartDataset` (``False`` keeps uniform).
        intro_crop_prob: Per-sample probability in ``[0, 1]`` of bar-aligned
            random start-beat cropping during training (``0.0`` disables).
        intro_crop_max_beats: Maximum leading beats cropped by
            ``intro_crop_prob`` (rounded down to 4-beat bars; default ``32``).
        audible_intro_neg_weight: Negative-loss beat weight in ``[0, 1]`` for
            audible un-stepped intro beats strictly before ``first_gt_beat``
            (``1.0`` disables).
        audible_intro_max_beats: Maximum leading beat index eligible for
            ``audible_intro_neg_weight`` (default ``32``).
        audible_intro_rel_db: Audibility threshold in dB relative to song median
            RMS for ``audible_intro_neg_weight`` (default ``-18.0``).
        song_progress_dropout_prob: Train-only per-sample probability in
            ``[0.0, 1.0]`` of replacing ``[frac, 1 - frac]`` song progress with
            neutral ``[0.5, 0.5]`` (``0.0`` disables, bit-exact).
        eval_neutral_song_progress: When True, deterministically use neutral
            ``[0.5, 0.5]`` song progress during ``model.eval()`` / inference
            (``False`` keeps standard ``[frac, 1 - frac]``, bit-exact).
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
    early_stopping_patience: int = 0
    backup_every_epochs: int = 0
    chart_density_loss_weight: float = 0.0
    beat_count_loss_weight: float = 0.0
    soft_ece_loss_weight: float = 0.0
    soft_ece_min_prob: float = 0.0
    soft_ece_max_prob: float = 1.0
    positive_only_smoothing: bool = False
    subdiv_quarter_pos_weight: float = 1.0
    subdiv_16th_off_pos_weight: float = 1.0
    subdiv_24th_pos_weight: float = 1.0
    subdiv_32nd_pos_weight: float = 1.0
    subdiv_swung16_pos_weight: float = 1.0
    grid_weight_24th: float | None = None
    grid_weight_swung16: float | None = None
    subdiv_confusion_neg_weight: float = 1.0
    kd_teacher_probs_path: str = ""
    kd_loss_weight: float = 0.0
    kd_temperature: float = 1.5
    kd_mask_rare_fn_slots: bool = False
    kd_mask_rare_fn_threshold: float = constants.KD_MASK_RARE_FN_THRESHOLD_DEFAULT
    kd_density_gate_low: float = 0.0
    kd_density_gate_high: float = 0.0
    kd_density_gate_min_scale: float = 0.0
    tpu_sync_every_steps: int = 1
    beat_vocab_loss_weight: float = 0.0
    beat_vocab_consistency_weight: float = 0.0
    beat_cardinality_loss_weight: float = 0.0
    self_cond_masked_loss_weight: float = 1.0
    self_cond_phrase_block_prob: float = 0.0
    self_cond_hard_anchor_prob: float = 0.0
    beat_transition_loss_weight: float = 0.0
    beat_vocab_focal_gamma: float = 0.0
    beat_transition_upweight: float = 0.0
    beat_repeat_kl_weight: float = 0.0
    draft_slot_loss_weight: float = 0.30
    timing_kernel_dice_weight: float = 0.0
    timing_emd_loss_weight: float = 0.0
    timing_peak_sharpness_weight: float = 0.0
    asl_gamma_pos: float = 0.0
    asl_gamma_neg: float = 0.0
    asl_clip: float = 0.0
    subslot_offset_loss_weight: float = 0.0
    hold_end_slot_pos_weight: float = 1.0
    inside_hold_fp_neg_weight: float = 1.0
    hold_event_jump_neg_weight: float = 1.0
    hold_event_end_loss_mult: float = 1.0
    hold_event_end_active_loss_weight: float = 0.0
    hold_event_end_active_neg_weight: float = 1.0
    hold_active_loss_weight: float = 0.0
    hold_active_pos_weight: float = 2.5
    jump_event_loss_weight: float = 0.0
    jump_event_pos_weight: float = 6.0
    jump_event_dice_weight: float = 0.25
    timing_local_ce_weight: float = 0.0
    samebeat_subdiv_kl_weight: float = 0.0
    micro_neighbor_neg_weight: float = 1.0
    include_32nd_in_subdiv_dice: bool = False
    relative_density_loss_weight: float = 0.0
    low_density_pos_boost: float = 0.0
    density_subdiv_chart_sampling: bool = False
    subdiv_32nd_chart_mult: float = 1.0
    high_density_chart_mult: float = 1.0
    acoustic_balance_power: float = 0.0
    acoustic_balance_max_ratio: float = 4.0
    acoustic_balance_temperature: float = 0.50
    hold_dur_loss_weight: float = 0.0
    intro_crop_prob: float = 0.0
    intro_crop_max_beats: int = 32
    audible_intro_neg_weight: float = 1.0
    audible_intro_max_beats: int = 32
    audible_intro_rel_db: float = -18.0
    intro_drumless_pos_weight: float = 1.0
    intro_uncharted_neg_weight: float = 1.0
    intro_max_beats: int = 16
    drumless_beat_loss_weight: float = 1.0
    drumless_max_drum_ratio: float = 0.15
    drumless_rel_db: float = -18.0
    stems_drum_dropout_prob: float = 0.0
    song_progress_dropout_prob: float = 0.0
    eval_neutral_song_progress: bool = False
    cascade_parent_mask_dropout_prob: float = 0.15
    cascade_parent_none_prob: float = 0.25
    cascade_parent_fp_noise_prob: float = 0.01
    cascade_parent_soft_jitter_prob: float = 0.50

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
        _serde.require_in_range("label_smoothing", self.label_smoothing, 0.0, 1.0)
        _serde.require_ge("dice_loss_weight", self.dice_loss_weight, 0.0)
        _serde.require_choice(
            "dice_slot_scope", self.dice_slot_scope, constants.DICE_SLOT_SCOPES
        )
        _serde.require_gt("bce_pos_weight", self.bce_pos_weight, 0.0)
        _serde.require_ge(
            "gradient_accumulation_steps", self.gradient_accumulation_steps, 1
        )
        if not 0.0 < self.ema_momentum < 1.0:
            raise ValueError(f"ema_momentum must be in (0, 1), got {self.ema_momentum}")
        _serde.require_ge("beat_aux_loss_weight", self.beat_aux_loss_weight, 0.0)
        _serde.require_ge("hold_event_loss_weight", self.hold_event_loss_weight, 0.0)
        _serde.require_ge("hold_dur_loss_weight", self.hold_dur_loss_weight, 0.0)
        _serde.require_gt("hold_event_pos_weight", self.hold_event_pos_weight, 0.0)
        _serde.require_ge("hold_event_dice_weight", self.hold_event_dice_weight, 0.0)
        _serde.require_gt("hold_event_lr_mult", self.hold_event_lr_mult, 0.0)
        _serde.require_ge("rdrop_kl_weight", self.rdrop_kl_weight, 0.0)
        _serde.require_in_range(
            "silence_negative_prob", self.silence_negative_prob, 0.0, 1.0
        )
        _serde.require_ge("early_stopping_patience", self.early_stopping_patience, 0)
        _serde.require_ge("backup_every_epochs", self.backup_every_epochs, 0)
        _serde.require_ge(
            "chart_density_loss_weight", self.chart_density_loss_weight, 0.0
        )
        _serde.require_ge("beat_count_loss_weight", self.beat_count_loss_weight, 0.0)
        _serde.require_ge("soft_ece_loss_weight", self.soft_ece_loss_weight, 0.0)
        _serde.require_in_range(
            "soft_ece_min_prob", self.soft_ece_min_prob, 0.0, 1.0, inclusive_high=True
        )
        _serde.require_in_range(
            "soft_ece_max_prob", self.soft_ece_max_prob, 0.0, 1.0, inclusive_high=True
        )
        if float(self.soft_ece_min_prob) >= float(self.soft_ece_max_prob):
            raise ValueError(
                "soft_ece_min_prob must be < soft_ece_max_prob, got "
                f"{self.soft_ece_min_prob} >= {self.soft_ece_max_prob}"
            )
        _serde.require_gt(
            "subdiv_quarter_pos_weight", self.subdiv_quarter_pos_weight, 0.0
        )
        _serde.require_gt(
            "subdiv_16th_off_pos_weight", self.subdiv_16th_off_pos_weight, 0.0
        )
        _serde.require_gt("subdiv_24th_pos_weight", self.subdiv_24th_pos_weight, 0.0)
        _serde.require_gt("subdiv_32nd_pos_weight", self.subdiv_32nd_pos_weight, 0.0)
        _serde.require_gt(
            "subdiv_swung16_pos_weight", self.subdiv_swung16_pos_weight, 0.0
        )
        _serde.require_gt("subdiv_32nd_chart_mult", self.subdiv_32nd_chart_mult, 0.0)
        _serde.require_gt("high_density_chart_mult", self.high_density_chart_mult, 0.0)
        for _mult_name, _mult_val in (
            ("subdiv_32nd_chart_mult", self.subdiv_32nd_chart_mult),
            ("high_density_chart_mult", self.high_density_chart_mult),
        ):
            if not math.isfinite(float(_mult_val)):
                raise ValueError(f"{_mult_name} must be finite, got {_mult_val!r}")
        if self.grid_weight_24th is not None:
            _serde.require_gt("grid_weight_24th", self.grid_weight_24th, 0.0)
        if self.grid_weight_swung16 is not None:
            _serde.require_gt("grid_weight_swung16", self.grid_weight_swung16, 0.0)
        _serde.require_ge(
            "subdiv_confusion_neg_weight", self.subdiv_confusion_neg_weight, 1.0
        )
        _serde.require_ge("kd_loss_weight", self.kd_loss_weight, 0.0)
        _serde.require_gt("kd_temperature", self.kd_temperature, 0.0)
        _serde.require_in_range(
            "kd_mask_rare_fn_threshold",
            self.kd_mask_rare_fn_threshold,
            0.0,
            1.0,
            inclusive_high=True,
        )
        _serde.require_ge("kd_density_gate_low", self.kd_density_gate_low, 0.0)
        _serde.require_ge("kd_density_gate_high", self.kd_density_gate_high, 0.0)
        _serde.require_in_range(
            "kd_density_gate_min_scale",
            self.kd_density_gate_min_scale,
            0.0,
            1.0,
            inclusive_high=True,
        )
        if float(self.kd_density_gate_high) > 0.0:
            if float(self.kd_density_gate_high) <= float(self.kd_density_gate_low):
                raise ValueError(
                    "kd_density_gate_high must be > kd_density_gate_low when > 0, got "
                    f"{self.kd_density_gate_high} <= {self.kd_density_gate_low}"
                )
        elif float(self.kd_density_gate_low) > 0.0:
            raise ValueError(
                "kd_density_gate_high must be > kd_density_gate_low when "
                f"kd_density_gate_low > 0, got low={self.kd_density_gate_low}, "
                f"high={self.kd_density_gate_high}"
            )
        _serde.require_ge("tpu_sync_every_steps", self.tpu_sync_every_steps, 1)
        _serde.require_ge("beat_vocab_loss_weight", self.beat_vocab_loss_weight, 0.0)
        _serde.require_ge(
            "beat_vocab_consistency_weight", self.beat_vocab_consistency_weight, 0.0
        )
        _serde.require_ge(
            "beat_cardinality_loss_weight", self.beat_cardinality_loss_weight, 0.0
        )
        _serde.require_ge(
            "self_cond_masked_loss_weight", self.self_cond_masked_loss_weight, 1.0
        )
        for _sc_name, _sc_val in (
            ("self_cond_phrase_block_prob", self.self_cond_phrase_block_prob),
            ("self_cond_hard_anchor_prob", self.self_cond_hard_anchor_prob),
        ):
            if not math.isfinite(float(_sc_val)):
                raise ValueError(f"{_sc_name} must be finite, got {_sc_val!r}")
            _serde.require_in_range(_sc_name, _sc_val, 0.0, 1.0, inclusive_high=True)
        _serde.require_ge(
            "beat_transition_loss_weight", self.beat_transition_loss_weight, 0.0
        )
        _serde.require_ge("beat_vocab_focal_gamma", self.beat_vocab_focal_gamma, 0.0)
        _serde.require_ge(
            "beat_transition_upweight", self.beat_transition_upweight, 0.0
        )
        _serde.require_ge("beat_repeat_kl_weight", self.beat_repeat_kl_weight, 0.0)
        _serde.require_ge("draft_slot_loss_weight", self.draft_slot_loss_weight, 0.0)
        _serde.require_ge(
            "timing_kernel_dice_weight", self.timing_kernel_dice_weight, 0.0
        )
        _serde.require_ge("timing_emd_loss_weight", self.timing_emd_loss_weight, 0.0)
        _serde.require_ge(
            "timing_peak_sharpness_weight", self.timing_peak_sharpness_weight, 0.0
        )
        _serde.require_ge("asl_gamma_pos", self.asl_gamma_pos, 0.0)
        _serde.require_ge("asl_gamma_neg", self.asl_gamma_neg, 0.0)
        _serde.require_in_range(
            "asl_clip", self.asl_clip, 0.0, 1.0, inclusive_high=False
        )
        _serde.require_ge(
            "subslot_offset_loss_weight", self.subslot_offset_loss_weight, 0.0
        )
        _serde.require_ge(
            "hold_end_slot_pos_weight", self.hold_end_slot_pos_weight, 1.0
        )
        _serde.require_ge(
            "inside_hold_fp_neg_weight", self.inside_hold_fp_neg_weight, 1.0
        )
        _serde.require_ge(
            "hold_event_jump_neg_weight", self.hold_event_jump_neg_weight, 1.0
        )
        _serde.require_ge(
            "hold_event_end_loss_mult", self.hold_event_end_loss_mult, 1.0
        )
        _serde.require_ge(
            "hold_event_end_active_loss_weight",
            self.hold_event_end_active_loss_weight,
            0.0,
        )
        _serde.require_ge(
            "hold_event_end_active_neg_weight",
            self.hold_event_end_active_neg_weight,
            1.0,
        )
        _serde.require_ge("hold_active_loss_weight", self.hold_active_loss_weight, 0.0)
        _serde.require_gt("hold_active_pos_weight", self.hold_active_pos_weight, 0.0)
        _serde.require_ge("jump_event_loss_weight", self.jump_event_loss_weight, 0.0)
        _serde.require_gt("jump_event_pos_weight", self.jump_event_pos_weight, 0.0)
        _serde.require_ge("jump_event_dice_weight", self.jump_event_dice_weight, 0.0)
        _serde.require_ge("timing_local_ce_weight", self.timing_local_ce_weight, 0.0)
        if not math.isfinite(float(self.samebeat_subdiv_kl_weight)):
            raise ValueError(
                "samebeat_subdiv_kl_weight must be finite, got "
                f"{self.samebeat_subdiv_kl_weight!r}"
            )
        _serde.require_ge(
            "samebeat_subdiv_kl_weight", self.samebeat_subdiv_kl_weight, 0.0
        )
        _serde.require_ge(
            "micro_neighbor_neg_weight", self.micro_neighbor_neg_weight, 1.0
        )
        _serde.require_ge(
            "relative_density_loss_weight", self.relative_density_loss_weight, 0.0
        )
        _serde.require_ge("low_density_pos_boost", self.low_density_pos_boost, 0.0)
        self.include_32nd_in_subdiv_dice = bool(self.include_32nd_in_subdiv_dice)
        self.density_subdiv_chart_sampling = bool(self.density_subdiv_chart_sampling)
        _serde.require_in_range(
            "acoustic_balance_power",
            self.acoustic_balance_power,
            0.0,
            1.0,
            inclusive_high=True,
        )
        _serde.require_ge(
            "acoustic_balance_max_ratio", self.acoustic_balance_max_ratio, 1.0
        )
        _serde.require_gt(
            "acoustic_balance_temperature", self.acoustic_balance_temperature, 0.0
        )
        _serde.require_in_range(
            "intro_crop_prob",
            self.intro_crop_prob,
            0.0,
            1.0,
            inclusive_high=True,
        )
        _serde.require_ge("intro_crop_max_beats", self.intro_crop_max_beats, 0)
        _serde.require_in_range(
            "audible_intro_neg_weight",
            self.audible_intro_neg_weight,
            0.0,
            1.0,
            inclusive_high=True,
        )
        _serde.require_ge("audible_intro_max_beats", self.audible_intro_max_beats, 0)
        if not math.isfinite(float(self.audible_intro_rel_db)) or (
            float(self.audible_intro_rel_db) > 0.0
        ):
            raise ValueError(
                "audible_intro_rel_db must be finite and <= 0.0, got "
                f"{self.audible_intro_rel_db!r}"
            )
        for _intro_name, _intro_val in (
            ("intro_drumless_pos_weight", self.intro_drumless_pos_weight),
            ("intro_uncharted_neg_weight", self.intro_uncharted_neg_weight),
        ):
            if not math.isfinite(float(_intro_val)):
                raise ValueError(f"{_intro_name} must be finite, got {_intro_val!r}")
            _serde.require_ge(_intro_name, _intro_val, 1.0)
        if (
            isinstance(self.intro_max_beats, bool)
            or not isinstance(self.intro_max_beats, int)
            or self.intro_max_beats < 0
        ):
            raise ValueError(
                "intro_max_beats must be a non-negative int, got "
                f"{self.intro_max_beats!r}"
            )
        if not math.isfinite(float(self.drumless_beat_loss_weight)):
            raise ValueError(
                "drumless_beat_loss_weight must be finite, got "
                f"{self.drumless_beat_loss_weight!r}"
            )
        _serde.require_ge(
            "drumless_beat_loss_weight", self.drumless_beat_loss_weight, 1.0
        )
        if not math.isfinite(float(self.drumless_max_drum_ratio)) or not (
            0.0 < float(self.drumless_max_drum_ratio) <= 1.0
        ):
            raise ValueError(
                "drumless_max_drum_ratio must be in (0.0, 1.0], got "
                f"{self.drumless_max_drum_ratio!r}"
            )
        if not math.isfinite(float(self.drumless_rel_db)) or (
            float(self.drumless_rel_db) > 0.0
        ):
            raise ValueError(
                "drumless_rel_db must be finite and <= 0.0, got "
                f"{self.drumless_rel_db!r}"
            )
        if not math.isfinite(float(self.stems_drum_dropout_prob)):
            raise ValueError(
                "stems_drum_dropout_prob must be finite, got "
                f"{self.stems_drum_dropout_prob!r}"
            )
        _serde.require_in_range(
            "stems_drum_dropout_prob",
            self.stems_drum_dropout_prob,
            0.0,
            1.0,
            inclusive_high=True,
        )
        if not math.isfinite(float(self.song_progress_dropout_prob)):
            raise ValueError(
                "song_progress_dropout_prob must be finite, got "
                f"{self.song_progress_dropout_prob!r}"
            )
        _serde.require_in_range(
            "song_progress_dropout_prob",
            self.song_progress_dropout_prob,
            0.0,
            1.0,
            inclusive_high=True,
        )
        self.eval_neutral_song_progress = bool(self.eval_neutral_song_progress)
        for _c_name, _c_val, _c_hi in (
            (
                "cascade_parent_mask_dropout_prob",
                self.cascade_parent_mask_dropout_prob,
                False,
            ),
            ("cascade_parent_none_prob", self.cascade_parent_none_prob, True),
            ("cascade_parent_fp_noise_prob", self.cascade_parent_fp_noise_prob, False),
            (
                "cascade_parent_soft_jitter_prob",
                self.cascade_parent_soft_jitter_prob,
                True,
            ),
        ):
            if not math.isfinite(float(_c_val)):
                raise ValueError(f"{_c_name} must be finite, got {_c_val!r}")
            _serde.require_in_range(_c_name, _c_val, 0.0, 1.0, inclusive_high=_c_hi)


@dataclasses.dataclass
class ItgptExperimentConfig(_DataclassConfigMixin):
    """Top-level ITGPT placement experiment config.

    Attributes:
        dataset: Data loading and batching.
        model: Transformer widths.
        run: Optimizer and artifact paths.
    """

    dataset: ItgptDatasetConfig
    model: ItgptModelConfig = dataclasses.field(default_factory=ItgptModelConfig)
    run: ItgptRunConfig = dataclasses.field(default_factory=ItgptRunConfig)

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
