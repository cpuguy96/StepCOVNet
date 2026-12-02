"""JSON-serializable experiment configuration for Stage-2 step selection."""

from __future__ import annotations

import dataclasses
import json
import os
import pathlib
from typing import Any

from stepcovnet.selection import constants


@dataclasses.dataclass
class SelectionDatasetConfig:
    """Dataset and feature settings for step selection training and eval.

    Attributes:
        training_index_path: Path to ``training_index_standard.json``.
        data_root: Optional override for the dataset root directory.
        extra_sources: Optional sequence of additional
            ``(training_index_path, data_root)`` pairs merged alongside the
            primary source.
        audio_feature_type: Step audio source (``none``, ``mel``, ``mert``).
        mert_features_dir: Optional directory for cached ``.mert.npy`` files.
        mert_file_suffix: Filename suffix for MERT caches (default ``.mert.npy``).
        audio_radius: Past/future frames around each placed step
            (``2*radius + 1`` frames; ``10`` for ITGPT 21-frame, ``7`` for DDCL).
        context_len: Step sequence window length (``64`` DDC/DDCL, ``500`` ITGPT).
        mirror_augment: Apply 4-way panel mirror augmentation during training.
        mirror_modes: Allowed mirror symmetry IDs during training.
        include_bundles: Optional whitelist of ``normalized_bundle`` slugs.
        exclude_bundles: Optional blacklist of ``normalized_bundle`` slugs.
        exclude_difficulties: Optional blacklist of lowercase chart difficulties
            (e.g. ``("edit",)``).
        exclude_normalized_ids: Optional blacklist of ``normalized_id`` song
            slugs.
        use_beat_phase: Include real-valued beat phase ``beat % 1.0`` feature.
        use_hold_state_input: Include causal 4-panel ``FREE/HOLDING`` input state.
        use_panel_recency_input: Include causal 4-panel normalized
            ``log1p(beats_since_last_active)`` input state.
        use_difficulty_input: Include chart meter and BPM conditioning features.
        use_density_input: Include normalized chart step density aux feature.
        use_mert_accent_input: Include 6 MERT-native norm, 2s contrast, attack,
            and sustain aux features preserved prior to RMS normalization.
        use_motif_input: Include causal phrase-MERT motif retrieval aux features
            (40 dims for ``motif_version=1``, 84 dims for ``motif_version>=2``).
        motif_version: Motif feature schema version (``1``: single-best audio
            match; ``2``: top-``K`` prev-aligned reranking + Klein-4 transform
            + prev-2 alignment + shorter-lag fallback; ``3``: full-``K``
            candidate table for Motif v3 attention and K4 pointer-copy).
        motif_min_lag_beats: Minimum causal lag in beats for motif retrieval.
        motif_min_sim: Minimum phrase cosine similarity to accept a motif match.
        motif_top_k: Candidate pool size ``K`` for Motif v2/v3 (defaults to
            ``5`` for v1/v2 and ``8`` for v3 when omitted).
        motif_fallback_min_lag_beats: Shorter causal lag floor (e.g. ``2.0``
            beats) queried by Motif v2/v3 only when a step has no match at
            ``motif_min_lag_beats`` (``0.0`` disables fallback).
        motif_dropout_prob: Training-only probability of zeroing the motif aux
            slice per example to prevent over-reliance during free-run decoding.
        use_motif_v3_prev_cont: Append top-2 causal sequential continuation
            candidates (``j_{t-1} + 1`` Klein-4 aligned by step ``t-1``'s
            ``m_star``) to Motif v3 candidate tensors.
        use_motif_v3_rhythm_context: Append 4 causal Klein-4 copy-trap gating
            cues (``p12_same_m``, ``p123_same_m``, ``consec_du_match``,
            ``same_bar_phase``) per Motif v3 candidate (``55 -> 59`` dims).
        use_foot_stance_input: Include 15-dim causal 2-foot stance aux features
            (``last_foot``, ``foot_L_panel``, ``foot_R_panel``, ``crossed``,
            ``consec_DU_count``, ``steps_since_jump``, ``steps_since_hold_end``).
        use_sustain_to_next_input: Include 6-dim causal-safe sustain-to-next-step
            MERT and multi-horizon future rhythm features (``mert_cos_mid``,
            ``norm_ratio_mid``, ``dt_next[t..t+2]``, ``is_fast_into_gap``).
        use_future_rhythm_lookahead: Include 8-dim non-autoregressive onset
            rhythm lookahead features (``dt_next_3/4``, ``max/min_dt_ahead_4``,
            ``stream_len_ahead/behind_8``, ``exiting/entering_fast_gap``).
        ddcl_audio_steps: Past and future step counts for DDCL ConvLSTM branches.
        ddcl_steps_per_chart: Target steps drawn per sampled chart in
            ``sample_ddcl_batch`` (default ``1`` preserves legacy single-step
            draws; ``> 1`` groups steps per chart for 4-8x faster batching).
        ddcl_target_steps: Trailing causal target steps supervised per sampled
            DDCL history sequence (default ``1`` preserves legacy single-target
            supervision; ``K > 1`` shares step_lstm/BiAudio/CausalMemory across
            ``K`` trailing steps for 5-8x DDCL training speedup).
        max_train_songs: Cap unique training songs (``-1`` keeps all).
        max_val_songs: Cap unique validation songs (``-1`` keeps all).
        batch_size: Mini-batch size (windows per batch for DDC/ITGPT, target
            steps per batch for DDCL).
        lazy_audio_cache_size: Max songs cached in host RAM for audio gathering.
        audio_cache_dtype: Host RAM dtype for cached song audio (``float16`` or
            ``float32``).
    """

    training_index_path: str
    data_root: str = ""
    extra_sources: tuple[tuple[str, str], ...] = ()
    audio_feature_type: str = constants.AUDIO_TYPE_NONE
    mert_features_dir: str = ""
    mert_file_suffix: str = ".mert.npy"
    audio_radius: int = constants.ITGPT_AUDIO_RADIUS
    context_len: int = constants.DDC_CONTEXT_LEN
    mirror_augment: bool = True
    mirror_modes: tuple[int, ...] = constants.MIRROR_MODES
    include_bundles: tuple[str, ...] = ()
    exclude_bundles: tuple[str, ...] = ()
    exclude_difficulties: tuple[str, ...] = ()
    exclude_normalized_ids: tuple[str, ...] = ()
    use_beat_phase: bool = True
    use_hold_state_input: bool = False
    use_panel_recency_input: bool = False
    use_difficulty_input: bool = False
    use_density_input: bool = False
    use_mert_accent_input: bool = False
    use_motif_input: bool = False
    motif_version: int = 1
    motif_min_lag_beats: float = 4.0
    motif_min_sim: float = 0.75
    motif_top_k: int | None = None
    motif_fallback_min_lag_beats: float = 2.0
    motif_dropout_prob: float = 0.0
    use_motif_v3_prev_cont: bool = False
    use_motif_v3_rhythm_context: bool = False
    use_foot_stance_input: bool = False
    use_sustain_to_next_input: bool = False
    use_future_rhythm_lookahead: bool = False
    ddcl_audio_steps: int = constants.DDCL_AUDIO_STEPS
    ddcl_steps_per_chart: int = 1
    ddcl_target_steps: int = 1
    max_train_songs: int = -1
    max_val_songs: int = -1
    batch_size: int = 64
    lazy_audio_cache_size: int = 128
    audio_cache_dtype: str = "float16"

    def __post_init__(self) -> None:
        coerced_sources: list[tuple[str, str]] = []
        for item in self.extra_sources:
            if isinstance(item, str) or len(item) != 2:
                raise ValueError(
                    "each extra_sources item must be a (training_index_path, "
                    f"data_root) pair, got {item!r}"
                )
            idx_p, root_p = str(item[0]).strip(), str(item[1]).strip()
            if not idx_p or not root_p:
                raise ValueError(
                    "extra_sources pairs must contain two non-empty strings, "
                    f"got {item!r}"
                )
            coerced_sources.append((idx_p, root_p))
        self.extra_sources = tuple(coerced_sources)
        self.audio_feature_type = str(self.audio_feature_type).strip().lower()
        if self.audio_feature_type not in constants.VALID_AUDIO_TYPES:
            raise ValueError(
                f"audio_feature_type must be in {constants.VALID_AUDIO_TYPES}, "
                f"got {self.audio_feature_type!r}"
            )
        self.audio_radius = int(self.audio_radius)
        if self.audio_radius < 0:
            raise ValueError(f"audio_radius must be >= 0, got {self.audio_radius}")
        self.context_len = int(self.context_len)
        if self.context_len < 1:
            raise ValueError(f"context_len must be >= 1, got {self.context_len}")
        self.mirror_modes = tuple(int(m) for m in self.mirror_modes)
        if not self.mirror_modes or any(
            m not in constants.MIRROR_MODES for m in self.mirror_modes
        ):
            raise ValueError(
                f"mirror_modes must be non-empty subset of {constants.MIRROR_MODES}, "
                f"got {self.mirror_modes!r}"
            )
        self.include_bundles = tuple(
            str(b).strip() for b in self.include_bundles if str(b).strip()
        )
        self.exclude_bundles = tuple(
            str(b).strip() for b in self.exclude_bundles if str(b).strip()
        )
        self.exclude_difficulties = tuple(
            str(d).strip().lower() for d in self.exclude_difficulties if str(d).strip()
        )
        self.exclude_normalized_ids = tuple(
            str(i).strip() for i in self.exclude_normalized_ids if str(i).strip()
        )
        self.ddcl_audio_steps = int(self.ddcl_audio_steps)
        if self.ddcl_audio_steps < 1:
            raise ValueError(
                f"ddcl_audio_steps must be >= 1, got {self.ddcl_audio_steps}"
            )
        self.ddcl_steps_per_chart = int(self.ddcl_steps_per_chart)
        if self.ddcl_steps_per_chart < 1:
            raise ValueError(
                f"ddcl_steps_per_chart must be >= 1, got {self.ddcl_steps_per_chart}"
            )
        self.ddcl_target_steps = int(self.ddcl_target_steps)
        if self.ddcl_target_steps < 1:
            raise ValueError(
                f"ddcl_target_steps must be >= 1, got {self.ddcl_target_steps}"
            )
        self.batch_size = int(self.batch_size)
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        self.audio_cache_dtype = str(self.audio_cache_dtype).strip().lower()
        if self.audio_cache_dtype not in ("float16", "float32"):
            raise ValueError(
                f"audio_cache_dtype must be 'float16' or 'float32', "
                f"got {self.audio_cache_dtype!r}"
            )
        self.motif_version = int(self.motif_version)
        if self.motif_version not in constants.VALID_MOTIF_VERSIONS:
            raise ValueError(
                f"motif_version must be in {constants.VALID_MOTIF_VERSIONS}, "
                f"got {self.motif_version}"
            )
        self.motif_min_lag_beats = float(self.motif_min_lag_beats)
        if self.motif_min_lag_beats <= 0.0:
            raise ValueError(
                f"motif_min_lag_beats must be > 0, got {self.motif_min_lag_beats}"
            )
        self.motif_min_sim = float(self.motif_min_sim)
        if not 0.0 <= self.motif_min_sim < 1.0:
            raise ValueError(
                f"motif_min_sim must be in [0, 1), got {self.motif_min_sim}"
            )
        if self.motif_top_k is None:
            self.motif_top_k = (
                constants.DEFAULT_MOTIF_V3_TOP_K
                if self.motif_version >= 3
                else constants.DEFAULT_MOTIF_TOP_K
            )
        else:
            self.motif_top_k = int(self.motif_top_k)
        if self.motif_top_k < 1:
            raise ValueError(f"motif_top_k must be >= 1, got {self.motif_top_k}")
        self.motif_fallback_min_lag_beats = float(self.motif_fallback_min_lag_beats)
        if self.motif_fallback_min_lag_beats < 0.0:
            raise ValueError(
                "motif_fallback_min_lag_beats must be >= 0, "
                f"got {self.motif_fallback_min_lag_beats}"
            )
        self.motif_dropout_prob = float(self.motif_dropout_prob)
        if not 0.0 <= self.motif_dropout_prob <= 1.0:
            raise ValueError(
                f"motif_dropout_prob must be in [0, 1], got {self.motif_dropout_prob}"
            )

    @property
    def motif_feature_dim(self) -> int:
        """Return active motif feature width for ``motif_version``."""
        return (
            constants.MOTIF_V2_FEATURE_DIM
            if self.motif_version >= 2
            else constants.MOTIF_FEATURE_DIM
        )

    @property
    def active_motif_top_k(self) -> int:
        """Return candidate count ``K`` used when building ``CausalMotifIndex``."""
        k = (
            constants.DEFAULT_MOTIF_V3_TOP_K
            if (self.motif_top_k is None and self.motif_version >= 3)
            else int(self.motif_top_k or constants.DEFAULT_MOTIF_TOP_K)
        )
        return k if self.motif_version >= 2 else 1

    @property
    def active_motif_fallback_min_lag_beats(self) -> float | None:
        """Return optional half-bar fallback lag floor for ``CausalMotifIndex``."""
        if self.motif_version >= 2 and self.motif_fallback_min_lag_beats > 0.0:
            return self.motif_fallback_min_lag_beats
        return None

    @property
    def aux_dim(self) -> int:
        """Return per-step auxiliary scalar feature dimension."""
        dim = 2  # delta_beat_prev, delta_beat_next
        if self.use_beat_phase:
            dim += 1
        if self.use_hold_state_input:
            dim += constants.N_PANELS
        if self.use_panel_recency_input:
            dim += constants.N_PANELS
        if self.use_difficulty_input:
            dim += 2  # normalized meter, normalized bpm
        if self.use_density_input:
            dim += 1  # normalized chart step density
        if self.use_mert_accent_input:
            dim += constants.MERT_ACCENT_DIM
        if self.use_motif_input:
            dim += self.motif_feature_dim
        if self.use_foot_stance_input:
            dim += constants.FOOT_STANCE_DIM
        if self.use_sustain_to_next_input:
            dim += constants.SUSTAIN_TO_NEXT_DIM
        if self.use_future_rhythm_lookahead:
            dim += constants.FUTURE_RHYTHM_LOOKAHEAD_DIM
        return dim

    @property
    def hold_state_slice(self) -> tuple[int, int] | None:
        """Column slice ``(start, end)`` of causal hold-state aux features, or ``None``."""
        if not self.use_hold_state_input:
            return None
        offset = 2 + (1 if self.use_beat_phase else 0)
        return (offset, offset + constants.N_PANELS)

    @property
    def panel_recency_slice(self) -> tuple[int, int] | None:
        """Column slice ``(start, end)`` of causal panel-recency aux features, or ``None``."""
        if not self.use_panel_recency_input:
            return None
        offset = 2 + (1 if self.use_beat_phase else 0)
        if self.use_hold_state_input:
            offset += constants.N_PANELS
        return (offset, offset + constants.N_PANELS)

    @property
    def mert_accent_slice(self) -> tuple[int, int] | None:
        """Column slice ``(start, end)`` of MERT accent aux features, or ``None``."""
        if not self.use_mert_accent_input:
            return None
        offset = 2 + (1 if self.use_beat_phase else 0)
        if self.use_hold_state_input:
            offset += constants.N_PANELS
        if self.use_panel_recency_input:
            offset += constants.N_PANELS
        if self.use_difficulty_input:
            offset += 2
        if self.use_density_input:
            offset += 1
        return (offset, offset + constants.MERT_ACCENT_DIM)

    @property
    def motif_slice(self) -> tuple[int, int] | None:
        """Column slice ``(start, end)`` of causal motif aux features, or ``None``."""
        if not self.use_motif_input:
            return None
        offset = 2 + (1 if self.use_beat_phase else 0)
        if self.use_hold_state_input:
            offset += constants.N_PANELS
        if self.use_panel_recency_input:
            offset += constants.N_PANELS
        if self.use_difficulty_input:
            offset += 2
        if self.use_density_input:
            offset += 1
        if self.use_mert_accent_input:
            offset += constants.MERT_ACCENT_DIM
        return (offset, offset + self.motif_feature_dim)

    @property
    def foot_stance_slice(self) -> tuple[int, int] | None:
        """Column slice ``(start, end)`` of causal 2-foot stance aux features, or ``None``."""
        if not self.use_foot_stance_input:
            return None
        offset = 2 + (1 if self.use_beat_phase else 0)
        if self.use_hold_state_input:
            offset += constants.N_PANELS
        if self.use_panel_recency_input:
            offset += constants.N_PANELS
        if self.use_difficulty_input:
            offset += 2
        if self.use_density_input:
            offset += 1
        if self.use_mert_accent_input:
            offset += constants.MERT_ACCENT_DIM
        if self.use_motif_input:
            offset += self.motif_feature_dim
        return (offset, offset + constants.FOOT_STANCE_DIM)

    @property
    def sustain_to_next_slice(self) -> tuple[int, int] | None:
        """Column slice ``(start, end)`` of sustain-to-next-step aux features, or ``None``."""
        if not self.use_sustain_to_next_input:
            return None
        offset = 2 + (1 if self.use_beat_phase else 0)
        if self.use_hold_state_input:
            offset += constants.N_PANELS
        if self.use_panel_recency_input:
            offset += constants.N_PANELS
        if self.use_difficulty_input:
            offset += 2
        if self.use_density_input:
            offset += 1
        if self.use_mert_accent_input:
            offset += constants.MERT_ACCENT_DIM
        if self.use_motif_input:
            offset += self.motif_feature_dim
        if self.use_foot_stance_input:
            offset += constants.FOOT_STANCE_DIM
        return (offset, offset + constants.SUSTAIN_TO_NEXT_DIM)

    @property
    def future_rhythm_lookahead_slice(self) -> tuple[int, int] | None:
        """Column slice ``(start, end)`` of onset-only future rhythm lookahead, or ``None``."""
        if not self.use_future_rhythm_lookahead:
            return None
        offset = 2 + (1 if self.use_beat_phase else 0)
        if self.use_hold_state_input:
            offset += constants.N_PANELS
        if self.use_panel_recency_input:
            offset += constants.N_PANELS
        if self.use_difficulty_input:
            offset += 2
        if self.use_density_input:
            offset += 1
        if self.use_mert_accent_input:
            offset += constants.MERT_ACCENT_DIM
        if self.use_motif_input:
            offset += self.motif_feature_dim
        if self.use_foot_stance_input:
            offset += constants.FOOT_STANCE_DIM
        if self.use_sustain_to_next_input:
            offset += constants.SUSTAIN_TO_NEXT_DIM
        return (offset, offset + constants.FUTURE_RHYTHM_LOOKAHEAD_DIM)

    @property
    def audio_aux_indices(self) -> tuple[int, ...]:
        """Non-autoregressive aux column indices safe for bidirectional audio encoding."""
        excluded: set[int] = set()
        for sl in (
            self.hold_state_slice,
            self.panel_recency_slice,
            self.motif_slice,
            self.foot_stance_slice,
        ):
            if sl is not None:
                excluded.update(range(sl[0], sl[1]))
        return tuple(i for i in range(self.aux_dim) if i not in excluded)

    def as_dict(self) -> dict[str, Any]:
        """Serialize dataset settings to a JSON-compatible dict.

        Returns:
            Serialized dataset configuration mapping.
        """
        data = dataclasses.asdict(self)
        data["extra_sources"] = [list(pair) for pair in self.extra_sources]
        data["mirror_modes"] = list(self.mirror_modes)
        data["include_bundles"] = list(self.include_bundles)
        data["exclude_bundles"] = list(self.exclude_bundles)
        data["exclude_difficulties"] = list(self.exclude_difficulties)
        data["exclude_normalized_ids"] = list(self.exclude_normalized_ids)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SelectionDatasetConfig:
        """Deserialize dataset settings from a dictionary.

        Args:
            data: Raw configuration dictionary.

        Returns:
            Validated :class:`SelectionDatasetConfig`.

        Raises:
            ValueError: If ``extra_sources`` contains a malformed pair or an
                invalid config field value is provided.
        """
        payload = dict(data)
        if "extra_sources" in payload:
            coerced_sources: list[tuple[str, str]] = []
            for item in payload["extra_sources"]:
                if isinstance(item, str) or len(item) != 2:
                    raise ValueError(
                        "each extra_sources item must be a (training_index_path, "
                        f"data_root) pair, got {item!r}"
                    )
                coerced_sources.append((str(item[0]), str(item[1])))
            payload["extra_sources"] = tuple(coerced_sources)
        if "mirror_modes" in payload:
            payload["mirror_modes"] = tuple(int(m) for m in payload["mirror_modes"])
        if "include_bundles" in payload:
            payload["include_bundles"] = tuple(
                str(b) for b in payload["include_bundles"]
            )
        if "exclude_bundles" in payload:
            payload["exclude_bundles"] = tuple(
                str(b) for b in payload["exclude_bundles"]
            )
        if "exclude_difficulties" in payload:
            payload["exclude_difficulties"] = tuple(
                str(d) for d in payload["exclude_difficulties"]
            )
        if "exclude_normalized_ids" in payload:
            payload["exclude_normalized_ids"] = tuple(
                str(i) for i in payload["exclude_normalized_ids"]
            )
        return cls(**payload)


@dataclasses.dataclass
class SelectionModelConfig:
    """Architecture hyperparameters for DDC, DDCL, and ITGPT step selection.

    Attributes:
        model_type: Backbone family (``ddc_lstm``, ``ddcl_convlstm``,
            ``itgpt_transformer``, ``gla_hybrid``, ``k4_gla``, ``k4_itgpt``,
            ``k4_ddcl``).
        lstm_units: LSTM hidden size for DDC (``128``) and DDCL (``256``).
        lstm_layers: Number of stacked LSTM layers (paper: ``2``).
        dropout_rate: Primary dropout rate (DDC: ``0.5``, ITGPT: ``0.1``).
        use_bag_of_arrows: Use 17-dim DDC bag-of-arrows input instead of a
            learned token embedding for LSTM models.
        use_ddc_aux_head_skip: Project per-step causal ``aux`` through a direct
            residual MLP into DDC's LSTM output before the classification head
            so motif, accent, and hold-state cues bypass LSTM bottlenecking
            (default ``False``).
        ddc_aux_head_skip_dim: Hidden width of the DDC aux-head skip
            projection (default ``128``).
        convlstm_filters: Two-layer ConvLSTM filter counts for DDCL (``8, 16``).
        fc_dims: Post-concatenation MLP hidden dims for DDCL (``512, 256``).
        fc_dropout: Dropout after each DDCL FC layer (``0.5``).
        lstm_dropout: Dropout after DDCL LSTM layers (``0.2``).
        use_cnn_audio: Replace DDCL ConvLSTM branches with center-step CNN
            (recreates the ``DDC + CNN`` ablation from DDCL Table 2).
        use_ddcl_future_rhythm: Fuse future placement-known rhythm scalars
            (``delta_beat_prev``, ``delta_beat_next``, ``beat_phase``) over
            ``ddcl_audio_steps`` future steps in DDCL.
        use_ddcl_target_aux_skip: Project target-step ``aux[:, -1, :]`` through
            a direct residual linear branch into DDCL's fusion MLP so motif,
            accent, and hold-state cues bypass the LSTM bottleneck.
        ddcl_target_aux_skip_dim: Hidden width of the DDCL target-aux skip
            projection (default ``64``).
        d_model: Transformer width for ITGPT (``256``).
        n_heads: Attention head count for ITGPT (``8``).
        n_audio_layers: Self-attention layers over per-step encoded audio (``2``).
        n_pre_cross_layers: Causal self-attention layers before cross-attn (``6``).
        n_cross_layers: Step-to-audio cross-attention layers (``2``).
        n_post_cross_layers: Causal self-attention layers after cross-attn (``6``).
        cnn_hidden: Base CNN channels for ITGPT log-mel encoder (``32``; final
            conv produces ``4 * cnn_hidden = d_model // 2``).
        use_rvq: Enable 4-codebook SoundStream-style RVQ in ITGPT audio encoder.
        rvq_num_quantizers: Number of residual codebooks (ITGPT: ``4``).
        rvq_codebook_size: Entries per codebook (``256``).
        rvq_commitment_weight: Commitment loss weight (``0.25``).
        use_small_audio_encoder: Use ``ITGPTs`` convolutional downsampler
            instead of RVQ + local Transformer encoder.
        use_mert_attack_sustain: Use pre/post onset attack-sustain mean pool
            for ITGPT MERT audio inputs instead of conv + attention pooling.
        use_abs_pos: Add learned absolute ``step_pos`` / ``audio_pos``
            embeddings in ITGPT (set ``False`` for strict T5 relative-bias
            translation invariance).
        use_aligned_audio_fusion: Inject step-aligned ``audio_ctx[t]`` directly
            into decoder state ``h[t]`` and add T5 relative position bias to
            cross-attention blocks (StepCOVNet upgrade; default ``False`` for
            paper-faithful ITGPT).
        use_factored_step_input: Add 17-dim 4-panel bag-of-arrows projection
            onto ITGPT step token embeddings and carry ``step_aux`` FiLM into
            post-cross layers (StepCOVNet upgrade; default ``False``).
        use_itgpt_aux_head_skip: Project causal decoder ``step_aux`` through a
            direct residual MLP into ITGPT's final ``d_model`` representation
            before the classification heads so motif, accent, and hold-state
            cues bypass deep-layer attenuation (default ``False``).
        itgpt_aux_head_skip_dim: Hidden width of the ITGPT aux-head skip
            projection (default ``128``).
        audio_dropout: Extra dropout applied to audio encoder inputs and aligned
            audio fusion (``0.0`` falls back to ``dropout_rate``).
        prophetnet_horizons: Number of multi-step prediction heads during
            training (ITGPT: ``4``; ``1`` disables ProphetNet curriculum).
        history_dropout_max: Maximum fraction of step history blanked during
            training (ITGPT: ``0.2``).
        history_dropout_warmup_steps: Optimizer steps to linearly ramp step
            history dropout from ``0`` to ``history_dropout_max``.
        mert_dim: Feature width for MERT audio embeddings (default
            ``constants.MERT_DIM`` = ``1024``).
        ddcl_mert_hidden_dim: Hidden width for each DDCL MERT bidirectional
            LSTM branch (default ``256``).
        use_motif_v3_attention: Enable learned multi-candidate cross-attention
            over all ``K`` causal Motif v3 candidates (default ``False``).
        use_motif_v3_pointer_copy: Enable causal Klein-4 pointer-generator copy
            logit gate from Motif v3 candidates directly into 256-class logits
            (default ``False``).
        motif_v3_dim: Hidden projection width inside the Motif v3 candidate
            cross-attention and pointer-copy head (default ``64``).
        use_biaudio_encoder: Enable 2-layer bidirectional Transformer encoder
            over non-autoregressive ``audio_aux_indices`` (strictly excluding
            arrow/hold/foot/motif labels) fused causally into decoder steps
            (default ``False``).
        biaudio_layers: Layer count for the optional bidirectional audio-rhythm
            step encoder (default ``2``).
        biaudio_dim: Optional hidden width for the DDC bidirectional
            audio-rhythm step encoder (``0`` preserves legacy ``lstm_units``,
            default ``0``).
        use_ddc_step_mert: Project pre-pooled ``(2, D)`` pre/post onset MERT
            step features into :class:`DdcSelectionModel` LSTM input and
            optional BiAudio context (default ``False``).
        ddc_step_mert_dim: Hidden projection width for ``use_ddc_step_mert``
            (default ``128``).
        ddc_step_mert_bottleneck_dim: Optional compact bottleneck width
            (``> 0``) for ``use_ddc_step_mert`` using ``Linear(2*D -> B) +
            LayerNorm(B) + GELU + Dropout`` directly into LSTM/BiAudio; ``0``
            preserves the legacy projection (default ``0``).
        ddc_step_mert_dropout: Dropout applied to projected step MERT features
            in :class:`DdcSelectionModel` (default ``0.3``).
        use_causal_song_memory: Enable end-to-end learned causal song
            memory attention + Klein-4 equivariant pointer-copy logit bias for
            ``ddc``, ``ddcl``, ``itgpt``, ``gla_hybrid``, ``k4_gla``, and
            ``k4_itgpt`` models (default ``False``).
        causal_song_memory_dim: Hidden width inside
            :class:`FullSongCausalMemoryHead` (default ``64``).
        mtp_horizons: Number of auxiliary multi-token prediction heads
            (``t+1 .. t+K``) added to ``ddc`` and ``ddcl`` models during
            training (default ``0`` disables MTP heads).
        use_k4_equivariant_head: Replace dense ``Linear(d, 256)`` output heads
            with orbit-shared :class:`K4EquivariantHead` (default ``False``).
        n_layers: Number of causal decoder layers for ``gla_hybrid`` and
            ``k4_gla`` (default ``9``).
        gla_chunk_size: Intra-chunk matmul size for ``gla_hybrid`` and
            ``k4_gla`` ``ChunkedGatedLinearAttention`` (default ``16``).
        gla_local_window: Sliding-window causal self-attention radius for
            ``gla_hybrid`` and ``k4_gla`` local attention blocks (default
            ``32``).
        gla_local_every: Interval between local attention layers in the
            ``gla_hybrid`` and ``k4_gla`` stack (default ``3`` -> 2:1
            GLA/LocalAttn).
        k4_gla_cross_every: Optional interval between shared-audio K4
            cross-attention sublayers interleaved into ``k4_gla`` (default
            ``0`` disables cross-attention for backward compatibility).
        ddcl_attn_layers: Number of causal RoPE self-attention + K4 cross-stream
            mixing blocks applied after ``step_lstm`` in ``k4_ddcl`` (default
            ``0`` disables for backward compatibility).
        ddcl_attn_heads: Attention head count per K4 stream inside
            ``ddcl_attn_layers`` blocks (default ``8``).
    """

    model_type: str = constants.MODEL_TYPE_DDC
    lstm_units: int = 128
    lstm_layers: int = 2
    dropout_rate: float = 0.5
    use_bag_of_arrows: bool = True
    use_ddc_aux_head_skip: bool = False
    ddc_aux_head_skip_dim: int = 128
    convlstm_filters: tuple[int, int] = (8, 16)
    fc_dims: tuple[int, int] = (512, 256)
    fc_dropout: float = 0.5
    lstm_dropout: float = 0.2
    use_cnn_audio: bool = False
    use_ddcl_future_rhythm: bool = False
    use_ddcl_target_aux_skip: bool = False
    ddcl_target_aux_skip_dim: int = 64
    d_model: int = 256
    n_heads: int = 8
    n_audio_layers: int = 2
    n_pre_cross_layers: int = 6
    n_cross_layers: int = 2
    n_post_cross_layers: int = 6
    cnn_hidden: int = 32
    use_rvq: bool = True
    rvq_num_quantizers: int = 4
    rvq_codebook_size: int = 256
    rvq_commitment_weight: float = 0.25
    use_small_audio_encoder: bool = False
    use_mert_attack_sustain: bool = False
    use_abs_pos: bool = True
    use_aligned_audio_fusion: bool = False
    use_factored_step_input: bool = False
    use_itgpt_aux_head_skip: bool = False
    itgpt_aux_head_skip_dim: int = 128
    audio_dropout: float = 0.0
    prophetnet_horizons: int = constants.ITGPT_PROPHETNET_HORIZONS
    history_dropout_max: float = 0.2
    history_dropout_warmup_steps: int = 2000
    mert_dim: int = constants.MERT_DIM
    ddcl_mert_hidden_dim: int = 256
    use_motif_v3_attention: bool = False
    use_motif_v3_pointer_copy: bool = False
    motif_v3_dim: int = 64
    use_biaudio_encoder: bool = False
    biaudio_layers: int = 2
    biaudio_dim: int = 0
    use_ddc_step_mert: bool = False
    ddc_step_mert_dim: int = 128
    ddc_step_mert_bottleneck_dim: int = 0
    ddc_step_mert_dropout: float = 0.3
    use_causal_song_memory: bool = False
    causal_song_memory_dim: int = 64
    mtp_horizons: int = 0
    use_k4_equivariant_head: bool = False
    n_layers: int = 9
    gla_chunk_size: int = 16
    gla_local_window: int = 32
    gla_local_every: int = 3
    k4_gla_cross_every: int = 0
    ddcl_attn_layers: int = 0
    ddcl_attn_heads: int = 8

    def __post_init__(self) -> None:
        self.model_type = str(self.model_type).strip().lower()
        if self.model_type not in constants.VALID_MODEL_TYPES:
            raise ValueError(
                f"model_type must be in {constants.VALID_MODEL_TYPES}, "
                f"got {self.model_type!r}"
            )
        self.convlstm_filters = (
            int(self.convlstm_filters[0]),
            int(self.convlstm_filters[1]),
        )
        self.fc_dims = (int(self.fc_dims[0]), int(self.fc_dims[1]))
        self.ddc_aux_head_skip_dim = int(self.ddc_aux_head_skip_dim)
        if self.ddc_aux_head_skip_dim < 1:
            raise ValueError(
                f"ddc_aux_head_skip_dim must be >= 1, got {self.ddc_aux_head_skip_dim}"
            )
        self.ddcl_target_aux_skip_dim = int(self.ddcl_target_aux_skip_dim)
        if self.ddcl_target_aux_skip_dim < 1:
            raise ValueError(
                "ddcl_target_aux_skip_dim must be >= 1, "
                f"got {self.ddcl_target_aux_skip_dim}"
            )
        self.itgpt_aux_head_skip_dim = int(self.itgpt_aux_head_skip_dim)
        if self.itgpt_aux_head_skip_dim < 1:
            raise ValueError(
                "itgpt_aux_head_skip_dim must be >= 1, "
                f"got {self.itgpt_aux_head_skip_dim}"
            )
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.prophetnet_horizons < 1:
            raise ValueError(
                f"prophetnet_horizons must be >= 1, got {self.prophetnet_horizons}"
            )
        if not 0.0 <= self.history_dropout_max < 1.0:
            raise ValueError(
                f"history_dropout_max must be in [0, 1), got {self.history_dropout_max}"
            )
        if self.mert_dim < 1:
            raise ValueError(f"mert_dim must be >= 1, got {self.mert_dim}")
        if self.ddcl_mert_hidden_dim < 1:
            raise ValueError(
                f"ddcl_mert_hidden_dim must be >= 1, got {self.ddcl_mert_hidden_dim}"
            )
        self.motif_v3_dim = int(self.motif_v3_dim)
        if self.motif_v3_dim < 1:
            raise ValueError(f"motif_v3_dim must be >= 1, got {self.motif_v3_dim}")
        self.biaudio_layers = int(self.biaudio_layers)
        if self.biaudio_layers < 1:
            raise ValueError(f"biaudio_layers must be >= 1, got {self.biaudio_layers}")
        self.biaudio_dim = int(self.biaudio_dim)
        if self.biaudio_dim < 0:
            raise ValueError(f"biaudio_dim must be >= 0, got {self.biaudio_dim}")
        self.use_ddc_step_mert = bool(self.use_ddc_step_mert)
        self.ddc_step_mert_dim = int(self.ddc_step_mert_dim)
        if self.ddc_step_mert_dim < 1:
            raise ValueError(
                f"ddc_step_mert_dim must be >= 1, got {self.ddc_step_mert_dim}"
            )
        self.ddc_step_mert_bottleneck_dim = int(self.ddc_step_mert_bottleneck_dim)
        if self.ddc_step_mert_bottleneck_dim < 0:
            raise ValueError(
                "ddc_step_mert_bottleneck_dim must be >= 0, got "
                f"{self.ddc_step_mert_bottleneck_dim}"
            )
        self.ddc_step_mert_dropout = float(self.ddc_step_mert_dropout)
        if not 0.0 <= self.ddc_step_mert_dropout < 1.0:
            raise ValueError(
                "ddc_step_mert_dropout must be in [0, 1), "
                f"got {self.ddc_step_mert_dropout}"
            )
        self.use_causal_song_memory = bool(self.use_causal_song_memory)
        self.causal_song_memory_dim = int(self.causal_song_memory_dim)
        if self.causal_song_memory_dim < 1:
            raise ValueError(
                f"causal_song_memory_dim must be >= 1, got {self.causal_song_memory_dim}"
            )
        self.mtp_horizons = int(self.mtp_horizons)
        if self.mtp_horizons < 0:
            raise ValueError(f"mtp_horizons must be >= 0, got {self.mtp_horizons}")
        self.use_k4_equivariant_head = bool(self.use_k4_equivariant_head)
        self.n_layers = int(self.n_layers)
        if self.n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {self.n_layers}")
        self.gla_chunk_size = int(self.gla_chunk_size)
        if self.gla_chunk_size < 1:
            raise ValueError(f"gla_chunk_size must be >= 1, got {self.gla_chunk_size}")
        self.gla_local_window = int(self.gla_local_window)
        if self.gla_local_window < 1:
            raise ValueError(
                f"gla_local_window must be >= 1, got {self.gla_local_window}"
            )
        self.gla_local_every = int(self.gla_local_every)
        if self.gla_local_every < 1:
            raise ValueError(
                f"gla_local_every must be >= 1, got {self.gla_local_every}"
            )
        self.k4_gla_cross_every = int(self.k4_gla_cross_every)
        if self.k4_gla_cross_every < 0:
            raise ValueError(
                f"k4_gla_cross_every must be >= 0, got {self.k4_gla_cross_every}"
            )
        self.ddcl_attn_layers = int(self.ddcl_attn_layers)
        if self.ddcl_attn_layers < 0:
            raise ValueError(
                f"ddcl_attn_layers must be >= 0, got {self.ddcl_attn_layers}"
            )
        self.ddcl_attn_heads = int(self.ddcl_attn_heads)
        if self.ddcl_attn_heads < 1:
            raise ValueError(
                f"ddcl_attn_heads must be >= 1, got {self.ddcl_attn_heads}"
            )
        if self.model_type in (
            constants.MODEL_TYPE_K4_GLA,
            constants.MODEL_TYPE_K4_ITGPT,
        ) and (int(self.d_model) < 16 or int(self.d_model) % 4 != 0):
            raise ValueError(
                f"d_model must be >= 16 and divisible by 4 for model_type={self.model_type!r}, "
                f"got {self.d_model}"
            )
        if self.model_type == constants.MODEL_TYPE_K4_DDCL:
            if int(self.lstm_units) < 16 or int(self.lstm_units) % 4 != 0:
                raise ValueError(
                    "lstm_units must be >= 16 and divisible by 4 for model_type='k4_ddcl', "
                    f"got {self.lstm_units}"
                )
            if (
                self.ddcl_attn_layers > 0
                and (int(self.lstm_units) // 4) % self.ddcl_attn_heads != 0
            ):
                raise ValueError(
                    "(lstm_units // 4) must be divisible by ddcl_attn_heads when "
                    f"ddcl_attn_layers > 0, got lstm_units={self.lstm_units} and "
                    f"ddcl_attn_heads={self.ddcl_attn_heads}"
                )
            if (
                int(self.fc_dims[0]) < 16
                or int(self.fc_dims[0]) % 4 != 0
                or int(self.fc_dims[1]) < 16
                or int(self.fc_dims[1]) % 4 != 0
            ):
                raise ValueError(
                    "fc_dims entries must be >= 16 and divisible by 4 for model_type='k4_ddcl', "
                    f"got {self.fc_dims}"
                )

    def as_dict(self) -> dict[str, Any]:
        """Serialize model settings to a JSON-compatible dict.

        Returns:
            Serialized model configuration mapping.
        """
        data = dataclasses.asdict(self)
        data["convlstm_filters"] = list(self.convlstm_filters)
        data["fc_dims"] = list(self.fc_dims)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SelectionModelConfig:
        """Deserialize model settings from a dictionary.

        Args:
            data: Raw configuration dictionary.

        Returns:
            Validated :class:`SelectionModelConfig`.
        """
        payload = dict(data)
        if "convlstm_filters" in payload:
            vals = payload["convlstm_filters"]
            payload["convlstm_filters"] = (int(vals[0]), int(vals[1]))
        if "fc_dims" in payload:
            vals = payload["fc_dims"]
            payload["fc_dims"] = (int(vals[0]), int(vals[1]))
        return cls(**payload)


@dataclasses.dataclass
class SelectionRunConfig:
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

    def __post_init__(self) -> None:
        self.lr_schedule = str(self.lr_schedule).strip().lower()
        if self.lr_schedule not in constants.VALID_LR_SCHEDULES:
            raise ValueError(
                f"lr_schedule must be in {constants.VALID_LR_SCHEDULES}, "
                f"got {self.lr_schedule!r}"
            )
        if self.epoch < 1:
            raise ValueError(f"epoch must be >= 1, got {self.epoch}")
        if self.steps_per_epoch < 0:
            raise ValueError(
                f"steps_per_epoch must be >= 0, got {self.steps_per_epoch}"
            )
        if not 0.0 <= self.label_smoothing < 1.0:
            raise ValueError(
                f"label_smoothing must be in [0, 1), got {self.label_smoothing}"
            )
        if self.rdrop_kl_weight < 0.0:
            raise ValueError(
                f"rdrop_kl_weight must be >= 0, got {self.rdrop_kl_weight}"
            )
        if self.panel_aux_loss_weight < 0.0:
            raise ValueError(
                f"panel_aux_loss_weight must be >= 0, got {self.panel_aux_loss_weight}"
            )
        if self.note_kind_aux_loss_weight < 0.0:
            raise ValueError(
                "note_kind_aux_loss_weight must be >= 0, got "
                f"{self.note_kind_aux_loss_weight}"
            )
        self.note_kind_class_weights = tuple(
            float(w) for w in self.note_kind_class_weights
        )
        if self.note_kind_class_weights:
            if len(self.note_kind_class_weights) != constants.N_NOTE_KINDS:
                raise ValueError(
                    "note_kind_class_weights must have length "
                    f"{constants.N_NOTE_KINDS}, got "
                    f"{len(self.note_kind_class_weights)}"
                )
            if any(w <= 0.0 for w in self.note_kind_class_weights):
                raise ValueError(
                    "note_kind_class_weights entries must be > 0, got "
                    f"{self.note_kind_class_weights!r}"
                )
        self.kd_teacher_logits_path = str(self.kd_teacher_logits_path).strip()
        self.kd_kl_weight = float(self.kd_kl_weight)
        if self.kd_kl_weight < 0.0:
            raise ValueError(f"kd_kl_weight must be >= 0, got {self.kd_kl_weight}")
        self.kd_temperature = float(self.kd_temperature)
        if self.kd_temperature <= 0.0:
            raise ValueError(f"kd_temperature must be > 0, got {self.kd_temperature}")
        self.mtp_loss_weight = float(self.mtp_loss_weight)
        if self.mtp_loss_weight < 0.0:
            raise ValueError(
                f"mtp_loss_weight must be >= 0, got {self.mtp_loss_weight}"
            )
        self.polyloss_eps = float(self.polyloss_eps)
        if self.polyloss_eps < 0.0:
            raise ValueError(f"polyloss_eps must be >= 0, got {self.polyloss_eps}")
        self.logit_adjust_tau = float(self.logit_adjust_tau)
        if self.logit_adjust_tau < 0.0:
            raise ValueError(
                f"logit_adjust_tau must be >= 0, got {self.logit_adjust_tau}"
            )
        self.ema_decay = float(self.ema_decay)
        if not 0.0 <= self.ema_decay < 1.0:
            raise ValueError(f"ema_decay must be in [0, 1), got {self.ema_decay}")
        self.k4_rdrop = bool(self.k4_rdrop)
        self.fuse_rdrop_batch = bool(self.fuse_rdrop_batch)
        self.eval_ema_from_epoch = int(self.eval_ema_from_epoch)
        if self.eval_ema_from_epoch < 1:
            raise ValueError(
                f"eval_ema_from_epoch must be >= 1, got {self.eval_ema_from_epoch}"
            )
        self.save_resume_every_epochs = int(self.save_resume_every_epochs)
        if self.save_resume_every_epochs < 1:
            raise ValueError(
                "save_resume_every_epochs must be >= 1, got "
                f"{self.save_resume_every_epochs}"
            )
        self.early_stopping_patience = int(self.early_stopping_patience)
        if self.early_stopping_patience < 0:
            raise ValueError(
                "early_stopping_patience must be >= 0, got "
                f"{self.early_stopping_patience}"
            )
        self.early_stopping_min_epochs = int(self.early_stopping_min_epochs)
        if self.early_stopping_min_epochs < 0:
            raise ValueError(
                "early_stopping_min_epochs must be >= 0, got "
                f"{self.early_stopping_min_epochs}"
            )
        if self.eval_precision is not None:
            norm_prec = str(self.eval_precision).strip().lower()
            if not norm_prec:
                self.eval_precision = None
            elif norm_prec not in ("fp32", "bf16", "fp16", "auto"):
                raise ValueError(
                    "eval_precision must be None or one of "
                    f"('fp32', 'bf16', 'fp16', 'auto'), got {self.eval_precision!r}"
                )
            else:
                self.eval_precision = norm_prec
        self.tpu_sync_every_steps = int(self.tpu_sync_every_steps)
        if self.tpu_sync_every_steps < 1:
            raise ValueError(
                f"tpu_sync_every_steps must be >= 1, got {self.tpu_sync_every_steps}"
            )
        self.tpu_compile_step_tail = bool(self.tpu_compile_step_tail)
        self.compile_model = bool(self.compile_model)
        if self.compile_mode is not None:
            norm_cm = str(self.compile_mode).strip().lower()
            if not norm_cm:
                self.compile_mode = None
            elif norm_cm not in (
                "default",
                "reduce-overhead",
                "max-autotune",
                "max-autotune-no-cudagraphs",
            ):
                raise ValueError(
                    "compile_mode must be None or one of "
                    "('default', 'reduce-overhead', 'max-autotune', "
                    "'max-autotune-no-cudagraphs'), "
                    f"got {self.compile_mode!r}"
                )
            else:
                self.compile_mode = norm_cm

    def as_dict(self) -> dict[str, Any]:
        """Serialize run settings to a JSON-compatible dict.

        Returns:
            Serialized run configuration mapping.
        """
        data = dataclasses.asdict(self)
        data["note_kind_class_weights"] = list(self.note_kind_class_weights)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SelectionRunConfig:
        """Deserialize run settings from a dictionary.

        Args:
            data: Raw configuration dictionary.

        Returns:
            Validated :class:`SelectionRunConfig`.
        """
        payload = dict(data)
        if "note_kind_class_weights" in payload:
            payload["note_kind_class_weights"] = tuple(
                float(w) for w in payload["note_kind_class_weights"]
            )
        return cls(**payload)


@dataclasses.dataclass
class SelectionExperimentConfig:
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

    def as_dict(self) -> dict[str, Any]:
        """Serialize the full experiment config to a nested dictionary.

        Returns:
            Nested configuration dictionary.
        """
        return {
            "dataset": self.dataset.as_dict(),
            "model": self.model.as_dict(),
            "run": self.run.as_dict(),
        }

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

    @classmethod
    def from_json(cls, path: str | os.PathLike[str]) -> SelectionExperimentConfig:
        """Load an experiment config from a JSON file.

        Args:
            path: Path to a JSON config file.

        Returns:
            Validated :class:`SelectionExperimentConfig`.
        """
        with pathlib.Path(path).open(encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))

    def to_json(self, path: str | os.PathLike[str]) -> None:
        """Write this experiment config to disk as formatted JSON.

        Args:
            path: Destination JSON file path.
        """
        out = pathlib.Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as handle:
            json.dump(self.as_dict(), handle, indent=2)
            handle.write("\n")


def uses_motif_v3(
    dataset_config: SelectionDatasetConfig,
    model_config: SelectionModelConfig,
) -> bool:
    """Return True when Motif v3 candidate tensors and head are active.

    Args:
        dataset_config: Dataset feature configuration.
        model_config: Model architecture configuration.

    Returns:
        True when Motif v3 candidate attention or pointer-copy is active.
    """
    return bool(
        dataset_config.use_motif_input
        and (
            dataset_config.motif_version >= 3
            or model_config.use_motif_v3_attention
            or model_config.use_motif_v3_pointer_copy
        )
    )


def effective_motif_top_k(
    dataset_config: SelectionDatasetConfig,
    model_config: SelectionModelConfig,
) -> int:
    """Return candidate pool size ``K`` required by ``dataset_config`` and ``model_config``.

    Args:
        dataset_config: Dataset feature configuration.
        model_config: Model architecture configuration.

    Returns:
        Positive candidate pool size ``K``.
    """
    if uses_motif_v3(dataset_config, model_config):
        return int(dataset_config.motif_top_k or constants.DEFAULT_MOTIF_V3_TOP_K)
    return dataset_config.active_motif_top_k


def effective_motif_v3_num_candidates(
    dataset_config: SelectionDatasetConfig,
    model_config: SelectionModelConfig,
) -> int:
    """Return total Motif v3 candidate rows per step including ``prev_cont`` slots.

    Args:
        dataset_config: Dataset feature configuration.
        model_config: Model architecture configuration.

    Returns:
        Positive number of Motif v3 candidate rows per step.
    """
    base_k = effective_motif_top_k(dataset_config, model_config)
    if uses_motif_v3(dataset_config, model_config) and (
        dataset_config.use_motif_v3_prev_cont
    ):
        return base_k + constants.MOTIF_V3_PREV_CONT_SLOTS
    return base_k


def effective_motif_v3_cand_dim(
    dataset_config: SelectionDatasetConfig,
    model_config: SelectionModelConfig | None = None,
) -> int:
    """Return per-candidate Motif v3 feature width (``55`` or ``59``).

    Args:
        dataset_config: Dataset feature configuration.
        model_config: Optional model architecture configuration.

    Returns:
        Per-candidate feature dimension (``59`` when ``use_motif_v3_rhythm_context``
        is enabled alongside Motif v3, else ``55``).
    """
    v3_active = (
        uses_motif_v3(dataset_config, model_config)
        if model_config is not None
        else bool(dataset_config.use_motif_input)
    )
    if v3_active and dataset_config.use_motif_v3_rhythm_context:
        return constants.MOTIF_V3_CAND_PLUS_DIM
    return constants.MOTIF_V3_CAND_DIM
