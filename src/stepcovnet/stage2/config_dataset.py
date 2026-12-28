"""Dataset and audio feature configuration for Stage-2 step selection."""

from __future__ import annotations

import dataclasses
from typing import Any

from stepcovnet.core import serde as _serde
from stepcovnet.stage2 import constants


def coerce_and_check_bounds(
    target: Any,
    caster: type[int] | type[float],
    checker: Any,
    rules: tuple[tuple[Any, ...], ...],
) -> None:
    """Cast numeric fields on ``target`` and apply ``checker(name, val, *args)``."""
    for field_name, *bounds in rules:
        value = caster(getattr(target, field_name))
        setattr(target, field_name, value)
        checker(field_name, value, *bounds)


def normalize_optional_choice(
    raw: str | None,
    *,
    field_name: str,
    choices: tuple[str, ...],
) -> str | None:
    """Normalize an optional lowercase string choice, returning ``None`` when blank."""
    if raw is None:
        return None
    normalized = str(raw).strip().lower()
    if not normalized:
        return None
    _serde.require_choice(field_name, normalized, choices)
    return normalized


@dataclasses.dataclass
class SelectionDatasetConfig(_serde.DataclassConfigMixin):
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
        secondary_mert_file_suffix: Optional second SSL cache suffix (e.g.
            ``.muq.npy``) concatenated along the feature axis when
            ``audio_feature_type == "mert"``.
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
        use_local_audio_sim_input: Include 6-dim Klein-4-invariant local
            step-to-step audio similarity features (``cos_prev1_z``,
            ``cos_prev1_raw``, ``cos_prev2_z``, ``cos_next1_z``,
            ``l2_step_change_z``, ``local_sim_ema``).
        use_drum_local_sim_input: Include 6-dim Klein-4-invariant local
            step-to-step drum-stem similarity features computed from sibling
            ``*.stems48_44k.npy`` drum/percussion channels.
        use_chroma_contour_sim_input: Include 6-dim Klein-4-invariant harmonic
            chroma similarity and unsigned melodic contour run-length features
            (``chroma_cos_prev1_z``, ``chroma_cos_prev1_raw``,
            ``chroma_cos_prev2_z``, ``chroma_cos_next1_z``, ``abs_dp_z``,
            ``unsigned_contour_run_len``).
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
    secondary_mert_file_suffix: str = ""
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
    use_local_audio_sim_input: bool = False
    use_drum_local_sim_input: bool = False
    use_chroma_contour_sim_input: bool = False
    tempo_octave_aug_prob: float = 0.0
    tempo_octave_half_min_bpm: float = 120.0
    tempo_octave_double_max_bpm: float = 125.0
    ddcl_audio_steps: int = constants.DDCL_AUDIO_STEPS
    ddcl_steps_per_chart: int = 1
    ddcl_target_steps: int = 1
    max_train_songs: int = -1
    max_val_songs: int = -1
    batch_size: int = 64
    lazy_audio_cache_size: int = 128
    audio_cache_dtype: str = "float16"

    def __post_init__(self) -> None:
        self.extra_sources = _serde.normalize_extra_sources(
            self.extra_sources, as_tuples=True, require_nonempty_root=True
        )
        self.audio_feature_type = str(self.audio_feature_type).strip().lower()
        _serde.require_choice(
            "audio_feature_type", self.audio_feature_type, constants.VALID_AUDIO_TYPES
        )
        self.secondary_mert_file_suffix = (
            str(self.secondary_mert_file_suffix).strip()
            if self.secondary_mert_file_suffix is not None
            else ""
        )
        if (
            self.secondary_mert_file_suffix
            and self.audio_feature_type != constants.AUDIO_TYPE_MERT
        ):
            raise ValueError(
                "secondary_mert_file_suffix requires audio_feature_type == 'mert', "
                f"got {self.audio_feature_type!r}"
            )
        coerce_and_check_bounds(
            self,
            int,
            _serde.require_ge,
            (
                ("audio_radius", 0),
                ("context_len", 1),
                ("ddcl_audio_steps", 1),
                ("ddcl_steps_per_chart", 1),
                ("ddcl_target_steps", 1),
                ("batch_size", 1),
            ),
        )
        self.mirror_modes = tuple(int(mode) for mode in self.mirror_modes)
        if not self.mirror_modes or any(
            mode not in constants.MIRROR_MODES for mode in self.mirror_modes
        ):
            raise ValueError(
                f"mirror_modes must be non-empty subset of {constants.MIRROR_MODES}, "
                f"got {self.mirror_modes!r}"
            )
        self.include_bundles = _serde.strip_strs(self.include_bundles, as_tuple=True)
        self.exclude_bundles = _serde.strip_strs(self.exclude_bundles, as_tuple=True)
        self.exclude_difficulties = _serde.strip_strs(
            self.exclude_difficulties, lower=True, as_tuple=True
        )
        self.exclude_normalized_ids = _serde.strip_strs(
            self.exclude_normalized_ids, as_tuple=True
        )
        self.audio_cache_dtype = str(self.audio_cache_dtype).strip().lower()
        _serde.require_choice(
            "audio_cache_dtype", self.audio_cache_dtype, ("float16", "float32")
        )
        self.motif_version = int(self.motif_version)
        _serde.require_choice(
            "motif_version", self.motif_version, constants.VALID_MOTIF_VERSIONS
        )
        coerce_and_check_bounds(
            self, float, _serde.require_gt, (("motif_min_lag_beats", 0.0),)
        )
        coerce_and_check_bounds(
            self, float, _serde.require_in_range, (("motif_min_sim", 0.0, 1.0),)
        )
        if self.motif_top_k is None:
            self.motif_top_k = (
                constants.DEFAULT_MOTIF_V3_TOP_K
                if self.motif_version >= 3
                else constants.DEFAULT_MOTIF_TOP_K
            )
        else:
            self.motif_top_k = int(self.motif_top_k)
        _serde.require_ge("motif_top_k", self.motif_top_k, 1)
        coerce_and_check_bounds(
            self,
            float,
            _serde.require_ge,
            (("motif_fallback_min_lag_beats", 0.0),),
        )
        self.motif_dropout_prob = float(self.motif_dropout_prob)
        _serde.require_in_range(
            "motif_dropout_prob",
            self.motif_dropout_prob,
            0.0,
            1.0,
            inclusive_high=True,
        )
        self.tempo_octave_aug_prob = float(self.tempo_octave_aug_prob)
        _serde.require_in_range(
            "tempo_octave_aug_prob",
            self.tempo_octave_aug_prob,
            0.0,
            1.0,
            inclusive_high=True,
        )
        coerce_and_check_bounds(
            self,
            float,
            _serde.require_gt,
            (
                ("tempo_octave_half_min_bpm", 0.0),
                ("tempo_octave_double_max_bpm", 0.0),
            ),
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
        if self.use_local_audio_sim_input:
            dim += constants.LOCAL_AUDIO_SIM_DIM
        if self.use_drum_local_sim_input:
            dim += constants.DRUM_LOCAL_SIM_DIM
        if self.use_chroma_contour_sim_input:
            dim += constants.CHROMA_CONTOUR_SIM_DIM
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
    def local_audio_sim_slice(self) -> tuple[int, int] | None:
        """Column slice ``(start, end)`` of local step-to-step audio similarity, or ``None``."""
        if not self.use_local_audio_sim_input:
            return None
        end = (
            self.aux_dim
            - (
                constants.CHROMA_CONTOUR_SIM_DIM
                if self.use_chroma_contour_sim_input
                else 0
            )
            - (constants.DRUM_LOCAL_SIM_DIM if self.use_drum_local_sim_input else 0)
        )
        return (end - constants.LOCAL_AUDIO_SIM_DIM, end)

    @property
    def drum_local_sim_slice(self) -> tuple[int, int] | None:
        """Column slice ``(start, end)`` of vocal-free drum-stem local similarity, or ``None``."""
        if not self.use_drum_local_sim_input:
            return None
        end = self.aux_dim - (
            constants.CHROMA_CONTOUR_SIM_DIM if self.use_chroma_contour_sim_input else 0
        )
        return (end - constants.DRUM_LOCAL_SIM_DIM, end)

    @property
    def chroma_contour_sim_slice(self) -> tuple[int, int] | None:
        """Column slice ``(start, end)`` of harmonic chroma-contour similarity, or ``None``."""
        if not self.use_chroma_contour_sim_input:
            return None
        end = self.aux_dim
        return (end - constants.CHROMA_CONTOUR_SIM_DIM, end)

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


__all__ = [
    "SelectionDatasetConfig",
    "coerce_and_check_bounds",
    "normalize_optional_choice",
]
