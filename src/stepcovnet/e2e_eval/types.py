"""Shared constants, dataclasses, and cache key hashing for E2E evaluation."""

from __future__ import annotations

import collections.abc
import dataclasses
import hashlib

import numpy as np

from stepcovnet import beat_tracking
from stepcovnet.core import preset_validators
from stepcovnet.stage2.evaluation import sampling

SCHEMA_VERSION = "e2e_eval_v1"

VALID_E2E_MODES: tuple[str, ...] = ("e2e", "oracle_grid", "oracle_onsets")
DEFAULT_E2E_MODES: tuple[str, ...] = ("e2e", "oracle_grid", "oracle_onsets")

MAX_DOUBLESTEP_RATE_FLOOR = 0.015
MAX_FAST_JACK_RATE_FLOOR = 0.05
MAX_CROSSOVER_RATE_FLOOR = 0.08
MAX_CROSSOVER_GT_RATIO = 1.45
MAX_CANDLE_RATE_FLOOR = 0.015
MAX_CANDLE_GT_RATIO = 2.0
MIN_ARROW_DIST_MATCH = 0.92
MIN_PANEL_ENTROPY = 0.90
MAX_SAME_PANEL_STREAK = 6
MIN_PACK_MONOTONICITY = 0.90

WEIGHT_TIMING = 0.40
WEIGHT_ALIGNMENT = 0.25
WEIGHT_PLAYABILITY = 0.25
WEIGHT_DENSITY = 0.10

EPS = 1e-7
MODE_E2E = "e2e"
MODE_ORACLE_GRID = "oracle_grid"
MODE_ORACLE_ONSETS = "oracle_onsets"


@dataclasses.dataclass(frozen=True)
class E2eChartGroundTruth:
    """Ground-truth timing and arrow sequence for one chart.

    Attributes:
        song_key: Unique ``bundle/id`` song identifier.
        normalized_id: Normalized song slug from the manifest.
        difficulty: Lowercase difficulty label.
        meter: Numeric StepMania difficulty meter.
        gt_times_sec: Sorted ground-truth step timestamps in seconds.
        gt_arrow_codes: Ground-truth quaternary arrow codes ``0..255`` aligned
            with ``gt_times_sec``.
        n_gt_beats: Number of integer beats covered by the ground-truth grid.
        target_density: Ground-truth average steps per beat.
        gt_beats: Continuous ground-truth beat indices for ``gt_times_sec``.
    """

    song_key: str
    normalized_id: str
    difficulty: str
    meter: int
    gt_times_sec: np.ndarray
    gt_arrow_codes: np.ndarray
    n_gt_beats: int
    target_density: float
    gt_beats: np.ndarray


@dataclasses.dataclass(frozen=True)
class E2eSongGroup:
    """One song and all its ground-truth evaluation charts.

    Attributes:
        song_key: Unique ``bundle/id`` song identifier.
        normalized_id: Normalized song slug from the manifest.
        audio_path: Path to the raw audio file.
        oracle_grid: Ground-truth simfile :class:`stepcovnet.beat_tracking.BeatGrid`.
        gt_bpm: Ground-truth initial BPM.
        charts: Tuple of charts belonging to this song sorted by difficulty.
    """

    song_key: str
    normalized_id: str
    audio_path: str
    oracle_grid: beat_tracking.BeatGrid
    gt_bpm: float
    charts: tuple[E2eChartGroundTruth, ...]


@dataclasses.dataclass(frozen=True)
class E2eDecodingConfig:
    """Decoding configuration matching :mod:`scripts.generate` CLI options.

    Attributes:
        beat_tracker: Beat tracker backend (``"auto"``, ``"beat_this"``, ``"librosa"``).
        snap_beats: Align estimated beats to audio attack transients.
        threshold: Stage-1 slot occupancy probability threshold.
        subslot_offset_scale: Optional scale applied to bounded ``[-0.5, +0.5]``
            Stage-1 ``subslot_offset`` predictions during onset decoding
            (``0.0`` disables and preserves exact baseline).
        s1_bar_phase_tta: Average Stage-1 slot, hold-start, and subslot-offset
            predictions across all 4 ``%4`` beat-axis bar phases (``False``
            preserves exact baseline).
        s1_beat_vocab_blend_weight: Optional Stage-1 decode-time beat-vocab
            log-odds blend weight (``0.0`` disables).
        s1_beat_hmm_alpha: Optional Stage-1 Soft Forward-Backward HMM marginal
            blend weight in ``[0, 1]`` (``0.0`` disables).
        s1_beat_card_weight: Optional Stage-1 HMM cardinality log-emission
            weight ``>= 0.0`` on ``log_softmax(beat_card_logits)``
            (``0.0`` disables).
        s1_density_clamp_band: Optional Stage-1 per-chart density-band clamp
            half-width ``>= 0.0`` (``0.0`` disables).
        s1_density_clamp_max_shift: Maximum absolute Stage-1 additive logit shift
            ``>= 0.0`` during density-band clamping (default ``0.8``).
        s1_gap4_nms_prob_cap: Optional Stage-1 intra-beat ``gap=4`` NMS
            probability cap in ``[0, 1]`` (``0.0`` disables).
        s1_quiet_rel_db: Optional Stage-1 relative quiet-gap acoustic gate
            threshold in dB below track 95th-percentile RMS (``None`` disables).
        s1_quiet_window_sec: Half-width in seconds of the local RMS window
            when ``s1_quiet_rel_db`` is enabled (default ``0.25``).
        use_mert_cache: Reuse SHA-256 cached audio feature arrays.
        selection_greedy: Use greedy argmax decoding for Stage-2 selection.
        selection_temperature: Softmax temperature for stochastic Stage-2 sampling.
        selection_note_kind_temperature: Independent softmax temperature ``T_nk``
            for note-kind marginals during Stage-2 sampling (``1.0`` preserves
            exact backward compatibility).
        selection_top_p: Nucleus sampling probability cutoff.
        selection_kind_preserving_top_p: Preserve note-kind marginals before
            within-kind nucleus truncation.
        selection_hold_bias: Additive logit bias on legal hold-start classes.
        selection_rep_penalty: N-gram repetition penalty base.
        selection_rate_control: Enable bounded hold/jump rate control.
        selection_crossover_penalty: Signed penalty on crossover-completing steps
            (``0.0`` disables; ``> 0`` penalizes, ``< 0`` boosts eligible crossed taps).
        selection_crossover_deadband: Optional max upward logit bonus for
            crossover-rate deadband control (``0.0`` disables).
        selection_doublestep_penalty: Additive penalty on hold-coincident
            doublestep single steps.
        selection_extreme_twist_penalty: Additive penalty on single-panel
            presses triggering an involuntary ``>= 225°`` torso twist
            (``0.0`` disables).
        selection_fast_jack_penalty: Optional additive logit penalty on rapid
            single-panel jacks within ``selection_fast_jack_max_ms`` (``None``
            preserves any active outer ``fast_transition_guard_scope``; ``0.0``
            disables).
        selection_fast_jump_overlap_penalty: Optional additive logit penalty on
            rapid tap/jump panel overlaps within ``selection_fast_jack_max_ms``
            (``None`` preserves any active outer scope; ``0.0`` disables).
        selection_fast_jack_max_ms: Maximum inter-step interval in milliseconds
            for fast-jack / fast-jump-overlap gating (default ``180.0`` ms).
        selection_fourgram_rep_penalty: Additive penalty on action codes that
            would repeat an exact 4-gram seen within the recent rolling window
            (``0.0`` disables).
        selection_trill_penalty: Progressive per-step additive penalty on
            pure single-tap 2-panel alternating trills (``A-B-A-B -> A``)
            starting after ``DEFAULT_TRILL_MIN_RUN`` steps (``0.0`` disables).
        selection_cycle_penalty: Progressive per-step additive penalty on
            exact periodic arrow cycles of period ``3..16`` exceeding
            human-calibrated run lengths (``0.0`` disables).
        selection_s1_hold_prior_alpha: Scaling weight for Stage-1 ``hold_event``
            sustain prior added to Stage-2 hold-start logits (``0.0`` disables).
        selection_s1_hold_prior_center: Centering probability threshold for the
            Stage-1 ``hold_event`` sustain prior.
        selection_s1_hold_prior_per_diff: Use difficulty-calibrated Stage-1
            hold-start prior ``(alpha, center)`` instead of global constants.
        selection_s1_hold_prior_jump_guard: Jump-protection mode for positive
            Stage-1 hold-start prior (``"none"``, ``"scale_non_jump"``,
            ``"gate_jump"``, or ``"preserve_jump_odds"``).
        s1_hold_end_alpha: Active-hold-gated scaling weight for Stage-1
            ``hold_end`` prior added to Stage-2 ``IS_HOLD_END_CLASS`` logits
            (``0.0`` disables).
        s1_hold_end_center: Centering probability threshold for the active-hold
            Stage-1 ``hold_end`` prior (default ``0.68``).
        selection_s1_slot_prob_gate: Stage-1 ``slot_prob`` confidence floor
            below which ``s1_hold_start_probs`` is attenuated (``0.0`` disables).
        selection_s1_slot_prob_gate_width: Linear transition width below
            ``selection_s1_slot_prob_gate``.
        selection_rate_control_bands: Rate-control band preset (``"v4"`` default,
            ``"cp0"`` reverted, ``"cp0_hihold"`` / ``"cp0_hihold2"`` with
            relaxed ``hold_max``, or ``"s2a_adaptive"`` adapting around
            Stage-2A chart-mean predicted hold/jump rates).
        selection_stream_jump_damping: Interior-stream (``dt_prev < 180 ms``
            and ``dt_next < 180 ms``) jump-floor damping strength in
            ``[0.0, 1.0]`` for ``NoteKindRateController`` (default ``0.0``).
        selection_s1_hold_rate_control: Blend weight in ``[0.0, 1.0]`` adapting
            ``NoteKindRateController`` hold bands to chart ``mean(s1_hold_start_probs)``
            (``0.0`` disables).
        selection_s1_hold_rc_gate: Minimum per-step Stage-1 hold probability
            required for positive ``NoteKindRateController`` hold boosts
            (``0.0`` disables).
        selection_precision: Stage-2 inference autocast precision (``"auto"``,
            ``"fp16"``, ``"bf16"``, or ``None`` for fp32).
        compile_selection_step: Enable compiled stepping during Stage-2 decoding.
        compile_step_inductor: Override TorchInductor compilation inside fused
            CUDAGraph step runners (``None`` = auto policy).
        inductor_min_bucket_count: Minimum super-batches in a bucket to trigger
            auto TorchInductor compilation when step totals are absent (default ``4``).
        inductor_long_seq_bucket_len: Minimum ``bucket_len`` that auto-enables
            TorchInductor when amortized across ``>= 2`` super-batches (default
            ``2048``; ``<= 0`` disables long-sequence auto-compile).
        inductor_min_total_steps: Minimum total autoregressive decode steps in a
            bucket required for TorchInductor break-even (default ``4096``;
            ``<= 0`` falls back to ``inductor_min_bucket_count``).
        selection_weight_int8: Enable eval-only weight-only INT8 packing via
            ``torch._weight_int8pack_mm`` for Stage-2 linear/FFN layers.
        selection_hold_lookahead: Constrained hold-state lookahead horizon ``H``
            (``0`` disables lookahead).
        selection_mbr_beam: Candidate beam width ``K`` during lookahead.
        selection_mbr_mode: Trajectory aggregation rule (``"mbr"`` or ``"map"``).
        selection_hold_lookahead_margin: Finite non-negative log-prob gap gate
            (``0.0`` triggers whenever hold states diverge in top-``K``).
        selection_hold_lookahead_top_m: Optional surrogate member cap ``M >= 0``
            for ``H``-step lookahead rollouts (``0`` = all members).
        selection_hold_lookahead_diverse_hold_states: Prefer one top candidate
            per distinct next hold state at the root lookahead step (``False``
            preserves baseline top-``K``).
        selection_hold_lookahead_beam_t_nk: Optional un-crushed ``T_nk`` inside
            lookahead beam scoring (``None`` preserves caller ``T_nk``).
        selection_hold_lookahead_trigger_kinds: Trigger lookahead on hold-state
            divergence OR raw jump probability in ``[0.20, 0.80]`` (``False``
            preserves hold-only triggering).
        selection_hold_lookahead_diverse_kinds: Reserve top-1 legal candidate
            per eligible note kind at the root lookahead step (``False``
            preserves baseline top-``K``).
        selection_hold_lookahead_biomech_w: Additive O(1) 2-foot biomechanics
            penalty weight inside lookahead beam (``0.0`` disables).
        selection_hold_lookahead_motif_alpha: Additive in-beam Klein-4 motif
            bonus scale inside lookahead beam (``0.0`` disables).
        selection_best_of_n: Number of Stage-2 candidate rollouts reranked by
            the reference-free musicality verifier (``1`` disables reranking).
        selection_best_of_n_logp_weight: Weight on length-normalized Stage-2
            chosen-action log-probability inside Best-of-N reranking.
        selection_learned_verifier_path: Optional Bradley-Terry verifier
            checkpoint path (``.pt``) used during Stage-B Best-of-N reranking.
        selection_learned_verifier_mode: Uncertainty aggregation mode
            (``"uwo"``, ``"wco"``, or ``"mean"``) for the learned BT verifier.
        selection_learned_verifier_blend: Convex blend weight ``alpha`` in
            ``[0.0, 1.0]`` (``1.0`` = pure BT, ``<1.0`` = z-scored blend).
        seed: Random seed for Stage-2 selection decoding.
    """

    beat_tracker: str = beat_tracking.TRACKER_AUTO
    snap_beats: bool = True
    threshold: float = 0.5
    subslot_offset_scale: float = 0.0
    s1_bar_phase_tta: bool = False
    s1_intro_preroll_beats: int = 0
    s1_intro_threshold: float | None = None
    s1_beat_vocab_blend_weight: float = 0.0
    s1_beat_hmm_alpha: float = 0.0
    s1_beat_card_weight: float = 0.0
    s1_density_clamp_band: float = 0.0
    s1_density_clamp_max_shift: float = 0.8
    s1_gap4_nms_prob_cap: float = 0.0
    s1_phrase_consistency_alpha: float = 0.0
    s1_phrase_consistency_sim_threshold: float = 0.85
    s1_quiet_rel_db: float | None = None
    s1_quiet_window_sec: float = 0.25
    use_mert_cache: bool = True
    selection_greedy: bool = False
    selection_temperature: float = 1.0
    selection_note_kind_temperature: float = 1.0
    selection_top_p: float = 0.95
    selection_kind_preserving_top_p: bool = True
    selection_hold_bias: float = 0.0
    selection_rep_penalty: float = 1.07
    selection_rate_control: bool = True
    selection_crossover_penalty: float = 0.0
    selection_crossover_deadband: float = 0.0
    selection_doublestep_penalty: float = 3.0
    selection_extreme_twist_penalty: float = 0.0
    selection_fast_jack_penalty: float | None = None
    selection_fast_jump_overlap_penalty: float | None = None
    selection_fast_jack_max_ms: float = sampling.DEFAULT_FAST_JACK_MAX_MS
    selection_fourgram_rep_penalty: float = sampling.DEFAULT_FOURGRAM_REP_PENALTY
    selection_trill_penalty: float = sampling.DEFAULT_TRILL_PENALTY
    selection_cycle_penalty: float = sampling.DEFAULT_CYCLE_PENALTY
    selection_drum_repeat_guard: bool = False
    selection_drum_repeat_jack_bonus: float = sampling.DEFAULT_DRUM_REPEAT_JACK_BONUS
    selection_hold_chain_penalty: float = sampling.DEFAULT_HOLD_CHAIN_PENALTY
    selection_streak_penalty: float = sampling.DEFAULT_STREAK_PENALTY
    selection_hold_dur_decode_weight: float = 0.0
    selection_s1_hold_prior_alpha: float = sampling.DEFAULT_S1_HOLD_PRIOR_ALPHA
    selection_s1_hold_prior_center: float = sampling.DEFAULT_S1_HOLD_PRIOR_CENTER
    selection_s1_hold_prior_per_diff: bool = False
    selection_s1_hold_prior_jump_guard: str = sampling.DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD
    s1_hold_end_alpha: float = sampling.DEFAULT_S1_HOLD_END_ALPHA
    s1_hold_end_center: float = sampling.DEFAULT_S1_HOLD_END_CENTER
    selection_s1_jump_prior_alpha: float = sampling.DEFAULT_S1_JUMP_PRIOR_ALPHA
    selection_s1_jump_prior_center: float = sampling.DEFAULT_S1_JUMP_PRIOR_CENTER
    selection_kind_planner_path: str | None = None
    selection_kind_planner_paths: tuple[str, ...] | None = None
    selection_kind_planner_weights: tuple[float, ...] | None = None
    selection_kind_planner_logodds_beta: float = sampling.DEFAULT_S2A_LOGODDS_BETA
    selection_kind_planner_jump_logodds_beta: float = (
        sampling.DEFAULT_S2A_JUMP_LOGODDS_BETA
    )
    selection_kind_planner_pool_weight: float = sampling.DEFAULT_S2A_POOL_WEIGHT
    selection_kind_planner_pool_mode: str = sampling.DEFAULT_S2A_POOL_MODE
    selection_kind_planner_keep_s1_priors: bool = False
    selection_motif_alpha: float = 0.0
    selection_s1_slot_prob_gate: float = 0.0
    selection_s1_slot_prob_gate_width: float = sampling.DEFAULT_S1_SLOT_PROB_GATE_WIDTH
    selection_rate_control_bands: str = "v4"
    selection_stream_jump_damping: float = 0.0
    selection_s1_hold_rate_control: float = 0.0
    selection_s1_hold_rc_gate: float = 0.0
    selection_precision: str | None = "auto"
    compile_selection_step: bool | None = None
    compile_step_inductor: bool | None = None
    inductor_min_bucket_count: int = 4
    inductor_long_seq_bucket_len: int = 2048
    inductor_min_total_steps: int = 4096
    selection_weight_int8: bool = False
    selection_hold_lookahead: int = 0
    selection_mbr_beam: int = 4
    selection_mbr_mode: str = "mbr"
    selection_hold_lookahead_margin: float = 0.0
    selection_hold_lookahead_top_m: int = 0
    selection_hold_lookahead_diverse_hold_states: bool = False
    selection_hold_lookahead_beam_t_nk: float | None = None
    selection_hold_lookahead_trigger_kinds: bool = False
    selection_hold_lookahead_diverse_kinds: bool = False
    selection_hold_lookahead_biomech_w: float = 0.0
    selection_hold_lookahead_motif_alpha: float = 0.0
    joint_rerank_lambda: float = 0.0
    joint_rerank_top_m: int = 2
    joint_rerank_low: float = 0.35
    joint_rerank_high: float = 0.65
    joint_rerank_max_candidates: int = 8
    selection_best_of_n: int = 1
    selection_best_of_n_logp_weight: float | None = None
    selection_learned_verifier_path: str | None = None
    selection_learned_verifier_mode: str = (
        preset_validators.DEFAULT_LEARNED_VERIFIER_MODE
    )
    selection_learned_verifier_blend: float = (
        preset_validators.DEFAULT_LEARNED_VERIFIER_BLEND
    )
    seed: int = 42

    def kind_planner_spec(self) -> tuple[tuple[str, ...], tuple[float, ...]]:
        """Return resolved Stage-2A ``(paths, normalized_weights)`` tuple."""
        return preset_validators.resolve_kind_planner_spec(
            self.selection_kind_planner_path,
            self.selection_kind_planner_paths,
            self.selection_kind_planner_weights,
        )

    def keep_s1_priors_with_kind_planner(self) -> bool:
        """Return whether Stage-1 acoustic priors stay intact with Stage-2A.

        Returns:
            ``True`` when Stage-1 hold/jump priors should be preserved rather
            than overwritten by Stage-2A probabilities.
        """
        return (
            bool(self.selection_kind_planner_keep_s1_priors)
            or float(self.selection_kind_planner_pool_weight) > 0.0
            or float(self.selection_kind_planner_logodds_beta) > 0.0
            or float(self.selection_kind_planner_jump_logodds_beta) > 0.0
        )


type Phase2Item = tuple[
    E2eSongGroup,
    dict[str, beat_tracking.BeatGrid],
    dict[str, list[np.ndarray]],
]


def hash_cache_key(parts: collections.abc.Sequence[str]) -> str:
    """Return a short deterministic SHA-256 hex digest for cache filenames."""
    joined = "\x1f".join(str(p) for p in parts)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:24]


__all__ = [
    "DEFAULT_E2E_MODES",
    "EPS",
    "E2eChartGroundTruth",
    "E2eDecodingConfig",
    "E2eSongGroup",
    "MAX_DOUBLESTEP_RATE_FLOOR",
    "MAX_FAST_JACK_RATE_FLOOR",
    "MAX_SAME_PANEL_STREAK",
    "MIN_ARROW_DIST_MATCH",
    "MIN_PACK_MONOTONICITY",
    "MIN_PANEL_ENTROPY",
    "MODE_E2E",
    "MODE_ORACLE_GRID",
    "MODE_ORACLE_ONSETS",
    "Phase2Item",
    "SCHEMA_VERSION",
    "VALID_E2E_MODES",
    "WEIGHT_ALIGNMENT",
    "WEIGHT_DENSITY",
    "WEIGHT_PLAYABILITY",
    "WEIGHT_TIMING",
    "hash_cache_key",
]
