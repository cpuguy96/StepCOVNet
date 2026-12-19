"""Leaf constants, config, and result dataclasses for Phase 2D joint reranking."""

from __future__ import annotations

import dataclasses
import typing

import numpy as np

DEFAULT_THRESHOLD = 0.50
DEFAULT_P_LOW = 0.30
DEFAULT_P_HIGH = 0.70
DEFAULT_BEATS_PER_WINDOW = 8
DEFAULT_MAX_AMBIGUOUS_PER_WINDOW = 3
DEFAULT_MAX_CANDIDATES = 4
DEFAULT_LENGTH_NORM_GAMMA = 0.85
DEFAULT_LAMBDA_S2 = 0.25
DEFAULT_LAMBDA_ENT = 0.10
DEFAULT_LAMBDA_PLAY = 1.0
DEFAULT_PLAY_PENALTY_UNIT = 0.25
DEFAULT_QUIET_GATE_DB = -18.0
DEFAULT_ALL_ADD_THRESHOLD = 0.35
DEFAULT_ALL_DROP_THRESHOLD = 0.65
DEFAULT_TOP_M_SURROGATE = 2
DEFAULT_EPS = 1e-6

__all__ = [
    "ActiveWindow",
    "CandidateScoreBreakdown",
    "CandidateStage2Output",
    "DEFAULT_ALL_ADD_THRESHOLD",
    "DEFAULT_ALL_DROP_THRESHOLD",
    "DEFAULT_BEATS_PER_WINDOW",
    "DEFAULT_EPS",
    "DEFAULT_LAMBDA_ENT",
    "DEFAULT_LAMBDA_PLAY",
    "DEFAULT_LAMBDA_S2",
    "DEFAULT_LENGTH_NORM_GAMMA",
    "DEFAULT_MAX_AMBIGUOUS_PER_WINDOW",
    "DEFAULT_MAX_CANDIDATES",
    "DEFAULT_PLAY_PENALTY_UNIT",
    "DEFAULT_P_HIGH",
    "DEFAULT_P_LOW",
    "DEFAULT_QUIET_GATE_DB",
    "DEFAULT_THRESHOLD",
    "DEFAULT_TOP_M_SURROGATE",
    "RerankConfig",
    "RerankResult",
    "WindowBatchScorer",
    "WindowRerankResult",
]


@dataclasses.dataclass(frozen=True)
class RerankConfig:
    """Hyperparameters for zero-training joint Stage-1 <-> Stage-2 reranking.

    Attributes:
        max_candidates: Max candidates per window (``1`` = exact passthrough).
        threshold: Base Stage-1 binarization threshold defining ``O_0``.
        p_low: Exclusive lower bound of ambiguous probability band.
        p_high: Exclusive upper bound of ambiguous probability band.
        beats_per_window: Non-overlapping window width in beats (``8`` = 2 bars).
        max_ambiguous_per_window: Cap on toggled ambiguous slots per window.
        exclude_32nd: Skip 32nd-note slots ``{6,18,30,42}`` when True.
        quiet_gate_db: Suppress toggling below this dB level when ``slot_db`` given.
        all_add_threshold: Floor for ``all-add`` extreme when ``max_candidates > 4``.
        all_drop_threshold: Ceiling for ``all-drop`` extreme when ``K > 4``.
        length_norm_gamma: Length normalization exponent for Stage-2 log-prob sum.
        lambda_s2: Weight on length-normalized Stage-2 log-prob score.
        lambda_ent: Weight on mean negative Stage-2 Shannon entropy.
        lambda_play: Multiplier on the O(1) playability reward.
        play_penalty_unit: Penalty per doublestep, fast jack, or illegal hold.
        top_m: Default cap on surrogate Stage-2 ensemble members.
        eps: Probability clipping epsilon for Bernoulli log-likelihood.
    """

    max_candidates: int = DEFAULT_MAX_CANDIDATES
    threshold: float = DEFAULT_THRESHOLD
    p_low: float = DEFAULT_P_LOW
    p_high: float = DEFAULT_P_HIGH
    beats_per_window: int = DEFAULT_BEATS_PER_WINDOW
    max_ambiguous_per_window: int = DEFAULT_MAX_AMBIGUOUS_PER_WINDOW
    exclude_32nd: bool = True
    quiet_gate_db: float | None = DEFAULT_QUIET_GATE_DB
    all_add_threshold: float = DEFAULT_ALL_ADD_THRESHOLD
    all_drop_threshold: float = DEFAULT_ALL_DROP_THRESHOLD
    length_norm_gamma: float = DEFAULT_LENGTH_NORM_GAMMA
    lambda_s2: float = DEFAULT_LAMBDA_S2
    lambda_ent: float = DEFAULT_LAMBDA_ENT
    lambda_play: float = DEFAULT_LAMBDA_PLAY
    play_penalty_unit: float = DEFAULT_PLAY_PENALTY_UNIT
    top_m: int = DEFAULT_TOP_M_SURROGATE
    eps: float = DEFAULT_EPS

    def __post_init__(self) -> None:
        """Validate configuration invariants eagerly."""
        if not 1 <= self.max_candidates <= 8:
            raise ValueError(
                f"max_candidates must be in [1, 8], got {self.max_candidates}"
            )
        if not (0.0 < self.p_low < self.threshold < self.p_high < 1.0):
            raise ValueError(
                "must satisfy 0 < p_low < threshold < p_high < 1, got "
                f"({self.p_low}, {self.threshold}, {self.p_high})"
            )
        if self.beats_per_window < 1 or self.max_ambiguous_per_window < 1:
            raise ValueError(
                "beats_per_window and max_ambiguous_per_window must be >= 1"
            )
        if not 0.0 <= self.length_norm_gamma <= 1.0:
            raise ValueError(
                f"length_norm_gamma must be in [0, 1], got {self.length_norm_gamma}"
            )
        if self.top_m < 1 or not (0.0 < self.eps < 0.5) or self.play_penalty_unit < 0.0:
            raise ValueError("invalid top_m, eps, or play_penalty_unit")


@dataclasses.dataclass(frozen=True)
class ActiveWindow:
    """One active 2-bar window with deterministic candidate onset masks.

    Attributes:
        window_index: Zero-based window index.
        slot_start: Inclusive flat slot start index.
        slot_end: Exclusive flat slot end index.
        ambiguous_slots: Top-``m`` global slot indices selected for toggling.
        candidates: Candidate boolean masks; index ``0`` is always ``O_0``.
    """

    window_index: int
    slot_start: int
    slot_end: int
    ambiguous_slots: tuple[int, ...]
    candidates: tuple[np.ndarray, ...]


@dataclasses.dataclass(frozen=True)
class CandidateStage2Output:
    """Stage-2 decoded trajectory and statistics for one candidate.

    Attributes:
        arrow_codes: Int64 arrow codes ``(L,)`` in ``0..255``.
        step_logprobs: Float64 chosen-action log-probabilities ``(L,)``.
        step_entropies: Float64 per-step Shannon entropies (nats) ``(L,)``.
        n_illegal_holds: Illegal hold transition count reported by the scorer.
    """

    arrow_codes: np.ndarray
    step_logprobs: np.ndarray
    step_entropies: np.ndarray
    n_illegal_holds: int = 0


@dataclasses.dataclass(frozen=True)
class CandidateScoreBreakdown:
    """Decomposed joint score for one candidate trajectory.

    Attributes:
        candidate_index: Index within ``ActiveWindow.candidates``.
        total_score: Combined joint reranking objective (higher is better).
        s1_log_odds: Stage-1 Bernoulli log-likelihood over the window.
        s2_logprob_norm: Length-normalized Stage-2 log-probability sum.
        mean_neg_entropy: Mean negative Stage-2 Shannon entropy.
        play_reward: O(1) biomechanical playability reward (``<= 0``).
        n_steps: Onset step count ``|O_k|`` inside the window.
        n_doublesteps: Doublestep count along the candidate sequence.
        n_fast_jacks: Fast-jack count along the candidate sequence.
        n_illegal_holds: Illegal hold transition count (must be ``0``).
    """

    candidate_index: int
    total_score: float
    s1_log_odds: float
    s2_logprob_norm: float
    mean_neg_entropy: float
    play_reward: float
    n_steps: int
    n_doublesteps: int
    n_fast_jacks: int
    n_illegal_holds: int


@dataclasses.dataclass(frozen=True)
class WindowRerankResult:
    """Winning selection and candidate breakdowns for one active window.

    Attributes:
        window_index: Zero-based window index.
        slot_start: Inclusive flat slot start index.
        slot_end: Exclusive flat slot end index.
        chosen_index: Winning candidate index within ``scores``.
        chosen_mask: Winning boolean onset mask for ``[slot_start:slot_end]``.
        scores: Score breakdowns for every evaluated candidate.
    """

    window_index: int
    slot_start: int
    slot_end: int
    chosen_index: int
    chosen_mask: np.ndarray
    scores: tuple[CandidateScoreBreakdown, ...]


@dataclasses.dataclass(frozen=True)
class RerankResult:
    """Full-chart output of ``rerank_stage1_onsets``.

    Attributes:
        selected_mask: Final boolean onset mask matching input shape.
        base_mask: Baseline thresholded mask ``O_0`` matching input shape.
        active_windows: Active windows evaluated.
        total_windows: Total non-overlapping windows partitioning the chart.
        candidates_evaluated: Total candidate trajectories scored.
        n_added: Slots flipped ``False -> True`` relative to ``O_0``.
        n_dropped: Slots flipped ``True -> False`` relative to ``O_0``.
        density_ratio: ``sum(selected_mask) / max(sum(base_mask), 1)``.
        n_illegal_holds: Total illegal hold transitions across chosen windows.
        window_results: Per-window reranking diagnostics.
    """

    selected_mask: np.ndarray
    base_mask: np.ndarray
    active_windows: int
    total_windows: int
    candidates_evaluated: int
    n_added: int
    n_dropped: int
    density_ratio: float
    n_illegal_holds: int
    window_results: tuple[WindowRerankResult, ...]


class WindowBatchScorer(typing.Protocol):
    """Protocol for batched Stage-2 surrogate scoring of one active window."""

    def __call__(
        self,
        window_step_slots: list[np.ndarray],
        window_beats: list[np.ndarray],
        window_times: list[np.ndarray] | None,
        history_codes: np.ndarray,
        history_beats: np.ndarray,
        history_times: np.ndarray | None,
        init_hold_bits: int,
        /,
    ) -> list[CandidateStage2Output]:
        """Score all candidate onset trajectories in one active window."""
        ...
