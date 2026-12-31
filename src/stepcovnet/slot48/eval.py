"""Shared ``M-slot48`` binary F1 and audio-corruption helpers (`omalley2025ddcl`, `omalley2026itgpt`).

Pure NumPy scoring primitives shared across DDCL, ITGPT, and DDC peak-snapped
``M-slot48`` evaluation. Zero PyTorch/TensorFlow model coupling.
"""

from __future__ import annotations

import dataclasses
import typing
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from stepcovnet.core import peak_pick
from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.slot48 import datasets as ddcl_datasets

DEFAULT_THRESHOLDS = tuple(round(0.05 * step, 2) for step in range(1, 20))
CORRUPTION_KINDS = ("none", "shuffle", "zeros")
DEFAULT_GROUNDING_SEED = 0


class SlotPredictor(typing.Protocol):
    """Minimal predict interface used by ``M-slot48`` evaluation."""

    def predict(self, inputs: object, verbose: int = 0) -> object:
        """Return slot probabilities.

        Args:
            inputs: Dict of NumPy arrays.
            verbose: Compatibility verbosity flag.

        Returns:
            Array-like slot scores.
        """


@dataclasses.dataclass(frozen=True)
class Slot48Counts:
    """Pooled binary counts on the 48-slot grid.

    Attributes:
        true_positives: Predicted slots matched to a ground-truth 1.
        false_positives: Predicted 1s with ground-truth 0.
        false_negatives: Ground-truth 1s with predicted 0.
    """

    true_positives: int
    false_positives: int
    false_negatives: int

    @property
    def f_score(self) -> float:
        """Return binary F1 from the pooled counts."""
        return peak_pick.OnsetMatchCounts(
            true_positives=self.true_positives,
            false_positives=self.false_positives,
            false_negatives=self.false_negatives,
        ).f_score


def _counts_from_bool(
    pred_bin: np.ndarray, tgt_bin: np.ndarray, n_pos: int
) -> Slot48Counts:
    """Compute TP/FP/FN counts from precomputed boolean arrays without extra copies."""
    n_pred = int(np.count_nonzero(pred_bin))
    true_positives = int(np.count_nonzero(pred_bin & tgt_bin))
    return Slot48Counts(
        true_positives=true_positives,
        false_positives=n_pred - true_positives,
        false_negatives=n_pos - true_positives,
    )


def counts_at_threshold(
    pred: np.ndarray,
    target: np.ndarray,
    threshold: float,
) -> Slot48Counts:
    """Score one ``(n_beats, 48)`` pair at a decision threshold.

    Args:
        pred: Predicted slot probabilities.
        target: Ground-truth 0/1 slots.
        threshold: Decision threshold.

    Returns:
        Pooled :class:`Slot48Counts`.
    """
    pred_bin = np.asarray(pred, dtype=np.float64) >= float(threshold)
    tgt_bin = np.asarray(target, dtype=np.float64) >= 0.5
    n_pos = int(np.count_nonzero(tgt_bin))
    return _counts_from_bool(pred_bin, tgt_bin, n_pos)


_SWEEP_CHUNK_ELEMS = 1 << 20


def _exact_threshold_edges(
    sorted_thresholds: list[float],
    pred_dtype: np.dtype,
) -> np.ndarray:
    """Return comparison edges matching ``pred.astype(float64) >= t`` exactly."""
    if pred_dtype == np.float32:
        edges = np.empty(len(sorted_thresholds), dtype=np.float32)
        for idx, tau in enumerate(sorted_thresholds):
            tf = np.float32(tau)
            if float(tf) < tau:
                tf = np.nextafter(tf, np.float32(np.inf))
            edges[idx] = tf
        return edges
    return np.asarray(sorted_thresholds, dtype=np.float64)


def sweep_slot_counts(
    pred_all: np.ndarray,
    tgt_all: np.ndarray,
    *,
    threshold: float = ddcl_constants.THRESHOLD_05,
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
) -> tuple[Slot48Counts, float, float]:
    """Compute counts at ``threshold`` and max-F1 across ``thresholds``.

    Uses a single chunked ``searchsorted`` + ``bincount`` pass with exact
    threshold rounding so ``float32`` predictions match ``float64`` comparisons
    bit-for-bit without allocating a full ``float64`` copy or rescanning per
    threshold.

    Args:
        pred_all: Concatenated predicted probabilities ``(total_beats, 48)``.
        tgt_all: Concatenated ground-truth 0/1 slots ``(total_beats, 48)``.
        threshold: Primary cutoff for ``counts_primary``.
        thresholds: Candidate cutoffs swept for ``best_f1``.

    Returns:
        Tuple ``(counts_primary, best_f1, best_threshold)``.
    """
    primary = float(threshold)
    pred = np.asarray(pred_all).reshape(-1)
    tgt_bin = (np.asarray(tgt_all) >= 0.5).reshape(-1)
    n_pos = int(np.count_nonzero(tgt_bin))
    all_th = sorted({primary, *(float(tau) for tau in thresholds)})
    if pred.dtype != np.float32 and pred.dtype != np.float64:
        pred = pred.astype(np.float64, copy=False)
    edges = _exact_threshold_edges(all_th, pred.dtype)
    n_bins = len(all_th) + 1
    all_hist = np.zeros(n_bins, dtype=np.int64)
    pos_hist = np.zeros(n_bins, dtype=np.int64)
    for start in range(0, pred.size, _SWEEP_CHUNK_ELEMS):
        p_chunk = pred[start : start + _SWEEP_CHUNK_ELEMS]
        t_chunk = tgt_bin[start : start + _SWEEP_CHUNK_ELEMS]
        if np.isnan(p_chunk).any():
            valid = ~np.isnan(p_chunk)
            p_chunk = p_chunk[valid]
            t_chunk = t_chunk[valid]
        bins = np.searchsorted(edges, p_chunk, side="right")
        all_hist += np.bincount(bins, minlength=n_bins)
        if np.any(t_chunk):
            pos_hist += np.bincount(bins[t_chunk], minlength=n_bins)
    pred_ge = np.cumsum(all_hist[::-1])[::-1][1:]
    tp_ge = np.cumsum(pos_hist[::-1])[::-1][1:]
    th_to_idx = {tau: idx for idx, tau in enumerate(all_th)}
    p_idx = th_to_idx[primary]
    tp0 = int(tp_ge[p_idx])
    counts_primary = Slot48Counts(
        true_positives=tp0,
        false_positives=int(pred_ge[p_idx]) - tp0,
        false_negatives=n_pos - tp0,
    )
    best_threshold = primary
    best_f1 = counts_primary.f_score
    for tau in thresholds:
        tau_f = float(tau)
        j = th_to_idx[tau_f]
        tp = int(tp_ge[j])
        score = Slot48Counts(
            true_positives=tp,
            false_positives=int(pred_ge[j]) - tp,
            false_negatives=n_pos - tp,
        ).f_score
        if score > best_f1:
            best_f1 = score
            best_threshold = tau_f
    return counts_primary, best_f1, best_threshold


def shuffle_slot_null(target: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Permute beats of the GT slot matrix (density-matched, audio-blind).

    Args:
        target: Ground-truth ``(n_beats, n_slots)``.
        rng: NumPy RNG.

    Returns:
        Beat-shuffled copy of ``target``.
    """
    out = np.asarray(target, dtype=np.float32).copy()
    order = rng.permutation(out.shape[0])
    return out[order]


@dataclasses.dataclass(frozen=True)
class Slot48EvalReport:
    """Pooled ``M-slot48`` scores across DDCL and ITGPT placement models.

    Attributes:
        f1_at_05: Micro F1 at threshold 0.5.
        f1_max: Best micro F1 over the threshold sweep.
        best_threshold: Threshold that achieved ``f1_max``.
        null_f1_at_05: Beat-shuffled GT scored at 0.5 against real GT.
        n_charts: Charts evaluated.
        n_beats: Pooled beat count.
        counts_at_05: Pooled counts at 0.5.
        citation: Paper citation key emitted by :meth:`as_dict`.
        published_f1_at_05_expanded_fraxtil: Published baseline F1@0.5.
        published_f1_max_expanded_fraxtil: Published baseline max-F1.
    """

    f1_at_05: float
    f1_max: float
    best_threshold: float
    null_f1_at_05: float
    n_charts: int
    n_beats: int
    counts_at_05: Slot48Counts
    citation: str = "omalley2025ddcl"
    published_f1_at_05_expanded_fraxtil: float = (
        ddcl_constants.PUBLISHED_F1_AT_05_EXPANDED
    )
    published_f1_max_expanded_fraxtil: float = ddcl_constants.PUBLISHED_F1_MAX_EXPANDED

    def as_dict(self) -> dict[str, object]:
        """Serialize for JSON.

        Returns:
            JSON-serializable mapping.
        """
        return {
            "metric": "M-slot48",
            "f1_at_05": self.f1_at_05,
            "f1_max": self.f1_max,
            "best_threshold": self.best_threshold,
            "null_f1_at_05": self.null_f1_at_05,
            "skill_f1_at_05": self.f1_at_05 - self.null_f1_at_05,
            "n_charts": self.n_charts,
            "n_beats": self.n_beats,
            "true_positives": self.counts_at_05.true_positives,
            "false_positives": self.counts_at_05.false_positives,
            "false_negatives": self.counts_at_05.false_negatives,
            "published_f1_at_05_expanded_fraxtil": (
                self.published_f1_at_05_expanded_fraxtil
            ),
            "published_f1_max_expanded_fraxtil": (
                self.published_f1_max_expanded_fraxtil
            ),
            "citation": self.citation,
        }


def score_slot48_predictions(
    pred_parts: Sequence[np.ndarray],
    tgt_parts: Sequence[np.ndarray],
    *,
    seed: int = 42,
    threshold_primary: float = ddcl_constants.THRESHOLD_05,
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
    citation: str = "omalley2025ddcl",
    published_f1_at_05: float = ddcl_constants.PUBLISHED_F1_AT_05_EXPANDED,
    published_f1_max: float = ddcl_constants.PUBLISHED_F1_MAX_EXPANDED,
) -> Slot48EvalReport:
    """Pool precomputed per-chart slot predictions into a :class:`Slot48EvalReport`.

    Args:
        pred_parts: Per-chart predicted probabilities ``(n_beats, 48)``.
        tgt_parts: Per-chart ground-truth 0/1 slot matrices ``(n_beats, 48)``.
        seed: RNG seed for beat-shuffle null baseline.
        threshold_primary: Primary threshold (default 0.5).
        thresholds: Candidate threshold sweep for ``f1_max``.
        citation: Paper citation key to store on the report.
        published_f1_at_05: Published reference F1@0.5.
        published_f1_max: Published reference max-F1.

    Returns:
        Pooled :class:`Slot48EvalReport`.

    Raises:
        ValueError: If ``pred_parts`` is empty or differs in length from ``tgt_parts``.
    """
    if not pred_parts:
        raise ValueError("pred_parts must be non-empty")
    if len(pred_parts) != len(tgt_parts):
        raise ValueError(
            f"pred_parts length ({len(pred_parts)}) != "
            f"tgt_parts length ({len(tgt_parts)})"
        )
    rng = np.random.default_rng(seed)
    pred_all = np.concatenate(pred_parts, axis=0)
    tgt_all = np.concatenate(tgt_parts, axis=0)
    counts_05, best_f1, best_threshold = sweep_slot_counts(
        pred_all,
        tgt_all,
        threshold=threshold_primary,
        thresholds=thresholds,
    )
    order = rng.permutation(tgt_all.shape[0])
    if 0.0 < float(threshold_primary) <= 1.0:
        tgt_bin = np.asarray(tgt_all) >= 0.5
        n_pos = int(np.count_nonzero(tgt_bin))
        null_counts = _counts_from_bool(tgt_bin[order], tgt_bin, n_pos)
    else:
        null_counts = counts_at_threshold(tgt_all[order], tgt_all, threshold_primary)
    return Slot48EvalReport(
        f1_at_05=counts_05.f_score,
        f1_max=best_f1,
        best_threshold=best_threshold,
        null_f1_at_05=null_counts.f_score,
        n_charts=len(pred_parts),
        n_beats=int(tgt_all.shape[0]),
        counts_at_05=counts_05,
        citation=citation,
        published_f1_at_05_expanded_fraxtil=published_f1_at_05,
        published_f1_max_expanded_fraxtil=published_f1_max,
    )


def report_as_dict(
    report: Slot48EvalReport,
    *,
    weights: str,
    citation: str,
    published_f1_at_05: float,
    published_f1_max: float,
) -> dict[str, object]:
    """Serialize a :class:`Slot48EvalReport` with citation, baseline, and tag metadata.

    Args:
        report: Pooled ``M-slot48`` scores.
        weights: Checkpoint label (``last``, ``best``, ``best_slot_f1``, ``eval``).
        citation: Paper citation key.
        published_f1_at_05: Published reference F1@0.5.
        published_f1_max: Published reference max-F1.

    Returns:
        JSON-serializable dictionary matching DDCL/ITGPT eval JSON outputs.
    """
    payload = report.as_dict()
    payload["citation"] = citation
    payload["published_f1_at_05_expanded_fraxtil"] = published_f1_at_05
    payload["published_f1_max_expanded_fraxtil"] = published_f1_max
    payload["weights"] = weights
    payload["framework"] = "pytorch"
    return payload


def _is_lazy_empty_chart(chart: ddcl_datasets.DdclChart) -> bool:
    """Return True when ``chart`` defers ``beat_audio`` loading via a lazy loader."""
    try:
        loader = object.__getattribute__(chart, "_beat_audio_loader")
        raw_audio = object.__getattribute__(chart, "beat_audio")
    except AttributeError:
        return False
    return (
        loader is not None and isinstance(raw_audio, np.ndarray) and raw_audio.size == 0
    )


def corrupt_chart_audio(
    chart: ddcl_datasets.DdclChart,
    corruption: str,
    *,
    seed: int = DEFAULT_GROUNDING_SEED,
    zero_audio_shape_tail: tuple[int, ...] | None = None,
    zero_audio_dtype: npt.DTypeLike | None = None,
) -> ddcl_datasets.DdclChart:
    """Return a chart copy with ``beat_audio`` corrupted and metadata intact.

    When ``chart.beat_activations`` is present, zeros or beat-permutes it in
    lockstep with ``beat_audio``.

    Args:
        chart: Source beat-grid chart.
        corruption: One of :data:`CORRUPTION_KINDS` (``none``, ``shuffle``, ``zeros``).
        seed: RNG seed used when ``corruption == "shuffle"``.
        zero_audio_shape_tail: Optional non-empty trailing ``beat_audio`` shape
            (all dims after ``n_beats``) used with ``zero_audio_dtype`` to
            allocate ``zeros`` for lazy charts without loading ``beat_audio``
            from disk.
        zero_audio_dtype: Optional dtype paired with ``zero_audio_shape_tail``.

    Returns:
        Chart with modified ``beat_audio`` (and ``beat_activations`` if
        present) and identical metadata/targets.

    Raises:
        ValueError: If ``corruption`` is not supported.
    """
    if corruption == "none":
        return chart
    if corruption == "zeros":
        zeroed_act = (
            np.zeros_like(chart.beat_activations)
            if chart.beat_activations is not None
            else None
        )
        zeroed_transient = (
            np.zeros_like(chart.transient_features)
            if chart.transient_features is not None
            else None
        )
        if (
            _is_lazy_empty_chart(chart)
            and zero_audio_shape_tail is not None
            and len(zero_audio_shape_tail) >= 1
            and zero_audio_dtype is not None
        ):
            zeroed_audio = np.zeros(
                (chart.n_beats, *zero_audio_shape_tail), dtype=zero_audio_dtype
            )
        else:
            zeroed_audio = np.zeros_like(chart.beat_audio)
        return dataclasses.replace(
            chart,
            beat_audio=zeroed_audio,
            beat_activations=zeroed_act,
            transient_features=zeroed_transient,
            _beat_audio_loader=None,
            _transient_loader=None,
        )
    if corruption == "shuffle":
        rng = np.random.default_rng(seed)
        audio = chart.beat_audio
        order = rng.permutation(audio.shape[0])
        shuffled_act = (
            chart.beat_activations[order].copy()
            if chart.beat_activations is not None
            else None
        )
        shuffled_transient = (
            chart.transient_features[order].copy()
            if chart.transient_features is not None
            else None
        )
        return dataclasses.replace(
            chart,
            beat_audio=audio[order].copy(),
            beat_activations=shuffled_act,
            transient_features=shuffled_transient,
            _beat_audio_loader=None,
            _transient_loader=None,
        )
    raise ValueError(f"unsupported corruption kind: {corruption!r}")


def prediction_shift_stats(
    baseline_preds: Sequence[np.ndarray],
    other_preds: Sequence[np.ndarray],
    *,
    threshold: float,
) -> tuple[float, float, float]:
    """Compare corrupted slot probabilities and binary decisions against ``none``.

    Args:
        baseline_preds: Uncorrupted ``(n_beats, 48)`` probability arrays.
        other_preds: Corrupted probability arrays aligned with ``baseline_preds``.
        threshold: Occupancy cutoff for binary decisions.

    Returns:
        Tuple ``(mean_abs_prob_delta, slot_flip_rate, occupied_jaccard_distance)``.
    """
    base_all = np.concatenate(
        [np.asarray(arr, dtype=np.float64) for arr in baseline_preds],
        axis=0,
    )
    other_all = np.concatenate(
        [np.asarray(arr, dtype=np.float64) for arr in other_preds],
        axis=0,
    )
    mean_abs_delta = float(np.mean(np.abs(other_all - base_all)))
    base_bin = base_all >= float(threshold)
    other_bin = other_all >= float(threshold)
    flip_rate = float(np.mean(base_bin != other_bin))
    union = int(np.logical_or(base_bin, other_bin).sum())
    if union == 0:
        jaccard_distance = 0.0
    else:
        intersection = int(np.logical_and(base_bin, other_bin).sum())
        jaccard_distance = 1.0 - float(intersection) / float(union)
    return mean_abs_delta, flip_rate, jaccard_distance
