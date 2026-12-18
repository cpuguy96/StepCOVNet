"""PyTorch and NumPy metrics for StepMania arrow distribution and chart validity."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from stepcovnet.core import constants

_N_NOTE_KINDS = 6
_EPS = 1e-7


def _to_tensor(
    value: torch.Tensor | np.ndarray | Any, dtype: torch.dtype
) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.to(dtype=dtype)
    return torch.as_tensor(np.asarray(value), dtype=dtype)


def _build_arrow_note_kind_table() -> torch.Tensor:
    """Build lookup table mapping arrow code (0..255) to note kind (0..5)."""
    table: list[int] = []
    for n in range(constants.N_ARROW_TYPES):
        d0 = (n // 64) % 4
        d1 = (n // 16) % 4
        d2 = (n // 4) % 4
        d3 = n % 4
        n1 = int(d0 == 1) + int(d1 == 1) + int(d2 == 1) + int(d3 == 1)
        n2 = int(d0 == 2) + int(d1 == 2) + int(d2 == 2) + int(d3 == 2)
        n3 = int(d0 == 3) + int(d1 == 3) + int(d2 == 3) + int(d3 == 3)
        if n == 0:
            kind = 0
        elif n2 >= 1 and n3 >= 1:
            kind = 5
        elif n2 >= 1:
            kind = 3
        elif n3 >= 1:
            kind = 4
        elif n1 == 1:
            kind = 1
        elif n1 >= 2:
            kind = 2
        else:
            kind = 0
        table.append(kind)
    return torch.tensor(table, dtype=torch.long)


_ARROW_NOTE_KIND_TABLE = _build_arrow_note_kind_table()
_ARROW_CODES_256 = np.arange(constants.N_ARROW_TYPES, dtype=np.int32)
_ARROW_TO_DIGITS_TABLE = np.stack(
    (
        (_ARROW_CODES_256 >> 6) & 3,
        (_ARROW_CODES_256 >> 4) & 3,
        (_ARROW_CODES_256 >> 2) & 3,
        _ARROW_CODES_256 & 3,
    ),
    axis=1,
).astype(np.int8)


def _jsd_match_from_counts(
    pred_counts: np.ndarray, true_counts: np.ndarray, eps: float = _EPS
) -> float:
    p = pred_counts / (float(np.sum(pred_counts)) + eps)
    q = true_counts / (float(np.sum(true_counts)) + eps)
    m = 0.5 * (p + q)
    kl_p = float(np.sum(p * (np.log(p + eps) - np.log(m + eps))))
    kl_q = float(np.sum(q * (np.log(q + eps) - np.log(m + eps))))
    return float(1.0 - 0.5 * (kl_p + kl_q))


class _BaseArrowJsdMetric:
    """Shared base for ``1 - JSD`` histogram metrics over predicted arrow codes.

    Attributes:
        ignore_class: Padding class excluded from counts.
        name: Metric display name.
        pred_counts: Accumulated predicted bin histogram.
        true_counts: Accumulated ground-truth bin histogram.
    """

    def __init__(
        self,
        num_bins: int,
        *,
        ignore_class: int = constants.ARROW_PADDING_CLASS,
        name: str,
    ) -> None:
        self._num_bins = int(num_bins)
        self.ignore_class = int(ignore_class)
        self.name = name
        self.eps = _EPS
        self.pred_counts = np.zeros(self._num_bins, dtype=np.float64)
        self.true_counts = np.zeros(self._num_bins, dtype=np.float64)

    def _accumulate_histograms(
        self,
        true_codes: np.ndarray,
        pred_codes: np.ndarray,
        *,
        lookup_table: np.ndarray | None = None,
    ) -> None:
        true_indices = (
            lookup_table[true_codes] if lookup_table is not None else true_codes
        )
        pred_indices = (
            lookup_table[pred_codes] if lookup_table is not None else pred_codes
        )
        self.true_counts += np.bincount(true_indices, minlength=self._num_bins)
        self.pred_counts += np.bincount(pred_indices, minlength=self._num_bins)

    def _update_histograms(
        self,
        y_true: torch.Tensor | np.ndarray,
        y_pred: torch.Tensor | np.ndarray,
        *,
        max_code: int,
        lookup_table: np.ndarray | None = None,
    ) -> None:
        if isinstance(y_true, torch.Tensor):
            yt_t = y_true.detach()
            if yt_t.dtype != torch.long:
                yt_t = yt_t.to(dtype=torch.long)
            yt = yt_t.cpu().numpy()
        else:
            yt = np.asarray(y_true, dtype=np.int64)
        mask = yt != self.ignore_class
        if not np.any(mask):
            return
        if isinstance(y_pred, torch.Tensor):
            pred_argmax = y_pred.detach().argmax(dim=-1).cpu().numpy()
        else:
            pred_argmax = np.argmax(np.asarray(y_pred), axis=-1)
        true_codes = np.clip(yt[mask], 0, max_code)
        pred_codes = np.clip(pred_argmax[mask], 0, max_code)
        self._accumulate_histograms(true_codes, pred_codes, lookup_table=lookup_table)

    def result(self) -> float:
        """Return ``1 - JSD`` over accumulated histograms."""
        return _jsd_match_from_counts(self.pred_counts, self.true_counts, self.eps)

    def reset_state(self) -> None:
        """Reset accumulated histograms."""
        self.pred_counts.fill(0.0)
        self.true_counts.fill(0.0)


class ArrowDistributionMatchMetric(_BaseArrowJsdMetric):
    """Measures ``1 - JSD`` between predicted and ground-truth arrow distributions.

    Attributes:
        num_classes: Number of arrow classes.
        ignore_class: Padding class excluded from counts.
        name: Metric name.
        pred_counts: Accumulated predicted class histogram.
        true_counts: Accumulated ground-truth class histogram.
    """

    def __init__(
        self,
        num_classes: int = constants.N_ARROW_TYPES,
        ignore_class: int = constants.ARROW_PADDING_CLASS,
        name: str = "arrow_dist_match",
    ) -> None:
        self.num_classes = int(num_classes)
        super().__init__(self.num_classes, ignore_class=ignore_class, name=name)

    def update_state(
        self,
        y_true: torch.Tensor | np.ndarray,
        y_pred: torch.Tensor | np.ndarray,
        sample_weight: Any = None,
    ) -> None:
        """Accumulate class histograms over valid (non-padding) positions.

        Args:
            y_true: Ground truth arrow indices ``(B, S)``.
            y_pred: Predicted probabilities/logits ``(B, S, num_classes)``.
            sample_weight: Unused optional sample weight.
        """
        del sample_weight
        self._update_histograms(y_true, y_pred, max_code=self.num_classes - 1)

    def get_config(self) -> dict[str, Any]:
        """Return serializable metric configuration."""
        return {
            "name": self.name,
            "num_classes": self.num_classes,
            "ignore_class": self.ignore_class,
        }


class ArrowNoteKindDistributionMetric(_BaseArrowJsdMetric):
    """Measures ``1 - JSD`` over the 6 StepMania note-kind categories.

    Attributes:
        num_note_kinds: Number of note-kind categories (default 6).
        ignore_class: Padding class excluded from counts.
        name: Metric name.
        pred_counts: Accumulated predicted note-kind counts.
        true_counts: Accumulated true note-kind counts.
    """

    def __init__(
        self,
        num_note_kinds: int = _N_NOTE_KINDS,
        ignore_class: int = constants.ARROW_PADDING_CLASS,
        name: str = "arrow_note_kind_dist_match",
    ) -> None:
        self.num_note_kinds = int(num_note_kinds)
        super().__init__(self.num_note_kinds, ignore_class=ignore_class, name=name)

    def update_state(
        self,
        y_true: torch.Tensor | np.ndarray,
        y_pred: torch.Tensor | np.ndarray,
        sample_weight: Any = None,
    ) -> None:
        """Accumulate note-kind histograms over valid positions.

        Args:
            y_true: Ground truth arrow indices ``(B, S)``.
            y_pred: Predicted probabilities/logits ``(B, S, N_ARROW_TYPES)``.
            sample_weight: Unused optional sample weight.
        """
        del sample_weight
        self._update_histograms(
            y_true,
            y_pred,
            max_code=constants.N_ARROW_TYPES - 1,
            lookup_table=_ARROW_NOTE_KIND_TABLE.numpy(),
        )

    def get_config(self) -> dict[str, Any]:
        """Return serializable metric configuration."""
        return {
            "name": self.name,
            "num_note_kinds": self.num_note_kinds,
            "ignore_class": self.ignore_class,
        }


def compute_chart_validity_violations(
    arrow_codes: np.ndarray,
    *,
    max_examples: int = 5,
) -> tuple[int, int, list[tuple[int, int, str]]]:
    """Check chart validity on a 1D sequence of arrow codes (0..255).

    Args:
        arrow_codes: 1D array of integer arrow codes, shape ``(seq_len,)``.
        max_examples: Maximum number of example violations to return.

    Returns:
        ``(num_violations, num_hold_ends, examples)``.
    """
    codes = np.asarray(arrow_codes, dtype=np.int32).ravel()
    seq_len = int(codes.size)
    if seq_len == 0:
        return 0, 0, []
    clipped = np.clip(codes, 0, 255)
    digits = _ARROW_TO_DIGITS_TABLE[clipped]
    violations = 0
    hold_ends = 0
    examples: list[tuple[int, int, str]] = []
    for c in range(4):
        col = digits[:, c]
        nz_idx = np.flatnonzero(col)
        if nz_idx.size == 0:
            continue
        nz_vals = col[nz_idx].tolist()
        nz_pos = nz_idx.tolist()
        run = 0
        for i, d in zip(nz_pos, nz_vals, strict=True):
            if d == 2:
                if run >= 1:
                    violations += 1
                    if len(examples) < max_examples:
                        examples.append((i, c, "nested_hold"))
                run += 1
            elif d == 3:
                hold_ends += 1
                if run < 1:
                    violations += 1
                    if len(examples) < max_examples:
                        examples.append((i, c, "unmatched_3"))
                else:
                    run -= 1
            elif d == 1 and run >= 1:
                violations += 1
                if len(examples) < max_examples:
                    examples.append((i, c, "tap_during_hold"))
        if run > 0:
            violations += 1
            if len(examples) < max_examples:
                examples.append((seq_len - 1, c, "unterminated_hold"))
    return int(violations), int(hold_ends), examples


__all__ = [
    "ArrowDistributionMatchMetric",
    "ArrowNoteKindDistributionMetric",
    "compute_chart_validity_violations",
]
