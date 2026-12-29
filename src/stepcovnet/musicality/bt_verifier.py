"""Learned UWO/WCO Bradley-Terry reward-model ensemble for Stage-B reranking.

Implements a lightweight ``K=5`` ensemble of Bradley-Terry pairwise-ranking MLPs
over Klein-4-invariant musicality, acoustic-alignment, ergonomics, and Stage-2A
coherence features (sub-millisecond CPU inference per chart), with Coste et al.
(ICLR 2024) Uncertainty-Weighted Optimization (``UWO``: ``mean - lambda * std``)
and Worst-Case Optimization (``WCO``: ``min``) epistemic-uncertainty penalties.
"""

from __future__ import annotations

import collections
import collections.abc
import math
import os
import pathlib
import tempfile
import threading
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet.core import preset_validators

__all__ = [
    "BTVerifierEnsemble",
    "BT_VERIFIER_FORMAT",
    "BT_VERIFIER_SCHEMA_VERSION",
    "DEFAULT_FEATURE_NAMES",
    "VALID_UNCERTAINTY_MODES",
    "bradley_terry_loss",
    "clear_bt_verifier_cache",
    "compute_linear_baseline_scores",
    "compute_pairwise_metrics",
    "extract_candidate_feature_dict",
    "load_bt_verifier",
    "load_bt_verifier_cached",
    "save_bt_verifier",
    "train_bt_member",
    "validate_bt_verifier_payload",
]

BT_VERIFIER_FORMAT: str = "stepcovnet_bt_verifier_v1"
BT_VERIFIER_SCHEMA_VERSION: int = 1
VALID_UNCERTAINTY_MODES: tuple[str, ...] = (
    preset_validators.VALID_LEARNED_VERIFIER_MODES
)
DEFAULT_FEATURE_NAMES: tuple[str, ...] = (
    "hold_sustain_db",
    "pitch_repeat_jack_lift",
    "same_pitch_jack_rate",
    "diff_pitch_jack_rate",
    "generic_staircase_rate",
    "wandering_tap_frac",
    "viterbi_flow_cost",
    "motif_k4_similarity",
    "motif_k4_lift",
    "jump_accent_lift",
    "fast_single_jack_pct",
    "single_jack_450_pct",
    "two_panel_trill_rate",
    "max_same_panel_streak",
    "mean_step_logp",
    "s2a_kind_logp",
    "s2a_kind_cal_l1",
    "s2a_hold_active_logp",
    "s2a_soft_jump_f1",
    "s2a_soft_hold_f1",
)

# Shipped Config E-F1.2 linear musicality weights for apples-to-apples CV baselines.
_LINEAR_BASELINE_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("hold_sustain_db", 0.8),
    ("pitch_repeat_jack_lift", 0.5),
    ("generic_staircase_rate", -1.0),
    ("mean_step_logp", 0.3),
    ("s2a_kind_logp", 0.3),
    ("s2a_hold_active_logp", 0.5),
    ("s2a_soft_jump_f1", 0.8),
    ("s2a_soft_hold_f1", 0.2),
)

_NORM_STD_FLOOR: float = 1e-6
_ZSCORE_CLIP: float = 6.0


def _validate_positive_int(name: str, value: Any) -> int:
    """Validate that ``value`` is a non-boolean integer ``>= 1``."""
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or int(value) < 1
    ):
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}")
    return int(value)


def _validate_dropout(value: Any) -> float:
    """Validate that ``value`` is a finite float in ``[0.0, 1.0)``."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.number)
    ):
        raise ValueError(f"dropout must be a finite float in [0, 1), got {value!r}")
    fval = float(value)
    if not math.isfinite(fval) or not (0.0 <= fval < 1.0):
        raise ValueError(f"dropout must be a finite float in [0, 1), got {value!r}")
    return fval


def _validate_uncertainty_args(uncertainty_mode: str, uwo_lambda: float) -> float:
    """Validate uncertainty aggregation mode and UWO penalty coefficient."""
    if uncertainty_mode not in VALID_UNCERTAINTY_MODES:
        raise ValueError(
            f"uncertainty_mode must be one of {VALID_UNCERTAINTY_MODES}, "
            f"got {uncertainty_mode!r}"
        )
    if isinstance(uwo_lambda, (bool, np.bool_)):
        raise ValueError(f"uwo_lambda must be a finite float >= 0, got {uwo_lambda!r}")
    lam = float(uwo_lambda)
    if not math.isfinite(lam) or lam < 0.0:
        raise ValueError(f"uwo_lambda must be a finite float >= 0, got {uwo_lambda!r}")
    return lam


def _validate_feature_names(
    feature_names: collections.abc.Sequence[str],
) -> tuple[str, ...]:
    """Validate feature names are non-empty, unique strings."""
    if isinstance(feature_names, (str, bytes)):
        raise ValueError("feature_names must be a sequence of strings, not a bare str")
    out: list[str] = []
    for raw in feature_names:
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"feature name must be a non-empty string, got {raw!r}")
        out.append(raw.strip())
    if not out:
        raise ValueError("feature_names must be non-empty")
    if len(set(out)) != len(out):
        raise ValueError(f"feature_names must be unique, got {out!r}")
    return tuple(out)


class _BTRewardMLP(nn.Module):
    """Compact two-hidden-layer Bradley-Terry scalar reward MLP."""

    def __init__(
        self,
        in_dim: int,
        *,
        hidden_dim: int = 32,
        dropout: float = 0.1,
    ) -> None:
        """Initialize the MLP reward head.

        Args:
            in_dim: Input feature dimension.
            hidden_dim: Hidden layer width.
            dropout: Dropout probability between hidden layers.
        """
        super().__init__()
        self.input_layer = nn.Linear(in_dim, hidden_dim)
        self.net = nn.Sequential(
            nn.SiLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return scalar reward scores of shape ``(B,)`` for input ``(B, D)``."""
        return self.net(self.input_layer(x)).squeeze(-1)


class BTVerifierEnsemble(nn.Module):
    """Ensemble of Bradley-Terry pairwise-ranking MLPs with UWO/WCO scoring.

    Attributes:
        feature_names: Ordered tuple of input feature names.
        n_members: Number of independent ensemble reward MLPs.
        hidden_dim: Hidden width per member MLP.
        dropout: Dropout rate used during member training.
        members: ``nn.ModuleList`` containing ``n_members`` reward MLPs.
        feature_mean: Registered ``(D,)`` normalization mean buffer.
        feature_std: Registered ``(D,)`` normalization std buffer.
    """

    feature_mean: torch.Tensor
    feature_std: torch.Tensor

    def __init__(
        self,
        feature_names: collections.abc.Sequence[str] = DEFAULT_FEATURE_NAMES,
        *,
        n_members: int = 5,
        hidden_dim: int = 32,
        dropout: float = 0.1,
    ) -> None:
        """Construct an uninitialized Bradley-Terry reward ensemble.

        Args:
            feature_names: Ordered unique feature names matching input columns.
            n_members: Number of ensemble members (default ``5``).
            hidden_dim: Hidden layer width per member (default ``32``).
            dropout: Dropout rate between hidden layers (default ``0.1``).
        """
        super().__init__()
        names = _validate_feature_names(feature_names)
        k_val = _validate_positive_int("n_members", n_members)
        h_val = _validate_positive_int("hidden_dim", hidden_dim)
        d_val = _validate_dropout(dropout)
        self.feature_names: tuple[str, ...] = names
        self.n_members: int = k_val
        self.hidden_dim: int = h_val
        self.dropout: float = d_val
        in_dim = len(names)
        self.members = nn.ModuleList(
            [
                _BTRewardMLP(in_dim, hidden_dim=h_val, dropout=d_val)
                for _ in range(k_val)
            ]
        )
        self.register_buffer("feature_mean", torch.zeros(in_dim, dtype=torch.float32))
        self.register_buffer("feature_std", torch.ones(in_dim, dtype=torch.float32))

    def set_normalization(
        self,
        mean: np.ndarray | torch.Tensor,
        std: np.ndarray | torch.Tensor,
    ) -> None:
        """Set validated z-score normalization statistics on the ensemble.

        Args:
            mean: 1D array of per-feature means of length ``len(feature_names)``.
            std: 1D array of positive per-feature stds of length ``len(feature_names)``.

        Raises:
            ValueError: If shapes mismatch or any value is non-finite or non-positive.
        """
        mean_t = torch.as_tensor(mean, dtype=torch.float32).reshape(-1)
        std_t = torch.as_tensor(std, dtype=torch.float32).reshape(-1)
        n_feat = len(self.feature_names)
        if mean_t.numel() != n_feat or std_t.numel() != n_feat:
            raise ValueError(
                f"Expected normalization length {n_feat}, got "
                f"mean={mean_t.numel()}, std={std_t.numel()}"
            )
        if not bool(torch.isfinite(mean_t).all()) or not bool(
            torch.isfinite(std_t).all()
        ):
            raise ValueError("Normalization mean and std must be finite")
        if bool((std_t <= 0.0).any()):
            raise ValueError("Normalization std values must be strictly > 0")
        self.feature_mean.copy_(mean_t.to(self.feature_mean.device))
        self.feature_std.copy_(
            torch.clamp(std_t, min=_NORM_STD_FLOOR).to(self.feature_std.device)
        )

    def standardize(self, features: torch.Tensor) -> torch.Tensor:
        """Impute non-finite entries to the feature mean, z-score, and clip.

        Args:
            features: Feature tensor of shape ``(B, D)``.

        Returns:
            Standardized finite float32 tensor of shape ``(B, D)``.

        Raises:
            ValueError: If ``features`` is not 2D or last dim mismatches schema.
        """
        if features.ndim != 2 or features.shape[1] != len(self.feature_names):
            raise ValueError(
                f"Expected features shape (B, {len(self.feature_names)}), "
                f"got {tuple(features.shape)}"
            )
        x = features.to(device=self.feature_mean.device, dtype=torch.float32)
        mean = self.feature_mean.unsqueeze(0)
        std = self.feature_std.unsqueeze(0)
        clean = torch.where(torch.isfinite(x), x, mean)
        return torch.clamp((clean - mean) / std, min=-_ZSCORE_CLIP, max=_ZSCORE_CLIP)

    def forward_members(self, features: torch.Tensor) -> torch.Tensor:
        """Compute per-member reward predictions of shape ``(K, B)``.

        Args:
            features: Raw feature tensor of shape ``(B, D)``.

        Returns:
            Tensor of shape ``(n_members, B)`` containing each member's reward.
        """
        z = self.standardize(features)
        return torch.stack([member(z) for member in self.members], dim=0)

    def score_rewards(
        self,
        features: torch.Tensor,
        *,
        uncertainty_mode: str = "uwo",
        uwo_lambda: float = 0.5,
    ) -> torch.Tensor:
        """Aggregate ensemble rewards using ``UWO``, ``WCO``, or ``mean``.

        Args:
            features: Raw feature tensor of shape ``(B, D)``.
            uncertainty_mode: One of ``("uwo", "wco", "mean")``.
            uwo_lambda: Non-negative epistemic std penalty for ``UWO`` mode.

        Returns:
            Aggregated scalar reward tensor of shape ``(B,)``.
        """
        lam = _validate_uncertainty_args(uncertainty_mode, uwo_lambda)
        member_r = self.forward_members(features)
        if member_r.shape[1] == 0:
            return torch.empty((0,), dtype=member_r.dtype, device=member_r.device)
        mean_r = member_r.mean(dim=0)
        if uncertainty_mode == "mean":
            return mean_r
        if uncertainty_mode == "wco":
            return member_r.min(dim=0).values
        std_r = member_r.std(dim=0, unbiased=False)
        return mean_r - lam * std_r

    def score_feature_matrix(
        self,
        features: np.ndarray,
        *,
        uncertainty_mode: str = "uwo",
        uwo_lambda: float = 0.5,
    ) -> np.ndarray:
        """Run inference on a ``(B, D)`` NumPy matrix and return float64 scores."""
        arr = np.asarray(features, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != len(self.feature_names):
            raise ValueError(
                f"Expected feature matrix shape (B, {len(self.feature_names)}), "
                f"got {arr.shape}"
            )
        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                scores = self.score_rewards(
                    torch.from_numpy(arr),
                    uncertainty_mode=uncertainty_mode,
                    uwo_lambda=uwo_lambda,
                )
        finally:
            if was_training:
                self.train()
        return scores.cpu().numpy().astype(np.float64, copy=False)

    def score_feature_dicts(
        self,
        rows: collections.abc.Sequence[collections.abc.Mapping[str, float | None]],
        *,
        uncertainty_mode: str = "uwo",
        uwo_lambda: float = 0.5,
    ) -> np.ndarray:
        """Score a sequence of feature mappings aligned with ``feature_names``."""
        mat = rows_to_feature_matrix(rows, self.feature_names)
        return self.score_feature_matrix(
            mat, uncertainty_mode=uncertainty_mode, uwo_lambda=uwo_lambda
        )


def rows_to_feature_matrix(
    rows: collections.abc.Sequence[collections.abc.Mapping[str, float | None]],
    feature_names: collections.abc.Sequence[str] = DEFAULT_FEATURE_NAMES,
) -> np.ndarray:
    """Pack feature dictionaries into a float32 ``(N, D)`` matrix (missing -> NaN)."""
    names = _validate_feature_names(feature_names)
    mat = np.full((len(rows), len(names)), np.nan, dtype=np.float32)
    for row_idx, row in enumerate(rows):
        for col_idx, name in enumerate(names):
            raw = row.get(name)
            if raw is None:
                continue
            fval = float(raw)
            if math.isfinite(fval):
                mat[row_idx, col_idx] = fval
    return mat


def _opt_float(obj: Any, attr: str) -> float | None:
    """Read an optional finite float attribute from ``obj``."""
    if obj is None:
        return None
    raw = getattr(obj, attr, None)
    if raw is None:
        return None
    fval = float(raw)
    return fval if math.isfinite(fval) else None


def extract_candidate_feature_dict(score_item: Any) -> dict[str, float | None]:
    """Extract Klein-4-invariant verifier features from a candidate score record.

    Args:
        score_item: Object exposing ``metrics``, ``s2a_stats``, ergonomics, and
            ``mean_step_logp`` fields (such as ``CandidateMusicalityScore``).

    Returns:
        Dictionary keyed by :data:`DEFAULT_FEATURE_NAMES` with optional floats.
    """
    ms = getattr(score_item, "metrics", None)
    s2 = getattr(score_item, "s2a_stats", None)
    return {
        "hold_sustain_db": _opt_float(ms, "hold_sustain_db"),
        "pitch_repeat_jack_lift": _opt_float(ms, "pitch_repeat_jack_lift"),
        "same_pitch_jack_rate": _opt_float(ms, "same_pitch_jack_rate"),
        "diff_pitch_jack_rate": _opt_float(ms, "diff_pitch_jack_rate"),
        "generic_staircase_rate": _opt_float(ms, "generic_staircase_rate"),
        "wandering_tap_frac": _opt_float(ms, "wandering_tap_frac"),
        "viterbi_flow_cost": _opt_float(ms, "viterbi_flow_cost"),
        "motif_k4_similarity": _opt_float(ms, "motif_k4_similarity"),
        "motif_k4_lift": _opt_float(ms, "motif_k4_lift"),
        "jump_accent_lift": _opt_float(ms, "jump_accent_lift"),
        "fast_single_jack_pct": _opt_float(score_item, "fast_single_jack_pct"),
        "single_jack_450_pct": _opt_float(score_item, "single_jack_450_pct"),
        "two_panel_trill_rate": _opt_float(score_item, "two_panel_trill_rate"),
        "max_same_panel_streak": _opt_float(score_item, "max_same_panel_streak"),
        "mean_step_logp": _opt_float(score_item, "mean_step_logp"),
        "s2a_kind_logp": _opt_float(s2, "kind_logp"),
        "s2a_kind_cal_l1": _opt_float(s2, "kind_cal_l1"),
        "s2a_hold_active_logp": _opt_float(s2, "hold_active_logp"),
        "s2a_soft_jump_f1": _opt_float(s2, "soft_jump_f1"),
        "s2a_soft_hold_f1": _opt_float(s2, "soft_hold_f1"),
    }


def compute_linear_baseline_scores(
    rows: collections.abc.Sequence[collections.abc.Mapping[str, float | None]],
) -> np.ndarray:
    """Compute the shipped Config E-F1.2 linear reward subset on feature rows."""
    scores = np.zeros((len(rows),), dtype=np.float64)
    for row_idx, row in enumerate(rows):
        total = 0.0
        for name, weight in _LINEAR_BASELINE_WEIGHTS:
            raw = row.get(name)
            if raw is None:
                continue
            fval = float(raw)
            if math.isfinite(fval):
                total += weight * fval
        scores[row_idx] = total
    return scores


def bradley_terry_loss(
    r_win: torch.Tensor,
    r_lose: torch.Tensor,
) -> torch.Tensor:
    """Return mean pairwise Bradley-Terry loss ``-log sigmoid(r_win - r_lose)``."""
    return nn_func.softplus(-(r_win - r_lose)).mean()


def compute_pairwise_metrics(
    score_win: np.ndarray,
    score_lose: np.ndarray,
) -> dict[str, float]:
    """Compute pairwise ranking accuracy and symmetric ROC AUROC with tie handling.

    Args:
        score_win: 1D array of predicted scores for preferred items.
        score_lose: 1D array of predicted scores for dispreferred items.

    Returns:
        Dictionary with ``pairwise_acc`` and ``auroc`` in ``[0.0, 1.0]``.

    Raises:
        ValueError: If input shapes mismatch or are not 1D.
    """
    w = np.asarray(score_win, dtype=np.float64).reshape(-1)
    lo = np.asarray(score_lose, dtype=np.float64).reshape(-1)
    if w.size != lo.size:
        raise ValueError(f"score_win ({w.size}) and score_lose ({lo.size}) mismatch")
    if w.size == 0:
        return {"pairwise_acc": 0.5, "auroc": 0.5}
    diff = w - lo
    acc = float(np.mean((diff > 0.0).astype(np.float64) + 0.5 * (diff == 0.0)))
    # Symmetric Mann-Whitney U over pairwise margins [d, -d] vs labels [1, 0].
    pos = diff
    neg = -diff
    # Exact O(N log N) rank-based tie-aware AUROC.
    vals = np.concatenate([pos, neg])
    order = np.argsort(vals, kind="mergesort")
    sorted_vals = vals[order]
    n_tot = sorted_vals.size
    ranks = np.empty((n_tot,), dtype=np.float64)
    start = 0
    while start < n_tot:
        end = start + 1
        while end < n_tot and sorted_vals[end] == sorted_vals[start]:
            end += 1
        avg_rank = 0.5 * (start + 1 + end)
        ranks[order[start:end]] = avg_rank
        start = end
    n_pos = pos.size
    rank_sum_pos = float(np.sum(ranks[:n_pos]))
    u_stat = rank_sum_pos - 0.5 * float(n_pos * (n_pos + 1))
    auroc = float(u_stat / float(n_pos * n_pos))
    return {"pairwise_acc": acc, "auroc": auroc}


def train_bt_member(
    x_win_std: torch.Tensor,
    x_lose_std: torch.Tensor,
    *,
    hidden_dim: int = 32,
    dropout: float = 0.1,
    epochs: int = 200,
    lr: float = 1e-2,
    weight_decay: float = 1e-2,
    seed: int = 0,
) -> _BTRewardMLP:
    """Train a single Bradley-Terry MLP member on standardized paired features.

    Args:
        x_win_std: Standardized ``(N, D)`` preferred feature tensor.
        x_lose_std: Standardized ``(N, D)`` dispreferred feature tensor.
        hidden_dim: Hidden width per layer.
        dropout: Dropout rate during training.
        epochs: Full-batch optimization epochs.
        lr: Peak AdamW learning rate.
        weight_decay: AdamW weight decay.
        seed: Deterministic Torch RNG seed.

    Returns:
        Trained :class:`_BTRewardMLP` switched to ``eval()`` mode.
    """
    torch.manual_seed(int(seed))
    member = _BTRewardMLP(
        int(x_win_std.shape[1]),
        hidden_dim=_validate_positive_int("hidden_dim", hidden_dim),
        dropout=_validate_dropout(dropout),
    )
    optimizer = torch.optim.AdamW(
        member.parameters(), lr=float(lr), weight_decay=float(weight_decay)
    )
    n_epochs = _validate_positive_int("epochs", epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
    member.train()
    for _ in range(n_epochs):
        optimizer.zero_grad(set_to_none=True)
        r_win = member(x_win_std)
        r_lose = member(x_lose_std)
        loss = bradley_terry_loss(r_win, r_lose)
        loss.backward()
        optimizer.step()
        scheduler.step()
    member.eval()
    return member


def fold_member_normalization(
    member: _BTRewardMLP,
    src_mean: np.ndarray,
    src_std: np.ndarray,
    dst_mean: np.ndarray,
    dst_std: np.ndarray,
) -> None:
    """Re-parameterize a member's first linear layer from source to global z-score.

    Preserves exact predictions (up to float32 rounding and z-clip boundaries)
    when all fold-trained members share one saved ``(feature_mean, feature_std)``.
    """
    first = member.input_layer
    s_mean = torch.as_tensor(src_mean, dtype=torch.float32)
    s_std = torch.clamp(
        torch.as_tensor(src_std, dtype=torch.float32), min=_NORM_STD_FLOOR
    )
    d_mean = torch.as_tensor(dst_mean, dtype=torch.float32)
    d_std = torch.clamp(
        torch.as_tensor(dst_std, dtype=torch.float32), min=_NORM_STD_FLOOR
    )
    scale = d_std / s_std
    shift = (d_mean - s_mean) / s_std
    with torch.no_grad():
        new_weight = first.weight * scale.unsqueeze(0)
        new_bias = first.bias + first.weight @ shift
        first.weight.copy_(new_weight)
        first.bias.copy_(new_bias)


def validate_bt_verifier_payload(payload: collections.abc.Mapping[str, Any]) -> None:
    """Validate serialized checkpoint schema, normalization stats, and weights.

    Args:
        payload: Loaded dictionary from ``torch.load(..., weights_only=True)``.

    Raises:
        ValueError: If format, schema version, feature names, hyperparameters,
            normalization buffers, or state_dict tensors fail validation.
    """
    if payload.get("format") != BT_VERIFIER_FORMAT:
        raise ValueError(
            f"Unsupported BT verifier format {payload.get('format')!r}; "
            f"expected {BT_VERIFIER_FORMAT!r}"
        )
    if payload.get("schema_version") != BT_VERIFIER_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported BT verifier schema_version {payload.get('schema_version')!r}; "
            f"expected {BT_VERIFIER_SCHEMA_VERSION}"
        )
    names = _validate_feature_names(payload.get("feature_names", ()))
    n_members = _validate_positive_int("n_members", payload.get("n_members"))
    hidden_dim = _validate_positive_int("hidden_dim", payload.get("hidden_dim"))
    dropout = _validate_dropout(payload.get("dropout"))
    mean_t = payload.get("feature_mean")
    std_t = payload.get("feature_std")
    if not isinstance(mean_t, torch.Tensor) or not isinstance(std_t, torch.Tensor):
        raise ValueError("feature_mean and feature_std must be torch.Tensor values")
    if mean_t.ndim != 1 or std_t.ndim != 1:
        raise ValueError("feature_mean and feature_std must be 1D tensors")
    if mean_t.numel() != len(names) or std_t.numel() != len(names):
        raise ValueError(
            f"Normalization dim mismatch: mean={mean_t.numel()}, "
            f"std={std_t.numel()}, n_features={len(names)}"
        )
    if not bool(torch.isfinite(mean_t).all()) or not bool(torch.isfinite(std_t).all()):
        raise ValueError("Checkpoint feature_mean/feature_std contain NaN or Inf")
    if bool((std_t <= 0.0).any()):
        raise ValueError("Checkpoint feature_std values must be strictly > 0")

    state_dict = payload.get("state_dict")
    if not isinstance(state_dict, collections.abc.Mapping):
        raise ValueError("Checkpoint state_dict must be a mapping")
    template = BTVerifierEnsemble(
        names, n_members=n_members, hidden_dim=hidden_dim, dropout=dropout
    ).state_dict()
    if set(state_dict.keys()) != set(template.keys()):
        raise ValueError(
            "Checkpoint state_dict keys do not match ensemble architecture"
        )
    for key, ref_tensor in template.items():
        tensor = state_dict[key]
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"state_dict[{key!r}] must be a torch.Tensor")
        if tuple(tensor.shape) != tuple(ref_tensor.shape):
            raise ValueError(
                f"state_dict[{key!r}] shape {tuple(tensor.shape)} != "
                f"expected {tuple(ref_tensor.shape)}"
            )
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"state_dict[{key!r}] contains NaN or Inf")


def save_bt_verifier(
    ensemble: BTVerifierEnsemble,
    path: str | pathlib.Path,
    *,
    metadata: collections.abc.Mapping[str, Any] | None = None,
) -> pathlib.Path:
    """Atomically save a :class:`BTVerifierEnsemble` checkpoint (safe for ``weights_only``).

    Args:
        ensemble: Trained ensemble module to serialize.
        path: Destination checkpoint path.
        metadata: Optional JSON-like dict of primitive training/CV metadata.

    Returns:
        Resolved output path.
    """
    out_path = pathlib.Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format": BT_VERIFIER_FORMAT,
        "schema_version": BT_VERIFIER_SCHEMA_VERSION,
        "feature_names": list(ensemble.feature_names),
        "n_members": int(ensemble.n_members),
        "hidden_dim": int(ensemble.hidden_dim),
        "dropout": float(ensemble.dropout),
        "feature_mean": ensemble.feature_mean.detach().cpu().float(),
        "feature_std": ensemble.feature_std.detach().cpu().float(),
        "state_dict": {
            k: v.detach().cpu().clone() for k, v in ensemble.state_dict().items()
        },
        "metadata": dict(metadata) if metadata is not None else {},
    }
    validate_bt_verifier_payload(payload)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(out_path.parent),
        prefix=f".{out_path.stem}.",
        suffix=".tmp.pt",
    )
    tmp_path = pathlib.Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            torch.save(payload, handle)
        tmp_path.replace(out_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return out_path.resolve()


def load_bt_verifier(
    path: str | pathlib.Path,
    *,
    map_location: str = "cpu",
) -> tuple[BTVerifierEnsemble, dict[str, Any]]:
    """Safely load and validate a :class:`BTVerifierEnsemble` checkpoint.

    Uses ``torch.load(..., weights_only=True)`` exclusively.

    Args:
        path: Checkpoint file path.
        map_location: Target device string (default ``"cpu"``).

    Returns:
        Tuple ``(ensemble, metadata)`` with the ensemble in ``eval()`` mode.

    Raises:
        ValueError: If the checkpoint fails schema, finiteness, or shape checks.
    """
    resolved = pathlib.Path(path)
    payload = torch.load(resolved, map_location=map_location, weights_only=True)
    if not isinstance(payload, collections.abc.Mapping):
        raise ValueError("BT verifier checkpoint payload must be a mapping")
    validate_bt_verifier_payload(payload)
    ensemble = BTVerifierEnsemble(
        payload["feature_names"],
        n_members=int(payload["n_members"]),
        hidden_dim=int(payload["hidden_dim"]),
        dropout=float(payload["dropout"]),
    )
    ensemble.load_state_dict(payload["state_dict"], strict=True)
    ensemble.set_normalization(payload["feature_mean"], payload["feature_std"])
    ensemble.eval()
    raw_meta = payload.get("metadata")
    metadata = dict(raw_meta) if isinstance(raw_meta, collections.abc.Mapping) else {}
    return ensemble, metadata


_BT_CACHE_LOCK = threading.Lock()
_BT_CACHE_MAX_ENTRIES: int = 16
_BT_VERIFIER_CACHE: collections.OrderedDict[
    tuple[str, int, int, str], tuple[BTVerifierEnsemble, dict[str, Any]]
] = collections.OrderedDict()


def clear_bt_verifier_cache() -> None:
    """Clear the process-local ``load_bt_verifier_cached`` checkpoint cache."""
    with _BT_CACHE_LOCK:
        _BT_VERIFIER_CACHE.clear()


def load_bt_verifier_cached(
    path: str | pathlib.Path,
    *,
    map_location: str = "cpu",
    max_entries: int = _BT_CACHE_MAX_ENTRIES,
) -> tuple[BTVerifierEnsemble, dict[str, Any]]:
    """Load a :class:`BTVerifierEnsemble` once per ``(resolved_path, mtime, size, device)``.

    Calls :func:`load_bt_verifier` on cache miss, evicts superseded stat entries
    for the same resolved path, caps total cached checkpoints with LRU eviction,
    and returns a shallow copy of ``metadata`` so callers cannot mutate the cache.
    """
    cap = _validate_positive_int("max_entries", max_entries)
    resolved = pathlib.Path(path).resolve()
    stat = resolved.stat()
    resolved_str = str(resolved)
    dev_str = str(map_location)
    key = (resolved_str, int(stat.st_mtime_ns), int(stat.st_size), dev_str)
    with _BT_CACHE_LOCK:
        cached = _BT_VERIFIER_CACHE.get(key)
        if cached is not None:
            _BT_VERIFIER_CACHE.move_to_end(key)
            return cached[0], dict(cached[1])
    loaded = load_bt_verifier(resolved, map_location=map_location)
    with _BT_CACHE_LOCK:
        stale_keys = [
            existing
            for existing in _BT_VERIFIER_CACHE
            if existing[0] == resolved_str
            and existing[3] == dev_str
            and existing != key
        ]
        for stale in stale_keys:
            del _BT_VERIFIER_CACHE[stale]
        _BT_VERIFIER_CACHE[key] = (loaded[0], dict(loaded[1]))
        _BT_VERIFIER_CACHE.move_to_end(key)
        while len(_BT_VERIFIER_CACHE) > cap:
            _BT_VERIFIER_CACHE.popitem(last=False)
    return loaded[0], dict(loaded[1])
