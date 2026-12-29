"""Pack-grouped 5-fold CV trainer CLI for the learned Bradley-Terry verifier.

Enforces ``ood_firewall.assert_inner_search_allowed`` on every input path,
output path, metadata field, and pack identifier so Blind OOD splits can never
enter verifier training.
"""

from __future__ import annotations

import argparse
import collections.abc
import json
import pathlib
from typing import Any

import numpy as np
import torch

from stepcovnet.core import ood_firewall
from stepcovnet.musicality import bt_verifier

__all__ = [
    "build_parser",
    "load_paired_dataset",
    "main",
    "train_pack_grouped_bt_cv",
]

_NORM_STD_FLOOR: float = 1e-6
_ZSCORE_CLIP: float = 6.0


def _assert_path_allowed(raw_path: str | pathlib.Path, *, context: str) -> pathlib.Path:
    """Validate raw and symlink-resolved paths clear the Blind OOD firewall."""
    path_obj = pathlib.Path(raw_path)
    ood_firewall.assert_inner_search_allowed(path_obj, context=context)
    resolved = path_obj.resolve()
    ood_firewall.assert_inner_search_allowed(resolved, context=f"{context}.resolved")
    return resolved


def _assert_nested_allowed(obj: Any, *, context: str) -> None:
    """Recursively validate all string values clear the Blind OOD firewall."""
    if isinstance(obj, (str, pathlib.Path)):
        ood_firewall.assert_inner_search_allowed(obj, context=context)
    elif isinstance(obj, collections.abc.Mapping):
        ood_firewall.assert_inner_search_allowed_payload(obj, source=context)
        for key, val in obj.items():
            _assert_nested_allowed(val, context=f"{context}.{key}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _assert_nested_allowed(item, context=f"{context}[{idx}]")


def _validate_pack_names(packs: collections.abc.Sequence[str]) -> tuple[str, ...]:
    """Validate pack names are non-empty and clear the Blind OOD firewall."""
    out: list[str] = []
    for idx, raw in enumerate(packs):
        pack = str(raw).strip()
        if not pack:
            raise ValueError(f"Empty pack name at pair index {idx}")
        ood_firewall.assert_inner_search_allowed(pack, context=f"packs[{idx}]")
        out.append(pack)
    return tuple(out)


def _load_json_pairs(
    path: pathlib.Path,
) -> tuple[
    np.ndarray,
    np.ndarray,
    tuple[str, ...],
    tuple[str, ...],
    list[dict[str, float | None]],
    list[dict[str, float | None]],
]:
    """Load paired feature JSON records and enforce the Blind OOD firewall."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, collections.abc.Mapping):
        raise ValueError("JSON paired dataset must be a top-level object")
    ood_firewall.assert_inner_search_allowed_payload(payload, source=path)
    for key, val in payload.items():
        if key != "pairs":
            _assert_nested_allowed(val, context=f"{path}.{key}")
    pairs = payload.get("pairs")
    if not isinstance(pairs, list) or not pairs:
        raise ValueError("JSON paired dataset must contain a non-empty 'pairs' list")
    raw_names = payload.get("feature_names")
    feat_names = (
        tuple(str(n) for n in raw_names)
        if isinstance(raw_names, list) and raw_names
        else bt_verifier.DEFAULT_FEATURE_NAMES
    )
    packs: list[str] = []
    win_rows: list[dict[str, float | None]] = []
    lose_rows: list[dict[str, float | None]] = []
    for idx, item in enumerate(pairs):
        if not isinstance(item, collections.abc.Mapping):
            raise ValueError(f"pairs[{idx}] must be an object")
        ood_firewall.assert_inner_search_allowed_payload(
            item, source=f"{path}#pairs[{idx}]"
        )
        for key, val in item.items():
            if key not in ("win", "lose"):
                _assert_nested_allowed(val, context=f"{path}#pairs[{idx}].{key}")
        win_obj = item.get("win")
        lose_obj = item.get("lose")
        if not isinstance(win_obj, collections.abc.Mapping) or not isinstance(
            lose_obj, collections.abc.Mapping
        ):
            raise ValueError(f"pairs[{idx}] must contain 'win' and 'lose' mappings")
        packs.append(str(item.get("pack", "")))
        win_rows.append(dict(win_obj))
        lose_rows.append(dict(lose_obj))
    pack_tuple = _validate_pack_names(packs)
    x_win = bt_verifier.rows_to_feature_matrix(win_rows, feat_names)
    x_lose = bt_verifier.rows_to_feature_matrix(lose_rows, feat_names)
    return x_win, x_lose, pack_tuple, feat_names, win_rows, lose_rows


def _matrix_to_rows(
    mat: np.ndarray,
    feat_names: tuple[str, ...],
) -> list[dict[str, float | None]]:
    """Convert an ``(N, D)`` feature matrix into mappings for baseline scoring."""
    rows: list[dict[str, float | None]] = []
    for row in mat:
        rows.append(
            {
                name: float(val) if np.isfinite(val) else None
                for name, val in zip(feat_names, row, strict=True)
            }
        )
    return rows


def _load_npz_pairs(
    path: pathlib.Path,
) -> tuple[
    np.ndarray,
    np.ndarray,
    tuple[str, ...],
    tuple[str, ...],
    list[dict[str, float | None]],
    list[dict[str, float | None]],
]:
    """Load paired feature NPZ arrays and enforce the Blind OOD firewall."""
    with np.load(path, allow_pickle=False) as data:
        required = {"win", "lose", "packs"}
        missing = sorted(required - set(data.files))
        if missing:
            raise ValueError(f"NPZ paired dataset missing required arrays: {missing}")
        if "metadata_json" in data.files:
            meta_raw = json.loads(str(data["metadata_json"].item()))
            _assert_nested_allowed(meta_raw, context=f"{path}.metadata_json")
        x_win = np.asarray(data["win"], dtype=np.float32)
        x_lose = np.asarray(data["lose"], dtype=np.float32)
        packs_raw = [str(p) for p in data["packs"].tolist()]
        if "feature_names" in data.files:
            feat_names = tuple(str(n) for n in data["feature_names"].tolist())
        else:
            feat_names = bt_verifier.DEFAULT_FEATURE_NAMES
    if x_win.ndim != 2 or x_lose.shape != x_win.shape:
        raise ValueError(
            f"NPZ win/lose shape mismatch: win={x_win.shape}, lose={x_lose.shape}"
        )
    if x_win.shape[1] != len(feat_names):
        raise ValueError(
            f"NPZ feature dim {x_win.shape[1]} != len(feature_names) {len(feat_names)}"
        )
    if x_win.shape[0] != len(packs_raw):
        raise ValueError(
            f"NPZ packs length {len(packs_raw)} != number of pairs {x_win.shape[0]}"
        )
    if x_win.shape[0] == 0:
        raise ValueError("NPZ paired dataset must contain at least one pair")
    pack_tuple = _validate_pack_names(packs_raw)
    win_rows = _matrix_to_rows(x_win, feat_names)
    lose_rows = _matrix_to_rows(x_lose, feat_names)
    return x_win, x_lose, pack_tuple, feat_names, win_rows, lose_rows


def load_paired_dataset(
    path: str | pathlib.Path,
) -> tuple[
    np.ndarray,
    np.ndarray,
    tuple[str, ...],
    tuple[str, ...],
    list[dict[str, float | None]],
    list[dict[str, float | None]],
]:
    """Load General-ID paired verifier features from JSON or NPZ safely.

    Args:
        path: Path to a ``.json`` or ``.npz`` paired feature dataset.

    Returns:
        Tuple ``(x_win, x_lose, packs, feature_names, win_rows, lose_rows)``.

    Raises:
        ValueError: If file suffix is unsupported or dataset schema is invalid.
        stepcovnet.core.ood_firewall.BlindOODFirewallError: On any Blind OOD target.
    """
    resolved = _assert_path_allowed(path, context="data")
    suffix = resolved.suffix.lower()
    if suffix == ".json":
        return _load_json_pairs(resolved)
    if suffix == ".npz":
        return _load_npz_pairs(resolved)
    raise ValueError(
        f"Unsupported dataset extension {resolved.suffix!r}; expected '.json' or '.npz'"
    )


def _fit_norm_stats(
    x_win: np.ndarray,
    x_lose: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit finite feature mean and std on concatenated win/lose arrays."""
    stacked = np.concatenate([x_win, x_lose], axis=0).astype(np.float64, copy=False)
    n_feat = stacked.shape[1]
    mean = np.zeros((n_feat,), dtype=np.float32)
    std = np.ones((n_feat,), dtype=np.float32)
    for col in range(n_feat):
        vals = stacked[:, col]
        fin = vals[np.isfinite(vals)]
        if fin.size == 0:
            continue
        mean[col] = float(np.mean(fin))
        col_std = float(np.std(fin))
        std[col] = max(col_std, _NORM_STD_FLOOR) if col_std > _NORM_STD_FLOOR else 1.0
    return mean, std


def _standardize_np(
    x: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> torch.Tensor:
    """Impute non-finite values to ``mean``, z-score, clip, and convert to tensor."""
    clean = np.where(np.isfinite(x), x, mean[None, :])
    z = np.clip((clean - mean[None, :]) / std[None, :], -_ZSCORE_CLIP, _ZSCORE_CLIP)
    return torch.from_numpy(z.astype(np.float32, copy=False))


def _assign_pack_folds(packs: tuple[str, ...], n_folds: int) -> np.ndarray:
    """Assign each pair to a fold strictly grouped by unique sorted pack name."""
    if (
        isinstance(n_folds, (bool, np.bool_))
        or not isinstance(n_folds, (int, np.integer))
        or int(n_folds) < 2
    ):
        raise ValueError(f"n_folds must be an integer >= 2, got {n_folds!r}")
    k_folds = int(n_folds)
    unique_packs = sorted(set(packs))
    if len(unique_packs) < k_folds:
        raise ValueError(
            f"Need at least n_folds={k_folds} distinct packs for pack-grouped CV, "
            f"got {len(unique_packs)}"
        )
    pack_to_fold = {pack: idx % k_folds for idx, pack in enumerate(unique_packs)}
    return np.asarray([pack_to_fold[p] for p in packs], dtype=np.int64)


def train_pack_grouped_bt_cv(
    x_win: np.ndarray,
    x_lose: np.ndarray,
    packs: tuple[str, ...],
    feature_names: tuple[str, ...],
    win_rows: collections.abc.Sequence[collections.abc.Mapping[str, float | None]],
    lose_rows: collections.abc.Sequence[collections.abc.Mapping[str, float | None]],
    *,
    n_folds: int = 5,
    hidden_dim: int = 32,
    dropout: float = 0.1,
    epochs: int = 200,
    lr: float = 1e-2,
    weight_decay: float = 1e-2,
    seed: int = 42,
) -> tuple[bt_verifier.BTVerifierEnsemble, dict[str, Any]]:
    """Train a pack-grouped K-fold Bradley-Terry ensemble and compute OOF metrics.

    Each fold trains one ensemble member on ``K - 1`` packs, evaluates strictly
    on the held-out pack fold, and algebraically folds per-fold normalization
    into the member's first linear layer so the saved ensemble shares one global
    ``(feature_mean, feature_std)``.

    Args:
        x_win: ``(N, D)`` preferred candidate feature array.
        x_lose: ``(N, D)`` dispreferred candidate feature array.
        packs: Pack identifier per pair (used for strict grouped CV splitting).
        feature_names: Feature column names matching dimension ``D``.
        win_rows: Mapping list for preferred items (for linear baseline parity).
        lose_rows: Mapping list for dispreferred items (for linear baseline parity).
        n_folds: Number of pack-grouped folds and ensemble members.
        hidden_dim: Hidden width per member MLP.
        dropout: Dropout probability during member training.
        epochs: Training epochs per fold member.
        lr: Peak AdamW learning rate.
        weight_decay: AdamW weight decay.
        seed: Base deterministic RNG seed.

    Returns:
        Tuple ``(ensemble, report)`` containing the saved-ready ensemble and CV summary.
    """
    safe_packs = _validate_pack_names(packs)
    folds = _assign_pack_folds(safe_packs, n_folds)
    global_mean, global_std = _fit_norm_stats(x_win, x_lose)
    ensemble = bt_verifier.BTVerifierEnsemble(
        feature_names,
        n_members=int(n_folds),
        hidden_dim=int(hidden_dim),
        dropout=float(dropout),
    )
    ensemble.set_normalization(global_mean, global_std)

    oof_win = np.zeros((x_win.shape[0],), dtype=np.float64)
    oof_lose = np.zeros((x_lose.shape[0],), dtype=np.float64)
    fold_reports: list[dict[str, Any]] = []

    for fold_idx in range(int(n_folds)):
        val_mask = folds == fold_idx
        tr_mask = ~val_mask
        tr_mean, tr_std = _fit_norm_stats(x_win[tr_mask], x_lose[tr_mask])
        x_w_tr = _standardize_np(x_win[tr_mask], tr_mean, tr_std)
        x_l_tr = _standardize_np(x_lose[tr_mask], tr_mean, tr_std)
        member = bt_verifier.train_bt_member(
            x_w_tr,
            x_l_tr,
            hidden_dim=hidden_dim,
            dropout=dropout,
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            seed=int(seed) + fold_idx,
        )
        x_w_val = _standardize_np(x_win[val_mask], tr_mean, tr_std)
        x_l_val = _standardize_np(x_lose[val_mask], tr_mean, tr_std)
        with torch.no_grad():
            rw_val = member(x_w_val).cpu().numpy().astype(np.float64)
            rl_val = member(x_l_val).cpu().numpy().astype(np.float64)
        oof_win[val_mask] = rw_val
        oof_lose[val_mask] = rl_val
        fold_metrics = bt_verifier.compute_pairwise_metrics(rw_val, rl_val)
        val_packs = sorted({safe_packs[i] for i in np.flatnonzero(val_mask).tolist()})
        fold_reports.append(
            {
                "fold": fold_idx,
                "n_train": int(np.sum(tr_mask)),
                "n_val": int(np.sum(val_mask)),
                "val_packs": val_packs,
                "pairwise_acc": fold_metrics["pairwise_acc"],
                "auroc": fold_metrics["auroc"],
            }
        )
        bt_verifier.fold_member_normalization(
            member, tr_mean, tr_std, global_mean, global_std
        )
        ensemble.members[fold_idx] = member

    ensemble.eval()
    oof_metrics = bt_verifier.compute_pairwise_metrics(oof_win, oof_lose)
    lin_win = bt_verifier.compute_linear_baseline_scores(win_rows)
    lin_lose = bt_verifier.compute_linear_baseline_scores(lose_rows)
    lin_metrics = bt_verifier.compute_pairwise_metrics(lin_win, lin_lose)
    report: dict[str, Any] = {
        "schema_version": bt_verifier.BT_VERIFIER_SCHEMA_VERSION,
        "n_pairs": int(x_win.shape[0]),
        "n_packs": len(set(safe_packs)),
        "n_folds": int(n_folds),
        "feature_names": list(feature_names),
        "oof_bt_pairwise_acc": oof_metrics["pairwise_acc"],
        "oof_bt_auroc": oof_metrics["auroc"],
        "linear_baseline_pairwise_acc": lin_metrics["pairwise_acc"],
        "linear_baseline_auroc": lin_metrics["auroc"],
        "delta_pairwise_acc": oof_metrics["pairwise_acc"] - lin_metrics["pairwise_acc"],
        "delta_auroc": oof_metrics["auroc"] - lin_metrics["auroc"],
        "folds": fold_reports,
    }
    return ensemble, report


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for pack-grouped BT verifier training."""
    parser = argparse.ArgumentParser(
        description=(
            "Train a K-member pack-grouped Bradley-Terry UWO/WCO verifier ensemble."
        )
    )
    parser.add_argument(
        "--data",
        required=True,
        help="Path to General-ID paired feature dataset (.json or .npz).",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output checkpoint path (.pt); CV report JSON written beside it.",
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: collections.abc.Sequence[str] | None = None) -> int:
    """Run pack-grouped CV training and save the BT verifier checkpoint."""
    args = build_parser().parse_args(argv)
    out_path = _assert_path_allowed(args.out, context="out")
    _assert_path_allowed(args.data, context="data")
    x_win, x_lose, packs, feat_names, win_rows, lose_rows = load_paired_dataset(
        args.data
    )
    ensemble, report = train_pack_grouped_bt_cv(
        x_win,
        x_lose,
        packs,
        feat_names,
        win_rows,
        lose_rows,
        n_folds=int(args.folds),
        hidden_dim=int(args.hidden_dim),
        dropout=float(args.dropout),
        epochs=int(args.epochs),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        seed=int(args.seed),
    )
    saved_ckpt = bt_verifier.save_bt_verifier(ensemble, out_path, metadata=report)
    report_path = out_path.with_name(f"{out_path.stem}_cv_report.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"[bt_verifier] pairs={report['n_pairs']} packs={report['n_packs']} "
        f"oof_acc={report['oof_bt_pairwise_acc']:.4f} "
        f"(lin={report['linear_baseline_pairwise_acc']:.4f}, "
        f"d={report['delta_pairwise_acc']:+.4f}) "
        f"oof_auroc={report['oof_bt_auroc']:.4f} "
        f"(lin={report['linear_baseline_auroc']:.4f}, "
        f"d={report['delta_auroc']:+.4f}) "
        f"ckpt={saved_ckpt}",
        flush=True,
    )
    return 0
