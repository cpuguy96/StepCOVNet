"""Zero-GPU cached logit sandbox for Song-CV blending, pruning, and calibration."""

from __future__ import annotations

import collections.abc
import dataclasses
import json
import pathlib
import re
from typing import Any

import numpy as np
from scipy import optimize, special

from stepcovnet.stage2 import config, constants, datasets

SCHEMA_VERSION = 1
DEFAULT_OOD_TOKENS: tuple[str, ...] = (
    "cute",
    "sweet_arrows",
    "sweet3",
    "mg_ood",
    "blind_ood",
    "ood",
    "eval_e2e_multigenre",
)
_PROB_CLIP = 1e-12


class OodFirewallError(ValueError):
    """Raised when a Blind OOD path or key is accessed without outer gate flag."""


@dataclasses.dataclass(frozen=True)
class Stage2Cache:
    """Aligned Stage-2 cached log-probabilities grouped by ``song_id``.

    Attributes:
        model_names: Short display names for each model (length ``M``).
        model_paths: Source ``.npz`` paths for each model (length ``M``).
        log_probs: Tuple of ``M`` float32 arrays, each shape ``(N, K)``.
        p_true: Precomputed float64 true-class probs, shape ``(M, N)``.
        targets: Ground-truth class indices, shape ``(N,)``.
        song_ids: Song identifier string per step, shape ``(N,)``.
        chart_ids: Chart index per step, shape ``(N,)``.
        chart_densities: Per-chart ``eff_td`` density, shape ``(C,)``.
        step_densities: Per-step ``eff_td`` density, shape ``(N,)``.
    """

    model_names: tuple[str, ...]
    model_paths: tuple[str, ...]
    log_probs: tuple[np.ndarray, ...]
    p_true: np.ndarray
    targets: np.ndarray
    song_ids: np.ndarray
    chart_ids: np.ndarray
    chart_densities: np.ndarray
    step_densities: np.ndarray

    @property
    def n_models(self) -> int:
        """Return number of cached models."""
        return len(self.model_names)

    @property
    def n_steps(self) -> int:
        """Return total number of aligned steps."""
        return int(self.targets.shape[0])

    @property
    def n_songs(self) -> int:
        """Return number of unique songs."""
        return int(np.unique(self.song_ids).size)

    @property
    def n_charts(self) -> int:
        """Return number of aligned charts."""
        return int(self.chart_densities.shape[0])

    @property
    def n_classes(self) -> int:
        """Return vocabulary size ``K``."""
        return int(self.log_probs[0].shape[1]) if self.log_probs else 0


@dataclasses.dataclass(frozen=True)
class Stage1Cache:
    """Aligned Stage-1 per-model onset and optional hold probability cache.

    Attributes:
        model_names: Model identifiers (length ``M``).
        onset_probs: Per-model onset probabilities, shape ``(M, N)``.
        onset_targets: Binary onset ground truth, shape ``(N,)``.
        song_ids: Song identifier per onset item, shape ``(N,)``.
        hold_probs: Optional per-model hold probabilities, shape ``(M, N_h)``.
        hold_targets: Optional binary hold targets, shape ``(N_h,)``.
        hold_song_ids: Optional song identifier per hold item, shape ``(N_h,)``.
    """

    model_names: tuple[str, ...]
    onset_probs: np.ndarray
    onset_targets: np.ndarray
    song_ids: np.ndarray
    hold_probs: np.ndarray | None = None
    hold_targets: np.ndarray | None = None
    hold_song_ids: np.ndarray | None = None


def assert_not_ood_path(
    value: str | pathlib.Path,
    *,
    allow_outer_promotion_gate: bool = False,
    context: str = "path",
    ood_tokens: collections.abc.Sequence[str] = DEFAULT_OOD_TOKENS,
) -> None:
    """Reject any path or identifier matching Blind OOD firewall tokens.

    Args:
        value: File path, manifest name, or song identifier to validate.
        allow_outer_promotion_gate: Bypass firewall only for outer gating.
        context: Label included in firewall error messages.
        ood_tokens: Case-insensitive boundary-matched OOD token list.

    Raises:
        OodFirewallError: If a Blind OOD token matches and outer gate is false.
    """
    if allow_outer_promotion_gate:
        return
    escaped = [re.escape(tok.lower()) for tok in ood_tokens if tok]
    pattern = re.compile(rf"(?<![a-z0-9])(?:{'|'.join(escaped)})(?![a-z0-9])")
    match = pattern.search(str(value).lower())
    if match is not None:
        raise OodFirewallError(
            f"Blind OOD firewall blocked {context} {str(value)!r} "
            f"(matched {match.group(0)!r}). Use --outer-promotion-gate only externally."
        )


def _safe_path(
    raw: str | pathlib.Path, root: pathlib.Path, allow_ood: bool, ctx: str
) -> pathlib.Path:
    """Resolve ``raw`` relative to ``root`` and enforce the OOD firewall.

    Args:
        raw: Relative or absolute path.
        root: Base directory for relative resolution.
        allow_ood: Permit Blind OOD tokens when true.
        ctx: Error context label.

    Returns:
        Resolved validated path.
    """
    p = pathlib.Path(raw)
    if not p.is_absolute():
        p = root / p
    assert_not_ood_path(p, allow_outer_promotion_gate=allow_ood, context=ctx)
    return p


def to_canonical_log_probs(arr: np.ndarray) -> np.ndarray:
    """Convert cached logits, probabilities, or log-probs into float32 log-probs.

    Args:
        arr: 2D array of shape ``(N, K)``.

    Returns:
        Float32 normalized log-probability array of shape ``(N, K)``.

    Raises:
        ValueError: If ``arr`` is not 2D or contains non-finite values.
    """
    x = np.asarray(arr, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D array (N, K), got shape {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError("Cached logits/probabilities contain NaN or Inf")
    if x.shape[0] == 0:
        return x
    sample = x[: min(64, x.shape[0])].astype(np.float64)
    if (
        float(np.max(sample)) <= 1e-3
        and float(np.max(np.abs(np.sum(np.exp(sample), axis=-1) - 1.0))) <= 1e-2
    ):
        return x
    if (
        float(np.min(sample)) >= -1e-6
        and float(np.max(sample)) <= 1.0 + 1e-5
        and float(np.max(np.abs(np.sum(sample, axis=-1) - 1.0))) <= 1e-2
    ):
        return np.log(np.clip(x, _PROB_CLIP, 1.0)).astype(np.float32)
    return special.log_softmax(x, axis=-1).astype(np.float32)


def _derive_model_name(path: pathlib.Path) -> str:
    """Strip cache mode and digest suffix from a Stage-2 cache filename.

    Args:
        path: Stage-2 cache ``.npz`` path.

    Returns:
        Short model display name.
    """
    for marker in ("_k4_probs_", "_k4_logits_", "_single_"):
        if marker in path.stem:
            return path.stem.split(marker, 1)[0]
    return path.stem


def _build_stage2_cache(
    names: collections.abc.Sequence[str],
    paths: collections.abc.Sequence[str],
    lp_list: collections.abc.Sequence[np.ndarray],
    targets: np.ndarray,
    song_ids: np.ndarray,
    chart_ids: np.ndarray,
    chart_densities: np.ndarray,
) -> Stage2Cache:
    """Construct validated ``Stage2Cache`` with precomputed ``p_true`` matrix.

    Args:
        names: Model display names.
        paths: Source cache paths.
        lp_list: Per-model float32 log-probability arrays.
        targets: Integer ground-truth class indices.
        song_ids: Song identifier string per step.
        chart_ids: Chart index per step.
        chart_densities: Per-chart ``eff_td`` density array.

    Returns:
        Constructed ``Stage2Cache`` instance.
    """
    y = np.asarray(targets, dtype=np.int64)
    cids = np.asarray(chart_ids, dtype=np.int64)
    cdens = np.asarray(chart_densities, dtype=np.float64)
    rows = np.arange(y.shape[0])
    p_true = np.empty((len(lp_list), y.shape[0]), dtype=np.float64)
    for m_idx, lp in enumerate(lp_list):
        p_true[m_idx] = np.exp(lp[rows, y].astype(np.float64))
    step_dens = cdens[cids] if cids.size and cdens.size else np.zeros(0)
    return Stage2Cache(
        tuple(names),
        tuple(paths),
        tuple(lp_list),
        p_true,
        y,
        np.asarray(song_ids, dtype=str),
        cids,
        cdens,
        step_dens,
    )


def load_stage2_manifest_charts(
    manifest_source: str | pathlib.Path,
    *,
    repo_root: str | pathlib.Path,
    split: str = "val",
    allow_outer_promotion_gate: bool = False,
) -> list[datasets.SelectionChart]:
    """Load Stage-2 charts without audio features for zero-GPU sandbox alignment.

    Args:
        manifest_source: JSON config or ``.pt`` checkpoint carrying dataset config.
        repo_root: Repository root containing ``data/`` indexes.
        split: Dataset split to load.
        allow_outer_promotion_gate: Bypass OOD firewall only for outer gating.

    Returns:
        List of ``SelectionChart`` objects aligned with cached arrays.

    Raises:
        ValueError: If ``manifest_source`` extension is unsupported.
    """
    root = pathlib.Path(repo_root)
    src = _safe_path(
        manifest_source, root, allow_outer_promotion_gate, "manifest_source"
    )
    if src.suffix.lower() == ".json":
        raw = json.loads(src.read_text(encoding="utf-8"))
        ds_dict = dict(
            raw.get("experiment", {}).get("dataset", raw.get("dataset", raw))
        )
    elif src.suffix.lower() == ".pt":
        import torch  # noqa: PLC0415

        ds_dict = dict(
            torch.load(src, map_location="cpu", weights_only=False)["experiment"][
                "dataset"
            ]
        )
    else:
        raise ValueError(f"Unsupported manifest source format: {src}")

    ds_dict["audio_feature_type"] = "none"
    ds_dict["lazy_audio_cache_size"] = 1
    ds_dict["training_index_path"] = str(
        _safe_path(
            ds_dict["training_index_path"],
            root,
            allow_outer_promotion_gate,
            "training_index_path",
        )
    )
    ds_dict["data_root"] = str(
        _safe_path(ds_dict["data_root"], root, allow_outer_promotion_gate, "data_root")
    )
    ds_dict["extra_sources"] = [
        [
            str(_safe_path(ei, root, allow_outer_promotion_gate, "extra_source_index")),
            str(_safe_path(er, root, allow_outer_promotion_gate, "extra_source_root")),
        ]
        for ei, er in ds_dict.get("extra_sources", [])
    ]
    charts = datasets.load_selection_split(
        config.SelectionDatasetConfig(**ds_dict), split=split
    )
    for ch in charts:
        assert_not_ood_path(
            ch.song_key,
            allow_outer_promotion_gate=allow_outer_promotion_gate,
            context="song_key",
        )
    return charts


def load_stage2_cache_dir(
    cache_dir: str | pathlib.Path,
    charts: collections.abc.Sequence[Any],
    *,
    pattern: str = "*_k4_probs_*.npz",
    allow_models: collections.abc.Sequence[str] | None = None,
    allow_outer_promotion_gate: bool = False,
) -> Stage2Cache:
    """Load and validate Stage-2 per-model ``.npz`` caches against ``charts``.

    Args:
        cache_dir: Directory containing ``c0..c{C-1}`` ``.npz`` files.
        charts: Ordered ``SelectionChart`` sequence providing targets and songs.
        pattern: Glob pattern selecting cache files.
        allow_models: Optional substring filters selecting model files.
        allow_outer_promotion_gate: Bypass OOD firewall only for outer gating.

    Returns:
        Aligned ``Stage2Cache`` with canonical float32 log-probabilities.

    Raises:
        FileNotFoundError: If no matching cache files are found.
        ValueError: If chart counts or array shapes do not match ``charts``.
    """
    cdir = pathlib.Path(cache_dir)
    assert_not_ood_path(
        cdir, allow_outer_promotion_gate=allow_outer_promotion_gate, context="cache_dir"
    )
    for ch in charts:
        assert_not_ood_path(
            ch.song_key,
            allow_outer_promotion_gate=allow_outer_promotion_gate,
            context="song_key",
        )
    files = sorted(cdir.glob(pattern))
    if allow_models:
        toks = tuple(t.lower() for t in allow_models)
        files = [f for f in files if any(t in f.name.lower() for t in toks)]
    if not files:
        raise FileNotFoundError(
            f"No Stage-2 cache files matching {pattern!r} in {cdir}"
        )

    targets = np.concatenate(
        [np.asarray(ch.arrow_codes, dtype=np.int64) for ch in charts]
    )
    song_ids = np.concatenate(
        [np.full(ch.n_steps, ch.song_key, dtype=object) for ch in charts]
    ).astype(str)
    chart_ids = np.concatenate(
        [np.full(ch.n_steps, i, dtype=np.int64) for i, ch in enumerate(charts)]
    )
    cdens = np.asarray([float(getattr(ch, "density", 0.0)) for ch in charts])

    names, paths, lp_list = [], [], []
    for fpath in files:
        assert_not_ood_path(
            fpath,
            allow_outer_promotion_gate=allow_outer_promotion_gate,
            context="cache_file",
        )
        with np.load(fpath) as data:
            if len(data.files) != len(charts):
                raise ValueError(
                    f"{fpath.name}: expected {len(charts)} charts, got {len(data.files)}"
                )
            chunks = []
            for i, ch in enumerate(charts):
                arr = np.asarray(data[f"c{i}"], dtype=np.float32)
                if arr.shape != (ch.n_steps, constants.N_ARROW_CLASSES):
                    raise ValueError(
                        f"{fpath.name}:c{i} shape {arr.shape} != "
                        f"{(ch.n_steps, constants.N_ARROW_CLASSES)}"
                    )
                chunks.append(arr)
        lp_list.append(to_canonical_log_probs(np.concatenate(chunks, axis=0)))
        names.append(_derive_model_name(fpath))
        paths.append(str(fpath))
    return _build_stage2_cache(
        names, paths, lp_list, targets, song_ids, chart_ids, cdens
    )


def load_stage2_bundle_npz(
    bundle_path: str | pathlib.Path, *, allow_outer_promotion_gate: bool = False
) -> Stage2Cache:
    """Load a self-contained Stage-2 ``.npz`` bundle for fixtures and portable runs.

    Args:
        bundle_path: Path to self-contained ``.npz`` bundle.
        allow_outer_promotion_gate: Bypass OOD firewall only for outer gating.

    Returns:
        Loaded ``Stage2Cache`` instance.
    """
    path = pathlib.Path(bundle_path)
    assert_not_ood_path(
        path,
        allow_outer_promotion_gate=allow_outer_promotion_gate,
        context="bundle_path",
    )
    with np.load(path, allow_pickle=False) as data:
        raw = data["log_probs"] if "log_probs" in data.files else data["logits"]
        names = [str(n) for n in data["model_names"].tolist()]
        targets = np.asarray(data["targets"], dtype=np.int64)
        song_ids = np.asarray(data["song_ids"], dtype=str)
        for sid in np.unique(song_ids):
            assert_not_ood_path(
                str(sid),
                allow_outer_promotion_gate=allow_outer_promotion_gate,
                context="song_id",
            )
        cids = (
            np.asarray(data["chart_ids"], dtype=np.int64)
            if "chart_ids" in data.files
            else np.unique(song_ids, return_inverse=True)[1]
        )
        n_charts = int(np.max(cids)) + 1 if cids.size else 0
        cdens = (
            np.asarray(data["chart_densities"], dtype=np.float64)
            if "chart_densities" in data.files
            else np.ones(n_charts, dtype=np.float64)
        )
    lp_list = [to_canonical_log_probs(raw[m]) for m in range(len(names))]
    return _build_stage2_cache(
        names, [str(path)] * len(names), lp_list, targets, song_ids, cids, cdens
    )


def _to_binary_probs(arr: np.ndarray) -> np.ndarray:
    """Convert binary probabilities or logits to float64 probs in ``(0, 1)``.

    Args:
        arr: Array of binary probabilities or raw logits.

    Returns:
        Clipped float64 probability array.
    """
    x = np.asarray(arr, dtype=np.float64)
    if np.min(x) < -1e-6 or np.max(x) > 1.0 + 1e-5:
        x = special.expit(x)
    return np.clip(x, _PROB_CLIP, 1.0 - _PROB_CLIP)


def load_stage1_member_caches(
    npz_paths: collections.abc.Sequence[str | pathlib.Path],
    *,
    allow_outer_promotion_gate: bool = False,
) -> Stage1Cache:
    """Load per-model Stage-1 onset/hold ``.npz`` member caches for blending.

    Args:
        npz_paths: Sequence of per-model Stage-1 ``.npz`` cache files.
        allow_outer_promotion_gate: Bypass OOD firewall only for outer gating.

    Returns:
        Aligned ``Stage1Cache`` instance.

    Raises:
        ValueError: If no paths are provided or target shapes mismatch.
    """
    if not npz_paths:
        raise ValueError("Expected at least one Stage-1 member cache path")
    names, onset_list, hold_list = [], [], []
    y_on: np.ndarray | None = None
    s_on: np.ndarray | None = None
    y_hd: np.ndarray | None = None
    s_hd: np.ndarray | None = None
    all_hold = True
    for raw_p in npz_paths:
        p = pathlib.Path(raw_p)
        assert_not_ood_path(
            p,
            allow_outer_promotion_gate=allow_outer_promotion_gate,
            context="stage1_cache",
        )
        names.append(p.stem)
        with np.load(p, allow_pickle=False) as d:
            ok = "onset_probs" if "onset_probs" in d.files else "onset_logits"
            onset_list.append(_to_binary_probs(d[ok]).reshape(-1))
            yt = np.asarray(d["onset_targets"], dtype=np.float64).reshape(-1)
            st = np.asarray(d["song_ids"], dtype=str).reshape(-1)
            if y_on is None:
                y_on, s_on = yt, st
            elif yt.shape != y_on.shape:
                raise ValueError(f"{p.name}: onset_targets shape mismatch")
            if "hold_probs" in d.files or "hold_logits" in d.files:
                hk = "hold_probs" if "hold_probs" in d.files else "hold_logits"
                hold_list.append(_to_binary_probs(d[hk]).reshape(-1))
                if y_hd is None and "hold_targets" in d.files:
                    y_hd = np.asarray(d["hold_targets"], dtype=np.float64).reshape(-1)
                    s_hd = (
                        np.asarray(d["hold_song_ids"], dtype=str).reshape(-1)
                        if "hold_song_ids" in d.files
                        else st
                    )
            else:
                all_hold = False
    assert y_on is not None and s_on is not None
    for sid in np.unique(s_on):
        assert_not_ood_path(
            str(sid),
            allow_outer_promotion_gate=allow_outer_promotion_gate,
            context="stage1_song_id",
        )
    has_hd = all_hold and len(hold_list) == len(names) and y_hd is not None
    return Stage1Cache(
        tuple(names),
        np.stack(onset_list),
        y_on,
        s_on,
        np.stack(hold_list) if has_hd else None,
        y_hd if has_hd else None,
        s_hd if has_hd else None,
    )


def inspect_stage1_dir(
    cache_dir: str | pathlib.Path, *, allow_outer_promotion_gate: bool = False
) -> dict[str, Any]:
    """Summarize a Stage-1 cache directory (e.g. ``experiments/e2e/_s1_cache``).

    Args:
        cache_dir: Stage-1 cache directory path.
        allow_outer_promotion_gate: Bypass OOD firewall only for outer gating.

    Returns:
        Summary dictionary with existence flag, subdir counts, and NPZ status.
    """
    cdir = pathlib.Path(cache_dir)
    assert_not_ood_path(
        cdir,
        allow_outer_promotion_gate=allow_outer_promotion_gate,
        context="stage1_cache_dir",
    )
    if not cdir.is_dir():
        return {"path": str(cdir), "exists": False}
    subdirs = {
        s.name: sum(1 for _ in s.iterdir())
        for s in sorted(cdir.iterdir())
        if s.is_dir()
    }
    n_npz = sum(1 for _ in cdir.glob("*.npz"))
    return {
        "path": str(cdir),
        "exists": True,
        "subdirs": subdirs,
        "member_npz_count": n_npz,
        "has_per_model_logits": n_npz > 0,
    }


def make_song_cv_folds(
    song_ids: np.ndarray, *, n_folds: int = 5
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create leak-free Song-CV train/val splits balanced by step count.

    Args:
        song_ids: Song identifier string per sample.
        n_folds: Requested number of folds (clamped to unique song count).

    Returns:
        List of ``(train_indices, val_indices)`` pairs with zero song overlap.

    Raises:
        ValueError: If fewer than 2 unique songs are present.
    """
    sids = np.asarray(song_ids, dtype=str)
    unique, inv, counts = np.unique(sids, return_inverse=True, return_counts=True)
    if unique.size < 2:
        raise ValueError(f"Need at least 2 unique songs for Song-CV, got {unique.size}")
    k = max(2, min(int(n_folds), int(unique.size)))
    order = sorted(
        range(int(unique.size)), key=lambda i: (-int(counts[i]), str(unique[i]))
    )
    loads = [0] * k
    song_fold = np.empty(unique.size, dtype=np.int64)
    for si in order:
        fi = min(range(k), key=lambda f: (loads[f], f))
        song_fold[si] = fi
        loads[fi] += int(counts[si])
    sample_fold = song_fold[inv]
    return [
        (np.flatnonzero(sample_fold != f), np.flatnonzero(sample_fold == f))
        for f in range(k)
    ]


def _norm_simplex(w: np.ndarray) -> np.ndarray:
    """Clip negative weights to 0 and normalize onto the probability simplex.

    Args:
        w: Raw non-normalized weight vector.

    Returns:
        Non-negative weight vector summing to 1.
    """
    x = np.clip(np.asarray(w, dtype=np.float64), 0.0, None)
    s = float(x.sum())
    return x / s if s > 0.0 else np.full(x.shape, 1.0 / max(1, x.size))


def fit_simplex_weights_nll(
    p_true: np.ndarray,
    *,
    method: str = "slsqp",
    l2_reg: float = 0.0,
    seed: int = 42,
    n_dirichlet: int = 256,
) -> np.ndarray:
    """Fit probability-simplex weights minimizing mixture NLL on ``p_true``.

    Args:
        p_true: True-class probability matrix of shape ``(M, N)``.
        method: Optimizer name (``"slsqp"``, ``"dirichlet"``, ``"nelder_mead"``).
        l2_reg: L2 shrinkage strength toward uniform weights.
        seed: Random seed for Dirichlet sampling.
        n_dirichlet: Number of random simplex draws for ``"dirichlet"``.

    Returns:
        Normalized weight vector of shape ``(M,)``.

    Raises:
        ValueError: If ``method`` is not supported.
    """
    m = p_true.shape[0]
    if m == 1:
        return np.ones(1, dtype=np.float64)
    mat = np.asarray(p_true, dtype=np.float64).T
    unif = np.full(m, 1.0 / float(m), dtype=np.float64)

    def obj_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        pm = np.clip(mat @ w, _PROB_CLIP, 1.0)
        loss = float(-np.mean(np.log(pm)))
        grad = -(mat / pm[:, None]).mean(axis=0)
        if l2_reg > 0.0:
            diff = w - unif
            loss += float(l2_reg * np.dot(diff, diff))
            grad = grad + 2.0 * l2_reg * diff
        return loss, grad

    if method == "slsqp":
        res = optimize.minimize(
            obj_grad,
            unif.copy(),
            jac=True,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * m,
            constraints=[{"type": "eq", "fun": lambda w: float(w.sum() - 1.0)}],
            options={"ftol": 1e-10, "maxiter": 300},
        )
        return _norm_simplex(res.x)
    if method == "dirichlet":
        rng = np.random.default_rng(seed)
        cands = np.vstack([np.eye(m), rng.dirichlet(np.ones(m), size=n_dirichlet)])
        best = min(cands, key=lambda c: obj_grad(c)[0])
        return _norm_simplex(best)
    if method == "nelder_mead":
        res = optimize.minimize(
            lambda z: obj_grad(special.softmax(z))[0],
            np.zeros(m),
            method="Nelder-Mead",
            options={"maxiter": 400, "xatol": 1e-4, "fatol": 1e-7},
        )
        return _norm_simplex(special.softmax(res.x))
    raise ValueError(f"Unsupported optimizer method: {method!r}")


def fit_simplex_weights_bce(
    probs: np.ndarray,
    targets: np.ndarray,
    *,
    method: str = "slsqp",
    l2_reg: float = 0.0,
) -> np.ndarray:
    """Fit simplex weights minimizing binary cross-entropy for Stage-1 heads.

    Args:
        probs: Per-model probabilities of shape ``(M, N)``.
        targets: Binary targets of shape ``(N,)``.
        method: Optimizer name forwarded to ``fit_simplex_weights_nll``.
        l2_reg: L2 shrinkage strength toward uniform weights.

    Returns:
        Normalized weight vector of shape ``(M,)``.
    """
    p_true = np.where(np.asarray(targets)[None, :] >= 0.5, probs, 1.0 - probs)
    return fit_simplex_weights_nll(p_true, method=method, l2_reg=l2_reg)


def _ece(conf: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error over ``n_bins`` uniform bins.

    Args:
        conf: Top-1 predicted probabilities.
        correct: Binary correctness indicators.
        n_bins: Number of calibration bins.

    Returns:
        Scalar ECE value.
    """
    if conf.size == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece, n = 0.0, float(conf.size)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        m = (conf >= lo) & (conf <= hi if b == n_bins - 1 else conf < hi)
        if np.any(m):
            ece += (float(m.sum()) / n) * abs(float(correct[m].mean() - conf[m].mean()))
    return float(ece)


def evaluate_stage2_predictions(
    cache: Stage2Cache,
    weights: np.ndarray,
    *,
    indices: np.ndarray | None = None,
    subset: collections.abc.Sequence[int] | None = None,
    temperature: float = 1.0,
    chunk_size: int = 8192,
) -> dict[str, float]:
    """Evaluate exact mixture NLL, Top-1, Jump/Hold, and ECE metrics in chunks.

    Args:
        cache: Stage-2 cache instance.
        weights: Weight vector aligned with ``subset`` (or all models).
        indices: Optional step indices subset to score.
        subset: Optional model indices subset.
        temperature: Softmax temperature applied after probability blending.
        chunk_size: Row chunk size keeping temporary memory bounded.

    Returns:
        Dictionary of overall and note-kind NLL, Top-1, and ECE metrics.
    """
    sub = list(range(cache.n_models)) if subset is None else list(subset)
    w = _norm_simplex(weights)
    idx = np.arange(cache.n_steps) if indices is None else np.asarray(indices)
    if idx.size == 0:
        return {"nll": 0.0, "top1": 0.0, "ece": 0.0, "n_steps": 0.0}
    y_all = cache.targets[idx]
    nlls = np.empty(idx.size, dtype=np.float64)
    preds = np.empty(idx.size, dtype=np.int64)
    confs = np.empty(idx.size, dtype=np.float64)
    inv_t = 1.0 / max(float(temperature), 1e-3)
    use_t = abs(float(temperature) - 1.0) > 1e-9
    for start in range(0, idx.size, chunk_size):
        end = min(start + chunk_size, idx.size)
        sl = idx[start:end]
        pm = np.zeros((end - start, cache.n_classes), dtype=np.float32)
        for li, mi in enumerate(sub):
            if w[li] > 0.0:
                pm += np.float32(w[li]) * np.exp(cache.log_probs[mi][sl])
        if use_t:
            pm = np.exp(
                special.log_softmax(
                    np.log(np.clip(pm, _PROB_CLIP, 1.0)) * inv_t, axis=-1
                )
            )
        rows, y_sl = np.arange(end - start), y_all[start:end]
        nlls[start:end] = -np.log(np.clip(pm[rows, y_sl], _PROB_CLIP, 1.0))
        preds[start:end] = np.argmax(pm, axis=-1)
        confs[start:end] = pm[rows, preds[start:end]]
    corr = (preds == y_all).astype(np.float64)
    out = {
        "nll": float(nlls.mean()),
        "top1": float(corr.mean()),
        "ece": _ece(confs, corr),
        "n_steps": float(idx.size),
    }
    for prefix, cls_mask in (
        ("jump", constants.IS_JUMP_CLASS),
        ("hold_start", constants.IS_HOLD_START_CLASS),
        ("hold_end", constants.IS_HOLD_END_CLASS),
    ):
        m = np.asarray(cls_mask, dtype=bool)[y_all]
        out[f"{prefix}_nll"] = float(nlls[m].mean()) if np.any(m) else 0.0
        out[f"{prefix}_top1"] = float(corr[m].mean()) if np.any(m) else 0.0
        out[f"{prefix}_ece"] = _ece(confs[m], corr[m]) if np.any(m) else 0.0
    return out


def optimize_stage2_blend_cv(
    cache: Stage2Cache,
    *,
    n_folds: int = 5,
    method: str = "slsqp",
    l2_reg: float = 0.0,
    subset: collections.abc.Sequence[int] | None = None,
    compute_full_metrics: bool = True,
) -> dict[str, Any]:
    """Run leak-free Song-CV simplex optimization for Stage-2 cached models.

    Args:
        cache: Stage-2 cache instance.
        n_folds: Number of Song-CV folds.
        method: Simplex optimizer name.
        l2_reg: L2 shrinkage strength toward uniform weights.
        subset: Optional model indices subset.
        compute_full_metrics: Evaluate chunked Top-1/Jump/Hold/ECE when true.

    Returns:
        Song-CV optimization summary dictionary.
    """
    sub = list(range(cache.n_models)) if subset is None else list(subset)
    folds = make_song_cv_folds(cache.song_ids, n_folds=n_folds)
    p_sub = cache.p_true[sub]
    oof_p = np.zeros(cache.n_steps, dtype=np.float64)
    fold_ws, fold_nlls = [], []
    for tr, va in folds:
        wf = fit_simplex_weights_nll(p_sub[:, tr], method=method, l2_reg=l2_reg)
        fold_ws.append(wf)
        pm = np.clip(wf @ p_sub[:, va], _PROB_CLIP, 1.0)
        oof_p[va] = pm
        fold_nlls.append(float(-np.mean(np.log(pm))))
    mean_w = _norm_simplex(np.mean(np.stack(fold_ws), axis=0))
    full_w = fit_simplex_weights_nll(p_sub, method=method, l2_reg=l2_reg)
    names = [cache.model_names[i] for i in sub]
    out: dict[str, Any] = {
        "model_names": names,
        "subset_indices": sub,
        "n_models": len(sub),
        "n_folds": len(folds),
        "method": method,
        "oof_nll": float(-np.mean(np.log(np.clip(oof_p, _PROB_CLIP, 1.0)))),
        "fold_nlls": fold_nlls,
        "mean_oof_weights": {n: float(w) for n, w in zip(names, mean_w, strict=True)},
        "full_weights": {n: float(w) for n, w in zip(names, full_w, strict=True)},
    }
    if compute_full_metrics:
        out["metrics_at_mean_weights"] = evaluate_stage2_predictions(
            cache, mean_w, subset=sub
        )
    return out


def optimize_stage1_blend_cv(
    cache: Stage1Cache, *, n_folds: int = 5, method: str = "slsqp", l2_reg: float = 0.0
) -> dict[str, Any]:
    """Optimize separate Stage-1 onset and hold simplex weights under Song-CV.

    Args:
        cache: Stage-1 member cache instance.
        n_folds: Number of Song-CV folds.
        method: Simplex optimizer name.
        l2_reg: L2 shrinkage strength toward uniform weights.

    Returns:
        Dictionary containing ``onset`` (and optional ``hold``) CV results.
    """

    def _fit(probs: np.ndarray, y: np.ndarray, sids: np.ndarray) -> dict[str, Any]:
        oof = np.zeros(y.shape[0], dtype=np.float64)
        ws = []
        for tr, va in make_song_cv_folds(sids, n_folds=n_folds):
            wf = fit_simplex_weights_bce(
                probs[:, tr], y[tr], method=method, l2_reg=l2_reg
            )
            ws.append(wf)
            oof[va] = np.clip(wf @ probs[:, va], _PROB_CLIP, 1.0 - _PROB_CLIP)
        mean_w = _norm_simplex(np.mean(np.stack(ws), axis=0))
        bce = float(-np.mean(y * np.log(oof) + (1.0 - y) * np.log(1.0 - oof)))
        return {
            "oof_bce": bce,
            "mean_oof_weights": {
                n: float(w) for n, w in zip(cache.model_names, mean_w, strict=True)
            },
        }

    out: dict[str, Any] = {
        "onset": _fit(cache.onset_probs, cache.onset_targets, cache.song_ids)
    }
    if (
        cache.hold_probs is not None
        and cache.hold_targets is not None
        and cache.hold_song_ids is not None
    ):
        out["hold"] = _fit(cache.hold_probs, cache.hold_targets, cache.hold_song_ids)
    return out


def prune_ensemble_pareto(
    cache: Stage2Cache,
    *,
    n_folds: int = 5,
    method: str = "slsqp",
    strategy: str = "both",
    tolerance_nll: float = 0.002,
) -> dict[str, Any]:
    """Compute Accuracy-vs-Model-Count Pareto front via Song-CV slot pruning.

    Args:
        cache: Stage-2 cache instance.
        n_folds: Number of Song-CV folds.
        method: Simplex optimizer name.
        strategy: Pruning search (``"forward"``, ``"backward"``, or ``"both"``).
        tolerance_nll: Max NLL gap vs best used to pick ``recommended_k``.

    Returns:
        Pareto summary including per-``k`` frontier rows and ``recommended_k``.
    """
    m = cache.n_models
    best_by_k: dict[int, dict[str, Any]] = {}

    def _fit_sub(sub: list[int], tag: str) -> dict[str, Any]:
        c = optimize_stage2_blend_cv(
            cache,
            n_folds=n_folds,
            method=method,
            subset=sub,
            compute_full_metrics=False,
        )
        prev = best_by_k.get(len(sub))
        if prev is None or c["oof_nll"] < prev["oof_nll"]:
            c["selected_by"] = tag
            best_by_k[len(sub)] = c
        return c

    if strategy in ("forward", "both"):
        chosen: list[int] = []
        rem = list(range(m))
        while rem:
            cands = [_fit_sub(chosen + [r], "forward") for r in rem]
            best_i = min(range(len(rem)), key=lambda i: cands[i]["oof_nll"])
            chosen.append(rem.pop(best_i))
    if strategy in ("backward", "both"):
        active = list(range(m))
        _fit_sub(active, "backward")
        while len(active) > 1:
            cands = [
                _fit_sub([x for x in active if x != a], "backward") for a in active
            ]
            drop_i = min(range(len(active)), key=lambda i: cands[i]["oof_nll"])
            active.pop(drop_i)

    best_nll = min(v["oof_nll"] for v in best_by_k.values())
    frontier, run_best, rec_k = [], float("inf"), None
    for k in sorted(best_by_k):
        e = best_by_k[k]
        w_vec = np.array([e["mean_oof_weights"][n] for n in e["model_names"]])
        met = evaluate_stage2_predictions(cache, w_vec, subset=e["subset_indices"])
        is_p = e["oof_nll"] < run_best - 1e-12
        run_best = min(run_best, e["oof_nll"]) if is_p else run_best
        if rec_k is None and e["oof_nll"] <= best_nll + tolerance_nll:
            rec_k = k
        frontier.append(
            {
                "k": k,
                "speedup_vs_full": float(m) / float(k),
                "oof_nll": float(e["oof_nll"]),
                "delta_vs_best_nll": float(e["oof_nll"] - best_nll),
                "oof_top1": float(met["top1"]),
                "jump_nll": float(met["jump_nll"]),
                "hold_start_nll": float(met["hold_start_nll"]),
                "is_pareto_optimal": bool(is_p),
                "selected_by": str(e["selected_by"]),
                "model_names": list(e["model_names"]),
                "mean_oof_weights": dict(e["mean_oof_weights"]),
            }
        )
    return {
        "full_model_count": m,
        "best_oof_nll": float(best_nll),
        "tolerance_nll": float(tolerance_nll),
        "recommended_k": int(rec_k or m),
        "frontier": frontier,
    }


def sweep_low_density_calibration_cv(
    cache: Stage2Cache,
    weights: np.ndarray,
    *,
    max_eff_td: float = 0.40,
    temperatures: collections.abc.Sequence[float] = (0.7, 0.85, 1.0, 1.15, 1.3),
    thresholds: collections.abc.Sequence[float] = (0.2, 0.3, 0.4, 0.5, 0.6),
    n_folds: int = 5,
) -> dict[str, Any]:
    """Run Song-CV continuous temperature and threshold sweep on low-``eff_td`` steps.

    Args:
        cache: Stage-2 cache instance.
        weights: Ensemble weight vector over ``cache`` models.
        max_eff_td: Upper density bound selecting low-density charts.
        temperatures: Candidate temperature values to sweep.
        thresholds: Candidate hold-start probability thresholds to evaluate.
        n_folds: Number of Song-CV folds.

    Returns:
        Calibration sweep summary dictionary.
    """
    low = np.flatnonzero(cache.step_densities < float(max_eff_td))
    if low.size == 0:
        return {
            "max_eff_td": float(max_eff_td),
            "n_steps": 0,
            "n_songs": 0,
            "status": "no_low_density_steps",
        }
    w = _norm_simplex(weights)
    low_y, low_s = cache.targets[low], cache.song_ids[low]
    pmix = np.zeros((low.size, cache.n_classes), dtype=np.float32)
    for i in range(cache.n_models):
        if w[i] > 0.0:
            pmix += np.float32(w[i]) * np.exp(cache.log_probs[i][low])
    log_pm = np.log(np.clip(pmix, _PROB_CLIP, 1.0))
    rows = np.arange(low.size)

    def _eval_t(t: float, sub: np.ndarray) -> tuple[float, float]:
        lp = special.log_softmax(log_pm[sub] / max(t, 1e-3), axis=-1)
        pr, sy, sr = np.exp(lp), low_y[sub], np.arange(sub.size)
        preds = np.argmax(pr, axis=-1)
        return float(-np.mean(lp[sr, sy])), _ece(
            pr[sr, preds], (preds == sy).astype(float)
        )

    t_grid = [
        {"temperature": float(t), "nll": n, "ece": e}
        for t in temperatures
        for n, e in [_eval_t(float(t), rows)]
    ]
    n_songs = int(np.unique(low_s).size)
    if n_songs >= 2:
        ts, nlls = [], []
        for tr, va in make_song_cv_folds(low_s, n_folds=n_folds):
            bt = float(min(temperatures, key=lambda t: _eval_t(float(t), tr)[0]))
            ts.append(bt)
            nlls.append(_eval_t(bt, va)[0])
        sel_t, cv_nll = float(np.median(ts)), float(np.mean(nlls))
    else:
        best_r = min(t_grid, key=lambda r: r["nll"])
        sel_t, cv_nll = best_r["temperature"], best_r["nll"]
    base_nll, base_ece = _eval_t(1.0, rows)
    sel_nll, sel_ece = _eval_t(sel_t, rows)
    hs_mask = np.asarray(constants.IS_HOLD_START_CLASS, dtype=bool)
    p_hs, y_hs = np.sum(pmix[:, hs_mask], axis=-1), hs_mask[low_y]
    thr_grid = []
    for thr in thresholds:
        ph = p_hs >= float(thr)
        tp = float(np.sum(ph & y_hs))
        f1 = (2.0 * tp) / max(float(np.sum(ph) + np.sum(y_hs)), 1.0)
        thr_grid.append({"hold_threshold": float(thr), "hold_start_f1": f1})
    best_thr = max(thr_grid, key=lambda r: r["hold_start_f1"])
    return {
        "max_eff_td": float(max_eff_td),
        "n_steps": int(low.size),
        "n_songs": n_songs,
        "status": "ok",
        "baseline_temp1_nll": base_nll,
        "baseline_temp1_ece": base_ece,
        "selected_temperature": sel_t,
        "selected_temp_nll": sel_nll,
        "selected_temp_ece": sel_ece,
        "cv_oof_nll": cv_nll,
        "delta_nll_vs_temp1": sel_nll - base_nll,
        "best_hold_start_threshold": best_thr["hold_threshold"],
        "best_hold_start_f1": best_thr["hold_start_f1"],
        "temperature_grid": t_grid,
        "threshold_grid": thr_grid,
    }


def load_champion_stage2_weights(
    champion_path: str | pathlib.Path, model_names: collections.abc.Sequence[str]
) -> tuple[np.ndarray, dict[str, float]]:
    """Map champion Stage-2 weights from ``champion.json`` onto ``model_names``.

    Args:
        champion_path: Path to ``configs/generation/champion.json``.
        model_names: Cached Stage-2 model display names.

    Returns:
        Tuple of normalized weight vector and matched ``{name: weight}`` map.
    """
    data = json.loads(pathlib.Path(champion_path).read_text(encoding="utf-8"))
    cmap = {
        pathlib.Path(e["path"]).parent.name: float(e["weight"])
        for e in data.get("stage2", {}).get("models", [])
    }
    raw = np.zeros(len(model_names), dtype=np.float64)
    matched: dict[str, float] = {}
    for i, name in enumerate(model_names):
        for folder, weight in cmap.items():
            if name.startswith(folder):
                raw[i], matched[name] = weight, weight
                break
    return _norm_simplex(raw), matched


def build_sandbox_report(
    cache: Stage2Cache,
    *,
    n_folds: int = 5,
    method: str = "slsqp",
    champion_path: str | pathlib.Path | None = None,
    stage1_cache: Stage1Cache | None = None,
    stage1_dir_summary: dict[str, Any] | None = None,
    allow_outer_promotion_gate: bool = False,
) -> dict[str, Any]:
    """Assemble schema-versioned Stage-2 (+ optional Stage-1) sandbox report.

    Args:
        cache: Stage-2 cache instance.
        n_folds: Number of Song-CV folds.
        method: Simplex optimizer name.
        champion_path: Optional ``champion.json`` path for parity comparison.
        stage1_cache: Optional Stage-1 member cache for onset/hold blending.
        stage1_dir_summary: Optional summary of blended Stage-1 cache directory.
        allow_outer_promotion_gate: Recorded firewall flag in report metadata.

    Returns:
        Schema-version-1 JSON-serializable report dictionary.
    """
    singles = sorted(
        [
            {
                "model_name": n,
                **evaluate_stage2_predictions(cache, np.ones(1), subset=[i]),
            }
            for i, n in enumerate(cache.model_names)
        ],
        key=lambda r: r["nll"],
    )
    full_cv = optimize_stage2_blend_cv(cache, n_folds=n_folds, method=method)
    mean_w = np.array([full_cv["mean_oof_weights"][n] for n in cache.model_names])
    parity = None
    if champion_path is not None and pathlib.Path(champion_path).is_file():
        cw, matched = load_champion_stage2_weights(champion_path, cache.model_names)
        if matched:
            cm = evaluate_stage2_predictions(cache, cw)
            parity = {
                "champion_path": str(champion_path),
                "matched_models": len(matched),
                "matched_weights": matched,
                "champion_metrics": cm,
                "delta_nll_optimized_vs_champion": float(
                    full_cv["oof_nll"] - cm["nll"]
                ),
            }
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "outer_promotion_gate": bool(allow_outer_promotion_gate),
        "dataset": {
            "n_models": cache.n_models,
            "n_charts": cache.n_charts,
            "n_songs": cache.n_songs,
            "n_steps": cache.n_steps,
            "n_classes": cache.n_classes,
            "n_folds": full_cv["n_folds"],
        },
        "single_models": singles,
        "champion_parity": parity,
        "full_blend_cv": full_cv,
        "pruning_pareto": prune_ensemble_pareto(cache, n_folds=n_folds, method=method),
        "low_eff_td_calibration": sweep_low_density_calibration_cv(
            cache, mean_w, n_folds=n_folds
        ),
    }
    if stage1_cache is not None:
        report["stage1_blend_cv"] = optimize_stage1_blend_cv(
            stage1_cache, n_folds=n_folds, method=method
        )
    if stage1_dir_summary is not None:
        report["stage1_dir_summary"] = stage1_dir_summary
    return report


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render concise Markdown summary of a schema-v1 logit sandbox report.

    Args:
        report: Report dictionary produced by ``build_sandbox_report``.

    Returns:
        Formatted Markdown report text.
    """
    ds, full, pr = report["dataset"], report["full_blend_cv"], report["pruning_pareto"]
    lines = [
        "# Logit Sandbox Report",
        "",
        f"- **schema_version:** {report['schema_version']} | "
        f"**outer_promotion_gate:** {report['outer_promotion_gate']}",
        f"- **Dataset:** {ds['n_models']} models | {ds['n_charts']} charts | "
        f"{ds['n_songs']} songs | {ds['n_steps']} steps | {ds['n_folds']}-fold Song-CV",
        f"- **Full Blend OOF NLL:** {full['oof_nll']:.6f} "
        f"(Top-1: {full['metrics_at_mean_weights']['top1']:.5f})",
        "",
    ]
    if (parity := report.get("champion_parity")) is not None:
        cm = parity["champion_metrics"]
        lines += [
            "## Champion Weight Parity",
            f"- Matched: {parity['matched_models']} | NLL: {cm['nll']:.6f} | "
            f"Top-1: {cm['top1']:.5f} | Jump NLL: {cm['jump_nll']:.5f} | "
            f"HoldS NLL: {cm['hold_start_nll']:.5f} | "
            f"Δ(opt-champ): {parity['delta_nll_optimized_vs_champion']:+.6f}",
            "",
        ]
    lines += [
        "## Ensemble Slot Pruning Pareto Front",
        f"Recommended `k={pr['recommended_k']}` (≤ +{pr['tolerance_nll']:.4f} NLL "
        f"vs best `{pr['best_oof_nll']:.6f}`).",
        "",
        "| k | Speedup | OOF NLL | Δ vs Best | Top-1 | Jump NLL | HoldS NLL | Pareto |",
        "|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in pr["frontier"]:
        mk = "yes" if r["is_pareto_optimal"] else ""
        lines.append(
            f"| {r['k']} | {r['speedup_vs_full']:.2f}x | {r['oof_nll']:.6f} | "
            f"{r['delta_vs_best_nll']:+.6f} | {r['oof_top1']:.5f} | "
            f"{r['jump_nll']:.5f} | {r['hold_start_nll']:.5f} | {mk} |"
        )
    cal = report["low_eff_td_calibration"]
    lines += ["", f"## Low-`eff_td < {cal['max_eff_td']:.2f}` Calibration"]
    if cal["status"] == "ok":
        lines.append(
            f"- Steps={cal['n_steps']} ({cal['n_songs']} songs) | T=1.0 "
            f"NLL={cal['baseline_temp1_nll']:.5f} (ECE={cal['baseline_temp1_ece']:.5f}) "
            f"-> T={cal['selected_temperature']:.2f} NLL={cal['selected_temp_nll']:.5f} "
            f"(ECE={cal['selected_temp_ece']:.5f}, Δ={cal['delta_nll_vs_temp1']:+.5f})"
        )
        lines.append(
            f"- Best hold-start threshold: {cal['best_hold_start_threshold']:.2f} "
            f"(F1={cal['best_hold_start_f1']:.4f})"
        )
    else:
        lines.append(f"- Status: {cal['status']}")
    return "\n".join(lines) + "\n"


__all__ = [
    "DEFAULT_OOD_TOKENS",
    "OodFirewallError",
    "SCHEMA_VERSION",
    "Stage1Cache",
    "Stage2Cache",
    "assert_not_ood_path",
    "build_sandbox_report",
    "evaluate_stage2_predictions",
    "fit_simplex_weights_bce",
    "fit_simplex_weights_nll",
    "inspect_stage1_dir",
    "load_champion_stage2_weights",
    "load_stage1_member_caches",
    "load_stage2_bundle_npz",
    "load_stage2_cache_dir",
    "load_stage2_manifest_charts",
    "make_song_cv_folds",
    "optimize_stage1_blend_cv",
    "optimize_stage2_blend_cv",
    "prune_ensemble_pareto",
    "render_markdown_report",
    "sweep_low_density_calibration_cv",
    "to_canonical_log_probs",
]
