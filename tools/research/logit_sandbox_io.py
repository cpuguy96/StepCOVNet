"""I/O, Blind OOD firewall, and cache loaders for the zero-GPU logit sandbox."""

from __future__ import annotations

import collections.abc
import dataclasses
import json
import pathlib
import re
from typing import Any

import numpy as np
from scipy import special

from stepcovnet.stage2 import config, constants, datasets

SCHEMA_VERSION = 1
DEFAULT_OOD_TOKENS: tuple[str, ...] = (
    "cute",
    "sweet_arrows",
    "sweet3",
    "mg_ood",
    "blind_ood",
    "ood_multigenre",
    "ood",
    "eval_e2e_multigenre",
)
_DEFAULT_OOD_RE = re.compile(
    r"(?<![a-z])(?:"
    r"cute|sweet_?arrows|sweet_?3|mg_?ood|mg_198|blind_?(?:ood|mg|suite)|"
    r"ood_?multigenre|ood|eval_?e2e_?multigenre"
    r")(?![a-z])"
)
_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")
PROB_CLIP = 1e-12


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
    normalized = _CAMEL_RE.sub(r"\1_\2", str(value)).lower()
    if ood_tokens is DEFAULT_OOD_TOKENS:
        pattern = _DEFAULT_OOD_RE
    else:
        escaped = [re.escape(tok.lower()) for tok in ood_tokens if tok]
        pattern = re.compile(rf"(?<![a-z])(?:{'|'.join(escaped)})(?![a-z])")
    match = pattern.search(normalized)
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
        return np.log(np.clip(x, PROB_CLIP, 1.0)).astype(np.float32)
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
    return np.clip(x, PROB_CLIP, 1.0 - PROB_CLIP)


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
            elif yt.shape != y_on.shape or not np.array_equal(yt, y_on):
                raise ValueError(f"{p.name}: onset_targets mismatch")
            elif s_on is None or st.shape != s_on.shape or not np.array_equal(st, s_on):
                raise ValueError(f"{p.name}: song_ids mismatch")
            if "hold_probs" in d.files or "hold_logits" in d.files:
                hk = "hold_probs" if "hold_probs" in d.files else "hold_logits"
                hold_list.append(_to_binary_probs(d[hk]).reshape(-1))
                if "hold_targets" in d.files:
                    yh = np.asarray(d["hold_targets"], dtype=np.float64).reshape(-1)
                    sh = (
                        np.asarray(d["hold_song_ids"], dtype=str).reshape(-1)
                        if "hold_song_ids" in d.files
                        else st
                    )
                    if y_hd is None:
                        y_hd, s_hd = yh, sh
                    elif yh.shape != y_hd.shape or not np.array_equal(yh, y_hd):
                        raise ValueError(f"{p.name}: hold_targets mismatch")
                    elif (
                        s_hd is None
                        or sh.shape != s_hd.shape
                        or not np.array_equal(sh, s_hd)
                    ):
                        raise ValueError(f"{p.name}: hold_song_ids mismatch")
            else:
                all_hold = False
    assert y_on is not None and s_on is not None
    for sid in np.unique(s_on):
        assert_not_ood_path(
            str(sid),
            allow_outer_promotion_gate=allow_outer_promotion_gate,
            context="stage1_song_id",
        )
    if s_hd is not None:
        for sid in np.unique(s_hd):
            assert_not_ood_path(
                str(sid),
                allow_outer_promotion_gate=allow_outer_promotion_gate,
                context="stage1_hold_song_id",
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


__all__ = [
    "DEFAULT_OOD_TOKENS",
    "OodFirewallError",
    "PROB_CLIP",
    "SCHEMA_VERSION",
    "Stage1Cache",
    "Stage2Cache",
    "assert_not_ood_path",
    "load_stage1_member_caches",
    "load_stage2_bundle_npz",
    "load_stage2_cache_dir",
    "load_stage2_manifest_charts",
    "to_canonical_log_probs",
]
