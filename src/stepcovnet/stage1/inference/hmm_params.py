"""Train-split-only Stage-1 ``beat_hmm_params`` resolution and in-memory caching."""

from __future__ import annotations

import collections.abc
import contextlib
import dataclasses
import hashlib
import json
import os
import pathlib
from typing import Any

import numpy as np
import torch

from stepcovnet.dataset_prep import training_index
from stepcovnet.slot48 import placement_common as pc
from stepcovnet.stage1 import beat_hmm
from stepcovnet.stage1 import config as itgpt_config
from stepcovnet.stage1.inference import loaders as onset_models
from stepcovnet.stage1.trainers import checkpoints as itgpt_checkpoints

type BeatHmmParams = tuple[np.ndarray, np.ndarray, np.ndarray]

_BEAT_HMM_PARAMS_CACHE: dict[tuple[str, str, int], BeatHmmParams] = {}


def _resolve_disk_cache_dir() -> pathlib.Path:
    override = os.environ.get("STEPCOVNET_BEAT_HMM_CACHE_DIR", "").strip()
    if override:
        return pathlib.Path(override)
    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = pathlib.Path(xdg_cache) if xdg_cache else (pathlib.Path.home() / ".cache")
    return base / "stepcovnet" / "beat_hmm_cache"


def _disk_cache_path(cache_key: tuple[str, str, int]) -> pathlib.Path:
    digest = hashlib.sha256(f"{cache_key[0]}:{cache_key[1]}".encode()).hexdigest()[:32]
    return _resolve_disk_cache_dir() / f"{digest}.npz"


def _is_unmocked_miner() -> bool:
    fn = beat_hmm.mine_transitions_for_split
    return (
        callable(fn)
        and getattr(fn, "__module__", "") == beat_hmm.__name__
        and not hasattr(fn, "assert_called")
    )


def _load_disk_cache(cache_key: tuple[str, str, int]) -> BeatHmmParams | None:
    path = _disk_cache_path(cache_key)
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            return itgpt_checkpoints.deserialize_beat_hmm_params(
                {
                    "vocab_patterns": data["vocab_patterns"],
                    "log_uni": data["log_uni"],
                    "log_trans": data["log_trans"],
                }
            )
    except (OSError, ValueError, KeyError):
        return None


def _save_disk_cache(cache_key: tuple[str, str, int], params: BeatHmmParams) -> None:
    path = _disk_cache_path(cache_key)
    tmp_path = path.parent / f".{path.name}.{os.getpid()}.tmp.npz"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            tmp_path,
            vocab_patterns=np.asarray(params[0], dtype=np.float32),
            log_uni=np.asarray(params[1], dtype=np.float64),
            log_trans=np.asarray(params[2], dtype=np.float64),
        )
        tmp_path.replace(path)
    except OSError:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)


def clear_beat_hmm_params_cache() -> None:
    """Clear the process-local Stage-1 ``beat_hmm_params`` cache."""
    _BEAT_HMM_PARAMS_CACHE.clear()


def _unwrap_member(model: Any) -> Any:
    return getattr(model, "_orig_mod", model)


def _first_stage1_member(onset_model: Any) -> Any:
    if isinstance(onset_model, onset_models.OnsetEnsembleModelWrapper):
        if onset_model.models:
            return onset_model.models[0]
        return None
    return onset_model


def _load_dataset_cfg_from_json(
    cfg_path: str | pathlib.Path,
) -> itgpt_config.ItgptDatasetConfig | None:
    path = pathlib.Path(cfg_path)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(payload, collections.abc.Mapping):
        return None
    ds_raw = payload.get("dataset")
    if not isinstance(ds_raw, collections.abc.Mapping):
        return None
    return itgpt_config.ItgptDatasetConfig.from_dict(dict(ds_raw))


def resolve_stage1_dataset_config(
    onset_model: Any,
    *,
    checkpoint_paths: collections.abc.Sequence[str | pathlib.Path] | None = None,
) -> itgpt_config.ItgptDatasetConfig | None:
    """Resolve the first Stage-1 member's ``ItgptDatasetConfig`` from ``config.json``.

    Args:
        onset_model: Loaded Stage-1 placement model or
            :class:`OnsetEnsembleModelWrapper`.
        checkpoint_paths: Optional fallback sequence of checkpoint ``.pt`` paths
            matching ``onset_model`` when the model object lacks ``checkpoint_path``.

    Returns:
        Parsed :class:`ItgptDatasetConfig` for the first Stage-1 member, or ``None``
        when no training config metadata can be located.
    """
    first = _first_stage1_member(onset_model)
    if first is None:
        return None
    unwrapped = _unwrap_member(first)

    for obj in (unwrapped, first):
        ds_attr = getattr(obj, "dataset_config", None)
        if isinstance(ds_attr, itgpt_config.ItgptDatasetConfig):
            return ds_attr
        if isinstance(ds_attr, collections.abc.Mapping):
            return itgpt_config.ItgptDatasetConfig.from_dict(dict(ds_attr))

    for obj in (unwrapped, first):
        cfg_attr = getattr(obj, "config_path", None)
        if isinstance(cfg_attr, (str, pathlib.Path)) and str(cfg_attr).strip():
            ds_cfg = _load_dataset_cfg_from_json(cfg_attr)
            if ds_cfg is not None:
                return ds_cfg

    ckpt_candidates: list[str | pathlib.Path] = []
    for obj in (unwrapped, first):
        ckpt_attr = getattr(obj, "checkpoint_path", None)
        if isinstance(ckpt_attr, (str, pathlib.Path)) and str(ckpt_attr).strip():
            ckpt_candidates.append(ckpt_attr)
    if isinstance(onset_model, onset_models.OnsetEnsembleModelWrapper):
        ens_ckpts = onset_model.checkpoint_paths
        if ens_ckpts:
            ckpt_candidates.append(ens_ckpts[0])
    if checkpoint_paths:
        ckpt_candidates.append(checkpoint_paths[0])
    for obj in (unwrapped, first):
        soup_sources = getattr(obj, "soup_sources", None)
        if isinstance(soup_sources, collections.abc.Sequence) and not isinstance(
            soup_sources, (str, bytes)
        ):
            for src in soup_sources:
                if isinstance(src, (str, pathlib.Path)) and str(src).strip():
                    ckpt_candidates.append(src)

    seen_ckpts: set[str] = set()
    for ckpt in ckpt_candidates:
        ckpt_str = str(ckpt)
        if ckpt_str in seen_ckpts:
            continue
        seen_ckpts.add(ckpt_str)
        for cfg_candidate in onset_models.iter_checkpoint_config_candidates(ckpt):
            ds_cfg = _load_dataset_cfg_from_json(cfg_candidate)
            if ds_cfg is not None:
                return ds_cfg
    return None


def resolve_stage1_vocab_patterns(
    onset_model: Any,
) -> torch.Tensor | np.ndarray | None:
    """Return the first Stage-1 member's populated ``beat_vocab_patterns`` if present.

    Args:
        onset_model: Loaded Stage-1 placement model or
            :class:`OnsetEnsembleModelWrapper`.

    Returns:
        Populated canonical beat-pattern table ``(K + 1, 48)``, or ``None``.
    """
    first = _first_stage1_member(onset_model)
    if first is None:
        return None
    unwrapped = _unwrap_member(first)
    vocab = getattr(unwrapped, "beat_vocab_patterns", None)
    if vocab is None and unwrapped is not first:
        vocab = getattr(first, "beat_vocab_patterns", None)
    if vocab is None:
        return None
    if isinstance(vocab, torch.Tensor):
        if vocab.numel() == 0 or float(vocab.abs().sum().item()) == 0.0:
            return None
        return vocab
    vocab_arr = np.asarray(vocab)
    if vocab_arr.size == 0 or float(np.abs(vocab_arr).sum()) == 0.0:
        return None
    return vocab_arr


def _manifest_stat_tag(path_str: str) -> str:
    if not path_str:
        return ""
    path = pathlib.Path(path_str)
    if not path.is_file():
        return "missing"
    stat = path.stat()
    return f"{stat.st_mtime_ns}:{stat.st_size}"


def _build_cache_key(
    dataset_cfg: itgpt_config.ItgptDatasetConfig,
    vocab_patterns: torch.Tensor | np.ndarray | None,
) -> tuple[str, str, int]:
    ds_payload: dict[str, Any] = {
        "dataset": dataclasses.asdict(dataset_cfg),
        "primary_stat": _manifest_stat_tag(dataset_cfg.training_index_path),
        "extra_stats": [
            _manifest_stat_tag(pair[0]) for pair in dataset_cfg.extra_sources if pair
        ],
    }
    ds_key = hashlib.sha256(
        json.dumps(ds_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()
    if vocab_patterns is None:
        vocab_hash = "none"
    else:
        vocab_np = (
            vocab_patterns.detach().cpu().numpy()
            if isinstance(vocab_patterns, torch.Tensor)
            else np.asarray(vocab_patterns)
        )
        vocab_f64 = np.ascontiguousarray(vocab_np, dtype=np.float64)
        hasher = hashlib.sha256()
        hasher.update(repr(vocab_f64.shape).encode("utf-8"))
        hasher.update(vocab_f64.tobytes())
        vocab_hash = hasher.hexdigest()
    return (ds_key, vocab_hash, id(beat_hmm.mine_transitions_for_split))


def _lookup_attached_beat_hmm_params(onset_model: Any) -> BeatHmmParams | None:
    if isinstance(onset_model, onset_models.OnsetEnsembleModelWrapper):
        if onset_model.beat_hmm_params is not None:
            return onset_model.beat_hmm_params
        for member in onset_model.models:
            params = getattr(_unwrap_member(member), "beat_hmm_params", None)
            if params is not None:
                return params
        return None
    return getattr(_unwrap_member(onset_model), "beat_hmm_params", None)


def attach_stage1_beat_hmm_params(
    onset_model: Any,
    params: BeatHmmParams | None,
) -> Any:
    """Attach mined ``beat_hmm_params`` onto ``onset_model`` without copying weights.

    Args:
        onset_model: Loaded Stage-1 placement model or
            :class:`OnsetEnsembleModelWrapper`.
        params: Mined ``(vocab_patterns, log_uni, log_trans)`` tuple or ``None``.

    Returns:
        Updated ``onset_model`` (new wrapper via ``dataclasses.replace`` for
        :class:`OnsetEnsembleModelWrapper`, or the same object otherwise).
    """
    if params is None:
        return onset_model
    if isinstance(onset_model, onset_models.OnsetEnsembleModelWrapper):
        if onset_model.beat_hmm_params is not None:
            return onset_model
        return dataclasses.replace(onset_model, beat_hmm_params=params)
    unwrapped = _unwrap_member(onset_model)
    with contextlib.suppress(AttributeError, TypeError):
        unwrapped.beat_hmm_params = params
    return onset_model


def resolve_stage1_beat_hmm_params(
    onset_model: Any,
    *,
    s1_beat_hmm_alpha: float = 0.0,
    explicit_params: BeatHmmParams | None = None,
    checkpoint_paths: collections.abc.Sequence[str | pathlib.Path] | None = None,
) -> BeatHmmParams | None:
    """Resolve or mine train-split-only Stage-1 ``beat_hmm_params`` when HMM is active.

    Args:
        onset_model: Loaded Stage-1 placement model or
            :class:`OnsetEnsembleModelWrapper`.
        s1_beat_hmm_alpha: Stage-1 HMM blend weight (``<= 0.0`` is a zero-I/O no-op).
        explicit_params: Optional caller-provided ``(vocab_patterns, log_uni, log_trans)``.
        checkpoint_paths: Optional fallback Stage-1 checkpoint paths used to locate
            ``config.json`` when ``onset_model`` lacks ``checkpoint_path``.

    Returns:
        ``(vocab_patterns, log_uni, log_trans)`` tuple mined strictly from
        ``training_index.SPLIT_TRAIN``, or ``None`` when ``s1_beat_hmm_alpha <= 0.0``
        or no ``config.json`` dataset config is available.
    """
    if float(s1_beat_hmm_alpha) <= 0.0:
        return explicit_params
    if explicit_params is not None:
        return explicit_params
    attached = _lookup_attached_beat_hmm_params(onset_model)
    if attached is not None:
        return attached

    dataset_cfg = resolve_stage1_dataset_config(
        onset_model,
        checkpoint_paths=checkpoint_paths,
    )
    if dataset_cfg is None:
        return None
    vocab_patterns = resolve_stage1_vocab_patterns(onset_model)
    cache_key = _build_cache_key(dataset_cfg, vocab_patterns)
    cached = _BEAT_HMM_PARAMS_CACHE.get(cache_key)
    if cached is not None:
        return cached

    use_disk_cache = _is_unmocked_miner()
    if use_disk_cache:
        disk_cached = _load_disk_cache(cache_key)
        if disk_cached is not None:
            _BEAT_HMM_PARAMS_CACHE[cache_key] = disk_cached
            return disk_cached

    split_name = training_index.SPLIT_TRAIN
    assert split_name == training_index.SPLIT_TRAIN
    try:
        mined = beat_hmm.mine_transitions_for_split(
            dataset_cfg,
            split=split_name,
            vocab_patterns=vocab_patterns,
        )
    except (FileNotFoundError, OSError, ValueError) as exc:
        print(
            "[WARN] Stage-1 beat_hmm_params not embedded in checkpoint and "
            f"train corpus unavailable ({exc}); disabling Beat-HMM.",
            flush=True,
        )
        return None
    _BEAT_HMM_PARAMS_CACHE[cache_key] = mined
    if use_disk_cache:
        _save_disk_cache(cache_key, mined)
    return mined


def embed_beat_hmm_params_in_checkpoint(
    checkpoint_path: str | pathlib.Path,
    params: BeatHmmParams | None = None,
    *,
    overwrite: bool = False,
) -> bool:
    """Atomically embed ``beat_hmm_params`` into an existing Stage-1 ``.pt`` file.

    Returns ``True`` when the checkpoint was updated, or ``False`` when valid
    embedded ``beat_hmm_params`` already existed and ``overwrite=False``.
    """
    path = pathlib.Path(checkpoint_path)
    payload = pc.load_state_payload(path)
    if not overwrite:
        existing = itgpt_checkpoints.deserialize_beat_hmm_params(
            payload.get("beat_hmm_params")
        )
        if existing is not None:
            return False

    resolved = params
    if resolved is None:
        model = onset_models.load_onset_model_auto(path, device="cpu")
        resolved = resolve_stage1_beat_hmm_params(
            model,
            s1_beat_hmm_alpha=1.0,
            checkpoint_paths=(path,),
        )
    if resolved is None:
        raise RuntimeError(
            f"Could not resolve Stage-1 beat_hmm_params for checkpoint: {path}"
        )

    payload["beat_hmm_params"] = itgpt_checkpoints.serialize_beat_hmm_params(resolved)
    tmp_path = path.parent / f".{path.name}.{os.getpid()}.tmp"
    torch.save(payload, tmp_path)
    tmp_path.replace(path)
    return True


__all__ = [
    "BeatHmmParams",
    "attach_stage1_beat_hmm_params",
    "clear_beat_hmm_params_cache",
    "embed_beat_hmm_params_in_checkpoint",
    "resolve_stage1_beat_hmm_params",
    "resolve_stage1_dataset_config",
    "resolve_stage1_vocab_patterns",
]
