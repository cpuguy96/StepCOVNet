"""Blind OOD firewall and shard-metadata validation for Phase 3 KD caching."""

from __future__ import annotations

import collections.abc as cabc
import io
import json
import math
import pathlib
import pickle
import zipfile
from typing import Any

import numpy as np

from stepcovnet.core import ood_firewall
from stepcovnet.stage2 import config, constants

TEACHER_KD_FORMAT = "stepcovnet_teacher_kd_v1"


class _CheckpointMetaUnpickler(pickle.Unpickler):
    def persistent_load(self, pid: Any) -> Any:
        return None

    def find_class(self, module_name: str, global_name: str) -> Any:
        if module_name == "torch._utils":
            return lambda *_args, **_kwargs: None
        return super().find_class(module_name, global_name)


def _read_checkpoint_exp_meta(ckpt_path: str | pathlib.Path) -> dict[str, Any] | None:
    """Read ``experiment`` metadata dict from a zip checkpoint without weights."""
    try:
        with zipfile.ZipFile(pathlib.Path(ckpt_path), "r") as zf:
            pkl_name = next(
                n for n in zf.namelist() if n.endswith("/data.pkl") or n == "data.pkl"
            )
            obj = _CheckpointMetaUnpickler(io.BytesIO(zf.read(pkl_name))).load()
        exp_d = obj["experiment"]
        return exp_d if isinstance(exp_d, dict) else None
    except (
        OSError,
        zipfile.BadZipFile,
        KeyError,
        TypeError,
        ValueError,
        StopIteration,
        pickle.UnpicklingError,
        AttributeError,
        EOFError,
    ):
        return None


def peek_checkpoint_needs_ddcl_pooled(ckpt_path: str | pathlib.Path) -> bool:
    """Return True if checkpoint may need pre-pooled ``(N, 2, D)`` MERT arrays."""
    exp_d = _read_checkpoint_exp_meta(ckpt_path)
    if exp_d is None:
        return True
    try:
        m_d = exp_d.get("model", {})
        mtype = str(m_d.get("model_type") or "").lower()
        return (
            (not mtype)
            or ("ddcl" in mtype)
            or bool(m_d.get("use_mert_attack_sustain", False))
        )
    except (TypeError, ValueError, AttributeError):
        return True


def _collect_dataset_config_targets(cfg_obj: Any) -> list[str]:
    """Return manifest/source paths extracted from a dataset JSON object."""
    ds = cfg_obj.get("dataset", cfg_obj) if isinstance(cfg_obj, dict) else None
    if not isinstance(ds, dict):
        return []
    found = [
        ds[k]
        for k in ("training_index_path", "val_index_path", "data_root", "manifest")
        if isinstance(ds.get(k), str) and ds[k].strip()
    ]
    seqs = [
        val
        for k in (
            "include_bundles",
            "manifest_paths",
            "training_index_paths",
            "eval_suites",
        )
        if isinstance(val := ds.get(k), (list, tuple))
    ] + [
        p if isinstance(p, (list, tuple)) else (p,)
        for p in (ds.get("extra_sources") or ())
    ]
    found.extend(
        str(x) for seq in seqs for x in seq if isinstance(x, str) and x.strip()
    )
    return found


def validate_distill_inputs(
    paths: cabc.Sequence[str | pathlib.Path],
    *,
    dataset_config_path: str | pathlib.Path = "",
    context: str = "phase3_distill",
) -> list[str]:
    """Enforce the Blind OOD firewall on manifest, config, and shard paths."""
    items = [(str(x).strip(), context) for x in paths if str(x).strip()]
    if cfg_text := str(dataset_config_path).strip():
        ctx_cfg, cfg_p = f"{context}.config", pathlib.Path(cfg_text)
        items.append((cfg_text, ctx_cfg))
        if cfg_p.is_file():
            raw = json.loads(cfg_p.read_text(encoding="utf-8"))
            items.extend((t, ctx_cfg) for t in _collect_dataset_config_targets(raw))
    for text, ctx in items:
        ood_firewall.assert_inner_search_allowed(
            text, allow_outer_promotion_gate=False, context=ctx
        )
    return list(dict.fromkeys(text for text, _ in items))


def validate_checkpoint_eff_ds(
    ckpt_path: str | pathlib.Path,
    *,
    override_ds: config.SelectionDatasetConfig | None = None,
    context: str = "phase3_distill.checkpoint",
) -> list[str]:
    """Validate one checkpoint path and its resolved ``eff_ds`` before scoring."""
    ckpt_str = str(ckpt_path).strip()
    ood_firewall.assert_inner_search_allowed(
        ckpt_str, allow_outer_promotion_gate=False, context=context
    )
    targets: list[str] = []
    exp_d = _read_checkpoint_exp_meta(ckpt_path)
    if exp_d is not None and isinstance(exp_d.get("dataset"), dict):
        raw_ds = dict(exp_d["dataset"])
        if override_ds is not None:
            raw_ds["training_index_path"] = override_ds.training_index_path
            raw_ds["data_root"] = override_ds.data_root
            raw_ds["extra_sources"] = [list(s) for s in override_ds.extra_sources]
            raw_ds["include_bundles"] = list(override_ds.include_bundles)
        targets.extend(_collect_dataset_config_targets(raw_ds))
    elif override_ds is not None:
        targets.extend(_collect_dataset_config_targets(override_ds.as_dict()))
    for target in targets:
        ood_firewall.assert_inner_search_allowed(
            target, allow_outer_promotion_gate=False, context=context
        )
    return list(dict.fromkeys(targets))


def _validate_shard_metas(
    metas: cabc.Sequence[dict[str, Any]],
    *,
    require_matching_top_k: bool = True,
) -> list[list[str]]:
    """Validate format, compatibility flags, keys, and OOD firewall across shards."""
    ref = metas[0]
    for i, meta in enumerate(metas):
        if meta.get("format") != TEACHER_KD_FORMAT:
            raise ValueError(
                f"Shard {i} format must be {TEACHER_KD_FORMAT!r}, got {meta.get('format')!r}"
            )
        if not isinstance(meta.get("keys"), list):
            raise ValueError(f"Shard {i} missing valid 'keys' list")
        top_k = meta.get("top_k")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError(f"Shard {i} missing valid 'top_k' integer")
        for k in ("source_manifests", "manifest_paths", "training_index_paths"):
            if isinstance(meta.get(k), list):
                validate_distill_inputs(meta[k], context=f"phase3_distill.shard{i}.{k}")
        meta_targets = _collect_dataset_config_targets(meta)
        if meta_targets:
            validate_distill_inputs(
                meta_targets, context=f"phase3_distill.shard{i}.meta"
            )
    ref_keys = ref["keys"]
    ref_temp = float(ref.get("temperature", 1.0))
    ref_blend = str(ref.get("blend_mode", "probs"))
    ref_k4 = bool(ref.get("k4_tta", False))
    ref_topk = int(ref["top_k"])
    for i, meta in enumerate(metas[1:], start=1):
        if not math.isclose(
            float(meta.get("temperature", 1.0)), ref_temp, rel_tol=1e-6, abs_tol=1e-9
        ):
            raise ValueError(
                f"Shard {i} temperature mismatch shard 0 "
                f"({meta.get('temperature')} vs {ref_temp})"
            )
        if str(meta.get("blend_mode", "probs")) != ref_blend:
            raise ValueError(
                f"Shard {i} blend_mode mismatch shard 0 "
                f"({meta.get('blend_mode')!r} vs {ref_blend!r})"
            )
        if bool(meta.get("k4_tta", False)) != ref_k4:
            raise ValueError(
                f"Shard {i} k4_tta mismatch shard 0 "
                f"({bool(meta.get('k4_tta', False))} vs {ref_k4})"
            )
        if require_matching_top_k and int(meta["top_k"]) != ref_topk:
            raise ValueError(
                f"Shard {i} top_k mismatch shard 0 ({meta['top_k']} vs {ref_topk})"
            )
        if meta["keys"] != ref_keys:
            raise ValueError(
                f"Shard {i} keys mismatch shard 0 ({len(meta['keys'])} vs {len(ref_keys)})"
            )
    for song_key in sorted({str(pair[0]) for pair in ref_keys}):
        ood_firewall.assert_inner_search_allowed_song_key(
            song_key,
            allow_outer_promotion_gate=False,
            context="phase3_distill.shards.charts",
        )
    return ref_keys


def _is_valid_teacher_shard(shard_path: pathlib.Path) -> bool:
    """Validate zip readability, ``__meta__``, format, keys, and ``top_k`` on reuse."""
    if not shard_path.is_file() or shard_path.stat().st_size <= 0:
        return False
    if not zipfile.is_zipfile(shard_path):
        return False
    try:
        with zipfile.ZipFile(shard_path, "r") as zf:
            names = set(zf.namelist())
        if "__meta__.npy" not in names:
            return False
        with np.load(shard_path, allow_pickle=False) as arc:
            meta = json.loads(str(arc["__meta__"].item()))
    except (
        OSError,
        ValueError,
        EOFError,
        KeyError,
        zipfile.BadZipFile,
        json.JSONDecodeError,
    ):
        return False
    if not isinstance(meta, dict) or meta.get("format") != TEACHER_KD_FORMAT:
        return False
    keys = meta.get("keys")
    top_k = meta.get("top_k")
    n_classes = meta.get("n_classes", constants.N_ARROW_CLASSES)
    if (
        not isinstance(keys, list)
        or not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or top_k < 1
        or not isinstance(n_classes, int)
        or isinstance(n_classes, bool)
        or n_classes < 1
    ):
        return False
    if not all(f"prob_{idx}.npy" in names for idx in range(len(keys))):
        return False
    if top_k < n_classes:
        return all(f"idx_{idx}.npy" in names for idx in range(len(keys)))
    return True


__all__ = [
    "TEACHER_KD_FORMAT",
    "_collect_dataset_config_targets",
    "_is_valid_teacher_shard",
    "_validate_shard_metas",
    "peek_checkpoint_needs_ddcl_pooled",
    "validate_checkpoint_eff_ds",
    "validate_distill_inputs",
]
