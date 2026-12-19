"""Blind OOD firewall and shard-metadata validation for Phase 3 KD caching."""

from __future__ import annotations

import collections.abc as cabc
import json
import math
import pathlib
import zipfile
from typing import Any

import numpy as np

from stepcovnet.e2e_eval import ood_firewall
from stepcovnet.stage2 import config, teacher_bundle_io

TEACHER_KD_FORMAT = "stepcovnet_teacher_kd_v1"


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
        ds.get(k) or ()
        for k in (
            "include_bundles",
            "manifest_paths",
            "training_index_paths",
            "eval_suites",
        )
    ] + [p for p in (ds.get("extra_sources") or ()) if isinstance(p, (list, tuple))]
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
    exp_d = teacher_bundle_io._read_checkpoint_exp_meta(ckpt_path)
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


def _validate_shard_metas(metas: cabc.Sequence[dict[str, Any]]) -> list[list[str]]:
    """Validate format, compatibility flags, keys, and OOD firewall across shards."""
    ref = metas[0]
    for i, meta in enumerate(metas):
        if meta.get("format") != TEACHER_KD_FORMAT:
            raise ValueError(
                f"Shard {i} format must be {TEACHER_KD_FORMAT!r}, got {meta.get('format')!r}"
            )
        if not isinstance(meta.get("keys"), list):
            raise ValueError(f"Shard {i} missing valid 'keys' list")
        if not isinstance(meta.get("top_k"), int) or int(meta["top_k"]) < 1:
            raise ValueError(f"Shard {i} missing valid 'top_k' integer")
        for k in ("source_manifests", "manifest_paths", "training_index_paths"):
            if isinstance(meta.get(k), list):
                validate_distill_inputs(meta[k], context=f"phase3_distill.shard{i}.{k}")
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
        if int(meta["top_k"]) != ref_topk:
            raise ValueError(
                f"Shard {i} top_k mismatch shard 0 ({meta['top_k']} vs {ref_topk})"
            )
        if meta["keys"] != ref_keys:
            raise ValueError(
                f"Shard {i} keys mismatch shard 0 ({len(meta['keys'])} vs {len(ref_keys)})"
            )
    for song_key in sorted({str(pair[0]) for pair in ref_keys}):
        ood_firewall.assert_inner_search_allowed(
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
    if not isinstance(keys, list) or not isinstance(top_k, int) or top_k < 1:
        return False
    return all(f"prob_{idx}.npy" in names for idx in range(len(keys)))


__all__ = [
    "TEACHER_KD_FORMAT",
    "_collect_dataset_config_targets",
    "_is_valid_teacher_shard",
    "_validate_shard_metas",
    "validate_checkpoint_eff_ds",
    "validate_distill_inputs",
]
