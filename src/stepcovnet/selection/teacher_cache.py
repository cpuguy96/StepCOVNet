"""Offline multi-teacher K4-TTA distribution caching for Stage-2 KD."""

from __future__ import annotations

import contextlib
import ctypes
import dataclasses
import gc
import io
import os
import pathlib
import pickle
import time
import zipfile
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from stepcovnet import runtime
from stepcovnet.selection import (
    config,
    constants,
    datasets,
    evaluation,
    models,
    teacher_bundle_io,
)

LOW_RAM_BYTES = 24 * 1024**3
LOW_RAM_LAZY_CACHE_CAP = 48

_teacher_micro_from_totals = teacher_bundle_io._teacher_micro_from_totals
logits_to_probs = teacher_bundle_io.logits_to_probs
merge_teacher_bundles = teacher_bundle_io.merge_teacher_bundles
pack_chart_distribution = teacher_bundle_io.pack_chart_distribution
write_teacher_bundle = teacher_bundle_io.write_teacher_bundle


class _CheckpointMetaUnpickler(pickle.Unpickler):
    def persistent_load(self, pid: Any) -> Any:
        return None

    def find_class(self, module_name: str, global_name: str) -> Any:
        if module_name == "torch._utils":
            return lambda *_args, **_kwargs: None
        return super().find_class(module_name, global_name)


def _peek_checkpoint_meta(
    ckpt_path: str | pathlib.Path,
) -> tuple[str, int, str]:
    """Read ``(mert_file_suffix, audio_radius, model_type)`` without loading weights."""
    try:
        with zipfile.ZipFile(pathlib.Path(ckpt_path), "r") as zf:
            pkl_name = next(
                n for n in zf.namelist() if n.endswith("/data.pkl") or n == "data.pkl"
            )
            obj = _CheckpointMetaUnpickler(io.BytesIO(zf.read(pkl_name))).load()
        exp_d = obj["experiment"]
        ds_d = exp_d["dataset"]
        m_d = exp_d.get("model", {})
        return (
            str(ds_d.get("mert_file_suffix", "")),
            int(ds_d["audio_radius"]),
            str(m_d.get("model_type", "")),
        )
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
        return ("", -1, "")


def peek_checkpoint_audio_radius(ckpt_path: str | pathlib.Path) -> int:
    """Read ``dataset.audio_radius`` from a zip checkpoint without loading weights."""
    return _peek_checkpoint_meta(ckpt_path)[1]


def is_low_ram_host(*, os_mod: Any = os) -> bool:
    """Return True when total POSIX host RAM is strictly below 24 GiB."""
    try:
        page_size = os_mod.sysconf("SC_PAGE_SIZE")
        phys_pages = os_mod.sysconf("SC_PHYS_PAGES")
        total_ram = int(page_size) * int(phys_pages)
    except (AttributeError, OSError, ValueError):
        return False
    return 0 < total_ram < LOW_RAM_BYTES


def resolve_lazy_audio_cache_size(
    requested: int, base_size: int, *, os_mod: Any = os
) -> int:
    """Resolve effective lazy audio cache size, capping on low-RAM hosts."""
    if requested > 0:
        return int(requested)
    base = max(1, int(base_size))
    if is_low_ram_host(os_mod=os_mod):
        return min(base, LOW_RAM_LAZY_CACHE_CAP)
    return base


def override_corpus_fields(
    base_ds: config.SelectionDatasetConfig,
    override_ds: config.SelectionDatasetConfig | None,
) -> config.SelectionDatasetConfig:
    """Apply corpus/split source overrides while keeping model feature settings."""
    if override_ds is None:
        return base_ds
    return dataclasses.replace(
        base_ds,
        training_index_path=override_ds.training_index_path,
        data_root=override_ds.data_root,
        extra_sources=override_ds.extra_sources,
        include_bundles=override_ds.include_bundles,
        exclude_bundles=override_ds.exclude_bundles,
        exclude_difficulties=override_ds.exclude_difficulties,
        exclude_normalized_ids=override_ds.exclude_normalized_ids,
        max_train_songs=override_ds.max_train_songs,
        max_val_songs=override_ds.max_val_songs,
    )


def dataset_cache_key(
    ds_cfg: config.SelectionDatasetConfig, split: str
) -> tuple[Any, ...]:
    """Build hashable key identifying identical split-loading configurations."""
    return (
        split,
        ds_cfg.training_index_path,
        ds_cfg.data_root,
        ds_cfg.extra_sources,
        ds_cfg.audio_feature_type,
        ds_cfg.mert_features_dir,
        ds_cfg.mert_file_suffix,
        ds_cfg.secondary_mert_file_suffix,
        ds_cfg.include_bundles,
        ds_cfg.exclude_bundles,
        ds_cfg.exclude_difficulties,
        ds_cfg.exclude_normalized_ids,
        ds_cfg.max_train_songs,
        ds_cfg.max_val_songs,
        ds_cfg.audio_cache_dtype,
    )


def _validate_aligned_charts(
    ref_meta: Sequence[tuple[str, str, int, np.ndarray]],
    cur_charts: Sequence[datasets.SelectionChart],
    model_idx: int,
) -> None:
    if len(cur_charts) != len(ref_meta):
        raise ValueError(
            f"Checkpoint {model_idx} loaded {len(cur_charts)} charts vs "
            f"checkpoint 0's {len(ref_meta)}"
        )
    for c_idx, ((ref_song, _ref_diff, ref_steps, ref_codes), c_cur) in enumerate(
        zip(ref_meta, cur_charts, strict=True)
    ):
        if c_cur.n_steps != ref_steps or not np.array_equal(
            ref_codes, c_cur.arrow_codes
        ):
            raise ValueError(
                f"Chart mismatch at index {c_idx} between checkpoint 0 "
                f"({ref_song}) and checkpoint {model_idx} ({c_cur.song_key})"
            )


def _trim_host_memory() -> None:
    """Ask glibc to return freed malloc arenas to the OS on Linux hosts."""
    if os.name != "posix":
        return
    with contextlib.suppress(Exception):
        ctypes.CDLL("libc.so.6").malloc_trim(0)


def _clear_charts_aux_cache(charts: Sequence[datasets.SelectionChart]) -> None:
    """Release all per-chart precomputed audio/motif buffers to cap peak host RAM."""
    seen_caches: set[int] = set()
    for ch in charts:
        ch._aux_cache.clear()
        ch._motif_v3_cand_cache.clear()
        ch._motif_index_cache = None
        ch._ddcl_mert_pooled_cache = None
        ch._mert_accent_cache = None
        ch._sustain_to_next_cache = None
        ch._mirrored_codes_cache.clear()
        ch._mirrored_prev_cache.clear()
        loader = ch._song_audio_loader
        closure = getattr(loader, "__closure__", None)
        if closure:
            for cell in closure:
                try:
                    obj = cell.cell_contents
                except ValueError:
                    continue
                if hasattr(obj, "clear") and hasattr(obj, "cached_song_count"):
                    oid = id(obj)
                    if oid not in seen_caches:
                        seen_caches.add(oid)
                        obj.clear()


def cache_selection_teacher_logits(
    checkpoint_paths: Sequence[str | pathlib.Path],
    output_path: str | pathlib.Path,
    *,
    weights: Sequence[float] | None = None,
    blend_mode: str = "probs",
    k4_tta: bool = False,
    split: str = "train",
    dataset_config_path: str | pathlib.Path = "",
    top_k: int = 32,
    temperature: float = 1.0,
    device: str | torch.device = "auto",
    max_charts: int | None = None,
    use_amp: bool = True,
    batch_size: int = 16,
    ddcl_batch_size: int = 512,
    ddcl_target_steps: int = 0,
    lazy_audio_cache_size: int = 0,
    prewarm_workers: int = 0,
    os_mod: Any = os,
    is_low_ram_fn: Any = None,
) -> dict[str, Any]:
    """Evaluate teacher checkpoints one at a time (model-major) and write KD bundle."""
    k_val = int(top_k)
    if not 1 <= k_val <= constants.N_ARROW_CLASSES:
        raise ValueError(
            f"top_k must be in [1, {constants.N_ARROW_CLASSES}], got {top_k}"
        )
    temp = float(temperature)
    if temp <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if blend_mode not in evaluation.VALID_ENSEMBLE_BLEND_MODES:
        raise ValueError(
            f"blend_mode must be in {evaluation.VALID_ENSEMBLE_BLEND_MODES}, "
            f"got {blend_mode!r}"
        )

    norm_weights = evaluation.normalize_ensemble_weights(len(checkpoint_paths), weights)
    target_device = (
        runtime.resolve_device(device) if isinstance(device, str) else device
    )
    amp_dtype = (
        runtime.resolve_amp_dtype("auto", target_device)
        if (use_amp and target_device.type == "cuda")
        else None
    )
    eval_precision = (
        "fp32" if not use_amp else ("auto" if target_device.type == "cuda" else None)
    )
    low_ram_check = (
        (lambda: is_low_ram_host(os_mod=os_mod))
        if is_low_ram_fn is None
        else is_low_ram_fn
    )
    override_ds: config.SelectionDatasetConfig | None = None
    if str(dataset_config_path).strip():
        override_ds = config.SelectionExperimentConfig.from_json(
            dataset_config_path
        ).dataset

    chart_cache: dict[tuple[Any, ...], list[datasets.SelectionChart]] = {}
    last_prewarmed_radius: dict[tuple[Any, ...], int] = {}
    ref_meta: list[tuple[str, str, int, np.ndarray]] = []
    accum: list[np.ndarray] = []
    n_models = len(checkpoint_paths)
    t_all = time.monotonic()

    peeked_meta = [_peek_checkpoint_meta(p) for p in checkpoint_paths]
    peeked_radii = [peek_checkpoint_audio_radius(p) for p in checkpoint_paths]
    exec_order = list(range(n_models))
    if n_models > 2:
        exec_order.sort(key=lambda i: (peeked_meta[i][0], peeked_radii[i]))

    group_needs_ddcl: dict[tuple[str, int], bool] = {}
    for suffix_i, radius_i, mtype_i in peeked_meta:
        gkey = (suffix_i, radius_i)
        is_ddcl_or_unknown = (not mtype_i) or ("ddcl" in mtype_i.lower())
        group_needs_ddcl[gkey] = group_needs_ddcl.get(gkey, False) or is_ddcl_or_unknown

    for step_pos, m_idx in enumerate(exec_order):
        ckpt_path = checkpoint_paths[m_idx]
        t_ckpt = time.monotonic()
        mdl, exp, _ = models.load_selection_checkpoint(ckpt_path, device=target_device)
        eff_ds = override_corpus_fields(exp.dataset, override_ds)
        eff_ds = dataclasses.replace(
            eff_ds,
            lazy_audio_cache_size=resolve_lazy_audio_cache_size(
                int(lazy_audio_cache_size),
                int(eff_ds.lazy_audio_cache_size),
                os_mod=os_mod,
            ),
        )
        cache_key = dataset_cache_key(eff_ds, split)
        if cache_key not in chart_cache:
            # Evict stale feature backbones (e.g. MuQ -> MERT) before loading a new split.
            if chart_cache:
                for old_charts in chart_cache.values():
                    _clear_charts_aux_cache(old_charts)
                chart_cache.clear()
                last_prewarmed_radius.clear()
                gc.collect()
                _trim_host_memory()
            loaded_charts = datasets.load_selection_split(eff_ds, split=split)
            if max_charts is not None and max_charts > 0:
                loaded_charts = loaded_charts[: int(max_charts)]
            chart_cache[cache_key] = loaded_charts
        m_charts = chart_cache[cache_key]

        if step_pos == 0:
            seen_keys: set[tuple[str, str]] = set()
            for ch in m_charts:
                ref_meta.append(
                    (
                        ch.song_key,
                        ch.difficulty,
                        int(ch.n_steps),
                        np.asarray(ch.arrow_codes, dtype=np.int64).copy(),
                    )
                )
                if ch.n_steps == 0:
                    accum.append(
                        np.zeros((0, constants.N_ARROW_CLASSES), dtype=np.float32)
                    )
                    continue
                key = (ch.song_key, ch.difficulty)
                if key in seen_keys:
                    raise ValueError(
                        f"Duplicate chart key {key!r} encountered when caching KD bundle"
                    )
                seen_keys.add(key)
                accum.append(
                    np.zeros((ch.n_steps, constants.N_ARROW_CLASSES), dtype=np.float32)
                )
        else:
            _validate_aligned_charts(ref_meta, m_charts, m_idx)

        if (
            eff_ds.audio_feature_type == constants.AUDIO_TYPE_MERT
            and last_prewarmed_radius.get(cache_key) != int(eff_ds.audio_radius)
        ):
            # Evict previous radius's _aux_cache so multi-radius runs never stack 2x RAM.
            if cache_key in last_prewarmed_radius:
                _clear_charts_aux_cache(m_charts)
                gc.collect()
                _trim_host_memory()
            need_ddcl_pooled = group_needs_ddcl.get(
                (str(eff_ds.mert_file_suffix), int(eff_ds.audio_radius)), True
            ) or ("ddcl" in str(exp.model.model_type).lower())
            datasets.precompute_selection_aux(
                m_charts,
                eff_ds,
                max_aux_cache_bytes=0,
                include_ddcl_mert_pooled=need_ddcl_pooled,
                num_workers=int(prewarm_workers),
            )
            last_prewarmed_radius[cache_key] = int(eff_ds.audio_radius)

        weight_m = float(norm_weights[m_idx])
        eff_ddcl_target_steps = evaluation.resolve_effective_ddcl_target_steps(
            int(ddcl_target_steps), exp, target_device
        )

        per_chart_logits = evaluation.predict_charts_logits_batched(
            mdl,
            m_charts,
            exp,
            device=target_device,
            k4_tta=k4_tta,
            blend_mode=blend_mode,
            eval_chart_batch_size=max(1, int(batch_size)),
            ddcl_batch_size=max(1, int(ddcl_batch_size)),
            precision=eval_precision,
            ddcl_target_steps=eff_ddcl_target_steps,
        )
        for c_idx, (ch, logits_m) in enumerate(
            zip(m_charts, per_chart_logits, strict=True)
        ):
            if ch.n_steps == 0:
                continue
            if blend_mode == "probs":
                accum[c_idx] += weight_m * logits_to_probs(logits_m, temperature=1.0)
            else:
                accum[c_idx] += weight_m * logits_m.astype(np.float32, copy=False)

        if n_models > 1 and low_ram_check():
            for ch in m_charts:
                ch._aux_cache.clear()
        del per_chart_logits, mdl
        if target_device.type != "cpu" or len(m_charts) >= 16:
            gc.collect()
            _trim_host_memory()
        if target_device.type == "cuda":
            torch.cuda.empty_cache()

        dt = time.monotonic() - t_ckpt
        elapsed = time.monotonic() - t_all
        eta = (elapsed / (step_pos + 1)) * max(0, n_models - (step_pos + 1))
        ckpt_p = pathlib.Path(ckpt_path)
        print(
            f"[cache teacher KD] [{step_pos + 1}/{n_models}] {exp.model.model_type} "
            f"{ckpt_p.parent.name}/{ckpt_p.name} w={weight_m:.4f} "
            f"ddcl_tgt={eff_ddcl_target_steps} done in {dt:.1f}s "
            f"(elapsed={elapsed:.1f}s, eta={eta:.1f}s)",
            flush=True,
        )

    if low_ram_check():
        for old_charts in chart_cache.values():
            _clear_charts_aux_cache(old_charts)
    chart_cache.clear()
    gc.collect()

    entries: list[tuple[str, str, np.ndarray | None, np.ndarray]] = []
    totals = {
        "n_steps": 0.0,
        "loss_sum": 0.0,
        "top1_hits": 0.0,
        "top2_hits": 0.0,
        "n_hold": 0.0,
        "hold_hits": 0.0,
    }

    for c_idx, (ref_song, ref_diff, ref_steps, ref_codes) in enumerate(ref_meta):
        if ref_steps == 0:
            continue
        blended_logits = (
            np.log(np.clip(accum[c_idx], 1e-12, None)).astype(np.float32)
            if blend_mode == "probs"
            else accum[c_idx]
        )
        scores = evaluation.score_chart_logits(blended_logits, ref_codes)
        for key in totals:
            totals[key] += scores[key]

        probs = logits_to_probs(blended_logits, temperature=temp)
        top_idx, top_probs = pack_chart_distribution(probs, top_k=k_val)
        entries.append((ref_song, ref_diff, top_idx, top_probs))

    out_p = pathlib.Path(output_path)
    write_teacher_bundle(
        out_p,
        entries,
        top_k=k_val,
        temperature=temp,
        k4_tta=k4_tta,
        blend_mode=blend_mode,
    )
    return {
        "output_path": str(out_p),
        "bytes": int(out_p.stat().st_size),
        "checkpoints": [str(p) for p in checkpoint_paths],
        "weights": list(norm_weights),
        "blend_mode": blend_mode,
        "k4_tta": bool(k4_tta),
        "amp": str(amp_dtype) if amp_dtype is not None else "fp32",
        "batch_size": max(1, int(batch_size)),
        "ddcl_batch_size": max(1, int(ddcl_batch_size)),
        "ddcl_target_steps": int(ddcl_target_steps),
        "split": split,
        "top_k": k_val,
        "temperature": temp,
        "n_charts": len(entries),
        "n_steps": int(totals["n_steps"]),
        "teacher_micro": _teacher_micro_from_totals(totals),
    }


__all__ = [
    "LOW_RAM_BYTES",
    "LOW_RAM_LAZY_CACHE_CAP",
    "cache_selection_teacher_logits",
    "dataset_cache_key",
    "is_low_ram_host",
    "logits_to_probs",
    "merge_teacher_bundles",
    "override_corpus_fields",
    "pack_chart_distribution",
    "peek_checkpoint_audio_radius",
    "resolve_lazy_audio_cache_size",
    "write_teacher_bundle",
]
