"""Offline multi-teacher K4-TTA distribution caching for Stage-2 KD."""

from __future__ import annotations

import contextlib
import dataclasses
import gc
import math
import os
import pathlib
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from stepcovnet import runtime
from stepcovnet.core import ood_firewall
from stepcovnet.stage2 import (
    config,
    constants,
    datasets,
    evaluation,
    models,
    teacher_accumulator,
    teacher_bundle_io,
)
from stepcovnet.stage2.datasets import aux_ram_cache
from stepcovnet.stage2.datasets import chart as chart_ds

LOW_RAM_BYTES = 24 * 1024**3
LOW_RAM_LAZY_CACHE_CAP = 48

_group_exec_order = teacher_bundle_io._group_exec_order
_partition_charts_by_song_budget = teacher_bundle_io._partition_charts_by_song_budget
_peek_checkpoint_meta = teacher_bundle_io._peek_checkpoint_meta
_read_checkpoint_exp_meta = teacher_bundle_io._read_checkpoint_exp_meta
_teacher_micro_from_totals = teacher_bundle_io._teacher_micro_from_totals
collect_ds_source_manifests = teacher_bundle_io.collect_ds_source_manifests
dataset_cache_key = teacher_bundle_io.dataset_cache_key
logits_to_probs = teacher_bundle_io.logits_to_probs
merge_teacher_bundles = teacher_bundle_io.merge_teacher_bundles
override_corpus_fields = teacher_bundle_io.override_corpus_fields
pack_chart_distribution = teacher_bundle_io.pack_chart_distribution
peek_checkpoint_audio_radius = teacher_bundle_io.peek_checkpoint_audio_radius
peek_checkpoint_aux_sig = teacher_bundle_io.peek_checkpoint_aux_sig
peek_checkpoint_needs_ddcl_pooled = teacher_bundle_io.peek_checkpoint_needs_ddcl_pooled
write_teacher_bundle = teacher_bundle_io.write_teacher_bundle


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


_trim_host_memory = teacher_accumulator.trim_host_memory


def _clear_charts_pooled_and_audio_cache(
    charts: Sequence[datasets.SelectionChart],
) -> None:
    """Release pooled MERT, derived aux/v3, and song-audio LRU buffers only."""
    for ch in charts:
        aux_ram_cache.clear_aux_cache(ch)
        chart_ds.clear_motif_v3_cache(ch)
        ch._ddcl_mert_pooled_cache = None
    teacher_accumulator.clear_song_audio_lru_caches(charts)


def _clear_charts_aux_cache(charts: Sequence[datasets.SelectionChart]) -> None:
    """Release all per-chart precomputed audio/motif buffers to cap peak host RAM."""
    _clear_charts_pooled_and_audio_cache(charts)
    for ch in charts:
        ch._motif_index_cache = None
        ch._mert_accent_cache = None
        ch._sustain_to_next_cache = None
        ch._local_audio_sim_cache = None
        ch._drum_local_sim_cache = None
        ch._chroma_contour_sim_cache = None
        ch._drum_repeat_mask_cache = None
        ch._mirrored_codes_cache.clear()
        ch._mirrored_prev_cache.clear()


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
    shard_output_paths: Sequence[str | pathlib.Path] | None = None,
) -> dict[str, Any]:
    """Evaluate teacher checkpoints one at a time (model-major) and write KD bundle."""
    k_val = int(top_k)
    if not 1 <= k_val <= constants.N_ARROW_CLASSES:
        raise ValueError(
            f"top_k must be in [1, {constants.N_ARROW_CLASSES}], got {top_k}"
        )
    temp = float(temperature)
    if not math.isfinite(temp) or temp <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    if blend_mode not in evaluation.VALID_ENSEMBLE_BLEND_MODES:
        raise ValueError(
            f"blend_mode must be in {evaluation.VALID_ENSEMBLE_BLEND_MODES}, "
            f"got {blend_mode!r}"
        )
    if shard_output_paths is not None and len(shard_output_paths) != len(
        checkpoint_paths
    ):
        raise ValueError(
            f"shard_output_paths length ({len(shard_output_paths)}) must match "
            f"checkpoint_paths length ({len(checkpoint_paths)})"
        )

    for ckpt_p in checkpoint_paths:
        ood_firewall.assert_inner_search_allowed(
            str(ckpt_p), allow_outer_promotion_gate=False, context="teacher_cache.ckpt"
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
    if cfg_text := str(dataset_config_path).strip():
        ood_firewall.assert_inner_search_allowed(
            cfg_text,
            allow_outer_promotion_gate=False,
            context="teacher_cache.dataset_config",
        )
        override_ds = config.SelectionExperimentConfig.from_json(cfg_text).dataset

    chart_cache: dict[tuple[Any, ...], list[datasets.SelectionChart]] = {}
    last_prewarmed_radius: dict[tuple[Any, ...], int] = {}
    last_prewarmed_has_pooled: dict[tuple[Any, ...], bool] = {}
    ref_meta: list[tuple[str, str, int, np.ndarray]] = []
    accum_handle: teacher_accumulator.LogitsAccumulator | None = None
    collected_manifests: list[str] = (
        [str(dataset_config_path).strip()] if str(dataset_config_path).strip() else []
    )
    n_models = len(checkpoint_paths)
    t_all = time.monotonic()

    peeked_meta = [_peek_checkpoint_meta(p) for p in checkpoint_paths]
    peeked_radii = [peek_checkpoint_audio_radius(p) for p in checkpoint_paths]
    peeked_needs_pooled = [
        peek_checkpoint_needs_ddcl_pooled(p) for p in checkpoint_paths
    ]
    exec_order = list(range(n_models))
    if n_models > 2:
        exec_order.sort(key=lambda i: (peeked_meta[i][0], peeked_radii[i]))

    group_needs_ddcl: dict[tuple[str, int], bool] = {}
    for (suffix_i, radius_i, _mtype_i), needs_i in zip(
        peeked_meta, peeked_needs_pooled, strict=True
    ):
        gkey = (suffix_i, radius_i)
        group_needs_ddcl[gkey] = group_needs_ddcl.get(gkey, False) or needs_i

    exec_groups = _group_exec_order(exec_order, peeked_meta, peeked_radii)
    completed_models = 0
    out_p = pathlib.Path(output_path)

    with contextlib.ExitStack() as accum_stack:
        for g_pos, group_indices in enumerate(exec_groups):
            t_group = time.monotonic()
            loaded_group: list[Any] = []
            swap_cuda = len(group_indices) > 1 and target_device.type == "cuda"
            load_dev = torch.device("cpu") if swap_cuda else target_device

            for m_idx in group_indices:
                ckpt_path = checkpoint_paths[m_idx]
                mdl, exp, _ = models.load_selection_checkpoint(
                    ckpt_path, device=load_dev
                )
                eff_ds = override_corpus_fields(exp.dataset, override_ds)
                eff_ds = dataclasses.replace(
                    eff_ds,
                    lazy_audio_cache_size=resolve_lazy_audio_cache_size(
                        int(lazy_audio_cache_size),
                        int(eff_ds.lazy_audio_cache_size),
                        os_mod=os_mod,
                    ),
                )
                for item_m in collect_ds_source_manifests(eff_ds):
                    ood_firewall.assert_inner_search_allowed(
                        item_m,
                        allow_outer_promotion_gate=False,
                        context="teacher_cache.checkpoint",
                    )
                    if item_m not in collected_manifests:
                        collected_manifests.append(item_m)
                cache_key = dataset_cache_key(eff_ds, split)
                eff_tgt = evaluation.resolve_effective_ddcl_target_steps(
                    int(ddcl_target_steps), exp, target_device
                )
                loaded_group.append(
                    (m_idx, ckpt_path, mdl, exp, eff_ds, cache_key, eff_tgt)
                )

            # Split further if resolved cache_key / audio_radius diverged after loading.
            subgroups: list[list[Any]] = []
            for item in loaded_group:
                if (
                    subgroups
                    and subgroups[-1][0][5] == item[5]
                    and int(subgroups[-1][0][4].audio_radius)
                    == int(item[4].audio_radius)
                ):
                    subgroups[-1].append(item)
                else:
                    subgroups.append([item])

            for sub in subgroups:
                _, _, _, exp0, eff_ds0, cache_key, _ = sub[0]
                if cache_key not in chart_cache:
                    # Evict stale feature backbones (e.g. MuQ -> MERT) before loading a new split.
                    if chart_cache:
                        for old_charts in chart_cache.values():
                            _clear_charts_aux_cache(old_charts)
                        chart_cache.clear()
                        last_prewarmed_radius.clear()
                        last_prewarmed_has_pooled.clear()
                        gc.collect()
                        _trim_host_memory()
                    loaded_charts = datasets.load_selection_split(eff_ds0, split=split)
                    for sk in sorted({ch.song_key for ch in loaded_charts}):
                        ood_firewall.assert_inner_search_allowed_song_key(
                            sk, context="teacher_cache.charts"
                        )
                    loaded_charts = teacher_accumulator.deduplicate_identical_charts(
                        loaded_charts
                    )
                    if max_charts is not None and max_charts > 0:
                        loaded_charts = loaded_charts[: int(max_charts)]
                    chart_cache[cache_key] = loaded_charts
                m_charts = chart_cache[cache_key]

                if not ref_meta:
                    ref_meta = teacher_accumulator.build_ref_meta(m_charts)
                    if shard_output_paths is None:
                        accum_handle = accum_stack.enter_context(
                            teacher_accumulator.allocate_logits_accumulator(
                                [rm[2] for rm in ref_meta],
                                use_memmap=bool(low_ram_check()),
                            )
                        )
                else:
                    _validate_aligned_charts(ref_meta, m_charts, sub[0][0])

                song_chunks = _partition_charts_by_song_budget(
                    m_charts, max_songs=int(eff_ds0.lazy_audio_cache_size)
                )
                n_chunks = len(song_chunks)
                need_ddcl_pooled = group_needs_ddcl.get(
                    (str(eff_ds0.mert_file_suffix), int(eff_ds0.audio_radius)), True
                ) or any(
                    "ddcl" in str(it[3].model.model_type).lower()
                    or bool(it[3].model.use_mert_attack_sustain)
                    for it in sub
                )
                chunk_precompute_aux = (
                    eff_ds0.audio_feature_type == constants.AUDIO_TYPE_MERT
                    and need_ddcl_pooled
                    and n_chunks > 1
                    and low_ram_check()
                )
                cur_radius = int(eff_ds0.audio_radius)
                warm_pooled_upfront = need_ddcl_pooled and not chunk_precompute_aux
                radius_changed = last_prewarmed_radius.get(cache_key) != cur_radius
                need_pooled_upgrade = warm_pooled_upfront and not (
                    last_prewarmed_has_pooled.get(cache_key, False)
                )
                if eff_ds0.audio_feature_type == constants.AUDIO_TYPE_MERT and (
                    radius_changed or need_pooled_upgrade
                ):
                    # Evict previous radius's aux cache so multi-radius runs never stack 2x RAM.
                    if radius_changed and cache_key in last_prewarmed_radius:
                        _clear_charts_aux_cache(m_charts)
                        gc.collect()
                        _trim_host_memory()
                    datasets.precompute_selection_aux(
                        m_charts,
                        eff_ds0,
                        max_aux_cache_bytes=0,
                        include_ddcl_mert_pooled=warm_pooled_upfront,
                        num_workers=int(prewarm_workers),
                    )
                    if not warm_pooled_upfront:
                        teacher_accumulator.clear_song_audio_lru_caches(m_charts)
                    last_prewarmed_radius[cache_key] = cur_radius
                    last_prewarmed_has_pooled[cache_key] = warm_pooled_upfront
                elif chunk_precompute_aux and last_prewarmed_has_pooled.get(
                    cache_key, False
                ):
                    _clear_charts_pooled_and_audio_cache(m_charts)
                    last_prewarmed_has_pooled[cache_key] = False
                    gc.collect()
                    _trim_host_memory()

                log_stride = max(1, n_chunks // 10)
                model_dt: dict[int, float] = {it[0]: 0.0 for it in sub}
                step_counts = [rm[2] for rm in ref_meta]
                force_mm = bool(
                    shard_output_paths is not None and low_ram_check() and len(sub) > 1
                )
                shard_waves = (
                    teacher_accumulator.split_shard_waves(sub, step_counts)
                    if force_mm
                    else [sub]
                )
                for wave in shard_waves:
                    charts_done = 0
                    with contextlib.ExitStack() as sub_stack:
                        per_model_handles: dict[
                            int, teacher_accumulator.LogitsAccumulator
                        ] = (
                            {
                                it[0]: sub_stack.enter_context(
                                    teacher_accumulator.allocate_logits_accumulator(
                                        step_counts,
                                        use_memmap=bool(low_ram_check()),
                                        threshold_bytes=0 if force_mm else None,
                                    )
                                )
                                for it in wave
                            }
                            if shard_output_paths is not None
                            else {}
                        )
                        for chunk_pos, (orig_indices, chunk_charts) in enumerate(
                            song_chunks
                        ):
                            if chunk_precompute_aux:
                                with teacher_accumulator.disable_aux_disk_cache():
                                    datasets.precompute_selection_aux(
                                        chunk_charts,
                                        eff_ds0,
                                        max_aux_cache_bytes=0,
                                        include_ddcl_mert_pooled=True,
                                        save_pooled_to_disk=False,
                                        num_workers=int(prewarm_workers),
                                    )
                            for m_idx, _, mdl, exp, _, _, eff_tgt in wave:
                                t_m = time.monotonic()
                                if swap_cuda:
                                    mdl.to(target_device)
                                weight_m = (
                                    1.0
                                    if shard_output_paths is not None
                                    else float(norm_weights[m_idx])
                                )
                                if shard_output_paths is not None:
                                    target_accum = per_model_handles[m_idx].views
                                else:
                                    assert accum_handle is not None
                                    target_accum = accum_handle.views
                                per_chart_logits = (
                                    evaluation.predict_charts_logits_batched(
                                        mdl,
                                        chunk_charts,
                                        exp,
                                        device=target_device,
                                        k4_tta=k4_tta,
                                        blend_mode=blend_mode,
                                        eval_chart_batch_size=max(1, int(batch_size)),
                                        ddcl_batch_size=max(1, int(ddcl_batch_size)),
                                        precision=eval_precision,
                                        ddcl_target_steps=eff_tgt,
                                    )
                                )
                                for orig_idx, ch, logits_m in zip(
                                    orig_indices,
                                    chunk_charts,
                                    per_chart_logits,
                                    strict=True,
                                ):
                                    if ch.n_steps == 0:
                                        continue
                                    delta = (
                                        logits_to_probs(logits_m, temperature=1.0)
                                        if blend_mode == "probs"
                                        else logits_m.astype(np.float32, copy=False)
                                    )
                                    target_accum[orig_idx] += weight_m * delta
                                del per_chart_logits
                                if swap_cuda:
                                    mdl.to("cpu")
                                model_dt[m_idx] += time.monotonic() - t_m
                            charts_done += len(chunk_charts)
                            if n_chunks > 1:
                                _clear_charts_pooled_and_audio_cache(chunk_charts)
                                if (chunk_pos + 1) % 2 == 0:
                                    gc.collect()
                                    _trim_host_memory()
                            if n_chunks > 1 and (
                                chunk_pos == 0
                                or (chunk_pos + 1) % log_stride == 0
                                or chunk_pos + 1 == n_chunks
                            ):
                                g_elapsed = time.monotonic() - t_group
                                g_eta = (g_elapsed / (chunk_pos + 1)) * max(
                                    0, n_chunks - (chunk_pos + 1)
                                )
                                print(
                                    f"[cache teacher KD] group {g_pos + 1}/{len(exec_groups)} "
                                    f"({len(wave)} models, r={eff_ds0.audio_radius}) "
                                    f"chunk {chunk_pos + 1}/{n_chunks} "
                                    f"({charts_done}/{len(m_charts)} charts, "
                                    f"elapsed={g_elapsed:.1f}s, group_eta={g_eta:.1f}s)",
                                    flush=True,
                                )
                        if shard_output_paths is not None:
                            cfg_s = str(dataset_config_path).strip()
                            cfg_items = [cfg_s] if cfg_s else []
                            for m_idx, _, _, _, eff_ds_m, _, _ in wave:
                                s_manifests = list(
                                    dict.fromkeys(
                                        [
                                            *cfg_items,
                                            *collect_ds_source_manifests(eff_ds_m),
                                        ]
                                    )
                                )
                                shard_handle = per_model_handles.pop(m_idx)
                                try:
                                    teacher_bundle_io.pack_and_write_logits_bundle(
                                        pathlib.Path(shard_output_paths[m_idx]),
                                        ref_meta,
                                        shard_handle.views,
                                        blend_mode=blend_mode,
                                        top_k=k_val,
                                        temperature=temp,
                                        k4_tta=k4_tta,
                                        source_manifests=s_manifests,
                                    )
                                finally:
                                    shard_handle.close()
                if n_chunks > 1 or (n_models > 1 and low_ram_check()):
                    _clear_charts_pooled_and_audio_cache(m_charts)
                    last_prewarmed_has_pooled[cache_key] = False
                for m_idx, ckpt_path, _mdl, exp, _eff_ds, _ckey, eff_tgt in sub:
                    completed_models += 1
                    elapsed = time.monotonic() - t_all
                    eta = (elapsed / completed_models) * max(
                        0, n_models - completed_models
                    )
                    ckpt_p = pathlib.Path(ckpt_path)
                    print(
                        f"[cache teacher KD] [{completed_models}/{n_models}] "
                        f"{exp.model.model_type} {ckpt_p.parent.name}/{ckpt_p.name} "
                        f"w={float(norm_weights[m_idx]):.4f} "
                        f"ddcl_tgt={eff_tgt} done in {model_dt[m_idx]:.1f}s "
                        f"(elapsed={elapsed:.1f}s, eta={eta:.1f}s)",
                        flush=True,
                    )

            del loaded_group, subgroups
            if target_device.type != "cpu" or (chart_cache and len(m_charts) >= 16):
                gc.collect()
                _trim_host_memory()
            if target_device.type == "cuda":
                torch.cuda.empty_cache()

        if low_ram_check():
            for old_charts in chart_cache.values():
                _clear_charts_aux_cache(old_charts)
        chart_cache.clear()
        gc.collect()

        if shard_output_paths is not None:
            return {
                "output_path": str(out_p),
                "shard_paths": [str(p) for p in shard_output_paths],
                "checkpoints": [str(p) for p in checkpoint_paths],
                "weights": list(norm_weights),
                "blend_mode": blend_mode,
                "k4_tta": bool(k4_tta),
                "amp": str(amp_dtype) if amp_dtype is not None else "fp32",
                "split": split,
                "top_k": k_val,
                "temperature": temp,
                "n_charts": sum(1 for rm in ref_meta if rm[2] > 0),
                "n_steps": sum(int(rm[2]) for rm in ref_meta),
                "source_manifests": collected_manifests,
            }
        assert accum_handle is not None
        n_entries, totals = teacher_bundle_io.pack_and_write_logits_bundle(
            out_p,
            ref_meta,
            accum_handle.views,
            blend_mode=blend_mode,
            top_k=k_val,
            temperature=temp,
            k4_tta=k4_tta,
            source_manifests=collected_manifests,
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
        "n_charts": n_entries,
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
