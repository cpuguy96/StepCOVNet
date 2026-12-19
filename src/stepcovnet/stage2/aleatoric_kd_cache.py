"""Phase 3 distill target caching, shard blending, and auxiliary prefetch."""

from __future__ import annotations

import collections.abc as cabc
import concurrent.futures as cf
import contextlib
import dataclasses
import hashlib
import json
import math
import pathlib
import tempfile
import time
from typing import Any

import numpy as np
import torch

from stepcovnet.stacking import meta_stacker as ms_pkg
from stepcovnet.stage2 import (
    aleatoric_kd,
    aleatoric_kd_cache_guards,
    config,
    constants,
    datasets,
    evaluation,
    models,
    teacher_bundle_io,
    teacher_cache,
)

__all__ = [
    "build_phase3_bundle_from_shards",
    "resolve_teacher_shard_path",
    "validate_checkpoint_eff_ds",
    "validate_distill_inputs",
]

_AUX_SIG_UNKNOWN = ("", "", -1, "", "", -1)
_TEACHER_KD_FORMAT = aleatoric_kd_cache_guards.TEACHER_KD_FORMAT
_collect_dataset_config_targets = (
    aleatoric_kd_cache_guards._collect_dataset_config_targets
)
_is_valid_teacher_shard = aleatoric_kd_cache_guards._is_valid_teacher_shard
_validate_shard_metas = aleatoric_kd_cache_guards._validate_shard_metas
validate_checkpoint_eff_ds = aleatoric_kd_cache_guards.validate_checkpoint_eff_ds
validate_distill_inputs = aleatoric_kd_cache_guards.validate_distill_inputs


def _build_meta_stacker_refiner(
    meta_stacker_path: str | pathlib.Path,
    *,
    dataset_config_path: str | pathlib.Path,
    split: str,
    weights: cabc.Sequence[float],
    device: str,
) -> cabc.Callable[[str, str, np.ndarray, np.ndarray], np.ndarray]:
    """Return a per-chart probability refinement callback backed by MetaStacker."""
    if not str(dataset_config_path).strip():
        raise ValueError(
            "--meta_stacker requires --dataset_config for chart timing metadata."
        )
    stacker, _ = ms_pkg.load_meta_stacker_checkpoint(meta_stacker_path, device=device)
    stacker.eval()
    target_device = stacker.alpha.device
    exp_ds = config.SelectionExperimentConfig.from_json(dataset_config_path).dataset
    chart_map = {
        (ch.song_key, ch.difficulty.strip().lower()): ch
        for ch in datasets.load_selection_split(exp_ds, split=split)
        if ch.n_steps > 0
    }

    @torch.inference_mode()
    def _refine(
        sk: str, diff: str, m_probs: np.ndarray, _p_ens: np.ndarray
    ) -> np.ndarray:
        chart = chart_map.get((sk, diff))
        if chart is None:
            raise ValueError(f"MetaStacker chart metadata missing for ({sk}, {diff})")
        if int(m_probs.shape[0]) != int(stacker.n_models):
            raise ValueError(
                f"CausalEnsembleMetaStacker expects {stacker.n_models} models, "
                f"got {m_probs.shape[0]}"
            )
        top_idx, base_lp_k, cand_xf, step_xf, cand_valid, base_lp_full = (
            ms_pkg.build_chart_cand_features(
                [m_probs[m] for m in range(m_probs.shape[0])],
                chart,
                weights=weights,
                model_families=stacker.model_families,
                model_backbones=stacker.model_backbones,
                use_kind_calibration_features=stacker.use_kind_calibration_features,
                stage1_aux_mode=stacker.stage1_aux_mode,
                top_k=stacker.top_k,
                scores_are_logits=False,
            )
        )
        t_base = torch.from_numpy(base_lp_k).unsqueeze(0).to(target_device)
        t_cand = torch.from_numpy(cand_xf).unsqueeze(0).to(target_device)
        t_step = torch.from_numpy(step_xf).unsqueeze(0).to(target_device)
        t_valid = torch.from_numpy(cand_valid).unsqueeze(0).to(target_device)
        t_full = torch.from_numpy(base_lp_full).unsqueeze(0).to(target_device)
        t_top_idx = torch.from_numpy(top_idx).unsqueeze(0).to(target_device)
        delta_z = stacker.forward(t_base, t_cand, t_step, cand_valid_mask=t_valid)
        refined_logits = stacker.apply_full_logits(t_full, t_top_idx, delta_z)
        return torch.softmax(refined_logits[0], dim=-1).float().cpu().numpy()

    return _refine


def build_phase3_bundle_from_shards(
    shard_paths: cabc.Sequence[str | pathlib.Path],
    output_path: str | pathlib.Path,
    *,
    weights: cabc.Sequence[float] | None = None,
    top_k: int = aleatoric_kd.PHASE3_DEFAULT_TOP_K,
    temperature: float = 1.0,
    source_manifests: cabc.Sequence[str] = (),
    meta_stacker_fn: cabc.Callable[[str, str, np.ndarray, np.ndarray], np.ndarray]
    | None = None,
    meta_stacker_path: str | pathlib.Path = "",
    dataset_config_path: str | pathlib.Path = "",
    split: str = "train",
    device: str = "auto",
) -> dict[str, Any]:
    """Blend per-teacher shards into a sparse top-K fp16 + JSD distill cache."""
    if not shard_paths or float(temperature) <= 0.0:
        raise ValueError("Need non-empty shard_paths and temperature > 0")
    temp = float(temperature)
    validated = validate_distill_inputs(
        [
            *shard_paths,
            *source_manifests,
            *([meta_stacker_path] if str(meta_stacker_path).strip() else ()),
        ],
        dataset_config_path=dataset_config_path,
        context="phase3_distill.shards",
    )
    norm_w = evaluation.normalize_ensemble_weights(len(shard_paths), weights)
    opened = [np.load(pathlib.Path(p), allow_pickle=False) for p in shard_paths]
    refiner = meta_stacker_fn
    try:
        metas = [json.loads(str(d["__meta__"].item())) for d in opened]
        ref_keys = _validate_shard_metas(metas)
        if refiner is None and str(meta_stacker_path).strip():
            refiner = _build_meta_stacker_refiner(
                meta_stacker_path,
                dataset_config_path=dataset_config_path,
                split=split,
                weights=norm_w,
                device=device,
            )
        entries, all_jsd, all_ent, total_steps = [], [], [], 0
        n_charts = len(ref_keys)
        t_blend0 = time.monotonic()
        for c_idx, pair in enumerate(ref_keys):
            sk, diff = str(pair[0]), str(pair[1]).strip().lower()
            mp = np.stack(
                [teacher_bundle_io._reconstruct_chart_probs(d, c_idx) for d in opened]
            )
            p_ens, jsd, ent = aleatoric_kd.compute_jsd_uncertainty_np(
                mp, weights=norm_w
            )
            tp = refiner(sk, diff, mp, p_ens) if refiner else p_ens
            if not math.isclose(temp, 1.0):
                tp = teacher_bundle_io.logits_to_probs(
                    np.log(np.clip(tp, 1e-12, None)).astype(np.float32),
                    temperature=temp,
                )
            else:
                tp = (tp / np.clip(tp.sum(axis=-1, keepdims=True), 1e-12, None)).astype(
                    np.float32
                )
            idx_k, pr_k = aleatoric_kd.pack_sparse_teacher_probs(tp, top_k=top_k)
            entries.append(
                (sk, diff, idx_k, pr_k, jsd.astype(np.float16), ent.astype(np.float16))
            )
            all_jsd.append(jsd)
            all_ent.append(ent)
            total_steps += int(p_ens.shape[0])
            if (c_idx + 1) % 500 == 0 or (c_idx + 1) == n_charts:
                elapsed = time.monotonic() - t_blend0
                rate = (c_idx + 1) / max(elapsed, 1e-6)
                print(
                    f"[cache phase3 KD] blend {c_idx + 1}/{n_charts} charts "
                    f"({total_steps} steps, {elapsed:.1f}s, {rate:.1f} ch/s)",
                    flush=True,
                )
    finally:
        refiner = None
        for d in opened:
            d.close()
    cat_j = np.concatenate(all_jsd) if all_jsd else np.zeros((1,), np.float32)
    cat_e = np.concatenate(all_ent) if all_ent else np.zeros((1,), np.float32)
    jsd_p95, ent_p95 = float(np.percentile(cat_j, 95)), float(np.percentile(cat_e, 95))
    k4_tta = bool(metas[0].get("k4_tta", False))
    used_ms = bool(meta_stacker_fn is not None or str(meta_stacker_path).strip())
    out_p = aleatoric_kd.write_phase3_distill_bundle(
        output_path,
        entries,
        top_k=int(top_k),
        n_classes=constants.N_ARROW_CLASSES,
        n_teachers=len(shard_paths),
        jsd_p95=jsd_p95,
        entropy_p95=ent_p95,
        temperature=temp,
        k4_tta=k4_tta,
        meta_stacker_used=used_ms,
        source_manifests=validated,
        weights=norm_w,
    )
    return {
        "format": aleatoric_kd.PHASE3_CACHE_FORMAT,
        "output_path": str(out_p),
        "bytes": int(out_p.stat().st_size),
        "n_teachers": len(shard_paths),
        "n_charts": len(entries),
        "n_steps": total_steps,
        "top_k": int(top_k),
        "temperature": temp,
        "k4_tta": k4_tta,
        "meta_stacker_used": used_ms,
        "jsd_mean": float(cat_j.mean()),
        "jsd_p95": jsd_p95,
        "entropy_mean": float(cat_e.mean()),
        "entropy_p95": ent_p95,
        "weights": list(norm_w),
        "source_manifests": validated,
    }


def resolve_teacher_shard_path(
    shard_dir: str | pathlib.Path,
    ckpt_path: str | pathlib.Path,
    *,
    split: str,
    k4_tta: bool,
    dataset_config_path: str | pathlib.Path = "",
    max_charts: int | None = None,
) -> pathlib.Path:
    """Return a deterministic content-keyed shard path for one teacher checkpoint."""
    p = pathlib.Path(ckpt_path).resolve()
    st, ds_txt, ds_h = p.stat(), str(dataset_config_path).strip(), hashlib.sha256()
    if ds_txt and (ds_p := pathlib.Path(ds_txt)).is_file():
        raw = ds_p.read_bytes()
        ds_h.update(raw)
        with contextlib.suppress(ValueError, OSError):
            for t in _collect_dataset_config_targets(json.loads(raw.decode("utf-8"))):
                tp = pathlib.Path(t)
                tp = (
                    ds_p.parent / tp
                    if not tp.is_absolute() and (ds_p.parent / tp).exists()
                    else tp
                )
                if tp.is_file():
                    ts = tp.stat()
                    ds_h.update(
                        f"{tp.resolve()}:{ts.st_size}:{ts.st_mtime_ns}".encode()
                    )
    dh = ds_h.hexdigest()[:16] if ds_txt else ""
    sig = json.dumps(
        [
            str(p),
            int(st.st_size),
            int(st.st_mtime_ns),
            str(split),
            bool(k4_tta),
            dh,
            max_charts,
        ]
    )
    digest = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:12]
    return pathlib.Path(shard_dir) / f"{p.parent.name}_{p.stem}_{digest}.npz".replace(
        " ", "_"
    )


def _peek_teacher_aux_sig(
    ckpt_path: str | pathlib.Path,
) -> tuple[str, str, int, str, str, int]:
    """Return full aux-cache signature tuple without loading full weights."""
    try:
        return teacher_bundle_io.peek_checkpoint_aux_sig(ckpt_path)
    except Exception:
        return _AUX_SIG_UNKNOWN


def _prefetch_selection_aux_disk_cache(
    ckpt_path: str | pathlib.Path,
    *,
    split: str,
    dataset_config_path: str | pathlib.Path = "",
    max_charts: int | None = None,
    lazy_audio_cache_size: int = 0,
) -> bool:
    """Warm and persist ``selection_aux`` disk cache for ``ckpt_path`` on CPU."""
    if teacher_cache.is_low_ram_host():
        return False
    try:
        _, exp, _ = models.load_selection_checkpoint(
            ckpt_path, device=torch.device("cpu")
        )
        override_ds = (
            config.SelectionExperimentConfig.from_json(dataset_config_path).dataset
            if str(dataset_config_path).strip()
            else None
        )
        eff_ds = teacher_cache.override_corpus_fields(exp.dataset, override_ds)
        eff_ds = dataclasses.replace(
            eff_ds,
            lazy_audio_cache_size=teacher_cache.resolve_lazy_audio_cache_size(
                int(lazy_audio_cache_size), int(eff_ds.lazy_audio_cache_size)
            ),
        )
        charts = datasets.load_selection_split(eff_ds, split=split)
        if max_charts is not None and int(max_charts) > 0:
            charts = charts[: int(max_charts)]
        if eff_ds.audio_feature_type == constants.AUDIO_TYPE_MERT:
            datasets.precompute_selection_aux(
                charts,
                eff_ds,
                max_aux_cache_bytes=0,
                include_ddcl_mert_pooled="ddcl" in str(exp.model.model_type).lower(),
                save_pooled_to_disk=True,
                num_workers=2,
            )
        del charts
        return True
    except Exception as exc:
        print(
            f"[cache phase3 KD] aux prefetch failed for {ckpt_path}: {exc}", flush=True
        )
        return False


def _group_pending_by_aux_sig(
    pending: cabc.Sequence[int], checkpoints: cabc.Sequence[str]
) -> list[tuple[tuple[str, str, int, str, str, int], list[int]]]:
    """Sort pending indices by aux signature and group identical known signatures."""
    items = [(i, _peek_teacher_aux_sig(checkpoints[i])) for i in pending]
    items.sort(key=lambda pair: pair[1])
    groups: list[tuple[tuple[str, str, int, str, str, int], list[int]]] = []
    for idx, sig in items:
        if groups and sig[2] >= 0 and groups[-1][0] == sig:
            groups[-1][1].append(idx)
        else:
            groups.append((sig, [idx]))
    return groups


def _cache_or_reuse_teacher_shards(
    checkpoints: cabc.Sequence[str],
    *,
    shard_dir: pathlib.Path,
    split: str,
    k4_tta: bool,
    dataset_config_path: str,
    device: str,
    max_charts: int | None,
    batch_size: int,
    prefetch_next_aux: bool,
    persistent: bool,
) -> list[pathlib.Path]:
    """Return paths to cached or reused teacher shards grouped by aux signature."""
    override_ds = (
        config.SelectionExperimentConfig.from_json(dataset_config_path).dataset
        if str(dataset_config_path).strip()
        else None
    )
    for ckpt in checkpoints:
        validate_checkpoint_eff_ds(ckpt, override_ds=override_ds)
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_paths = [
        resolve_teacher_shard_path(
            shard_dir,
            ckpt,
            split=split,
            k4_tta=k4_tta,
            dataset_config_path=dataset_config_path,
            max_charts=max_charts,
        )
        if persistent
        else shard_dir / f"teacher_{i}.npz"
        for i, ckpt in enumerate(checkpoints)
    ]
    pending: list[int] = []
    for i, sp in enumerate(shard_paths):
        if persistent and _is_valid_teacher_shard(sp):
            print(
                f"[cache phase3 KD] shard HIT ({i + 1}/{len(checkpoints)}) -> {sp.name}",
                flush=True,
            )
        else:
            pending.append(i)
    if not pending:
        return shard_paths
    groups = _group_pending_by_aux_sig(pending, checkpoints)
    pool = (
        cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix="phase3_aux_prefetch")
        if prefetch_next_aux and len(groups) > 1
        else None
    )
    fut: cf.Future[bool] | None = None
    try:
        for g_pos, (_sig, g_indices) in enumerate(groups):
            if fut is not None:
                with contextlib.suppress(Exception):
                    fut.result()
                fut = None
            if pool and g_pos + 1 < len(groups) and groups[g_pos + 1][0][2] >= 0:
                fut = pool.submit(
                    _prefetch_selection_aux_disk_cache,
                    checkpoints[groups[g_pos + 1][1][0]],
                    split=split,
                    dataset_config_path=dataset_config_path,
                    max_charts=max_charts,
                )
            if len(g_indices) == 1 or teacher_cache.is_low_ram_host():
                for idx in g_indices:
                    tp = shard_paths[idx]
                    with tempfile.NamedTemporaryFile(
                        dir=shard_dir,
                        prefix=f".{tp.stem}.",
                        suffix=".tmp.npz",
                        delete=False,
                    ) as f:
                        tmp_p = pathlib.Path(f.name)
                    try:
                        teacher_cache.cache_selection_teacher_logits(
                            [checkpoints[idx]],
                            tmp_p,
                            k4_tta=k4_tta,
                            split=split,
                            dataset_config_path=dataset_config_path,
                            top_k=constants.N_ARROW_CLASSES,
                            temperature=1.0,
                            device=device,
                            max_charts=max_charts,
                            batch_size=batch_size,
                        )
                        tmp_p.replace(tp)
                    finally:
                        tmp_p.unlink(missing_ok=True)
            else:
                g_ckpts = [checkpoints[i] for i in g_indices]
                g_outs = [shard_paths[i] for i in g_indices]
                teacher_cache.cache_selection_teacher_logits(
                    g_ckpts,
                    g_outs[0],
                    k4_tta=k4_tta,
                    split=split,
                    dataset_config_path=dataset_config_path,
                    top_k=constants.N_ARROW_CLASSES,
                    temperature=1.0,
                    device=device,
                    max_charts=max_charts,
                    batch_size=batch_size,
                    shard_output_paths=g_outs,
                )
    finally:
        if fut is not None:
            with contextlib.suppress(Exception):
                fut.result()
        if pool is not None:
            pool.shutdown(wait=True)
    return shard_paths
