"""Serialization, packing, and shard merging for offline Stage-2 KD bundles."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import pathlib
import tempfile
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from stepcovnet.stage2 import (
    aleatoric_kd_cache_guards as _guards,
)
from stepcovnet.stage2 import (
    config,
    constants,
    datasets,
    evaluation,
    teacher_accumulator,
)

allocate_logits_accumulator = teacher_accumulator.allocate_logits_accumulator
_CheckpointMetaUnpickler = _guards._CheckpointMetaUnpickler
_read_checkpoint_exp_meta = _guards._read_checkpoint_exp_meta
peek_checkpoint_needs_ddcl_pooled = _guards.peek_checkpoint_needs_ddcl_pooled


def logits_to_probs(logits: np.ndarray, *, temperature: float = 1.0) -> np.ndarray:
    """Convert ``(N, 256)`` logits into normalized float32 probabilities."""
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    scaled -= np.max(scaled, axis=-1, keepdims=True)
    exp_x = np.exp(scaled)
    probs = exp_x / np.sum(exp_x, axis=-1, keepdims=True)
    return probs.astype(np.float32)


def pack_chart_distribution(
    probs: np.ndarray,
    *,
    top_k: int,
) -> tuple[np.ndarray | None, np.ndarray]:
    """Pack ``(N, 256)`` float32 probabilities into compact float16 storage."""
    if top_k >= constants.N_ARROW_CLASSES:
        return None, probs.astype(np.float16)
    order = np.argpartition(-probs, kth=top_k - 1, axis=-1)[:, :top_k]
    part_probs = np.take_along_axis(probs, order, axis=-1)
    sort_perm = np.argsort(-part_probs, axis=-1)
    top_idx = np.take_along_axis(order, sort_perm, axis=-1).astype(np.uint8)
    top_probs = np.take_along_axis(part_probs, sort_perm, axis=-1).astype(np.float16)
    return top_idx, top_probs


def write_teacher_bundle(
    output_path: pathlib.Path,
    entries: list[tuple[str, str, np.ndarray | None, np.ndarray]],
    *,
    top_k: int,
    temperature: float,
    k4_tta: bool,
    blend_mode: str,
    source_manifests: Sequence[str] = (),
) -> None:
    """Atomically serialize packed teacher chart entries to ``.npz`` or ``.pt``."""
    output_path = pathlib.Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifests_list = [str(m) for m in source_manifests if str(m).strip()]
    if output_path.suffix.lower() == ".npz":
        meta = teacher_accumulator.build_teacher_bundle_meta(
            [[sk, diff] for sk, diff, _, _ in entries],
            top_k=top_k,
            temperature=temperature,
            k4_tta=k4_tta,
            blend_mode=blend_mode,
            source_manifests=manifests_list,
        )
        with teacher_accumulator.NpzBundleStreamWriter(output_path, meta) as writer:
            for idx, (_sk, _diff, top_idx, top_probs) in enumerate(entries):
                writer.write_chart(idx, top_idx, top_probs)
        return

    charts_map: dict[tuple[str, str], dict[str, torch.Tensor]] = {}
    for sk, diff, top_idx, top_probs in entries:
        if top_idx is not None:
            charts_map[(sk, diff)] = {
                "top_k_indices": torch.from_numpy(top_idx),
                "top_k_probs": torch.from_numpy(top_probs),
            }
        else:
            charts_map[(sk, diff)] = {
                "probs": torch.from_numpy(top_probs),
            }
    payload = {
        "format": "stepcovnet_teacher_kd_v1",
        "top_k": int(top_k),
        "n_classes": constants.N_ARROW_CLASSES,
        "temperature": float(temperature),
        "k4_tta": bool(k4_tta),
        "blend_mode": str(blend_mode),
        "source_manifests": manifests_list,
        "charts": charts_map,
    }
    with tempfile.NamedTemporaryFile(
        dir=output_path.parent,
        prefix=f".{output_path.stem}.",
        suffix=".tmp.pt",
        delete=False,
    ) as handle:
        tmp_path = pathlib.Path(handle.name)
    try:
        with tmp_path.open("wb") as handle:
            torch.save(payload, handle)
            handle.flush()
        tmp_path.replace(output_path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _teacher_micro_from_totals(totals: dict[str, float]) -> dict[str, float]:
    steps = float(totals["n_steps"])
    micro_loss = totals["loss_sum"] / steps if steps > 0.0 else 0.0
    n_hold = float(totals["n_hold"])
    return {
        "loss": micro_loss,
        "ppl": float(math.exp(min(micro_loss, 20.0))),
        "top1_acc": totals["top1_hits"] / steps if steps > 0.0 else 0.0,
        "top2_acc": totals["top2_hits"] / steps if steps > 0.0 else 0.0,
        "hold_acc": totals["hold_hits"] / n_hold if n_hold > 0.0 else 0.0,
    }


def _reconstruct_chart_probs(npz_data: Any, chart_idx: int) -> np.ndarray:
    prob_arr = np.asarray(npz_data[f"prob_{chart_idx}"], dtype=np.float32)
    idx_key = f"idx_{chart_idx}"
    if idx_key not in npz_data:
        if prob_arr.shape[-1] != constants.N_ARROW_CLASSES:
            raise ValueError(
                f"Dense shard chart {chart_idx} missing {idx_key!r} has "
                f"{prob_arr.shape[-1]} classes, expected {constants.N_ARROW_CLASSES}"
            )
        return prob_arr
    dense = np.zeros((prob_arr.shape[0], constants.N_ARROW_CLASSES), dtype=np.float32)
    np.put_along_axis(
        dense, np.asarray(npz_data[idx_key], dtype=np.int64), prob_arr, axis=1
    )
    return dense


def merge_teacher_bundles(
    shard_paths: Sequence[str | pathlib.Path],
    output_path: str | pathlib.Path,
    *,
    shard_weights: Sequence[float] | None = None,
    shard_summaries: Sequence[str | pathlib.Path] | None = None,
    dataset_config_path: str | pathlib.Path = "",
    split: str = "train",
    top_k: int = 64,
    temperature: float = 1.0,
    max_charts: int | None = None,
) -> dict[str, Any]:
    """Blend multiple pre-computed shard ``.npz`` bundles into one teacher bundle."""
    if not shard_paths:
        raise ValueError("shard_paths must contain at least one .npz bundle")
    k_val = int(top_k)
    if not 1 <= k_val <= constants.N_ARROW_CLASSES:
        raise ValueError(
            f"top_k must be in [1, {constants.N_ARROW_CLASSES}], got {top_k}"
        )
    temp = float(temperature)
    if not math.isfinite(temp) or temp <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")

    _guards.validate_distill_inputs(
        [*shard_paths, *(shard_summaries or ())],
        dataset_config_path=dataset_config_path,
        context="merge_teacher_bundles",
    )
    norm_shard_weights = evaluation.normalize_ensemble_weights(
        len(shard_paths), shard_weights
    )
    merged_ckpts: list[str] = [str(p) for p in shard_paths]
    merged_weights: list[float] = list(norm_shard_weights)
    if shard_summaries:
        if len(shard_summaries) != len(shard_paths):
            raise ValueError(
                f"shard_summaries length ({len(shard_summaries)}) must match "
                f"shard_paths length ({len(shard_paths)})"
            )
        merged_ckpts = []
        merged_weights = []
        for s_path, w_s in zip(shard_summaries, norm_shard_weights, strict=True):
            with pathlib.Path(s_path).open(encoding="utf-8") as handle:
                sj = json.load(handle)
            s_ckpts = list(sj.get("checkpoints", []))
            s_wts = evaluation.normalize_ensemble_weights(
                len(s_ckpts), sj.get("weights")
            )
            merged_ckpts.extend(str(c) for c in s_ckpts)
            merged_weights.extend(float(w_s) * float(wc) for wc in s_wts)
    out_p = pathlib.Path(output_path)
    stream_npz = out_p.suffix.lower() == ".npz"
    opened = [np.load(pathlib.Path(p), allow_pickle=False) for p in shard_paths]
    try:
        metas = [json.loads(str(d["__meta__"].item())) for d in opened]
        ref_keys = _guards._validate_shard_metas(metas, require_matching_top_k=False)
        k4_tta = all(bool(m.get("k4_tta", False)) for m in metas)
        blend_mode = str(metas[0].get("blend_mode", "probs"))
        merged_manifests = list(
            dict.fromkeys(
                str(item)
                for m in metas
                for item in (m.get("source_manifests") or ())
                if isinstance(item, str) and item.strip()
            )
        )
        if str(dataset_config_path).strip():
            cfg_s = str(dataset_config_path).strip()
            if cfg_s not in merged_manifests:
                merged_manifests.append(cfg_s)

        ref_map: dict[tuple[str, str], datasets.SelectionChart] = {}
        if str(dataset_config_path).strip():
            override_ds = config.SelectionExperimentConfig.from_json(
                dataset_config_path
            ).dataset
            ref_list = datasets.load_selection_split(override_ds, split=split)
            ref_list = teacher_accumulator.deduplicate_identical_charts(ref_list)
            if max_charts is not None and max_charts > 0:
                ref_list = ref_list[: int(max_charts)]
            for ch in ref_list:
                if ch.n_steps > 0:
                    ref_map[(ch.song_key, ch.difficulty)] = ch

        totals = {
            "n_steps": 0.0,
            "loss_sum": 0.0,
            "top1_hits": 0.0,
            "top2_hits": 0.0,
            "n_hold": 0.0,
            "hold_hits": 0.0,
        }
        entries: list[tuple[str, str, np.ndarray | None, np.ndarray]] = []
        total_steps = 0
        out_meta = teacher_accumulator.build_teacher_bundle_meta(
            ref_keys,
            top_k=k_val,
            temperature=temp,
            k4_tta=k4_tta,
            blend_mode=blend_mode,
            source_manifests=merged_manifests,
        )
        with contextlib.ExitStack() as writer_stack:
            writer = (
                writer_stack.enter_context(
                    teacher_accumulator.NpzBundleStreamWriter(out_p, out_meta)
                )
                if stream_npz
                else None
            )
            for c_idx, key_pair in enumerate(ref_keys):
                sk, diff = str(key_pair[0]), str(key_pair[1])
                blended: np.ndarray | None = None
                for s_idx, (npz_data, w_s) in enumerate(
                    zip(opened, norm_shard_weights, strict=True)
                ):
                    p_s = _reconstruct_chart_probs(npz_data, c_idx)
                    if blended is None:
                        blended = float(w_s) * p_s
                    else:
                        if p_s.shape != blended.shape:
                            raise ValueError(
                                f"Shard {s_idx} shape mismatch on {sk}/{diff}: "
                                f"{p_s.shape} vs {blended.shape}"
                            )
                        blended += float(w_s) * p_s
                assert blended is not None
                total_steps += int(blended.shape[0])

                ref_c = ref_map.get((sk, diff))
                if ref_c is not None:
                    logits_c = np.log(np.clip(blended, 1e-12, None)).astype(np.float32)
                    scores = evaluation.score_chart_logits(logits_c, ref_c.arrow_codes)
                    for key in totals:
                        totals[key] += scores[key]
                else:
                    totals["n_steps"] += float(blended.shape[0])

                if not math.isclose(temp, 1.0):
                    logits_c = np.log(np.clip(blended, 1e-12, None)).astype(np.float32)
                    probs = logits_to_probs(logits_c, temperature=temp)
                else:
                    row_sums = np.clip(blended.sum(axis=-1, keepdims=True), 1e-12, None)
                    probs = (blended / row_sums).astype(np.float32)

                top_idx, top_probs = pack_chart_distribution(probs, top_k=k_val)
                if writer is not None:
                    writer.write_chart(c_idx, top_idx, top_probs)
                else:
                    entries.append((sk, diff, top_idx, top_probs))
    finally:
        for npz_data in opened:
            npz_data.close()

    if not stream_npz:
        write_teacher_bundle(
            out_p,
            entries,
            top_k=k_val,
            temperature=temp,
            k4_tta=k4_tta,
            blend_mode=blend_mode,
            source_manifests=merged_manifests,
        )
    n_written = len(ref_keys) if stream_npz else len(entries)

    return {
        "output_path": str(out_p),
        "bytes": int(out_p.stat().st_size),
        "checkpoints": merged_ckpts,
        "weights": merged_weights,
        "blend_mode": blend_mode,
        "k4_tta": k4_tta,
        "amp": "merged_float16",
        "batch_size": 0,
        "ddcl_batch_size": 0,
        "ddcl_target_steps": 0,
        "split": split,
        "top_k": k_val,
        "temperature": temp,
        "n_charts": n_written,
        "n_steps": int(total_steps),
        "teacher_micro": _teacher_micro_from_totals(totals),
    }


def _peek_checkpoint_meta(
    ckpt_path: str | pathlib.Path,
) -> tuple[str, int, str]:
    """Read ``(mert_file_suffix, audio_radius, model_type)`` without loading weights."""
    exp_d = _read_checkpoint_exp_meta(ckpt_path)
    if exp_d is None:
        return ("", -1, "")
    try:
        ds_d = exp_d["dataset"]
        m_d = exp_d.get("model", {})
        return (
            str(ds_d.get("mert_file_suffix", "")),
            int(ds_d["audio_radius"]),
            str(m_d.get("model_type", "")),
        )
    except (KeyError, TypeError, ValueError, AttributeError):
        return ("", -1, "")


def peek_checkpoint_aux_sig(
    ckpt_path: str | pathlib.Path,
) -> tuple[str, str, int, str, str, int]:
    """Return full aux-cache signature tuple without loading model weights.

    Tuple layout:
    ``(mert_file_suffix, secondary_mert_file_suffix, audio_radius,
       audio_feature_type, mert_features_dir, motif_version)``.
    """
    exp_d = _read_checkpoint_exp_meta(ckpt_path)
    if exp_d is None:
        return ("", "", -1, "", "", -1)
    try:
        ds_d = exp_d["dataset"]
        return (
            str(ds_d.get("mert_file_suffix", "")),
            str(ds_d.get("secondary_mert_file_suffix", "")),
            int(ds_d["audio_radius"]),
            str(ds_d.get("audio_feature_type", "")),
            str(ds_d.get("mert_features_dir", "")),
            int(ds_d.get("motif_version", 1)),
        )
    except (KeyError, TypeError, ValueError, AttributeError):
        return ("", "", -1, "", "", -1)


def peek_checkpoint_audio_radius(ckpt_path: str | pathlib.Path) -> int:
    """Read ``dataset.audio_radius`` from a zip checkpoint without loading weights."""
    return _peek_checkpoint_meta(ckpt_path)[1]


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


def _partition_charts_by_song_budget(
    charts: Sequence[datasets.SelectionChart],
    max_songs: int,
) -> list[tuple[list[int], list[datasets.SelectionChart]]]:
    """Group ``charts`` into song-coherent chunks of at most ``max_songs`` songs.

    Keeps all difficulty charts of each song together so bounded LRU audio
    caches stay 100% hot across difficulties and across all models sharing the
    same ``(mert_suffix, audio_radius)`` group.
    """
    if not charts:
        return []
    budget = int(max_songs)
    if budget <= 0:
        return [(list(range(len(charts))), list(charts))]
    by_song: dict[str, list[int]] = {}
    for idx, ch in enumerate(charts):
        by_song.setdefault(ch.song_key, []).append(idx)
    if len(by_song) <= budget:
        return [(list(range(len(charts))), list(charts))]
    song_keys = list(by_song.keys())
    chunks: list[tuple[list[int], list[datasets.SelectionChart]]] = []
    for start in range(0, len(song_keys), budget):
        idxs: list[int] = []
        for sk in song_keys[start : start + budget]:
            idxs.extend(by_song[sk])
        chunks.append((idxs, [charts[i] for i in idxs]))
    return chunks


def _group_exec_order(
    exec_order: Sequence[int],
    peeked_meta: Sequence[tuple[str, int, str]],
    peeked_radii: Sequence[int],
) -> list[list[int]]:
    """Group consecutive ``exec_order`` models that share ``(mert_suffix, radius)``."""
    groups: list[list[int]] = []
    for m_idx in exec_order:
        suffix, _, _ = peeked_meta[m_idx]
        radius = int(peeked_radii[m_idx])
        if (
            groups
            and radius >= 0
            and int(peeked_radii[groups[-1][0]]) == radius
            and peeked_meta[groups[-1][0]][0] == suffix
        ):
            groups[-1].append(m_idx)
        else:
            groups.append([m_idx])
    return groups


def collect_ds_source_manifests(ds_cfg: config.SelectionDatasetConfig) -> list[str]:
    """Return deduplicated corpus/root/bundle identifiers from a dataset config."""
    raw: list[str] = []
    if ds_cfg.training_index_path:
        raw.append(str(ds_cfg.training_index_path))
    if ds_cfg.data_root:
        raw.append(str(ds_cfg.data_root))
    for src in ds_cfg.extra_sources or ():
        if src:
            raw.extend(str(item) for item in src[:2] if item)
    raw.extend(str(b) for b in (ds_cfg.include_bundles or ()) if b)
    return list(dict.fromkeys(s.strip() for s in raw if s.strip()))


def pack_and_write_logits_bundle(
    output_path: pathlib.Path,
    ref_meta: Sequence[tuple[str, str, int, np.ndarray]],
    accum: Sequence[np.ndarray],
    *,
    blend_mode: str,
    top_k: int,
    temperature: float,
    k4_tta: bool,
    source_manifests: Sequence[str] = (),
) -> tuple[int, dict[str, float]]:
    """Score, pack, and atomically write one accumulated logits/probs bundle."""
    out_p = pathlib.Path(output_path)
    stream_npz = out_p.suffix.lower() == ".npz"
    entries: list[tuple[str, str, np.ndarray | None, np.ndarray]] = []
    totals = {
        "n_steps": 0.0,
        "loss_sum": 0.0,
        "top1_hits": 0.0,
        "top2_hits": 0.0,
        "n_hold": 0.0,
        "hold_hits": 0.0,
    }
    nonzero_keys = [[rs, rd] for rs, rd, rsteps, _ in ref_meta if rsteps > 0]
    writer_cm = (
        teacher_accumulator.NpzBundleStreamWriter(
            out_p,
            teacher_accumulator.build_teacher_bundle_meta(
                nonzero_keys,
                top_k=top_k,
                temperature=temperature,
                k4_tta=k4_tta,
                blend_mode=blend_mode,
                source_manifests=source_manifests,
            ),
        )
        if stream_npz
        else None
    )
    out_idx = 0
    with contextlib.ExitStack() as stack:
        writer = stack.enter_context(writer_cm) if writer_cm is not None else None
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
            probs = logits_to_probs(blended_logits, temperature=temperature)
            top_idx, top_probs = pack_chart_distribution(probs, top_k=top_k)
            if writer is not None:
                writer.write_chart(out_idx, top_idx, top_probs)
            else:
                entries.append((ref_song, ref_diff, top_idx, top_probs))
            out_idx += 1
    if not stream_npz:
        write_teacher_bundle(
            out_p,
            entries,
            top_k=int(top_k),
            temperature=float(temperature),
            k4_tta=bool(k4_tta),
            blend_mode=blend_mode,
            source_manifests=source_manifests,
        )
    return out_idx, totals


__all__ = [
    "allocate_logits_accumulator",
    "collect_ds_source_manifests",
    "dataset_cache_key",
    "logits_to_probs",
    "merge_teacher_bundles",
    "override_corpus_fields",
    "pack_and_write_logits_bundle",
    "pack_chart_distribution",
    "peek_checkpoint_audio_radius",
    "peek_checkpoint_aux_sig",
    "peek_checkpoint_needs_ddcl_pooled",
    "write_teacher_bundle",
]
