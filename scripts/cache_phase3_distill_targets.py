#!/usr/bin/env python3
"""Build sparse top-16 fp16 Phase 3 distill targets with per-step JSD stats."""

from __future__ import annotations

import argparse
import collections.abc
import concurrent.futures
import contextlib
import hashlib
import json
import math
import pathlib
import sys
import tempfile
from typing import Any

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from stepcovnet.core import wsl_gpu  # noqa: E402

wsl_gpu.bootstrap_gpu_script("scripts/cache_phase3_distill_targets.py")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from stepcovnet.e2e_eval import ood_firewall  # noqa: E402
from stepcovnet.stacking import meta_stacker as ms_pkg  # noqa: E402
from stepcovnet.stage2 import (  # noqa: E402
    aleatoric_kd,
    config,
    constants,
    datasets,
    evaluation,
    hold_state,
    models,
    teacher_bundle_io,
    teacher_cache,
)


def _collect_dataset_config_targets(cfg_obj: Any) -> list[str]:
    """Extract manifest/source path strings from a parsed dataset JSON object."""
    found: list[str] = []
    if not isinstance(cfg_obj, dict):
        return found
    ds = cfg_obj.get("dataset", cfg_obj)
    if not isinstance(ds, dict):
        return found
    for key in ("training_index_path", "val_index_path", "data_root", "manifest"):
        val = ds.get(key)
        if isinstance(val, str) and val.strip():
            found.append(val)
    for list_key in (
        "include_bundles",
        "manifest_paths",
        "training_index_paths",
        "eval_suites",
    ):
        seq = ds.get(list_key)
        if isinstance(seq, list):
            found.extend(str(x) for x in seq if isinstance(x, str) and x.strip())
    extra = ds.get("extra_sources")
    if isinstance(extra, list):
        for pair in extra:
            if isinstance(pair, (list, tuple)):
                found.extend(str(x) for x in pair if isinstance(x, str) and x.strip())
    return found


def validate_distill_inputs(
    paths: collections.abc.Sequence[str | pathlib.Path],
    *,
    dataset_config_path: str | pathlib.Path = "",
    context: str = "phase3_distill",
) -> list[str]:
    """Enforce the Blind OOD firewall on all manifest/config/shard paths.

    Args:
        paths: Input shard, manifest, or output dataset paths.
        dataset_config_path: Optional JSON dataset/experiment config path.
        context: Caller label included in raised firewall errors.

    Returns:
        Deduplicated list of validated path strings.
    """
    checked: list[str] = []
    for item in paths:
        text = str(item).strip()
        if not text:
            continue
        ood_firewall.assert_inner_search_allowed(
            text, allow_outer_promotion_gate=False, context=context
        )
        checked.append(text)
    cfg_text = str(dataset_config_path).strip()
    if cfg_text:
        ood_firewall.assert_inner_search_allowed(
            cfg_text, allow_outer_promotion_gate=False, context=f"{context}.config"
        )
        checked.append(cfg_text)
        cfg_path = pathlib.Path(cfg_text)
        if cfg_path.is_file():
            with cfg_path.open(encoding="utf-8") as handle:
                payload = json.load(handle)
            for target in _collect_dataset_config_targets(payload):
                ood_firewall.assert_inner_search_allowed(
                    target,
                    allow_outer_promotion_gate=False,
                    context=f"{context}.config",
                )
                checked.append(target)
    return list(dict.fromkeys(checked))


def _build_meta_stacker_refiner(
    meta_stacker_path: str | pathlib.Path,
    *,
    dataset_config_path: str | pathlib.Path,
    split: str,
    weights: collections.abc.Sequence[float],
    device: str,
) -> collections.abc.Callable[[str, str, np.ndarray, np.ndarray], np.ndarray]:
    """Load a MetaStacker and return a per-chart probability refinement callback."""
    if not str(dataset_config_path).strip():
        raise ValueError(
            "--meta_stacker requires --dataset_config for chart timing metadata."
        )
    stacker, _meta = ms_pkg.load_meta_stacker_checkpoint(
        meta_stacker_path, device=device
    )
    stacker.eval()
    exp_ds = config.SelectionExperimentConfig.from_json(dataset_config_path).dataset
    chart_map = {
        (ch.song_key, ch.difficulty.strip().lower()): ch
        for ch in datasets.load_selection_split(exp_ds, split=split)
        if ch.n_steps > 0
    }

    def _refine(
        song_key: str,
        diff: str,
        member_probs: np.ndarray,
        _p_ens: np.ndarray,
    ) -> np.ndarray:
        chart = chart_map.get((song_key, diff))
        if chart is None:
            raise ValueError(
                f"MetaStacker requested but chart metadata missing for ({song_key}, {diff})"
            )
        n_steps = int(member_probs.shape[1])
        member_logits = np.log(np.clip(member_probs, 1e-12, None)).astype(np.float32)
        beats = np.asarray(chart.beats, dtype=np.float32)
        holding = np.zeros(constants.N_PANELS, dtype=np.int64)
        foot_state = hold_state.FootStanceState()
        hidden = None
        out = np.empty((n_steps, constants.N_ARROW_CLASSES), dtype=np.float32)
        for t in range(n_steps):
            db_prev = float(beats[t] - beats[t - 1]) if t > 0 else 0.0
            db_next = float(beats[t + 1] - beats[t]) if t + 1 < n_steps else 0.0
            prog = float(t) / float(max(1, n_steps - 1))
            refined_logits, hidden = stacker.refine_step_logits(
                member_logits[:, t, :],
                weights=weights,
                holding=holding,
                is_last_step=(t == n_steps - 1),
                progress=prog,
                delta_beat_prev=db_prev,
                delta_beat_next=db_next,
                difficulty=diff,
                foot_state=foot_state,
                step_beat=float(beats[t]) if t < beats.shape[0] else None,
                hidden=hidden,
            )
            out[t] = teacher_bundle_io.logits_to_probs(refined_logits[None, :])[0]
            code = int(chart.arrow_codes[t])
            holding = hold_state.update_hold_state(holding, code)
            foot_state = hold_state.update_foot_stance_state(
                foot_state,
                code,
                step_beat=float(beats[t]) if t < beats.shape[0] else None,
            )
        return out

    return _refine


def build_phase3_bundle_from_shards(
    shard_paths: collections.abc.Sequence[str | pathlib.Path],
    output_path: str | pathlib.Path,
    *,
    weights: collections.abc.Sequence[float] | None = None,
    top_k: int = aleatoric_kd.PHASE3_DEFAULT_TOP_K,
    temperature: float = 1.0,
    source_manifests: collections.abc.Sequence[str] = (),
    meta_stacker_fn: collections.abc.Callable[
        [str, str, np.ndarray, np.ndarray], np.ndarray
    ]
    | None = None,
) -> dict[str, Any]:
    """Blend per-teacher shard bundles into sparse top-K fp16 + JSD distill cache.

    Args:
        shard_paths: Paths to ``stepcovnet_teacher_kd_v1`` ``.npz`` shards.
        output_path: Destination ``.npz`` path.
        weights: Optional non-negative teacher weights matching ``shard_paths``.
        top_k: Sparse top-K width (default ``16``).
        temperature: Softmax temperature applied after blending (``> 0``).
        source_manifests: Validated ID manifest/config identifiers.
        meta_stacker_fn: Optional callback refining ensemble probs per chart.

    Returns:
        Summary metrics dictionary including ``jsd_mean``, ``jsd_p95``, and size.

    Raises:
        ValueError: If shards are empty, misaligned, or hyperparameters invalid.
    """
    if not shard_paths:
        raise ValueError("shard_paths must contain at least one teacher .npz bundle")
    temp = float(temperature)
    if temp <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    validated = validate_distill_inputs(
        [*shard_paths, *source_manifests], context="phase3_distill.shards"
    )
    norm_weights = evaluation.normalize_ensemble_weights(len(shard_paths), weights)
    opened = [np.load(pathlib.Path(p), allow_pickle=False) for p in shard_paths]
    try:
        metas = [json.loads(str(d["__meta__"].item())) for d in opened]
        for s_idx, meta in enumerate(metas):
            for key_name in (
                "source_manifests",
                "manifest_paths",
                "training_index_paths",
            ):
                vals = meta.get(key_name, [])
                if isinstance(vals, list):
                    validate_distill_inputs(
                        vals, context=f"phase3_distill.shard{s_idx}.{key_name}"
                    )
        ref_keys = metas[0]["keys"]
        for s_idx, meta in enumerate(metas[1:], start=1):
            if meta["keys"] != ref_keys:
                raise ValueError(
                    f"Shard {s_idx} keys mismatch shard 0 "
                    f"({len(meta['keys'])} vs {len(ref_keys)})"
                )
        entries: list[
            tuple[str, str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = []
        all_jsd: list[np.ndarray] = []
        all_ent: list[np.ndarray] = []
        total_steps = 0
        for c_idx, pair in enumerate(ref_keys):
            sk, diff = str(pair[0]), str(pair[1]).strip().lower()
            member_probs = np.stack(
                [teacher_bundle_io._reconstruct_chart_probs(d, c_idx) for d in opened],
                axis=0,
            )
            p_ens, jsd_arr, ent_arr = aleatoric_kd.compute_jsd_uncertainty_np(
                member_probs, weights=norm_weights
            )
            target_probs = (
                meta_stacker_fn(sk, diff, member_probs, p_ens)
                if meta_stacker_fn is not None
                else p_ens
            )
            if not math.isclose(temp, 1.0):
                logits_c = np.log(np.clip(target_probs, 1e-12, None)).astype(np.float32)
                target_probs = teacher_bundle_io.logits_to_probs(
                    logits_c, temperature=temp
                )
            else:
                rsum = np.clip(target_probs.sum(axis=-1, keepdims=True), 1e-12, None)
                target_probs = (target_probs / rsum).astype(np.float32)
            top_idx, top_probs = aleatoric_kd.pack_sparse_teacher_probs(
                target_probs, top_k=top_k
            )
            entries.append(
                (
                    sk,
                    diff,
                    top_idx,
                    top_probs,
                    jsd_arr.astype(np.float16),
                    ent_arr.astype(np.float16),
                )
            )
            all_jsd.append(jsd_arr)
            all_ent.append(ent_arr)
            total_steps += int(p_ens.shape[0])
    finally:
        for npz_data in opened:
            npz_data.close()

    cat_jsd = np.concatenate(all_jsd) if all_jsd else np.zeros((1,), dtype=np.float32)
    cat_ent = np.concatenate(all_ent) if all_ent else np.zeros((1,), dtype=np.float32)
    jsd_p95 = float(np.percentile(cat_jsd, 95))
    entropy_p95 = float(np.percentile(cat_ent, 95))
    k4_tta = all(bool(m.get("k4_tta", False)) for m in metas)
    out_p = aleatoric_kd.write_phase3_distill_bundle(
        output_path,
        entries,
        top_k=int(top_k),
        n_classes=constants.N_ARROW_CLASSES,
        n_teachers=len(shard_paths),
        jsd_p95=jsd_p95,
        entropy_p95=entropy_p95,
        temperature=temp,
        k4_tta=k4_tta,
        meta_stacker_used=meta_stacker_fn is not None,
        source_manifests=validated,
        weights=norm_weights,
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
        "meta_stacker_used": meta_stacker_fn is not None,
        "jsd_mean": float(cat_jsd.mean()),
        "jsd_p95": jsd_p95,
        "entropy_mean": float(cat_ent.mean()),
        "entropy_p95": entropy_p95,
        "weights": list(norm_weights),
        "source_manifests": validated,
    }


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for Phase 3 distill target caching."""
    parser = argparse.ArgumentParser(
        description=(
            "Build a sparse top-16 fp16 + per-step JSD Phase 3 distill cache "
            "from ID-only teacher shards or checkpoints."
        )
    )
    parser.add_argument("--shard_bundles", nargs="+", default=None)
    parser.add_argument("--checkpoints", nargs="+", default=None)
    parser.add_argument("--weights", nargs="+", type=float, default=None)
    parser.add_argument("--meta_stacker", default="")
    parser.add_argument("--manifests", nargs="+", default=())
    parser.add_argument("--dataset_config", default="")
    parser.add_argument("--split", default="train", choices=("train", "val"))
    parser.add_argument("--top_k", type=int, default=aleatoric_kd.PHASE3_DEFAULT_TOP_K)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--k4_tta", action="store_true", default=False)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_charts", type=int, default=None)
    parser.add_argument(
        "--shard_dir",
        default="",
        help=(
            "Optional persistent directory for content-keyed per-teacher shards "
            "(enables pre-caching frozen teachers ahead of time and crash resume)."
        ),
    )
    parser.add_argument(
        "--prefetch_next_aux",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Warm the next teacher's selection_aux disk cache on a background thread "
            "while the GPU scores the current teacher (when feature suffix/radius differs)."
        ),
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--output_json", default="")
    return parser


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
    st = p.stat()
    ds_hash = ""
    if str(dataset_config_path).strip():
        ds_p = pathlib.Path(dataset_config_path)
        if ds_p.is_file():
            ds_hash = hashlib.sha256(ds_p.read_bytes()).hexdigest()[:16]
    sig_payload = json.dumps(
        {
            "ckpt": str(p),
            "size": int(st.st_size),
            "mtime_ns": int(st.st_mtime_ns),
            "split": str(split),
            "k4_tta": bool(k4_tta),
            "ds_hash": ds_hash,
            "max_charts": max_charts,
        },
        sort_keys=True,
    )
    digest = hashlib.sha256(sig_payload.encode("utf-8")).hexdigest()[:12]
    stem = f"{p.parent.name}_{p.stem}".replace(" ", "_")
    return pathlib.Path(shard_dir) / f"{stem}_{digest}.npz"


def _peek_teacher_aux_sig(ckpt_path: str | pathlib.Path) -> tuple[str, int]:
    """Return ``(mert_file_suffix, audio_radius)`` without loading full weights."""
    try:
        suffix, radius, _ = teacher_cache._peek_checkpoint_meta(ckpt_path)
        return (str(suffix), int(radius))
    except Exception:
        return ("", -1)


def _prefetch_selection_aux_disk_cache(
    ckpt_path: str | pathlib.Path,
    *,
    split: str,
    dataset_config_path: str | pathlib.Path = "",
) -> bool:
    """Warm and persist the ``selection_aux`` disk cache for ``ckpt_path`` on CPU."""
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
        charts = datasets.load_selection_split(eff_ds, split=split)
        del charts
        return True
    except Exception:
        return False


def _cache_or_reuse_teacher_shards(
    checkpoints: collections.abc.Sequence[str],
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
    """Cache missing teacher shards with optional background aux prefetch."""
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
        else shard_dir / f"teacher_{idx}.npz"
        for idx, ckpt in enumerate(checkpoints)
    ]
    pending = [
        idx
        for idx, sp in enumerate(shard_paths)
        if not (persistent and sp.is_file() and sp.stat().st_size > 0)
    ]
    for idx, sp in enumerate(shard_paths):
        if idx not in pending:
            print(
                f"[cache phase3 KD] shard HIT ({idx + 1}/{len(checkpoints)}) -> {sp.name}",
                flush=True,
            )
    if not pending:
        return shard_paths

    sigs = [_peek_teacher_aux_sig(checkpoints[i]) for i in pending]
    pool = (
        concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="phase3_aux_prefetch"
        )
        if prefetch_next_aux and len(pending) > 1
        else None
    )
    prefetch_fut: concurrent.futures.Future[bool] | None = None
    try:
        for pos, idx in enumerate(pending):
            if prefetch_fut is not None:
                with contextlib.suppress(Exception):
                    prefetch_fut.result()
                prefetch_fut = None
            if (
                pool is not None
                and pos + 1 < len(pending)
                and sigs[pos + 1] != sigs[pos]
                and sigs[pos + 1][1] >= 0
            ):
                next_ckpt = checkpoints[pending[pos + 1]]
                prefetch_fut = pool.submit(
                    _prefetch_selection_aux_disk_cache,
                    next_ckpt,
                    split=split,
                    dataset_config_path=dataset_config_path,
                )
            target_p = shard_paths[idx]
            tmp_p = target_p.with_name(f"{target_p.stem}.tmp{target_p.suffix}")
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
            tmp_p.replace(target_p)
    finally:
        if prefetch_fut is not None:
            with contextlib.suppress(Exception):
                prefetch_fut.result()
        if pool is not None:
            pool.shutdown(wait=True)
    return shard_paths


def main(argv: list[str] | None = None) -> int:
    """Run the Phase 3 distill target cache builder CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    has_shards = bool(args.shard_bundles)
    has_ckpts = bool(args.checkpoints)
    if has_shards == has_ckpts:
        parser.error("Provide exactly one of --shard_bundles or --checkpoints.")

    validated = validate_distill_inputs(
        [*(args.manifests or ()), *(args.shard_bundles or ())],
        dataset_config_path=args.dataset_config,
        context="phase3_distill.cli",
    )
    n_teachers = len(args.shard_bundles or args.checkpoints)
    norm_weights = evaluation.normalize_ensemble_weights(n_teachers, args.weights)
    refiner = (
        _build_meta_stacker_refiner(
            args.meta_stacker,
            dataset_config_path=args.dataset_config,
            split=args.split,
            weights=norm_weights,
            device=args.device,
        )
        if str(args.meta_stacker).strip()
        else None
    )

    if has_shards:
        report = build_phase3_bundle_from_shards(
            args.shard_bundles,
            args.output,
            weights=norm_weights,
            top_k=args.top_k,
            temperature=args.temperature,
            source_manifests=validated,
            meta_stacker_fn=refiner,
        )
    elif str(args.shard_dir).strip():
        shard_paths = _cache_or_reuse_teacher_shards(
            args.checkpoints,
            shard_dir=pathlib.Path(args.shard_dir),
            split=args.split,
            k4_tta=bool(args.k4_tta),
            dataset_config_path=args.dataset_config,
            device=args.device,
            max_charts=args.max_charts,
            batch_size=args.batch_size,
            prefetch_next_aux=bool(args.prefetch_next_aux),
            persistent=True,
        )
        report = build_phase3_bundle_from_shards(
            shard_paths,
            args.output,
            weights=norm_weights,
            top_k=args.top_k,
            temperature=args.temperature,
            source_manifests=validated,
            meta_stacker_fn=refiner,
        )
    else:
        with tempfile.TemporaryDirectory(prefix="phase3_kd_shards_") as tmp_dir:
            tmp_shards = _cache_or_reuse_teacher_shards(
                args.checkpoints,
                shard_dir=pathlib.Path(tmp_dir),
                split=args.split,
                k4_tta=bool(args.k4_tta),
                dataset_config_path=args.dataset_config,
                device=args.device,
                max_charts=args.max_charts,
                batch_size=args.batch_size,
                prefetch_next_aux=bool(args.prefetch_next_aux),
                persistent=False,
            )
            report = build_phase3_bundle_from_shards(
                tmp_shards,
                args.output,
                weights=norm_weights,
                top_k=args.top_k,
                temperature=args.temperature,
                source_manifests=validated,
                meta_stacker_fn=refiner,
            )

    mb = report["bytes"] / (1024.0 * 1024.0)
    print(
        f"[cache phase3 KD] teachers={report['n_teachers']} charts={report['n_charts']} "
        f"steps={report['n_steps']} top_k={report['top_k']} "
        f"jsd_p95={report['jsd_p95']:.4f} size={mb:.2f}MiB -> {report['output_path']}",
        flush=True,
    )
    if args.output_json:
        json_p = pathlib.Path(args.output_json)
        json_p.parent.mkdir(parents=True, exist_ok=True)
        with json_p.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
            handle.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
