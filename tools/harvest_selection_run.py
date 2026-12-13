#!/usr/bin/env python3
"""Harvest, cache, and score a finished Stage-2 selection run in one command."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from stepcovnet.selection import constants, datasets
from stepcovnet.stacking import meta_stacker_training
from stepcovnet.stacking.ensemble import cache as ensemble_cache
from stepcovnet.stacking.ensemble import common as ensemble_common
from stepcovnet.stacking.ensemble import router_features

REPO = pathlib.Path(__file__).resolve().parents[1]
CANDIDATE_CHECKPOINTS = ("best.pt", "best_acc.pt", "best_ema.pt", "soup_best_acc.pt")
DEFAULT_META_STACKER = "models/selection/meta_stacker_7m_wave5d.pt"
DEFAULT_LOGITS_CACHE_DIR = "_tmp/logits_cache_94v"
_METRICS = ("nll", "ppl", "top1_acc", "kind_acc", "hold_acc", "jump_acc", "ece")


def _resolve(root: pathlib.Path, raw: str | pathlib.Path) -> pathlib.Path:
    p = pathlib.Path(raw)
    return p if p.is_absolute() else root / p


def sync_run_artifacts(
    run_name: str,
    repo_root: pathlib.Path,
    source_dir: str | None = None,
    pull_drive: bool = False,
) -> tuple[pathlib.Path, list[pathlib.Path]]:
    """Copy ``*.pt``, ``*.json``, and ``train.log`` to ``models/selection/<run_name>/``."""
    dest = repo_root / "models" / "selection" / run_name
    colab = repo_root / "experiments" / "colab" / run_name
    src: pathlib.Path | None = None
    if source_dir:
        src = _resolve(repo_root, source_dir)
        if not src.is_dir():
            raise FileNotFoundError(f"Source directory not found: {src}")
    elif colab.is_dir():
        src = colab
    elif pull_drive:
        rclone = shutil.which("rclone") or str(
            pathlib.Path.home() / ".local/bin/rclone"
        )
        if not pathlib.Path(rclone).is_file():
            raise FileNotFoundError("rclone not found in PATH or ~/.local/bin/rclone")
        remote = os.environ.get("COLAB_RCLONE_REMOTE", "gdrive")
        droot = os.environ.get("COLAB_DRIVE_ROOT", "StepCOVNet")
        colab.mkdir(parents=True, exist_ok=True)
        cmd = [rclone, "copy", f"{remote}:{droot}/runs/{run_name}", str(colab)]
        subprocess.run(
            [*cmd, "--transfers=16", "--checkers=16", "--fast-list"], check=True
        )
        src = colab
    if src is None or src.resolve() == dest.resolve():
        return dest, []
    dest.mkdir(parents=True, exist_ok=True)
    files = [
        p for pat in ("*.pt", "*.json", "train.log") for p in sorted(src.glob(pat))
    ]
    copied: list[pathlib.Path] = []
    for f in files:
        dst, sa = dest / f.name, f.stat()
        same = dst.is_file() and (sa.st_size, sa.st_mtime_ns) == (
            dst.stat().st_size,
            dst.stat().st_mtime_ns,
        )
        if f.is_file() and not same:
            shutil.copy2(f, dst)
            copied.append(dst)
    return dest, copied


def discover_unique_checkpoints(
    run_dir: pathlib.Path,
) -> tuple[list[pathlib.Path], dict[str, str]]:
    """Return unique candidate checkpoints in ``run_dir`` deduplicated by SHA-256."""
    seen: dict[str, str] = {}
    unique: list[pathlib.Path] = []
    dups: dict[str, str] = {}
    for name in CANDIDATE_CHECKPOINTS:
        cand = run_dir / name
        if not cand.is_file():
            continue
        with cand.open("rb") as fh:
            digest = hashlib.file_digest(fh, "sha256").hexdigest()
        if digest in seen:
            dups[name] = seen[digest]
        else:
            seen[digest] = name
            unique.append(cand)
    if not unique:
        raise FileNotFoundError(f"No checkpoints {CANDIDATE_CHECKPOINTS} in {run_dir}")
    return unique, dups


def load_base_checkpoints(
    repo_root: pathlib.Path,
    base_checkpoints: Sequence[str] | None = None,
    meta_stacker_path: str = DEFAULT_META_STACKER,
) -> list[pathlib.Path]:
    """Return resolved ``BASE_7M`` paths from override or meta-stacker ``extra``."""
    if base_checkpoints:
        return [_resolve(repo_root, p) for p in base_checkpoints]
    stacker = _resolve(repo_root, meta_stacker_path)
    if not stacker.is_file():
        raise FileNotFoundError(f"Meta-stacker checkpoint not found: {stacker}")
    ckpt = torch.load(stacker, map_location="cpu", weights_only=False)
    extra = ckpt.get("extra", {}) if isinstance(ckpt, dict) else {}
    raw = extra.get("checkpoints") if isinstance(extra, dict) else None
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError(f"Missing non-empty extra['checkpoints'] in {stacker}")
    return [_resolve(repo_root, str(p)) for p in raw]


def load_ref_charts(
    ckpt_paths: Sequence[pathlib.Path], repo_root: pathlib.Path
) -> list[datasets.SelectionChart]:
    """Load validation reference charts without loading audio buffers."""
    target = next((p for p in ckpt_paths if p.is_file()), None)
    if target is None:
        raise FileNotFoundError("No existing checkpoint found to resolve val dataset")
    ds = copy.deepcopy(ensemble_cache.peek_checkpoint_experiment(target).dataset)
    ds.lazy_audio_cache_size = 1
    ds.audio_feature_type = constants.AUDIO_TYPE_NONE
    for attr in ("training_index_path", "data_root"):
        if val := getattr(ds, attr):
            setattr(ds, attr, str(_resolve(repo_root, val)))
    ds.extra_sources = tuple(
        (str(_resolve(repo_root, i)), str(_resolve(repo_root, r)))
        for i, r in ds.extra_sources
    )
    return datasets.load_selection_split(ds, split="val")


def find_cached_k4_logits(
    ckpt: pathlib.Path,
    cache_dir: pathlib.Path,
    ref_charts: Sequence[datasets.SelectionChart],
    chart_sig: str,
) -> tuple[pathlib.Path, list[np.ndarray]]:
    """Locate and load cached ``val`` K4-TTA logits for ``ckpt``."""
    cands: list[pathlib.Path] = []
    if ckpt.is_file():
        fn = ensemble_cache.model_logits_cache_path
        cands.append(
            fn(
                cache_dir,
                ckpt,
                split="val",
                chart_keys_sig=chart_sig,
                k4_tta=True,
                k4_tta_keep_step0=False,
                blend_mode="probs",
            )
        )
    for parent in dict.fromkeys([ckpt.parent.name, ckpt.resolve().parent.name]):
        cands.extend(sorted(cache_dir.glob(f"{parent}_{ckpt.stem}_k4_probs_*.npz")))
    for cand in cands:
        loaded = ensemble_cache.try_load_cached_model_logits(cand, ref_charts)
        if loaded is not None:
            return cand, loaded
    raise FileNotFoundError(f"Missing 94v K4-TTA cache for {ckpt} in {cache_dir}")


def _metrics_dict(logits: np.ndarray, y: np.ndarray) -> dict[str, float]:
    raw = meta_stacker_training.compute_logits_metrics(logits, y)
    return {k: float(raw[k]) for k in _METRICS}


def _score_slsqp(
    logits_list: Sequence[np.ndarray],
    tprobs_list: Sequence[np.ndarray],
    targets_all: np.ndarray,
    base_metrics: dict[str, float] | None = None,
) -> dict[str, Any]:
    w_arr = router_features.fit_fold_slsqp_weights(np.stack(tprobs_list, axis=-1))
    weights = [float(w) for w in w_arr.tolist()]
    blended = ensemble_common.blend_logits(logits_list, weights, mode="probs")
    metrics = _metrics_dict(blended, targets_all)
    res: dict[str, Any] = {"weights": weights, "metrics": metrics}
    if base_metrics is not None:
        res["delta_vs_base"] = {
            k: float(metrics[k] - base_metrics[k]) for k in _METRICS
        }
    return res


def _fmt_m(m: dict[str, float]) -> str:
    return (
        f"NLL={m['nll']:.6f} Top1={m['top1_acc']:.6f} Kind={m['kind_acc']:.6f} "
        f"Hold={m['hold_acc']:.6f} Jump={m['jump_acc']:.6f} ECE={m['ece']:.6f}"
    )


def format_summary_packet(verdict: dict[str, Any]) -> str:
    """Format a compact <15-line harvest verdict summary packet."""
    best = str(verdict["best_checkpoint_name"])
    lines = [
        f"[harvest] run={verdict['run_name']} unique={len(verdict['solo_metrics'])} "
        f"dedup={len(verdict['duplicate_aliases'])} best={best}"
    ]
    lines.extend(
        f"  {n}{'*' if n == best else ''}: {_fmt_m(m)}"
        for n, m in verdict["solo_metrics"].items()
    )
    n_base = len(verdict["base_checkpoints"])
    base_res, ext = verdict["base_slsqp"], verdict["extended_slsqp"]
    lines.append(f"  BASE_{n_base}m: {_fmt_m(base_res['metrics'])}")
    w_groups = [("base", base_res["weights"])]
    if (sw := verdict["swap_slsqp"]) is not None:
        sd, slot = sw["delta_vs_base"], sw["replace_slot"]
        lines.append(
            f"  {n_base}m-swap(s={slot}): {_fmt_m(sw['metrics'])} "
            f"dNLL={sd['nll']:+.6f} dTop1={sd['top1_acc']:+.6f} w_new={sw['weights'][slot]:.4f}"
        )
        w_groups.append(("swap", sw["weights"]))
    ed = ext["delta_vs_base"]
    lines.append(
        f"  {n_base + 1}m(+best): {_fmt_m(ext['metrics'])} "
        f"dNLL={ed['nll']:+.6f} dTop1={ed['top1_acc']:+.6f} w_new={ext['weights'][-1]:.4f}"
    )
    w_groups.append((f"{n_base + 1}m", ext["weights"]))
    w_str = " ".join(
        f"w_{k}=[{','.join(f'{w:.3f}' for w in ws)}]" for k, ws in w_groups
    )
    return "\n".join([*lines, f"  {w_str}"])


def harvest_run(
    run_name: str,
    repo_root: pathlib.Path,
    source_dir: str | None = None,
    pull_drive: bool = False,
    replace_slot: int | None = None,
    logits_cache_dir: str = DEFAULT_LOGITS_CACHE_DIR,
    device: str = "cuda",
    skip_cache: bool = False,
    base_checkpoints: Sequence[str] | None = None,
    meta_stacker_path: str = DEFAULT_META_STACKER,
) -> dict[str, Any]:
    """Run Stage-2 harvest: sync, dedup, cache, solo metrics, and SLSQP."""
    base_ckpts = load_base_checkpoints(repo_root, base_checkpoints, meta_stacker_path)
    if replace_slot is not None and not 0 <= replace_slot < len(base_ckpts):
        raise ValueError(f"--replace_slot must be in 0..{len(base_ckpts) - 1}")
    dest_dir, _ = sync_run_artifacts(run_name, repo_root, source_dir, pull_drive)
    unique_new, duplicates = discover_unique_checkpoints(dest_dir)
    cache_dir = _resolve(repo_root, logits_cache_dir)
    if not skip_cache:
        ckpts = dict.fromkeys([*(p for p in base_ckpts if p.is_file()), *unique_new])
        eval_py = str(repo_root / "scripts/eval_selection_ensemble.py")
        cmd = [sys.executable, eval_py, "--checkpoints", *map(str, ckpts)]
        cmd += ["--k4_tta", "--k4_tta_only", "--cache_logits_only"]
        cmd += ["--logits_cache_dir", str(cache_dir), "--device", device]
        subprocess.run(cmd, cwd=repo_root, check=True)

    ref_charts = load_ref_charts([*unique_new, *base_ckpts], repo_root)
    sig = ensemble_cache.chart_keys_signature(ref_charts)
    y = np.concatenate([np.asarray(c.arrow_codes, dtype=np.int64) for c in ref_charts])
    idx = np.arange(y.shape[0], dtype=np.int64)

    def _load(ckpt_p: pathlib.Path) -> tuple[np.ndarray, np.ndarray]:
        _, arrs = find_cached_k4_logits(ckpt_p, cache_dir, ref_charts, sig)
        flat = np.concatenate(arrs, axis=0).astype(np.float32, copy=False)
        return flat, ensemble_common.logits_to_probs(flat)[idx, y]

    base_data = [_load(p) for p in base_ckpts]
    b_l, b_tp = [x[0] for x in base_data], [x[1] for x in base_data]
    new_data = {p.name: (p, *_load(p)) for p in unique_new}
    solo = {n: _metrics_dict(fl, y) for n, (_, fl, _) in new_data.items()}
    best_name = min(solo, key=lambda k: (solo[k]["nll"], -solo[k]["top1_acc"]))
    best_p, best_l, best_tp = new_data[best_name]
    base_res = _score_slsqp(b_l, b_tp, y)
    swap_res: dict[str, Any] | None = None
    if replace_slot is not None:
        sw_l, sw_tp = list(b_l), list(b_tp)
        sw_l[replace_slot], sw_tp[replace_slot] = best_l, best_tp
        swap_res = _score_slsqp(sw_l, sw_tp, y, base_res["metrics"]) | {
            "replace_slot": int(replace_slot),
            "replaced_checkpoint": str(base_ckpts[replace_slot]),
            "new_checkpoint": str(best_p),
        }
    ext_res = _score_slsqp([*b_l, best_l], [*b_tp, best_tp], y, base_res["metrics"])
    ext_res["new_checkpoint"] = str(best_p)
    return {
        "run_name": run_name,
        "dest_dir": str(dest_dir),
        "discovered_checkpoints": [str(p) for p in unique_new],
        "duplicate_aliases": duplicates,
        "best_checkpoint": str(best_p),
        "best_checkpoint_name": best_name,
        "solo_metrics": solo,
        "base_checkpoints": [str(p) for p in base_ckpts],
        "base_slsqp": base_res,
        "swap_slsqp": swap_res,
        "extended_slsqp": ext_res,
    }


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for ``harvest_selection_run``."""
    p = argparse.ArgumentParser(description="Harvest Stage-2 selection run.")
    p.add_argument("--run_name", required=True)
    p.add_argument("--source_dir")
    p.add_argument("--out_json")
    p.add_argument("--logits_cache_dir", default=DEFAULT_LOGITS_CACHE_DIR)
    p.add_argument("--device", default="cuda")
    p.add_argument("--meta_stacker_path", default=DEFAULT_META_STACKER)
    p.add_argument("--replace_slot", type=int)
    p.add_argument("--base_checkpoints", nargs="+")
    p.add_argument("--pull_drive", action="store_true")
    p.add_argument("--skip_cache", action="store_true")
    return p


def main(
    argv: Sequence[str] | None = None, *, repo_root: pathlib.Path | None = None
) -> int:
    """Run CLI entrypoint for Stage-2 selection harvest."""
    opts = vars(build_parser().parse_args(argv))
    out_json = opts.pop("out_json")
    eff_root = REPO if repo_root is None else repo_root
    verdict = harvest_run(repo_root=eff_root, **opts)
    print(format_summary_packet(verdict))
    if out_json:
        out_path = _resolve(eff_root, out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
