#!/usr/bin/env python3
"""Build sparse top-16 fp16 Phase 3 distill targets with per-step JSD stats."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import tempfile

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from stepcovnet.core import wsl_gpu  # noqa: E402

if __name__ == "__main__":
    wsl_gpu.bootstrap_gpu_script("scripts/cache_phase3_distill_targets.py")

from stepcovnet.stage2 import (  # noqa: E402
    aleatoric_kd,
    aleatoric_kd_cache,
    evaluation,
)

__all__ = [
    "build_parser",
    "build_phase3_bundle_from_shards",
    "main",
    "resolve_teacher_shard_path",
    "validate_distill_inputs",
]

validate_distill_inputs = aleatoric_kd_cache.validate_distill_inputs
build_phase3_bundle_from_shards = aleatoric_kd_cache.build_phase3_bundle_from_shards
resolve_teacher_shard_path = aleatoric_kd_cache.resolve_teacher_shard_path
_collect_dataset_config_targets = aleatoric_kd_cache._collect_dataset_config_targets
_build_meta_stacker_refiner = aleatoric_kd_cache._build_meta_stacker_refiner
_peek_teacher_aux_sig = aleatoric_kd_cache._peek_teacher_aux_sig
_prefetch_selection_aux_disk_cache = (
    aleatoric_kd_cache._prefetch_selection_aux_disk_cache
)
_cache_or_reuse_teacher_shards = aleatoric_kd_cache._cache_or_reuse_teacher_shards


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
    parser.add_argument(
        "--dataset_config",
        "--config",
        dest="dataset_config",
        default="",
    )
    parser.add_argument(
        "--model_output_dir",
        default="",
        help=(
            "Optional output directory (used by colab_run_remote.sh; sets "
            "default --output/--output_json when omitted)."
        ),
    )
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
    parser.add_argument("--output", default="")
    parser.add_argument("--output_json", default="")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the Phase 3 distill target cache builder CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    has_shards = bool(args.shard_bundles)
    has_ckpts = bool(args.checkpoints)
    if has_shards == has_ckpts:
        parser.error("Provide exactly one of --shard_bundles or --checkpoints.")
    if not str(args.output).strip():
        if str(args.model_output_dir).strip():
            out_dir = pathlib.Path(args.model_output_dir)
            args.output = str(out_dir / "mg_clean_phase3_top16_jsd.npz")
            if not str(args.output_json).strip():
                args.output_json = str(out_dir / "mg_clean_phase3_top16_jsd.json")
        else:
            parser.error("Provide --output (or --model_output_dir).")

    validated = aleatoric_kd_cache.validate_distill_inputs(
        [
            *(args.manifests or ()),
            *(args.shard_bundles or ()),
            *(args.checkpoints or ()),
            *([args.meta_stacker] if str(args.meta_stacker).strip() else ()),
        ],
        dataset_config_path=args.dataset_config,
        context="phase3_distill.cli",
    )
    if str(args.meta_stacker).strip() and not str(args.dataset_config).strip():
        parser.error(
            "--meta_stacker requires --dataset_config for chart timing metadata."
        )
    n_teachers = len(args.shard_bundles or args.checkpoints)
    norm_weights = evaluation.normalize_ensemble_weights(n_teachers, args.weights)
    ms_kwargs = {
        "meta_stacker_path": args.meta_stacker,
        "dataset_config_path": args.dataset_config,
        "split": args.split,
        "device": args.device,
    }

    if has_shards:
        report = aleatoric_kd_cache.build_phase3_bundle_from_shards(
            args.shard_bundles,
            args.output,
            weights=norm_weights,
            top_k=args.top_k,
            temperature=args.temperature,
            source_manifests=validated,
            **ms_kwargs,
        )
    elif str(args.shard_dir).strip():
        shard_paths = aleatoric_kd_cache._cache_or_reuse_teacher_shards(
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
        report = aleatoric_kd_cache.build_phase3_bundle_from_shards(
            shard_paths,
            args.output,
            weights=norm_weights,
            top_k=args.top_k,
            temperature=args.temperature,
            source_manifests=validated,
            **ms_kwargs,
        )
    else:
        with tempfile.TemporaryDirectory(prefix="phase3_kd_shards_") as tmp_dir:
            tmp_shards = aleatoric_kd_cache._cache_or_reuse_teacher_shards(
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
            report = aleatoric_kd_cache.build_phase3_bundle_from_shards(
                tmp_shards,
                args.output,
                weights=norm_weights,
                top_k=args.top_k,
                temperature=args.temperature,
                source_manifests=validated,
                **ms_kwargs,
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
