"""CUDA op-level profiler for compiled Stage-1 placement training steps."""

from __future__ import annotations

import argparse
import sys
import time
from typing import Any

import torch

from stepcovnet import runtime
from stepcovnet.core import wsl_gpu
from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.stage1 import config as s1_config
from stepcovnet.stage1.trainers import model_builder

_SLOW_FALLBACK_KERNELS: tuple[str, ...] = (
    "conv1D_NCHW_wgrad_general",
    "aten::_scaled_dot_product_attention_math",
)
_STRUCT_BAR_DIM = 14


def detect_slow_cuda_ops(
    op_rows: list[tuple[str, float, int]],
    *,
    total_cuda_us: float,
    single_op_warn_pct: float = 15.0,
) -> list[str]:
    """Return actionable warnings for slow fallback CUDA ops in profiler rows.

    Args:
        op_rows: List of ``(name, self_cuda_time_us, call_count)`` tuples.
        total_cuda_us: Total self CUDA time in microseconds across all ops.
        single_op_warn_pct: Threshold (%) for flagging generic unoptimized conv ops.

    Returns:
        List of human-readable warning strings (empty when clean).
    """
    warnings: list[str] = []
    denom = max(float(total_cuda_us), 1.0)
    for name, self_us, count in op_rows:
        pct = 100.0 * float(self_us) / denom
        matched_known = False
        for bad in _SLOW_FALLBACK_KERNELS:
            if bad in name and pct >= 5.0:
                matched_known = True
                warnings.append(
                    f"slow fallback kernel '{name}' took {pct:.1f}% of CUDA time "
                    f"({self_us / 1000.0:.2f}ms across {count} calls)"
                )
        if (
            not matched_known
            and "wgrad_general" in name
            and pct >= float(single_op_warn_pct)
        ):
            warnings.append(
                f"unoptimized conv backward '{name}' took {pct:.1f}% of CUDA time "
                f"({self_us / 1000.0:.2f}ms across {count} calls)"
            )
    return warnings


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for Stage-1 CUDA op profiling."""
    parser = argparse.ArgumentParser(
        description=(
            "Profile a compiled AMP Stage-1 placement training step with "
            "torch.profiler (sorted by cuda_time_total) and flag slow fallback kernels."
        )
    )
    parser.add_argument("--config", required=True, help="Stage-1 JSON config path.")
    parser.add_argument(
        "--beats", type=int, default=384, help="Synthetic sequence length in beats."
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=0,
        help="Override batch size (0 uses config dataset.batch_size).",
    )
    parser.add_argument(
        "--iters", type=int, default=3, help="Timed and profiled training iterations."
    )
    parser.add_argument(
        "--device", default="cuda", help="Target device ('cuda' or 'cpu')."
    )
    parser.add_argument(
        "--no_compile",
        action="store_true",
        help="Disable compile_placement_blocks for eager comparison.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 2 if slow fallback CUDA kernels are detected.",
    )
    return parser


def resolve_feature_dims(cfg: s1_config.ItgptExperimentConfig) -> tuple[int, int, int]:
    """Infer synthetic SSL feature dims matching primary/secondary/tertiary config."""
    has_sec = bool(cfg.dataset.secondary_mert_cache_suffix)
    has_tert = bool(cfg.dataset.tertiary_mert_cache_suffix)
    sec_dim = 1024 if has_sec else 0
    tert_dim = 1024 if has_tert else 0
    return 1024 + sec_dim + tert_dim, sec_dim, tert_dim


def build_synthetic_inputs(
    cfg: s1_config.ItgptExperimentConfig,
    *,
    batch_size: int,
    n_beats: int,
    feat_dim: int,
    device: torch.device,
    audio_dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    """Construct realistic synthetic Stage-1 inputs covering all enabled streams."""
    n_frames = int(cfg.dataset.n_frames_per_beat)
    inputs: dict[str, torch.Tensor] = {
        "audio": torch.randn(
            batch_size, n_beats, n_frames, feat_dim, device=device, dtype=audio_dtype
        ),
        "bpm": torch.full((batch_size,), 150.0, device=device, dtype=torch.float32),
        "difficulty": torch.full(
            (batch_size,), 0.6, device=device, dtype=torch.float32
        ),
        "beat_mask": torch.ones(batch_size, n_beats, device=device, dtype=torch.bool),
    }
    if cfg.model.use_transient_stream:
        inputs["transient"] = torch.randn(
            batch_size,
            n_beats,
            n_frames,
            int(cfg.model.transient_dim),
            device=device,
            dtype=audio_dtype,
        )
    if cfg.dataset.use_beat_this_activations:
        inputs["beat_act"] = torch.randn(
            batch_size,
            n_beats,
            n_frames,
            ddcl_constants.BEAT_THIS_ACT_DIM,
            device=device,
            dtype=audio_dtype,
        )
    if cfg.dataset.use_struct_bar or cfg.model.use_struct_bar:
        inputs["struct_bar"] = torch.randn(
            batch_size, n_beats, _STRUCT_BAR_DIM, device=device, dtype=audio_dtype
        )
    return inputs


def main(argv: list[str] | None = None) -> int:
    """Run synthetic Stage-1 training step profiling and print top CUDA ops."""
    args = build_parser().parse_args(argv)
    cfg = s1_config.ItgptExperimentConfig.from_json(args.config)
    device = runtime.resolve_device(args.device)
    if device.type == "cuda":
        wsl_gpu.guard_pytorch_gpu_job("profile_stage1_step")
    feat_dim, sec_dim, tert_dim = resolve_feature_dims(cfg)
    model = model_builder.build_model(
        cfg,
        feature_dim=feat_dim,
        secondary_feature_dim=sec_dim,
        tertiary_feature_dim=tert_dim,
        n_mert_layers=1,
    ).to(device)
    model.train()
    batch_size = (
        int(args.batch_size) if args.batch_size > 0 else int(cfg.dataset.batch_size)
    )
    n_beats = int(args.beats)
    precision = "auto" if cfg.run.mixed_precision else "fp32"
    resolved_amp = (
        runtime.resolve_amp_dtype(precision, device) if device.type == "cuda" else None
    )
    if not args.no_compile and device.type == "cuda":
        model_builder.compile_placement_blocks(model, amp_dtype=resolved_amp)
    use_amp = device.type == "cuda" and resolved_amp is not None
    amp_dtype = resolved_amp if resolved_amp is not None else torch.float32
    audio_dtype = amp_dtype if use_amp else torch.float32
    inputs = build_synthetic_inputs(
        cfg,
        batch_size=batch_size,
        n_beats=n_beats,
        feat_dim=feat_dim,
        device=device,
        audio_dtype=audio_dtype,
    )

    def _run_step() -> None:
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=use_amp
        ):
            logits, aux = model.forward_with_aux(inputs)
            loss = logits.float().square().mean()
            if aux:
                for val in aux.values():
                    if isinstance(val, torch.Tensor) and val.requires_grad:
                        loss = loss + 0.01 * val.float().square().mean()
        loss.backward()

    for _ in range(2):
        _run_step()
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    n_iters = max(1, int(args.iters))
    t0 = time.perf_counter()
    for _ in range(n_iters):
        _run_step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / n_iters
    peak_mib = (
        torch.cuda.max_memory_allocated() / (1024.0**2)
        if device.type == "cuda"
        else 0.0
    )

    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(activities=activities) as prof:
        for _ in range(n_iters):
            _run_step()
        if device.type == "cuda":
            torch.cuda.synchronize()
    sort_key = "cuda_time_total" if device.type == "cuda" else "cpu_time_total"
    print(
        f"[profile-stage1] arch={cfg.model.model_arch} B={batch_size} T={n_beats} "
        f"device={device} amp={amp_dtype} compile={not args.no_compile} "
        f"ms/step={elapsed_ms:.2f} peak_alloc={peak_mib:.1f}MiB"
    )
    print(prof.key_averages().table(sort_by=sort_key, row_limit=15))

    if device.type == "cuda":
        avgs: Any = prof.key_averages()
        rows = [
            (
                str(ev.key),
                float(
                    getattr(
                        ev,
                        "self_device_time_total",
                        getattr(ev, "self_cuda_time_total", 0.0),
                    )
                ),
                int(ev.count),
            )
            for ev in avgs
        ]
        total_cuda_us = sum(r[1] for r in rows)
        warnings = detect_slow_cuda_ops(rows, total_cuda_us=total_cuda_us)
        for msg in warnings:
            print(f"[PERF WARNING] {msg}", file=sys.stderr)
        if args.strict and warnings:
            return 2
    return 0


__all__ = [
    "build_parser",
    "build_synthetic_inputs",
    "detect_slow_cuda_ops",
    "main",
    "resolve_feature_dims",
]
