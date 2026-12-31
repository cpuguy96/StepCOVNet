"""Live CUDA/VRAM watchdog telemetry and allocator flush helpers."""

from __future__ import annotations

import gc
import statistics
from typing import Any

import torch

from stepcovnet.stage2 import evaluation as selection_eval

_ABS_SLOW_MS_PER_STEP = 80.0
_ABS_SLOW_MS_PER_STEP_PER_CHART = 10.0
_ABS_SLOW_MS_PER_STEP_CAP = 200.0
_ABS_SLOW_S2_SEC = 90.0
_ABS_SLOW_S2_SEC_PER_CHART = 15.0


def release_cuda_stage_cache(device: Any) -> None:
    """Free inactive CUDA allocator pools between Stage-1 and Stage-2 phases."""
    if getattr(device, "type", None) == "cuda":
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def cuda_vram_brief(
    device: Any,
) -> tuple[str, float | None, float | None, float | None]:
    """Return formatted VRAM string plus ``(alloc_gb, reserved_gb, free_gb)``."""
    if getattr(device, "type", None) != "cuda" or not torch.cuda.is_available():
        return ("", None, None, None)
    try:
        gib = float(1024**3)
        alloc_gb = torch.cuda.memory_allocated(device) / gib
        reserved_gb = torch.cuda.memory_reserved(device) / gib
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        free_gb = free_bytes / gib
        total_gb = total_bytes / gib
    except RuntimeError:
        return ("", None, None, None)
    return (
        f"vram={alloc_gb:.2f}/{reserved_gb:.2f}G free={free_gb:.2f}/{total_gb:.2f}G",
        alloc_gb,
        reserved_gb,
        free_gb,
    )


class LivePerfWatchdog:
    """Tracks live per-song Stage-1/Stage-2 rates, VRAM headroom, and collapse flags."""

    def __init__(self) -> None:
        self.start_stats = selection_eval.get_static_step_runner_stats()
        self.warm_s1_s: list[float] = []
        self.warm_s2_ms_per_step: list[float] = []
        self.warm_s2_ms_per_step_per_chart: list[float] = []
        self.warm_s2_per_chart_by_bucket: dict[int, list[float]] = {}
        self.vram_low_events = 0
        self.slow_events = 0
        self.quality_events = 0
        self.consecutive_slow = 0

    def record_phase1(
        self,
        idx: int,
        total: int,
        song_key: str,
        *,
        beat_s: float,
        s1_s: float,
        cache_hit: bool,
        device: Any,
        progress: bool,
    ) -> None:
        """Record timing and warn on unexpected Phase-1 latency spikes."""
        vram_str, _a, _r, free_gb = cuda_vram_brief(device)
        if progress and (
            not cache_hit or total <= 12 or idx == 1 or idx == total or idx % 5 == 0
        ):
            vram_sfx = f" {vram_str}" if vram_str else ""
            print(
                f"[e2e phase1 {idx}/{total}] {song_key} beat={beat_s:.2f}s "
                f"s1={s1_s:.2f}s cache={'HIT' if cache_hit else 'MISS'}{vram_sfx}",
                flush=True,
            )
        if cache_hit:
            return
        if free_gb is not None and free_gb < 1.0:
            release_cuda_stage_cache(device)
        is_slow = (
            s1_s > 15.0
            or beat_s > 12.0
            or (
                len(self.warm_s1_s) >= 2
                and s1_s > 0.5
                and s1_s > 3.0 * statistics.median(self.warm_s1_s)
            )
        )
        if is_slow:
            vram_sfx = f" {vram_str}" if vram_str else ""
            print(
                f"[PERF WARNING] Phase1 slow on {song_key}: beat={beat_s:.2f}s "
                f"s1={s1_s:.2f}s{vram_sfx}",
                flush=True,
            )
            release_cuda_stage_cache(device)
            self.slow_events += 1
        else:
            self.warm_s1_s.append(float(s1_s))

    def record_phase2(
        self,
        idx: int,
        total: int,
        song_key: str,
        *,
        s2_s: float,
        audio_s: float,
        max_steps: int,
        n_charts_flat: int,
        bucket_len: int,
        graph_captures_delta: int,
        nonfinite_delta: int,
        max_streak: int,
        max_fast_jack: float,
        device: Any,
        progress: bool,
        max_sec_per_song: float,
    ) -> None:
        """Record Phase-2 throughput, VRAM guardrails, quality flags, and fail-fast."""
        del audio_s
        ms_per_step = 1000.0 * float(s2_s) / float(max(1, max_steps))
        vram_str, _a, _r, free_gb = cuda_vram_brief(device)
        graph_tag = "CAPTURE" if graph_captures_delta > 0 else "HIT"
        if progress:
            vram_sfx = f" {vram_str}" if vram_str else ""
            print(
                f"[e2e phase2 {idx}/{total}] {song_key} charts={n_charts_flat} "
                f"L={bucket_len} s2={s2_s:.1f}s ({ms_per_step:.1f}ms/step) "
                f"graph={graph_tag} streak={max_streak} jack={max_fast_jack:.3f}{vram_sfx}",
                flush=True,
            )
        if nonfinite_delta > 0 or max_streak > 25 or max_fast_jack > 0.60:
            self.quality_events += 1
            print(
                f"[QUALITY WARNING] Phase2 anomaly on {song_key}: "
                f"nonfinite={nonfinite_delta} streak={max_streak} "
                f"fast_jack={max_fast_jack:.3f} (L={bucket_len}, graph={graph_tag})",
                flush=True,
            )
        if free_gb is not None and free_gb < 1.0:
            self.vram_low_events += 1
            release_cuda_stage_cache(device)
            print(
                f"[VRAM GUARD] Phase2 low free VRAM ({free_gb:.2f}G) "
                f"after {song_key}; flushed CUDA cache",
                flush=True,
            )
        if graph_captures_delta == 0:
            is_cuda = getattr(device, "type", None) == "cuda"
            ms_per_step_chart = ms_per_step / float(max(1, n_charts_flat))
            s2_s_chart = s2_s / float(max(1, n_charts_flat))
            is_abs_slow = is_cuda and (
                (
                    ms_per_step > _ABS_SLOW_MS_PER_STEP
                    and ms_per_step_chart > _ABS_SLOW_MS_PER_STEP_PER_CHART
                )
                or ms_per_step > _ABS_SLOW_MS_PER_STEP_CAP
                or (s2_s > _ABS_SLOW_S2_SEC and s2_s_chart > _ABS_SLOW_S2_SEC_PER_CHART)
            )
            bucket_key = int(bucket_len)
            bucket_hist = self.warm_s2_per_chart_by_bucket.get(bucket_key, [])
            med_chart = (
                statistics.median(bucket_hist)
                if not is_abs_slow and len(bucket_hist) >= 2
                else None
            )
            med_step = (
                statistics.median(self.warm_s2_ms_per_step)
                if not is_abs_slow and len(self.warm_s2_ms_per_step) >= 2
                else None
            )
            is_rel_slow = (
                med_chart is not None
                and ms_per_step > 25.0
                and ms_per_step_chart > 3.0 * med_chart
            ) or (
                med_chart is None
                and med_step is not None
                and ms_per_step > 25.0
                and ms_per_step > 2.5 * med_step
            )
            if is_abs_slow or is_rel_slow:
                vram_sfx = f" {vram_str}" if vram_str else ""
                if is_abs_slow:
                    print(
                        f"[PERF WARNING] Phase2 slow warm path on {song_key}: "
                        f"{ms_per_step:.1f}ms/step (s2={s2_s:.1f}s, "
                        f"charts={n_charts_flat}, L={bucket_len}{vram_sfx})",
                        flush=True,
                    )
                else:
                    if med_chart is not None:
                        print(
                            f"[PERF WARNING] Phase2 rate spike on {song_key}: "
                            f"{ms_per_step:.1f}ms/step ({ms_per_step_chart:.2f}ms/step/ch "
                            f"vs warm median {med_chart:.2f}ms/step/ch, "
                            f"charts={n_charts_flat}, L={bucket_len}, s2={s2_s:.1f}s{vram_sfx})",
                            flush=True,
                        )
                    else:
                        assert med_step is not None
                        print(
                            f"[PERF WARNING] Phase2 rate spike on {song_key}: "
                            f"{ms_per_step:.1f}ms/step (vs warm median {med_step:.1f}ms/step, "
                            f"charts={n_charts_flat}, L={bucket_len}, s2={s2_s:.1f}s{vram_sfx})",
                            flush=True,
                        )
                release_cuda_stage_cache(device)
                self.slow_events += 1
                self.consecutive_slow += 1
            else:
                self.consecutive_slow = 0
                self.warm_s2_ms_per_step.append(ms_per_step)
                self.warm_s2_ms_per_step_per_chart.append(ms_per_step_chart)
                self.warm_s2_per_chart_by_bucket.setdefault(bucket_key, []).append(
                    ms_per_step_chart
                )
            if max_sec_per_song > 0.0 and (
                s2_s > max_sec_per_song or self.consecutive_slow >= 2
            ):
                raise RuntimeError(
                    f"E2E fail-fast aborted on {song_key}: s2={s2_s:.1f}s "
                    f"({ms_per_step:.1f}ms/step, limit={max_sec_per_song:.1f}s, "
                    f"consecutive_slow={self.consecutive_slow}, {vram_str or 'cpu'})"
                )

    def summary(self) -> dict[str, int]:
        """Return cumulative watchdog counters collected during the run."""
        cur = selection_eval.get_static_step_runner_stats()
        return {
            "vram_low_events": int(self.vram_low_events),
            "slow_events": int(self.slow_events),
            "quality_events": int(self.quality_events),
            "graph_captures": int(
                max(0, cur["captures"] - self.start_stats["captures"])
            ),
            "graph_hits": int(max(0, cur["hits"] - self.start_stats["hits"])),
            "graph_evictions": int(
                max(0, cur["evictions"] - self.start_stats["evictions"])
            ),
            "vram_guard_flushes": int(
                max(
                    0,
                    cur["vram_guard_flushes"] - self.start_stats["vram_guard_flushes"],
                )
            ),
            "nonfinite_events": int(
                max(0, cur["nonfinite_events"] - self.start_stats["nonfinite_events"])
            ),
        }


__all__ = [
    "LivePerfWatchdog",
    "cuda_vram_brief",
    "release_cuda_stage_cache",
]
