"""Stdlib-only nvidia-smi CSV parser for live LOW_GPU_UTIL anomaly detection."""

from __future__ import annotations

import datetime as _dt

from tools.agent.rsi_nvidia_smi_cmd import parse_command_schema
from tools.agent.rsi_nvidia_smi_rows import (
    NVIDIA_SMI_CSV_UTIL_RE,
    SmiSample,
    detect_compute_app,
    extract_samples,
    matches_other_gpu_query,
    parse_header_line,
    parse_schema_row,
    to_mib,
)

LOW_GPU_UTIL_THRESHOLD_PCT = 75
NVIDIA_SMI_ACTIVE_VRAM_MIN_MIB = 1024
NVIDIA_SMI_ACTIVE_VRAM_MIN_RATIO = 0.15
NVIDIA_SMI_ACTIVE_UTIL_MIN_PCT = 30.0
NVIDIA_SMI_FREE_HEADROOM_MAX_USED_RATIO = 0.70
_HEADROOM_EPS = 1e-9
_MULTI_GPU_TICK_WINDOW_SEC = 0.15

# Backward-compat local aliases pointing to public ``rsi_nvidia_smi_rows`` symbols.
_Sample = SmiSample
_to_mib = to_mib
_parse_header_line = parse_header_line
_matches_other_gpu_query = matches_other_gpu_query
_detect_compute_app = detect_compute_app
_parse_schema_row = parse_schema_row
_extract_samples = extract_samples


def _ts_to_epoch_sec(ts: str) -> float | None:
    norm = ts.replace("/", "-").replace("T", " ").strip()
    try:
        return _dt.datetime.fromisoformat(norm).timestamp()
    except ValueError:
        return None


def _group_samples_by_gpu(
    samples: list[SmiSample], *, is_polled: bool, poll_ms: float | None
) -> tuple[list[list[SmiSample]], bool]:
    """Partition rows into per-GPU time series; returns ``(groups, is_time_series)``."""
    if any(s.gpu_key is not None for s in samples):
        by_key: dict[str, list[SmiSample]] = {}
        for s in samples:
            by_key.setdefault(s.gpu_key or "_default", []).append(s)
        groups = list(by_key.values())
        return groups, is_polled or any(len(g) >= 2 for g in groups)

    if any(s.ts is not None for s in samples):
        allow_tick_split = (
            poll_ms is None or poll_ms > _MULTI_GPU_TICK_WINDOW_SEC * 1000.0
        )
        if allow_tick_split:
            ticks: list[list[SmiSample]] = []
            tick_times: list[list[float]] = []
            tick_start: float | None = None
            for s in samples:
                t_sec = _ts_to_epoch_sec(s.ts) if s.ts is not None else None
                if (
                    ticks
                    and t_sec is not None
                    and tick_start is not None
                    and abs(t_sec - tick_start) <= _MULTI_GPU_TICK_WINDOW_SEC
                ):
                    ticks[-1].append(s)
                    tick_times[-1].append(t_sec)
                else:
                    ticks.append([s])
                    tick_times.append([t_sec] if t_sec is not None else [])
                    tick_start = t_sec
            max_per_tick = max((len(tk) for tk in ticks), default=1)
            if max_per_tick > 1:
                intra_gaps = [
                    abs(times[k] - times[k - 1])
                    for times in tick_times
                    for k in range(1, len(times))
                ]
                inter_gaps = [
                    abs(tick_times[t_i][0] - tick_times[t_i - 1][-1])
                    for t_i in range(1, len(tick_times))
                    if tick_times[t_i - 1] and tick_times[t_i]
                ]
                max_intra = max(intra_gaps, default=0.0)
                min_inter = min(inter_gaps, default=1.0)
                if not inter_gaps or min_inter > max(0.05, max_intra * 2.0):
                    slot_groups: list[list[SmiSample]] = [
                        [] for _ in range(max_per_tick)
                    ]
                    for tk in ticks:
                        for slot_i, s in enumerate(tk):
                            slot_groups[slot_i].append(s)
                    groups = [g for g in slot_groups if g]
                    return groups, is_polled or any(len(g) >= 2 for g in groups)
        return [samples], len(samples) >= 2

    if is_polled:
        for k in range(2, min(17, len(samples) // 2 + 1)):
            if len(samples) % k != 0:
                continue
            slots = [samples[j::k] for j in range(k)]
            if not all(
                (max(s.used_mib for s in sl) - min(s.used_mib for s in sl)) <= 256.0
                and (max(s.total_mib for s in sl) - min(s.total_mib for s in sl)) <= 1.0
                for sl in slots
            ):
                continue
            used_means = [sum(s.used_mib for s in sl) / len(sl) for sl in slots]
            tot_means = [sum(s.total_mib for s in sl) / len(sl) for sl in slots]
            if (max(used_means) - min(used_means) > 512.0) or (
                max(tot_means) - min(tot_means) > 512.0
            ):
                return slots, True
        return [samples], len(samples) >= 2

    return [[s] for s in samples], False


def _is_busy_or_saturated(group: list[SmiSample]) -> bool:
    for s in group:
        if s.util >= float(LOW_GPU_UTIL_THRESHOLD_PCT):
            return True
        if (s.used_mib / s.total_mib) > (
            NVIDIA_SMI_FREE_HEADROOM_MAX_USED_RATIO + _HEADROOM_EPS
        ):
            return True
    return False


def _has_active_free_headroom(used_mib: float, total_mib: float) -> bool:
    floor_mib = max(
        float(NVIDIA_SMI_ACTIVE_VRAM_MIN_MIB),
        NVIDIA_SMI_ACTIVE_VRAM_MIN_RATIO * total_mib,
    )
    return used_mib >= floor_mib and (used_mib / total_mib) <= (
        NVIDIA_SMI_FREE_HEADROOM_MAX_USED_RATIO + _HEADROOM_EPS
    )


def has_low_nvidia_smi_util(text: str, *, command_hint: str = "") -> bool:
    """Detect low GPU util with free VRAM headroom from live nvidia-smi CSV rows."""
    schema = parse_command_schema(command_hint)
    if not schema.allowed:
        return False

    norm = text.replace("\r\n", "\n").replace("\r", "\n")
    samples, gpu_lines, header_other_specs = extract_samples(norm, schema)
    if not samples:
        return False

    has_compute_app = detect_compute_app(
        norm,
        schema.compute_app_specs,
        schema.other_gpu_specs + header_other_specs,
        exclude_line_indices=gpu_lines,
    )
    if schema.queried_compute_apps and not has_compute_app:
        return False

    groups, time_series = _group_samples_by_gpu(
        samples, is_polled=schema.is_polled, poll_ms=schema.poll_ms
    )
    any_busy_sibling = len(groups) > 1 and any(_is_busy_or_saturated(g) for g in groups)

    for grp in groups:
        allow_compute_boost = has_compute_app and not any_busy_sibling
        if time_series and len(grp) >= 2:
            mean_used = sum(s.used_mib for s in grp) / len(grp)
            mean_tot = sum(s.total_mib for s in grp) / len(grp)
            if not _has_active_free_headroom(mean_used, mean_tot):
                continue
            max_u = max(s.util for s in grp)
            if max_u < NVIDIA_SMI_ACTIVE_UTIL_MIN_PCT and not allow_compute_boost:
                continue
            mean_u = sum(s.util for s in grp) / len(grp)
            if mean_u < float(LOW_GPU_UTIL_THRESHOLD_PCT):
                return True
        else:
            for s in grp:
                if not _has_active_free_headroom(s.used_mib, s.total_mib):
                    continue
                if s.util < float(LOW_GPU_UTIL_THRESHOLD_PCT) and (
                    s.util >= NVIDIA_SMI_ACTIVE_UTIL_MIN_PCT or allow_compute_boost
                ):
                    return True
    return False


__all__ = [
    "LOW_GPU_UTIL_THRESHOLD_PCT",
    "NVIDIA_SMI_ACTIVE_UTIL_MIN_PCT",
    "NVIDIA_SMI_ACTIVE_VRAM_MIN_MIB",
    "NVIDIA_SMI_ACTIVE_VRAM_MIN_RATIO",
    "NVIDIA_SMI_CSV_UTIL_RE",
    "NVIDIA_SMI_FREE_HEADROOM_MAX_USED_RATIO",
    "SmiSample",
    "detect_compute_app",
    "extract_samples",
    "has_low_nvidia_smi_util",
    "matches_other_gpu_query",
    "parse_header_line",
    "parse_schema_row",
    "to_mib",
]
