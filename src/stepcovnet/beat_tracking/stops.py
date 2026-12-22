"""Conservative acoustic-pause StepMania ``#STOPS`` detector."""

from __future__ import annotations

import collections.abc

import numpy as np

from stepcovnet.beat_tracking import beat_grid as beat_grid_mod

MIN_STOP_SEC: float = 0.15
MAX_STOP_SEC: float = 1.50
SILENCE_REL_THRESHOLD: float = 0.08
ACTIVE_FLANK_REL_THRESHOLD: float = 0.50
ACTIVE_FLANK_SEC: float = 0.50
MIN_ACTIVE_ENV_EPS: float = 1e-9
STOP_SNAP_SUBDIV: float = 4.0


def detect_acoustic_stops(
    onset_env: np.ndarray,
    env_times: np.ndarray,
    beat_grid: beat_grid_mod.BeatGrid,
    *,
    anchor_time_sec: float | None = None,
    shift_beats: float = 0.0,
    min_stop_sec: float = MIN_STOP_SEC,
    max_stop_sec: float = MAX_STOP_SEC,
    silence_rel_threshold: float = SILENCE_REL_THRESHOLD,
    active_flank_rel_threshold: float = ACTIVE_FLANK_REL_THRESHOLD,
    active_flank_sec: float = ACTIVE_FLANK_SEC,
) -> list[tuple[float, float]]:
    """Detect interior silent pauses flanked by rhythmic activity for ``#STOPS``.

    Leading and trailing silence are ignored. Detected pause starts are snapped
    to the nearest quarter-beat on ``beat_grid`` shifted by ``shift_beats``.
    """
    env = np.asarray(onset_env, dtype=np.float64).reshape(-1)
    times = np.asarray(env_times, dtype=np.float64).reshape(-1)
    if env.size < 4 or times.size != env.size:
        return []
    if not bool(np.all(np.isfinite(times))) or bool(np.any(np.diff(times) < 0.0)):
        raise ValueError("env_times must be finite and non-decreasing")
    pos = env[np.isfinite(env) & (env > MIN_ACTIVE_ENV_EPS)]
    if pos.size == 0:
        return []
    ref_energy = float(np.median(pos))
    silent_thr = ref_energy * float(silence_rel_threshold)
    flank_thr = ref_energy * float(active_flank_rel_threshold)
    silent_mask = np.isfinite(env) & (env <= silent_thr)
    if not bool(np.any(silent_mask)):
        return []

    flank_w = float(active_flank_sec)
    min_s = float(min_stop_sec)
    max_s = float(max_stop_sec)
    n = int(env.size)
    raw_stops: list[tuple[float, float]] = []
    idx = 0
    while idx < n:
        if not bool(silent_mask[idx]):
            idx += 1
            continue
        start = idx
        while idx < n and bool(silent_mask[idx]):
            idx += 1
        end = idx
        if start == 0 or end >= n:
            continue
        t_start = float(times[start])
        t_end = float(times[end - 1])
        dur = t_end - t_start
        if not (min_s <= dur <= max_s):
            continue
        pre_mask = (times >= t_start - flank_w) & (times < t_start)
        post_mask = (times > t_end) & (times <= t_end + flank_w)
        if not bool(np.any(pre_mask)) or not bool(np.any(post_mask)):
            continue
        pre_mean = float(np.mean(env[pre_mask]))
        if not (np.isfinite(pre_mean) and pre_mean >= flank_thr):
            continue
        post_mean = float(np.mean(env[post_mask]))
        if not (np.isfinite(post_mean) and post_mean >= flank_thr):
            continue
        raw_stops.append((t_start, dur))

    if not raw_stops:
        return []

    stop_times = np.asarray([s[0] for s in raw_stops], dtype=np.float64)
    beats = beat_grid.times_to_beats(stop_times, anchor_time_sec=anchor_time_sec)
    out: list[tuple[float, float]] = []
    last_beat: float | None = None
    for beat_raw, (_t0, dur) in zip(beats, raw_stops, strict=True):
        snapped = (
            round((float(beat_raw) + float(shift_beats)) * STOP_SNAP_SUBDIV)
            / STOP_SNAP_SUBDIV
        )
        if snapped < 0.0 or (last_beat is not None and snapped <= last_beat):
            continue
        out.append((float(snapped), float(dur)))
        last_beat = float(snapped)
    return out


def format_sm_stops(stops: collections.abc.Sequence[tuple[float, float]]) -> str:
    """Format ``(beat, duration_sec)`` stops as a StepMania ``#STOPS`` tag body."""
    if not stops:
        return ""
    return ",\n".join(f"{float(b):.3f}={float(d):.3f}" for b, d in stops)


__all__ = [
    "ACTIVE_FLANK_REL_THRESHOLD",
    "ACTIVE_FLANK_SEC",
    "MAX_STOP_SEC",
    "MIN_ACTIVE_ENV_EPS",
    "MIN_STOP_SEC",
    "SILENCE_REL_THRESHOLD",
    "STOP_SNAP_SUBDIV",
    "detect_acoustic_stops",
    "format_sm_stops",
]
