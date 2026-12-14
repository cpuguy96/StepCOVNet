"""Opt-in acoustic intro onset synthesis for quiet, drumless song intros."""

from __future__ import annotations

import collections.abc
import math

import librosa
import numpy as np

from stepcovnet import beat_tracking
from stepcovnet.beat_tracking import onset_envelope
from stepcovnet.generator import intro_holds

DEFAULT_INTRO_MIN_EMPTY_BEATS: float = 6.0
DEFAULT_INTRO_NOTES_MIN_REL_DB: float = -20.0
DEFAULT_INTRO_NOTES_MARGIN_BEATS: float = 0.5

_GRID_STEP_BY_DIFF: dict[str, float] = {
    "beginner": 1.0,
    "easy": 0.5,
    "medium": 0.5,
    "hard": 0.25,
    "challenge": 0.25,
}
_BAR_CAP_BY_DIFF: dict[str, int] = {
    "beginner": 2,
    "easy": 4,
    "medium": 6,
    "hard": 7,
    "challenge": 8,
}


def _load_intro_onset_envelope(
    audio_path: str,
    *,
    duration_sec: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute acoustic onset strength envelope for the leading intro segment."""
    sr = 22050
    hop_length = 512
    y, _sr = librosa.load(
        audio_path, sr=sr, mono=True, duration=max(float(duration_sec), 1.0)
    )
    if y.size == 0:
        return np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.float64)
    oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length).astype(
        np.float32
    )
    times = librosa.frames_to_time(
        np.arange(oenv.size), sr=sr, hop_length=hop_length
    ).astype(np.float64)
    return oenv, times


def detect_intro_onset_times(
    audio_path: str,
    *,
    beat_grid: beat_tracking.BeatGrid,
    difficulty: str,
    existing_onset_times: np.ndarray,
    rms_env: tuple[np.ndarray, np.ndarray, float] | None = None,
    onset_env: tuple[np.ndarray, np.ndarray] | None = None,
    min_empty_beats: float = DEFAULT_INTRO_MIN_EMPTY_BEATS,
    min_rel_db: float = DEFAULT_INTRO_NOTES_MIN_REL_DB,
    margin_beats: float = DEFAULT_INTRO_NOTES_MARGIN_BEATS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Detect audible acoustic intro onsets ahead of Stage-1's first predicted note.

    Returns ``(times_sec, hold_start_probs, slot_probs)`` snapped to the song's
    beat grid so Stage-2 arrow selection can step real musical phrasing inside
    drumless or quiet intros without disturbing body/outro predictions.

    Args:
        audio_path: Path to the source audio file.
        beat_grid: Tracked song :class:`BeatGrid`.
        difficulty: Chart difficulty label (controls quantization grid and bar cap).
        existing_onset_times: Sorted Stage-1 predicted onset timestamps in seconds.
        rms_env: Optional cached ``(rms, t_rms, ref_rms)`` envelope tuple.
        onset_env: Optional precomputed ``(onset_strength, frame_times_sec)`` tuple.
        min_empty_beats: Minimum empty intro beats before synthesis activates.
        min_rel_db: Minimum local RMS dB relative to track 95th percentile.
        margin_beats: Minimum beat gap left before the first Stage-1 onset.

    Returns:
        Tuple ``(times_sec, hold_start_probs, slot_probs)`` of aligned 1-D arrays.
    """
    existing = np.sort(np.asarray(existing_onset_times, dtype=np.float64).reshape(-1))
    if existing.size == 0 or beat_grid.beat_times.size < 2:
        return (
            np.empty((0,), dtype=np.float64),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )

    first_time_sec = float(existing[0])
    first_beat = float(beat_grid.times_to_beats(np.array([first_time_sec]))[0])
    if not math.isfinite(first_beat) or first_beat < float(min_empty_beats):
        return (
            np.empty((0,), dtype=np.float64),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )

    max_beat = first_beat - float(margin_beats)
    if max_beat < 0.0:
        return (
            np.empty((0,), dtype=np.float64),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )

    resolved_rms_env = (
        rms_env
        if rms_env is not None
        else onset_envelope.load_audio_rms_envelope(audio_path)
    )
    if resolved_rms_env is None:
        return (
            np.empty((0,), dtype=np.float64),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )
    resolved_onset_env = (
        onset_env
        if onset_env is not None
        else _load_intro_onset_envelope(audio_path, duration_sec=first_time_sec + 0.5)
    )
    oenv, oenv_times = resolved_onset_env
    oenv_arr = np.asarray(oenv, dtype=np.float32).reshape(-1)
    ot_arr = np.asarray(oenv_times, dtype=np.float64).reshape(-1)
    if oenv_arr.size < 4 or ot_arr.size != oenv_arr.size:
        return (
            np.empty((0,), dtype=np.float64),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )

    intro_mask = (ot_arr >= 0.0) & (ot_arr < first_time_sec)
    if not intro_mask.any():
        return (
            np.empty((0,), dtype=np.float64),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )
    p75 = float(np.percentile(oenv_arr[intro_mask], 75))
    delta = max(0.25 * p75, 0.5)
    peaks = librosa.util.peak_pick(
        oenv_arr,
        pre_max=3,
        post_max=3,
        pre_avg=3,
        post_avg=5,
        delta=delta,
        wait=3,
    )
    if peaks.size == 0:
        return (
            np.empty((0,), dtype=np.float64),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )

    pk_times = ot_arr[peaks]
    pk_strengths = oenv_arr[peaks]
    pk_beats = beat_grid.times_to_beats(pk_times)

    diff_key = str(difficulty).strip().lower()
    grid_step = _GRID_STEP_BY_DIFF.get(diff_key, 0.25)
    bar_cap = _BAR_CAP_BY_DIFF.get(diff_key, 8)

    # Deduplicate peaks onto difficulty-appropriate beat subdivisions
    slot_strength: dict[float, float] = {}
    for b_raw, strength in zip(pk_beats, pk_strengths, strict=True):
        if b_raw < -0.15 or b_raw > max_beat:
            continue
        snapped = max(0.0, round(float(b_raw) / grid_step) * grid_step)
        if snapped > max_beat + 1e-6:
            continue
        t_snap = intro_holds.beat_to_time_sec(snapped, beat_grid)
        if t_snap >= first_time_sec - 1e-4:
            continue
        if intro_holds.window_rel_db(
            resolved_rms_env, t_snap - 0.12, t_snap + 0.25
        ) < float(min_rel_db):
            continue
        prev = slot_strength.get(snapped)
        if prev is None or float(strength) > prev:
            slot_strength[snapped] = float(strength)

    if not slot_strength:
        return (
            np.empty((0,), dtype=np.float64),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )

    # Keep top bar_cap peaks per 4-beat bar so intro phrasing breathes naturally
    by_bar: dict[int, list[tuple[float, float]]] = {}
    for b_val, st_val in slot_strength.items():
        bar_idx = int(math.floor((b_val + 1e-6) / 4.0))
        by_bar.setdefault(bar_idx, []).append((st_val, b_val))

    selected_beats: list[float] = []
    for entries in by_bar.values():
        entries.sort(key=lambda item: (-item[0], item[1]))
        chosen = sorted(b_val for _st, b_val in entries[:bar_cap])
        selected_beats.extend(chosen)
    selected_beats.sort()

    intro_times = np.array(
        [intro_holds.beat_to_time_sec(b, beat_grid) for b in selected_beats],
        dtype=np.float64,
    )
    keep = intro_times < first_time_sec - 1e-4
    intro_times = intro_times[keep]
    kept_beats = [b for b, ok in zip(selected_beats, keep, strict=True) if ok]
    n_intro = len(kept_beats)
    if n_intro == 0:
        return (
            np.empty((0,), dtype=np.float64),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )

    slot_probs = np.full((n_intro,), 0.90, dtype=np.float32)
    hold_start_probs = np.full((n_intro,), 0.05, dtype=np.float32)
    sustain_floor = float(min_rel_db) - 4.0
    for idx, b_cur in enumerate(kept_beats):
        b_next = kept_beats[idx + 1] if idx + 1 < n_intro else first_beat
        if (b_next - b_cur) >= 1.5:
            t_mid = intro_holds.beat_to_time_sec(b_cur + 0.75, beat_grid)
            if (
                intro_holds.window_rel_db(resolved_rms_env, t_mid - 0.15, t_mid + 0.15)
                >= sustain_floor
            ):
                hold_start_probs[idx] = 0.65

    return intro_times, hold_start_probs, slot_probs


def prepend_intro_onsets_to_pack(
    audio_path: str,
    *,
    beat_grid: beat_tracking.BeatGrid,
    onsets_by_diff: collections.abc.MutableMapping[str, np.ndarray],
    hold_probs_by_diff: collections.abc.MutableMapping[str, np.ndarray] | None = None,
    hold_end_probs_by_diff: collections.abc.MutableMapping[str, np.ndarray]
    | None = None,
    jump_probs_by_diff: collections.abc.MutableMapping[str, np.ndarray] | None = None,
    slot_probs_by_diff: collections.abc.MutableMapping[str, np.ndarray] | None = None,
    min_empty_beats: float = DEFAULT_INTRO_MIN_EMPTY_BEATS,
    min_rel_db: float = DEFAULT_INTRO_NOTES_MIN_REL_DB,
    margin_beats: float = DEFAULT_INTRO_NOTES_MARGIN_BEATS,
) -> None:
    """Prepend acoustic intro onsets and aligned probability vectors across difficulties."""
    eligible: list[tuple[str, float]] = []
    for diff_name, times in onsets_by_diff.items():
        if times.size == 0 or beat_grid.beat_times.size < 2:
            continue
        first_t = float(np.min(times))
        first_b = float(beat_grid.times_to_beats(np.array([first_t]))[0])
        if math.isfinite(first_b) and first_b >= float(min_empty_beats):
            eligible.append((diff_name, first_t))
    if not eligible:
        return

    max_first_t = max(t for _, t in eligible)
    rms_env = onset_envelope.load_audio_rms_envelope(audio_path)
    onset_env = _load_intro_onset_envelope(audio_path, duration_sec=max_first_t + 0.5)

    for diff_name, _ in eligible:
        existing = onsets_by_diff[diff_name]
        intro_times, intro_hs, intro_sp = detect_intro_onset_times(
            audio_path,
            beat_grid=beat_grid,
            difficulty=diff_name,
            existing_onset_times=existing,
            rms_env=rms_env,
            onset_env=onset_env,
            min_empty_beats=min_empty_beats,
            min_rel_db=min_rel_db,
            margin_beats=margin_beats,
        )
        n_intro = int(intro_times.size)
        if n_intro == 0:
            continue
        onsets_by_diff[diff_name] = np.concatenate([intro_times, existing])
        if hold_probs_by_diff is not None and diff_name in hold_probs_by_diff:
            hold_probs_by_diff[diff_name] = np.concatenate(
                [intro_hs, hold_probs_by_diff[diff_name]]
            )
        if hold_end_probs_by_diff is not None and diff_name in hold_end_probs_by_diff:
            intro_he = np.zeros((n_intro,), dtype=np.float32)
            hold_end_probs_by_diff[diff_name] = np.concatenate(
                [intro_he, hold_end_probs_by_diff[diff_name]]
            )
        if jump_probs_by_diff is not None and diff_name in jump_probs_by_diff:
            intro_jp = np.zeros((n_intro,), dtype=np.float32)
            jump_probs_by_diff[diff_name] = np.concatenate(
                [intro_jp, jump_probs_by_diff[diff_name]]
            )
        if slot_probs_by_diff is not None and diff_name in slot_probs_by_diff:
            slot_probs_by_diff[diff_name] = np.concatenate(
                [intro_sp, slot_probs_by_diff[diff_name]]
            )


__all__ = [
    "DEFAULT_INTRO_MIN_EMPTY_BEATS",
    "DEFAULT_INTRO_NOTES_MARGIN_BEATS",
    "DEFAULT_INTRO_NOTES_MIN_REL_DB",
    "detect_intro_onset_times",
    "prepend_intro_onsets_to_pack",
]
