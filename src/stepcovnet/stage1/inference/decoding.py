"""Stage-1 downbeat phase alignment, TTA shifting, decoding, and silence gating."""

from __future__ import annotations

import collections.abc
import math
from typing import Any

import numpy as np

from stepcovnet.beat_tracking import beat_grid as beat_grid_mod
from stepcovnet.beat_tracking import onset_envelope
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import constants as itgpt_constants
from stepcovnet.stage1.inference import intro_and_slot_rescue, loaders, slot_continuity

__all__ = [
    "DEFAULT_S1_INTRO_PREROLL_BEATS",
    "DEFAULT_S1_INTRO_THRESHOLD_BEATS",
    "MAX_S1_INTRO_PREROLL_BEATS",
    "align_inputs_to_downbeat_phase",
    "apply_beat_trim_or_pad",
    "apply_silence_and_quiet_gates",
    "build_tta_charts",
    "compute_downbeat_phase_adjustment",
    "count_leading_silent_bars",
    "decode_probs_with_fallback",
    "intra_beat_shift_scale",
    "reduce_tta_outputs",
    "sample_hold_probs_at_times",
    "shift_tta_steps",
    "validate_s1_beat_card_weight",
    "validate_s1_blend_and_hmm",
    "validate_s1_density_clamp_and_nms",
    "validate_s1_intro_preroll_beats",
    "validate_s1_intro_threshold",
    "validate_s1_quiet_gate",
]

DEFAULT_S1_INTRO_PREROLL_BEATS: int = 0
DEFAULT_S1_INTRO_THRESHOLD_BEATS: int = 16
MAX_S1_INTRO_PREROLL_BEATS: int = 64
DEFAULT_LEADING_SILENCE_REL_DB: float = beat_grid_mod.DEFAULT_SILENCE_REL_DB
DEFAULT_LEADING_SILENCE_ABS_DB: float = beat_grid_mod.DEFAULT_SILENCE_ABS_DB


def count_leading_silent_bars(
    grid: beat_grid_mod.BeatGrid,
    rms_env: tuple[np.ndarray, np.ndarray, float] | None,
    *,
    left_pad: int = 0,
    max_beats: int = DEFAULT_S1_INTRO_THRESHOLD_BEATS,
    rel_db: float = DEFAULT_LEADING_SILENCE_REL_DB,
    abs_db: float | None = DEFAULT_LEADING_SILENCE_ABS_DB,
) -> int:
    """Return bar-aligned leading silent beats before the first audible music beat.

    Songs with true leading silence (e.g. 4–8 beats of digital silence prior to
    the first musical bar) shift Stage-1's learned 16-beat intro suppression
    window forward just like synthetic downbeat ``left_pad``. Evaluates peak
    RMS across each full beat interval ``[beat[i], beat[i+1])`` against the
    same dual relative + absolute dBFS floor as ``filter_silence`` so soft
    audible musical intros and beat-boundary transients at any tempo are never
    misclassified as silent bars.

    Args:
        grid: Downbeat-adjusted :class:`BeatGrid`.
        rms_env: Optional ``(rms, times_sec, ref_rms)`` tuple from
            :func:`onset_envelope.load_audio_rms_envelope`.
        left_pad: Leading synthetic downbeat-pad beats already prepended to ``grid``.
        max_beats: Maximum real opening beats scanned for leading silence.
        rel_db: Relative loudness floor (dB below 95th-percentile RMS).
        abs_db: Optional absolute loudness floor in dBFS (``None`` disables).

    Returns:
        Non-negative multiple of 4 in ``[0, max_beats]``.
    """
    if rms_env is None or max_beats < 4:
        return 0
    rms, t_rms, ref_rms = rms_env
    pad = max(0, int(left_pad))
    n_beats = int(grid.n_beats)
    if rms.size == 0 or t_rms.size == 0 or n_beats <= pad:
        return 0
    bt_end = np.asarray(grid.beat_times_with_end, dtype=np.float64).reshape(-1)
    end = min(n_beats, pad + int(max_beats))
    starts = bt_end[pad:end]
    stops = bt_end[pad + 1 : end + 1]
    lo_idx = np.searchsorted(t_rms, starts, side="left")
    hi_idx = np.searchsorted(t_rms, stops, side="left")
    first_aud = int(starts.size)
    for idx, (lo, hi) in enumerate(zip(lo_idx, hi_idx, strict=True)):
        peak = float(np.max(rms[int(lo) : int(hi)])) if hi > lo else 0.0
        rel_val = 20.0 * math.log10((peak + 1e-12) / (float(ref_rms) + 1e-12))
        is_aud = rel_val >= float(rel_db) or (
            abs_db is not None and 20.0 * math.log10(peak + 1e-12) >= float(abs_db)
        )
        if is_aud:
            first_aud = idx
            break
    return (first_aud // 4) * 4


def compute_downbeat_phase_adjustment(
    n_beats: int,
    grid: beat_grid_mod.BeatGrid,
) -> tuple[int, int, beat_grid_mod.BeatGrid, float | None]:
    """Compute downbeat bar-phase trim or left-pad counts and aligned BeatGrid."""
    if grid.downbeat_times.size == 0 or n_beats < 8 or grid.n_beats < n_beats:
        return 0, 0, grid, None
    full_db, full_idx = beat_grid_mod.match_downbeats_to_beats(
        grid.beat_times, grid.downbeat_times
    )
    in_prefix = full_idx < n_beats
    matched_idx = full_idx[in_prefix]
    dom_phase = beat_grid_mod.dominant_phase_from_matched_indices(n_beats, matched_idx)
    if dom_phase is None:
        return 0, 0, grid, None
    rem = int(dom_phase)
    if rem == 0:
        return 0, 0, grid, None
    first_idx = int(matched_idx[0])
    consensus_db = full_db[np.mod(full_idx, 4) == dom_phase]
    if dom_phase == (first_idx % 4) and 1 <= first_idx <= 3:
        trimmed_grid = beat_grid_mod.BeatGrid(
            beat_times=grid.beat_times[first_idx:],
            downbeat_times=consensus_db,
            bpm=grid.bpm,
            tracker=grid.tracker,
        )
        return first_idx, 0, trimmed_grid, None
    pad = 4 - rem
    ibi0 = max(float(grid.beat_times[1] - grid.beat_times[0]), 1e-3)
    pad_bt = float(grid.beat_times[0]) - np.arange(pad, 0, -1, dtype=np.float64) * ibi0
    pad_grid = beat_grid_mod.BeatGrid(
        beat_times=np.concatenate([pad_bt, grid.beat_times]),
        downbeat_times=consensus_db,
        bpm=grid.bpm,
        tracker=grid.tracker,
    )
    return 0, pad, pad_grid, float(grid.beat_times[0]) - 1e-6


def apply_beat_trim_or_pad(
    arr: np.ndarray,
    *,
    trim_start: int,
    left_pad: int,
) -> np.ndarray:
    """Apply downbeat-phase leading trim or zero left-padding along axis 0."""
    if trim_start > 0:
        return arr[trim_start:]
    if left_pad > 0:
        zeros = np.zeros((left_pad, *arr.shape[1:]), dtype=arr.dtype)
        return np.concatenate([zeros, arr], axis=0)
    return arr


def align_inputs_to_downbeat_phase(
    beat_mert: np.ndarray,
    grid: beat_grid_mod.BeatGrid,
) -> tuple[np.ndarray, beat_grid_mod.BeatGrid, float | None]:
    """Align beat-indexed MERT and grid so index ``0`` sits on a 4-beat downbeat.

    ITGPT chunks beats into 4-beat bars (``level2``) and 16-beat phrases
    (``level3``) starting strictly at index ``0``, matching StepMania charts
    whose Measure 1 Beat 0 is always a downbeat. When raw-audio beat tracking
    prepends ``1..3`` partial-measure lead-in beats before the first downbeat,
    trimming those leading beats aligns every ``level2``/``level3`` chunk to
    true bar boundaries; when the consensus downbeat lies deeper in the track
    or overturns an early noisy intro downbeat, left-padding ``1..3`` silent
    beats aligns bar phase without discarding early audio.

    Args:
        beat_mert: Beat-aligned MERT array of shape ``(n_beats, n_frames, D)``.
        grid: Corresponding :class:`BeatGrid`.

    Returns:
        Tuple ``(aligned_mert, aligned_grid, min_time_sec)`` where
        ``min_time_sec`` filters out any decoded onset inside synthetic
        left-padding (or ``None`` if no padding was added).
    """
    trim_start, left_pad, aligned_grid, min_time_sec = (
        compute_downbeat_phase_adjustment(int(beat_mert.shape[0]), grid)
    )
    aligned_mert = apply_beat_trim_or_pad(
        beat_mert, trim_start=trim_start, left_pad=left_pad
    )
    return aligned_mert, aligned_grid, min_time_sec


def sample_hold_probs_at_times(
    hold_start_probs: np.ndarray,
    grid: beat_grid_mod.BeatGrid,
    times_sec: np.ndarray,
    *,
    slot_radius: int = 1,
) -> np.ndarray:
    """Sample beat-slot ``hold_start`` probabilities at arbitrary onset timestamps.

    Args:
        hold_start_probs: Stage-1 ``(n_beats, N_SLOTS)`` hold-start probabilities.
        grid: Phase-aligned :class:`BeatGrid` corresponding to ``hold_start_probs``.
        times_sec: 1D array of onset timestamps in seconds.
        slot_radius: Non-negative half-width in 48th slots around the target slot
            over which to take the local maximum (default ``1``).

    Returns:
        1D ``float32`` array of probabilities in ``[0, 1]`` aligned with
        ``times_sec``.
    """
    times_arr = np.asarray(times_sec, dtype=np.float64).reshape(-1)
    n_times = int(times_arr.shape[0])
    if n_times == 0:
        return np.zeros((0,), dtype=np.float32)
    probs = np.asarray(hold_start_probs, dtype=np.float32)
    adj_bt = np.asarray(grid.beat_times_with_end, dtype=np.float64).reshape(-1)
    if (
        probs.ndim != 2
        or probs.shape[0] == 0
        or probs.shape[1] == 0
        or adj_bt.size == 0
    ):
        return np.zeros((n_times,), dtype=np.float32)

    n_beats, n_slots = int(probs.shape[0]), int(probs.shape[1])
    rad = max(0, int(slot_radius))
    b_idx_f = np.interp(times_arr, adj_bt, np.arange(len(adj_bt), dtype=np.float64))
    out = np.zeros((n_times,), dtype=np.float32)
    for k, bf in enumerate(b_idx_f):
        bi = int(np.floor(float(bf) + 1e-6))
        si = int(round((float(bf) - float(bi)) * float(n_slots)))
        if si >= n_slots:
            bi += 1
            si = 0
        if 0 <= bi < n_beats:
            lo_s = max(0, si - rad)
            hi_s = min(n_slots, si + rad + 1)
            val = float(np.max(probs[bi, lo_s:hi_s]))
            if np.isfinite(val):
                out[k] = float(np.clip(val, 0.0, 1.0))
    return out


def _shift_intra_beat_frames(arr: np.ndarray, delta: int) -> np.ndarray:
    """Shift intra-beat frame axis (axis 1) by ``delta`` with edge clamping."""
    if delta == 0:
        return arr
    n_frames = int(arr.shape[1])
    if n_frames <= 1:
        return arr
    idx = np.clip(
        np.arange(n_frames, dtype=np.int64) - int(delta),
        0,
        n_frames - 1,
    )
    return np.ascontiguousarray(arr[:, idx])


def _unshift_slot_probs(probs: np.ndarray, slot_delta: int) -> np.ndarray:
    """Invert a ``+slot_delta`` intra-beat shift on ``(n_beats, n_slots)`` probs."""
    if slot_delta == 0:
        return probs
    n_slots = int(probs.shape[1])
    if n_slots <= 1:
        return probs
    idx = np.clip(
        np.arange(n_slots, dtype=np.int64) + int(slot_delta),
        0,
        n_slots - 1,
    )
    return probs[:, idx]


def _blend_shift_tta_probs(
    p_minus: np.ndarray,
    p_zero: np.ndarray,
    p_plus: np.ndarray,
    *,
    slot_shift: int,
) -> np.ndarray:
    """Unshift ``±slot_shift`` slot probabilities and blend ``0.25 / 0.50 / 0.25``."""
    p_m = _unshift_slot_probs(np.asarray(p_minus, dtype=np.float64), -slot_shift)
    p_0 = np.asarray(p_zero, dtype=np.float64)
    p_p = _unshift_slot_probs(np.asarray(p_plus, dtype=np.float64), +slot_shift)
    return (0.25 * p_m + 0.50 * p_0 + 0.25 * p_p).astype(np.float32)


def shift_tta_steps(
    member_mert: np.ndarray,
    member_transient: np.ndarray | None,
    *,
    n_slots: int = itgpt_constants.N_SLOTS,
) -> tuple[int, int]:
    """Return ``(slot_shift, transient_shift)`` matching a 1-frame ``member_mert`` shift."""
    mert_frames = max(1, int(member_mert.shape[1]))
    slot_shift = max(1, int(round(float(n_slots) / float(mert_frames))))
    tr_shift = (
        max(
            1,
            int(round(float(member_transient.shape[1]) / float(mert_frames))),
        )
        if member_transient is not None
        else 1
    )
    return slot_shift, tr_shift


def validate_s1_blend_and_hmm(
    s1_beat_vocab_blend_weight: float,
    s1_beat_hmm_alpha: float,
) -> tuple[float, float]:
    """Validate Stage-1 decode-time beat-vocab blend weight and HMM alpha."""
    blend_w = float(s1_beat_vocab_blend_weight)
    if not np.isfinite(blend_w) or blend_w < 0.0:
        raise ValueError(
            "s1_beat_vocab_blend_weight must be finite and >= 0.0, "
            f"got {s1_beat_vocab_blend_weight!r}"
        )
    hmm_alpha = float(s1_beat_hmm_alpha)
    if not np.isfinite(hmm_alpha) or not (0.0 <= hmm_alpha <= 1.0):
        raise ValueError(
            "s1_beat_hmm_alpha must be finite and in [0.0, 1.0], "
            f"got {s1_beat_hmm_alpha!r}"
        )
    return blend_w, hmm_alpha


def validate_s1_beat_card_weight(s1_beat_card_weight: float) -> float:
    """Validate and return a finite non-negative ``s1_beat_card_weight``.

    Args:
        s1_beat_card_weight: Non-negative log-emission weight on
            ``log_softmax(beat_card_logits)`` inside Stage-1 HMM decoding.

    Returns:
        Validated float weight.

    Raises:
        ValueError: If ``s1_beat_card_weight`` is negative or non-finite.
    """
    card_w = float(s1_beat_card_weight)
    if not np.isfinite(card_w) or card_w < 0.0:
        raise ValueError(
            "s1_beat_card_weight must be finite and >= 0.0, "
            f"got {s1_beat_card_weight!r}"
        )
    return card_w


def validate_s1_density_clamp_and_nms(
    s1_density_clamp_band: float,
    s1_density_clamp_max_shift: float,
    s1_gap4_nms_prob_cap: float,
) -> tuple[float, float, float]:
    """Validate Stage-1 per-chart density-band clamp and gap-4 NMS options.

    Args:
        s1_density_clamp_band: Relative density-band half-width ``>= 0.0``
            (``0.0`` disables logit-shift clamping).
        s1_density_clamp_max_shift: Maximum absolute additive logit shift
            ``>= 0.0`` during density-band bisection.
        s1_gap4_nms_prob_cap: Probability cap in ``[0.0, 1.0]`` for suppressing
            the weaker slot in ``gap=4`` intra-beat pairs (``0.0`` disables).

    Returns:
        Validated ``(clamp_band, max_shift, gap4_nms_cap)`` floats.

    Raises:
        ValueError: If any parameter is non-finite or out of range.
    """
    band = float(s1_density_clamp_band)
    if not np.isfinite(band) or band < 0.0:
        raise ValueError(
            "s1_density_clamp_band must be finite and >= 0.0, "
            f"got {s1_density_clamp_band!r}"
        )
    max_shift = float(s1_density_clamp_max_shift)
    if not np.isfinite(max_shift) or max_shift < 0.0:
        raise ValueError(
            "s1_density_clamp_max_shift must be finite and >= 0.0, "
            f"got {s1_density_clamp_max_shift!r}"
        )
    nms_cap = float(s1_gap4_nms_prob_cap)
    if not np.isfinite(nms_cap) or not (0.0 <= nms_cap <= 1.0):
        raise ValueError(
            "s1_gap4_nms_prob_cap must be finite and in [0.0, 1.0], "
            f"got {s1_gap4_nms_prob_cap!r}"
        )
    return band, max_shift, nms_cap


def validate_s1_quiet_gate(
    s1_quiet_rel_db: float | None,
    s1_quiet_window_sec: float,
) -> tuple[float | None, float]:
    """Validate Stage-1 relative quiet-gap acoustic gate options.

    Args:
        s1_quiet_rel_db: Optional relative loudness cutoff in dB below track
            95th-percentile RMS (``None`` disables; finite ``<= 0.0`` enables).
        s1_quiet_window_sec: Half-width in seconds of the local RMS window
            around each onset (finite ``>= 0.0``).

    Returns:
        Validated ``(rel_db_or_none, window_sec)`` tuple.

    Raises:
        ValueError: If either parameter is non-finite or out of range.
    """
    rel_db = None if s1_quiet_rel_db is None else float(s1_quiet_rel_db)
    if rel_db is not None and (not np.isfinite(rel_db) or rel_db > 0.0):
        raise ValueError(
            "s1_quiet_rel_db must be None or finite and <= 0.0, "
            f"got {s1_quiet_rel_db!r}"
        )
    win_sec = float(s1_quiet_window_sec)
    if not np.isfinite(win_sec) or win_sec < 0.0:
        raise ValueError(
            "s1_quiet_window_sec must be finite and >= 0.0, "
            f"got {s1_quiet_window_sec!r}"
        )
    return rel_db, win_sec


def validate_s1_intro_preroll_beats(s1_intro_preroll_beats: int) -> int:
    """Validate non-negative bar-aligned Stage-1 silent intro pre-roll beats.

    Prepending a bar-aligned multiple of 4 silent beats shifts beat 0 away from
    the learned left-edge sequence boundary without disturbing 4-beat bar phase.

    Args:
        s1_intro_preroll_beats: Integer multiple of 4 in
            ``[0, MAX_S1_INTRO_PREROLL_BEATS]`` (``0`` disables).

    Returns:
        Validated integer pre-roll length in beats.

    Raises:
        ValueError: If the value is a bool, non-integer, negative, exceeds
            ``MAX_S1_INTRO_PREROLL_BEATS``, or is not divisible by 4.
    """
    if isinstance(s1_intro_preroll_beats, bool) or not isinstance(
        s1_intro_preroll_beats, (int, np.integer)
    ):
        raise ValueError(
            "s1_intro_preroll_beats must be an integer multiple of 4 in "
            f"[0, {MAX_S1_INTRO_PREROLL_BEATS}], got {s1_intro_preroll_beats!r}"
        )
    val = int(s1_intro_preroll_beats)
    if val < 0 or val > MAX_S1_INTRO_PREROLL_BEATS or (val % 4) != 0:
        raise ValueError(
            "s1_intro_preroll_beats must be an integer multiple of 4 in "
            f"[0, {MAX_S1_INTRO_PREROLL_BEATS}], got {s1_intro_preroll_beats!r}"
        )
    return val


def validate_s1_intro_threshold(
    s1_intro_threshold: float | None,
) -> float | None:
    """Validate optional Stage-1 onset probability threshold for opening beats 0..15.

    Args:
        s1_intro_threshold: Optional finite threshold in ``[0.0, 1.0]`` applied
            to the first :data:`DEFAULT_S1_INTRO_THRESHOLD_BEATS` real beats
            (``None`` disables and uses ``threshold`` uniformly).

    Returns:
        Validated float threshold or ``None``.

    Raises:
        ValueError: If the value is a bool, non-finite, or outside ``[0.0, 1.0]``.
    """
    if s1_intro_threshold is None:
        return None
    if isinstance(s1_intro_threshold, bool):
        raise ValueError(
            "s1_intro_threshold must be None or finite and in [0.0, 1.0], "
            f"got {s1_intro_threshold!r}"
        )
    val = float(s1_intro_threshold)
    if not np.isfinite(val) or not (0.0 <= val <= 1.0):
        raise ValueError(
            "s1_intro_threshold must be None or finite and in [0.0, 1.0], "
            f"got {s1_intro_threshold!r}"
        )
    return val


def intra_beat_shift_scale(arr: np.ndarray | None, mert_frames: int) -> int:
    """Return intra-beat frame shift multiplier for ``arr`` relative to ``mert_frames``."""
    if arr is None:
        return 1
    return max(1, int(round(float(arr.shape[1]) / float(max(1, mert_frames)))))


def _pad_stream_left(stream: np.ndarray, left_pad: int) -> np.ndarray:
    """Left-pad ``(n_beats, 2)`` stream metadata while preserving beat-0 BPM."""
    if left_pad <= 0:
        return stream
    if stream.shape[0] > 0:
        lead = np.repeat(stream[:1], left_pad, axis=0)
        return np.concatenate([lead, stream], axis=0)
    return apply_beat_trim_or_pad(stream, trim_start=0, left_pad=left_pad)


def _pad_dummy_slots_left(
    dummy_slots: np.ndarray,
    left_pad: int,
    *,
    preserve_density: bool = False,
) -> np.ndarray:
    """Left-pad dummy conditioning slots, optionally preserving mean steps/beat."""
    if left_pad <= 0:
        return dummy_slots
    orig_nb = int(dummy_slots.shape[0])
    if not preserve_density or orig_nb <= 0:
        return apply_beat_trim_or_pad(dummy_slots, trim_start=0, left_pad=left_pad)
    orig_ones = float(np.sum(dummy_slots))
    new_nb = orig_nb + int(left_pad)
    padded = np.zeros((new_nb, *dummy_slots.shape[1:]), dtype=dummy_slots.dtype)
    if orig_ones > 0.0:
        new_ones = max(1, int(round(orig_ones * float(new_nb) / float(orig_nb))))
        flat = padded.reshape(-1)
        flat[: min(new_ones, flat.size)] = 1.0
    return padded


def build_tta_charts(
    *,
    song_key: str,
    preset_specs: collections.abc.Sequence[tuple[str, int, np.ndarray, np.ndarray]],
    member_mert: np.ndarray,
    member_transient: np.ndarray | None,
    member_beat_act: np.ndarray | None = None,
    member_struct_bar: np.ndarray | None = None,
    phases: tuple[int, ...],
    deltas: tuple[int, ...],
    tr_shift: int,
    act_shift: int = 1,
    preserve_dummy_density: bool = False,
) -> list[ddcl_datasets.DdclChart]:
    """Build batched ``DdclChart`` inputs across bar phases, frame shifts, and presets."""
    charts: list[ddcl_datasets.DdclChart] = []
    for k in phases:
        phase_mert = apply_beat_trim_or_pad(member_mert, trim_start=0, left_pad=k)
        phase_tr = (
            apply_beat_trim_or_pad(member_transient, trim_start=0, left_pad=k)
            if member_transient is not None
            else None
        )
        phase_act = (
            apply_beat_trim_or_pad(member_beat_act, trim_start=0, left_pad=k)
            if member_beat_act is not None
            else None
        )
        phase_sb = (
            apply_beat_trim_or_pad(member_struct_bar, trim_start=0, left_pad=k)
            if member_struct_bar is not None
            else None
        )
        phase_specs = [
            (
                name,
                meter,
                _pad_stream_left(stream, k),
                _pad_dummy_slots_left(
                    dummy_slots, k, preserve_density=preserve_dummy_density
                ),
            )
            for name, meter, stream, dummy_slots in preset_specs
        ]
        for delta in deltas:
            shifted_mert = _shift_intra_beat_frames(phase_mert, delta)
            shifted_tr = (
                _shift_intra_beat_frames(phase_tr, delta * tr_shift)
                if phase_tr is not None
                else None
            )
            shifted_act = (
                _shift_intra_beat_frames(phase_act, delta * act_shift)
                if phase_act is not None
                else None
            )
            for name, meter, p_stream, p_slots in phase_specs:
                charts.append(
                    ddcl_datasets.DdclChart(
                        song_key=song_key,
                        difficulty=name,
                        meter=int(meter),
                        beat_audio=shifted_mert,
                        stream=p_stream,
                        slots=p_slots,
                        memlen=0,
                        transient_features=shifted_tr,
                        beat_activations=shifted_act,
                        struct_bar=phase_sb,
                    )
                )
    return charts


def reduce_tta_outputs(
    arr_batch: list[np.ndarray] | None,
    *,
    n_presets: int,
    phases: tuple[int, ...],
    deltas: tuple[int, ...],
    slot_shift: int,
    target_len: int,
    shift_slots: bool = True,
) -> list[np.ndarray] | None:
    """Unshift intra-beat TTA, slice ``[k : k + target_len]``, and average bar phases."""
    n_phases = len(phases)
    n_deltas = len(deltas)
    if arr_batch is None or len(arr_batch) != n_phases * n_deltas * n_presets:
        return None
    if n_phases == 1 and phases[0] == 0 and n_deltas == 1:
        return arr_batch

    def _blend_shift(m: np.ndarray, z: np.ndarray, p: np.ndarray) -> np.ndarray:
        if shift_slots:
            return _blend_shift_tta_probs(m, z, p, slot_shift=slot_shift)
        return (
            0.25 * np.asarray(m, dtype=np.float64)
            + 0.50 * np.asarray(z, dtype=np.float64)
            + 0.25 * np.asarray(p, dtype=np.float64)
        ).astype(np.float32)

    reduced: list[np.ndarray] = []
    stride_phase = n_deltas * n_presets
    for p_idx in range(n_presets):
        if n_phases == 1 and phases[0] == 0 and n_deltas == 3:
            reduced.append(
                _blend_shift(
                    arr_batch[p_idx],
                    arr_batch[n_presets + p_idx],
                    arr_batch[2 * n_presets + p_idx],
                )
            )
            continue
        acc: np.ndarray | None = None
        counts = np.zeros((target_len,), dtype=np.float64)
        for ph_idx, k in enumerate(phases):
            base_idx = ph_idx * stride_phase + p_idx
            if n_deltas == 3:
                arr_k = _blend_shift(
                    arr_batch[base_idx],
                    arr_batch[base_idx + n_presets],
                    arr_batch[base_idx + 2 * n_presets],
                )
            else:
                arr_k = np.asarray(arr_batch[base_idx], dtype=np.float64)
            sliced = arr_k[k : k + target_len]
            n_valid = min(target_len, int(sliced.shape[0]))
            if acc is None:
                acc_shape = (
                    (target_len,) if arr_k.ndim == 1 else (target_len, *arr_k.shape[1:])
                )
                acc = np.zeros(acc_shape, dtype=np.float64)
            if n_valid > 0:
                acc[:n_valid] += np.asarray(sliced[:n_valid], dtype=np.float64)
                counts[:n_valid] += 1.0
        assert acc is not None
        denom = (
            counts if acc.ndim == 1 else counts.reshape((-1,) + (1,) * (acc.ndim - 1))
        )
        reduced.append((acc / np.maximum(denom, 1.0)).astype(np.float32))
    return reduced


def _build_valid_slot_mask(
    shape: tuple[int, int],
    *,
    allowed_slots: collections.abc.Collection[int] | None,
    min_time_sec: float | None,
    grid: beat_grid_mod.BeatGrid,
) -> np.ndarray:
    """Build a ``(n_beats, n_slots)`` mask for allowed and post-pad slots."""
    n_beats, n_slots = int(shape[0]), int(shape[1])
    valid_mask = np.ones((n_beats, n_slots), dtype=bool)
    if allowed_slots is not None:
        allowed_set = {int(s) for s in allowed_slots if 0 <= int(s) < n_slots}
        slot_mask = np.array([s in allowed_set for s in range(n_slots)], dtype=bool)
        valid_mask &= slot_mask[None, :]
    if min_time_sec is not None:
        bt_full = grid.beat_times_with_end
        if bt_full.size > n_beats:
            t0 = bt_full[:n_beats, None]
            t1 = bt_full[1 : n_beats + 1, None]
            frac = np.arange(n_slots, dtype=np.float64)[None, :] / float(n_slots)
            slot_times = t0 + frac * (t1 - t0)
            valid_mask &= slot_times >= float(min_time_sec)
    return valid_mask


def _clamp_probs_density_band(
    probs: np.ndarray,
    *,
    threshold: float,
    allowed_slots: collections.abc.Collection[int] | None,
    min_time_sec: float | None,
    grid: beat_grid_mod.BeatGrid,
    target_n_steps: int,
    band: float,
    max_shift: float,
) -> np.ndarray:
    """Apply bounded 14-step logit-shift bisection to keep decoded count in band."""
    if (
        band <= 0.0
        or max_shift <= 0.0
        or target_n_steps <= 0
        or probs.ndim != 2
        or probs.size == 0
    ):
        return probs

    valid_mask = _build_valid_slot_mask(
        (int(probs.shape[0]), int(probs.shape[1])),
        allowed_slots=allowed_slots,
        min_time_sec=min_time_sec,
        grid=grid,
    )
    prob_arr = np.asarray(probs, dtype=np.float64)
    valid_p = prob_arr[valid_mask]
    if valid_p.size == 0:
        return probs

    thresh_f = float(threshold)
    max_p = float(np.max(valid_p))
    n_raw = int(np.sum(valid_p >= thresh_f))
    # Silence guardrail: never shift silent/zero-audio charts upward.
    if max_p < 0.05 or (n_raw == 0 and max_p < 0.15):
        return probs

    lo = (1.0 - float(band)) * float(target_n_steps)
    hi = (1.0 + float(band)) * float(target_n_steps)
    if lo <= float(n_raw) <= hi:
        return probs

    clipped_valid = np.clip(valid_p, 1e-6, 1.0 - 1e-6)
    valid_logits = np.log(clipped_valid / (1.0 - clipped_valid))

    def _count_at(shift: float) -> int:
        shifted_v = 1.0 / (1.0 + np.exp(-np.clip(valid_logits + shift, -60.0, 60.0)))
        return int(np.sum(shifted_v >= thresh_f))

    def _band_dist(cnt: int) -> float:
        cnt_f = float(cnt)
        if lo <= cnt_f <= hi:
            return 0.0
        return lo - cnt_f if cnt_f < lo else cnt_f - hi

    is_over = float(n_raw) > hi
    bound = -max_shift if is_over else +max_shift
    cnt_bound = _count_at(bound)
    if (is_over and float(cnt_bound) > hi) or (not is_over and float(cnt_bound) < lo):
        best_b = bound
    else:
        b_lo, b_hi = (-max_shift, 0.0) if is_over else (0.0, max_shift)
        best_b = bound
        best_dist = _band_dist(cnt_bound)
        for _ in range(14):
            b_mid = 0.5 * (b_lo + b_hi)
            cnt = _count_at(b_mid)
            dist = _band_dist(cnt)
            if dist < best_dist or (dist == best_dist and abs(b_mid) < abs(best_b)):
                best_dist = dist
                best_b = b_mid
            if (float(cnt) > hi) if is_over else (float(cnt) >= lo):
                b_hi = b_mid
            else:
                b_lo = b_mid

    full_p = np.clip(prob_arr, 1e-6, 1.0 - 1e-6)
    full_logits = np.log(full_p / (1.0 - full_p))
    return 1.0 / (1.0 + np.exp(-np.clip(full_logits + best_b, -60.0, 60.0)))


def _apply_gap4_nms(
    active_mask: np.ndarray,
    probs: np.ndarray,
    prob_cap: float,
    *,
    include_gap2: bool = False,
) -> np.ndarray:
    """Suppress weaker active slots in intra-beat ``gap=4`` (and optional ``gap=2``) pairs."""
    cap = float(prob_cap)
    out = active_mask.copy()
    coords = np.argwhere(out)
    if coords.shape[0] < 2:
        return out
    prob_arr = np.asarray(probs, dtype=np.float64)
    order = np.argsort(-prob_arr[coords[:, 0], coords[:, 1]], kind="mergesort")
    n_slots = int(out.shape[1])
    offsets = (-4, -2, 2, 4) if include_gap2 else (-4, 4)
    for idx in order:
        b_i = int(coords[idx, 0])
        s_i = int(coords[idx, 1])
        if not out[b_i, s_i]:
            continue
        p_curr = float(prob_arr[b_i, s_i])
        for delta in offsets:
            nbr_s = s_i + delta
            if 0 <= nbr_s < n_slots and out[b_i, nbr_s]:
                p_nbr = float(prob_arr[b_i, nbr_s])
                if p_nbr <= p_curr and p_nbr < cap:
                    out[b_i, nbr_s] = False
    return out


def decode_probs_with_fallback(
    probs: np.ndarray,
    grid: beat_grid_mod.BeatGrid,
    *,
    threshold: float,
    allowed_slots: collections.abc.Collection[int] | None,
    min_time_sec: float | None,
    fallback_top_k: bool,
    target_n_steps: int,
    subslot_offsets: np.ndarray | None,
    subslot_offset_scale: float,
    s1_density_clamp_band: float = 0.0,
    s1_density_clamp_max_shift: float = 0.8,
    s1_gap4_nms_prob_cap: float = 0.0,
    s1_intro_threshold: float | None = None,
    s1_intro_offset_beats: int = 0,
    rms_env: tuple[np.ndarray, np.ndarray, float] | None = None,
    sibling_intro_active: bool = False,
) -> np.ndarray:
    """Decode slot probabilities to timestamps with optional clamping, NMS, and top-k."""
    intro_thr = validate_s1_intro_threshold(s1_intro_threshold)
    base_probs = intro_and_slot_rescue.fold_disallowed_slot_probs(
        probs,
        allowed_slots,
        threshold=threshold,
    )
    intro_b0 = (
        int(np.searchsorted(grid.beat_times, float(min_time_sec)))
        if min_time_sec is not None
        else 0
    )
    intro_b1 = (
        min(
            int(base_probs.shape[0]),
            intro_b0
            + max(0, int(s1_intro_offset_beats))
            + DEFAULT_S1_INTRO_THRESHOLD_BEATS,
        )
        if intro_thr is not None
        and intro_thr != float(threshold)
        and base_probs.ndim == 2
        and base_probs.shape[0] > 0
        else 0
    )
    base_probs = slot_continuity.fill_isolated_16th_stream_holes(
        base_probs,
        allowed_slots,
        threshold=threshold,
        start_beat=intro_b1,
    )
    work_probs = (
        _clamp_probs_density_band(
            base_probs,
            threshold=threshold,
            allowed_slots=allowed_slots,
            min_time_sec=min_time_sec,
            grid=grid,
            target_n_steps=target_n_steps,
            band=s1_density_clamp_band,
            max_shift=s1_density_clamp_max_shift,
        )
        if s1_density_clamp_band > 0.0
        else base_probs
    )
    decode_probs = work_probs
    if (
        intro_thr is not None
        and intro_thr != float(threshold)
        and work_probs.ndim == 2
        and work_probs.shape[0] > 0
    ):
        b0 = (
            int(np.searchsorted(grid.beat_times, float(min_time_sec)))
            if min_time_sec is not None
            else 0
        )
        b1 = min(
            int(work_probs.shape[0]),
            b0 + max(0, int(s1_intro_offset_beats)) + DEFAULT_S1_INTRO_THRESHOLD_BEATS,
        )
        if b1 > b0:
            raw_work = np.asarray(work_probs, dtype=np.float64)
            decode_probs = raw_work.copy()
            intro_slice = decode_probs[b0:b1]
            decode_probs[b0:b1] = np.where(
                intro_slice >= intro_thr,
                np.maximum(intro_slice, float(threshold)),
                -1.0,
            )
            intro_and_slot_rescue.bridge_mid_intro_gaps(
                decode_probs,
                raw_work,
                grid,
                b0=b0,
                b1=b1,
                allowed_slots=allowed_slots,
                rms_env=rms_env,
                threshold=threshold,
                intro_threshold=intro_thr,
                sibling_intro_active=sibling_intro_active,
                leading_silent_beats=max(0, int(s1_intro_offset_beats)),
            )
            intro_and_slot_rescue.rescue_periodic_prestart_beeps(
                decode_probs,
                raw_work,
                grid,
                b0=b0,
                allowed_slots=allowed_slots,
                rms_env=rms_env,
                threshold=threshold,
            )
    if s1_gap4_nms_prob_cap > 0.0 and work_probs.ndim == 2 and work_probs.size > 0:
        valid_mask = _build_valid_slot_mask(
            (int(work_probs.shape[0]), int(work_probs.shape[1])),
            allowed_slots=allowed_slots,
            min_time_sec=None,
            grid=grid,
        )
        active_mask = (
            np.asarray(decode_probs, dtype=np.float64) >= float(threshold)
        ) & valid_mask
        if np.any(active_mask):
            has_32nd = allowed_slots is not None and any(
                int(s) in (6, 18, 30, 42) for s in allowed_slots
            )
            nms_mask = _apply_gap4_nms(
                active_mask,
                work_probs,
                s1_gap4_nms_prob_cap,
                include_gap2=has_32nd,
            )
            nms_mask = slot_continuity.suppress_isolated_triplet_8th_collisions(
                nms_mask,
                work_probs,
                grid,
                prob_cap=min(
                    slot_continuity.DEFAULT_ISOLATED_TRIPLET_8TH_PROB_CAP,
                    float(s1_gap4_nms_prob_cap),
                ),
            )
            decode_probs = np.where(
                nms_mask, np.asarray(decode_probs, dtype=np.float64), -1.0
            )

    onset_times = loaders.decode_itgpt_slots_to_times(
        decode_probs,
        grid,
        threshold=threshold,
        use_slot_centers=False,
        allowed_slots=allowed_slots,
        subslot_offsets=subslot_offsets,
        subslot_offset_scale=subslot_offset_scale,
    )
    if min_time_sec is not None and onset_times.size > 0:
        onset_times = onset_times[onset_times >= min_time_sec]
    if onset_times.size == 0 and fallback_top_k and work_probs.size > 0:
        masked_probs = np.asarray(work_probs, dtype=np.float64)
        if allowed_slots is not None and masked_probs.ndim == 2:
            n_slots = int(masked_probs.shape[1])
            allowed_set = {int(s) for s in allowed_slots if 0 <= int(s) < n_slots}
            slot_mask = np.array([s in allowed_set for s in range(n_slots)], dtype=bool)
            masked_probs = np.where(slot_mask[None, :], masked_probs, -1.0)
        flat_probs = masked_probs.reshape(-1)
        valid_count = int(np.sum(flat_probs >= 0.0))
        k = min(max(1, valid_count), max(1, target_n_steps))
        top_idx = np.argpartition(flat_probs, -k)[-k:]
        top_mask = np.zeros_like(flat_probs, dtype=np.float32)
        top_mask[top_idx] = 1.0
        top_grid = top_mask.reshape(work_probs.shape)
        if s1_gap4_nms_prob_cap > 0.0 and top_grid.ndim == 2:
            has_32nd = allowed_slots is not None and any(
                int(s) in (6, 18, 30, 42) for s in allowed_slots
            )
            top_nms = _apply_gap4_nms(
                top_grid >= 0.5,
                work_probs,
                s1_gap4_nms_prob_cap,
                include_gap2=has_32nd,
            )
            top_nms = slot_continuity.suppress_isolated_triplet_8th_collisions(
                top_nms,
                work_probs,
                grid,
                prob_cap=min(
                    slot_continuity.DEFAULT_ISOLATED_TRIPLET_8TH_PROB_CAP,
                    float(s1_gap4_nms_prob_cap),
                ),
            )
            top_grid = top_nms.astype(np.float32)
        onset_times = loaders.decode_itgpt_slots_to_times(
            top_grid,
            grid,
            threshold=0.5,
            use_slot_centers=False,
            allowed_slots=allowed_slots,
            subslot_offsets=subslot_offsets,
            subslot_offset_scale=subslot_offset_scale,
        )
        if min_time_sec is not None and onset_times.size > 0:
            onset_times = onset_times[onset_times >= min_time_sec]
    return onset_times


def _align_probs_after_silence_filter(
    probs_dict: dict[str, np.ndarray] | None,
    key: str,
    pre_filter_times: np.ndarray,
    onset_times: np.ndarray,
    rms_env: Any,
    *,
    half_window_sec: float = beat_grid_mod.DEFAULT_SILENCE_WINDOW_SEC,
    min_rel_db: float = beat_grid_mod.DEFAULT_SILENCE_REL_DB,
    min_abs_db: float | None = beat_grid_mod.DEFAULT_SILENCE_ABS_DB,
) -> None:
    """Slice or re-index ``probs_dict[key]`` when silence filtering drops onsets."""
    if probs_dict is None or key not in probs_dict:
        return
    hp = probs_dict[key]
    if hp.shape[0] != pre_filter_times.shape[0]:
        return
    if rms_env is not None:
        audible = onset_envelope.audible_mask_for_times(
            pre_filter_times,
            rms_env,
            half_window_sec=half_window_sec,
            min_rel_db=min_rel_db,
            min_abs_db=min_abs_db,
        )
        if audible.shape[0] == hp.shape[0] and int(np.sum(audible)) == int(
            onset_times.shape[0]
        ):
            probs_dict[key] = hp[audible]
            return
    if onset_times.size > 0 and pre_filter_times.size > 0:
        idx = np.clip(
            np.searchsorted(pre_filter_times, onset_times),
            0,
            pre_filter_times.size - 1,
        )
        probs_dict[key] = hp[idx]


def apply_silence_and_quiet_gates(
    onset_times: np.ndarray,
    audio_path: str,
    *,
    rms_env: tuple[np.ndarray, np.ndarray, float] | None,
    filter_silence: bool,
    quiet_rel_db: float | None,
    quiet_window_sec: float,
    out_hold_probs: dict[str, np.ndarray] | None = None,
    out_hold_end_probs: dict[str, np.ndarray] | None = None,
    out_jump_probs: dict[str, np.ndarray] | None = None,
    out_slot_probs: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Apply legacy silence filter and/or relative quiet-gap gate, keeping probs aligned."""
    gates: list[tuple[float, float, float | None]] = []
    if filter_silence:
        gates.append(
            (
                beat_grid_mod.DEFAULT_SILENCE_WINDOW_SEC,
                beat_grid_mod.DEFAULT_SILENCE_REL_DB,
                beat_grid_mod.DEFAULT_SILENCE_ABS_DB,
            )
        )
    if quiet_rel_db is not None:
        gates.append((quiet_window_sec, quiet_rel_db, None))
    for half_w, rel_db, abs_db in gates:
        pre_filter_times = onset_times
        if abs_db is None:
            onset_times = onset_envelope.filter_silent_onsets(
                pre_filter_times,
                audio_path,
                rms_env=rms_env,
                half_window_sec=half_w,
                min_rel_db=rel_db,
                min_abs_db=None,
            )
        else:
            onset_times = onset_envelope.filter_silent_onsets(
                pre_filter_times, audio_path, rms_env=rms_env
            )
        if onset_times.size != pre_filter_times.size:
            for probs_dict, key in (
                (out_hold_probs, "hold_start_probs"),
                (out_hold_probs, "hold_end_probs"),
                (out_hold_end_probs, "hold_end_probs"),
                (out_jump_probs, "jump_probs"),
                (out_slot_probs, "slot_probs"),
            ):
                _align_probs_after_silence_filter(
                    probs_dict,
                    key,
                    pre_filter_times,
                    onset_times,
                    rms_env,
                    half_window_sec=half_w,
                    min_rel_db=rel_db,
                    min_abs_db=abs_db,
                )
    return onset_times
