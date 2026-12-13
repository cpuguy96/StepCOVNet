"""Downbeat phase alignment, onset prediction, and difficulty pack inference."""

from __future__ import annotations

import collections.abc
import pathlib
from typing import Any

import numpy as np
import torch

from stepcovnet import runtime
from stepcovnet.beat_tracking import beat_grid as beat_grid_mod
from stepcovnet.beat_tracking import (
    hmm_params,
    onset_envelope,
    onset_models,
    regularize,
    riff_boost,
    vocal_boost,
)
from stepcovnet.itgpt import beat_hmm
from stepcovnet.itgpt import constants as itgpt_constants
from stepcovnet.itgpt import evaluation as itgpt_eval
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.slot48 import stems48 as stems48_mod


def compute_downbeat_phase_adjustment(
    n_beats: int,
    grid: beat_grid_mod.BeatGrid,
) -> tuple[int, int, beat_grid_mod.BeatGrid, float | None]:
    """Compute downbeat bar-phase trim or left-pad counts and aligned BeatGrid."""
    if grid.downbeat_times.size == 0 or n_beats < 8 or grid.n_beats < n_beats:
        return 0, 0, grid, None
    bt = grid.beat_times[:n_beats]
    db0_idx = int(np.argmin(np.abs(bt - float(grid.downbeat_times[0]))))
    rem = db0_idx % 4
    if rem == 0:
        return 0, 0, grid, None
    if 1 <= db0_idx <= 3 and n_beats - db0_idx >= 4:
        trimmed_grid = beat_grid_mod.BeatGrid(
            beat_times=grid.beat_times[db0_idx:],
            downbeat_times=grid.downbeat_times,
            bpm=grid.bpm,
            tracker=grid.tracker,
        )
        return db0_idx, 0, trimmed_grid, None
    pad = 4 - rem
    ibi0 = max(float(grid.beat_times[1] - grid.beat_times[0]), 1e-3)
    pad_bt = float(grid.beat_times[0]) - np.arange(pad, 0, -1, dtype=np.float64) * ibi0
    pad_grid = beat_grid_mod.BeatGrid(
        beat_times=np.concatenate([pad_bt, grid.beat_times]),
        downbeat_times=grid.downbeat_times,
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
    true bar boundaries; when the first detected downbeat lies deeper in the
    track (``db0_idx >= 4``), left-padding ``1..3`` silent beats aligns bar
    phase without discarding early audio.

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
    adj_bt = np.asarray(grid.beat_times, dtype=np.float64).reshape(-1)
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
        elif si < 0:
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


def _shift_tta_steps(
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


def _validate_s1_blend_and_hmm(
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


def _intra_beat_shift_scale(arr: np.ndarray | None, mert_frames: int) -> int:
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


def _build_tta_charts(
    *,
    song_key: str,
    preset_specs: collections.abc.Sequence[tuple[str, int, np.ndarray, np.ndarray]],
    member_mert: np.ndarray,
    member_transient: np.ndarray | None,
    member_beat_act: np.ndarray | None = None,
    phases: tuple[int, ...],
    deltas: tuple[int, ...],
    tr_shift: int,
    act_shift: int = 1,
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
        phase_specs = [
            (
                name,
                meter,
                _pad_stream_left(stream, k),
                apply_beat_trim_or_pad(dummy_slots, trim_start=0, left_pad=k),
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
                    )
                )
    return charts


def _reduce_tta_outputs(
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


_CONSTRAINED_PACK_VRAM_BYTES = 10 * 1024**3
_CONSTRAINED_PACK_BEAT_BUDGET = 1024


def _resolve_pack_inference_batch_size(
    n_charts: int,
    target_len: int,
    device: torch.device,
    *,
    total_vram_bytes: int | None = None,
) -> int:
    """Cap Stage-1 pack batch size on <=10 GiB CUDA GPUs to avoid WDDM VRAM paging."""
    n = max(1, int(n_charts))
    if n <= 1 or device.type != "cuda":
        return n
    vram_bytes = total_vram_bytes
    if vram_bytes is None:
        try:
            vram_bytes = int(torch.cuda.get_device_properties(device).total_memory)
        except Exception:
            return n
    if vram_bytes > _CONSTRAINED_PACK_VRAM_BYTES:
        return n
    beats = max(1, int(target_len))
    if n * beats <= _CONSTRAINED_PACK_BEAT_BUDGET:
        return n
    return max(1, min(n, _CONSTRAINED_PACK_BEAT_BUDGET // beats))


def _predict_member_presets(
    member_model: Any,
    *,
    song_key: str,
    preset_specs: collections.abc.Sequence[tuple[str, int, np.ndarray, np.ndarray]],
    member_mert: np.ndarray,
    member_transient: np.ndarray | None,
    member_beat_act: np.ndarray | None = None,
    max_beats: int | None,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    out_hold_probs: Any,
    scale: float,
    s1_shift_tta: bool,
    s1_bar_phase_tta: bool,
    blend_w: float,
    hmm_alpha: float,
    beat_hmm_params: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    use_pack_batch_for_module: bool,
    card_w: float = 0.0,
    want_subslot_flag: bool = True,
    want_card_flag: bool = False,
    want_trans_flag: bool = False,
    run_member_hmm: bool = True,
    run_member_vocab_blend: bool = True,
    out_hmm_aux: dict[str, list[np.ndarray]] | None = None,
    shared_inputs_cache: (
        dict[
            tuple[Any, ...],
            tuple[dict[str, torch.Tensor], torch.Tensor, tuple[Any, ...]],
        ]
        | None
    ) = None,
) -> tuple[
    list[np.ndarray],
    list[np.ndarray] | None,
    list[np.ndarray] | None,
    list[np.ndarray] | None,
]:
    """Run Stage-1 onset/hold/subslot prediction for one model across presets & TTA."""
    n_beats = int(member_mert.shape[0])
    n_presets = len(preset_specs)
    effective_max_beats = int(
        max_beats
        if max_beats is not None
        else getattr(member_model, "max_beats", itgpt_constants.MAX_BEATS)
    )
    target_len = min(n_beats, effective_max_beats)
    want_hold = (
        out_hold_probs is not None
        and isinstance(member_model, torch.nn.Module)
        and onset_models.onset_model_supports_hold_probs(member_model)
    )
    want_subslot = (
        want_subslot_flag
        and scale > 0.0
        and isinstance(member_model, torch.nn.Module)
        and onset_models.onset_model_supports_subslot_offset(member_model)
    )
    want_card = (
        want_card_flag
        and card_w > 0.0
        and isinstance(member_model, torch.nn.Module)
        and onset_models.onset_model_supports_beat_card(member_model)
    )
    unwrapped_member = getattr(member_model, "_orig_mod", member_model)
    want_trans = (
        want_trans_flag
        and isinstance(member_model, torch.nn.Module)
        and bool(getattr(unwrapped_member, "beat_transition_head", False))
    )
    aux_out: dict[str, list[np.ndarray]] | None = (
        {} if (want_subslot or want_card or want_trans) else None
    )
    phases: tuple[int, ...] = (0, 1, 2, 3) if s1_bar_phase_tta else (0,)
    deltas: tuple[int, ...] = (-1, 0, 1) if s1_shift_tta else (0,)
    slot_shift, tr_shift = (
        _shift_tta_steps(member_mert, member_transient) if s1_shift_tta else (0, 1)
    )
    act_shift = (
        _intra_beat_shift_scale(member_beat_act, int(member_mert.shape[1]))
        if s1_shift_tta
        else 1
    )
    charts = _build_tta_charts(
        song_key=song_key,
        preset_specs=preset_specs,
        member_mert=member_mert,
        member_transient=member_transient,
        member_beat_act=member_beat_act,
        phases=phases,
        deltas=deltas,
        tr_shift=tr_shift,
        act_shift=act_shift,
    )
    need_batched = bool(
        s1_shift_tta
        or s1_bar_phase_tta
        or want_hold
        or want_subslot
        or want_card
        or want_trans
        or blend_w > 0.0
        or hmm_alpha > 0.0
        or (use_pack_batch_for_module and isinstance(member_model, torch.nn.Module))
    )
    if not need_batched:
        return (
            [
                itgpt_eval.predict_chart_slots(
                    member_model,
                    sc,
                    max_beats=effective_max_beats,
                    device=device,
                )
                for sc in charts
            ],
            None,
            None,
            None,
        )

    predict_kw: dict[str, Any] = {
        "max_beats": effective_max_beats,
        "device": device,
        "batch_size": _resolve_pack_inference_batch_size(
            len(charts), target_len, device
        ),
        "include_hold_probs": want_hold,
        "out_aux": aux_out,
    }
    if shared_inputs_cache is not None:
        predict_kw["shared_inputs_cache"] = shared_inputs_cache
    if amp_dtype is not None:
        predict_kw["amp_dtype"] = amp_dtype
    if blend_w > 0.0 and run_member_vocab_blend:
        predict_kw["beat_vocab_blend_weight"] = blend_w
    if hmm_alpha > 0.0 and run_member_hmm:
        predict_kw["beat_hmm_alpha"] = hmm_alpha
        resolved_hmm_params = (
            beat_hmm_params
            if beat_hmm_params is not None
            else getattr(unwrapped_member, "beat_hmm_params", None)
        )
        if resolved_hmm_params is not None:
            predict_kw["beat_hmm_params"] = resolved_hmm_params
        if card_w > 0.0:
            predict_kw["beat_card_weight"] = card_w

    probs_batch, hs_batch, he_batch = itgpt_eval.predict_charts_slots_and_holds(
        member_model,
        charts,
        **predict_kw,
    )
    if out_hmm_aux is not None and aux_out is not None:
        if want_card and "beat_card_logits" in aux_out:
            reduced_card = _reduce_tta_outputs(
                aux_out["beat_card_logits"],
                n_presets=n_presets,
                phases=phases,
                deltas=deltas,
                slot_shift=slot_shift,
                target_len=target_len,
                shift_slots=False,
            )
            if reduced_card is not None:
                out_hmm_aux["beat_card_logits"] = reduced_card
        if want_trans and "beat_transition_probs" in aux_out:
            reduced_trans = _reduce_tta_outputs(
                aux_out["beat_transition_probs"],
                n_presets=n_presets,
                phases=phases,
                deltas=deltas,
                slot_shift=slot_shift,
                target_len=target_len,
                shift_slots=False,
            )
            if reduced_trans is not None:
                out_hmm_aux["beat_transition_probs"] = reduced_trans
    off_batch = (
        aux_out.get("subslot_offset")
        if (aux_out is not None and want_subslot)
        else None
    )
    return (
        _reduce_tta_outputs(
            probs_batch,
            n_presets=n_presets,
            phases=phases,
            deltas=deltas,
            slot_shift=slot_shift,
            target_len=target_len,
        )
        or [],
        _reduce_tta_outputs(
            hs_batch,
            n_presets=n_presets,
            phases=phases,
            deltas=deltas,
            slot_shift=slot_shift,
            target_len=target_len,
        ),
        _reduce_tta_outputs(
            he_batch,
            n_presets=n_presets,
            phases=phases,
            deltas=deltas,
            slot_shift=slot_shift,
            target_len=target_len,
        ),
        _reduce_tta_outputs(
            off_batch,
            n_presets=n_presets,
            phases=phases,
            deltas=deltas,
            slot_shift=slot_shift,
            target_len=target_len,
        ),
    )


def _resolve_member_beat_mert(
    member: Any,
    *,
    default_mert_cache_suffix: str,
    aligned_by_suffix_nf: collections.abc.Mapping[tuple[str, int], np.ndarray],
    aligned_by_nf: collections.abc.Mapping[int, np.ndarray],
    fallback_beat_mert: np.ndarray,
    member_nf: int,
) -> np.ndarray:
    """Look up precomputed beat-aligned features by composite SSL key and frame count."""
    cache_key = onset_models.resolve_member_ssl_cache_key(
        member, default_mert_cache_suffix
    )
    return aligned_by_suffix_nf.get(
        (cache_key, member_nf),
        aligned_by_nf.get(member_nf, fallback_beat_mert),
    )


def _resolve_ensemble_member_weights(
    itgpt_model: onset_models.OnsetEnsembleModelWrapper,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Validate and return ``(weights, hold_weights)`` for an onset ensemble."""
    n_models = len(itgpt_model.models)
    if n_models == 0 or n_models != len(itgpt_model.weights):
        raise ValueError(
            "OnsetEnsembleModelWrapper must have matching non-empty models and weights"
        )
    hold_weights = itgpt_model.hold_weights
    if hold_weights is None:
        return itgpt_model.weights, itgpt_model.weights
    if len(hold_weights) != n_models:
        raise ValueError(
            "OnsetEnsembleModelWrapper must have matching models and hold_weights"
        )
    return itgpt_model.weights, tuple(float(w) for w in hold_weights)


def _hold_end_pool_member_flags(
    models: collections.abc.Sequence[Any],
    hold_weights: collections.abc.Sequence[float],
) -> tuple[bool, ...]:
    """Return per-member flags selecting which members pool ``hold_end_probs``.

    Eligible members have ``hold_weight > 0`` and
    ``hold_event_end_active_loss_weight > 0``. When any eligible member also has
    ``hold_event_end_active_neg_weight > 1.0`` (balanced negatives), only those
    members pool; otherwise all eligible members pool (backward compatible).
    """
    eligible = tuple(
        float(hw) > 0.0
        and onset_models.resolve_member_hold_end_active_loss_weight(m) > 0.0
        for m, hw in zip(models, hold_weights, strict=True)
    )
    balanced = tuple(
        ok and onset_models.resolve_member_hold_end_active_neg_weight(m) > 1.0
        for m, ok in zip(models, eligible, strict=True)
    )
    return balanced if any(balanced) else eligible


def _subslot_offset_pool_member_flags(
    models: collections.abc.Sequence[Any],
    weights: collections.abc.Sequence[float],
) -> tuple[bool, ...]:
    """Return per-member flags selecting which members pool ``subslot_offset``.

    Eligible members have ``weight > 0`` and expose ``offset_head``. When any
    eligible member was trained with ``subslot_offset_loss_weight > 0.0``, only
    those trained members pool; otherwise all eligible members pool for
    backward compatibility with legacy synthetic tests lacking metadata.
    """
    eligible = tuple(
        float(w) > 0.0 and onset_models.onset_model_supports_subslot_offset(m)
        for m, w in zip(models, weights, strict=True)
    )
    trained = tuple(
        ok and onset_models.resolve_member_subslot_offset_loss_weight(m) > 0.0
        for m, ok in zip(models, eligible, strict=True)
    )
    return trained if any(trained) else eligible


def _vocab_blend_member_flags(
    models: collections.abc.Sequence[Any],
    weights: collections.abc.Sequence[float],
) -> tuple[bool, ...]:
    """Return per-member flags enabling beat-vocab blending only on vocab-capable members."""
    capable = tuple(
        float(w) > 0.0
        and isinstance(
            getattr(getattr(m, "_orig_mod", m), "beat_vocab_patterns", None),
            torch.Tensor,
        )
        and callable(getattr(getattr(m, "_orig_mod", m), "forward_with_aux", None))
        for m, w in zip(models, weights, strict=True)
    )
    if any(capable):
        return capable
    return tuple(True for _ in models)


def _resolve_ensemble_hmm_params(
    models: collections.abc.Sequence[Any],
    explicit_params: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Return ``explicit_params`` or the first member ``beat_hmm_params``."""
    if explicit_params is not None:
        return explicit_params
    for member in models:
        unwrapped = getattr(member, "_orig_mod", member)
        params = getattr(unwrapped, "beat_hmm_params", None)
        if params is not None:
            return params
    return None


def _prepare_member_inputs(
    member: Any,
    *,
    default_mert_cache_suffix: str,
    aligned_by_suffix_nf: collections.abc.Mapping[tuple[str, int], np.ndarray],
    aligned_by_nf: collections.abc.Mapping[int, np.ndarray],
    fallback_beat_mert: np.ndarray,
    beat_transient: np.ndarray | None,
    beat_transient_56: np.ndarray | None = None,
    aligned_act_by_nf: collections.abc.Mapping[int, np.ndarray],
    fallback_beat_act: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Resolve per-member SSL, transient, and Beat This! activation inputs."""
    member_nf = int(
        getattr(member, "n_frames_per_beat", int(fallback_beat_mert.shape[1]))
    )
    member_mert = _resolve_member_beat_mert(
        member,
        default_mert_cache_suffix=default_mert_cache_suffix,
        aligned_by_suffix_nf=aligned_by_suffix_nf,
        aligned_by_nf=aligned_by_nf,
        fallback_beat_mert=fallback_beat_mert,
        member_nf=member_nf,
    )
    if onset_models.single_needs_stems48_transient(member):
        member_transient = beat_transient_56
    elif onset_models.single_needs_spectral48_transient(member):
        member_transient = beat_transient
    else:
        member_transient = None
    member_beat_act = (
        aligned_act_by_nf.get(member_nf, fallback_beat_act)
        if onset_models.single_needs_beat_this_activations(member)
        else None
    )
    return member_mert, member_transient, member_beat_act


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
) -> np.ndarray:
    """Suppress weaker active slots in intra-beat ``gap=4`` pairs below ``prob_cap``."""
    cap = float(prob_cap)
    if cap <= 0.0 or active_mask.ndim != 2 or active_mask.size == 0:
        return active_mask
    out = active_mask.copy()
    coords = np.argwhere(out)
    if coords.shape[0] < 2:
        return out
    prob_arr = np.asarray(probs, dtype=np.float64)
    order = np.argsort(-prob_arr[coords[:, 0], coords[:, 1]], kind="mergesort")
    n_slots = int(out.shape[1])
    for idx in order:
        b_i = int(coords[idx, 0])
        s_i = int(coords[idx, 1])
        if not out[b_i, s_i]:
            continue
        p_curr = float(prob_arr[b_i, s_i])
        for nbr_s in (s_i - 4, s_i + 4):
            if 0 <= nbr_s < n_slots and out[b_i, nbr_s]:
                p_nbr = float(prob_arr[b_i, nbr_s])
                if p_nbr <= p_curr and p_nbr < cap:
                    out[b_i, nbr_s] = False
    return out


def _decode_probs_with_fallback(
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
) -> np.ndarray:
    """Decode slot probabilities to timestamps with optional clamping, NMS, and top-k."""
    work_probs = (
        _clamp_probs_density_band(
            probs,
            threshold=threshold,
            allowed_slots=allowed_slots,
            min_time_sec=min_time_sec,
            grid=grid,
            target_n_steps=target_n_steps,
            band=s1_density_clamp_band,
            max_shift=s1_density_clamp_max_shift,
        )
        if s1_density_clamp_band > 0.0
        else probs
    )
    decode_probs = work_probs
    if s1_gap4_nms_prob_cap > 0.0 and work_probs.ndim == 2 and work_probs.size > 0:
        valid_mask = _build_valid_slot_mask(
            (int(work_probs.shape[0]), int(work_probs.shape[1])),
            allowed_slots=allowed_slots,
            min_time_sec=None,
            grid=grid,
        )
        active_mask = (
            np.asarray(work_probs, dtype=np.float64) >= float(threshold)
        ) & valid_mask
        if np.any(active_mask):
            nms_mask = _apply_gap4_nms(active_mask, work_probs, s1_gap4_nms_prob_cap)
            decode_probs = np.where(
                nms_mask, np.asarray(work_probs, dtype=np.float64), -1.0
            )

    onset_times = onset_models.decode_itgpt_slots_to_times(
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
            top_grid = _apply_gap4_nms(
                top_grid >= 0.5, work_probs, s1_gap4_nms_prob_cap
            ).astype(np.float32)
        onset_times = onset_models.decode_itgpt_slots_to_times(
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


def predict_itgpt_onsets_for_mert(
    song_key: str,
    beat_mert: np.ndarray,
    grid: beat_grid_mod.BeatGrid,
    itgpt_model: Any,
    *,
    difficulty: str,
    target_density: float,
    meter: int,
    threshold: float,
    max_beats: int | None,
    device: torch.device,
    fallback_top_k: bool = False,
    allowed_slots: collections.abc.Collection[int]
    | None = onset_models.SLOTS_16TH_24TH,
    align_downbeat: bool = True,
    beat_transient: np.ndarray | None = None,
    beat_transient_56: np.ndarray | None = None,
    beat_act: np.ndarray | None = None,
    beat_act_by_n_frames: collections.abc.Mapping[int, np.ndarray] | None = None,
    beat_mert_by_n_frames: dict[int, np.ndarray] | None = None,
    beat_mert_by_suffix_n_frames: (
        collections.abc.Mapping[tuple[str, int], np.ndarray] | None
    ) = None,
    default_mert_cache_suffix: str = beat_grid_mod.DEFAULT_MERT_CACHE_SUFFIX,
    out_hold_probs: dict[str, np.ndarray] | None = None,
    out_hold_end_probs: dict[str, np.ndarray] | None = None,
    out_slot_probs: dict[str, np.ndarray] | None = None,
    s1_shift_tta: bool = False,
    subslot_offset_scale: float = 0.0,
    s1_bar_phase_tta: bool = False,
    s1_beat_vocab_blend_weight: float = 0.0,
    s1_beat_hmm_alpha: float = 0.0,
    beat_hmm_params: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    s1_beat_card_weight: float = 0.0,
    s1_density_clamp_band: float = 0.0,
    s1_density_clamp_max_shift: float = 0.8,
    s1_gap4_nms_prob_cap: float = 0.0,
    s1_quiet_rel_db: float | None = None,
    s1_quiet_window_sec: float = 0.25,
    rms_env: tuple[np.ndarray, np.ndarray, float] | None = None,
    s1_riff_boost: float = 0.0,
    s1_vocal_boost: float = 0.0,
    beat_stems48: np.ndarray | None = None,
) -> np.ndarray:
    """Run ITGPT slot prediction and timestamp decoding on precomputed beat MERT.

    Args:
        song_key: Identifier for the synthetic chart metadata.
        beat_mert: Beat-aligned MERT features of shape ``(n_beats, frames, dim)``.
        grid: Estimated or regularized beat grid for the song.
        itgpt_model: Loaded ITGPT placement model or
            :class:`OnsetEnsembleModelWrapper`.
        difficulty: Chart difficulty label (for metadata only).
        target_density: Desired average steps per beat for density conditioning.
        meter: StepMania integer difficulty rating for metadata conditioning.
        threshold: Sigmoid probability threshold for slot activation.
        max_beats: Optional cap on beats passed to the model.
        device: Torch device for inference.
        fallback_top_k: If True and threshold yields zero onsets, fall back to top-k.
        allowed_slots: Optional subset of 48-slot indices permitted during decoding.
        align_downbeat: If True, align beat 0 to ``grid.downbeat_times[0]`` before
            ITGPT bar/phrase chunking.
        beat_transient: Optional beat-synced 48-slot spectral transient features
            of shape ``(n_beats, 48, 32)``.
        beat_mert_by_n_frames: Optional mapping from ``n_frames_per_beat`` to
            precomputed beat-aligned MERT arrays when ensembling heterogeneous models.
        beat_mert_by_suffix_n_frames: Optional mapping from
            ``(mert_cache_suffix, n_frames_per_beat)`` to precomputed beat-aligned
            feature arrays for cross-backbone ensembles.
        default_mert_cache_suffix: Fallback suffix when an ensemble member does
            not declare ``mert_cache_suffix``.
        out_hold_probs: Optional mutable dict populated with ``"hold_start_probs"``
            and (when calibrated ``hold_event_end_active_loss_weight > 0`` members
            exist) ``"hold_end_probs"``.
        out_slot_probs: Optional mutable dict populated with ``"slot_probs"``.
        s1_shift_tta: If True, batch edge-clamped ``-1 / 0 / +1`` intra-beat
            frame shifts into one model call, unshift probabilities, and blend
            ``0.25 * p_{-1} + 0.50 * p_0 + 0.25 * p_{+1}``.
        subslot_offset_scale: Optional scale applied to bounded ``[-0.5, +0.5]``
            model ``subslot_offset`` predictions during timestamp decoding
            (``0.0`` disables and preserves exact baseline).
        s1_bar_phase_tta: If True, batch all 4 ``%4`` beat-axis bar phases
            ``k in (0, 1, 2, 3)`` via ``left_pad = base_pad + k``, slice
            ``[k : k + n_beats]``, and average probabilities, hold-start probs,
            and subslot offsets across phases.
        s1_beat_vocab_blend_weight: Optional decode-time beat-vocab log-odds
            blend weight forwarded to ``predict_charts_slots_and_holds``.
        s1_beat_hmm_alpha: Optional Soft Forward-Backward HMM blend weight in
            ``[0, 1]`` forwarded to ``predict_charts_slots_and_holds``.
        beat_hmm_params: Optional ``(vocab_patterns, log_uni, log_trans)``
            tuple required by ``predict_charts_slots_and_holds`` when
            ``s1_beat_hmm_alpha > 0``.
        s1_beat_card_weight: Non-negative log-emission weight on
            ``log_softmax(beat_card_logits)`` inside Stage-1 HMM decoding
            (``0.0`` disables and preserves exact baseline).
        s1_density_clamp_band: Optional relative density-band half-width
            ``>= 0.0`` for bounded Stage-1 logit-shift clamping (``0.0`` disables).
        s1_density_clamp_max_shift: Maximum absolute additive logit shift
            ``>= 0.0`` applied during density-band bisection (default ``0.8``).
        s1_gap4_nms_prob_cap: Optional probability cap in ``[0.0, 1.0]`` for
            suppressing the weaker slot in intra-beat ``gap=4`` active pairs
            (``0.0`` disables).
        s1_quiet_rel_db: Optional relative quiet-gap acoustic gate threshold in
            dB below track 95th-percentile RMS (``None`` disables).
        s1_quiet_window_sec: Half-width in seconds of the local RMS window
            when ``s1_quiet_rel_db`` is enabled (default ``0.25``).
        rms_env: Optional precomputed ``(rms, t_rms, ref_rms)`` tuple used to
            apply ``s1_quiet_rel_db`` directly when calling without audio.

    Returns:
        Sorted 1-D float64 array of predicted onset timestamps in seconds.
    """
    scale = onset_models.validate_subslot_offset_scale(subslot_offset_scale)
    blend_w, hmm_alpha = _validate_s1_blend_and_hmm(
        s1_beat_vocab_blend_weight, s1_beat_hmm_alpha
    )
    card_w = validate_s1_beat_card_weight(s1_beat_card_weight)
    clamp_band, clamp_max_shift, gap4_nms_cap = validate_s1_density_clamp_and_nms(
        s1_density_clamp_band,
        s1_density_clamp_max_shift,
        s1_gap4_nms_prob_cap,
    )
    quiet_rel_db, quiet_win = validate_s1_quiet_gate(
        s1_quiet_rel_db, s1_quiet_window_sec
    )
    riff_boost_strength = riff_boost.validate_s1_riff_boost(s1_riff_boost)
    vocal_boost_strength = vocal_boost.validate_s1_vocal_boost(s1_vocal_boost)
    resolved_hmm_params = (
        hmm_params.resolve_stage1_beat_hmm_params(
            itgpt_model,
            s1_beat_hmm_alpha=hmm_alpha,
            explicit_params=beat_hmm_params,
        )
        if hmm_alpha > 0.0
        else beat_hmm_params
    )
    orig_n_beats = int(beat_mert.shape[0])
    min_time_sec: float | None = None
    aligned_by_nf: dict[int, np.ndarray] = (
        dict(beat_mert_by_n_frames) if beat_mert_by_n_frames is not None else {}
    )
    aligned_by_suffix_nf: dict[tuple[str, int], np.ndarray] = (
        dict(beat_mert_by_suffix_n_frames)
        if beat_mert_by_suffix_n_frames is not None
        else {}
    )
    aligned_act_by_nf: dict[int, np.ndarray] = (
        dict(beat_act_by_n_frames) if beat_act_by_n_frames is not None else {}
    )
    if align_downbeat:
        trim_start, left_pad, grid, min_time_sec = compute_downbeat_phase_adjustment(
            orig_n_beats, grid
        )
        beat_mert = apply_beat_trim_or_pad(
            beat_mert, trim_start=trim_start, left_pad=left_pad
        )
        if aligned_by_nf:
            aligned_by_nf = {
                nf: apply_beat_trim_or_pad(
                    arr, trim_start=trim_start, left_pad=left_pad
                )
                for nf, arr in aligned_by_nf.items()
            }
        if aligned_by_suffix_nf:
            aligned_by_suffix_nf = {
                key: apply_beat_trim_or_pad(
                    arr, trim_start=trim_start, left_pad=left_pad
                )
                for key, arr in aligned_by_suffix_nf.items()
            }
        if beat_transient is not None:
            beat_transient = apply_beat_trim_or_pad(
                beat_transient, trim_start=trim_start, left_pad=left_pad
            )
        if beat_transient_56 is not None:
            beat_transient_56 = apply_beat_trim_or_pad(
                beat_transient_56, trim_start=trim_start, left_pad=left_pad
            )
        if beat_stems48 is not None:
            beat_stems48 = apply_beat_trim_or_pad(
                beat_stems48, trim_start=trim_start, left_pad=left_pad
            )
        if beat_act is not None:
            beat_act = apply_beat_trim_or_pad(
                beat_act, trim_start=trim_start, left_pad=left_pad
            )
        if aligned_act_by_nf:
            aligned_act_by_nf = {
                nf: apply_beat_trim_or_pad(
                    arr, trim_start=trim_start, left_pad=left_pad
                )
                for nf, arr in aligned_act_by_nf.items()
            }
    n_beats = int(beat_mert.shape[0])
    stream = np.zeros((n_beats, 2), dtype=np.float32)
    stream[:, 0] = float(meter)
    stream[:, 1] = grid.per_beat_bpm()[:n_beats]

    # Populate dummy_slots with the exact target total step count so
    # density-conditioned ITGPT models receive mean(steps_per_beat) == target_density.
    dummy_slots = np.zeros((n_beats, itgpt_constants.N_SLOTS), dtype=np.float32)
    target_n_steps = max(
        1, int(round(float(target_density) * float(min(orig_n_beats, n_beats))))
    )
    flat_slots = dummy_slots.reshape(-1)
    flat_slots[: min(target_n_steps, flat_slots.size)] = 1.0

    riff_probe = (
        riff_boost.resolve_riff_probe_density_and_meter(target_density, meter)
        if riff_boost_strength > 0.0
        else None
    )
    preset_specs: list[tuple[str, int, np.ndarray, np.ndarray]] = [
        (difficulty, int(meter), stream, dummy_slots)
    ]
    if riff_probe is not None:
        hi_density, hi_meter = riff_probe
        hi_stream = stream.copy()
        hi_stream[:, 0] = float(hi_meter)
        hi_slots = np.zeros((n_beats, itgpt_constants.N_SLOTS), dtype=np.float32)
        hi_steps = max(1, int(round(hi_density * float(min(orig_n_beats, n_beats)))))
        hi_slots.reshape(-1)[: min(hi_steps, hi_slots.size)] = 1.0
        preset_specs.append((f"{difficulty}__riff", hi_meter, hi_stream, hi_slots))

    hold_sentinel = out_hold_probs if out_hold_probs is not None else out_hold_end_probs

    def _predict_single_member(
        member_model: Any,
        member_mert: np.ndarray,
        member_transient: np.ndarray | None,
        member_beat_act: np.ndarray | None = None,
        *,
        want_hold_flag: bool = True,
        want_subslot_flag: bool = True,
        want_card_flag: bool = False,
        want_trans_flag: bool = False,
        run_member_hmm: bool = True,
        run_member_vocab_blend: bool = True,
        out_hmm_aux: dict[str, list[np.ndarray]] | None = None,
    ) -> tuple[
        list[np.ndarray],
        np.ndarray | None,
        np.ndarray | None,
        np.ndarray | None,
    ]:
        probs_list, hs_list, he_list, off_list = _predict_member_presets(
            member_model,
            song_key=song_key,
            preset_specs=preset_specs,
            member_mert=member_mert,
            member_transient=member_transient,
            member_beat_act=member_beat_act,
            max_beats=max_beats,
            device=device,
            amp_dtype=None,
            out_hold_probs=(hold_sentinel if want_hold_flag else None),
            scale=scale,
            s1_shift_tta=s1_shift_tta,
            s1_bar_phase_tta=s1_bar_phase_tta,
            blend_w=blend_w,
            hmm_alpha=hmm_alpha,
            beat_hmm_params=resolved_hmm_params,
            use_pack_batch_for_module=False,
            card_w=card_w,
            want_subslot_flag=want_subslot_flag,
            want_card_flag=want_card_flag,
            want_trans_flag=want_trans_flag,
            run_member_hmm=run_member_hmm,
            run_member_vocab_blend=run_member_vocab_blend,
            out_hmm_aux=out_hmm_aux,
        )
        return (
            probs_list,
            (hs_list[0] if hs_list is not None else None),
            (he_list[0] if he_list is not None else None),
            (off_list[0] if off_list is not None else None),
        )

    hs_grid: np.ndarray | None = None
    he_grid: np.ndarray | None = None
    offset_grid: np.ndarray | None = None
    if isinstance(itgpt_model, onset_models.OnsetEnsembleModelWrapper):
        ens_weights, ens_hold_weights = _resolve_ensemble_member_weights(itgpt_model)
        probs_acc_list: list[np.ndarray] | None = None
        hs_acc: np.ndarray | None = None
        hs_weight_sum = 0.0
        he_acc: np.ndarray | None = None
        he_weight_sum = 0.0
        offset_acc: np.ndarray | None = None
        offset_weight_sum = 0.0
        card_acc_list: list[np.ndarray] | None = None
        card_weight_sum = 0.0
        trans_acc_list: list[np.ndarray] | None = None
        trans_weight_sum = 0.0
        he_pool_flags = _hold_end_pool_member_flags(
            itgpt_model.models, ens_hold_weights
        )
        off_pool_flags = _subslot_offset_pool_member_flags(
            itgpt_model.models, ens_weights
        )
        vocab_pool_flags = _vocab_blend_member_flags(itgpt_model.models, ens_weights)
        ens_hmm_params = (
            _resolve_ensemble_hmm_params(itgpt_model.models, resolved_hmm_params)
            if hmm_alpha > 0.0
            else None
        )
        defer_hmm_to_ensemble = bool(hmm_alpha > 0.0 and ens_hmm_params is not None)
        for member, weight, hold_weight, he_pool_ok, off_pool_ok, vocab_ok in zip(
            itgpt_model.models,
            ens_weights,
            ens_hold_weights,
            he_pool_flags,
            off_pool_flags,
            vocab_pool_flags,
            strict=True,
        ):
            w_slot = float(weight)
            w_hold = float(hold_weight)
            need_hs = out_hold_probs is not None and w_hold > 0.0
            need_he = (
                (out_hold_probs is not None or out_hold_end_probs is not None)
                and w_hold > 0.0
                and he_pool_ok
            )
            need_hold = need_hs or need_he
            if w_slot <= 0.0 and not need_hold:
                continue
            member_mert, member_transient, member_beat_act = _prepare_member_inputs(
                member,
                default_mert_cache_suffix=default_mert_cache_suffix,
                aligned_by_suffix_nf=aligned_by_suffix_nf,
                aligned_by_nf=aligned_by_nf,
                fallback_beat_mert=beat_mert,
                beat_transient=beat_transient,
                beat_transient_56=beat_transient_56,
                aligned_act_by_nf=aligned_act_by_nf,
                fallback_beat_act=beat_act,
            )
            member_hmm_aux: dict[str, list[np.ndarray]] | None = (
                {} if defer_hmm_to_ensemble and w_slot > 0.0 else None
            )
            raw_probs_list, raw_hs, raw_he, raw_off = _predict_single_member(
                member,
                member_mert,
                member_transient,
                member_beat_act,
                want_hold_flag=need_hold,
                want_subslot_flag=off_pool_ok,
                want_card_flag=(
                    defer_hmm_to_ensemble and card_w > 0.0 and w_slot > 0.0
                ),
                want_trans_flag=(defer_hmm_to_ensemble and w_slot > 0.0),
                run_member_hmm=(not defer_hmm_to_ensemble),
                run_member_vocab_blend=vocab_ok,
                out_hmm_aux=member_hmm_aux,
            )
            if w_slot > 0.0:
                if probs_acc_list is None:
                    probs_acc_list = [
                        w_slot * np.asarray(mp, dtype=np.float64)
                        for mp in raw_probs_list
                    ]
                else:
                    for idx, mp in enumerate(raw_probs_list):
                        probs_acc_list[idx] += w_slot * np.asarray(mp, dtype=np.float64)
                if member_hmm_aux is not None:
                    card_list = member_hmm_aux.get("beat_card_logits")
                    if card_list:
                        if card_acc_list is None:
                            card_acc_list = [
                                w_slot * np.asarray(mc, dtype=np.float64)
                                for mc in card_list
                            ]
                        else:
                            for idx, mc in enumerate(card_list):
                                card_acc_list[idx] += w_slot * np.asarray(
                                    mc, dtype=np.float64
                                )
                        card_weight_sum += w_slot
                    trans_list = member_hmm_aux.get("beat_transition_probs")
                    if trans_list:
                        if trans_acc_list is None:
                            trans_acc_list = [
                                w_slot * np.asarray(mt, dtype=np.float64)
                                for mt in trans_list
                            ]
                        else:
                            for idx, mt in enumerate(trans_list):
                                trans_acc_list[idx] += w_slot * np.asarray(
                                    mt, dtype=np.float64
                                )
                        trans_weight_sum += w_slot
            if raw_hs is not None and need_hs:
                member_hs = np.asarray(raw_hs, dtype=np.float64)
                if hs_acc is None:
                    hs_acc = w_hold * member_hs
                else:
                    hs_acc += w_hold * member_hs
                hs_weight_sum += w_hold
            if raw_he is not None and need_he:
                member_he = np.asarray(raw_he, dtype=np.float64)
                if he_acc is None:
                    he_acc = w_hold * member_he
                else:
                    he_acc += w_hold * member_he
                he_weight_sum += w_hold
            if raw_off is not None and w_slot > 0.0 and off_pool_ok:
                member_off = np.asarray(raw_off, dtype=np.float64)
                if offset_acc is None:
                    offset_acc = w_slot * member_off
                else:
                    offset_acc += w_slot * member_off
                offset_weight_sum += w_slot
        if probs_acc_list is None:
            raise ValueError(
                "OnsetEnsembleModelWrapper must have at least one positive weight"
            )
        probs_per_spec = [acc.astype(np.float32) for acc in probs_acc_list]
        if defer_hmm_to_ensemble and ens_hmm_params is not None:
            audio_nz = (
                np.max(np.abs(beat_mert), axis=tuple(range(1, beat_mert.ndim))) > 0.0
                if n_beats > 0
                else np.empty((0,), dtype=bool)
            )
            probs_per_spec = [
                beat_hmm.blend_prob_array(
                    p_arr,
                    *ens_hmm_params,
                    alpha=hmm_alpha,
                    audio_nonzero=audio_nz,
                    same_pattern_probs=(
                        (trans_acc_list[idx] / trans_weight_sum)
                        if trans_acc_list is not None and trans_weight_sum > 0.0
                        else None
                    ),
                    beat_card_logits=(
                        (card_acc_list[idx] / card_weight_sum)
                        if card_acc_list is not None and card_weight_sum > 0.0
                        else None
                    ),
                    beat_card_weight=card_w,
                )
                for idx, p_arr in enumerate(probs_per_spec)
            ]
        probs = probs_per_spec[0]
        if len(probs_per_spec) > 1 and riff_boost_strength > 0.0:
            probs = riff_boost.apply_riff_boost_to_slot_probs(
                probs, probs_per_spec[1], strength=riff_boost_strength
            )
        if hs_acc is not None and hs_weight_sum > 0.0:
            hs_grid = (hs_acc / hs_weight_sum).astype(np.float32)
        if he_acc is not None and he_weight_sum > 0.0:
            he_grid = (he_acc / he_weight_sum).astype(np.float32)
        if offset_acc is not None and offset_weight_sum > 0.0:
            offset_grid = (offset_acc / offset_weight_sum).astype(np.float32)
    else:
        single_nf = int(
            getattr(itgpt_model, "n_frames_per_beat", int(beat_mert.shape[1]))
        )
        single_beat_act = (
            aligned_act_by_nf.get(single_nf, beat_act)
            if onset_models.single_needs_beat_this_activations(itgpt_model)
            else None
        )
        single_tr = (
            beat_transient_56
            if onset_models.single_needs_stems48_transient(itgpt_model)
            else beat_transient
        )
        raw_probs_list, hs_grid, he_grid, offset_grid = _predict_single_member(
            itgpt_model, beat_mert, single_tr, single_beat_act
        )
        probs = raw_probs_list[0]
        if len(raw_probs_list) > 1 and riff_boost_strength > 0.0:
            probs = riff_boost.apply_riff_boost_to_slot_probs(
                probs, raw_probs_list[1], strength=riff_boost_strength
            )
        if onset_models.resolve_member_hold_end_active_loss_weight(itgpt_model) <= 0.0:
            he_grid = None
    eff_allowed_slots = allowed_slots
    if vocal_boost_strength > 0.0 and beat_stems48 is not None:
        probs, eff_allowed_slots = vocal_boost.apply_vocal_boost_to_slot_probs(
            probs,
            beat_stems48,
            strength=vocal_boost_strength,
            target_density=target_density,
            bpm=float(grid.bpm),
            allowed_slots=eff_allowed_slots,
        )
    onset_times = _decode_probs_with_fallback(
        probs,
        grid,
        threshold=threshold,
        allowed_slots=eff_allowed_slots,
        min_time_sec=min_time_sec,
        fallback_top_k=fallback_top_k,
        target_n_steps=target_n_steps,
        subslot_offsets=offset_grid,
        subslot_offset_scale=scale,
        s1_density_clamp_band=clamp_band,
        s1_density_clamp_max_shift=clamp_max_shift,
        s1_gap4_nms_prob_cap=gap4_nms_cap,
    )
    if quiet_rel_db is not None and rms_env is not None:
        onset_times = onset_envelope.filter_silent_onsets(
            onset_times,
            "",
            rms_env=rms_env,
            half_window_sec=quiet_win,
            min_rel_db=quiet_rel_db,
            min_abs_db=None,
        )
    if out_hold_probs is not None and hs_grid is not None:
        out_hold_probs["hold_start_probs"] = sample_hold_probs_at_times(
            hs_grid, grid, onset_times
        )
    if he_grid is not None and (
        out_hold_probs is not None or out_hold_end_probs is not None
    ):
        he_probs = sample_hold_probs_at_times(he_grid, grid, onset_times)
        if out_hold_probs is not None:
            out_hold_probs["hold_end_probs"] = he_probs
        if out_hold_end_probs is not None:
            out_hold_end_probs["hold_end_probs"] = he_probs.copy()
    if out_slot_probs is not None:
        out_slot_probs["slot_probs"] = sample_hold_probs_at_times(
            probs, grid, onset_times
        )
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


def _apply_silence_and_quiet_gates(
    onset_times: np.ndarray,
    audio_path: str,
    *,
    rms_env: tuple[np.ndarray, np.ndarray, float] | None,
    filter_silence: bool,
    quiet_rel_db: float | None,
    quiet_window_sec: float,
    out_hold_probs: dict[str, np.ndarray] | None = None,
    out_hold_end_probs: dict[str, np.ndarray] | None = None,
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


def predict_itgpt_onsets_from_audio(
    audio_path: str,
    itgpt_model: Any,
    *,
    beat_grid: beat_grid_mod.BeatGrid | None = None,
    beat_tracker: str = beat_grid_mod.TRACKER_AUTO,
    snap_beats: bool = False,
    target_density: float = 2.0,
    meter: int = 10,
    threshold: float = 0.5,
    max_beats: int | None = None,
    mert_layers: tuple[int, ...] = beat_grid_mod.DEFAULT_MERT_LAYERS,
    mert_cache_suffix: str = beat_grid_mod.DEFAULT_MERT_CACHE_SUFFIX,
    use_mert_cache: bool = True,
    device: str | torch.device | None = None,
    allowed_slots: collections.abc.Collection[int]
    | None = onset_models.SLOTS_16TH_24TH,
    filter_silence: bool = True,
    out_hold_probs: dict[str, np.ndarray] | None = None,
    out_hold_end_probs: dict[str, np.ndarray] | None = None,
    out_slot_probs: dict[str, np.ndarray] | None = None,
    s1_shift_tta: bool = False,
    subslot_offset_scale: float = 0.0,
    s1_bar_phase_tta: bool = False,
    s1_beat_vocab_blend_weight: float = 0.0,
    s1_beat_hmm_alpha: float = 0.0,
    beat_hmm_params: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    s1_beat_card_weight: float = 0.0,
    s1_density_clamp_band: float = 0.0,
    s1_density_clamp_max_shift: float = 0.8,
    s1_gap4_nms_prob_cap: float = 0.0,
    s1_quiet_rel_db: float | None = None,
    s1_quiet_window_sec: float = 0.25,
    s1_riff_boost: float = 0.0,
    s1_vocal_boost: float = 0.0,
) -> tuple[np.ndarray, beat_grid_mod.BeatGrid]:
    """Run Beat This! + MERT + ITGPT-MERT onset placement on raw audio.

    Args:
        audio_path: Path to the raw audio file.
        itgpt_model: Trained PyTorch :class:`ItgptPlacementModel`.
        beat_grid: Optional precomputed :class:`BeatGrid` (estimated when None).
        beat_tracker: Beat tracker backend (``"auto"``, ``"beat_this"``, ``"librosa"``).
        snap_beats: Apply song-level onset-strength phase alignment to beats.
        target_density: Desired average steps per beat for density-conditioned
            ITGPT models (e.g. ``0.5`` Beginner, ``1.5`` Medium, ``2.0`` Hard,
            ``3.0`` Challenge).
        meter: Difficulty meter for meter-conditioned ITGPT models.
        threshold: Slot probability cutoff (default ``0.5``).
        max_beats: Maximum beat chunk length (defaults to model's ``max_beats``).
        mert_layers: MERT hidden layers to average when extracting on the fly.
        mert_cache_suffix: Sibling MERT cache suffix checked before extraction.
        use_mert_cache: Cache extracted MERT features by audio SHA-256 hash.
        device: Optional compute device override.
        allowed_slots: Optional valid 48-slot beat subdivisions (defaults to
            :data:`SLOTS_16TH_24TH` to avoid stray 192-row StepMania measures).
        filter_silence: Suppress phantom onsets inside extended digital silence
            at the beginning/end of an audio track.

    Returns:
        Tuple ``(onset_times_sec, beat_grid)``.

    Raises:
        ValueError: If ``target_density <= 0``.
    """
    if target_density <= 0.0:
        raise ValueError(f"target_density must be positive, got {target_density}")
    scale = onset_models.validate_subslot_offset_scale(subslot_offset_scale)
    blend_w, hmm_alpha = _validate_s1_blend_and_hmm(
        s1_beat_vocab_blend_weight, s1_beat_hmm_alpha
    )
    card_w = validate_s1_beat_card_weight(s1_beat_card_weight)
    clamp_band, clamp_max_shift, gap4_nms_cap = validate_s1_density_clamp_and_nms(
        s1_density_clamp_band,
        s1_density_clamp_max_shift,
        s1_gap4_nms_prob_cap,
    )
    quiet_rel_db, quiet_win = validate_s1_quiet_gate(
        s1_quiet_rel_db, s1_quiet_window_sec
    )
    riff_boost_strength = riff_boost.validate_s1_riff_boost(s1_riff_boost)
    vocal_boost_strength = vocal_boost.validate_s1_vocal_boost(s1_vocal_boost)
    resolved_hmm_params = (
        hmm_params.resolve_stage1_beat_hmm_params(
            itgpt_model,
            s1_beat_hmm_alpha=hmm_alpha,
            explicit_params=beat_hmm_params,
        )
        if hmm_alpha > 0.0
        else beat_hmm_params
    )

    target_device = runtime.resolve_device(device)
    grid = (
        beat_grid
        if beat_grid is not None
        else beat_grid_mod.resolve_facade_hook(
            "estimate_beats", regularize.estimate_beats
        )(
            audio_path,
            tracker=beat_tracker,
            device=target_device,
            snap_to_onsets=snap_beats,
        )
    )
    rms_env = (
        onset_envelope.load_audio_rms_envelope(audio_path)
        if (filter_silence or quiet_rel_db is not None)
        else None
    )
    beat_mert, beat_mert_by_nf, beat_mert_by_suffix_nf = (
        onset_models.prepare_beat_ssl_for_onset_model(
            audio_path,
            grid,
            itgpt_model,
            mert_layers=mert_layers,
            mert_cache_suffix=mert_cache_suffix,
            device="cuda" if target_device.type == "cuda" else "cpu",
            use_mert_cache=use_mert_cache,
        )
    )
    beat_transient = onset_models.extract_optional_spectral48(
        audio_path, grid, itgpt_model, device=target_device
    )
    beat_stems48 = onset_models.extract_optional_stems48(
        audio_path, grid, itgpt_model, device=target_device
    )
    if (
        vocal_boost_strength > 0.0
        and beat_stems48 is None
        and pathlib.Path(audio_path).is_file()
    ):
        beat_stems48 = stems48_mod.compute_beat_synced_stems48_features(
            audio_path, grid.beat_times_with_end, device=target_device
        ).astype(np.float32)
    beat_transient_56 = (
        np.concatenate([beat_transient, beat_stems48], axis=-1)
        if beat_transient is not None and beat_stems48 is not None
        else None
    )
    beat_act_by_nf = onset_models.extract_optional_beat_this_act(
        audio_path, grid, itgpt_model, device=target_device
    )

    predict_fn_kw: dict[str, Any] = {
        "difficulty": "generated",
        "target_density": target_density,
        "meter": meter,
        "threshold": threshold,
        "max_beats": max_beats,
        "device": target_device,
        "allowed_slots": allowed_slots,
        "beat_transient": beat_transient,
        "beat_transient_56": beat_transient_56,
        "beat_mert_by_n_frames": beat_mert_by_nf,
        "beat_mert_by_suffix_n_frames": beat_mert_by_suffix_nf,
        "default_mert_cache_suffix": mert_cache_suffix,
    }
    if beat_act_by_nf is not None:
        predict_fn_kw["beat_act_by_n_frames"] = beat_act_by_nf
    if out_hold_probs is not None:
        predict_fn_kw["out_hold_probs"] = out_hold_probs
    if out_hold_end_probs is not None:
        predict_fn_kw["out_hold_end_probs"] = out_hold_end_probs
    if out_slot_probs is not None:
        predict_fn_kw["out_slot_probs"] = out_slot_probs
    if s1_shift_tta:
        predict_fn_kw["s1_shift_tta"] = True
    if scale > 0.0:
        predict_fn_kw["subslot_offset_scale"] = scale
    if s1_bar_phase_tta:
        predict_fn_kw["s1_bar_phase_tta"] = True
    if blend_w > 0.0:
        predict_fn_kw["s1_beat_vocab_blend_weight"] = blend_w
    if hmm_alpha > 0.0:
        predict_fn_kw["s1_beat_hmm_alpha"] = hmm_alpha
        resolved_hmm_params = hmm_params.resolve_stage1_beat_hmm_params(
            itgpt_model,
            s1_beat_hmm_alpha=hmm_alpha,
            explicit_params=beat_hmm_params,
        )
        if resolved_hmm_params is not None:
            predict_fn_kw["beat_hmm_params"] = resolved_hmm_params
    elif beat_hmm_params is not None:
        predict_fn_kw["beat_hmm_params"] = beat_hmm_params
    if card_w > 0.0:
        predict_fn_kw["s1_beat_card_weight"] = card_w
    if clamp_band > 0.0:
        predict_fn_kw["s1_density_clamp_band"] = clamp_band
        predict_fn_kw["s1_density_clamp_max_shift"] = clamp_max_shift
    if gap4_nms_cap > 0.0:
        predict_fn_kw["s1_gap4_nms_prob_cap"] = gap4_nms_cap
    if quiet_rel_db is not None:
        predict_fn_kw["s1_quiet_rel_db"] = quiet_rel_db
        predict_fn_kw["s1_quiet_window_sec"] = quiet_win
    if riff_boost_strength > 0.0:
        predict_fn_kw["s1_riff_boost"] = riff_boost_strength
    if vocal_boost_strength > 0.0 and beat_stems48 is not None:
        predict_fn_kw["s1_vocal_boost"] = vocal_boost_strength
        predict_fn_kw["beat_stems48"] = beat_stems48
    onset_times = beat_grid_mod.resolve_facade_hook(
        "_predict_itgpt_onsets_for_mert", predict_itgpt_onsets_for_mert
    )(
        pathlib.Path(audio_path).stem,
        beat_mert,
        grid,
        itgpt_model,
        **predict_fn_kw,
    )
    onset_times = _apply_silence_and_quiet_gates(
        onset_times,
        audio_path,
        rms_env=rms_env,
        filter_silence=filter_silence,
        quiet_rel_db=quiet_rel_db,
        quiet_window_sec=quiet_win,
        out_hold_probs=out_hold_probs,
        out_hold_end_probs=out_hold_end_probs,
        out_slot_probs=out_slot_probs,
    )
    return onset_times, grid


def predict_itgpt_pack_from_audio(
    audio_path: str,
    itgpt_model: Any,
    *,
    difficulties: collections.abc.Sequence[
        onset_models.DifficultyPreset
    ] = onset_models.DEFAULT_DIFFICULTY_PACK,
    beat_grid: beat_grid_mod.BeatGrid | None = None,
    beat_tracker: str = beat_grid_mod.TRACKER_AUTO,
    snap_beats: bool = False,
    threshold: float = 0.5,
    max_beats: int | None = None,
    mert_layers: tuple[int, ...] = beat_grid_mod.DEFAULT_MERT_LAYERS,
    mert_cache_suffix: str = beat_grid_mod.DEFAULT_MERT_CACHE_SUFFIX,
    use_mert_cache: bool = True,
    device: str | torch.device | None = None,
    filter_silence: bool = True,
    out_hold_probs: dict[str, np.ndarray] | None = None,
    out_hold_end_probs: dict[str, np.ndarray] | None = None,
    out_slot_probs: dict[str, np.ndarray] | None = None,
    query_times_by_difficulty: collections.abc.Mapping[str, np.ndarray] | None = None,
    s1_shift_tta: bool = False,
    subslot_offset_scale: float = 0.0,
    s1_bar_phase_tta: bool = False,
    s1_beat_vocab_blend_weight: float = 0.0,
    s1_beat_hmm_alpha: float = 0.0,
    beat_hmm_params: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    s1_beat_card_weight: float = 0.0,
    s1_density_clamp_band: float = 0.0,
    s1_density_clamp_max_shift: float = 0.8,
    s1_gap4_nms_prob_cap: float = 0.0,
    s1_quiet_rel_db: float | None = None,
    s1_quiet_window_sec: float = 0.25,
    s1_riff_boost: float = 0.0,
    s1_vocal_boost: float = 0.0,
) -> tuple[dict[str, np.ndarray], beat_grid_mod.BeatGrid]:
    """Run Beat This! and MERT once and decode onsets for a full difficulty pack.

    Args:
        audio_path: Path to the raw audio file.
        itgpt_model: Trained PyTorch :class:`ItgptPlacementModel`.
        difficulties: Sequence of :class:`DifficultyPreset` definitions
            (defaults to BPM-adaptive 5-difficulty Beginner–Challenge pack).
        beat_grid: Optional precomputed :class:`BeatGrid` (estimated when None).
        beat_tracker: Beat tracker backend (``"auto"``, ``"beat_this"``, ``"librosa"``).
        snap_beats: Apply song-level onset-strength phase alignment to beats.
        threshold: Slot probability cutoff (default ``0.5``).
        max_beats: Maximum beat chunk length (defaults to model's ``max_beats``).
        mert_layers: MERT hidden layers to average when extracting on the fly.
        mert_cache_suffix: Sibling MERT cache suffix checked before extraction.
        use_mert_cache: Cache extracted MERT features by audio SHA-256 hash.
        device: Optional compute device override.
        filter_silence: Suppress phantom onsets inside extended digital silence
            at the beginning/end of an audio track.

    Returns:
        Tuple ``(onsets_by_difficulty, beat_grid)`` where keys follow the
        ordering of ``difficulties``.

    Raises:
        ValueError: If ``difficulties`` is empty.
    """
    if not difficulties:
        raise ValueError("difficulties must contain at least one DifficultyPreset")
    scale = onset_models.validate_subslot_offset_scale(subslot_offset_scale)
    blend_w, hmm_alpha = _validate_s1_blend_and_hmm(
        s1_beat_vocab_blend_weight, s1_beat_hmm_alpha
    )
    card_w = validate_s1_beat_card_weight(s1_beat_card_weight)
    clamp_band, clamp_max_shift, gap4_nms_cap = validate_s1_density_clamp_and_nms(
        s1_density_clamp_band,
        s1_density_clamp_max_shift,
        s1_gap4_nms_prob_cap,
    )
    quiet_rel_db, quiet_win = validate_s1_quiet_gate(
        s1_quiet_rel_db, s1_quiet_window_sec
    )
    riff_boost_strength = riff_boost.validate_s1_riff_boost(s1_riff_boost)
    vocal_boost_strength = vocal_boost.validate_s1_vocal_boost(s1_vocal_boost)
    resolved_hmm_params = (
        hmm_params.resolve_stage1_beat_hmm_params(
            itgpt_model,
            s1_beat_hmm_alpha=hmm_alpha,
            explicit_params=beat_hmm_params,
        )
        if hmm_alpha > 0.0
        else beat_hmm_params
    )

    target_device = runtime.resolve_device(device)
    s1_amp_dtype = (
        runtime.resolve_amp_dtype("auto", target_device)
        if target_device.type == "cuda"
        else None
    )
    ssl_out_dtype = np.float16 if s1_amp_dtype == torch.float16 else np.float32
    grid = (
        beat_grid
        if beat_grid is not None
        else beat_grid_mod.resolve_facade_hook(
            "estimate_beats", regularize.estimate_beats
        )(
            audio_path,
            tracker=beat_tracker,
            device=target_device,
            snap_to_onsets=snap_beats,
        )
    )
    rms_env: tuple[np.ndarray, np.ndarray, float] | None = None
    if filter_silence or quiet_rel_db is not None:
        phase1_cache = onset_models.get_active_phase1_audio_cache()
        if phase1_cache is not None:
            rms_cache = phase1_cache["rms_env"]
            if str(audio_path) not in rms_cache:
                rms_cache[str(audio_path)] = onset_envelope.load_audio_rms_envelope(
                    audio_path
                )
            rms_env = rms_cache[str(audio_path)]
        else:
            rms_env = onset_envelope.load_audio_rms_envelope(audio_path)
    beat_mert, beat_mert_by_nf, beat_mert_by_suffix_nf = (
        onset_models.prepare_beat_ssl_for_onset_model(
            audio_path,
            grid,
            itgpt_model,
            mert_layers=mert_layers,
            mert_cache_suffix=mert_cache_suffix,
            device="cuda" if target_device.type == "cuda" else "cpu",
            use_mert_cache=use_mert_cache,
            out_dtype=ssl_out_dtype,
        )
    )
    beat_transient = onset_models.extract_optional_spectral48(
        audio_path, grid, itgpt_model, device=target_device
    )
    beat_stems48 = onset_models.extract_optional_stems48(
        audio_path, grid, itgpt_model, device=target_device
    )
    if (
        vocal_boost_strength > 0.0
        and beat_stems48 is None
        and pathlib.Path(audio_path).is_file()
    ):
        beat_stems48 = stems48_mod.compute_beat_synced_stems48_features(
            audio_path, grid.beat_times_with_end, device=target_device
        ).astype(np.float32)
    beat_act_by_nf = onset_models.extract_optional_beat_this_act(
        audio_path, grid, itgpt_model, device=target_device
    )

    song_key = pathlib.Path(audio_path).stem
    orig_n_beats = int(beat_mert.shape[0])
    min_time_sec: float | None = None
    aligned_by_nf = dict(beat_mert_by_nf)
    aligned_by_suffix_nf = dict(beat_mert_by_suffix_nf)
    trim_start, left_pad, adj_grid, min_time_sec = compute_downbeat_phase_adjustment(
        orig_n_beats, grid
    )
    adj_beat_mert = apply_beat_trim_or_pad(
        beat_mert, trim_start=trim_start, left_pad=left_pad
    )
    if aligned_by_nf:
        aligned_by_nf = {
            nf: apply_beat_trim_or_pad(arr, trim_start=trim_start, left_pad=left_pad)
            for nf, arr in aligned_by_nf.items()
        }
    if aligned_by_suffix_nf:
        aligned_by_suffix_nf = {
            key: apply_beat_trim_or_pad(arr, trim_start=trim_start, left_pad=left_pad)
            for key, arr in aligned_by_suffix_nf.items()
        }
    adj_transient = (
        apply_beat_trim_or_pad(beat_transient, trim_start=trim_start, left_pad=left_pad)
        if beat_transient is not None
        else None
    )
    adj_stems48 = (
        apply_beat_trim_or_pad(beat_stems48, trim_start=trim_start, left_pad=left_pad)
        if beat_stems48 is not None
        else None
    )
    adj_transient_56 = (
        np.concatenate([adj_transient, adj_stems48], axis=-1)
        if adj_transient is not None and adj_stems48 is not None
        else None
    )
    aligned_act_by_nf = (
        {
            nf: apply_beat_trim_or_pad(arr, trim_start=trim_start, left_pad=left_pad)
            for nf, arr in beat_act_by_nf.items()
        }
        if beat_act_by_nf is not None
        else {}
    )

    n_beats = int(adj_beat_mert.shape[0])
    per_beat_bpm = adj_grid.per_beat_bpm()[:n_beats]
    streams: list[np.ndarray] = []
    dummy_slots_list: list[np.ndarray] = []
    target_n_steps_list: list[int] = []
    for preset in difficulties:
        eff_density = preset.resolve_target_density(adj_grid.bpm)
        stream = np.zeros((n_beats, 2), dtype=np.float32)
        stream[:, 0] = float(preset.meter)
        stream[:, 1] = per_beat_bpm
        streams.append(stream)
        dummy_slots = np.zeros((n_beats, itgpt_constants.N_SLOTS), dtype=np.float32)
        target_n_steps = max(
            1, int(round(float(eff_density) * float(min(orig_n_beats, n_beats))))
        )
        target_n_steps_list.append(target_n_steps)
        flat_slots = dummy_slots.reshape(-1)
        flat_slots[: min(target_n_steps, flat_slots.size)] = 1.0
        dummy_slots_list.append(dummy_slots)

    pack_preset_specs = [
        (preset.name, int(preset.meter), streams[p_idx], dummy_slots_list[p_idx])
        for p_idx, preset in enumerate(difficulties)
    ]
    extra_riff_idx: dict[int, int] = {}
    if riff_boost_strength > 0.0:
        for p_idx, preset in enumerate(difficulties):
            eff_density = preset.resolve_target_density(adj_grid.bpm)
            probe = riff_boost.resolve_riff_probe_density_and_meter(
                eff_density, preset.meter
            )
            if probe is None:
                continue
            hi_density, hi_meter = probe
            hi_stream = streams[p_idx].copy()
            hi_stream[:, 0] = float(hi_meter)
            hi_slots = np.zeros((n_beats, itgpt_constants.N_SLOTS), dtype=np.float32)
            hi_steps = max(
                1, int(round(hi_density * float(min(orig_n_beats, n_beats))))
            )
            hi_slots.reshape(-1)[: min(hi_steps, hi_slots.size)] = 1.0
            extra_riff_idx[p_idx] = len(pack_preset_specs)
            pack_preset_specs.append(
                (f"{preset.name}__riff", hi_meter, hi_stream, hi_slots)
            )
    shared_inputs_cache: (
        dict[
            tuple[Any, ...],
            tuple[dict[str, torch.Tensor], torch.Tensor, tuple[Any, ...]],
        ]
        | None
    ) = {} if (not s1_shift_tta and not s1_bar_phase_tta) else None

    def _predict_member_pack(
        member_model: Any,
        member_mert: np.ndarray,
        member_transient: np.ndarray | None,
        member_beat_act: np.ndarray | None = None,
        *,
        want_hold_flag: bool = True,
        want_subslot_flag: bool = True,
        want_card_flag: bool = False,
        want_trans_flag: bool = False,
        run_member_hmm: bool = True,
        run_member_vocab_blend: bool = True,
        out_hmm_aux: dict[str, list[np.ndarray]] | None = None,
    ) -> tuple[
        list[np.ndarray],
        list[np.ndarray] | None,
        list[np.ndarray] | None,
        list[np.ndarray] | None,
    ]:
        hold_sentinel = (
            out_hold_probs if out_hold_probs is not None else out_hold_end_probs
        )
        return _predict_member_presets(
            member_model,
            song_key=song_key,
            preset_specs=pack_preset_specs,
            member_mert=member_mert,
            member_transient=member_transient,
            member_beat_act=member_beat_act,
            max_beats=max_beats,
            device=target_device,
            amp_dtype=s1_amp_dtype,
            out_hold_probs=(hold_sentinel if want_hold_flag else None),
            scale=scale,
            s1_shift_tta=s1_shift_tta,
            s1_bar_phase_tta=s1_bar_phase_tta,
            blend_w=blend_w,
            hmm_alpha=hmm_alpha,
            beat_hmm_params=resolved_hmm_params,
            use_pack_batch_for_module=True,
            card_w=card_w,
            want_subslot_flag=want_subslot_flag,
            want_card_flag=want_card_flag,
            want_trans_flag=want_trans_flag,
            run_member_hmm=run_member_hmm,
            run_member_vocab_blend=run_member_vocab_blend,
            out_hmm_aux=out_hmm_aux,
            shared_inputs_cache=shared_inputs_cache,
        )

    hs_per_preset: list[np.ndarray] | None = None
    he_per_preset: list[np.ndarray] | None = None
    offset_per_preset: list[np.ndarray] | None = None
    if isinstance(itgpt_model, onset_models.OnsetEnsembleModelWrapper):
        ens_weights, ens_hold_weights = _resolve_ensemble_member_weights(itgpt_model)
        probs_acc_list: list[np.ndarray] | None = None
        hs_acc_list: list[np.ndarray] | None = None
        hs_weight_sum = 0.0
        he_acc_list: list[np.ndarray] | None = None
        he_weight_sum = 0.0
        off_acc_list: list[np.ndarray] | None = None
        off_weight_sum = 0.0
        card_acc_list: list[np.ndarray] | None = None
        card_weight_sum = 0.0
        trans_acc_list: list[np.ndarray] | None = None
        trans_weight_sum = 0.0
        he_pool_flags = _hold_end_pool_member_flags(
            itgpt_model.models, ens_hold_weights
        )
        off_pool_flags = _subslot_offset_pool_member_flags(
            itgpt_model.models, ens_weights
        )
        vocab_pool_flags = _vocab_blend_member_flags(itgpt_model.models, ens_weights)
        ens_hmm_params = (
            _resolve_ensemble_hmm_params(itgpt_model.models, resolved_hmm_params)
            if hmm_alpha > 0.0
            else None
        )
        defer_hmm_to_ensemble = bool(hmm_alpha > 0.0 and ens_hmm_params is not None)
        for member, weight, hold_weight, he_pool_ok, off_pool_ok, vocab_ok in zip(
            itgpt_model.models,
            ens_weights,
            ens_hold_weights,
            he_pool_flags,
            off_pool_flags,
            vocab_pool_flags,
            strict=True,
        ):
            w_slot = float(weight)
            w_hold = float(hold_weight)
            need_hs = out_hold_probs is not None and w_hold > 0.0
            need_he = out_hold_end_probs is not None and w_hold > 0.0 and he_pool_ok
            need_hold = need_hs or need_he
            if w_slot <= 0.0 and not need_hold:
                continue
            member_mert, member_transient, member_beat_act = _prepare_member_inputs(
                member,
                default_mert_cache_suffix=mert_cache_suffix,
                aligned_by_suffix_nf=aligned_by_suffix_nf,
                aligned_by_nf=aligned_by_nf,
                fallback_beat_mert=adj_beat_mert,
                beat_transient=adj_transient,
                beat_transient_56=adj_transient_56,
                aligned_act_by_nf=aligned_act_by_nf,
            )
            member_hmm_aux: dict[str, list[np.ndarray]] | None = (
                {} if defer_hmm_to_ensemble and w_slot > 0.0 else None
            )
            member_probs_list, member_hs_list, member_he_list, member_off_list = (
                _predict_member_pack(
                    member,
                    member_mert,
                    member_transient,
                    member_beat_act,
                    want_hold_flag=need_hold,
                    want_subslot_flag=off_pool_ok,
                    want_card_flag=(
                        defer_hmm_to_ensemble and card_w > 0.0 and w_slot > 0.0
                    ),
                    want_trans_flag=(defer_hmm_to_ensemble and w_slot > 0.0),
                    run_member_hmm=(not defer_hmm_to_ensemble),
                    run_member_vocab_blend=vocab_ok,
                    out_hmm_aux=member_hmm_aux,
                )
            )
            if w_slot > 0.0:
                if probs_acc_list is None:
                    probs_acc_list = [
                        w_slot * np.asarray(mp, dtype=np.float64)
                        for mp in member_probs_list
                    ]
                else:
                    for p_idx, mp in enumerate(member_probs_list):
                        probs_acc_list[p_idx] += w_slot * np.asarray(
                            mp, dtype=np.float64
                        )
                if member_hmm_aux is not None:
                    card_list = member_hmm_aux.get("beat_card_logits")
                    if card_list:
                        if card_acc_list is None:
                            card_acc_list = [
                                w_slot * np.asarray(mc, dtype=np.float64)
                                for mc in card_list
                            ]
                        else:
                            for p_idx, mc in enumerate(card_list):
                                card_acc_list[p_idx] += w_slot * np.asarray(
                                    mc, dtype=np.float64
                                )
                        card_weight_sum += w_slot
                    trans_list = member_hmm_aux.get("beat_transition_probs")
                    if trans_list:
                        if trans_acc_list is None:
                            trans_acc_list = [
                                w_slot * np.asarray(mt, dtype=np.float64)
                                for mt in trans_list
                            ]
                        else:
                            for p_idx, mt in enumerate(trans_list):
                                trans_acc_list[p_idx] += w_slot * np.asarray(
                                    mt, dtype=np.float64
                                )
                        trans_weight_sum += w_slot
            if member_hs_list is not None and need_hs:
                if hs_acc_list is None:
                    hs_acc_list = [
                        w_hold * np.asarray(mh, dtype=np.float64)
                        for mh in member_hs_list
                    ]
                else:
                    for p_idx, mh in enumerate(member_hs_list):
                        hs_acc_list[p_idx] += w_hold * np.asarray(mh, dtype=np.float64)
                hs_weight_sum += w_hold
            if member_he_list is not None and need_he:
                if he_acc_list is None:
                    he_acc_list = [
                        w_hold * np.asarray(mhe, dtype=np.float64)
                        for mhe in member_he_list
                    ]
                else:
                    for p_idx, mhe in enumerate(member_he_list):
                        he_acc_list[p_idx] += w_hold * np.asarray(mhe, dtype=np.float64)
                he_weight_sum += w_hold
            if member_off_list is not None and w_slot > 0.0 and off_pool_ok:
                if off_acc_list is None:
                    off_acc_list = [
                        w_slot * np.asarray(mo, dtype=np.float64)
                        for mo in member_off_list
                    ]
                else:
                    for p_idx, mo in enumerate(member_off_list):
                        off_acc_list[p_idx] += w_slot * np.asarray(mo, dtype=np.float64)
                off_weight_sum += w_slot
        if probs_acc_list is None:
            raise ValueError(
                "OnsetEnsembleModelWrapper must have at least one positive weight"
            )
        if shared_inputs_cache is not None:
            shared_inputs_cache.clear()
        probs_per_preset = [acc.astype(np.float32) for acc in probs_acc_list]
        if defer_hmm_to_ensemble and ens_hmm_params is not None:
            audio_nz = (
                np.max(np.abs(adj_beat_mert), axis=tuple(range(1, adj_beat_mert.ndim)))
                > 0.0
                if n_beats > 0
                else np.empty((0,), dtype=bool)
            )
            probs_per_preset = [
                beat_hmm.blend_prob_array(
                    p_arr,
                    *ens_hmm_params,
                    alpha=hmm_alpha,
                    audio_nonzero=audio_nz,
                    same_pattern_probs=(
                        (trans_acc_list[p_idx] / trans_weight_sum)
                        if trans_acc_list is not None and trans_weight_sum > 0.0
                        else None
                    ),
                    beat_card_logits=(
                        (card_acc_list[p_idx] / card_weight_sum)
                        if card_acc_list is not None and card_weight_sum > 0.0
                        else None
                    ),
                    beat_card_weight=card_w,
                )
                for p_idx, p_arr in enumerate(probs_per_preset)
            ]
        if hs_acc_list is not None and hs_weight_sum > 0.0:
            hs_per_preset = [
                (acc / hs_weight_sum).astype(np.float32) for acc in hs_acc_list
            ]
        if he_acc_list is not None and he_weight_sum > 0.0:
            he_per_preset = [
                (acc / he_weight_sum).astype(np.float32) for acc in he_acc_list
            ]
        if off_acc_list is not None and off_weight_sum > 0.0:
            offset_per_preset = [
                (acc / off_weight_sum).astype(np.float32) for acc in off_acc_list
            ]
    else:
        single_nf = int(
            getattr(itgpt_model, "n_frames_per_beat", int(adj_beat_mert.shape[1]))
        )
        single_beat_act = (
            aligned_act_by_nf.get(single_nf)
            if onset_models.single_needs_beat_this_activations(itgpt_model)
            else None
        )
        single_adj_tr = (
            adj_transient_56
            if onset_models.single_needs_stems48_transient(itgpt_model)
            else adj_transient
        )
        probs_per_preset, hs_per_preset, he_per_preset, offset_per_preset = (
            _predict_member_pack(
                itgpt_model, adj_beat_mert, single_adj_tr, single_beat_act
            )
        )
        if onset_models.resolve_member_hold_end_active_loss_weight(itgpt_model) <= 0.0:
            he_per_preset = None

    if extra_riff_idx:
        boosted_probs = list(probs_per_preset[: len(difficulties)])
        for p_idx, hi_idx in extra_riff_idx.items():
            boosted_probs[p_idx] = riff_boost.apply_riff_boost_to_slot_probs(
                probs_per_preset[p_idx],
                probs_per_preset[hi_idx],
                strength=riff_boost_strength,
            )
        probs_per_preset = boosted_probs

    onsets_by_difficulty: dict[str, np.ndarray] = {}
    for p_idx, preset in enumerate(difficulties):
        if (
            query_times_by_difficulty is not None
            and preset.name in query_times_by_difficulty
        ):
            onset_times = np.sort(
                np.asarray(
                    query_times_by_difficulty[preset.name], dtype=np.float64
                ).reshape(-1)
            )
        else:
            probs = probs_per_preset[p_idx]
            eff_allowed_slots = preset.allowed_slots
            if vocal_boost_strength > 0.0 and adj_stems48 is not None:
                probs, eff_allowed_slots = vocal_boost.apply_vocal_boost_to_slot_probs(
                    probs,
                    adj_stems48,
                    strength=vocal_boost_strength,
                    target_density=preset.resolve_target_density(adj_grid.bpm),
                    bpm=float(adj_grid.bpm),
                    allowed_slots=eff_allowed_slots,
                )
                probs_per_preset[p_idx] = probs
            preset_offsets = (
                offset_per_preset[p_idx] if offset_per_preset is not None else None
            )
            onset_times = _decode_probs_with_fallback(
                probs,
                adj_grid,
                threshold=threshold,
                allowed_slots=eff_allowed_slots,
                min_time_sec=min_time_sec,
                fallback_top_k=True,
                target_n_steps=target_n_steps_list[p_idx],
                subslot_offsets=preset_offsets,
                subslot_offset_scale=scale,
                s1_density_clamp_band=clamp_band,
                s1_density_clamp_max_shift=clamp_max_shift,
                s1_gap4_nms_prob_cap=gap4_nms_cap,
            )
            onset_times = _apply_silence_and_quiet_gates(
                onset_times,
                audio_path,
                rms_env=rms_env,
                filter_silence=filter_silence,
                quiet_rel_db=quiet_rel_db,
                quiet_window_sec=quiet_win,
            )
        onsets_by_difficulty[preset.name] = onset_times
        if out_hold_probs is not None and hs_per_preset is not None:
            out_hold_probs[preset.name] = sample_hold_probs_at_times(
                hs_per_preset[p_idx], adj_grid, onset_times
            )
        if out_hold_end_probs is not None and he_per_preset is not None:
            out_hold_end_probs[preset.name] = sample_hold_probs_at_times(
                he_per_preset[p_idx], adj_grid, onset_times
            )
        if out_slot_probs is not None:
            out_slot_probs[preset.name] = sample_hold_probs_at_times(
                probs_per_preset[p_idx], adj_grid, onset_times
            )
    return onsets_by_difficulty, grid


__all__ = [
    "compute_downbeat_phase_adjustment",
    "apply_beat_trim_or_pad",
    "align_inputs_to_downbeat_phase",
    "predict_itgpt_onsets_for_mert",
    "predict_itgpt_onsets_from_audio",
    "predict_itgpt_pack_from_audio",
    "sample_hold_probs_at_times",
    "validate_s1_beat_card_weight",
    "validate_s1_density_clamp_and_nms",
    "validate_s1_quiet_gate",
]
