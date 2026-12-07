"""Downbeat phase alignment, onset prediction, and difficulty pack inference."""

from __future__ import annotations

import collections.abc
import pathlib
from typing import Any

import numpy as np
import torch

from stepcovnet import runtime
from stepcovnet.beat_tracking import beat_grid as beat_grid_mod
from stepcovnet.beat_tracking import onset_envelope, onset_models, regularize
from stepcovnet.ddcl import datasets as ddcl_datasets
from stepcovnet.itgpt import constants as itgpt_constants
from stepcovnet.itgpt import evaluation as itgpt_eval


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
    phases: tuple[int, ...],
    deltas: tuple[int, ...],
    tr_shift: int,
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
) -> list[np.ndarray] | None:
    """Unshift intra-beat TTA, slice ``[k : k + target_len]``, and average bar phases."""
    n_phases = len(phases)
    n_deltas = len(deltas)
    if arr_batch is None or len(arr_batch) != n_phases * n_deltas * n_presets:
        return None
    if n_phases == 1 and phases[0] == 0 and n_deltas == 1:
        return arr_batch

    reduced: list[np.ndarray] = []
    stride_phase = n_deltas * n_presets
    for p_idx in range(n_presets):
        if n_phases == 1 and phases[0] == 0 and n_deltas == 3:
            reduced.append(
                _blend_shift_tta_probs(
                    arr_batch[p_idx],
                    arr_batch[n_presets + p_idx],
                    arr_batch[2 * n_presets + p_idx],
                    slot_shift=slot_shift,
                )
            )
            continue
        acc: np.ndarray | None = None
        counts = np.zeros((target_len,), dtype=np.float64)
        for ph_idx, k in enumerate(phases):
            base_idx = ph_idx * stride_phase + p_idx
            if n_deltas == 3:
                arr_k = _blend_shift_tta_probs(
                    arr_batch[base_idx],
                    arr_batch[base_idx + n_presets],
                    arr_batch[base_idx + 2 * n_presets],
                    slot_shift=slot_shift,
                )
            else:
                arr_k = np.asarray(arr_batch[base_idx], dtype=np.float64)
            sliced = arr_k[k : k + target_len]
            n_valid = min(target_len, int(sliced.shape[0]))
            if acc is None:
                n_slots = (
                    int(arr_k.shape[1]) if arr_k.ndim >= 2 else itgpt_constants.N_SLOTS
                )
                acc = np.zeros((target_len, n_slots), dtype=np.float64)
            if n_valid > 0:
                acc[:n_valid] += np.asarray(sliced[:n_valid], dtype=np.float64)
                counts[:n_valid] += 1.0
        assert acc is not None
        reduced.append((acc / np.maximum(counts[:, None], 1.0)).astype(np.float32))
    return reduced


def _predict_member_presets(
    member_model: Any,
    *,
    song_key: str,
    preset_specs: collections.abc.Sequence[tuple[str, int, np.ndarray, np.ndarray]],
    member_mert: np.ndarray,
    member_transient: np.ndarray | None,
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
) -> tuple[list[np.ndarray], list[np.ndarray] | None, list[np.ndarray] | None]:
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
        scale > 0.0
        and isinstance(member_model, torch.nn.Module)
        and onset_models.onset_model_supports_subslot_offset(member_model)
    )
    aux_out: dict[str, list[np.ndarray]] | None = {} if want_subslot else None
    phases: tuple[int, ...] = (0, 1, 2, 3) if s1_bar_phase_tta else (0,)
    deltas: tuple[int, ...] = (-1, 0, 1) if s1_shift_tta else (0,)
    slot_shift, tr_shift = (
        _shift_tta_steps(member_mert, member_transient) if s1_shift_tta else (0, 1)
    )
    charts = _build_tta_charts(
        song_key=song_key,
        preset_specs=preset_specs,
        member_mert=member_mert,
        member_transient=member_transient,
        phases=phases,
        deltas=deltas,
        tr_shift=tr_shift,
    )
    need_batched = bool(
        s1_shift_tta
        or s1_bar_phase_tta
        or want_hold
        or want_subslot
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
        )

    predict_kw: dict[str, Any] = {
        "max_beats": effective_max_beats,
        "device": device,
        "batch_size": len(charts),
        "include_hold_probs": want_hold,
        "out_aux": aux_out,
    }
    if amp_dtype is not None:
        predict_kw["amp_dtype"] = amp_dtype
    if blend_w > 0.0:
        predict_kw["beat_vocab_blend_weight"] = blend_w
    if hmm_alpha > 0.0:
        predict_kw["beat_hmm_alpha"] = hmm_alpha
        unwrapped = getattr(member_model, "_orig_mod", member_model)
        resolved_hmm_params = (
            beat_hmm_params
            if beat_hmm_params is not None
            else getattr(unwrapped, "beat_hmm_params", None)
        )
        if resolved_hmm_params is not None:
            predict_kw["beat_hmm_params"] = resolved_hmm_params

    probs_batch, hs_batch, _ = itgpt_eval.predict_charts_slots_and_holds(
        member_model,
        charts,
        **predict_kw,
    )
    off_batch = aux_out.get("subslot_offset") if aux_out is not None else None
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
) -> np.ndarray:
    """Decode slot probabilities to timestamps with optional top-k fallback."""
    onset_times = onset_models.decode_itgpt_slots_to_times(
        probs,
        grid,
        threshold=threshold,
        use_slot_centers=False,
        allowed_slots=allowed_slots,
        subslot_offsets=subslot_offsets,
        subslot_offset_scale=subslot_offset_scale,
    )
    if min_time_sec is not None and onset_times.size > 0:
        onset_times = onset_times[onset_times >= min_time_sec]
    if onset_times.size == 0 and fallback_top_k and probs.size > 0:
        masked_probs = np.asarray(probs, dtype=np.float64)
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
        onset_times = onset_models.decode_itgpt_slots_to_times(
            top_mask.reshape(probs.shape),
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
    beat_mert_by_n_frames: dict[int, np.ndarray] | None = None,
    beat_mert_by_suffix_n_frames: (
        collections.abc.Mapping[tuple[str, int], np.ndarray] | None
    ) = None,
    default_mert_cache_suffix: str = beat_grid_mod.DEFAULT_MERT_CACHE_SUFFIX,
    out_hold_probs: dict[str, np.ndarray] | None = None,
    out_slot_probs: dict[str, np.ndarray] | None = None,
    s1_shift_tta: bool = False,
    subslot_offset_scale: float = 0.0,
    s1_bar_phase_tta: bool = False,
    s1_beat_vocab_blend_weight: float = 0.0,
    s1_beat_hmm_alpha: float = 0.0,
    beat_hmm_params: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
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
        out_hold_probs: Optional mutable dict populated with ``"hold_start_probs"``.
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

    Returns:
        Sorted 1-D float64 array of predicted onset timestamps in seconds.
    """
    scale = onset_models.validate_subslot_offset_scale(subslot_offset_scale)
    blend_w, hmm_alpha = _validate_s1_blend_and_hmm(
        s1_beat_vocab_blend_weight, s1_beat_hmm_alpha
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

    def _predict_single_member(
        member_model: Any,
        member_mert: np.ndarray,
        member_transient: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        probs_list, hs_list, off_list = _predict_member_presets(
            member_model,
            song_key=song_key,
            preset_specs=[(difficulty, int(meter), stream, dummy_slots)],
            member_mert=member_mert,
            member_transient=member_transient,
            max_beats=max_beats,
            device=device,
            amp_dtype=None,
            out_hold_probs=out_hold_probs,
            scale=scale,
            s1_shift_tta=s1_shift_tta,
            s1_bar_phase_tta=s1_bar_phase_tta,
            blend_w=blend_w,
            hmm_alpha=hmm_alpha,
            beat_hmm_params=beat_hmm_params,
            use_pack_batch_for_module=False,
        )
        return (
            probs_list[0],
            (hs_list[0] if hs_list is not None else None),
            (off_list[0] if off_list is not None else None),
        )

    hs_grid: np.ndarray | None = None
    offset_grid: np.ndarray | None = None
    if isinstance(itgpt_model, onset_models.OnsetEnsembleModelWrapper):
        if not itgpt_model.models or len(itgpt_model.models) != len(
            itgpt_model.weights
        ):
            raise ValueError(
                "OnsetEnsembleModelWrapper must have matching non-empty models and weights"
            )
        probs_acc: np.ndarray | None = None
        hs_acc: np.ndarray | None = None
        hs_weight_sum = 0.0
        offset_acc: np.ndarray | None = None
        offset_weight_sum = 0.0
        for member, weight in zip(itgpt_model.models, itgpt_model.weights, strict=True):
            member_nf = int(
                getattr(member, "n_frames_per_beat", int(beat_mert.shape[1]))
            )
            member_mert = _resolve_member_beat_mert(
                member,
                default_mert_cache_suffix=default_mert_cache_suffix,
                aligned_by_suffix_nf=aligned_by_suffix_nf,
                aligned_by_nf=aligned_by_nf,
                fallback_beat_mert=beat_mert,
                member_nf=member_nf,
            )
            member_transient = (
                beat_transient
                if onset_models.single_needs_spectral48_transient(member)
                else None
            )
            raw_probs, raw_hs, raw_off = _predict_single_member(
                member, member_mert, member_transient
            )
            member_probs = np.asarray(raw_probs, dtype=np.float64)
            if probs_acc is None:
                probs_acc = float(weight) * member_probs
            else:
                probs_acc += float(weight) * member_probs
            if raw_hs is not None:
                member_hs = np.asarray(raw_hs, dtype=np.float64)
                if hs_acc is None:
                    hs_acc = float(weight) * member_hs
                else:
                    hs_acc += float(weight) * member_hs
                hs_weight_sum += float(weight)
            if raw_off is not None:
                member_off = np.asarray(raw_off, dtype=np.float64)
                if offset_acc is None:
                    offset_acc = float(weight) * member_off
                else:
                    offset_acc += float(weight) * member_off
                offset_weight_sum += float(weight)
        assert probs_acc is not None
        probs = probs_acc.astype(np.float32)
        if hs_acc is not None and hs_weight_sum > 0.0:
            hs_grid = (hs_acc / hs_weight_sum).astype(np.float32)
        if offset_acc is not None and offset_weight_sum > 0.0:
            offset_grid = (offset_acc / offset_weight_sum).astype(np.float32)
    else:
        probs, hs_grid, offset_grid = _predict_single_member(
            itgpt_model, beat_mert, beat_transient
        )
    onset_times = _decode_probs_with_fallback(
        probs,
        grid,
        threshold=threshold,
        allowed_slots=allowed_slots,
        min_time_sec=min_time_sec,
        fallback_top_k=fallback_top_k,
        target_n_steps=target_n_steps,
        subslot_offsets=offset_grid,
        subslot_offset_scale=scale,
    )
    if out_hold_probs is not None and hs_grid is not None:
        out_hold_probs["hold_start_probs"] = sample_hold_probs_at_times(
            hs_grid, grid, onset_times
        )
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
) -> None:
    """Slice or re-index ``probs_dict[key]`` when silence filtering drops onsets."""
    if probs_dict is None or key not in probs_dict:
        return
    hp = probs_dict[key]
    if hp.shape[0] != pre_filter_times.shape[0]:
        return
    if rms_env is not None:
        audible = onset_envelope.audible_mask_for_times(pre_filter_times, rms_env)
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
    out_slot_probs: dict[str, np.ndarray] | None = None,
    s1_shift_tta: bool = False,
    subslot_offset_scale: float = 0.0,
    s1_bar_phase_tta: bool = False,
    s1_beat_vocab_blend_weight: float = 0.0,
    s1_beat_hmm_alpha: float = 0.0,
    beat_hmm_params: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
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
        onset_envelope.load_audio_rms_envelope(audio_path) if filter_silence else None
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

    predict_fn_kw: dict[str, Any] = {
        "difficulty": "generated",
        "target_density": target_density,
        "meter": meter,
        "threshold": threshold,
        "max_beats": max_beats,
        "device": target_device,
        "allowed_slots": allowed_slots,
        "beat_transient": beat_transient,
        "beat_mert_by_n_frames": beat_mert_by_nf,
        "beat_mert_by_suffix_n_frames": beat_mert_by_suffix_nf,
        "default_mert_cache_suffix": mert_cache_suffix,
    }
    if out_hold_probs is not None:
        predict_fn_kw["out_hold_probs"] = out_hold_probs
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
    if beat_hmm_params is not None:
        predict_fn_kw["beat_hmm_params"] = beat_hmm_params
    onset_times = beat_grid_mod.resolve_facade_hook(
        "_predict_itgpt_onsets_for_mert", predict_itgpt_onsets_for_mert
    )(
        pathlib.Path(audio_path).stem,
        beat_mert,
        grid,
        itgpt_model,
        **predict_fn_kw,
    )
    if filter_silence:
        pre_filter_times = onset_times
        onset_times = onset_envelope.filter_silent_onsets(
            pre_filter_times, audio_path, rms_env=rms_env
        )
        if onset_times.size != pre_filter_times.size:
            _align_probs_after_silence_filter(
                out_hold_probs,
                "hold_start_probs",
                pre_filter_times,
                onset_times,
                rms_env,
            )
            _align_probs_after_silence_filter(
                out_slot_probs,
                "slot_probs",
                pre_filter_times,
                onset_times,
                rms_env,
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
    out_slot_probs: dict[str, np.ndarray] | None = None,
    query_times_by_difficulty: collections.abc.Mapping[str, np.ndarray] | None = None,
    s1_shift_tta: bool = False,
    subslot_offset_scale: float = 0.0,
    s1_bar_phase_tta: bool = False,
    s1_beat_vocab_blend_weight: float = 0.0,
    s1_beat_hmm_alpha: float = 0.0,
    beat_hmm_params: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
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
    if filter_silence:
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

    s1_amp_dtype = (
        runtime.resolve_amp_dtype("auto", target_device)
        if target_device.type == "cuda"
        else None
    )

    pack_preset_specs = [
        (preset.name, int(preset.meter), streams[p_idx], dummy_slots_list[p_idx])
        for p_idx, preset in enumerate(difficulties)
    ]

    def _predict_member_pack(
        member_model: Any,
        member_mert: np.ndarray,
        member_transient: np.ndarray | None,
    ) -> tuple[list[np.ndarray], list[np.ndarray] | None, list[np.ndarray] | None]:
        return _predict_member_presets(
            member_model,
            song_key=song_key,
            preset_specs=pack_preset_specs,
            member_mert=member_mert,
            member_transient=member_transient,
            max_beats=max_beats,
            device=target_device,
            amp_dtype=s1_amp_dtype,
            out_hold_probs=out_hold_probs,
            scale=scale,
            s1_shift_tta=s1_shift_tta,
            s1_bar_phase_tta=s1_bar_phase_tta,
            blend_w=blend_w,
            hmm_alpha=hmm_alpha,
            beat_hmm_params=beat_hmm_params,
            use_pack_batch_for_module=True,
        )

    hs_per_preset: list[np.ndarray] | None = None
    offset_per_preset: list[np.ndarray] | None = None
    if isinstance(itgpt_model, onset_models.OnsetEnsembleModelWrapper):
        if not itgpt_model.models or len(itgpt_model.models) != len(
            itgpt_model.weights
        ):
            raise ValueError(
                "OnsetEnsembleModelWrapper must have matching non-empty models and weights"
            )
        probs_acc_list: list[np.ndarray] | None = None
        hs_acc_list: list[np.ndarray] | None = None
        hs_weight_sum = 0.0
        off_acc_list: list[np.ndarray] | None = None
        off_weight_sum = 0.0
        for member, weight in zip(itgpt_model.models, itgpt_model.weights, strict=True):
            member_nf = int(
                getattr(member, "n_frames_per_beat", int(adj_beat_mert.shape[1]))
            )
            member_mert = _resolve_member_beat_mert(
                member,
                default_mert_cache_suffix=mert_cache_suffix,
                aligned_by_suffix_nf=aligned_by_suffix_nf,
                aligned_by_nf=aligned_by_nf,
                fallback_beat_mert=adj_beat_mert,
                member_nf=member_nf,
            )
            member_transient = (
                adj_transient
                if onset_models.single_needs_spectral48_transient(member)
                else None
            )
            member_probs_list, member_hs_list, member_off_list = _predict_member_pack(
                member, member_mert, member_transient
            )
            if probs_acc_list is None:
                probs_acc_list = [
                    float(weight) * np.asarray(mp, dtype=np.float64)
                    for mp in member_probs_list
                ]
            else:
                for p_idx, mp in enumerate(member_probs_list):
                    probs_acc_list[p_idx] += float(weight) * np.asarray(
                        mp, dtype=np.float64
                    )
            if member_hs_list is not None:
                if hs_acc_list is None:
                    hs_acc_list = [
                        float(weight) * np.asarray(mh, dtype=np.float64)
                        for mh in member_hs_list
                    ]
                else:
                    for p_idx, mh in enumerate(member_hs_list):
                        hs_acc_list[p_idx] += float(weight) * np.asarray(
                            mh, dtype=np.float64
                        )
                hs_weight_sum += float(weight)
            if member_off_list is not None:
                if off_acc_list is None:
                    off_acc_list = [
                        float(weight) * np.asarray(mo, dtype=np.float64)
                        for mo in member_off_list
                    ]
                else:
                    for p_idx, mo in enumerate(member_off_list):
                        off_acc_list[p_idx] += float(weight) * np.asarray(
                            mo, dtype=np.float64
                        )
                off_weight_sum += float(weight)
        assert probs_acc_list is not None
        probs_per_preset = [acc.astype(np.float32) for acc in probs_acc_list]
        if hs_acc_list is not None and hs_weight_sum > 0.0:
            hs_per_preset = [
                (acc / hs_weight_sum).astype(np.float32) for acc in hs_acc_list
            ]
        if off_acc_list is not None and off_weight_sum > 0.0:
            offset_per_preset = [
                (acc / off_weight_sum).astype(np.float32) for acc in off_acc_list
            ]
    else:
        probs_per_preset, hs_per_preset, offset_per_preset = _predict_member_pack(
            itgpt_model, adj_beat_mert, adj_transient
        )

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
            preset_offsets = (
                offset_per_preset[p_idx] if offset_per_preset is not None else None
            )
            onset_times = _decode_probs_with_fallback(
                probs,
                adj_grid,
                threshold=threshold,
                allowed_slots=preset.allowed_slots,
                min_time_sec=min_time_sec,
                fallback_top_k=True,
                target_n_steps=target_n_steps_list[p_idx],
                subslot_offsets=preset_offsets,
                subslot_offset_scale=scale,
            )
            if filter_silence:
                onset_times = onset_envelope.filter_silent_onsets(
                    onset_times, audio_path, rms_env=rms_env
                )
        onsets_by_difficulty[preset.name] = onset_times
        if out_hold_probs is not None and hs_per_preset is not None:
            out_hold_probs[preset.name] = sample_hold_probs_at_times(
                hs_per_preset[p_idx], adj_grid, onset_times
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
]
