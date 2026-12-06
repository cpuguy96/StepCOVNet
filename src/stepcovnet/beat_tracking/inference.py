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

    Returns:
        Sorted 1-D float64 array of predicted onset timestamps in seconds.
    """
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
    ) -> np.ndarray:
        synth_chart = ddcl_datasets.DdclChart(
            song_key=song_key,
            difficulty=difficulty,
            meter=int(meter),
            beat_audio=member_mert,
            stream=stream,
            slots=dummy_slots,
            memlen=0,
            transient_features=member_transient,
        )
        effective_max_beats = int(
            max_beats
            if max_beats is not None
            else getattr(member_model, "max_beats", itgpt_constants.MAX_BEATS)
        )
        return itgpt_eval.predict_chart_slots(
            member_model,
            synth_chart,
            max_beats=effective_max_beats,
            device=device,
        )

    if isinstance(itgpt_model, onset_models.OnsetEnsembleModelWrapper):
        if not itgpt_model.models or len(itgpt_model.models) != len(
            itgpt_model.weights
        ):
            raise ValueError(
                "OnsetEnsembleModelWrapper must have matching non-empty models and weights"
            )
        probs_acc: np.ndarray | None = None
        for member, weight in zip(itgpt_model.models, itgpt_model.weights, strict=True):
            member_nf = int(
                getattr(member, "n_frames_per_beat", int(beat_mert.shape[1]))
            )
            member_suffix = onset_models.resolve_member_mert_suffix(
                member, default_mert_cache_suffix
            )
            member_mert = aligned_by_suffix_nf.get(
                (member_suffix, member_nf),
                aligned_by_nf.get(member_nf, beat_mert),
            )
            member_transient = (
                beat_transient
                if onset_models.single_needs_spectral48_transient(member)
                else None
            )
            member_probs = np.asarray(
                _predict_single_member(member, member_mert, member_transient),
                dtype=np.float64,
            )
            if probs_acc is None:
                probs_acc = float(weight) * member_probs
            else:
                probs_acc += float(weight) * member_probs
        assert probs_acc is not None
        probs = probs_acc.astype(np.float32)
    else:
        probs = _predict_single_member(itgpt_model, beat_mert, beat_transient)
    onset_times = onset_models.decode_itgpt_slots_to_times(
        probs,
        grid,
        threshold=threshold,
        use_slot_centers=False,
        allowed_slots=allowed_slots,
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
        )
        if min_time_sec is not None and onset_times.size > 0:
            onset_times = onset_times[onset_times >= min_time_sec]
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

    onset_times = beat_grid_mod.resolve_facade_hook(
        "_predict_itgpt_onsets_for_mert", predict_itgpt_onsets_for_mert
    )(
        pathlib.Path(audio_path).stem,
        beat_mert,
        grid,
        itgpt_model,
        difficulty="generated",
        target_density=target_density,
        meter=meter,
        threshold=threshold,
        max_beats=max_beats,
        device=target_device,
        allowed_slots=allowed_slots,
        beat_transient=beat_transient,
        beat_mert_by_n_frames=beat_mert_by_nf,
        beat_mert_by_suffix_n_frames=beat_mert_by_suffix_nf,
        default_mert_cache_suffix=mert_cache_suffix,
    )
    if filter_silence:
        onset_times = onset_envelope.filter_silent_onsets(
            onset_times, audio_path, rms_env=rms_env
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
    n_presets = len(difficulties)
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

    def _predict_member_pack(
        member_model: Any,
        member_mert: np.ndarray,
        member_transient: np.ndarray | None,
    ) -> list[np.ndarray]:
        synth_charts = [
            ddcl_datasets.DdclChart(
                song_key=song_key,
                difficulty=preset.name,
                meter=int(preset.meter),
                beat_audio=member_mert,
                stream=streams[p_idx],
                slots=dummy_slots_list[p_idx],
                memlen=0,
                transient_features=member_transient,
            )
            for p_idx, preset in enumerate(difficulties)
        ]
        effective_max_beats = int(
            max_beats
            if max_beats is not None
            else getattr(member_model, "max_beats", itgpt_constants.MAX_BEATS)
        )
        if isinstance(member_model, torch.nn.Module):
            probs_batch, _, _ = itgpt_eval.predict_charts_slots_and_holds(
                member_model,
                synth_charts,
                max_beats=effective_max_beats,
                device=target_device,
                amp_dtype=s1_amp_dtype,
                batch_size=n_presets,
            )
            return probs_batch
        return [
            itgpt_eval.predict_chart_slots(
                member_model,
                sc,
                max_beats=effective_max_beats,
                device=target_device,
            )
            for sc in synth_charts
        ]

    if isinstance(itgpt_model, onset_models.OnsetEnsembleModelWrapper):
        if not itgpt_model.models or len(itgpt_model.models) != len(
            itgpt_model.weights
        ):
            raise ValueError(
                "OnsetEnsembleModelWrapper must have matching non-empty models and weights"
            )
        probs_acc_list: list[np.ndarray] | None = None
        for member, weight in zip(itgpt_model.models, itgpt_model.weights, strict=True):
            member_nf = int(
                getattr(member, "n_frames_per_beat", int(adj_beat_mert.shape[1]))
            )
            member_suffix = onset_models.resolve_member_mert_suffix(
                member, mert_cache_suffix
            )
            member_mert = aligned_by_suffix_nf.get(
                (member_suffix, member_nf),
                aligned_by_nf.get(member_nf, adj_beat_mert),
            )
            member_transient = (
                adj_transient
                if onset_models.single_needs_spectral48_transient(member)
                else None
            )
            member_probs_list = _predict_member_pack(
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
        assert probs_acc_list is not None
        probs_per_preset = [acc.astype(np.float32) for acc in probs_acc_list]
    else:
        probs_per_preset = _predict_member_pack(
            itgpt_model, adj_beat_mert, adj_transient
        )

    onsets_by_difficulty: dict[str, np.ndarray] = {}
    for p_idx, preset in enumerate(difficulties):
        probs = probs_per_preset[p_idx]
        onset_times = onset_models.decode_itgpt_slots_to_times(
            probs,
            adj_grid,
            threshold=threshold,
            use_slot_centers=False,
            allowed_slots=preset.allowed_slots,
        )
        if min_time_sec is not None and onset_times.size > 0:
            onset_times = onset_times[onset_times >= min_time_sec]
        if onset_times.size == 0 and probs.size > 0:
            masked_probs = np.asarray(probs, dtype=np.float64)
            if preset.allowed_slots is not None and masked_probs.ndim == 2:
                n_slots = int(masked_probs.shape[1])
                allowed_set = {
                    int(s) for s in preset.allowed_slots if 0 <= int(s) < n_slots
                }
                slot_mask = np.array(
                    [s in allowed_set for s in range(n_slots)], dtype=bool
                )
                masked_probs = np.where(slot_mask[None, :], masked_probs, -1.0)
            flat_probs = masked_probs.reshape(-1)
            valid_count = int(np.sum(flat_probs >= 0.0))
            k = min(max(1, valid_count), max(1, target_n_steps_list[p_idx]))
            top_idx = np.argpartition(flat_probs, -k)[-k:]
            top_mask = np.zeros_like(flat_probs, dtype=np.float32)
            top_mask[top_idx] = 1.0
            onset_times = onset_models.decode_itgpt_slots_to_times(
                top_mask.reshape(probs.shape),
                adj_grid,
                threshold=0.5,
                use_slot_centers=False,
                allowed_slots=preset.allowed_slots,
            )
            if min_time_sec is not None and onset_times.size > 0:
                onset_times = onset_times[onset_times >= min_time_sec]
        if filter_silence:
            onset_times = onset_envelope.filter_silent_onsets(
                onset_times, audio_path, rms_env=rms_env
            )
        onsets_by_difficulty[preset.name] = onset_times
    return onsets_by_difficulty, grid


__all__ = [
    "compute_downbeat_phase_adjustment",
    "apply_beat_trim_or_pad",
    "align_inputs_to_downbeat_phase",
    "predict_itgpt_onsets_for_mert",
    "predict_itgpt_onsets_from_audio",
    "predict_itgpt_pack_from_audio",
]
