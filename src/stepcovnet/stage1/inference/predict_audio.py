"""Stage-1 raw-audio onset and multi-difficulty pack prediction."""

from __future__ import annotations

import collections.abc
import contextlib
import pathlib
from typing import Any

import numpy as np
import torch

from stepcovnet import runtime
from stepcovnet.beat_tracking import beat_grid as beat_grid_mod
from stepcovnet.beat_tracking import onset_envelope, regularize
from stepcovnet.slot48 import spectral48 as spectral48_mod
from stepcovnet.slot48 import stems48 as stems48_mod
from stepcovnet.ssl import features as ssl_features
from stepcovnet.stage1 import beat_hmm
from stepcovnet.stage1 import constants as itgpt_constants
from stepcovnet.stage1.inference import (
    audio_cache,
    decoding,
    density_prior,
    ensemble,
    hmm_params,
    intro_and_slot_rescue,
    loaders,
    member_cache,
    phrase_consistency,
    predict_mert,
    riff_boost,
    vocal_boost,
)

__all__ = [
    "predict_itgpt_onsets_from_audio",
    "predict_itgpt_pack_from_audio",
]


def _needs_post_ssl_gpu_extractors(
    itgpt_model: Any,
    *,
    vocal_boost_strength: float = 0.0,
) -> bool:
    """Return True if any post-SSL audio/transient/struct extractor runs on GPU."""
    return (
        float(vocal_boost_strength) > 0.0
        or audio_cache.needs_spectral48_transient(itgpt_model)
        or audio_cache.needs_stems48_transient(itgpt_model)
        or audio_cache.needs_spectral48_44k_transient(itgpt_model)
        or audio_cache.needs_stems48_44k_transient(itgpt_model)
        or audio_cache.needs_accomp_hpss48_transient(itgpt_model)
        or audio_cache.needs_superflux48_transient(itgpt_model)
        or audio_cache.needs_struct_bar(itgpt_model)
        or audio_cache.needs_beat_this_activations(itgpt_model)
    )


def predict_itgpt_onsets_from_audio(
    audio_path: str,
    itgpt_model: Any,
    *,
    beat_grid: beat_grid_mod.BeatGrid | None = None,
    beat_tracker: str = beat_grid_mod.TRACKER_AUTO,
    snap_beats: bool = False,
    fallback_bpm: float | None = None,
    target_density: float = 2.0,
    meter: int = 10,
    threshold: float = 0.5,
    max_beats: int | None = None,
    mert_layers: tuple[int, ...] = beat_grid_mod.DEFAULT_MERT_LAYERS,
    mert_cache_suffix: str = beat_grid_mod.DEFAULT_MERT_CACHE_SUFFIX,
    use_mert_cache: bool = True,
    device: str | torch.device | None = None,
    allowed_slots: collections.abc.Collection[int] | None = loaders.SLOTS_16TH_24TH,
    filter_silence: bool = True,
    out_hold_probs: dict[str, np.ndarray] | None = None,
    out_hold_end_probs: dict[str, np.ndarray] | None = None,
    out_jump_probs: dict[str, np.ndarray] | None = None,
    out_slot_probs: dict[str, np.ndarray] | None = None,
    s1_shift_tta: bool = False,
    subslot_offset_scale: float = 0.0,
    s1_bar_phase_tta: bool = False,
    s1_intro_preroll_beats: int = decoding.DEFAULT_S1_INTRO_PREROLL_BEATS,
    s1_intro_threshold: float | None = None,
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
    s1_phrase_consistency_alpha: float = 0.0,
    s1_phrase_consistency_sim_threshold: float = phrase_consistency.DEFAULT_PHRASE_SIM_THRESHOLD,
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
    scale = loaders.validate_subslot_offset_scale(subslot_offset_scale)
    intro_preroll = decoding.validate_s1_intro_preroll_beats(s1_intro_preroll_beats)
    intro_thr = decoding.validate_s1_intro_threshold(s1_intro_threshold)
    blend_w, hmm_alpha = decoding.validate_s1_blend_and_hmm(
        s1_beat_vocab_blend_weight, s1_beat_hmm_alpha
    )
    card_w = decoding.validate_s1_beat_card_weight(s1_beat_card_weight)
    clamp_band, clamp_max_shift, gap4_nms_cap = (
        decoding.validate_s1_density_clamp_and_nms(
            s1_density_clamp_band,
            s1_density_clamp_max_shift,
            s1_gap4_nms_prob_cap,
        )
    )
    quiet_rel_db, quiet_win = decoding.validate_s1_quiet_gate(
        s1_quiet_rel_db, s1_quiet_window_sec
    )
    riff_boost_strength = riff_boost.validate_s1_riff_boost(s1_riff_boost)
    vocal_boost_strength = vocal_boost.validate_s1_vocal_boost(s1_vocal_boost)
    phrase_alpha, phrase_sim_thr = phrase_consistency.validate_s1_phrase_consistency(
        s1_phrase_consistency_alpha, s1_phrase_consistency_sim_threshold
    )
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
    est_kw: dict[str, Any] = {
        "tracker": beat_tracker,
        "device": target_device,
        "snap_to_onsets": snap_beats,
    }
    if fallback_bpm is not None:
        est_kw["fallback_bpm"] = float(fallback_bpm)
    grid = (
        beat_grid
        if beat_grid is not None
        else beat_grid_mod.resolve_facade_hook(
            "estimate_beats", regularize.estimate_beats
        )(audio_path, **est_kw)
    )
    rms_env = (
        onset_envelope.load_audio_rms_envelope(audio_path)
        if (
            filter_silence
            or quiet_rel_db is not None
            or intro_preroll > 0
            or intro_thr is not None
        )
        else None
    )
    extract_cm = (
        audio_cache.song_phase1_cache_scope()
        if (
            (
                audio_cache.needs_struct_bar(itgpt_model)
                or audio_cache.needs_accomp_hpss48_transient(itgpt_model)
                or audio_cache.needs_superflux48_transient(itgpt_model)
            )
            and audio_cache.get_active_phase1_audio_cache() is None
        )
        else contextlib.nullcontext()
    )
    with extract_cm:
        beat_mert, beat_mert_by_nf, beat_mert_by_suffix_nf = (
            runtime.facade.resolve_facade_hook(
                "stepcovnet.stage1.inference",
                "prepare_beat_ssl_for_onset_model",
                audio_cache.prepare_beat_ssl_for_onset_model,
            )(
                audio_path,
                grid,
                itgpt_model,
                mert_layers=mert_layers,
                mert_cache_suffix=mert_cache_suffix,
                device="cuda" if target_device.type == "cuda" else "cpu",
                use_mert_cache=use_mert_cache,
            )
        )
        if target_device.type == "cuda" and _needs_post_ssl_gpu_extractors(
            itgpt_model, vocal_boost_strength=vocal_boost_strength
        ):
            # Move any CUDA-resident SSL backbone to host RAM (no disk eviction)
            # before spectral48/HDemucs/HPSS allocate cuFFT & separation buffers.
            ssl_features.offload_ssl_models_to_cpu()
        beat_transient = runtime.facade.resolve_facade_hook(
            "stepcovnet.stage1.inference",
            "extract_optional_spectral48",
            audio_cache.extract_optional_spectral48,
        )(audio_path, grid, itgpt_model, device=target_device)
        beat_stems48 = runtime.facade.resolve_facade_hook(
            "stepcovnet.stage1.inference",
            "extract_optional_stems48",
            audio_cache.extract_optional_stems48,
        )(audio_path, grid, itgpt_model, device=target_device)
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
        beat_transient_48 = audio_cache.extract_optional_spectral48_44k(
            audio_path, grid, itgpt_model, device=target_device
        )
        beat_stems48_44k = audio_cache.extract_optional_stems48_44k(
            audio_path,
            grid,
            itgpt_model,
            device=target_device,
            use_mert_cache=use_mert_cache,
        )
        beat_transient_84 = (
            np.concatenate([beat_transient_48, beat_stems48_44k], axis=-1)
            if beat_transient_48 is not None and beat_stems48_44k is not None
            else None
        )
        beat_accomp_hpss48 = audio_cache.extract_optional_accomp_hpss48(
            audio_path,
            grid,
            itgpt_model,
            device=target_device,
            use_mert_cache=use_mert_cache,
        )
        beat_transient_88 = (
            np.concatenate([beat_transient_84, beat_accomp_hpss48], axis=-1)
            if beat_transient_84 is not None and beat_accomp_hpss48 is not None
            else None
        )
        beat_superflux48 = audio_cache.extract_optional_superflux48(
            audio_path,
            grid,
            itgpt_model,
            device=target_device,
            use_mert_cache=use_mert_cache,
        )
        beat_transient_92 = (
            np.concatenate([beat_transient_88, beat_superflux48], axis=-1)
            if beat_transient_88 is not None and beat_superflux48 is not None
            else None
        )
        beat_struct_bar = runtime.facade.resolve_facade_hook(
            "stepcovnet.stage1.inference",
            "extract_optional_struct_bar",
            audio_cache.extract_optional_struct_bar,
        )(
            audio_path,
            grid,
            itgpt_model,
            device=target_device,
            use_mert_cache=use_mert_cache,
            mert_layers=mert_layers,
            target_n_beats=int(beat_mert.shape[0]),
            beat_stems48_44k=beat_stems48_44k,
        )
        if target_device.type == "cuda" and audio_cache.needs_struct_bar(itgpt_model):
            # struct_bar can reload MuQ onto CUDA when .muq.npy was not cached.
            ssl_features.offload_ssl_models_to_cpu()
        beat_act_by_nf = runtime.facade.resolve_facade_hook(
            "stepcovnet.stage1.inference",
            "extract_optional_beat_this_act",
            audio_cache.extract_optional_beat_this_act,
        )(audio_path, grid, itgpt_model, device=target_device)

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
    if beat_transient_48 is not None:
        predict_fn_kw["beat_transient_48"] = beat_transient_48
    if beat_transient_84 is not None:
        predict_fn_kw["beat_transient_84"] = beat_transient_84
    if beat_transient_88 is not None:
        predict_fn_kw["beat_transient_88"] = beat_transient_88
    if beat_transient_92 is not None:
        predict_fn_kw["beat_transient_92"] = beat_transient_92
    if beat_struct_bar is not None:
        predict_fn_kw["beat_struct_bar"] = beat_struct_bar
    if beat_act_by_nf is not None:
        predict_fn_kw["beat_act_by_n_frames"] = beat_act_by_nf
    if out_hold_probs is not None:
        predict_fn_kw["out_hold_probs"] = out_hold_probs
    if out_hold_end_probs is not None:
        predict_fn_kw["out_hold_end_probs"] = out_hold_end_probs
    if out_jump_probs is not None:
        predict_fn_kw["out_jump_probs"] = out_jump_probs
    if out_slot_probs is not None:
        predict_fn_kw["out_slot_probs"] = out_slot_probs
    if s1_shift_tta:
        predict_fn_kw["s1_shift_tta"] = True
    if scale > 0.0:
        predict_fn_kw["subslot_offset_scale"] = scale
    if s1_bar_phase_tta:
        predict_fn_kw["s1_bar_phase_tta"] = True
    if intro_preroll > 0:
        predict_fn_kw["s1_intro_preroll_beats"] = intro_preroll
    if (intro_preroll > 0 or intro_thr is not None) and rms_env is not None:
        predict_fn_kw["rms_env"] = rms_env
    if intro_thr is not None:
        predict_fn_kw["s1_intro_threshold"] = intro_thr
    if blend_w > 0.0:
        predict_fn_kw["s1_beat_vocab_blend_weight"] = blend_w
    if hmm_alpha > 0.0:
        predict_fn_kw["s1_beat_hmm_alpha"] = hmm_alpha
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
    if phrase_alpha > 0.0:
        predict_fn_kw["s1_phrase_consistency_alpha"] = phrase_alpha
        predict_fn_kw["s1_phrase_consistency_sim_threshold"] = phrase_sim_thr
    onset_times = runtime.facade.resolve_facade_hook(
        "stepcovnet.stage1.inference",
        "predict_itgpt_onsets_for_mert",
        predict_mert.predict_itgpt_onsets_for_mert,
    )(
        pathlib.Path(audio_path).stem,
        beat_mert,
        grid,
        itgpt_model,
        **predict_fn_kw,
    )
    onset_times = decoding.apply_silence_and_quiet_gates(
        onset_times,
        audio_path,
        rms_env=rms_env,
        filter_silence=filter_silence,
        quiet_rel_db=quiet_rel_db,
        quiet_window_sec=quiet_win,
        out_hold_probs=out_hold_probs,
        out_hold_end_probs=out_hold_end_probs,
        out_jump_probs=out_jump_probs,
        out_slot_probs=out_slot_probs,
    )
    return onset_times, grid


def _build_pack_preset_specs(
    difficulties: collections.abc.Sequence[loaders.DifficultyPreset],
    adj_grid: beat_grid_mod.BeatGrid,
    *,
    orig_n_beats: int,
    n_beats: int,
    riff_boost_strength: float,
    out_target_densities: dict[str, float] | None,
) -> tuple[
    list[int],
    list[tuple[str, int, np.ndarray, np.ndarray]],
    dict[int, int],
    tuple[tuple[int, int], ...],
    np.ndarray,
]:
    """Build per-preset conditioning streams, dummy slots, and cache signature."""
    per_beat_bpm = adj_grid.per_beat_bpm()[:n_beats]
    streams: list[np.ndarray] = []
    dummy_slots_list: list[np.ndarray] = []
    target_n_steps_list: list[int] = []
    for preset in difficulties:
        eff_density = preset.resolve_target_density(adj_grid.bpm)
        if out_target_densities is not None:
            out_target_densities[preset.name] = float(eff_density)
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
    preset_sig_list: list[tuple[int, int]] = [
        (int(preset.meter), int(target_n_steps_list[p_idx]))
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
            preset_sig_list.append((int(hi_meter), int(hi_steps)))
    return (
        target_n_steps_list,
        pack_preset_specs,
        extra_riff_idx,
        tuple(preset_sig_list),
        per_beat_bpm,
    )


def _extract_raw_pack_features(
    audio_path: str,
    grid: beat_grid_mod.BeatGrid,
    extract_model: Any,
    *,
    mert_layers: tuple[int, ...],
    mert_cache_suffix: str,
    target_device: torch.device,
    use_mert_cache: bool,
    ssl_out_dtype: type,
    vocal_boost_strength: float,
) -> tuple[
    np.ndarray,
    dict[int, np.ndarray],
    dict[tuple[str, int], np.ndarray],
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    dict[int, np.ndarray] | None,
]:
    """Extract beat-synced SSL, transient, stem, accomp_hpss, superflux, struct_bar, and Beat This! tensors."""
    extract_cm = (
        audio_cache.song_phase1_cache_scope()
        if (
            (
                audio_cache.needs_struct_bar(extract_model)
                or audio_cache.needs_accomp_hpss48_transient(extract_model)
                or audio_cache.needs_superflux48_transient(extract_model)
            )
            and audio_cache.get_active_phase1_audio_cache() is None
        )
        else contextlib.nullcontext()
    )
    with extract_cm:
        beat_mert, beat_mert_by_nf, beat_mert_by_suffix_nf = (
            runtime.facade.resolve_facade_hook(
                "stepcovnet.stage1.inference",
                "prepare_beat_ssl_for_onset_model",
                audio_cache.prepare_beat_ssl_for_onset_model,
            )(
                audio_path,
                grid,
                extract_model,
                mert_layers=mert_layers,
                mert_cache_suffix=mert_cache_suffix,
                device="cuda" if target_device.type == "cuda" else "cpu",
                use_mert_cache=use_mert_cache,
                out_dtype=ssl_out_dtype,
            )
        )
        if target_device.type == "cuda" and _needs_post_ssl_gpu_extractors(
            extract_model, vocal_boost_strength=vocal_boost_strength
        ):
            # Move any CUDA-resident SSL backbone to host RAM (no disk eviction)
            # before spectral48/HDemucs/HPSS allocate cuFFT & separation buffers.
            ssl_features.offload_ssl_models_to_cpu()
        beat_transient = runtime.facade.resolve_facade_hook(
            "stepcovnet.stage1.inference",
            "extract_optional_spectral48",
            audio_cache.extract_optional_spectral48,
        )(audio_path, grid, extract_model, device=target_device)
        beat_stems48 = runtime.facade.resolve_facade_hook(
            "stepcovnet.stage1.inference",
            "extract_optional_stems48",
            audio_cache.extract_optional_stems48,
        )(audio_path, grid, extract_model, device=target_device)
        if (
            vocal_boost_strength > 0.0
            and beat_stems48 is None
            and pathlib.Path(audio_path).is_file()
        ):
            beat_stems48 = stems48_mod.compute_beat_synced_stems48_features(
                audio_path, grid.beat_times_with_end, device=target_device
            ).astype(np.float32)
        beat_transient_48 = audio_cache.extract_optional_spectral48_44k(
            audio_path, grid, extract_model, device=target_device
        )
        beat_stems48_44k = audio_cache.extract_optional_stems48_44k(
            audio_path,
            grid,
            extract_model,
            device=target_device,
            use_mert_cache=use_mert_cache,
        )
        beat_accomp_hpss48 = audio_cache.extract_optional_accomp_hpss48(
            audio_path,
            grid,
            extract_model,
            device=target_device,
            use_mert_cache=use_mert_cache,
        )
        beat_superflux48 = audio_cache.extract_optional_superflux48(
            audio_path,
            grid,
            extract_model,
            device=target_device,
            use_mert_cache=use_mert_cache,
        )
        beat_struct_bar = runtime.facade.resolve_facade_hook(
            "stepcovnet.stage1.inference",
            "extract_optional_struct_bar",
            audio_cache.extract_optional_struct_bar,
        )(
            audio_path,
            grid,
            extract_model,
            device=target_device,
            use_mert_cache=use_mert_cache,
            mert_layers=mert_layers,
            target_n_beats=int(beat_mert.shape[0]),
            beat_stems48_44k=beat_stems48_44k,
        )
        if target_device.type == "cuda" and audio_cache.needs_struct_bar(extract_model):
            # struct_bar can reload MuQ onto CUDA when .muq.npy was not cached.
            ssl_features.offload_ssl_models_to_cpu()
        beat_act_by_nf = runtime.facade.resolve_facade_hook(
            "stepcovnet.stage1.inference",
            "extract_optional_beat_this_act",
            audio_cache.extract_optional_beat_this_act,
        )(audio_path, grid, extract_model, device=target_device)
    return (
        beat_mert,
        beat_mert_by_nf,
        beat_mert_by_suffix_nf,
        beat_transient,
        beat_stems48,
        beat_transient_48,
        beat_stems48_44k,
        beat_accomp_hpss48,
        beat_superflux48,
        beat_struct_bar,
        beat_act_by_nf,
    )


def _align_raw_pack_features(
    beat_mert: np.ndarray,
    beat_mert_by_nf: dict[int, np.ndarray],
    beat_mert_by_suffix_nf: dict[tuple[str, int], np.ndarray],
    beat_transient: np.ndarray | None,
    beat_stems48: np.ndarray | None,
    beat_transient_48: np.ndarray | None,
    beat_stems48_44k: np.ndarray | None,
    beat_accomp_hpss48: np.ndarray | None,
    beat_superflux48: np.ndarray | None,
    beat_struct_bar: np.ndarray | None,
    beat_act_by_nf: dict[int, np.ndarray] | None,
    *,
    trim_start: int,
    left_pad: int,
) -> tuple[
    np.ndarray,
    dict[int, np.ndarray],
    dict[tuple[str, int], np.ndarray],
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    dict[int, np.ndarray],
]:
    """Apply downbeat trim/pad alignment and concatenate combined transient streams."""
    adj_beat_mert = decoding.apply_beat_trim_or_pad(
        beat_mert, trim_start=trim_start, left_pad=left_pad
    )
    aligned_by_nf = {
        nf: decoding.apply_beat_trim_or_pad(
            arr, trim_start=trim_start, left_pad=left_pad
        )
        for nf, arr in beat_mert_by_nf.items()
    }
    aligned_by_suffix_nf = {
        key: decoding.apply_beat_trim_or_pad(
            arr, trim_start=trim_start, left_pad=left_pad
        )
        for key, arr in beat_mert_by_suffix_nf.items()
    }
    adj_transient = (
        decoding.apply_beat_trim_or_pad(
            beat_transient, trim_start=trim_start, left_pad=left_pad
        )
        if beat_transient is not None
        else None
    )
    adj_stems48 = (
        decoding.apply_beat_trim_or_pad(
            beat_stems48, trim_start=trim_start, left_pad=left_pad
        )
        if beat_stems48 is not None
        else None
    )
    adj_transient_56 = (
        np.concatenate([adj_transient, adj_stems48], axis=-1)
        if adj_transient is not None and adj_stems48 is not None
        else None
    )
    adj_transient_48 = (
        decoding.apply_beat_trim_or_pad(
            beat_transient_48, trim_start=trim_start, left_pad=left_pad
        )
        if beat_transient_48 is not None
        else None
    )
    adj_stems48_44k = (
        decoding.apply_beat_trim_or_pad(
            beat_stems48_44k, trim_start=trim_start, left_pad=left_pad
        )
        if beat_stems48_44k is not None
        else None
    )
    adj_transient_84 = (
        np.concatenate([adj_transient_48, adj_stems48_44k], axis=-1)
        if adj_transient_48 is not None and adj_stems48_44k is not None
        else None
    )
    adj_accomp_hpss48 = (
        decoding.apply_beat_trim_or_pad(
            beat_accomp_hpss48, trim_start=trim_start, left_pad=left_pad
        )
        if beat_accomp_hpss48 is not None
        else None
    )
    adj_transient_88 = (
        np.concatenate([adj_transient_84, adj_accomp_hpss48], axis=-1)
        if adj_transient_84 is not None and adj_accomp_hpss48 is not None
        else None
    )
    adj_superflux48 = (
        decoding.apply_beat_trim_or_pad(
            beat_superflux48, trim_start=trim_start, left_pad=left_pad
        )
        if beat_superflux48 is not None
        else None
    )
    adj_transient_92 = (
        np.concatenate([adj_transient_88, adj_superflux48], axis=-1)
        if adj_transient_88 is not None and adj_superflux48 is not None
        else None
    )
    adj_struct_bar = (
        decoding.apply_beat_trim_or_pad(
            beat_struct_bar, trim_start=trim_start, left_pad=left_pad
        )
        if beat_struct_bar is not None
        else None
    )
    aligned_act_by_nf = (
        {
            nf: decoding.apply_beat_trim_or_pad(
                arr, trim_start=trim_start, left_pad=left_pad
            )
            for nf, arr in beat_act_by_nf.items()
        }
        if beat_act_by_nf is not None
        else {}
    )
    return (
        adj_beat_mert,
        aligned_by_nf,
        aligned_by_suffix_nf,
        adj_transient,
        adj_stems48,
        adj_transient_56,
        adj_transient_48,
        adj_stems48_44k,
        adj_transient_84,
        adj_transient_88,
        adj_transient_92,
        adj_struct_bar,
        aligned_act_by_nf,
    )


def predict_itgpt_pack_from_audio(
    audio_path: str,
    itgpt_model: Any,
    *,
    difficulties: collections.abc.Sequence[
        loaders.DifficultyPreset
    ] = loaders.DEFAULT_DIFFICULTY_PACK,
    beat_grid: beat_grid_mod.BeatGrid | None = None,
    beat_tracker: str = beat_grid_mod.TRACKER_AUTO,
    snap_beats: bool = False,
    fallback_bpm: float | None = None,
    threshold: float = 0.5,
    max_beats: int | None = None,
    mert_layers: tuple[int, ...] = beat_grid_mod.DEFAULT_MERT_LAYERS,
    mert_cache_suffix: str = beat_grid_mod.DEFAULT_MERT_CACHE_SUFFIX,
    use_mert_cache: bool = True,
    device: str | torch.device | None = None,
    filter_silence: bool = True,
    out_hold_probs: dict[str, np.ndarray] | None = None,
    out_hold_end_probs: dict[str, np.ndarray] | None = None,
    out_jump_probs: dict[str, np.ndarray] | None = None,
    out_slot_probs: dict[str, np.ndarray] | None = None,
    out_slot_prob_grids: dict[str, np.ndarray] | None = None,
    out_raw_decode_context: dict[str, Any] | None = None,
    query_times_by_difficulty: collections.abc.Mapping[str, np.ndarray] | None = None,
    s1_shift_tta: bool = False,
    subslot_offset_scale: float = 0.0,
    s1_bar_phase_tta: bool = False,
    s1_intro_preroll_beats: int = decoding.DEFAULT_S1_INTRO_PREROLL_BEATS,
    s1_intro_threshold: float | None = None,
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
    s1_phrase_consistency_alpha: float = 0.0,
    s1_phrase_consistency_sim_threshold: float = phrase_consistency.DEFAULT_PHRASE_SIM_THRESHOLD,
    use_audio_density_prior: bool = True,
    out_target_densities: dict[str, float] | None = None,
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
    scale = loaders.validate_subslot_offset_scale(subslot_offset_scale)
    intro_preroll = decoding.validate_s1_intro_preroll_beats(s1_intro_preroll_beats)
    intro_thr = decoding.validate_s1_intro_threshold(s1_intro_threshold)
    blend_w, hmm_alpha = decoding.validate_s1_blend_and_hmm(
        s1_beat_vocab_blend_weight, s1_beat_hmm_alpha
    )
    card_w = decoding.validate_s1_beat_card_weight(s1_beat_card_weight)
    clamp_band, clamp_max_shift, gap4_nms_cap = (
        decoding.validate_s1_density_clamp_and_nms(
            s1_density_clamp_band,
            s1_density_clamp_max_shift,
            s1_gap4_nms_prob_cap,
        )
    )
    quiet_rel_db, quiet_win = decoding.validate_s1_quiet_gate(
        s1_quiet_rel_db, s1_quiet_window_sec
    )
    riff_boost_strength = riff_boost.validate_s1_riff_boost(s1_riff_boost)
    vocal_boost_strength = vocal_boost.validate_s1_vocal_boost(s1_vocal_boost)
    phrase_alpha, phrase_sim_thr = phrase_consistency.validate_s1_phrase_consistency(
        s1_phrase_consistency_alpha, s1_phrase_consistency_sim_threshold
    )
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
    est_kw: dict[str, Any] = {
        "tracker": beat_tracker,
        "device": target_device,
        "snap_to_onsets": snap_beats,
    }
    if fallback_bpm is not None:
        est_kw["fallback_bpm"] = float(fallback_bpm)
    grid = (
        beat_grid
        if beat_grid is not None
        else beat_grid_mod.resolve_facade_hook(
            "estimate_beats", regularize.estimate_beats
        )(audio_path, **est_kw)
    )
    rms_env: tuple[np.ndarray, np.ndarray, float] | None = None
    if (
        filter_silence
        or quiet_rel_db is not None
        or intro_preroll > 0
        or intro_thr is not None
    ):
        phase1_cache = audio_cache.get_active_phase1_audio_cache()
        if phase1_cache is not None:
            rms_cache = phase1_cache["rms_env"]
            if str(audio_path) not in rms_cache:
                rms_cache[str(audio_path)] = onset_envelope.load_audio_rms_envelope(
                    audio_path
                )
            rms_env = rms_cache[str(audio_path)]
        else:
            rms_env = onset_envelope.load_audio_rms_envelope(audio_path)
    is_ensemble = isinstance(itgpt_model, loaders.OnsetEnsembleModelWrapper)
    active_combiner = getattr(itgpt_model, "combiner", None) if is_ensemble else None
    ens_weights: tuple[float, ...] = ()
    ens_hold_weights: tuple[float, ...] = ()
    ens_jump_weights: tuple[float, ...] = ()
    ens_intro_weights: tuple[float, ...] | None = None
    intro_beats = loaders.DEFAULT_INTRO_BEATS
    he_pool_flags: tuple[bool, ...] = ()
    off_pool_flags: tuple[bool, ...] = ()
    vocab_pool_flags: tuple[bool, ...] = ()
    ens_hmm_params: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    defer_hmm_to_ensemble = False
    member_queries: list[member_cache.MemberCacheQuery] = []
    if is_ensemble:
        ens_weights, ens_hold_weights = ensemble.resolve_ensemble_member_weights(
            itgpt_model
        )
        ens_jump_weights = ensemble.resolve_ensemble_jump_weights(itgpt_model)
        ens_intro_weights = ensemble.resolve_ensemble_intro_weights(itgpt_model)
        intro_beats = int(
            getattr(itgpt_model, "intro_beats", loaders.DEFAULT_INTRO_BEATS)
        )
        he_pool_flags = ensemble.hold_end_pool_member_flags(
            itgpt_model.models, ens_hold_weights
        )
        off_pool_flags = ensemble.subslot_offset_pool_member_flags(
            itgpt_model.models, ens_weights
        )
        vocab_pool_flags = ensemble.vocab_blend_member_flags(
            itgpt_model.models, ens_weights
        )
        ens_hmm_params = (
            ensemble.resolve_ensemble_hmm_params(
                itgpt_model.models, resolved_hmm_params
            )
            if hmm_alpha > 0.0
            else None
        )
        defer_hmm_to_ensemble = bool(hmm_alpha > 0.0 and ens_hmm_params is not None)
        for m_idx, (
            member,
            weight,
            hold_weight,
            jump_weight,
            intro_weight,
            he_pool_ok,
            off_pool_ok,
            vocab_ok,
        ) in enumerate(
            zip(
                itgpt_model.models,
                ens_weights,
                ens_hold_weights,
                ens_jump_weights,
                (
                    ens_intro_weights
                    if ens_intro_weights is not None
                    else (0.0,) * len(itgpt_model.models)
                ),
                he_pool_flags,
                off_pool_flags,
                vocab_pool_flags,
                strict=True,
            )
        ):
            w_slot = float(weight)
            w_hold = float(hold_weight)
            w_jump = float(jump_weight)
            w_intro = float(intro_weight) if ens_intro_weights is not None else 0.0
            need_hold = (out_hold_probs is not None and w_hold > 0.0) or (
                out_hold_end_probs is not None and w_hold > 0.0 and he_pool_ok
            )
            need_jump = out_jump_probs is not None and w_jump > 0.0
            if (
                active_combiner is None
                and w_slot <= 0.0
                and w_intro <= 0.0
                and not need_hold
                and not need_jump
            ):
                continue
            member_queries.append(
                member_cache.MemberCacheQuery(
                    member_idx=m_idx,
                    member=member,
                    want_hold=need_hold,
                    want_subslot=bool(
                        off_pool_ok
                        and (scale > 0.0 or out_raw_decode_context is not None)
                    ),
                    want_card=bool(
                        defer_hmm_to_ensemble and card_w > 0.0 and w_slot > 0.0
                    ),
                    want_trans=bool(defer_hmm_to_ensemble and w_slot > 0.0),
                    want_jump=need_jump,
                    run_member_hmm=(not defer_hmm_to_ensemble),
                    run_member_vocab_blend=vocab_ok,
                    need_audio_nz=bool(
                        (defer_hmm_to_ensemble or active_combiner is not None)
                        and m_idx == 0
                    ),
                )
            )
    else:
        member_queries.append(
            member_cache.MemberCacheQuery(
                member_idx=0,
                member=itgpt_model,
                want_hold=(
                    out_hold_probs is not None or out_hold_end_probs is not None
                ),
                want_subslot=(scale > 0.0 or out_raw_decode_context is not None),
                want_card=False,
                want_trans=False,
                want_jump=(
                    out_jump_probs is not None
                    and loaders.onset_model_supports_jump_probs(itgpt_model)
                ),
                run_member_hmm=True,
                run_member_vocab_blend=True,
                need_audio_nz=False,
            )
        )

    active_member_scope = member_cache.get_active_member_cache()
    can_preprobe = (
        active_member_scope is not None
        and vocal_boost_strength == 0.0
        and phrase_alpha == 0.0
        and out_raw_decode_context is None
        and not (
            use_audio_density_prior
            and tuple(difficulties) == loaders.DEFAULT_DIFFICULTY_PACK
        )
        and int(grid.n_beats) > 0
        and bool(member_queries)
    )
    cache_probe: member_cache.MemberCacheProbe | None = None
    cached_audio_nz: np.ndarray | None = None
    skip_feature_extraction = False
    extract_model: Any = itgpt_model
    extract_indices: list[int] = []
    orig_n_beats = 0
    n_beats = 0
    trim_start = 0
    left_pad = 0
    adj_grid = grid
    min_time_sec: float | None = None
    leading_silent_bars = 0
    intro_splice_beats = decoding.DEFAULT_S1_INTRO_THRESHOLD_BEATS
    target_n_steps_list: list[int] = []
    pack_preset_specs: list[tuple[str, int, np.ndarray, np.ndarray]] = []
    extra_riff_idx: dict[int, int] = {}
    if can_preprobe and active_member_scope is not None:
        orig_n_beats = int(grid.n_beats)
        trim_start, left_pad, adj_grid, min_time_sec = (
            decoding.compute_downbeat_phase_adjustment(orig_n_beats, grid)
        )
        leading_silent_bars = (
            decoding.count_leading_silent_bars(adj_grid, rms_env, left_pad=left_pad)
            if (intro_preroll > 0 or intro_thr is not None)
            else 0
        )
        intro_splice_beats = (
            decoding.DEFAULT_S1_INTRO_THRESHOLD_BEATS + left_pad + leading_silent_bars
        )
        n_beats = max(0, orig_n_beats - trim_start + left_pad)
        (
            target_n_steps_list,
            pack_preset_specs,
            extra_riff_idx,
            preset_sig,
            per_beat_bpm,
        ) = _build_pack_preset_specs(
            difficulties,
            adj_grid,
            orig_n_beats=orig_n_beats,
            n_beats=n_beats,
            riff_boost_strength=riff_boost_strength,
            out_target_densities=out_target_densities,
        )
        cache_probe = member_cache.probe_member_cache(
            active_member_scope.cache_dir,
            itgpt_model=itgpt_model,
            queries=member_queries,
            audio_path=audio_path,
            adj_beat_times_with_end=adj_grid.beat_times_with_end,
            per_beat_bpm=per_beat_bpm,
            orig_n_beats=orig_n_beats,
            n_beats=n_beats,
            preset_sig=preset_sig,
            max_beats=max_beats,
            amp_dtype=s1_amp_dtype,
            s1_shift_tta=s1_shift_tta,
            s1_bar_phase_tta=s1_bar_phase_tta,
            s1_intro_preroll_beats=intro_preroll,
            s1_intro_splice_beats=(intro_splice_beats if intro_preroll > 0 else None),
            blend_w=blend_w,
            hmm_alpha=hmm_alpha,
            card_w=card_w,
            resolved_hmm_params=resolved_hmm_params,
            mert_layers=mert_layers,
            mert_cache_suffix=mert_cache_suffix,
            grid_tracker=str(getattr(grid, "tracker", "")),
            use_mert_cache=use_mert_cache,
        )
        if is_ensemble and 0 in cache_probe.hits:
            cached_audio_nz = cache_probe.hits[0].audio_nz
        extract_indices = list(cache_probe.missed_indices)
        if (
            is_ensemble
            and (defer_hmm_to_ensemble or active_combiner is not None)
            and cached_audio_nz is None
            and 0 not in extract_indices
        ):
            extract_indices = [0, *extract_indices]
        if not extract_indices:
            skip_feature_extraction = True
        elif is_ensemble and len(extract_indices) < len(itgpt_model.models):
            extract_model = loaders.OnsetEnsembleModelWrapper(
                models=tuple(itgpt_model.models[i] for i in extract_indices),
                weights=tuple(1.0 / len(extract_indices) for _ in extract_indices),
            )

    song_key = pathlib.Path(audio_path).stem
    adj_beat_mert: np.ndarray = np.empty((0, 0, 0), dtype=np.float32)
    aligned_by_nf: dict[int, np.ndarray] = {}
    aligned_by_suffix_nf: dict[tuple[str, int], np.ndarray] = {}
    adj_transient: np.ndarray | None = None
    adj_stems48: np.ndarray | None = None
    adj_transient_56: np.ndarray | None = None
    adj_transient_48: np.ndarray | None = None
    adj_stems48_44k: np.ndarray | None = None
    adj_transient_84: np.ndarray | None = None
    adj_transient_88: np.ndarray | None = None
    adj_transient_92: np.ndarray | None = None
    adj_struct_bar: np.ndarray | None = None
    aligned_act_by_nf: dict[int, np.ndarray] = {}
    if not skip_feature_extraction:
        (
            beat_mert,
            beat_mert_by_nf,
            beat_mert_by_suffix_nf,
            beat_transient,
            beat_stems48,
            beat_transient_48,
            beat_stems48_44k,
            beat_accomp_hpss48,
            beat_superflux48,
            beat_struct_bar,
            beat_act_by_nf,
        ) = _extract_raw_pack_features(
            audio_path,
            grid,
            extract_model,
            mert_layers=mert_layers,
            mert_cache_suffix=mert_cache_suffix,
            target_device=target_device,
            use_mert_cache=use_mert_cache,
            ssl_out_dtype=ssl_out_dtype,
            vocal_boost_strength=vocal_boost_strength,
        )
        actual_orig_n_beats = int(beat_mert.shape[0])
        if (
            can_preprobe
            and is_ensemble
            and extract_model is not itgpt_model
            and actual_orig_n_beats != orig_n_beats
        ):
            # Subset extraction diverged in beat count from grid.n_beats; re-extract
            # the full ensemble first so canonical beat length (member 0) and every
            # member's features match uncached execution before alignment/keying.
            extract_model = itgpt_model
            (
                beat_mert,
                beat_mert_by_nf,
                beat_mert_by_suffix_nf,
                beat_transient,
                beat_stems48,
                beat_transient_48,
                beat_stems48_44k,
                beat_accomp_hpss48,
                beat_superflux48,
                beat_struct_bar,
                beat_act_by_nf,
            ) = _extract_raw_pack_features(
                audio_path,
                grid,
                itgpt_model,
                mert_layers=mert_layers,
                mert_cache_suffix=mert_cache_suffix,
                target_device=target_device,
                use_mert_cache=use_mert_cache,
                ssl_out_dtype=ssl_out_dtype,
                vocal_boost_strength=vocal_boost_strength,
            )
            actual_orig_n_beats = int(beat_mert.shape[0])
        need_post_specs = (not can_preprobe) or (actual_orig_n_beats != orig_n_beats)
        if need_post_specs:
            orig_n_beats = actual_orig_n_beats
            trim_start, left_pad, adj_grid, min_time_sec = (
                decoding.compute_downbeat_phase_adjustment(orig_n_beats, grid)
            )
        (
            adj_beat_mert,
            aligned_by_nf,
            aligned_by_suffix_nf,
            adj_transient,
            adj_stems48,
            adj_transient_56,
            adj_transient_48,
            adj_stems48_44k,
            adj_transient_84,
            adj_transient_88,
            adj_transient_92,
            adj_struct_bar,
            aligned_act_by_nf,
        ) = _align_raw_pack_features(
            beat_mert,
            beat_mert_by_nf,
            beat_mert_by_suffix_nf,
            beat_transient,
            beat_stems48,
            beat_transient_48,
            beat_stems48_44k,
            beat_accomp_hpss48,
            beat_superflux48,
            beat_struct_bar,
            beat_act_by_nf,
            trim_start=trim_start,
            left_pad=left_pad,
        )

        if (
            use_audio_density_prior
            and tuple(difficulties) == loaders.DEFAULT_DIFFICULTY_PACK
        ):
            audio_mult = (
                density_prior.predict_density_multiplier(
                    audio_path, bpm=float(adj_grid.bpm)
                )
                if pathlib.Path(audio_path).is_file()
                else None
            )
            if audio_mult is not None:
                difficulties = density_prior.scale_difficulty_pack_with_multiplier(
                    difficulties, audio_mult
                )
            else:
                fallback_transient = beat_transient
                if (
                    fallback_transient is None
                    and audio_cache.needs_spectral48_44k_transient(itgpt_model)
                    and pathlib.Path(audio_path).is_file()
                ):
                    if target_device.type == "cuda":
                        ssl_features.offload_ssl_models_to_cpu()
                    fallback_transient = (
                        spectral48_mod.compute_beat_synced_spectral48_features(
                            audio_path, grid.beat_times_with_end, device=target_device
                        ).astype(np.float32)
                    )
                if fallback_transient is not None:
                    difficulties = density_prior.adapt_difficulty_pack(
                        difficulties, fallback_transient, float(adj_grid.bpm)
                    )

        if need_post_specs:
            leading_silent_bars = (
                decoding.count_leading_silent_bars(adj_grid, rms_env, left_pad=left_pad)
                if (intro_preroll > 0 or intro_thr is not None)
                else 0
            )
            intro_splice_beats = (
                decoding.DEFAULT_S1_INTRO_THRESHOLD_BEATS
                + left_pad
                + leading_silent_bars
            )
            n_beats = int(adj_beat_mert.shape[0])
            (
                target_n_steps_list,
                pack_preset_specs,
                extra_riff_idx,
                preset_sig,
                per_beat_bpm,
            ) = _build_pack_preset_specs(
                difficulties,
                adj_grid,
                orig_n_beats=orig_n_beats,
                n_beats=n_beats,
                riff_boost_strength=riff_boost_strength,
                out_target_densities=out_target_densities,
            )
            if active_member_scope is not None and member_queries:
                cache_probe = member_cache.probe_member_cache(
                    active_member_scope.cache_dir,
                    itgpt_model=itgpt_model,
                    queries=member_queries,
                    audio_path=audio_path,
                    adj_beat_times_with_end=adj_grid.beat_times_with_end,
                    per_beat_bpm=per_beat_bpm,
                    orig_n_beats=orig_n_beats,
                    n_beats=n_beats,
                    preset_sig=preset_sig,
                    max_beats=max_beats,
                    amp_dtype=s1_amp_dtype,
                    s1_shift_tta=s1_shift_tta,
                    s1_bar_phase_tta=s1_bar_phase_tta,
                    s1_intro_preroll_beats=intro_preroll,
                    s1_intro_splice_beats=(
                        intro_splice_beats if intro_preroll > 0 else None
                    ),
                    blend_w=blend_w,
                    hmm_alpha=hmm_alpha,
                    card_w=card_w,
                    resolved_hmm_params=resolved_hmm_params,
                    mert_layers=mert_layers,
                    mert_cache_suffix=mert_cache_suffix,
                    grid_tracker=str(getattr(grid, "tracker", "")),
                    use_mert_cache=use_mert_cache,
                )
                cached_audio_nz = (
                    cache_probe.hits[0].audio_nz
                    if (is_ensemble and 0 in cache_probe.hits)
                    else None
                )
    base_cache_hits: dict[int, member_cache.CachedMemberPack] = {}
    if (
        intro_preroll > 0
        and active_member_scope is not None
        and cache_probe is not None
        and cache_probe.missed_indices
    ):
        missed_set = set(cache_probe.missed_indices)
        missed_queries = [q for q in member_queries if q.member_idx in missed_set]
        base_probe = member_cache.probe_member_cache(
            active_member_scope.cache_dir,
            itgpt_model=itgpt_model,
            queries=missed_queries,
            audio_path=audio_path,
            adj_beat_times_with_end=adj_grid.beat_times_with_end,
            per_beat_bpm=per_beat_bpm,
            orig_n_beats=orig_n_beats,
            n_beats=n_beats,
            preset_sig=preset_sig,
            max_beats=max_beats,
            amp_dtype=s1_amp_dtype,
            s1_shift_tta=s1_shift_tta,
            s1_bar_phase_tta=s1_bar_phase_tta,
            s1_intro_preroll_beats=0,
            blend_w=blend_w,
            hmm_alpha=hmm_alpha,
            card_w=card_w,
            resolved_hmm_params=resolved_hmm_params,
            mert_layers=mert_layers,
            mert_cache_suffix=mert_cache_suffix,
            grid_tracker=str(getattr(grid, "tracker", "")),
            use_mert_cache=use_mert_cache,
        )
        base_cache_hits = base_probe.hits

    def _populate_cached_hmm_aux(
        hit: member_cache.CachedMemberPack,
        target_aux: dict[str, list[np.ndarray]] | None,
        *,
        want_card: bool,
        want_trans: bool,
        want_jump: bool,
    ) -> None:
        if target_aux is None:
            return
        if want_card and hit.card is not None:
            target_aux["beat_card_logits"] = hit.card
        if want_trans and hit.trans is not None:
            target_aux["beat_transition_probs"] = hit.trans
        if want_jump and hit.jump is not None:
            target_aux["jump_probs"] = hit.jump

    shared_inputs_cache: (
        dict[
            tuple[Any, ...],
            tuple[dict[str, torch.Tensor], torch.Tensor, tuple[Any, ...]],
        ]
        | None
    ) = (
        ensemble.make_shared_inputs_cache(target_device)
        if (not s1_shift_tta and not s1_bar_phase_tta)
        else None
    )

    def _predict_member_pack(
        member_model: Any,
        member_mert: np.ndarray,
        member_transient: np.ndarray | None,
        member_beat_act: np.ndarray | None = None,
        member_struct_bar: np.ndarray | None = None,
        *,
        want_hold_flag: bool = True,
        want_subslot_flag: bool = True,
        want_card_flag: bool = False,
        want_trans_flag: bool = False,
        want_jump_flag: bool = False,
        run_member_hmm: bool = True,
        run_member_vocab_blend: bool = True,
        out_hmm_aux: dict[str, list[np.ndarray]] | None = None,
        precomputed_base: (
            tuple[
                list[np.ndarray],
                list[np.ndarray] | None,
                list[np.ndarray] | None,
                list[np.ndarray] | None,
            ]
            | None
        ) = None,
    ) -> tuple[
        list[np.ndarray],
        list[np.ndarray] | None,
        list[np.ndarray] | None,
        list[np.ndarray] | None,
    ]:
        hold_sentinel = (
            out_hold_probs if out_hold_probs is not None else out_hold_end_probs
        )
        pmp_kw: dict[str, Any] = {}
        if intro_preroll > 0:
            pmp_kw["s1_intro_preroll_beats"] = intro_preroll
            pmp_kw["s1_intro_splice_beats"] = intro_splice_beats
            if precomputed_base is not None:
                pmp_kw["precomputed_base"] = precomputed_base
        return ensemble.predict_member_presets(
            member_model,
            song_key=song_key,
            preset_specs=pack_preset_specs,
            member_mert=member_mert,
            member_transient=member_transient,
            member_beat_act=member_beat_act,
            member_struct_bar=member_struct_bar,
            max_beats=max_beats,
            device=target_device,
            amp_dtype=s1_amp_dtype,
            out_hold_probs=(hold_sentinel if want_hold_flag else None),
            scale=scale,
            s1_shift_tta=s1_shift_tta,
            s1_bar_phase_tta=s1_bar_phase_tta,
            blend_w=blend_w,
            **pmp_kw,
            hmm_alpha=hmm_alpha,
            beat_hmm_params=resolved_hmm_params,
            use_pack_batch_for_module=True,
            card_w=card_w,
            want_subslot_flag=want_subslot_flag,
            force_subslot_offset=(out_raw_decode_context is not None),
            want_card_flag=want_card_flag,
            want_trans_flag=want_trans_flag,
            want_jump_flag=want_jump_flag,
            run_member_hmm=run_member_hmm,
            run_member_vocab_blend=run_member_vocab_blend,
            out_hmm_aux=out_hmm_aux,
            shared_inputs_cache=shared_inputs_cache,
        )

    hs_per_preset: list[np.ndarray] | None = None
    he_per_preset: list[np.ndarray] | None = None
    jump_per_preset: list[np.ndarray] | None = None
    offset_per_preset: list[np.ndarray] | None = None
    if is_ensemble:
        probs_acc_list: list[np.ndarray] | None = None
        combiner_member_probs: list[list[np.ndarray]] | None = (
            [[] for _ in range(len(pack_preset_specs))]
            if active_combiner is not None
            else None
        )
        intro_acc_list: list[np.ndarray] | None = None
        intro_weight_sum = 0.0
        hs_acc_list: list[np.ndarray] | None = None
        hs_weight_sum = 0.0
        he_acc_list: list[np.ndarray] | None = None
        he_weight_sum = 0.0
        jump_acc_list: list[np.ndarray] | None = None
        jump_weight_sum = 0.0
        off_acc_list: list[np.ndarray] | None = None
        off_weight_sum = 0.0
        card_acc_list: list[np.ndarray] | None = None
        card_weight_sum = 0.0
        trans_acc_list: list[np.ndarray] | None = None
        trans_weight_sum = 0.0
        for m_idx, (
            member,
            weight,
            hold_weight,
            jump_weight,
            intro_weight,
            he_pool_ok,
            off_pool_ok,
            vocab_ok,
        ) in enumerate(
            zip(
                itgpt_model.models,
                ens_weights,
                ens_hold_weights,
                ens_jump_weights,
                (
                    ens_intro_weights
                    if ens_intro_weights is not None
                    else (0.0,) * len(itgpt_model.models)
                ),
                he_pool_flags,
                off_pool_flags,
                vocab_pool_flags,
                strict=True,
            )
        ):
            w_slot = float(weight)
            w_hold = float(hold_weight)
            w_jump = float(jump_weight)
            w_intro = float(intro_weight) if ens_intro_weights is not None else 0.0
            need_hs = out_hold_probs is not None and w_hold > 0.0
            need_he = out_hold_end_probs is not None and w_hold > 0.0 and he_pool_ok
            need_hold = need_hs or need_he
            need_jump = out_jump_probs is not None and w_jump > 0.0
            if (
                active_combiner is None
                and w_slot <= 0.0
                and w_intro <= 0.0
                and not need_hold
                and not need_jump
            ):
                continue
            want_card = defer_hmm_to_ensemble and card_w > 0.0 and w_slot > 0.0
            want_trans = defer_hmm_to_ensemble and w_slot > 0.0
            member_hmm_aux: dict[str, list[np.ndarray]] | None = (
                {} if ((defer_hmm_to_ensemble and w_slot > 0.0) or need_jump) else None
            )
            if (
                active_member_scope is not None
                and cache_probe is not None
                and m_idx in cache_probe.hits
            ):
                active_member_scope.hits += 1
                hit = cache_probe.hits[m_idx]
                member_probs_list = hit.probs
                member_hs_list = hit.hs
                member_he_list = hit.he
                member_off_list = hit.off
                _populate_cached_hmm_aux(
                    hit,
                    member_hmm_aux,
                    want_card=want_card,
                    want_trans=want_trans,
                    want_jump=need_jump,
                )
            else:
                member_mert, member_transient, member_beat_act = (
                    ensemble.prepare_member_inputs(
                        member,
                        default_mert_cache_suffix=mert_cache_suffix,
                        aligned_by_suffix_nf=aligned_by_suffix_nf,
                        aligned_by_nf=aligned_by_nf,
                        fallback_beat_mert=adj_beat_mert,
                        beat_transient=adj_transient,
                        beat_transient_56=adj_transient_56,
                        beat_transient_48=adj_transient_48,
                        beat_transient_84=adj_transient_84,
                        beat_transient_88=adj_transient_88,
                        beat_transient_92=adj_transient_92,
                        aligned_act_by_nf=aligned_act_by_nf,
                    )
                )
                member_struct_bar = ensemble.resolve_member_struct_bar(
                    member, adj_struct_bar
                )
                base_hit = base_cache_hits.get(m_idx)
                pre_base = None
                if base_hit is not None:
                    pre_base = (
                        base_hit.probs,
                        base_hit.hs,
                        base_hit.he,
                        base_hit.off,
                    )
                    _populate_cached_hmm_aux(
                        base_hit,
                        member_hmm_aux,
                        want_card=want_card,
                        want_trans=want_trans,
                        want_jump=need_jump,
                    )
                member_probs_list, member_hs_list, member_he_list, member_off_list = (
                    _predict_member_pack(
                        member,
                        member_mert,
                        member_transient,
                        member_beat_act,
                        member_struct_bar,
                        want_hold_flag=need_hold,
                        want_subslot_flag=off_pool_ok,
                        want_card_flag=want_card,
                        want_trans_flag=want_trans,
                        want_jump_flag=need_jump,
                        run_member_hmm=(not defer_hmm_to_ensemble),
                        run_member_vocab_blend=vocab_ok,
                        out_hmm_aux=member_hmm_aux,
                        precomputed_base=pre_base,
                    )
                )
                if (
                    active_member_scope is not None
                    and cache_probe is not None
                    and m_idx in cache_probe.keys
                ):
                    active_member_scope.misses += 1
                    member_cache.save_member_pack_cache(
                        active_member_scope.cache_dir,
                        cache_probe.keys[m_idx],
                        member_cache.CachedMemberPack(
                            probs=member_probs_list,
                            hs=member_hs_list,
                            he=member_he_list,
                            off=member_off_list,
                            card=(
                                member_hmm_aux.get("beat_card_logits")
                                if member_hmm_aux is not None
                                else None
                            ),
                            trans=(
                                member_hmm_aux.get("beat_transition_probs")
                                if member_hmm_aux is not None
                                else None
                            ),
                            jump=(
                                member_hmm_aux.get("jump_probs")
                                if member_hmm_aux is not None
                                else None
                            ),
                            audio_nz=member_cache.compute_audio_nonzero_mask(
                                member_mert
                            ),
                            saved_want_hold=need_hold,
                            saved_want_subslot=bool(
                                off_pool_ok
                                and (scale > 0.0 or out_raw_decode_context is not None)
                            ),
                            saved_want_card=want_card,
                            saved_want_trans=want_trans,
                            saved_want_jump=need_jump,
                        ),
                        existing=cache_probe.partial.get(m_idx),
                    )
            if combiner_member_probs is not None:
                for p_idx, mp in enumerate(member_probs_list):
                    combiner_member_probs[p_idx].append(
                        np.asarray(mp, dtype=np.float32)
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
            if w_intro > 0.0 and intro_beats > 0:
                if intro_acc_list is None:
                    intro_acc_list = [
                        w_intro * np.asarray(mp[:intro_beats], dtype=np.float64)
                        for mp in member_probs_list
                    ]
                else:
                    for p_idx, mp in enumerate(member_probs_list):
                        intro_acc_list[p_idx] += w_intro * np.asarray(
                            mp[:intro_beats], dtype=np.float64
                        )
                intro_weight_sum += w_intro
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
            if need_jump and member_hmm_aux is not None:
                member_jump_list = member_hmm_aux.get("jump_probs")
                if member_jump_list is not None:
                    if jump_acc_list is None:
                        jump_acc_list = [
                            w_jump * np.asarray(mj, dtype=np.float64)
                            for mj in member_jump_list
                        ]
                    else:
                        for p_idx, mj in enumerate(member_jump_list):
                            jump_acc_list[p_idx] += w_jump * np.asarray(
                                mj, dtype=np.float64
                            )
                    jump_weight_sum += w_jump
        if probs_acc_list is None:
            if shared_inputs_cache is not None:
                shared_inputs_cache.clear()
            raise ValueError(
                "OnsetEnsembleModelWrapper must have at least one positive weight"
            )
        if shared_inputs_cache is not None:
            shared_inputs_cache.clear()
        probs_per_preset = [acc.astype(np.float32) for acc in probs_acc_list]
        if active_combiner is not None and combiner_member_probs is not None:
            comb_audio_nz = (
                cached_audio_nz
                if cached_audio_nz is not None
                else (
                    member_cache.compute_audio_nonzero_mask(adj_beat_mert)
                    if adj_beat_mert.size > 0
                    else None
                )
            )
            comb_intro_b0 = (
                int(np.searchsorted(adj_grid.beat_times, float(min_time_sec)))
                if min_time_sec is not None
                else 0
            )
            comb_bpm = (
                float(np.median(per_beat_bpm))
                if per_beat_bpm.size > 0
                else float(adj_grid.bpm)
            )
            riff_parent_by_idx = {
                probe_idx: parent_idx
                for parent_idx, probe_idx in extra_riff_idx.items()
            }
            eff_td_denom = max(float(min(orig_n_beats, n_beats)), 1.0)
            combined_list: list[np.ndarray] = []
            for p_idx, per_m_list in enumerate(combiner_member_probs):
                if p_idx < len(difficulties):
                    p_preset = difficulties[p_idx]
                    p_allowed = loaders.resolve_allowed_slots_for_bpm(
                        p_preset.allowed_slots,
                        float(adj_grid.bpm),
                        difficulty=p_preset.name,
                    )
                    p_td = float(p_preset.resolve_target_density(adj_grid.bpm))
                else:
                    parent_preset = difficulties[riff_parent_by_idx[p_idx]]
                    p_allowed = loaders.resolve_allowed_slots_for_bpm(
                        parent_preset.allowed_slots,
                        float(adj_grid.bpm),
                        difficulty=parent_preset.name,
                    )
                    p_td = (
                        float(
                            np.asarray(
                                pack_preset_specs[p_idx][3], dtype=np.float32
                            ).sum()
                        )
                        / eff_td_denom
                    )
                combined_list.append(
                    active_combiner.combine_probs(
                        np.stack(per_m_list, axis=0),
                        weights=ens_weights,
                        allowed_slots=p_allowed,
                        target_density=p_td,
                        bpm=comb_bpm,
                        intro_b0=comb_intro_b0,
                        audio_nonzero=comb_audio_nz,
                    )
                )
            probs_per_preset = combined_list
        if intro_acc_list is not None and intro_weight_sum > 0.0:
            for p_idx, p_arr in enumerate(probs_per_preset):
                k_intro = int(intro_acc_list[p_idx].shape[0])
                p_arr[:k_intro] = (intro_acc_list[p_idx] / intro_weight_sum).astype(
                    np.float32
                )
        if defer_hmm_to_ensemble and ens_hmm_params is not None:
            audio_nz = (
                cached_audio_nz
                if cached_audio_nz is not None
                else member_cache.compute_audio_nonzero_mask(adj_beat_mert)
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
        if jump_acc_list is not None and jump_weight_sum > 0.0:
            jump_per_preset = [
                (acc / jump_weight_sum).astype(np.float32) for acc in jump_acc_list
            ]
    else:
        single_want_jump = (
            out_jump_probs is not None
            and loaders.onset_model_supports_jump_probs(itgpt_model)
        )
        if (
            active_member_scope is not None
            and cache_probe is not None
            and 0 in cache_probe.hits
        ):
            active_member_scope.hits += 1
            hit = cache_probe.hits[0]
            probs_per_preset = hit.probs
            hs_per_preset = hit.hs
            he_per_preset = hit.he
            offset_per_preset = hit.off
            jump_per_preset = hit.jump if single_want_jump else None
        else:
            single_nf = int(
                getattr(itgpt_model, "n_frames_per_beat", int(adj_beat_mert.shape[1]))
            )
            single_beat_act = (
                aligned_act_by_nf.get(single_nf)
                if audio_cache.single_needs_beat_this_activations(itgpt_model)
                else None
            )
            single_adj_tr = ensemble.resolve_member_transient(
                itgpt_model,
                beat_transient=adj_transient,
                beat_transient_56=adj_transient_56,
                beat_transient_48=adj_transient_48,
                beat_transient_84=adj_transient_84,
                beat_transient_88=adj_transient_88,
                beat_transient_92=adj_transient_92,
            )
            single_adj_sb = ensemble.resolve_member_struct_bar(
                itgpt_model, adj_struct_bar
            )
            single_jump_aux: dict[str, list[np.ndarray]] | None = (
                {} if single_want_jump else None
            )
            single_base_hit = base_cache_hits.get(0)
            single_pre_base = None
            if single_base_hit is not None:
                single_pre_base = (
                    single_base_hit.probs,
                    single_base_hit.hs,
                    single_base_hit.he,
                    single_base_hit.off,
                )
                _populate_cached_hmm_aux(
                    single_base_hit,
                    single_jump_aux,
                    want_card=False,
                    want_trans=False,
                    want_jump=single_want_jump,
                )
            probs_per_preset, hs_per_preset, he_per_preset, offset_per_preset = (
                _predict_member_pack(
                    itgpt_model,
                    adj_beat_mert,
                    single_adj_tr,
                    single_beat_act,
                    single_adj_sb,
                    want_jump_flag=single_want_jump,
                    out_hmm_aux=single_jump_aux,
                    precomputed_base=single_pre_base,
                )
            )
            if single_jump_aux is not None:
                jump_per_preset = single_jump_aux.get("jump_probs")
            if (
                active_member_scope is not None
                and cache_probe is not None
                and 0 in cache_probe.keys
            ):
                active_member_scope.misses += 1
                member_cache.save_member_pack_cache(
                    active_member_scope.cache_dir,
                    cache_probe.keys[0],
                    member_cache.CachedMemberPack(
                        probs=probs_per_preset,
                        hs=hs_per_preset,
                        he=he_per_preset,
                        off=offset_per_preset,
                        jump=jump_per_preset,
                        audio_nz=member_cache.compute_audio_nonzero_mask(adj_beat_mert),
                        saved_want_hold=(
                            out_hold_probs is not None or out_hold_end_probs is not None
                        ),
                        saved_want_subslot=(
                            scale > 0.0 or out_raw_decode_context is not None
                        ),
                        saved_want_jump=single_want_jump,
                    ),
                    existing=cache_probe.partial.get(0),
                )
        if loaders.resolve_member_hold_end_active_loss_weight(itgpt_model) <= 0.0:
            he_per_preset = None

    if shared_inputs_cache is not None:
        shared_inputs_cache.clear()

    if extra_riff_idx:
        boosted_probs = list(probs_per_preset[: len(difficulties)])
        for p_idx, hi_idx in extra_riff_idx.items():
            boosted_probs[p_idx] = riff_boost.apply_riff_boost_to_slot_probs(
                probs_per_preset[p_idx],
                probs_per_preset[hi_idx],
                strength=riff_boost_strength,
            )
        probs_per_preset = boosted_probs

    if out_raw_decode_context is not None:
        out_raw_decode_context.clear()
        out_raw_decode_context.update(
            {
                "adj_grid": adj_grid,
                "min_time_sec": min_time_sec,
                "leading_silent_bars": leading_silent_bars,
                "adj_beat_mert": adj_beat_mert,
                "rms_env": rms_env,
                "raw_probs_by_key": {},
                "offsets_by_key": {},
                "eff_allowed_slots_by_key": {},
                "target_n_steps_by_key": {},
            }
        )

    onsets_by_difficulty: dict[str, np.ndarray] = {}
    decoded_by_idx: dict[int, np.ndarray] = {}
    decode_order = sorted(
        range(len(difficulties)),
        key=lambda i: (
            -int(target_n_steps_list[i]),
            -int(difficulties[i].meter),
            i,
        ),
    )
    intro_b0 = (
        int(np.searchsorted(adj_grid.beat_times, float(min_time_sec)))
        if min_time_sec is not None
        else 0
    )
    intro_b1 = min(
        int(adj_grid.n_beats),
        intro_b0
        + max(0, int(leading_silent_bars))
        + decoding.DEFAULT_S1_INTRO_THRESHOLD_BEATS,
    )
    max_sibling_intro_beats = 0
    for p_idx in decode_order:
        preset = difficulties[p_idx]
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
            eff_allowed_slots = loaders.resolve_allowed_slots_for_bpm(
                preset.allowed_slots,
                float(adj_grid.bpm),
                difficulty=preset.name,
            )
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
            if out_raw_decode_context is not None:
                out_raw_decode_context["raw_probs_by_key"][preset.name] = np.asarray(
                    probs, dtype=np.float32
                )
                if preset_offsets is not None:
                    out_raw_decode_context["offsets_by_key"][preset.name] = np.asarray(
                        preset_offsets, dtype=np.float32
                    )
                out_raw_decode_context["eff_allowed_slots_by_key"][preset.name] = (
                    tuple(sorted(int(s) for s in eff_allowed_slots))
                    if eff_allowed_slots is not None
                    else None
                )
                out_raw_decode_context["target_n_steps_by_key"][preset.name] = int(
                    target_n_steps_list[p_idx]
                )
            if phrase_alpha > 0.0:
                probs = phrase_consistency.apply_phrase_consistency_to_slot_probs(
                    probs,
                    adj_beat_mert[: probs.shape[0]],
                    alpha=phrase_alpha,
                    sim_threshold=phrase_sim_thr,
                )
                probs_per_preset[p_idx] = probs
            sibling_active = (
                max_sibling_intro_beats
                >= intro_and_slot_rescue.DEFAULT_SIBLING_INTRO_MIN_ACTIVE_BEATS
                and preset.name.strip().lower() not in ("beginner", "easy")
            )
            onset_times = decoding.decode_probs_with_fallback(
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
                s1_intro_threshold=intro_thr,
                s1_intro_offset_beats=leading_silent_bars,
                rms_env=rms_env,
                sibling_intro_active=sibling_active,
            )
            onset_times = decoding.apply_silence_and_quiet_gates(
                onset_times,
                audio_path,
                rms_env=rms_env,
                filter_silence=filter_silence,
                quiet_rel_db=quiet_rel_db,
                quiet_window_sec=quiet_win,
            )
            if intro_thr is not None and intro_b1 > intro_b0:
                active_b = intro_and_slot_rescue.count_active_intro_beats(
                    onset_times, adj_grid, b0=intro_b0, b1=intro_b1
                )
                if active_b > max_sibling_intro_beats:
                    max_sibling_intro_beats = active_b
        decoded_by_idx[p_idx] = onset_times

    for p_idx, preset in enumerate(difficulties):
        onset_times = decoded_by_idx[p_idx]
        onsets_by_difficulty[preset.name] = onset_times
        if out_hold_probs is not None and hs_per_preset is not None:
            out_hold_probs[preset.name] = decoding.sample_hold_probs_at_times(
                hs_per_preset[p_idx], adj_grid, onset_times
            )
        if out_hold_end_probs is not None and he_per_preset is not None:
            out_hold_end_probs[preset.name] = decoding.sample_hold_probs_at_times(
                he_per_preset[p_idx], adj_grid, onset_times
            )
        if out_jump_probs is not None and jump_per_preset is not None:
            out_jump_probs[preset.name] = decoding.sample_hold_probs_at_times(
                jump_per_preset[p_idx], adj_grid, onset_times
            )
        if out_slot_probs is not None:
            out_slot_probs[preset.name] = decoding.sample_hold_probs_at_times(
                probs_per_preset[p_idx], adj_grid, onset_times
            )
        if out_slot_prob_grids is not None:
            p_grid = np.asarray(probs_per_preset[p_idx], dtype=np.float32)
            if left_pad > 0:
                p_grid = p_grid[left_pad:]
            if trim_start > 0 and p_grid.ndim == 2:
                pad = np.zeros((trim_start, p_grid.shape[1]), dtype=np.float32)
                p_grid = np.concatenate([pad, p_grid], axis=0)
            out_slot_prob_grids[preset.name] = p_grid
    return onsets_by_difficulty, grid
