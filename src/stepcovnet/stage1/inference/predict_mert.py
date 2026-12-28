"""Stage-1 onset prediction from pre-extracted beat-aligned SSL/MERT tensors."""

from __future__ import annotations

import collections.abc
from typing import Any

import numpy as np
import torch

from stepcovnet.beat_tracking import beat_grid as beat_grid_mod
from stepcovnet.beat_tracking import onset_envelope
from stepcovnet.stage1 import beat_hmm
from stepcovnet.stage1 import constants as itgpt_constants
from stepcovnet.stage1.inference import (
    audio_cache,
    decoding,
    ensemble,
    hmm_params,
    loaders,
    phrase_consistency,
    riff_boost,
    vocal_boost,
)

__all__ = ["predict_itgpt_onsets_for_mert"]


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
    allowed_slots: collections.abc.Collection[int] | None = loaders.SLOTS_16TH_24TH,
    align_downbeat: bool = True,
    beat_transient: np.ndarray | None = None,
    beat_transient_56: np.ndarray | None = None,
    beat_transient_48: np.ndarray | None = None,
    beat_transient_84: np.ndarray | None = None,
    beat_transient_88: np.ndarray | None = None,
    beat_transient_92: np.ndarray | None = None,
    beat_act: np.ndarray | None = None,
    beat_act_by_n_frames: collections.abc.Mapping[int, np.ndarray] | None = None,
    beat_struct_bar: np.ndarray | None = None,
    beat_mert_by_n_frames: dict[int, np.ndarray] | None = None,
    beat_mert_by_suffix_n_frames: (
        collections.abc.Mapping[tuple[str, int], np.ndarray] | None
    ) = None,
    default_mert_cache_suffix: str = beat_grid_mod.DEFAULT_MERT_CACHE_SUFFIX,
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
    rms_env: tuple[np.ndarray, np.ndarray, float] | None = None,
    s1_riff_boost: float = 0.0,
    s1_vocal_boost: float = 0.0,
    s1_phrase_consistency_alpha: float = 0.0,
    s1_phrase_consistency_sim_threshold: float = phrase_consistency.DEFAULT_PHRASE_SIM_THRESHOLD,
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
    orig_n_beats = int(beat_mert.shape[0])
    left_pad = 0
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
        trim_start, left_pad, grid, min_time_sec = (
            decoding.compute_downbeat_phase_adjustment(orig_n_beats, grid)
        )
        beat_mert = decoding.apply_beat_trim_or_pad(
            beat_mert, trim_start=trim_start, left_pad=left_pad
        )
        if aligned_by_nf:
            aligned_by_nf = {
                nf: decoding.apply_beat_trim_or_pad(
                    arr, trim_start=trim_start, left_pad=left_pad
                )
                for nf, arr in aligned_by_nf.items()
            }
        if aligned_by_suffix_nf:
            aligned_by_suffix_nf = {
                key: decoding.apply_beat_trim_or_pad(
                    arr, trim_start=trim_start, left_pad=left_pad
                )
                for key, arr in aligned_by_suffix_nf.items()
            }
        if beat_transient is not None:
            beat_transient = decoding.apply_beat_trim_or_pad(
                beat_transient, trim_start=trim_start, left_pad=left_pad
            )
        if beat_transient_56 is not None:
            beat_transient_56 = decoding.apply_beat_trim_or_pad(
                beat_transient_56, trim_start=trim_start, left_pad=left_pad
            )
        if beat_transient_48 is not None:
            beat_transient_48 = decoding.apply_beat_trim_or_pad(
                beat_transient_48, trim_start=trim_start, left_pad=left_pad
            )
        if beat_transient_84 is not None:
            beat_transient_84 = decoding.apply_beat_trim_or_pad(
                beat_transient_84, trim_start=trim_start, left_pad=left_pad
            )
        if beat_transient_88 is not None:
            beat_transient_88 = decoding.apply_beat_trim_or_pad(
                beat_transient_88, trim_start=trim_start, left_pad=left_pad
            )
        if beat_transient_92 is not None:
            beat_transient_92 = decoding.apply_beat_trim_or_pad(
                beat_transient_92, trim_start=trim_start, left_pad=left_pad
            )
        if beat_stems48 is not None:
            beat_stems48 = decoding.apply_beat_trim_or_pad(
                beat_stems48, trim_start=trim_start, left_pad=left_pad
            )
        if beat_act is not None:
            beat_act = decoding.apply_beat_trim_or_pad(
                beat_act, trim_start=trim_start, left_pad=left_pad
            )
        if beat_struct_bar is not None:
            beat_struct_bar = decoding.apply_beat_trim_or_pad(
                beat_struct_bar, trim_start=trim_start, left_pad=left_pad
            )
        if aligned_act_by_nf:
            aligned_act_by_nf = {
                nf: decoding.apply_beat_trim_or_pad(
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

    leading_silent_bars = (
        decoding.count_leading_silent_bars(grid, rms_env, left_pad=left_pad)
        if (intro_preroll > 0 or intro_thr is not None)
        else 0
    )
    intro_splice_beats = (
        decoding.DEFAULT_S1_INTRO_THRESHOLD_BEATS + left_pad + leading_silent_bars
    )

    hold_sentinel = out_hold_probs if out_hold_probs is not None else out_hold_end_probs

    def _predict_single_member(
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
    ) -> tuple[
        list[np.ndarray],
        np.ndarray | None,
        np.ndarray | None,
        np.ndarray | None,
    ]:
        pmp_kw: dict[str, Any] = {}
        if intro_preroll > 0:
            pmp_kw["s1_intro_preroll_beats"] = intro_preroll
            pmp_kw["s1_intro_splice_beats"] = intro_splice_beats
        probs_list, hs_list, he_list, off_list = ensemble.predict_member_presets(
            member_model,
            song_key=song_key,
            preset_specs=preset_specs,
            member_mert=member_mert,
            member_transient=member_transient,
            member_beat_act=member_beat_act,
            member_struct_bar=member_struct_bar,
            max_beats=max_beats,
            device=device,
            amp_dtype=None,
            out_hold_probs=(hold_sentinel if want_hold_flag else None),
            scale=scale,
            s1_shift_tta=s1_shift_tta,
            s1_bar_phase_tta=s1_bar_phase_tta,
            blend_w=blend_w,
            **pmp_kw,
            hmm_alpha=hmm_alpha,
            beat_hmm_params=resolved_hmm_params,
            use_pack_batch_for_module=False,
            card_w=card_w,
            want_subslot_flag=want_subslot_flag,
            want_card_flag=want_card_flag,
            want_trans_flag=want_trans_flag,
            want_jump_flag=want_jump_flag,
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
    jump_grid: np.ndarray | None = None
    offset_grid: np.ndarray | None = None
    if isinstance(itgpt_model, loaders.OnsetEnsembleModelWrapper):
        active_combiner = getattr(itgpt_model, "combiner", None)
        ens_weights, ens_hold_weights = ensemble.resolve_ensemble_member_weights(
            itgpt_model
        )
        ens_jump_weights = ensemble.resolve_ensemble_jump_weights(itgpt_model)
        ens_intro_weights = ensemble.resolve_ensemble_intro_weights(itgpt_model)
        intro_beats = int(
            getattr(itgpt_model, "intro_beats", loaders.DEFAULT_INTRO_BEATS)
        )
        probs_acc_list: list[np.ndarray] | None = None
        combiner_member_probs: list[list[np.ndarray]] | None = None
        intro_acc_list: list[np.ndarray] | None = None
        intro_weight_sum = 0.0
        hs_acc: np.ndarray | None = None
        hs_weight_sum = 0.0
        he_acc: np.ndarray | None = None
        he_weight_sum = 0.0
        jump_acc: np.ndarray | None = None
        jump_weight_sum = 0.0
        offset_acc: np.ndarray | None = None
        offset_weight_sum = 0.0
        card_acc_list: list[np.ndarray] | None = None
        card_weight_sum = 0.0
        trans_acc_list: list[np.ndarray] | None = None
        trans_weight_sum = 0.0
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
        for (
            member,
            weight,
            hold_weight,
            jump_weight,
            intro_weight,
            he_pool_ok,
            off_pool_ok,
            vocab_ok,
        ) in zip(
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
        ):
            w_slot = float(weight)
            w_hold = float(hold_weight)
            w_jump = float(jump_weight)
            w_intro = float(intro_weight) if ens_intro_weights is not None else 0.0
            need_hs = out_hold_probs is not None and w_hold > 0.0
            need_he = (
                (out_hold_probs is not None or out_hold_end_probs is not None)
                and w_hold > 0.0
                and he_pool_ok
            )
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
            member_mert, member_transient, member_beat_act = (
                ensemble.prepare_member_inputs(
                    member,
                    default_mert_cache_suffix=default_mert_cache_suffix,
                    aligned_by_suffix_nf=aligned_by_suffix_nf,
                    aligned_by_nf=aligned_by_nf,
                    fallback_beat_mert=beat_mert,
                    beat_transient=beat_transient,
                    beat_transient_56=beat_transient_56,
                    beat_transient_48=beat_transient_48,
                    beat_transient_84=beat_transient_84,
                    beat_transient_88=beat_transient_88,
                    beat_transient_92=beat_transient_92,
                    aligned_act_by_nf=aligned_act_by_nf,
                    fallback_beat_act=beat_act,
                )
            )
            member_struct_bar = ensemble.resolve_member_struct_bar(
                member, beat_struct_bar
            )
            member_hmm_aux: dict[str, list[np.ndarray]] | None = (
                {} if ((defer_hmm_to_ensemble and w_slot > 0.0) or need_jump) else None
            )
            raw_probs_list, raw_hs, raw_he, raw_off = _predict_single_member(
                member,
                member_mert,
                member_transient,
                member_beat_act,
                member_struct_bar,
                want_hold_flag=need_hold,
                want_subslot_flag=off_pool_ok,
                want_card_flag=(
                    defer_hmm_to_ensemble and card_w > 0.0 and w_slot > 0.0
                ),
                want_trans_flag=(defer_hmm_to_ensemble and w_slot > 0.0),
                want_jump_flag=need_jump,
                run_member_hmm=(not defer_hmm_to_ensemble),
                run_member_vocab_blend=vocab_ok,
                out_hmm_aux=member_hmm_aux,
            )
            if active_combiner is not None:
                if combiner_member_probs is None:
                    combiner_member_probs = [
                        [np.asarray(mp, dtype=np.float32)] for mp in raw_probs_list
                    ]
                else:
                    for idx, mp in enumerate(raw_probs_list):
                        combiner_member_probs[idx].append(
                            np.asarray(mp, dtype=np.float32)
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
            if w_intro > 0.0 and intro_beats > 0:
                if intro_acc_list is None:
                    intro_acc_list = [
                        w_intro * np.asarray(mp[:intro_beats], dtype=np.float64)
                        for mp in raw_probs_list
                    ]
                else:
                    for idx, mp in enumerate(raw_probs_list):
                        intro_acc_list[idx] += w_intro * np.asarray(
                            mp[:intro_beats], dtype=np.float64
                        )
                intro_weight_sum += w_intro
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
            if need_jump and member_hmm_aux is not None:
                member_jump_list = member_hmm_aux.get("jump_probs")
                if member_jump_list:
                    member_jump = np.asarray(member_jump_list[0], dtype=np.float64)
                    if jump_acc is None:
                        jump_acc = w_jump * member_jump
                    else:
                        jump_acc += w_jump * member_jump
                    jump_weight_sum += w_jump
        if probs_acc_list is None:
            raise ValueError(
                "OnsetEnsembleModelWrapper must have at least one positive weight"
            )
        probs_per_spec = [acc.astype(np.float32) for acc in probs_acc_list]
        if active_combiner is not None and combiner_member_probs is not None:
            comb_audio_nz = (
                np.max(np.abs(beat_mert), axis=tuple(range(1, beat_mert.ndim))) > 0.0
                if n_beats > 0
                else np.empty((0,), dtype=bool)
            )
            comb_intro_b0 = (
                int(np.searchsorted(grid.beat_times, float(min_time_sec)))
                if min_time_sec is not None
                else 0
            )
            comb_allowed = loaders.resolve_allowed_slots_for_bpm(
                allowed_slots,
                float(grid.bpm),
                difficulty=difficulty,
            )
            comb_bpm = (
                float(np.median(stream[:, 1])) if n_beats > 0 else float(grid.bpm)
            )
            spec_densities: list[float] = [float(target_density)]
            if riff_probe is not None:
                spec_densities.append(float(riff_probe[0]))
            probs_per_spec = [
                active_combiner.combine_probs(
                    np.stack(per_m_list, axis=0),
                    weights=ens_weights,
                    allowed_slots=comb_allowed,
                    target_density=(
                        spec_densities[s_idx]
                        if s_idx < len(spec_densities)
                        else float(target_density)
                    ),
                    bpm=comb_bpm,
                    intro_b0=comb_intro_b0,
                    audio_nonzero=comb_audio_nz,
                )
                for s_idx, per_m_list in enumerate(combiner_member_probs)
            ]
        if intro_acc_list is not None and intro_weight_sum > 0.0:
            for idx, p_arr in enumerate(probs_per_spec):
                k_intro = int(intro_acc_list[idx].shape[0])
                p_arr[:k_intro] = (intro_acc_list[idx] / intro_weight_sum).astype(
                    np.float32
                )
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
        if jump_acc is not None and jump_weight_sum > 0.0:
            jump_grid = (jump_acc / jump_weight_sum).astype(np.float32)
    else:
        single_nf = int(
            getattr(itgpt_model, "n_frames_per_beat", int(beat_mert.shape[1]))
        )
        single_beat_act = (
            aligned_act_by_nf.get(single_nf, beat_act)
            if audio_cache.single_needs_beat_this_activations(itgpt_model)
            else None
        )
        single_tr = ensemble.resolve_member_transient(
            itgpt_model,
            beat_transient=beat_transient,
            beat_transient_56=beat_transient_56,
            beat_transient_48=beat_transient_48,
            beat_transient_84=beat_transient_84,
            beat_transient_88=beat_transient_88,
            beat_transient_92=beat_transient_92,
        )
        single_struct_bar = ensemble.resolve_member_struct_bar(
            itgpt_model, beat_struct_bar
        )
        single_jump_aux: dict[str, list[np.ndarray]] | None = (
            {}
            if (
                out_jump_probs is not None
                and loaders.onset_model_supports_jump_probs(itgpt_model)
            )
            else None
        )
        raw_probs_list, hs_grid, he_grid, offset_grid = _predict_single_member(
            itgpt_model,
            beat_mert,
            single_tr,
            single_beat_act,
            single_struct_bar,
            want_jump_flag=single_jump_aux is not None,
            out_hmm_aux=single_jump_aux,
        )
        if single_jump_aux is not None:
            jump_list = single_jump_aux.get("jump_probs")
            if jump_list:
                jump_grid = jump_list[0]
        probs = raw_probs_list[0]
        if len(raw_probs_list) > 1 and riff_boost_strength > 0.0:
            probs = riff_boost.apply_riff_boost_to_slot_probs(
                probs, raw_probs_list[1], strength=riff_boost_strength
            )
        if loaders.resolve_member_hold_end_active_loss_weight(itgpt_model) <= 0.0:
            he_grid = None
    eff_allowed_slots = loaders.resolve_allowed_slots_for_bpm(
        allowed_slots,
        float(grid.bpm),
        difficulty=difficulty,
    )
    if vocal_boost_strength > 0.0 and beat_stems48 is not None:
        probs, eff_allowed_slots = vocal_boost.apply_vocal_boost_to_slot_probs(
            probs,
            beat_stems48,
            strength=vocal_boost_strength,
            target_density=target_density,
            bpm=float(grid.bpm),
            allowed_slots=eff_allowed_slots,
        )
    if phrase_alpha > 0.0:
        probs = phrase_consistency.apply_phrase_consistency_to_slot_probs(
            probs,
            beat_mert[: probs.shape[0]],
            alpha=phrase_alpha,
            sim_threshold=phrase_sim_thr,
        )
    onset_times = decoding.decode_probs_with_fallback(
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
        s1_intro_threshold=intro_thr,
        s1_intro_offset_beats=leading_silent_bars,
        rms_env=rms_env,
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
        out_hold_probs["hold_start_probs"] = decoding.sample_hold_probs_at_times(
            hs_grid, grid, onset_times
        )
    if he_grid is not None and (
        out_hold_probs is not None or out_hold_end_probs is not None
    ):
        he_probs = decoding.sample_hold_probs_at_times(he_grid, grid, onset_times)
        if out_hold_probs is not None:
            out_hold_probs["hold_end_probs"] = he_probs
        if out_hold_end_probs is not None:
            out_hold_end_probs["hold_end_probs"] = he_probs.copy()
    if out_jump_probs is not None and jump_grid is not None:
        out_jump_probs["jump_probs"] = decoding.sample_hold_probs_at_times(
            jump_grid, grid, onset_times
        )
    if out_slot_probs is not None:
        out_slot_probs["slot_probs"] = decoding.sample_hold_probs_at_times(
            probs, grid, onset_times
        )
    return onset_times
