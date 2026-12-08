"""Single and batched pack Stage-2 arrow decoding for placed onset arrays."""

from __future__ import annotations

import collections.abc
from typing import Any

import numpy as np

from stepcovnet import beat_tracking
from stepcovnet.generator import arrow_models, selection_audio, selection_decode
from stepcovnet.selection import evaluation as selection_eval
from stepcovnet.selection.evaluation import sampling


def _align_optional_prob_sequence(
    probs_seq: collections.abc.Sequence[np.ndarray | None] | None,
    *,
    name: str,
    n_charts: int,
) -> None:
    if probs_seq is not None and len(probs_seq) != n_charts:
        raise ValueError(
            f"{name} length ({len(probs_seq)}) must match chart_specs ({n_charts})"
        )


def _align_chart_prob_array(
    raw_arr: np.ndarray | None,
    order: np.ndarray,
    *,
    name: str,
) -> np.ndarray | None:
    if raw_arr is None:
        return None
    arr = np.asarray(raw_arr, dtype=np.float32).reshape(-1)
    if arr.shape[0] != order.shape[0]:
        raise ValueError(
            f"{name} length ({arr.shape[0]}) must match onsets ({order.shape[0]})"
        )
    return arr[order]


def decode_arrows_for_onsets(
    onsets: np.ndarray,
    *,
    arrow_model: Any,
    audio_path: str,
    bpm: int,
    beat_grid: beat_tracking.BeatGrid | None,
    difficulty: str,
    meter: int,
    target_density: float,
    preloaded_audio: selection_audio.PreloadedSelectionAudio | None = None,
    use_mert_cache: bool = True,
    selection_greedy: bool = False,
    selection_temperature: float = 1.0,
    selection_top_p: float = 0.95,
    selection_kind_preserving_top_p: bool = True,
    selection_hold_bias: float = 0.0,
    selection_rep_penalty: float = 1.07,
    selection_rate_control: bool = True,
    selection_crossover_penalty: float = 0.0,
    selection_crossover_deadband: float = 0.0,
    selection_doublestep_penalty: float = 3.0,
    s1_hold_start_probs: np.ndarray | None = None,
    s1_hold_end_probs: np.ndarray | None = None,
    s1_slot_probs: np.ndarray | None = None,
    selection_s1_hold_prior_alpha: float = sampling.DEFAULT_S1_HOLD_PRIOR_ALPHA,
    selection_s1_hold_prior_center: float = sampling.DEFAULT_S1_HOLD_PRIOR_CENTER,
    selection_s1_hold_prior_per_diff: bool = False,
    selection_s1_hold_prior_jump_guard: str = sampling.DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD,
    s1_hold_end_alpha: float = sampling.DEFAULT_S1_HOLD_END_ALPHA,
    s1_hold_end_center: float = sampling.DEFAULT_S1_HOLD_END_CENTER,
    selection_s1_slot_prob_gate: float = 0.0,
    selection_s1_slot_prob_gate_width: float = sampling.DEFAULT_S1_SLOT_PROB_GATE_WIDTH,
    selection_rate_control_bands: str = "v4",
    selection_s1_hold_rate_control: float = 0.0,
    selection_s1_hold_rc_gate: float = 0.0,
    selection_note_kind_temperature: float = 1.0,
    selection_precision: str | None = "auto",
    compile_selection_step: bool | None = None,
    selection_weight_int8: bool = False,
    selection_hold_lookahead: int = 0,
    selection_mbr_beam: int = 4,
    selection_mbr_mode: str = "mbr",
    selection_hold_lookahead_margin: float = 0.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode arrow codes for placed onset timestamps using Stage-2 selection.

    Args:
        onsets: 1D array of onset timestamps in seconds.
        arrow_model: Loaded Stage-2 selection wrapper, ``(model, config)`` pair,
            or :class:`SelectionEnsembleArrowModelWrapper`.
        audio_path: Path to the source audio file.
        bpm: Fallback song BPM when ``beat_grid`` is ``None``.
        beat_grid: Optional tracked :class:`beat_tracking.BeatGrid`.
        difficulty: Difficulty label for chart conditioning.
        meter: Numeric StepMania chart meter.
        target_density: Target steps per beat.
        preloaded_audio: Optional :class:`PreloadedSelectionAudio` cached per song.
        use_mert_cache: Whether to read/write the shared MERT disk cache when
            ``preloaded_audio`` is ``None``.
        selection_greedy: Use greedy argmax instead of nucleus sampling.
        selection_temperature: Softmax temperature when ``selection_greedy=False``.
        selection_top_p: Nucleus threshold when ``selection_greedy=False``.
        selection_kind_preserving_top_p: Preserve unclipped note-kind marginals
            before within-kind ``top_p`` truncation.
        selection_hold_bias: Additive logit bias applied to legal hold-start classes.
        selection_rep_penalty: N-gram repetition penalty base (``1.0`` disables).
        selection_rate_control: Apply bounded hold/jump rate control when True.
        selection_crossover_penalty: Signed logit penalty on crossover-completing
            single steps (``0.0`` disables; ``> 0`` penalizes, ``< 0`` boosts
            eligible crossed taps).
        selection_crossover_deadband: Optional max upward logit bonus for
            crossover-rate deadband control (``0.0`` disables).
        selection_doublestep_penalty: Optional additive logit penalty on
            hold-coincident doublestep single steps.
        selection_precision: Inference autocast precision (``"auto"``,
            ``"fp16"``, ``"bf16"``, or ``None``).
        compile_selection_step: Enable compiled stepping during Stage-2 decoding.
        seed: Sampling RNG seed.

    Returns:
        Tuple ``(pred_times_sec, pred_codes)`` containing non-zero arrow codes
        with matching ``float64`` timestamps and ``int64`` codes.
    """
    sampling.validate_note_kind_temperature(selection_note_kind_temperature)
    sampling.validate_crossover_deadband(selection_crossover_deadband)
    sampling.validate_rate_control_bands(selection_rate_control_bands)
    sampling.validate_s1_hold_prior_jump_guard(selection_s1_hold_prior_jump_guard)
    sampling.validate_s1_hold_end_params(s1_hold_end_alpha, s1_hold_end_center)
    sampling.validate_s1_hold_rate_control(selection_s1_hold_rate_control)
    sampling.validate_s1_hold_rc_gate(selection_s1_hold_rc_gate)
    sampling.validate_hold_lookahead_options(
        selection_hold_lookahead,
        selection_mbr_beam,
        hold_lookahead_margin=selection_hold_lookahead_margin,
        mbr_mode=selection_mbr_mode,
    )
    raw_onsets = np.asarray(onsets, dtype=np.float64).reshape(-1)
    order = np.argsort(raw_onsets, kind="mergesort")
    onset_arr = raw_onsets[order]
    if onset_arr.size == 0:
        return np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=np.int64)
    aligned_hp = _align_chart_prob_array(
        s1_hold_start_probs, order, name="s1_hold_start_probs"
    )
    aligned_he = _align_chart_prob_array(
        s1_hold_end_probs, order, name="s1_hold_end_probs"
    )
    aligned_sp = _align_chart_prob_array(s1_slot_probs, order, name="s1_slot_probs")
    preload_fn = arrow_models.resolve_facade_hook(
        "preload_selection_audio_for_song",
        selection_audio.preload_selection_audio_for_song,
    )
    loaded = (
        preloaded_audio
        if preloaded_audio is not None
        else preload_fn(
            audio_path,
            arrow_model,
            use_mert_cache=use_mert_cache,
        )
    )
    if loaded.sel_ens is not None:
        assert loaded.song_audio_map is not None
        return selection_decode.predict_selection_ensemble_arrow_codes_for_onsets(
            onset_arr,
            ensemble=loaded.sel_ens,
            audio_path=audio_path,
            bpm=bpm,
            beat_grid=beat_grid,
            difficulty=difficulty,
            meter=meter,
            target_density=target_density,
            song_audio_map=loaded.song_audio_map,
            greedy=selection_greedy,
            temperature=selection_temperature,
            top_p=selection_top_p,
            kind_preserving_top_p=selection_kind_preserving_top_p,
            hold_start_bias=selection_hold_bias,
            repetition_penalty_base=selection_rep_penalty,
            note_kind_rate_control=selection_rate_control,
            crossover_penalty=selection_crossover_penalty,
            crossover_deadband=selection_crossover_deadband,
            doublestep_penalty=selection_doublestep_penalty,
            s1_hold_start_probs=aligned_hp,
            s1_hold_end_probs=aligned_he,
            s1_slot_probs=aligned_sp,
            s1_hold_prior_alpha=selection_s1_hold_prior_alpha,
            s1_hold_prior_center=selection_s1_hold_prior_center,
            s1_hold_prior_per_diff=selection_s1_hold_prior_per_diff,
            s1_hold_prior_jump_guard=selection_s1_hold_prior_jump_guard,
            s1_hold_end_alpha=s1_hold_end_alpha,
            s1_hold_end_center=s1_hold_end_center,
            s1_slot_prob_gate=selection_s1_slot_prob_gate,
            s1_slot_prob_gate_width=selection_s1_slot_prob_gate_width,
            rate_control_bands=selection_rate_control_bands,
            s1_hold_rate_control=selection_s1_hold_rate_control,
            s1_hold_rc_gate=selection_s1_hold_rc_gate,
            note_kind_temperature=selection_note_kind_temperature,
            selection_precision=selection_precision,
            compile_selection_step=compile_selection_step,
            selection_weight_int8=selection_weight_int8,
            hold_lookahead=selection_hold_lookahead,
            mbr_beam=selection_mbr_beam,
            mbr_mode=selection_mbr_mode,
            hold_lookahead_margin=selection_hold_lookahead_margin,
            seed=seed,
        )
    assert loaded.sel_pair is not None
    return selection_decode.predict_selection_arrow_codes_for_onsets(
        onset_arr,
        selection_model=loaded.sel_pair[0],
        selection_exp=loaded.sel_pair[1],
        audio_path=audio_path,
        bpm=bpm,
        beat_grid=beat_grid,
        difficulty=difficulty,
        meter=meter,
        target_density=target_density,
        song_audio=loaded.song_audio,
        greedy=selection_greedy,
        temperature=selection_temperature,
        top_p=selection_top_p,
        kind_preserving_top_p=selection_kind_preserving_top_p,
        hold_start_bias=selection_hold_bias,
        repetition_penalty_base=selection_rep_penalty,
        note_kind_rate_control=selection_rate_control,
        crossover_penalty=selection_crossover_penalty,
        crossover_deadband=selection_crossover_deadband,
        doublestep_penalty=selection_doublestep_penalty,
        s1_hold_start_probs=aligned_hp,
        s1_hold_end_probs=aligned_he,
        s1_slot_probs=aligned_sp,
        s1_hold_prior_alpha=selection_s1_hold_prior_alpha,
        s1_hold_prior_center=selection_s1_hold_prior_center,
        s1_hold_prior_per_diff=selection_s1_hold_prior_per_diff,
        s1_hold_prior_jump_guard=selection_s1_hold_prior_jump_guard,
        s1_hold_end_alpha=s1_hold_end_alpha,
        s1_hold_end_center=s1_hold_end_center,
        s1_slot_prob_gate=selection_s1_slot_prob_gate,
        s1_slot_prob_gate_width=selection_s1_slot_prob_gate_width,
        rate_control_bands=selection_rate_control_bands,
        s1_hold_rate_control=selection_s1_hold_rate_control,
        s1_hold_rc_gate=selection_s1_hold_rc_gate,
        note_kind_temperature=selection_note_kind_temperature,
        selection_precision=selection_precision,
        compile_selection_step=compile_selection_step,
        selection_weight_int8=selection_weight_int8,
        hold_lookahead=selection_hold_lookahead,
        mbr_beam=selection_mbr_beam,
        mbr_mode=selection_mbr_mode,
        hold_lookahead_margin=selection_hold_lookahead_margin,
        seed=seed,
    )


def decode_pack_arrows_for_onsets(
    chart_specs: collections.abc.Sequence[tuple[np.ndarray, str, int, float]],
    *,
    arrow_model: Any,
    audio_path: str,
    bpm: int,
    beat_grid: beat_tracking.BeatGrid | None,
    beat_grids: collections.abc.Sequence[beat_tracking.BeatGrid | None] | None = None,
    preloaded_audio: selection_audio.PreloadedSelectionAudio | None = None,
    audio_paths: collections.abc.Sequence[str] | None = None,
    preloaded_audios: collections.abc.Sequence[selection_audio.PreloadedSelectionAudio]
    | None = None,
    use_mert_cache: bool = True,
    selection_greedy: bool = False,
    selection_temperature: float = 1.0,
    selection_top_p: float = 0.95,
    selection_kind_preserving_top_p: bool = True,
    selection_hold_bias: float = 0.0,
    selection_rep_penalty: float = 1.07,
    selection_rate_control: bool = True,
    selection_crossover_penalty: float = 0.0,
    selection_crossover_deadband: float = 0.0,
    selection_doublestep_penalty: float = 3.0,
    s1_hold_start_probs: collections.abc.Sequence[np.ndarray | None] | None = None,
    s1_hold_end_probs: collections.abc.Sequence[np.ndarray | None] | None = None,
    s1_slot_probs: collections.abc.Sequence[np.ndarray | None] | None = None,
    selection_s1_hold_prior_alpha: float = sampling.DEFAULT_S1_HOLD_PRIOR_ALPHA,
    selection_s1_hold_prior_center: float = sampling.DEFAULT_S1_HOLD_PRIOR_CENTER,
    selection_s1_hold_prior_per_diff: bool = False,
    selection_s1_hold_prior_jump_guard: str = sampling.DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD,
    s1_hold_end_alpha: float = sampling.DEFAULT_S1_HOLD_END_ALPHA,
    s1_hold_end_center: float = sampling.DEFAULT_S1_HOLD_END_CENTER,
    selection_s1_slot_prob_gate: float = 0.0,
    selection_s1_slot_prob_gate_width: float = sampling.DEFAULT_S1_SLOT_PROB_GATE_WIDTH,
    selection_rate_control_bands: str = "v4",
    selection_s1_hold_rate_control: float = 0.0,
    selection_s1_hold_rc_gate: float = 0.0,
    selection_note_kind_temperature: float = 1.0,
    selection_precision: str | None = "auto",
    compile_selection_step: bool | None = None,
    compile_step_inductor: bool = False,
    selection_weight_int8: bool = False,
    selection_hold_lookahead: int = 0,
    selection_mbr_beam: int = 4,
    selection_mbr_mode: str = "mbr",
    selection_hold_lookahead_margin: float = 0.0,
    seeds: collections.abc.Sequence[int] | None = None,
    seed: int = 42,
    max_batch_size: int = 16,
    per_chart_decoding: collections.abc.Sequence[dict[str, Any] | None] | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Batch-decode arrow codes for a pack of difficulty charts sharing one song.

    Matches :func:`decode_arrows_for_onsets` with ``seed + idx`` (or explicit
    ``seeds[idx]``) per chart while reusing
    :func:`selection_eval.generate_charts_autoregressive_batched` and
    :func:`selection_eval.generate_charts_ensemble_autoregressive_batched`.

    Args:
        chart_specs: Sequence of ``(onsets, difficulty, meter, target_density)``
            entries for each chart in the pack.
        arrow_model: Loaded Stage-2 selection wrapper, ``(model, config)`` pair,
            or :class:`SelectionEnsembleArrowModelWrapper`.
        audio_path: Path to the source audio file.
        bpm: Fallback song BPM when ``beat_grid`` is ``None``.
        beat_grid: Optional tracked :class:`beat_tracking.BeatGrid`.
        beat_grids: Optional per-chart :class:`beat_tracking.BeatGrid` sequence
            aligned with ``chart_specs`` (overrides ``beat_grid`` / ``bpm``).
        preloaded_audio: Optional :class:`PreloadedSelectionAudio` cached per song.
        audio_paths: Optional per-chart audio paths aligned with ``chart_specs``
            for cross-song super-batching (overrides ``audio_path``).
        preloaded_audios: Optional per-chart :class:`PreloadedSelectionAudio`
            sequence aligned with ``chart_specs`` (overrides ``preloaded_audio``).
        use_mert_cache: Whether to read/write the shared MERT disk cache when
            ``preloaded_audio`` is ``None``.
        selection_greedy: Use greedy argmax instead of nucleus sampling.
        selection_temperature: Softmax temperature when ``selection_greedy=False``.
        selection_top_p: Nucleus threshold when ``selection_greedy=False``.
        selection_kind_preserving_top_p: Preserve unclipped note-kind marginals
            before within-kind ``top_p`` truncation.
        selection_hold_bias: Additive logit bias applied to legal hold-start classes.
        selection_rep_penalty: N-gram repetition penalty base (``1.0`` disables).
        selection_rate_control: Apply bounded hold/jump rate control when True.
        selection_crossover_penalty: Signed logit penalty on crossover-completing
            single steps (``0.0`` disables; ``> 0`` penalizes, ``< 0`` boosts
            eligible crossed taps).
        selection_crossover_deadband: Optional max upward logit bonus for
            crossover-rate deadband control (``0.0`` disables).
        selection_doublestep_penalty: Additive logit penalty on hold-coincident
            doublestep single steps (default ``3.0``; ``0.0`` disables).
        selection_precision: Inference autocast precision (``"auto"``,
            ``"fp16"``, ``"bf16"``, or ``None``).
        compile_selection_step: Enable compiled stepping during Stage-2 decoding.
        compile_step_inductor: Inductor-compile ensemble members and combiner
            inside the fused CUDAGraph when amortized over ``>= 8`` batches.
        seeds: Optional explicit per-chart RNG seeds aligned with ``chart_specs``.
        seed: Base sampling RNG seed (chart ``i`` uses ``seed + i`` when
            ``seeds`` is ``None``).
        max_batch_size: Maximum charts decoded in one GPU batch chunk.

    Returns:
        List of ``(pred_times_sec, pred_codes)`` tuples aligned with
        ``chart_specs``.
    """
    sampling.validate_note_kind_temperature(selection_note_kind_temperature)
    sampling.validate_crossover_deadband(selection_crossover_deadband)
    default_bands = sampling.validate_rate_control_bands(selection_rate_control_bands)
    default_jump_guard = sampling.validate_s1_hold_prior_jump_guard(
        selection_s1_hold_prior_jump_guard
    )
    sampling.validate_s1_hold_end_params(s1_hold_end_alpha, s1_hold_end_center)
    sampling.validate_s1_hold_rate_control(selection_s1_hold_rate_control)
    sampling.validate_s1_hold_rc_gate(selection_s1_hold_rc_gate)
    h_la, k_la, margin_la, mode_la = sampling.validate_hold_lookahead_options(
        selection_hold_lookahead,
        selection_mbr_beam,
        hold_lookahead_margin=selection_hold_lookahead_margin,
        mbr_mode=selection_mbr_mode,
    )
    _align_optional_prob_sequence(
        s1_hold_start_probs, name="s1_hold_start_probs", n_charts=len(chart_specs)
    )
    _align_optional_prob_sequence(
        s1_hold_end_probs, name="s1_hold_end_probs", n_charts=len(chart_specs)
    )
    _align_optional_prob_sequence(
        s1_slot_probs, name="s1_slot_probs", n_charts=len(chart_specs)
    )
    raw_spec_list = [
        (
            np.asarray(onsets, dtype=np.float64).reshape(-1),
            difficulty,
            int(meter),
            float(target_density),
        )
        for onsets, difficulty, meter, target_density in chart_specs
    ]
    norm_specs: list[tuple[np.ndarray, str, int, float]] = []
    norm_s1_holds: list[np.ndarray | None] = []
    norm_s1_hold_ends: list[np.ndarray | None] = []
    norm_s1_slots: list[np.ndarray | None] = []
    for idx, (raw_onsets, diff_i, meter_i, td_i) in enumerate(raw_spec_list):
        order = np.argsort(raw_onsets, kind="mergesort")
        sorted_onsets = raw_onsets[order]
        norm_specs.append((sorted_onsets, diff_i, meter_i, td_i))
        norm_s1_holds.append(
            _align_chart_prob_array(
                s1_hold_start_probs[idx] if s1_hold_start_probs is not None else None,
                order,
                name=f"s1_hold_start_probs[{idx}]",
            )
        )
        norm_s1_hold_ends.append(
            _align_chart_prob_array(
                s1_hold_end_probs[idx] if s1_hold_end_probs is not None else None,
                order,
                name=f"s1_hold_end_probs[{idx}]",
            )
        )
        norm_s1_slots.append(
            _align_chart_prob_array(
                s1_slot_probs[idx] if s1_slot_probs is not None else None,
                order,
                name=f"s1_slot_probs[{idx}]",
            )
        )
    if beat_grids is not None and len(beat_grids) != len(norm_specs):
        raise ValueError(
            f"beat_grids length ({len(beat_grids)}) must match chart_specs ({len(norm_specs)})"
        )
    if seeds is not None and len(seeds) != len(norm_specs):
        raise ValueError(
            f"seeds length ({len(seeds)}) must match chart_specs ({len(norm_specs)})"
        )
    if audio_paths is not None and len(audio_paths) != len(norm_specs):
        raise ValueError(
            f"audio_paths length ({len(audio_paths)}) must match chart_specs ({len(norm_specs)})"
        )
    if preloaded_audios is not None and len(preloaded_audios) != len(norm_specs):
        raise ValueError(
            f"preloaded_audios length ({len(preloaded_audios)}) must match chart_specs ({len(norm_specs)})"
        )
    if per_chart_decoding is not None and len(per_chart_decoding) != len(norm_specs):
        raise ValueError(
            f"per_chart_decoding length ({len(per_chart_decoding)}) must match chart_specs ({len(norm_specs)})"
        )
    resolved_bands: list[str] = []
    cal_s1_holds: list[np.ndarray | None] = []
    resolved_per_chart: list[dict[str, Any] | None] | None = (
        []
        if (per_chart_decoding is not None or selection_s1_hold_prior_per_diff)
        else None
    )
    for idx in range(len(norm_specs)):
        rd = per_chart_decoding[idx] if per_chart_decoding is not None else None
        if rd is not None and "note_kind_temperature" in rd:
            sampling.validate_note_kind_temperature(float(rd["note_kind_temperature"]))
        if rd is not None and "s1_hold_prior_jump_guard" in rd:
            sampling.validate_s1_hold_prior_jump_guard(
                str(rd["s1_hold_prior_jump_guard"])
            )
        band_i = (
            sampling.validate_rate_control_bands(str(rd["rate_control_bands"]))
            if (rd is not None and "rate_control_bands" in rd)
            else default_bands
        )
        resolved_bands.append(band_i)
        gate_i = (
            float(rd.get("s1_slot_prob_gate", selection_s1_slot_prob_gate))
            if rd is not None
            else float(selection_s1_slot_prob_gate)
        )
        width_i = (
            float(rd.get("s1_slot_prob_gate_width", selection_s1_slot_prob_gate_width))
            if rd is not None
            else float(selection_s1_slot_prob_gate_width)
        )
        cal_s1_holds.append(
            sampling.calibrate_s1_hold_start_probs(
                norm_s1_holds[idx],
                norm_s1_slots[idx],
                slot_gate=gate_i,
                slot_gate_width=width_i,
            )
        )
        if resolved_per_chart is not None:
            per_diff_i = (
                bool(rd.get("s1_hold_prior_per_diff", selection_s1_hold_prior_per_diff))
                if rd is not None
                else bool(selection_s1_hold_prior_per_diff)
            )
            if per_diff_i:
                raw_alpha = (
                    float(rd.get("s1_hold_prior_alpha", selection_s1_hold_prior_alpha))
                    if rd is not None
                    else float(selection_s1_hold_prior_alpha)
                )
                raw_center = (
                    float(
                        rd.get("s1_hold_prior_center", selection_s1_hold_prior_center)
                    )
                    if rd is not None
                    else float(selection_s1_hold_prior_center)
                )
                eff_alpha, eff_center = sampling.resolve_s1_hold_prior_params(
                    norm_specs[idx][1],
                    alpha=raw_alpha,
                    center=raw_center,
                    per_difficulty=True,
                )
                rd_out = dict(rd) if rd is not None else {}
                rd_out["s1_hold_prior_alpha"] = eff_alpha
                rd_out["s1_hold_prior_center"] = eff_center
                resolved_per_chart.append(rd_out)
            else:
                resolved_per_chart.append(rd)

    grid_per_idx: list[beat_tracking.BeatGrid | None] = [
        beat_grids[i] if beat_grids is not None else beat_grid
        for i in range(len(norm_specs))
    ]
    bpm_per_idx: list[int] = [
        (
            max(1, min(9999, int(round(grid_per_idx[i].bpm))))  # type: ignore[union-attr]
            if (beat_grids is not None and grid_per_idx[i] is not None)
            else bpm
        )
        for i in range(len(norm_specs))
    ]
    seed_per_idx: list[int] = [
        int(seeds[i]) if seeds is not None else (int(seed) + i)
        for i in range(len(norm_specs))
    ]

    results: list[tuple[np.ndarray, np.ndarray]] = [
        (np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=np.int64))
        for _ in norm_specs
    ]
    non_empty_indices = [i for i, spec in enumerate(norm_specs) if spec[0].size > 0]
    if not non_empty_indices:
        return results

    preload_fn = arrow_models.resolve_facade_hook(
        "preload_selection_audio_for_song",
        selection_audio.preload_selection_audio_for_song,
    )
    loaded = (
        preloaded_audios[non_empty_indices[0]]
        if preloaded_audios is not None
        else (
            preloaded_audio
            if preloaded_audio is not None
            else preload_fn(
                audio_paths[non_empty_indices[0]]
                if audio_paths is not None
                else audio_path,
                arrow_model,
                use_mert_cache=use_mert_cache,
            )
        )
    )
    eff_chunk_size = max(1, int(max_batch_size))

    if loaded.sel_ens is not None:
        sel_ens = loaded.sel_ens
        ens_dev = arrow_models.model_device(sel_ens)
        eff_precision, eff_compile = (
            selection_decode.resolve_selection_precision_and_compile(
                ens_dev, selection_precision, compile_selection_step
            )
        )
        loaded_pairs = [(m.model, m.experiment) for m in sel_ens.members]
        member_audio_keys = [
            selection_audio.selection_audio_cache_key(member.experiment)
            for member in sel_ens.members
        ]
        # Deduplicate chart construction across members sharing audio keys, seeds, and sweeps.
        chart_obj_cache: dict[tuple[Any, ...], Any] = {}
        onsets_bytes_by_idx: dict[int, bytes] = {}
        band_groups: dict[str, list[int]] = {}
        for orig_idx in non_empty_indices:
            band_groups.setdefault(resolved_bands[orig_idx], []).append(orig_idx)
        for band_mode, band_indices in band_groups.items():
            with sampling.rate_control_bands_scope(band_mode):
                for start in range(0, len(band_indices), eff_chunk_size):
                    chunk_indices = band_indices[start : start + eff_chunk_size]
                    chart_variants_per_chart = []
                    for orig_idx in chunk_indices:
                        item_loaded = (
                            preloaded_audios[orig_idx]
                            if preloaded_audios is not None
                            else loaded
                        )
                        assert item_loaded.song_audio_map is not None
                        item_audio_path = (
                            audio_paths[orig_idx]
                            if audio_paths is not None
                            else audio_path
                        )
                        if orig_idx not in onsets_bytes_by_idx:
                            onsets_bytes_by_idx[orig_idx] = norm_specs[orig_idx][
                                0
                            ].tobytes()
                        obytes = onsets_bytes_by_idx[orig_idx]
                        hp_arr = cal_s1_holds[orig_idx]
                        he_arr = norm_s1_hold_ends[orig_idx]
                        sp_arr = norm_s1_slots[orig_idx]
                        hp_id = id(hp_arr) if hp_arr is not None else 0
                        he_id = id(he_arr) if he_arr is not None else 0
                        sp_id = id(sp_arr) if sp_arr is not None else 0
                        base_chart_key = (
                            obytes,
                            item_audio_path,
                            int(bpm_per_idx[orig_idx]),
                            id(grid_per_idx[orig_idx]),
                            str(norm_specs[orig_idx][1]),
                            int(norm_specs[orig_idx][2]),
                            round(float(norm_specs[orig_idx][3]), 6),
                            hp_id,
                            he_id,
                            sp_id,
                        )
                        variants = []
                        for audio_key in member_audio_keys:
                            song_aud = item_loaded.song_audio_map[audio_key]
                            full_ckey = (
                                base_chart_key,
                                audio_key,
                                id(song_aud) if song_aud is not None else 0,
                            )
                            ch = chart_obj_cache.get(full_ckey)
                            if ch is None:
                                ch = selection_audio.build_selection_chart_for_onsets(
                                    norm_specs[orig_idx][0],
                                    audio_path=item_audio_path,
                                    bpm=bpm_per_idx[orig_idx],
                                    beat_grid=grid_per_idx[orig_idx],
                                    difficulty=norm_specs[orig_idx][1],
                                    meter=norm_specs[orig_idx][2],
                                    target_density=norm_specs[orig_idx][3],
                                    song_audio=song_aud,
                                    s1_hold_start_probs=hp_arr,
                                    s1_hold_end_probs=he_arr,
                                )
                                ch.s1_slot_probs = sp_arr
                                chart_obj_cache[full_ckey] = ch
                            variants.append(ch)
                        chart_variants_per_chart.append(variants)
                    codes_list = (
                        selection_eval.generate_charts_ensemble_autoregressive_batched(
                            loaded_pairs,
                            chart_variants_per_chart,
                            sel_ens.weights,
                            blend_mode=sel_ens.blend_mode,
                            device=ens_dev,
                            greedy=selection_greedy,
                            temperature=selection_temperature,
                            top_p=selection_top_p,
                            kind_preserving_top_p=selection_kind_preserving_top_p,
                            hold_start_bias=selection_hold_bias,
                            enforce_validity=True,
                            repetition_penalty_base=selection_rep_penalty,
                            crossover_penalty=selection_crossover_penalty,
                            crossover_deadband=selection_crossover_deadband,
                            doublestep_penalty=selection_doublestep_penalty,
                            s1_hold_prior_alpha=selection_s1_hold_prior_alpha,
                            s1_hold_prior_center=selection_s1_hold_prior_center,
                            s1_hold_prior_jump_guard=default_jump_guard,
                            s1_hold_end_alpha=s1_hold_end_alpha,
                            s1_hold_end_center=s1_hold_end_center,
                            s1_hold_rate_control=selection_s1_hold_rate_control,
                            s1_hold_rc_gate=selection_s1_hold_rc_gate,
                            note_kind_rate_control=selection_rate_control,
                            note_kind_temperature=selection_note_kind_temperature,
                            meta_stacker=sel_ens.meta_stacker,
                            precision=eff_precision,
                            compile_step=eff_compile,
                            compile_step_inductor=compile_step_inductor,
                            weight_int8=selection_weight_int8,
                            hold_lookahead=h_la,
                            mbr_beam=k_la,
                            mbr_use_marginal=(mode_la == "mbr"),
                            hold_lookahead_margin=margin_la,
                            seeds=[
                                seed_per_idx[orig_idx] for orig_idx in chunk_indices
                            ],
                            per_chart_decoding=(
                                [
                                    resolved_per_chart[orig_idx]
                                    for orig_idx in chunk_indices
                                ]
                                if resolved_per_chart is not None
                                else None
                            ),
                        )
                    )
                    for k, orig_idx in enumerate(chunk_indices):
                        results[orig_idx] = selection_audio.filter_nonzero_arrow_codes(
                            chart_variants_per_chart[k][0].times_sec, codes_list[k]
                        )
        return results

    assert loaded.sel_pair is not None
    sel_model, sel_exp = loaded.sel_pair
    sel_dev = arrow_models.model_device(sel_model)
    eff_precision, _ = selection_decode.resolve_selection_precision_and_compile(
        sel_dev, selection_precision, compile_selection_step
    )
    group_map: dict[tuple[str, tuple[tuple[str, Any], ...]], list[int]] = {}
    for orig_idx in non_empty_indices:
        rd = resolved_per_chart[orig_idx] if resolved_per_chart is not None else None
        gkey = (resolved_bands[orig_idx], tuple(sorted((rd or {}).items())))
        group_map.setdefault(gkey, []).append(orig_idx)
    for (band_mode, ovr_items), group_indices in group_map.items():
        ovr = dict(ovr_items)
        with sampling.rate_control_bands_scope(band_mode):
            for start in range(0, len(group_indices), eff_chunk_size):
                chunk_indices = group_indices[start : start + eff_chunk_size]
                charts = []
                for orig_idx in chunk_indices:
                    ch = selection_audio.build_selection_chart_for_onsets(
                        norm_specs[orig_idx][0],
                        audio_path=(
                            audio_paths[orig_idx]
                            if audio_paths is not None
                            else audio_path
                        ),
                        bpm=bpm_per_idx[orig_idx],
                        beat_grid=grid_per_idx[orig_idx],
                        difficulty=norm_specs[orig_idx][1],
                        meter=norm_specs[orig_idx][2],
                        target_density=norm_specs[orig_idx][3],
                        song_audio=(
                            preloaded_audios[orig_idx].song_audio
                            if preloaded_audios is not None
                            else loaded.song_audio
                        ),
                        s1_hold_start_probs=cal_s1_holds[orig_idx],
                        s1_hold_end_probs=norm_s1_hold_ends[orig_idx],
                    )
                    ch.s1_slot_probs = norm_s1_slots[orig_idx]
                    charts.append(ch)
                ovr_h = int(ovr.get("hold_lookahead", h_la))
                ovr_k = int(ovr.get("mbr_beam", k_la))
                ovr_mbr = bool(ovr.get("mbr_use_marginal", mode_la == "mbr"))
                ovr_margin = float(ovr.get("hold_lookahead_margin", margin_la))
                if ovr_h > 0 and ovr_k > 1:
                    codes_list = (
                        selection_eval.generate_charts_ensemble_autoregressive_batched(
                            [(sel_model, sel_exp)],
                            [[ch] for ch in charts],
                            [1.0],
                            blend_mode="logits",
                            device=sel_dev,
                            greedy=bool(ovr.get("greedy", selection_greedy)),
                            temperature=float(
                                ovr.get("temperature", selection_temperature)
                            ),
                            top_p=float(ovr.get("top_p", selection_top_p)),
                            kind_preserving_top_p=bool(
                                ovr.get(
                                    "kind_preserving_top_p",
                                    selection_kind_preserving_top_p,
                                )
                            ),
                            hold_start_bias=float(
                                ovr.get("hold_start_bias", selection_hold_bias)
                            ),
                            enforce_validity=True,
                            repetition_penalty_base=float(
                                ovr.get(
                                    "repetition_penalty_base", selection_rep_penalty
                                )
                            ),
                            crossover_penalty=float(
                                ovr.get(
                                    "crossover_penalty", selection_crossover_penalty
                                )
                            ),
                            crossover_deadband=float(
                                ovr.get(
                                    "crossover_deadband", selection_crossover_deadband
                                )
                            ),
                            doublestep_penalty=float(
                                ovr.get(
                                    "doublestep_penalty", selection_doublestep_penalty
                                )
                            ),
                            s1_hold_prior_alpha=float(
                                ovr.get(
                                    "s1_hold_prior_alpha", selection_s1_hold_prior_alpha
                                )
                            ),
                            s1_hold_prior_center=float(
                                ovr.get(
                                    "s1_hold_prior_center",
                                    selection_s1_hold_prior_center,
                                )
                            ),
                            s1_hold_prior_jump_guard=str(
                                ovr.get(
                                    "s1_hold_prior_jump_guard",
                                    default_jump_guard,
                                )
                            ),
                            s1_hold_end_alpha=float(
                                ovr.get("s1_hold_end_alpha", s1_hold_end_alpha)
                            ),
                            s1_hold_end_center=float(
                                ovr.get("s1_hold_end_center", s1_hold_end_center)
                            ),
                            s1_hold_rate_control=float(
                                ovr.get(
                                    "s1_hold_rate_control",
                                    selection_s1_hold_rate_control,
                                )
                            ),
                            s1_hold_rc_gate=float(
                                ovr.get(
                                    "s1_hold_rc_gate",
                                    selection_s1_hold_rc_gate,
                                )
                            ),
                            note_kind_rate_control=bool(
                                ovr.get(
                                    "note_kind_rate_control", selection_rate_control
                                )
                            ),
                            note_kind_temperature=float(
                                ovr.get(
                                    "note_kind_temperature",
                                    selection_note_kind_temperature,
                                )
                            ),
                            precision=eff_precision,
                            compile_step=False,
                            hold_lookahead=ovr_h,
                            mbr_beam=ovr_k,
                            mbr_use_marginal=ovr_mbr,
                            hold_lookahead_margin=ovr_margin,
                            seeds=[
                                seed_per_idx[orig_idx] for orig_idx in chunk_indices
                            ],
                        )
                    )
                else:
                    codes_list = selection_eval.generate_charts_autoregressive_batched(
                        sel_model,
                        charts,
                        sel_exp,
                        device=sel_dev,
                        batch_size=len(charts),
                        greedy=bool(ovr.get("greedy", selection_greedy)),
                        temperature=float(
                            ovr.get("temperature", selection_temperature)
                        ),
                        top_p=float(ovr.get("top_p", selection_top_p)),
                        kind_preserving_top_p=bool(
                            ovr.get(
                                "kind_preserving_top_p", selection_kind_preserving_top_p
                            )
                        ),
                        hold_start_bias=float(
                            ovr.get("hold_start_bias", selection_hold_bias)
                        ),
                        enforce_validity=True,
                        repetition_penalty_base=float(
                            ovr.get("repetition_penalty_base", selection_rep_penalty)
                        ),
                        crossover_penalty=float(
                            ovr.get("crossover_penalty", selection_crossover_penalty)
                        ),
                        crossover_deadband=float(
                            ovr.get("crossover_deadband", selection_crossover_deadband)
                        ),
                        doublestep_penalty=float(
                            ovr.get("doublestep_penalty", selection_doublestep_penalty)
                        ),
                        s1_hold_prior_alpha=float(
                            ovr.get(
                                "s1_hold_prior_alpha", selection_s1_hold_prior_alpha
                            )
                        ),
                        s1_hold_prior_center=float(
                            ovr.get(
                                "s1_hold_prior_center", selection_s1_hold_prior_center
                            )
                        ),
                        s1_hold_prior_jump_guard=str(
                            ovr.get(
                                "s1_hold_prior_jump_guard",
                                default_jump_guard,
                            )
                        ),
                        s1_hold_end_alpha=float(
                            ovr.get("s1_hold_end_alpha", s1_hold_end_alpha)
                        ),
                        s1_hold_end_center=float(
                            ovr.get("s1_hold_end_center", s1_hold_end_center)
                        ),
                        s1_hold_rate_control=float(
                            ovr.get(
                                "s1_hold_rate_control",
                                selection_s1_hold_rate_control,
                            )
                        ),
                        s1_hold_rc_gate=float(
                            ovr.get(
                                "s1_hold_rc_gate",
                                selection_s1_hold_rc_gate,
                            )
                        ),
                        note_kind_rate_control=bool(
                            ovr.get("note_kind_rate_control", selection_rate_control)
                        ),
                        note_kind_temperature=float(
                            ovr.get(
                                "note_kind_temperature", selection_note_kind_temperature
                            )
                        ),
                        precision=eff_precision,
                        weight_int8=selection_weight_int8,
                        seeds=[seed_per_idx[orig_idx] for orig_idx in chunk_indices],
                    )
                for k, orig_idx in enumerate(chunk_indices):
                    results[orig_idx] = selection_audio.filter_nonzero_arrow_codes(
                        charts[k].times_sec, codes_list[k]
                    )
    return results


__all__ = [
    "decode_arrows_for_onsets",
    "decode_pack_arrows_for_onsets",
]
