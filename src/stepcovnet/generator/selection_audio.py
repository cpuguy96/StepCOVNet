"""Stage-2 song audio preloading, chart building, and non-blank code filtering."""

from __future__ import annotations

import collections.abc
import dataclasses
import pathlib
from typing import Any

import numpy as np
import torch

from stepcovnet import beat_tracking
from stepcovnet.core import multiscale_logmel as ddc_features
from stepcovnet.generator import arrow_models, sm_format
from stepcovnet.stage1 import inference as _bt_onset_models
from stepcovnet.stage2 import config as selection_config
from stepcovnet.stage2 import constants as selection_constants
from stepcovnet.stage2 import datasets as selection_datasets


def _resolve_bt_mert_loader(bt_mod: Any) -> Any:
    s1_mod = arrow_models.resolve_facade_attr("stage1_inference", _bt_onset_models)
    public_fn = getattr(s1_mod, "load_or_extract_mert_for_audio", None)
    bt_public_fn = getattr(bt_mod, "load_or_extract_mert_for_audio", None)
    default_fn = _bt_onset_models.load_or_extract_mert_for_audio
    if bt_public_fn is not None and bt_public_fn is not default_fn:
        return bt_public_fn
    if public_fn is not None:
        return public_fn
    return default_fn


def load_selection_song_audio(
    audio_path: str,
    selection_exp: selection_config.SelectionExperimentConfig,
    *,
    device: torch.device,
    use_mert_cache: bool,
) -> np.ndarray | None:
    """Load or extract 100 Hz song audio matching ``selection_exp.dataset``.

    Args:
        audio_path: Path to the source audio file.
        selection_exp: Stage-2 selection experiment config.
        device: Target compute device for optional MERT extraction.
        use_mert_cache: Whether to read/write the shared MERT feature cache.

    Returns:
        100 Hz feature array, or ``None`` when ``audio_feature_type == 'none'``.

    Raises:
        ValueError: If ``audio_feature_type`` is unsupported.
    """
    audio_type = selection_exp.dataset.audio_feature_type
    if audio_type == selection_constants.AUDIO_TYPE_NONE:
        return None
    if audio_type == selection_constants.AUDIO_TYPE_MEL:
        ddc_mod = arrow_models.resolve_facade_attr("ddc_features", ddc_features)
        cache_path = ddc_mod.feature_cache_path(audio_path)
        if cache_path.is_file():
            return np.asarray(np.load(cache_path), dtype=np.float32)
        return ddc_mod.load_or_compute_ddc_logmel(audio_path, cache=False)
    if audio_type == selection_constants.AUDIO_TYPE_MERT:
        bt_mod = arrow_models.resolve_facade_attr("beat_tracking", beat_tracking)
        suffix = (
            selection_exp.dataset.mert_file_suffix
            or beat_tracking.DEFAULT_MERT_CACHE_SUFFIX
        )
        mert_loader = _resolve_bt_mert_loader(bt_mod)
        device_str = "cuda" if device.type == "cuda" else "cpu"

        def _load_one(cache_suffix: str) -> np.ndarray:
            arr = np.asarray(
                mert_loader(
                    audio_path,
                    mert_cache_suffix=cache_suffix,
                    device=device_str,
                    use_mert_cache=use_mert_cache,
                ),
                dtype=np.float32,
            )
            if arr.ndim == 3:
                arr = arr.mean(axis=1)
            return arr

        primary = _load_one(suffix)
        sec_suffix = str(
            getattr(selection_exp.dataset, "secondary_mert_file_suffix", "") or ""
        ).strip()
        if not sec_suffix:
            return primary
        secondary = _load_one(sec_suffix)
        return selection_datasets.concat_dual_ssl_arrays(
            primary,
            secondary,
            audio_path=audio_path,
            primary_suffix=suffix,
            secondary_suffix=sec_suffix,
            dtype=np.float32,
        )
    raise ValueError(f"Unsupported selection audio_feature_type: {audio_type!r}")


def arrow_model_requires_stems48(arrow_model: Any) -> bool:
    """Return True if any loaded Stage-2 model enables ``use_drum_local_sim_input``."""
    if arrow_model is None:
        return False
    members = getattr(arrow_model, "members", None)
    if members is not None:
        return any(arrow_model_requires_stems48(m) for m in members)
    exp = getattr(arrow_model, "experiment", None)
    if exp is None and isinstance(arrow_model, tuple) and len(arrow_model) >= 2:
        exp = arrow_model[1]
    ds = getattr(exp, "dataset", None)
    return bool(getattr(ds, "use_drum_local_sim_input", False))


def arrow_model_requires_chroma(arrow_model: Any) -> bool:
    """Return True if any loaded Stage-2 model enables ``use_chroma_contour_sim_input``."""
    if arrow_model is None:
        return False
    members = getattr(arrow_model, "members", None)
    if members is not None:
        return any(arrow_model_requires_chroma(m) for m in members)
    exp = getattr(arrow_model, "experiment", None)
    if exp is None and isinstance(arrow_model, tuple) and len(arrow_model) >= 2:
        exp = arrow_model[1]
    ds = getattr(exp, "dataset", None)
    return bool(getattr(ds, "use_chroma_contour_sim_input", False))


def _load_chroma_for_song(audio_path: str) -> np.ndarray | None:
    """Load 12-bin harmonic chroma once per song, sharing active musicality cache."""
    if not audio_path:
        return None
    from stepcovnet.musicality import audio as musicality_audio  # noqa: PLC0415
    from stepcovnet.stage2 import motif_local_sim  # noqa: PLC0415

    sidecar = motif_local_sim.resolve_chroma_path(audio_path)
    if sidecar is not None:
        try:
            arr = np.load(sidecar, allow_pickle=False)
            if arr.ndim == 2 and arr.shape[0] == 12:
                return np.asarray(arr, dtype=np.float32)
        except (OSError, ValueError):
            pass
    active_cache = musicality_audio.get_active_musicality_audio_cache()
    key = str(pathlib.Path(audio_path).resolve()) if active_cache is not None else ""
    if active_cache is not None and key in active_cache:
        feats = active_cache[key]
        return feats.chroma if feats is not None else None
    disk_dir = musicality_audio.get_active_musicality_audio_cache_dir()
    feats = musicality_audio.extract_audio_features_for_musicality(
        audio_path,
        sr=motif_local_sim.DEFAULT_CHROMA_SR,
        hop_length=motif_local_sim.DEFAULT_CHROMA_HOP_LENGTH,
        cache_dir=disk_dir,
    )
    if active_cache is not None and feats is not None:
        active_cache[key] = feats
    return feats.chroma if feats is not None else None


def build_selection_chart_for_onsets(
    onsets: np.ndarray,
    *,
    audio_path: str,
    bpm: int,
    beat_grid: beat_tracking.BeatGrid | None,
    difficulty: str,
    meter: int,
    target_density: float,
    song_audio: np.ndarray | None,
    s1_hold_start_probs: np.ndarray | None = None,
    s1_hold_end_probs: np.ndarray | None = None,
    s1_jump_probs: np.ndarray | None = None,
    motif_prior_alpha: float = 0.0,
    stems48_44k: np.ndarray | None = None,
    disallow_sibling_stems48: bool = False,
    chroma: np.ndarray | None = None,
    chroma_sr: int = 22050,
    chroma_hop_length: int = 220,
    disallow_sibling_chroma: bool = False,
) -> selection_datasets.SelectionChart:
    """Construct a :class:`SelectionChart` from placed onset timestamps.

    Args:
        onsets: 1D array of onset timestamps in seconds.
        audio_path: Path to the source audio file.
        bpm: Fallback song BPM when ``beat_grid`` is ``None``.
        beat_grid: Optional tracked :class:`beat_tracking.BeatGrid`.
        difficulty: Lowercase difficulty label.
        meter: StepMania numeric chart meter.
        target_density: Fallback chart density when ``onsets`` is empty.
        song_audio: Optional preloaded 100 Hz song audio feature array.
        s1_hold_start_probs: Optional 1D array of Stage-1 ``hold_start``
            probabilities aligned with ``onsets``.
        s1_hold_end_probs: Optional 1D array of Stage-1 ``hold_end``
            probabilities aligned with ``onsets``.

    Returns:
        Populated :class:`selection_datasets.SelectionChart` ready for decoding.
    """
    raw_onsets = np.asarray(onsets, dtype=np.float64).reshape(-1)
    order = np.argsort(raw_onsets, kind="mergesort")
    times_sec = raw_onsets[order]
    n = int(times_sec.shape[0])
    aligned_s1_holds: np.ndarray | None = None
    if s1_hold_start_probs is not None:
        hp_arr = np.asarray(s1_hold_start_probs, dtype=np.float32).reshape(-1)
        if hp_arr.shape[0] != n:
            raise ValueError(
                f"s1_hold_start_probs length ({hp_arr.shape[0]}) must match onsets ({n})"
            )
        aligned_s1_holds = hp_arr[order]
    aligned_s1_hold_ends: np.ndarray | None = None
    if s1_hold_end_probs is not None:
        he_arr = np.asarray(s1_hold_end_probs, dtype=np.float32).reshape(-1)
        if he_arr.shape[0] != n:
            raise ValueError(
                f"s1_hold_end_probs length ({he_arr.shape[0]}) must match onsets ({n})"
            )
        aligned_s1_hold_ends = he_arr[order]
    aligned_s1_jumps: np.ndarray | None = None
    if s1_jump_probs is not None:
        jp_arr = np.asarray(s1_jump_probs, dtype=np.float32).reshape(-1)
        if jp_arr.shape[0] != n:
            raise ValueError(
                f"s1_jump_probs length ({jp_arr.shape[0]}) must match onsets ({n})"
            )
        aligned_s1_jumps = jp_arr[order]
    bpm_f = max(float(beat_grid.bpm) if beat_grid is not None else float(bpm), 1.0)
    beats = (
        beat_grid.times_to_beats(times_sec)
        if beat_grid is not None
        else times_sec * (bpm_f / 60.0)
    )
    delta_prev = np.zeros((n,), dtype=np.float32)
    delta_next = np.zeros((n,), dtype=np.float32)
    if n > 1:
        diffs = np.clip(
            np.diff(beats), 0.0, selection_constants.MAX_DELTA_BEATS
        ).astype(np.float32)
        delta_prev[1:] = diffs
        delta_next[:-1] = diffs
    beat_phase = np.mod(beats, 1.0).astype(np.float32)
    span_beats = max(1.0, float(beats[-1] - beats[0])) if n > 1 else 1.0
    chart_density = float(n) / span_beats if n > 0 else float(target_density)
    return selection_datasets.SelectionChart(
        song_key=pathlib.Path(audio_path).stem or "generated",
        difficulty=str(difficulty).strip().lower(),
        meter=int(meter),
        bpm=bpm_f,
        density=chart_density,
        times_sec=times_sec,
        beats=beats,
        arrow_codes=np.zeros((n,), dtype=np.int64),
        delta_beat_prev=delta_prev,
        delta_beat_next=delta_next,
        beat_phase=beat_phase,
        hold_states=np.zeros((n, selection_constants.N_PANELS), dtype=np.float32),
        audio_path=str(audio_path),
        panel_recency=np.ones((n, selection_constants.N_PANELS), dtype=np.float32),
        s1_hold_start_probs=aligned_s1_holds,
        s1_hold_end_probs=aligned_s1_hold_ends,
        s1_jump_probs=aligned_s1_jumps,
        stems48_44k=stems48_44k,
        disallow_sibling_stems48=bool(disallow_sibling_stems48),
        chroma=chroma,
        chroma_sr=int(chroma_sr),
        chroma_hop_length=int(chroma_hop_length),
        disallow_sibling_chroma=bool(disallow_sibling_chroma),
        motif_prior_alpha=float(motif_prior_alpha),
        _song_audio_loader=(lambda: song_audio) if song_audio is not None else None,
    )


def selection_audio_cache_key(
    selection_exp: selection_config.SelectionExperimentConfig,
) -> tuple[str, str]:
    """Return cache key ``(audio_feature_type, mert_file_suffix)`` for ``selection_exp``."""
    suffix = (
        selection_exp.dataset.mert_file_suffix
        or beat_tracking.DEFAULT_MERT_CACHE_SUFFIX
    )
    sec_suffix = str(
        getattr(selection_exp.dataset, "secondary_mert_file_suffix", "") or ""
    ).strip()
    cache_suffix = f"{suffix}+{sec_suffix}" if sec_suffix else suffix
    return (selection_exp.dataset.audio_feature_type, cache_suffix)


def load_selection_song_audio_map(
    audio_path: str,
    experiments: collections.abc.Sequence[selection_config.SelectionExperimentConfig],
    *,
    device: torch.device,
    use_mert_cache: bool,
) -> dict[tuple[str, str], np.ndarray | None]:
    """Load and deduplicate song-level audio features across Stage-2 checkpoints."""
    audio_map: dict[tuple[str, str], np.ndarray | None] = {}
    for exp in experiments:
        key = selection_audio_cache_key(exp)
        if key not in audio_map:
            audio_map[key] = load_selection_song_audio(
                audio_path,
                exp,
                device=device,
                use_mert_cache=use_mert_cache,
            )
    return audio_map


@dataclasses.dataclass(frozen=True)
class PreloadedSelectionAudio:
    """Preloaded Stage-2 song audio features shared across chart difficulties.

    Attributes:
        sel_pair: Unpacked ``(model, config)`` pair for single-model Stage-2.
        sel_ens: Unpacked :class:`SelectionEnsembleArrowModelWrapper` for ensembles.
        song_audio: Preloaded 100 Hz song audio array for single-model Stage-2.
        song_audio_map: Deduplicated audio feature cache map for Stage-2 ensembles.
    """

    sel_pair: tuple[torch.nn.Module, selection_config.SelectionExperimentConfig] | None
    sel_ens: arrow_models.SelectionEnsembleArrowModelWrapper | None
    song_audio: np.ndarray | None
    song_audio_map: dict[tuple[str, str], np.ndarray | None] | None
    chroma: np.ndarray | None = None


def preload_selection_audio_for_song(
    audio_path: str,
    arrow_model: Any,
    *,
    use_mert_cache: bool = True,
) -> PreloadedSelectionAudio:
    """Unpack a Stage-2 arrow model and preload its song-level audio features.

    Args:
        audio_path: Path to the source audio file.
        arrow_model: Loaded Stage-2 selection wrapper, ``(model, config)`` pair,
            or :class:`SelectionEnsembleArrowModelWrapper`.
        use_mert_cache: Whether to read/write the shared MERT disk cache.

    Returns:
        :class:`PreloadedSelectionAudio` reusable across difficulties of ``audio_path``.

    Raises:
        ValueError: If ``arrow_model`` is not a supported Stage-2 selection object.
    """
    sel_ens = arrow_models.unpack_selection_arrow_ensemble(arrow_model)
    sel_pair = (
        None
        if sel_ens is not None
        else arrow_models.unpack_selection_arrow_model(arrow_model)
    )
    if sel_ens is None and sel_pair is None:
        raise ValueError(
            "Expected a Stage-2 selection wrapper, (model, config) pair, or "
            f"ensemble, got {type(arrow_model).__name__}"
        )
    song_audio = (
        load_selection_song_audio(
            audio_path,
            sel_pair[1],
            device=arrow_models.model_device(sel_pair[0]),
            use_mert_cache=use_mert_cache,
        )
        if sel_pair is not None
        else None
    )
    song_audio_map = (
        load_selection_song_audio_map(
            audio_path,
            [m.experiment for m in sel_ens.members],
            device=arrow_models.model_device(sel_ens),
            use_mert_cache=use_mert_cache,
        )
        if sel_ens is not None
        else None
    )
    chroma = (
        _load_chroma_for_song(audio_path)
        if arrow_model_requires_chroma(arrow_model)
        else None
    )
    return PreloadedSelectionAudio(
        sel_pair=sel_pair,
        sel_ens=sel_ens,
        song_audio=song_audio,
        song_audio_map=song_audio_map,
        chroma=chroma,
    )


def filter_nonzero_arrow_codes(
    times_sec: np.ndarray,
    codes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Filter out blank (``0``) arrow codes while preserving timestamp alignment.

    Args:
        times_sec: 1D float array of step timestamps in seconds.
        codes: 1D integer array of predicted arrow codes in ``0..255``.

    Returns:
        Tuple ``(filtered_times_sec, filtered_codes)`` as ``float64`` and ``int64``.
    """
    t_arr = np.asarray(times_sec, dtype=np.float64).reshape(-1)
    c_arr = np.asarray(codes, dtype=np.int64).reshape(-1)
    mask = c_arr != 0
    return t_arr[mask], c_arr[mask]


def codes_to_note_rows(
    times_sec: np.ndarray,
    codes: np.ndarray,
    *,
    roll_probs: np.ndarray | None = None,
    roll_threshold: float = 0.5,
) -> list[tuple[str, str]]:
    """Convert predicted arrow codes to ``(timestamp_str, arrow_str)`` rows.

    When ``roll_probs`` ``(N, 4)`` is provided (aligned with ``codes`` before
    blank filtering) and ``roll_threshold <= 1.0``, sustain-head ``'2'`` panels
    with ``roll_probs[t, p] >= roll_threshold`` are emitted as StepMania roll
    heads (``'4'``).
    """
    t_arr = np.asarray(times_sec, dtype=np.float64).reshape(-1)
    c_arr = np.asarray(codes, dtype=np.int64).reshape(-1)
    mask = c_arr != 0
    filt_times = t_arr[mask]
    filt_codes = c_arr[mask]
    int_to_b4 = arrow_models.resolve_facade_hook(
        "int_to_base4_string",
        sm_format.int_to_base4_string,
        legacy_name="_int_to_base4_string",
    )
    arrow_strs = [int_to_b4(int(code_i), min_digits=4) for code_i in filt_codes]
    if roll_probs is not None and float(roll_threshold) <= 1.0 and arrow_strs:
        from stepcovnet.stage2.evaluation import roll_predict  # noqa: PLC0415

        filt_rolls = np.asarray(roll_probs, dtype=np.float32)[mask]
        arrow_strs = roll_predict.apply_rolls_to_arrow_rows(
            arrow_strs, filt_rolls, threshold=float(roll_threshold)
        )
    return [
        (str(float(onset)), arrow_s)
        for onset, arrow_s in zip(filt_times, arrow_strs, strict=True)
    ]


__all__ = [
    "PreloadedSelectionAudio",
    "build_selection_chart_for_onsets",
    "codes_to_note_rows",
    "filter_nonzero_arrow_codes",
    "load_selection_song_audio",
    "load_selection_song_audio_map",
    "preload_selection_audio_for_song",
    "selection_audio_cache_key",
    "arrow_model_requires_chroma",
    "arrow_model_requires_stems48",
]
