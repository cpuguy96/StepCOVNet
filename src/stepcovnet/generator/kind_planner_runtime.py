"""Production Stage-2A Note-Kind Planner loading, feature reuse, and kwarg helpers."""

from __future__ import annotations

import collections.abc
import dataclasses
import inspect
import pathlib
from typing import Any

import numpy as np
import torch

from stepcovnet import beat_tracking
from stepcovnet.beat_tracking import beat_grid as beat_grid_mod
from stepcovnet.core import preset_validators
from stepcovnet.generator import presets, selection_audio
from stepcovnet.slot48 import spectral48
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage2 import kind_planner
from stepcovnet.stage2.evaluation import sampling
from stepcovnet.stage2.kind_planner import batch as kind_planner_batch
from stepcovnet.stage2.kind_planner import features as kp_feat

VALID_S2A_POOL_MODES = presets.VALID_S2A_POOL_MODES
DEFAULT_S2A_POOL_MODE = presets.DEFAULT_S2A_POOL_MODE
DEFAULT_EXTREME_TWIST_PENALTY = presets.DEFAULT_EXTREME_TWIST_PENALTY
S2A_ADAPTIVE_BAND_NAME = presets.S2A_ADAPTIVE_BAND_NAME
validate_s2a_pool_mode = presets.validate_s2a_pool_mode
validate_extreme_twist_penalty = presets.validate_extreme_twist_penalty


@dataclasses.dataclass(frozen=True)
class Stage2APackOutputs:
    """Per-difficulty Stage-2A note-kind predictions aligned with placed onsets.

    Attributes:
        hold_start_probs_by_diff: ``(n_steps,)`` float32 hold-start probabilities.
        hold_end_probs_by_diff: ``(n_steps,)`` float32 hold-end probabilities.
        jump_probs_by_diff: ``(n_steps,)`` float32 jump probabilities.
        posteriors_by_diff: ``(n_steps, 5)`` float32
            ``[log_p_tap, log_p_jump, log_p_hs, log_p_he, logit_hold_active]``.
        kind_probs_by_diff: ``(n_steps, 4)`` float32 normalized note-kind probs.
    """

    hold_start_probs_by_diff: dict[str, np.ndarray]
    hold_end_probs_by_diff: dict[str, np.ndarray]
    jump_probs_by_diff: dict[str, np.ndarray]
    posteriors_by_diff: dict[str, np.ndarray]
    kind_probs_by_diff: dict[str, np.ndarray]
    stems48: np.ndarray | None = None
    accomp_hpss48: np.ndarray | None = None
    spectral48_44k: np.ndarray | None = None
    chart_rates_by_diff: dict[str, tuple[float, float]] | None = None


def rate_control_band_choices() -> list[str]:
    """Return CLI choices for ``--selection_rate_control_bands`` incl. ``s2a_adaptive``."""
    return list(
        dict.fromkeys([*sampling.VALID_RATE_CONTROL_BANDS, S2A_ADAPTIVE_BAND_NAME])
    )


def should_keep_s1_priors(
    *,
    keep_s1_priors: bool = False,
    pool_weight: float = sampling.DEFAULT_S2A_POOL_WEIGHT,
    logodds_beta: float = sampling.DEFAULT_S2A_LOGODDS_BETA,
    jump_logodds_beta: float = sampling.DEFAULT_S2A_JUMP_LOGODDS_BETA,
) -> bool:
    """Return whether Stage-1 acoustic priors stay intact alongside Stage-2A.

    Matches :meth:`stepcovnet.e2e_eval.types.E2eDecodingConfig.keep_s1_priors_with_kind_planner`.
    """
    return (
        bool(keep_s1_priors)
        or float(pool_weight) > 0.0
        or float(logodds_beta) > 0.0
        or float(jump_logodds_beta) > 0.0
    )


def optional_stage2_kwargs(
    target_fn: Any,
    *,
    s2a_kind_pool_mode: str = DEFAULT_S2A_POOL_MODE,
    extreme_twist_penalty: float = DEFAULT_EXTREME_TWIST_PENALTY,
) -> dict[str, Any]:
    """Return Phase-1 Stage-2 kwargs accepted by ``target_fn``.

    Raises:
        ValueError: If a non-default knob is requested but ``target_fn`` does
            not yet accept that keyword argument.
    """
    mode = validate_s2a_pool_mode(s2a_kind_pool_mode)
    twist_pen = validate_extreme_twist_penalty(extreme_twist_penalty)
    try:
        params = inspect.signature(target_fn).parameters
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
    except (TypeError, ValueError):
        params = {}
        has_var_kw = False

    out: dict[str, Any] = {}
    if "s2a_kind_pool_mode" in params or has_var_kw:
        out["s2a_kind_pool_mode"] = mode
    elif mode != DEFAULT_S2A_POOL_MODE:
        raise ValueError(
            f"{getattr(target_fn, '__name__', target_fn)} does not support "
            f"s2a_kind_pool_mode={mode!r}."
        )

    if "extreme_twist_penalty" in params or has_var_kw:
        out["extreme_twist_penalty"] = twist_pen
    elif twist_pen > 0.0:
        raise ValueError(
            f"{getattr(target_fn, '__name__', target_fn)} does not support "
            f"extreme_twist_penalty={twist_pen!r}."
        )
    return out


def resolve_kind_planner_path(raw_path: str | None) -> str | None:
    """Resolve an optional Stage-2A checkpoint path relative to the repo root."""
    if raw_path is None:
        return None
    stripped = str(raw_path).strip()
    if not stripped:
        return None
    return str(presets.resolve_checkpoint_path(stripped))


def resolve_kind_planner_spec_paths(
    raw_path: str | pathlib.Path | None,
    raw_paths: collections.abc.Sequence[str | pathlib.Path] | None = None,
    raw_weights: collections.abc.Sequence[float] | None = None,
) -> tuple[tuple[str, ...], tuple[float, ...]]:
    """Resolve single or multi-model Stage-2A paths against repo/app roots."""
    paths, norm_weights = preset_validators.resolve_kind_planner_spec(
        raw_path, raw_paths, raw_weights
    )
    if not paths:
        return ((), ())
    resolved = tuple(str(presets.resolve_checkpoint_path(p)) for p in paths)
    return resolved, norm_weights


def resolve_song_muq(
    preloaded: selection_audio.PreloadedSelectionAudio | None,
    audio_path: str,
    *,
    device: torch.device | str = "cpu",
    use_mert_cache: bool = True,
) -> np.ndarray | None:
    """Reuse preloaded 100 Hz MuQ features, sibling ``.muq.npy``, or offline cache."""
    if preloaded is not None:
        audio_map = getattr(preloaded, "song_audio_map", None)
        if isinstance(audio_map, dict):
            mapped = audio_map.get(("mert", ".muq.npy"))
            if mapped is not None:
                return mapped
        sel_pair = getattr(preloaded, "sel_pair", None)
        song_audio = getattr(preloaded, "song_audio", None)
        if sel_pair is not None and song_audio is not None:
            ds = getattr(sel_pair[1], "dataset", None)
            if (
                ds is not None
                and getattr(ds, "audio_feature_type", None) == "mert"
                and str(getattr(ds, "mert_file_suffix", "") or "").strip() == ".muq.npy"
                and not str(getattr(ds, "secondary_mert_file_suffix", "") or "").strip()
            ):
                return song_audio
    if kp_feat.resolve_muq_path(audio_path) is not None:
        return None
    dev = torch.device(device)
    dev_str = "cuda" if dev.type == "cuda" else "cpu"
    return np.asarray(
        stage1_inference.load_or_extract_mert_for_audio(
            audio_path,
            mert_cache_suffix=".muq.npy",
            device=dev_str,
            use_mert_cache=use_mert_cache,
        ),
        dtype=np.float32,
    )


def resolve_beat_synced_spectral48_44k(
    audio_path: str,
    beat_grid: beat_tracking.BeatGrid,
    *,
    device: torch.device | str | None = None,
) -> np.ndarray:
    """Compute beat-grid-aligned 48-ch ``spectral48_44k`` reusing Phase-1 cache."""
    fn = spectral48.compute_beat_synced_spectral48_44k_features
    if (
        getattr(fn, "__module__", "") == spectral48.__name__
        and pathlib.Path(audio_path).is_file()
    ):
        phase1_cache = stage1_inference.get_active_phase1_audio_cache()
        if phase1_cache is not None:
            sp_cache = phase1_cache.setdefault("spectral48_44k_frames", {})
            cached_frames = sp_cache.get(str(audio_path))
            if cached_frames is None:
                y, actual_sr = beat_grid_mod.load_mono_audio_cached(
                    audio_path, sr=spectral48.SPECTRAL48_44K_SR
                )
                cached_frames = spectral48.extract_spectral48_44k_frame_features(
                    audio_path,
                    sr=int(actual_sr),
                    y=y,
                    device=device,
                )
                sp_cache[str(audio_path)] = cached_frames
            feats, f_times = cached_frames
            return spectral48.align_spectral48_features_to_beats(
                feats, f_times, beat_grid.beat_times_with_end
            ).astype(np.float16, copy=False)
        y, actual_sr = beat_grid_mod.load_mono_audio_cached(
            audio_path, sr=spectral48.SPECTRAL48_44K_SR
        )
        return fn(
            audio_path,
            beat_grid.beat_times_with_end,
            sr=int(actual_sr),
            y=y,
            device=device,
        ).astype(np.float16, copy=False)
    return fn(audio_path, beat_grid.beat_times_with_end).astype(np.float16, copy=False)


def predict_pack_stage2a_priors_and_posteriors(
    ckpt_path: str | pathlib.Path | collections.abc.Sequence[str | pathlib.Path],
    *,
    chart_specs: collections.abc.Sequence[tuple[str, np.ndarray, int, float]],
    beat_grid: beat_tracking.BeatGrid,
    audio_path: str,
    preloaded: selection_audio.PreloadedSelectionAudio | None = None,
    device: torch.device | str | None = None,
    use_mert_cache: bool = True,
    stems48: np.ndarray | None = None,
    accomp_hpss48: np.ndarray | None = None,
    spectral48_44k: np.ndarray | None = None,
    weights: collections.abc.Sequence[float] | None = None,
) -> Stage2APackOutputs:
    """Load Stage-2A member(s) once and run inference across ``chart_specs``.

    Reuses already-extracted song MuQ features from ``preloaded`` (or sibling
    ``.muq.npy`` / local cache) and extracts beat-grid-aligned ``stems48_44k``,
    ``accomp_hpss48``, and ``spectral48_44k`` at most once when required by any
    checkpoint in the ensemble. MuQ-only checkpoints never touch sidecars.
    """
    if isinstance(ckpt_path, (str, pathlib.Path)):
        raw_paths, norm_weights = preset_validators.resolve_kind_planner_spec(
            ckpt_path, None, weights
        )
    else:
        raw_paths, norm_weights = preset_validators.resolve_kind_planner_spec(
            None, ckpt_path, weights
        )
    if not raw_paths:
        raise ValueError("ckpt_path must specify at least one Stage-2A checkpoint")
    resolved_paths = tuple(str(presets.resolve_checkpoint_path(p)) for p in raw_paths)
    resolved = resolved_paths[0]
    dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    # Warm/reuse module-level cache so each checkpoint loads exactly once.
    loaded_models = [kind_planner.load_kind_planner(p, dev) for p in resolved_paths]
    needs_stems48 = kind_planner.kind_planner_requires_stems48(
        resolved_paths if len(resolved_paths) > 1 else resolved
    )
    needs_accomp_hpss48 = any(
        bool(getattr(getattr(m, "cfg", None), "use_accomp_hpss48", False))
        for m in loaded_models
    )
    needs_spectral48_44k = any(
        bool(getattr(getattr(m, "cfg", None), "use_spectral48_44k", False))
        for m in loaded_models
    )
    needs_chart_rate_head = any(
        bool(getattr(getattr(m, "cfg", None), "use_chart_rate_head", False))
        for m in loaded_models
    )
    eff_stems48 = stems48
    if needs_stems48 and eff_stems48 is None:
        eff_stems48 = stage1_inference.resolve_beat_synced_stems48_44k(
            audio_path,
            beat_grid,
            device=dev,
            use_mert_cache=use_mert_cache,
            is_oracle_grid=False,
        )
    eff_hpss48 = accomp_hpss48
    if needs_accomp_hpss48 and eff_hpss48 is None:
        eff_hpss48 = stage1_inference.resolve_beat_synced_accomp_hpss48(
            audio_path,
            beat_grid,
            device=dev,
            use_mert_cache=use_mert_cache,
            is_oracle_grid=False,
        )
    eff_spec48 = spectral48_44k
    if needs_spectral48_44k and eff_spec48 is None:
        eff_spec48 = resolve_beat_synced_spectral48_44k(
            audio_path,
            beat_grid,
            device=dev,
        )
    song_muq = resolve_song_muq(
        preloaded,
        audio_path,
        device=dev,
        use_mert_cache=use_mert_cache,
    )

    hs_by_diff: dict[str, np.ndarray] = {}
    he_by_diff: dict[str, np.ndarray] = {}
    jp_by_diff: dict[str, np.ndarray] = {}
    post_by_diff: dict[str, np.ndarray] = {}
    probs_by_diff: dict[str, np.ndarray] = {}
    chart_rates_by_diff: dict[str, tuple[float, float]] = {}
    target_arg: str | tuple[str, ...] = (
        resolved if len(resolved_paths) == 1 else resolved_paths
    )
    weight_kw: dict[str, Any] = (
        {"weights": norm_weights} if len(resolved_paths) > 1 else {}
    )
    with torch.inference_mode():
        pred_fn = kind_planner.predict_chart_kind_priors_and_posteriors
        pred_is_default = getattr(pred_fn, "__module__", "") in {
            kind_planner.__name__,
            kind_planner.model.__name__,
        }
        use_batched = pred_is_default and (
            len(chart_specs) > 1 or needs_chart_rate_head or len(resolved_paths) > 1
        )
        if use_batched:
            batch_items = [
                kind_planner_batch.KindPlannerChartInput(
                    times_sec=onsets,
                    beat_grid=beat_grid,
                    audio_path=audio_path,
                    difficulty=str(diff_name).strip().lower(),
                    meter=int(meter),
                    target_density=float(target_density),
                    stems48=eff_stems48,
                    accomp_hpss48=eff_hpss48,
                    spectral48_44k=eff_spec48,
                    song_muq=song_muq,
                )
                for diff_name, onsets, meter, target_density in chart_specs
            ]
            if needs_chart_rate_head:
                rich_preds = kind_planner_batch.predict_charts_kind_outputs_batched(
                    target_arg, batch_items, device=dev, **weight_kw
                )
                spec_preds = list(
                    zip(
                        chart_specs,
                        [
                            (
                                p.p_hs,
                                p.p_he,
                                p.p_jump,
                                p.posteriors,
                                p.predicted_chart_rates,
                            )
                            for p in rich_preds
                        ],
                        strict=True,
                    )
                )
            else:
                raw_preds = kind_planner_batch.predict_charts_kind_priors_and_posteriors_batched(
                    target_arg, batch_items, device=dev, **weight_kw
                )
                spec_preds = list(
                    zip(
                        chart_specs,
                        [(r[0], r[1], r[2], r[3], None) for r in raw_preds],
                        strict=True,
                    )
                )
        else:
            extra_slot_kw: dict[str, Any] = dict(weight_kw)
            if needs_accomp_hpss48:
                extra_slot_kw["accomp_hpss48"] = eff_hpss48
            if needs_spectral48_44k:
                extra_slot_kw["spectral48_44k"] = eff_spec48
            spec_preds = []
            for spec in chart_specs:
                p_hs, p_he, p_jmp, posteriors = pred_fn(
                    target_arg,
                    times_sec=spec[1],
                    beat_grid=beat_grid,
                    audio_path=audio_path,
                    difficulty=str(spec[0]).strip().lower(),
                    meter=int(spec[2]),
                    target_density=float(spec[3]),
                    device=dev,
                    stems48=eff_stems48,
                    song_muq=song_muq,
                    **extra_slot_kw,
                )
                spec_preds.append((spec, (p_hs, p_he, p_jmp, posteriors, None)))
        for (diff_name, _onsets, _meter, _td), (
            p_hs,
            p_he,
            p_jmp,
            posteriors,
            cr,
        ) in spec_preds:
            hs_by_diff[diff_name] = p_hs
            he_by_diff[diff_name] = p_he
            jp_by_diff[diff_name] = p_jmp
            post_by_diff[diff_name] = posteriors
            probs_by_diff[diff_name] = (
                np.exp(posteriors[:, : kind_planner.N_ACTIVE_NOTE_KINDS]).astype(
                    np.float32, copy=False
                )
                if posteriors.shape[0] > 0
                else np.zeros((0, kind_planner.N_ACTIVE_NOTE_KINDS), dtype=np.float32)
            )
            if cr is not None:
                chart_rates_by_diff[diff_name] = cr
    return Stage2APackOutputs(
        hold_start_probs_by_diff=hs_by_diff,
        hold_end_probs_by_diff=he_by_diff,
        jump_probs_by_diff=jp_by_diff,
        posteriors_by_diff=post_by_diff,
        kind_probs_by_diff=probs_by_diff,
        stems48=eff_stems48,
        accomp_hpss48=eff_hpss48,
        spectral48_44k=eff_spec48,
        chart_rates_by_diff=chart_rates_by_diff or None,
    )


def merge_stage2a_priors(
    s2a: Stage2APackOutputs,
    *,
    hold_probs_by_diff: dict[str, np.ndarray],
    hold_end_probs_by_diff: dict[str, np.ndarray],
    jump_probs_by_diff: dict[str, np.ndarray],
    keep_s1_priors: bool = False,
    pool_weight: float = sampling.DEFAULT_S2A_POOL_WEIGHT,
    logodds_beta: float = sampling.DEFAULT_S2A_LOGODDS_BETA,
    jump_logodds_beta: float = sampling.DEFAULT_S2A_JUMP_LOGODDS_BETA,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Preserve Stage-1 48f priors when decoupled, else substitute Stage-2A priors."""
    if should_keep_s1_priors(
        keep_s1_priors=keep_s1_priors,
        pool_weight=pool_weight,
        logodds_beta=logodds_beta,
        jump_logodds_beta=jump_logodds_beta,
    ):
        return hold_probs_by_diff, hold_end_probs_by_diff, jump_probs_by_diff
    return (
        dict(s2a.hold_start_probs_by_diff),
        dict(s2a.hold_end_probs_by_diff),
        dict(s2a.jump_probs_by_diff),
    )


def align_stage2a_posteriors(
    raw_posteriors: np.ndarray | None,
    order: np.ndarray,
    *,
    name: str = "stage2a_posteriors",
) -> np.ndarray | None:
    """Validate and sort ``(n_steps, D)`` Stage-2A posteriors by ``order``."""
    if raw_posteriors is None:
        return None
    p_arr = np.asarray(raw_posteriors, dtype=np.float32)
    if (
        p_arr.ndim != 2
        or int(p_arr.shape[0]) != int(order.shape[0])
        or int(p_arr.shape[1]) < kind_planner.N_ACTIVE_NOTE_KINDS
    ):
        raise ValueError(
            f"{name} shape {p_arr.shape!r} must match "
            f"({order.shape[0]}, >={kind_planner.N_ACTIVE_NOTE_KINDS})"
        )
    return p_arr[order]


__all__ = [
    "DEFAULT_EXTREME_TWIST_PENALTY",
    "DEFAULT_S2A_POOL_MODE",
    "S2A_ADAPTIVE_BAND_NAME",
    "Stage2APackOutputs",
    "VALID_S2A_POOL_MODES",
    "align_stage2a_posteriors",
    "merge_stage2a_priors",
    "optional_stage2_kwargs",
    "predict_pack_stage2a_priors_and_posteriors",
    "rate_control_band_choices",
    "resolve_beat_synced_spectral48_44k",
    "resolve_kind_planner_path",
    "resolve_kind_planner_spec_paths",
    "resolve_song_muq",
    "should_keep_s1_priors",
    "validate_extreme_twist_penalty",
    "validate_s2a_pool_mode",
]
