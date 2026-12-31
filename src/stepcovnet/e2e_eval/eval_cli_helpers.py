"""Validation, fingerprinting, sweep loading, and summary printing for E2E eval CLI."""

from __future__ import annotations

import argparse
import collections.abc
import hashlib
import json
import logging
import math
import pathlib
from typing import Any

import torch

from stepcovnet import e2e_eval
from stepcovnet.core import preset_validators
from stepcovnet.e2e_eval import multi_suite
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage1.inference import phrase_consistency
from stepcovnet.stage2 import evaluation as selection_eval
from stepcovnet.stage2.evaluation import sampling

logger = logging.getLogger(__name__)


def checkpoint_uses_struct_bar(checkpoint_path: str | pathlib.Path) -> bool:
    """Return True if a checkpoint's ``model_config`` or companion JSON enables ``use_struct_bar``."""
    path = pathlib.Path(checkpoint_path)
    if path.is_file():
        payload: Any = None
        try:
            payload = torch.load(
                path, map_location="cpu", weights_only=False, mmap=True
            )
        except TypeError:
            try:
                payload = torch.load(path, map_location="cpu", weights_only=False)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Failed to inspect checkpoint metadata %s (%s); falling back to companion JSON.",
                    path,
                    exc,
                )
                payload = None
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed to inspect checkpoint metadata %s (%s); falling back to companion JSON.",
                path,
                exc,
            )
            payload = None
        if isinstance(payload, dict):
            model_cfg = payload.get("model_config")
            if isinstance(model_cfg, dict):
                return bool(model_cfg.get("use_struct_bar", False))
            if "use_struct_bar" in payload:
                return bool(payload.get("use_struct_bar", False))
    for cfg_path in stage1_inference.iter_checkpoint_config_candidates(path):
        if not cfg_path.is_file():
            continue
        try:
            json_payload = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            continue
        if not isinstance(json_payload, dict):
            continue
        json_model_cfg = json_payload.get("model")
        if isinstance(json_model_cfg, dict) and bool(
            json_model_cfg.get("use_struct_bar", False)
        ):
            return True
        if bool(json_payload.get("use_struct_bar", False)):
            return True
    return False


_checkpoint_uses_struct_bar = checkpoint_uses_struct_bar


def compute_onset_fingerprint(
    *,
    onset_paths: list[str],
    onset_weights: list[float] | None,
    onset_hold_weights: list[float] | None = None,
    onset_jump_weights: list[float] | None = None,
    onset_intro_weights: list[float] | None = None,
    onset_combiner_path: str | None = None,
    threshold: float,
    beat_tracker: str,
    snap_beats: bool,
    subslot_offset_scale: float = 0.0,
    s1_bar_phase_tta: bool = False,
    s1_intro_preroll_beats: int = 0,
    s1_intro_threshold: float | None = None,
    s1_beat_vocab_blend_weight: float = 0.0,
    s1_beat_hmm_alpha: float = 0.0,
    s1_beat_card_weight: float = 0.0,
    s1_density_clamp_band: float = 0.0,
    s1_density_clamp_max_shift: float = 0.8,
    s1_gap4_nms_prob_cap: float = 0.0,
    s1_phrase_consistency_alpha: float = 0.0,
    s1_phrase_consistency_sim_threshold: float = 0.85,
    s1_phrase_consistency_lags: collections.abc.Sequence[int] | None = None,
    s1_quiet_rel_db: float | None = None,
    s1_quiet_window_sec: float = 0.25,
    struct_bar_flags: list[bool] | None = None,
    data_root: pathlib.Path | None = None,
) -> str:
    """Build a stable cache fingerprint for Stage-1 onset model + grid config."""
    resolved = []
    sb_flags: list[bool] = (
        list(struct_bar_flags)
        if struct_bar_flags is not None and len(struct_bar_flags) == len(onset_paths)
        else []
    )
    reuse_sb = bool(sb_flags) or (
        struct_bar_flags is not None and len(onset_paths) == 0
    )
    for p in onset_paths:
        path = pathlib.Path(p)
        stat_path = (
            path if (path.is_absolute() or data_root is None) else data_root / path
        )
        stat_tag = (
            f"{stat_path.stat().st_mtime_ns}:{stat_path.stat().st_size}"
            if stat_path.is_file()
            else "missing"
        )
        resolved.append(f"{path.as_posix()}@{stat_tag}")
        if not reuse_sb:
            sb_flags.append(_checkpoint_uses_struct_bar(stat_path))
    # Bump s1_decode_v to 5 after opening-beat downbeat rescue, isolated 16th-stream
    # hole continuity, and isolated fast triplet-vs-8th collision NMS.
    payload: dict[str, Any] = {
        "s1_decode_v": 5,
        "onset_paths": resolved,
        "onset_weights": [float(w) for w in onset_weights] if onset_weights else [],
        "threshold": float(threshold),
        "beat_tracker": str(beat_tracker),
        "snap_beats": bool(snap_beats),
    }
    if any(sb_flags):
        payload["struct_bar_models"] = sb_flags
    if onset_hold_weights:
        payload["onset_hold_weights"] = [float(w) for w in onset_hold_weights]
    if onset_jump_weights:
        payload["onset_jump_weights"] = [float(w) for w in onset_jump_weights]
    if onset_intro_weights:
        payload["onset_intro_weights"] = [float(w) for w in onset_intro_weights]
    if onset_combiner_path:
        c_path = pathlib.Path(onset_combiner_path)
        c_stat_path = (
            c_path
            if (c_path.is_absolute() or data_root is None)
            else data_root / c_path
        )
        c_stat = (
            f"{c_stat_path.stat().st_mtime_ns}:{c_stat_path.stat().st_size}"
            if c_stat_path.is_file()
            else "missing"
        )
        payload["onset_combiner_path"] = f"{c_path.as_posix()}@{c_stat}"
    scale = float(subslot_offset_scale)
    if scale != 0.0:
        payload["subslot_offset_scale"] = scale
    if bool(s1_bar_phase_tta):
        payload["s1_bar_phase_tta"] = True
    intro_preroll = int(s1_intro_preroll_beats)
    if intro_preroll > 0:
        payload["s1_intro_preroll_beats"] = intro_preroll
    if s1_intro_threshold is not None:
        payload["s1_intro_threshold"] = float(s1_intro_threshold)
    blend_w = float(s1_beat_vocab_blend_weight)
    if blend_w != 0.0:
        payload["s1_beat_vocab_blend_weight"] = blend_w
    hmm_alpha = float(s1_beat_hmm_alpha)
    if hmm_alpha != 0.0:
        payload["s1_beat_hmm_alpha"] = hmm_alpha
    card_w = float(s1_beat_card_weight)
    if card_w != 0.0:
        payload["s1_beat_card_weight"] = card_w
    clamp_band = float(s1_density_clamp_band)
    if clamp_band != 0.0:
        payload["s1_density_clamp_band"] = clamp_band
        payload["s1_density_clamp_max_shift"] = float(s1_density_clamp_max_shift)
    gap4_cap = float(s1_gap4_nms_prob_cap)
    if gap4_cap != 0.0:
        payload["s1_gap4_nms_prob_cap"] = gap4_cap
    phrase_alpha = float(s1_phrase_consistency_alpha)
    if phrase_alpha != 0.0:
        raw_lags = (
            phrase_consistency.DEFAULT_PHRASE_LAGS
            if s1_phrase_consistency_lags is None
            else s1_phrase_consistency_lags
        )
        payload["s1_phrase_consistency_alpha"] = phrase_alpha
        payload["s1_phrase_consistency_sim_threshold"] = float(
            s1_phrase_consistency_sim_threshold
        )
        payload["s1_phrase_consistency_lags"] = [int(lag) for lag in raw_lags]
    if s1_quiet_rel_db is not None:
        payload["s1_quiet_rel_db"] = float(s1_quiet_rel_db)
        payload["s1_quiet_window_sec"] = float(s1_quiet_window_sec)
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]


def validate_decoding_knobs(
    *,
    alpha: float,
    center: float,
    nk_temp: float,
    slot_gate: float,
    slot_gate_width: float,
    rate_control_bands: str,
    stream_jump_damping: float = 0.0,
    s1_hold_rate_control: float = 0.0,
    s1_hold_rc_gate: float = 0.0,
    crossover_penalty: float = 0.0,
    crossover_deadband: float = 0.0,
    subslot_offset_scale: float = 0.0,
    s1_intro_preroll_beats: int = 0,
    s1_intro_threshold: float | None = None,
    s1_beat_vocab_blend_weight: float = 0.0,
    s1_beat_hmm_alpha: float = 0.0,
    s1_beat_card_weight: float = 0.0,
    s1_density_clamp_band: float = 0.0,
    s1_density_clamp_max_shift: float = 0.8,
    s1_gap4_nms_prob_cap: float = 0.0,
    s1_phrase_consistency_alpha: float = 0.0,
    s1_phrase_consistency_sim_threshold: float = 0.85,
    s1_quiet_rel_db: float | None = None,
    s1_quiet_window_sec: float = 0.25,
    hold_lookahead: int = 0,
    mbr_beam: int = 4,
    mbr_mode: str = "mbr",
    hold_lookahead_margin: float = 0.0,
    hold_lookahead_top_m: int = 0,
    s1_hold_prior_jump_guard: str = sampling.DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD,
    s1_hold_end_alpha: float = sampling.DEFAULT_S1_HOLD_END_ALPHA,
    s1_hold_end_center: float = sampling.DEFAULT_S1_HOLD_END_CENTER,
    threshold: float = 0.5,
    joint_rerank_lambda: float = 0.0,
    joint_rerank_top_m: int = 2,
    joint_rerank_low: float = 0.35,
    joint_rerank_high: float = 0.65,
    joint_rerank_max_candidates: int = 8,
    s2a_logodds_beta: float = sampling.DEFAULT_S2A_LOGODDS_BETA,
    s2a_jump_logodds_beta: float = sampling.DEFAULT_S2A_JUMP_LOGODDS_BETA,
    s2a_kind_pool_weight: float = sampling.DEFAULT_S2A_POOL_WEIGHT,
    s2a_kind_pool_mode: str = sampling.DEFAULT_S2A_POOL_MODE,
    extreme_twist_penalty: float = 0.0,
    fast_jack_penalty: float | None = None,
    fast_jump_overlap_penalty: float | None = None,
    fast_jack_max_ms: float = sampling.DEFAULT_FAST_JACK_MAX_MS,
    fourgram_rep_penalty: float = sampling.DEFAULT_FOURGRAM_REP_PENALTY,
    trill_penalty: float = sampling.DEFAULT_TRILL_PENALTY,
    cycle_penalty: float = sampling.DEFAULT_CYCLE_PENALTY,
    drum_repeat_jack_bonus: float = sampling.DEFAULT_DRUM_REPEAT_JACK_BONUS,
    learned_verifier_path: str | None = None,
    learned_verifier_mode: str = preset_validators.DEFAULT_LEARNED_VERIFIER_MODE,
    learned_verifier_blend: float = preset_validators.DEFAULT_LEARNED_VERIFIER_BLEND,
) -> None:
    """Validate Stage-1 and Stage-2 decoding knobs for CLI and sweep configs."""
    stage1_inference.validate_subslot_offset_scale(subslot_offset_scale)
    stage1_inference.validate_s1_intro_preroll_beats(s1_intro_preroll_beats)
    stage1_inference.validate_s1_intro_threshold(s1_intro_threshold)
    sampling.validate_s2a_logodds_beta(s2a_logodds_beta)
    sampling.validate_s2a_jump_logodds_beta(s2a_jump_logodds_beta)
    sampling.validate_s2a_pool_weight(s2a_kind_pool_weight)
    sampling.validate_s2a_pool_mode(s2a_kind_pool_mode)
    sampling.validate_extreme_twist_penalty(extreme_twist_penalty)
    preset_validators.validate_learned_verifier_path(learned_verifier_path)
    preset_validators.validate_learned_verifier_mode(learned_verifier_mode)
    preset_validators.validate_learned_verifier_blend(learned_verifier_blend)
    if fast_jack_penalty is not None:
        sampling.validate_fast_transition_penalty(
            fast_jack_penalty, name="selection_fast_jack_penalty"
        )
    if fast_jump_overlap_penalty is not None:
        sampling.validate_fast_transition_penalty(
            fast_jump_overlap_penalty, name="selection_fast_jump_overlap_penalty"
        )
    sampling.validate_fast_jack_max_ms(fast_jack_max_ms)
    sampling.validate_fourgram_rep_penalty(fourgram_rep_penalty)
    sampling.validate_trill_penalty(trill_penalty)
    sampling.validate_cycle_penalty(cycle_penalty)
    sampling.validate_drum_repeat_jack_bonus(drum_repeat_jack_bonus)
    blend_w_f = float(s1_beat_vocab_blend_weight)
    if not math.isfinite(blend_w_f) or blend_w_f < 0.0:
        raise ValueError(
            "s1_beat_vocab_blend_weight must be finite and >= 0.0, "
            f"got {s1_beat_vocab_blend_weight!r}"
        )
    hmm_alpha_f = float(s1_beat_hmm_alpha)
    if not math.isfinite(hmm_alpha_f) or not (0.0 <= hmm_alpha_f <= 1.0):
        raise ValueError(
            "s1_beat_hmm_alpha must be finite and in [0.0, 1.0], "
            f"got {s1_beat_hmm_alpha!r}"
        )
    stage1_inference.validate_s1_beat_card_weight(s1_beat_card_weight)
    stage1_inference.validate_s1_density_clamp_and_nms(
        s1_density_clamp_band,
        s1_density_clamp_max_shift,
        s1_gap4_nms_prob_cap,
    )
    stage1_inference.validate_s1_phrase_consistency(
        s1_phrase_consistency_alpha,
        s1_phrase_consistency_sim_threshold,
    )
    stage1_inference.validate_s1_quiet_gate(s1_quiet_rel_db, s1_quiet_window_sec)
    alpha_f = float(alpha)
    if not math.isfinite(alpha_f) or alpha_f < 0.0:
        raise ValueError(
            f"selection_s1_hold_prior_alpha must be finite and >= 0.0, got {alpha!r}"
        )
    center_f = float(center)
    if not math.isfinite(center_f) or not (0.0 <= center_f <= 1.0):
        raise ValueError(
            f"selection_s1_hold_prior_center must be in [0.0, 1.0], got {center!r}"
        )
    sampling.validate_note_kind_temperature(nk_temp)
    gate_f = float(slot_gate)
    if not math.isfinite(gate_f) or not (0.0 <= gate_f <= 1.0):
        raise ValueError(
            f"selection_s1_slot_prob_gate must be in [0.0, 1.0], got {slot_gate!r}"
        )
    width_f = float(slot_gate_width)
    if not math.isfinite(width_f) or width_f <= 0.0:
        raise ValueError(
            f"selection_s1_slot_prob_gate_width must be finite and > 0.0, got {slot_gate_width!r}"
        )
    sampling.validate_rate_control_bands(rate_control_bands)
    sampling.validate_stream_jump_damping(stream_jump_damping)
    sampling.validate_s1_hold_rate_control(s1_hold_rate_control)
    sampling.validate_s1_hold_rc_gate(s1_hold_rc_gate)
    if not math.isfinite(float(crossover_penalty)):
        raise ValueError(
            f"selection_crossover_penalty must be finite, got {crossover_penalty!r}"
        )
    sampling.validate_crossover_deadband(crossover_deadband)
    sampling.validate_hold_lookahead_options(
        hold_lookahead,
        mbr_beam,
        hold_lookahead_margin=hold_lookahead_margin,
        mbr_mode=mbr_mode,
    )
    selection_eval.validate_hold_lookahead_top_m(hold_lookahead_top_m)
    sampling.validate_s1_hold_prior_jump_guard(s1_hold_prior_jump_guard)
    sampling.validate_s1_hold_end_params(s1_hold_end_alpha, s1_hold_end_center)
    jr_lam = float(joint_rerank_lambda)
    if not math.isfinite(jr_lam) or jr_lam < 0.0:
        raise ValueError(
            f"joint_rerank_lambda must be finite and >= 0.0, got {joint_rerank_lambda!r}"
        )
    if int(joint_rerank_top_m) < 1:
        raise ValueError(f"joint_rerank_top_m must be >= 1, got {joint_rerank_top_m!r}")
    if not 1 <= int(joint_rerank_max_candidates) <= 8:
        raise ValueError(
            "joint_rerank_max_candidates must be in [1, 8], "
            f"got {joint_rerank_max_candidates!r}"
        )
    jr_lo = float(joint_rerank_low)
    jr_hi = float(joint_rerank_high)
    if jr_lam > 0.0 and not (0.0 < jr_lo < float(threshold) < jr_hi < 1.0):
        raise ValueError(
            "must satisfy 0 < joint_rerank_low < threshold < joint_rerank_high < 1, "
            f"got ({jr_lo}, {threshold}, {jr_hi})"
        )


def validate_cli_args(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> None:
    """Validate mutually exclusive CLI model and suite arguments."""
    has_single = bool(getattr(args, "training_index_paths", None))
    raw_suites = getattr(args, "suite_specs", None)
    has_suites = bool(raw_suites)
    suite_out_dir = str(getattr(args, "suite_output_dir", "") or "").strip()
    skip_existing = bool(getattr(args, "skip_existing_outputs", False))
    if has_single and has_suites:
        parser.error("Pass either --training_index_paths or --suite_specs, not both.")
    if (
        (hasattr(args, "training_index_paths") or hasattr(args, "suite_specs"))
        and not has_single
        and not has_suites
    ):
        parser.error("One of --training_index_paths or --suite_specs is required.")
    if has_suites:
        if not suite_out_dir:
            parser.error("--suite_specs requires --suite_output_dir.")
        if str(getattr(args, "output", "") or "").strip():
            parser.error(
                "Use --suite_output_dir instead of --output with --suite_specs."
            )
        try:
            multi_suite.parse_suite_specs(raw_suites)
        except ValueError as exc:
            parser.error(str(exc))
    elif suite_out_dir or skip_existing:
        parser.error(
            "--suite_output_dir and --skip_existing_outputs require --suite_specs."
        )
    if args.onset_model_paths and args.onset_model_path:
        parser.error("Pass either --onset_model_path or --onset_model_paths, not both.")
    if args.onset_weights and not args.onset_model_paths:
        parser.error("--onset_weights requires --onset_model_paths.")
    if args.onset_hold_weights is not None:
        if not args.onset_model_paths:
            parser.error("--onset_hold_weights requires --onset_model_paths.")
        try:
            stage1_inference.normalize_onset_weights(
                len(args.onset_model_paths),
                args.onset_hold_weights,
                label="onset_hold_weights",
            )
        except ValueError as exc:
            parser.error(str(exc))
    if getattr(args, "onset_jump_weights", None) is not None:
        if not args.onset_model_paths:
            parser.error("--onset_jump_weights requires --onset_model_paths.")
        try:
            stage1_inference.normalize_onset_weights(
                len(args.onset_model_paths),
                args.onset_jump_weights,
                label="onset_jump_weights",
            )
        except ValueError as exc:
            parser.error(str(exc))
    if getattr(args, "onset_intro_weights", None) is not None:
        if not args.onset_model_paths:
            parser.error("--onset_intro_weights requires --onset_model_paths.")
        try:
            stage1_inference.normalize_onset_weights(
                len(args.onset_model_paths),
                args.onset_intro_weights,
                label="onset_intro_weights",
            )
        except ValueError as exc:
            parser.error(str(exc))
    if getattr(args, "onset_combiner_path", None) and (
        not args.onset_model_paths or len(args.onset_model_paths) < 2
    ):
        parser.error(
            "--onset_combiner_path requires --onset_model_paths with >= 2 models."
        )
    if args.arrow_model_paths and args.arrow_model_path:
        parser.error("Pass either --arrow_model_path or --arrow_model_paths, not both.")
    if args.arrow_meta_stacker_path and not args.arrow_model_paths:
        parser.error("--arrow_meta_stacker_path requires --arrow_model_paths.")
    try:
        preset_validators.resolve_kind_planner_spec(
            getattr(args, "selection_kind_planner_path", None),
            getattr(args, "selection_kind_planner_paths", None),
            getattr(args, "selection_kind_planner_weights", None),
        )
    except ValueError as exc:
        parser.error(str(exc))
    raw_q_db = getattr(args, "s1_quiet_rel_db", None)
    try:
        validate_decoding_knobs(
            alpha=float(getattr(args, "selection_s1_hold_prior_alpha", 0.0)),
            center=float(getattr(args, "selection_s1_hold_prior_center", 0.25)),
            nk_temp=float(getattr(args, "selection_note_kind_temperature", 1.0)),
            slot_gate=float(getattr(args, "selection_s1_slot_prob_gate", 0.0)),
            slot_gate_width=float(
                getattr(
                    args,
                    "selection_s1_slot_prob_gate_width",
                    sampling.DEFAULT_S1_SLOT_PROB_GATE_WIDTH,
                )
            ),
            rate_control_bands=str(getattr(args, "selection_rate_control_bands", "v4")),
            stream_jump_damping=float(
                getattr(args, "selection_stream_jump_damping", 0.0)
            ),
            s1_hold_rate_control=float(
                getattr(args, "selection_s1_hold_rate_control", 0.0)
            ),
            s1_hold_rc_gate=float(getattr(args, "selection_s1_hold_rc_gate", 0.0)),
            crossover_penalty=float(getattr(args, "selection_crossover_penalty", 0.0)),
            crossover_deadband=float(
                getattr(args, "selection_crossover_deadband", 0.0)
            ),
            subslot_offset_scale=float(getattr(args, "subslot_offset_scale", 0.0)),
            s1_intro_preroll_beats=int(getattr(args, "s1_intro_preroll_beats", 0)),
            s1_intro_threshold=getattr(args, "s1_intro_threshold", None),
            s1_beat_vocab_blend_weight=float(
                getattr(args, "s1_beat_vocab_blend_weight", 0.0)
            ),
            s1_beat_hmm_alpha=float(getattr(args, "s1_beat_hmm_alpha", 0.0)),
            s1_beat_card_weight=float(getattr(args, "s1_beat_card_weight", 0.0)),
            s1_density_clamp_band=float(getattr(args, "s1_density_clamp_band", 0.0)),
            s1_density_clamp_max_shift=float(
                getattr(args, "s1_density_clamp_max_shift", 0.8)
            ),
            s1_gap4_nms_prob_cap=float(getattr(args, "s1_gap4_nms_prob_cap", 0.0)),
            s1_phrase_consistency_alpha=float(
                getattr(args, "s1_phrase_consistency_alpha", 0.0)
            ),
            s1_phrase_consistency_sim_threshold=float(
                getattr(args, "s1_phrase_consistency_sim_threshold", 0.85)
            ),
            s1_quiet_rel_db=(None if raw_q_db is None else float(raw_q_db)),
            s1_quiet_window_sec=float(getattr(args, "s1_quiet_window_sec", 0.25)),
            hold_lookahead=int(getattr(args, "selection_hold_lookahead", 0)),
            mbr_beam=int(getattr(args, "selection_mbr_beam", 4)),
            mbr_mode=str(getattr(args, "selection_mbr_mode", "mbr")),
            hold_lookahead_margin=float(
                getattr(args, "selection_hold_lookahead_margin", 0.0)
            ),
            hold_lookahead_top_m=int(
                getattr(args, "selection_hold_lookahead_top_m", 0)
            ),
            s1_hold_prior_jump_guard=str(
                getattr(
                    args,
                    "selection_s1_hold_prior_jump_guard",
                    sampling.DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD,
                )
            ),
            s1_hold_end_alpha=float(
                getattr(args, "s1_hold_end_alpha", sampling.DEFAULT_S1_HOLD_END_ALPHA)
            ),
            s1_hold_end_center=float(
                getattr(args, "s1_hold_end_center", sampling.DEFAULT_S1_HOLD_END_CENTER)
            ),
            threshold=float(getattr(args, "threshold", 0.5)),
            joint_rerank_lambda=float(getattr(args, "joint_rerank_lambda", 0.0)),
            joint_rerank_top_m=int(getattr(args, "joint_rerank_top_m", 2)),
            joint_rerank_low=float(getattr(args, "joint_rerank_low", 0.35)),
            joint_rerank_high=float(getattr(args, "joint_rerank_high", 0.65)),
            joint_rerank_max_candidates=int(
                getattr(args, "joint_rerank_max_candidates", 8)
            ),
            s2a_logodds_beta=float(
                getattr(
                    args,
                    "selection_kind_planner_logodds_beta",
                    sampling.DEFAULT_S2A_LOGODDS_BETA,
                )
            ),
            s2a_jump_logodds_beta=float(
                getattr(
                    args,
                    "selection_kind_planner_jump_logodds_beta",
                    sampling.DEFAULT_S2A_JUMP_LOGODDS_BETA,
                )
            ),
            s2a_kind_pool_weight=float(
                getattr(
                    args,
                    "selection_kind_planner_pool_weight",
                    sampling.DEFAULT_S2A_POOL_WEIGHT,
                )
            ),
            s2a_kind_pool_mode=str(
                getattr(
                    args,
                    "selection_kind_planner_pool_mode",
                    sampling.DEFAULT_S2A_POOL_MODE,
                )
            ),
            extreme_twist_penalty=float(
                getattr(args, "selection_extreme_twist_penalty", 0.0)
            ),
            fast_jack_penalty=getattr(args, "selection_fast_jack_penalty", None),
            fast_jump_overlap_penalty=getattr(
                args, "selection_fast_jump_overlap_penalty", None
            ),
            fast_jack_max_ms=getattr(
                args,
                "selection_fast_jack_max_ms",
                sampling.DEFAULT_FAST_JACK_MAX_MS,
            ),
            fourgram_rep_penalty=float(
                getattr(
                    args,
                    "selection_fourgram_rep_penalty",
                    sampling.DEFAULT_FOURGRAM_REP_PENALTY,
                )
            ),
            trill_penalty=float(
                getattr(
                    args,
                    "selection_trill_penalty",
                    sampling.DEFAULT_TRILL_PENALTY,
                )
            ),
            cycle_penalty=float(
                getattr(
                    args,
                    "selection_cycle_penalty",
                    sampling.DEFAULT_CYCLE_PENALTY,
                )
            ),
            drum_repeat_jack_bonus=float(
                getattr(
                    args,
                    "selection_drum_repeat_jack_bonus",
                    sampling.DEFAULT_DRUM_REPEAT_JACK_BONUS,
                )
            ),
            learned_verifier_path=getattr(
                args, "selection_learned_verifier_path", None
            ),
            learned_verifier_mode=getattr(
                args,
                "selection_learned_verifier_mode",
                preset_validators.DEFAULT_LEARNED_VERIFIER_MODE,
            ),
            learned_verifier_blend=getattr(
                args,
                "selection_learned_verifier_blend",
                preset_validators.DEFAULT_LEARNED_VERIFIER_BLEND,
            ),
        )
    except ValueError as exc:
        parser.error(str(exc))


def print_summary(report: dict[str, Any]) -> None:
    """Print a concise summary of E2E scores, guardrails, and stage attribution."""
    print(
        f"E2E Eval ({report.get('run_name') or 'unnamed'}): "
        f"{report['n_songs']} songs / {report['n_charts']} charts"
    )
    for mode, summary in report["modes"].items():
        guard = (
            "PASS"
            if summary["guardrails_pass"]
            else f"FAIL({','.join(summary['guardrail_failures'])})"
        )
        print(
            f"  [{mode}] e2e_score={summary['e2e_score']:.4f} "
            f"evF1@20={summary['ev_f1_20ms']:.4f} "
            f"evF1@50={summary['ev_f1_50ms']:.4f} "
            f"KindAcc={summary['matched_note_kind_acc']:.4f} "
            f"K4Acc={summary['matched_k4_arrow_acc']:.4f} "
            f"ArrowJSD={summary['arrow_dist_match']:.4f} "
            f"Style={summary['style_match']:.4f} "
            f"Dens={summary['density_ratio']:.3f} "
            f"Viol={summary['n_violations']} "
            f"SMCol={summary.get('sm_tick_collisions', 0)} "
            f"Mono={summary['pack_monotonicity_rate']:.3f} "
            f"{summary['sec_per_song']:.2f}s/song [{guard}]"
        )
    attr = report.get("attribution", {})
    print(
        f"  Attribution ({attr.get('attribution_scope', 'unknown')}): "
        f"primary_bottleneck={attr.get('primary_bottleneck')} -> "
        f"{attr.get('recommended_action')}"
    )
    perf = report.get("perf_profile", {})
    if perf:
        chart_info = (
            f", s/chart={perf.get('sec_per_chart_decode', 0.0):.2f}s"
            if int(perf.get("n_chart_decodes", 0)) > 0
            else ""
        )
        print(
            f"  Perf ({perf.get('status', 'PASS')}): "
            f"total={perf.get('total_eval_s', 0.0):.2f}s "
            f"(audio={perf.get('audio_load_s', 0.0):.2f}s, "
            f"beat={perf.get('beat_track_s', 0.0):.2f}s, "
            f"s1={perf.get('stage1_s', 0.0):.2f}s, "
            f"s2={perf.get('stage2_s', 0.0):.2f}s, "
            f"score={perf.get('scoring_s', 0.0):.2f}s, "
            f"cache_hit={perf.get('cache_hit_pct', 0.0):.1f}%{chart_info})"
        )
        for warn in perf.get("warnings", []):
            print(f"  {warn}")
        for note in perf.get("notes", []):
            print(f"  {note}")
    sil = report.get("silence_grounding", {})
    if sil.get("checked"):
        print(
            f"  Silence grounding: n_pred={sil.get('silence_n_pred', 0)} "
            f"({'PASS' if sil.get('passed') else 'FAIL'})"
        )
    e2e_mode = report["modes"].get("e2e")
    if e2e_mode and e2e_mode.get("worst_songs"):
        worst_fmt = ", ".join(
            f"{w['song_key']} (evF1={w['ev_f1_20ms']:.3f}, Kind={w['matched_note_kind_acc']:.3f})"
            for w in e2e_mode["worst_songs"]
        )
        print(f"  Worst songs (e2e): {worst_fmt}")


def load_sweep_configs(
    sweep_path: str, base_cfg: e2e_eval.E2eDecodingConfig
) -> list[e2e_eval.E2eDecodingConfig]:
    """Load candidate decoding override dicts from ``sweep_path``."""
    raw = json.loads(pathlib.Path(sweep_path).read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(
            "--sweep_config must point to a non-empty JSON list of objects"
        )
    valid_fields = {f.name for f in base_cfg.__dataclass_fields__.values()}
    configs: list[e2e_eval.E2eDecodingConfig] = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("Each entry in --sweep_config must be a JSON object")
        overrides = {k: v for k, v in item.items() if k in valid_fields}
        unknown = set(item.keys()) - valid_fields
        if unknown:
            raise ValueError(
                f"Unknown decoding config field(s) in sweep: {sorted(unknown)}"
            )
        if (
            "selection_kind_planner_paths" in overrides
            and overrides["selection_kind_planner_paths"] is not None
        ):
            raw_kp_paths = overrides["selection_kind_planner_paths"]
            if isinstance(raw_kp_paths, (str, bytes)) or not isinstance(
                raw_kp_paths, collections.abc.Sequence
            ):
                raise ValueError(
                    "selection_kind_planner_paths in sweep must be a list of path strings"
                )
            cleaned_kp_paths: list[str] = []
            for idx, p in enumerate(raw_kp_paths):
                if not isinstance(p, str) or not p.strip():
                    raise ValueError(
                        f"selection_kind_planner_paths[{idx}] in sweep must be a non-empty string, got {p!r}"
                    )
                cleaned_kp_paths.append(p.strip())
            overrides["selection_kind_planner_paths"] = tuple(cleaned_kp_paths)
        if (
            "selection_kind_planner_weights" in overrides
            and overrides["selection_kind_planner_weights"] is not None
        ):
            raw_kp_w = overrides["selection_kind_planner_weights"]
            if isinstance(raw_kp_w, (str, bytes)) or not isinstance(
                raw_kp_w, collections.abc.Sequence
            ):
                raise ValueError(
                    "selection_kind_planner_weights in sweep must be a list of positive floats"
                )
            overrides["selection_kind_planner_weights"] = tuple(raw_kp_w)
        cfg = e2e_eval.E2eDecodingConfig(**{**base_cfg.__dict__, **overrides})
        cfg.kind_planner_spec()
        validate_decoding_knobs(
            alpha=cfg.selection_s1_hold_prior_alpha,
            center=cfg.selection_s1_hold_prior_center,
            nk_temp=cfg.selection_note_kind_temperature,
            slot_gate=cfg.selection_s1_slot_prob_gate,
            slot_gate_width=cfg.selection_s1_slot_prob_gate_width,
            rate_control_bands=cfg.selection_rate_control_bands,
            stream_jump_damping=cfg.selection_stream_jump_damping,
            s1_hold_rate_control=cfg.selection_s1_hold_rate_control,
            s1_hold_rc_gate=cfg.selection_s1_hold_rc_gate,
            crossover_penalty=cfg.selection_crossover_penalty,
            crossover_deadband=cfg.selection_crossover_deadband,
            subslot_offset_scale=cfg.subslot_offset_scale,
            s1_intro_preroll_beats=cfg.s1_intro_preroll_beats,
            s1_intro_threshold=cfg.s1_intro_threshold,
            s1_beat_vocab_blend_weight=cfg.s1_beat_vocab_blend_weight,
            s1_beat_hmm_alpha=cfg.s1_beat_hmm_alpha,
            s1_beat_card_weight=cfg.s1_beat_card_weight,
            s1_density_clamp_band=cfg.s1_density_clamp_band,
            s1_density_clamp_max_shift=cfg.s1_density_clamp_max_shift,
            s1_gap4_nms_prob_cap=cfg.s1_gap4_nms_prob_cap,
            s1_phrase_consistency_alpha=cfg.s1_phrase_consistency_alpha,
            s1_phrase_consistency_sim_threshold=cfg.s1_phrase_consistency_sim_threshold,
            s1_quiet_rel_db=cfg.s1_quiet_rel_db,
            s1_quiet_window_sec=cfg.s1_quiet_window_sec,
            hold_lookahead=cfg.selection_hold_lookahead,
            mbr_beam=cfg.selection_mbr_beam,
            mbr_mode=cfg.selection_mbr_mode,
            hold_lookahead_margin=cfg.selection_hold_lookahead_margin,
            hold_lookahead_top_m=cfg.selection_hold_lookahead_top_m,
            s1_hold_prior_jump_guard=cfg.selection_s1_hold_prior_jump_guard,
            s1_hold_end_alpha=cfg.s1_hold_end_alpha,
            s1_hold_end_center=cfg.s1_hold_end_center,
            s2a_logodds_beta=cfg.selection_kind_planner_logodds_beta,
            s2a_jump_logodds_beta=cfg.selection_kind_planner_jump_logodds_beta,
            s2a_kind_pool_weight=cfg.selection_kind_planner_pool_weight,
            s2a_kind_pool_mode=cfg.selection_kind_planner_pool_mode,
            extreme_twist_penalty=cfg.selection_extreme_twist_penalty,
            fast_jack_penalty=cfg.selection_fast_jack_penalty,
            fast_jump_overlap_penalty=cfg.selection_fast_jump_overlap_penalty,
            fast_jack_max_ms=cfg.selection_fast_jack_max_ms,
            fourgram_rep_penalty=cfg.selection_fourgram_rep_penalty,
            trill_penalty=cfg.selection_trill_penalty,
            cycle_penalty=cfg.selection_cycle_penalty,
            drum_repeat_jack_bonus=cfg.selection_drum_repeat_jack_bonus,
            learned_verifier_path=cfg.selection_learned_verifier_path,
            learned_verifier_mode=cfg.selection_learned_verifier_mode,
            learned_verifier_blend=cfg.selection_learned_verifier_blend,
            threshold=cfg.threshold,
            joint_rerank_lambda=cfg.joint_rerank_lambda,
            joint_rerank_top_m=cfg.joint_rerank_top_m,
            joint_rerank_low=cfg.joint_rerank_low,
            joint_rerank_high=cfg.joint_rerank_high,
            joint_rerank_max_candidates=cfg.joint_rerank_max_candidates,
        )
        configs.append(cfg)
    return configs


__all__ = [
    "checkpoint_uses_struct_bar",
    "compute_onset_fingerprint",
    "load_sweep_configs",
    "print_summary",
    "validate_cli_args",
    "validate_decoding_knobs",
]
