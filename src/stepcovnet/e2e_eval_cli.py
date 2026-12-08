"""CLI argument parser, validation, fingerprinting, and reporting for E2E eval."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
from typing import Any

from stepcovnet import beat_tracking, e2e_eval
from stepcovnet.dataset_prep import training_index
from stepcovnet.selection import evaluation as selection_eval
from stepcovnet.selection.evaluation import sampling


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for end-to-end chart generation evaluation."""
    parser = argparse.ArgumentParser(
        description="End-to-end StepCOVNet chart generation benchmark and attribution.",
    )
    parser.add_argument(
        "--training_index_paths",
        nargs="+",
        required=True,
        help="One or more training_index*.json manifests to evaluate.",
    )
    parser.add_argument(
        "--split",
        choices=(training_index.SPLIT_TRAIN, training_index.SPLIT_VAL),
        default=training_index.SPLIT_VAL,
        help="Manifest split to evaluate (default: val).",
    )
    parser.add_argument(
        "--exclude_normalized_ids",
        nargs="*",
        default=[],
        help="Normalized song IDs to exclude (space- or comma-separated).",
    )
    parser.add_argument(
        "--exclude_bundles",
        nargs="*",
        default=[],
        help="Bundle directory names to exclude (space- or comma-separated).",
    )
    parser.add_argument(
        "--exclude_difficulties",
        nargs="*",
        default=[],
        help="Lowercase difficulty names to exclude (space- or comma-separated).",
    )
    parser.add_argument(
        "--max_songs",
        type=int,
        default=0,
        help="Optional deterministic limit on number of sorted songs (0 = all).",
    )
    parser.add_argument(
        "--difficulties",
        nargs="*",
        default=None,
        help="Optional lowercase difficulty names to evaluate (default: all).",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=list(e2e_eval.VALID_E2E_MODES),
        default=list(e2e_eval.DEFAULT_E2E_MODES),
        help="Evaluation modes for stage-blame attribution.",
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default="",
        help="Optional directory caching beat grids and Stage-1 onset predictions.",
    )
    parser.add_argument(
        "--run_name",
        type=str,
        default="",
        help="Optional run identifier recorded in the JSON report.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Optional output path to save the full JSON evaluation report.",
    )
    parser.add_argument(
        "--onset_model_path",
        type=str,
        default=None,
        help="Path to a Stage-1 ITGPT placement checkpoint (.pt).",
    )
    parser.add_argument(
        "--onset_model_paths",
        nargs="+",
        type=str,
        default=None,
        help="Two or more Stage-1 ITGPT placement checkpoints to ensemble.",
    )
    parser.add_argument(
        "--onset_weights",
        nargs="+",
        type=float,
        default=None,
        help="Optional non-negative ensemble weights matching --onset_model_paths.",
    )
    parser.add_argument(
        "--onset_hold_weights",
        nargs="+",
        type=float,
        default=None,
        help=(
            "Optional non-negative hold-head ensemble weights matching "
            "--onset_model_paths (defaults to --onset_weights)."
        ),
    )
    parser.add_argument(
        "--arrow_model_path",
        type=str,
        default=None,
        help="Path to a Stage-2 selection checkpoint (.pt).",
    )
    parser.add_argument(
        "--arrow_model_paths",
        nargs="+",
        type=str,
        default=None,
        help="Two or more Stage-2 selection checkpoints to ensemble.",
    )
    parser.add_argument(
        "--arrow_weights",
        nargs="+",
        type=float,
        default=None,
        help="Optional positive ensemble weights matching --arrow_model_paths.",
    )
    parser.add_argument(
        "--arrow_blend_mode",
        type=str,
        choices=list(selection_eval.VALID_ENSEMBLE_BLEND_MODES),
        default="probs",
        help="Blend mode for --arrow_model_paths ('probs' or 'logits').",
    )
    parser.add_argument(
        "--arrow_meta_stacker_path",
        type=str,
        default=None,
        help="Optional CausalEnsembleMetaStacker checkpoint (.pt) for --arrow_model_paths.",
    )
    parser.add_argument(
        "--beat_tracker",
        type=str,
        choices=list(beat_tracking.VALID_TRACKERS),
        default=beat_tracking.TRACKER_AUTO,
        help="Beat tracker backend ('auto', 'beat_this', 'librosa').",
    )
    parser.add_argument(
        "--snap_beats",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Snap tracked beats to audio attack transients (default: enabled).",
    )
    parser.add_argument(
        "--mert_cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reuse SHA-256 cached SSL audio features (default: enabled).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Stage-1 onset probability threshold (default: 0.5).",
    )
    parser.add_argument(
        "--subslot_offset_scale",
        type=float,
        default=0.0,
        help=(
            "Scale for Stage-1 subslot_offset timing refinement in [0, +inf) "
            "(default: 0.0, disabled)."
        ),
    )
    parser.add_argument(
        "--s1_bar_phase_tta",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Average Stage-1 predictions across all 4 %%4 beat-axis bar phases "
            "(default: disabled)."
        ),
    )
    parser.add_argument(
        "--s1_beat_vocab_blend_weight",
        type=float,
        default=0.0,
        help=(
            "Stage-1 decode-time beat-vocab log-odds blend weight >= 0.0 "
            "(default: 0.0, disabled)."
        ),
    )
    parser.add_argument(
        "--s1_beat_hmm_alpha",
        type=float,
        default=0.0,
        help=(
            "Stage-1 Soft Forward-Backward HMM marginal blend weight in [0, 1] "
            "(default: 0.0, disabled)."
        ),
    )
    parser.add_argument(
        "--s1_beat_card_weight",
        type=float,
        default=0.0,
        help=(
            "Stage-1 HMM cardinality log-emission weight >= 0.0 on "
            "log_softmax(beat_card_logits) (default: 0.0, disabled)."
        ),
    )
    parser.add_argument(
        "--s1_density_clamp_band",
        type=float,
        default=0.0,
        help=(
            "Stage-1 per-chart density-band clamp half-width >= 0.0 "
            "(default: 0.0, disabled; e.g. 0.04)."
        ),
    )
    parser.add_argument(
        "--s1_density_clamp_max_shift",
        type=float,
        default=0.8,
        help=(
            "Maximum absolute Stage-1 additive logit shift >= 0.0 during "
            "density-band clamping (default: 0.8)."
        ),
    )
    parser.add_argument(
        "--s1_gap4_nms_prob_cap",
        type=float,
        default=0.0,
        help=(
            "Stage-1 intra-beat gap=4 NMS probability cap in [0, 1] suppressing "
            "the weaker slot when < cap (default: 0.0, disabled; e.g. 0.75)."
        ),
    )
    parser.add_argument(
        "--s1_quiet_rel_db",
        type=float,
        default=None,
        help=(
            "Optional Stage-1 relative quiet-gap acoustic gate threshold in dB "
            "below 95th-percentile RMS (default: None, disabled; e.g. -18.0)."
        ),
    )
    parser.add_argument(
        "--s1_quiet_window_sec",
        type=float,
        default=0.25,
        help=(
            "Local RMS half-window in seconds for --s1_quiet_rel_db (default: 0.25)."
        ),
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Target compute device ('auto', 'cuda', 'mps', 'cpu').",
    )
    parser.add_argument(
        "--selection_greedy",
        action="store_true",
        default=False,
        help="Use greedy argmax decoding for Stage-2 selection checkpoints.",
    )
    parser.add_argument(
        "--selection_temperature",
        type=float,
        default=1.0,
        help="Sampling temperature for Stage-2 selection models.",
    )
    parser.add_argument(
        "--selection_note_kind_temperature",
        type=float,
        default=1.0,
        help=(
            "Independent note-kind softmax temperature T_nk for Stage-2 selection "
            "models (1.0 preserves unsharpened kind marginals; <1.0 sharpens kind)."
        ),
    )
    parser.add_argument(
        "--selection_top_p",
        type=float,
        default=0.95,
        help="Nucleus sampling top-p for Stage-2 selection models.",
    )
    parser.add_argument(
        "--selection_kind_preserving_top_p",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Preserve note-kind marginals before within-kind top-p truncation.",
    )
    parser.add_argument(
        "--selection_hold_bias",
        type=float,
        default=0.0,
        help="Additive logit bias on legal hold-start classes during Stage-2 decoding.",
    )
    parser.add_argument(
        "--selection_rep_penalty",
        type=float,
        default=1.07,
        help="N-gram repetition penalty base for Stage-2 selection (1.0 disables).",
    )
    parser.add_argument(
        "--selection_rate_control",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply bounded difficulty-conditioned hold/jump rate control.",
    )
    parser.add_argument(
        "--selection_crossover_penalty",
        type=float,
        default=0.0,
        help=(
            "Signed logit penalty on crossover-completing single steps "
            "(default 0.0; >0 penalizes, <0 boosts eligible crossed taps)."
        ),
    )
    parser.add_argument(
        "--selection_crossover_deadband",
        type=float,
        default=0.0,
        help=(
            "Optional max upward logit bonus for crossover-rate deadband control "
            "when running chart crossover_rate falls below target (default 0.0 disables)."
        ),
    )
    parser.add_argument(
        "--selection_doublestep_penalty",
        type=float,
        default=3.0,
        help=(
            "Additive logit penalty on hold-coincident doublestep single steps "
            "(default 3.0; 0.0 disables)."
        ),
    )
    parser.add_argument(
        "--selection_s1_hold_prior_alpha",
        type=float,
        default=sampling.DEFAULT_S1_HOLD_PRIOR_ALPHA,
        help=(
            "Scaling weight for Stage-1 hold_event sustain prior in Stage-2 "
            f"decoding (default {sampling.DEFAULT_S1_HOLD_PRIOR_ALPHA}; 0.0 disables)."
        ),
    )
    parser.add_argument(
        "--selection_s1_hold_prior_center",
        type=float,
        default=sampling.DEFAULT_S1_HOLD_PRIOR_CENTER,
        help=(
            "Centering threshold for Stage-1 hold_event sustain prior "
            f"(default {sampling.DEFAULT_S1_HOLD_PRIOR_CENTER})."
        ),
    )
    parser.add_argument(
        "--selection_s1_hold_prior_per_diff",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use difficulty-calibrated Stage-1 hold_event prior alpha/center.",
    )
    parser.add_argument(
        "--selection_s1_hold_prior_jump_guard",
        type=str,
        choices=list(sampling.VALID_S1_HOLD_PRIOR_JUMP_GUARDS),
        default=sampling.DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD,
        help=(
            "Jump protection mode for positive Stage-1 hold_event prior "
            f"(default {sampling.DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD})."
        ),
    )
    parser.add_argument(
        "--s1_hold_end_alpha",
        type=float,
        default=sampling.DEFAULT_S1_HOLD_END_ALPHA,
        help=(
            "Active-hold-gated scaling weight for Stage-1 hold_end prior in Stage-2 "
            f"decoding (default {sampling.DEFAULT_S1_HOLD_END_ALPHA}; 0.0 disables)."
        ),
    )
    parser.add_argument(
        "--s1_hold_end_center",
        type=float,
        default=sampling.DEFAULT_S1_HOLD_END_CENTER,
        help=(
            "Centering threshold for active-hold-gated Stage-1 hold_end prior "
            f"(default {sampling.DEFAULT_S1_HOLD_END_CENTER})."
        ),
    )
    parser.add_argument(
        "--selection_s1_slot_prob_gate",
        type=float,
        default=0.0,
        help=(
            "Stage-1 slot_prob confidence floor below which hold_start_probs is "
            "attenuated (default 0.0 disables)."
        ),
    )
    parser.add_argument(
        "--selection_s1_slot_prob_gate_width",
        type=float,
        default=sampling.DEFAULT_S1_SLOT_PROB_GATE_WIDTH,
        help=(
            "Linear transition width below --selection_s1_slot_prob_gate "
            f"(default {sampling.DEFAULT_S1_SLOT_PROB_GATE_WIDTH})."
        ),
    )
    parser.add_argument(
        "--selection_rate_control_bands",
        type=str,
        choices=list(sampling.VALID_RATE_CONTROL_BANDS),
        default="v4",
        help=(
            "Note-kind rate control band preset ('v4' default, 'cp0' reverted, "
            "'cp0_hihold' / 'cp0_hihold2' relaxed hold_max)."
        ),
    )
    parser.add_argument(
        "--selection_s1_hold_rate_control",
        type=float,
        default=0.0,
        help=(
            "Blend weight in [0.0, 1.0] adapting NoteKindRateController hold "
            "bands to chart mean(s1_hold_start_probs) (default 0.0 disables)."
        ),
    )
    parser.add_argument(
        "--selection_s1_hold_rc_gate",
        type=float,
        default=0.0,
        help=(
            "Minimum per-step Stage-1 hold probability required for positive "
            "NoteKindRateController hold boosts (default 0.0 disables)."
        ),
    )
    parser.add_argument(
        "--selection_hold_lookahead",
        type=int,
        default=0,
        help=(
            "Constrained hold-state lookahead horizon H >= 0 during Stage-2 "
            "decoding (0 disables; 2 enables H=2 lookahead DP/MBR)."
        ),
    )
    parser.add_argument(
        "--selection_mbr_beam",
        type=int,
        default=4,
        help="Candidate beam width K >= 1 for hold-state lookahead (default 4).",
    )
    parser.add_argument(
        "--selection_mbr_mode",
        type=str,
        choices=list(sampling.VALID_MBR_MODES),
        default="mbr",
        help="Lookahead aggregation rule: 'mbr' (marginal) or 'map' (max path).",
    )
    parser.add_argument(
        "--selection_hold_lookahead_margin",
        type=float,
        default=0.0,
        help=(
            "Finite log-prob margin gate above which hold-state lookahead is "
            "skipped (0.0 triggers whenever hold states diverge in top-K)."
        ),
    )
    parser.add_argument(
        "--selection_precision",
        choices=("auto", "fp16", "bf16", "fp32"),
        default="auto",
        help="Inference autocast precision for Stage-2 selection (default: auto).",
    )
    parser.add_argument(
        "--compile_selection_step",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable static-bucket compiled stepping during Stage-2 decoding.",
    )
    parser.add_argument(
        "--compile_step_inductor",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Override TorchInductor compilation inside fused CUDAGraph step runners "
            "(default None = auto for >=3 buckets or long-seq bucket >=2048)."
        ),
    )
    parser.add_argument(
        "--inductor_long_seq_bucket_len",
        type=int,
        default=2048,
        help=(
            "Minimum Stage-2 bucket length to auto-compile with TorchInductor "
            "across >=2 super-batches (default 2048; <=0 disables)."
        ),
    )
    parser.add_argument(
        "--selection_weight_int8",
        action="store_true",
        default=False,
        help=(
            "Enable opt-in weight-only INT8 packing (torch._weight_int8pack_mm) "
            "for Stage-2 eval linear/FFN layers."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for Stage-2 selection decoding.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Optional list of random seeds averaged per chart (overrides --seed).",
    )
    parser.add_argument(
        "--check_silence_fp",
        action="store_true",
        default=False,
        help="Run Stage-1 synthetic silence false-positive check and gate on 0 predictions.",
    )
    parser.add_argument(
        "--sweep_config",
        type=str,
        default="",
        help="Optional JSON file listing candidate decoding override dicts to sweep in memory.",
    )
    parser.add_argument(
        "--progress",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Stream per-song phase, timing, graph, and VRAM telemetry live during evaluation.",
    )
    parser.add_argument(
        "--max_sec_per_song",
        type=float,
        default=0.0,
        help="Optional fail-fast abort threshold in seconds for warm Stage-2 songs (0 disables).",
    )
    parser.add_argument(
        "--stage2_batch_size",
        type=int,
        default=0,
        help="Stage-2 max batch size (0 = auto B=32 on >=7.5 GiB CUDA for L=1024, B=16 for L>=2048).",
    )
    return parser


def compute_onset_fingerprint(
    *,
    onset_paths: list[str],
    onset_weights: list[float] | None,
    onset_hold_weights: list[float] | None = None,
    threshold: float,
    beat_tracker: str,
    snap_beats: bool,
    subslot_offset_scale: float = 0.0,
    s1_bar_phase_tta: bool = False,
    s1_beat_vocab_blend_weight: float = 0.0,
    s1_beat_hmm_alpha: float = 0.0,
    s1_beat_card_weight: float = 0.0,
    s1_density_clamp_band: float = 0.0,
    s1_density_clamp_max_shift: float = 0.8,
    s1_gap4_nms_prob_cap: float = 0.0,
    s1_quiet_rel_db: float | None = None,
    s1_quiet_window_sec: float = 0.25,
) -> str:
    """Build a stable cache fingerprint for Stage-1 onset model + grid config."""
    resolved = []
    for p in onset_paths:
        path = pathlib.Path(p)
        stat_tag = (
            f"{path.stat().st_mtime_ns}:{path.stat().st_size}"
            if path.is_file()
            else "missing"
        )
        resolved.append(f"{path.as_posix()}@{stat_tag}")
    payload: dict[str, Any] = {
        "onset_paths": resolved,
        "onset_weights": [float(w) for w in onset_weights] if onset_weights else [],
        "threshold": float(threshold),
        "beat_tracker": str(beat_tracker),
        "snap_beats": bool(snap_beats),
    }
    if onset_hold_weights:
        payload["onset_hold_weights"] = [float(w) for w in onset_hold_weights]
    scale = float(subslot_offset_scale)
    if scale != 0.0:
        payload["subslot_offset_scale"] = scale
    if bool(s1_bar_phase_tta):
        payload["s1_bar_phase_tta"] = True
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
    if s1_quiet_rel_db is not None:
        payload["s1_quiet_rel_db"] = float(s1_quiet_rel_db)
        payload["s1_quiet_window_sec"] = float(s1_quiet_window_sec)
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]


def _validate_decoding_knobs(
    *,
    alpha: float,
    center: float,
    nk_temp: float,
    slot_gate: float,
    slot_gate_width: float,
    rate_control_bands: str,
    s1_hold_rate_control: float = 0.0,
    s1_hold_rc_gate: float = 0.0,
    crossover_penalty: float = 0.0,
    crossover_deadband: float = 0.0,
    subslot_offset_scale: float = 0.0,
    s1_beat_vocab_blend_weight: float = 0.0,
    s1_beat_hmm_alpha: float = 0.0,
    s1_beat_card_weight: float = 0.0,
    s1_density_clamp_band: float = 0.0,
    s1_density_clamp_max_shift: float = 0.8,
    s1_gap4_nms_prob_cap: float = 0.0,
    s1_quiet_rel_db: float | None = None,
    s1_quiet_window_sec: float = 0.25,
    hold_lookahead: int = 0,
    mbr_beam: int = 4,
    mbr_mode: str = "mbr",
    hold_lookahead_margin: float = 0.0,
    s1_hold_prior_jump_guard: str = sampling.DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD,
    s1_hold_end_alpha: float = sampling.DEFAULT_S1_HOLD_END_ALPHA,
    s1_hold_end_center: float = sampling.DEFAULT_S1_HOLD_END_CENTER,
) -> None:
    beat_tracking.validate_subslot_offset_scale(subslot_offset_scale)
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
    beat_tracking.validate_s1_beat_card_weight(s1_beat_card_weight)
    beat_tracking.validate_s1_density_clamp_and_nms(
        s1_density_clamp_band,
        s1_density_clamp_max_shift,
        s1_gap4_nms_prob_cap,
    )
    beat_tracking.validate_s1_quiet_gate(s1_quiet_rel_db, s1_quiet_window_sec)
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
    sampling.validate_s1_hold_prior_jump_guard(s1_hold_prior_jump_guard)
    sampling.validate_s1_hold_end_params(s1_hold_end_alpha, s1_hold_end_center)


def validate_cli_args(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> None:
    """Validate mutually exclusive CLI model arguments."""
    if args.onset_model_paths and args.onset_model_path:
        parser.error("Pass either --onset_model_path or --onset_model_paths, not both.")
    if args.onset_weights and not args.onset_model_paths:
        parser.error("--onset_weights requires --onset_model_paths.")
    if args.onset_hold_weights is not None:
        if not args.onset_model_paths:
            parser.error("--onset_hold_weights requires --onset_model_paths.")
        try:
            beat_tracking.normalize_onset_weights(
                len(args.onset_model_paths),
                args.onset_hold_weights,
                label="onset_hold_weights",
            )
        except ValueError as exc:
            parser.error(str(exc))
    if args.arrow_model_paths and args.arrow_model_path:
        parser.error("Pass either --arrow_model_path or --arrow_model_paths, not both.")
    if args.arrow_meta_stacker_path and not args.arrow_model_paths:
        parser.error("--arrow_meta_stacker_path requires --arrow_model_paths.")
    raw_q_db = getattr(args, "s1_quiet_rel_db", None)
    try:
        _validate_decoding_knobs(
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
            s1_hold_rate_control=float(
                getattr(args, "selection_s1_hold_rate_control", 0.0)
            ),
            s1_hold_rc_gate=float(getattr(args, "selection_s1_hold_rc_gate", 0.0)),
            crossover_penalty=float(getattr(args, "selection_crossover_penalty", 0.0)),
            crossover_deadband=float(
                getattr(args, "selection_crossover_deadband", 0.0)
            ),
            subslot_offset_scale=float(getattr(args, "subslot_offset_scale", 0.0)),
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
            s1_quiet_rel_db=(None if raw_q_db is None else float(raw_q_db)),
            s1_quiet_window_sec=float(getattr(args, "s1_quiet_window_sec", 0.25)),
            hold_lookahead=int(getattr(args, "selection_hold_lookahead", 0)),
            mbr_beam=int(getattr(args, "selection_mbr_beam", 4)),
            mbr_mode=str(getattr(args, "selection_mbr_mode", "mbr")),
            hold_lookahead_margin=float(
                getattr(args, "selection_hold_lookahead_margin", 0.0)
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
        cfg = e2e_eval.E2eDecodingConfig(**{**base_cfg.__dict__, **overrides})
        _validate_decoding_knobs(
            alpha=cfg.selection_s1_hold_prior_alpha,
            center=cfg.selection_s1_hold_prior_center,
            nk_temp=cfg.selection_note_kind_temperature,
            slot_gate=cfg.selection_s1_slot_prob_gate,
            slot_gate_width=cfg.selection_s1_slot_prob_gate_width,
            rate_control_bands=cfg.selection_rate_control_bands,
            s1_hold_rate_control=cfg.selection_s1_hold_rate_control,
            s1_hold_rc_gate=cfg.selection_s1_hold_rc_gate,
            crossover_penalty=cfg.selection_crossover_penalty,
            crossover_deadband=cfg.selection_crossover_deadband,
            subslot_offset_scale=cfg.subslot_offset_scale,
            s1_beat_vocab_blend_weight=cfg.s1_beat_vocab_blend_weight,
            s1_beat_hmm_alpha=cfg.s1_beat_hmm_alpha,
            s1_beat_card_weight=cfg.s1_beat_card_weight,
            s1_density_clamp_band=cfg.s1_density_clamp_band,
            s1_density_clamp_max_shift=cfg.s1_density_clamp_max_shift,
            s1_gap4_nms_prob_cap=cfg.s1_gap4_nms_prob_cap,
            s1_quiet_rel_db=cfg.s1_quiet_rel_db,
            s1_quiet_window_sec=cfg.s1_quiet_window_sec,
            hold_lookahead=cfg.selection_hold_lookahead,
            mbr_beam=cfg.selection_mbr_beam,
            mbr_mode=cfg.selection_mbr_mode,
            hold_lookahead_margin=cfg.selection_hold_lookahead_margin,
            s1_hold_prior_jump_guard=cfg.selection_s1_hold_prior_jump_guard,
            s1_hold_end_alpha=cfg.s1_hold_end_alpha,
            s1_hold_end_center=cfg.s1_hold_end_center,
        )
        configs.append(cfg)
    return configs


__all__ = [
    "build_parser",
    "compute_onset_fingerprint",
    "load_sweep_configs",
    "print_summary",
    "validate_cli_args",
]
