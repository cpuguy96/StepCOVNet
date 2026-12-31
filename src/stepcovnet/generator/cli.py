"""CLI module for generating StepMania charts from audio files."""

from __future__ import annotations

import argparse
import math
import pathlib
import sys

from stepcovnet import beat_tracking, generator, runtime
from stepcovnet.core import preset_validators, pretrained, wsl_gpu
from stepcovnet.generator import media as generator_media
from stepcovnet.generator import preset_loading, preset_sync
from stepcovnet.generator import presets as generator_presets
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage2 import evaluation as selection_eval
from stepcovnet.stage2.evaluation import hold_lookahead_biomech, sampling

__all__ = ["PARSER", "main"]

PARSER = argparse.ArgumentParser(description="Generate step chart from audio.")
PARSER.add_argument(
    "--audio_path",
    type=str,
    help="Path to the input audio file.",
    required=True,
)
PARSER.add_argument(
    "--song_title",
    type=str,
    default="",
    help=(
        "Title of the song. Optional; if omitted, uses the embedded audio "
        "title tag or filename."
    ),
)
PARSER.add_argument(
    "--bpm",
    type=int,
    default=None,
    help="BPM of the song. Optional; if omitted, estimated from the audio.",
)
PARSER.add_argument(
    "--preset",
    type=str,
    default=None,
    help=(
        "Generation model bundle preset name ('default', 'champion', 'fast') "
        "or path to a preset JSON manifest under configs/generation/. "
        "Explicit CLI flags override preset defaults."
    ),
)
PARSER.add_argument(
    "--list_presets",
    action="store_true",
    default=False,
    help="List available generation model presets under configs/generation/ and exit.",
)
PARSER.add_argument(
    "--verify_preset_hashes",
    action="store_true",
    default=False,
    help="Verify SHA-256 digests of every checkpoint referenced by --preset.",
)
PARSER.add_argument(
    "--auto_download_preset",
    action=argparse.BooleanOptionalAction,
    default=True,
    help=(
        "Automatically download and SHA-256 verify missing --preset checkpoints "
        "(and compatible remote preset updates outside git checkouts) from the "
        "public GitHub weights release (disable with --no-auto_download_preset "
        "or HF_HUB_OFFLINE=1)."
    ),
)
PARSER.add_argument(
    "--onset_model_path",
    type=str,
    default=None,
    help=(
        "Path to the trained PyTorch onset model (.pt); supports both "
        "ITGPT-MERT 48-slot checkpoints and legacy dense onset checkpoints."
    ),
)
PARSER.add_argument(
    "--onset_model_paths",
    nargs="+",
    type=str,
    default=None,
    help=(
        "Two or more Stage-1 ITGPT onset .pt checkpoints to ensemble during "
        "placement (overrides --onset_model_path)."
    ),
)
PARSER.add_argument(
    "--onset_weights",
    nargs="+",
    type=float,
    default=None,
    help="Optional non-negative ensemble weights matching --onset_model_paths.",
)
PARSER.add_argument(
    "--onset_hold_weights",
    nargs="+",
    type=float,
    default=None,
    help=(
        "Optional non-negative hold-head ensemble weights matching "
        "--onset_model_paths (defaults to --onset_weights)."
    ),
)
PARSER.add_argument(
    "--onset_jump_weights",
    nargs="+",
    type=float,
    default=None,
    help=(
        "Optional non-negative jump-head ensemble weights matching "
        "--onset_model_paths (defaults to --onset_weights)."
    ),
)
PARSER.add_argument(
    "--onset_intro_weights",
    nargs="+",
    type=float,
    default=None,
    help=(
        "Optional non-negative intro-region (b < 16) ensemble weights matching "
        "--onset_model_paths (defaults to --onset_weights)."
    ),
)
PARSER.add_argument(
    "--onset_combiner_path",
    type=str,
    default=None,
    help=(
        "Optional trained Stage1EnsembleCombiner checkpoint (.pt) replacing "
        "linear slot-probability averaging for --onset_model_paths."
    ),
)
PARSER.add_argument(
    "--arrow_model_path",
    type=str,
    default=None,
    help="Path to the trained PyTorch arrow prediction model (.pt).",
)
PARSER.add_argument(
    "--arrow_model_paths",
    nargs="+",
    type=str,
    default=None,
    help=(
        "Two or more Stage-2 selection .pt checkpoints to ensemble during "
        "arrow decoding (overrides --arrow_model_path)."
    ),
)
PARSER.add_argument(
    "--arrow_weights",
    nargs="+",
    type=float,
    default=None,
    help="Optional positive ensemble weights matching --arrow_model_paths.",
)
PARSER.add_argument(
    "--arrow_blend_mode",
    type=str,
    choices=list(selection_eval.VALID_ENSEMBLE_BLEND_MODES),
    default="probs",
    help="Blend mode for --arrow_model_paths ('probs' or 'logits').",
)
PARSER.add_argument(
    "--arrow_meta_stacker_path",
    type=str,
    default=None,
    help=(
        "Optional trained CausalEnsembleMetaStacker checkpoint (.pt) refining "
        "per-step Stage-2 logits across --arrow_model_paths."
    ),
)
PARSER.add_argument(
    "--output_file",
    type=str,
    default=None,
    help=(
        "Path where a single generated chart (.sm or .txt) will be saved. "
        "Required unless --output_dir is provided."
    ),
)
PARSER.add_argument(
    "--output_dir",
    type=str,
    default=None,
    help=(
        "Export a playable StepMania song folder (<output_dir>/<song_title>/) "
        "containing <song_title>.sm and a copy of the audio file."
    ),
)
PARSER.add_argument(
    "--use_post_processing",
    type=bool,
    help="Use peak-picking post-processing to refine legacy dense onset timings.",
    default=False,
    required=False,
)
PARSER.add_argument(
    "--beat_tracker",
    type=str,
    choices=list(beat_tracking.VALID_TRACKERS),
    default=beat_tracking.TRACKER_AUTO,
    help=(
        "Beat tracker backend for raw audio ('auto' uses the built-in "
        "beat_this model by default; 'librosa' forces librosa)."
    ),
)
PARSER.add_argument(
    "--snap_beats",
    action=argparse.BooleanOptionalAction,
    default=True,
    help=(
        "Apply a song-level constant phase shift aligning estimated beats "
        "to audio attack transients (enabled by default; pass --no-snap_beats "
        "to disable)."
    ),
)
PARSER.add_argument(
    "--mert_cache",
    action=argparse.BooleanOptionalAction,
    default=True,
    help=(
        "Cache extracted MERT audio features by audio SHA-256 hash so "
        "re-generating on the same audio skips MERT inference (enabled by "
        "default; pass --no-mert_cache to disable)."
    ),
)
PARSER.add_argument(
    "--target_density",
    type=float,
    default=2.0,
    help=(
        "Target average steps per beat for density-conditioned ITGPT-MERT "
        "models (e.g. 0.5 Beginner, 1.5 Medium, 2.0 Hard, 3.0 Challenge)."
    ),
)
PARSER.add_argument(
    "--meter",
    type=int,
    default=10,
    help="Difficulty meter for meter-conditioned ITGPT checkpoints.",
)
PARSER.add_argument(
    "--threshold",
    type=float,
    default=0.5,
    help="Onset probability threshold (default: 0.5).",
)
PARSER.add_argument(
    "--s1_bar_phase_tta",
    action=argparse.BooleanOptionalAction,
    default=False,
    help=(
        "Average Stage-1 predictions across all 4 %%4 beat-axis bar phases "
        "(default: disabled)."
    ),
)
PARSER.add_argument(
    "--s1_intro_preroll_beats",
    type=int,
    default=stage1_inference.DEFAULT_S1_INTRO_PREROLL_BEATS,
    help=(
        "Bar-aligned multiple of 4 silent beats prepended before Stage-1 "
        "inference and sliced off outputs (default: 0, disabled)."
    ),
)
PARSER.add_argument(
    "--s1_intro_threshold",
    type=float,
    default=None,
    help=(
        "Optional Stage-1 onset probability threshold in [0, 1] for opening "
        "beats 0..15 (default: None, uses --threshold uniformly)."
    ),
)
PARSER.add_argument(
    "--subslot_offset_scale",
    type=float,
    default=0.0,
    help=(
        "Scale applied to clamped [-0.5, +0.5] Stage-1 sub-slot timing offsets "
        "(default: 0.0, disabled)."
    ),
)
PARSER.add_argument(
    "--s1_beat_vocab_blend_weight",
    type=float,
    default=0.0,
    help=(
        "Stage-1 decode-time beat-vocab log-odds blend weight >= 0.0 "
        "(default: 0.0, disabled)."
    ),
)
PARSER.add_argument(
    "--s1_beat_hmm_alpha",
    type=float,
    default=0.0,
    help=(
        "Stage-1 Soft Forward-Backward HMM marginal blend weight in [0, 1] "
        "(default: 0.0, disabled)."
    ),
)
PARSER.add_argument(
    "--s1_beat_card_weight",
    type=float,
    default=0.0,
    help=(
        "Stage-1 HMM cardinality log-emission weight >= 0.0 on "
        "log_softmax(beat_card_logits) (default: 0.0, disabled)."
    ),
)
PARSER.add_argument(
    "--s1_density_clamp_band",
    type=float,
    default=0.0,
    help=(
        "Stage-1 per-chart density-band clamp half-width >= 0.0 "
        "(default: 0.0, disabled; e.g. 0.04)."
    ),
)
PARSER.add_argument(
    "--s1_density_clamp_max_shift",
    type=float,
    default=0.8,
    help=(
        "Maximum absolute Stage-1 additive logit shift >= 0.0 during "
        "density-band clamping (default: 0.8)."
    ),
)
PARSER.add_argument(
    "--s1_gap4_nms_prob_cap",
    type=float,
    default=0.0,
    help=(
        "Stage-1 intra-beat gap=4 NMS probability cap in [0, 1] suppressing "
        "the weaker slot when < cap (default: 0.0, disabled; e.g. 0.75)."
    ),
)
PARSER.add_argument(
    "--s1_quiet_rel_db",
    type=float,
    default=None,
    help=(
        "Optional Stage-1 relative quiet-gap acoustic gate threshold in dB "
        "below 95th-percentile RMS (default: None, disabled; e.g. -18.0)."
    ),
)
PARSER.add_argument(
    "--s1_quiet_window_sec",
    type=float,
    default=0.25,
    help=("Local RMS half-window in seconds for --s1_quiet_rel_db (default: 0.25)."),
)
PARSER.add_argument(
    "--s1_riff_boost",
    type=float,
    default=0.0,
    help=(
        "Opt-in Stage-1 dual-density riff-contrast boost strength in [0.0, 2.0] "
        "(default: 0.0, disabled; e.g. 1.0 recovers fast 16th and breakdown riffs)."
    ),
)
PARSER.add_argument(
    "--s1_vocal_boost",
    type=float,
    default=0.0,
    help=(
        "Opt-in Stage-1 HDemucs vocal-syllable boost strength in [0.0, 2.0] "
        "(default: 0.0, disabled; also unlocks half-time vocal 32nd slots)."
    ),
)
PARSER.add_argument(
    "--all_difficulties",
    action="store_true",
    help=(
        "Generate a full 5-difficulty pack (Beginner–Challenge) in a single "
        "Beat This! + MERT pass."
    ),
)
PARSER.add_argument(
    "--device",
    type=str,
    default="auto",
    help="Target compute device ('auto', 'cuda', 'mps', 'cpu').",
)
PARSER.add_argument(
    "--selection_greedy",
    action="store_true",
    default=False,
    help="Use greedy argmax decoding for Stage-2 selection checkpoints.",
)
PARSER.add_argument(
    "--selection_temperature",
    type=float,
    default=1.0,
    help="Sampling temperature for Stage-2 selection models.",
)
PARSER.add_argument(
    "--selection_note_kind_temperature",
    type=float,
    default=1.0,
    help=(
        "Independent note-kind softmax temperature T_nk for Stage-2 selection "
        "models (1.0 preserves unsharpened kind marginals; <1.0 sharpens kind)."
    ),
)
PARSER.add_argument(
    "--selection_top_p",
    type=float,
    default=0.95,
    help="Nucleus sampling top-p for Stage-2 selection models.",
)
PARSER.add_argument(
    "--selection_kind_preserving_top_p",
    action=argparse.BooleanOptionalAction,
    default=True,
    help=(
        "Sample note kind (tap/jump/hold-start/hold-end) from unclipped "
        "marginals before applying --selection_top_p within each kind."
    ),
)
PARSER.add_argument(
    "--selection_hold_bias",
    type=float,
    default=0.0,
    help=(
        "Additive logit bias on legal hold-start classes during Stage-2 "
        "selection decoding (e.g. 0.5-1.0 to boost hold frequency)."
    ),
)
PARSER.add_argument(
    "--selection_rep_penalty",
    type=float,
    default=1.07,
    help="ITGPT n-gram repetition penalty base for Stage-2 selection (1.0 disables).",
)
PARSER.add_argument(
    "--selection_motif_alpha",
    type=float,
    default=0.0,
    help=(
        "Opt-in Stage-2 Klein-4 audio-motif wave prior strength in [0.0, 6.0] "
        "(default: 0.0, disabled; e.g. 1.5 encourages repeating/mirrored waves)."
    ),
)
PARSER.add_argument(
    "--selection_rate_control",
    action=argparse.BooleanOptionalAction,
    default=True,
    help=(
        "Apply bounded difficulty-conditioned hold/jump rate control during "
        "Stage-2 decoding to prevent 0-hold/0-jump style lock-in."
    ),
)
PARSER.add_argument(
    "--selection_crossover_penalty",
    type=float,
    default=0.0,
    help=(
        "Signed logit penalty on crossover-completing single steps during "
        "Stage-2 decoding (default 0.0; >0 penalizes, <0 boosts eligible crossed taps)."
    ),
)
PARSER.add_argument(
    "--selection_crossover_deadband",
    type=float,
    default=0.0,
    help=(
        "Optional max upward logit bonus for crossover-rate deadband control "
        "when running chart crossover_rate falls below target (default 0.0 disables)."
    ),
)
PARSER.add_argument(
    "--selection_doublestep_penalty",
    type=float,
    default=3.0,
    help=(
        "Additive logit penalty on hold-coincident doublestep single steps "
        "during Stage-2 decoding (default 3.0; 0.0 disables)."
    ),
)
PARSER.add_argument(
    "--selection_fast_jack_penalty",
    type=float,
    default=0.0,
    help=(
        "Additive logit penalty on rapid (< 180 ms) same-panel single-tap "
        "jacks during Stage-2 decoding (default 0.0 disables)."
    ),
)
PARSER.add_argument(
    "--selection_fast_jump_overlap_penalty",
    type=float,
    default=0.0,
    help=(
        "Additive logit penalty on rapid (< 180 ms) tap<->jump panel overlaps "
        "during Stage-2 decoding (default 0.0 disables)."
    ),
)
PARSER.add_argument(
    "--selection_fast_jack_max_ms",
    type=float,
    default=sampling.DEFAULT_FAST_JACK_MAX_MS,
    help=(
        "Maximum inter-step interval in milliseconds for fast-jack and "
        "fast-jump-overlap gating (default 180.0 ms)."
    ),
)
PARSER.add_argument(
    "--selection_fourgram_rep_penalty",
    type=float,
    default=0.0,
    help=(
        "Additive logit penalty on action codes that repeat an exact recent "
        "4-gram (kills >=6-step 2-panel alternating trills while leaving "
        "4-step mini-trills unpenalized; default 0.0 disables)."
    ),
)
PARSER.add_argument(
    "--selection_stream_jump_damping",
    type=float,
    default=0.0,
    help=(
        "Interior-stream (< 180 ms both sides) jump-floor damping strength in "
        "[0.0, 1.0] for NoteKindRateController (default 0.0 disables)."
    ),
)
PARSER.add_argument(
    "--selection_trill_penalty",
    type=float,
    default=sampling.DEFAULT_TRILL_PENALTY,
    help=(
        "Progressive per-step logit penalty on pure single-tap 2-panel "
        f"alternating trills after {sampling.DEFAULT_TRILL_MIN_RUN} steps "
        f"(capped at {sampling.DEFAULT_TRILL_MAX_PENALTY}; "
        f"default {sampling.DEFAULT_TRILL_PENALTY} disables)."
    ),
)
PARSER.add_argument(
    "--selection_cycle_penalty",
    type=float,
    default=sampling.DEFAULT_CYCLE_PENALTY,
    help=(
        "Progressive per-step logit penalty on exact periodic arrow cycles "
        f"of period {sampling.DEFAULT_CYCLE_MIN_PERIOD}.."
        f"{sampling.DEFAULT_CYCLE_MAX_PERIOD} exceeding human-calibrated "
        f"run lengths (capped at {sampling.DEFAULT_CYCLE_MAX_PENALTY}; "
        f"default {sampling.DEFAULT_CYCLE_PENALTY} disables)."
    ),
)
PARSER.add_argument(
    "--selection_s1_hold_prior_alpha",
    type=float,
    default=sampling.DEFAULT_S1_HOLD_PRIOR_ALPHA,
    help=(
        "Scaling weight for Stage-1 hold_event sustain prior in Stage-2 "
        f"decoding (default {sampling.DEFAULT_S1_HOLD_PRIOR_ALPHA}; 0.0 disables)."
    ),
)
PARSER.add_argument(
    "--selection_s1_hold_prior_center",
    type=float,
    default=sampling.DEFAULT_S1_HOLD_PRIOR_CENTER,
    help=(
        "Centering threshold for Stage-1 hold_event sustain prior "
        f"(default {sampling.DEFAULT_S1_HOLD_PRIOR_CENTER})."
    ),
)
PARSER.add_argument(
    "--selection_s1_hold_prior_per_diff",
    action=argparse.BooleanOptionalAction,
    default=False,
    help="Use difficulty-calibrated Stage-1 hold_event prior alpha/center.",
)
PARSER.add_argument(
    "--selection_s1_hold_prior_jump_guard",
    type=str,
    choices=list(sampling.VALID_S1_HOLD_PRIOR_JUMP_GUARDS),
    default=sampling.DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD,
    help=(
        "Jump protection mode for positive Stage-1 hold_event prior "
        f"(default {sampling.DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD})."
    ),
)
PARSER.add_argument(
    "--s1_hold_end_alpha",
    type=float,
    default=sampling.DEFAULT_S1_HOLD_END_ALPHA,
    help=(
        "Active-hold-gated scaling weight for Stage-1 hold_end prior in Stage-2 "
        f"decoding (default {sampling.DEFAULT_S1_HOLD_END_ALPHA}; 0.0 disables)."
    ),
)
PARSER.add_argument(
    "--s1_hold_end_center",
    type=float,
    default=sampling.DEFAULT_S1_HOLD_END_CENTER,
    help=(
        "Centering threshold for active-hold-gated Stage-1 hold_end prior "
        f"(default {sampling.DEFAULT_S1_HOLD_END_CENTER})."
    ),
)
PARSER.add_argument(
    "--selection_s1_jump_prior_alpha",
    type=float,
    default=sampling.DEFAULT_S1_JUMP_PRIOR_ALPHA,
    help=(
        "Scaling weight for Stage-1 jump_event prior in Stage-2 decoding "
        f"(default {sampling.DEFAULT_S1_JUMP_PRIOR_ALPHA}; 0.0 disables)."
    ),
)
PARSER.add_argument(
    "--selection_s1_jump_prior_center",
    type=float,
    default=sampling.DEFAULT_S1_JUMP_PRIOR_CENTER,
    help=(
        "Centering threshold for Stage-1 jump_event prior in Stage-2 decoding "
        f"(default {sampling.DEFAULT_S1_JUMP_PRIOR_CENTER})."
    ),
)
PARSER.add_argument(
    "--selection_s1_slot_prob_gate",
    type=float,
    default=0.0,
    help=(
        "Stage-1 slot_prob confidence floor below which hold_start_probs is "
        "attenuated (default 0.0 disables)."
    ),
)
PARSER.add_argument(
    "--selection_s1_slot_prob_gate_width",
    type=float,
    default=sampling.DEFAULT_S1_SLOT_PROB_GATE_WIDTH,
    help=(
        "Linear transition width below --selection_s1_slot_prob_gate "
        f"(default {sampling.DEFAULT_S1_SLOT_PROB_GATE_WIDTH})."
    ),
)
PARSER.add_argument(
    "--selection_rate_control_bands",
    type=str,
    choices=list(
        dict.fromkeys(
            [
                *sampling.VALID_RATE_CONTROL_BANDS,
                generator_presets.S2A_ADAPTIVE_BAND_NAME,
            ]
        )
    ),
    default="v4",
    help=(
        "Note-kind rate control band preset ('v4' default, 'cp0' reverted, "
        "'cp0_hihold' / 'cp0_hihold2' relaxed hold_max, 's2a_adaptive' "
        "song-adaptive bounds from Stage-2A)."
    ),
)
PARSER.add_argument(
    "--selection_kind_planner_path",
    type=str,
    default=None,
    help=(
        "Optional Stage-2A BidirectionalNoteKindPlanner checkpoint path "
        "(relative to repo root or absolute; disabled when omitted)."
    ),
)
PARSER.add_argument(
    "--selection_kind_planner_paths",
    nargs="+",
    type=str,
    default=None,
    help=(
        "Optional list of two or more Stage-2A BidirectionalNoteKindPlanner "
        "checkpoint paths to blend in probability space."
    ),
)
PARSER.add_argument(
    "--selection_kind_planner_weights",
    nargs="+",
    type=float,
    default=None,
    help=(
        "Optional positive ensemble weights matching "
        "--selection_kind_planner_paths (uniform when omitted)."
    ),
)
PARSER.add_argument(
    "--selection_kind_planner_pool_weight",
    type=float,
    default=sampling.DEFAULT_S2A_POOL_WEIGHT,
    help=(
        "Stage-2A note-kind marginal pooling weight lambda in [0.0, 1.0] "
        f"(default {sampling.DEFAULT_S2A_POOL_WEIGHT}, 0.0 disables)."
    ),
)
PARSER.add_argument(
    "--selection_kind_planner_pool_mode",
    type=str,
    choices=list(generator_presets.VALID_S2A_POOL_MODES),
    default=generator_presets.DEFAULT_S2A_POOL_MODE,
    help=(
        "Stage-2A note-kind pooling mode: 'geo' (log-linear geometric) or "
        "'linear' (probability mixture preserving minority classes)."
    ),
)
PARSER.add_argument(
    "--selection_kind_planner_logodds_beta",
    type=float,
    default=sampling.DEFAULT_S2A_LOGODDS_BETA,
    help=(
        "Prior-normalized Stage-2A log-odds fusion weight beta >= 0.0 "
        f"(default {sampling.DEFAULT_S2A_LOGODDS_BETA}, 0.0 disables)."
    ),
)
PARSER.add_argument(
    "--selection_kind_planner_jump_logodds_beta",
    type=float,
    default=sampling.DEFAULT_S2A_JUMP_LOGODDS_BETA,
    help=(
        "Positive-only jump Stage-2A log-odds fusion weight beta >= 0.0 "
        f"(default {sampling.DEFAULT_S2A_JUMP_LOGODDS_BETA}, 0.0 disables)."
    ),
)
PARSER.add_argument(
    "--selection_drum_repeat_guard",
    action=argparse.BooleanOptionalAction,
    default=False,
    help=(
        "Relax 4-8-gram repetition penalty and same-panel streak cap on "
        "repeated identical drum-stem hits during Stage-2 decoding."
    ),
)
PARSER.add_argument(
    "--selection_drum_repeat_jack_bonus",
    type=float,
    default=sampling.DEFAULT_DRUM_REPEAT_JACK_BONUS,
    help=(
        "Klein-4-equivariant same-panel tap bonus >= 0.0 on repeated identical "
        "drum-stem hits (default 0.0; >0 enables drum-repeat guard)."
    ),
)
PARSER.add_argument(
    "--selection_kind_planner_keep_s1_priors",
    action=argparse.BooleanOptionalAction,
    default=False,
    help=(
        "Preserve Stage-1 48f HoldAct priors instead of overwriting them with "
        "Stage-2A priors (also enabled automatically when pool_weight > 0 or "
        "logodds_beta > 0)."
    ),
)
PARSER.add_argument(
    "--selection_extreme_twist_penalty",
    type=float,
    default=generator_presets.DEFAULT_EXTREME_TWIST_PENALTY,
    help=(
        "Per-step additive logit penalty >= 0.0 on single-panel steps causing "
        "an involuntary >= 225 deg extreme twist (default 0.0 disables)."
    ),
)
PARSER.add_argument(
    "--selection_s1_hold_rate_control",
    type=float,
    default=0.0,
    help=(
        "Blend weight in [0.0, 1.0] adapting NoteKindRateController hold bands "
        "to chart mean(s1_hold_start_probs) (default 0.0 disables)."
    ),
)
PARSER.add_argument(
    "--selection_s1_hold_rc_gate",
    type=float,
    default=0.0,
    help=(
        "Minimum per-step Stage-1 hold probability required for positive "
        "NoteKindRateController hold boosts (default 0.0 disables)."
    ),
)
PARSER.add_argument(
    "--selection_hold_lookahead",
    type=int,
    default=0,
    help=(
        "Constrained hold-state lookahead horizon H >= 0 during Stage-2 decoding "
        "(0 disables; 2 enables H=2 lookahead DP/MBR)."
    ),
)
PARSER.add_argument(
    "--selection_mbr_beam",
    type=int,
    default=4,
    help="Candidate beam width K >= 1 for constrained hold-state lookahead (default 4).",
)
PARSER.add_argument(
    "--selection_mbr_mode",
    type=str,
    choices=list(sampling.VALID_MBR_MODES),
    default="mbr",
    help="Lookahead aggregation rule: 'mbr' (marginal posterior) or 'map' (max path).",
)
PARSER.add_argument(
    "--selection_hold_lookahead_margin",
    type=float,
    default=0.0,
    help=(
        "Finite log-prob margin gate above which hold-state lookahead is skipped "
        "(0.0 triggers on all steps with hold-state divergence in top-K)."
    ),
)
PARSER.add_argument(
    "--selection_hold_lookahead_top_m",
    type=int,
    default=0,
    help=(
        "Optional surrogate member cap M >= 0 for ensemble hold lookahead "
        "(0 evaluates all ensemble members)."
    ),
)
PARSER.add_argument(
    "--selection_hold_lookahead_diverse_hold_states",
    action="store_true",
    default=False,
    help=(
        "Prefer one top candidate per distinct next hold state at the root "
        "step of hold-state lookahead (default False)."
    ),
)
PARSER.add_argument(
    "--selection_hold_lookahead_beam_t_nk",
    type=float,
    default=None,
    help=(
        "Optional un-crushed note-kind temperature T_nk used solely inside "
        "lookahead beam scoring (default None reuses caller T_nk)."
    ),
)
PARSER.add_argument(
    "--selection_hold_lookahead_trigger_kinds",
    action="store_true",
    default=False,
    help=(
        "Trigger lookahead on hold-state divergence OR raw jump probability "
        "in [0.20, 0.80] (default False preserves hold-only triggering)."
    ),
)
PARSER.add_argument(
    "--selection_hold_lookahead_diverse_kinds",
    action="store_true",
    default=False,
    help=(
        "Reserve top-1 legal candidate per eligible note kind at the root "
        "step of lookahead (default False)."
    ),
)
PARSER.add_argument(
    "--selection_hold_lookahead_biomech_w",
    type=float,
    default=0.0,
    help=(
        "Additive O(1) 2-foot biomechanics penalty weight inside lookahead "
        "beam scoring (default 0.0 disables)."
    ),
)
PARSER.add_argument(
    "--selection_hold_lookahead_motif_alpha",
    type=float,
    default=0.0,
    help=(
        "Additive in-beam Klein-4 motif bonus scale inside lookahead beam "
        "scoring (default 0.0 disables)."
    ),
)
PARSER.add_argument(
    "--selection_best_of_n",
    type=int,
    default=1,
    help=(
        "Number of Stage-2 candidate rollouts reranked per chart by the "
        "reference-free musicality verifier when > 1 and not greedy "
        "(default: 1, disabled)."
    ),
)
PARSER.add_argument(
    "--selection_learned_verifier_path",
    type=str,
    default=None,
    help=(
        "Optional trained Bradley-Terry verifier ensemble checkpoint (.pt) "
        "used during Stage-B Best-of-N reranking (disabled when omitted)."
    ),
)
PARSER.add_argument(
    "--selection_learned_verifier_mode",
    type=str,
    choices=list(preset_validators.VALID_LEARNED_VERIFIER_MODES),
    default=preset_validators.DEFAULT_LEARNED_VERIFIER_MODE,
    help=(
        "Epistemic uncertainty aggregation mode for the learned BT verifier: "
        "'uwo' (default), 'wco', or 'mean'."
    ),
)
PARSER.add_argument(
    "--selection_learned_verifier_blend",
    type=float,
    default=preset_validators.DEFAULT_LEARNED_VERIFIER_BLEND,
    help=(
        "Convex blend weight alpha in [0.0, 1.0] for the learned BT verifier "
        "(1.0 = pure BT score, <1.0 = z-scored (1-alpha)*linear + alpha*bt)."
    ),
)
PARSER.add_argument(
    "--selection_roll_threshold",
    type=float,
    default=0.5,
    help=(
        "Probability threshold in [0, 1] for promoting sustain heads ('2') to "
        "StepMania roll heads ('4') when a Stage-2 model includes roll_head "
        "(default 0.5; pass > 1.0 to disable rolls)."
    ),
)
PARSER.add_argument(
    "--intro_holds",
    action="store_true",
    default=False,
    help=(
        "Opt-in soft acoustic holds strictly inside long empty audible song "
        "intros (>= 8 leading beats before the first predicted step); disabled "
        "by default."
    ),
)
PARSER.add_argument(
    "--intro_notes",
    action="store_true",
    default=False,
    help=(
        "Opt-in acoustic onset detection inside empty audible song intros "
        "(>= 6 leading beats) stepped through Stage-2 alongside the main chart; "
        "disabled by default."
    ),
)
PARSER.add_argument(
    "--seed",
    type=int,
    default=42,
    help="Random seed for Stage-2 selection decoding.",
)


def _is_itgpt_checkpoint(path: str) -> bool:
    """Return True if ``path`` holds a saved PyTorch ITGPT placement checkpoint.

    Args:
        path: Filesystem path to an onset checkpoint file.

    Returns:
        ``True`` if the checkpoint targets ITGPT placement.
    """
    return stage1_inference.is_itgpt_checkpoint(path)


def _load_onset_model_auto(onset_path: str, *, device: object) -> object:
    """Load either an ITGPT-MERT placement model or a legacy dense onset model.

    Args:
        onset_path: Filesystem path to the onset checkpoint.
        device: Target compute device.

    Returns:
        Loaded placement/onset model instance or wrapper.
    """
    return stage1_inference.load_onset_model_auto(onset_path, device=device)  # type: ignore[arg-type]


def _print_available_presets() -> None:
    """Print available generation presets and active default to stdout."""
    overlay_dir = preset_sync.get_cli_overlay_dir()
    default_name = generator_presets.get_default_preset_name()
    names = generator_presets.list_presets(overlay_dir=overlay_dir)
    weights_root = preset_sync.get_cli_weights_root()
    if not names:
        print(
            f"No generation presets found under "
            f"{generator_presets.get_default_presets_dir()}."
        )
        return
    for name in names:
        loaded = generator_presets.load_preset(name, overlay_dir=overlay_dir)
        marker = " [default]" if name == default_name else ""
        avail = (
            "ready"
            if preset_loading.preset_checkpoints_available(
                loaded.source_path or name,
                base_dir=weights_root,
                overlay_dir=overlay_dir,
            )
            else "missing checkpoints"
        )
        summary = preset_loading.format_preset_summary(loaded)
        print(f"  {name}{marker}: {summary} [{avail}] — {loaded.description}")


def _validate_cli_scalar_args(args: argparse.Namespace) -> None:
    """Validate scalar CLI decoding/Stage-1 flags before any network preset sync."""
    try:
        sampling.validate_note_kind_temperature(args.selection_note_kind_temperature)
    except ValueError as exc:
        PARSER.error(f"--selection_note_kind_temperature: {exc}")
    try:
        sampling.validate_s1_hold_rate_control(args.selection_s1_hold_rate_control)
        sampling.validate_s1_hold_rc_gate(args.selection_s1_hold_rc_gate)
        sampling.validate_stream_jump_damping(args.selection_stream_jump_damping)
        sampling.validate_trill_penalty(args.selection_trill_penalty)
        sampling.validate_cycle_penalty(args.selection_cycle_penalty)
        sampling.validate_fast_jack_max_ms(args.selection_fast_jack_max_ms)
        sampling.validate_fourgram_rep_penalty(args.selection_fourgram_rep_penalty)
        sampling.validate_s2a_pool_weight(args.selection_kind_planner_pool_weight)
        sampling.validate_s2a_logodds_beta(args.selection_kind_planner_logodds_beta)
        sampling.validate_s2a_jump_logodds_beta(
            args.selection_kind_planner_jump_logodds_beta
        )
        sampling.validate_drum_repeat_jack_bonus(args.selection_drum_repeat_jack_bonus)
        generator_presets.validate_s2a_pool_mode(args.selection_kind_planner_pool_mode)
        preset_validators.resolve_kind_planner_spec(
            args.selection_kind_planner_path,
            args.selection_kind_planner_paths,
            args.selection_kind_planner_weights,
        )
        generator_presets.validate_extreme_twist_penalty(
            args.selection_extreme_twist_penalty
        )
        generator_presets.validate_selection_best_of_n(args.selection_best_of_n)
        preset_validators.validate_learned_verifier_path(
            args.selection_learned_verifier_path
        )
        preset_validators.validate_learned_verifier_mode(
            args.selection_learned_verifier_mode
        )
        preset_validators.validate_learned_verifier_blend(
            args.selection_learned_verifier_blend
        )
    except ValueError as exc:
        PARSER.error(str(exc))
    try:
        sampling.validate_hold_lookahead_options(
            args.selection_hold_lookahead,
            args.selection_mbr_beam,
            hold_lookahead_margin=args.selection_hold_lookahead_margin,
            mbr_mode=args.selection_mbr_mode,
        )
        selection_eval.validate_hold_lookahead_top_m(
            args.selection_hold_lookahead_top_m
        )
        hold_lookahead_biomech.build_beam_config_from_kwargs(
            beam_note_kind_temperature=args.selection_hold_lookahead_beam_t_nk,
            trigger_kinds=args.selection_hold_lookahead_trigger_kinds,
            diverse_kinds=args.selection_hold_lookahead_diverse_kinds,
            biomech_weight=args.selection_hold_lookahead_biomech_w,
            beam_motif_alpha=args.selection_hold_lookahead_motif_alpha,
        )
    except ValueError as exc:
        PARSER.error(str(exc))
    gate = float(args.selection_s1_slot_prob_gate)
    if not (0.0 <= gate <= 1.0):
        PARSER.error("--selection_s1_slot_prob_gate must be in [0.0, 1.0].")
    gate_w = float(args.selection_s1_slot_prob_gate_width)
    if not (0.0 < gate_w < float("inf")):
        PARSER.error("--selection_s1_slot_prob_gate_width must be finite and > 0.0.")
    s1_blend_w = float(args.s1_beat_vocab_blend_weight)
    if not math.isfinite(s1_blend_w) or s1_blend_w < 0.0:
        PARSER.error("--s1_beat_vocab_blend_weight must be finite and >= 0.0.")
    s1_hmm_a = float(args.s1_beat_hmm_alpha)
    if not math.isfinite(s1_hmm_a) or not (0.0 <= s1_hmm_a <= 1.0):
        PARSER.error("--s1_beat_hmm_alpha must be finite and in [0.0, 1.0].")
    try:
        stage1_inference.validate_s1_intro_preroll_beats(args.s1_intro_preroll_beats)
        stage1_inference.validate_s1_intro_threshold(args.s1_intro_threshold)
        stage1_inference.validate_subslot_offset_scale(args.subslot_offset_scale)
        stage1_inference.validate_s1_beat_card_weight(args.s1_beat_card_weight)
        stage1_inference.validate_s1_density_clamp_and_nms(
            args.s1_density_clamp_band,
            args.s1_density_clamp_max_shift,
            args.s1_gap4_nms_prob_cap,
        )
        stage1_inference.validate_s1_quiet_gate(
            args.s1_quiet_rel_db,
            args.s1_quiet_window_sec,
        )
    except ValueError as exc:
        PARSER.error(str(exc))


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for chart generation from audio.

    Args:
        argv: Optional CLI argument list.

    Returns:
        Process exit code (``0`` on success).
    """
    raw_argv = list(sys.argv[1:]) if argv is None else list(argv)
    if "--list_presets" in raw_argv:
        _print_available_presets()
        return 0

    args = PARSER.parse_args(raw_argv)
    if not args.output_file and not args.output_dir:
        PARSER.error("Provide --output_file and/or --output_dir.")

    if args.onset_model_paths and args.onset_model_path:
        PARSER.error("Pass either --onset_model_path or --onset_model_paths, not both.")
    if args.arrow_model_paths and args.arrow_model_path:
        PARSER.error("Pass either --arrow_model_path or --arrow_model_paths, not both.")
    if args.onset_model_path and args.onset_weights:
        PARSER.error("--onset_weights requires --onset_model_paths.")
    if args.onset_model_path and args.onset_hold_weights is not None:
        PARSER.error("--onset_hold_weights requires --onset_model_paths.")
    if args.onset_model_path and args.onset_jump_weights is not None:
        PARSER.error("--onset_jump_weights requires --onset_model_paths.")
    if args.onset_model_path and args.onset_intro_weights is not None:
        PARSER.error("--onset_intro_weights requires --onset_model_paths.")
    if args.onset_model_path and args.onset_combiner_path:
        PARSER.error("--onset_combiner_path requires --onset_model_paths.")
    if args.arrow_model_path and args.arrow_meta_stacker_path:
        PARSER.error("--arrow_meta_stacker_path requires --arrow_model_paths.")
    _validate_cli_scalar_args(args)

    if args.preset:
        try:
            explicit_both_models = bool(
                (args.onset_model_path or args.onset_model_paths)
                and (args.arrow_model_path or args.arrow_model_paths)
            )
            loaded_preset = preset_sync.ensure_cli_preset_ready(
                args.preset,
                auto_download=bool(args.auto_download_preset)
                and not explicit_both_models,
            )
            weights_root = preset_sync.get_cli_weights_root()
            if args.verify_preset_hashes:
                preset_loading.verify_preset_hashes(
                    loaded_preset, base_dir=weights_root
                )
            preset_loading.apply_preset_to_cli_args(
                args,
                loaded_preset,
                parser=PARSER,
                argv=raw_argv,
                base_dir=weights_root,
            )
        except (FileNotFoundError, ValueError, OSError) as exc:
            PARSER.error(str(exc))

    if args.onset_weights and not args.onset_model_paths:
        PARSER.error("--onset_weights requires --onset_model_paths.")
    if args.onset_hold_weights is not None:
        if not args.onset_model_paths:
            PARSER.error("--onset_hold_weights requires --onset_model_paths.")
        try:
            stage1_inference.normalize_onset_weights(
                len(args.onset_model_paths),
                args.onset_hold_weights,
                label="onset_hold_weights",
            )
        except ValueError as exc:
            PARSER.error(str(exc))
    if args.onset_jump_weights is not None:
        if not args.onset_model_paths:
            PARSER.error("--onset_jump_weights requires --onset_model_paths.")
        try:
            stage1_inference.normalize_onset_weights(
                len(args.onset_model_paths),
                args.onset_jump_weights,
                label="onset_jump_weights",
            )
        except ValueError as exc:
            PARSER.error(str(exc))
    if args.onset_intro_weights is not None:
        if not args.onset_model_paths:
            PARSER.error("--onset_intro_weights requires --onset_model_paths.")
        try:
            stage1_inference.normalize_onset_weights(
                len(args.onset_model_paths),
                args.onset_intro_weights,
                label="onset_intro_weights",
            )
        except ValueError as exc:
            PARSER.error(str(exc))
    if args.onset_combiner_path and (
        not args.onset_model_paths or len(args.onset_model_paths) < 2
    ):
        PARSER.error(
            "--onset_combiner_path requires --onset_model_paths with >= 2 models."
        )
    if args.arrow_meta_stacker_path and not args.arrow_model_paths:
        PARSER.error("--arrow_meta_stacker_path requires --arrow_model_paths.")
    _validate_cli_scalar_args(args)

    wsl_gpu.guard_pytorch_gpu_job(__file__)
    device = runtime.resolve_device(args.device)
    if args.onset_model_paths:
        onset_model = stage1_inference.load_onset_models_auto(
            args.onset_model_paths,
            weights=args.onset_weights,
            hold_weights=args.onset_hold_weights,
            jump_weights=args.onset_jump_weights,
            intro_weights=args.onset_intro_weights,
            combiner_path=args.onset_combiner_path,
            device=device,
        )
    else:
        onset_path = pretrained.resolve_onset_model_path(args.onset_model_path)
        onset_model = _load_onset_model_auto(onset_path, device=device)
    if args.arrow_model_paths:
        arrow_model = generator.load_arrow_models_auto(
            args.arrow_model_paths,
            weights=args.arrow_weights,
            blend_mode=args.arrow_blend_mode,
            meta_stacker_path=args.arrow_meta_stacker_path,
            device=device,
        )
    else:
        arrow_path = pretrained.resolve_arrow_model_path(args.arrow_model_path)
        arrow_model = generator.load_arrow_model_auto(arrow_path, device=device)

    output_data = generator.generate_output_data(
        audio_path=args.audio_path,
        song_title=args.song_title,
        bpm=args.bpm,
        onset_model=onset_model,
        arrow_model=arrow_model,
        use_post_processing=args.use_post_processing,
        beat_tracker=args.beat_tracker,
        snap_beats=args.snap_beats,
        target_density=args.target_density,
        meter=args.meter,
        threshold=args.threshold,
        s1_bar_phase_tta=args.s1_bar_phase_tta,
        s1_intro_preroll_beats=args.s1_intro_preroll_beats,
        s1_intro_threshold=args.s1_intro_threshold,
        subslot_offset_scale=args.subslot_offset_scale,
        s1_beat_vocab_blend_weight=args.s1_beat_vocab_blend_weight,
        s1_beat_hmm_alpha=args.s1_beat_hmm_alpha,
        s1_beat_card_weight=args.s1_beat_card_weight,
        s1_density_clamp_band=args.s1_density_clamp_band,
        s1_density_clamp_max_shift=args.s1_density_clamp_max_shift,
        s1_gap4_nms_prob_cap=args.s1_gap4_nms_prob_cap,
        s1_quiet_rel_db=args.s1_quiet_rel_db,
        s1_quiet_window_sec=args.s1_quiet_window_sec,
        s1_riff_boost=args.s1_riff_boost,
        s1_vocal_boost=args.s1_vocal_boost,
        all_difficulties=args.all_difficulties,
        use_mert_cache=args.mert_cache,
        selection_greedy=args.selection_greedy,
        selection_temperature=args.selection_temperature,
        selection_top_p=args.selection_top_p,
        selection_kind_preserving_top_p=args.selection_kind_preserving_top_p,
        selection_hold_bias=args.selection_hold_bias,
        selection_rep_penalty=args.selection_rep_penalty,
        selection_motif_alpha=args.selection_motif_alpha,
        selection_rate_control=args.selection_rate_control,
        selection_crossover_penalty=args.selection_crossover_penalty,
        selection_crossover_deadband=args.selection_crossover_deadband,
        selection_doublestep_penalty=args.selection_doublestep_penalty,
        selection_fast_jack_penalty=args.selection_fast_jack_penalty,
        selection_fast_jump_overlap_penalty=args.selection_fast_jump_overlap_penalty,
        selection_fast_jack_max_ms=args.selection_fast_jack_max_ms,
        selection_fourgram_rep_penalty=args.selection_fourgram_rep_penalty,
        selection_stream_jump_damping=args.selection_stream_jump_damping,
        selection_trill_penalty=args.selection_trill_penalty,
        selection_cycle_penalty=args.selection_cycle_penalty,
        selection_s1_hold_prior_alpha=args.selection_s1_hold_prior_alpha,
        selection_s1_hold_prior_center=args.selection_s1_hold_prior_center,
        selection_s1_hold_prior_per_diff=args.selection_s1_hold_prior_per_diff,
        selection_s1_hold_prior_jump_guard=args.selection_s1_hold_prior_jump_guard,
        s1_hold_end_alpha=args.s1_hold_end_alpha,
        s1_hold_end_center=args.s1_hold_end_center,
        selection_s1_jump_prior_alpha=args.selection_s1_jump_prior_alpha,
        selection_s1_jump_prior_center=args.selection_s1_jump_prior_center,
        selection_s1_slot_prob_gate=args.selection_s1_slot_prob_gate,
        selection_s1_slot_prob_gate_width=args.selection_s1_slot_prob_gate_width,
        selection_rate_control_bands=args.selection_rate_control_bands,
        selection_kind_planner_path=args.selection_kind_planner_path,
        selection_kind_planner_paths=args.selection_kind_planner_paths,
        selection_kind_planner_weights=args.selection_kind_planner_weights,
        selection_kind_planner_pool_weight=args.selection_kind_planner_pool_weight,
        selection_kind_planner_pool_mode=args.selection_kind_planner_pool_mode,
        selection_kind_planner_logodds_beta=args.selection_kind_planner_logodds_beta,
        selection_kind_planner_jump_logodds_beta=(
            args.selection_kind_planner_jump_logodds_beta
        ),
        selection_kind_planner_keep_s1_priors=args.selection_kind_planner_keep_s1_priors,
        selection_drum_repeat_guard=args.selection_drum_repeat_guard,
        selection_drum_repeat_jack_bonus=args.selection_drum_repeat_jack_bonus,
        selection_extreme_twist_penalty=args.selection_extreme_twist_penalty,
        selection_s1_hold_rate_control=args.selection_s1_hold_rate_control,
        selection_s1_hold_rc_gate=args.selection_s1_hold_rc_gate,
        selection_note_kind_temperature=args.selection_note_kind_temperature,
        selection_hold_lookahead=args.selection_hold_lookahead,
        selection_mbr_beam=args.selection_mbr_beam,
        selection_mbr_mode=args.selection_mbr_mode,
        selection_hold_lookahead_margin=args.selection_hold_lookahead_margin,
        selection_hold_lookahead_top_m=args.selection_hold_lookahead_top_m,
        selection_hold_lookahead_diverse_hold_states=(
            args.selection_hold_lookahead_diverse_hold_states
        ),
        selection_hold_lookahead_beam_t_nk=args.selection_hold_lookahead_beam_t_nk,
        selection_hold_lookahead_trigger_kinds=(
            args.selection_hold_lookahead_trigger_kinds
        ),
        selection_hold_lookahead_diverse_kinds=args.selection_hold_lookahead_diverse_kinds,
        selection_hold_lookahead_biomech_w=args.selection_hold_lookahead_biomech_w,
        selection_hold_lookahead_motif_alpha=args.selection_hold_lookahead_motif_alpha,
        intro_holds=args.intro_holds,
        intro_notes=args.intro_notes,
        selection_best_of_n=args.selection_best_of_n,
        selection_learned_verifier_path=args.selection_learned_verifier_path,
        selection_learned_verifier_mode=args.selection_learned_verifier_mode,
        selection_learned_verifier_blend=args.selection_learned_verifier_blend,
        selection_roll_threshold=args.selection_roll_threshold,
        seed=args.seed,
    )

    if args.output_file:
        out_path = pathlib.Path(args.output_file)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.suffix.lower() == ".sm":
            discovered = generator_media.discover_sibling_media(args.audio_path)
            generator_media.copy_sibling_media(discovered, out_path.parent)
            content = output_data.generate_sm_output(
                music_filename=pathlib.Path(args.audio_path).name,
                meter=args.meter,
                sibling_media=discovered,
            )
        else:
            content = output_data.generate_txt_output()
        with out_path.open("w", encoding="utf-8") as f:
            f.write(content)
        print(f"Successfully generated step chart at {args.output_file}")

    if args.output_dir:
        exported = generator.export_stepmania_song_folder(
            output_data,
            audio_path=args.audio_path,
            output_dir=args.output_dir,
            meter=args.meter,
        )
        print(
            f"Successfully exported playable StepMania song folder at {exported.song_dir}"
        )
    return 0
