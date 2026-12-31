"""CLI argument parser, validation, fingerprinting, and reporting for E2E eval."""

from __future__ import annotations

import argparse
import pathlib
from collections.abc import Sequence
from typing import Any

from stepcovnet import beat_tracking, e2e_eval
from stepcovnet.core import preset_validators
from stepcovnet.dataset_prep import training_index
from stepcovnet.e2e_eval import eval_cli_helpers as e2e_eval_cli_helpers
from stepcovnet.generator import preset_loading
from stepcovnet.generator import presets as generator_presets
from stepcovnet.stage2 import evaluation as selection_eval
from stepcovnet.stage2.evaluation import sampling

compute_onset_fingerprint = e2e_eval_cli_helpers.compute_onset_fingerprint
_validate_decoding_knobs = e2e_eval_cli_helpers.validate_decoding_knobs
validate_cli_args = e2e_eval_cli_helpers.validate_cli_args
print_summary = e2e_eval_cli_helpers.print_summary
load_sweep_configs = e2e_eval_cli_helpers.load_sweep_configs


class _SeedsAction(argparse.Action):
    """Parse space- or comma-separated integer seeds into ``list[int]``."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        """Populate ``namespace.<dest>`` with parsed integer seed values."""
        del parser, option_string
        parsed: list[int] = []
        tokens = values if isinstance(values, list) else [values]
        for token in tokens:
            for part in str(token).split(","):
                item = part.strip()
                if not item:
                    continue
                try:
                    parsed.append(int(item))
                except ValueError as exc:
                    raise argparse.ArgumentError(
                        self, f"invalid int seed value: {item!r}"
                    ) from exc
        if not parsed:
            raise argparse.ArgumentError(self, "expected at least one integer seed")
        setattr(namespace, self.dest, parsed)


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for end-to-end chart generation evaluation."""
    parser = argparse.ArgumentParser(
        description="End-to-end StepCOVNet chart generation benchmark and attribution.",
    )
    parser.add_argument(
        "--training_index_paths",
        nargs="+",
        default=None,
        help="One or more training_index*.json manifests to evaluate.",
    )
    parser.add_argument(
        "--suite_specs",
        nargs="+",
        default=None,
        help=(
            "Named suites as NAME=PATH[,PATH2...] evaluated sequentially in one "
            "process reusing loaded models and CUDA/Inductor caches. Mutually "
            "exclusive with --training_index_paths; requires --suite_output_dir."
        ),
    )
    parser.add_argument(
        "--suite_output_dir",
        type=str,
        default="",
        help=(
            "Output directory for per-suite JSON reports and "
            "multi_suite_summary.json when --suite_specs is set."
        ),
    )
    parser.add_argument(
        "--skip_existing_outputs",
        action="store_true",
        default=False,
        help=(
            "When --suite_specs is set, reuse existing valid per-suite JSON "
            "outputs in --suite_output_dir instead of re-evaluating those suites."
        ),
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
        default="auto",
        help=(
            "Directory caching beat grids and Stage-1 onset predictions. "
            "Defaults to 'auto' (reuses experiments/e2e/_s1_cache for existing "
            "manifests under data/; disabled for temp/external manifests). "
            "Pass 'none' or '' to disable."
        ),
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
        "--resume_partial",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Resume completed songs from sibling <output>.partial.jsonl when "
            "matching config fingerprint exists (default: enabled)."
        ),
    )
    parser.add_argument(
        "--preset",
        type=str,
        default=None,
        help=(
            "Generation model bundle preset name ('default', 'champion', 'fast') "
            "or path to a preset JSON manifest under configs/generation/. "
            "Explicit CLI flags override preset defaults."
        ),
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
        "--onset_jump_weights",
        nargs="+",
        type=float,
        default=None,
        help=(
            "Optional non-negative jump-head ensemble weights matching "
            "--onset_model_paths (defaults to --onset_weights on jump-capable members)."
        ),
    )
    parser.add_argument(
        "--onset_intro_weights",
        nargs="+",
        type=float,
        default=None,
        help=(
            "Optional non-negative intro-region (b < 16) ensemble weights matching "
            "--onset_model_paths (defaults to --onset_weights)."
        ),
    )
    parser.add_argument(
        "--onset_combiner_path",
        type=str,
        default=None,
        help=(
            "Optional trained Stage1EnsembleCombiner checkpoint (.pt) for "
            "--onset_model_paths."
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
        "--s1_intro_preroll_beats",
        type=int,
        default=0,
        help=(
            "Bar-aligned multiple of 4 silent beats prepended before Stage-1 "
            "inference and sliced off outputs (default: 0, disabled)."
        ),
    )
    parser.add_argument(
        "--s1_intro_threshold",
        type=float,
        default=None,
        help=(
            "Optional Stage-1 onset probability threshold in [0, 1] for "
            "opening beats 0..15 (default: None, uses --threshold uniformly)."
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
        "--s1_phrase_consistency_alpha",
        type=float,
        default=0.0,
        help=(
            "Stage-1 multi-bar (L4/L8/L16) phrase self-consistency log-odds "
            "blend in [0, 1] (default: 0.0, disabled)."
        ),
    )
    parser.add_argument(
        "--s1_phrase_consistency_sim_threshold",
        type=float,
        default=0.85,
        help=(
            "Minimum beat-feature cosine similarity in [0, 1] for "
            "--s1_phrase_consistency_alpha (default: 0.85)."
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
        "--selection_extreme_twist_penalty",
        type=float,
        default=0.0,
        help=(
            "Additive logit penalty on single-panel presses triggering an "
            "involuntary >=225° torso twist (default 0.0 disables)."
        ),
    )
    parser.add_argument(
        "--selection_fast_jack_penalty",
        type=float,
        default=None,
        help=(
            "Additive logit penalty on rapid single-panel jacks within "
            "--selection_fast_jack_max_ms (default None preserves outer scope / 0.0)."
        ),
    )
    parser.add_argument(
        "--selection_fast_jump_overlap_penalty",
        type=float,
        default=None,
        help=(
            "Additive logit penalty on rapid tap/jump panel overlaps within "
            "--selection_fast_jack_max_ms (default None preserves outer scope / 0.0)."
        ),
    )
    parser.add_argument(
        "--selection_fast_jack_max_ms",
        type=float,
        default=sampling.DEFAULT_FAST_JACK_MAX_MS,
        help=(
            "Maximum inter-step interval in ms for fast-jack / fast-jump-overlap "
            f"gating (default {sampling.DEFAULT_FAST_JACK_MAX_MS})."
        ),
    )
    parser.add_argument(
        "--selection_fourgram_rep_penalty",
        type=float,
        default=sampling.DEFAULT_FOURGRAM_REP_PENALTY,
        help=(
            "Additive logit penalty on repeating an exact 4-gram seen within the "
            f"recent {sampling.DEFAULT_FOURGRAM_WINDOW}-step rolling window "
            f"(default {sampling.DEFAULT_FOURGRAM_REP_PENALTY}; 0.0 disables)."
        ),
    )
    parser.add_argument(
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
    parser.add_argument(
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
    parser.add_argument(
        "--selection_drum_repeat_guard",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Relax same-panel streak/repetition caps on repeated percussive drum "
            "hits detected via stems48_44k drum-subband similarity."
        ),
    )
    parser.add_argument(
        "--selection_drum_repeat_jack_bonus",
        type=float,
        default=sampling.DEFAULT_DRUM_REPEAT_JACK_BONUS,
        help=(
            "Optional additive logit bonus on trailing single-panel tap during "
            "active repeated drum hits (default 0.0 disables)."
        ),
    )
    parser.add_argument(
        "--selection_hold_chain_penalty",
        type=float,
        default=sampling.DEFAULT_HOLD_CHAIN_PENALTY,
        help=(
            "Logit penalty curbing <=0.5-beat alternating hold-chain loops "
            f"(default {sampling.DEFAULT_HOLD_CHAIN_PENALTY}; 0.0 disables)."
        ),
    )
    parser.add_argument(
        "--selection_streak_penalty",
        type=float,
        default=sampling.DEFAULT_STREAK_PENALTY,
        help=(
            "Per-step penalty on consecutive same-panel streaks >=5 "
            f"(default {sampling.DEFAULT_STREAK_PENALTY}; 0.0 disables)."
        ),
    )
    parser.add_argument(
        "--selection_hold_dur_decode_weight",
        type=float,
        default=0.0,
        help=(
            "Release log-odds weight from Stage-2 joint hold_dur_head during "
            "free-run decoding (default 0.0 disables)."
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
        "--selection_s1_jump_prior_alpha",
        type=float,
        default=sampling.DEFAULT_S1_JUMP_PRIOR_ALPHA,
        help=(
            "Scaling weight for Stage-1 jump_event_head prior in Stage-2 decoding "
            f"(default {sampling.DEFAULT_S1_JUMP_PRIOR_ALPHA}; 0.0 disables)."
        ),
    )
    parser.add_argument(
        "--selection_s1_jump_prior_center",
        type=float,
        default=sampling.DEFAULT_S1_JUMP_PRIOR_CENTER,
        help=(
            "Centering threshold for Stage-1 jump_event_head prior "
            f"(default {sampling.DEFAULT_S1_JUMP_PRIOR_CENTER})."
        ),
    )
    parser.add_argument(
        "--selection_kind_planner_path",
        type=str,
        default=None,
        help=(
            "Optional Stage-2A BidirectionalNoteKindPlanner checkpoint path supplying "
            "full-song bidirectional (hold_start, hold_end, jump) priors and "
            "(log_p_kind, logit_hold_active) posteriors."
        ),
    )
    parser.add_argument(
        "--selection_kind_planner_paths",
        nargs="+",
        type=str,
        default=None,
        help=(
            "Optional list of two or more Stage-2A BidirectionalNoteKindPlanner "
            "checkpoint paths to blend in probability space."
        ),
    )
    parser.add_argument(
        "--selection_kind_planner_weights",
        nargs="+",
        type=float,
        default=None,
        help=(
            "Optional positive ensemble weights matching "
            "--selection_kind_planner_paths (uniform when omitted)."
        ),
    )
    parser.add_argument(
        "--selection_kind_planner_logodds_beta",
        type=float,
        default=sampling.DEFAULT_S2A_LOGODDS_BETA,
        help=(
            "Prior-normalized log-odds fusion weight beta * (log p_s2a - log pi_train) "
            "applied across the 4 active note kinds when Stage-2A posteriors are present "
            f"(default {sampling.DEFAULT_S2A_LOGODDS_BETA}, 0.0 disables)."
        ),
    )
    parser.add_argument(
        "--selection_kind_planner_jump_logodds_beta",
        type=float,
        default=sampling.DEFAULT_S2A_JUMP_LOGODDS_BETA,
        help=(
            "Positive-only Stage-2A jump log-odds fusion weight "
            "beta * max(0, log p_s2a(jump) - log pi_jump(diff)) applied only to "
            "jump classes (zero touch to holds; default 0.0 disables)."
        ),
    )
    parser.add_argument(
        "--selection_kind_planner_pool_weight",
        type=float,
        default=sampling.DEFAULT_S2A_POOL_WEIGHT,
        help=(
            "Calibrated kind-marginal pooling weight lambda in [0, 1] over "
            "legal active note kinds "
            f"(default {sampling.DEFAULT_S2A_POOL_WEIGHT}, 0.0 disables)."
        ),
    )
    parser.add_argument(
        "--selection_kind_planner_pool_mode",
        type=str,
        choices=list(sampling.VALID_S2A_POOL_MODES),
        default=sampling.DEFAULT_S2A_POOL_MODE,
        help=(
            "Stage-2A kind-marginal pooling mode: 'geo' (log-linear, default) "
            "or 'linear' (exact probability mixture preserving minority classes)."
        ),
    )
    parser.add_argument(
        "--selection_kind_planner_keep_s1_priors",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Preserve Stage-1 (hold_start, hold_end, jump) priors instead of overwriting "
            "them with Stage-2A probabilities when --selection_kind_planner_path is set "
            "(also enabled automatically whenever pool_weight > 0 or logodds_beta > 0)."
        ),
    )
    parser.add_argument(
        "--selection_motif_alpha",
        type=float,
        default=0.0,
        help=(
            "Inference-time Klein-4 audio-motif wave prior logit bonus scale in "
            "[0.0, 6.0] (default 0.0 disables)."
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
            "'cp0_hihold' / 'cp0_hihold2' relaxed hold_max, 's2a_adaptive' "
            "song-adaptive around Stage-2A predicted hold/jump rates)."
        ),
    )
    parser.add_argument(
        "--selection_stream_jump_damping",
        type=float,
        default=0.0,
        help=(
            "Interior-stream (< 180 ms both sides) jump-floor damping strength "
            "in [0.0, 1.0] for NoteKindRateController (default 0.0 disables)."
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
        "--selection_hold_lookahead_top_m",
        type=int,
        default=0,
        help=(
            "Optional top-M highest-weight surrogate member cap for H-step "
            "lookahead rollouts (0 = all members; 2..4 accelerates decoding)."
        ),
    )
    parser.add_argument(
        "--selection_hold_lookahead_diverse_hold_states",
        action="store_true",
        default=False,
        help=(
            "Prefer one top candidate per distinct next hold state at the root "
            "step of hold-state lookahead (default False)."
        ),
    )
    parser.add_argument(
        "--selection_hold_lookahead_beam_t_nk",
        type=float,
        default=None,
        help=(
            "Optional un-crushed note-kind temperature T_nk used solely inside "
            "lookahead beam scoring (default None reuses caller T_nk)."
        ),
    )
    parser.add_argument(
        "--selection_hold_lookahead_trigger_kinds",
        action="store_true",
        default=False,
        help=(
            "Trigger lookahead on hold-state divergence OR raw jump probability "
            "in [0.20, 0.80] (default False preserves hold-only triggering)."
        ),
    )
    parser.add_argument(
        "--selection_hold_lookahead_diverse_kinds",
        action="store_true",
        default=False,
        help=(
            "Reserve top-1 legal candidate per eligible note kind at the root "
            "step of lookahead (default False)."
        ),
    )
    parser.add_argument(
        "--selection_hold_lookahead_biomech_w",
        type=float,
        default=0.0,
        help=(
            "Additive O(1) 2-foot biomechanics penalty weight inside lookahead "
            "beam scoring (default 0.0 disables)."
        ),
    )
    parser.add_argument(
        "--selection_hold_lookahead_motif_alpha",
        type=float,
        default=0.0,
        help=(
            "Additive in-beam Klein-4 motif bonus scale inside lookahead beam "
            "scoring (default 0.0 disables)."
        ),
    )
    parser.add_argument(
        "--selection_best_of_n",
        type=int,
        default=1,
        help=(
            "Number of Stage-2 candidate rollouts reranked per chart by the "
            "reference-free musicality verifier (1 disables reranking)."
        ),
    )
    parser.add_argument(
        "--selection_best_of_n_logp_weight",
        type=float,
        default=None,
        help=(
            "Optional override for w_logp inside Best-of-N musicality reranking "
            "(default None uses MusicalityVerifierConfig calibrated default)."
        ),
    )
    parser.add_argument(
        "--selection_learned_verifier_path",
        type=str,
        default=None,
        help=(
            "Optional trained Bradley-Terry verifier ensemble checkpoint (.pt) "
            "for Stage-B Best-of-N reranking (disabled when omitted)."
        ),
    )
    parser.add_argument(
        "--selection_learned_verifier_mode",
        type=str,
        choices=list(preset_validators.VALID_LEARNED_VERIFIER_MODES),
        default=preset_validators.DEFAULT_LEARNED_VERIFIER_MODE,
        help=(
            "Uncertainty aggregation mode for the learned BT verifier: "
            "'uwo' (default), 'wco', or 'mean'."
        ),
    )
    parser.add_argument(
        "--selection_learned_verifier_blend",
        type=float,
        default=preset_validators.DEFAULT_LEARNED_VERIFIER_BLEND,
        help=(
            "Convex blend weight alpha in [0.0, 1.0] for the learned BT verifier "
            "(1.0 = pure BT score, <1.0 = z-scored (1-alpha)*linear + alpha*bt)."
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
        "--inductor_min_bucket_count",
        type=int,
        default=4,
        help=(
            "Minimum super-batches in a bucket to trigger auto TorchInductor "
            "compilation when step totals are absent (default 4)."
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
        "--inductor_min_total_steps",
        type=int,
        default=4096,
        help=(
            "Minimum total autoregressive decode steps in a bucket required for "
            "TorchInductor break-even (default 4096; <=0 falls back to bucket count)."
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
        action=_SeedsAction,
        default=None,
        help=(
            "Optional list of random seeds averaged per chart "
            "(space- or comma-separated; overrides --seed)."
        ),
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
    parser.add_argument(
        "--joint-rerank-lambda",
        type=float,
        default=0.0,
        help=(
            "Phase 2D joint Stage-1<->Stage-2 candidate onset reranker weight "
            "(default: 0.0, disabled for bit-exact parity)."
        ),
    )
    parser.add_argument(
        "--joint-rerank-top-m",
        type=int,
        default=2,
        help="Top-M highest-weight Stage-2 surrogate members for joint reranking (default: 2).",
    )
    parser.add_argument(
        "--joint-rerank-low",
        type=float,
        default=0.35,
        help="Lower exclusive bound of ambiguous Stage-1 slot band (default: 0.35).",
    )
    parser.add_argument(
        "--joint-rerank-high",
        type=float,
        default=0.65,
        help="Upper exclusive bound of ambiguous Stage-1 slot band (default: 0.65).",
    )
    parser.add_argument(
        "--joint-rerank-max-candidates",
        type=int,
        default=8,
        help="Max candidate onset trajectories per active 2-bar window (default: 8).",
    )
    return parser


def parse_args_with_preset(
    parser: argparse.ArgumentParser,
    argv: Sequence[str] | None = None,
    *,
    base_dir: pathlib.Path | None = None,
) -> argparse.Namespace:
    """Parse CLI args and apply ``--preset`` defaults without overriding explicit flags.

    Args:
        parser: E2E evaluation argument parser from :func:`build_parser`.
        argv: Optional CLI token list.
        base_dir: Optional base directory for resolving relative preset checkpoints.

    Returns:
        Parsed ``argparse.Namespace`` with preset defaults applied where not overridden.
    """
    raw_argv = list(argv) if argv is not None else []
    args = parser.parse_args(raw_argv)
    if args.preset:
        try:
            loaded_preset = generator_presets.load_preset(args.preset)
            before_keys = set(vars(args))
            preset_loading.apply_preset_to_cli_args(
                args,
                loaded_preset,
                parser=parser,
                argv=raw_argv,
                base_dir=base_dir,
            )
            skipped = sorted(set(vars(args)) - before_keys)
            for key in skipped:
                delattr(args, key)
            if skipped:
                print(
                    f"[e2e-preset] Loaded {loaded_preset.name!r} "
                    f"(skipped non-E2E preset keys: {', '.join(skipped)})",
                    flush=True,
                )
        except (FileNotFoundError, ValueError) as exc:
            parser.error(str(exc))
    return args


__all__ = [
    "build_parser",
    "compute_onset_fingerprint",
    "load_sweep_configs",
    "parse_args_with_preset",
    "print_summary",
    "validate_cli_args",
]
