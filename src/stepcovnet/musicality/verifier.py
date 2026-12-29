"""Reference-free Stage-B Best-of-N musicality verifier and candidate selector.

Combines hard legality & playability guardrails (``n_violations == 0``,
``n_hands == 0``, ``streak <= 6``, ``trill <= 0.20``,
``fast_single_jack_pct <= 3.0%``, ``hold_fast_jacks <= 2``,
``single_jack_450_pct <= 15.0%``, ``diff_pitch_jack_rate <= 0.25``) with a
Klein-4 invariant within-chart clipped Z-scored reward over Stage-2 log-prob,
bidirectional Stage-2A coherence + Bayes-optimal ``soft_jump_f1``/``soft_hold_f1``,
and reference-free musicality (``hold_sustain_db``, ``pitch_repeat_jack_lift``,
``-generic_staircase_rate``).
"""

from __future__ import annotations

import collections.abc
import dataclasses
import math
import pathlib

import numpy as np

from stepcovnet.core import preset_validators
from stepcovnet.musicality import (
    audio as musicality_audio,
)
from stepcovnet.musicality import (
    bt_verifier,
)
from stepcovnet.musicality import (
    flavor as flavor_metrics,
)
from stepcovnet.musicality import (
    metrics as musicality_metrics,
)
from stepcovnet.musicality import (
    s2a as musicality_s2a,
)
from stepcovnet.stage2 import constants, hold_state
from stepcovnet.stage2.evaluation import sampling

Stage2ACandidateStats = musicality_s2a.Stage2ACandidateStats
compute_stage2a_candidate_stats = musicality_s2a.compute_stage2a_candidate_stats

__all__ = [
    "CandidateMusicalityScore",
    "MusicalityVerifierConfig",
    "Stage2ACandidateStats",
    "VALID_SCORE_MODES",
    "compute_stage2a_candidate_stats",
    "resolve_cached_musicality_audio",
    "score_candidate_musicality",
    "select_best_musicality_candidate",
]

VALID_SCORE_MODES: tuple[str, ...] = ("zscore", "raw")
_fast_single_jack_stats = flavor_metrics.compute_fast_single_jack_stats

_HOLD_SUSTAIN_CLIP: tuple[float, float] = (-1.5, 1.5)
_PITCH_LIFT_CLIP: tuple[float, float] = (-0.06, 0.06)
_FLOW_COST_CLIP: tuple[float, float] = (0.0, 1.0)
_LOGP_CLIP: tuple[float, float] = (-20.0, 0.0)
_SM_TICKS_PER_BEAT: float = 48.0
_BEATS_PER_MEASURE: float = 4.0
_ZERO_BEAT_TOL: float = 1e-6


@dataclasses.dataclass(frozen=True)
class MusicalityVerifierConfig:
    """Configuration for Stage-B reference-free Best-of-N musicality reranking."""

    best_of_n: int = 1
    seed_stride: int = 10007
    score_mode: str = "zscore"
    z_clip: float = 2.0
    w_hold_sustain: float = 0.8
    w_pitch_lift: float = 0.5
    w_wandering: float = 0.0
    w_staircase: float = -1.0
    w_flow_cost: float = 0.0
    w_logp: float = 0.3
    w_s2a_kind_logp: float = 0.3
    w_s2a_kind_cal_l1: float = 0.0
    w_s2a_hold_active_logp: float = 0.5
    w_s2a_jump_f1: float = 0.8
    w_s2a_hold_f1: float = 0.2
    w_excess_logp: float = 0.0
    w_kind_logp: float = 0.0
    w_kind_cal_l1: float = 0.0
    w_ens_jump_f1: float = 0.0
    w_ens_hold_f1: float = 0.0
    require_zero_violations: bool = True
    require_zero_hands: bool = True
    max_fast_single_jack_pct: float | None = 3.0
    max_hold_fast_jacks: int | None = 2
    max_single_jack_450_pct: float | None = 15.0
    max_diff_pitch_jack_rate: float | None = 0.25
    fast_jack_ms: float = 180.0
    max_same_panel_streak: int = 6
    max_two_panel_trill_rate: float = 0.20
    min_jump_accent_lift: float | None = None
    min_motif_k4_lift: float | None = None
    learned_verifier_path: str | None = None
    learned_verifier_mode: str = "uwo"
    learned_verifier_blend: float = 1.0
    uwo_lambda: float = 0.5
    require_zero_sm_collisions: bool = False

    def validated(self) -> MusicalityVerifierConfig:
        """Validate parameter ranges, types, and finiteness, returning ``self``."""
        for int_name in ("best_of_n", "seed_stride", "max_same_panel_streak"):
            raw_i = getattr(self, int_name)
            if (
                isinstance(raw_i, (bool, np.bool_))
                or not isinstance(raw_i, (int, np.integer))
                or int(raw_i) < 1
            ):
                raise ValueError(f"{int_name} must be an integer >= 1, got {raw_i!r}")
        if self.score_mode not in VALID_SCORE_MODES:
            raise ValueError(
                f"score_mode must be one of {VALID_SCORE_MODES}, got {self.score_mode!r}"
            )
        if (
            isinstance(self.z_clip, (bool, np.bool_))
            or not math.isfinite(float(self.z_clip))
            or float(self.z_clip) <= 0.0
        ):
            raise ValueError(f"z_clip must be finite and > 0, got {self.z_clip!r}")
        for name in (
            "w_hold_sustain",
            "w_pitch_lift",
            "w_wandering",
            "w_staircase",
            "w_flow_cost",
            "w_logp",
            "w_s2a_kind_logp",
            "w_s2a_kind_cal_l1",
            "w_s2a_hold_active_logp",
            "w_s2a_jump_f1",
            "w_s2a_hold_f1",
            "w_excess_logp",
            "w_kind_logp",
            "w_kind_cal_l1",
            "w_ens_jump_f1",
            "w_ens_hold_f1",
            "fast_jack_ms",
            "max_two_panel_trill_rate",
        ):
            raw_v = getattr(self, name)
            if isinstance(raw_v, (bool, np.bool_)) or not math.isfinite(float(raw_v)):
                raise ValueError(f"{name} must be a finite number, got {raw_v!r}")
        for opt_name in (
            "max_fast_single_jack_pct",
            "max_single_jack_450_pct",
            "max_diff_pitch_jack_rate",
            "min_jump_accent_lift",
            "min_motif_k4_lift",
        ):
            opt_v = getattr(self, opt_name)
            if opt_v is not None and (
                isinstance(opt_v, (bool, np.bool_)) or not math.isfinite(float(opt_v))
            ):
                raise ValueError(f"{opt_name} must be a finite number, got {opt_v!r}")
        if self.max_hold_fast_jacks is not None and (
            isinstance(self.max_hold_fast_jacks, (bool, np.bool_))
            or not isinstance(self.max_hold_fast_jacks, (int, np.integer))
            or int(self.max_hold_fast_jacks) < 0
        ):
            raise ValueError(
                f"max_hold_fast_jacks must be an int >= 0, got {self.max_hold_fast_jacks!r}"
            )
        if float(self.fast_jack_ms) <= 0.0:
            raise ValueError(f"fast_jack_ms must be > 0, got {self.fast_jack_ms}")
        for pct_name in ("max_fast_single_jack_pct", "max_single_jack_450_pct"):
            pct_v = getattr(self, pct_name)
            if pct_v is not None and not (0.0 <= float(pct_v) <= 100.0):
                raise ValueError(f"{pct_name} must be in [0, 100], got {pct_v}")
        if self.max_diff_pitch_jack_rate is not None and not (
            0.0 <= float(self.max_diff_pitch_jack_rate) <= 1.0
        ):
            raise ValueError(
                f"max_diff_pitch_jack_rate must be in [0, 1], got {self.max_diff_pitch_jack_rate}"
            )
        if not (0.0 <= float(self.max_two_panel_trill_rate) <= 1.0):
            raise ValueError(
                f"max_two_panel_trill_rate must be in [0, 1], got {self.max_two_panel_trill_rate}"
            )
        preset_validators.validate_learned_verifier_mode(self.learned_verifier_mode)
        preset_validators.validate_learned_verifier_blend(self.learned_verifier_blend)
        if (
            isinstance(self.uwo_lambda, (bool, np.bool_))
            or not math.isfinite(float(self.uwo_lambda))
            or float(self.uwo_lambda) < 0.0
        ):
            raise ValueError(
                f"uwo_lambda must be a finite number >= 0, got {self.uwo_lambda!r}"
            )
        return self


@dataclasses.dataclass(frozen=True)
class CandidateMusicalityScore:
    """Reference-free verifier score, guardrail verdict, and metrics for one candidate."""

    score: float
    guardrails_pass: bool
    n_guardrail_failures: int
    guardrail_failures: tuple[str, ...]
    metrics: musicality_metrics.ChartMusicalityMetrics
    n_violations: int
    fast_single_jack_pct: float
    max_same_panel_streak: int
    two_panel_trill_rate: float
    mean_step_logp: float | None = None
    logp_stats: sampling.CandidateLogpStats | None = None
    s2a_stats: Stage2ACandidateStats | None = None
    hold_fast_jacks: int = 0
    single_jack_450_pct: float = 0.0
    n_hands: int = 0
    sm_tick_collisions: int = 0


def _count_sm_tick_collisions(beats_arr: np.ndarray | None) -> int:
    """Count StepMania 192-tick/measure quantization collisions on finite beats."""
    if beats_arr is None or beats_arr.size < 2:
        return 0
    min_beat = float(np.min(beats_arr))
    shift_measures = (
        int(math.ceil(-min_beat / _BEATS_PER_MEASURE))
        if min_beat < -_ZERO_BEAT_TOL
        else 0
    )
    shifted_beats = beats_arr + _BEATS_PER_MEASURE * float(shift_measures)
    ticks = np.maximum(0, np.rint(shifted_beats * _SM_TICKS_PER_BEAT).astype(np.int64))
    return int(ticks.size - np.unique(ticks).size)


def _clip(val: float, bounds: tuple[float, float]) -> float:
    fval = float(val)
    if not math.isfinite(fval):
        return 0.0
    return max(bounds[0], min(bounds[1], fval))


def resolve_cached_musicality_audio(
    audio_path: str | pathlib.Path | None,
) -> musicality_audio.MusicalityAudioFeatures | None:
    """Resolve song-level musicality audio features using the active cache when set."""
    if not audio_path:
        return None
    cache = musicality_audio.get_active_musicality_audio_cache()
    disk_dir = musicality_audio.get_active_musicality_audio_cache_dir()

    def _extract() -> musicality_audio.MusicalityAudioFeatures | None:
        if disk_dir is not None:
            return musicality_audio.extract_audio_features_for_musicality(
                audio_path, cache_dir=disk_dir
            )
        return musicality_audio.extract_audio_features_for_musicality(audio_path)

    if cache is None:
        return _extract()
    key = str(pathlib.Path(audio_path).resolve())
    if key not in cache:
        cache[key] = _extract()
    return cache[key]


def score_candidate_musicality(
    arrow_codes: np.ndarray | collections.abc.Sequence[int],
    times_sec: np.ndarray | collections.abc.Sequence[float],
    *,
    beats: np.ndarray | collections.abc.Sequence[float] | None = None,
    audio_features: musicality_audio.MusicalityAudioFeatures | None = None,
    mean_step_logp: sampling.CandidateLogpStats | float | None = None,
    orig_onsets: np.ndarray | None = None,
    stage2a_posteriors: np.ndarray | None = None,
    config: MusicalityVerifierConfig | None = None,
) -> CandidateMusicalityScore:
    """Score one candidate arrow sequence with the reference-free musicality verifier."""
    cfg = (config if config is not None else MusicalityVerifierConfig()).validated()
    codes = np.asarray(arrow_codes, dtype=np.int64).reshape(-1)
    times = np.asarray(times_sec, dtype=np.float64).reshape(-1)
    if codes.size != times.size:
        raise ValueError(
            f"arrow_codes ({codes.size}) and times_sec ({times.size}) length mismatch"
        )
    beats_arr = (
        np.asarray(beats, dtype=np.float64).reshape(-1) if beats is not None else None
    )
    if beats_arr is not None and beats_arr.size != codes.size:
        raise ValueError(
            f"beats ({beats_arr.size}) and arrow_codes ({codes.size}) length mismatch"
        )
    raw_codes, raw_times = codes, times
    if codes.size > 0:
        finite_mask = np.isfinite(times)
        if beats_arr is not None:
            finite_mask &= np.isfinite(beats_arr)
        if not bool(np.all(finite_mask)):
            codes = codes[finite_mask]
            times = times[finite_mask]
            if beats_arr is not None:
                beats_arr = beats_arr[finite_mask]
        codes = np.clip(codes, 0, constants.N_ARROW_CLASSES - 1)
    if times.size > 1 and bool(np.any(np.diff(times) < 0.0)):
        order = np.argsort(times, kind="stable")
        codes = codes[order]
        times = times[order]
        if beats_arr is not None:
            beats_arr = beats_arr[order]

    erg = hold_state.compute_sequence_ergonomics(
        codes, musicality_metrics.delta_beats_prev(beats_arr)
    )
    n_viol = int(round(float(erg["n_violations"])))
    n_hands, _n_quads = hold_state.count_hand_steps(codes)
    sm_collisions = _count_sm_tick_collisions(beats_arr)
    fast_jack, hold_fast_jacks, single_jack_450 = _fast_single_jack_stats(
        raw_codes, raw_times, fast_jack_ms=cfg.fast_jack_ms
    )
    streak = musicality_metrics.max_same_panel_streak(codes)
    trill = flavor_metrics.two_panel_trill_rate(codes)
    spans = musicality_metrics.extract_hold_spans_from_codes(codes, times)
    mus = musicality_metrics.compute_chart_musicality_metrics(
        codes, times, beats=beats_arr, hold_spans=spans, audio_features=audio_features
    )

    failures: list[str] = []
    if cfg.require_zero_violations and n_viol > 0:
        failures.append(f"violations({n_viol})")
    if cfg.require_zero_hands and n_hands > 0:
        failures.append(f"hands({n_hands})")
    if (
        cfg.require_zero_sm_collisions
        or (
            cfg.learned_verifier_path is not None
            and float(cfg.learned_verifier_blend) > 0.0
        )
    ) and sm_collisions > 0:
        failures.append(f"sm_tick_collisions({sm_collisions})")
    if (
        cfg.max_fast_single_jack_pct is not None
        and fast_jack > cfg.max_fast_single_jack_pct
    ):
        failures.append(f"fast_jack({fast_jack:.2f}%)")
    if (
        cfg.max_hold_fast_jacks is not None
        and hold_fast_jacks > cfg.max_hold_fast_jacks
    ):
        failures.append(f"hold_fast_jack({hold_fast_jacks})")
    if (
        cfg.max_single_jack_450_pct is not None
        and single_jack_450 > cfg.max_single_jack_450_pct
    ):
        failures.append(f"single_jack_450({single_jack_450:.1f}%)")
    dp_rate = mus.diff_pitch_jack_rate
    if (
        cfg.max_diff_pitch_jack_rate is not None
        and dp_rate is None
        and audio_features is not None
    ):
        _, dp_rate, _ = musicality_audio.compute_pitch_repeat_jack_lift(
            codes,
            times,
            audio_features.chroma,
            sr=audio_features.sr,
            hop_length=audio_features.hop_length,
            min_pairs=2,
        )
    if (
        cfg.max_diff_pitch_jack_rate is not None
        and dp_rate is not None
        and math.isfinite(dp_rate)
        and dp_rate > cfg.max_diff_pitch_jack_rate
    ):
        failures.append(f"diff_pitch_jack({100.0 * dp_rate:.1f}%)")
    if streak > cfg.max_same_panel_streak:
        failures.append(f"streak({streak})")
    if trill > cfg.max_two_panel_trill_rate:
        failures.append(f"trill({100.0 * trill:.1f}%)")
    if (
        cfg.min_jump_accent_lift is not None
        and mus.jump_accent_lift is not None
        and math.isfinite(mus.jump_accent_lift)
        and mus.jump_accent_lift < cfg.min_jump_accent_lift
    ):
        failures.append(f"jump_accent({mus.jump_accent_lift:+.2f})")
    if (
        cfg.min_motif_k4_lift is not None
        and mus.motif_k4_lift is not None
        and math.isfinite(mus.motif_k4_lift)
        and mus.motif_k4_lift < cfg.min_motif_k4_lift
    ):
        failures.append(f"motif_lift({mus.motif_k4_lift:+.3f})")

    s2a_stats = compute_stage2a_candidate_stats(
        codes,
        times,
        orig_onsets=orig_onsets,
        stage2a_posteriors=stage2a_posteriors,
    )
    eff_logp: float | None = None
    lp_stats: sampling.CandidateLogpStats | None = None
    raw_lp: float | None = None
    if isinstance(mean_step_logp, sampling.CandidateLogpStats):
        lp_stats = mean_step_logp
        raw_lp = lp_stats.mean_step_logp
    elif mean_step_logp is not None:
        raw_lp = float(mean_step_logp)
    if raw_lp is not None:
        lp_f = float(raw_lp)
        if math.isfinite(lp_f):
            eff_logp = _clip(lp_f, _LOGP_CLIP)
        elif lp_f == -math.inf:
            eff_logp = _LOGP_CLIP[0]

    base_sc = CandidateMusicalityScore(
        score=0.0,
        guardrails_pass=(len(failures) == 0),
        n_guardrail_failures=len(failures),
        guardrail_failures=tuple(failures),
        metrics=mus,
        n_violations=n_viol,
        fast_single_jack_pct=fast_jack,
        max_same_panel_streak=streak,
        two_panel_trill_rate=trill,
        mean_step_logp=eff_logp,
        logp_stats=lp_stats,
        s2a_stats=s2a_stats,
        hold_fast_jacks=hold_fast_jacks,
        single_jack_450_pct=single_jack_450,
        n_hands=n_hands,
        sm_tick_collisions=sm_collisions,
    )
    total = sum(
        w * float(vals[0])
        for w, vals, _, _ in _group_feature_specs([base_sc], cfg)
        if w != 0.0 and vals[0] is not None and math.isfinite(float(vals[0]))
    )
    return dataclasses.replace(
        base_sc, score=float(total) if math.isfinite(total) else -math.inf
    )


def _is_finite_opt(val: float | None) -> bool:
    return val is not None and math.isfinite(float(val))


def _opt_clip(val: float | None, bounds: tuple[float, float]) -> float | None:
    if val is None:
        return None
    fval = float(val)
    if not math.isfinite(fval):
        return None
    return max(bounds[0], min(bounds[1], fval))


def _attr_spec(
    weight: float,
    items: collections.abc.Sequence[object | None],
    attr: str,
    bounds: tuple[float, float],
    *,
    clip: bool = True,
) -> tuple[float, list[float | None], float, float]:
    vals: list[float | None] = [
        None
        if item is None
        else (_opt_clip(getattr(item, attr), bounds) if clip else getattr(item, attr))
        for item in items
    ]
    return weight, vals, bounds[0], bounds[1]


def _group_feature_specs(
    scores: list[CandidateMusicalityScore],
    cfg: MusicalityVerifierConfig,
) -> list[tuple[float, list[float | None], float, float]]:
    """Return ``(weight, optional_values, lower_missing, upper_missing)`` per term."""
    s2 = [sc.s2a_stats for sc in scores]
    lp = [sc.logp_stats for sc in scores]
    ms = [sc.metrics for sc in scores]
    unit = (0.0, 1.0)
    return [
        (cfg.w_logp, [sc.mean_step_logp for sc in scores], *_LOGP_CLIP),
        _attr_spec(cfg.w_s2a_kind_logp, s2, "kind_logp", _LOGP_CLIP, clip=False),
        _attr_spec(cfg.w_s2a_kind_cal_l1, s2, "kind_cal_l1", unit),
        _attr_spec(
            cfg.w_s2a_hold_active_logp, s2, "hold_active_logp", _LOGP_CLIP, clip=False
        ),
        _attr_spec(cfg.w_s2a_jump_f1, s2, "soft_jump_f1", unit),
        _attr_spec(cfg.w_s2a_hold_f1, s2, "soft_hold_f1", unit),
        _attr_spec(cfg.w_hold_sustain, ms, "hold_sustain_db", _HOLD_SUSTAIN_CLIP),
        _attr_spec(cfg.w_pitch_lift, ms, "pitch_repeat_jack_lift", _PITCH_LIFT_CLIP),
        _attr_spec(cfg.w_staircase, ms, "generic_staircase_rate", unit),
        _attr_spec(cfg.w_wandering, ms, "wandering_tap_frac", unit),
        _attr_spec(cfg.w_flow_cost, ms, "viterbi_flow_cost", _FLOW_COST_CLIP),
        _attr_spec(cfg.w_excess_logp, lp, "mean_excess_logp", (-20.0, 20.0)),
        _attr_spec(cfg.w_kind_logp, lp, "mean_kind_logp", _LOGP_CLIP),
        _attr_spec(cfg.w_kind_cal_l1, lp, "kind_cal_l1", unit),
        _attr_spec(cfg.w_ens_jump_f1, lp, "soft_jump_f1", unit),
        _attr_spec(cfg.w_ens_hold_f1, lp, "soft_hold_f1", unit),
    ]


def _compute_linear_group_totals(
    scores: list[CandidateMusicalityScore],
    cfg: MusicalityVerifierConfig,
) -> np.ndarray:
    """Compute linear (optionally z-scored) verifier totals for a candidate group."""
    use_z = cfg.score_mode == "zscore" and len(scores) >= 2
    totals = np.zeros((len(scores),), dtype=np.float64)
    for weight, vals, lower_b, upper_b in _group_feature_specs(scores, cfg):
        if weight == 0.0:
            continue
        finite = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
        if not finite:
            continue
        impute = (
            min(lower_b, min(finite)) if weight >= 0.0 else max(upper_b, max(finite))
        )
        arr = np.asarray(
            [
                float(v) if (v is not None and math.isfinite(float(v))) else impute
                for v in vals
            ],
            dtype=np.float64,
        )
        if use_z:
            sd = float(np.std(arr))
            sd_floor = 1e-4 if (lower_b == 0.0 and upper_b == 1.0) else 1e-5
            if math.isfinite(sd) and sd >= sd_floor:
                totals += weight * np.clip(
                    (arr - float(np.mean(arr))) / sd, -cfg.z_clip, cfg.z_clip
                )
        else:
            totals += weight * arr
    return totals


def _zscore_group_scores(
    arr: np.ndarray,
    *,
    feasible_mask: np.ndarray | None = None,
    sd_floor: float = 1e-6,
) -> np.ndarray:
    """Standardize a 1D score array within a candidate group (overflow-safe).

    Computes ``(mean, std)`` over feasible finite candidates when at least two
    exist, falling back to all finite candidates otherwise. Scales values before
    squaring inside ``np.std`` to prevent ``float64`` overflow on extreme inputs.
    """
    vals = np.asarray(arr, dtype=np.float64)
    if vals.size < 2:
        return np.zeros_like(vals)
    finite_mask = np.isfinite(vals)
    if int(np.sum(finite_mask)) < 2:
        out = np.zeros_like(vals)
        out[~finite_mask] = vals[~finite_mask]
        return out
    stats_mask = finite_mask
    if feasible_mask is not None:
        feas_finite = finite_mask & np.asarray(feasible_mask, dtype=bool)
        if int(np.sum(feas_finite)) >= 2:
            stats_mask = feas_finite
    stats_vals = vals[stats_mask]
    scale = float(np.max(np.abs(stats_vals)))
    if not math.isfinite(scale) or scale == 0.0:
        out = np.zeros_like(vals)
        out[~finite_mask] = vals[~finite_mask]
        return out
    scaled_stats = stats_vals / scale
    mean_scaled = float(np.mean(scaled_stats))
    sd_scaled = float(np.std(scaled_stats))
    if not math.isfinite(sd_scaled) or (sd_scaled * scale) < sd_floor:
        out = np.zeros_like(vals)
        out[~finite_mask] = vals[~finite_mask]
        return out
    out = np.empty_like(vals)
    out[finite_mask] = ((vals[finite_mask] / scale) - mean_scaled) / sd_scaled
    out[~finite_mask] = vals[~finite_mask]
    return out


def _score_candidate_group(
    scores: list[CandidateMusicalityScore],
    cfg: MusicalityVerifierConfig,
    *,
    learned_verifier: bt_verifier.BTVerifierEnsemble | None = None,
) -> list[CandidateMusicalityScore]:
    """Score a candidate group with linear, BT UWO/WCO, or z-scored convex blend."""
    alpha = float(cfg.learned_verifier_blend)
    if learned_verifier is not None and alpha > 0.0:
        feat_rows = [bt_verifier.extract_candidate_feature_dict(sc) for sc in scores]
        bt_totals = learned_verifier.score_feature_dicts(
            feat_rows,
            uncertainty_mode=cfg.learned_verifier_mode,
            uwo_lambda=cfg.uwo_lambda,
        )
        if alpha == 1.0:
            totals = bt_totals
        else:
            linear_totals = _compute_linear_group_totals(scores, cfg)
            feasible_mask = np.asarray(
                [sc.guardrails_pass for sc in scores], dtype=bool
            )
            totals = (1.0 - alpha) * _zscore_group_scores(
                linear_totals, feasible_mask=feasible_mask
            ) + alpha * _zscore_group_scores(bt_totals, feasible_mask=feasible_mask)
    else:
        totals = _compute_linear_group_totals(scores, cfg)

    missing_checks = (
        (
            cfg.min_jump_accent_lift is not None,
            "jump_accent_lift",
            "jump_accent(missing)",
        ),
        (cfg.min_motif_k4_lift is not None, "motif_k4_lift", "motif_lift(missing)"),
    )
    active_missing = [
        (attr, tag)
        for enabled, attr, tag in missing_checks
        if enabled and any(_is_finite_opt(getattr(sc.metrics, attr)) for sc in scores)
    ]
    out: list[CandidateMusicalityScore] = []
    for idx, sc in enumerate(scores):
        extra_fails = [
            tag
            for attr, tag in active_missing
            if not _is_finite_opt(getattr(sc.metrics, attr))
        ]
        new_fails = (*sc.guardrail_failures, *extra_fails)
        new_score = float(totals[idx])
        out.append(
            dataclasses.replace(
                sc,
                score=new_score if math.isfinite(new_score) else -math.inf,
                guardrails_pass=(len(new_fails) == 0),
                n_guardrail_failures=len(new_fails),
                guardrail_failures=new_fails,
            )
        )
    return out


def select_best_musicality_candidate(
    candidates: collections.abc.Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    beats_per_candidate: collections.abc.Sequence[np.ndarray | None] | None = None,
    audio_features: musicality_audio.MusicalityAudioFeatures | None = None,
    mean_step_logps: (
        collections.abc.Sequence[sampling.CandidateLogpStats | float | None] | None
    ) = None,
    orig_onsets: np.ndarray | None = None,
    stage2a_posteriors: np.ndarray | None = None,
    config: MusicalityVerifierConfig | None = None,
    learned_verifier: bt_verifier.BTVerifierEnsemble | None = None,
) -> tuple[int, list[CandidateMusicalityScore]]:
    """Rank ``N`` decoded ``(times_sec, arrow_codes)`` candidates and pick the winner."""
    n_cands = len(candidates)
    if n_cands == 0:
        raise ValueError("candidates must be non-empty")
    if beats_per_candidate is not None and len(beats_per_candidate) != n_cands:
        raise ValueError(
            f"beats_per_candidate ({len(beats_per_candidate)}) must match candidates ({n_cands})"
        )
    if mean_step_logps is not None and len(mean_step_logps) != n_cands:
        raise ValueError(
            f"mean_step_logps ({len(mean_step_logps)}) must match candidates ({n_cands})"
        )
    cfg = (config if config is not None else MusicalityVerifierConfig()).validated()
    bt_enabled = float(cfg.learned_verifier_blend) > 0.0
    active_bt = learned_verifier if bt_enabled else None
    if active_bt is None and bt_enabled and cfg.learned_verifier_path is not None:
        active_bt, _ = bt_verifier.load_bt_verifier_cached(cfg.learned_verifier_path)
    eff_cfg = (
        dataclasses.replace(
            cfg,
            require_zero_violations=True,
            require_zero_hands=True,
            require_zero_sm_collisions=True,
        )
        if active_bt is not None
        else cfg
    )
    raw_scores = [
        score_candidate_musicality(
            cand_codes,
            cand_times,
            beats=(
                beats_per_candidate[idx] if beats_per_candidate is not None else None
            ),
            audio_features=audio_features,
            mean_step_logp=(
                mean_step_logps[idx] if mean_step_logps is not None else None
            ),
            orig_onsets=orig_onsets,
            stage2a_posteriors=stage2a_posteriors,
            config=eff_cfg,
        )
        for idx, (cand_times, cand_codes) in enumerate(candidates)
    ]
    scores = _score_candidate_group(raw_scores, eff_cfg, learned_verifier=active_bt)

    def _rank_key(idx: int) -> tuple[float | int, ...]:
        sc = scores[idx]
        base = (
            1 if sc.guardrails_pass else 0,
            -sc.n_guardrail_failures,
            sc.score if math.isfinite(sc.score) else -math.inf,
            -idx,
        )
        if active_bt is not None:
            hard_total = sc.n_violations + sc.n_hands + sc.sm_tick_collisions
            return (1 if hard_total == 0 else 0, -hard_total, *base)
        return base

    best_idx = max(range(n_cands), key=_rank_key)
    return best_idx, scores
