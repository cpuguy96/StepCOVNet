"""Reference-free Stage-B Best-of-N musicality verifier and candidate selector.

Combines hard legality guardrails (``n_violations == 0``, ``streak <= 6``,
``trill <= 0.20``) with a Klein-4 invariant within-chart clipped Z-scored
reward over Stage-2 log-prob, bidirectional Stage-2A coherence + Bayes-optimal
``soft_jump_f1``/``soft_hold_f1``, and reference-free musicality
(``hold_sustain_db``, ``pitch_repeat_jack_lift``, ``-generic_staircase_rate``).
"""

from __future__ import annotations

import collections.abc
import dataclasses
import math
import pathlib

import numpy as np

from stepcovnet.musicality import (
    audio as musicality_audio,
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

_IS_ACTIVE_ROW_LUT: np.ndarray = np.asarray(
    [bool(np.any((row == 1) | (row == 2))) for row in constants.ARROW_TO_DIGITS],
    dtype=np.bool_,
)
_IS_ACTIVE_ROW_LUT.setflags(write=False)

_SINGLE_PANEL_LUT: np.ndarray = np.asarray(
    [
        int(np.flatnonzero((row == 1) | (row == 2))[0])
        if int(np.sum((row == 1) | (row == 2))) == 1
        else -1
        for row in constants.ARROW_TO_DIGITS
    ],
    dtype=np.int32,
)
_SINGLE_PANEL_LUT.setflags(write=False)

_HOLD_SUSTAIN_CLIP: tuple[float, float] = (-1.5, 1.5)
_PITCH_LIFT_CLIP: tuple[float, float] = (-0.06, 0.06)
_FLOW_COST_CLIP: tuple[float, float] = (0.0, 1.0)
_LOGP_CLIP: tuple[float, float] = (-20.0, 0.0)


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
    max_fast_single_jack_pct: float | None = None
    fast_jack_ms: float = 180.0
    max_same_panel_streak: int = 6
    max_two_panel_trill_rate: float = 0.20
    min_jump_accent_lift: float | None = None
    min_motif_k4_lift: float | None = None

    def validated(self) -> MusicalityVerifierConfig:
        """Validate parameter ranges, types, and finiteness, returning ``self``."""
        for int_name in ("best_of_n", "seed_stride", "max_same_panel_streak"):
            raw_i = getattr(self, int_name)
            if isinstance(raw_i, bool) or not isinstance(raw_i, int) or raw_i < 1:
                raise ValueError(f"{int_name} must be an integer >= 1, got {raw_i!r}")
        if self.score_mode not in VALID_SCORE_MODES:
            raise ValueError(
                f"score_mode must be one of {VALID_SCORE_MODES}, got {self.score_mode!r}"
            )
        if (
            isinstance(self.z_clip, bool)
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
            if isinstance(raw_v, bool) or not math.isfinite(float(raw_v)):
                raise ValueError(f"{name} must be a finite number, got {raw_v!r}")
        for opt_name in (
            "max_fast_single_jack_pct",
            "min_jump_accent_lift",
            "min_motif_k4_lift",
        ):
            opt_v = getattr(self, opt_name)
            if opt_v is not None and (
                isinstance(opt_v, bool) or not math.isfinite(float(opt_v))
            ):
                raise ValueError(f"{opt_name} must be a finite number, got {opt_v!r}")
        if float(self.fast_jack_ms) <= 0.0:
            raise ValueError(f"fast_jack_ms must be > 0, got {self.fast_jack_ms}")
        if (
            self.max_fast_single_jack_pct is not None
            and float(self.max_fast_single_jack_pct) < 0.0
        ):
            raise ValueError(
                f"max_fast_single_jack_pct must be >= 0, got {self.max_fast_single_jack_pct}"
            )
        if not (0.0 <= float(self.max_two_panel_trill_rate) <= 1.0):
            raise ValueError(
                f"max_two_panel_trill_rate must be in [0, 1], got {self.max_two_panel_trill_rate}"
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


def _fast_single_jack_pct(
    codes: np.ndarray, times: np.ndarray, *, fast_jack_ms: float
) -> float:
    """Compute percentage of active rows forming rapid same-panel single-tap jacks."""
    mask = _IS_ACTIVE_ROW_LUT[codes] & np.isfinite(times)
    if int(np.sum(mask)) < 2:
        return 0.0
    act_codes = codes[mask]
    act_times = times[mask]
    fast_sec = float(fast_jack_ms) / 1000.0
    jacks = 0
    prev_p = int(_SINGLE_PANEL_LUT[int(act_codes[0])])
    prev_t = float(act_times[0])
    for idx in range(1, act_codes.size):
        cur_p = int(_SINGLE_PANEL_LUT[int(act_codes[idx])])
        cur_t = float(act_times[idx])
        if cur_p >= 0 and prev_p == cur_p and (cur_t - prev_t) < fast_sec:
            jacks += 1
        prev_p = cur_p
        prev_t = cur_t
    return 100.0 * float(jacks) / float(act_codes.size)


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
    fast_jack = _fast_single_jack_pct(codes, times, fast_jack_ms=cfg.fast_jack_ms)
    streak = musicality_metrics.max_same_panel_streak(codes)
    trill = flavor_metrics.two_panel_trill_rate(codes)
    spans = musicality_metrics.extract_hold_spans_from_codes(codes, times)
    mus = musicality_metrics.compute_chart_musicality_metrics(
        codes, times, beats=beats_arr, hold_spans=spans, audio_features=audio_features
    )

    failures: list[str] = []
    if cfg.require_zero_violations and n_viol > 0:
        failures.append(f"violations({n_viol})")
    if (
        cfg.max_fast_single_jack_pct is not None
        and fast_jack > cfg.max_fast_single_jack_pct
    ):
        failures.append(f"fast_jack({fast_jack:.2f}%)")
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
    )
    total = sum(
        w * float(vals[0])
        for w, vals, _, _ in _group_feature_specs([base_sc], cfg)
        if w != 0.0 and vals[0] is not None and math.isfinite(float(vals[0]))
    )
    return dataclasses.replace(
        base_sc, score=float(total) if math.isfinite(total) else -math.inf
    )


def _opt_clip(val: float | None, bounds: tuple[float, float]) -> float | None:
    if val is None or not math.isfinite(float(val)):
        return None
    return max(bounds[0], min(bounds[1], float(val)))


def _group_feature_specs(
    scores: list[CandidateMusicalityScore],
    cfg: MusicalityVerifierConfig,
) -> list[tuple[float, list[float | None], float, float]]:
    """Return ``(weight, optional_values, lower_missing, upper_missing)`` per term."""
    s2 = [sc.s2a_stats for sc in scores]
    lp = [sc.logp_stats for sc in scores]
    ms = [sc.metrics for sc in scores]
    return [
        (cfg.w_logp, [sc.mean_step_logp for sc in scores], _LOGP_CLIP[0], 0.0),
        (
            cfg.w_s2a_kind_logp,
            [x.kind_logp if x else None for x in s2],
            _LOGP_CLIP[0],
            0.0,
        ),
        (
            cfg.w_s2a_kind_cal_l1,
            [_opt_clip(x.kind_cal_l1, (0.0, 1.0)) if x else None for x in s2],
            0.0,
            1.0,
        ),
        (
            cfg.w_s2a_hold_active_logp,
            [x.hold_active_logp if x else None for x in s2],
            _LOGP_CLIP[0],
            0.0,
        ),
        (
            cfg.w_s2a_jump_f1,
            [_opt_clip(x.soft_jump_f1, (0.0, 1.0)) if x else None for x in s2],
            0.0,
            1.0,
        ),
        (
            cfg.w_s2a_hold_f1,
            [_opt_clip(x.soft_hold_f1, (0.0, 1.0)) if x else None for x in s2],
            0.0,
            1.0,
        ),
        (
            cfg.w_hold_sustain,
            [_opt_clip(m.hold_sustain_db, _HOLD_SUSTAIN_CLIP) for m in ms],
            *_HOLD_SUSTAIN_CLIP,
        ),
        (
            cfg.w_pitch_lift,
            [_opt_clip(m.pitch_repeat_jack_lift, _PITCH_LIFT_CLIP) for m in ms],
            *_PITCH_LIFT_CLIP,
        ),
        (
            cfg.w_staircase,
            [_opt_clip(m.generic_staircase_rate, (0.0, 1.0)) for m in ms],
            0.0,
            1.0,
        ),
        (
            cfg.w_wandering,
            [_opt_clip(m.wandering_tap_frac, (0.0, 1.0)) for m in ms],
            0.0,
            1.0,
        ),
        (
            cfg.w_flow_cost,
            [_opt_clip(m.viterbi_flow_cost, _FLOW_COST_CLIP) for m in ms],
            0.0,
            1.0,
        ),
        (
            cfg.w_excess_logp,
            [_opt_clip(x.mean_excess_logp, (-20.0, 20.0)) if x else None for x in lp],
            -20.0,
            20.0,
        ),
        (
            cfg.w_kind_logp,
            [_opt_clip(x.mean_kind_logp, _LOGP_CLIP) if x else None for x in lp],
            _LOGP_CLIP[0],
            0.0,
        ),
        (
            cfg.w_kind_cal_l1,
            [_opt_clip(x.kind_cal_l1, (0.0, 1.0)) if x else None for x in lp],
            0.0,
            1.0,
        ),
        (
            cfg.w_ens_jump_f1,
            [_opt_clip(x.soft_jump_f1, (0.0, 1.0)) if x else None for x in lp],
            0.0,
            1.0,
        ),
        (
            cfg.w_ens_hold_f1,
            [_opt_clip(x.soft_hold_f1, (0.0, 1.0)) if x else None for x in lp],
            0.0,
            1.0,
        ),
    ]


def _score_candidate_group(
    scores: list[CandidateMusicalityScore],
    cfg: MusicalityVerifierConfig,
) -> list[CandidateMusicalityScore]:
    """Score a candidate group with anti-gaming missing imputation (zscore or raw)."""
    n_c = len(scores)
    use_z = cfg.score_mode == "zscore" and n_c >= 2
    totals = np.zeros((n_c,), dtype=np.float64)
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

    any_jump_accent = cfg.min_jump_accent_lift is not None and any(
        sc.metrics.jump_accent_lift is not None
        and math.isfinite(sc.metrics.jump_accent_lift)
        for sc in scores
    )
    any_motif_lift = cfg.min_motif_k4_lift is not None and any(
        sc.metrics.motif_k4_lift is not None and math.isfinite(sc.metrics.motif_k4_lift)
        for sc in scores
    )
    out: list[CandidateMusicalityScore] = []
    for idx, sc in enumerate(scores):
        extra_fails: list[str] = []
        if any_jump_accent and (
            sc.metrics.jump_accent_lift is None
            or not math.isfinite(sc.metrics.jump_accent_lift)
        ):
            extra_fails.append("jump_accent(missing)")
        if any_motif_lift and (
            sc.metrics.motif_k4_lift is None
            or not math.isfinite(sc.metrics.motif_k4_lift)
        ):
            extra_fails.append("motif_lift(missing)")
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
            config=cfg,
        )
        for idx, (cand_times, cand_codes) in enumerate(candidates)
    ]
    scores = _score_candidate_group(raw_scores, cfg)
    best_idx = max(
        range(n_cands),
        key=lambda idx: (
            1 if scores[idx].guardrails_pass else 0,
            -scores[idx].n_guardrail_failures,
            scores[idx].score if math.isfinite(scores[idx].score) else -math.inf,
            -idx,
        ),
    )
    return best_idx, scores
