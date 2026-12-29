"""Batched Stage-B Best-of-N musicality reranking over Stage-2 pack decoding."""

from __future__ import annotations

import collections.abc
import contextlib
import contextvars
import dataclasses
import math
import pathlib
from typing import Any

import numpy as np

from stepcovnet import beat_tracking
from stepcovnet.generator import pack_decode
from stepcovnet.musicality import bt_verifier
from stepcovnet.musicality import verifier as musicality_verifier
from stepcovnet.stage2.evaluation import sampling

__all__ = [
    "BestOfNChartDiagnostic",
    "best_of_n_diagnostics_scope",
    "decode_pack_with_best_of_n",
    "get_active_best_of_n_diagnostics",
    "summarize_best_of_n_diagnostics",
]


@dataclasses.dataclass(frozen=True)
class BestOfNChartDiagnostic:
    """Candidate-spread and selection telemetry for one Best-of-N reranked chart."""

    n_candidates: int
    winner_idx: int
    guardrails_pass_count: int
    baseline_score: float
    winner_score: float
    score_spread: float
    delta_wandering: float
    delta_staircase: float
    delta_flow_cost: float
    delta_hold_sustain_db: float | None
    delta_pitch_lift: float | None
    spread_wandering: float
    spread_flow_cost: float
    spread_hold_sustain_db: float | None
    spread_pitch_lift: float | None


_ACTIVE_DIAGNOSTICS: contextvars.ContextVar[list[BestOfNChartDiagnostic] | None] = (
    contextvars.ContextVar("_ACTIVE_BEST_OF_N_DIAGNOSTICS", default=None)
)


def get_active_best_of_n_diagnostics() -> list[BestOfNChartDiagnostic] | None:
    """Return the active Best-of-N diagnostics collector list, or ``None``."""
    return _ACTIVE_DIAGNOSTICS.get()


@contextlib.contextmanager
def best_of_n_diagnostics_scope() -> collections.abc.Iterator[
    list[BestOfNChartDiagnostic]
]:
    """Bind a per-scope list collecting :class:`BestOfNChartDiagnostic` entries."""
    buf: list[BestOfNChartDiagnostic] = []
    token = _ACTIVE_DIAGNOSTICS.set(buf)
    try:
        yield buf
    finally:
        _ACTIVE_DIAGNOSTICS.reset(token)


def _opt_diff(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    fa, fb = float(a), float(b)
    return float(fa - fb) if (math.isfinite(fa) and math.isfinite(fb)) else None


def _opt_spread(values: collections.abc.Sequence[float | None]) -> float | None:
    finite = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(max(finite) - min(finite)) if len(finite) >= 2 else None


def _finite_spread(values: collections.abc.Sequence[float]) -> float:
    finite = [float(v) for v in values if math.isfinite(float(v))]
    return float(max(finite) - min(finite)) if len(finite) >= 2 else 0.0


def _beats_for_times(
    times_sec: np.ndarray, grid: beat_tracking.BeatGrid | None, bpm: int
) -> np.ndarray | None:
    if times_sec.size == 0:
        return np.zeros((0,), dtype=np.float64)
    if grid is not None:
        return np.asarray(grid.times_to_beats(times_sec), dtype=np.float64)
    if bpm > 0:
        return np.asarray(times_sec, dtype=np.float64) * (float(bpm) / 60.0)
    return None


def _expand_optional_seq(
    seq: collections.abc.Sequence[Any] | None,
    active_indices: list[int],
    n_cands: int,
) -> list[Any] | None:
    if seq is None:
        return None
    out: list[Any] = []
    for idx in active_indices:
        val = seq[idx]
        out.extend([val] * n_cands)
    return out


def decode_pack_with_best_of_n(
    chart_specs: collections.abc.Sequence[tuple[np.ndarray, str, int, float]],
    *,
    verifier_config: musicality_verifier.MusicalityVerifierConfig | None = None,
    learned_verifier: bt_verifier.BTVerifierEnsemble | None = None,
    **pack_decode_kwargs: Any,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Decode a pack via batched Stage-2 Best-of-N musicality reranking.

    When ``best_of_n <= 1`` or ``selection_greedy=True``, delegates directly to
    :func:`stepcovnet.generator.decode_pack_arrows_for_onsets` with zero
    overhead and bit-identical baseline behavior.

    Args:
        chart_specs: Sequence of ``(onsets, difficulty, meter, target_density)``.
        verifier_config: Optional :class:`MusicalityVerifierConfig`.
        learned_verifier: Optional preloaded :class:`BTVerifierEnsemble` passed
            through to avoid reloading from disk per chart.
        **pack_decode_kwargs: Keyword arguments forwarded to
            :func:`stepcovnet.generator.decode_pack_arrows_for_onsets`.

    Returns:
        List of winning ``(times_sec, arrow_codes)`` pairs aligned with
        ``chart_specs``.
    """
    cfg = (
        verifier_config
        if verifier_config is not None
        else musicality_verifier.MusicalityVerifierConfig()
    ).validated()
    n_charts = len(chart_specs)
    _opt_seq_keys = (
        "beat_grids",
        "audio_paths",
        "preloaded_audios",
        "s1_hold_start_probs",
        "s1_hold_end_probs",
        "s1_jump_probs",
        "s1_slot_probs",
        "stage2a_posteriors",
        "stems48_44k_list",
        "disallow_sibling_stems48_list",
        "per_chart_decoding",
    )
    for seq_key in _opt_seq_keys:
        seq_val = pack_decode_kwargs.get(seq_key)
        if seq_val is not None and len(seq_val) != n_charts:
            raise ValueError(
                f"{seq_key} length ({len(seq_val)}) must match chart_specs ({n_charts})"
            )
    raw_seeds = pack_decode_kwargs.get("seeds")
    if raw_seeds is not None and len(raw_seeds) != n_charts:
        raise ValueError(
            f"seeds length ({len(raw_seeds)}) must match chart_specs ({n_charts})"
        )
    top_greedy = bool(pack_decode_kwargs.get("selection_greedy", False))
    per_chart_dec = pack_decode_kwargs.get("per_chart_decoding")
    all_greedy = (
        all(bool((rd or {}).get("greedy", top_greedy)) for rd in per_chart_dec)
        if per_chart_dec is not None
        else top_greedy
    )
    if cfg.best_of_n <= 1 or all_greedy:
        return pack_decode.decode_pack_arrows_for_onsets(
            chart_specs, **pack_decode_kwargs
        )

    outer_logp = sampling.get_active_pack_logp_collector()
    if outer_logp is not None:
        outer_logp.clear()
        outer_logp.extend([None] * n_charts)

    results: list[tuple[np.ndarray, np.ndarray]] = [
        (np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=np.int64))
        for _ in range(n_charts)
    ]
    active_indices = [
        idx for idx, spec in enumerate(chart_specs) if np.asarray(spec[0]).size > 0
    ]
    if not active_indices:
        return results

    n_cands = int(cfg.best_of_n)
    stride = int(cfg.seed_stride)
    base_seed = int(pack_decode_kwargs.get("seed", 42))
    base_seeds = [
        int(raw_seeds[i]) if raw_seeds is not None else (base_seed + i)
        for i in range(n_charts)
    ]

    # Sort active charts ascending by step count so chunked GPU decoding hits
    # length-homogeneous CUDA Graph buckets monotonically without evictions.
    sorted_active = sorted(
        active_indices,
        key=lambda idx: (int(np.asarray(chart_specs[idx][0]).size), idx),
    )
    pos_by_orig = {orig_idx: pos for pos, orig_idx in enumerate(sorted_active)}

    exp_specs: list[tuple[np.ndarray, str, int, float]] = []
    exp_seeds: list[int] = []
    for orig_idx in sorted_active:
        spec = chart_specs[orig_idx]
        s0 = base_seeds[orig_idx]
        for k in range(n_cands):
            exp_specs.append(spec)
            exp_seeds.append(s0 + k * stride)

    exp_kwargs = dict(pack_decode_kwargs)
    exp_kwargs["seeds"] = exp_seeds
    for seq_key in _opt_seq_keys:
        if seq_key in exp_kwargs and exp_kwargs[seq_key] is not None:
            exp_kwargs[seq_key] = _expand_optional_seq(
                exp_kwargs[seq_key], sorted_active, n_cands
            )

    with sampling.pack_logp_collector_scope() as exp_logps:
        exp_decoded = pack_decode.decode_pack_arrows_for_onsets(exp_specs, **exp_kwargs)

    beat_grids = pack_decode_kwargs.get("beat_grids")
    default_grid = pack_decode_kwargs.get("beat_grid")
    default_bpm = int(pack_decode_kwargs.get("bpm", 120))
    audio_paths = pack_decode_kwargs.get("audio_paths")
    default_audio = pack_decode_kwargs.get("audio_path")
    raw_s2a = pack_decode_kwargs.get("stage2a_posteriors")
    diag_buf = get_active_best_of_n_diagnostics()
    local_audio_cache: dict[str, Any] = {}
    bt_enabled = float(cfg.learned_verifier_blend) > 0.0
    active_bt = learned_verifier if bt_enabled else None
    if active_bt is None and bt_enabled and cfg.learned_verifier_path is not None:
        active_bt, _ = bt_verifier.load_bt_verifier_cached(cfg.learned_verifier_path)

    for orig_idx in active_indices:
        pos = pos_by_orig[orig_idx]
        lo = pos * n_cands
        hi = lo + n_cands
        cands = exp_decoded[lo:hi]
        cand_logps: list[sampling.CandidateLogpStats | None] | None = (
            exp_logps[lo:hi] if len(exp_logps) == len(exp_decoded) else None
        )
        grid = beat_grids[orig_idx] if beat_grids is not None else default_grid
        aud_path = audio_paths[orig_idx] if audio_paths is not None else default_audio
        aud_key = str(pathlib.Path(aud_path).resolve()) if aud_path else ""
        if aud_key and aud_key not in local_audio_cache:
            local_audio_cache[aud_key] = (
                musicality_verifier.resolve_cached_musicality_audio(aud_path)
            )
        aud_feats = local_audio_cache.get(aud_key)
        cand_beats = [
            _beats_for_times(c_times, grid, default_bpm) for c_times, _ in cands
        ]
        # Pass raw (possibly unsorted) orig_onsets jointly with raw_s2a so
        # compute_stage2a_candidate_stats permutes both with the same mergesort order.
        orig_onsets = np.asarray(chart_specs[orig_idx][0], dtype=np.float64).reshape(-1)
        s2a_post = raw_s2a[orig_idx] if raw_s2a is not None else None
        win_idx, scores = musicality_verifier.select_best_musicality_candidate(
            cands,
            beats_per_candidate=cand_beats,
            audio_features=aud_feats,
            mean_step_logps=cand_logps,
            orig_onsets=orig_onsets,
            stage2a_posteriors=s2a_post,
            config=cfg,
            learned_verifier=active_bt,
        )
        results[orig_idx] = cands[win_idx]
        if outer_logp is not None and cand_logps is not None:
            outer_logp[orig_idx] = cand_logps[win_idx]
        if diag_buf is not None:
            s0_sc = scores[0]
            sw_sc = scores[win_idx]
            all_scores = [sc.score for sc in scores]
            diag_buf.append(
                BestOfNChartDiagnostic(
                    n_candidates=n_cands,
                    winner_idx=win_idx,
                    guardrails_pass_count=sum(1 for sc in scores if sc.guardrails_pass),
                    baseline_score=s0_sc.score,
                    winner_score=sw_sc.score,
                    score_spread=_finite_spread(all_scores),
                    delta_wandering=float(
                        _opt_diff(
                            sw_sc.metrics.wandering_tap_frac,
                            s0_sc.metrics.wandering_tap_frac,
                        )
                        or 0.0
                    ),
                    delta_staircase=float(
                        _opt_diff(
                            sw_sc.metrics.generic_staircase_rate,
                            s0_sc.metrics.generic_staircase_rate,
                        )
                        or 0.0
                    ),
                    delta_flow_cost=float(
                        _opt_diff(
                            sw_sc.metrics.viterbi_flow_cost,
                            s0_sc.metrics.viterbi_flow_cost,
                        )
                        or 0.0
                    ),
                    delta_hold_sustain_db=_opt_diff(
                        sw_sc.metrics.hold_sustain_db, s0_sc.metrics.hold_sustain_db
                    ),
                    delta_pitch_lift=_opt_diff(
                        sw_sc.metrics.pitch_repeat_jack_lift,
                        s0_sc.metrics.pitch_repeat_jack_lift,
                    ),
                    spread_wandering=_finite_spread(
                        [sc.metrics.wandering_tap_frac for sc in scores]
                    ),
                    spread_flow_cost=_finite_spread(
                        [sc.metrics.viterbi_flow_cost for sc in scores]
                    ),
                    spread_hold_sustain_db=_opt_spread(
                        [sc.metrics.hold_sustain_db for sc in scores]
                    ),
                    spread_pitch_lift=_opt_spread(
                        [sc.metrics.pitch_repeat_jack_lift for sc in scores]
                    ),
                )
            )
    return results


def summarize_best_of_n_diagnostics(
    diagnostics: collections.abc.Sequence[BestOfNChartDiagnostic],
) -> dict[str, float | int | None]:
    """Aggregate candidate-spread and winner-lift diagnostics across charts."""
    if not diagnostics:
        return {"n_charts": 0}

    def _mean_opt(vals: list[float | None]) -> float | None:
        clean = [float(v) for v in vals if v is not None and np.isfinite(v)]
        return float(np.mean(clean)) if clean else None

    return {
        "n_charts": len(diagnostics),
        "n_candidates": int(diagnostics[0].n_candidates),
        "pct_changed_from_baseline": 100.0
        * float(np.mean([1.0 if d.winner_idx != 0 else 0.0 for d in diagnostics])),
        "mean_guardrails_pass_frac": float(
            np.mean([d.guardrails_pass_count / d.n_candidates for d in diagnostics])
        ),
        "mean_score_gain": float(
            np.mean([d.winner_score - d.baseline_score for d in diagnostics])
        ),
        "mean_score_spread": float(np.mean([d.score_spread for d in diagnostics])),
        "mean_delta_wandering": float(
            np.mean([d.delta_wandering for d in diagnostics])
        ),
        "mean_delta_staircase": float(
            np.mean([d.delta_staircase for d in diagnostics])
        ),
        "mean_delta_flow_cost": float(
            np.mean([d.delta_flow_cost for d in diagnostics])
        ),
        "mean_delta_hold_sustain_db": _mean_opt(
            [d.delta_hold_sustain_db for d in diagnostics]
        ),
        "mean_delta_pitch_lift": _mean_opt([d.delta_pitch_lift for d in diagnostics]),
        "mean_spread_wandering": float(
            np.mean([d.spread_wandering for d in diagnostics])
        ),
        "mean_spread_flow_cost": float(
            np.mean([d.spread_flow_cost for d in diagnostics])
        ),
        "mean_spread_hold_sustain_db": _mean_opt(
            [d.spread_hold_sustain_db for d in diagnostics]
        ),
        "mean_spread_pitch_lift": _mean_opt([d.spread_pitch_lift for d in diagnostics]),
    }
