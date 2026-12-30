"""Best-of-N musicality reranking helpers for Stage-2 decoding sweeps."""

from __future__ import annotations

import collections.abc
import math
import pathlib
from typing import Any

import numpy as np

from stepcovnet import beat_tracking, generator
from stepcovnet.e2e_eval import types
from stepcovnet.generator import best_of_n_rerank as musicality_rerank
from stepcovnet.musicality import bt_verifier
from stepcovnet.musicality import verifier as musicality_verifier
from stepcovnet.stage2.evaluation import sampling

_OPTIONAL_SEQ_KEYS: tuple[str, ...] = (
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


def effective_best_of_n(cfg: types.E2eDecodingConfig) -> int:
    """Return effective Stage-2 Best-of-N rollout count for a decoding config.

    Args:
        cfg: Candidate :class:`E2eDecodingConfig`.

    Returns:
        ``1`` when greedy decoding is enabled, otherwise ``max(1, selection_best_of_n)``.
    """
    return 1 if cfg.selection_greedy else max(1, int(cfg.selection_best_of_n))


def resolve_best_of_n_verifier(
    cfg: types.E2eDecodingConfig,
) -> tuple[
    musicality_verifier.MusicalityVerifierConfig,
    bt_verifier.BTVerifierEnsemble | None,
]:
    """Build ``MusicalityVerifierConfig`` and preload cached BT ensemble once.

    Args:
        cfg: Decoding config supplying Best-of-N and learned verifier settings.

    Returns:
        Tuple of validated :class:`MusicalityVerifierConfig` and optional
        cached :class:`BTVerifierEnsemble` (``None`` when unused).
    """
    verifier_kw: dict[str, Any] = {
        "best_of_n": int(cfg.selection_best_of_n),
        "learned_verifier_path": cfg.selection_learned_verifier_path,
        "learned_verifier_mode": cfg.selection_learned_verifier_mode,
        "learned_verifier_blend": float(cfg.selection_learned_verifier_blend),
    }
    if cfg.selection_best_of_n_logp_weight is not None:
        verifier_kw["w_logp"] = float(cfg.selection_best_of_n_logp_weight)
    verifier_cfg = musicality_verifier.MusicalityVerifierConfig(
        **verifier_kw
    ).validated()
    active_bt: bt_verifier.BTVerifierEnsemble | None = None
    if (
        verifier_cfg.best_of_n > 1
        and not cfg.selection_greedy
        and float(verifier_cfg.learned_verifier_blend) > 0.0
        and verifier_cfg.learned_verifier_path is not None
    ):
        active_bt, _ = bt_verifier.load_bt_verifier_cached(
            verifier_cfg.learned_verifier_path
        )
    return verifier_cfg, active_bt


def _opt_diff(a: float | None, b: float | None) -> float | None:
    """Return finite ``a - b`` or ``None`` if either operand is missing/non-finite."""
    if a is None or b is None:
        return None
    fa, fb = float(a), float(b)
    return float(fa - fb) if (math.isfinite(fa) and math.isfinite(fb)) else None


def _opt_spread(values: collections.abc.Sequence[float | None]) -> float | None:
    """Return finite range over optional floats, or ``None`` with < 2 finite values."""
    finite = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(max(finite) - min(finite)) if len(finite) >= 2 else None


def _finite_spread(values: collections.abc.Sequence[float]) -> float:
    """Return finite range over floats, or ``0.0`` with < 2 finite values."""
    finite = [float(v) for v in values if math.isfinite(float(v))]
    return float(max(finite) - min(finite)) if len(finite) >= 2 else 0.0


def _beats_for_times(
    times_sec: np.ndarray, grid: beat_tracking.BeatGrid | None, bpm: int
) -> np.ndarray | None:
    """Convert step timestamps to continuous beat positions."""
    if times_sec.size == 0:
        return np.zeros((0,), dtype=np.float64)
    if grid is not None:
        return np.asarray(grid.times_to_beats(times_sec), dtype=np.float64)
    if bpm > 0:
        return np.asarray(times_sec, dtype=np.float64) * (float(bpm) / 60.0)
    return None


def _expand_optional_seq_variable(
    seq: collections.abc.Sequence[Any],
    sorted_active: collections.abc.Sequence[int],
    counts_by_orig: collections.abc.Sequence[int],
) -> list[Any]:
    """Expand an optional per-row sequence by variable per-row rollout counts."""
    out: list[Any] = []
    for orig_idx in sorted_active:
        out.extend([seq[orig_idx]] * counts_by_orig[orig_idx])
    return out


def _append_chart_diagnostic(
    diag_buf: list[musicality_rerank.BestOfNChartDiagnostic],
    *,
    n_cands: int,
    win_idx: int,
    scores: collections.abc.Sequence[Any],
) -> None:
    """Append a :class:`BestOfNChartDiagnostic` entry for one reranked row."""
    s0_sc = scores[0]
    sw_sc = scores[win_idx]
    diag_buf.append(
        musicality_rerank.BestOfNChartDiagnostic(
            n_candidates=n_cands,
            winner_idx=win_idx,
            guardrails_pass_count=sum(1 for sc in scores if sc.guardrails_pass),
            baseline_score=s0_sc.score,
            winner_score=sw_sc.score,
            score_spread=_finite_spread([sc.score for sc in scores]),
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


def decode_sweep_pack_with_best_of_n(
    flat_specs: collections.abc.Sequence[tuple[np.ndarray, str, int, float]],
    *,
    flat_cand_idx: collections.abc.Sequence[int],
    decoding_configs: collections.abc.Sequence[types.E2eDecodingConfig],
    **pack_decode_kwargs: Any,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Decode a sweep pack honoring per-candidate Best-of-N verifier configs.

    - When all present candidates have effective ``N <= 1``, delegates directly
      to :func:`generator.decode_pack_arrows_for_onsets`.
    - When all present candidates have effective ``N > 1`` and share one
      validated :class:`MusicalityVerifierConfig`, delegates directly to
      :func:`best_of_n_rerank.decode_pack_with_best_of_n`.
    - When candidates mix ``N`` values, ``selection_greedy``, or verifier
      settings, executes ONE fused :func:`generator.decode_pack_arrows_for_onsets`
      call with per-row expanded candidate seeds and reranks every ``N > 1`` row
      independently via :func:`musicality_verifier.select_best_musicality_candidate`.

    Args:
        flat_specs: Sequence of ``(onsets, difficulty, meter, target_density)``.
        flat_cand_idx: Sweep candidate index aligned with ``flat_specs``.
        decoding_configs: Candidate :class:`E2eDecodingConfig` entries indexed
            by ``flat_cand_idx``.
        **pack_decode_kwargs: Keyword arguments forwarded to
            :func:`generator.decode_pack_arrows_for_onsets`.

    Returns:
        List of winning ``(times_sec, arrow_codes)`` pairs aligned with
        ``flat_specs``.
    """
    n_rows = len(flat_specs)
    if len(flat_cand_idx) != n_rows:
        raise ValueError(
            f"flat_cand_idx length ({len(flat_cand_idx)}) must match "
            f"flat_specs ({n_rows})"
        )
    for ci in flat_cand_idx:
        if ci < 0 or ci >= len(decoding_configs):
            raise ValueError(
                f"flat_cand_idx entry {ci} out of range for "
                f"{len(decoding_configs)} decoding_configs"
            )
    raw_seeds = pack_decode_kwargs.get("seeds")
    if raw_seeds is not None and len(raw_seeds) != n_rows:
        raise ValueError(
            f"seeds length ({len(raw_seeds)}) must match flat_specs ({n_rows})"
        )
    for seq_key in _OPTIONAL_SEQ_KEYS:
        seq_val = pack_decode_kwargs.get(seq_key)
        if seq_val is not None and len(seq_val) != n_rows:
            raise ValueError(
                f"{seq_key} length ({len(seq_val)}) must match flat_specs ({n_rows})"
            )
    if n_rows == 0:
        return []

    present_cands = set(flat_cand_idx)
    verifiers_by_cand = {
        ci: resolve_best_of_n_verifier(decoding_configs[ci]) for ci in present_cands
    }
    eff_n_by_cand = {
        ci: 1 if decoding_configs[ci].selection_greedy else v_cfg.best_of_n
        for ci, (v_cfg, _bt) in verifiers_by_cand.items()
    }
    if all(eff_n_by_cand[ci] <= 1 for ci in present_cands):
        return generator.decode_pack_arrows_for_onsets(flat_specs, **pack_decode_kwargs)
    if all(eff_n_by_cand[ci] > 1 for ci in present_cands):
        unique_vcfgs = {verifiers_by_cand[ci][0] for ci in present_cands}
        if len(unique_vcfgs) == 1:
            c0 = next(iter(present_cands))
            common_vcfg, common_bt = verifiers_by_cand[c0]
            return musicality_rerank.decode_pack_with_best_of_n(
                flat_specs,
                verifier_config=common_vcfg,
                learned_verifier=common_bt,
                **pack_decode_kwargs,
            )

    outer_logp = sampling.get_active_pack_logp_collector()
    if outer_logp is not None:
        outer_logp.clear()
        outer_logp.extend([None] * n_rows)

    results: list[tuple[np.ndarray, np.ndarray]] = [
        (np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=np.int64))
        for _ in range(n_rows)
    ]
    active_indices = [
        idx for idx, spec in enumerate(flat_specs) if np.asarray(spec[0]).size > 0
    ]
    if not active_indices:
        return results

    base_seed = int(pack_decode_kwargs.get("seed", 42))
    base_seeds = [
        int(raw_seeds[i]) if raw_seeds is not None else (base_seed + i)
        for i in range(n_rows)
    ]
    counts_by_orig = [eff_n_by_cand[flat_cand_idx[i]] for i in range(n_rows)]
    sorted_active = sorted(
        active_indices,
        key=lambda idx: (int(np.asarray(flat_specs[idx][0]).size), idx),
    )

    exp_specs: list[tuple[np.ndarray, str, int, float]] = []
    exp_seeds: list[int] = []
    ranges_by_orig: dict[int, tuple[int, int]] = {}
    for orig_idx in sorted_active:
        spec = flat_specs[orig_idx]
        s0 = base_seeds[orig_idx]
        n_cands = counts_by_orig[orig_idx]
        stride = int(verifiers_by_cand[flat_cand_idx[orig_idx]][0].seed_stride)
        lo = len(exp_specs)
        for k in range(n_cands):
            exp_specs.append(spec)
            exp_seeds.append(s0 + k * stride)
        ranges_by_orig[orig_idx] = (lo, len(exp_specs))

    exp_kwargs = dict(pack_decode_kwargs)
    exp_kwargs["seeds"] = exp_seeds
    for seq_key in _OPTIONAL_SEQ_KEYS:
        seq_val = exp_kwargs.get(seq_key)
        if seq_val is not None:
            exp_kwargs[seq_key] = _expand_optional_seq_variable(
                seq_val, sorted_active, counts_by_orig
            )

    with sampling.pack_logp_collector_scope() as exp_logps:
        exp_decoded = generator.decode_pack_arrows_for_onsets(exp_specs, **exp_kwargs)

    beat_grids = pack_decode_kwargs.get("beat_grids")
    default_grid = pack_decode_kwargs.get("beat_grid")
    default_bpm = int(pack_decode_kwargs.get("bpm", 120))
    audio_paths = pack_decode_kwargs.get("audio_paths")
    default_audio = pack_decode_kwargs.get("audio_path")
    raw_s2a = pack_decode_kwargs.get("stage2a_posteriors")
    diag_buf = musicality_rerank.get_active_best_of_n_diagnostics()
    local_audio_cache: dict[str, Any] = {}

    for orig_idx in active_indices:
        lo, hi = ranges_by_orig[orig_idx]
        n_cands = counts_by_orig[orig_idx]
        if n_cands <= 1:
            results[orig_idx] = exp_decoded[lo]
            if outer_logp is not None and len(exp_logps) == len(exp_decoded):
                outer_logp[orig_idx] = exp_logps[lo]
            continue
        c_idx = flat_cand_idx[orig_idx]
        vcfg_i, bt_i = verifiers_by_cand[c_idx]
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
        orig_onsets = np.asarray(flat_specs[orig_idx][0], dtype=np.float64).reshape(-1)
        s2a_post = raw_s2a[orig_idx] if raw_s2a is not None else None
        win_idx, scores = musicality_verifier.select_best_musicality_candidate(
            cands,
            beats_per_candidate=cand_beats,
            audio_features=aud_feats,
            mean_step_logps=cand_logps,
            orig_onsets=orig_onsets,
            stage2a_posteriors=s2a_post,
            config=vcfg_i,
            learned_verifier=bt_i,
        )
        results[orig_idx] = cands[win_idx]
        if outer_logp is not None and cand_logps is not None:
            outer_logp[orig_idx] = cand_logps[win_idx]
        if diag_buf is not None:
            _append_chart_diagnostic(
                diag_buf, n_cands=n_cands, win_idx=win_idx, scores=scores
            )
    return results


__all__ = [
    "decode_sweep_pack_with_best_of_n",
    "effective_best_of_n",
    "resolve_best_of_n_verifier",
]
