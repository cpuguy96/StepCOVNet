"""Standalone dry-run loader and timing benchmark for Phase 2D joint reranking."""

from __future__ import annotations

import argparse
import dataclasses
import pathlib
import time
import typing

import numpy as np

from stepcovnet.e2e_eval import ood_firewall
from stepcovnet.generator import joint_rerank, joint_rerank_types
from stepcovnet.stage1 import constants as stage1_constants
from stepcovnet.stage2 import constants as stage2_constants

_SLOTS_PER_BEAT = int(stage1_constants.N_SLOTS)
_DEFAULT_CONFIG = joint_rerank_types.RerankConfig()

__all__ = [
    "BenchmarkSummary",
    "benchmark_reranker",
    "load_cached_s1_probs",
    "main",
]


@dataclasses.dataclass(frozen=True)
class BenchmarkSummary:
    """Timing and structural statistics from :func:`benchmark_reranker`.

    Attributes:
        n_charts: Number of benchmarked charts.
        elapsed_sec: Total wall-clock seconds.
        sec_per_chart: Mean wall-clock seconds per chart.
        mean_active_windows: Mean active 2-bar windows per chart.
        mean_candidates_evaluated: Mean candidates scored per chart.
        mean_density_ratio: Mean ``selected / base`` onset density ratio.
        total_illegal_holds: Total illegal hold transitions (expected ``0``).
    """

    n_charts: int
    elapsed_sec: float
    sec_per_chart: float
    mean_active_windows: float
    mean_candidates_evaluated: float
    mean_density_ratio: float
    total_illegal_holds: int


def load_cached_s1_probs(
    path: str | pathlib.Path,
    *,
    key: str | None = None,
    allow_outer_promotion_gate: bool = False,
) -> np.ndarray:
    """Load cached Stage-1 probabilities enforcing the Blind OOD firewall.

    Args:
        path: Path to a ``.npy`` or ``.npz`` cache file.
        key: Optional array key when loading from ``.npz``.
        allow_outer_promotion_gate: True only for read-only outer promotion gates.

    Returns:
        Float64 probability array.

    Raises:
        ValueError: If file format or array key is invalid.
    """
    p = pathlib.Path(path)
    ood_firewall.assert_inner_search_allowed(
        p,
        allow_outer_promotion_gate=allow_outer_promotion_gate,
        context="joint_rerank_bench.load_cached_s1_probs",
    )
    if p.suffix.lower() == ".npy":
        return np.asarray(np.load(p, allow_pickle=False), dtype=np.float64)
    if p.suffix.lower() == ".npz":
        with np.load(p, allow_pickle=False) as data:
            if key is not None:
                return np.asarray(data[key], dtype=np.float64)
            for candidate_key in ("s1_probs", "onset_probs", "probs"):
                if candidate_key in data:
                    return np.asarray(data[candidate_key], dtype=np.float64)
            if len(data.files) == 1:
                return np.asarray(data[data.files[0]], dtype=np.float64)
            raise ValueError(
                f"specify key for multi-array npz {p} (keys: {data.files})"
            )
    raise ValueError(f"unsupported Stage-1 probability cache format: {p}")


def _make_synthetic_surrogate_scorer(
    seed: int, top_m: int
) -> joint_rerank_types.WindowBatchScorer:
    """Build a deterministic lightweight ``top_m`` log-prob surrogate scorer."""
    rng = np.random.default_rng(seed)
    base_logits = rng.normal(loc=-4.0, scale=0.8, size=(top_m, 256))
    base_logits[:, np.flatnonzero(stage2_constants.IS_SINGLE_TAP_CLASS)] += 3.5
    _, weights = joint_rerank.select_top_m_surrogate_members(
        np.linspace(1.0, 0.7, num=top_m), top_m=top_m
    )

    def _score(
        slots_list: list[np.ndarray],
        beats_list: list[np.ndarray],
        t_list: list[np.ndarray] | None,
        hc: np.ndarray,
        hb_a: np.ndarray,
        ht: np.ndarray | None,
        init_hb: int,
    ) -> list[joint_rerank_types.CandidateStage2Output]:
        del beats_list, t_list, hc, hb_a, ht
        outs: list[joint_rerank_types.CandidateStage2Output] = []
        for slots in slots_list:
            n = int(slots.shape[0])
            if n == 0:
                blended = np.zeros((0, 256), dtype=np.float64)
            else:
                lps = [np.broadcast_to(base_logits[m], (n, 256)) for m in range(top_m)]
                blended = joint_rerank.blend_surrogate_logprobs(lps, weights)
            outs.append(
                joint_rerank.decode_legal_window_logprobs(
                    blended, init_hold_bits=init_hb
                )
            )
        return outs

    return _score


def benchmark_reranker(
    prob_arrays: typing.Sequence[np.ndarray],
    *,
    config: joint_rerank_types.RerankConfig = _DEFAULT_CONFIG,
    seed: int = 0,
) -> BenchmarkSummary:
    """Measure unmocked wall-clock reranker throughput across charts.

    Args:
        prob_arrays: Sequence of Stage-1 probability arrays (1D or 2D).
        config: Reranking configuration.
        seed: RNG seed for the synthetic ``top_m`` surrogate scorer.

    Returns:
        :class:`BenchmarkSummary` with measured latency and structural metrics.
    """
    scorer = _make_synthetic_surrogate_scorer(seed=seed, top_m=config.top_m)
    t0 = time.perf_counter()
    active_tot = cand_tot = ill_tot = 0
    dens_tot = 0.0
    for probs in prob_arrays:
        res = joint_rerank.rerank_stage1_onsets(probs, scorer, config=config)
        active_tot += res.active_windows
        cand_tot += res.candidates_evaluated
        dens_tot += res.density_ratio
        ill_tot += res.n_illegal_holds
    elapsed = time.perf_counter() - t0
    denom = float(max(len(prob_arrays), 1))
    return BenchmarkSummary(
        len(prob_arrays),
        elapsed,
        elapsed / denom,
        active_tot / denom,
        cand_tot / denom,
        dens_tot / denom,
        ill_tot,
    )


def _generate_synthetic_charts(
    n_charts: int, n_beats: int, seed: int
) -> list[np.ndarray]:
    """Generate sparse synthetic Stage-1 ``(n_beats, 48)`` probability grids."""
    rng = np.random.default_rng(seed)
    charts: list[np.ndarray] = []
    for _ in range(n_charts):
        p = rng.uniform(0.0, 0.08, size=(n_beats, _SLOTS_PER_BEAT))
        p[:, ::12] = rng.uniform(0.75, 0.99, size=(n_beats, 4))
        for b in rng.choice(n_beats, size=max(1, n_beats // 6), replace=False):
            p[b, int(rng.choice((0, 12, 24, 36)))] = float(rng.uniform(0.32, 0.68))
        charts.append(p)
    return charts


def main(argv: typing.Sequence[str] | None = None) -> int:
    """Run a standalone dry-run and timing benchmark for Phase 2D reranking."""
    parser = argparse.ArgumentParser(description="Benchmark Phase 2D joint reranker.")
    parser.add_argument("--n-charts", type=int, default=32)
    parser.add_argument("--n-beats", type=int, default=120)
    parser.add_argument(
        "--max-candidates", type=int, default=joint_rerank_types.DEFAULT_MAX_CANDIDATES
    )
    parser.add_argument(
        "--top-m", type=int, default=joint_rerank_types.DEFAULT_TOP_M_SURROGATE
    )
    parser.add_argument("--s1-cache-path", type=str, default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    config = joint_rerank_types.RerankConfig(
        max_candidates=args.max_candidates, top_m=args.top_m
    )
    if args.s1_cache_path:
        prob_arrays = [load_cached_s1_probs(args.s1_cache_path)]
    else:
        prob_arrays = _generate_synthetic_charts(args.n_charts, args.n_beats, args.seed)
    s = benchmark_reranker(prob_arrays, config=config, seed=args.seed)
    print(
        f"charts={s.n_charts} elapsed={s.elapsed_sec:.4f}s s/ch={s.sec_per_chart:.5f} "
        f"active_win={s.mean_active_windows:.2f} cands={s.mean_candidates_evaluated:.2f} "
        f"dens={s.mean_density_ratio:.4f} illegal_holds={s.total_illegal_holds}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
