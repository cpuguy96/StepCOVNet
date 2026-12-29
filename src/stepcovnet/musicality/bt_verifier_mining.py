"""General-ID Bradley-Terry UWO verifier pair-mining module and CLI.

Decodes multi-candidate Stage-2 placements strictly on in-distribution General-ID
manifests (enforcing :func:`ood_firewall.assert_inner_search_allowed` on every
input path, output path, pack filter, song bundle, and emitted pair), ranks
candidates against the human ground-truth chart on matching onsets without
circularity against the linear verifier score, and emits JSON paired features
directly consumable by ``scripts/train_bt_verifier.py``.
"""

from __future__ import annotations

import argparse
import collections
import collections.abc
import contextlib
import dataclasses
import inspect
import json
import math
import pathlib
from typing import Any

import numpy as np

from stepcovnet import beat_tracking, runtime
from stepcovnet.core import disk_cache, ood_firewall
from stepcovnet.e2e_eval import dataset as e2e_dataset
from stepcovnet.e2e_eval import scoring as e2e_scoring
from stepcovnet.e2e_eval import types as e2e_types
from stepcovnet.generator import (
    arrow_models,
    kind_planner_runtime,
    pack_decode,
    preset_loading,
    presets,
    selection_audio,
)
from stepcovnet.musicality import audio as musicality_audio
from stepcovnet.musicality import bt_verifier
from stepcovnet.musicality import metrics as musicality_metrics
from stepcovnet.musicality import verifier as musicality_verifier
from stepcovnet.stage2 import constants as selection_constants
from stepcovnet.stage2.evaluation import sampling

__all__ = [
    "DEFAULT_CANDIDATES_N",
    "DEFAULT_EXCLUDED_BUNDLES",
    "DEFAULT_GENERAL_ID_INDEX_PATHS",
    "DEFAULT_MAX_CAND_PAIRS_PER_CHART",
    "DEFAULT_MAX_GT_NEG_PAIRS_PER_CHART",
    "DEFAULT_MIN_MARGIN",
    "DEFAULT_SEED",
    "DEFAULT_SEED_STRIDE",
    "MIN_DISTINCT_PACKS",
    "GtAlignmentScore",
    "MiningConfig",
    "build_chart_preference_pairs",
    "build_parser",
    "compute_gt_alignment_score",
    "compute_hold_span_f1",
    "main",
    "mine_bt_verifier_pairs",
    "mine_song_group_pairs",
    "select_charts_round_robin",
    "validate_and_write_pairs_json",
]

DEFAULT_GENERAL_ID_INDEX_PATHS: tuple[str, ...] = (
    "data/final_data/training_index.json",
    "data/literature_fraxtil_orig/training_index_standard.json",
    "data/multigenre/training_index_clean.json",
)
DEFAULT_EXCLUDED_BUNDLES: tuple[str, ...] = ("mizuki_s_simfiles",)
MIN_DISTINCT_PACKS: int = 5
DEFAULT_CANDIDATES_N: int = 12
DEFAULT_MIN_MARGIN: float = 0.05
DEFAULT_MAX_CAND_PAIRS_PER_CHART: int = 4
DEFAULT_MAX_GT_NEG_PAIRS_PER_CHART: int = 2
DEFAULT_SEED: int = 42
DEFAULT_SEED_STRIDE: int = 10007

MATCH_TOLERANCE_SEC: float = 0.02
GT_WEIGHT_KIND_MATCH: float = 0.35
GT_WEIGHT_HOLD_SPAN_F1: float = 0.25
GT_WEIGHT_ARROW_DIST: float = 0.20
GT_WEIGHT_FEEL_PROXIMITY: float = 0.20

FEEL_SCALE_WANDERING: float = 0.50
FEEL_SCALE_STAIRCASE: float = 0.50
FEEL_SCALE_FLOW_COST: float = 1.0
FEEL_SCALE_HOLD_SUSTAIN_DB: float = 2.0
FEEL_SCALE_PITCH_LIFT: float = 0.10


@dataclasses.dataclass(frozen=True)
class GtAlignmentScore:
    """Non-circular human-GT alignment score for one decoded candidate.

    Attributes:
        hard_violations: Total ``n_violations + n_hands + sm_tick_collisions``.
        hard_valid: ``True`` iff ``hard_violations == 0``.
        kind_acc: Note-kind accuracy on 20 ms matched onsets.
        hold_span_f1: Klein-4-invariant ``(start, end)`` hold-span F1 vs GT.
        arrow_dist_sim: ``1 - JSD`` arrow-code distribution similarity vs GT.
        feel_proximity: Mean bounded proximity to GT structural/audio feel.
        quality: Weighted composite GT-alignment quality in ``[0.0, 1.0]``.
    """

    hard_violations: int
    hard_valid: bool
    kind_acc: float
    hold_span_f1: float
    arrow_dist_sim: float
    feel_proximity: float
    quality: float


@dataclasses.dataclass(frozen=True)
class MiningConfig:
    """Validated parameters governing General-ID BT pair mining.

    Attributes:
        preset: Generation preset name or JSON path.
        index_paths: General-ID ``training_index*.json`` paths.
        split: Dataset split to mine (``"val"`` or ``"train"``).
        packs: Optional allowlist of pack bundle names.
        exclude_bundles: Lowercase bundle names excluded (always includes
            ``mizuki_s_simfiles``).
        max_charts: Optional cap on total charts mined (``0`` means all).
        candidates_n: Number of sampled candidates decoded per chart.
        min_margin: Minimum GT-alignment quality gap for non-validity pairs.
        max_cand_pairs_per_chart: Max candidate-vs-candidate pairs per chart.
        max_gt_neg_pairs_per_chart: Max ``(human_GT, hard_neg)`` pairs per chart.
        min_packs: Minimum distinct General-ID packs required before saving.
        seed: Base deterministic RNG seed.
        seed_stride: Seed stride across candidate decodes per chart.
        device: Target compute device string (``"auto"``, ``"cpu"``, ``"cuda"``).
    """

    preset: str = "fast"
    index_paths: tuple[str, ...] = DEFAULT_GENERAL_ID_INDEX_PATHS
    split: str = "val"
    packs: tuple[str, ...] | None = None
    exclude_bundles: tuple[str, ...] = DEFAULT_EXCLUDED_BUNDLES
    max_charts: int = 0
    candidates_n: int = DEFAULT_CANDIDATES_N
    min_margin: float = DEFAULT_MIN_MARGIN
    max_cand_pairs_per_chart: int = DEFAULT_MAX_CAND_PAIRS_PER_CHART
    max_gt_neg_pairs_per_chart: int = DEFAULT_MAX_GT_NEG_PAIRS_PER_CHART
    min_packs: int = MIN_DISTINCT_PACKS
    seed: int = DEFAULT_SEED
    seed_stride: int = DEFAULT_SEED_STRIDE
    device: str = "auto"

    def validated(self) -> MiningConfig:
        """Validate types, numeric bounds, and Blind OOD firewall rules."""
        if not self.index_paths:
            raise ValueError("index_paths must contain at least one manifest path")
        for idx, raw in enumerate(self.index_paths):
            _assert_path_allowed(raw, context=f"index_paths[{idx}]")
        if self.split not in ("val", "train"):
            raise ValueError(f"split must be 'val' or 'train', got {self.split!r}")
        if self.packs is not None:
            for idx, pack in enumerate(self.packs):
                clean = pack.strip()
                if not clean:
                    raise ValueError(f"packs[{idx}] must be a non-empty pack name")
                ood_firewall.assert_inner_search_allowed(clean, context=f"packs[{idx}]")
        _require_int_ge("max_charts", self.max_charts, 0)
        _require_int_ge("candidates_n", self.candidates_n, 2)
        _require_int_ge("max_cand_pairs_per_chart", self.max_cand_pairs_per_chart, 0)
        _require_int_ge(
            "max_gt_neg_pairs_per_chart", self.max_gt_neg_pairs_per_chart, 0
        )
        _require_int_ge("min_packs", self.min_packs, 1)
        _require_int_ge("seed_stride", self.seed_stride, 1)
        if isinstance(self.min_margin, bool) or not math.isfinite(
            float(self.min_margin)
        ):
            raise ValueError(
                f"min_margin must be a finite float > 0, got {self.min_margin!r}"
            )
        if float(self.min_margin) <= 0.0:
            raise ValueError(f"min_margin must be > 0, got {self.min_margin!r}")
        return self


def _require_int_ge(name: str, value: Any, minimum: int) -> int:
    """Validate that ``value`` is a non-boolean integer ``>= minimum``."""
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or int(value) < minimum
    ):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return int(value)


def _assert_path_allowed(raw_path: str | pathlib.Path, *, context: str) -> pathlib.Path:
    """Enforce Blind OOD firewall on raw and symlink-resolved paths."""
    path_obj = pathlib.Path(raw_path)
    ood_firewall.assert_inner_search_allowed(path_obj, context=context)
    resolved = path_obj.resolve()
    ood_firewall.assert_inner_search_allowed(resolved, context=f"{context}.resolved")
    return resolved


def _pack_from_song_key(song_key: str) -> str:
    """Return the validated pack bundle prefix extracted from ``song_key``."""
    pack = song_key.split("/", 1)[0].strip()
    if not pack:
        raise ValueError(f"Cannot extract pack name from song_key={song_key!r}")
    ood_firewall.assert_inner_search_allowed(pack, context="song_pack")
    return pack


def _normalized_excludes(extra: collections.abc.Sequence[str]) -> tuple[str, ...]:
    """Return sorted excluded bundle names always containing ``DEFAULT_EXCLUDED_BUNDLES``."""
    merged = {b.strip().lower() for b in DEFAULT_EXCLUDED_BUNDLES}
    merged.update(b.strip().lower() for b in extra if b.strip())
    return tuple(sorted(merged))


def _beats_for_times(
    times_sec: np.ndarray,
    grid: beat_tracking.BeatGrid,
) -> np.ndarray:
    """Map note timestamps in seconds onto beat coordinates."""
    if times_sec.size == 0:
        return np.zeros((0,), dtype=np.float64)
    return np.asarray(grid.times_to_beats(times_sec), dtype=np.float64)


def compute_hold_span_f1(
    cand_codes: np.ndarray,
    cand_times: np.ndarray,
    gt_codes: np.ndarray,
    gt_times: np.ndarray,
    *,
    tolerance_sec: float = MATCH_TOLERANCE_SEC,
) -> float:
    """Compute Klein-4-invariant greedy 1-to-1 hold-span F1 against human GT.

    Args:
        cand_codes: Candidate quaternary arrow codes aligned with ``cand_times``.
        cand_times: Candidate note timestamps in seconds.
        gt_codes: Ground-truth quaternary arrow codes aligned with ``gt_times``.
        gt_times: Ground-truth note timestamps in seconds.
        tolerance_sec: Maximum start- and end-time error for a span match.

    Returns:
        Hold-span F1 in ``[0.0, 1.0]`` (``1.0`` when both charts have zero holds).
    """
    cand_spans = sorted(
        musicality_metrics.extract_hold_spans_from_codes(cand_codes, cand_times)
    )
    gt_spans = sorted(
        musicality_metrics.extract_hold_spans_from_codes(gt_codes, gt_times)
    )
    if not cand_spans and not gt_spans:
        return 1.0
    if not cand_spans or not gt_spans:
        return 0.0
    used_gt: set[int] = set()
    tp = 0
    for c_start, c_end in cand_spans:
        best_idx = -1
        best_err = math.inf
        for g_idx, (g_start, g_end) in enumerate(gt_spans):
            if g_idx in used_gt:
                continue
            ds = abs(c_start - g_start)
            de = abs(c_end - g_end)
            if ds <= tolerance_sec and de <= tolerance_sec:
                err = ds + de
                if err < best_err:
                    best_err = err
                    best_idx = g_idx
        if best_idx >= 0:
            used_gt.add(best_idx)
            tp += 1
    fp = len(cand_spans) - tp
    fn = len(gt_spans) - tp
    return e2e_scoring.binary_f1(tp, fp, fn)


def _compute_feel_proximity(
    cand_metrics: musicality_metrics.ChartMusicalityMetrics,
    gt_metrics: musicality_metrics.ChartMusicalityMetrics,
) -> float:
    """Compute bounded mean proximity between candidate and GT feel metrics."""
    terms: list[float] = []
    pairs = (
        (
            cand_metrics.wandering_tap_frac,
            gt_metrics.wandering_tap_frac,
            FEEL_SCALE_WANDERING,
        ),
        (
            cand_metrics.generic_staircase_rate,
            gt_metrics.generic_staircase_rate,
            FEEL_SCALE_STAIRCASE,
        ),
        (
            cand_metrics.viterbi_flow_cost,
            gt_metrics.viterbi_flow_cost,
            FEEL_SCALE_FLOW_COST,
        ),
        (
            cand_metrics.hold_sustain_db,
            gt_metrics.hold_sustain_db,
            FEEL_SCALE_HOLD_SUSTAIN_DB,
        ),
        (
            cand_metrics.pitch_repeat_jack_lift,
            gt_metrics.pitch_repeat_jack_lift,
            FEEL_SCALE_PITCH_LIFT,
        ),
    )
    for c_val, g_val, scale in pairs:
        if c_val is None or g_val is None:
            continue
        fc, fg = float(c_val), float(g_val)
        if not (math.isfinite(fc) and math.isfinite(fg)):
            continue
        dist = abs(fc - fg) / scale
        terms.append(max(0.0, 1.0 - dist))
    return float(sum(terms) / len(terms)) if terms else 1.0


def compute_gt_alignment_score(
    cand_times: np.ndarray,
    cand_codes: np.ndarray,
    gt_times: np.ndarray,
    gt_codes: np.ndarray,
    cand_score: musicality_verifier.CandidateMusicalityScore,
    gt_score: musicality_verifier.CandidateMusicalityScore,
    *,
    tolerance_sec: float = MATCH_TOLERANCE_SEC,
) -> GtAlignmentScore:
    """Score a decoded candidate strictly against the human GT chart.

    Never reads ``cand_score.score`` so preference labels remain non-circular
    with respect to the linear verifier weights.

    Args:
        cand_times: Candidate note timestamps in seconds.
        cand_codes: Candidate quaternary arrow codes ``0..255``.
        gt_times: Ground-truth note timestamps in seconds.
        gt_codes: Ground-truth quaternary arrow codes ``0..255``.
        cand_score: :class:`CandidateMusicalityScore` for the candidate.
        gt_score: :class:`CandidateMusicalityScore` for the human GT chart.
        tolerance_sec: Onset and hold-span match tolerance in seconds.

    Returns:
        :class:`GtAlignmentScore` capturing hard validity and GT proximity.
    """
    hard_violations = (
        int(cand_score.n_violations)
        + int(cand_score.n_hands)
        + int(cand_score.sm_tick_collisions)
    )
    c_times = np.asarray(cand_times, dtype=np.float64).reshape(-1)
    c_codes = np.clip(
        np.asarray(cand_codes, dtype=np.int64).reshape(-1),
        0,
        selection_constants.N_ARROW_CLASSES - 1,
    )
    g_times = np.asarray(gt_times, dtype=np.float64).reshape(-1)
    g_codes = np.clip(
        np.asarray(gt_codes, dtype=np.int64).reshape(-1),
        0,
        selection_constants.N_ARROW_CLASSES - 1,
    )
    _cnt, p_idx, g_idx = e2e_scoring.match_times_pair(
        c_times, g_times, tolerance_sec=tolerance_sec
    )
    if p_idx.size > 0:
        kind_acc = float(
            np.mean(
                selection_constants.ARROW_TO_NOTE_KIND[c_codes[p_idx]]
                == selection_constants.ARROW_TO_NOTE_KIND[g_codes[g_idx]]
            )
        )
    else:
        kind_acc = 0.0
    hold_span_f1 = compute_hold_span_f1(
        c_codes, c_times, g_codes, g_times, tolerance_sec=tolerance_sec
    )
    c_hist = np.bincount(c_codes, minlength=selection_constants.N_ARROW_CLASSES).astype(
        np.float64
    )
    g_hist = np.bincount(g_codes, minlength=selection_constants.N_ARROW_CLASSES).astype(
        np.float64
    )
    arrow_dist_sim = e2e_scoring.jsd_similarity_from_counts(c_hist, g_hist)
    feel_prox = _compute_feel_proximity(cand_score.metrics, gt_score.metrics)
    quality = (
        GT_WEIGHT_KIND_MATCH * kind_acc
        + GT_WEIGHT_HOLD_SPAN_F1 * hold_span_f1
        + GT_WEIGHT_ARROW_DIST * arrow_dist_sim
        + GT_WEIGHT_FEEL_PROXIMITY * feel_prox
    )
    return GtAlignmentScore(
        hard_violations=hard_violations,
        hard_valid=(hard_violations == 0),
        kind_acc=kind_acc,
        hold_span_f1=hold_span_f1,
        arrow_dist_sim=arrow_dist_sim,
        feel_proximity=feel_prox,
        quality=float(max(0.0, min(1.0, quality))),
    )


def _rank_key(align: GtAlignmentScore) -> tuple[int, int, float]:
    """Return lexicographic ordering key (hard validity first, then GT quality)."""
    return (1 if align.hard_valid else 0, -align.hard_violations, align.quality)


def build_chart_preference_pairs(
    *,
    pack: str,
    gt_score: musicality_verifier.CandidateMusicalityScore,
    cand_scores: collections.abc.Sequence[musicality_verifier.CandidateMusicalityScore],
    cand_alignments: collections.abc.Sequence[GtAlignmentScore],
    min_margin: float = DEFAULT_MIN_MARGIN,
    max_cand_pairs: int = DEFAULT_MAX_CAND_PAIRS_PER_CHART,
    max_gt_neg_pairs: int = DEFAULT_MAX_GT_NEG_PAIRS_PER_CHART,
) -> tuple[list[dict[str, Any]], int, int]:
    """Construct non-circular GT-grounded preference pairs for one chart.

    Args:
        pack: Pack bundle name (validated against the Blind OOD firewall).
        gt_score: Verifier score record for the human GT chart.
        cand_scores: Verifier score records for decoded candidates.
        cand_alignments: GT alignment scores matching ``cand_scores``.
        min_margin: Minimum quality gap required between same-validity candidates.
        max_cand_pairs: Cap on candidate-vs-candidate pairs emitted for this chart.
        max_gt_neg_pairs: Cap on ``(human_GT, hard_negative)`` pairs for this chart.

    Returns:
        Tuple ``(pairs, n_cand_vs_cand, n_gt_vs_neg)``.

    Raises:
        ValueError: If candidate score and alignment sequence lengths differ.
    """
    ood_firewall.assert_inner_search_allowed(pack, context="emitted_pack")
    if len(cand_scores) != len(cand_alignments):
        raise ValueError(
            f"cand_scores ({len(cand_scores)}) and cand_alignments "
            f"({len(cand_alignments)}) length mismatch"
        )
    if not cand_scores:
        return [], 0, 0

    cand_feats = [bt_verifier.extract_candidate_feature_dict(sc) for sc in cand_scores]
    gt_feats = bt_verifier.extract_candidate_feature_dict(gt_score)
    order = sorted(
        range(len(cand_scores)),
        key=lambda i: _rank_key(cand_alignments[i]),
        reverse=True,
    )

    cand_pair_rows: list[tuple[float, dict[str, Any]]] = []
    if max_cand_pairs > 0:
        for pos_w, idx_w in enumerate(order):
            al_w = cand_alignments[idx_w]
            for idx_l in order[pos_w + 1 :]:
                al_l = cand_alignments[idx_l]
                if al_w.hard_violations < al_l.hard_violations:
                    priority = float(1 + al_l.hard_violations - al_w.hard_violations)
                elif al_w.quality - al_l.quality >= min_margin:
                    priority = al_w.quality - al_l.quality
                else:
                    continue
                cand_pair_rows.append(
                    (
                        priority,
                        {
                            "pack": pack,
                            "win": dict(cand_feats[idx_w]),
                            "lose": dict(cand_feats[idx_l]),
                        },
                    )
                )
        cand_pair_rows.sort(key=lambda item: item[0], reverse=True)
        cand_pair_rows = cand_pair_rows[:max_cand_pairs]

    gt_pair_rows: list[dict[str, Any]] = []
    gt_hard_viol = (
        int(gt_score.n_violations)
        + int(gt_score.n_hands)
        + int(gt_score.sm_tick_collisions)
    )
    if max_gt_neg_pairs > 0 and gt_hard_viol == 0:
        neg_indices = [
            idx
            for idx in order
            if (not cand_alignments[idx].hard_valid)
            or (1.0 - cand_alignments[idx].quality >= min_margin)
        ]
        for idx_l in neg_indices[:max_gt_neg_pairs]:
            gt_pair_rows.append(
                {
                    "pack": pack,
                    "win": dict(gt_feats),
                    "lose": dict(cand_feats[idx_l]),
                }
            )

    pairs = [row for _, row in cand_pair_rows] + gt_pair_rows
    return pairs, len(cand_pair_rows), len(gt_pair_rows)


def select_charts_round_robin(
    songs: collections.abc.Sequence[e2e_types.E2eSongGroup],
    *,
    max_charts: int,
) -> dict[str, list[int]]:
    """Select chart indices per song round-robin across packs up to ``max_charts``.

    Args:
        songs: Loaded General-ID song groups.
        max_charts: Maximum total charts to select (``0`` keeps all charts).

    Returns:
        Mapping from ``song_key`` to sorted list of selected chart indices.
    """
    if max_charts <= 0:
        return {song.song_key: list(range(len(song.charts))) for song in songs}
    by_pack: dict[str, collections.deque[tuple[str, int]]] = collections.defaultdict(
        collections.deque
    )
    for song in songs:
        pack = _pack_from_song_key(song.song_key)
        for chart_idx in range(len(song.charts)):
            by_pack[pack].append((song.song_key, chart_idx))
    pack_order = sorted(by_pack)
    selected: dict[str, list[int]] = collections.defaultdict(list)
    total = 0
    while total < max_charts:
        progressed = False
        for pack in pack_order:
            queue = by_pack[pack]
            if not queue:
                continue
            song_key, chart_idx = queue.popleft()
            selected[song_key].append(chart_idx)
            total += 1
            progressed = True
            if total >= max_charts:
                break
        if not progressed:
            break
    return {k: sorted(v) for k, v in selected.items()}


def _filter_pack_decode_kwargs(raw_kwargs: dict[str, Any]) -> dict[str, Any]:
    """Keep only decoding kwargs accepted by ``pack_decode.decode_pack_arrows_for_onsets``."""
    params = inspect.signature(pack_decode.decode_pack_arrows_for_onsets).parameters
    return {k: v for k, v in raw_kwargs.items() if k in params}


def _resolve_song_stage2a_posteriors(
    kp_path: str | None,
    song: e2e_types.E2eSongGroup,
    chart_indices: collections.abc.Sequence[int],
    preloaded: selection_audio.PreloadedSelectionAudio,
    device: Any,
) -> list[np.ndarray | None] | None:
    """Predict Stage-2A posteriors once per song when configured by the preset."""
    if not kp_path:
        return None
    specs = [
        (
            song.charts[i].difficulty,
            song.charts[i].gt_times_sec,
            int(song.charts[i].meter),
            float(song.charts[i].target_density),
        )
        for i in chart_indices
    ]
    out = kind_planner_runtime.predict_pack_stage2a_priors_and_posteriors(
        kp_path,
        chart_specs=specs,
        beat_grid=song.oracle_grid,
        audio_path=song.audio_path,
        preloaded=preloaded,
        device=device,
    )
    return [
        out.posteriors_by_diff.get(song.charts[i].difficulty) for i in chart_indices
    ]


def mine_song_group_pairs(
    song: e2e_types.E2eSongGroup,
    chart_indices: collections.abc.Sequence[int],
    *,
    arrow_model: Any,
    decode_kwargs: dict[str, Any],
    kind_planner_path: str | None = None,
    candidates_n: int = DEFAULT_CANDIDATES_N,
    min_margin: float = DEFAULT_MIN_MARGIN,
    max_cand_pairs: int = DEFAULT_MAX_CAND_PAIRS_PER_CHART,
    max_gt_neg_pairs: int = DEFAULT_MAX_GT_NEG_PAIRS_PER_CHART,
    seed: int = DEFAULT_SEED,
    seed_stride: int = DEFAULT_SEED_STRIDE,
    device: Any = "cpu",
) -> tuple[list[dict[str, Any]], int, int]:
    """Decode ``N`` candidates per chart for one song and mine preference pairs.

    Args:
        song: General-ID song group with oracle beat grid and GT charts.
        chart_indices: Indices of charts inside ``song.charts`` to mine.
        arrow_model: Loaded Stage-2 model or ensemble wrapper.
        decode_kwargs: Preset-derived kwargs for ``decode_pack_arrows_for_onsets``.
        kind_planner_path: Optional resolved Stage-2A checkpoint path.
        candidates_n: Number of sampled candidates per chart.
        min_margin: Minimum GT-alignment gap for non-validity preference pairs.
        max_cand_pairs: Cap on candidate-vs-candidate pairs per chart.
        max_gt_neg_pairs: Cap on ``(human_GT, hard_neg)`` pairs per chart.
        seed: Base RNG seed for this song.
        seed_stride: Seed stride between candidates of the same chart.
        device: Torch device used for Stage-2A inference.

    Returns:
        Tuple ``(pairs, n_cand_vs_cand, n_gt_vs_neg)``.
    """
    pack = _pack_from_song_key(song.song_key)
    ood_firewall.assert_inner_search_allowed(song.audio_path, context="song_audio")
    if not chart_indices:
        return [], 0, 0

    preloaded = selection_audio.preload_selection_audio_for_song(
        song.audio_path, arrow_model, use_mert_cache=True
    )
    s2a_by_pos = _resolve_song_stage2a_posteriors(
        kind_planner_path, song, chart_indices, preloaded, device
    )
    audio_feats = musicality_verifier.resolve_cached_musicality_audio(song.audio_path)

    exp_specs: list[tuple[np.ndarray, str, int, float]] = []
    exp_seeds: list[int] = []
    exp_s2a: list[np.ndarray | None] | None = [] if s2a_by_pos is not None else None
    for pos, chart_idx in enumerate(chart_indices):
        chart = song.charts[chart_idx]
        spec = (
            chart.gt_times_sec,
            chart.difficulty,
            int(chart.meter),
            float(chart.target_density),
        )
        base = seed + chart_idx * seed_stride
        for cand_k in range(candidates_n):
            exp_specs.append(spec)
            exp_seeds.append(base + cand_k)
            if exp_s2a is not None and s2a_by_pos is not None:
                exp_s2a.append(s2a_by_pos[pos])

    call_kwargs = dict(decode_kwargs)
    call_kwargs["selection_greedy"] = False
    call_kwargs["seeds"] = exp_seeds
    if exp_s2a is not None:
        call_kwargs["stage2a_posteriors"] = exp_s2a

    with sampling.pack_logp_collector_scope() as exp_logps:
        exp_decoded = pack_decode.decode_pack_arrows_for_onsets(
            exp_specs,
            arrow_model=arrow_model,
            audio_path=song.audio_path,
            bpm=max(1, round(song.gt_bpm)),
            beat_grid=song.oracle_grid,
            preloaded_audio=preloaded,
            **call_kwargs,
        )

    all_pairs: list[dict[str, Any]] = []
    total_cand = 0
    total_gt = 0
    for pos, chart_idx in enumerate(chart_indices):
        chart = song.charts[chart_idx]
        lo = pos * candidates_n
        hi = lo + candidates_n
        cands = exp_decoded[lo:hi]
        cand_logps = exp_logps[lo:hi] if len(exp_logps) == len(exp_decoded) else None
        s2a_post = s2a_by_pos[pos] if s2a_by_pos is not None else None

        gt_beats = _beats_for_times(chart.gt_times_sec, song.oracle_grid)
        gt_score = musicality_verifier.score_candidate_musicality(
            chart.gt_arrow_codes,
            chart.gt_times_sec,
            beats=gt_beats,
            audio_features=audio_feats,
            mean_step_logp=None,
            orig_onsets=chart.gt_times_sec,
            stage2a_posteriors=s2a_post,
        )

        cand_scores: list[musicality_verifier.CandidateMusicalityScore] = []
        cand_alignments: list[GtAlignmentScore] = []
        for cand_k, (c_times, c_codes) in enumerate(cands):
            c_beats = _beats_for_times(c_times, song.oracle_grid)
            c_lp = cand_logps[cand_k] if cand_logps is not None else None
            c_sc = musicality_verifier.score_candidate_musicality(
                c_codes,
                c_times,
                beats=c_beats,
                audio_features=audio_feats,
                mean_step_logp=c_lp,
                orig_onsets=chart.gt_times_sec,
                stage2a_posteriors=s2a_post,
            )
            cand_scores.append(c_sc)
            cand_alignments.append(
                compute_gt_alignment_score(
                    c_times,
                    c_codes,
                    chart.gt_times_sec,
                    chart.gt_arrow_codes,
                    c_sc,
                    gt_score,
                )
            )

        pairs, n_cc, n_gn = build_chart_preference_pairs(
            pack=pack,
            gt_score=gt_score,
            cand_scores=cand_scores,
            cand_alignments=cand_alignments,
            min_margin=min_margin,
            max_cand_pairs=max_cand_pairs,
            max_gt_neg_pairs=max_gt_neg_pairs,
        )
        all_pairs.extend(pairs)
        total_cand += n_cc
        total_gt += n_gn
    return all_pairs, total_cand, total_gt


def _load_general_id_songs(
    cfg: MiningConfig,
) -> list[e2e_types.E2eSongGroup]:
    """Load General-ID songs enforcing firewall, bundle exclusions, and pack filter."""
    eff_excludes = _normalized_excludes(cfg.exclude_bundles)
    raw_songs = e2e_dataset.load_e2e_song_groups(
        cfg.index_paths,
        split=cfg.split,  # type: ignore[arg-type]
        exclude_bundles=eff_excludes,
    )
    allowed_packs = (
        {p.strip().lower() for p in cfg.packs} if cfg.packs is not None else None
    )
    songs: list[e2e_types.E2eSongGroup] = []
    for song in raw_songs:
        pack = _pack_from_song_key(song.song_key)
        pack_l = pack.lower()
        if pack_l in eff_excludes:
            continue
        if allowed_packs is not None and pack_l not in allowed_packs:
            continue
        ood_firewall.assert_inner_search_allowed(song.audio_path, context="song_audio")
        songs.append(song)
    return songs


def validate_and_write_pairs_json(
    pairs: collections.abc.Sequence[collections.abc.Mapping[str, Any]],
    out_path: str | pathlib.Path,
    *,
    metadata: collections.abc.Mapping[str, Any] | None = None,
    min_packs: int = MIN_DISTINCT_PACKS,
) -> pathlib.Path:
    """Validate firewall, pack diversity, and feature schema, then write JSON.

    Args:
        pairs: Sequence of ``{"pack": ..., "win": {...}, "lose": {...}}`` records.
        out_path: Destination JSON file path.
        metadata: Optional firewall-clean metadata dictionary.
        min_packs: Minimum required distinct General-ID pack count.

    Returns:
        Resolved output path.

    Raises:
        ValueError: If pairs are empty, feature keys drift, or fewer than
            ``min_packs`` distinct packs are present.
    """
    resolved_out = _assert_path_allowed(out_path, context="out")
    if not pairs:
        raise ValueError("Refusing to write empty BT verifier pairs dataset")
    expected_keys = set(bt_verifier.DEFAULT_FEATURE_NAMES)
    distinct_packs: set[str] = set()
    clean_pairs: list[dict[str, Any]] = []
    for idx, item in enumerate(pairs):
        pack = str(item.get("pack", "")).strip()
        if not pack:
            raise ValueError(f"Empty pack name at pair index {idx}")
        ood_firewall.assert_inner_search_allowed(pack, context=f"pairs[{idx}].pack")
        win = dict(item["win"])
        lose = dict(item["lose"])
        if set(win.keys()) != expected_keys or set(lose.keys()) != expected_keys:
            raise ValueError(
                f"Feature key mismatch at pair index {idx}: "
                f"expected {len(expected_keys)} DEFAULT_FEATURE_NAMES keys"
            )
        distinct_packs.add(pack)
        clean_pairs.append({"pack": pack, "win": win, "lose": lose})

    if len(distinct_packs) < min_packs:
        raise ValueError(
            f"Need at least {min_packs} distinct General-ID packs before writing, "
            f"got {len(distinct_packs)}: {sorted(distinct_packs)}"
        )

    payload: dict[str, Any] = {
        "feature_names": list(bt_verifier.DEFAULT_FEATURE_NAMES),
        "metadata": dict(metadata) if metadata is not None else {},
        "pairs": clean_pairs,
    }
    ood_firewall.assert_inner_search_allowed_payload(payload, source=resolved_out)
    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    resolved_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return resolved_out


def mine_bt_verifier_pairs(
    cfg: MiningConfig,
    out_path: str | pathlib.Path,
) -> dict[str, Any]:
    """Run full General-ID candidate decoding, GT ranking, and JSON export.

    Args:
        cfg: Validated :class:`MiningConfig`.
        out_path: Destination JSON path consumable by ``scripts/train_bt_verifier.py``.

    Returns:
        Summary metadata dictionary describing mined pairs and packs.
    """
    valid_cfg = cfg.validated()
    _assert_path_allowed(out_path, context="out")
    songs = _load_general_id_songs(valid_cfg)
    selected = select_charts_round_robin(songs, max_charts=valid_cfg.max_charts)
    n_charts = sum(len(v) for v in selected.values())

    preset = presets.load_preset(valid_cfg.preset)
    cli_defaults = preset_loading.preset_cli_defaults(preset)
    decode_kwargs = _filter_pack_decode_kwargs(
        preset_loading.preset_generate_kwargs(preset)
    )
    kp_path = kind_planner_runtime.resolve_kind_planner_path(
        cli_defaults.get("selection_kind_planner_path")
    )
    device = runtime.resolve_device(valid_cfg.device)
    s2_paths = cli_defaults.get("arrow_model_paths") or [
        cli_defaults["arrow_model_path"]
    ]
    arrow_model = arrow_models.load_arrow_models_auto(
        s2_paths,
        weights=cli_defaults.get("arrow_weights"),
        blend_mode=str(cli_defaults.get("arrow_blend_mode", "probs")),
        meta_stacker_path=cli_defaults.get("arrow_meta_stacker_path"),
        device=device,
    )

    all_pairs: list[dict[str, Any]] = []
    n_cand_pairs = 0
    n_gt_pairs = 0
    audio_cache_dir = disk_cache.resolve_xdg_cache_dir("stepcovnet")
    with musicality_audio.musicality_audio_cache_scope(cache_dir=audio_cache_dir):
        for song_idx, song in enumerate(songs):
            chart_indices = selected.get(song.song_key)
            if not chart_indices:
                continue
            pairs, n_cc, n_gn = mine_song_group_pairs(
                song,
                chart_indices,
                arrow_model=arrow_model,
                decode_kwargs=decode_kwargs,
                kind_planner_path=kp_path,
                candidates_n=valid_cfg.candidates_n,
                min_margin=valid_cfg.min_margin,
                max_cand_pairs=valid_cfg.max_cand_pairs_per_chart,
                max_gt_neg_pairs=valid_cfg.max_gt_neg_pairs_per_chart,
                seed=valid_cfg.seed + song_idx * valid_cfg.seed_stride,
                seed_stride=valid_cfg.seed_stride,
                device=device,
            )
            all_pairs.extend(pairs)
            n_cand_pairs += n_cc
            n_gt_pairs += n_gn

    distinct_packs = sorted({str(p["pack"]) for p in all_pairs})
    metadata: dict[str, Any] = {
        "schema_version": bt_verifier.BT_VERIFIER_SCHEMA_VERSION,
        "preset": str(valid_cfg.preset),
        "split": valid_cfg.split,
        "candidates_n": valid_cfg.candidates_n,
        "min_margin": valid_cfg.min_margin,
        "seed": valid_cfg.seed,
        "n_charts": n_charts,
        "n_packs": len(distinct_packs),
        "n_pairs": len(all_pairs),
        "n_cand_vs_cand_pairs": n_cand_pairs,
        "n_gt_vs_neg_pairs": n_gt_pairs,
        "packs": distinct_packs,
        "training_index_paths": list(valid_cfg.index_paths),
        "excluded_bundles": list(_normalized_excludes(valid_cfg.exclude_bundles)),
    }
    saved = validate_and_write_pairs_json(
        all_pairs, out_path, metadata=metadata, min_packs=valid_cfg.min_packs
    )
    metadata["out_path"] = str(saved)
    return metadata


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for General-ID BT verifier pair mining."""
    parser = argparse.ArgumentParser(
        description=(
            "Mine non-circular GT-grounded General-ID preference pairs for "
            "scripts/train_bt_verifier.py."
        )
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Destination JSON path compatible with scripts/train_bt_verifier.py.",
    )
    parser.add_argument(
        "--preset",
        default="fast",
        help="Generation preset name or JSON path (default: fast).",
    )
    parser.add_argument(
        "--index-paths",
        nargs="+",
        default=list(DEFAULT_GENERAL_ID_INDEX_PATHS),
        help="General-ID training_index*.json paths.",
    )
    parser.add_argument(
        "--split",
        choices=("val", "train"),
        default="val",
        help="Dataset split to mine (default: val).",
    )
    parser.add_argument(
        "--packs",
        nargs="+",
        default=None,
        help="Optional General-ID pack allowlist.",
    )
    parser.add_argument(
        "--exclude-bundles",
        nargs="*",
        default=list(DEFAULT_EXCLUDED_BUNDLES),
        help="Bundle names to exclude (mizuki_s_simfiles is always excluded).",
    )
    parser.add_argument(
        "--max-charts",
        type=int,
        default=0,
        help="Optional cap on total charts mined (round-robin across packs).",
    )
    parser.add_argument(
        "--candidates-n",
        type=int,
        default=DEFAULT_CANDIDATES_N,
        help="Number of sampled candidates decoded per chart (default: 12).",
    )
    parser.add_argument(
        "--min-margin",
        type=float,
        default=DEFAULT_MIN_MARGIN,
        help="Minimum GT-alignment quality margin for non-validity pairs.",
    )
    parser.add_argument(
        "--max-cand-pairs-per-chart",
        type=int,
        default=DEFAULT_MAX_CAND_PAIRS_PER_CHART,
        help="Max candidate-vs-candidate pairs emitted per chart.",
    )
    parser.add_argument(
        "--max-gt-neg-pairs-per-chart",
        type=int,
        default=DEFAULT_MAX_GT_NEG_PAIRS_PER_CHART,
        help="Max (human_GT, hard_negative) pairs emitted per chart.",
    )
    parser.add_argument(
        "--min-packs",
        type=int,
        default=MIN_DISTINCT_PACKS,
        help="Minimum distinct General-ID packs required before writing.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--seed-stride", type=int, default=DEFAULT_SEED_STRIDE)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate firewall, config, and manifest plan without GPU decoding.",
    )
    return parser


def main(argv: collections.abc.Sequence[str] | None = None) -> int:
    """Run General-ID BT verifier pair mining CLI."""
    args = build_parser().parse_args(argv)
    cfg = MiningConfig(
        preset=str(args.preset),
        index_paths=tuple(str(p) for p in args.index_paths),
        split=str(args.split),
        packs=tuple(str(p) for p in args.packs) if args.packs else None,
        exclude_bundles=tuple(str(b) for b in args.exclude_bundles),
        max_charts=int(args.max_charts),
        candidates_n=int(args.candidates_n),
        min_margin=float(args.min_margin),
        max_cand_pairs_per_chart=int(args.max_cand_pairs_per_chart),
        max_gt_neg_pairs_per_chart=int(args.max_gt_neg_pairs_per_chart),
        min_packs=int(args.min_packs),
        seed=int(args.seed),
        seed_stride=int(args.seed_stride),
        device=str(args.device),
    ).validated()
    _assert_path_allowed(args.out, context="out")

    if args.dry_run:
        with contextlib.nullcontext():
            print(
                f"[bt_pair_mine] DRY RUN preset={cfg.preset} split={cfg.split} "
                f"N={cfg.candidates_n} min_margin={cfg.min_margin} "
                f"max_charts={cfg.max_charts} min_packs={cfg.min_packs} "
                f"indexes={list(cfg.index_paths)} "
                f"excludes={list(_normalized_excludes(cfg.exclude_bundles))} "
                f"out={args.out}",
                flush=True,
            )
        return 0

    summary = mine_bt_verifier_pairs(cfg, args.out)
    print(
        f"[bt_pair_mine] charts={summary['n_charts']} packs={summary['n_packs']} "
        f"pairs={summary['n_pairs']} (cand={summary['n_cand_vs_cand_pairs']}, "
        f"gt_neg={summary['n_gt_vs_neg_pairs']}) out={summary['out_path']}",
        flush=True,
    )
    return 0
