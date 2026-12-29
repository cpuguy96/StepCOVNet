"""Non-circular GT alignment scoring, preference pairing, and strict JSON export.

Used by :mod:`stepcovnet.e2e_eval.bt_verifier_mining` to label multi-candidate
Stage-2 decodes strictly against the human ground-truth chart (Klein-4 invariant
hold-span F1 and arrow-distribution similarity), prevent ``mean_step_logp``
shortcut leakage on ``(human_GT, hard_negative)`` pairs, enforce the Blind OOD
and ``mizuki_s_simfiles`` firewall, and serialize finite-float JSON datasets.
"""

from __future__ import annotations

import collections.abc
import dataclasses
import json
import math
import pathlib
from typing import Any

import numpy as np

from stepcovnet.core import ood_firewall
from stepcovnet.e2e_eval import scoring as e2e_scoring
from stepcovnet.musicality import bt_verifier
from stepcovnet.musicality import metrics as musicality_metrics
from stepcovnet.musicality import verifier as musicality_verifier
from stepcovnet.stage2 import constants as selection_constants

__all__ = [
    "DEFAULT_EXCLUDED_BUNDLES",
    "DEFAULT_MAX_CAND_PAIRS_PER_CHART",
    "DEFAULT_MAX_GT_NEG_PAIRS_PER_CHART",
    "DEFAULT_MIN_MARGIN",
    "ALLOWED_PAIR_SUFFIXES",
    "FEEL_SCALE_FLOW_COST",
    "FEEL_SCALE_HOLD_SUSTAIN_DB",
    "FEEL_SCALE_PITCH_LIFT",
    "FEEL_SCALE_STAIRCASE",
    "FEEL_SCALE_WANDERING",
    "GT_WEIGHT_ARROW_DIST",
    "GT_WEIGHT_FEEL_PROXIMITY",
    "GT_WEIGHT_HOLD_SPAN_F1",
    "GT_WEIGHT_KIND_MATCH",
    "MATCH_TOLERANCE_SEC",
    "MIN_DISTINCT_PACKS",
    "GtAlignmentScore",
    "assert_pack_allowed",
    "assert_path_allowed",
    "build_chart_preference_pairs",
    "compute_gt_alignment_score",
    "compute_hold_span_f1",
    "validate_and_write_pairs_json",
    "validate_pairs_out_path",
]

ALLOWED_PAIR_SUFFIXES: tuple[str, ...] = (".json",)

DEFAULT_EXCLUDED_BUNDLES: tuple[str, ...] = ("mizuki_s_simfiles",)
MIN_DISTINCT_PACKS: int = 5
DEFAULT_MIN_MARGIN: float = 0.05
DEFAULT_MAX_CAND_PAIRS_PER_CHART: int = 4
DEFAULT_MAX_GT_NEG_PAIRS_PER_CHART: int = 2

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
        arrow_dist_sim: Exact Klein-4-invariant ``1 - JSD`` arrow-code similarity.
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


def assert_path_allowed(raw_path: str | pathlib.Path, *, context: str) -> pathlib.Path:
    """Enforce Blind OOD firewall on both raw and symlink-resolved paths.

    Args:
        raw_path: Filesystem path or string identifier to check.
        context: Diagnostic label included in firewall errors.

    Returns:
        Symlink-resolved path verified clear of Blind OOD tokens.
    """
    path_obj = pathlib.Path(raw_path)
    ood_firewall.assert_inner_search_allowed(path_obj, context=context)
    resolved = path_obj.resolve()
    ood_firewall.assert_inner_search_allowed(resolved, context=f"{context}.resolved")
    return resolved


def assert_pack_allowed(
    pack: str,
    *,
    context: str,
    extra_excludes: collections.abc.Collection[str] = (),
) -> str:
    """Validate that a pack name clears Blind OOD and excluded-bundle checks.

    Args:
        pack: Raw pack bundle name.
        context: Diagnostic label included in error messages.
        extra_excludes: Optional additional lowercase bundle names to block.

    Returns:
        Stripped validated pack name.

    Raises:
        ValueError: If ``pack`` is empty or matches an excluded bundle such as
            ``mizuki_s_simfiles``.
    """
    clean = str(pack).strip()
    if not clean:
        raise ValueError(f"Empty pack name ({context})")
    ood_firewall.assert_inner_search_allowed(clean, context=context)
    excluded = {b.strip().lower() for b in DEFAULT_EXCLUDED_BUNDLES}
    excluded.update(b.strip().lower() for b in extra_excludes if b.strip())
    if clean.lower() in excluded:
        raise ValueError(f"Excluded pack {clean!r} is forbidden ({context})")
    return clean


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
        terms.append(max(0.0, 1.0 - abs(fc - fg) / scale))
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
    with respect to the linear verifier weights. ``arrow_dist_sim`` takes the
    maximum ``1 - JSD`` over all four Klein-4 mirror symmetries.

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
    kind_acc = (
        float(
            np.mean(
                selection_constants.ARROW_TO_NOTE_KIND[c_codes[p_idx]]
                == selection_constants.ARROW_TO_NOTE_KIND[g_codes[g_idx]]
            )
        )
        if p_idx.size > 0
        else 0.0
    )
    hold_span_f1 = compute_hold_span_f1(
        c_codes, c_times, g_codes, g_times, tolerance_sec=tolerance_sec
    )
    g_hist = np.bincount(g_codes, minlength=selection_constants.N_ARROW_CLASSES).astype(
        np.float64
    )
    arrow_dist_sim = max(
        e2e_scoring.jsd_similarity_from_counts(
            np.bincount(
                selection_constants.MIRROR_TABLES[mode, c_codes],
                minlength=selection_constants.N_ARROW_CLASSES,
            ).astype(np.float64),
            g_hist,
        )
        for mode in selection_constants.MIRROR_MODES
    )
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

    Masks ``mean_step_logp`` to ``None`` on both sides of ``(human_GT, neg)``
    pairs to eliminate missingness-shortcut leakage while preserving real
    sampled ``mean_step_logp`` on candidate-vs-candidate pairs.

    Args:
        pack: Pack bundle name (validated against OOD and ``mizuki_s_simfiles``).
        gt_score: Verifier score record for the human GT chart.
        cand_scores: Verifier score records for decoded candidates.
        cand_alignments: GT alignment scores matching ``cand_scores``.
        min_margin: Minimum quality gap required between same-validity candidates.
        max_cand_pairs: Cap on candidate-vs-candidate pairs emitted for this chart.
        max_gt_neg_pairs: Cap on ``(human_GT, hard_negative)`` pairs for this chart.

    Returns:
        Tuple ``(pairs, n_cand_vs_cand, n_gt_vs_neg)``.

    Raises:
        ValueError: If pack is forbidden or sequence lengths mismatch.
    """
    safe_pack = assert_pack_allowed(pack, context="emitted_pack")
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
                            "pack": safe_pack,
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
            win_gt = dict(gt_feats)
            lose_neg = dict(cand_feats[idx_l])
            win_gt["mean_step_logp"] = None
            lose_neg["mean_step_logp"] = None
            gt_pair_rows.append({"pack": safe_pack, "win": win_gt, "lose": lose_neg})

    return (
        [row for _, row in cand_pair_rows] + gt_pair_rows,
        len(cand_pair_rows),
        len(gt_pair_rows),
    )


def _sanitize_feature_dict(
    raw: collections.abc.Mapping[str, Any],
    expected_keys: set[str],
    *,
    label: str,
) -> dict[str, float | None]:
    """Validate exact feature key set and finite non-bool numeric values."""
    if set(raw.keys()) != expected_keys:
        raise ValueError(
            f"Feature key mismatch at {label}: "
            f"expected {len(expected_keys)} DEFAULT_FEATURE_NAMES keys"
        )
    out: dict[str, float | None] = {}
    for key, val in raw.items():
        if val is None:
            out[key] = None
            continue
        if isinstance(val, (bool, np.bool_)) or not isinstance(
            val, (int, float, np.integer, np.floating)
        ):
            raise ValueError(
                f"Feature value at {label}.{key} must be None or finite float, "
                f"got {val!r}"
            )
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(
                f"Feature value at {label}.{key} must be finite, got {val!r}"
            )
        out[key] = fval
    return out


def _assert_nested_allowed(obj: Any, *, context: str) -> None:
    """Recursively validate all nested strings/paths clear the Blind OOD firewall."""
    if isinstance(obj, (str, pathlib.Path)):
        ood_firewall.assert_inner_search_allowed(obj, context=context)
    elif isinstance(obj, collections.abc.Mapping):
        ood_firewall.assert_inner_search_allowed_payload(obj, source=context)
        for key, val in obj.items():
            _assert_nested_allowed(val, context=f"{context}.{key}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _assert_nested_allowed(item, context=f"{context}[{idx}]")


def validate_pairs_out_path(out_path: str | pathlib.Path) -> pathlib.Path:
    """Validate Blind OOD firewall rules and ``.json`` extension on output path.

    Args:
        out_path: Destination dataset path passed to the pair miner.

    Returns:
        Symlink-resolved output path with an allowed ``.json`` suffix.

    Raises:
        ValueError: If the resolved path suffix is not in ``ALLOWED_PAIR_SUFFIXES``.
        stepcovnet.core.ood_firewall.BlindOODFirewallError: On any Blind OOD target.
    """
    resolved = assert_path_allowed(out_path, context="out")
    if resolved.suffix.lower() not in ALLOWED_PAIR_SUFFIXES:
        raise ValueError(
            f"Unsupported output extension {resolved.suffix!r}; "
            "expected '.json' for scripts/train_bt_verifier.py"
        )
    return resolved


def validate_and_write_pairs_json(
    pairs: collections.abc.Sequence[collections.abc.Mapping[str, Any]],
    out_path: str | pathlib.Path,
    *,
    metadata: collections.abc.Mapping[str, Any] | None = None,
    min_packs: int = MIN_DISTINCT_PACKS,
) -> pathlib.Path:
    """Validate firewall, pack diversity, finite features, and write strict JSON.

    Args:
        pairs: Sequence of ``{"pack": ..., "win": {...}, "lose": {...}}`` records.
        out_path: Destination JSON file path.
        metadata: Optional firewall-clean metadata dictionary.
        min_packs: Minimum required distinct General-ID pack count.

    Returns:
        Resolved output path.

    Raises:
        ValueError: If output suffix is unsupported, pairs are empty, packs are
            excluded, feature values are non-finite or non-numeric, or fewer
            than ``min_packs`` packs exist.
    """
    resolved_out = validate_pairs_out_path(out_path)
    if not pairs:
        raise ValueError("Refusing to write empty BT verifier pairs dataset")
    expected_keys = set(bt_verifier.DEFAULT_FEATURE_NAMES)
    distinct_packs: set[str] = set()
    clean_pairs: list[dict[str, Any]] = []
    for idx, item in enumerate(pairs):
        pack = assert_pack_allowed(
            str(item.get("pack", "")), context=f"pairs[{idx}].pack"
        )
        win = _sanitize_feature_dict(
            item["win"], expected_keys, label=f"pairs[{idx}].win"
        )
        lose = _sanitize_feature_dict(
            item["lose"], expected_keys, label=f"pairs[{idx}].lose"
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
    _assert_nested_allowed(payload["metadata"], context="metadata")
    ood_firewall.assert_inner_search_allowed_payload(payload, source=resolved_out)
    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    resolved_out.write_text(serialized, encoding="utf-8")
    return resolved_out
